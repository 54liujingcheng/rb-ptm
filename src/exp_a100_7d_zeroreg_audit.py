"""
A100 EXPERIMENT 7D (Phase 7 — Exact Phase-5 Cross-Task Compatibility & Zero-Regression Audit):
  Directly tests on the EXACT Phase-5 setup (`Meta-Llama-3.1-8B` base, `L = 4,096`, `n = 25`/task,
  strictly Equal KV = 84 slots: `S=4 + W=32 + Extra=48`) whether `TapeKV 2.5`'s LongBench upgrades
  (`+U1` Online Retrieval Heads, `+U3b` G=4 Layer-Grouped local Q*K cache) help or interfere with:
    1. `ruler_4key`      (4-key exact multi-fact recall @ 4K)
    2. `paraphrase_4key` (Zero-lexical-overlap unseen paraphrase concepts @ 4K)
    3. `heavy_12ev`      (4 keys x 3 chronological revisions = 12 events > k_buf=8 @ 4K)

  Compares using the IDENTICAL Phase-5 trained `TapeKV 2.0` controller (zero extra params!):
    - `tapekv20_pure_ow` : Phase-5 TapeKV 2.0 (h_tap+embed + Identity-NOOP + Decoupled Pure-Cosine OW)
    - `tapekv25_u1`      : TapeKV 2.5 (+U1 Retrieval Heads, shared 2x24 tape, NO overwrite)
    - `tapekv25_u1_u3b`  : TapeKV 2.5 (+U1 + U3b Layer Groups: 24 shared + 24 group-local, NO overwrite)
    - `tapekv25_u1_ow`   : TapeKV 2.5 (+U1 + Decoupled Pure-Cosine OW — verifies clean unified compatibility!)
"""

import argparse
import gzip
import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import set_seed
from exp_a100_4a_sparse_kv_ruler4k import build_ruler_nkey_dataset
from exp_a100_5a_ow_heavy_overwrite import (
    build_heavy_update_dataset,
    calibrate_pure_ow_threshold,
    eval_online_decoupled_ow,
)
from exp_a100_5a_tapekv2_longctx import (
    build_paraphrase_dataset,
    build_stateful_update_dataset,
    precompute_episode_midlayer_obs,
)
from exp_a100_6_longbench import greedy_generate_from_cache
from tapekv2_core import TapeKV2LongContextController
from tapekv25_engine import calibrate_retrieval_heads_zero_leakage, generate_tapekv25_online


def train_phase5_controller(tr_cache: List[Dict], d_llm: int, device: torch.device) -> TapeKV2LongContextController:
    set_seed(0)
    ctrl = TapeKV2LongContextController(d_llm, d_proj=32, d_addr=256, num_states=6, use_read_head=True, use_overwrite=False, use_automaton=True).to(device)
    scalar_names = {"read_alpha", "ow_beta", "ow_gamma", "freq_bias_k", "freq_bias_q"}
    opt = torch.optim.AdamW([
        {"params": [p for n, p in ctrl.named_parameters() if n not in scalar_names], "lr": 4e-3},
        {"params": [p for n, p in ctrl.named_parameters() if n in scalar_names], "lr": 1.5e-2},
    ], weight_decay=1e-4)
    bsz, epochs = 8, 18
    nb = math.ceil(len(tr_cache) / bsz)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * nb, eta_min=2e-4)
    rng = np.random.RandomState(700)
    ctrl.train()
    for _ in range(epochs):
        perm = rng.permutation(len(tr_cache))
        for b0 in range(0, len(tr_cache), bsz):
            opt.zero_grad(set_to_none=True)
            loss = ctrl.forward_batch([tr_cache[int(i)] for i in perm[b0 : b0 + bsz]], span_guard=24)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
            opt.step(); sch.step()
    ctrl.eval()
    return ctrl


def run_zeroreg_audit(n_samples: int, out_path: str):
    device = torch.device("cuda")
    mp = "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B"
    print(f"\n==================== EXP 7D (Exact Phase-5 Cross-Task Compatibility Audit @ L=4096, KV<=84): Meta-Llama-3.1-8B ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(mp)
    mdl = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)

    d_llm = mdl.config.hidden_size
    l_tap = 10
    sink, window = 4, 32
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    # 1. Zero-leakage retrieval-head calibration purely on WikiText-103 val
    head_cfg = calibrate_retrieval_heads_zero_leakage(mdl, tok, device, n_global_heads=24, n_groups=4, n_heads_per_group=12, n_episodes=16)

    # 2. Exact Phase-5 L=192 training mixture on WikiText-val (identical to Exp 5A / 5A-OW!)
    wt_val = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/val/val.jsonl.gz", "rt")]
    wt_test = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/test/test.jsonl.gz", "rt")]
    tr_items = []
    tr_items.extend(build_ruler_nkey_dataset(tok, wt_val, 48, 192, 2, seed=101, bos=bos, sink=sink, window=window))
    tr_items.extend(build_ruler_nkey_dataset(tok, wt_val, 48, 192, 4, seed=102, bos=bos, sink=sink, window=window))
    tr_items.extend(build_paraphrase_dataset(tok, wt_val, 48, 192, 2, split="train", seed=103, bos=bos, sink=sink, window=window))
    tr_upd = build_stateful_update_dataset(tok, wt_val, 48, 192, 2, split="train", seed=104, bos=bos, sink=sink, window=window)
    tr_items.extend(tr_upd)

    t0 = time.time()
    tr_cache = [precompute_episode_midlayer_obs(mdl, it, sink, window, 24, l_tap, device, stride=8, span=24) for it in tr_items]
    val_upd_cache = tr_cache[-48:]
    ctrl = train_phase5_controller(tr_cache, d_llm, device)
    gamma_ow = calibrate_pure_ow_threshold(ctrl, val_upd_cache)
    print(f"  Trained Phase-5 TapeKV 2.0 controller + calibrated gamma_ow={gamma_ow:.3f} in {time.time()-t0:.1f}s", flush=True)
    del tr_cache, val_upd_cache
    torch.cuda.empty_cache()

    datasets = {
        "ruler_4key_4k": build_ruler_nkey_dataset(tok, wt_test, n_samples, 4096, 4, seed=3004 + 4096, bos=bos, sink=sink, window=window),
        "paraphrase_4key_4k": build_paraphrase_dataset(tok, wt_test, n_samples, 4096, 4, split="test", seed=3010 + 4096, bos=bos, sink=sink, window=window),
        "heavy_12ev_4k": build_heavy_update_dataset(tok, wt_test, n_samples, 4096, seed=7100 + 4096, bos=bos, sink=sink, window=window),
    }

    variants = ["tapekv20_no_ow", "tapekv20_pure_ow", "tapekv25_u1", "tapekv25_u1_u3b"]
    out = {"gpu": torch.cuda.get_device_name(0), "model": "Meta-Llama-3.1-8B", "kv_budget": 84, "length": 4096, "n_samples": n_samples, "gamma_ow": round(gamma_ow, 4), "tasks": {}}

    for tname, items in datasets.items():
        t_s = time.time()
        hits = {v: [] for v in variants}
        kvs = {v: [] for v in variants}
        for it in items:
            p_ids = it["prefix"]
            q_len = int(it["q_len"])
            q_ids = p_ids[-q_len:]
            gt = str(it["ans_str"]).strip()

            # 1. Exact Phase-5 TapeKV 2.0 (NoOW)
            em0, _, _ = eval_online_decoupled_ow(mdl, tok, ctrl, p_ids, it["ans"], gt, q_len, l_tap, enable_ow=False, gamma_ow=gamma_ow, sink=sink, window=window, device=device)
            hits["tapekv20_no_ow"].append(float(em0)); kvs["tapekv20_no_ow"].append(84)

            # 2. Exact Phase-5 TapeKV 2.0 (+Decoupled PureOW)
            em1, _, _ = eval_online_decoupled_ow(mdl, tok, ctrl, p_ids, it["ans"], gt, q_len, l_tap, enable_ow=True, gamma_ow=gamma_ow, sink=sink, window=window, device=device)
            hits["tapekv20_pure_ow"].append(float(em1)); kvs["tapekv20_pure_ow"].append(84)

            # 3. TapeKV 2.5 (+U1 Retrieval Heads, Shared 2x24 Tape, KV<=84)
            p_u1, kv_u1 = generate_tapekv25_online(
                mdl, tok, ctrl, head_cfg, p_ids, q_ids, True, l_tap, 12, False, greedy_generate_from_cache,
                use_qk_heads=True, use_bridge_2hop=False, use_fine_spans=True, use_layer_groups=False,
                sink=sink, window=window, extra_budget=48, chunk_size=512, device=device,
            )
            hits["tapekv25_u1"].append(1.0 if gt in p_u1 else 0.0); kvs["tapekv25_u1"].append(kv_u1)

            # 4. TapeKV 2.5 (+U1 + U3b Layer Groups, 24 shared + 24 group-local, KV<=84)
            p_lg, kv_lg = generate_tapekv25_online(
                mdl, tok, ctrl, head_cfg, p_ids, q_ids, True, l_tap, 12, False, greedy_generate_from_cache,
                use_qk_heads=True, use_bridge_2hop=False, use_fine_spans=True, use_layer_groups=True,
                sink=sink, window=window, extra_budget=48, chunk_size=512, device=device,
            )
            hits["tapekv25_u1_u3b"].append(1.0 if gt in p_lg else 0.0); kvs["tapekv25_u1_u3b"].append(kv_lg)

        res = {
            "acc_pct": {v: round(float(np.mean(hits[v])) * 100.0, 2) for v in variants},
            "mean_kv": {v: round(float(np.mean(kvs[v])), 1) for v in variants},
        }
        out["tasks"][tname] = res
        ap = res["acc_pct"]
        print(
            f"  [{tname:18s} (n={n_samples}, {time.time()-t_s:5.1f}s)] "
            + " | ".join(f"{v}={ap[v]:5.1f}% (KV={res['mean_kv'][v]:.0f})" for v in variants),
            flush=True,
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Exp 7D Cross-Task Compatibility Audit -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_samples", type=int, default=25)
    ap.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp7d_zeroreg.json")
    args = ap.parse_args()
    run_zeroreg_audit(args.n_samples, args.out)
