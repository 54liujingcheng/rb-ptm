"""
A100 EXPERIMENT 7 (Phase 7 — `TapeKV 2.5` Academic Upgrade & Controlled Ablation on Official THUDM/LongBench):
  Evaluates the 3 principled zero-leakage streaming upgrades (Schemes 1 + 2 + 3):
    - `tapekv20_query` : Phase-6 TapeKV 2.0 baseline (6x64 coarse shared tape, mid-layer JL + embed)
    - `tapekv25_u1`    : + Upgrade 1 (Online Content-LSE-Anchored Native Pre-RoPE Retrieval-Head Q*K Fusion)
    - `tapekv25_u1_u3a`: + Upgrade 1 + 3a (Fine-Grained 16x24 Micro-Slots + Adaptive Continuation Routing)
    - `tapekv25_u1_u3` : + Upgrade 1 + 3a + 3b (G=4 Layer-Grouped O(1) Streaming Tapes, <= 512 KV/layer)
    - `tapekv25_full`  : Full TapeKV 2.5 (+ U1 + U2 Stateful 2-Hop Bridge-Entity Automaton + U3!)

  Supports BOTH:
    - `--mode smoke_ablation` (fast 5-min n=6 ablation across all 5 TapeKV stages + 12K VRAM/latency profile!)
    - `--mode full`           (n=50/task = 600 real docs up to 12,288 tokens across Llama-3.1-8B-Instruct &
                               Qwen2.5-3B-Instruct, directly comparable to identical seed=2026 Phase-6 baselines,
                               plus controlled ablation on n=25/task = 150 docs/model!)
"""

import argparse
import gc
import json
import os
import time
import zipfile
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import count_params
from exp_a100_6_longbench import (
    LONGBENCH_MAXLEN,
    build_prompt_ids,
    build_selfsup_wikitext_train_cache,
    generate_tapekv2_online_longbench,
    greedy_generate_from_cache,
    score_longbench_prediction,
    train_selfsup_tapekv2,
)
from tapekv25_engine import calibrate_retrieval_heads_zero_leakage, generate_tapekv25_online


VARIANT_CONFIGS = {
    "tapekv20_query":  dict(is_v20=True),
    "tapekv25_u1":     dict(use_qk_heads=True,  use_bridge_2hop=False, use_fine_spans=False, use_layer_groups=False, adaptive_continuation=False),
    "tapekv25_u1_u3a": dict(use_qk_heads=True,  use_bridge_2hop=False, use_fine_spans=True,  use_layer_groups=False, adaptive_continuation=True),
    "tapekv25_u1_u3":  dict(use_qk_heads=True,  use_bridge_2hop=False, use_fine_spans=True,  use_layer_groups=True,  adaptive_continuation=True),
    "tapekv25_u1_u2_u3a": dict(use_qk_heads=True, use_bridge_2hop=True, use_fine_spans=True, use_layer_groups=False, adaptive_continuation=True),
    "tapekv25_full":   dict(use_qk_heads=True,  use_bridge_2hop=True,  use_fine_spans=True,  use_layer_groups=True,  adaptive_continuation=True),
}


@torch.no_grad()
def profile_vram_variants_12k(
    model, tok, ctrl, head_cfg, variants: List[str], l_tap: int, max_len: int, device: torch.device
) -> Dict:
    zf = zipfile.ZipFile("/public/huggingface-datasets/THUDM/LongBench/data.zip")
    lines = zf.read("data/hotpotqa.jsonl").decode("utf-8").splitlines()
    p_ids, q_ids = None, None
    for ln in lines[:40]:
        cp, cq = build_prompt_ids(tok, "hotpotqa", json.loads(ln), max_len=max_len)
        if len(cp) >= max_len - 16:
            p_ids, q_ids = cp, cq; break
    if p_ids is None:
        p_ids, q_ids = build_prompt_ids(tok, "hotpotqa", json.loads(lines[0]), max_len=max_len)

    # Warmup
    _ = generate_tapekv25_online(
        model, tok, ctrl, head_cfg, p_ids[:1024], q_ids, True, l_tap, 1, False, greedy_generate_from_cache,
        use_qk_heads=True, use_bridge_2hop=True, use_fine_spans=True, use_layer_groups=True, device=device,
    )
    torch.cuda.empty_cache()

    prof = {"prompt_tokens": len(p_ids)}
    for vn in variants:
        vc = VARIANT_CONFIGS[vn]
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        base_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        if vc.get("is_v20"):
            _, kv = generate_tapekv2_online_longbench(
                model, tok, ctrl, p_ids, q_ids, mode="query", l_tap=l_tap, max_new_tokens=1, stop_on_newline=False,
                sink=16, window=112, span=56, anchor_len=8, stride=28, k_top=6, min_gap=44, chunk_size=512, device=device,
            )
        else:
            _, kv = generate_tapekv25_online(
                model, tok, ctrl, head_cfg, p_ids, q_ids, True, l_tap, 1, False, greedy_generate_from_cache,
                device=device, **vc,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) - base_mb
        gc.collect(); torch.cuda.empty_cache()
        prof[vn] = {"peak_vram_delta_mb": round(float(peak_mb), 1), "prefill_decode1_s": round(float(dt), 3), "kv_slots": int(kv)}
    print(
        f"  [VRAM @ L={len(p_ids)}, KV<=512] "
        + " | ".join(f"{v}={prof[v]['peak_vram_delta_mb']:.0f}MB ({prof[v]['prefill_decode1_s']:.2f}s, KV={prof[v]['kv_slots']})" for v in variants),
        flush=True,
    )
    return prof


def eval_variants_for_llm(
    model_label: str,
    model_path: str,
    top_layers: int,
    tasks: List[str],
    variants: List[str],
    n_samples: int,
    max_len: int,
    device: torch.device,
    ckpt_cb=None,
) -> Dict:
    print(f"\n==================== EXP 7 (TapeKV 2.5 Official THUDM/LongBench, n={n_samples}, max_len={max_len}): {model_label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    d_llm = mdl.config.hidden_size
    n_total = sum(p.numel() for p in mdl.parameters())
    n_layers = mdl.config.num_hidden_layers
    l_tap = 18 if n_layers >= 36 else 10

    # 1. Zero-Leakage Retrieval-Head Calibration purely on unlabeled WikiText-103 val!
    head_cfg = calibrate_retrieval_heads_zero_leakage(mdl, tok, device, n_global_heads=24, n_groups=4, n_heads_per_group=12, n_episodes=16)

    # 2. Zero-Leakage Self-Supervised TapeKV controller training purely on unlabeled WikiText-103 val!
    t0 = time.time()
    tr_cache = build_selfsup_wikitext_train_cache(mdl, tok, n_episodes=160, top_layers=top_layers, l_tap=l_tap, device=device)
    print(f"  Built {len(tr_cache)} unlabeled WikiText-val L=256 self-supervised episodes in {time.time()-t0:.1f}s", flush=True)
    ctrl = train_selfsup_tapekv2(tr_cache, d_llm, seed=0, epochs=16, device=device)
    ctrl_p = count_params(ctrl)
    del tr_cache
    torch.cuda.empty_cache()

    vram_prof = profile_vram_variants_12k(mdl, tok, ctrl, head_cfg, variants, l_tap, max_len, device)

    zf = zipfile.ZipFile("/public/huggingface-datasets/THUDM/LongBench/data.zip")
    task_out = {}

    for task in tasks:
        raw_lines = zf.read(f"data/{task}.jsonl").decode("utf-8").splitlines()
        # IDENTICAL seed=2026 deterministic subset as Phase-6 Exp 6 for 100% exact apples-to-apples comparison!
        rng = np.random.RandomState(2026)
        pick = sorted(rng.choice(len(raw_lines), size=min(n_samples, len(raw_lines)), replace=False).tolist())
        rows = [json.loads(raw_lines[i]) for i in pick]
        max_new = LONGBENCH_MAXLEN[task]
        stop_nl = (task == "lcc")
        has_q = (task != "lcc")

        scores = {v: [] for v in variants}
        kvs = {v: [] for v in variants}
        prompt_lens = []
        t_task = time.time()

        for row_i, row in enumerate(rows, 1):
            p_ids, q_ids = build_prompt_ids(tok, task, row, max_len=max_len)
            prompt_lens.append(len(p_ids))
            answers = row["answers"]
            for vn in variants:
                vc = VARIANT_CONFIGS[vn]
                if vc.get("is_v20"):
                    pred, kv = generate_tapekv2_online_longbench(
                        mdl, tok, ctrl, p_ids, q_ids, mode="query", l_tap=l_tap, max_new_tokens=max_new, stop_on_newline=stop_nl,
                        sink=16, window=112, span=56, anchor_len=8, stride=28, k_top=6, min_gap=44, chunk_size=512, device=device,
                    )
                else:
                    pred, kv = generate_tapekv25_online(
                        mdl, tok, ctrl, head_cfg, p_ids, q_ids, has_q, l_tap, max_new, stop_nl, greedy_generate_from_cache,
                        device=device, **vc,
                    )
                scores[vn].append(score_longbench_prediction(task, pred, answers))
                kvs[vn].append(kv)

            if len(rows) >= 20 and (row_i % 10 == 0):
                prog = " ".join(f"{v}={np.mean(scores[v])*100:5.2f}" for v in variants)
                print(f"    [{task}] {row_i:2d}/{len(rows)} ({time.time()-t_task:5.1f}s) {prog}", flush=True)

        res_t = {
            "n_samples": len(rows),
            "mean_prompt_tokens": round(float(np.mean(prompt_lens)), 1),
            "median_prompt_tokens": int(np.median(prompt_lens)),
            "scores_pct": {v: round(float(np.mean(scores[v])) * 100.0, 2) for v in variants},
            "mean_kv_slots": {v: round(float(np.mean(kvs[v])), 1) for v in variants},
        }
        task_out[task] = res_t
        sp = res_t["scores_pct"]
        print(
            f"  [{task:20s} (n={len(rows):2d}, medL={res_t['median_prompt_tokens']:5d}, {time.time()-t_task:5.1f}s)] "
            + " | ".join(f"{v}={sp[v]:5.2f} (KV={res_t['mean_kv_slots'][v]:.0f})" for v in variants),
            flush=True,
        )
        if ckpt_cb is not None:
            ckpt_cb({
                "model_path": model_path,
                "total_params": n_total,
                "trainable_params": ctrl_p,
                "trainable_pct": round(ctrl_p / n_total * 100.0, 5),
                "kv_budget": 512,
                "max_len": max_len,
                "vram_12k_kv512": vram_prof,
                "calibrated_global_layers": sorted({h["layer"] for h in head_cfg["global_heads"]}),
                "tasks": task_out,
            })

    avg6 = {v: round(float(np.mean([task_out[t]["scores_pct"][v] for t in tasks])), 2) for v in variants}
    print(f"\n  >>> [{model_label} 6-Task LongBench Avg] " + " | ".join(f"{v}={avg6[v]:.2f}" for v in variants) + "\n", flush=True)

    del mdl
    torch.cuda.empty_cache()
    return {
        "model_path": model_path,
        "total_params": n_total,
        "trainable_params": ctrl_p,
        "trainable_pct": round(ctrl_p / n_total * 100.0, 5),
        "kv_budget": 512,
        "max_len": max_len,
        "vram_12k_kv512": vram_prof,
        "calibrated_global_layers": sorted({h["layer"] for h in head_cfg["global_heads"]}),
        "avg6_pct": avg6,
        "tasks": task_out,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, nargs="+", default=["llama31_8b_inst", "qwen25_3b_inst"])
    parser.add_argument("--tasks", type=str, nargs="+", default=["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "passage_retrieval_en", "lcc"])
    parser.add_argument("--variants", type=str, nargs="+", default=["tapekv25_u1", "tapekv25_u1_u3a", "tapekv25_u1_u3", "tapekv25_u1_u2_u3a", "tapekv25_full"])
    parser.add_argument("--n_samples", type=int, default=50)
    parser.add_argument("--max_len", type=int, default=12288)
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp7_tapekv25_longbench.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    specs = {
        "llama31_8b_inst": ("Meta-Llama-3.1-8B-Instruct", "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B-Instruct", 24),
        "qwen25_3b_inst": ("Qwen2.5-3B-Instruct", "/public/huggingface-models/Qwen/Qwen2.5-3B-Instruct", 20),
    }
    out = {"meta": vars(args), "gpu": torch.cuda.get_device_name(0), "models": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for mk in args.models:
        lbl, mp, tl = specs[mk]

        def _ckpt(partial, _mk=mk):
            out["models"][_mk] = partial
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)

        out["models"][mk] = eval_variants_for_llm(lbl, mp, tl, args.tasks, args.variants, args.n_samples, args.max_len, device, ckpt_cb=_ckpt)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print(f"\nSaved A100 Exp 7 (TapeKV 2.5 LongBench) results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
