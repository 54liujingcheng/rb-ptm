"""
A100 EXPERIMENT 7C (Phase 7 — Extreme-Length 4K -> 64K O(1) Memory, OOM & Latency Crossover Audit):
  Zero-contention CUDA profiling on 100% Frozen `Meta-Llama-3.1-8B-Instruct` (BF16, SDPA, base `model.model`
  with ZERO wasted prompt lm_head logits!) across `L in [4096, 8192, 16384, 32768, 65536]` at Equal `KV <= 512`:
    1. `full_attn`       : Unbounded KV ceiling (O(L^2) prefill, O(L) KV)
    2. `snapkv_512`      : Full O(L^2) prefill + W_obs=32 attention scoring -> 512 KV
    3. `streaming_512`   : StreamingLLM (S=16 + W=496 = 512, true O(1) streaming)
    4. `tapekv25_u1_u3`  : TapeKV 2.5 (+U1 Retrieval Heads + U3 Fine-Grained Layer-Grouped Tape, <= 512 KV)
    5. `tapekv25_full`   : TapeKV 2.5 Full (+U1 + U2 Stateful 2-Hop Bridge + U3, <= 512 KV)

  Measures:
    - Exact Peak Prefill+Decode-1 CUDA VRAM Delta above frozen weights (MB)
    - Exact Prefill+Decode-1 Wall-Clock Latency (s) -> reveals the O(L) vs O(L^2) latency crossover at 32K-64K!
    - Exact Final Active KV Cache Footprint (MB)
"""

import argparse
import gc
import gzip
import json
import os
import time
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from exp_a100_4a_sparse_kv_ruler4k import extract_full_prefill_and_baseline_indices
from exp_a100_6_longbench import (
    build_selfsup_wikitext_train_cache,
    generate_from_pruned_full_cache,
    generate_streaming_swa,
    greedy_generate_from_cache,
    train_selfsup_tapekv2,
)
from tapekv25_engine import calibrate_retrieval_heads_zero_leakage, generate_tapekv25_online


def run_64k_systems_audit(lengths: List[int], out_path: str):
    device = torch.device("cuda")
    mp = "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B-Instruct"
    print(f"\n==================== EXP 7C (4K -> 64K O(1) Memory & Latency Crossover): Meta-Llama-3.1-8B-Instruct ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(mp)
    mdl = AutoModelForCausalLM.from_pretrained(mp, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)

    d_llm = mdl.config.hidden_size
    nL = mdl.config.num_hidden_layers
    nKV = mdl.config.num_key_value_heads
    dh = d_llm // mdl.config.num_attention_heads
    l_tap = 10

    head_cfg = calibrate_retrieval_heads_zero_leakage(mdl, tok, device, n_global_heads=24, n_groups=4, n_heads_per_group=12, n_episodes=16)
    tr_cache = build_selfsup_wikitext_train_cache(mdl, tok, n_episodes=160, top_layers=24, l_tap=l_tap, device=device)
    ctrl = train_selfsup_tapekv2(tr_cache, d_llm, seed=0, epochs=16, device=device)
    del tr_cache
    torch.cuda.empty_cache()

    # Build a real WikiText-103 token stream up to max(lengths)
    wt = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/val/val.jsonl.gz", "rt")]
    pool = tok.encode("\n\n".join(wt[:120]), add_special_tokens=False)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    q_ids = tok.encode("What are the primary scientific findings and historical events described in the text?", add_special_tokens=False)

    def kv_mb(n_slots: int) -> float:
        # 2 (K+V) * nL * nKV * n_slots * dh * 2 bytes (BF16)
        return round(2.0 * nL * nKV * n_slots * dh * 2.0 / (1024 ** 2), 2)

    def measure(fn):
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        base_mb = torch.cuda.memory_allocated(device) / (1024 ** 2)
        torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                kv_used = fn()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) - base_mb
            res = {"oom": False, "peak_vram_delta_mb": round(float(peak_mb), 1), "latency_s": round(float(dt), 3), "kv_slots": int(kv_used), "kv_mb": kv_mb(int(kv_used))}
        except torch.cuda.OutOfMemoryError:
            res = {"oom": True, "peak_vram_delta_mb": None, "latency_s": None, "kv_slots": None, "kv_mb": None}
        gc.collect(); torch.cuda.empty_cache()
        return res

    # Warmup
    wp = (bos + pool[:1024])[:1024]
    _ = generate_streaming_swa(mdl, tok, wp, sink=16, window_total=496, max_new_tokens=1, stop_on_newline=False, chunk_size=512, device=device)
    _ = generate_tapekv25_online(mdl, tok, ctrl, head_cfg, wp, q_ids, True, l_tap, 1, False, greedy_generate_from_cache, use_qk_heads=True, use_bridge_2hop=True, use_fine_spans=True, use_layer_groups=True, device=device)
    torch.cuda.empty_cache()

    results = {"gpu": torch.cuda.get_device_name(0), "model": "Meta-Llama-3.1-8B-Instruct", "kv_budget": 512, "lengths": {}}

    for L in lengths:
        p_ids = (bos + pool[: L - len(bos)])[:L]

        def _full():
            inp = torch.tensor([p_ids[:-1]], dtype=torch.long, device=device)
            out = mdl.model(input_ids=inp, use_cache=True)
            c = out.past_key_values; del out
            _ = greedy_generate_from_cache(mdl, tok, c, p_ids[-1], len(p_ids) - 1, 1, False, device)
            del c
            return len(p_ids)

        def _snapkv():
            # Faithful standalone SnapKV (full O(L^2) prefill -> W_obs=32 -> prune to 512)
            fc, _, _, _, snap_i, _ = extract_full_prefill_and_baseline_indices(
                mdl, p_ids, sink=16, window=112, extra_budget=384, obs_win=32, page_size=16, q_chunk=256, device=device
            )
            _ = generate_from_pruned_full_cache(mdl, tok, fc, snap_i, p_ids, 1, False, device)
            del fc
            return 512

        def _swa():
            _ = generate_streaming_swa(mdl, tok, p_ids, sink=16, window_total=496, max_new_tokens=1, stop_on_newline=False, chunk_size=512, device=device)
            return 512

        def _t25_u1u3():
            _, kv = generate_tapekv25_online(
                mdl, tok, ctrl, head_cfg, p_ids, q_ids, True, l_tap, 1, False, greedy_generate_from_cache,
                use_qk_heads=True, use_bridge_2hop=False, use_fine_spans=True, use_layer_groups=True, device=device,
            )
            return kv

        def _t25_full():
            _, kv = generate_tapekv25_online(
                mdl, tok, ctrl, head_cfg, p_ids, q_ids, True, l_tap, 1, False, greedy_generate_from_cache,
                use_qk_heads=True, use_bridge_2hop=True, use_fine_spans=True, use_layer_groups=True, device=device,
            )
            return kv

        row = {
            "full_attn": measure(_full),
            "snapkv_512": measure(_snapkv),
            "streaming_512": measure(_swa),
            "tapekv25_u1_u3": measure(_t25_u1u3),
            "tapekv25_full": measure(_t25_full),
        }
        results["lengths"][str(L)] = row
        def _fmt(r):
            return "OOM" if r["oom"] else f"{r['peak_vram_delta_mb']:.0f}MB/{r['latency_s']:.2f}s"
        print(
            f"  [L={L:5d}] Full={_fmt(row['full_attn'])} | SnapKV={_fmt(row['snapkv_512'])} | "
            f"SWA={_fmt(row['streaming_512'])} | TapeKV2.5(U1+U3)={_fmt(row['tapekv25_u1_u3'])} | TapeKV2.5(Full)={_fmt(row['tapekv25_full'])}",
            flush=True,
        )
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved Exp 7C 4K->64K Systems Audit -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768, 65536])
    ap.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp7c_64k_systems.json")
    args = ap.parse_args()
    run_64k_systems_audit(args.lengths, args.out)
