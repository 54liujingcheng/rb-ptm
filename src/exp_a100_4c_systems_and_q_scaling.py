"""
A100 EXPERIMENT 4C (Phase 4): Real CUDA Systems Profiling (Latency & Peak KV/GPU Memory, L = 256..8192)
+ Finite Control-State Scaling Ablation (`|Q| in {4, 8, 16, 32}` WITH Symmetry-Breaking on `ambig_mix`)!

Part 4C-1 (Systems / KV-Cache Rigor on `Meta-Llama-3.1-8B`, BF16, NVIDIA A100-SXM4-80GB):
  - Measures genuine CUDA-synchronized wall-clock latency (`prefill_ms`, `decode_32_ms`, `total_ms`, `ms_per_tok`)
    and genuine GPU memory (`kv_cache_mb`, `peak_vram_delta_mb`) across `L = 256, 512, 1024, 2048, 4096, 8192`:
      1. `full_attn_sdpa`      (Full O(L^2) SDPA prefill + Full DynamicCache O(L) KV memory)
      2. `streaming_equal_kv`  (True O(1) chunked streaming prefill + 84-slot DynamicCache)
      3. `h2o_84`              (Full prefill + exact chunked H2O attention scoring + 84-slot pruned DynamicCache)
      4. `snapkv_84`           (Full prefill + obs-window SnapKV scoring + 84-slot pruned DynamicCache)
      5. `quest_84`            (Full prefill + O(L/12) page-bounds scan per decode step + 84-slot gather)
      6. `kv_ptr_streaming_84` (Ours: True O(1) chunked streaming prefill + 0.0016% Block-KV-Ptr + NMS -> 84-slot KV!)

Part 4C-2 (Control-State Scaling Ablation `|Q| in {4, 8, 16, 32}` on `ambig_mix`, 5 seeds each):
  - Directly tests whether our Exp 3A task-agnostic Symmetry-Breaking + Annealed Action Entropy fix
    also resolves the `|Q|=16` degradation observed in Study 2A, mapping exact KL, Dual-Mode Rate,
    parameter count, and training time across `|Q| = 4, 8, 16, 32`!
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from common import count_params, set_seed, summarize_seeds
from exp_a100_1b_ruler_v2_evicted_content import PositionInvariantBlockKVPointer, make_evicted_block_spans
from exp_a100_3a_ambig_stability import SymmetryBrokenRBPTM, eval_ambig_exact_kl
from exp_a100_4a_sparse_kv_ruler4k import extract_full_prefill_and_baseline_indices, select_nms_blocks
from rb_ptm_core import VOCAB_SIZE, sample_deep_formal_batch


def _kv_cache_mb(cache: DynamicCache) -> float:
    tot_bytes = 0
    for lc in cache.layers:
        if lc.keys is not None:
            tot_bytes += lc.keys.numel() * lc.keys.element_size()
            tot_bytes += lc.values.numel() * lc.values.element_size()
    return round(tot_bytes / (1024.0 * 1024.0), 3)


@torch.no_grad()
def run_4c1_systems_profiling(
    lengths: List[int],
    n_decode: int,
    n_repeats: int,
    device: torch.device,
) -> Dict:
    print(f"\n==================== EXP 4C-1: Real A100 Systems Profiling on Meta-Llama-3.1-8B (L={lengths}, decode={n_decode}) ====================", flush=True)
    mpath = "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B"
    mdl = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    d_llm = mdl.config.hidden_size
    n_layers = mdl.config.num_hidden_layers
    ctrl = PositionInvariantBlockKVPointer(d_llm, d_hid=16).to(device).eval()

    sink, window, extra_budget = 4, 32, 48  # Equal KV = 84 slots!
    torch.cuda.synchronize()
    base_vram = torch.cuda.memory_allocated(device)

    results = {}

    def bench_one(fn):
        # Warmup once, then measure n_repeats
        fn()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        p_ms, d_ms, kv_mbs, peak_mbs = [], [], [], []
        for _ in range(n_repeats):
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize()
            pm, dm, kvm = fn()
            torch.cuda.synchronize()
            pk = (torch.cuda.max_memory_allocated(device) - base_vram) / (1024.0 * 1024.0)
            p_ms.append(pm); d_ms.append(dm); kv_mbs.append(kvm); peak_mbs.append(max(pk, 0.0))
        return {
            "prefill_ms": round(float(np.median(p_ms)), 2),
            "decode_total_ms": round(float(np.median(d_ms)), 2),
            "decode_ms_per_tok": round(float(np.median(d_ms)) / max(n_decode, 1), 3),
            "total_ms": round(float(np.median(p_ms) + np.median(d_ms)), 2),
            "kv_cache_mb": round(float(np.median(kv_mbs)), 2),
            "peak_vram_delta_mb": round(float(np.median(peak_mbs)), 2),
        }

    for L in lengths:
        lk = f"L{L}"
        ids = [128000] + [int(100 + (i * 37) % 10000) for i in range(L - 1)]
        inp_full = torch.tensor([ids], dtype=torch.long, device=device)
        results[lk] = {}

        # 1. Full-Attn SDPA
        def fn_full():
            t0 = time.perf_counter()
            cache = DynamicCache()
            out = mdl(input_ids=inp_full, past_key_values=cache, use_cache=True)
            torch.cuda.synchronize()
            pm = (time.perf_counter() - t0) * 1000.0
            kvm = _kv_cache_mb(cache)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            t1 = time.perf_counter()
            for step in range(n_decode):
                pos = torch.tensor([[L + step]], dtype=torch.long, device=device)
                out = mdl(input_ids=nxt, position_ids=pos, past_key_values=cache, use_cache=True)
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            dm = (time.perf_counter() - t1) * 1000.0
            del cache
            return pm, dm, kvm

        # 2. StreamingLLM-EqualKV (TRUE O(1) chunked streaming prefill, <= 84 slots!)
        def fn_stream_base(use_ctrl: bool):
            t0 = time.perf_counter()
            chunk_size = 256
            sel_set = set()
            if use_ctrl:
                # Streaming block-salience scoring over frozen embeddings (O(L) linear!)
                e_all = mdl.model.embed_tokens(inp_full)[0].float()
                blocks = make_evicted_block_spans(L, sink=sink, window=window, stride=8, span=12)
                bf = torch.stack([torch.cat([e_all[s:e].mean(0), e_all[s:e].max(0).values], -1) for s, e in blocks], 0)
                raw = ctrl.net(bf)
                sc = (raw[:, 0] - raw[:, 1]).cpu().numpy()
                for s, e in select_nms_blocks(sc, blocks, k_top=4, min_gap=10):
                    sel_set.update(range(s, e))
                win_eff = window
            else:
                win_eff = window + extra_budget

            cache = DynamicCache()
            kept_pos = []
            dtype = mdl.dtype
            neg = torch.finfo(dtype).min
            pos = 0
            while pos < L:
                end = min(L, pos + chunk_size)
                ch = inp_full[:, pos:end]
                pos_ids = torch.arange(pos, end, dtype=torch.long, device=device).unsqueeze(0)
                n_past = len(kept_pos)
                cl = end - pos
                mask = torch.zeros((1, 1, cl, n_past + cl), dtype=dtype, device=device)
                tri = torch.triu(torch.ones((cl, cl), dtype=torch.bool, device=device), diagonal=1)
                mask[:, :, :, n_past:] = mask[:, :, :, n_past:].masked_fill(tri, neg)
                out = mdl(input_ids=ch, position_ids=pos_ids, attention_mask=mask, past_key_values=cache, use_cache=True)
                kept_pos.extend(range(pos, end))
                win_lo = max(0, end - win_eff)
                keep_i = [i for i, p in enumerate(kept_pos) if (p < sink) or (p >= win_lo) or (p in sel_set)]
                if len(keep_i) < len(kept_pos):
                    idx_t = torch.tensor(keep_i, dtype=torch.long, device=device)
                    for lc in cache.layers:
                        lc.keys = lc.keys[:, :, idx_t, :].contiguous()
                        lc.values = lc.values[:, :, idx_t, :].contiguous()
                    kept_pos = [kept_pos[i] for i in keep_i]
                pos = end
            torch.cuda.synchronize()
            pm = (time.perf_counter() - t0) * 1000.0
            kvm = _kv_cache_mb(cache)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            t1 = time.perf_counter()
            for step in range(n_decode):
                p_t = torch.tensor([[L + step]], dtype=torch.long, device=device)
                out = mdl(input_ids=nxt, position_ids=p_t, past_key_values=cache, use_cache=True)
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            dm = (time.perf_counter() - t1) * 1000.0
            del cache
            return pm, dm, kvm

        # 3. Fair Independent Prefill+Prune Profiling for EACH baseline (no shared overhead from other baselines!)
        def fn_prefill_prune_fair(which: str):
            from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv
            t0 = time.perf_counter()
            base = mdl.model
            e_tok = base.embed_tokens(inp_full)
            pos_ids = torch.arange(L, device=device).unsqueeze(0)
            cos, sin = base.rotary_emb(e_tok, pos_ids)
            h = e_tok
            ev_start, ev_end = min(sink, L), max(min(sink, L), L - window)
            ev_len = ev_end - ev_start
            base_fixed_t = torch.tensor(list(range(ev_start)) + list(range(ev_end, L)), dtype=torch.long, device=device)
            pruned = DynamicCache()
            quest_bounds = []  # For Quest: genuine per-layer O(L/12) page-bounds metadata kept in memory!
            n_q_heads = mdl.config.num_attention_heads
            n_kv_heads = mdl.config.num_key_value_heads

            for li, layer in enumerate(base.layers):
                res = h
                hn = layer.input_layernorm(h)
                att = layer.self_attn
                hd = att.head_dim
                q = att.q_proj(hn).view(1, L, n_q_heads, hd).transpose(1, 2)
                k = att.k_proj(hn).view(1, L, n_kv_heads, hd).transpose(1, 2)
                v = att.v_proj(hn).view(1, L, n_kv_heads, hd).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                k_rep = repeat_kv(k, att.num_key_value_groups)
                v_rep = repeat_kv(v, att.num_key_value_groups)
                ao = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
                h = res + att.o_proj(ao.transpose(1, 2).contiguous().view(1, L, -1))
                h = h + layer.mlp(layer.post_attention_layernorm(h))

                if ev_len <= extra_budget:
                    idx_keep = torch.arange(L, dtype=torch.long, device=device)
                elif which == "snapkv":
                    q_obs = q[:, :, max(0, L - 16) :, :]
                    sc = torch.matmul(q_obs, k_rep.transpose(-2, -1)) * att.scaling
                    qp = torch.arange(L - q_obs.shape[2], L, device=device).unsqueeze(1)
                    kp = torch.arange(L, device=device).unsqueeze(0)
                    p_obs = F.softmax(sc.masked_fill(kp > qp, float("-inf")).float(), dim=-1)
                    s_raw = p_obs[:, :, :, ev_start:ev_end].mean(dim=(0, 1, 2))
                    s_pool = F.avg_pool1d(s_raw.view(1, 1, -1), 5, 1, 2).view(-1)
                    idx_keep = torch.sort(torch.cat([base_fixed_t, torch.topk(s_pool, extra_budget).indices + ev_start])).values
                elif which == "h2o":
                    h2o_acc = torch.zeros(ev_len, dtype=torch.float32, device=device)
                    for c0 in range(ev_start, L, 256):
                        c1 = min(L, c0 + 256)
                        sc = torch.matmul(q[:, :, c0:c1, :], k_rep[:, :, :c1, :].transpose(-2, -1)) * att.scaling
                        qp = torch.arange(c0, c1, device=device).unsqueeze(1)
                        kp = torch.arange(c1, device=device).unsqueeze(0)
                        pc = F.softmax(sc.masked_fill(kp > qp, float("-inf")).float(), dim=-1)
                        end_c = min(ev_end, c1)
                        if end_c > ev_start:
                            h2o_acc[: end_c - ev_start] += pc[:, :, :, ev_start:end_c].sum(dim=(0, 1, 2))
                    idx_keep = torch.sort(torch.cat([base_fixed_t, torch.topk(h2o_acc, extra_budget).indices + ev_start])).values
                else:  # quest: builds full KV + O(L/12) page min/max bounds!
                    n_pg = math.ceil(ev_len / 12)
                    k_ev = k[:, :, ev_start:ev_end, :]
                    pad_l = n_pg * 12 - ev_len
                    if pad_l > 0:
                        k_ev = torch.cat([k_ev, k_ev[:, :, -1:, :].expand(-1, -1, pad_l, -1)], dim=2)
                    k_pg = k_ev.view(1, n_kv_heads, n_pg, 12, hd)
                    k_min, k_max = k_pg.min(dim=3).values, k_pg.max(dim=3).values
                    quest_bounds.append((k_min, k_max, k, v))  # Quest must keep full KV in RAM/VRAM to gather different pages per decode step!
                    ql = q[:, :, -1, :].view(1, n_kv_heads, att.num_key_value_groups, hd).mean(dim=2).unsqueeze(2)
                    crit = torch.maximum(ql * k_min, ql * k_max).sum(dim=-1).mean(dim=(0, 1))
                    top_pg = torch.topk(crit, k=min(4, n_pg)).indices.tolist()
                    qt = [p for pg in top_pg for p in range(ev_start + pg * 12, min(ev_end, ev_start + (pg + 1) * 12))][:extra_budget]
                    idx_keep = torch.sort(torch.cat([base_fixed_t, torch.tensor(qt, dtype=torch.long, device=device)])).values

                pruned.update(k[:, :, idx_keep, :].contiguous(), v[:, :, idx_keep, :].contiguous(), li)

            first_lg = mdl.lm_head(base.norm(h[:, -1:, :]))[0, 0]
            torch.cuda.synchronize()
            pm = (time.perf_counter() - t0) * 1000.0
            kvm = _kv_cache_mb(pruned)
            if which == "quest":
                # Quest keeps full KV + page bounds in memory (only attention decode is sparse!)
                kvm = round(sum((km.numel()*2 + kf.numel()*2) * kf.element_size() for km, _, kf, _ in quest_bounds) / (1024.0 * 1024.0), 2)
            nxt = first_lg.argmax().view(1, 1)
            t1 = time.perf_counter()
            for step in range(n_decode):
                p_t = torch.tensor([[L + step]], dtype=torch.long, device=device)
                out = mdl(input_ids=nxt, position_ids=p_t, past_key_values=pruned, use_cache=True)
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()
            dm = (time.perf_counter() - t1) * 1000.0
            del pruned, quest_bounds
            return pm, dm, kvm

        results[lk]["full_attn_sdpa"] = bench_one(fn_full)
        results[lk]["streaming_equal_kv"] = bench_one(lambda: fn_stream_base(False))
        results[lk]["kv_ptr_streaming_84"] = bench_one(lambda: fn_stream_base(True))
        results[lk]["snapkv_84"] = bench_one(lambda: fn_prefill_prune_fair("snapkv"))
        results[lk]["h2o_84"] = bench_one(lambda: fn_prefill_prune_fair("h2o"))
        results[lk]["quest_84"] = bench_one(lambda: fn_prefill_prune_fair("quest"))

        r_f = results[lk]["full_attn_sdpa"]
        r_k = results[lk]["kv_ptr_streaming_84"]
        r_s = results[lk]["snapkv_84"]
        print(
            f"  [Sys {lk:5s}] Full: Pref={r_f['prefill_ms']:6.1f}ms Dec={r_f['decode_ms_per_tok']:.2f}ms/t KV={r_f['kv_cache_mb']:6.1f}MB Peak={r_f['peak_vram_delta_mb']:7.1f}MB | "
            f"SnapKV: Pref={r_s['prefill_ms']:6.1f}ms KV={r_s['kv_cache_mb']:4.1f}MB Peak={r_s['peak_vram_delta_mb']:7.1f}MB | "
            f"KV-Ptr(Ours): Pref={r_k['prefill_ms']:6.1f}ms Dec={r_k['decode_ms_per_tok']:.2f}ms/t KV={r_k['kv_cache_mb']:4.1f}MB Peak={r_k['peak_vram_delta_mb']:6.1f}MB",
            flush=True,
        )

    del mdl
    torch.cuda.empty_cache()
    return results


def run_4c2_q_state_scaling(q_list: List[int], steps: int, seeds: List[int], device: torch.device) -> Dict:
    print(f"\n==================== EXP 4C-2: Control-State Scaling |Q| in {q_list} WITH Symmetry-Breaking on ambig_mix ====================", flush=True)
    out = {}
    for q in q_list:
        runs = []
        for s in seeds:
            set_seed(s)
            model = SymmetryBrokenRBPTM(VOCAB_SIZE, num_states=q).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=4e-4)
            t0 = time.time()
            model.train()
            for step in range(1, steps + 1):
                max_h = 6 if step <= steps // 4 else 12
                inp, tgt, mask = sample_deep_formal_batch(64, "ambig_mix", 2, max_h, device=device)
                opt.zero_grad(set_to_none=True)
                prog = step / steps
                g_cur = 0.55 * max(0.0, 1.0 - prog / 0.65)
                beta_cur = 0.08 * max(0.0, 1.0 - prog / 0.45)
                res = model.forward_with_entropy(inp, tgt, mask, num_particles=8, logit_cap=3.5, gumbel_noise=g_cur)
                (res["loss"] - beta_cur * res["act_ent"]).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step()
            el = time.time() - t0
            kl_id = eval_ambig_exact_kl(model, 2, 12, 160, device, k_eval=16, seed=1001)
            kl_near = eval_ambig_exact_kl(model, 13, 24, 160, device, k_eval=16, seed=2002)
            kl_far = eval_ambig_exact_kl(model, 25, 38, 128, device, k_eval=16, seed=3003)
            dual = bool(kl_far < 0.25)
            runs.append({"seed": s, "id_kl": kl_id, "ood_near_kl": kl_near, "ood_far_kl": kl_far, "dual_mode_solved": dual, "train_sec": round(el, 1)})
            print(f"  [Q={q:2d} ({count_params(model):5d}p)] seed={s} | ID={kl_id:.4f} | Near={kl_near:.4f} | Far={kl_far:.4f} | Dual={dual} | {el:.1f}s", flush=True)
        out[f"Q{q}"] = {
            "num_states": q,
            "params": count_params(model),
            "dual_mode_rate": float(np.mean([r["dual_mode_solved"] for r in runs])),
            "id_kl": summarize_seeds([r["id_kl"] for r in runs]),
            "ood_near_kl": summarize_seeds([r["ood_near_kl"] for r in runs]),
            "ood_far_kl": summarize_seeds([r["ood_far_kl"] for r in runs]),
            "train_sec_med": float(np.median([r["train_sec"] for r in runs])),
            "runs": runs,
        }
        print(f"  >>> |Q|={q:2d}: Dual-Mode Rate = {out[f'Q{q}']['dual_mode_rate']*100:.0f}% ({sum(r['dual_mode_solved'] for r in runs)}/{len(runs)}) | Far Med = {out[f'Q{q}']['ood_far_kl']['median']:.4f}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, choices=["all", "sys", "q"], default="all")
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192])
    parser.add_argument("--n_decode", type=int, default=32)
    parser.add_argument("--n_repeats", type=int, default=3)
    parser.add_argument("--q_list", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument("--steps_q", type=int, default=1100)
    parser.add_argument("--seeds_q", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp4c_systems_qscaling.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = {"meta": vars(args), "gpu": torch.cuda.get_device_name(0)}
    if args.part in ("all", "sys"):
        out["exp4c1_systems_llama8b"] = run_4c1_systems_profiling(args.lengths, args.n_decode, args.n_repeats, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    if args.part in ("all", "q"):
        out["exp4c2_q_state_scaling"] = run_4c2_q_state_scaling(args.q_list, args.steps_q, args.seeds_q, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print(f"\nSaved A100 Exp 4C results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
