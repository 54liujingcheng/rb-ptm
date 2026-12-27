"""Comprehensive statistical summary & verification script for all 7 Advanced Experiments (E1..E6)."""

import json
import os
import sys


def main():
    res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")

    # E1 & E1-B
    for lbl, fn in [("E1-A (Garden-Path W_ctrl=1 vs 2)", "results_e1_garden_path.json"), ("E1-B (Legal-Stack GP)", "results_e1b_gp_legal.json")]:
        fp = os.path.join(res_dir, fn)
        if not os.path.exists(fp):
            continue
        d = json.load(open(fp, encoding="utf-8"))
        print(f"\n==================== {lbl} ====================")
        variants = d.get("variants", {"legal_w2": d})
        for vn, s in variants.items():
            bd = s["by_depth"]
            ds = " | ".join(f"{dk}:PPL={bd[dk]['ppl']['median']:.1f},Agr={bd[dk]['agree_acc']['median']:.2f},Q={bd[dk]['quad_acc']['median']:.2f}" for dk in sorted(bd.keys()))
            print(f"  {vn:16s} ({s['params']}p) EmitR={s['emit_eff_rank']['median']:.1f} | {ds} | PtrS0={s['ood_ptr_s0_prob']['median']:.2f}")

    # E2
    fp = os.path.join(res_dir, "results_e2_clean_surgery.json")
    if os.path.exists(fp):
        d = json.load(open(fp, encoding="utf-8"))
        print("\n==================== E2 (FACTORED 4-WAY CAUSAL POINTER SURGERY) ====================")
        for scope in ["all_seeds_summary", "converged_subset_summary"]:
            if scope in d and d[scope]:
                print(f"  [{scope}] (n_conv={d.get('converged_subset_count')})")
                for m, v in d[scope].items():
                    print(f"    {m:24s}: Med={v['median']:.4f} (Mean={v['mean']:.4f}+/-{v['std']:.4f}, min={v['min']:.4f}, max={v['max']:.4f})")

    # E3
    fp = os.path.join(res_dir, "results_e3_stability_extreme.json")
    if os.path.exists(fp):
        d = json.load(open(fp, encoding="utf-8"))
        print("\n==================== E3-A (10-SEED DUAL-MODE STABILITY) ====================")
        for k, s in d.get("e3a_ten_seed_stability", {}).items():
            print(f"  {k:18s} | DualRate={s['dual_mode_rate']*100:.0f}% | ID={s['id_kl']['median']:.4f} | Near={s['ood_near_kl']['median']:.4f} | Far={s['ood_far_kl']['median']:.4f} ({s['ood_far_kl']['mean']:.4f}+/-{s['ood_far_kl']['std']:.4f}, min={s['ood_far_kl']['min']:.4f})")
        print("\n==================== E3-B (10x LENGTH EXTRAPOLATION L<=240) ====================")
        for task, ms in d.get("e3b_ten_x_extrapolation", {}).items():
            print(f"\n  Task: {task}")
            for m, s in ms.items():
                hs = s["horizons"]
                hstr = " | ".join(f"{hk}={hs[hk]['median']:.4f} ({hs[hk]['mean']:.3f}+/-{hs[hk]['std']:.3f}, min={hs[hk]['min']:.4f})" for hk in ["L48", "L160", "L240"] if hk in hs)
                print(f"    {m:16s} ({s['params']:6d}p) | {hstr}")

    # E4a (v1, v2, KV)
    print("\n==================== E4a (REAL PRETRAINED 124M GPT-2, V=50257) ====================")
    for fn in ["results_e4a_gpt2_english.json", "results_e4a_gpt2_w4.json", "results_e4a_kv_pointer_gpt2.json"]:
        fp = os.path.join(res_dir, fn)
        if not os.path.exists(fp):
            continue
        d = json.load(open(fp, encoding="utf-8"))
        print(f"  --- {fn} ---")
        if "models" in d:
            for mn, s in d["models"].items():
                if isinstance(s.get("prose_ppl"), dict):
                    ppl = s["prose_ppl"]["median"]
                    ds = " ".join(f"{k}={s['sva_by_depth'][k]['median']:.3f}" for k in ["D0", "D1", "D2", "D3", "D4", "D5"])
                    ptr = f" | PtrS0={s['ood_d4_ptr_s0']['median']:.3f}" if "ood_d4_ptr_s0" in s else ""
                    print(f"    {mn:25s} ({s['trainable_params']:6d}p) | ProsePPL={ppl:6.1f} | {ds}{ptr}")
                else:
                    ds = " ".join(f"{k}={s['sva_by_depth'][k]:.3f}" for k in ["D0", "D1", "D2", "D3", "D4", "D5"])
                    print(f"    {mn:25s} (frozen ) | ProsePPL={s['prose_ppl']:6.1f} | {ds}")
        else:
            ppl = d["prose_ppl"]["median"]
            ds = " ".join(f"{k}={d['sva_by_depth'][k]['median']:.3f}" for k in ["D0", "D1", "D2", "D3", "D4", "D5"])
            print(f"    {'kv_pointer_rb_ptm':25s} ({d['trainable_params']:6d}p) | ProsePPL={ppl:6.1f} | {ds} | PtrS0={d['ood_d4_ptr_s0']['median']:.3f}")

    # E4b (Real Python 3.12)
    fp = os.path.join(res_dir, "results_e4b_real_python.json")
    if os.path.exists(fp):
        d = json.load(open(fp, encoding="utf-8"))
        print(f"\n==================== E4b (REAL PYTHON 3.12 STDLIB CODE, {d['dataset_stats']}) ====================")
        for m, s in d["models"].items():
            print(
                f"  {m:16s} ({s['params']:6d}p) | "
                f"ID: PPL={s['id_ppl']['median']:5.2f}, Close={s['id_close_acc']['median']:.3f}, Macro={s['id_macro_acc']['median']:.3f}, NonP={s['id_nonparen_acc']['median']:.3f} | "
                f"OOD: PPL={s['ood_ppl']['median']:5.2f} ({s['ood_ppl']['mean']:.2f}+/-{s['ood_ppl']['std']:.2f}), Close={s['ood_close_acc']['median']:.3f}, Macro={s['ood_macro_acc']['median']:.3f}, NonP={s['ood_nonparen_acc']['median']:.3f}"
            )

    # E5
    fp = os.path.join(res_dir, "results_e5_chomsky_csl.json")
    if os.path.exists(fp):
        d = json.load(open(fp, encoding="utf-8"))
        print("\n==================== E5 (EXTENDED CSL: anbncn, triple_copy, pal_then_copy) ====================")
        for task, ms in d["tasks"].items():
            print(f"\n  Task: {task}")
            for m, s in ms.items():
                print(
                    f"    {m:16s} ({s['params']:6d}p) | "
                    f"ID={s['id_kl']['median']:.4f} | Near={s['ood_near_kl']['median']:.4f} | "
                    f"Far={s['ood_far_kl']['median']:.4f} ({s['ood_far_kl']['mean']:.4f}+/-{s['ood_far_kl']['std']:.4f}, min={s['ood_far_kl']['min']:.4f})"
                )

    # E6
    fp = os.path.join(res_dir, "results_e6_triton_kernel.json")
    if os.path.exists(fp):
        d = json.load(open(fp, encoding="utf-8"))
        print("\n==================== E6 (CUSTOM TRITON 3.3 FUSED CUDA KERNEL) ====================")
        print("  Numerical Equivalence:", d["numerical_equivalence"])
        for m, row in d["latency_ms"].items():
            print(f"  {m:22s}: " + ", ".join(f"{k}={v}ms" for k, v in row.items()))


if __name__ == "__main__":
    main()
