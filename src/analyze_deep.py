"""Full statistical summary & verification script for Deep Studies 1, 2, 3A, 3B, 3C."""

import json
import os
import sys


def main():
    res_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "results")

    p1 = os.path.join(res_dir, "results_deep1_chomsky.json")
    if os.path.exists(p1):
        d1 = json.load(open(p1, encoding="utf-8"))
        print("==================== DEEP STUDY 1 (4 TASKS x 6 MODELS x 5 SEEDS) ====================")
        for task in ["unmarked_pal", "unmarked_copy", "ambig_mix", "cross_serial_nl"]:
            if task not in d1["tasks"]:
                continue
            ms = d1["tasks"][task]
            first_m = next(iter(ms.values()))
            print(f"\nTask: {task} (True H: ID={first_m['true_id_H']:.4f}, Near={first_m['true_ood_near_H']:.4f}, Far={first_m['true_ood_far_H']:.4f})")
            for m in ["rope_transformer", "coconut_tf", "gated_deltanet", "soft_tape_rnn", "nd_stack_rnn", "rb_ptm_merged"]:
                if m not in ms:
                    continue
                s = ms[m]
                print(
                    f"  {m:16s} ({s['params']:6d}p) | "
                    f"ID={s['id_kl']['median']:.4f} ({s['id_kl']['mean']:.4f}+/-{s['id_kl']['std']:.4f}) | "
                    f"Near={s['ood_near_kl']['median']:.4f} ({s['ood_near_kl']['mean']:.4f}+/-{s['ood_near_kl']['std']:.4f}) | "
                    f"Far={s['ood_far_kl']['median']:.4f} ({s['ood_far_kl']['mean']:.4f}+/-{s['ood_far_kl']['std']:.4f})"
                )
            if "rb_ptm_merged" in ms and "particle_scaling_summary" in ms["rb_ptm_merged"]:
                ps = ms["rb_ptm_merged"]["particle_scaling_summary"]
                b_str = " -> ".join([f"K={k}:{ps[str(k)]['beam_ood_near']['median']:.4f}" for k in [1, 2, 4, 8, 16, 32, 64]])
                s_str = " -> ".join([f"K={k}:{ps[str(k)]['smc_ood_near']['median']:.4f}" for k in [1, 4, 16, 64]])
                print(f"  [Scaling Beam OOD-Near] {b_str}")
                print(f"  [Scaling SMC  OOD-Near] {s_str}")

    p2 = os.path.join(res_dir, "results_deep2_ablations.json")
    if os.path.exists(p2):
        d2 = json.load(open(p2, encoding="utf-8"))
        print("\n==================== DEEP STUDY 2 (ABLATIONS / LATENCY / L=160 / TRACE) ====================")
        for k, s in d2.get("ablations_2a", {}).items():
            print(f"  [2A] {k:20s} ({s['params']:4d}p) | ID={s['id_kl']['median']:.4f} | OOD={s['ood_kl']['median']:.4f} ({s['ood_kl']['mean']:.4f}+/-{s['ood_kl']['std']:.4f}) | DualRate={s['dual_mode_rate']*100:.0f}%")
        print("\n  [2B Latency ms / batch16]:")
        for m, row in d2.get("latency_2b", {}).items():
            print(f"    {m:18s}: " + ", ".join(f"{k}={v:.2f}ms" for k, v in row.items()))
        print("\n  [2C Extreme OOD L<=160]:")
        for task, ms in d2.get("extreme_ood_2c", {}).items():
            for m, s in ms.items():
                print(f"    {task:14s} {m:16s} | Med={s['median']:.4f} ({s['mean']:.4f}+/-{s['std']:.4f}, min={s['min']:.4f}, max={s['max']:.4f})")
        mech = d2.get("mechanistics_2d", {})
        if mech:
            print("\n  [2D State Copy Gates]:")
            for st in mech.get("state_table", []):
                g = st["nonblank_gates"]
                print(f"    q={st['q']}: copy_tape={g['copy_tape']:.3f}, copy_prev={g['copy_prev']:.3f}, vocab={g['vocab_prior']:.3f} | EOS_nb={st['nonblank_eos_prob']:.3f}, EOS_b={st['blank_eos_prob']:.3f}")

    for label, fn in [
        ("STUDY 3A (SynSem)", "results_d3_synsem.json"),
        ("STUDY 3A (Garden-Path)", "results_d3_gp.json"),
        ("STUDY 3B (Strict W=1 SynSem)", "results_d3b_synsem.json"),
        ("STUDY 3B (Strict W=1 GP)", "results_d3b_gp.json"),
        ("STUDY 3C (Warmup Oracle)", "results_deep3c_oracle_warmup.json"),
    ]:
        fp = os.path.join(res_dir, fn)
        if not os.path.exists(fp):
            continue
        d = json.load(open(fp, encoding="utf-8"))
        print(f"\n==================== {label} ====================")
        for bm, models in d.get("benchmarks", {}).items():
            if "by_depth" in models:
                models = {"oracle_rb_ptm": models}
            for m, s in models.items():
                bd = s["by_depth"]
                d_str = " | ".join(
                    f"{dk}:PPL={bd[dk]['ppl']['median']:.1f},Agr={bd[dk]['agree_acc']['median']:.2f},Q={bd[dk]['quad_acc']['median']:.2f}"
                    for dk in sorted(bd.keys())
                )
                extra = ""
                if "ood_ptr_s0_prob" in s:
                    extra = f" | PtrS0={s['ood_ptr_s0_prob']['median']:.2f} Flip={s['causal_surgery']['flip_rate']['median']:.2f} SemKeep={s['causal_surgery']['sem_keep']['median']:.2f}"
                print(f"  [{bm:11s}] {m:16s} ({s['params']:6d}p) EmitR={s['emit_eff_rank']['median']:4.1f} | {d_str}{extra}")


if __name__ == "__main__":
    main()
