"""
Publication-grade 300-DPI figure generation for Phase-4 A100-80GB Supplemental Suite (Exp 4A, 4B, 4C, 4D):
  - fig_a100_3_sparse_kv_ruler4k_systems.png
      (a) RULER-2Key & 4Key on Frozen Qwen2.5-3B (L=128..4096, 32x OOD, Equal KV=84 vs H2O/SnapKV/Quest)
      (b) RULER-2Key & 4Key on Frozen Meta-Llama-3.1-8B (L=128..4096, 32x OOD, Equal KV=84 vs H2O/SnapKV/Quest)
      (c) Real A100-80GB Peak VRAM Delta (MB) & KV-Cache Scaling (L=256..8192, O(1) Streaming vs Full-Prefill)
      (d) Real A100-80GB Prefill + 32-Tok Decode Wall-Clock Latency (ms, L=256..8192)
  - fig_a100_4_blimp6_whitebox_qscaling_e5xl.png
      (a) Full 6-Task Official BLiMP Zero-Shot Suite (1,800 Pairs) under Equal KV=9 on Meta-Llama-3.1-8B
      (b) White-Box Learned Action Policy P(PUSH/POP/NOOP) by English Syntactic Role on Frozen Llama-3.1-8B
      (c) Finite Control-State Scaling Ablation |Q| in {4, 8, 16, 32} (SymBreak vs Vanilla Study 2A)
      (d) Exp 4D Beyond-CFL Audit: 250x-360x Over-Parameterized Baselines vs 2,285-Param SymBreak RB-PTM
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9.4,
    "axes.titlesize": 10.3,
    "axes.labelsize": 9.2,
    "legend.fontsize": 7.1,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.2,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _get_em_series(task_obj: dict, method: str, Ls: list) -> list:
    m = task_obj[method]
    vals = []
    for L in Ls:
        lk = f"L{L}"
        if "by_L" in m:
            vals.append(m["by_L"][lk]["em"]["median"] * 100.0)
        else:
            vals.append(m[lk]["em"] * 100.0)
    return vals


def plot_fig3_ruler4k_systems(res_dir: str, fig_dir: str):
    p4a = os.path.join(res_dir, "results_a100_exp4a_sparse_kv_ruler4k.json")
    p4c = os.path.join(res_dir, "results_a100_exp4c_sys.json")
    if not (os.path.exists(p4a) and os.path.exists(p4c)):
        print("[Skip fig_a100_3] Missing Exp 4A or 4C-sys JSON")
        return

    d4a = json.load(open(p4a, encoding="utf-8"))
    d4c = json.load(open(p4c, encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.8))
    Ls = d4a["meta"]["lengths"]

    # Panels (a) and (b): RULER-2Key & RULER-4Key (Equal KV=84) on Qwen2.5-3B and Meta-Llama-3.1-8B
    panel_specs = [
        (axes[0, 0], "qwen25_3b", "ruler_2key", "(a) Exp 4A: Qwen2.5-3B RULER-2Key (Equal KV=84, 32x OOD)"),
        (axes[0, 1], "llama31_8b", "ruler_4key", "(b) Exp 4A: Llama-3.1-8B RULER-4Key (Equal KV=84, 32x OOD)"),
    ]
    curves = [
        ("full_attn", "Full-Attn (100% KV Ceiling)", "#4C72B0", ":", "D", 1.6),
        ("streaming_equal_kv", "StreamingLLM (S=4,W=80=84)", "#937860", "--", "s", 1.7),
        ("h2o", "H2O (NeurIPS'23, KV=84)", "#DD8452", "-.", "^", 1.8),
        ("snapkv", "SnapKV (NeurIPS'24, KV=84)", "#55A868", "-.", "v", 1.8),
        ("quest", "Quest (ICML'24, KV=84)", "#8172B3", "--", "P", 1.8),
        ("kv_ptr_nms_streaming", "KV-Ptr+NMS (Ours, O(1) Stream)", "#C44E52", "-", "o", 2.3),
        ("kv_ptr_qmatch_streaming", "KV-Ptr+QMatch (Ours, O(1) Stream)", "#8C1515", "-", "*", 2.8),
    ]
    for ax, mk, tk, title in panel_specs:
        if mk not in d4a["models"] or tk not in d4a["models"][mk]["tasks"]:
            continue
        tobj = d4a["models"][mk]["tasks"][tk]
        for ck, clbl, ccol, cls, cmk, clw in curves:
            if ck in tobj:
                ys = _get_em_series(tobj, ck, Ls)
                ax.plot(Ls, ys, label=clbl, color=ccol, ls=cls, marker=cmk, lw=clw, markersize=(6.8 if cmk == "*" else 5.2))
        ax.axvline(128, color="gray", ls=":", alpha=0.65)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ls)
        ax.set_xticklabels([f"{L}\n({L//128}x)" for L in Ls])
        ax.set_ylim(-6, 114)
        ax.set_xlabel("Real WikiText-103 Haystack Length (Train ONLY L=128)")
        ax.set_ylabel("Exact-Match 5-Digit Passkey Accuracy (%)")
        ax.set_title(title, fontweight="bold")
        ax.legend(fontsize=6.5, loc="lower right", bbox_to_anchor=(0.99, 0.08), framealpha=0.94, ncol=2)

    # Panel (c): Real A100 Peak VRAM Delta (MB) across L=256..8192
    sys_d = d4c["exp4c1_systems_llama8b"]
    sLs = d4c["meta"]["lengths"]
    s_methods = [
        ("full_attn_sdpa", "Full-Attn (SDPA)", "#4C72B0", ":", "D", 2.0),
        ("h2o_84", "H2O (Full-Prefill -> 84)", "#DD8452", "-.", "^", 1.9),
        ("snapkv_84", "SnapKV (Full-Prefill -> 84)", "#55A868", "-.", "v", 1.9),
        ("quest_84", "Quest (Full-KV + Pages)", "#8172B3", "--", "P", 1.9),
        ("streaming_equal_kv", "StreamingLLM (O(1) Stream)", "#937860", "--", "s", 1.8),
        ("kv_ptr_streaming_84", "KV-Ptr (Ours, O(1) Stream)", "#8C1515", "-", "o", 2.7),
    ]

    ax = axes[1, 0]
    for sm, slbl, scol, sls, smk, slw in s_methods:
        ys = [sys_d[f"L{L}"][sm]["peak_vram_delta_mb"] for L in sLs]
        ax.plot(sLs, ys, label=slbl, color=scol, ls=sls, marker=smk, lw=slw)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sLs)
    ax.set_xticklabels([f"{L}" for L in sLs])
    ax.set_xlabel("Prompt Length L on Meta-Llama-3.1-8B (BF16, A100-80GB)")
    ax.set_ylabel("Peak Active VRAM Delta Above Weights (MB, Log)")
    ax.set_title("(c) Exp 4C-1: True O(1) Peak Memory vs. Full-Prefill Baselines", fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper left", framealpha=0.92)

    # Panel (d): Real A100 Total Wall-Clock Latency (Prefill + 32-Tok Decode, ms)
    ax = axes[1, 1]
    for sm, slbl, scol, sls, smk, slw in s_methods:
        ys = [sys_d[f"L{L}"][sm]["total_ms"] for L in sLs]
        ax.plot(sLs, ys, label=slbl, color=scol, ls=sls, marker=smk, lw=slw)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sLs)
    ax.set_xticklabels([f"{L}" for L in sLs])
    ax.set_xlabel("Prompt Length L on Meta-Llama-3.1-8B (Prefill + 32-Tok Decode)")
    ax.set_ylabel("Wall-Clock Latency (ms, Log, Lower = Better)")
    ax.set_title("(d) Exp 4C-1: Real A100 Latency Scaling (L=256..8192)", fontweight="bold")
    ax.legend(fontsize=7.0, loc="upper left", framealpha=0.92)

    plt.tight_layout(h_pad=2.2, w_pad=1.8)
    out = os.path.join(fig_dir, "fig_a100_3_sparse_kv_ruler4k_systems.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_fig4_blimp6_whitebox_q_e5xl(res_dir: str, fig_dir: str):
    p4b = os.path.join(res_dir, "results_a100_exp4b_blimp6_whitebox.json")
    p4cq = os.path.join(res_dir, "results_a100_exp4c_qscaling.json")
    p4d = os.path.join(res_dir, "results_a100_exp4d_scaled_e5.json")
    if not (os.path.exists(p4b) and os.path.exists(p4cq) and os.path.exists(p4d)):
        print("[Skip fig_a100_4] Missing Exp 4B, 4C-Q, or 4D JSON")
        return

    d4b = json.load(open(p4b, encoding="utf-8"))
    d4cq = json.load(open(p4cq, encoding="utf-8"))
    d4d = json.load(open(p4d, encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.8))

    # Panel (a): Full 6-Task Official BLiMP Zero-Shot on Meta-Llama-3.1-8B (Equal KV=9)
    ax = axes[0, 0]
    ll_m = d4b["models"]["llama31_8b"]["methods"]
    tasks_short = [
        ("distractor_agreement_relational_noun", "Rel-Noun"),
        ("distractor_agreement_relative_clause", "Rel-Clause"),
        ("regular_plural_subject_verb_agreement_2", "Reg-SVA"),
        ("irregular_plural_subject_verb_agreement_2", "Irreg-SVA"),
        ("anaphor_number_agreement", "Anaph-Num"),
        ("anaphor_gender_agreement", "Anaph-Gen"),
    ]
    m_specs = [
        ("full", "Full-Attn", "#4C72B0"),
        ("swa_w4", "SWA-W4 (5)", "#B5A18E"),
        ("swa_w8", "SWA-W8 (9)", "#937860"),
        ("h2o", "H2O (9)", "#DD8452"),
        ("snapkv", "SnapKV (9)", "#55A868"),
        ("kv_ptr_h4", "KV-Ptr H=4 (9)", "#8C1515"),
    ]
    x = np.arange(len(tasks_short))
    w = 0.135
    for mi, (mk, ml, mc) in enumerate(m_specs):
        vals = []
        for tk, _ in tasks_short:
            v = ll_m[mk]["blimp_6tasks"][tk]
            vals.append((v["median"] if isinstance(v, dict) else v) * 100.0)
        off = (mi - 2.5) * w
        ax.bar(x + off, vals, w, color=mc, alpha=0.92, label=ml)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in tasks_short], fontsize=8.0)
    ax.set_ylim(45, 105)
    ax.set_ylabel("Official BLiMP Zero-Shot Accuracy (%)")
    ax.set_title("(a) Exp 4B: All 6 BLiMP Tasks on Llama-3.1-8B (Equal KV=9)", fontweight="bold")
    ax.legend(fontsize=6.8, loc="lower left", ncol=3, framealpha=0.92)

    # Panel (b): White-Box Action Policy P(PUSH/POP/NOOP) by Syntactic Role on Frozen Llama-3.1-8B
    ax = axes[0, 1]
    wb = d4b["models"]["llama31_8b"]["whitebox_seed0"]["syntactic_role_summary"]
    role_order = [r for r in ["BOS", "Det_Init", "Head_Subj", "Prep", "Det_PP", "Distractor_Noun", "Main_Verb"] if r in wb]
    role_lbls = [r.replace("_", "\n") for r in role_order]
    xr = np.arange(len(role_order))
    p_push = [wb[r]["p_push"] for r in role_order]
    p_pop = [wb[r]["p_pop"] for r in role_order]
    p_noop = [wb[r]["p_noop"] for r in role_order]
    ax.bar(xr, p_push, 0.56, color="#8C1515", alpha=0.92, label="P(PUSH) [Retain KV Slot]")
    ax.bar(xr, p_pop, 0.56, bottom=p_push, color="#DD8452", alpha=0.90, label="P(POP) [Evict Slot]")
    ax.bar(xr, p_noop, 0.56, bottom=np.array(p_push) + np.array(p_pop), color="#4C72B0", alpha=0.82, label="P(NOOP) [Skip Token]")
    for i, pp in enumerate(p_push):
        if pp >= 0.12:
            ax.text(i, pp / 2.0, f"{pp*100:.0f}%", ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
    ax.set_xticks(xr)
    ax.set_xticklabels(role_lbls, fontsize=7.8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Learned Discrete Automaton Action Probability")
    ax.set_title("(b) Exp 4B: White-Box Action Policy on Frozen Llama-3.1-8B", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right", ncol=3, framealpha=0.92)

    # Panel (c): Control-State Scaling Ablation |Q| in {4, 8, 16, 32} on ambig_mix
    ax = axes[1, 0]
    q_obj = d4cq["exp4c2_q_state_scaling"]
    qs = d4cq["meta"]["q_list"]
    for i, q in enumerate(qs):
        qk = f"Q{q}"
        ys = [r["ood_far_kl"] for r in q_obj[qk]["runs"]]
        med = q_obj[qk]["ood_far_kl"]["median"]
        rate = q_obj[qk]["dual_mode_rate"] * 100.0
        n_ok = sum(1 for r in q_obj[qk]["runs"] if r["dual_mode_solved"])
        ax.bar(i, med, width=0.50, color="#8C1515" if rate >= 80 else "#DD8452", alpha=0.28, edgecolor="#333333", lw=1.1)
        rng = np.random.RandomState(77 + i)
        dy = [y for y in ys if y < 0.25]
        sy = [y for y in ys if y >= 0.25]
        if dy:
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(dy)), dy, s=46, color="#55A868", edgecolor="black", lw=0.6, zorder=5, label=("Dual (<0.25)" if i == 1 else None))
        if sy:
            ax.scatter(i + rng.uniform(-0.14, 0.14, len(sy)), sy, s=46, color="#DD8452", marker="s", edgecolor="black", lw=0.6, zorder=5, label=("Single-Mode" if i == 0 else None))
        ax.text(i, max(ys) + 0.035, f"Med {med:.3f}\n{rate:.0f}% ({n_ok}/{len(ys)})", ha="center", va="bottom", fontsize=7.4, fontweight=("bold" if rate >= 80 else "normal"))
    ax.axhline(0.25, color="#55A868", ls="--", lw=1.2, alpha=0.75)
    ax.set_xticks(range(len(qs)))
    ax.set_xticklabels([f"|Q|={q}\n({q_obj[f'Q{q}']['params']:,}p)" for q in qs], fontsize=7.8)
    ax.set_ylim(0, max(0.70, max(max(r["ood_far_kl"] for r in q_obj[f"Q{q}"]["runs"]) for q in qs) + 0.16))
    ax.set_ylabel("Ambig-Mix OOD-Far (L<=76) Exact KL (Lower = Better)")
    ax.set_title("(c) Exp 4C-2: State-Count Scaling |Q| with SymBreak+Ent", fontweight="bold")
    ax.legend(fontsize=7.3, loc="upper right")

    # Panel (d): Exp 4D Over-Parameterized 250x Baselines vs 2,285-Param SymBreak RB-PTM on E5 Beyond-CFL
    ax = axes[1, 1]
    e5_tasks = [("anbncn", "a^n b^n c^n\n(CSL)"), ("triple_copy", "w w w\n(3-Pass Copy)"), ("pal_then_copy", "w w^R w\n(LIFO->FIFO)")]
    e5_models = [
        ("rope_tf_xl", "RoPE-TF XL (826K)", "#4C72B0"),
        ("looped_tf_12loops_xl", "Looped-12L XL (466K)", "#DD8452"),
        ("gated_deltanet_xl", "DeltaNet XL (837K)", "#55A868"),
        ("rb_ptm_symbreak", "SymBreak RB-PTM (2.3K!)", "#8C1515"),
    ]
    xe = np.arange(len(e5_tasks))
    we = 0.19
    for mi, (mk, ml, mc) in enumerate(e5_models):
        vals = [d4d["tasks"][tk][mk]["ood_far_kl"]["median"] for tk, _ in e5_tasks]
        off = (mi - 1.5) * we
        ax.bar(xe + off, vals, we, color=mc, alpha=0.92, label=ml)
        for ti, val in enumerate(vals):
            ax.text(ti + off, val + 0.04, f"{val:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight=("bold" if mk == "rb_ptm_symbreak" else "normal"), color=("#8C1515" if mk == "rb_ptm_symbreak" else "#222222"))
    ax.set_xticks(xe)
    ax.set_xticklabels([lbl for _, lbl in e5_tasks], fontsize=8.4)
    ax.set_ylim(0, max(d4d["tasks"][tk][mk]["ood_far_kl"]["median"] for tk, _ in e5_tasks for mk, _, _ in e5_models) * 1.24)
    ax.set_ylabel("OOD-Far (L<=96) Exact Bayesian KL (Lower = Better)")
    ax.set_title("(d) Exp 4D: 250x-360x Larger Baselines vs. 2.3K SymBreak RB-PTM", fontweight="bold")
    ax.legend(fontsize=7.1, loc="upper left", framealpha=0.92)

    plt.tight_layout(h_pad=2.2, w_pad=1.8)
    out = os.path.join(fig_dir, "fig_a100_4_blimp6_whitebox_qscaling_e5xl.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    res_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    fig_dir = os.path.join(res_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plot_fig3_ruler4k_systems(res_dir, fig_dir)
    plot_fig4_blimp6_whitebox_q_e5xl(res_dir, fig_dir)
