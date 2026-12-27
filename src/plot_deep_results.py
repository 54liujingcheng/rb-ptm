"""
Publication-grade figure generation and full statistical summary script
for the Deep RB-PTM Research Suite (Deep Studies 1, 2, and 3).
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

MODEL_COLORS = {
    "rope_transformer": "#4C72B0",
    "coconut_tf": "#64B5CD",
    "gated_deltanet": "#DD8452",
    "soft_tape_rnn": "#55A868",
    "nd_stack_rnn": "#8172B3",
    "rb_ptm_merged": "#8C1515",
    "rb_ptm_k16": "#8C1515",
    "oracle_rb_ptm": "#8C1515",
}

MODEL_SHORT = {
    "rope_transformer": "RoPE-TF\n(157K)",
    "coconut_tf": "Coconut\n(118K)",
    "gated_deltanet": "DeltaNet\n(96K)",
    "soft_tape_rnn": "Soft-Tape\n(119K)",
    "nd_stack_rnn": "ND-Stack\nO(T^3)",
    "rb_ptm_merged": "RB-PTM\n(2.3K)",
}

MODEL_LINE = {
    "rope_transformer": "RoPE-TF",
    "coconut_tf": "Coconut-TF",
    "gated_deltanet": "Gated-DeltaNet",
    "soft_tape_rnn": "Soft-Tape-RNN",
    "nd_stack_rnn": "ND-Stack-RNN O(T^3)",
    "rb_ptm_merged": "RB-PTM (Ours, 2.3K)",
    "rb_ptm_k16": "RB-PTM (K=16, O(KT))",
    "oracle_rb_ptm": "Oracle-RB-PTM (Ours)",
}

TASK_TITLES = {
    "unmarked_pal": "Task 1: Unmarked Palindrome\n(w w^R, CFL)",
    "unmarked_copy": "Task 2: Unmarked Copy\n(w w, CSL — Beyond CFL)",
    "ambig_mix": "Task 3: Ambiguous Mix\n(0.5 w w^R + 0.5 w w, CSL)",
    "cross_serial_nl": "Task 4: Cross-Serial NL\n(u v u v, MCSL Shieber '85)",
}


def plot_deep1(path: str, fig_dir: str):
    if not os.path.exists(path):
        print(f"[Skip] Missing {path}")
        return
    d = json.load(open(path, "r", encoding="utf-8"))
    tasks = d["tasks"]
    task_order = [t for t in ["unmarked_pal", "unmarked_copy", "ambig_mix", "cross_serial_nl"] if t in tasks]
    model_order = ["rope_transformer", "coconut_tf", "gated_deltanet", "soft_tape_rnn", "nd_stack_rnn", "rb_ptm_merged"]

    fig, axes = plt.subplots(2, len(task_order), figsize=(4.7 * len(task_order), 8.6))
    if len(task_order) == 1:
        axes = axes[:, None]

    # Top row: OOD-Near (L<=48) & OOD-Far (L<=76) exact KL comparison
    for col_i, task in enumerate(task_order):
        ax = axes[0, col_i]
        avail = [m for m in model_order if m in tasks[task]]
        x = np.arange(len(avail))
        w = 0.37

        near_med = [tasks[task][m]["ood_near_kl"]["median"] for m in avail]
        near_lo = [max(tasks[task][m]["ood_near_kl"]["median"] - max(tasks[task][m]["ood_near_kl"]["median"] - tasks[task][m]["ood_near_kl"]["iqr"] / 2.0, tasks[task][m]["ood_near_kl"]["min"]), 0.0) for m in avail]
        near_hi = [max(min(tasks[task][m]["ood_near_kl"]["median"] + tasks[task][m]["ood_near_kl"]["iqr"] / 2.0, tasks[task][m]["ood_near_kl"]["max"]) - tasks[task][m]["ood_near_kl"]["median"], 0.0) for m in avail]
        far_med = [tasks[task][m]["ood_far_kl"]["median"] for m in avail]
        far_lo = [max(tasks[task][m]["ood_far_kl"]["median"] - max(tasks[task][m]["ood_far_kl"]["median"] - tasks[task][m]["ood_far_kl"]["iqr"] / 2.0, tasks[task][m]["ood_far_kl"]["min"]), 0.0) for m in avail]
        far_hi = [max(min(tasks[task][m]["ood_far_kl"]["median"] + tasks[task][m]["ood_far_kl"]["iqr"] / 2.0, tasks[task][m]["ood_far_kl"]["max"]) - tasks[task][m]["ood_far_kl"]["median"], 0.0) for m in avail]

        b1 = ax.bar(x - w / 2, near_med, w, yerr=[near_lo, near_hi], capsize=2.5,
                    color="#4C72B0", alpha=0.88, label="OOD-Near (L<=48)")
        b2 = ax.bar(x + w / 2, far_med, w, yerr=[far_lo, far_hi], capsize=2.5,
                    color="#8C1515", alpha=0.90, label="OOD-Far (L<=76)")

        # Highlight RB-PTM value directly on top of bars
        if "rb_ptm_merged" in avail:
            idx_rb = avail.index("rb_ptm_merged")
            ax.text(idx_rb - w / 2, near_med[idx_rb] + near_hi[idx_rb] + 0.03,
                    f"{near_med[idx_rb]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#2B4C7E")
            ax.text(idx_rb + w / 2, far_med[idx_rb] + far_hi[idx_rb] + 0.03,
                    f"{far_med[idx_rb]:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#8C1515")

        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in avail], fontsize=7.6, rotation=18, ha="right")
        ymax = max(max(v + h for v, h in zip(near_med, near_hi)), max(v + h for v, h in zip(far_med, far_hi))) * 1.18
        ax.set_ylim(0, max(ymax, 0.4))
        ax.set_title(TASK_TITLES.get(task, task), fontweight="bold")
        if col_i == 0:
            ax.set_ylabel("Exact Token KL Divergence\n(Median +/- IQR/2, Lower = Better)")
            ax.legend(loc="upper left", fontsize=7.8)

    # Bottom row: Test-Time Particle Scaling K in {1..64} (Zero Retraining!)
    ks = [1, 2, 4, 8, 16, 32, 64]
    ks_smc = [1, 4, 16, 64]
    for col_i, task in enumerate(task_order):
        ax = axes[1, col_i]
        t_res = tasks[task]
        if "rb_ptm_merged" in t_res and "particle_scaling_summary" in t_res["rb_ptm_merged"]:
            ps = t_res["rb_ptm_merged"]["particle_scaling_summary"]
            b_med = [ps[str(k)]["beam_ood_near"]["median"] for k in ks]
            b_q25 = [max(ps[str(k)]["beam_ood_near"]["median"] - ps[str(k)]["beam_ood_near"]["iqr"] / 2.0, ps[str(k)]["beam_ood_near"]["min"]) for k in ks]
            b_q75 = [min(ps[str(k)]["beam_ood_near"]["median"] + ps[str(k)]["beam_ood_near"]["iqr"] / 2.0, ps[str(k)]["beam_ood_near"]["max"]) for k in ks]
            ax.plot(ks, b_med, marker="o", linewidth=2.4, color="#8C1515", label="RB-PTM Beam (Med)")
            ax.fill_between(ks, b_q25, b_q75, color="#8C1515", alpha=0.16)

            s_med = [ps[str(k)]["smc_ood_near"]["median"] for k in ks_smc if ps[str(k)]["smc_ood_near"]]
            if len(s_med) == len(ks_smc):
                ax.plot(ks_smc, s_med, marker="s", linestyle="--", linewidth=1.8, color="#D95F02", label="RB-PTM Stoch-SMC")

        # Horizontal reference lines for strongest baselines on OOD-Near
        for ref_m, ls in [("nd_stack_rnn", "-."), ("gated_deltanet", "--"), ("rope_transformer", ":")]:
            if ref_m in t_res:
                v = t_res[ref_m]["ood_near_kl"]["median"]
                ax.axhline(v, color=MODEL_COLORS[ref_m], linestyle=ls, linewidth=1.6, alpha=0.85, label=MODEL_LINE[ref_m])

        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlabel("Test-Time Particles K (Zero Retraining)")
        if col_i == 0:
            ax.set_ylabel("OOD-Near Exact KL Divergence")
        ax.set_title(f"Test-Time Scaling ({task.replace('_', ' ')})")
        ax.legend(fontsize=7.2, loc="best")

    plt.tight_layout(h_pad=2.0, w_pad=1.4)
    out = os.path.join(fig_dir, "fig_deep1_chomsky_4tasks.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_deep2(path: str, fig_dir: str):
    if not os.path.exists(path):
        print(f"[Skip] Missing {path}")
        return
    d = json.load(open(path, "r", encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 9.6))

    # Panel (a): 2A Ablations on ambig_mix
    ax = axes[0, 0]
    ab = d.get("ablations_2a", {})
    ab_order = [
        ("Q8_no_merge", "No-Merge\n(|Q|=8)"),
        ("Q8_merged_no_noise", "Merged\nNo-Gumbel"),
        ("Q8_Ktrain4", "Merged\nK_tr=4"),
        ("Q4_merged", "Merged\n|Q|=4"),
        ("Q8_merged_full", "Full RB-PTM\n(|Q|=8)"),
        ("Q16_merged", "Merged\n|Q|=16"),
    ]
    avail_ab = [(k, lbl) for (k, lbl) in ab_order if k in ab]
    x = np.arange(len(avail_ab))
    meds = [ab[k]["ood_kl"]["median"] for (k, _) in avail_ab]
    iqrs = [ab[k]["ood_kl"]["iqr"] / 2.0 for (k, _) in avail_ab]
    rates = [ab[k]["dual_mode_rate"] * 100.0 for (k, _) in avail_ab]
    cols = ["#C44E52" if k == "Q8_no_merge" else ("#8C1515" if k == "Q8_merged_full" else "#4C72B0") for (k, _) in avail_ab]

    bars = ax.bar(x, meds, width=0.58, yerr=iqrs, capsize=3, color=cols, alpha=0.9)
    for i, (m_v, e_v, rt) in enumerate(zip(meds, iqrs, rates)):
        ax.text(i, m_v + e_v + 0.02, f"{m_v:.3f}\n({rt:.0f}% dual)", ha="center", va="bottom", fontsize=7.6)
    ax.axhline(0.25, color="#55A868", linestyle="--", linewidth=1.3, alpha=0.8, label="Dual-Mode Solved (<0.25)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for (_, lbl) in avail_ab], fontsize=8.2)
    ax.set_ylim(0, max(m + e for m, e in zip(meds, iqrs)) + 0.18)
    ax.set_ylabel("Ambig-Mix OOD Exact KL (Median +/- IQR/2)")
    ax.set_title("(a) Ablations on Ambiguous Mix (State Merging, Gumbel, |Q|, K_train)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8)

    # Panel (b): 2B Wall-Clock Latency Scaling O(KT) vs O(T^3)
    ax = axes[0, 1]
    lat = d.get("latency_2b", {})
    Ls = [16, 32, 64, 128, 256]
    for m_name, mk in [("nd_stack_rnn", "^"), ("rb_ptm_k16", "o"), ("gated_deltanet", "s"), ("rope_transformer", "D")]:
        if m_name in lat:
            ys = [lat[m_name][f"L{L}"] for L in Ls]
            lw = 2.6 if m_name in ("nd_stack_rnn", "rb_ptm_k16") else 1.8
            ax.plot(Ls, ys, marker=mk, linewidth=lw, color=MODEL_COLORS[m_name], label=MODEL_LINE[m_name])
    if "nd_stack_rnn" in lat and "rb_ptm_k16" in lat:
        y_nd = lat["nd_stack_rnn"]["L256"]
        y_rb = lat["rb_ptm_k16"]["L256"]
        ratio = y_nd / max(y_rb, 1e-6)
        ax.annotate(
            f"O(T^3) blowup:\n{y_nd:.0f} ms ({ratio:.1f}x slower\nthan RB-PTM!)",
            xy=(256, y_nd), xytext=(42, 2400),
            arrowprops=dict(arrowstyle="->", color="#8172B3", lw=1.4),
            fontsize=8.1, fontweight="bold", color="#4B3B80",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F4F1FA", ec="#8172B3", alpha=0.95),
        )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Ls)
    ax.set_xticklabels([str(L) for L in Ls])
    ax.set_xlabel("Sequence Length L (RTX 4090 D, Batch = 16)")
    ax.set_ylabel("Forward Latency (ms, Log Scale)")
    ax.set_title("(b) Wall-Clock Complexity Scaling: O(KT) vs O(T^3) Lang-DP", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8)

    # Panel (c): 2C Extreme Extrapolation Stress Test (L_train<=24 -> L_test<=160!)
    ax = axes[1, 0]
    ext = d.get("extreme_ood_2c", {})
    m_ext = ["rope_transformer", "gated_deltanet", "soft_tape_rnn", "rb_ptm_merged"]
    x = np.arange(len(m_ext))
    w = 0.36
    if "unmarked_pal" in ext and "unmarked_copy" in ext:
        pal_v = [ext["unmarked_pal"][m]["median"] for m in m_ext]
        pal_lo = [max(ext["unmarked_pal"][m]["median"] - max(ext["unmarked_pal"][m]["median"] - ext["unmarked_pal"][m]["iqr"] / 2.0, ext["unmarked_pal"][m]["min"]), 0.0) for m in m_ext]
        pal_hi = [max(min(ext["unmarked_pal"][m]["median"] + ext["unmarked_pal"][m]["iqr"] / 2.0, ext["unmarked_pal"][m]["max"]) - ext["unmarked_pal"][m]["median"], 0.0) for m in m_ext]
        cpy_v = [ext["unmarked_copy"][m]["median"] for m in m_ext]
        cpy_lo = [max(ext["unmarked_copy"][m]["median"] - max(ext["unmarked_copy"][m]["median"] - ext["unmarked_copy"][m]["iqr"] / 2.0, ext["unmarked_copy"][m]["min"]), 0.0) for m in m_ext]
        cpy_hi = [max(min(ext["unmarked_copy"][m]["median"] + ext["unmarked_copy"][m]["iqr"] / 2.0, ext["unmarked_copy"][m]["max"]) - ext["unmarked_copy"][m]["median"], 0.0) for m in m_ext]
        ax.bar(x - w / 2, pal_v, w, yerr=[pal_lo, pal_hi], capsize=3, color="#4C72B0", alpha=0.88, label="Unmarked Pal (L<=160)")
        ax.bar(x + w / 2, cpy_v, w, yerr=[cpy_lo, cpy_hi], capsize=3, color="#8C1515", alpha=0.90, label="Unmarked Copy (L<=160)")
        for i, (pv, ph, cv, ch) in enumerate(zip(pal_v, pal_hi, cpy_v, cpy_hi)):
            lbl_p = f"{pv:.2f}\n(min {ext['unmarked_pal'][m_ext[i]]['min']:.2f})" if m_ext[i] == "rb_ptm_merged" else f"{pv:.2f}"
            lbl_c = f"{cv:.2f}\n(min {ext['unmarked_copy'][m_ext[i]]['min']:.2f})" if m_ext[i] == "rb_ptm_merged" else f"{cv:.2f}"
            ax.text(i - w / 2, pv + ph + 0.06, lbl_p, ha="center", va="bottom", fontsize=7.4, fontweight=("bold" if i == 3 else "normal"))
            ax.text(i + w / 2, cv + ch + 0.06, lbl_c, ha="center", va="bottom", fontsize=7.4, fontweight=("bold" if i == 3 else "normal"))
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT[m] for m in m_ext], fontsize=8.4)
        ax.set_ylim(0, max(max(v + h for v, h in zip(pal_v, pal_hi)), max(v + h for v, h in zip(cpy_v, cpy_hi))) + 0.65)
        ax.set_ylabel("Extreme OOD Exact Token KL (Median, IQR)")
        ax.set_title("(c) Extreme Extrapolation: Train L<=24 -> Test L<=160 (6.7x!)", fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)

    # Panel (d): 2D White-Box Particle Posterior Collapse & Read-Head Trajectory on Identical Prefix `abcd`
    ax = axes[1, 1]
    mech = d.get("mechanistics_2d", {})
    traces = mech.get("traces", {})
    if "pal_abcd_dcba" in traces and "copy_abcd_abcd" in traces:
        def extract_mode_posterior(tr_list):
            ts, w_write, w_verify, verify_rp = [], [], [], []
            for st in tr_list:
                t = st["t"]
                ws = np.array(st["weights"], dtype=float)
                ws = ws / max(ws.sum(), 1e-12)
                wps = np.array(st["wp"], dtype=int)
                rps = np.array(st["rp"], dtype=int)
                # Write-continue hypothesis: wp == t (or wp == t+1) & rp == 0
                # Verify hypothesis after midpoint (t >= 4): wp == 4 (halted writing at half-length 4!)
                ts.append(t)
                if t < 4:
                    w_write.append(float(ws.sum()))
                    w_verify.append(0.0)
                    verify_rp.append(np.nan)
                else:
                    is_ver = (wps == 4) & ((t == 4 and rps > 0) if False else ((rps > 0) | (t == 8) | (wps == 4)))
                    # Specifically distinguish write-continue (wp == t and t >= 5, OR (t==4 and rp==0)) vs verify (wp <= 4 and not write-continue)
                    if t == 4:
                        ver_m = (wps == 3) & (rps == 2)
                    else:
                        ver_m = (wps == 4)
                    w_v = float(ws[ver_m].sum())
                    w_verify.append(w_v)
                    w_write.append(float(1.0 - w_v))
                    if ver_m.any() and w_v > 0.005:
                        best_k = int(np.where(ver_m)[0][np.argmax(ws[ver_m])])
                        verify_rp.append(float(rps[best_k]))
                    else:
                        verify_rp.append(np.nan)
            return ts, w_write, w_verify, verify_rp

        ts_p, _, wv_p, rp_p = extract_mode_posterior(traces["pal_abcd_dcba"])
        ts_c, _, wv_c, rp_c = extract_mode_posterior(traces["copy_abcd_abcd"])

        l1, = ax.plot(ts_p, wv_p, marker="o", linewidth=2.5, color="#4C72B0", label="Pal `abcd|dcba`: Stack Verify Posterior P(wp=4)")
        l2, = ax.plot(ts_c, wv_c, marker="s", linewidth=2.5, color="#8C1515", label="Copy `abcd|abcd`: Queue Verify Posterior P(wp=4)")
        ax.axvline(4.0, color="gray", linestyle="-.", linewidth=1.3)
        ax.text(4.08, 0.52, "Midpoint\nSplit", fontsize=7.6, color="#555555")

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        l3, = ax2.plot(ts_p, rp_p, marker="^", linestyle="--", linewidth=1.9, color="#2B4C7E", alpha=0.85, label="Pal Read Head rp (LIFO: 2->1->0)")
        l4, = ax2.plot(ts_c, rp_c, marker="v", linestyle=":", linewidth=2.0, color="#C44E52", alpha=0.85, label="Copy Read Head rp (FIFO: 0->1->2->3)")
        ax2.set_ylabel("Winning Particle Read Head Position rp_t", color="#333333")
        ax2.set_ylim(-0.3, 3.6)
        ax2.set_yticks([0, 1, 2, 3])
        ax2.grid(False)

        ax.set_xticks(ts_p)
        tok_labels = ["BOS", "a", "b", "c", "d", "d/a", "c/b", "b/c", "a/d"]
        ax.set_xticklabels([f"t={t}\n({tok_labels[t]})" for t in ts_p], fontsize=7.6)
        ax.set_ylim(-0.04, 1.08)
        ax.set_ylabel("Bayesian Posterior Mass of Verify Mode")
        ax.set_title("(d) White-Box Bifurcation on Identical Prefix `abcd` (LIFO vs FIFO)", fontweight="bold")
        ax.legend(handles=[l1, l2, l3, l4], fontsize=7.1, loc="upper left")

    plt.tight_layout(h_pad=2.2, w_pad=1.8)
    out = os.path.join(fig_dir, "fig_deep2_ablations_scaling.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_deep3(path: str, fig_dir: str):
    if not os.path.exists(path):
        print(f"[Skip] Missing {path}")
        return
    res_dir = os.path.dirname(path)
    d = json.load(open(path, "r", encoding="utf-8"))
    bms = {k: dict(v) for k, v in d.get("benchmarks", {}).items()}

    # Optionally overlay Study 3B (Strict W=1) & Study 3C (Exact-Enum Warmup) if present!
    for fname, mkey in [
        ("results_d3b_synsem.json", "oracle_w1"),
        ("results_d3b_gp.json", "oracle_w1"),
        ("results_deep3c_oracle_warmup.json", "oracle_warmup"),
    ]:
        fp = os.path.join(res_dir, fname)
        if os.path.exists(fp):
            dx = json.load(open(fp, "r", encoding="utf-8"))
            for bk, bval in dx.get("benchmarks", {}).items():
                if bk in bms:
                    bms[bk][mkey] = bval

    extra_colors = {
        "rope_transformer": "#4C72B0",
        "gated_deltanet": "#DD8452",
        "oracle_rb_ptm": "#937860",
        "oracle_w1": "#55A868",
        "oracle_warmup": "#8C1515",
    }
    extra_labels = {
        "rope_transformer": "RoPE-TF (424K)",
        "gated_deltanet": "Gated-DeltaNet (327K)",
        "oracle_rb_ptm": "Oracle-RB (2L W=4)",
        "oracle_w1": "Oracle-RB (1L W=1)",
        "oracle_warmup": "Oracle-RB + Warmup (Ours)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.4))
    models = ["rope_transformer", "gated_deltanet", "oracle_rb_ptm", "oracle_w1", "oracle_warmup"]

    # Panel (a) & (b): SynSem-DualOOD (100% shortcut-free, V=1040)
    if "synsem" in bms:
        ss = bms["synsem"]
        depths = [0, 1, 2, 3, 4, 5]
        for ax, metric, title, ylabel in [
            (axes[0, 0], "agree_acc", "(a) Shortcut-Free SynSem (V=1040): Long-Range Agreement", "Agreement Acc P(T1) > P(T4)"),
            (axes[0, 1], "quad_acc", "(b) Shortcut-Free SynSem (V=1040): Full Quadruplet Ranking", "Full Quadruplet Acc (T1>T2>T3 & T1>T4)"),
        ]:
            for m in models:
                if m in ss:
                    ys = [ss[m]["by_depth"][f"D{dp}"][metric]["median"] for dp in depths]
                    q25 = [max(ss[m]["by_depth"][f"D{dp}"][metric]["median"] - ss[m]["by_depth"][f"D{dp}"][metric]["iqr"] / 2.0, ss[m]["by_depth"][f"D{dp}"][metric]["min"]) for dp in depths]
                    q75 = [min(ss[m]["by_depth"][f"D{dp}"][metric]["median"] + ss[m]["by_depth"][f"D{dp}"][metric]["iqr"] / 2.0, ss[m]["by_depth"][f"D{dp}"][metric]["max"]) for dp in depths]
                    lw = 2.7 if m == "oracle_warmup" else 1.8
                    ls = "-" if m in ("oracle_warmup", "rope_transformer", "gated_deltanet") else "--"
                    ax.plot(depths, ys, marker="o", linestyle=ls, linewidth=lw, color=extra_colors[m], label=extra_labels[m])
                    if m in ("oracle_warmup", "rope_transformer"):
                        ax.fill_between(depths, q25, q75, color=extra_colors[m], alpha=0.13)
            ax.axvline(2, color="gray", linestyle="-.", alpha=0.7, label="Max Train Depth (D=2)")
            if metric == "agree_acc":
                ax.axhline(0.5, color="black", linestyle=":", alpha=0.45, label="Chance (0.50)")
            ax.set_xticks(depths)
            ax.set_xticklabels([f"D={dp}" for dp in depths])
            ax.set_ylim(-0.02, 1.08)
            ax.set_xlabel("Center-Embedding Nesting Depth D")
            ax.set_ylabel(ylabel)
            ax.set_title(title, fontweight="bold")
            ax.legend(fontsize=7.6, loc="lower left")

    # Panel (c): Unbracketed Garden-Path MV/RR Ambiguity (V=1040)
    ax = axes[1, 0]
    if "garden_path" in bms:
        gp = bms["garden_path"]
        depths_gp = [0, 1, 2, 3]
        for m in models:
            if m in gp:
                ys_a = [gp[m]["by_depth"][f"D{dp}"]["agree_acc"]["median"] for dp in depths_gp]
                lw = 2.7 if m == "oracle_warmup" else 1.8
                ls = "-" if m in ("oracle_warmup", "rope_transformer", "gated_deltanet") else "--"
                ax.plot(depths_gp, ys_a, marker="o", linestyle=ls, linewidth=lw, color=extra_colors[m], label=f"{extra_labels[m]}")
        ax.axvline(1, color="gray", linestyle="-.", alpha=0.7, label="Max Train Depth (D=1)")
        ax.axhline(0.5, color="black", linestyle=":", alpha=0.45)
        ax.set_xticks(depths_gp)
        ax.set_xticklabels([f"D={dp}\n({'MV' if dp == 0 else f'RR x{dp}'})" for dp in depths_gp])
        ax.set_ylim(-0.02, 1.08)
        ax.set_xlabel("Unbracketed Reduced-Relative Depth D")
        ax.set_ylabel("Agreement Accuracy P(T1) > P(T4)")
        ax.set_title("(c) Unbracketed Garden-Path Ambiguity (No OPEN/CLOSE!)", fontweight="bold")
        ax.text(
            0.03, 0.25,
            "D0 Quad Ranking:\nWarmup: 0.95 (PPL 23.9)\nRoPE-TF: 0.19 (PPL 46.1)\nDeltaNet: 0.15 (PPL 44.6)",
            transform=ax.transAxes, fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.32", fc="#FDF7F7", ec="#8C1515", alpha=0.92),
        )
        ax.legend(fontsize=7.3, loc="upper right")

    # Panel (d): White-Box Mechanistic Comparison (3A W=4 vs 3B W=1 vs 3C Warmup on SynSem)
    ax = axes[1, 1]
    if "synsem" in bms:
        ss = bms["synsem"]
        variants = [m for m in ["oracle_rb_ptm", "oracle_w1", "oracle_warmup"] if m in ss]
        if variants:
            metrics_labels = ["D0 Agr", "OOD D4 Agr", "OOD PtrS0", "Surgery Flip", "Sem. Keep"]
            x = np.arange(len(metrics_labels))
            w = 0.25 if len(variants) == 3 else 0.36
            for vi, m in enumerate(variants):
                sv = ss[m]
                vals = [
                    sv["by_depth"]["D0"]["agree_acc"]["median"],
                    sv["by_depth"]["D4"]["agree_acc"]["median"],
                    sv["ood_ptr_s0_prob"]["median"],
                    sv["causal_surgery"]["flip_rate"]["median"],
                    sv["causal_surgery"]["sem_keep"]["median"],
                ]
                offset = (vi - (len(variants) - 1) / 2.0) * w
                ax.bar(x + offset, vals, w, color=extra_colors[m], alpha=0.9, label=extra_labels[m])
                for i, v in enumerate(vals):
                    ax.text(i + offset, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
            ax.set_xticks(x)
            ax.set_xticklabels(metrics_labels, fontsize=8.4)
            ax.set_ylim(0, 1.32)
            ax.set_ylabel("Score / Probability")
            ax.set_title("(d) Diagnosing & Resolving the Unanchored Oracle-Controller Deadlock", fontweight="bold")
            ax.legend(fontsize=7.6, ncol=3, loc="upper center")

    plt.tight_layout(h_pad=2.2, w_pad=1.8)
    out = os.path.join(fig_dir, "fig_deep3_oracle_rbptm_nl.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")



def print_summary(res_dir: str):
    p1 = os.path.join(res_dir, "results_deep1_chomsky.json")
    if os.path.exists(p1):
        d1 = json.load(open(p1, "r", encoding="utf-8"))
        print("\n=== DEEP STUDY 1 SUMMARY ===")
        for task, models in d1["tasks"].items():
            print(f"\nTask: {task}")
            for m, s in models.items():
                print(
                    f"  {m:18s} ({s['params']:6d}p) | "
                    f"ID={s['id_kl']['median']:.4f} ({s['id_kl']['mean']:.4f}+/-{s['id_kl']['std']:.4f}) | "
                    f"Near={s['ood_near_kl']['median']:.4f} ({s['ood_near_kl']['mean']:.4f}+/-{s['ood_near_kl']['std']:.4f}) | "
                    f"Far={s['ood_far_kl']['median']:.4f} ({s['ood_far_kl']['mean']:.4f}+/-{s['ood_far_kl']['std']:.4f})"
                )
            if "rb_ptm_merged" in models and "particle_scaling_summary" in models["rb_ptm_merged"]:
                ps = models["rb_ptm_merged"]["particle_scaling_summary"]
                sc_str = " -> ".join([f"K={k}:{ps[str(k)]['beam_ood_near']['median']:.3f}" for k in [1, 2, 4, 8, 16, 32, 64]])
                print(f"  [Scaling Beam OOD-Near] {sc_str}")

    p2 = os.path.join(res_dir, "results_deep2_ablations.json")
    if os.path.exists(p2):
        d2 = json.load(open(p2, "r", encoding="utf-8"))
        print("\n=== DEEP STUDY 2 SUMMARY ===")
        for k, s in d2.get("ablations_2a", {}).items():
            print(f"  [2A] {k:20s} ({s['params']:4d}p) | ID={s['id_kl']['median']:.4f} | OOD={s['ood_kl']['median']:.4f} ({s['ood_kl']['mean']:.4f}+/-{s['ood_kl']['std']:.4f}) | DualRate={s['dual_mode_rate']*100:.0f}%")
        print("  [2B Latency ms]:", json.dumps(d2.get("latency_2b", {})))
        print("  [2C Extreme L<=160]:")
        for task, ms in d2.get("extreme_ood_2c", {}).items():
            for m, s in ms.items():
                print(f"    {task:14s} {m:16s} | Med={s['median']:.4f} ({s['mean']:.4f}+/-{s['std']:.4f})")

    p3 = os.path.join(res_dir, "results_deep3_oracle_nl.json")
    if os.path.exists(p3):
        d3 = json.load(open(p3, "r", encoding="utf-8"))
        print("\n=== DEEP STUDY 3 SUMMARY ===")
        for bm, models in d3.get("benchmarks", {}).items():
            print(f"\nBenchmark: {bm}")
            for m, s in models.items():
                bd = s["by_depth"]
                d_str = " | ".join([f"{dk}:PPL={bd[dk]['ppl']['median']:.1f},Agr={bd[dk]['agree_acc']['median']:.2f},Q={bd[dk]['quad_acc']['median']:.2f}" for dk in sorted(bd.keys())])
                extra = ""
                if "ood_ptr_s0_prob" in s:
                    extra = f" | PtrS0={s['ood_ptr_s0_prob']['median']:.2f} Flip={s['causal_surgery']['flip_rate']['median']:.2f} SemKeep={s['causal_surgery']['sem_keep']['median']:.2f}"
                print(f"  {m:16s} ({s['params']:6d}p) EmitR={s['emit_eff_rank']['median']:4.1f} | {d_str}{extra}")


if __name__ == "__main__":
    res_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    fig_dir = os.path.join(res_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plot_deep1(os.path.join(res_dir, "results_deep1_chomsky.json"), fig_dir)
    plot_deep2(os.path.join(res_dir, "results_deep2_ablations.json"), fig_dir)
    plot_deep3(os.path.join(res_dir, "results_deep3_oracle_nl.json"), fig_dir)
    print_summary(res_dir)
