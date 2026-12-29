"""
Render 300-DPI Publication Figures for Phase 7 (Exp 7A/7B/7C/7D — TapeKV 2.5):
  1. `fig_a100_8_tapekv25_longbench_ablation.png`:
       - (a) Meta-Llama-3.1-8B-Instruct 6-Task Official LongBench (n=50/task, 300 docs, KV<=512)
       - (b) Qwen2.5-3B-Instruct 6-Task Official LongBench (n=50/task, 300 docs, KV<=512)
       - (c) Progressive Component Ablation (TapeKV 2.0 -> +U1 -> +U1+U3 -> +U1+U2+U3 Full) on Llama-8B & Qwen-3B
       - (d) Unified Accuracy vs Peak Prefill VRAM Pareto Frontier @ L=12,288, KV<=512 (Llama-8B)
  2. `fig_a100_9_tapekv25_64k_systems_and_compat.png`:
       - (a) 4K -> 64K Peak Prefill VRAM Scaling (74.7x lower than SnapKV, 50.0x lower than Full-Attn @ 64K!)
       - (b) 4K -> 64K Prefill Latency Crossover (5.21x faster than SnapKV @ 64K, O(L) vs O(L^2)!)
       - (c) Exp 7D Cross-Task Compatibility & Zero-Regression Audit (RULER-4K, Paraphrase-4K, Heavy-12Ev @ KV<=84)
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch


def plot_fig8_longbench(exp6: dict, exp7: dict, out_path: str):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    methods = [
        ("full_attn",       "Full-Attn (Unbounded)",        "#343A40", "exp6"),
        ("snapkv_512",      "SnapKV-512 (O(L^2))",          "#1971C2", "exp6"),
        ("quest_512",       "Quest-512 (O(L^2))",           "#7048E8", "exp6"),
        ("h2o_512",         "H2O-512 (O(L^2))",             "#2F9E44", "exp6"),
        ("tapekv25_full",   "TapeKV 2.5 Full (Ours O(1))",  "#C92A2A", "exp7"),
        ("tapekv25_u1_u3",  "TapeKV 2.5 U1+U3 (Ours O(1))", "#E8590C", "exp7"),
        ("tapekv2_query_512","TapeKV 2.0-Query (O(1))",     "#0B7285", "exp6"),
        ("streaming_512",   "StreamingLLM-512 (O(1))",      "#ADB5BD", "exp6"),
    ]
    task_keys = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "passage_retrieval_en", "lcc"]
    task_labels = ["Qasper\n(SciQA)", "MultiField\nQA-en", "HotpotQA\n(12K 2-Hop)", "2WikiMQA\n(2-Hop)", "Passage\nRetrieval", "LCC\n(Code)", "6-Task\nAverage"]

    fig = plt.figure(figsize=(17.4, 10.6), dpi=300, facecolor="white")
    gs = GridSpec(2, 2, height_ratios=[1.12, 1.0], hspace=0.40, wspace=0.22, left=0.052, right=0.982, top=0.810, bottom=0.068)

    fig.suptitle(
        "Phase 7 (Exp 7): TapeKV 2.5 Official THUDM/LongBench Benchmark & Controlled Ablation (n=50/task, 600 Docs, L <= 12,288, KV <= 512)",
        fontsize=13.2, fontweight="bold", y=0.972, color="#111111"
    )
    fig.text(
        0.5, 0.941,
        "100% Zero-Leakage Self-Supervised Transfer (WikiText-103 val ONLY): +U1 Content-LSE Retrieval Heads, +U2 2-Hop Bridge Automaton, +U3 Fine-Grained Layer-Grouped O(1) Tape",
        ha="center", fontsize=9.5, color="#495057", style="italic"
    )

    legend_handles = [
        Patch(facecolor=col, edgecolor="#111111" if "tapekv" in mk else "none", linewidth=1.0 if "tapekv" in mk else 0.0, label=lbl)
        for mk, lbl, col, _ in methods
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.924),
        ncol=4, frameon=True, facecolor="#F8F9FA", edgecolor="#DEE2E6", fontsize=8.6, columnspacing=1.1, handlelength=1.4
    )

    model_specs = [
        ("llama31_8b_inst", "Meta-Llama-3.1-8B-Instruct (8.03B, Equal KV <= 512)"),
        ("qwen25_3b_inst",  "Qwen2.5-3B-Instruct (3.09B, Equal KV <= 512)"),
    ]

    # Panels (a) and (b): 6-Task + Avg Grouped Bars
    for col_i, (mk_llm, title_llm) in enumerate(model_specs):
        ax = fig.add_subplot(gs[0, col_i])
        d6 = exp6["models"][mk_llm]
        d7 = exp7["models"][mk_llm]
        x = np.arange(len(task_labels))
        n_m = len(methods)
        w = 0.102
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * w

        ax.axvspan(len(task_keys) - 0.5, len(task_keys) + 0.5, color="#FFF4E6", alpha=0.55, zorder=0)
        ax.axvline(len(task_keys) - 0.5, color="#E8590C", linestyle="--", linewidth=0.9, alpha=0.55, zorder=1)

        for mi, (m_key, _, col, src) in enumerate(methods):
            dd = d6 if src == "exp6" else d7
            vals = [dd["tasks"][tk]["scores_pct"][m_key] for tk in task_keys] + [dd["avg6_pct"][m_key]]
            is_ours = "tapekv25" in m_key
            ax.bar(
                x + offsets[mi], vals, width=w * 0.92, color=col,
                edgecolor="#111111" if is_ours else "white",
                linewidth=0.95 if is_ours else 0.3,
                alpha=0.98 if is_ours else 0.87,
                zorder=3 if is_ours else 2,
            )
            if m_key in ("full_attn", "snapkv_512", "quest_512", "tapekv25_full", "tapekv25_u1_u3", "tapekv2_query_512", "streaming_512"):
                avg_v = vals[-1]
                ax.text(
                    x[-1] + offsets[mi], avg_v + 1.5, f"{avg_v:.1f}",
                    ha="center", va="bottom", fontsize=6.7,
                    fontweight="bold" if is_ours else "normal",
                    color="#A61E4D" if m_key == "tapekv25_full" else ("#B02A00" if m_key == "tapekv25_u1_u3" else "#343A40"),
                    rotation=90,
                )

        tag = "(a)" if col_i == 0 else "(b)"
        ax.set_title(f"{tag} {title_llm}", pad=9)
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels)
        ax.set_ylabel("Official LongBench Score (%)" if col_i == 0 else "Score (%)")
        ax.set_ylim(0, 122 if col_i == 0 else 86)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

        if col_i == 0:
            badge = (
                "TapeKV 2.5 Full: 48.52 (+3.90 > 2.0, +23.13 > SWA, closes 65.8% gap)\n"
                "HotpotQA 50.17 (+8.17), MultiFieldQA 38.93 (>Quest), Retr 82–88%, LCC 58.59 (>H2O)"
            )
        else:
            badge = (
                "TapeKV 2.5 (U1+U3): 39.23 @ 140 MB (15.2x↓ Snap, ties Quest 39.30, +7.02 > H2O)\n"
                "Passage Retrieval 54.0% (+18.0 > Quest, +46.0 > H2O), 2WikiMQA 42.39 (> Quest & H2O)"
            )
        ax.text(
            0.014, 0.965, badge, transform=ax.transAxes, ha="left", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#FFF9DB", edgecolor="#F08C00", alpha=0.93),
            color="#212529", zorder=5,
        )

    # Panel (c): Controlled Progressive Ablation (2.0 -> +U1 -> +U1+U3 -> +U1+U2+U3 Full)
    ax_c = fig.add_subplot(gs[1, 0])
    stages = ["TapeKV 2.0\n(Base)", "+U1\n(Ret Heads)", "+U1+U3\n(Fine+Grp)", "TapeKV 2.5\n(+U2 Bridge)"]
    xs = np.arange(len(stages))

    l6, l7 = exp6["models"]["llama31_8b_inst"], exp7["models"]["llama31_8b_inst"]
    q6, q7 = exp6["models"]["qwen25_3b_inst"], exp7["models"]["qwen25_3b_inst"]

    series = [
        ("Llama-8B: 6-Task Avg", [l6["avg6_pct"]["tapekv2_query_512"], l7["avg6_pct"]["tapekv25_u1"], l7["avg6_pct"]["tapekv25_u1_u3"], l7["avg6_pct"]["tapekv25_full"]], "#C92A2A", "o-", 2.6),
        ("Llama-8B: HotpotQA (12K 2-Hop)", [l6["tasks"]["hotpotqa"]["scores_pct"]["tapekv2_query_512"], l7["tasks"]["hotpotqa"]["scores_pct"]["tapekv25_u1"], l7["tasks"]["hotpotqa"]["scores_pct"]["tapekv25_u1_u3"], l7["tasks"]["hotpotqa"]["scores_pct"]["tapekv25_full"]], "#E8590C", "s--", 2.0),
        ("Llama-8B: Passage Retr (12K)", [l6["tasks"]["passage_retrieval_en"]["scores_pct"]["tapekv2_query_512"], l7["tasks"]["passage_retrieval_en"]["scores_pct"]["tapekv25_u1"], l7["tasks"]["passage_retrieval_en"]["scores_pct"]["tapekv25_u1_u3"], l7["tasks"]["passage_retrieval_en"]["scores_pct"]["tapekv25_full"]], "#7048E8", "^:", 2.0),
        ("Qwen-3B: 6-Task Avg", [q6["avg6_pct"]["tapekv2_query_512"], q7["avg6_pct"]["tapekv25_u1"], q7["avg6_pct"]["tapekv25_u1_u3"], q7["avg6_pct"]["tapekv25_full"]], "#0B7285", "D-", 2.3),
        ("Qwen-3B: Passage Retr (12K)", [q6["tasks"]["passage_retrieval_en"]["scores_pct"]["tapekv2_query_512"], q7["tasks"]["passage_retrieval_en"]["scores_pct"]["tapekv25_u1"], q7["tasks"]["passage_retrieval_en"]["scores_pct"]["tapekv25_u1_u3"], q7["tasks"]["passage_retrieval_en"]["scores_pct"]["tapekv25_full"]], "#2F9E44", "v--", 1.9),
    ]
    for lbl, ys, col, fmt, lw in series:
        ax_c.plot(xs, ys, fmt, color=col, linewidth=lw, markersize=6.5, label=lbl, zorder=4)
        dy0 = 7 if "Llama-8B: 6" in lbl else (-1 if "Hotpot" in lbl else (12 if "Passage Retr" in lbl and "Qwen" in lbl else -10))
        ax_c.annotate(f"{ys[0]:.1f}", (xs[0], ys[0]), xytext=(-7, dy0), textcoords="offset points", fontsize=7.5, color=col, fontweight="bold", ha="right")
        best_i = int(np.argmax(ys))
        dy_b = -13 if ("Llama-8B: Passage" in lbl) else (7 if (best_i != 3 or "Hotpot" in lbl) else -12)
        ax_c.annotate(f"{ys[best_i]:.1f}", (xs[best_i], ys[best_i]), xytext=(5, dy_b), textcoords="offset points", fontsize=7.8, color=col, fontweight="bold", ha="left")

    ax_c.set_title("(c) Controlled Progressive Ablation (n=50/task, Identical Split)", pad=8)
    ax_c.set_xticks(xs)
    ax_c.set_xticklabels(stages)
    ax_c.set_xlim(-0.48, 3.48)
    ax_c.set_ylim(28, 106)
    ax_c.set_ylabel("Official LongBench Score (%)")
    ax_c.grid(True, linestyle=":", alpha=0.45, zorder=0)
    ax_c.legend(loc="upper center", fontsize=7.5, frameon=True, facecolor="white", edgecolor="#DEE2E6", ncol=2)

    # Panel (d): Updated Pareto Frontier @ L=12,288, KV<=512 (Llama-3.1-8B-Instruct)
    ax_d = fig.add_subplot(gs[1, 1])
    vp6 = l6["vram_12k_kv512"]
    vp7 = l7["vram_12k_kv512"]
    ax_d.set_xscale("log")
    ax_d.set_xlim(130, 14500)
    ax_d.set_ylim(20, 69)
    ax_d.axvspan(130, 620, color="#EBFBEE", alpha=0.72, zorder=0)
    ax_d.axvspan(2200, 14500, color="#FFF5F5", alpha=0.65, zorder=0)
    ax_d.text(285, 66.8, "True O(1) Streaming Zone\n(<= 500 MB Peak VRAM)", ha="center", va="top", fontsize=8.2, fontweight="bold", color="#2B8A3E")
    ax_d.text(5800, 22.0, "O(L^2) Full-Prefill Zone\n(>= 2.9 GB Peak VRAM)", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#C92A2A")
    ax_d.grid(True, which="both", linestyle=":", alpha=0.40, zorder=0)

    pts = [
        ("StreamingLLM",     vp6["streaming_512"]["peak_vram_delta_mb"],     l6["avg6_pct"]["streaming_512"],     "#868E96", "o", 85,  (10, -3, "left")),
        ("TapeKV 2.0",       vp6["tapekv2_query_512"]["peak_vram_delta_mb"], l6["avg6_pct"]["tapekv2_query_512"], "#0B7285", "P", 130, (12, -30, "left")),
        ("TapeKV 2.5 (+U1)", vp7["tapekv25_u1"]["peak_vram_delta_mb"],       l7["avg6_pct"]["tapekv25_u1"],       "#E8590C", "s", 135, (14, -18, "left")),
        ("TapeKV 2.5 Full",  vp7["tapekv25_full"]["peak_vram_delta_mb"],     l7["avg6_pct"]["tapekv25_full"],     "#C92A2A", "*", 260, (12, 16, "left")),
        ("Full-Attn",        vp6["full_attn"]["peak_vram_delta_mb"],         l6["avg6_pct"]["full_attn"],         "#343A40", "D", 95,  (-10, 6, "right")),
        ("SnapKV-512",       vp6["snapkv_512"]["peak_vram_delta_mb"],        l6["avg6_pct"]["snapkv_512"],        "#1971C2", "s", 95,  (10, 8, "left")),
        ("H2O-512",          vp6["h2o_512"]["peak_vram_delta_mb"],           l6["avg6_pct"]["h2o_512"],           "#2F9E44", "v", 90,  (10, 1, "left")),
        ("Quest-512",        vp6["quest_512"]["peak_vram_delta_mb"],         l6["avg6_pct"]["quest_512"],         "#7048E8", "^", 90,  (10, -12, "left")),
    ]
    # Pareto trajectory line
    px = [pts[0][1], pts[1][1], pts[2][1], pts[3][1], pts[4][1]]
    py = [pts[0][2], pts[1][2], pts[2][2], pts[3][2], pts[4][2]]
    ax_d.plot(px, py, "--", color="#C92A2A", lw=1.35, alpha=0.55, zorder=2)

    for lbl, vx, vy, col, mkr, sz, (dx, dy, ha_s) in pts:
        is_25 = "2.5" in lbl
        ax_d.scatter(vx, vy, s=sz, c=col, marker=mkr, edgecolors="#111111" if is_25 else "white", linewidths=1.1 if is_25 else 0.7, zorder=5 if is_25 else 4)
        extra = ""
        if lbl == "TapeKV 2.5 Full":
            extra = f"\n{vy:.1f} ({vx:.0f} MB, 9.1x↓)"
        elif lbl == "TapeKV 2.5 (+U1)":
            extra = f": {vy:.1f} ({vx:.0f} MB, 15.3x↓)"
        elif lbl == "TapeKV 2.0":
            extra = f": {vy:.1f} ({vx:.0f} MB)"
        elif lbl == "StreamingLLM":
            extra = f"\n{vy:.1f} ({vx:.0f} MB)"
        elif lbl in ("Full-Attn", "SnapKV-512"):
            extra = f"\n{vy:.1f} ({vx:,.0f} MB)"
        else:
            extra = f": {vy:.1f}"
        ax_d.annotate(
            f"{lbl}{extra}", xy=(vx, vy), xytext=(dx, dy), textcoords="offset points",
            ha=ha_s, va="center", fontsize=7.6 if not is_25 else 8.0,
            fontweight="bold" if is_25 else "normal",
            color=col if is_25 else "#212529",
            arrowprops=dict(arrowstyle="-", color="#868E96", lw=0.65, shrinkA=0, shrinkB=4),
            zorder=6,
        )

    ax_d.set_title("(d) Llama-3.1-8B Pareto Trajectory @ L=12,288, KV<=512", pad=8)
    ax_d.set_xlabel("Measured A100 Peak Prefill VRAM Delta (MB, log scale; base model.model)")
    ax_d.set_ylabel("6-Task LongBench Avg (%)")

    fig.savefig(out_path, dpi=300, facecolor="white")
    print(f"Saved Figure 8 -> {out_path}")


def plot_fig9_64k_and_compat(exp7c: dict, exp7d: dict, out_path: str):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig = plt.figure(figsize=(17.2, 5.7), dpi=300, facecolor="white")
    gs = GridSpec(1, 3, width_ratios=[1.15, 1.15, 1.05], wspace=0.25, left=0.052, right=0.985, top=0.80, bottom=0.145)

    fig.suptitle(
        "Phase 7 (Exp 7C & 7D): Extreme-Length 4K -> 64K O(1) Memory, Latency Crossover & Cross-Task Compatibility Audit",
        fontsize=12.8, fontweight="bold", y=0.955, color="#111111"
    )
    fig.text(
        0.5, 0.895,
        "Meta-Llama-3.1-8B (BF16, NVIDIA A100-80GB): Zero-Contention 4K-64K Systems Scaling (KV<=512) + Exact Phase-5 Compatibility Check (L=4096, KV<=84)",
        ha="center", fontsize=9.3, color="#495057", style="italic"
    )

    lens = [4096, 8192, 16384, 32768, 65536]
    xlabs = ["4K", "8K", "16K", "32K", "64K"]
    xi = np.arange(len(lens))

    sys_methods = [
        ("snapkv_512",     "SnapKV-512 (O(L^2))",       "#1971C2", "s--"),
        ("full_attn",      "Full-Attn (Unbounded)",     "#343A40", "D-"),
        ("tapekv25_full",  "TapeKV 2.5 Full (O(1))",    "#C92A2A", "*-"),
        ("tapekv25_u1_u3", "TapeKV 2.5 U1+U3 (O(1))",   "#E8590C", "o-"),
        ("streaming_512",  "StreamingLLM-512 (O(1))",   "#868E96", "^:"),
    ]

    # Panel (a): 4K -> 64K Peak VRAM (log scale)
    ax1 = fig.add_subplot(gs[0, 0])
    for mk, lbl, col, fmt in sys_methods:
        ys = [exp7c["lengths"][str(L)][mk]["peak_vram_delta_mb"] for L in lens]
        lw = 2.6 if "tapekv" in mk else 1.9
        ms = 8.5 if mk == "tapekv25_full" else 6.0
        ax1.plot(xi, ys, fmt, color=col, lw=lw, markersize=ms, label=lbl, zorder=4 if "tapekv" in mk else 3)
    # 24GB RTX 4090 remaining VRAM ceiling (~8 GB above 16 GB BF16 8B weights)
    ax1.axhline(8000, color="#FA5252", linestyle="-.", linewidth=1.2, alpha=0.85, zorder=2)
    ax1.text(-0.15, 9200, "24 GB GPU Free-VRAM Limit (~8 GB)", fontsize=7.4, color="#C92A2A", fontweight="bold", ha="left")

    # Clean right-margin callouts (zero overlap with lines!)
    ax1.annotate("23.4 GB", (4, 23393), xytext=(6, 4), textcoords="offset points", ha="left", va="center", fontsize=7.9, fontweight="bold", color="#1971C2")
    ax1.annotate("15.6 GB", (4, 15649), xytext=(6, -4), textcoords="offset points", ha="left", va="center", fontsize=7.7, color="#343A40")
    ax1.annotate("624 MB\n(37.5x↓)", (4, 624), xytext=(6, 4), textcoords="offset points", ha="left", va="center", fontsize=7.7, fontweight="bold", color="#C92A2A")
    ax1.annotate("313 MB\n(74.7x↓!)", (4, 313), xytext=(6, -4), textcoords="offset points", ha="left", va="center", fontsize=7.7, fontweight="bold", color="#E8590C")

    ax1.set_yscale("log")
    ax1.set_xlim(-0.25, 5.15)
    ax1.set_ylim(120, 48000)
    ax1.set_xticks(xi); ax1.set_xticklabels(xlabs)
    ax1.set_title("(a) 4K -> 64K Peak Prefill VRAM (Log MB)")
    ax1.set_xlabel("Prompt Length L (tokens)")
    ax1.set_ylabel("Peak CUDA VRAM Delta (MB)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", fontsize=7.1, frameon=True, facecolor="white", edgecolor="#DEE2E6")

    # Panel (b): 4K -> 64K Prefill Wall-Clock Latency
    ax2 = fig.add_subplot(gs[0, 1])
    for mk, lbl, col, fmt in sys_methods:
        ys = [exp7c["lengths"][str(L)][mk]["latency_s"] for L in lens]
        lw = 2.6 if "tapekv" in mk else 1.9
        ms = 8.5 if mk == "tapekv25_full" else 6.0
        ax2.plot(xi, ys, fmt, color=col, lw=lw, markersize=ms, label=lbl, zorder=4 if "tapekv" in mk else 3)

    # Clean non-overlapping right-margin callouts with leader arrows!
    ax2.annotate("SnapKV: 77.2 s\n(O(L^2) explosion)", xy=(4, 77.24), xytext=(2.85, 76.0), ha="right", va="center", fontsize=7.8, fontweight="bold", color="#1971C2", arrowprops=dict(arrowstyle="-", color="#1971C2", lw=0.8))
    ax2.annotate("TapeKV 2.5 Full: 18.2 s\n(4.24x faster vs Snap)", xy=(4, 18.21), xytext=(4.22, 32.0), ha="left", va="center", fontsize=7.4, fontweight="bold", color="#C92A2A", arrowprops=dict(arrowstyle="-", color="#C92A2A", lw=0.8))
    ax2.annotate("TapeKV 2.5 U1+U3: 14.8 s\n(5.21x faster vs Snap!)", xy=(4, 14.82), xytext=(4.22, 18.5), ha="left", va="center", fontsize=7.4, fontweight="bold", color="#E8590C", arrowprops=dict(arrowstyle="-", color="#E8590C", lw=0.8))
    ax2.annotate("Full SDPA: 10.5 s", xy=(4, 10.46), xytext=(4.22, 6.5), ha="left", va="center", fontsize=7.4, color="#343A40", arrowprops=dict(arrowstyle="-", color="#343A40", lw=0.7))
    ax2.axvline(2, color="#2B8A3E", linestyle=":", linewidth=1.2, alpha=0.75)
    ax2.text(2.08, 63, "Crossover @ 16K\n(TapeKV faster\nthan SnapKV)", fontsize=7.4, color="#2B8A3E", fontweight="bold", va="top")

    ax2.set_xlim(-0.25, 6.15)
    ax2.set_ylim(0, 86)
    ax2.set_xticks(xi); ax2.set_xticklabels(xlabs)
    ax2.set_title("(b) 4K -> 64K Prefill Latency (O(L) vs O(L^2))")
    ax2.set_xlabel("Prompt Length L (tokens)")
    ax2.set_ylabel("Prefill + Decode-1 Wall-Clock Time (s)")
    ax2.grid(True, linestyle=":", alpha=0.45)

    # Panel (c): Exp 7D Cross-Task Compatibility Audit @ L=4096, KV<=84
    ax3 = fig.add_subplot(gs[0, 2])
    t7_keys = ["ruler_4key_4k", "paraphrase_4key_4k", "heavy_12ev_4k"]
    t7_labs = ["RULER-4Key\n(L=4K)", "Paraphrase-4K\n(0-Lex Unseen)", "Heavy-12Ev\n(12 Updates)"]
    v7_specs = [
        ("tapekv20_no_ow",   "TapeKV 2.0 (NoOW)",     "#868E96"),
        ("tapekv20_pure_ow", "TapeKV 2.0 (+PureOW)",  "#0B7285"),
        ("tapekv25_u1",      "TapeKV 2.5 (+U1)",      "#E8590C"),
        ("tapekv25_u1_u3b",  "TapeKV 2.5 (+U1+U3b)",  "#C92A2A"),
    ]
    x3 = np.arange(len(t7_keys))
    w3 = 0.19
    off3 = (np.arange(len(v7_specs)) - 1.5) * w3
    for vi, (vk, vlbl, col) in enumerate(v7_specs):
        vals = [exp7d["tasks"][tk]["acc_pct"][vk] for tk in t7_keys]
        bars = ax3.bar(x3 + off3[vi], vals, width=w3 * 0.90, color=col, edgecolor="#111111" if "25" in vk else "white", lw=0.7, label=vlbl, zorder=3)
        for bi, bv in enumerate(vals):
            ax3.text(x3[bi] + off3[vi], bv + 1.8, f"{bv:.0f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold" if "pure_ow" in vk or "u1" in vk else "normal", color="#212529")

    ax3.set_title("(c) Phase-5 Compatibility Audit (KV<=84)")
    ax3.set_xticks(x3); ax3.set_xticklabels(t7_labs)
    ax3.set_ylim(0, 108)
    ax3.set_ylabel("Exact Match Accuracy (%)")
    ax3.grid(axis="y", linestyle=":", alpha=0.45)
    ax3.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", edgecolor="#DEE2E6")

    fig.savefig(out_path, dpi=300, facecolor="white")
    print(f"Saved Figure 9 -> {out_path}")


def main():
    with open("/root/rbptm_a100/results/results_a100_exp6_longbench.json", "r", encoding="utf-8") as f:
        exp6 = json.load(f)
    with open("/root/rbptm_a100/results/results_a100_exp7_tapekv25_longbench.json", "r", encoding="utf-8") as f:
        exp7 = json.load(f)
    with open("/root/rbptm_a100/results/results_a100_exp7c_64k_systems.json", "r", encoding="utf-8") as f:
        exp7c = json.load(f)
    with open("/root/rbptm_a100/results/results_a100_exp7d_zeroreg.json", "r", encoding="utf-8") as f:
        exp7d = json.load(f)

    os.makedirs("/root/rbptm_a100/figures", exist_ok=True)
    plot_fig8_longbench(exp6, exp7, "/root/rbptm_a100/figures/fig_a100_8_tapekv25_longbench_ablation.png")
    plot_fig9_64k_and_compat(exp7c, exp7d, "/root/rbptm_a100/figures/fig_a100_9_tapekv25_64k_systems_and_compat.png")


if __name__ == "__main__":
    main()
