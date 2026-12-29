"""
Render 300-DPI Publication Figure for Phase 6 (Exp 6: Official THUDM/LongBench Benchmark Suite):
  - Panel (a): Meta-Llama-3.1-8B-Instruct across 6 Official LongBench Tasks + 6-Task Avg (n=50/task, KV=512, L<=12,288)
  - Panel (b): Qwen2.5-3B-Instruct across 6 Official LongBench Tasks + 6-Task Avg (n=50/task, KV=512, L<=12,288)
  - Panel (c): Accuracy vs. Peak Prefill VRAM Pareto Frontier at L=12,288, KV=512 (Llama-3.1-8B-Instruct)
  - Panel (d): Accuracy vs. Peak Prefill VRAM Pareto Frontier at L=12,288, KV=512 (Qwen2.5-3B-Instruct)
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


def main():
    res_path = "/root/rbptm_a100/results/results_a100_exp6_longbench.json"
    out_path = "/root/rbptm_a100/figures/fig_a100_7_tapekv2_longbench_6tasks.png"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(res_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    methods = [
        ("full_attn",         "Full-Attn (Unbounded KV)",          "#343A40", "D"),
        ("snapkv_512",        "SnapKV-512 (O(L^2) Prefill)",       "#1971C2", "s"),
        ("quest_512",         "Quest-512 (O(L^2) Prefill)",        "#7048E8", "^"),
        ("h2o_512",           "H2O-512 (O(L^2) Prefill)",          "#2F9E44", "v"),
        ("tapekv2_query_512", "TapeKV 2.0-Query (Ours, O(1))",     "#D9480F", "*"),
        ("tapekv2_blind_512", "TapeKV 2.0-Blind (Ours, O(1))",     "#0B7285", "P"),
        ("streaming_512",     "StreamingLLM-512 (O(1))",           "#ADB5BD", "o"),
    ]

    task_keys = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "passage_retrieval_en", "lcc"]
    task_labels = ["Qasper\n(SciQA)", "MultiField\nQA-en", "HotpotQA\n(Multi-Hop)", "2WikiMQA\n(2-Hop)", "Passage\nRetrieval", "LCC\n(Code)", "6-Task\nAverage"]

    fig = plt.figure(figsize=(17.0, 10.4), dpi=300, facecolor="white")
    gs = GridSpec(2, 2, height_ratios=[1.10, 1.0], hspace=0.40, wspace=0.22, left=0.055, right=0.98, top=0.810, bottom=0.070)

    fig.suptitle(
        "Phase 6 (Exp 6): Official THUDM/LongBench Real-World Evaluation (n=50/task, 600 Docs, L <= 12,288, Equal KV=512)",
        fontsize=13.5, fontweight="bold", y=0.972, color="#111111"
    )
    fig.text(
        0.5, 0.940,
        "100% Zero-Leakage Self-Supervised Transfer: ONE <0.003%-param TapeKV 2.0 controller trained ONLY on 160 short L=256 WikiText-val chunks (48x shorter, zero LongBench data)",
        ha="center", fontsize=9.7, color="#495057", style="italic"
    )

    # Shared top legend (well above panel titles!)
    legend_handles = [
        Patch(facecolor=col, edgecolor="#1A1A1A" if "tapekv2" in mk else "none", linewidth=1.1 if "tapekv2" in mk else 0.0, label=lbl)
        for mk, lbl, col, _ in methods
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.923),
        ncol=4, frameon=True, facecolor="#F8F9FA", edgecolor="#DEE2E6", fontsize=8.8, columnspacing=1.2, handlelength=1.4
    )

    model_specs = [
        ("llama31_8b_inst", "Meta-Llama-3.1-8B-Instruct (8.03B, +146.7K TapeKV 2.0)"),
        ("qwen25_3b_inst",  "Qwen2.5-3B-Instruct (3.09B, +81.2K TapeKV 2.0)"),
    ]

    # ---------- Panels (a) & (b): 6-Task + Avg Grouped Bars ----------
    for col_i, (mk_llm, title_llm) in enumerate(model_specs):
        ax = fig.add_subplot(gs[0, col_i])
        md = data["models"][mk_llm]
        x = np.arange(len(task_labels))
        n_m = len(methods)
        w = 0.115
        offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * w

        # Light separator shading for the 6-Task Average column
        ax.axvspan(len(task_keys) - 0.5, len(task_keys) + 0.5, color="#FFF4E6", alpha=0.55, zorder=0)
        ax.axvline(len(task_keys) - 0.5, color="#E8590C", linestyle="--", linewidth=0.9, alpha=0.55, zorder=1)

        for mi, (m_key, _, col, _) in enumerate(methods):
            vals = [md["tasks"][tk]["scores_pct"][m_key] for tk in task_keys] + [md["avg6_pct"][m_key]]
            is_ours = "tapekv2" in m_key
            bars = ax.bar(
                x + offsets[mi], vals, width=w * 0.93, color=col,
                edgecolor="#111111" if is_ours else "white",
                linewidth=0.95 if is_ours else 0.35,
                alpha=0.97 if is_ours else 0.88,
                zorder=3 if is_ours else 2,
            )
            # Annotate the 6-Task Average column cleanly on top of key bars
            if m_key in ("full_attn", "snapkv_512", "h2o_512", "tapekv2_query_512", "tapekv2_blind_512", "streaming_512"):
                avg_v = vals[-1]
                y_off = 1.6 if m_key != "h2o_512" else 2.0
                ax.text(
                    x[-1] + offsets[mi], avg_v + y_off, f"{avg_v:.1f}",
                    ha="center", va="bottom", fontsize=7.0,
                    fontweight="bold" if is_ours else "normal",
                    color="#B02A00" if m_key == "tapekv2_query_512" else ("#0B5260" if m_key == "tapekv2_blind_512" else "#343A40"),
                    rotation=90,
                )

        panel_tag = "(a)" if col_i == 0 else "(b)"
        ax.set_title(f"{panel_tag} {title_llm}", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels)
        ax.set_ylabel("Official LongBench Score (%)" if col_i == 0 else "Score (%)")
        ax.set_ylim(0, 108 if col_i == 0 else 82)
        ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

        # Callout badge inside top bar plot
        tq = md["avg6_pct"]["tapekv2_query_512"]
        tb = md["avg6_pct"]["tapekv2_blind_512"]
        sw = md["avg6_pct"]["streaming_512"]
        h2 = md["avg6_pct"]["h2o_512"]
        if col_i == 0:
            badge = f"TapeKV 2.0-Query: {tq:.2f} (+{tq-sw:.2f} vs SWA)\nBeats Quest & H2O on Qasper; Blind beats both on LCC"
        else:
            badge = f"TapeKV 2.0-Query: {tq:.2f} (+{tq-h2:.2f} > H2O, +{tq-sw:.2f} > SWA)\nBeats Quest (+10.0) & H2O (+38.0) on Passage Retrieval"
        ax.text(
            0.015, 0.96, badge, transform=ax.transAxes, ha="left", va="top", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF9DB", edgecolor="#F08C00", alpha=0.92),
            color="#212529", zorder=5,
        )

    # ---------- Panels (c) & (d): Accuracy vs Measured Peak Prefill VRAM Pareto ----------
    for col_i, (mk_llm, title_llm) in enumerate(model_specs):
        ax = fig.add_subplot(gs[1, col_i])
        md = data["models"][mk_llm]
        vp = md["vram_12k_kv512"]
        panel_tag = "(c)" if col_i == 0 else "(d)"

        if col_i == 0:
            ax.set_xlim(130, 14500)
            ax.set_ylim(18, 69)
            ax.axvspan(130, 480, color="#EBFBEE", alpha=0.72, zorder=0)
            ax.axvspan(2200, 14500, color="#FFF5F5", alpha=0.65, zorder=0)
            ax.text(250, 66.8, "True O(1) Streaming Zone\n(<= 400 MB Peak VRAM)", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#2B8A3E")
            ax.text(5600, 20.5, "O(L^2) Full-Prefill Zone\n(>= 2.9 GB Peak VRAM)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#C92A2A")
        else:
            ax.set_xlim(55, 6800)
            ax.set_ylim(18, 56.5)
            ax.axvspan(55, 290, color="#EBFBEE", alpha=0.72, zorder=0)
            ax.axvspan(1100, 6800, color="#FFF5F5", alpha=0.65, zorder=0)
            ax.text(128, 54.5, "True O(1) Streaming Zone\n(<= 250 MB Peak VRAM)", ha="center", va="top", fontsize=8.3, fontweight="bold", color="#2B8A3E")
            ax.text(2800, 20.2, "O(L^2) Full-Prefill Zone\n(>= 1.4 GB Peak VRAM)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#C92A2A")

        ax.set_xscale("log")
        ax.grid(True, which="both", linestyle=":", alpha=0.40, zorder=0)

        # Draw streaming Pareto curve: StreamingLLM -> TapeKV2-Query -> Full-Attn (dashed)
        sx = [vp["streaming_512"]["peak_vram_delta_mb"], vp["tapekv2_query_512"]["peak_vram_delta_mb"], vp["full_attn"]["peak_vram_delta_mb"]]
        sy = [md["avg6_pct"]["streaming_512"], md["avg6_pct"]["tapekv2_query_512"], md["avg6_pct"]["full_attn"]]
        ax.plot(sx, sy, linestyle="--", color="#D9480F", linewidth=1.35, alpha=0.55, zorder=2)

        # Careful hand-tuned offsets (in offset points) to guarantee ZERO text overlap!
        if col_i == 0:
            ann_cfg = {
                "streaming_512":     (10, -3,  "left",  "StreamingLLM\n25.4 (188 MB)"),
                "tapekv2_query_512": (12, 16,  "left",  "TapeKV 2.0-Query\n44.6 (245 MB, 17.9x↓)"),
                "tapekv2_blind_512": (12, -16, "left",  "TapeKV 2.0-Blind\n41.0 (379 MB, 11.6x↓)"),
                "full_attn":         (-10, 6,  "right", "Full-Attn\n60.5 (2,936 MB)"),
                "snapkv_512":        (10, 8,   "left",  "SnapKV-512\n58.7 (4,387 MB)"),
                "h2o_512":           (10, 2,   "left",  "H2O-512: 54.7"),
                "quest_512":         (10, -14, "left",  "Quest-512: 54.1\n(4,387 MB)"),
            }
        else:
            ann_cfg = {
                "streaming_512":     (10, -3,  "left",  "StreamingLLM\n24.7 (78 MB)"),
                "tapekv2_query_512": (12, 15,  "left",  "TapeKV 2.0-Query\n38.2 (106 MB, 20.0x↓)"),
                "tapekv2_blind_512": (12, -15, "left",  "TapeKV 2.0-Blind\n32.4 (217 MB, 9.8x↓)"),
                "full_attn":         (-10, 6,  "right", "Full-Attn\n49.1 (1,406 MB)"),
                "snapkv_512":        (10, 4,   "left",  "SnapKV-512\n48.4 (2,124 MB)"),
                "quest_512":         (10, 0,   "left",  "Quest-512\n39.3 (2,124 MB)"),
                "h2o_512":           (10, -2,  "left",  "H2O-512\n32.2 (2,124 MB)"),
            }

        for m_key, _, col, marker in methods:
            vx = vp[m_key]["peak_vram_delta_mb"]
            vy = md["avg6_pct"][m_key]
            is_ours = "tapekv2" in m_key
            sz = 230 if m_key == "tapekv2_query_512" else (145 if m_key == "tapekv2_blind_512" else 90)
            ax.scatter(
                vx, vy, s=sz, c=col, marker=marker,
                edgecolors="#111111" if is_ours else "white",
                linewidths=1.2 if is_ours else 0.7,
                zorder=5 if is_ours else 4,
            )
            dx, dy, ha_s, txt = ann_cfg[m_key]
            ax.annotate(
                txt, xy=(vx, vy), xytext=(dx, dy), textcoords="offset points",
                ha=ha_s, va="center",
                fontsize=8.0 if is_ours else 7.6,
                fontweight="bold" if is_ours else "normal",
                color="#B02A00" if m_key == "tapekv2_query_512" else ("#0B5260" if m_key == "tapekv2_blind_512" else "#212529"),
                arrowprops=dict(arrowstyle="-", color="#868E96", lw=0.7, shrinkA=0, shrinkB=4) if abs(dx) >= 10 else None,
                zorder=6,
            )

        # Vertical green jump arrow from StreamingLLM to TapeKV 2.0-Query
        q_x = vp["tapekv2_query_512"]["peak_vram_delta_mb"]
        sw_y = md["avg6_pct"]["streaming_512"]
        tq_y = md["avg6_pct"]["tapekv2_query_512"]
        ax.annotate(
            "", xy=(q_x * 0.88, tq_y), xytext=(q_x * 0.88, sw_y),
            arrowprops=dict(arrowstyle="->", color="#2B8A3E", lw=1.6),
            zorder=4,
        )
        ax.text(
            q_x * 0.83, 0.5 * (sw_y + tq_y), f"+{tq_y - sw_y:.1f}",
            ha="right", va="center", fontsize=8.3, fontweight="bold", color="#2B8A3E",
        )

        short_lbl = "Meta-Llama-3.1-8B-Instruct" if col_i == 0 else "Qwen2.5-3B-Instruct"
        ax.set_title(f"{panel_tag} Pareto Frontier @ L=12,288, KV=512 ({short_lbl})", pad=8)
        ax.set_xlabel("Measured A100 Peak Prefill VRAM Delta (MB, log scale; base model.model, no prompt logits)")
        ax.set_ylabel("6-Task LongBench Avg (%)" if col_i == 0 else "6-Task Avg (%)")

    fig.savefig(out_path, dpi=300, facecolor="white")
    print(f"Saved Phase-6 LongBench 300-DPI figure -> {out_path}")


if __name__ == "__main__":
    main()
