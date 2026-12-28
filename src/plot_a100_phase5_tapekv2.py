"""
Generate 300-DPI Publication-Grade Phase-5 (`TapeKV 2.0`) Figures:
  1. `fig_a100_5_tapekv2_longctx_and_systems16k.png`
     - (a) Qwen2.5-3B L=4,096 Equal-KV=84 across ALL 6 Long-Context Benchmarks (RULER-1/2/4K, Paraphrase-4K, Update, Heavy-12Ev)
     - (b) Meta-Llama-3.1-8B Hard Benchmarks & Controlled Ablation (RULER-4K, Paraphrase-4K [2x Full-Attn!], Heavy-12Ev [OW +12..20%!])
     - (c) Meta-Llama-3.1-8B Peak Active VRAM Delta L=256..16,384 (Log Scale: TapeKV 2.0 Online flat 230->232 MB vs 6,192 MB Full = 26.7x!)
     - (d) Meta-Llama-3.1-8B Prefill Latency L=256..16,384 (Honest Speed Trade-Off vs H2O 5.49s & Fused SDPA 1.52s)
  2. `fig_a100_6_tapekv2_blimp6_sva_whitebox.png`
     - (a) Meta-Llama-3.1-8B Deep Adversarial SVA D2..D5 (Equal KV=9: TapeKV 2.0 beats Full-Attn 8B on D3/D4/D5!)
     - (b) WikiText-103 PPL vs 6-Task BLiMP Pareto Frontier (Qwen-3B & Llama-8B: -19..23% PPL & 88.83% BLiMP beating Full-Attn & SnapKV-9!)
     - (c) Frozen 3B & 8B White-Box Syntactic Action Profile (Head_Subj PUSH 96.6%/92.9% vs Distractor_Noun NOOP 100.0%!)
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cccccc",
    "grid.alpha": 0.28,
})

C_FULL = "#2c3e50"
C_SWA = "#7f8c8d"
C_H2O = "#e67e22"
C_SNAP = "#2980b9"
C_QUEST = "#8e44ad"
C_V1 = "#16a085"
C_V2 = "#d62728"
C_V2_OW = "#b0122b"
C_NOREAD = "#95a5a6"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_fig5(res_dir: str, fig_dir: str):
    d5a = load_json(os.path.join(res_dir, "results_a100_exp5a_tapekv2_longctx.json"))
    d5ow = load_json(os.path.join(res_dir, "results_a100_exp5a_ow_heavy.json"))
    d5c = load_json(os.path.join(res_dir, "results_a100_exp5c_systems_16k.json"))

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.8), dpi=300)
    plt.subplots_adjust(hspace=0.34, wspace=0.22, left=0.06, right=0.98, top=0.92, bottom=0.08)
    fig.suptitle(
        "TapeKV 2.0: Universal Zero-Shot Long-Context Benchmarks (L=4,096, Equal KV=84) & Online O(1) Scaling to L=16,384",
        fontsize=13.5, fontweight="bold", y=0.97,
    )

    # ---------- (a) Qwen2.5-3B L=4,096 across ALL 6 Long-Context Benchmarks ----------
    ax = axes[0, 0]
    qt = d5a["models"]["qwen25_3b"]["tasks"]
    qow = d5ow["models"]["qwen25_3b"]["benchmarks"]["heavy_update_12ev"]["L4096"]
    b_labels = ["RULER\n1-Key", "RULER\n2-Key", "RULER\n4-Key", "Paraphrase\n4-Key (0-Lex)", "Stateful\nUpdate", "Heavy-12Ev\nUpdate"]
    t_keys = ["ruler_1key", "ruler_2key", "ruler_4key", "paraphrase_4key", "stateful_update"]

    def get_q(m):
        vals = []
        for tk in t_keys:
            if m in ("full_attn", "h2o", "snapkv", "quest"):
                vals.append(qt[tk][m]["L4096"]["em"] * 100)
            else:
                vals.append(qt[tk][m]["by_L"]["L4096"]["em"]["median"] * 100)
        if m == "full_attn": vals.append(qow["full_attn"] * 100)
        elif m == "h2o": vals.append(qow["h2o"] * 100)
        elif m == "snapkv": vals.append(qow["snapkv"] * 100)
        elif m == "quest": vals.append(qow["quest"] * 100)
        elif m == "tapekv_v1_idf": vals.append(np.nan)
        elif m == "tapekv_v2_no_ow": vals.append(qow["tapekv2_no_ow"]["median"] * 100)
        return vals

    x = np.arange(len(b_labels))
    w = 0.165
    series = [
        ("Full-Attn (100% KV)", get_q("full_attn"), C_FULL, 0.25, "//"),
        ("H2O (84)", get_q("h2o"), C_H2O, 0.85, None),
        ("SnapKV (84, O(L²))", get_q("snapkv"), C_SNAP, 0.85, None),
        ("Quest (84, Full RAM)", get_q("quest"), C_QUEST, 0.85, None),
        ("TapeKV 2.0 (84, O(1) Online)", get_q("tapekv_v2_no_ow"), C_V2, 0.95, None),
    ]
    offs = np.linspace(-2 * w, 2 * w, len(series))
    for (lbl, vals, col, alp, hatch), off in zip(series, offs):
        bars = ax.bar(x + off, vals, width=w, label=lbl, color=col, alpha=alp, hatch=hatch, edgecolor="black" if hatch else "none", linewidth=0.6)
        if "TapeKV 2.0" in lbl:
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=C_V2)
    ax.set_xticks(x); ax.set_xticklabels(b_labels, fontsize=9)
    ax.set_ylim(0, 124); ax.set_ylabel("5-Digit Exact Match (%)")
    ax.set_title("(a) Frozen Qwen2.5-3B at L=4,096 (Equal KV=84 = 97.95% Compression)")
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper center", fontsize=7.9, ncol=3, bbox_to_anchor=(0.5, 0.995))

    # ---------- (b) Meta-Llama-3.1-8B Hard Benchmarks & Controlled Ablation ----------
    ax = axes[0, 1]
    lt = d5a["models"]["llama31_8b"]["tasks"]
    low2 = d5ow["models"]["llama31_8b"]["benchmarks"]["heavy_update_12ev"]["L2048"]
    low4 = d5ow["models"]["llama31_8b"]["benchmarks"]["heavy_update_12ev"]["L4096"]
    cats = ["RULER-4Key\n(L=4,096)", "Paraphrase-4K\n(L=4,096, 0-Lex)", "Heavy-12Ev\n(L=2,048)", "Heavy-12Ev\n(L=4,096)"]
    x2 = np.arange(len(cats))
    w2 = 0.13
    s_full = [lt["ruler_4key"]["full_attn"]["L4096"]["em"]*100, lt["paraphrase_4key"]["full_attn"]["L4096"]["em"]*100, low2["full_attn"]*100, low4["full_attn"]*100]
    s_snap = [lt["ruler_4key"]["snapkv"]["L4096"]["em"]*100, lt["paraphrase_4key"]["snapkv"]["L4096"]["em"]*100, low2["snapkv"]*100, low4["snapkv"]*100]
    s_quest = [lt["ruler_4key"]["quest"]["L4096"]["em"]*100, lt["paraphrase_4key"]["quest"]["L4096"]["em"]*100, low2["quest"]*100, low4["quest"]*100]
    s_noread = [lt["ruler_4key"]["tapekv_v2_no_read"]["by_L"]["L4096"]["em"]["median"]*100, lt["paraphrase_4key"]["tapekv_v2_no_read"]["by_L"]["L4096"]["em"]["median"]*100, np.nan, np.nan]
    s_noow = [lt["ruler_4key"]["tapekv_v2_no_ow"]["by_L"]["L4096"]["em"]["median"]*100, lt["paraphrase_4key"]["tapekv_v2_no_ow"]["by_L"]["L4096"]["em"]["median"]*100, low2["tapekv2_no_ow"]["median"]*100, low4["tapekv2_no_ow"]["median"]*100]
    s_ow = [
        d5ow["models"]["llama31_8b"]["benchmarks"]["ruler_4key_safety"]["L4096"]["tapekv2_decoupled_ow"]["median"]*100,
        lt["paraphrase_4key"]["tapekv_v2_full"]["by_L"]["L4096"]["em"]["median"]*100,
        low2["tapekv2_decoupled_ow"]["median"]*100,
        low4["tapekv2_decoupled_ow"]["median"]*100,
    ]
    ser2 = [
        ("Full-Attn (100% KV)", s_full, C_FULL, 0.25, "//"),
        ("SnapKV (84, O(L²))", s_snap, C_SNAP, 0.85, None),
        ("Quest (84, Full RAM)", s_quest, C_QUEST, 0.85, None),
        ("TapeKV 2.0 (No-Read)", s_noread, C_NOREAD, 0.85, None),
        ("TapeKV 2.0 (Read, No-OW)", s_noow, "#e67e22", 0.90, None),
        ("TapeKV 2.0 (+Decoupled OW)", s_ow, C_V2, 0.95, None),
    ]
    offs2 = np.linspace(-2.5 * w2, 2.5 * w2, len(ser2))
    for (lbl, vals, col, alp, hatch), off in zip(ser2, offs2):
        v_clean = [0.0 if np.isnan(v) else v for v in vals]
        bars = ax.bar(x2 + off, v_clean, width=w2, label=lbl, color=col, alpha=alp, hatch=hatch, edgecolor="black" if hatch else "none", linewidth=0.6)
        for idx_b, (b, orig_v) in enumerate(zip(bars, vals)):
            if np.isnan(orig_v):
                b.set_alpha(0.0)
            elif "Decoupled OW" in lbl:
                ax.text(b.get_x() + b.get_width() / 2, orig_v + 1.8, f"{orig_v:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_V2)
            elif "No-OW" in lbl and idx_b == 0:
                ax.text(b.get_x() + b.get_width() / 2, orig_v + 1.8, f"{orig_v:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#c06000")

    ax.annotate("2x Full-Attn!\n(KV Denoising)", xy=(1 + offs2[-1], 44), xytext=(0.68, 59),
                arrowprops=dict(arrowstyle="->", color=C_V2, lw=1.2), fontsize=8.4, fontweight="bold", color=C_V2)
    ax.annotate("+20% vs No-OW\n& +16% vs SnapKV", xy=(2 + offs2[-1], 65), xytext=(2.05, 86),
                arrowprops=dict(arrowstyle="->", color=C_V2, lw=1.2), fontsize=8.2, fontweight="bold", color=C_V2)
    ax.set_xticks(x2); ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0, 126); ax.set_ylabel("5-Digit Exact Match (%)")
    ax.set_title("(b) Frozen Meta-Llama-3.1-8B: Ablation, Denoising & 12-Event Overwrite")
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper center", fontsize=7.6, ncol=3, bbox_to_anchor=(0.5, 0.995))

    # ---------- (c) Peak VRAM Delta L = 256 .. 16,384 (Log Scale) ----------
    ax = axes[1, 0]
    sys_by_L = d5c["systems"]["by_L"]
    Ls = [256, 512, 1024, 2048, 4096, 8192, 16384]
    sys_lines = [
        ("Full-Attn SDPA (O(L) KV)", "full_attn_sdpa", C_FULL, "o", "--", 2.0),
        ("Quest-84 (Full KV+Pages)", "quest_84", C_QUEST, "s", "--", 1.9),
        ("H2O-84 (O(L²) Prefill)", "h2o_84", C_H2O, "^", "--", 1.9),
        ("SnapKV-84 (O(L²) Prefill)", "snapkv_84", C_SNAP, "v", "--", 1.9),
        ("TapeKV 1.0 (Full-Seq Emb)", "tapekv_v1_84", C_V1, "D", "-.", 2.0),
        ("StreamingLLM-84 (O(1))", "streaming_equal_kv", C_SWA, "x", ":", 1.8),
        ("TapeKV 2.0 Online (O(1) Ours)", "tapekv_v2_online_84", C_V2, "*", "-", 2.8),
    ]
    for lbl, mk, col, mkr, ls, lw in sys_lines:
        ys = [sys_by_L[f"L{L}"][mk]["peak_vram_delta_mb"] for L in Ls]
        ax.plot(Ls, ys, label=lbl, color=col, marker=mkr, linestyle=ls, linewidth=lw, markersize=7 if mkr == "*" else 5.5)

    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(Ls); ax.set_xticklabels([f"{L//1024}K" if L >= 1024 else str(L) for L in Ls])
    ax.set_ylim(45, 11000)
    ax.set_xlabel("Prompt Length L (Tokens, Log2 Scale)")
    ax.set_ylabel("Peak Active VRAM Delta (MB, Log Scale)")
    ax.set_title("(c) Llama-3.1-8B (BF16, A100-80GB) Peak Active VRAM: Strictly Flat O(1)")
    ax.grid(True, which="both", linestyle="--")
    ax.annotate("232 MB Flat!\n26.7x < Full\n11.9x < SnapKV", xy=(16384, 232), xytext=(3200, 72),
                arrowprops=dict(arrowstyle="->", color=C_V2, lw=1.5), fontsize=8.8, fontweight="bold", color=C_V2,
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec=C_V2, lw=0.9))
    ax.legend(loc="upper left", fontsize=7.8, ncol=1)

    # ---------- (d) Prefill Latency L = 256 .. 16,384 (Honest Trade-Off) ----------
    ax = axes[1, 1]
    for lbl, mk, col, mkr, ls, lw in sys_lines:
        ys = [sys_by_L[f"L{L}"][mk]["prefill_ms"] / 1000.0 for L in Ls]
        ax.plot(Ls, ys, label=lbl, color=col, marker=mkr, linestyle=ls, linewidth=lw, markersize=7 if mkr == "*" else 5.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls); ax.set_xticklabels([f"{L//1024}K" if L >= 1024 else str(L) for L in Ls])
    ax.set_xlabel("Prompt Length L (Tokens, Log2 Scale)")
    ax.set_ylabel("Prefill Wall-Clock Time (Seconds)")
    ax.set_title("(d) Llama-3.1-8B Prefill Latency (Pure PyTorch, No Custom Kernel)")
    ax.grid(True, linestyle="--")
    ax.annotate("1.61x faster\nthan H2O (5.49s)", xy=(16384, 3.42), xytext=(2400, 4.10),
                arrowprops=dict(arrowstyle="->", color=C_V2, lw=1.3), fontsize=8.6, fontweight="bold", color=C_V2)
    ax.annotate("Fused SDPA (1.52-1.56s)", xy=(16384, 1.56), xytext=(2800, 2.35),
                arrowprops=dict(arrowstyle="->", color=C_FULL, lw=1.1), fontsize=8.2, color=C_FULL,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=C_FULL, lw=0.6, alpha=0.9))
    ax.legend(loc="upper left", fontsize=7.8)

    out_p = os.path.join(fig_dir, "fig_a100_5_tapekv2_longctx_and_systems16k.png")
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


def plot_fig6(res_dir: str, fig_dir: str):
    d4b = load_json(os.path.join(res_dir, "results_a100_exp4b_blimp6_whitebox.json"))
    d5b = load_json(os.path.join(res_dir, "results_a100_exp5b_tapekv2_blimp6.json"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=300)
    plt.subplots_adjust(wspace=0.25, left=0.05, right=0.98, top=0.84, bottom=0.15)
    fig.suptitle(
        "TapeKV 2.0 (h_mid + Identity-NOOP, Zero Extra Params): Surpassing Full-Attn 8B on Deep SVA & BLiMP-6 with 100% White-Box Filtering",
        fontsize=12.8, fontweight="bold", y=0.96,
    )

    # ---------- (a) Meta-Llama-3.1-8B Deep Adversarial SVA D2..D5 (Equal KV=9) ----------
    ax = axes[0]
    depths = [2, 3, 4, 5]
    lm4 = d4b["models"]["llama31_8b"]["methods"]
    lm5 = d5b["models"]["llama31_8b"]["methods"]

    def get_sva(d, k, is_agg=False):
        return [d[k]["sva"][f"D{dep}"]["median"]*100 if is_agg else d[k]["sva"][f"D{dep}"]*100 for dep in depths]

    ax.plot(depths, get_sva(lm4, "full"), label="Full-Attn 8B (100% KV)", color=C_FULL, marker="o", ls="--", lw=2.1)
    ax.plot(depths, get_sva(lm4, "swa_w8"), label="StreamingLLM-W8 (KV=9)", color=C_SWA, marker="x", ls=":", lw=1.9)
    ax.plot(depths, get_sva(lm4, "snapkv"), label="SnapKV-9 (O(L²), KV=9)", color=C_SNAP, marker="v", ls="--", lw=1.9)
    ax.plot(depths, get_sva(lm4, "kv_ptr_h4", True), label="TapeKV 1.0 H=4 (KV=9)", color=C_V1, marker="D", ls="-.", lw=2.1)
    ax.plot(depths, get_sva(lm5, "tapekv2_sva_only_h4", True), label="TapeKV 2.0 SVA-Only (KV=9)", color="#e67e22", marker="s", ls="-", lw=2.2)
    ax.plot(depths, get_sva(lm5, "tapekv2_sva_plus_wt_h4", True), label="TapeKV 2.0 +32WT (KV=9)", color=C_V2, marker="*", ls="-", lw=2.8, markersize=9)

    ax.annotate("83.3% > Full-Attn 81.7%\n(+45.8% vs SnapKV-9!)", xy=(5, 83.3), xytext=(3.05, 57),
                arrowprops=dict(arrowstyle="->", color=C_V2, lw=1.4), fontsize=8.4, fontweight="bold", color=C_V2,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff5f5", ec=C_V2, lw=0.8))
    ax.set_xticks(depths); ax.set_xticklabels([f"D={d}" for d in depths])
    ax.set_ylim(28, 104); ax.set_xlabel("Adversarial PP Distractor Depth (Unseen Lexicon)")
    ax.set_ylabel("Agreement Accuracy (%)")
    ax.set_title("(a) Meta-Llama-3.1-8B Deep SVA (Equal KV=9)")
    ax.grid(True, linestyle="--")
    ax.legend(loc="lower left", fontsize=7.6)

    # ---------- (b) WikiText-103 PPL vs 6-Task BLiMP Pareto Frontier ----------
    ax = axes[1]
    pts = [
        # (PPL, BLiMP6%, label, color, marker, dx, dy)
        (lm4["swa_w4"]["wikitext103_ppl"], lm4["swa_w4"]["blimp_avg6"]*100, "8B SWA-W4", C_SWA, "x", -6.5, -0.32),
        (lm4["swa_w8"]["wikitext103_ppl"], lm4["swa_w8"]["blimp_avg6"]*100, "8B SWA-W8", C_SWA, "s", 1.5, -0.25),
        (lm4["snapkv"]["wikitext103_ppl"], lm4["snapkv"]["blimp_avg6"]*100, "8B SnapKV-9", C_SNAP, "v", -16.8, -0.12),
        (lm4["full"]["wikitext103_ppl"], lm4["full"]["blimp_avg6"]*100, "8B Full-Attn", C_FULL, "o", 1.8, -0.10),
        (lm4["kv_ptr_h4"]["wikitext103_ppl"]["median"], lm4["kv_ptr_h4"]["blimp_avg6"]["median"]*100, "8B TapeKV 1.0", C_V1, "D", 1.8, -0.10),
        (lm5["tapekv2_sva_plus_wt_h4"]["wikitext103_ppl"]["median"], lm5["tapekv2_sva_plus_wt_h4"]["blimp_avg6"]["median"]*100, "8B TapeKV 2.0", C_V2, "*", -3.5, -0.68),
    ]
    qm4 = d4b["models"]["qwen25_3b"]["methods"]
    qm5 = d5b["models"]["qwen25_3b"]["methods"]
    pts_q = [
        (qm4["kv_ptr_h4"]["wikitext103_ppl"]["median"], qm4["kv_ptr_h4"]["blimp_avg6"]["median"]*100, "3B TapeKV 1.0", C_V1, "^", 1.8, 0.08),
        (qm5["tapekv2_sva_plus_wt_h4"]["wikitext103_ppl"]["median"], qm5["tapekv2_sva_plus_wt_h4"]["blimp_avg6"]["median"]*100, "3B TapeKV 2.0", C_V2, "P", -16.5, 0.16),
    ]
    for ppl, b6, lbl, col, mkr, dx, dy in pts + pts_q:
        ax.scatter([ppl], [b6], color=col, marker=mkr, s=110 if mkr in ("*", "P") else 62, zorder=5)
        ax.text(ppl + dx, b6 + dy, lbl, fontsize=8.0, fontweight="bold" if "2.0" in lbl else "normal", color=col)

    # Arrows showing 1.0 -> 2.0 Pareto leap!
    ax.annotate("", xy=(53.09, 88.83), xytext=(65.60, 88.22), arrowprops=dict(arrowstyle="->", color=C_V2, lw=1.8, ls="-"))
    ax.annotate("", xy=(48.03, 89.11), xytext=(62.60, 89.00), arrowprops=dict(arrowstyle="->", color=C_V2, lw=1.8, ls="--"))
    ax.set_xlim(12, 86); ax.set_ylim(84.6, 89.8)
    ax.set_xlabel("Official WikiText-103 Test PPL (Lower = Better)")
    ax.set_ylabel("All 6 Official BLiMP Tasks Avg (%, 1,800 Pairs)")
    ax.set_title("(b) WikiText-103 PPL vs BLiMP-6 Pareto Jump (1.0 -> 2.0)")
    ax.grid(True, linestyle="--")

    # ---------- (c) White-Box Syntactic Action Profile (TapeKV 2.0, Frozen 3B & 8B) ----------
    ax = axes[2]
    roles = ["Det_Init", "Head_Subj", "Prep", "Det_PP", "Distractor\nNoun", "Main_Verb"]
    r_keys = ["Det_Init", "Head_Subj", "Prep", "Det_PP", "Distractor_Noun", "Main_Verb"]
    wb_q = d5b["models"]["qwen25_3b"]["whitebox_sva_seed0"]
    wb_l = d5b["models"]["llama31_8b"]["whitebox_sva_seed0"]
    pq = [wb_q[k]["p_push"] * 100 for k in r_keys]
    pl = [wb_l[k]["p_push"] * 100 for k in r_keys]

    xr = np.arange(len(roles))
    wr = 0.36
    b1 = ax.bar(xr - wr / 2, pq, width=wr, label="Qwen2.5-3B (0.0011% ctrl)", color=C_SNAP, alpha=0.88)
    b2 = ax.bar(xr + wr / 2, pl, width=wr, label="Llama-3.1-8B (0.0008% ctrl)", color=C_V2, alpha=0.92)
    for bar, v in zip(b1, pq):
        if v > 5:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color=C_SNAP, fontweight="bold")
    for bar, v in zip(b2, pl):
        if v > 5:
            ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, color=C_V2, fontweight="bold")

    ax.annotate("0.0% PUSH (100% NOOP!)\non BOTH 3B & 8B", xy=(4, 2.5), xytext=(1.78, 59),
                arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.6), fontsize=8.4, fontweight="bold", color="#1e8449",
                bbox=dict(boxstyle="round,pad=0.25", fc="#eafaf1", ec="#27ae60", lw=0.9))
    ax.set_xticks(xr); ax.set_xticklabels(roles, fontsize=8.5)
    ax.set_ylim(0, 115); ax.set_ylabel("Learned Action P(PUSH) (%)")
    ax.set_title("(c) White-Box TapeKV 2.0 Policy (Zero POS/Subj Labels)")
    ax.grid(axis="y", linestyle="--")
    ax.legend(loc="upper right", fontsize=8.0)

    out_p = os.path.join(fig_dir, "fig_a100_6_tapekv2_blimp6_sva_whitebox.png")
    fig.savefig(out_p, dpi=300)
    plt.close(fig)
    print(f"Saved {out_p}")


if __name__ == "__main__":
    res_d = sys.argv[1] if len(sys.argv) > 1 else r"e:\清华\2026F\形式语言与自动机-刘洋\神经图灵机\rb-ptm\results"
    fig_d = sys.argv[2] if len(sys.argv) > 2 else r"e:\清华\2026F\形式语言与自动机-刘洋\神经图灵机\rb-ptm\figures"
    os.makedirs(fig_d, exist_ok=True)
    plot_fig5(res_d, fig_d)
    plot_fig6(res_d, fig_d)
