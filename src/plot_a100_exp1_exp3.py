"""
Publication-grade 300-DPI figure generation for A100-80GB Experiments 1 & 3:
  - fig_a100_1_modern_llms_ruler.png       (Exp 1A: Frozen Qwen2.5-3B & Meta-Llama-3.1-8B SVA, Official BLiMP,
                                            Official WikiText-103 Zero-Forgetting; Exp 1B: RULER L=128..1024 8x OOD)
  - fig_a100_2_stability_multipointers.png (Exp 3A: 10-Seed ambig_mix 50% -> 100% Breakthrough;
                                            Exp 3B-1: Multi-Pointer Real Python 3.12; Exp 3B-2: H=2 Garden-Path)
"""

import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9.8,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.6,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.6,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def plot_a100_exp1(res_dir: str, fig_dir: str):
    p_1a = os.path.join(res_dir, "results_a100_exp1a_modern_llms.json")
    p_qw = os.path.join(res_dir, "results_a100_exp1a_qwen25_native_sink.json")
    p_1b = os.path.join(res_dir, "results_a100_exp1b_ruler_v2.json")
    if not (os.path.exists(p_1a) and os.path.exists(p_qw) and os.path.exists(p_1b)):
        print("[Skip fig_a100_1] Missing Exp 1 JSONs")
        return

    d1a = json.load(open(p_1a, encoding="utf-8"))
    dqw = json.load(open(p_qw, encoding="utf-8"))
    d1b = json.load(open(p_1b, encoding="utf-8"))

    qw = dqw["methods"]
    ll = d1a["models"]["llama31_8b"]["methods"]

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.6))
    depths = [0, 1, 2, 3, 4, 5]

    # Panel (a): Unseen-Lexicon English SVA on Frozen Qwen2.5-3B & Meta-Llama-3.1-8B
    ax = axes[0, 0]
    ax.plot(depths, [ll["full_attn"]["sva"][f"D{d}"] for d in depths], marker="D", ls=":", lw=1.7, color="#4C72B0", label="Llama-3.1-8B Full-Attn (Ceiling)")
    ax.plot(depths, [qw["full_attn"]["sva"][f"D{d}"] for d in depths], marker="d", ls=":", lw=1.5, color="#64B5CD", label="Qwen2.5-3B Full-Attn (Ceiling)")
    ax.plot(depths, [ll["streaming_swa_w4"]["sva"][f"D{d}"] for d in depths], marker="s", ls="--", lw=1.8, color="#937860", label="Llama-3.1-8B StreamingLLM-W4")
    ax.plot(depths, [qw["streaming_swa_w4"]["sva"][f"D{d}"] for d in depths], marker="v", ls="--", lw=1.7, color="#B5A18E", label="Qwen2.5-3B StreamingLLM-W4")
    ax.plot(depths, [ll["residual_mlp_adapter"]["sva"][f"D{d}"]["median"] for d in depths], marker="^", ls="-.", lw=1.6, color="#DD8452", label="Llama-8B + ResMLP (266K)")
    ax.plot(depths, [ll["kv_ptr_rbptm_h4"]["sva"][f"D{d}"]["median"] for d in depths], marker="o", ls="-", lw=2.8, color="#8C1515", label="Llama-8B + KV-Ptr H=4 (0.0008%)")
    ax.plot(depths, [qw["kv_ptr_rbptm_h4"]["sva"][f"D{d}"]["median"] for d in depths], marker="o", ls="-", lw=2.5, color="#C44E52", label="Qwen-3B + KV-Ptr H=4 (0.0011%)")
    ax.axvline(2, color="gray", ls="-.", alpha=0.6)
    ax.text(2.06, 0.14, "Train D<=2\nOOD D=3..5 ->", fontsize=7.5, color="#444444")
    ax.set_xticks(depths); ax.set_xticklabels([f"D={d}" for d in depths])
    ax.set_ylim(0.10, 1.07)
    ax.set_xlabel("Adversarial Opposite-Number PP Attractors (Unseen Lexicon)")
    ax.set_ylabel("Unseen-Lexicon English SVA Accuracy")
    ax.set_title("(a) Exp 1A: Frozen 3B & 8B LLMs + 0.001% KV-Pointer SVA", fontweight="bold")
    ax.legend(fontsize=6.8, loc="lower left", framealpha=0.92, ncol=1)

    # Panel (b): Official BLiMP 100% Zero-Shot Transfer (600 Minimal Pairs)
    ax = axes[0, 1]
    groups = [
        ("Qwen-3B\nRel-Noun", qw, "distractor_agreement_relational_noun"),
        ("Qwen-3B\nRel-Clause", qw, "distractor_agreement_relative_clause"),
        ("Llama-8B\nRel-Noun", ll, "distractor_agreement_relational_noun"),
        ("Llama-8B\nRel-Clause", ll, "distractor_agreement_relative_clause"),
    ]
    m_specs = [
        ("full_attn", "Full-Attn (Ceiling)", "#4C72B0"),
        ("streaming_swa_w4", "StreamingLLM-W4", "#937860"),
        ("residual_mlp_adapter", "+ ResMLP Adapter", "#DD8452"),
        ("kv_ptr_rbptm_h1", "+ KV-Ptr H=1 (0.001%)", "#C44E52"),
        ("kv_ptr_rbptm_h4", "+ KV-Ptr H=4 (0.001%)", "#8C1515"),
    ]
    x = np.arange(len(groups))
    w = 0.16
    for mi, (mk, ml, mc) in enumerate(m_specs):
        vals = []
        for _, md, bt in groups:
            v = md[mk]["blimp_zeroshot"][bt]
            vals.append(v["median"] if isinstance(v, dict) else v)
        off = (mi - 2.0) * w
        ax.bar(x + off, vals, w, color=mc, alpha=0.92, label=ml)
        if mk == "kv_ptr_rbptm_h4":
            for gi, val in enumerate(vals):
                ax.text(gi + off, val + 0.012, f"{val*100:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#8C1515")
    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups], fontsize=8.2)
    ax.set_ylim(0.35, 1.03)
    ax.set_ylabel("Official BLiMP Zero-Shot Accuracy (300 pairs each)")
    ax.set_title("(b) Exp 1A: 100% Zero-Shot Official BLiMP Transfer", fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right", framealpha=0.92)

    # Panel (c): Official WikiText-103 Test Set Perplexity (Zero Catastrophic Forgetting!)
    ax = axes[1, 0]
    m_wt = [
        ("full_attn", "Full-Attn\n(Ceiling)", "#4C72B0"),
        ("kv_ptr_rbptm_h4", "KV-Ptr H=4\n(Ours)", "#8C1515"),
        ("kv_ptr_rbptm_h1", "KV-Ptr H=1\n(Ours)", "#C44E52"),
        ("streaming_swa_w4", "Streaming\nW=4", "#937860"),
        ("residual_mlp_adapter", "ResMLP\nAdapter", "#DD8452"),
    ]
    x = np.arange(len(m_wt))
    w = 0.36
    qw_p = [qw[mk]["wikitext103_ppl"]["median"] if isinstance(qw[mk]["wikitext103_ppl"], dict) else qw[mk]["wikitext103_ppl"] for mk, _, _ in m_wt]
    ll_p = [ll[mk]["wikitext103_ppl"]["median"] if isinstance(ll[mk]["wikitext103_ppl"], dict) else ll[mk]["wikitext103_ppl"] for mk, _, _ in m_wt]
    ax.bar(x - w / 2, qw_p, w, color="#4C72B0", alpha=0.88, label="Qwen2.5-3B (3.09B Frozen)")
    ax.bar(x + w / 2, ll_p, w, color="#8C1515", alpha=0.92, label="Meta-Llama-3.1-8B (8.03B Frozen)")
    ax.set_yscale("log")
    for i, (qv, lv) in enumerate(zip(qw_p, ll_p)):
        ax.text(i - w / 2, qv * 1.18, f"{qv:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight=("bold" if i == 1 else "normal"))
        ax.text(i + w / 2, lv * 1.18, f"{lv:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight=("bold" if i == 1 else "normal"), color=("#8C1515" if i == 1 else "black"))
    ax.set_xticks(x); ax.set_xticklabels([l for _, l, _ in m_wt], fontsize=7.8)
    ax.set_ylim(10, max(max(qw_p), max(ll_p)) * 3.8)
    ax.set_ylabel("Official WikiText-103 Test PPL (Log, Lower = Better)")
    ax.set_title("(c) Exp 1A: Zero Catastrophic Forgetting on WikiText-103", fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left")

    # Panel (d): Exp 1B Long-Context RULER WikiText-103 Haystack (L_train=128 -> L=1024, 8x OOD!)
    ax = axes[1, 1]
    Ls = [128, 256, 512, 1024]
    Lks = [f"L{L}" for L in Ls]
    q1k = d1b["models"]["qwen25_3b"]["tasks"]["ruler_1key"]
    l1k = d1b["models"]["llama31_8b"]["tasks"]["ruler_1key"]
    q2k = d1b["models"]["qwen25_3b"]["tasks"]["ruler_2key"]
    l2k = d1b["models"]["llama31_8b"]["tasks"]["ruler_2key"]

    ax.plot(Ls, [q1k["streaming_swa_w32"][k]["em"] * 100 for k in Lks], marker="s", ls="--", lw=2.0, color="#937860", label="StreamingLLM (S=4, W=32): 0.0%")
    ax.plot(Ls, [q1k["kv_ptr_block_h4"]["by_L"][k]["em"]["median"] * 100 for k in Lks], marker="o", ls="-", lw=2.8, color="#8C1515", label="Qwen-3B RULER-1Key H=4 (0.002%)")
    ax.plot(Ls, [l1k["kv_ptr_block_h4"]["by_L"][k]["em"]["median"] * 100 for k in Lks], marker="D", ls="-.", lw=2.4, color="#C44E52", label="Llama-8B RULER-1Key H=4 (0.0016%)")
    ax.plot(Ls, [q2k["kv_ptr_block_h4"]["by_L"][k]["em"]["median"] * 100 for k in Lks], marker="^", ls="-", lw=2.2, color="#4C72B0", label="Qwen-3B RULER-2Key H=4 (<=4.7% KV)")
    ax.plot(Ls, [l2k["kv_ptr_block_h4"]["by_L"][k]["em"]["median"] * 100 for k in Lks], marker="v", ls="--", lw=2.0, color="#55A868", label="Llama-8B RULER-2Key H=4 (<=4.7% KV)")
    ax.axvline(128, color="gray", ls=":", alpha=0.7)
    ax.text(136, 22, "Train L=128\nZero-Shot\n2x..8x OOD ->", fontsize=7.4, color="#444444")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ls); ax.set_xticklabels([f"L={L}\n({L//128}x)" for L in Ls])
    ax.set_ylim(-5, 114)
    ax.set_xlabel("Real WikiText-103 Haystack Length (Zero Needle Supervision!)")
    ax.set_ylabel("Exact-Match 5-Digit Passkey Accuracy (%)")
    ax.set_title("(d) Exp 1B: RULER Real WikiText Haystack (8x OOD to L=1024!)", fontweight="bold")
    ax.legend(fontsize=6.9, loc="lower right", bbox_to_anchor=(0.99, 0.06), framealpha=0.94)

    plt.tight_layout(h_pad=2.2, w_pad=1.8)
    out = os.path.join(fig_dir, "fig_a100_1_modern_llms_ruler.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


def plot_a100_exp3(res_dir: str, fig_dir: str):
    p_e3 = os.path.join(res_dir, "results_e3_stability_extreme.json")
    p_3a = os.path.join(res_dir, "results_a100_exp3a_ambig_stability.json")
    p_3b = os.path.join(res_dir, "results_a100_exp3b_multipointers.json")
    p_4b = os.path.join(res_dir, "results_e4b_real_python.json")
    p_1b = os.path.join(res_dir, "results_e1b_gp_legal.json")
    if not (os.path.exists(p_3a) and os.path.exists(p_3b)):
        print("[Skip fig_a100_2] Missing Exp 3A or 3B JSONs")
        return

    e3 = json.load(open(p_e3, encoding="utf-8")) if os.path.exists(p_e3) else None
    d3a = json.load(open(p_3a, encoding="utf-8"))
    d3b = json.load(open(p_3b, encoding="utf-8"))
    d4b = json.load(open(p_4b, encoding="utf-8")) if os.path.exists(p_4b) else None
    d1b = json.load(open(p_1b, encoding="utf-8")) if os.path.exists(p_1b) else None

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))

    # Panel (a): Exp 3A 10-Seed ambig_mix Dual-Mode Breakthrough (50% -> 100%!)
    ax = axes[0]
    cols_3a = []
    if e3 and "e3a_ten_seed_stability" in e3:
        cols_3a.append(("Vanilla E3-A\nK=4 (10s)", e3["e3a_ten_seed_stability"]["Ktrain4_merged"], "#937860"))
        cols_3a.append(("Vanilla E3-A\nK=16 (10s)", e3["e3a_ten_seed_stability"]["Ktrain16_merged"], "#DD8452"))
    for vk, vl, vc in [("symbreak_ent_k8", "SymBreak+Ent\nK=8 (Ours, 10s)", "#8C1515"), ("symbreak_ent_k12", "SymBreak+Ent\nK=12 (Ours, 10s)", "#4C72B0")]:
        if vk in d3a.get("variants", {}):
            cols_3a.append((vl, d3a["variants"][vk], vc))

    for i, (lbl, obj, col) in enumerate(cols_3a):
        ys = [r["ood_far_kl"] for r in obj["runs"]]
        med = obj["ood_far_kl"]["median"]
        rate = obj["dual_mode_rate"] * 100.0
        n_ok = sum(1 for r in obj["runs"] if r["dual_mode_solved"])
        ax.bar(i, med, width=0.52, color=col, alpha=0.28, edgecolor="#333333", lw=1.1)
        rng = np.random.RandomState(42 + i)
        dual_y = [y for y in ys if y < 0.25]
        sing_y = [y for y in ys if y >= 0.25]
        if dual_y:
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(dual_y)), dual_y, s=42, color="#55A868", edgecolor="black", lw=0.6, zorder=5, label=("Dual (<0.25)" if i == 0 else None))
        if sing_y:
            ax.scatter(i + rng.uniform(-0.15, 0.15, len(sing_y)), sing_y, s=42, color="#DD8452", marker="s", edgecolor="black", lw=0.6, zorder=5, label=("Single-Mode" if i == 0 else None))
        ax.text(i, max(ys) + 0.04, f"Med {med:.3f}\n{rate:.0f}% ({n_ok}/{len(ys)})", ha="center", va="bottom", fontsize=7.3, fontweight=("bold" if rate >= 90 else "normal"))
    ax.axhline(0.25, color="#55A868", ls="--", lw=1.2, alpha=0.7)
    ax.axhline(0.955, color="#8172B3", ls="-.", lw=1.4, alpha=0.8, label="ND-Stack O(T^3) (0.96)")
    ax.set_xticks(range(len(cols_3a)))
    ax.set_xticklabels([c[0] for c in cols_3a], fontsize=7.6)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Ambig-Mix OOD-Far (L<=76) Exact KL")
    ax.set_title("(a) Exp 3A: 10-Seed Dual-Mode Rate (50% -> 100%!)", fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper right")

    # Panel (b): Exp 3B-1 Multi-Pointer (H=1,2 + W=6) on Real Python 3.12 Stdlib (714 Files)
    ax = axes[1]
    py_items = []
    if d4b:
        py_items.append(("RoPE-TF\n(322K)", d4b["models"]["rope_transformer"]["ood_ppl"]["median"], d4b["models"]["rope_transformer"]["ood_close_acc"]["median"], d4b["models"]["rope_transformer"]["ood_nonparen_acc"]["median"], "#4C72B0"))
        py_items.append(("DeltaNet\n(225K)", d4b["models"]["gated_deltanet"]["ood_ppl"]["median"], d4b["models"]["gated_deltanet"]["ood_close_acc"]["median"], d4b["models"]["gated_deltanet"]["ood_nonparen_acc"]["median"], "#DD8452"))
        py_items.append(("Soft-Tape\n(252K)", d4b["models"]["soft_tape_rnn"]["ood_ppl"]["median"], d4b["models"]["soft_tape_rnn"]["ood_close_acc"]["median"], d4b["models"]["soft_tape_rnn"]["ood_nonparen_acc"]["median"], "#55A868"))
        py_items.append(("RB H=1,W=2\n(214K, E4b)", d4b["models"]["oracle_rb_ptm"]["ood_ppl"]["median"], d4b["models"]["oracle_rb_ptm"]["ood_close_acc"]["median"], d4b["models"]["oracle_rb_ptm"]["ood_nonparen_acc"]["median"], "#C44E52"))
    v3b = d3b.get("exp3b1_real_python_multipointers", {}).get("variants", {})
    if "rb_ptm_h1_w6" in v3b:
        py_items.append(("RB H=1,W=6\n(214K)", v3b["rb_ptm_h1_w6"]["ood_ppl"]["median"], v3b["rb_ptm_h1_w6"]["ood_close_acc"]["median"], v3b["rb_ptm_h1_w6"]["ood_nonparen_acc"]["median"], "#937860"))
    if "rb_ptm_h2_w6" in v3b:
        py_items.append(("RB H=2,W=6\n(235K, Ours)", v3b["rb_ptm_h2_w6"]["ood_ppl"]["median"], v3b["rb_ptm_h2_w6"]["ood_close_acc"]["median"], v3b["rb_ptm_h2_w6"]["ood_nonparen_acc"]["median"], "#8C1515"))

    x = np.arange(len(py_items))
    w = 0.36
    cl_v = [it[2] for it in py_items]
    np_v = [it[3] for it in py_items]
    ax.bar(x - w / 2, cl_v, w, color="#4C72B0", alpha=0.88, label="OOD Close Acc (All)")
    ax.bar(x + w / 2, np_v, w, color="#8C1515", alpha=0.90, label="OOD Non-Paren Acc (] / })")
    for i, it in enumerate(py_items):
        ax.text(i - w / 2, it[2] + 0.012, f"{it[2]:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight=("bold" if i == len(py_items) - 1 else "normal"))
        ax.text(i + w / 2, it[3] + 0.012, f"{it[3]:.3f}", ha="center", va="bottom", fontsize=6.7, fontweight=("bold" if i == len(py_items) - 1 else "normal"))
    ax.set_xticks(x); ax.set_xticklabels([it[0] for it in py_items], fontsize=7.0)
    ax.set_ylim(0.50, 1.04)
    ax.set_ylabel("Real Python 3.12 OOD-Deep (D>=3) Accuracy")
    ax.set_title("(b) Exp 3B-1: Multi-Pointer Real Python 3.12 (714 Files)", fontweight="bold")
    ax.legend(fontsize=7.2, loc="lower right")

    # Panel (c): Exp 3B-2 H=2 Multi-Pointer on Unbracketed Garden-Path (D1..D4 PPL)
    ax = axes[2]
    ds = [1, 2, 3, 4]
    if d1b:
        ys_e1b = [d1b["by_depth"][f"D{d}"]["ppl"]["median"] for d in ds]
        ax.plot(ds, ys_e1b, marker="s", ls="--", lw=2.0, color="#4C72B0", label="E1-B Single-Stack H=1 (316K)")
    else:
        ys_e1b = [0.0]
    gp_h2 = d3b.get("exp3b2_garden_path_h2", {})
    ys_h2 = [0.0]
    if gp_h2 and "by_depth" in gp_h2:
        ys_h2 = [gp_h2["by_depth"][f"D{d}"]["ppl"]["median"] for d in ds]
        ag_h2 = [gp_h2["by_depth"][f"D{d}"]["agree_acc"]["median"] for d in ds]
        p_any = gp_h2["ood_ptr_s0_anyhead"]["median"]
        ax.plot(ds, ys_h2, marker="o", ls="-", lw=2.6, color="#8C1515", label=f"Exp 3B-2 H=2 + Div (PtrS0={p_any:.3f})")
        for d, yv, ag in zip(ds, ys_h2, ag_h2):
            ax.text(d, yv + max(ys_h2) * 0.045, f"{yv:.1f}\n(Agr={ag:.2f})", ha="center", va="bottom", fontsize=7.0, color="#8C1515", fontweight="bold")
    ax.set_ylim(0, max(max(ys_e1b), max(ys_h2)) * 1.32)
    ax.set_xlim(0.68, 4.32)
    ax.set_xticks(ds); ax.set_xticklabels([f"D={d}" for d in ds])
    ax.set_xlabel("Unbracketed Reduced-Relative Garden-Path Depth")
    ax.set_ylabel("OOD Token Perplexity (Lower = Better)")
    ax.set_title("(c) Exp 3B-2: H=2 Garden-Path (Confirms Thm. 2 Barrier)", fontweight="bold")
    ax.legend(fontsize=7.2, loc="upper left")

    plt.tight_layout(w_pad=1.6)
    out = os.path.join(fig_dir, "fig_a100_2_stability_multipointers.png")
    plt.savefig(out, bbox_inches="tight")
    plt.close()
    print(f"Saved {out}")


if __name__ == "__main__":
    res_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    fig_dir = os.path.join(res_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    plot_a100_exp1(res_dir, fig_dir)
    plot_a100_exp3(res_dir, fig_dir)
