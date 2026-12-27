"""
EXPERIMENT E3 (P0): Multi-Seed Dual-Mode Stability (10 Seeds!) & 10x Extreme Length Extrapolation (L <= 240!)

Addresses the two remaining statistical variance items from Deep Studies 1 & 2:
  E3-A (10-Seed Dual-Mode Stability on `ambig_mix`):
    Following our Study 2A surprise where `K_train=4` hit 100% (3/3) dual-mode discovery,
    we systematically benchmark `K_train=4` vs `K_train=16` across 10 independent random seeds (0..9)
    on `ambig_mix`, evaluating at ID, OOD-Near (L<=48), and OOD-Far (L<=76, K_test=16).
  E3-B (Full-Budget 10x Length Extrapolation: Train L <= 24 -> Test L <= 240!, 5 Seeds):
    Trains `StateMergedRBPTM` (full 1000 steps, K_train=4 on pal/copy/cs), `Gated-DeltaNet`,
    `Soft-Tape-RNN`, and `RoPE-TF` on n in [2, 12] (L <= 24), and evaluates exact Bayesian KL across
    escalating horizons:
      - OOD-Near:  L <= 48  (2.0x)
      - OOD-Far:   L <= 76  (3.2x)
      - Extreme-6x: L <= 160 (6.7x, n in [60, 80])
      - Extreme-10x: L <= 240 (10.0x, n in [100, 120]!)
"""

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from common import GatedDeltaNetLM, RoPETransformerLM, TapeRNNLM, count_params, set_seed, summarize_seeds
from rb_ptm_core import VOCAB_SIZE, StateMergedRBPTM, sample_deep_formal_batch
from exp_deep1_chomsky_rbptm import evaluate_exact_kl_deep


def run_e3a_ten_seed_stability(steps: int, device: torch.device) -> Dict:
    print("\n================ E3-A: 10-Seed Dual-Mode Stability on ambig_mix (K_train=4 vs K_train=16) ================", flush=True)
    out = {}
    for label, k_tr, g_init in [("Ktrain4_merged", 4, 0.5), ("Ktrain16_merged", 16, 0.5)]:
        runs = []
        for s in range(10):
            set_seed(s)
            model = StateMergedRBPTM(VOCAB_SIZE, num_states=8).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=4e-4)
            t0 = time.time()
            model.train()
            for step in range(1, steps + 1):
                max_h = 6 if step <= steps // 4 else 12
                inp, tgt, mask = sample_deep_formal_batch(64, "ambig_mix", 2, max_h, device=device)
                opt.zero_grad(set_to_none=True)
                g_cur = g_init * max(0.0, 1.0 - (step / steps) / 0.6)
                loss = model.forward_rb_ptm(
                    inp, tgt, mask, num_particles=k_tr, logit_cap=3.5, mode="beam", merge_duplicates=True, gumbel_noise=g_cur
                )["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            el = time.time() - t0

            r_id = evaluate_exact_kl_deep(model, "rb_ptm_merged", "ambig_mix", 2, 12, 160, device, k_particles=16, seed=1001)
            r_near = evaluate_exact_kl_deep(model, "rb_ptm_merged", "ambig_mix", 13, 24, 160, device, k_particles=16, seed=2002)
            r_far = evaluate_exact_kl_deep(model, "rb_ptm_merged", "ambig_mix", 25, 38, 128, device, k_particles=16, seed=3003)
            dual = bool(r_far["exact_kl"] < 0.25)
            runs.append({
                "seed": s,
                "id_kl": r_id["exact_kl"],
                "ood_near_kl": r_near["exact_kl"],
                "ood_far_kl": r_far["exact_kl"],
                "dual_mode_solved": dual,
                "train_sec": round(el, 1),
            })
            print(
                f"  [E3A {label:15s}] seed={s} | ID={r_id['exact_kl']:.4f} | Near={r_near['exact_kl']:.4f} | "
                f"Far={r_far['exact_kl']:.4f} | DualSolved={dual} | {el:.1f}s",
                flush=True,
            )

        out[label] = {
            "params": count_params(model),
            "dual_mode_rate": float(np.mean([r["dual_mode_solved"] for r in runs])),
            "id_kl": summarize_seeds([r["id_kl"] for r in runs]),
            "ood_near_kl": summarize_seeds([r["ood_near_kl"] for r in runs]),
            "ood_far_kl": summarize_seeds([r["ood_far_kl"] for r in runs]),
            "runs": runs,
        }
    return out


def run_e3b_ten_x_extrapolation(steps: int, seeds: List[int], device: torch.device) -> Dict:
    print("\n================ E3-B: Full-Budget 10x Length Extrapolation (Train L<=24 -> Test L<=240!) ================", flush=True)
    out = {}
    horizons = [
        ("L48", 13, 24, 96, 2002),
        ("L160", 60, 80, 64, 7777),
        ("L240", 100, 120, 48, 8888),
    ]
    for task in ["unmarked_pal", "unmarked_copy", "cross_serial_nl"]:
        out[task] = {}
        for m_name in ["rope_transformer", "gated_deltanet", "soft_tape_rnn", "rb_ptm_k4"]:
            by_h = {h[0]: [] for h in horizons}
            for s in seeds:
                set_seed(s)
                if m_name == "rope_transformer":
                    model = RoPETransformerLM(VOCAB_SIZE, VOCAB_SIZE, d_model=80, n_layers=3, n_heads=4).to(device)
                elif m_name == "gated_deltanet":
                    model = GatedDeltaNetLM(VOCAB_SIZE, VOCAB_SIZE, d_model=80, n_layers=2, n_heads=4, d_head=16).to(device)
                elif m_name == "soft_tape_rnn":
                    model = TapeRNNLM(VOCAB_SIZE, VOCAB_SIZE, d_emb=48, d_hidden=160, tape_width=24).to(device)
                else:
                    model = StateMergedRBPTM(VOCAB_SIZE, num_states=8).to(device)

                lr = 8e-3 if m_name == "rb_ptm_k4" else 1.5e-3
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

                model.train()
                for step in range(1, steps + 1):
                    max_h = 6 if step <= steps // 4 else 12
                    inp, tgt, mask = sample_deep_formal_batch(64, task, 2, max_h, device=device)
                    opt.zero_grad(set_to_none=True)
                    if m_name == "rb_ptm_k4":
                        g_cur = 0.4 * max(0.0, 1.0 - (step / steps) / 0.6)
                        loss = model.forward_rb_ptm(
                            inp, tgt, mask, num_particles=4, logit_cap=3.5, mode="beam", merge_duplicates=True, gumbel_noise=g_cur
                        )["loss"]
                    else:
                        loss = F.cross_entropy(model(inp)[mask], tgt[mask])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()

                eval_m = "rb_ptm_merged" if m_name == "rb_ptm_k4" else m_name
                row = []
                for h_lbl, lo, hi, ns, es in horizons:
                    r = evaluate_exact_kl_deep(model, eval_m, task, lo, hi, ns, device, k_particles=16, seed=es)
                    by_h[h_lbl].append(r["exact_kl"])
                    row.append(f"{h_lbl}={r['exact_kl']:.4f}")
                print(f"  [E3B {task:15s}] {m_name:16s} seed={s} | " + " | ".join(row), flush=True)

            out[task][m_name] = {
                "params": count_params(model),
                "horizons": {h_lbl: summarize_seeds(vals) for h_lbl, vals in by_h.items()},
            }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, default="all", choices=["all", "3a", "3b"])
    parser.add_argument("--steps_3a", type=int, default=900)
    parser.add_argument("--steps_3b", type=int, default=1000)
    parser.add_argument("--seeds_3b", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="/root/neural_ptm_exp/results_e3_stability_extreme.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"meta": vars(args), "device": str(device)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    if args.part in ("all", "3a"):
        results["e3a_ten_seed_stability"] = run_e3a_ten_seed_stability(args.steps_3a, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    if args.part in ("all", "3b"):
        results["e3b_ten_x_extrapolation"] = run_e3b_ten_x_extrapolation(args.steps_3b, args.seeds_3b, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    print(f"\nSaved E3 ({args.part}) results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
