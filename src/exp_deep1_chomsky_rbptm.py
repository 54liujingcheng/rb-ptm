"""
DEEP STUDY 1: Full 5-Seed Comparative Benchmark of State-Merged Beam-FIVO RB-PTM
Across 4 Escalating Chomsky/Linguistic Ambiguity Benchmarks!

Tasks (all with EXACT analytical ground-truth conditional distributions P*):
  1. `unmarked_pal`    (CFL, ambiguous split):          w w^R
  2. `unmarked_copy`   (CSL, beyond CFL):               w w
  3. `ambig_mix`       (CSL + dual-mode ambiguous):     0.5 w w^R + 0.5 w w
  4. `cross_serial_nl` (MCSL, Shieber 1985 Swiss-German): u v u v (u in {a,b}^n, v in {c,d}^m)

Models (6 strong architectures, 5 independent random seeds each):
  1. `rope_transformer` (157K params)
  2. `coconut_tf`       (130K params, continuous latent-thought superposition loops)
  3. `gated_deltanet`   (96K params, ICLR 2025 negative-eigenvalue linear RNN)
  4. `soft_tape_rnn`    (119K params, Deletang ICLR 2023 cyclic-shift differentiable tape)
  5. `nd_stack_rnn`     (DuSell & Chiang ICLR 2022/2023 exact O(T^3) Lang-DP Nondeterministic Stack!)
  6. `rb_ptm_merged`    (ONLY ~2.3K params! State-Merged Differentiable Beam-FIVO RB-PTM!)

Evaluation Horizons (trained ONLY on half-length n in [2, 12], L <= 24):
  - ID:       n in [2, 12]   (L <= 24)
  - OOD-Near: n in [13, 24]  (L <= 48)
  - OOD-Far:  n in [25, 38]  (L <= 76)
Plus full Test-Time Particle Scaling K in {1, 2, 4, 8, 16, 32, 64} (Beam & Stochastic SMC)!
"""

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    GatedDeltaNetLM,
    RoPETransformerLM,
    TapeRNNLM,
    count_params,
    set_seed,
    summarize_seeds,
)
from rb_ptm_core import (
    VOCAB_SIZE,
    CoconutLatentTF,
    NDStackRNNLM,
    StateMergedRBPTM,
    exact_analytical_next_dists,
    sample_deep_formal_batch,
)


def build_study1_model(model_name: str, device: torch.device) -> nn.Module:
    if model_name == "rope_transformer":
        return RoPETransformerLM(VOCAB_SIZE, VOCAB_SIZE, d_model=80, n_layers=3, n_heads=4).to(device)
    elif model_name == "coconut_tf":
        return CoconutLatentTF(VOCAB_SIZE, VOCAB_SIZE, d_model=80, n_layers=2, n_heads=4, n_loops=3).to(device)
    elif model_name == "gated_deltanet":
        return GatedDeltaNetLM(VOCAB_SIZE, VOCAB_SIZE, d_model=80, n_layers=2, n_heads=4, d_head=16).to(device)
    elif model_name == "soft_tape_rnn":
        return TapeRNNLM(VOCAB_SIZE, VOCAB_SIZE, d_emb=48, d_hidden=160, tape_width=24).to(device)
    elif model_name == "nd_stack_rnn":
        return NDStackRNNLM(VOCAB_SIZE, d_emb=32, d_hidden=96, q_pda=4, gamma_pda=5).to(device)
    elif model_name == "rb_ptm_merged":
        return StateMergedRBPTM(VOCAB_SIZE, num_states=8).to(device)
    else:
        raise ValueError(model_name)


def evaluate_exact_kl_deep(
    model: nn.Module,
    model_name: str,
    task: str,
    min_half: int,
    max_half: int,
    n_samples: int,
    device: torch.device,
    k_particles: int = 16,
    rb_mode: str = "beam",
    seed: int = 1001,
    merge_duplicates: bool = True,
) -> Dict[str, float]:
    rng_st = np.random.get_state()
    np.random.seed(seed)
    inp, tgt, mask = sample_deep_formal_batch(n_samples, task, min_half, max_half, device=device)
    np.random.set_state(rng_st)

    model.eval()
    bs = 32 if (model_name == "nd_stack_rnn" and max_half >= 25) else 64
    all_lp = []
    ents = []
    with torch.no_grad():
        for i in range(0, n_samples, bs):
            ib, tb, mb = inp[i:i + bs], tgt[i:i + bs], mask[i:i + bs]
            if model_name == "rb_ptm_merged":
                out = model.forward_rb_ptm(ib, tb, mb, num_particles=k_particles, mode=rb_mode, merge_duplicates=merge_duplicates)
                all_lp.append(out["pred_log_probs"].cpu().numpy())
                ents.append(out["mean_act_ent"])
            else:
                lp = F.log_softmax(model(ib), dim=-1).cpu().numpy()
                all_lp.append(lp)

    lp = np.concatenate(all_lp, axis=0)
    tgt_np, mask_np = tgt.cpu().numpy(), mask.cpu().numpy()

    kls, mnlls, tnlls = [], [], []
    for i in range(n_samples):
        L = int(mask_np[i].sum())
        seq = tgt_np[i, :L - 1].tolist()
        t_nll, true_dists = exact_analytical_next_dists(seq, task, min_half, max_half)
        tnlls.append(t_nll)
        skl, sm = 0.0, 0.0
        for t in range(L):
            pt = true_dists[t]
            nz = pt > 1e-15
            skl += max(float(np.sum(pt[nz] * (np.log(pt[nz]) - lp[i, t, nz]))), 0.0)
            sm -= float(lp[i, t, tgt_np[i, t]])
        kls.append(skl / L)
        mnlls.append(sm / L)

    res = {
        "exact_kl": float(np.mean(kls)),
        "model_nll": float(np.mean(mnlls)),
        "true_entropy": float(np.mean(tnlls)),
    }
    if ents:
        res["act_ent"] = float(np.mean(ents))
    return res


def train_study1_run(
    task: str,
    model_name: str,
    seed: int,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> Dict:
    set_seed(seed)
    model = build_study1_model(model_name, device)
    n_params = count_params(model)
    lr = 8e-3 if model_name == "rb_ptm_merged" else (2e-3 if model_name == "nd_stack_rnn" else 1.5e-3)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    # ND-Stack is O(T^3), so use batch_size=32 for speed parity on long sequences
    bs_tr = min(batch_size, 32) if model_name == "nd_stack_rnn" else batch_size

    t0 = time.time()
    model.train()
    for step in range(1, steps + 1):
        max_h = 6 if step <= steps // 4 else 12
        inp, tgt, mask = sample_deep_formal_batch(bs_tr, task, min_half=2, max_half=max_h, device=device)
        opt.zero_grad(set_to_none=True)

        if model_name == "rb_ptm_merged":
            # Gentle annealed Gumbel exploration on merged beam selection during first 60% steps
            prog = step / steps
            g_noise = 0.6 * max(0.0, 1.0 - prog / 0.6)
            out = model.forward_rb_ptm(
                inp, tgt, mask, num_particles=16, logit_cap=3.5, mode="beam", merge_duplicates=True, gumbel_noise=g_noise
            )
            loss = out["loss"]
        else:
            logits = model(inp)
            loss = F.cross_entropy(logits[mask], tgt[mask])

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    elapsed = time.time() - t0

    # Evaluate ID, OOD-Near, AND OOD-Far!
    id_res = evaluate_exact_kl_deep(model, model_name, task, 2, 12, 192, device, k_particles=16, seed=1001)
    ood_near = evaluate_exact_kl_deep(model, model_name, task, 13, 24, 192, device, k_particles=16, seed=2002)
    # OOD-Far (n in [25, 38], L up to 76!) — use 128 samples (64 for O(T^3) ND-Stack)
    n_far = 64 if model_name == "nd_stack_rnn" else 128
    ood_far = evaluate_exact_kl_deep(model, model_name, task, 25, 38, n_far, device, k_particles=16, seed=3003)

    run_dict = {
        "seed": seed,
        "params": n_params,
        "train_sec": round(elapsed, 1),
        "id": id_res,
        "ood_near": ood_near,
        "ood_far": ood_far,
    }

    if model_name == "rb_ptm_merged":
        scaling = {}
        for kt in [1, 2, 4, 8, 16, 32, 64]:
            r_near = evaluate_exact_kl_deep(model, model_name, task, 13, 24, 128, device, k_particles=kt, rb_mode="beam", seed=2002)
            r_smc = evaluate_exact_kl_deep(model, model_name, task, 13, 24, 128, device, k_particles=kt, rb_mode="smc", seed=2002) if kt in [1, 4, 16, 64] else None
            scaling[str(kt)] = {
                "beam_ood_near_kl": r_near["exact_kl"],
                "smc_ood_near_kl": r_smc["exact_kl"] if r_smc else None,
            }
        run_dict["particle_scaling"] = scaling

    return run_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, nargs="+", default=["unmarked_pal", "unmarked_copy", "ambig_mix", "cross_serial_nl"])
    parser.add_argument("--models", type=str, nargs="+", default=["rope_transformer", "coconut_tf", "gated_deltanet", "soft_tape_rnn", "nd_stack_rnn", "rb_ptm_merged"])
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="/root/neural_ptm_exp/results_deep1_chomsky.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"meta": vars(args), "device": str(device), "tasks": {}}

    for task in args.tasks:
        results["tasks"][task] = {}
        print(f"\n================ DEEP STUDY 1 | Task: {task} ================", flush=True)
        for m in args.models:
            # ND-Stack O(T^3) trains cleanly in ~600 steps; RB-PTM gets full steps (1200 for ambig_mix)
            m_steps = min(args.steps, 600) if m == "nd_stack_rnn" else (int(args.steps * 1.2) if (m == "rb_ptm_merged" and task in ("ambig_mix", "cross_serial_nl")) else args.steps)
            runs = []
            for s in args.seeds:
                r = train_study1_run(task, m, s, m_steps, args.batch_size, device)
                runs.append(r)
                print(
                    f"  [{task:15s}] {m:16s} seed={s} ({r['params']:6d}p) | "
                    f"ID={r['id']['exact_kl']:.4f} | OOD-Near(L48)={r['ood_near']['exact_kl']:.4f} | "
                    f"OOD-Far(L76)={r['ood_far']['exact_kl']:.4f} | {r['train_sec']:.1f}s",
                    flush=True,
                )
            summary = {
                "params": runs[0]["params"],
                "true_id_H": runs[0]["id"]["true_entropy"],
                "true_ood_near_H": runs[0]["ood_near"]["true_entropy"],
                "true_ood_far_H": runs[0]["ood_far"]["true_entropy"],
                "id_kl": summarize_seeds([r["id"]["exact_kl"] for r in runs]),
                "ood_near_kl": summarize_seeds([r["ood_near"]["exact_kl"] for r in runs]),
                "ood_far_kl": summarize_seeds([r["ood_far"]["exact_kl"] for r in runs]),
                "runs": runs,
            }
            if m == "rb_ptm_merged":
                summary["particle_scaling_summary"] = {
                    str(kt): {
                        "beam_ood_near": summarize_seeds([r["particle_scaling"][str(kt)]["beam_ood_near_kl"] for r in runs]),
                        "smc_ood_near": summarize_seeds([r["particle_scaling"][str(kt)]["smc_ood_near_kl"] for r in runs]) if kt in [1, 4, 16, 64] else None,
                    }
                    for kt in [1, 2, 4, 8, 16, 32, 64]
                }
            results["tasks"][task][m] = summary
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

    print(f"\nSaved Deep Study 1 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
