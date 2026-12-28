"""
A100 EXPERIMENT 4D (Phase 4): Over-Parameterized 250x-Larger Baselines + SymmetryBrokenRBPTM on Beyond-CFL (E5)!

Addresses two key reviewer questions on E5 (`anbncn`, `triple_copy` w w w, `pal_then_copy` w w^R w):
  1. "Could `RoPE-TF`, `Looped-TF`, or `Gated-DeltaNet` solve these beyond-CFL tasks if scaled up to
     ~500K-850K parameters (220x-370x larger than 2,285-param RB-PTM!), given 12 recurrent loops,
     and trained 2x longer (1,600 steps)?"
  2. "Does our task-agnostic `SymmetryBrokenRBPTM + Annealed Action Entropy` (exact same 2,285 params!)
     also cure the seed variance on `pal_then_copy` (`w w^R w`, where vanilla E5 had median 0.6539,
     best 0.0988) and drive 5/5 seeds near the zero-divergence floor?"

All models trained strictly on `n in [2, 10]` (L <= 30) and evaluated on exact analytical Bayesian KL:
  - ID:       n in [2, 10]  (L <= 30)
  - OOD-Near: n in [11, 20] (L <= 60)
  - OOD-Far:  n in [21, 32] (L <= 96)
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

from common import GatedDeltaNetLM, RoPETransformerLM, count_params, set_seed, summarize_seeds
from exp_a100_3a_ambig_stability import SymmetryBrokenRBPTM
from exp_e5_chomsky_stackattn import LoopedTransformerLM, exact_analytical_e5, sample_e5_csl_batch
from rb_ptm_core import PAD_ID, VOCAB_SIZE


def build_scaled_e5_model(name: str, device: torch.device) -> nn.Module:
    if name == "rope_tf_xl":
        # 4 layers, d=160, 4 heads -> ~830K params (360x larger than RB-PTM!)
        return RoPETransformerLM(VOCAB_SIZE, VOCAB_SIZE, d_model=160, n_layers=4, n_heads=4).to(device)
    elif name == "looped_tf_12loops_xl":
        # 12 recurrent loops, 2 shared layers, d=160 -> ~467K params (204x larger!)
        return LoopedTransformerLM(VOCAB_SIZE, d_model=160, n_layers=2, n_heads=4, n_loops=12).to(device)
    elif name == "gated_deltanet_xl":
        # 4 layers, d=160, 8 heads, d_head=20 -> ~580K params (254x larger!)
        return GatedDeltaNetLM(VOCAB_SIZE, VOCAB_SIZE, d_model=160, n_layers=4, n_heads=8, d_head=20).to(device)
    elif name == "rb_ptm_symbreak":
        # Exact same 2,285 parameters!
        return SymmetryBrokenRBPTM(VOCAB_SIZE, num_states=8).to(device)
    else:
        raise ValueError(name)


@torch.no_grad()
def eval_scaled_e5_kl(model: nn.Module, model_name: str, task: str, min_n: int, max_n: int, n_samples: int, device: torch.device, seed: int) -> float:
    rng_st = np.random.get_state()
    np.random.seed(seed)
    inp, tgt, mask = sample_e5_csl_batch(n_samples, task, min_n, max_n, device=device)
    np.random.set_state(rng_st)

    model.eval()
    tot_mod, tot_true, tot_tok = 0.0, 0.0, 0
    for b0 in range(0, n_samples, 32):
        bi, bt, bm = inp[b0 : b0 + 32], tgt[b0 : b0 + 32], mask[b0 : b0 + 32]
        if model_name == "rb_ptm_symbreak":
            out = model.forward_rb_ptm(bi, bt, bm, num_particles=16, mode="beam", merge_duplicates=True)
            tot_mod += float(out["loss"].item()) * float(bm.float().sum().item())
        else:
            lg = model(bi)
            lp = F.log_softmax(lg, dim=-1)
            nll_tok = -lp.gather(2, bt.unsqueeze(-1)).squeeze(-1) * bm.float()
            tot_mod += float(nll_tok.sum().item())
        for i in range(bi.shape[0]):
            L = int(bm[i].sum().item())
            seq = bt[i, : L - 1].cpu().tolist()
            t_nll, _ = exact_analytical_e5(seq, task, min_n, max_n)
            tot_true += t_nll * L
            tot_tok += L
    return (tot_mod - tot_true) / max(tot_tok, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, nargs="+", default=["pal_then_copy", "anbncn", "triple_copy"])
    parser.add_argument("--models", type=str, nargs="+", default=["rope_tf_xl", "looped_tf_12loops_xl", "gated_deltanet_xl", "rb_ptm_symbreak"])
    parser.add_argument("--steps_base", type=int, default=1600)
    parser.add_argument("--steps_rb", type=int, default=1100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp4d_scaled_e5.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = {"meta": vars(args), "gpu": torch.cuda.get_device_name(0), "tasks": {}}
    print("\n================ A100 EXP 4D: 250x Over-Parameterized Baselines + SymBreak RB-PTM on Beyond-CFL (E5) ================", flush=True)

    for task in args.tasks:
        out["tasks"][task] = {}
        print(f"\n  --- Task: {task} (Train n in [2,10] -> OOD-Near n in [11,20] -> OOD-Far n in [21,32], L<=96) ---", flush=True)
        for mname in args.models:
            runs = []
            is_rb = (mname == "rb_ptm_symbreak")
            steps = args.steps_rb if is_rb else args.steps_base
            lr = 8e-3 if is_rb else 1.5e-3
            for s in args.seeds:
                set_seed(s)
                model = build_scaled_e5_model(mname, device)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
                t0 = time.time()
                model.train()
                for step in range(1, steps + 1):
                    max_n = 6 if (is_rb and step <= steps // 4) else 10
                    inp, tgt, mask = sample_e5_csl_batch(64, task, 2, max_n, device=device)
                    opt.zero_grad(set_to_none=True)
                    if is_rb:
                        prog = step / steps
                        g_cur = 0.55 * max(0.0, 1.0 - prog / 0.65)
                        beta_cur = 0.08 * max(0.0, 1.0 - prog / 0.45)
                        res = model.forward_with_entropy(inp, tgt, mask, num_particles=8, logit_cap=3.5, gumbel_noise=g_cur)
                        loss = res["loss"] - beta_cur * res["act_ent"]
                    else:
                        lg = model(inp)
                        loss = F.cross_entropy(lg.view(-1, VOCAB_SIZE), tgt.view(-1), ignore_index=PAD_ID)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step()
                el = time.time() - t0
                k_id = eval_scaled_e5_kl(model, mname, task, 2, 10, 128, device, seed=101)
                k_nr = eval_scaled_e5_kl(model, mname, task, 11, 20, 128, device, seed=202)
                k_fr = eval_scaled_e5_kl(model, mname, task, 21, 32, 96, device, seed=303)
                runs.append({"seed": s, "id_kl": k_id, "ood_near_kl": k_nr, "ood_far_kl": k_fr, "train_sec": round(el, 1)})
                print(f"    [{task:13s} | {mname:20s} ({count_params(model):6d}p)] s={s} | ID={k_id:.4f} | Near={k_nr:.4f} | Far={k_fr:.4f} | {el:.1f}s", flush=True)
            out["tasks"][task][mname] = {
                "params": count_params(model),
                "id_kl": summarize_seeds([r["id_kl"] for r in runs]),
                "ood_near_kl": summarize_seeds([r["ood_near_kl"] for r in runs]),
                "ood_far_kl": summarize_seeds([r["ood_far_kl"] for r in runs]),
                "runs": runs,
            }
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)
    print(f"\nSaved A100 Exp 4D results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
