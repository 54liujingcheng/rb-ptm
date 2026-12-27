"""
A100 EXPERIMENT 3A: Breaking the 50% Dual-Mode Convergence Ceiling on `ambig_mix` (10 Independent Seeds)!

Diagnosis from E3-A (where vanilla StateMergedRBPTM achieved 5/10 = 50% dual-mode convergence):
  1. `init_belief_logits = [3.0, 0, ..., 0]` concentrated >80% probability on a single state q=0,
     so all trajectories shared one initial action prior and rushed into whichever single mode
     (LIFO palindrome OR FIFO copy) got the first random push.
  2. Standard zero-entropy MLE immediately sharpened `p_act` before the beam explored complementary
     pointer-reversal modes across distinct control states.

100% Task-Agnostic Fix (ZERO hardcoding of pal/copy, exact same 2,285 parameters!):
  1. Uniform Initial Control-State Prior (`init_belief_logits = 0`) + Orthogonal Action-Head Init
     (`nn.init.orthogonal_` on `act_net`) so distinct control states naturally start with diverse
     action directions (symmetry breaking!).
  2. Linearly Annealed Action-Policy Entropy Regularization (`beta_ent: 0.06 -> 0.0` over the first
     45% of steps, strictly 0.0 thereafter -> exact marginal log-likelihood at convergence!).
  3. Moderate Training Beam Width (`K_train = 8`) with Hypothesis Recombination (State Merging).

Benchmark: ALL 10 independent random seeds (0..9) on `ambig_mix` (`ID L<=24`, `Near L<=48`, `Far L<=76`).
"""

import argparse
import json
import os
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import count_params, set_seed, summarize_seeds
from rb_ptm_core import BOS_ID, PAD_ID, VOCAB_SIZE, StateMergedRBPTM, sample_deep_formal_batch


class SymmetryBrokenRBPTM(StateMergedRBPTM):
    """Exact same 2,285-parameter StateMergedRBPTM with task-agnostic symmetry-breaking init & entropy readout."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, num_states: int = 8):
        super().__init__(vocab_size=vocab_size, num_states=num_states)
        # 1. Uniform initial belief across all Q control states (no single-state q=0 bottleneck!)
        with torch.no_grad():
            self.init_belief_logits.zero_()
            # Orthogonal initialization on action MLP breaks symmetry across states cleanly
            nn.init.orthogonal_(self.act_net[0].weight, gain=1.2)
            nn.init.zeros_(self.act_net[0].bias)
            nn.init.orthogonal_(self.act_net[2].weight, gain=0.8)
            nn.init.zeros_(self.act_net[2].bias)
            # Milder diagonal inertia (0.8 instead of 1.5) so state bifurcation happens easily
            self.trans_logits.copy_(torch.randn_like(self.trans_logits) * 0.25)
            eye = torch.eye(num_states) * 0.8
            self.trans_logits.add_(eye[None, None, None, :, :])

    def forward_with_entropy(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        num_particles: int = 8,
        logit_cap: float = 3.5,
        gumbel_noise: float = 0.0,
    ) -> Dict:
        """Exact same StateMergedRBPTM forward pass, additionally returning differentiable mean action entropy."""
        b, t_len = inp.shape
        k = num_particles
        bk = b * k
        device = inp.device
        tape_len = t_len + 4

        tape = torch.zeros(bk, tape_len, dtype=torch.long, device=device)
        wp = torch.zeros(bk, dtype=torch.long, device=device)
        rp = torch.zeros(bk, dtype=torch.long, device=device)
        belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(bk, self.Q).clone()

        log_w = torch.full((b, k), -1e9, device=device)
        log_w[:, 0] = 0.0

        total_ll = torch.zeros(b, device=device)
        ent_sum = torch.zeros((), device=device)
        ent_steps = 0

        ar_bk = torch.arange(bk, device=device)
        b_ar = torch.arange(b, device=device).unsqueeze(1)
        pos_weights = torch.arange(1, tape_len + 1, device=device, dtype=torch.long) * 1315423911
        k5 = k * self.NUM_ACTIONS
        ar_k5 = torch.arange(k5, device=device)
        idx_grid = ar_k5[None, None, :].expand(b, k5, k5)

        for t in range(t_len):
            valid_t = mask[:, t]
            if not valid_t.any():
                break

            x_in = inp[:, t].unsqueeze(1).expand(b, k).reshape(bk)
            x_tg = tgt[:, t].unsqueeze(1).expand(b, k).reshape(bk)
            read_cur = torch.where(rp < wp, tape[ar_bk, rp.clamp(0, tape_len - 1)], torch.zeros_like(rp))
            flags = torch.stack([
                (x_in == BOS_ID).float(),
                (wp == 0).float(),
                (rp == 0).float(),
                (rp == (wp - 1).clamp(min=0)).float(),
                (read_cur == x_in).float(),
            ], dim=-1)
            in_oh = F.one_hot(x_in.clamp(0, self.vocab_size - 1), self.vocab_size).float()

            raw_logits = self.act_net(torch.cat([belief, flags, in_oh], dim=-1))
            prior_logits = (logit_cap * torch.tanh(raw_logits / logit_cap)) if (self.training and logit_cap > 0) else raw_logits
            p_act = F.softmax(prior_logits, dim=-1)
            log_p_act = F.log_softmax(prior_logits, dim=-1)

            norm_w_prev = F.softmax(log_w, dim=-1)  # [B, K]
            # Weighted differentiable action entropy across live beam particles
            ent_t = -(p_act * log_p_act).sum(dim=-1).view(b, k)
            ent_sum = ent_sum + (norm_w_prev.detach() * ent_t).sum(dim=-1).mean()
            ent_steps += 1

            cand_tapes, cand_wps, cand_rps, cand_bels, cand_obs = [], [], [], [], []
            for a_idx in range(self.NUM_ACTIONS):
                t_c, wp_c, rp_c, b_prior_c, emit_qv = self._step_action_candidate(tape, wp, rp, belief, x_in, a_idx)
                marg_v = torch.bmm(b_prior_c.unsqueeze(1), emit_qv).squeeze(1)
                p_obs_a = marg_v[ar_bk, x_tg].clamp(min=1e-12)
                emit_xt = emit_qv[ar_bk, :, x_tg]
                b_un = (b_prior_c * emit_xt).clamp(min=1e-12)
                b_post_c = b_un / b_un.sum(dim=-1, keepdim=True)
                cand_tapes.append(t_c); cand_wps.append(wp_c); cand_rps.append(rp_c)
                cand_bels.append(b_post_c); cand_obs.append(p_obs_a)

            obs_mat = torch.stack(cand_obs, dim=-1)
            log_joint = log_p_act + obs_mat.log()
            flat_lw = (log_w.unsqueeze(-1) + log_joint.view(b, k, self.NUM_ACTIONS)).view(b, k5)

            lse_prev = torch.logsumexp(log_w, dim=-1)
            lse_ch = torch.logsumexp(flat_lw, dim=-1)
            total_ll = total_ll + (lse_ch - lse_prev) * valid_t.float()

            c_tapes = torch.stack(cand_tapes, dim=1).view(b, k5, tape_len)
            c_wps = torch.stack(cand_wps, dim=1).view(b, k5)
            c_rps = torch.stack(cand_rps, dim=1).view(b, k5)
            c_bels = torch.stack(cand_bels, dim=1).view(b, k5, self.Q)

            if k > 1:
                with torch.no_grad():
                    t_hash = (c_tapes * pos_weights[None, None, :]).sum(dim=-1)
                    sig = (c_wps * 256 + c_rps) * 1000003 + (t_hash % 1000003)
                    eq = (sig.unsqueeze(2) == sig.unsqueeze(1)) & (flat_lw.unsqueeze(1) > -1e5)
                    first_idx = torch.where(eq, idx_grid, torch.full_like(idx_grid, k5)).min(dim=-1).values
                    is_canon = (first_idx == ar_k5[None, :]) & (flat_lw > -1e5)
                class_m = eq & is_canon.unsqueeze(2)
                lw_m = torch.where(class_m, flat_lw.unsqueeze(1).expand_as(class_m), torch.full_like(flat_lw.unsqueeze(1).expand_as(class_m), -1e9))
                merged_lw = torch.where(is_canon, torch.logsumexp(lw_m, dim=-1), torch.full_like(flat_lw, -1e9))
                merge_w = F.softmax(lw_m, dim=-1) * class_m.float()
                c_bels = torch.bmm(merge_w, c_bels)
                flat_sel = merged_lw
            else:
                flat_sel = flat_lw

            if self.training and gumbel_noise > 0.0:
                u = torch.rand_like(flat_sel).clamp(1e-6, 1.0 - 1e-6)
                score_r = flat_sel - gumbel_noise * torch.log(-torch.log(u))
                _, top_idx = torch.topk(score_r, k=k, dim=-1)
                top_lw = flat_sel[b_ar, top_idx]
            else:
                top_lw, top_idx = torch.topk(flat_sel, k=k, dim=-1)

            norm_shift = top_lw.max(dim=-1, keepdim=True).values
            log_w_next = torch.where(top_lw > -1e5, top_lw - norm_shift, torch.full_like(top_lw, -1e9))

            vm_bk = valid_t.unsqueeze(1).expand(b, k).reshape(bk)
            tape = torch.where(vm_bk[:, None], c_tapes[b_ar, top_idx].reshape(bk, tape_len), tape)
            wp = torch.where(vm_bk, c_wps[b_ar, top_idx].reshape(bk), wp)
            rp = torch.where(vm_bk, c_rps[b_ar, top_idx].reshape(bk), rp)
            belief = torch.where(vm_bk[:, None], c_bels[b_ar, top_idx].reshape(bk, self.Q), belief)
            log_w = torch.where(valid_t.unsqueeze(1), log_w_next, log_w)

        nll = -total_ll.sum() / mask.float().sum().clamp(min=1.0)
        return {"loss": nll, "act_ent": ent_sum / max(ent_steps, 1)}


@torch.no_grad()
def eval_ambig_exact_kl(model, min_h, max_h, n_eval, device, k_eval=16, seed=3003):
    from rb_ptm_core import BOS_ID, EOS_ID, exact_analytical_next_dists
    rng = np.random.RandomState(seed)
    model.eval()
    tot_mod, tot_true, tot_tok = 0.0, 0.0, 0
    seqs, trues = [], []
    for _ in range(n_eval):
        h = int(rng.randint(min_h, max_h + 1))
        w = [int(rng.randint(3, 7)) for _ in range(h)]
        seq = (w + w[::-1]) if rng.rand() < 0.5 else (w + w)
        t_nll, _ = exact_analytical_next_dists(seq, "ambig_mix", min_h, max_h)
        seqs.append(seq); trues.append(t_nll)
    for b0 in range(0, n_eval, 32):
        bs = seqs[b0 : b0 + 32]
        ml = max(len(x) for x in bs) + 1
        inp = torch.zeros(len(bs), ml, dtype=torch.long, device=device)
        tgt = torch.zeros(len(bs), ml, dtype=torch.long, device=device)
        msk = torch.zeros(len(bs), ml, dtype=torch.bool, device=device)
        for i, sq in enumerate(bs):
            full = [BOS_ID] + sq + [EOS_ID]
            inp[i, : len(full) - 1] = torch.tensor(full[:-1], device=device)
            tgt[i, : len(full) - 1] = torch.tensor(full[1:], device=device)
            msk[i, : len(full) - 1] = True
        out = model.forward_rb_ptm(inp, tgt, msk, num_particles=k_eval, mode="beam", merge_duplicates=True)
        tot_mod += float(out["loss"].item()) * float(msk.float().sum().item())
        for i, sq in enumerate(bs):
            L = len(sq) + 1
            tot_true += trues[b0 + i] * L
            tot_tok += L
    return (tot_mod - tot_true) / max(tot_tok, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1100)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp3a_ambig_stability.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print("\n================ A100 EXP 3A: 10-Seed Dual-Mode Convergence Upgrade on ambig_mix ================", flush=True)

    configs = [
        ("symbreak_ent_k8", 8, 0.08, 0.55, 0.45),
        ("symbreak_ent_k12", 12, 0.10, 0.60, 0.50),
    ]
    out = {"meta": vars(args), "variants": {}}
    for label, k_tr, beta_init, g_init, anneal_frac in configs:
        runs = []
        for s in args.seeds:
            set_seed(s)
            model = SymmetryBrokenRBPTM(VOCAB_SIZE, num_states=8).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=4e-4)
            t0 = time.time()
            model.train()
            for step in range(1, args.steps + 1):
                max_h = 6 if step <= args.steps // 4 else 12
                inp, tgt, mask = sample_deep_formal_batch(64, "ambig_mix", 2, max_h, device=device)
                opt.zero_grad(set_to_none=True)
                prog = step / args.steps
                g_cur = g_init * max(0.0, 1.0 - prog / 0.65)
                beta_cur = beta_init * max(0.0, 1.0 - prog / anneal_frac)
                res = model.forward_with_entropy(inp, tgt, mask, num_particles=k_tr, logit_cap=3.5, gumbel_noise=g_cur)
                loss = res["loss"] - beta_cur * res["act_ent"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            el = time.time() - t0
            kl_id = eval_ambig_exact_kl(model, 2, 12, 160, device, k_eval=16, seed=1001)
            kl_near = eval_ambig_exact_kl(model, 13, 24, 160, device, k_eval=16, seed=2002)
            kl_far = eval_ambig_exact_kl(model, 25, 38, 128, device, k_eval=16, seed=3003)
            dual = bool(kl_far < 0.25)
            runs.append({"seed": s, "id_kl": kl_id, "ood_near_kl": kl_near, "ood_far_kl": kl_far, "dual_mode_solved": dual, "train_sec": round(el, 1)})
            print(f"  [Exp3A {label:16s}] seed={s} | ID={kl_id:.4f} | Near={kl_near:.4f} | Far={kl_far:.4f} | Dual={dual} | {el:.1f}s", flush=True)
        out["variants"][label] = {
            "params": count_params(model),
            "dual_mode_rate": float(np.mean([r["dual_mode_solved"] for r in runs])),
            "id_kl": summarize_seeds([r["id_kl"] for r in runs]),
            "ood_near_kl": summarize_seeds([r["ood_near_kl"] for r in runs]),
            "ood_far_kl": summarize_seeds([r["ood_far_kl"] for r in runs]),
            "runs": runs,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"  >>> {label} Dual-Mode Rate = {out['variants'][label]['dual_mode_rate']*100:.0f}% ({sum(r['dual_mode_solved'] for r in runs)}/{len(runs)}) | Far Med = {out['variants'][label]['ood_far_kl']['median']:.4f}", flush=True)
    print(f"\nSaved A100 Exp 3A to {args.out}", flush=True)


if __name__ == "__main__":
    main()
