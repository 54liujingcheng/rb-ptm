"""
EXPERIMENT E1-B (P0 — Quantitative Resolution of Unbracketed Garden-Path Warmup Scaling!):

Scientific Diagnosis from E1-A:
  Direct beam-mass inspection on Garden-Path D=1 (`[BOS, S_0, V_amb, PREP, N_pp, ADV, V_main]`)
  revealed why E1-A failed to break symmetry during 560 warmup steps:
    1. Allowing illegal `POP` on an empty stack (`sp == 0`) routed 2/3 of mass (`POP + NOOP`) back
       into `[]` at every step, exponentially starving `[1]` (`S_0`) down to `p_0(t_gap=4) = 0.044`!
    2. With 512 disjoint nouns and 50% D=1 sentences, each noun received only `0.044 * 35 = 1.5`
       effective gradient updates during warmup — far below the symmetry-breaking threshold (~12)!

Clean 2-Part Automata-Exact Fix (100% UNSUPERVISED, ZERO hardcoding, ZERO dataset change!):
  1. Mask illegal `POP` when `sp == 0` (basic pushdown/stack legality: empty stack supports only PUSH/NOOP).
  2. Size Phase 1a uniform-prior warmup duration according to the quantitative scaling law
     `T_warmup ~ N_lex / p_0(t_gap)`: run Phase 1a (`1,200` steps, B=64, K=32) on `D=1`, then
     unfreeze the `W_ctrl=2` bigram controller on joint `D in [0, 1]` (`1,000` steps) -> test OOD D=0..4!
"""

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from common import count_params, set_seed, summarize_seeds
from exp_prop3_no_ptm import SYN_VOCAB
from exp_deep3_oracle_rbptm_nl import sample_gp_batch
from exp_deep3b_oracle_rbptm_w1 import evaluate_w1
from exp_e1_garden_path_w2ctrl import BigramCtrlOracleRBPTM


class LegalStackBigramRBPTM(BigramCtrlOracleRBPTM):
    """Exact same BigramCtrlOracleRBPTM, masking illegal POP (action 1) whenever stack is empty (`sp == 0`)."""

    def forward_oracle_rb(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        num_particles: int = 32,
        logit_cap: float = 3.5,
        gumbel_noise: float = 0.0,
        override_top_ptr: Optional[Tuple[int, int]] = None,
        uniform_prior: bool = False,
    ) -> Dict:
        b, t_len = inp.shape
        k = num_particles
        bk = b * k
        device = inp.device
        s_cap = max(t_len + 4, 32)

        e_all = self.emb(inp)
        h_sem_all = self._compute_local_oracle_feats(e_all)  # Strict W_emit = 1!
        z_roles = torch.tanh(self.role_proj(e_all))
        z_prev = torch.cat([torch.zeros(b, 1, self.d_role, device=device), z_roles[:, :-1]], dim=1)
        z_ctrl_all = torch.cat([z_prev, z_roles], dim=-1) if self.ctrl_window == 2 else z_roles

        b_idx_bk = torch.arange(b, device=device).unsqueeze(1).expand(b, k).reshape(bk)
        ptr_stack = torch.zeros(bk, s_cap, dtype=torch.long, device=device)
        sp = torch.zeros(bk, dtype=torch.long, device=device)
        belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(bk, self.Q).clone()

        log_w = torch.full((b, k), -1e9, device=device)
        log_w[:, 0] = 0.0
        total_ll = torch.zeros(b, device=device)
        pred_log_probs = torch.zeros(b, t_len, self.vocab_size, device=device)
        expected_top_ptr_hist = []

        ar_bk = torch.arange(bk, device=device)
        pos_w = torch.arange(1, s_cap + 1, device=device, dtype=torch.long) * 2654435761
        k3 = k * self.NUM_ACTIONS
        ar_k3 = torch.arange(k3, device=device)
        idx_g = ar_k3[None, None, :].expand(b, k3, k3)

        for t in range(t_len):
            valid_t = mask[:, t]
            if not valid_t.any():
                break

            h_sem_t = h_sem_all[:, t].unsqueeze(1).expand(b, k, self.d_model).reshape(bk, self.d_model)
            z_t = z_ctrl_all[:, t].unsqueeze(1).expand(b, k, -1).reshape(bk, -1)
            x_tg = tgt[:, t].unsqueeze(1).expand(b, k).reshape(bk)
            is_empty_b = (sp == 0)
            is_empty = is_empty_b.float().unsqueeze(-1)

            if uniform_prior:
                logits_a = torch.zeros((bk, self.NUM_ACTIONS), device=device)
            else:
                raw_a = self.act_net(torch.cat([belief, z_t, is_empty], dim=-1))
                logits_a = (logit_cap * torch.tanh(raw_a / logit_cap)) if (self.training and logit_cap > 0) else raw_a

            # Mask illegal POP (a_idx == 1) on empty stack (`sp == 0`)!
            logits_a = logits_a.clone()
            logits_a[:, 1] = torch.where(is_empty_b, torch.full_like(logits_a[:, 1], -1e9), logits_a[:, 1])
            p_act = F.softmax(logits_a, dim=-1)
            log_p_act = F.log_softmax(logits_a, dim=-1)

            cand_stacks, cand_sps, cand_bels, cand_obs, cand_top_ptrs = [], [], [], [], []
            norm_w_prev = F.softmax(log_w, dim=-1)
            mix_pred = torch.zeros(b, self.vocab_size, device=device)

            for a_idx in range(self.NUM_ACTIONS):
                if a_idx == 0:
                    st_c = ptr_stack.clone()
                    st_c[ar_bk, sp.clamp(0, s_cap - 1)] = t
                    sp_c = (sp + 1).clamp(0, s_cap)
                elif a_idx == 1:
                    st_c = ptr_stack
                    sp_c = (sp - 1).clamp(min=0)
                else:
                    st_c = ptr_stack
                    sp_c = sp

                empty_c = (sp_c == 0).long()
                T_mat = F.softmax(self.trans_logits[a_idx], dim=-1)
                b_c = torch.bmm(belief.unsqueeze(1), T_mat[empty_c]).squeeze(1)

                top_idx_c = st_c[ar_bk, (sp_c - 1).clamp(0, s_cap - 1)]
                if override_top_ptr is not None and t == override_top_ptr[0]:
                    top_idx_c = torch.full_like(top_idx_c, override_top_ptr[1])
                    empty_c = torch.zeros_like(empty_c)

                payload_c = e_all[b_idx_bk, top_idx_c] * (1.0 - empty_c.float()).unsqueeze(-1)
                ptr_gate = torch.sigmoid(self.state_ptr_gate(b_c))
                fused_c = h_sem_t + ptr_gate * self.ptr_fuse(
                    torch.cat([h_sem_t, payload_c, h_sem_t * payload_c], dim=-1)
                )
                emit_lp = F.log_softmax(self.oracle_head(fused_c), dim=-1)

                if not self.training:
                    w_ka = (norm_w_prev * p_act[:, a_idx].view(b, k)).unsqueeze(-1)
                    mix_pred = mix_pred + (w_ka * emit_lp.exp().view(b, k, self.vocab_size)).sum(dim=1)

                cand_stacks.append(st_c)
                cand_sps.append(sp_c)
                cand_bels.append(b_c)
                cand_obs.append(emit_lp[ar_bk, x_tg])
                cand_top_ptrs.append(torch.where(empty_c == 0, top_idx_c, torch.full_like(top_idx_c, -1)))

            if not self.training:
                pred_log_probs[:, t] = mix_pred.clamp(min=1e-12).log()

            log_joint = log_p_act + torch.stack(cand_obs, dim=-1)
            flat_lw = (log_w.unsqueeze(-1) + log_joint.view(b, k, self.NUM_ACTIONS)).view(b, k3)

            lse_prev = torch.logsumexp(log_w, dim=-1)
            lse_ch = torch.logsumexp(flat_lw, dim=-1)
            total_ll = total_ll + (lse_ch - lse_prev) * valid_t.float()

            c_stacks = torch.stack(cand_stacks, dim=1).view(b, k3, s_cap)
            c_sps = torch.stack(cand_sps, dim=1).view(b, k3)
            c_bels = torch.stack(cand_bels, dim=1).view(b, k3, self.Q)
            c_tops = torch.stack(cand_top_ptrs, dim=1).view(b, k3)

            if k > 1:
                with torch.no_grad():
                    active_cells = torch.arange(s_cap, device=device)[None, None, :] < c_sps.unsqueeze(-1)
                    st_hash = ((c_stacks + 1) * active_cells.long() * pos_w[None, None, :]).sum(dim=-1)
                    sig = c_sps * 1000003 + (st_hash % 1000003)
                    eq = (sig.unsqueeze(2) == sig.unsqueeze(1)) & (flat_lw.unsqueeze(1) > -1e5)
                    first_i = torch.where(eq, idx_g, torch.full_like(idx_g, k3)).min(dim=-1).values
                    is_canon = (first_i == ar_k3[None, :]) & (flat_lw > -1e5)

                class_m = eq & is_canon.unsqueeze(2)
                lw_m = torch.where(class_m, flat_lw.unsqueeze(1).expand_as(class_m), torch.full_like(flat_lw.unsqueeze(1).expand_as(class_m), -1e9))
                merged_lw = torch.where(is_canon, torch.logsumexp(lw_m, dim=-1), torch.full_like(flat_lw, -1e9))
                merge_w = F.softmax(lw_m, dim=-1) * class_m.float()
                c_bels = torch.bmm(merge_w, c_bels)
                flat_sel = merged_lw
            else:
                flat_sel = flat_lw

            if self.training and gumbel_noise > 0.0 and not uniform_prior:
                u = torch.rand_like(flat_sel).clamp(1e-6, 1.0 - 1e-6)
                score_r = flat_sel - gumbel_noise * torch.log(-torch.log(u))
                _, top_idx = torch.topk(score_r, k=k, dim=-1)
                top_lw = flat_sel.gather(1, top_idx)
            else:
                top_lw, top_idx = torch.topk(flat_sel, k=k, dim=-1)

            norm_shift = top_lw.max(dim=-1, keepdim=True).values.detach()
            log_w_next = torch.where(top_lw > -1e5, top_lw - norm_shift, torch.full_like(top_lw, -1e9))

            b_ar = torch.arange(b, device=device).unsqueeze(1)
            vm_bk = valid_t.unsqueeze(1).expand(b, k).reshape(bk)
            ptr_stack = torch.where(vm_bk[:, None], c_stacks[b_ar, top_idx].reshape(bk, s_cap), ptr_stack)
            sp = torch.where(vm_bk, c_sps[b_ar, top_idx].reshape(bk), sp)
            belief = torch.where(vm_bk[:, None], c_bels[b_ar, top_idx].reshape(bk, self.Q), belief)
            tops_n = c_tops[b_ar, top_idx]
            log_w = torch.where(valid_t.unsqueeze(1), log_w_next, log_w)

            if not self.training:
                wn = F.softmax(log_w, dim=-1)
                expected_top_ptr_hist.append((wn * (tops_n == 1).float()).sum(dim=-1))

        return {
            "loss": -total_ll.sum() / mask.float().sum().clamp(min=1.0),
            "pred_log_probs": pred_log_probs,
            "p_s0_hist": torch.stack(expected_top_ptr_hist, dim=1) if expected_top_ptr_hist else None,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="/root/neural_ptm_exp/results_e1b_gp_legal.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ev_depths = [0, 1, 2, 3, 4]
    print("\n================ E1-B: Legal-Stack + Scaled Warmup Garden-Path (V=1040, NO BRACKETS!) ================", flush=True)
    runs = []
    for s in args.seeds:
        set_seed(s)
        model = LegalStackBigramRBPTM(SYN_VOCAB, d_model=96, num_states=6, d_role=16, ctrl_window=2).to(device)
        n_params = count_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.5e-4)

        t0 = time.time()
        model.train()
        for step in range(1, args.steps + 1):
            prog = step / args.steps
            # Phase 1a (0%..55% = 1,210 steps): Legal-stack exact-enum warmup on D=1 to break 512-noun symmetry!
            # Phase 1b (55%..100%): Unfreeze W_ctrl=2 bigram controller on joint D in [0, 1]!
            unif = (prog <= 0.55)
            depths_cur = [1] if unif else [0, 1]
            inp, tgt, mask = sample_gp_batch(64, depths_cur, device)
            opt.zero_grad(set_to_none=True)
            k_cur = 32 if unif else 16
            g_cur = 0.0 if unif else (0.35 * max(0.0, 1.0 - (prog - 0.55) / 0.35))
            loss = model.forward_oracle_rb(
                inp, tgt, mask, num_particles=k_cur, logit_cap=3.5, gumbel_noise=g_cur, uniform_prior=unif
            )["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        el = time.time() - t0

        ev = evaluate_w1(model, "garden_path", ev_depths, device, k_particles=16, n_quads=100)
        ev["seed"] = s
        ev["params"] = n_params
        ev["train_sec"] = round(el, 1)
        runs.append(ev)
        bd = ev["by_depth"]
        print(
            f"  [E1B-legal_w2] seed={s} ({n_params}p) | EmitR={ev['emit_eff_rank']:4.1f} | "
            f"D0(PPL={bd['D0']['ppl']:4.1f},Q={bd['D0']['quad_acc']:.2f}) | "
            f"D1(PPL={bd['D1']['ppl']:4.1f},Agr={bd['D1']['agree_acc']:.2f},Q={bd['D1']['quad_acc']:.2f}) | "
            f"D2(Agr={bd['D2']['agree_acc']:.2f},Q={bd['D2']['quad_acc']:.2f}) | "
            f"D3(Agr={bd['D3']['agree_acc']:.2f},Q={bd['D3']['quad_acc']:.2f}) | "
            f"D4(Agr={bd['D4']['agree_acc']:.2f},Q={bd['D4']['quad_acc']:.2f}) | "
            f"PtrS0={ev['ood_ptr_s0_prob']:.2f} | {el:.1f}s",
            flush=True,
        )

    out_d = {
        "meta": vars(args),
        "params": runs[0]["params"],
        "emit_eff_rank": summarize_seeds([r["emit_eff_rank"] for r in runs]),
        "by_depth": {
            f"D{d}": {
                mk: summarize_seeds([r["by_depth"][f"D{d}"][mk] for r in runs])
                for mk in ["ppl", "agree_acc", "sem_rank_acc", "quad_acc"]
            }
            for d in ev_depths
        },
        "ood_ptr_s0_prob": summarize_seeds([r["ood_ptr_s0_prob"] for r in runs]),
        "causal_surgery": {
            "flip_rate": summarize_seeds([r["causal_surgery"]["flip_rate"] for r in runs]),
            "sem_keep": summarize_seeds([r["causal_surgery"]["sem_keep"] for r in runs]),
        },
        "runs": runs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_d, f, indent=2)
    print(f"\nSaved E1-B Legal-Stack Garden-Path results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
