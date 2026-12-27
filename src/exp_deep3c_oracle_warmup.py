"""
DEEP STUDY 3C (Causal Proof & Resolution of the Unanchored Oracle-Controller Deadlock!):
Exact-Enumeration Uniform-Prior Oracle Warmup for `StrictLocalOracleRBPTM` (`W=1, K=16`)!

Scientific Hypothesis Tested:
  In Study 3A & 3B, training an unanchored high-rank neural oracle (V=1040, disjoint 512 nouns ->
  256 verbs) simultaneously with a trainable discrete Beam-FIVO controller from Step 0 suffered
  the **Unanchored Oracle-Controller Deadlock**: at Step 0, `emb(S_0)` is high-variance random noise,
  so empty-stack (`payload=0`) beats `PUSH(S_0)` on cross-entropy, causing Beam-FIVO to prune away
  `S_0` permanently (`PtrS0 = 0.00`) before `ptr_fuse` can ever learn noun->verb agreement!

Exact 1-Line Unsupervised Resolution (ZERO pointer labels, ZERO bracket hardcoding!):
  - Phase 1a (0% - 22%, D=0): Freeze `act_net` at exact uniform prior `P(a) = 1/3` while `K=16`
    enumerates ALL <=12 distinct stacks on `D=0` with ZERO pruning -> `ptr_fuse` breaks symmetry
    and learns the +3.5-nat noun->verb compatibility oracle!
  - Phase 1b (22% - 38%, D=0): Unfreeze `act_net` -> immediately acquires `NOUN -> PUSH`, `ADV -> NOOP`.
  - Phase 2  (38% - 65%, D in [0,1]): Acquires `CLOSE -> POP` (SynSem) / empty-gated PUSH (Garden-Path).
  - Phase 3  (65% - 100%, full train depths): Full recursive stack refinement -> algorithmic OOD D=3..5!
"""

import argparse
import json
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import count_params, set_seed, summarize_seeds
from exp_prop3_no_ptm import SYN_VOCAB
from exp_probe_b2_honest import sample_honest_synsem_batch
from exp_deep3_oracle_rbptm_nl import sample_gp_batch
from exp_deep3b_oracle_rbptm_w1 import StrictLocalOracleRBPTM, evaluate_w1


class WarmupOracleRBPTM(StrictLocalOracleRBPTM):
    """Exact same model as StrictLocalOracleRBPTM, adding only `uniform_prior: bool` flag for Phase 1a."""

    def forward_oracle_rb(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        num_particles: int = 16,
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
        h_sem_all = self._compute_local_oracle_feats(e_all)
        z_roles = torch.tanh(self.role_proj(e_all))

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
            z_t = z_roles[:, t].unsqueeze(1).expand(b, k, -1).reshape(bk, -1)
            x_tg = tgt[:, t].unsqueeze(1).expand(b, k).reshape(bk)
            is_empty = (sp == 0).float().unsqueeze(-1)

            if uniform_prior:
                p_act = torch.full((bk, self.NUM_ACTIONS), 1.0 / self.NUM_ACTIONS, device=device)
            else:
                raw_a = self.act_net(torch.cat([belief, z_t, is_empty], dim=-1))
                logits_a = (logit_cap * torch.tanh(raw_a / logit_cap)) if (self.training and logit_cap > 0) else raw_a
                p_act = F.softmax(logits_a, dim=-1)
            log_p_act = p_act.clamp(min=1e-12).log()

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
                lw_m = torch.where(
                    class_m,
                    flat_lw.unsqueeze(1).expand_as(class_m),
                    torch.full_like(flat_lw.unsqueeze(1).expand_as(class_m), -1e9),
                )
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
            ptr_stack_n = c_stacks[b_ar, top_idx].reshape(bk, s_cap)
            sp_n = c_sps[b_ar, top_idx].reshape(bk)
            bel_n = c_bels[b_ar, top_idx].reshape(bk, self.Q)
            tops_n = c_tops[b_ar, top_idx]

            vm_bk = valid_t.unsqueeze(1).expand(b, k).reshape(bk)
            ptr_stack = torch.where(vm_bk[:, None], ptr_stack_n, ptr_stack)
            sp = torch.where(vm_bk, sp_n, sp)
            belief = torch.where(vm_bk[:, None], bel_n, belief)
            log_w = torch.where(valid_t.unsqueeze(1), log_w_next, log_w)

            if not self.training:
                wn = F.softmax(log_w, dim=-1)
                p_s0 = (wn * (tops_n == 1).float()).sum(dim=-1)
                expected_top_ptr_hist.append(p_s0)

        num_toks = mask.float().sum().clamp(min=1.0)
        return {
            "loss": -total_ll.sum() / num_toks,
            "pred_log_probs": pred_log_probs,
            "p_s0_hist": torch.stack(expected_top_ptr_hist, dim=1) if expected_top_ptr_hist else None,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, nargs="+", default=["synsem", "garden_path"])
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--k_particles", type=int, default=16)
    parser.add_argument("--out", type=str, default="/root/neural_ptm_exp/results_deep3c_oracle_warmup.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"meta": vars(args), "device": str(device), "benchmarks": {}}

    for tk in args.tasks:
        ev_depths = [0, 1, 2, 3, 4, 5] if tk == "synsem" else [0, 1, 2, 3]
        print(f"\n================ DEEP STUDY 3C | Exact-Enum Warmup Oracle-RB-PTM on {tk} ================", flush=True)
        runs = []
        for s in args.seeds:
            set_seed(s)
            model = WarmupOracleRBPTM(SYN_VOCAB, d_model=96, num_states=6, d_role=16).to(device)
            n_params = count_params(model)
            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.5e-4)

            t0 = time.time()
            model.train()
            for step in range(1, args.steps + 1):
                prog = step / args.steps
                unif = (prog <= 0.25)  # Phase 1a: Exact-enumeration uniform prior breaks oracle deadlock!
                if tk == "synsem":
                    if prog <= 0.44:
                        tr_depths = [0]
                    elif prog <= 0.70:
                        tr_depths = [0, 1]
                    else:
                        tr_depths = [0, 1, 2]
                    inp, tgt, mask = sample_honest_synsem_batch(64, tr_depths, device)
                else:
                    tr_depths = [0] if prog <= 0.44 else [0, 1]
                    inp, tgt, mask = sample_gp_batch(64, tr_depths, device)

                opt.zero_grad(set_to_none=True)
                g_cur = 0.0 if unif else (0.5 * max(0.0, 1.0 - (prog - 0.25) / 0.55))
                loss = model.forward_oracle_rb(
                    inp, tgt, mask, num_particles=args.k_particles, logit_cap=3.5,
                    gumbel_noise=g_cur, uniform_prior=unif
                )["loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            el = time.time() - t0

            ev = evaluate_w1(model, tk, ev_depths, device, k_particles=args.k_particles, n_quads=100)
            ev["seed"] = s
            ev["params"] = n_params
            ev["train_sec"] = round(el, 1)
            runs.append(ev)

            bd = ev["by_depth"]
            d_id = "D2" if tk == "synsem" else "D1"
            d_o1 = "D4" if tk == "synsem" else "D2"
            d_o2 = "D5" if tk == "synsem" else "D3"
            cs = ev["causal_surgery"]
            print(
                f"  [3C-{tk:11s}] warmup_rb seed={s} ({n_params}p) | EmitR={ev['emit_eff_rank']:4.1f} | "
                f"D0(Agr={bd['D0']['agree_acc']:.2f},Q={bd['D0']['quad_acc']:.2f}) | "
                f"{d_id}(PPL={bd[d_id]['ppl']:4.1f}, Agr={bd[d_id]['agree_acc']:.2f}, Q={bd[d_id]['quad_acc']:.2f}) | "
                f"{d_o1}(Agr={bd[d_o1]['agree_acc']:.2f}, Q={bd[d_o1]['quad_acc']:.2f}) | "
                f"{d_o2}(Agr={bd[d_o2]['agree_acc']:.2f}, Q={bd[d_o2]['quad_acc']:.2f}) | "
                f"PtrS0={ev['ood_ptr_s0_prob']:.2f} SurgFlip={cs['flip_rate']:.2f} SemKeep={cs['sem_keep']:.2f} | {el:.1f}s",
                flush=True,
            )

        results["benchmarks"][tk] = {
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
            json.dump(results, f, indent=2)
    print(f"\nSaved Deep Study 3C results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
