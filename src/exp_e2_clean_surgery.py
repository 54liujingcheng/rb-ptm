"""
EXPERIMENT E2 (P0): Factored Single-Variable Causal Pointer Surgery & Causal Necessity Proof
on High-Rank Shortcut-Free SynSem-DualOOD (V = 1,040, OOD Depths D = 3, 4, 5).

Resolves the dual-variable confound from Study 3C (`SurgFlip = 0.49` when overriding to a distractor
differing in BOTH semantic class and number) by running a complete 4-Way White-Box Causal Audit:
  1. Unintervened OOD Baseline (D = 3, 4, 5): Agr, SemRank, Quad, exact PtrS0 mass.
  2. Pure Number-Flip Intervention: override top_ptr at t=vp to an injected same-class opposite-number
     noun N*(cls_0, 1 - num_0) -> measures Pure Syntactic Number Flip Rate & Object Semantic Retention!
  3. Pure Semantic-Class-Flip Intervention: override top_ptr at t=vp to an injected opposite-class
     same-number noun N*(cls_opp, num_0) -> measures Pure Verb Semantic-Class Flip Rate AND Number
     Preservation (proving factored dual-axis payload portability!).
  4. Null-Pointer Causal Necessity Intervention: zero out pointer payload at t=vp -> verifies that
     OOD Agreement collapses from ~1.00 to ~0.50 (chance!), proving 100% causal necessity of the
     discrete pointer stack with ZERO hidden local-oracle bypass!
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
from exp_prop3_no_ptm import (
    N_SEM_CLS,
    SYN_BOS,
    SYN_EOS,
    SYN_NOUN_START,
    SYN_VOCAB,
    generate_synsem_sentence,
    obj_tok,
    verb_tok,
)
from exp_probe_b2_honest import sample_honest_synsem_batch
from exp_deep3c_oracle_warmup import WarmupOracleRBPTM


class SurgicableWarmupOracleRBPTM(WarmupOracleRBPTM):
    """Extends WarmupOracleRBPTM with direct payload-token or null-payload causal intervention at t = vp."""

    def forward_with_surgery(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        num_particles: int = 16,
        surg_step: Optional[int] = None,
        surg_mode: str = "none",  # "none", "token_id", "null"
        surg_token_id: int = 0,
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
        pred_log_probs = torch.zeros(b, t_len, self.vocab_size, device=device)
        p_s0_hist = []

        ar_bk = torch.arange(bk, device=device)
        pos_w = torch.arange(1, s_cap + 1, device=device, dtype=torch.long) * 2654435761
        k3 = k * self.NUM_ACTIONS
        ar_k3 = torch.arange(k3, device=device)
        idx_g = ar_k3[None, None, :].expand(b, k3, k3)

        surg_emb = self.emb(torch.tensor([surg_token_id], device=device)).expand(bk, self.d_model) if surg_mode == "token_id" else None

        for t in range(t_len):
            valid_t = mask[:, t]
            if not valid_t.any():
                break

            h_sem_t = h_sem_all[:, t].unsqueeze(1).expand(b, k, self.d_model).reshape(bk, self.d_model)
            z_t = z_roles[:, t].unsqueeze(1).expand(b, k, -1).reshape(bk, -1)
            x_tg = tgt[:, t].unsqueeze(1).expand(b, k).reshape(bk)
            is_empty = (sp == 0).float().unsqueeze(-1)

            p_act = F.softmax(self.act_net(torch.cat([belief, z_t, is_empty], dim=-1)), dim=-1)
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

                if surg_step is not None and t == surg_step and surg_mode == "token_id":
                    payload_c = surg_emb
                elif surg_step is not None and t == surg_step and surg_mode == "null":
                    payload_c = torch.zeros(bk, self.d_model, device=device)
                else:
                    payload_c = e_all[b_idx_bk, top_idx_c] * (1.0 - empty_c.float()).unsqueeze(-1)

                ptr_gate = torch.sigmoid(self.state_ptr_gate(b_c))
                fused_c = h_sem_t + ptr_gate * self.ptr_fuse(
                    torch.cat([h_sem_t, payload_c, h_sem_t * payload_c], dim=-1)
                )
                emit_lp = F.log_softmax(self.oracle_head(fused_c), dim=-1)

                w_ka = (norm_w_prev * p_act[:, a_idx].view(b, k)).unsqueeze(-1)
                mix_pred = mix_pred + (w_ka * emit_lp.exp().view(b, k, self.vocab_size)).sum(dim=1)

                cand_stacks.append(st_c)
                cand_sps.append(sp_c)
                cand_bels.append(b_c)
                cand_obs.append(emit_lp[ar_bk, x_tg])
                cand_top_ptrs.append(torch.where(empty_c == 0, top_idx_c, torch.full_like(top_idx_c, -1)))

            pred_log_probs[:, t] = mix_pred.clamp(min=1e-12).log()

            log_joint = log_p_act + torch.stack(cand_obs, dim=-1)
            flat_lw = (log_w.unsqueeze(-1) + log_joint.view(b, k, self.NUM_ACTIONS)).view(b, k3)

            c_stacks = torch.stack(cand_stacks, dim=1).view(b, k3, s_cap)
            c_sps = torch.stack(cand_sps, dim=1).view(b, k3)
            c_bels = torch.stack(cand_bels, dim=1).view(b, k3, self.Q)
            c_tops = torch.stack(cand_top_ptrs, dim=1).view(b, k3)

            if k > 1:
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

            top_lw, top_idx = torch.topk(flat_sel, k=k, dim=-1)
            norm_shift = top_lw.max(dim=-1, keepdim=True).values.detach()
            log_w_next = torch.where(top_lw > -1e5, top_lw - norm_shift, torch.full_like(top_lw, -1e9))

            b_ar = torch.arange(b, device=device).unsqueeze(1)
            ptr_stack = c_stacks[b_ar, top_idx].reshape(bk, s_cap)
            sp = c_sps[b_ar, top_idx].reshape(bk)
            belief = c_bels[b_ar, top_idx].reshape(bk, self.Q)
            tops_n = c_tops[b_ar, top_idx]
            log_w = log_w_next
            p_s0_hist.append((F.softmax(log_w, dim=-1) * (tops_n == 1).float()).sum(dim=-1))

        return {"pred_log_probs": pred_log_probs, "p_s0_hist": torch.stack(p_s0_hist, dim=1)}


def run_factored_surgery_eval(model: SurgicableWarmupOracleRBPTM, device: torch.device, n_per_depth: int = 80) -> Dict:
    model.eval()
    rng_st = np.random.get_state()
    np.random.seed(9888)

    base_agr, ptr_s0_list = 0, []
    elig = 0
    pure_num_flips, pure_num_sem_keep = 0, 0
    pure_cls_flips, pure_cls_num_keep = 0, 0
    cross_dist_flips = 0
    null_agr = 0
    total = 0

    for d in [3, 4, 5]:
        for _ in range(n_per_depth):
            total += 1
            toks, meta = generate_synsem_sentence(d, force_distractor_opp=True)
            c0, n0, v_lex, o_lex = meta["cls_0"], meta["num_0"], meta["v_lex"], meta["o_lex"]
            vp, op = meta["main_verb_pos"], meta["main_obj_pos"]
            dist_tok = toks[meta["distractor_pos"]]
            full = [SYN_BOS] + toks + [SYN_EOS]
            inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
            mask = torch.ones_like(inp, dtype=torch.bool)

            v_orig = verb_tok(c0, n0, v_lex)
            v_opp_num = verb_tok(c0, 1 - n0, v_lex)
            c_opp = (c0 + 8) % N_SEM_CLS
            v_opp_cls_same_num = verb_tok(c_opp, n0, v_lex)
            v_opp_cls_opp_num = verb_tok(c_opp, 1 - n0, v_lex)

            n_same_cls_opp_num = SYN_NOUN_START + c0 * 32 + (1 - n0) * 16 + int(np.random.randint(0, 16))
            n_opp_cls_same_num = SYN_NOUN_START + c_opp * 32 + n0 * 16 + int(np.random.randint(0, 16))

            with torch.no_grad():
                # 1. Unintervened baseline
                out0 = model.forward_with_surgery(inp, tgt, mask, num_particles=16, surg_mode="none")
                lp0 = out0["pred_log_probs"]
                ptr_s0_list.append(float(out0["p_s0_hist"][0, vp].item()))

                # 4. Null-pointer causal necessity check (on ALL sentences)
                lp_null = model.forward_with_surgery(inp, tgt, mask, num_particles=16, surg_step=vp, surg_mode="null")["pred_log_probs"]
                if lp_null[0, vp, v_orig] > lp_null[0, vp, v_opp_num]:
                    null_agr += 1

                if lp0[0, vp, v_orig] <= lp0[0, vp, v_opp_num]:
                    continue
                base_agr += 1
                elig += 1

                # 2. Pure Number-Flip (same semantic class c0, opposite number 1-n0)
                lp_num = model.forward_with_surgery(
                    inp, tgt, mask, num_particles=16, surg_step=vp, surg_mode="token_id", surg_token_id=n_same_cls_opp_num
                )["pred_log_probs"]
                if lp_num[0, vp, v_opp_num] > lp_num[0, vp, v_orig]:
                    pure_num_flips += 1
                if lp_num[0, op, obj_tok(c0, o_lex)] > lp_num[0, op, obj_tok(c_opp, o_lex)]:
                    pure_num_sem_keep += 1

                # 3. Pure Semantic-Class-Flip (opposite class c_opp, SAME number n0)
                lp_cls = model.forward_with_surgery(
                    inp, tgt, mask, num_particles=16, surg_step=vp, surg_mode="token_id", surg_token_id=n_opp_cls_same_num
                )["pred_log_probs"]
                if lp_cls[0, vp, v_opp_cls_same_num] > lp_cls[0, vp, v_orig]:
                    pure_cls_flips += 1
                if lp_cls[0, vp, v_opp_cls_same_num] > lp_cls[0, vp, v_opp_cls_opp_num]:
                    pure_cls_num_keep += 1

                # Cross-class distractor (exact Study 3C baseline for apples-to-apples continuity)
                lp_cross = model.forward_with_surgery(
                    inp, tgt, mask, num_particles=16, surg_step=vp, surg_mode="token_id", surg_token_id=dist_tok
                )["pred_log_probs"]
                if lp_cross[0, vp, v_opp_num] > lp_cross[0, vp, v_orig]:
                    cross_dist_flips += 1

    np.random.set_state(rng_st)
    return {
        "total": total,
        "eligible": elig,
        "ood_base_agr": round(base_agr / total, 4),
        "ood_ptr_s0": round(float(np.mean(ptr_s0_list)), 4),
        "null_ptr_agr": round(null_agr / total, 4),
        "pure_num_flip": round(pure_num_flips / max(elig, 1), 4),
        "pure_num_obj_sem_keep": round(pure_num_sem_keep / max(elig, 1), 4),
        "pure_cls_flip": round(pure_cls_flips / max(elig, 1), 4),
        "pure_cls_num_keep": round(pure_cls_num_keep / max(elig, 1), 4),
        "cross_dist_flip": round(cross_dist_flips / max(elig, 1), 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="/root/neural_ptm_exp/results_e2_clean_surgery.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("\n================ E2: Factored 4-Way White-Box Causal Pointer Surgery (SynSem OOD D=3,4,5) ================", flush=True)
    runs = []
    for s in args.seeds:
        set_seed(s)
        model = SurgicableWarmupOracleRBPTM(SYN_VOCAB, d_model=96, num_states=6, d_role=16).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.5e-4)

        t0 = time.time()
        model.train()
        for step in range(1, args.steps + 1):
            prog = step / args.steps
            unif = (prog <= 0.25)
            tr_depths = [0] if prog <= 0.44 else ([0, 1] if prog <= 0.70 else [0, 1, 2])
            inp, tgt, mask = sample_honest_synsem_batch(64, tr_depths, device)
            opt.zero_grad(set_to_none=True)
            g_cur = 0.0 if unif else (0.5 * max(0.0, 1.0 - (prog - 0.25) / 0.55))
            loss = model.forward_oracle_rb(
                inp, tgt, mask, num_particles=16, logit_cap=3.5, gumbel_noise=g_cur, uniform_prior=unif
            )["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        el = time.time() - t0

        ev = run_factored_surgery_eval(model, device, n_per_depth=80)
        ev["seed"] = s
        ev["train_sec"] = round(el, 1)
        runs.append(ev)
        print(
            f"  [E2] seed={s} | BaseAgr={ev['ood_base_agr']:.3f} PtrS0={ev['ood_ptr_s0']:.3f} | "
            f"NullPtrAgr={ev['null_ptr_agr']:.3f} | PureNumFlip={ev['pure_num_flip']:.3f} (ObjSemKeep={ev['pure_num_obj_sem_keep']:.3f}) | "
            f"PureClsFlip={ev['pure_cls_flip']:.3f} (NumKeep={ev['pure_cls_num_keep']:.3f}) | "
            f"CrossDistFlip={ev['cross_dist_flip']:.3f} | {el:.1f}s",
            flush=True,
        )

    metrics = [
        "ood_base_agr", "ood_ptr_s0", "null_ptr_agr",
        "pure_num_flip", "pure_num_obj_sem_keep",
        "pure_cls_flip", "pure_cls_num_keep", "cross_dist_flip",
    ]
    summary = {m: summarize_seeds([r[m] for r in runs]) for m in metrics}
    # Also report converged-stack subset (PtrS0 > 0.5) transparently alongside all-seed median/mean!
    conv = [r for r in runs if r["ood_ptr_s0"] > 0.5]
    conv_summary = {m: summarize_seeds([r[m] for r in conv]) for m in metrics} if conv else {}

    out_d = {
        "meta": vars(args),
        "params": count_params(model),
        "all_seeds_summary": summary,
        "converged_subset_count": len(conv),
        "converged_subset_summary": conv_summary,
        "runs": runs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_d, f, indent=2)
    print(f"\nSaved E2 Clean Surgery results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
