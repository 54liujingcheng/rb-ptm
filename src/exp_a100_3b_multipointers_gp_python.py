"""
A100 EXPERIMENT 3B: Multi-Pointer (H=2 Parallel Discrete Stacks + Wider Local Context) RB-PTM
on BOTH Remaining Bottlenecks from Report 08:
  1. Part 3B-1 (Real Python 3.12 Stdlib Source Code, 714 files, exact same 70/30 file-disjoint split as E4b!):
       - Previous single-stack W=2 Oracle-RB-PTM (214K) achieved best OOD-Deep PPL (12.81)
         but trailed on non-paren closing accuracy (`NonP=0.670` vs `DeltaNet 0.847` / `RoPE-TF 0.803`).
       - Upgrade: **Multi-Pointer (H=2 Parallel Discrete Pointer Stacks) + Local Window W=6** (~245K params,
         smaller than RoPE-TF 322K & Soft-Tape 252K!).
       - Tests BOTH `W=6 + H=1` (window ablation) AND `W=6 + H=2` (multi-pointer upgrade) across 5 seeds!
  2. Part 3B-2 (Unbracketed Garden-Path E1-B, V=1,040, 5 seeds):
       - Previous single-stack Legal-Stack E1-B cut D1..D3 PPL 2x–16x by capturing the nearer 2-token
         `V_amb -> N_pp` dependency (+3.5 nats), leaving `PtrS0 = 0.00`.
       - Upgrade: **H=2 Parallel Discrete Pointer Stacks** with a mild slot-diversity regularizer
         (encouraging Stack 2 to retain a distinct historical token slot from Stack 1!), honestly
         testing whether H=2 unlocks simultaneous `V_amb->N_pp` AND long-range `S_0 ... V_main` tracking!
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import RoPECausalBlock, count_params, set_seed, summarize_seeds
from exp_e4b_real_python_code import eval_code_pool, extract_real_python_dataset, sample_code_batch
from exp_prop3_no_ptm import SYN_BOS, SYN_EOS, SYN_PAD, SYN_VOCAB, verb_tok
from exp_deep3_oracle_rbptm_nl import generate_garden_path_sentence, sample_gp_batch


class MultiPointerCodeRBPTM(nn.Module):
    """
    H-Pointer (H=1 or H=2 Parallel Discrete Stacks) Oracle-RB-PTM with configurable local window W!
    Factored joint actions:
      - H=1: 3 legal actions {PUSH, POP, NOOP}
      - H=2: 9 factored actions (a1, a2) in {PUSH, POP, NOOP}^2 with legal empty-stack POP masking
             and exact Hypothesis Recombination (joint 2-stack polynomial hash merging!)
    """

    def __init__(self, vocab_size: int = 512, d_model: int = 96, num_states: int = 6, d_role: int = 16, n_heads_ptr: int = 2, local_window: int = 6):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.Q = num_states
        self.d_role = d_role
        self.H = n_heads_ptr
        self.local_window = local_window
        self.num_acts = 3 ** n_heads_ptr  # 3 for H=1, 9 for H=2

        self.emb = nn.Embedding(vocab_size, d_model)
        self.local_blk = RoPECausalBlock(d_model, n_heads=4)
        self.ln_f = nn.LayerNorm(d_model)

        # Fuse local context + H distinct discrete pointer payloads!
        in_fuse = d_model + n_heads_ptr * 2 * d_model
        self.ptr_fuse = nn.Sequential(
            nn.Linear(in_fuse, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.oracle_head = nn.Linear(d_model, vocab_size)

        self.role_proj = nn.Linear(d_model, d_role)
        # Factored per-head action nets (tiny params, independent specialization!)
        self.act_nets = nn.ModuleList([
            nn.Sequential(
                nn.Linear(num_states + 2 * d_role + n_heads_ptr, 40),
                nn.Tanh(),
                nn.Linear(40, 3),
            )
            for _ in range(n_heads_ptr)
        ])
        self.trans_logits = nn.Parameter(torch.randn(self.num_acts, 2, num_states, num_states) * 0.15)
        with torch.no_grad():
            self.trans_logits.add_(torch.eye(num_states)[None, None, :, :] * 1.3)
        self.init_belief_logits = nn.Parameter(torch.zeros(num_states))
        self.state_ptr_gate = nn.Linear(num_states, 1)
        nn.init.constant_(self.state_ptr_gate.bias, 1.0)

    def forward_code_rb(self, inp: torch.Tensor, tgt: torch.Tensor, mask: torch.Tensor, num_particles: int = 8, uniform_prior: bool = False, div_weight: float = 0.0) -> Dict:
        b, t_len = inp.shape
        k = num_particles
        bk = b * k
        H = self.H
        A = self.num_acts
        device = inp.device
        s_cap = max(t_len + 4, 48)

        e_all = self.emb(inp)
        h_sem_all = self.ln_f(self.local_blk(e_all, window_size=self.local_window))
        z_roles = torch.tanh(self.role_proj(e_all))
        z_prev = torch.cat([torch.zeros(b, 1, self.d_role, device=device), z_roles[:, :-1]], dim=1)
        z_ctrl_all = torch.cat([z_prev, z_roles], dim=-1)

        b_idx_bk = torch.arange(b, device=device).unsqueeze(1).expand(b, k).reshape(bk)
        # H parallel discrete stacks: [BK, H, s_cap] and stack pointers [BK, H]
        ptr_stacks = torch.zeros(bk, H, s_cap, dtype=torch.long, device=device)
        sps = torch.zeros(bk, H, dtype=torch.long, device=device)
        belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(bk, self.Q).clone()

        log_w = torch.full((b, k), -1e9, device=device)
        log_w[:, 0] = 0.0
        total_ll = torch.zeros(b, device=device)
        div_loss = torch.zeros((), device=device)
        pred_log_probs = torch.zeros(b, t_len, self.vocab_size, device=device)
        top_ptr_hist = []

        ar_bk = torch.arange(bk, device=device)
        pos_w = torch.arange(1, s_cap + 1, device=device, dtype=torch.long) * 2654435761
        kA = k * A
        ar_kA = torch.arange(kA, device=device)
        idx_g = ar_kA[None, None, :].expand(b, kA, kA)

        # Decode action tuple for a_idx in 0..3^H - 1
        act_tuples = []
        for a_idx in range(A):
            if H == 1:
                act_tuples.append((a_idx,))
            else:
                act_tuples.append((a_idx // 3, a_idx % 3))

        for t in range(t_len):
            valid_t = mask[:, t]
            if not valid_t.any():
                break

            h_sem_t = h_sem_all[:, t].unsqueeze(1).expand(b, k, self.d_model).reshape(bk, self.d_model)
            z_t = z_ctrl_all[:, t].unsqueeze(1).expand(b, k, -1).reshape(bk, -1)
            x_tg = tgt[:, t].unsqueeze(1).expand(b, k).reshape(bk)
            is_empty_h = (sps == 0)  # [BK, H]
            ctrl_in = torch.cat([belief, z_t, is_empty_h.float()], dim=-1)

            # Factored per-head legal action log-probabilities
            log_p_heads = []
            for h_i in range(H):
                if uniform_prior:
                    la = torch.zeros((bk, 3), device=device)
                else:
                    raw = self.act_nets[h_i](ctrl_in)
                    la = 3.5 * torch.tanh(raw / 3.5) if self.training else raw
                la = la.clone()
                la[:, 1] = torch.where(is_empty_h[:, h_i], torch.full_like(la[:, 1], -1e9), la[:, 1])
                log_p_heads.append(F.log_softmax(la, dim=-1))  # [BK, 3]

            # Joint factored log_p_act [BK, 3^H]
            if H == 1:
                log_p_act = log_p_heads[0]
            else:
                log_p_act = (log_p_heads[0].unsqueeze(2) + log_p_heads[1].unsqueeze(1)).reshape(bk, 9)
            p_act = log_p_act.exp()

            cand_stacks, cand_sps, cand_bels, cand_obs, cand_tops = [], [], [], [], []
            norm_w_prev = F.softmax(log_w, dim=-1)
            mix_pred = torch.zeros(b, self.vocab_size, device=device)

            for a_idx, tup in enumerate(act_tuples):
                st_c = ptr_stacks.clone()
                sp_c = sps.clone()
                for h_i, ah in enumerate(tup):
                    if ah == 0:
                        st_c[ar_bk, h_i, sp_c[:, h_i].clamp(0, s_cap - 1)] = t
                        sp_c[:, h_i] = (sp_c[:, h_i] + 1).clamp(0, s_cap)
                    elif ah == 1:
                        sp_c[:, h_i] = (sp_c[:, h_i] - 1).clamp(min=0)

                any_empty = (sp_c.sum(dim=-1) == 0).long()
                T_mat = F.softmax(self.trans_logits[a_idx], dim=-1)
                b_c = torch.bmm(belief.unsqueeze(1), T_mat[any_empty]).squeeze(1)

                fuse_parts = [h_sem_t]
                tops_h = []
                for h_i in range(H):
                    e_h = (sp_c[:, h_i] == 0)
                    top_i = st_c[ar_bk, h_i, (sp_c[:, h_i] - 1).clamp(0, s_cap - 1)]
                    pay_h = e_all[b_idx_bk, top_i] * (~e_h).float().unsqueeze(-1)
                    fuse_parts.append(pay_h)
                    fuse_parts.append(h_sem_t * pay_h)
                    tops_h.append(torch.where(~e_h, top_i, torch.full_like(top_i, -1)))

                gate = torch.sigmoid(self.state_ptr_gate(b_c))
                fused_c = h_sem_t + gate * self.ptr_fuse(torch.cat(fuse_parts, dim=-1))
                emit_lp = F.log_softmax(self.oracle_head(fused_c), dim=-1)

                if not self.training:
                    w_ka = (norm_w_prev * p_act[:, a_idx].view(b, k)).unsqueeze(-1)
                    mix_pred = mix_pred + (w_ka * emit_lp.exp().view(b, k, self.vocab_size)).sum(dim=1)

                cand_stacks.append(st_c)
                cand_sps.append(sp_c)
                cand_bels.append(b_c)
                cand_obs.append(emit_lp[ar_bk, x_tg])
                cand_tops.append(torch.stack(tops_h, dim=-1))  # [BK, H]

            if not self.training:
                pred_log_probs[:, t] = mix_pred.clamp(min=1e-12).log()

            log_joint = log_p_act + torch.stack(cand_obs, dim=-1)
            flat_lw = (log_w.unsqueeze(-1) + log_joint.view(b, k, A)).view(b, kA)
            total_ll = total_ll + (torch.logsumexp(flat_lw, dim=-1) - torch.logsumexp(log_w, dim=-1)) * valid_t.float()

            # Optional slot-diversity penalty for H=2: gently penalize both heads holding the exact same slot!
            c_tops = torch.stack(cand_tops, dim=1).view(b, kA, H)
            if self.training and div_weight > 0.0 and H == 2:
                post_w = F.softmax(flat_lw, dim=-1)
                same_nonempty = ((c_tops[:, :, 0] == c_tops[:, :, 1]) & (c_tops[:, :, 0] >= 0)).float()
                div_loss = div_loss + (post_w * same_nonempty).sum(dim=-1).mean() * valid_t.float().mean()

            if not self.training:
                post_w = F.softmax(flat_lw, dim=-1)
                top_ptr_hist.append((c_tops.detach(), post_w.detach()))

            c_stacks = torch.stack(cand_stacks, dim=1).view(b, kA, H, s_cap)
            c_sps = torch.stack(cand_sps, dim=1).view(b, kA, H)
            c_bels = torch.stack(cand_bels, dim=1).view(b, kA, self.Q)

            # Exact Hypothesis Recombination over joint H-stack configuration!
            if k > 1:
                with torch.no_grad():
                    active = torch.arange(s_cap, device=device)[None, None, None, :] < c_sps.unsqueeze(-1)
                    st_h = ((c_stacks + 1) * active.long() * pos_w[None, None, None, :]).sum(dim=-1)  # [B, kA, H]
                    if H == 1:
                        sig = c_sps[:, :, 0] * 1000003 + (st_h[:, :, 0] % 1000003)
                    else:
                        s0 = c_sps[:, :, 0] * 1000003 + (st_h[:, :, 0] % 1000003)
                        s1 = c_sps[:, :, 1] * 1000003 + (st_h[:, :, 1] % 1000003)
                        sig = s0 * 1000033 + s1
                    eq = (sig.unsqueeze(2) == sig.unsqueeze(1)) & (flat_lw.unsqueeze(1) > -1e5)
                    first_i = torch.where(eq, idx_g, torch.full_like(idx_g, kA)).min(dim=-1).values
                    is_canon = (first_i == ar_kA[None, :]) & (flat_lw > -1e5)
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
            vm_bk = valid_t.unsqueeze(1).expand(b, k).reshape(bk)
            ptr_stacks = torch.where(vm_bk[:, None, None], c_stacks[b_ar, top_idx].reshape(bk, H, s_cap), ptr_stacks)
            sps = torch.where(vm_bk[:, None], c_sps[b_ar, top_idx].reshape(bk, H), sps)
            belief = torch.where(vm_bk[:, None], c_bels[b_ar, top_idx].reshape(bk, self.Q), belief)
            log_w = torch.where(valid_t.unsqueeze(1), log_w_next, log_w)

        nll = -total_ll.sum() / mask.float().sum().clamp(min=1.0)
        return {
            "loss": nll + div_weight * (div_loss / max(t_len, 1)),
            "nll": nll,
            "pred_log_probs": pred_log_probs,
            "top_ptr_hist": top_ptr_hist,
        }


@torch.no_grad()
def eval_gp_multipointers(model: MultiPointerCodeRBPTM, device: torch.device, k_eval: int = 16) -> Dict:
    model.eval()
    by_depth = {}
    ood_ptr_s0 = []
    for d in range(5):
        set_seed(7000 + d)
        seqs, metas = [], []
        for _ in range(160):
            toks, m = generate_garden_path_sentence(d, force_distractor_opp=(d > 0))
            seqs.append(toks); metas.append(m)
        max_len = max(len(s) + 1 for s in seqs)
        inp = torch.full((len(seqs), max_len), SYN_PAD, dtype=torch.long, device=device)
        tgt = torch.full((len(seqs), max_len), SYN_PAD, dtype=torch.long, device=device)
        mask = torch.zeros((len(seqs), max_len), dtype=torch.bool, device=device)
        for i, s in enumerate(seqs):
            full = [SYN_BOS] + s + [SYN_EOS]
            L = len(s) + 1
            inp[i, :L] = torch.tensor(full[:-1], dtype=torch.long, device=device)
            tgt[i, :L] = torch.tensor(full[1:], dtype=torch.long, device=device)
            mask[i, :L] = True

        out = model.forward_code_rb(inp, tgt, mask, num_particles=k_eval)
        lp = out["pred_log_probs"]
        nll = -(lp.gather(2, tgt.unsqueeze(-1)).squeeze(-1) * mask.float()).sum() / mask.float().sum()
        ppl = math.exp(min(float(nll.item()), 20.0))

        agr_ok = 0
        for i, m in enumerate(metas):
            vp = m["main_verb_pos"]
            good_id = verb_tok(m["cls_0"], m["num_0"], m["v_lex"])
            bad_id = verb_tok(m["cls_0"], 1 - m["num_0"], m["v_lex"])
            agr_ok += int(lp[i, vp, good_id].item() > lp[i, vp, bad_id].item())
            if d >= 2:
                ct, pw = out["top_ptr_hist"][vp]
                hit_any = (ct[i] == 1).any(dim=-1).float()
                ood_ptr_s0.append(float((pw[i] * hit_any).sum().item()))
        by_depth[f"D{d}"] = {"ppl": round(ppl, 2), "agree_acc": round(agr_ok / len(metas), 4)}
    return {"by_depth": by_depth, "ood_ptr_s0_anyhead": round(float(np.mean(ood_ptr_s0)), 4)}


def run_3b1_python_multipointers(steps: int, seeds: List[int], device: torch.device) -> Dict:
    print("\n================ A100 EXP 3B-1: Multi-Pointer (H=1,2 + W=6) on Real Python 3.12 Stdlib (714 Files) ================", flush=True)
    vocab, w2i, train_id, test_id, test_ood = extract_real_python_dataset(vocab_size=512, max_files=800)
    close_ids = [w2i[")"], w2i["]"], w2i["}"]]
    out = {"dataset_stats": {"vocab": len(vocab), "train_id": len(train_id), "test_id": len(test_id), "test_ood": len(test_ood)}, "variants": {}}

    for label, h_ptr, w_loc, d_m in [
        ("rb_ptm_h1_w6", 1, 6, 96),
        ("rb_ptm_h2_w6", 2, 6, 96),
    ]:
        runs = []
        for s in seeds:
            set_seed(s)
            model = MultiPointerCodeRBPTM(len(vocab), d_model=d_m, num_states=6, d_role=16, n_heads_ptr=h_ptr, local_window=w_loc).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
            t0 = time.time()
            model.train()
            for step in range(1, steps + 1):
                inp, tgt, mask = sample_code_batch(train_id, 32, device)
                opt.zero_grad(set_to_none=True)
                res = model.forward_code_rb(inp, tgt, mask, num_particles=6, uniform_prior=(step <= 180), div_weight=(0.05 if h_ptr == 2 else 0.0))
                res["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            el = time.time() - t0
            r_id = eval_code_pool(model, "oracle_rb_ptm", test_id, close_ids, device, max_eval=256)
            r_ood = eval_code_pool(model, "oracle_rb_ptm", test_ood, close_ids, device, max_eval=256)
            runs.append({"seed": s, "train_sec": round(el, 1), "id": r_id, "ood": r_ood})
            print(
                f"  [3B-1 {label:14s}] seed={s} ({count_params(model)}p) | "
                f"ID: PPL={r_id['ppl']:.2f}, NonP={r_id['nonparen_close_acc']:.3f} | "
                f"OOD: PPL={r_ood['ppl']:.2f}, Close={r_ood['close_acc']:.3f}, Macro={r_ood['macro_close_acc']:.3f}, NonP={r_ood['nonparen_close_acc']:.3f} | {el:.1f}s",
                flush=True,
            )
        out["variants"][label] = {
            "params": count_params(model),
            "id_ppl": summarize_seeds([r["id"]["ppl"] for r in runs]),
            "ood_ppl": summarize_seeds([r["ood"]["ppl"] for r in runs]),
            "ood_close_acc": summarize_seeds([r["ood"]["close_acc"] for r in runs]),
            "ood_macro_acc": summarize_seeds([r["ood"]["macro_close_acc"] for r in runs]),
            "ood_nonparen_acc": summarize_seeds([r["ood"]["nonparen_close_acc"] for r in runs]),
            "runs": runs,
        }
    return out


def run_3b2_gp_multipointers(steps: int, seeds: List[int], device: torch.device) -> Dict:
    print("\n================ A100 EXP 3B-2: H=2 Multi-Pointer Legal-Stack on Unbracketed Garden-Path (V=1,040) ================", flush=True)
    runs = []
    for s in seeds:
        set_seed(s)
        model = MultiPointerCodeRBPTM(SYN_VOCAB, d_model=96, num_states=6, d_role=16, n_heads_ptr=2, local_window=1).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
        t0 = time.time()
        model.train()
        for step in range(1, steps + 1):
            depths = [1] if step <= steps // 2 else [0, 1]
            inp, tgt, mask = sample_gp_batch(48, depths, device=device)
            opt.zero_grad(set_to_none=True)
            res = model.forward_code_rb(inp, tgt, mask, num_particles=12, uniform_prior=(step <= steps // 2), div_weight=0.15)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        el = time.time() - t0
        ev = eval_gp_multipointers(model, device, k_eval=16)
        ev["seed"] = s; ev["train_sec"] = round(el, 1)
        runs.append(ev)
        bd = ev["by_depth"]
        print(
            f"  [3B-2 H=2 GP] seed={s} ({count_params(model)}p) | "
            + " | ".join(f"{k}:PPL={bd[k]['ppl']:.1f},Agr={bd[k]['agree_acc']:.2f}" for k in ["D0", "D1", "D2", "D3", "D4"])
            + f" | PtrS0_any={ev['ood_ptr_s0_anyhead']:.3f} | {el:.1f}s",
            flush=True,
        )
    return {
        "params": count_params(model),
        "by_depth": {
            f"D{d}": {
                "ppl": summarize_seeds([r["by_depth"][f"D{d}"]["ppl"] for r in runs]),
                "agree_acc": summarize_seeds([r["by_depth"][f"D{d}"]["agree_acc"] for r in runs]),
            }
            for d in range(5)
        },
        "ood_ptr_s0_anyhead": summarize_seeds([r["ood_ptr_s0_anyhead"] for r in runs]),
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps_py", type=int, default=1000)
    parser.add_argument("--steps_gp", type=int, default=1600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp3b_multipointers.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = {"meta": vars(args)}
    out["exp3b1_real_python_multipointers"] = run_3b1_python_multipointers(args.steps_py, args.seeds, device)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    out["exp3b2_garden_path_h2"] = run_3b2_gp_multipointers(args.steps_gp, args.seeds, device)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved A100 Exp 3B results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
