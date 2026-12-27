"""
EXPERIMENT E4a-v2 (P1 — Real Pretrained 124M GPT-2 StreamingLLM-W4 + Discrete RB-PTM Pointer Adapter!):

Fixes the two exact engineering gaps caught by E4a-v1:
  1. Receptive-Field Alignment (`StreamingLLM W = 4` with Attention Sink `j == 0`):
     Under `W = 6`, GPT-2 already solved `D = 0` and `D = 1` (100% locally!), leaving ZERO gradient
     for `fuse_up` during warmup. Under `StreamingLLM W = 4` (Attention Sink `j=0` + local window 4),
     `D = 0` stays fluent locally while `D = 1` (`dist = 4`) ALREADY requires the discrete pointer stack,
     so legal-stack exact-enumeration warmup on `D = 1` (`K=24`) directly unlocks `e_gpt2(S_0) -> verb`!
  2. Real English Prose Replay (15% batches): preserves GPT-2's pretrained general English prose PPL
     (preventing the `2,800+` PPL collapse seen in standard `MLP-Adapter`!) while testing ZERO-SHOT
     generalization on 100% UNSEEN real English nouns & verbs at adversarial depths `D = 0..5`!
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import count_params, set_seed, summarize_seeds
from exp_e4a_gpt2_real_english import (
    REAL_ENGLISH_PROSE,
    GPT2MLPAdapter,
    GPT2RBPTMAdapter,
    make_english_pair,
    make_sliding_window_mask,
    sample_english_train_batch,
)

# Separate train-replay prose (distinct from the 16 held-out evaluation sentences in REAL_ENGLISH_PROSE!)
TRAIN_REPLAY_PROSE = [
    "Researchers across many disciplines rely on reproducible benchmarks to evaluate new machine learning algorithms.",
    "Early autumn mornings in the northern hills bring crisp air and golden leaves along the riverbanks.",
    "By carefully balancing memory efficiency with expressive power, engineers can deploy models on modest hardware.",
    "The violinist practiced the concerto every afternoon until every passage sounded effortless and clear.",
    "Historical archives preserve letters, maps, and treaties that help scholars reconstruct distant centuries.",
    "When designing distributed systems, fault tolerance requires clear protocols for handling delayed messages.",
    "Fresh rain washed over the cobblestone streets as lanterns began glowing outside the small bookshops.",
    "Advances in telescope optics allowed astronomers to measure the composition of distant exoplanet atmospheres.",
]


class LegalGPT2RBPTMAdapter(GPT2RBPTMAdapter):
    """Same lightweight 0.29%-param discrete Beam-FIVO Pointer-Stack adapter, with legal empty-stack POP masking!"""

    def forward_adapter(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        num_particles: int = 16,
        uniform_prior: bool = False,
        eval_step_only: int = -1,
    ) -> Dict:
        b, t_len = inp.shape
        k = num_particles
        bk = b * k
        device = inp.device
        s_cap = max(t_len + 4, 48)

        e_all, h_gpt = self._extract_gpt2_feats(inp)
        h_low_all = self.h_down(h_gpt)
        p_low_all = self.p_down(e_all)
        z_roles = torch.tanh(self.role_proj(e_all))
        z_prev = torch.cat([torch.zeros(b, 1, self.d_role, device=device), z_roles[:, :-1]], dim=1)
        z_ctrl_all = torch.cat([z_prev, z_roles], dim=-1)

        lm_w = self.gpt2.lm_head.weight

        b_idx_bk = torch.arange(b, device=device).unsqueeze(1).expand(b, k).reshape(bk)
        ptr_stack = torch.zeros(bk, s_cap, dtype=torch.long, device=device)
        sp = torch.zeros(bk, dtype=torch.long, device=device)
        belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(bk, self.Q).clone()

        log_w = torch.full((b, k), -1e9, device=device)
        log_w[:, 0] = 0.0

        total_ll = torch.zeros(b, device=device)
        delta_reg = torch.zeros((), device=device)
        step_pred_lp = None
        p_s0_at_eval = None

        ar_bk = torch.arange(bk, device=device)
        pos_w = torch.arange(1, s_cap + 1, device=device, dtype=torch.long) * 2654435761
        k3 = k * self.NUM_ACTIONS
        ar_k3 = torch.arange(k3, device=device)
        idx_g = ar_k3[None, None, :].expand(b, k3, k3)

        for t in range(t_len):
            valid_t = mask[:, t]
            if not valid_t.any():
                break

            h_g_t = h_gpt[:, t].unsqueeze(1).expand(b, k, self.d_model).reshape(bk, self.d_model)
            h_l_t = h_low_all[:, t].unsqueeze(1).expand(b, k, -1).reshape(bk, -1)
            z_t = z_ctrl_all[:, t].unsqueeze(1).expand(b, k, -1).reshape(bk, -1)
            x_tg = tgt[:, t].unsqueeze(1).expand(b, k).reshape(bk)
            is_empty_b = (sp == 0)
            is_empty = is_empty_b.float().unsqueeze(-1)

            if uniform_prior:
                logits_a = torch.zeros((bk, self.NUM_ACTIONS), device=device)
            else:
                raw_a = self.act_net(torch.cat([belief, z_t, is_empty], dim=-1))
                logits_a = 3.5 * torch.tanh(raw_a / 3.5) if self.training else raw_a

            # Legal stack constraint: cannot POP when stack is empty!
            logits_a = logits_a.clone()
            logits_a[:, 1] = torch.where(is_empty_b, torch.full_like(logits_a[:, 1], -1e9), logits_a[:, 1])
            p_act = F.softmax(logits_a, dim=-1)
            log_p_act = F.log_softmax(logits_a, dim=-1)

            cand_stacks, cand_sps, cand_bels, cand_obs, cand_tops = [], [], [], [], []
            norm_w_prev = F.softmax(log_w, dim=-1)
            mix_step = torch.zeros(b, self.vocab_size, device=device) if (not self.training and t == eval_step_only) else None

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

                pl_c = p_low_all[b_idx_bk, top_idx_c] * (1.0 - empty_c.float()).unsqueeze(-1)
                gate = torch.sigmoid(self.state_ptr_gate(b_c))
                delta_h = gate * self.fuse_up(torch.cat([h_l_t, pl_c, h_l_t * pl_c], dim=-1))
                if self.training:
                    delta_reg = delta_reg + delta_h.pow(2).mean()
                emit_lp = F.log_softmax(F.linear(h_g_t + delta_h, lm_w), dim=-1)

                if mix_step is not None:
                    w_ka = (norm_w_prev * p_act[:, a_idx].view(b, k)).unsqueeze(-1)
                    mix_step = mix_step + (w_ka * emit_lp.exp().view(b, k, self.vocab_size)).sum(dim=1)

                cand_stacks.append(st_c)
                cand_sps.append(sp_c)
                cand_bels.append(b_c)
                cand_obs.append(emit_lp[ar_bk, x_tg])
                cand_tops.append(torch.where(empty_c == 0, top_idx_c, torch.full_like(top_idx_c, -1)))

            if mix_step is not None:
                step_pred_lp = mix_step.clamp(min=1e-12).log()

            log_joint = log_p_act + torch.stack(cand_obs, dim=-1)
            flat_lw = (log_w.unsqueeze(-1) + log_joint.view(b, k, self.NUM_ACTIONS)).view(b, k3)
            total_ll = total_ll + (torch.logsumexp(flat_lw, dim=-1) - torch.logsumexp(log_w, dim=-1)) * valid_t.float()

            c_stacks = torch.stack(cand_stacks, dim=1).view(b, k3, s_cap)
            c_sps = torch.stack(cand_sps, dim=1).view(b, k3)
            c_bels = torch.stack(cand_bels, dim=1).view(b, k3, self.Q)
            c_tops = torch.stack(cand_tops, dim=1).view(b, k3)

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

            if t == eval_step_only:
                wn = F.softmax(log_w, dim=-1)
                p_s0_at_eval = (wn * (tops_n == 1).float()).sum(dim=-1)

        nll = -total_ll.sum() / mask.float().sum().clamp(min=1.0)
        return {"loss": nll, "delta_reg": delta_reg / max(t_len * self.NUM_ACTIONS, 1), "step_pred_lp": step_pred_lp, "p_s0": p_s0_at_eval}


def sample_prose_batch(batch_size: int, tok, device: torch.device):
    idxs = np.random.randint(0, len(TRAIN_REPLAY_PROSE), size=batch_size)
    seqs = [tok.encode(TRAIN_REPLAY_PROSE[i]) for i in idxs]
    max_len = max(len(s) - 1 for s in seqs)
    pad_id = tok.eos_token_id
    inp = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=device)
    tgt = torch.full((batch_size, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    for i, ids in enumerate(seqs):
        L = len(ids) - 1
        inp[i, :L] = torch.tensor(ids[:-1], dtype=torch.long, device=device)
        tgt[i, :L] = torch.tensor(ids[1:], dtype=torch.long, device=device)
        mask[i, :L] = True
    return inp, tgt, mask


def eval_w4_suite(model, mode: str, win: int, tok, device: torch.device, n_per_depth: int = 120) -> Dict:
    by_depth = {}
    ptr_s0_d4 = []
    for d in [0, 1, 2, 3, 4, 5]:
        rng_st = np.random.get_state()
        np.random.seed(6000 + d)
        ok = 0
        for _ in range(n_per_depth):
            pref, v_good, v_bad, _ = make_english_pair(d, split="test", adversarial_attractors=True)
            ids_pref = tok.encode(pref)
            id_good = tok.encode(v_good)[0]
            id_bad = tok.encode(v_bad)[0]
            seq_ids = ids_pref + [id_good]
            inp = torch.tensor([seq_ids[:-1]], dtype=torch.long, device=device)
            tgt = torch.tensor([seq_ids[1:]], dtype=torch.long, device=device)
            mask = torch.ones_like(inp, dtype=torch.bool)
            vp = len(ids_pref) - 1
            with torch.no_grad():
                if mode == "gpt2_swa":
                    wte = model.transformer.wte(inp)
                    pos = torch.arange(inp.shape[1], device=device).unsqueeze(0)
                    h = wte + model.transformer.wpe(pos)
                    am = make_sliding_window_mask(inp.shape[1], win, device, h.dtype)
                    for blk in model.transformer.h:
                        h = blk(h, attention_mask=am)[0]
                    lp = F.log_softmax(F.linear(model.transformer.ln_f(h), model.lm_head.weight)[0, vp], dim=-1)
                elif mode == "mlp_adapter":
                    lp = F.log_softmax(model(inp)[0, vp], dim=-1)
                else:
                    out = model.forward_adapter(inp, tgt, mask, num_particles=12, eval_step_only=vp)
                    lp = out["step_pred_lp"][0]
                    if d == 4 and out["p_s0"] is not None:
                        ptr_s0_d4.append(float(out["p_s0"][0].item()))
                if float(lp[id_good].item()) > float(lp[id_bad].item()):
                    ok += 1
        np.random.set_state(rng_st)
        by_depth[f"D{d}"] = round(ok / n_per_depth, 4)

    nlls = []
    for sent in REAL_ENGLISH_PROSE:
        ids = tok.encode(sent)
        inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        mask = torch.ones_like(inp, dtype=torch.bool)
        with torch.no_grad():
            if mode == "gpt2_swa":
                wte = model.transformer.wte(inp)
                pos = torch.arange(inp.shape[1], device=device).unsqueeze(0)
                h = wte + model.transformer.wpe(pos)
                am = make_sliding_window_mask(inp.shape[1], win, device, h.dtype)
                for blk in model.transformer.h:
                    h = blk(h, attention_mask=am)[0]
                logits = F.linear(model.transformer.ln_f(h), model.lm_head.weight)
                loss = F.cross_entropy(logits.view(-1, model.config.vocab_size), tgt.view(-1))
            elif mode == "mlp_adapter":
                loss = F.cross_entropy(model(inp).view(-1, model.gpt2.config.vocab_size), tgt.view(-1))
            else:
                loss = model.forward_adapter(inp, tgt, mask, num_particles=12)["loss"]
            nlls.append(float(loss.item()))

    res = {"sva_by_depth": by_depth, "prose_ppl": round(math.exp(min(float(np.mean(nlls)), 15.0)), 2)}
    if ptr_s0_d4:
        res["ood_d4_ptr_s0"] = round(float(np.mean(ptr_s0_d4)), 4)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/root/neural_ptm_exp/gpt2_local")
    parser.add_argument("--steps", type=int, default=700)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="/root/neural_ptm_exp/results_e4a_gpt2_w4.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_path)
    gpt2 = AutoModelForCausalLM.from_pretrained(args.model_path).to(device).eval()

    print("\n================ E4a-v2: Pretrained GPT-2 StreamingLLM-W4 + Legal Discrete RB-PTM + Prose Replay ================", flush=True)
    results = {"meta": vars(args), "models": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    r_swa = eval_w4_suite(gpt2, "gpt2_swa", 4, tok, device)
    print(f"  [E4a-W4] gpt2_swa_w4_zeroshot  | ProsePPL={r_swa['prose_ppl']:5.1f} | " + " ".join(f"{k}={v:.3f}" for k, v in r_swa["sva_by_depth"].items()), flush=True)
    results["models"]["gpt2_swa_w4_zeroshot"] = r_swa

    for m_name, kind in [("gpt2_swa_w4_mlp_adapter", "mlp_adapter"), ("gpt2_swa_w4_rb_ptm", "rb_ptm")]:
        runs = []
        for s in args.seeds:
            set_seed(s)
            if kind == "mlp_adapter":
                model = GPT2MLPAdapter(gpt2, window_size=4, d_bottleneck=256).to(device)
            else:
                model = LegalGPT2RBPTMAdapter(gpt2, window_size=4, num_states=6, d_role=16, d_bottleneck=128).to(device)
                # Slightly non-zero small init so uniform-prior warmup immediately differentiates S_0 vs distractor!
                nn.init.normal_(model.fuse_up[-1].weight, std=0.01)

            tr_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-4)

            t0 = time.time()
            model.train()
            for step in range(1, args.steps + 1):
                prog = step / args.steps
                unif = (prog <= 0.35)
                opt.zero_grad(set_to_none=True)
                # Every 4th step replay held-out general English prose (disjoint from eval prose!) to protect fluency!
                if step % 4 == 0:
                    inp, tgt, mask = sample_prose_batch(8, tok, device)
                else:
                    depths = [1] if unif else [0, 1, 2]
                    inp, tgt, mask = sample_english_train_batch(24, depths, tok, device)

                if kind == "mlp_adapter":
                    logits = model(inp)
                    loss = F.cross_entropy(logits[mask], tgt[mask])
                else:
                    k_cur = 20 if unif else 12
                    out_tr = model.forward_adapter(inp, tgt, mask, num_particles=k_cur, uniform_prior=unif)
                    loss = out_tr["loss"] + 0.05 * out_tr["delta_reg"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
            el = time.time() - t0

            model.eval()
            ev = eval_w4_suite(model, kind, 4, tok, device)
            ev["seed"] = s
            ev["trainable_params"] = tr_params
            ev["train_sec"] = round(el, 1)
            runs.append(ev)
            extra = f" | OOD_D4_PtrS0={ev['ood_d4_ptr_s0']:.2f}" if "ood_d4_ptr_s0" in ev else ""
            print(
                f"  [E4a-W4] {m_name:23s} seed={s} ({tr_params:6d}p) | ProsePPL={ev['prose_ppl']:5.1f} | "
                + " ".join(f"{k}={v:.3f}" for k, v in ev["sva_by_depth"].items())
                + f"{extra} | {el:.1f}s",
                flush=True,
            )

        summary = {
            "trainable_params": runs[0]["trainable_params"],
            "prose_ppl": summarize_seeds([r["prose_ppl"] for r in runs]),
            "sva_by_depth": {f"D{d}": summarize_seeds([r["sva_by_depth"][f"D{d}"] for r in runs]) for d in [0, 1, 2, 3, 4, 5]},
            "runs": runs,
        }
        if "ood_d4_ptr_s0" in runs[0]:
            summary["ood_d4_ptr_s0"] = summarize_seeds([r["ood_d4_ptr_s0"] for r in runs])
        results["models"][m_name] = summary
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved E4a-v2 StreamingLLM-W4 GPT-2 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
