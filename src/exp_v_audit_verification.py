"""
PRE-REGISTERED AUDIT VERIFICATION SUITE (Exp V1, V2, V3):
  Directly tests EVERY empirical & methodological critique from the 22-page independent audit:
    0. Mandatory Unit Tests (MUST PASS BEFORE ANY TRAINING):
         - Unit Test 1 (Exact Tape Equality): verifies senior's collision pair `3345` vs `4435` gives `eq == False`.
         - Unit Test 2 (Exact Fixed NDStackRNNLM): verifies BLAS log-semiring Lang-chart marginals match
           brute-force path enumeration at steps t=1..4 for BOTH all-zero params (step 2 == 10/18 = 0.555556!)
           AND random non-zero params (< 1e-5!).
         - Unit Test 3 (Vectorized ExactAppendTapeModel): verifies vectorized forward/backward matches
           step-by-step reference loop (< 1e-5!) for BOTH `merge=False` and `merge=True`.
    1. Exp V1 (Senior Priority #1 — Separate Multi-Path Beam vs Exact State Merging, 10 seeds 0..9):
         - Tasks: `unmarked_copy` (ww) and `ambig_mix` (ww U ww^R), L_train <= 24 -> L_ood = 50..76 (+ L=200..230 copy).
         - Configs (BOTH train & eval switches strictly matched — ZERO hardcoded merge=True!):
             * `single_K1`         : K_train=1,  K_eval=1,  merge=False (1,000 steps)
             * `no_merge_K8`       : K_train=8,  K_eval=16, merge=False (1,000 steps)
             * `exact_merge_K8`    : K_train=8,  K_eval=16, merge=True  (1,000 steps, EXACT element-wise equality!)
             * `no_merge_K16_wide` : K_train=16, K_eval=32, merge=False (1,000 steps, wider unmerged beam!)
             * `no_merge_K8_tmatch`: K_train=8,  K_eval=16, merge=False trained to EXACT per-process CPU time of `exact_merge_K8`!
         - Metrics: exact per-symbol KL (overall + separate copy/pal), teacher-forced 2nd-half EM & EOS acc,
           TRUE OPEN-LOOP FREE AUTOREGRESSIVE GENERATION EM (`free_gen_em_pct`) & EOS acc (`free_gen_eos_pct`),
           plus cross-eval (`exact_merge_K8` evaluated with `merge=False` and `K=1`) and length curve (`L=20..200`).
    2. Exp V2 (Senior Page 6 — 1-Factor-at-a-Time Decomposition of 4/10 -> 10/10 on `ambig_mix`, 10 seeds 0..9):
         - IDENTICAL frozen evaluator (exact old KL evaluator, seed=3003, 128 strings, L=50..76) and IDENTICAL 1,000 steps!
         - Entropy loss computed strictly on VALID non-padding tokens ONLY.
         - Variants: `base_K4_nomerge`, `base_K4_exactmerge`, `only_K8_nomerge`, `only_symbreak_K4`,
           `only_entropy_K4`, `full_recipe_nomerge`, `full_recipe_exactmerge`.
         - Reports BOTH `overall < 0.25` AND `BOTH copy < 0.25 & pal < 0.25`!
    3. Exp V3 (Senior Pages 5, 7, 9, 20 — Fixed Exact NDStackRNNLM + Hard Negatives + Unseen Alphabet/Distractor/Recomb):
         - 3A: Equal-sample-budget (`51,200` samples = 800 steps x 64) comparison on `unmarked_copy` & `ambig_mix`
               against mathematically exact `FixedExactNDStackRNNLM`, `RoPE-TF`, and `Gated-DeltaNet` (5 seeds)!
         - 3B: Positive vs 1-Bit-Corrupted Negative Recognition (L=60 & L=200), Length Extrapolation Curve (L=20..200),
               Zero-Shot Unseen Alphabet (`{3..6} -> {7..10}`, symbol-aware vs symbol-agnostic controller),
               Zero-Shot Distractor Insertion (`w + c + w`), and Zero-Shot Recombination (`ambig_mix -> www & w_wr_w`)!
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import GatedDeltaNetLM, RoPETransformerLM, count_params, set_seed
from rb_ptm_core import (
    ALPHA_START,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    StateMergedRBPTM,
    exact_analytical_next_dists,
    sample_deep_formal_batch,
)

# Per-worker exclusive device (assigned once per spawned process when using multi-GPU!)
_WORKER_DEVICE_STR: str = "cpu"


def _init_worker(gpu_queue):
    global _WORKER_DEVICE_STR
    if gpu_queue is not None:
        gid = gpu_queue.get()
        _WORKER_DEVICE_STR = f"cuda:{gid}"
        torch.cuda.set_device(gid)
    else:
        _WORKER_DEVICE_STR = "cpu"
        torch.set_num_threads(1)


def _get_worker_device() -> torch.device:
    return torch.device(_WORKER_DEVICE_STR)


def _sync_if_cuda(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


# ==================== 1. Exact-Equality Vectorized Append-Tape Model ====================
class ExactAppendTapeModel(StateMergedRBPTM):
    """
    Exact element-wise tape + pointer equality merging (0.000% hash collisions!),
    valid-token-only action entropy regularization, optional symbol-agnostic controller,
    and 5-action vectorized forward pass (verified < 1e-5 vs step-by-step reference!).
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, num_states: int = 8, symbol_agnostic: bool = False):
        super().__init__(vocab_size=vocab_size, num_states=num_states)
        self.symbol_agnostic = symbol_agnostic

    def forward_exact_reference(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        num_particles: int = 16,
        logit_cap: float = 3.5,
        merge_duplicates: bool = True,
    ) -> Dict:
        """Unoptimized step-by-step reference used strictly for Unit Test 3 equivalence checking."""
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
        pred_log_probs = torch.zeros(b, t_len, self.vocab_size, device=device)
        ar_bk = torch.arange(bk, device=device)
        b_ar = torch.arange(b, device=device).unsqueeze(1)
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
                (x_in == BOS_ID).float(), (wp == 0).float(), (rp == 0).float(),
                (rp == (wp - 1).clamp(min=0)).float(), (read_cur == x_in).float(),
            ], dim=-1)
            in_oh = torch.zeros((bk, self.vocab_size), device=device) if self.symbol_agnostic else F.one_hot(x_in.clamp(0, self.vocab_size - 1), self.vocab_size).float()
            raw_logits = self.act_net(torch.cat([belief, flags, in_oh], dim=-1))
            prior_logits = (logit_cap * torch.tanh(raw_logits / logit_cap)) if (self.training and logit_cap > 0) else raw_logits
            p_act = F.softmax(prior_logits, dim=-1)
            log_p_act = p_act.clamp(min=1e-12).log()
            norm_w_prev = F.softmax(log_w, dim=-1)
            mix_pred = torch.zeros(b, self.vocab_size, device=device)

            cand_tapes, cand_wps, cand_rps, cand_bels, cand_obs = [], [], [], [], []
            for a_idx in range(self.NUM_ACTIONS):
                t_c, wp_c, rp_c, b_prior_c, emit_qv = self._step_action_candidate(tape, wp, rp, belief, x_in, a_idx)
                marg_v = torch.bmm(b_prior_c.unsqueeze(1), emit_qv).squeeze(1)
                if not self.training:
                    w_ka = (norm_w_prev * p_act[:, a_idx].view(b, k)).unsqueeze(-1)
                    mix_pred = mix_pred + (w_ka * marg_v.view(b, k, self.vocab_size)).sum(dim=1)
                p_obs_a = marg_v[ar_bk, x_tg].clamp(min=1e-12)
                b_un = (b_prior_c * emit_qv[ar_bk, :, x_tg]).clamp(min=1e-12)
                cand_tapes.append(t_c); cand_wps.append(wp_c); cand_rps.append(rp_c)
                cand_bels.append(b_un / b_un.sum(dim=-1, keepdim=True)); cand_obs.append(p_obs_a)
            if not self.training:
                pred_log_probs[:, t] = mix_pred.clamp(min=1e-12).log()
            flat_lw = (log_w.unsqueeze(-1) + (log_p_act + torch.stack(cand_obs, dim=-1).log()).view(b, k, self.NUM_ACTIONS)).view(b, k5)
            total_ll = total_ll + (torch.logsumexp(flat_lw, dim=-1) - torch.logsumexp(log_w, dim=-1)) * valid_t.float()
            c_tapes = torch.stack(cand_tapes, dim=1).view(b, k5, tape_len)
            c_wps = torch.stack(cand_wps, dim=1).view(b, k5)
            c_rps = torch.stack(cand_rps, dim=1).view(b, k5)
            c_bels = torch.stack(cand_bels, dim=1).view(b, k5, self.Q)
            if merge_duplicates and k > 1:
                with torch.no_grad():
                    al = min(tape_len, t + 2)
                    ts = c_tapes[:, :, :al]
                    eq = (c_wps.unsqueeze(2) == c_wps.unsqueeze(1)) & (c_rps.unsqueeze(2) == c_rps.unsqueeze(1)) & (ts.unsqueeze(2) == ts.unsqueeze(1)).all(dim=-1) & (flat_lw.unsqueeze(1) > -1e5)
                    fi = torch.where(eq, idx_grid, torch.full_like(idx_grid, k5)).min(dim=-1).values
                    ic = (fi == ar_k5[None, :]) & (flat_lw > -1e5)
                cm = eq & ic.unsqueeze(2)
                lwm = torch.where(cm, flat_lw.unsqueeze(1).expand_as(cm), torch.full_like(cm, -1e9, dtype=torch.float32))
                flat_lw = torch.where(ic, torch.logsumexp(lwm, dim=-1), torch.full_like(flat_lw, -1e9))
                c_bels = torch.bmm(F.softmax(lwm, dim=-1) * cm.float(), c_bels)
            top_lw, top_idx = torch.topk(flat_lw, k=k, dim=-1)
            ns = top_lw.max(dim=-1, keepdim=True).values.detach()
            valid_bk = valid_t.unsqueeze(1).expand(b, k).reshape(bk)
            tape = torch.where(valid_bk[:, None], c_tapes[b_ar, top_idx].reshape(bk, tape_len), tape)
            wp = torch.where(valid_bk, c_wps[b_ar, top_idx].reshape(bk), wp)
            rp = torch.where(valid_bk, c_rps[b_ar, top_idx].reshape(bk), rp)
            belief = torch.where(valid_bk[:, None], c_bels[b_ar, top_idx].reshape(bk, self.Q), belief)
            log_w = torch.where(valid_t[:, None], torch.where(top_lw > -1e5, top_lw - ns, torch.full_like(top_lw, -1e9)), log_w)

        nll = -total_ll.sum() / mask.float().sum().clamp(min=1.0)
        return {"loss": nll, "pred_log_probs": pred_log_probs, "seq_ll": total_ll}

    def forward_exact(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        num_particles: int = 16,
        logit_cap: float = 3.5,
        merge_duplicates: bool = True,
        gumbel_noise: float = 0.0,
    ) -> Dict:
        b, t_len = inp.shape
        k = num_particles
        bk = b * k
        device = inp.device
        tape_len = t_len + 4
        n_act = self.NUM_ACTIONS
        k5 = k * n_act

        # Hoist parameter softmaxes ONCE per forward pass (identical math, ~3x faster on CPU!)
        T_all = F.softmax(self.trans_logits, dim=-1)                     # [5, 2, 2, Q, Q]
        mix_w_2 = F.softmax(self.emit_mix_logits, dim=-1).transpose(0, 1).contiguous()   # [2, Q, 3]
        base_v_2 = F.softmax(self.emit_vocab_logits, dim=-1).transpose(0, 1).contiguous() # [2, Q, V]

        tape = torch.zeros(bk, tape_len, dtype=torch.long, device=device)
        wp = torch.zeros(bk, dtype=torch.long, device=device)
        rp = torch.zeros(bk, dtype=torch.long, device=device)
        belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(bk, self.Q).clone()

        log_w = torch.full((b, k), -1e9, device=device)
        log_w[:, 0] = 0.0

        total_ll = torch.zeros(b, device=device)
        pred_log_probs = torch.zeros(b, t_len, self.vocab_size, device=device)
        ent_sum = torch.zeros((), device=device)
        ent_cnt = 0.0

        ar_bk = torch.arange(bk, device=device)
        ar_5bk = torch.arange(bk * n_act, device=device)
        b_ar = torch.arange(b, device=device).unsqueeze(1)
        a_grid = torch.arange(n_act, device=device).unsqueeze(0).expand(bk, n_act)  # [BK, 5]
        ar_k5 = torch.arange(k5, device=device)
        idx_grid = ar_k5[None, None, :].expand(b, k5, k5)
        zero_rp = torch.zeros(bk, dtype=torch.long, device=device)
        if self.symbol_agnostic:
            zero_in_oh = torch.zeros((bk, self.vocab_size), dtype=torch.float32, device=device)

        for t in range(t_len):
            valid_t = mask[:, t]
            if not valid_t.any():
                break

            x_in = inp[:, t].unsqueeze(1).expand(b, k).reshape(bk)
            x_tg = tgt[:, t].unsqueeze(1).expand(b, k).reshape(bk)

            read_cur = torch.where(rp < wp, tape[ar_bk, rp.clamp(0, tape_len - 1)], zero_rp)
            flags = torch.stack([
                (x_in == BOS_ID).float(),
                (wp == 0).float(),
                (rp == 0).float(),
                (rp == (wp - 1).clamp(min=0)).float(),
                (read_cur == x_in).float(),
            ], dim=-1)
            prev_oh_bk = F.one_hot(x_in.clamp(0, self.vocab_size - 1), self.vocab_size).float()
            in_oh = zero_in_oh if self.symbol_agnostic else prev_oh_bk

            raw_logits = self.act_net(torch.cat([belief, flags, in_oh], dim=-1))
            prior_logits = (logit_cap * torch.tanh(raw_logits / logit_cap)) if (self.training and logit_cap > 0) else raw_logits
            p_act = F.softmax(prior_logits, dim=-1)
            log_p_act = p_act.clamp(min=1e-12).log()

            # Strictly valid-token-only differentiable entropy (NO padding steps!)
            valid_bk = valid_t.unsqueeze(1).expand(b, k).reshape(bk)
            active_m = valid_bk & (log_w.reshape(bk) > -100.0)
            if active_m.any():
                ent_sum = ent_sum + (-(p_act[active_m] * log_p_act[active_m]).sum(dim=-1).mean())
                ent_cnt += 1.0

            # Vectorized 5-action transition & emission ([BK, 5, ...]):
            tape_0 = tape.clone()
            tape_0[ar_bk, wp.clamp(0, tape_len - 1)] = x_in
            wp_0 = (wp + 1).clamp(0, tape_len - 1)
            rp_1 = (rp + 1).clamp(0, tape_len - 1)
            rp_2 = (rp - 1).clamp(0, tape_len - 1)
            rp_3 = (wp - 1).clamp(0, tape_len - 1)

            wp_5 = torch.stack([wp_0, wp, wp, wp, wp], dim=1)                 # [BK, 5]
            rp_5 = torch.stack([rp, rp_1, rp_2, rp_3, zero_rp], dim=1)        # [BK, 5]

            r0 = torch.where(rp < wp_0, tape_0[ar_bk, rp.clamp(0, tape_len - 1)], zero_rp)
            r1 = torch.where(rp_1 < wp, tape[ar_bk, rp_1], zero_rp)
            r2 = torch.where(rp_2 < wp, tape[ar_bk, rp_2], zero_rp)
            r3 = torch.where(rp_3 < wp, tape[ar_bk, rp_3], zero_rp)
            r4 = torch.where(zero_rp < wp, tape[:, 0], zero_rp)
            read_5 = torch.stack([r0, r1, r2, r3, r4], dim=1)                 # [BK, 5]

            is_blank_5 = (read_5 == PAD_ID).long()
            at_bound_5 = ((rp_5 == 0) | (rp_5 >= (wp_5 - 1).clamp(min=0))).long()

            T_sel = T_all[a_grid, is_blank_5, at_bound_5].reshape(bk * n_act, self.Q, self.Q)
            bel_rep = belief.unsqueeze(1).expand(bk, n_act, self.Q).reshape(bk * n_act, 1, self.Q)
            b_prior_flat = torch.bmm(bel_rep, T_sel).squeeze(1)               # [BK*5, Q]

            ib_flat = is_blank_5.reshape(bk * n_act)
            mw = mix_w_2[ib_flat]                                             # [BK*5, Q, 3]
            x_tg_flat = x_tg.unsqueeze(1).expand(bk, n_act).reshape(bk * n_act)
            read_flat = read_5.reshape(bk * n_act)

            if self.training:
                # Exact training-time target-only emission: convex combination of 3 distributions already sums to 1!
                # Avoids materializing [BK*5, Q, V] autograd intermediates (~2.5x faster on CPU, <1e-5 vs full-vocab!).
                x_in_flat = x_in.unsqueeze(1).expand(bk, n_act).reshape(bk * n_act)
                is_r = (read_flat == x_tg_flat).float().unsqueeze(-1)         # [BK*5, 1]
                is_p = (x_in_flat == x_tg_flat).float().unsqueeze(-1)         # [BK*5, 1]
                bv_tg = base_v_2[ib_flat, :, x_tg_flat]                       # [BK*5, Q]
                emit_xt = (mw[:, :, 0] * is_r + mw[:, :, 1] * is_p + mw[:, :, 2] * bv_tg).clamp(min=1e-6)
                b_un = (b_prior_flat * emit_xt).clamp(min=1e-12)
                p_obs_flat = (b_prior_flat * emit_xt).sum(dim=-1).clamp(min=1e-12)
                c_bels = (b_un / b_un.sum(dim=-1, keepdim=True)).view(b, k5, self.Q)
            else:
                bv = base_v_2[ib_flat]                                        # [BK*5, Q, V]
                read_oh = F.one_hot(read_flat.clamp(0, self.vocab_size - 1), self.vocab_size).float().unsqueeze(1)
                prev_oh = prev_oh_bk.unsqueeze(1).expand(bk, n_act, self.vocab_size).reshape(bk * n_act, 1, self.vocab_size)
                emit_qv = (mw[:, :, 0:1] * read_oh + mw[:, :, 1:2] * prev_oh + mw[:, :, 2:3] * bv).clamp(min=1e-6)
                emit_qv = emit_qv / emit_qv.sum(dim=-1, keepdim=True)
                marg_v = torch.bmm(b_prior_flat.unsqueeze(1), emit_qv).squeeze(1)
                norm_w_prev = F.softmax(log_w, dim=-1)
                w_ka = (norm_w_prev.unsqueeze(-1) * p_act.view(b, k, n_act)).unsqueeze(-1)
                mix_pred = (w_ka * marg_v.view(b, k, n_act, self.vocab_size)).sum(dim=(1, 2))
                pred_log_probs[:, t] = mix_pred.clamp(min=1e-12).log()
                p_obs_flat = marg_v[ar_5bk, x_tg_flat].clamp(min=1e-12)
                emit_xt = emit_qv[ar_5bk, :, x_tg_flat]
                b_un = (b_prior_flat * emit_xt).clamp(min=1e-12)
                c_bels = (b_un / b_un.sum(dim=-1, keepdim=True)).view(b, k5, self.Q)

            obs_mat = p_obs_flat.view(bk, n_act)
            log_joint = log_p_act + obs_mat.log()
            flat_lw = (log_w.unsqueeze(-1) + log_joint.view(b, k, n_act)).view(b, k5)

            lse_prev = torch.logsumexp(log_w, dim=-1)
            lse_children = torch.logsumexp(flat_lw, dim=-1)
            total_ll = total_ll + (lse_children - lse_prev) * valid_t.float()

            c_wps = wp_5.view(b, k5)
            c_rps = rp_5.view(b, k5)

            if merge_duplicates and k > 1:
                # Only materialize c_tapes when merging! Cast active prefix to uint8 (exact for V<=255, 8x smaller in cache!)
                c_tapes = torch.stack([tape_0, tape, tape, tape, tape], dim=1).view(b, k5, tape_len)
                with torch.no_grad():
                    active_len = min(tape_len, t + 2)
                    t_slice_u8 = c_tapes[:, :, :active_len].to(torch.uint8)
                    ptr_eq = (c_wps.unsqueeze(2) == c_wps.unsqueeze(1)) & (c_rps.unsqueeze(2) == c_rps.unsqueeze(1))
                    tape_eq = (t_slice_u8.unsqueeze(2) == t_slice_u8.unsqueeze(1)).all(dim=-1)
                    eq = ptr_eq & tape_eq & (flat_lw.unsqueeze(1) > -1e5)
                    first_idx = torch.where(eq, idx_grid, torch.full_like(idx_grid, k5)).min(dim=-1).values
                    is_canon = (first_idx == ar_k5[None, :]) & (flat_lw > -1e5)

                class_mask = eq & is_canon.unsqueeze(2)
                lw_masked = torch.where(class_mask, flat_lw.unsqueeze(1).expand_as(class_mask), torch.full_like(class_mask, -1e9, dtype=torch.float32))
                merged_lw = torch.logsumexp(lw_masked, dim=-1)
                flat_lw_sel = torch.where(is_canon, merged_lw, torch.full_like(merged_lw, -1e9))
                merge_w = F.softmax(lw_masked, dim=-1) * class_mask.float()
                c_bels = torch.bmm(merge_w, c_bels)
            else:
                flat_lw_sel = flat_lw

            if self.training and gumbel_noise > 0.0:
                u = torch.rand_like(flat_lw_sel).clamp(1e-6, 1.0 - 1e-6)
                g = -torch.log(-torch.log(u))
                _, top_idx = torch.topk(flat_lw_sel + gumbel_noise * g, k=k, dim=-1)
                top_lw = flat_lw_sel.gather(1, top_idx)
            else:
                top_lw, top_idx = torch.topk(flat_lw_sel, k=k, dim=-1)

            norm_shift = top_lw.max(dim=-1, keepdim=True).values.detach()
            log_w_next = torch.where(top_lw > -1e5, top_lw - norm_shift, torch.full_like(top_lw, -1e9))

            if merge_duplicates and k > 1:
                tape_next = c_tapes[b_ar, top_idx].reshape(bk, tape_len)
            else:
                parent_k = top_idx // n_act                                   # [B, K]
                is_a0 = (top_idx % n_act == 0).unsqueeze(-1)                  # [B, K, 1]
                t0_b = tape_0.view(b, k, tape_len)[b_ar, parent_k]
                t1_b = tape.view(b, k, tape_len)[b_ar, parent_k]
                tape_next = torch.where(is_a0, t0_b, t1_b).reshape(bk, tape_len)

            wp_next = c_wps[b_ar, top_idx].reshape(bk)
            rp_next = c_rps[b_ar, top_idx].reshape(bk)
            bel_next = c_bels[b_ar, top_idx].reshape(bk, self.Q)

            tape = torch.where(valid_bk[:, None], tape_next, tape)
            wp = torch.where(valid_bk, wp_next, wp)
            rp = torch.where(valid_bk, rp_next, rp)
            belief = torch.where(valid_bk[:, None], bel_next, belief)
            log_w = torch.where(valid_t[:, None], log_w_next, log_w)

        n_tok = mask.float().sum().clamp(min=1.0)
        nll = -total_ll.sum() / n_tok
        mean_ent_t = ent_sum / max(ent_cnt, 1.0)
        return {
            "loss": nll,
            "nll": float(nll.item()),
            "pred_log_probs": pred_log_probs,
            "mean_act_ent_tensor": mean_ent_t,
            "mean_act_ent": float(mean_ent_t.item()),
            "seq_ll": total_ll,
        }

    @torch.no_grad()
    def free_generate_second_half(
        self,
        prefix_tokens: List[List[int]],
        max_gen: int,
        num_particles: int = 16,
        merge_duplicates: bool = True,
        device: torch.device = torch.device("cpu"),
    ) -> List[List[int]]:
        """
        TRUE OPEN-LOOP FREE AUTOREGRESSIVE GENERATION (ZERO teacher forcing on generated suffix!):
        Feeds prefix_tokens into the beam, then greedily emits the next token at every step until EOS_ID
        or max_gen, updating the beam exclusively on the model's OWN predicted tokens!
        """
        self.eval()
        T_all = F.softmax(self.trans_logits, dim=-1)
        mix_w_2 = F.softmax(self.emit_mix_logits, dim=-1).transpose(0, 1).contiguous()
        base_v_2 = F.softmax(self.emit_vocab_logits, dim=-1).transpose(0, 1).contiguous()
        n_act = self.NUM_ACTIONS
        results = []

        for pref in prefix_tokens:
            k = num_particles
            k5 = k * n_act
            total_cap = len(pref) + max_gen + 4
            tape = torch.zeros(k, total_cap, dtype=torch.long, device=device)
            wp = torch.zeros(k, dtype=torch.long, device=device)
            rp = torch.zeros(k, dtype=torch.long, device=device)
            belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(k, self.Q).clone()
            log_w = torch.full((k,), -1e9, device=device)
            log_w[0] = 0.0
            ar_k = torch.arange(k, device=device)
            ar_5k = torch.arange(k5, device=device)
            a_grid = torch.arange(n_act, device=device).unsqueeze(0).expand(k, n_act)
            idx_grid = ar_5k[None, :].expand(k5, k5)
            zero_rp = torch.zeros(k, dtype=torch.long, device=device)

            def _step_one(x_in_id: int, obs_id: int, t_step: int) -> int:
                nonlocal tape, wp, rp, belief, log_w
                x_in = torch.full((k,), x_in_id, dtype=torch.long, device=device)
                read_cur = torch.where(rp < wp, tape[ar_k, rp.clamp(0, total_cap - 1)], zero_rp)
                flags = torch.stack([
                    (x_in == BOS_ID).float(), (wp == 0).float(), (rp == 0).float(),
                    (rp == (wp - 1).clamp(min=0)).float(), (read_cur == x_in).float(),
                ], dim=-1)
                prev_oh_k = F.one_hot(x_in.clamp(0, self.vocab_size - 1), self.vocab_size).float()
                in_oh = torch.zeros((k, self.vocab_size), device=device) if self.symbol_agnostic else prev_oh_k
                p_act = F.softmax(self.act_net(torch.cat([belief, flags, in_oh], dim=-1)), dim=-1)
                log_p_act = p_act.clamp(min=1e-12).log()
                norm_w = F.softmax(log_w, dim=-1)

                tape_0 = tape.clone()
                tape_0[ar_k, wp.clamp(0, total_cap - 1)] = x_in
                wp_0 = (wp + 1).clamp(0, total_cap - 1)
                rp_1 = (rp + 1).clamp(0, total_cap - 1)
                rp_2 = (rp - 1).clamp(0, total_cap - 1)
                rp_3 = (wp - 1).clamp(0, total_cap - 1)
                wp_5 = torch.stack([wp_0, wp, wp, wp, wp], dim=1)
                rp_5 = torch.stack([rp, rp_1, rp_2, rp_3, zero_rp], dim=1)
                r0 = torch.where(rp < wp_0, tape_0[ar_k, rp.clamp(0, total_cap - 1)], zero_rp)
                r1 = torch.where(rp_1 < wp, tape[ar_k, rp_1], zero_rp)
                r2 = torch.where(rp_2 < wp, tape[ar_k, rp_2], zero_rp)
                r3 = torch.where(rp_3 < wp, tape[ar_k, rp_3], zero_rp)
                r4 = torch.where(zero_rp < wp, tape[:, 0], zero_rp)
                read_5 = torch.stack([r0, r1, r2, r3, r4], dim=1)
                ib_5 = (read_5 == PAD_ID).long()
                ab_5 = ((rp_5 == 0) | (rp_5 >= (wp_5 - 1).clamp(min=0))).long()

                T_sel = T_all[a_grid, ib_5, ab_5].reshape(k5, self.Q, self.Q)
                b_prior = torch.bmm(belief.unsqueeze(1).expand(k, n_act, self.Q).reshape(k5, 1, self.Q), T_sel).squeeze(1)
                ib_flat = ib_5.reshape(k5)
                mw, bv = mix_w_2[ib_flat], base_v_2[ib_flat]
                r_oh = F.one_hot(read_5.reshape(k5).clamp(0, self.vocab_size - 1), self.vocab_size).float().unsqueeze(1)
                p_oh = prev_oh_k.unsqueeze(1).expand(k, n_act, self.vocab_size).reshape(k5, 1, self.vocab_size)
                emit_qv = (mw[:, :, 0:1] * r_oh + mw[:, :, 1:2] * p_oh + mw[:, :, 2:3] * bv).clamp(min=1e-6)
                emit_qv = emit_qv / emit_qv.sum(dim=-1, keepdim=True)
                marg_v = torch.bmm(b_prior.unsqueeze(1), emit_qv).squeeze(1)
                mix_pred = ((norm_w.unsqueeze(-1) * p_act).unsqueeze(-1) * marg_v.view(k, n_act, self.vocab_size)).sum(dim=(0, 1))

                nxt_id = int(mix_pred.argmax().item()) if obs_id < 0 else obs_id
                p_obs = marg_v[:, nxt_id].clamp(min=1e-12)
                b_un = (b_prior * emit_qv[:, :, nxt_id]).clamp(min=1e-12)
                cb = b_un / b_un.sum(dim=-1, keepdim=True)
                flat_lw = (log_w.unsqueeze(-1) + log_p_act + p_obs.view(k, n_act).log()).view(k5)
                cw, cr = wp_5.view(k5), rp_5.view(k5)

                if merge_duplicates and k > 1:
                    ct = torch.stack([tape_0, tape, tape, tape, tape], dim=1).view(k5, total_cap)
                    al = min(total_cap, t_step + 2)
                    ts = ct[:, :al].to(torch.uint8)
                    eq = (cw.unsqueeze(1) == cw.unsqueeze(0)) & (cr.unsqueeze(1) == cr.unsqueeze(0)) & (ts.unsqueeze(1) == ts.unsqueeze(0)).all(dim=-1) & (flat_lw.unsqueeze(0) > -1e5)
                    fi = torch.where(eq, idx_grid, torch.full_like(idx_grid, k5)).min(dim=-1).values
                    ic = (fi == ar_5k) & (flat_lw > -1e5)
                    cm = eq & ic.unsqueeze(1)
                    lwm = torch.where(cm, flat_lw.unsqueeze(0).expand_as(cm), torch.full_like(cm, -1e9, dtype=torch.float32))
                    flat_lw = torch.where(ic, torch.logsumexp(lwm, dim=-1), torch.full_like(flat_lw, -1e9))
                    cb = torch.matmul(F.softmax(lwm, dim=-1) * cm.float(), cb)
                top_lw, top_i = torch.topk(flat_lw, k=k)
                ns = top_lw.max()
                log_w = torch.where(top_lw > -1e5, top_lw - ns, torch.full_like(top_lw, -1e9))
                if merge_duplicates and k > 1:
                    tape = ct[top_i]
                else:
                    pk = top_i // n_act
                    tape = torch.where((top_i % n_act == 0).unsqueeze(-1), tape_0[pk], tape[pk])
                wp, rp, belief = cw[top_i], cr[top_i], cb[top_i]
                return nxt_id

            for ti in range(len(pref) - 1):
                _step_one(pref[ti], pref[ti + 1], ti)
            cur_in = pref[-1]
            gen = []
            for gi in range(max_gen):
                nxt = _step_one(cur_in, -1, len(pref) - 1 + gi)
                gen.append(nxt)
                if nxt == EOS_ID:
                    break
                cur_in = nxt
            results.append(gen)
        return results


# ==================== 2. Exact BLAS Log-Semiring Fixed NDStackRNNLM ====================
def _log_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact numerically stable log-semiring matmul via shifted BLAS torch.matmul (10-20x faster on CPU!)."""
    ma = a.max(dim=-1, keepdim=True).values.detach().clamp(min=-1e8)
    mb = b.max(dim=-2, keepdim=True).values.detach().clamp(min=-1e8)
    prod = torch.matmul(torch.exp((a - ma).clamp(max=0.0)), torch.exp((b - mb).clamp(max=0.0)))
    out = prod.clamp(min=1e-38).log() + ma + mb
    return torch.where(prod > 1e-38, out, torch.full_like(out, -1e9))


class FixedExactNDStackRNNLM(nn.Module):
    """
    Mathematically exact Lang (1974) / DuSell & Chiang (2020) O(T^3) Nondeterministic Stack RNN:
    - Fixes the alpha-shift scale bug caught on Page 9 of the audit by restoring exact `(C_k - C_t)` on pops!
    - Uses BLAS log-semiring matmul for 10-20x faster CPU execution with < 1e-5 error vs brute force!
    """

    def __init__(self, vocab_size: int, d_emb: int = 32, d_hid: int = 96, num_states: int = 4, stack_sym: int = 5):
        super().__init__()
        self.vocab_size = vocab_size
        self.Q = num_states
        self.G = stack_sym
        self.QG = num_states * stack_sym
        self.emb = nn.Embedding(vocab_size, d_emb)
        self.ctrl = nn.GRUCell(d_emb + self.QG, d_hid)
        self.push_head = nn.Linear(d_hid, self.QG * self.QG)
        self.repl_head = nn.Linear(d_hid, self.QG * self.QG)
        self.pop_head = nn.Linear(d_hid, self.QG * self.Q)
        self.out_head = nn.Linear(d_hid + self.QG, vocab_size)

    def forward_with_marginals(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t_len = x.shape
        device = x.device
        q, g, qg = self.Q, self.G, self.QG

        h = torch.zeros(b, self.ctrl.hidden_size, device=device)
        alpha_init = torch.full((b, qg), -1e9, device=device)
        alpha_init[:, 0] = 0.0
        alpha_list = [alpha_init]
        cum_shifts = [torch.zeros((b, 1), device=device)]
        gamma_table: Dict[int, torch.Tensor] = {}

        logits_list = []
        reads_list = []

        for t in range(t_len):
            stack_read = F.softmax(alpha_list[t], dim=-1)
            e_t = self.emb(x[:, t])
            h = self.ctrl(torch.cat([e_t, stack_read], dim=-1), h)

            raw_push = self.push_head(h).view(b, qg, qg)
            raw_repl = self.repl_head(h).view(b, qg, qg)
            raw_pop = self.pop_head(h).view(b, qg, q)
            all_act = F.log_softmax(torch.cat([raw_push, raw_repl, raw_pop], dim=-1), dim=-1)
            lp_push = all_act[:, :, :qg]
            lp_repl = all_act[:, :, qg : 2 * qg]
            lp_pop = all_act[:, :, 2 * qg :]

            if t > 0:
                g_prev = gamma_table[t]  # [B, t, QG, QG]
                # BLAS log-semiring matmul: [B, t*QG, QG] @ [B, QG, QG/Q]
                g_flat = g_prev.reshape(b, t * qg, qg)
                repl_contrib = _log_matmul(g_flat, lp_repl).view(b, t, qg, qg)
                close_k = _log_matmul(g_flat, lp_pop).view(b, t, qg, q)
                col_prev = repl_contrib
                if t > 1:
                    for k_mid in range(1, t):
                        # g_ik: [B, k_mid, QG, Q, G] -> [B, G, k_mid*QG, Q]
                        g_ik = gamma_table[k_mid].view(b, k_mid, qg, q, g).permute(0, 4, 1, 2, 3).reshape(b, g, k_mid * qg, q)
                        # ck: [B, Q, G, Q] -> [B, G, Q, Q]
                        ck = close_k[:, k_mid].view(b, q, g, q).permute(0, 2, 1, 3)
                        # comp: [B, G, k_mid*QG, Q] -> [B, k_mid, QG, Q, G] -> [B, k_mid, QG, QG]
                        comp = _log_matmul(g_ik, ck).view(b, g, k_mid, qg, q).permute(0, 2, 3, 4, 1).reshape(b, k_mid, qg, qg)
                        col_prev = torch.cat([torch.logaddexp(col_prev[:, :k_mid], comp), col_prev[:, k_mid:]], dim=1)
                g_next = torch.cat([col_prev, lp_push.unsqueeze(1)], dim=1)
            else:
                g_next = lp_push.unsqueeze(1)
            gamma_table[t + 1] = g_next

            pr_mat = torch.logaddexp(lp_push, lp_repl)
            alpha_next = _log_matmul(alpha_list[t].unsqueeze(1), pr_mat).squeeze(1)
            if t > 0:
                c_t = cum_shifts[t]                                              # [B, 1]
                c_ks = torch.stack(cum_shifts[:t], dim=1).squeeze(-1)            # [B, t]
                scale_diff = (c_ks - c_t).unsqueeze(-1).unsqueeze(-1)            # [B, t, 1, 1]
                a_stack = torch.stack(alpha_list[:t], dim=1).view(b, t, q, g) + scale_diff
                # [B, G, 1, t*Q] @ [B, G, t*Q, Q] -> [B, G, 1, Q]
                a_perm = a_stack.permute(0, 3, 1, 2).reshape(b, g, 1, t * q)
                ck_perm = close_k.view(b, t, q, g, q).permute(0, 3, 1, 2, 4).reshape(b, g, t * q, q)
                alpha_pop = _log_matmul(a_perm, ck_perm).squeeze(2).transpose(1, 2).reshape(b, qg)
                alpha_next = torch.logaddexp(alpha_next, alpha_pop)

            m_next = alpha_next.max(dim=-1, keepdim=True).values.detach()
            alpha_next_stab = alpha_next - m_next
            alpha_list.append(alpha_next_stab)
            cum_shifts.append(cum_shifts[t] + m_next)

            new_read = F.softmax(alpha_next_stab, dim=-1)
            reads_list.append(new_read)
            logits_list.append(self.out_head(torch.cat([h, new_read], dim=-1)))

        return torch.stack(logits_list, dim=1), torch.stack(reads_list, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_marginals(x)[0]


# ==================== 3. Mandatory Pre-Flight Unit Tests ====================
def run_mandatory_unit_tests(device: torch.device):
    print("\n================ MANDATORY PRE-FLIGHT UNIT TESTS ================", flush=True)
    # Test 1: Senior's Page 10 Hash Collision Pair (`3345` vs `4435`) MUST NOT collide under exact equality!
    t1 = torch.tensor([[[3, 3, 4, 5, 0], [4, 4, 3, 5, 0]]], dtype=torch.uint8, device=device)
    eq_exact = (t1.unsqueeze(2) == t1.unsqueeze(1)).all(dim=-1)
    assert not bool(eq_exact[0, 0, 1].item()), "FAILED: 3345 and 4435 falsely merged!"
    print("  [PASS] Unit Test 1: Exact tape element-wise equality distinguishes 3345 vs 4435 (0% collisions).", flush=True)

    # Test 2: Senior's Page 9 NDStackRNNLM Brute-Force Path Enumeration Test (All-Zero AND Random, t=1..4!)
    for mode_name, zero_init in [("All-Zero Params (Senior Page 9: 2/4 & 10/18)", True), ("Random Non-Zero Params (Q=2, G=2, t=1..4)", False)]:
        q = 1 if zero_init else 2
        g = 2
        set_seed(123)
        m = FixedExactNDStackRNNLM(VOCAB_SIZE, d_hid=8, num_states=q, stack_sym=g).to(device).eval()
        if zero_init:
            with torch.no_grad():
                for p in m.parameters():
                    p.zero_()

        x = torch.tensor([[BOS_ID, 3, 4, 5]], dtype=torch.long, device=device)
        with torch.no_grad():
            _, reads = m.forward_with_marginals(x)
            h = torch.zeros(1, m.ctrl.hidden_size, device=device)
            dist = {(0, (0,)): 1.0}
            max_err = 0.0
            for t in range(4):
                bf_read = np.zeros(q * g, dtype=np.float64)
                tot_d = sum(dist.values())
                for (qs, st), pr in dist.items():
                    bf_read[qs * g + st[-1]] += pr / tot_d
                sr_t = torch.from_numpy(bf_read[None, :]).to(dtype=torch.float32, device=device)
                h = m.ctrl(torch.cat([m.emb(x[:, t]), sr_t], dim=-1), h)
                qg = q * g
                all_p = F.softmax(torch.cat([m.push_head(h).view(qg, qg), m.repl_head(h).view(qg, qg), m.pop_head(h).view(qg, q)], dim=-1), dim=-1).cpu().numpy()
                nxt_dist = {}
                for (qs, st), pr in dist.items():
                    src = qs * g + st[-1]
                    for dst in range(qg):
                        qd, gd = dst // g, dst % g
                        nxt_dist[(qd, st + (gd,))] = nxt_dist.get((qd, st + (gd,)), 0.0) + pr * float(all_p[src, dst])
                        nxt_dist[(qd, st[:-1] + (gd,))] = nxt_dist.get((qd, st[:-1] + (gd,)), 0.0) + pr * float(all_p[src, qg + dst])
                    if len(st) > 1:
                        for qd in range(q):
                            nxt_dist[(qd, st[:-1])] = nxt_dist.get((qd, st[:-1]), 0.0) + pr * float(all_p[src, 2 * qg + qd])
                dist = nxt_dist
                bf_next = np.zeros(qg, dtype=np.float64)
                tot_n = sum(dist.values())
                for (qs, st), pr in dist.items():
                    bf_next[qs * g + st[-1]] += pr / tot_n
                chart_next = reads[0, t].cpu().numpy()
                max_err = max(max_err, float(np.max(np.abs(bf_next - chart_next))))
                if zero_init and t == 1:
                    assert abs(float(chart_next[0]) - 10.0 / 18.0) < 1e-5, f"Expected 10/18, got {chart_next[0]}"
            assert max_err < 1e-5, f"FAILED brute-force check: max_err={max_err}"
            print(f"  [PASS] Unit Test 2 ({mode_name}): max |chart - brute_force| = {max_err:.2e} (< 1e-5).", flush=True)

    # Test 3: Vectorized ExactAppendTapeModel matches Reference Step-by-Step Loop (Forward + Backward, Merge=False & True!)
    set_seed(77)
    inp, tgt, mask = sample_deep_formal_batch(8, "ambig_mix", 2, 6, device=device)
    for mf in [False, True]:
        set_seed(42)
        m_ref = ExactAppendTapeModel(VOCAB_SIZE, num_states=8).to(device)
        set_seed(42)
        m_vec = ExactAppendTapeModel(VOCAB_SIZE, num_states=8).to(device)
        # Eval pred_log_probs check
        m_ref.eval(); m_vec.eval()
        with torch.no_grad():
            o_ref = m_ref.forward_exact_reference(inp, tgt, mask, num_particles=8, merge_duplicates=mf)
            o_vec = m_vec.forward_exact(inp, tgt, mask, num_particles=8, merge_duplicates=mf)
            lp_err = float((o_ref["pred_log_probs"] - o_vec["pred_log_probs"]).abs().max().item())
            ll_err = float((o_ref["seq_ll"] - o_vec["seq_ll"]).abs().max().item())
        # Train loss + gradient check
        m_ref.train(); m_vec.train()
        m_ref.zero_grad(); m_vec.zero_grad()
        l_ref = m_ref.forward_exact_reference(inp, tgt, mask, num_particles=8, merge_duplicates=mf)["loss"]
        l_vec = m_vec.forward_exact(inp, tgt, mask, num_particles=8, merge_duplicates=mf)["loss"]
        l_ref.backward(); l_vec.backward()
        g_err = max(float((p1.grad - p2.grad).abs().max().item()) for p1, p2 in zip(m_ref.parameters(), m_vec.parameters()))
        assert lp_err < 1e-5 and ll_err < 1e-4 and g_err < 1e-4, f"Vec mismatch (merge={mf}): lp={lp_err}, ll={ll_err}, grad={g_err}"
        print(f"  [PASS] Unit Test 3 (Vectorized vs Ref, merge={str(mf):5s}): lp_err={lp_err:.2e}, ll_err={ll_err:.2e}, grad_err={g_err:.2e}.", flush=True)


# ==================== 4. Helpers: Init, Strict Eval & Training ====================
def apply_symbreak_init(model: ExactAppendTapeModel):
    """Exact match to SymmetryBrokenRBPTM from exp_a100_3a_ambig_stability.py."""
    with torch.no_grad():
        model.init_belief_logits.zero_()
        nn.init.orthogonal_(model.act_net[0].weight, gain=1.2)
        nn.init.zeros_(model.act_net[0].bias)
        nn.init.orthogonal_(model.act_net[2].weight, gain=0.8)
        nn.init.zeros_(model.act_net[2].bias)
        model.trans_logits.copy_(torch.randn_like(model.trans_logits) * 0.25)
        eye = torch.eye(model.Q, device=model.trans_logits.device) * 0.8
        model.trans_logits.add_(eye[None, None, None, :, :])


def eval_exact_strict(
    model: ExactAppendTapeModel,
    task: str,
    min_half: int,
    max_half: int,
    n_samples: int,
    k_eval: int,
    merge_eval: bool,
    seed: int,
    device: torch.device,
    do_free_gen: bool = True,
) -> Dict:
    rng_st = np.random.get_state()
    np.random.seed(seed)
    inp, tgt, mask = sample_deep_formal_batch(n_samples, task, min_half, max_half, device=device)
    np.random.set_state(rng_st)

    model.eval()
    all_lp = []
    bs = 32 if max_half >= 80 else 64
    with torch.no_grad():
        for i in range(0, n_samples, bs):
            out = model.forward_exact(inp[i:i+bs], tgt[i:i+bs], mask[i:i+bs], num_particles=k_eval, merge_duplicates=merge_eval)
            all_lp.append(out["pred_log_probs"].cpu().numpy())
    lp = np.concatenate(all_lp, axis=0)
    tgt_np, mask_np = tgt.cpu().numpy(), mask.cpu().numpy()

    kls, kls_copy, kls_pal = [], [], []
    tf_2nd_em, tf_eos_acc = [], []
    free_prefixes, free_targets = [], []

    for i in range(n_samples):
        L = int(mask_np[i].sum())
        seq = tgt_np[i, :L - 1].tolist()
        half = len(seq) // 2
        _, true_dists = exact_analytical_next_dists(seq, task, min_half, max_half)
        skl = 0.0
        for t in range(L):
            pt = true_dists[t]
            nz = pt > 1e-15
            skl += max(float(np.sum(pt[nz] * (np.log(pt[nz]) - lp[i, t, nz]))), 0.0)
        kl_i = skl / L
        kls.append(kl_i)
        if task == "ambig_mix":
            (kls_copy if (seq[:half] == seq[half:]) else kls_pal).append(kl_i)

        preds = lp[i, :L].argmax(axis=-1)
        tf_2nd_em.append(1.0 if np.array_equal(preds[half:2 * half], tgt_np[i, half:2 * half]) else 0.0)
        tf_eos_acc.append(1.0 if int(preds[2 * half]) == EOS_ID else 0.0)

        # Open-loop free generation: condition on [BOS] + w + [seq[half]] (1st token of 2nd half disambiguates split/mode),
        # then generate remaining (half - 1) tokens + EOS with ZERO teacher forcing!
        if do_free_gen and len(free_prefixes) < 32:
            free_prefixes.append([BOS_ID] + seq[:half + 1])
            free_targets.append(seq[half + 1:] + [EOS_ID])

    res = {
        "kl": round(float(np.mean(kls)), 5),
        "tf_2nd_em_pct": round(float(np.mean(tf_2nd_em)) * 100.0, 2),
        "tf_eos_acc_pct": round(float(np.mean(tf_eos_acc)) * 100.0, 2),
    }
    if task == "ambig_mix":
        res["copy_kl"] = round(float(np.mean(kls_copy)), 5) if kls_copy else None
        res["pal_kl"] = round(float(np.mean(kls_pal)), 5) if kls_pal else None

    if do_free_gen and free_prefixes:
        max_g = max(len(t) for t in free_targets) + 4
        gens = model.free_generate_second_half(free_prefixes, max_gen=max_g, num_particles=k_eval, merge_duplicates=merge_eval, device=device)
        fg_em, fg_eos = [], []
        for g_seq, gt_seq in zip(gens, free_targets):
            fg_em.append(1.0 if g_seq == gt_seq else 0.0)
            fg_eos.append(1.0 if (len(g_seq) == len(gt_seq) and g_seq[-1] == EOS_ID) else 0.0)
        res["free_gen_em_pct"] = round(float(np.mean(fg_em)) * 100.0, 2)
        res["free_gen_eos_pct"] = round(float(np.mean(fg_eos)) * 100.0, 2)
    return res


def train_append_tape(
    task: str,
    seed: int,
    k_train: int,
    merge_train: bool,
    steps: int,
    use_symbreak: bool,
    ent_coef: float,
    gumbel_noise: float,
    device: torch.device,
    max_cpu_s: float = 0.0,
    symbol_agnostic: bool = False,
) -> Tuple[ExactAppendTapeModel, float, int]:
    set_seed(seed)
    model = ExactAppendTapeModel(VOCAB_SIZE, num_states=8, symbol_agnostic=symbol_agnostic).to(device)
    if use_symbreak:
        apply_symbreak_init(model)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 100), eta_min=4e-4)
    model.train()
    _sync_if_cuda(device)
    t0 = time.process_time() if device.type == "cpu" else time.perf_counter()
    step = 0
    while True:
        step += 1
        cur_t = (time.process_time() if device.type == "cpu" else time.perf_counter()) - t0
        if max_cpu_s > 0.0:
            if cur_t >= max_cpu_s:
                step -= 1
                break
        elif step > steps:
            step -= 1
            break
        prog = min(1.0, step / max(steps, 1))
        max_h = 6 if prog <= 0.25 else 12
        inp, tgt, mask = sample_deep_formal_batch(64, task, 2, max_h, device=device)
        opt.zero_grad(set_to_none=True)
        g_cur = gumbel_noise * max(0.0, 1.0 - prog / 0.6)
        out = model.forward_exact(inp, tgt, mask, num_particles=k_train, logit_cap=3.5, merge_duplicates=merge_train, gumbel_noise=g_cur)
        loss = out["loss"]
        if ent_coef > 0.0:
            ent_cur = ent_coef * max(0.0, 1.0 - prog / 0.5)
            loss = loss - ent_cur * out["mean_act_ent_tensor"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step <= steps:
            sch.step()
    _sync_if_cuda(device)
    dt = (time.process_time() if device.type == "cpu" else time.perf_counter()) - t0
    model.eval()
    return model, dt, step


# ==================== 5. Worker Entrypoints (1 Exclusive GPU or 1 CPU Thread Per Worker) ====================
def _worker_v1(job: Tuple) -> Dict:
    task, cname, s, k_tr, k_ev, m_flag, stps, max_cpu_s = job
    dev = _get_worker_device()
    mdl, dt, n_st = train_append_tape(task, s, k_tr, m_flag, stps, True, 0.05, 0.4, dev, max_cpu_s=max_cpu_s)
    r_ood = eval_exact_strict(mdl, task, 25, 38, 128, k_ev, m_flag, seed=3003, device=dev, do_free_gen=True)
    rec = {"task": task, "cname": cname, "seed": s, "train_s": round(dt, 2), "steps": n_st, "ood_50_76": r_ood}
    if task == "unmarked_copy":
        rec["ext_200_230"] = eval_exact_strict(mdl, task, 100, 115, 48, k_ev, m_flag, seed=8888, device=dev, do_free_gen=True)
        # Length curve on 5 seeds for no_merge_K8 and exact_merge_K8
        if cname in ("no_merge_K8", "exact_merge_K8") and s < 5:
            lc = {}
            for half_l in [10, 20, 30, 50, 100]:
                lc[f"L{2*half_l}"] = eval_exact_strict(mdl, task, half_l, half_l, 32, k_ev, m_flag, seed=4000 + half_l, device=dev, do_free_gen=True)
            rec["length_curve"] = lc
    if cname == "exact_merge_K8":
        rec["cross_eval_nomerge"] = eval_exact_strict(mdl, task, 25, 38, 128, k_ev, False, seed=3003, device=dev, do_free_gen=False)
        rec["cross_eval_K1"] = eval_exact_strict(mdl, task, 25, 38, 128, 1, False, seed=3003, device=dev, do_free_gen=False)
    # Run stress tests directly on trained V1 models (5 seeds) — zero redundant training!
    if cname in ("no_merge_K8", "exact_merge_K8") and s < 5:
        if task == "unmarked_copy":
            rec["distractor_wcw"] = _eval_distractor_wcw(mdl, k_ev, m_flag, dev)
            rec["hard_1bit_neg"] = _eval_hard_1bit_neg(mdl, k_ev, m_flag, dev)
        elif task == "ambig_mix":
            rec["recomb_zeroshot"] = _eval_recomb_zeroshot(mdl, k_ev, m_flag, dev)
    return rec


def _eval_hard_1bit_neg(model: ExactAppendTapeModel, k_eval: int, merge_eval: bool, device: torch.device) -> Dict:
    """Positive vs 1-bit-corrupted negative recognition (L=60 and L=200)."""
    row_s = {}
    for tag, mh, xh in [("L60", 28, 32), ("L200", 98, 102)]:
        rng_st = np.random.get_state(); np.random.seed(9000 + mh)
        p_inp, p_tgt, p_mask = sample_deep_formal_batch(48, "unmarked_copy", mh, xh, device=device)
        np.random.set_state(rng_st)
        n_inp, n_tgt, n_mask = p_inp.clone(), p_tgt.clone(), p_mask.clone()
        rng_c = np.random.RandomState(9100 + mh)
        for i in range(48):
            L = int(p_mask[i].sum().item())
            half = (L - 1) // 2
            flip_pos = int(rng_c.randint(half, 2 * half))
            old_v = int(n_tgt[i, flip_pos].item())
            new_v = ALPHA_START + ((old_v - ALPHA_START + int(rng_c.randint(1, 4))) % 4)
            n_tgt[i, flip_pos] = new_v
            if flip_pos + 1 < n_inp.shape[1]:
                n_inp[i, flip_pos + 1] = new_v
        with torch.no_grad():
            ll_pos = model.forward_exact(p_inp, p_tgt, p_mask, num_particles=k_eval, merge_duplicates=merge_eval)["seq_ll"].cpu().numpy()
            ll_neg = model.forward_exact(n_inp, n_tgt, n_mask, num_particles=k_eval, merge_duplicates=merge_eval)["seq_ll"].cpu().numpy()
        row_s[tag] = {
            "pair_1bit_acc_pct": round(float(np.mean(ll_pos > ll_neg)) * 100.0, 2),
            "roc_auc_pct": round(float(np.mean(ll_pos[:, None] > ll_neg[None, :])) * 100.0, 2),
            "med_margin": round(float(np.median(ll_pos - ll_neg)), 3),
        }
    return row_s


def _eval_distractor_wcw(model: ExactAppendTapeModel, k_eval: int, merge_eval: bool, device: torch.device) -> Dict:
    """Zero-shot distractor test: model trained ONLY on undelimited `ww`, tested on `w + c + w` (1 random noise token between halves)."""
    rng = np.random.RandomState(6060)
    seqs = []
    for _ in range(48):
        n = int(rng.randint(25, 36))
        w = (ALPHA_START + rng.randint(0, 4, size=n)).tolist()
        c = int(ALPHA_START + rng.randint(0, 4))
        seqs.append(w + [c] + w + [EOS_ID])
    ml = max(len(x) for x in seqs)
    bi = torch.full((48, ml), PAD_ID, dtype=torch.long, device=device)
    bt = torch.full((48, ml), PAD_ID, dtype=torch.long, device=device)
    bm = torch.zeros((48, ml), dtype=torch.bool, device=device)
    for i, sq in enumerate(seqs):
        bi[i, 0] = BOS_ID; bi[i, 1:len(sq)] = torch.tensor(sq[:-1], device=device)
        bt[i, :len(sq)] = torch.tensor(sq, device=device); bm[i, :len(sq)] = True
    with torch.no_grad():
        lp = model.forward_exact(bi, bt, bm, num_particles=k_eval, merge_duplicates=merge_eval)["pred_log_probs"].cpu().numpy()
    em_2nd, tok_acc = [], []
    for i, sq in enumerate(seqs):
        n = (len(sq) - 2) // 2
        preds = lp[i, :len(sq)].argmax(axis=-1)
        gt = np.array(sq[n + 1 : 2 * n + 1])
        pr = preds[n + 1 : 2 * n + 1]
        em_2nd.append(1.0 if np.array_equal(pr, gt) else 0.0)
        tok_acc.append(float(np.mean(pr == gt)))
    return {"wcw_2nd_em_pct": round(float(np.mean(em_2nd)) * 100.0, 2), "wcw_2nd_tok_acc_pct": round(float(np.mean(tok_acc)) * 100.0, 2)}


def _eval_recomb_zeroshot(model: ExactAppendTapeModel, k_eval: int, merge_eval: bool, device: torch.device) -> Dict:
    """Zero-shot unseen rule recombination: model trained ONLY on 2-segment `ambig_mix` (ww U ww^R), tested on 3-segment `www` and `w w^R w`!"""
    out = {}
    for rname in ["www", "w_wr_w"]:
        rng = np.random.RandomState(7070 if rname == "www" else 7071)
        seqs = []
        for _ in range(48):
            n = int(rng.randint(15, 22))
            w = (ALPHA_START + rng.randint(0, 4, size=n)).tolist()
            sq = (w + w + w + [EOS_ID]) if rname == "www" else (w + w[::-1] + w + [EOS_ID])
            seqs.append(sq)
        ml = max(len(x) for x in seqs)
        bi = torch.full((48, ml), PAD_ID, dtype=torch.long, device=device)
        bt = torch.full((48, ml), PAD_ID, dtype=torch.long, device=device)
        bm = torch.zeros((48, ml), dtype=torch.bool, device=device)
        for i, sq in enumerate(seqs):
            bi[i, 0] = BOS_ID; bi[i, 1:len(sq)] = torch.tensor(sq[:-1], device=device)
            bt[i, :len(sq)] = torch.tensor(sq, device=device); bm[i, :len(sq)] = True
        with torch.no_grad():
            lp = model.forward_exact(bi, bt, bm, num_particles=k_eval, merge_duplicates=merge_eval)["pred_log_probs"].cpu().numpy()
        seg2_tok, seg3_tok, seg3_em = [], [], []
        for i, sq in enumerate(seqs):
            n = (len(sq) - 1) // 3
            preds = lp[i, :len(sq)].argmax(axis=-1)
            seg2_tok.append(float(np.mean(preds[n:2*n] == np.array(sq[n:2*n]))))
            seg3_tok.append(float(np.mean(preds[2*n:3*n] == np.array(sq[2*n:3*n]))))
            seg3_em.append(1.0 if np.array_equal(preds[2*n:3*n], np.array(sq[2*n:3*n])) else 0.0)
        out[rname] = {
            "seg2_tok_acc_pct": round(float(np.mean(seg2_tok)) * 100.0, 2),
            "seg3_tok_acc_pct": round(float(np.mean(seg3_tok)) * 100.0, 2),
            "seg3_full_em_pct": round(float(np.mean(seg3_em)) * 100.0, 2),
        }
    return out


def _worker_v2(job: Tuple) -> Dict:
    cname, s, k_tr, mf, sb, ec, gn = job
    dev = _get_worker_device()
    mdl, dt, _ = train_append_tape("ambig_mix", s, k_tr, mf, 1000, use_symbreak=sb, ent_coef=ec, gumbel_noise=gn, device=dev)
    r = eval_exact_strict(mdl, "ambig_mix", 25, 38, 128, 16, mf, seed=3003, device=dev, do_free_gen=False)
    return {"cname": cname, "seed": s, "train_s": round(dt, 2), **r}


def _worker_v3a(job: Tuple) -> Dict:
    task, mname, s, steps = job
    dev = _get_worker_device()
    set_seed(s)
    if mname == "fixed_exact_ndstack":
        mdl = FixedExactNDStackRNNLM(VOCAB_SIZE, d_emb=32, d_hid=96, num_states=4, stack_sym=5).to(dev)
    elif mname == "rope_tf":
        mdl = RoPETransformerLM(VOCAB_SIZE, VOCAB_SIZE, d_model=80, n_layers=3, n_heads=4).to(dev)
    elif mname == "gated_deltanet":
        mdl = GatedDeltaNetLM(VOCAB_SIZE, VOCAB_SIZE, d_model=80, n_layers=2, n_heads=4, d_head=16).to(dev)
    else:
        mdl = ExactAppendTapeModel(VOCAB_SIZE, num_states=8).to(dev)
        apply_symbreak_init(mdl)

    opt = torch.optim.AdamW(mdl.parameters(), lr=8e-3 if "append" in mname else 3e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)
    mdl.train()
    _sync_if_cuda(dev)
    t0 = time.process_time() if dev.type == "cpu" else time.perf_counter()
    for st in range(1, steps + 1):
        max_h = 6 if st <= steps // 4 else 12
        inp, tgt, mask = sample_deep_formal_batch(64, task, 2, max_h, device=dev)
        opt.zero_grad(set_to_none=True)
        if "append" in mname:
            mf = (mname == "append_tape_exactmerge")
            od = mdl.forward_exact(inp, tgt, mask, num_particles=8, logit_cap=3.5, merge_duplicates=mf, gumbel_noise=0.4 * max(0.0, 1.0 - (st / steps) / 0.6))
            loss = od["loss"] - (0.05 * max(0.0, 1.0 - (st / steps) / 0.5)) * od["mean_act_ent_tensor"]
        else:
            logits = mdl(inp)
            loss = (F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1), reduction="none") * mask.reshape(-1).float()).sum() / mask.float().sum().clamp(min=1.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        opt.step(); sch.step()
    _sync_if_cuda(dev)
    dt = (time.process_time() if dev.type == "cpu" else time.perf_counter()) - t0
    mdl.eval()

    rng_st = np.random.get_state(); np.random.seed(3003)
    e_inp, e_tgt, e_mask = sample_deep_formal_batch(96, task, 25, 38, device=dev)
    np.random.set_state(rng_st)
    with torch.no_grad():
        if "append" in mname:
            mf = (mname == "append_tape_exactmerge")
            lp = mdl.forward_exact(e_inp, e_tgt, e_mask, num_particles=16, merge_duplicates=mf)["pred_log_probs"].cpu().numpy()
        else:
            lps = [F.log_softmax(mdl(e_inp[bi:bi+32]), dim=-1).cpu().numpy() for bi in range(0, 96, 32)]
            lp = np.concatenate(lps, axis=0)
    t_np, m_np = e_tgt.cpu().numpy(), e_mask.cpu().numpy()
    kls, ems = [], []
    for i in range(96):
        L = int(m_np[i].sum())
        seq = t_np[i, :L - 1].tolist()
        half = len(seq) // 2
        _, td = exact_analytical_next_dists(seq, task, 25, 38)
        skl = sum(max(float(np.sum(td[t][td[t] > 1e-15] * (np.log(td[t][td[t] > 1e-15]) - lp[i, t, td[t] > 1e-15]))), 0.0) for t in range(L))
        kls.append(skl / L)
        ems.append(1.0 if np.array_equal(lp[i, half:2*half].argmax(-1), t_np[i, half:2*half]) else 0.0)
    return {"task": task, "mname": mname, "seed": s, "params": count_params(mdl), "ood_kl": round(float(np.mean(kls)), 5), "tf_2nd_em_pct": round(float(np.mean(ems)) * 100.0, 2), "train_s": round(dt, 1)}


def _worker_v3b_neg(s: int) -> Dict:
    dev = _get_worker_device()
    mdl, _, _ = train_append_tape("unmarked_copy", s, 8, False, 1000, use_symbreak=True, ent_coef=0.05, gumbel_noise=0.4, device=dev)
    return {"seed": s, **_eval_hard_1bit_neg(mdl, 16, False, dev)}


def _worker_v3b_unseen(job: Tuple) -> Dict:
    sym_ag, s = job
    dev = _get_worker_device()
    V11 = 11
    set_seed(s)
    m11 = ExactAppendTapeModel(V11, num_states=8, symbol_agnostic=sym_ag).to(dev)
    apply_symbreak_init(m11)
    opt = torch.optim.AdamW(m11.parameters(), lr=8e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=800, eta_min=4e-4)
    m11.train()
    rng_tr = np.random.RandomState(5000 + s)
    for st in range(1, 801):
        mh = 6 if st <= 200 else 12
        seqs = []
        for _ in range(64):
            n = int(rng_tr.randint(2, mh + 1))
            w = (ALPHA_START + rng_tr.randint(0, 4, size=n)).tolist()  # ONLY {3,4,5,6}!
            seqs.append(w + w + [EOS_ID])
        ml = max(len(x) for x in seqs)
        bi = torch.full((64, ml), PAD_ID, dtype=torch.long, device=dev)
        bt = torch.full((64, ml), PAD_ID, dtype=torch.long, device=dev)
        bm = torch.zeros((64, ml), dtype=torch.bool, device=dev)
        for i, sq in enumerate(seqs):
            bi[i, 0] = BOS_ID; bi[i, 1:len(sq)] = torch.tensor(sq[:-1], device=dev)
            bt[i, :len(sq)] = torch.tensor(sq, device=dev); bm[i, :len(sq)] = True
        opt.zero_grad(set_to_none=True)
        od = m11.forward_exact(bi, bt, bm, num_particles=8, logit_cap=3.5, merge_duplicates=False, gumbel_noise=0.4 * max(0.0, 1.0 - (st / 800) / 0.6))
        (od["loss"] - 0.05 * max(0.0, 1.0 - (st / 800) / 0.5) * od["mean_act_ent_tensor"]).backward()
        torch.nn.utils.clip_grad_norm_(m11.parameters(), 1.0)
        opt.step(); sch.step()
    m11.eval()

    rng_te = np.random.RandomState(7777)
    res_pair = {}
    for split_name, sym_vals in [("seen", [3, 4, 5, 6]), ("unseen", [7, 8, 9, 10])]:
        seqs = []
        for _ in range(64):
            n = int(rng_te.randint(25, 39))
            w = [sym_vals[int(z)] for z in rng_te.randint(0, 4, size=n)]
            seqs.append(w + w + [EOS_ID])
        ml = max(len(x) for x in seqs)
        bi = torch.full((64, ml), PAD_ID, dtype=torch.long, device=dev)
        bt = torch.full((64, ml), PAD_ID, dtype=torch.long, device=dev)
        bm = torch.zeros((64, ml), dtype=torch.bool, device=dev)
        for i, sq in enumerate(seqs):
            bi[i, 0] = BOS_ID; bi[i, 1:len(sq)] = torch.tensor(sq[:-1], device=dev)
            bt[i, :len(sq)] = torch.tensor(sq, device=dev); bm[i, :len(sq)] = True
        with torch.no_grad():
            lp = m11.forward_exact(bi, bt, bm, num_particles=16, merge_duplicates=False)["pred_log_probs"].cpu().numpy()
        em_hits, tok_hits = [], []
        for i, sq in enumerate(seqs):
            half = (len(sq) - 1) // 2
            preds = lp[i, :len(sq)].argmax(axis=-1)
            gt = np.array(sq[half : 2 * half])
            em_hits.append(1.0 if np.array_equal(preds[half : 2 * half], gt) else 0.0)
            tok_hits.append(float(np.mean(preds[half : 2 * half] == gt)))
        res_pair[f"{split_name}_2nd_em_pct"] = round(float(np.mean(em_hits)) * 100.0, 2)
        res_pair[f"{split_name}_2nd_tok_pct"] = round(float(np.mean(tok_hits)) * 100.0, 2)
    return {"tag": "symbol_agnostic_ctrl" if sym_ag else "original_symbol_aware_ctrl", "seed": s, **res_pair}


def _make_pool(workers: int, gpus: Optional[List[int]]):
    ctx = mp.get_context("spawn")
    if gpus:
        mgr = ctx.Manager()
        q = mgr.Queue()
        for g in gpus:
            q.put(g)
        return ProcessPoolExecutor(max_workers=len(gpus), mp_context=ctx, initializer=_init_worker, initargs=(q,)), mgr
    return ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(None,)), None


# ==================== 6. Orchestrators (Parallel Multi-GPU / Multi-CPU Execution) ====================
def run_exp_v1_parallel(seeds: List[int], workers: int, gpus: Optional[List[int]] = None) -> Dict:
    mode_tag = f"GPUs={gpus}" if gpus else f"CPU workers={workers}"
    print(f"\n==================== EXP V1: Merge vs Multi-Path Beam & Matched Compute Time (seeds={len(seeds)}, {mode_tag}) ====================", flush=True)
    out = {}
    for task in ["unmarked_copy", "ambig_mix"]:
        print(f"\n  --- Task: {task} ---", flush=True)
        cfgs = [
            ("single_K1",         1,  1,  False, 1000),
            ("no_merge_K8",       8,  16, False, 1000),
            ("exact_merge_K8",    8,  16, True,  1000),
            ("no_merge_K16_wide", 16, 32, False, 1000),
        ]
        jobs = [(task, cn, s, ktr, kev, mf, stps, 0.0) for cn, ktr, kev, mf, stps in cfgs for s in seeds]
        by_cfg: Dict[str, List[Dict]] = {cn: [] for cn, *_ in cfgs}
        t0 = time.perf_counter()
        pool, mgr = _make_pool(workers, gpus)
        try:
            with pool as ex:
                futs = [ex.submit(_worker_v1, j) for j in jobs]
                done_cnt = 0
                for f in as_completed(futs):
                    r = f.result()
                    by_cfg[r["cname"]].append(r)
                    done_cnt += 1
                    if done_cnt % 10 == 0 or done_cnt == len(jobs):
                        print(f"    [{task}] phase-1 progress: {done_cnt}/{len(jobs)} runs ({time.perf_counter()-t0:.1f}s)", flush=True)
        finally:
            if mgr is not None:
                mgr.shutdown()

        for cn in by_cfg:
            by_cfg[cn].sort(key=lambda x: x["seed"])

        # Compute exact empirical time ratio directly from the 10-seed Phase-1 timings (median exact_merge_K8 / median no_merge_K8)!
        med_nm_s = float(np.median([r["train_s"] for r in by_cfg["no_merge_K8"]]))
        med_em_s = float(np.median([r["train_s"] for r in by_cfg["exact_merge_K8"]]))
        cost_ratio = max(1.0, med_em_s / max(med_nm_s, 1e-6))
        steps_tmatch = int(round(1000 * cost_ratio))
        print(f"    [{task}] Measured cost ratio (exact_merge_K8 {med_em_s:.2f}s / no_merge_K8 {med_nm_s:.2f}s) = {cost_ratio:.3f}x -> no_merge_K8_tmatch = {steps_tmatch} steps!", flush=True)

        jobs_tm = [(task, "no_merge_K8_tmatch", s, 8, 16, False, steps_tmatch, 0.0) for s in seeds]
        runs_tm = []
        pool2, mgr2 = _make_pool(workers, gpus)
        try:
            with pool2 as ex:
                for f in as_completed([ex.submit(_worker_v1, j) for j in jobs_tm]):
                    runs_tm.append(f.result())
        finally:
            if mgr2 is not None:
                mgr2.shutdown()
        runs_tm.sort(key=lambda x: x["seed"])
        by_cfg["no_merge_K8_tmatch"] = runs_tm

        t_res = {}
        for cn in ["single_K1", "no_merge_K8", "exact_merge_K8", "no_merge_K16_wide", "no_merge_K8_tmatch"]:
            runs = by_cfg[cn]
            med_kl = float(np.median([r["ood_50_76"]["kl"] for r in runs]))
            pass_cnt = sum(1 for r in runs if r["ood_50_76"]["kl"] < 0.25)
            med_tf = float(np.median([r["ood_50_76"]["tf_2nd_em_pct"] for r in runs]))
            med_fg = float(np.median([r["ood_50_76"]["free_gen_em_pct"] for r in runs]))
            med_eos = float(np.median([r["ood_50_76"]["free_gen_eos_pct"] for r in runs]))
            med_t = float(np.median([r["train_s"] for r in runs]))
            med_st = int(np.median([r["steps"] for r in runs]))
            ext_str = ""
            if task == "unmarked_copy":
                med_ext = float(np.median([r["ext_200_230"]["kl"] for r in runs]))
                med_ext_fg = float(np.median([r["ext_200_230"]["free_gen_em_pct"] for r in runs]))
                ext_str = f" | L200_KL={med_ext:.4f} L200_FreeEM={med_ext_fg:5.1f}%"
            print(
                f"    [{cn:18s}] med_KL={med_kl:.4f} (<0.25: {pass_cnt:2d}/{len(seeds)}) | "
                f"TF_EM={med_tf:5.1f}% FreeEM={med_fg:5.1f}% FreeEOS={med_eos:5.1f}% | "
                f"time={med_t:5.1f}s (st={med_st}){ext_str}",
                flush=True,
            )
            t_res[cn] = {
                "runs": runs, "med_ood_kl": round(med_kl, 5), "pass_025": f"{pass_cnt}/{len(seeds)}",
                "med_tf_em": round(med_tf, 2), "med_free_em": round(med_fg, 2), "med_free_eos": round(med_eos, 2),
                "med_train_s": round(med_t, 2), "med_steps": med_st,
            }

        diffs_same = [round(by_cfg["exact_merge_K8"][i]["ood_50_76"]["kl"] - by_cfg["no_merge_K8"][i]["ood_50_76"]["kl"], 4) for i in range(len(seeds))]
        diffs_tm = [round(by_cfg["exact_merge_K8"][i]["ood_50_76"]["kl"] - by_cfg["no_merge_K8_tmatch"][i]["ood_50_76"]["kl"], 4) for i in range(len(seeds))]
        diffs_wide = [round(by_cfg["exact_merge_K8"][i]["ood_50_76"]["kl"] - by_cfg["no_merge_K16_wide"][i]["ood_50_76"]["kl"], 4) for i in range(len(seeds))]
        print(f"    >>> Paired (exact_merge_K8 - no_merge_K8):        wins={sum(d<0 for d in diffs_same)}/{len(seeds)} med_diff={np.median(diffs_same):+.4f} diffs={diffs_same}", flush=True)
        print(f"    >>> Paired (exact_merge_K8 - no_merge_K8_tmatch): wins={sum(d<0 for d in diffs_tm)}/{len(seeds)} med_diff={np.median(diffs_tm):+.4f} diffs={diffs_tm}", flush=True)
        print(f"    >>> Paired (exact_merge_K8 - no_merge_K16_wide):  wins={sum(d<0 for d in diffs_wide)}/{len(seeds)} med_diff={np.median(diffs_wide):+.4f} diffs={diffs_wide}", flush=True)
        t_res["paired_comparisons"] = {
            "merge_minus_nomerge_same_steps": {"wins": sum(d < 0 for d in diffs_same), "n": len(seeds), "med_diff": round(float(np.median(diffs_same)), 5), "diffs": diffs_same},
            "merge_minus_nomerge_tmatch": {"wins": sum(d < 0 for d in diffs_tm), "n": len(seeds), "med_diff": round(float(np.median(diffs_tm)), 5), "diffs": diffs_tm},
            "merge_minus_nomerge_K16_wide": {"wins": sum(d < 0 for d in diffs_wide), "n": len(seeds), "med_diff": round(float(np.median(diffs_wide)), 5), "diffs": diffs_wide},
        }
        out[task] = t_res
    return out


def run_exp_v2_parallel(seeds: List[int], workers: int, v1_ambig_cache: Dict = None, gpus: Optional[List[int]] = None) -> Dict:
    mode_tag = f"GPUs={gpus}" if gpus else f"CPU workers={workers}"
    print(f"\n==================== EXP V2: 1-Factor-at-a-Time ambig_mix Stability (seeds={len(seeds)}, 1000 Steps, {mode_tag}) ====================", flush=True)
    configs = [
        ("base_K4_nomerge",        4, False, False, 0.0,  0.0),
        ("base_K4_exactmerge",     4, True,  False, 0.0,  0.0),
        ("only_K8_nomerge",        8, False, False, 0.0,  0.0),
        ("only_symbreak_K4",       4, False, True,  0.0,  0.0),
        ("only_entropy_K4",        4, False, False, 0.05, 0.4),
        ("full_recipe_nomerge",    8, False, True,  0.05, 0.4),
        ("full_recipe_exactmerge", 8, True,  True,  0.05, 0.4),
    ]
    by_cfg: Dict[str, List[Dict]] = {cn: [] for cn, *_ in configs}
    jobs = []
    for cn, ktr, mf, sb, ec, gn in configs:
        v1_key = "no_merge_K8" if cn == "full_recipe_nomerge" else ("exact_merge_K8" if cn == "full_recipe_exactmerge" else None)
        if v1_ambig_cache and v1_key and v1_key in v1_ambig_cache and len(v1_ambig_cache[v1_key]["runs"]) == len(seeds):
            for r in v1_ambig_cache[v1_key]["runs"]:
                by_cfg[cn].append({"cname": cn, "seed": r["seed"], "train_s": r["train_s"], **r["ood_50_76"]})
            print(f"    [Exp V2] Reused identical {len(seeds)}-seed runs for `{cn}` from Exp V1 `ambig_mix/{v1_key}`.", flush=True)
        else:
            for s in seeds:
                jobs.append((cn, s, ktr, mf, sb, ec, gn))

    t0 = time.perf_counter()
    if jobs:
        pool, mgr = _make_pool(workers, gpus)
        try:
            with pool as ex:
                futs = [ex.submit(_worker_v2, j) for j in jobs]
                done_cnt = 0
                for f in as_completed(futs):
                    r = f.result()
                    by_cfg[r["cname"]].append(r)
                    done_cnt += 1
                    if done_cnt % 10 == 0 or done_cnt == len(jobs):
                        print(f"    [Exp V2] progress: {done_cnt}/{len(jobs)} runs ({time.perf_counter()-t0:.1f}s)", flush=True)
        finally:
            if mgr is not None:
                mgr.shutdown()

    out = {}
    for cn, *_ in configs:
        runs = sorted(by_cfg[cn], key=lambda x: x["seed"])
        med_kl = float(np.median([r["kl"] for r in runs]))
        med_c = float(np.median([r["copy_kl"] for r in runs]))
        med_p = float(np.median([r["pal_kl"] for r in runs]))
        p_cnt = sum(1 for r in runs if r["kl"] < 0.25)
        both_cnt = sum(1 for r in runs if (r["copy_kl"] < 0.25 and r["pal_kl"] < 0.25))
        print(f"  [{cn:23s}] med_KL={med_kl:.4f} (copy={med_c:.4f}, pal={med_p:.4f}) | overall<0.25: {p_cnt:2d}/{len(seeds)} | BOTH<0.25: {both_cnt:2d}/{len(seeds)}", flush=True)
        out[cn] = {
            "runs": runs, "med_kl": round(med_kl, 5), "med_copy_kl": round(med_c, 5), "med_pal_kl": round(med_p, 5),
            "pass_overall": f"{p_cnt}/{len(seeds)}", "pass_both": f"{both_cnt}/{len(seeds)}",
        }
    return out


def run_exp_v3_parallel(seeds: List[int], workers: int, steps_3a: int = 800, v1_copy_cache: Dict = None, gpus: Optional[List[int]] = None) -> Dict:
    mode_tag = f"GPUs={gpus}" if gpus else f"CPU workers={workers}"
    print(f"\n==================== EXP V3: Fixed Exact NDStackRNNLM + Stress Tests (5 seeds, steps={steps_3a}, {mode_tag}) ====================", flush=True)
    out = {"part3a_stack_comparison": {}, "part3b_generalization_stress": {}}
    s5 = seeds[:5]
    tasks_3a = ["unmarked_pal", "unmarked_copy", "ambig_mix"]

    models = ["fixed_exact_ndstack", "rope_tf", "gated_deltanet", "append_tape_nomerge", "append_tape_exactmerge"]
    jobs_3a = [(task, mn, s, steps_3a) for task in tasks_3a for mn in models for s in s5]
    res_3a: Dict[str, Dict[str, List[Dict]]] = {t: {m: [] for m in models} for t in tasks_3a}
    t0 = time.perf_counter()
    pool, mgr = _make_pool(workers, gpus)
    try:
        with pool as ex:
            futs = [ex.submit(_worker_v3a, j) for j in jobs_3a]
            done = 0
            for f in as_completed(futs):
                r = f.result()
                res_3a[r["task"]][r["mname"]].append(r)
                done += 1
                if done % 15 == 0 or done == len(jobs_3a):
                    print(f"    [Exp V3A] progress: {done}/{len(jobs_3a)} runs ({time.perf_counter()-t0:.1f}s)", flush=True)
    finally:
        if mgr is not None:
            mgr.shutdown()

    for task in tasks_3a:
        print(f"\n  --- Part 3A ({task}, Equal Samples = {steps_3a*64:,}, 5 seeds) ---", flush=True)
        out["part3a_stack_comparison"][task] = {}
        for mn in models:
            runs = sorted(res_3a[task][mn], key=lambda x: x["seed"])
            med_kl = float(np.median([r["ood_kl"] for r in runs]))
            med_em = float(np.median([r["tf_2nd_em_pct"] for r in runs]))
            print(f"    [{mn:24s} ({runs[0]['params']:6d}p)] med_KL={med_kl:.4f} | TF_EM={med_em:5.1f}% | seeds={[round(r['ood_kl'],3) for r in runs]} | med_s={np.median([r['train_s'] for r in runs]):.1f}s", flush=True)
            out["part3a_stack_comparison"][task][mn] = {"med_ood_kl": round(med_kl, 5), "med_tf_em": round(med_em, 2), "params": runs[0]["params"], "runs": runs}

    print("\n  --- Part 3B: Hard 1-Bit Negative Recognition & Zero-Shot Unseen Alphabet ({3..6} -> {7..10}) ---", flush=True)
    pool_b, mgr_b = _make_pool(workers, gpus)
    try:
        with pool_b as ex:
            f_uns = [ex.submit(_worker_v3b_unseen, (sa, s)) for sa in [False, True] for s in s5]
            if v1_copy_cache and "no_merge_K8" in v1_copy_cache and "hard_1bit_neg" in v1_copy_cache["no_merge_K8"]["runs"][0]:
                rec_runs = [{"seed": r["seed"], **r["hard_1bit_neg"]} for r in v1_copy_cache["no_merge_K8"]["runs"][:5]]
                print("    [Exp V3B] Reused 5-seed Hard 1-Bit Negative Recognition from Exp V1 `unmarked_copy/no_merge_K8`.", flush=True)
            else:
                f_neg = [ex.submit(_worker_v3b_neg, s) for s in s5]
                rec_runs = sorted([f.result() for f in f_neg], key=lambda x: x["seed"])
            uns_all = [f.result() for f in f_uns]
    finally:
        if mgr_b is not None:
            mgr_b.shutdown()

    print(
        f"    [Hard 1-Bit Neg Recognition (5 seeds)] "
        f"L60: pair={np.median([r['L60']['pair_1bit_acc_pct'] for r in rec_runs]):.1f}% AUC={np.median([r['L60']['roc_auc_pct'] for r in rec_runs]):.1f}% margin={np.median([r['L60']['med_margin'] for r in rec_runs]):.2f} | "
        f"L200: pair={np.median([r['L200']['pair_1bit_acc_pct'] for r in rec_runs]):.1f}% AUC={np.median([r['L200']['roc_auc_pct'] for r in rec_runs]):.1f}% margin={np.median([r['L200']['med_margin'] for r in rec_runs]):.2f}",
        flush=True,
    )
    out["part3b_generalization_stress"]["hard_1bit_recognition"] = rec_runs

    unseen_res = {}
    for tag in ["original_symbol_aware_ctrl", "symbol_agnostic_ctrl"]:
        ru = sorted([x for x in uns_all if x["tag"] == tag], key=lambda x: x["seed"])
        print(
            f"    [{tag:27s}] Seen {{3..6}} EM={np.median([r['seen_2nd_em_pct'] for r in ru]):5.1f}% (tok={np.median([r['seen_2nd_tok_pct'] for r in ru]):5.1f}%) | "
            f"ZERO-SHOT Unseen {{7..10}} EM={np.median([r['unseen_2nd_em_pct'] for r in ru]):5.1f}% (tok={np.median([r['unseen_2nd_tok_pct'] for r in ru]):5.1f}%)",
            flush=True,
        )
        unseen_res[tag] = ru
    out["part3b_generalization_stress"]["unseen_alphabet_zeroshot"] = unseen_res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="results_v_audit_verification.json")
    ap.add_argument("--parts", type=str, nargs="+", default=["v1", "v2", "v3"])
    ap.add_argument("--n_seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--gpus", type=int, nargs="*", default=None, help="CUDA GPU IDs (e.g. --gpus 0 1 2 3 4 5 6 7 8 9)")
    ap.add_argument("--steps_3a", type=int, default=800)
    args = ap.parse_args()

    gpus = args.gpus
    if gpus is None and torch.cuda.is_available():
        gpus = list(range(torch.cuda.device_count()))
    elif gpus is not None and len(gpus) == 0:
        gpus = None

    unit_dev = torch.device(f"cuda:{gpus[0]}") if gpus else torch.device("cpu")
    if not gpus:
        torch.set_num_threads(1)
    run_mandatory_unit_tests(unit_dev)
    if args.parts == ["unit_only"]:
        return

    seeds = list(range(args.n_seeds))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    res = {}
    if os.path.exists(args.out):
        try:
            with open(args.out, "r", encoding="utf-8") as f:
                res = json.load(f)
        except Exception:
            res = {}
    if gpus:
        res["compute_env"] = f"{len(gpus)}x {torch.cuda.get_device_name(gpus[0])} (GPUs={gpus}, 1 exclusive worker/GPU)"
    else:
        res["compute_env"] = f"Local CPU ({os.cpu_count()} logical CPUs, {args.workers} parallel workers x 1 thread/worker)"

    if "v1" in args.parts:
        res["exp_v1_merge_vs_beam"] = run_exp_v1_parallel(seeds, args.workers, gpus=gpus)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    if "v2" in args.parts:
        v1_ambig = res.get("exp_v1_merge_vs_beam", {}).get("ambig_mix")
        res["exp_v2_recipe_decomposition"] = run_exp_v2_parallel(seeds, args.workers, v1_ambig_cache=v1_ambig, gpus=gpus)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    if "v3" in args.parts:
        v1_copy = res.get("exp_v1_merge_vs_beam", {}).get("unmarked_copy")
        res["exp_v3_exact_stack_and_stress"] = run_exp_v3_parallel(seeds, args.workers, steps_3a=args.steps_3a, v1_copy_cache=v1_copy, gpus=gpus)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)

    print(f"\nSaved Complete Audit Verification Results -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
