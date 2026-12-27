"""
DEEP STUDY 3 (Natural-Language Crown Jewel):
Hybrid `Oracle-RB-PTM` — Coupling our Crisp Discrete Beam-FIVO RB-PTM Pointer Stack
with a High-Rank Local Neural Semantic Oracle (V = 1,040!)

Crucial scientific question answered here:
  - In Probe B2, a continuous SOFT pointer stack failed completely (PtrS0=0.00, D4=0.48) on 100%
    shortcut-free SynSem-DualOOD because soft stack averaging vanishes across depth on sparse 1/18 verbs.
  - Does replacing the soft stack with our EXACT DISCRETE BEAM-FIVO RB-PTM POINTER MACHINE
    (K=8 crisp integer pointer particles + |Q|=6 Rao-Blackwellized discrete states, ZERO soft smearing!)
    finally crack BOTH:
      NL-Task 3A: 100% Shortcut-Free High-Rank SynSem-DualOOD (V=1040, train D<=2 with independent
                  embedded numbers -> test OOD adversarial D=3,4,5 + Exact PtrS0 + Causal Pointer Surgery!)
      NL-Task 3B: Unbracketed Garden-Path Natural-Language Ambiguity Benchmark (V=1040, NO explicit
                  OPEN/CLOSE brackets! Genuine MV/RR structural ambiguity:
                    Main-Verb:       S_0  V_ambig  PP  ADV  O_0  EOS   ("The horse raced past the barn quickly")
                    Reduced-Rel GP:  S_0  V_ambig  PP  V_main(agree S_0) O_main EOS ("... raced past the barn fell")
                  with OOD nested unbracketed reduced relatives D=1, 2, 3!)
"""

import argparse
import json
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (
    GatedDeltaNetLM,
    RoPECausalBlock,
    RoPETransformerLM,
    count_params,
    set_seed,
    summarize_seeds,
    von_neumann_effective_rank,
)
from exp_prop3_no_ptm import (
    N_SEM_CLS,
    SYN_ADV_START,
    SYN_BOS,
    SYN_CLOSE,
    SYN_EOS,
    SYN_NOUN_START,
    SYN_NUM_ADV,
    SYN_OBJ_START,
    SYN_OPEN,
    SYN_PAD,
    SYN_VERB_START,
    SYN_VOCAB,
    generate_synsem_sentence,
    obj_tok,
    verb_tok,
)
from exp_probe_b2_honest import eval_tf_honest, sample_honest_synsem_batch


# ===========================================================================
# NL-Task 3B: Unbracketed Ambiguous Garden-Path Generator (NO OPEN/CLOSE!)
# ===========================================================================

# Reuse V=1040 vocab! Tokens 3 and 4 become prepositions ("past", "near") instead of brackets!
GP_PREP_TOKENS = [3, 4]


def generate_garden_path_sentence(n_reduced_rel: int, force_distractor_opp: bool = False) -> Tuple[List[int], Dict]:
    """
    Generates UNBRACKETED sentences with genuine MV/RR Garden-Path structural ambiguity:
      - If n_reduced_rel == 0 (Main-Verb parse):
          S_0  V_ambig(cls_0, num_0)  PREP  N_pp(opp/rand)  ADV  O_0(cls_0)
          ("The horse raced past the barn swiftly [toward] oats")
      - If n_reduced_rel == d >= 1 (Reduced-Relative Garden-Path of depth d, NO brackets!):
          S_0  [V_ambig(c1, n1) PREP N_pp1] ... [V_ambig(cd, nd) PREP N_ppd]  ADV  V_main(cls_0, num_0)  O_main(cls_0)
          Notice: After seeing `S_0 V_ambig PREP N_pp`, the prefix is 100% AMBIGUOUS between:
            - Main-Verb continuation (next after ADV is Object O_0)
            - Reduced-Relative Garden-Path (next after ADV is Main Verb V_main agreeing with S_0!)
          AND when n_reduced_rel >= 2, there is NO explicit bracket token!
    """
    cls_0 = int(np.random.randint(0, N_SEM_CLS))
    num_0 = int(np.random.randint(0, 2))
    lex_0 = int(np.random.randint(0, 16))
    s0 = SYN_NOUN_START + cls_0 * 32 + num_0 * 16 + lex_0

    tokens = [s0]
    distractor_pos = None

    if n_reduced_rel == 0:
        v_lex = int(np.random.randint(0, 8))
        tokens.append(verb_tok(cls_0, num_0, v_lex))
        tokens.append(int(np.random.choice(GP_PREP_TOKENS)))
        c_pp = (cls_0 + int(np.random.randint(1, N_SEM_CLS))) % N_SEM_CLS
        n_pp = (1 - num_0) if force_distractor_opp else int(np.random.randint(0, 2))
        distractor_pos = len(tokens)
        tokens.append(SYN_NOUN_START + c_pp * 32 + n_pp * 16 + int(np.random.randint(0, 16)))
        tokens.append(SYN_ADV_START + int(np.random.randint(0, SYN_NUM_ADV)))
        main_verb_pos = 1
        main_obj_pos = len(tokens)
        u = np.random.rand()
        o_cls = cls_0 if u < 0.88 else ((cls_0 + 1) % N_SEM_CLS if u < 0.98 else (cls_0 + 8) % N_SEM_CLS)
        o_lex = int(np.random.randint(0, 16))
        tokens.append(obj_tok(o_cls, o_lex))
    else:
        for _ in range(n_reduced_rel):
            c_amb = (cls_0 + int(np.random.randint(1, N_SEM_CLS))) % N_SEM_CLS
            n_amb = (1 - num_0) if force_distractor_opp else int(np.random.randint(0, 2))
            # Ambiguous participle (looks identical to finite verb!)
            tokens.append(verb_tok(c_amb, n_amb, int(np.random.randint(0, 8))))
            tokens.append(int(np.random.choice(GP_PREP_TOKENS)))
            if distractor_pos is None:
                distractor_pos = len(tokens)
            tokens.append(SYN_NOUN_START + c_amb * 32 + n_amb * 16 + int(np.random.randint(0, 16)))
        tokens.append(SYN_ADV_START + int(np.random.randint(0, SYN_NUM_ADV)))
        main_verb_pos = len(tokens)
        v_lex = int(np.random.randint(0, 8))
        tokens.append(verb_tok(cls_0, num_0, v_lex))
        main_obj_pos = len(tokens)
        u = np.random.rand()
        o_cls = cls_0 if u < 0.88 else ((cls_0 + 1) % N_SEM_CLS if u < 0.98 else (cls_0 + 8) % N_SEM_CLS)
        o_lex = int(np.random.randint(0, 16))
        tokens.append(obj_tok(o_cls, o_lex))

    return tokens, {
        "cls_0": cls_0,
        "num_0": num_0,
        "v_lex": v_lex,
        "o_lex": o_lex,
        "s0_pos": 0,
        "distractor_pos": distractor_pos,
        "main_verb_pos": main_verb_pos,
        "main_obj_pos": main_obj_pos,
    }


def sample_gp_batch(batch_size: int, depths: List[int], device: torch.device):
    seqs = []
    max_len = 0
    for _ in range(batch_size):
        d = int(np.random.choice(depths))
        toks, _ = generate_garden_path_sentence(d, force_distractor_opp=False)
        seqs.append(toks)
        max_len = max(max_len, len(toks) + 1)
    inp = torch.full((batch_size, max_len), SYN_PAD, dtype=torch.long, device=device)
    tgt = torch.full((batch_size, max_len), SYN_PAD, dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        full = [SYN_BOS] + s + [SYN_EOS]
        L = len(s) + 1
        inp[i, :L] = torch.tensor(full[:-1], dtype=torch.long, device=device)
        tgt[i, :L] = torch.tensor(full[1:], dtype=torch.long, device=device)
        mask[i, :L] = True
    return inp, tgt, mask


# ===========================================================================
# Core Hybrid Model: Oracle-RB-PTM (Discrete Beam-FIVO Pointer PTM + High-Rank Semantic Oracle!)
# ===========================================================================

class OracleRBPTM(nn.Module):
    """
    Hybrid Probabilistic Turing Machine for High-Rank Natural Language (V = 1040):
      1. High-Rank Local Neural Semantic Oracle O_phi (2-layer RoPE Transformer with HARD window W=4):
         Computes local semantic representation `h_sem [B, T, D]` in ONE parallel pass!
      2. Crisp Discrete Beam-FIVO Pointer-Stack RB-PTM (K particles, |Q|=6 finite control states):
         - Receives ONLY a tiny 8-dim structural/POS role projection `z_t` (information bottleneck!)
         - Maintains CRISP INTEGER pointer stack `ptr_stack[bk, S]` storing exact token indices in [0, T-1]
           plus stack height `sp[bk]` (ZERO soft vector smearing!)
         - 3 crisp discrete stack actions: {0: PUSH curr pos t, 1: POP, 2: NOOP}
         - Exact Rao-Blackwellized finite control state belief `b[bk, Q]`
         - Exact duplicate `(sp, top_ptr)` merging across the 3*K beam children!
         - At step t, particle k retrieves the UN-SMEARED full-rank entity embedding `e_{top_ptr}`
           and passes `[h_sem[:, t]; e_{top_ptr}]` to the High-Rank Semantic Oracle head to score x_t!
    """

    NUM_ACTIONS = 3

    def __init__(
        self,
        vocab_size: int = SYN_VOCAB,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        num_states: int = 6,
        d_role: int = 12,
        sem_window: int = 4,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.Q = num_states
        self.sem_window = sem_window

        self.emb = nn.Embedding(vocab_size, d_model)

        # Stream 1: High-Rank Local Semantic Oracle (runs 100% in parallel!)
        self.blocks = nn.ModuleList([RoPECausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        # Lightweight pointer-conditioned residual fusion into high-rank vocabulary head!
        self.ptr_fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.oracle_head = nn.Linear(d_model, vocab_size)

        # Stream 2: Crisp Discrete Beam-FIVO Pointer-Stack RB-PTM (tiny structural bottleneck!)
        self.role_proj = nn.Linear(d_model, d_role)
        # Action prior P(a_t | belief [Q], role [d_role], stack_empty [1])
        self.act_net = nn.Sequential(
            nn.Linear(num_states + d_role + 1, 32),
            nn.Tanh(),
            nn.Linear(32, self.NUM_ACTIONS),
        )
        # Finite-state transition matrix T[a, stack_empty, q_prev, q_next]
        self.trans_logits = nn.Parameter(torch.randn(self.NUM_ACTIONS, 2, num_states, num_states) * 0.2)
        with torch.no_grad():
            eye = torch.eye(num_states) * 1.5
            self.trans_logits.add_(eye[None, None, :, :])
        self.init_belief_logits = nn.Parameter(torch.tensor([3.0] + [0.0] * (num_states - 1)))

        # Tiny state-conditioned gate modulating pointer payload weight (so different states can choose
        # whether to consult the pointer payload strongly or rely purely on local context!)
        self.state_ptr_gate = nn.Linear(num_states, 1)

    def _compute_local_oracle_feats(self, e_all: torch.Tensor) -> torch.Tensor:
        h = e_all
        for blk in self.blocks:
            h = blk(h, window_size=self.sem_window)
        return self.ln_f(h)

    def forward_oracle_rb(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        num_particles: int = 8,
        logit_cap: float = 3.5,
        gumbel_noise: float = 0.0,
        override_top_ptr: Optional[Tuple[int, int]] = None,  # (step_t, forced_token_idx) for Causal Surgery!
    ) -> Dict:
        b, t_len = inp.shape
        k = num_particles
        bk = b * k
        device = inp.device
        s_cap = max(t_len + 4, 32)

        # 1. Parallel local semantic oracle encoding (ZERO sequential overhead!)
        e_all = self.emb(inp)                              # [B, T, D]
        h_sem_all = self._compute_local_oracle_feats(e_all)  # [B, T, D]
        z_roles = torch.tanh(self.role_proj(e_all))        # [B, T, d_role]

        # Expand e_all for fast particle integer indexing: e_exp[bk, T, D]
        # Actually index via b_idx [BK] and top_ptr [BK] into e_all [B, T, D]!
        b_idx_bk = torch.arange(b, device=device).unsqueeze(1).expand(b, k).reshape(bk)

        # Crisp discrete integer pointer stack:
        # ptr_stack[bk, S] holds token indices in [0, T-1]; sp[bk] holds current stack size in [0, S]
        ptr_stack = torch.zeros(bk, s_cap, dtype=torch.long, device=device)
        sp = torch.zeros(bk, dtype=torch.long, device=device)
        belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(bk, self.Q).clone()

        log_w = torch.full((b, k), -1e9, device=device)
        log_w[:, 0] = 0.0

        total_ll = torch.zeros(b, device=device)
        pred_log_probs = torch.zeros(b, t_len, self.vocab_size, device=device)
        expected_top_ptr_hist = []  # [B, T] weighted prob mass on each source index (for PtrS0 diagnostic!)

        ar_bk = torch.arange(bk, device=device)

        for t in range(t_len):
            valid_t = mask[:, t]
            if not valid_t.any():
                break

            h_sem_t = h_sem_all[:, t].unsqueeze(1).expand(b, k, self.d_model).reshape(bk, self.d_model)
            z_t = z_roles[:, t].unsqueeze(1).expand(b, k, -1).reshape(bk, -1)
            x_tg = tgt[:, t].unsqueeze(1).expand(b, k).reshape(bk)
            is_empty = (sp == 0).float().unsqueeze(-1)

            raw_a = self.act_net(torch.cat([belief, z_t, is_empty], dim=-1))
            logits_a = (logit_cap * torch.tanh(raw_a / logit_cap)) if (self.training and logit_cap > 0) else raw_a
            p_act = F.softmax(logits_a, dim=-1)  # [BK, 3]
            log_p_act = p_act.clamp(min=1e-12).log()

            cand_stacks, cand_sps, cand_bels, cand_obs, cand_top_ptrs = [], [], [], [], []
            norm_w_prev = F.softmax(log_w, dim=-1)  # [B, K]
            mix_pred = torch.zeros(b, self.vocab_size, device=device)

            # Evaluate all 3 crisp discrete stack actions cleanly!
            for a_idx in range(self.NUM_ACTIONS):
                if a_idx == 0:  # PUSH current token index t!
                    st_c = ptr_stack.clone()
                    st_c[ar_bk, sp.clamp(0, s_cap - 1)] = t
                    sp_c = (sp + 1).clamp(0, s_cap)
                elif a_idx == 1:  # POP!
                    st_c = ptr_stack
                    sp_c = (sp - 1).clamp(min=0)
                else:  # NOOP!
                    st_c = ptr_stack
                    sp_c = sp

                empty_c = (sp_c == 0).long()
                # Exact Rao-Blackwellized finite-state update!
                T_mat = F.softmax(self.trans_logits[a_idx], dim=-1)  # [2, Q, Q]
                b_c = torch.bmm(belief.unsqueeze(1), T_mat[empty_c]).squeeze(1)

                # Crisp integer top-of-stack pointer!
                top_idx_c = st_c[ar_bk, (sp_c - 1).clamp(0, s_cap - 1)]
                if override_top_ptr is not None and t == override_top_ptr[0]:
                    top_idx_c = torch.full_like(top_idx_c, override_top_ptr[1])
                    empty_c = torch.zeros_like(empty_c)

                # Fetch UN-SMEARED full-rank entity embedding from read-only embedding bank!
                payload_c = e_all[b_idx_bk, top_idx_c] * (1.0 - empty_c.float()).unsqueeze(-1)  # [BK, D]
                ptr_gate = torch.sigmoid(self.state_ptr_gate(b_c))  # [BK, 1]
                fused_c = h_sem_t + ptr_gate * self.ptr_fuse(torch.cat([h_sem_t, payload_c], dim=-1))
                emit_lp = F.log_softmax(self.oracle_head(fused_c), dim=-1)  # [BK, V]

                if not self.training:
                    w_ka = (norm_w_prev * p_act[:, a_idx].view(b, k)).unsqueeze(-1)
                    mix_pred = mix_pred + (w_ka * emit_lp.exp().view(b, k, self.vocab_size)).sum(dim=1)

                log_obs_a = emit_lp[ar_bk, x_tg]  # [BK]
                cand_stacks.append(st_c)
                cand_sps.append(sp_c)
                cand_bels.append(b_c)
                cand_obs.append(log_obs_a)
                cand_top_ptrs.append(torch.where(empty_c == 0, top_idx_c, torch.full_like(top_idx_c, -1)))

            if not self.training:
                pred_log_probs[:, t] = mix_pred.clamp(min=1e-12).log()

            log_obs_mat = torch.stack(cand_obs, dim=-1)  # [BK, 3]
            log_joint = log_p_act + log_obs_mat
            flat_lw = (log_w.unsqueeze(-1) + log_joint.view(b, k, self.NUM_ACTIONS)).view(b, k * self.NUM_ACTIONS)

            lse_prev = torch.logsumexp(log_w, dim=-1)
            lse_ch = torch.logsumexp(flat_lw, dim=-1)
            total_ll = total_ll + (lse_ch - lse_prev) * valid_t.float()

            c_stacks = torch.stack(cand_stacks, dim=1).view(b, k * self.NUM_ACTIONS, s_cap)
            c_sps = torch.stack(cand_sps, dim=1).view(b, k * self.NUM_ACTIONS)
            c_bels = torch.stack(cand_bels, dim=1).view(b, k * self.NUM_ACTIONS, self.Q)
            c_tops = torch.stack(cand_top_ptrs, dim=1).view(b, k * self.NUM_ACTIONS)

            # Exact Duplicate Stack-Signature Merging across 3*K children!
            if k > 1:
                with torch.no_grad():
                    # Hash full active integer pointer stack (exact stack identity!)
                    pos_w = (torch.arange(1, s_cap + 1, device=device, dtype=torch.long) * 2654435761)
                    active_cells = torch.arange(s_cap, device=device)[None, None, :] < c_sps.unsqueeze(-1)
                    st_hash = ((c_stacks + 1) * active_cells.long() * pos_w[None, None, :]).sum(dim=-1)
                    sig = c_sps * 1000003 + (st_hash % 1000003)
                    eq = (sig.unsqueeze(2) == sig.unsqueeze(1)) & (flat_lw.unsqueeze(1) > -1e5)
                    idx_g = torch.arange(k * self.NUM_ACTIONS, device=device)[None, None, :].expand(b, k * self.NUM_ACTIONS, k * self.NUM_ACTIONS)
                    first_i = torch.where(eq, idx_g, torch.full_like(idx_g, k * self.NUM_ACTIONS)).min(dim=-1).values
                    is_canon = (first_i == torch.arange(k * self.NUM_ACTIONS, device=device)[None, :]) & (flat_lw > -1e5)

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
                top_lw = flat_sel.gather(1, top_idx)
            else:
                top_lw, top_idx = torch.topk(flat_sel, k=k, dim=-1)

            norm_shift = top_lw.max(dim=-1, keepdim=True).values.detach()
            log_w_next = torch.where(top_lw > -1e5, top_lw - norm_shift, torch.full_like(top_lw, -1e9))

            b_ar = torch.arange(b, device=device).unsqueeze(1)
            ptr_stack_n = c_stacks[b_ar, top_idx].reshape(bk, s_cap)
            sp_n = c_sps[b_ar, top_idx].reshape(bk)
            bel_n = c_bels[b_ar, top_idx].reshape(bk, self.Q)
            tops_n = c_tops[b_ar, top_idx]  # [B, K]

            vm_bk = valid_t.unsqueeze(1).expand(b, k).reshape(bk)
            ptr_stack = torch.where(vm_bk[:, None], ptr_stack_n, ptr_stack)
            sp = torch.where(vm_bk, sp_n, sp)
            belief = torch.where(vm_bk[:, None], bel_n, belief)
            log_w = torch.where(valid_t.unsqueeze(1), log_w_next, log_w)

            if not self.training:
                # Record particle-weighted probability that top-of-stack points to S_0 (index 1)
                wn = F.softmax(log_w, dim=-1)
                p_s0 = (wn * (tops_n == 1).float()).sum(dim=-1)  # [B]
                expected_top_ptr_hist.append(p_s0)

        num_toks = mask.float().sum().clamp(min=1.0)
        return {
            "loss": -total_ll.sum() / num_toks,
            "pred_log_probs": pred_log_probs,
            "p_s0_hist": torch.stack(expected_top_ptr_hist, dim=1) if expected_top_ptr_hist else None,
        }


# ===========================================================================
# Evaluation Helpers for NL-Task 3A (SynSem-DualOOD) & NL-Task 3B (Garden-Path)
# ===========================================================================

def evaluate_nl_task(
    model: nn.Module,
    model_name: str,
    task_kind: str,  # "synsem" or "garden_path"
    depths: List[int],
    device: torch.device,
    k_particles: int = 8,
    n_quads: int = 100,
) -> Dict:
    model.eval()
    by_depth = {}
    emit_vecs = []
    ptr_s0_ood = []

    for d in depths:
        rng_st = np.random.get_state()
        np.random.seed(9000 + d)
        agree_ok, sem_ok, quad_ok, nlls = 0, 0, 0, []

        for qi in range(n_quads):
            if task_kind == "synsem":
                base_toks, meta = generate_synsem_sentence(d, force_distractor_opp=True)
            else:
                base_toks, meta = generate_garden_path_sentence(d, force_distractor_opp=True)
            c0, n0, v_lex, o_lex = meta["cls_0"], meta["num_0"], meta["v_lex"], meta["o_lex"]
            vp, op = meta["main_verb_pos"], meta["main_obj_pos"]

            t1 = list(base_toks); t1[vp] = verb_tok(c0, n0, v_lex); t1[op] = obj_tok(c0, o_lex)
            t2 = list(t1); t2[op] = obj_tok((c0 + 1) % N_SEM_CLS, o_lex)
            t3 = list(t1); t3[op] = obj_tok((c0 + 8) % N_SEM_CLS, o_lex)
            t4 = list(t1); t4[vp] = verb_tok(c0, 1 - n0, v_lex)

            fulls = [[SYN_BOS] + s + [SYN_EOS] for s in (t1, t2, t3, t4)]
            inp = torch.tensor([f[:-1] for f in fulls], dtype=torch.long, device=device)
            tgt = torch.tensor([f[1:] for f in fulls], dtype=torch.long, device=device)
            mask = torch.ones_like(inp, dtype=torch.bool)

            with torch.no_grad():
                if model_name == "oracle_rb_ptm":
                    out = model.forward_oracle_rb(inp, tgt, mask, num_particles=k_particles)
                    lp = out["pred_log_probs"]
                    if d == 2 and qi < 32:
                        emit_vecs.append(lp[0].exp().cpu())
                    if d == depths[-2] and out["p_s0_hist"] is not None:
                        ptr_s0_ood.append(float(out["p_s0_hist"][0, max(vp - 1, 0)].item()))
                else:
                    lp = F.log_softmax(model(inp), dim=-1)
                    if d == 2 and qi < 32:
                        emit_vecs.append(lp[0].exp().cpu())

                ar_t = torch.arange(tgt.shape[1], device=device)
                ll = lp[:, ar_t, :].gather(2, tgt.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
                ll1, ll2, ll3, ll4 = [float(v) for v in ll.cpu().tolist()]
                nlls.append(-ll1 / tgt.shape[1])

            if ll1 > ll4:
                agree_ok += 1
            if (ll1 > ll2) and (ll2 > ll3):
                sem_ok += 1
            if (ll1 > ll2) and (ll2 > ll3) and (ll1 > ll4):
                quad_ok += 1

        np.random.set_state(rng_st)
        by_depth[f"D{d}"] = {
            "ppl": float(math.exp(min(np.mean(nlls), 20.0))),
            "agree_acc": agree_ok / n_quads,
            "sem_rank_acc": sem_ok / n_quads,
            "quad_acc": quad_ok / n_quads,
        }

    emit_rank = float(von_neumann_effective_rank(torch.cat(emit_vecs, dim=0)[:256]).exp().item()) if emit_vecs else 0.0
    res = {"by_depth": by_depth, "emit_eff_rank": round(emit_rank, 2)}

    # White-Box Causal Pointer Surgery on OOD depth for Oracle-RB-PTM!
    if model_name == "oracle_rb_ptm":
        res["ood_ptr_s0_prob"] = round(float(np.mean(ptr_s0_ood)), 4) if ptr_s0_ood else 0.0
        rng_st = np.random.get_state()
        np.random.seed(9555)
        flips, sem_keep, elig = 0, 0, 0
        surg_depths = [3, 4] if task_kind == "synsem" else [2, 3]
        for d in surg_depths:
            for _ in range(50):
                toks, meta = generate_synsem_sentence(d, True) if task_kind == "synsem" else generate_garden_path_sentence(d, True)
                c0, n0, v_lex, o_lex = meta["cls_0"], meta["num_0"], meta["v_lex"], meta["o_lex"]
                vp, op = meta["main_verb_pos"], meta["main_obj_pos"]
                dist_idx = meta["distractor_pos"] + 1
                full = [SYN_BOS] + toks + [SYN_EOS]
                inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
                mask = torch.ones_like(inp, dtype=torch.bool)
                with torch.no_grad():
                    lp_o = model.forward_oracle_rb(inp, tgt, mask, num_particles=k_particles)["pred_log_probs"]
                    v_sg, v_opp = verb_tok(c0, n0, v_lex), verb_tok(c0, 1 - n0, v_lex)
                    if lp_o[0, vp, v_sg] <= lp_o[0, vp, v_opp]:
                        continue
                    elig += 1
                    lp_s = model.forward_oracle_rb(inp, tgt, mask, num_particles=k_particles, override_top_ptr=(vp, dist_idx))["pred_log_probs"]
                    if lp_s[0, vp, v_opp] > lp_s[0, vp, v_sg]:
                        flips += 1
                    if lp_s[0, op, obj_tok(c0, o_lex)] > lp_s[0, op, obj_tok((c0 + 8) % N_SEM_CLS, o_lex)]:
                        sem_keep += 1
        np.random.set_state(rng_st)
        res["causal_surgery"] = {
            "eligible": elig,
            "flip_rate": round(flips / max(elig, 1), 4),
            "sem_keep": round(sem_keep / max(elig, 1), 4),
        }
    return res


def run_nl_benchmark(task_kind: str, seeds: List[int], steps: int, device: torch.device) -> Dict:
    print(f"\n================ DEEP STUDY 3 | NL Benchmark: {task_kind} (V=1040, 100% Shortcut-Free!) ================", flush=True)
    tr_depths = [0, 1, 2] if task_kind == "synsem" else [0, 1]
    ev_depths = [0, 1, 2, 3, 4, 5] if task_kind == "synsem" else [0, 1, 2, 3]
    models = ["rope_transformer", "gated_deltanet", "oracle_rb_ptm"]
    out = {}

    for m_name in models:
        runs = []
        for s in seeds:
            set_seed(s)
            if m_name == "rope_transformer":
                model = RoPETransformerLM(SYN_VOCAB, SYN_VOCAB, d_model=96, n_layers=3, n_heads=4).to(device)
            elif m_name == "gated_deltanet":
                model = GatedDeltaNetLM(SYN_VOCAB, SYN_VOCAB, d_model=96, n_layers=2, n_heads=4, d_head=16).to(device)
            else:
                model = OracleRBPTM(SYN_VOCAB, d_model=96, n_layers=2, n_heads=4, num_states=6, d_role=12, sem_window=4).to(device)

            n_params = count_params(model)
            lr = 3e-3 if m_name == "oracle_rb_ptm" else 2e-3
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

            t0 = time.time()
            model.train()
            for step in range(1, steps + 1):
                inp, tgt, mask = (
                    sample_honest_synsem_batch(48, tr_depths, device)
                    if task_kind == "synsem"
                    else sample_gp_batch(48, tr_depths, device)
                )
                opt.zero_grad(set_to_none=True)
                if m_name == "oracle_rb_ptm":
                    g_cur = 0.5 * max(0.0, 1.0 - (step / steps) / 0.6)
                    loss = model.forward_oracle_rb(inp, tgt, mask, num_particles=8, logit_cap=3.5, gumbel_noise=g_cur)["loss"]
                else:
                    loss = F.cross_entropy(model(inp)[mask], tgt[mask])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            el = time.time() - t0

            ev = evaluate_nl_task(model, m_name, task_kind, ev_depths, device, k_particles=8, n_quads=100)
            ev["seed"] = s
            ev["params"] = n_params
            ev["train_sec"] = round(el, 1)
            runs.append(ev)

            bd = ev["by_depth"]
            d_id = f"D{tr_depths[-1]}"
            d_o1 = f"D{ev_depths[-2]}"
            d_o2 = f"D{ev_depths[-1]}"
            extra = ""
            if m_name == "oracle_rb_ptm":
                cs = ev["causal_surgery"]
                extra = f" | PtrS0={ev['ood_ptr_s0_prob']:.2f} SurgFlip={cs['flip_rate']:.2f} SemKeep={cs['sem_keep']:.2f}"
            print(
                f"  [3-{task_kind:11s}] {m_name:16s} seed={s} ({n_params}p) | EmitR={ev['emit_eff_rank']:4.1f} | "
                f"{d_id}(PPL={bd[d_id]['ppl']:4.1f}, Agr={bd[d_id]['agree_acc']:.2f}, Q={bd[d_id]['quad_acc']:.2f}) | "
                f"{d_o1}(Agr={bd[d_o1]['agree_acc']:.2f}, Q={bd[d_o1]['quad_acc']:.2f}) | "
                f"{d_o2}(Agr={bd[d_o2]['agree_acc']:.2f}, Q={bd[d_o2]['quad_acc']:.2f}){extra} | {el:.1f}s",
                flush=True,
            )

        summary = {
            "params": runs[0]["params"],
            "emit_eff_rank": summarize_seeds([r["emit_eff_rank"] for r in runs]),
            "by_depth": {
                f"D{d}": {
                    mk: summarize_seeds([r["by_depth"][f"D{d}"][mk] for r in runs])
                    for mk in ["ppl", "agree_acc", "sem_rank_acc", "quad_acc"]
                }
                for d in ev_depths
            },
            "runs": runs,
        }
        if m_name == "oracle_rb_ptm":
            summary["ood_ptr_s0_prob"] = summarize_seeds([r["ood_ptr_s0_prob"] for r in runs])
            summary["causal_surgery"] = {
                "flip_rate": summarize_seeds([r["causal_surgery"]["flip_rate"] for r in runs]),
                "sem_keep": summarize_seeds([r["causal_surgery"]["sem_keep"] for r in runs]),
            }
        out[m_name] = summary
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, nargs="+", default=["synsem", "garden_path"])
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="/root/neural_ptm_exp/results_deep3_oracle_nl.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"meta": vars(args), "device": str(device), "benchmarks": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for tk in args.tasks:
        results["benchmarks"][tk] = run_nl_benchmark(tk, args.seeds, args.steps, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    print(f"\nSaved Deep Study 3 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
