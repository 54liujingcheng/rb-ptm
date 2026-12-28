"""
A100 EXPERIMENT 5B (Phase 5 — TapeKV 2.0 Token-Level Syntactic & Language Modeling Suite):
  Upgrades Token-Level `TapeKV 1.0` (`KV-Ptr`) -> `TapeKV 2.0`:
    1. Contextual Mid-Layer Observations (`LayerNorm(h_mid)` from frozen bottom layers — ZERO extra forward pass!)
       instead of shallow 2-gram `embed_tokens`.
    2. `Identity-NOOP` Finite-State Automaton (`T_NOOP == I_{|Q|}`, learned `T_PUSH` / `T_POP`):
       mathematically eliminates state drift across arbitrarily many intervening distractors (`D=3,4,5+`)!
    3. Clean Controlled Comparison on BOTH Frozen `Qwen2.5-3B` (3.09B) & `Meta-Llama-3.1-8B` (8.03B) (3 seeds):
         - `tapekv2_sva_only`: Exact same 320 synthetic D<=2 sentences as 1.0 (100% pure architecture ablation!)
         - `tapekv2_sva_wt`  : 320 SVA + 32 short L=32 WikiText-val prose snippets (zero test leakage; tests WikiText PPL recovery!)
       Evaluated against `Full-Attn`, `SWA-W4`, `SWA-W8` (equal KV=9), `H2O-9`, `SnapKV-9`, and `TapeKV 1.0`
       on ALL 6 Official `BLiMP` tasks (1,800 zero-shot pairs), Unseen Adversarial `SVA (D=0..5)`,
       Official `WikiText-103` Test PPL, + White-Box 8B Finite-State Automaton Extraction!
"""

import argparse
import gzip
import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import count_params, set_seed, summarize_seeds
from exp_a100_1a_modern_llm_kvptr import (
    extract_top_h_causal_slots,
    forward_frozen_bottom,
    forward_frozen_top_batched,
    make_english_pair,
    score_seq_with_dynamic_slots,
)
from exp_a100_4b_blimp6_equal_kv_whitebox import BLIMP_ALL_6


@torch.no_grad()
def precompute_mid_slot_table(model, ids: List[int], sink: int, window: int, top_layers: int, device: torch.device):
    """Precomputes exact frozen LLM log_obs[T, T+1] AND contextual mid-layer hidden states `h_mid[T, D]`."""
    inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor(ids[1:], dtype=torch.long, device=device)
    t_len = inp.shape[1]
    _, h_mid, pos_emb, m_swa = forward_frozen_bottom(model, inp, sink, window, top_layers)

    n_cands = t_len + 1
    masks = m_swa.expand(n_cands, 1, t_len, t_len).clone()
    for p in range(t_len):
        masks[p + 1, 0, p:, p] = 0.0

    hx = forward_frozen_top_batched(model, h_mid, pos_emb, masks, top_layers, chunk_size=32)
    ar_t = torch.arange(t_len, device=device)
    log_obs = torch.empty((t_len, n_cands), dtype=torch.float32, device=device)
    for s0 in range(0, n_cands, 16):
        s1 = min(n_cands, s0 + 16)
        lg = model.lm_head(hx[s0:s1]).float()
        lp = F.log_softmax(lg, dim=-1)
        log_obs[:, s0:s1] = lp[:, ar_t, tgt].transpose(0, 1)
    return h_mid[0].float().detach(), log_obs.detach()


class TapeKV2TokenController(nn.Module):
    """
    TapeKV 2.0 Token-Level Discrete Beam-FIVO Pointer-Stack Automaton:
      - Contextual `LayerNorm(h_mid)` observation (zero extra LLM forward passes!)
      - Identity-NOOP Finite-State Transition (`T_NOOP == I_Q`, exact invariance to distractor length!)
    """

    NUM_ACTIONS = 3  # 0: PUSH t, 1: POP, 2: NOOP

    def __init__(self, d_llm: int, num_states: int = 6, d_role: int = 16, identity_noop: bool = True):
        super().__init__()
        self.d_llm = d_llm
        self.Q = num_states
        self.d_role = d_role
        self.identity_noop = identity_noop

        self.role_proj = nn.Linear(d_llm, d_role)
        self.act_net = nn.Sequential(
            nn.Linear(num_states + 2 * d_role + 1, 48),
            nn.GELU(),
            nn.Linear(48, self.NUM_ACTIONS),
        )
        # Only PUSH (0) and POP (1) transitions are learned when `identity_noop=True`; NOOP (2) is strictly I_Q!
        self.trans_logits = nn.Parameter(torch.randn(self.NUM_ACTIONS, 2, num_states, num_states) * 0.15)
        with torch.no_grad():
            self.trans_logits.add_(torch.eye(num_states)[None, None, :, :] * 1.5)
        self.register_buffer("eye_q", torch.eye(num_states))
        self.init_belief_logits = nn.Parameter(torch.tensor([3.0] + [0.0] * (num_states - 1)))

    def forward_sequence(
        self,
        h_mid: torch.Tensor,          # [T, D] fp32
        log_obs: torch.Tensor = None, # [T, T+1] fp32 or None
        num_particles: int = 12,
        gumbel_noise: float = 0.0,
    ) -> Dict:
        t_len = h_mid.shape[0]
        k = num_particles
        device = h_mid.device
        s_cap = max(t_len + 4, 48)

        h_ln = F.layer_norm(h_mid, (self.d_llm,))
        z_roles = torch.tanh(self.role_proj(h_ln))
        z_prev = torch.cat([torch.zeros(1, self.d_role, device=device), z_roles[:-1]], dim=0)
        z_ctrl = torch.cat([z_prev, z_roles], dim=-1)

        ptr_stack = torch.zeros(k, s_cap, dtype=torch.long, device=device)
        sp = torch.zeros(k, dtype=torch.long, device=device)
        belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(k, self.Q).clone()
        log_w = torch.full((k,), -1e9, device=device)
        log_w[0] = 0.0

        total_ll = torch.zeros((), device=device)
        ar_k = torch.arange(k, device=device)
        k3 = k * self.NUM_ACTIONS
        ar_k3 = torch.arange(k3, device=device)
        idx_g = ar_k3[None, :].expand(k3, k3)
        pos_w = torch.arange(1, s_cap + 1, device=device, dtype=torch.long) * 2654435761
        ptr_prior_hist = []

        for t in range(t_len):
            z_t = z_ctrl[t].unsqueeze(0).expand(k, -1)
            is_empty_b = (sp == 0)
            is_empty = is_empty_b.float().unsqueeze(-1)

            raw_a = self.act_net(torch.cat([belief, z_t, is_empty], dim=-1))
            logits_a = (3.5 * torch.tanh(raw_a / 3.5)) if self.training else raw_a
            logits_a = logits_a.clone()
            logits_a[:, 1] = torch.where(is_empty_b, torch.full_like(logits_a[:, 1], -1e9), logits_a[:, 1])
            log_p_act = F.log_softmax(logits_a, dim=-1)

            cand_stacks, cand_sps, cand_bels, cand_obs, cand_cols = [], [], [], [], []
            for a_idx in range(self.NUM_ACTIONS):
                if a_idx == 0:
                    st_c = ptr_stack.clone()
                    st_c[ar_k, sp.clamp(0, s_cap - 1)] = t
                    sp_c = (sp + 1).clamp(0, s_cap)
                elif a_idx == 1:
                    st_c = ptr_stack
                    sp_c = (sp - 1).clamp(min=0)
                else:
                    st_c = ptr_stack
                    sp_c = sp

                empty_c = (sp_c == 0).long()
                if self.identity_noop and a_idx == 2:
                    # STRICT IDENTITY-NOOP: Skipping irrelevant tokens NEVER drifts control state!
                    b_c = belief
                else:
                    t_mat = F.softmax(self.trans_logits[a_idx], dim=-1)  # [2, Q, Q]
                    b_c = torch.bmm(belief.unsqueeze(1), t_mat[empty_c]).squeeze(1)

                top_idx_pos = st_c[ar_k, (sp_c - 1).clamp(0, s_cap - 1)]
                col = torch.where(sp_c > 0, top_idx_pos + 1, torch.zeros_like(top_idx_pos))
                cand_stacks.append(st_c); cand_sps.append(sp_c); cand_bels.append(b_c); cand_cols.append(col)
                if log_obs is not None:
                    cand_obs.append(log_obs[t, col])

            prior_lw = (log_w.unsqueeze(-1) + log_p_act).reshape(k3)
            cols_flat = torch.stack(cand_cols, dim=-1).reshape(k3)
            if log_obs is None:
                pw = F.softmax(prior_lw, dim=-1)
                ptr_prior_hist.append((cols_flat.detach(), pw.detach()))
                flat_lw = prior_lw
            else:
                obs_flat = torch.stack(cand_obs, dim=-1).reshape(k3)
                flat_lw = prior_lw + obs_flat
                step_ll = torch.logsumexp(flat_lw, dim=-1) - torch.logsumexp(log_w, dim=-1)
                total_ll = total_ll + step_ll

            st_all = torch.stack(cand_stacks, dim=1).reshape(k3, s_cap)
            sp_all = torch.stack(cand_sps, dim=1).reshape(k3)
            bel_all = torch.stack(cand_bels, dim=1).reshape(k3, self.Q)

            active = torch.arange(s_cap, device=device)[None, :] < sp_all[:, None]
            sig = sp_all * 1000003 + (((st_all + 1) * active.long() * pos_w[None, :]).sum(dim=-1) % 1000003)
            eq = (sig.unsqueeze(1) == sig.unsqueeze(0)) & (flat_lw.unsqueeze(0) > -1e5)
            first_i = torch.where(eq, idx_g, torch.full_like(idx_g, k3)).min(dim=-1).values
            is_can = (first_i == ar_k3) & (flat_lw > -1e5)
            cm = eq & is_can.unsqueeze(1)
            lwm = torch.where(cm, flat_lw.unsqueeze(0).expand_as(cm), torch.full_like(cm, -1e9, dtype=flat_lw.dtype))
            mlw = torch.where(is_can, torch.logsumexp(lwm, dim=-1), torch.full_like(flat_lw, -1e9))
            mw = F.softmax(lwm, dim=-1) * cm.float()
            bel_all = torch.matmul(mw, bel_all)

            rank_sc = mlw
            if self.training and gumbel_noise > 0.0:
                u = torch.rand_like(mlw).clamp(1e-6, 1.0 - 1e-6)
                rank_sc = mlw + gumbel_noise * (-torch.log(-torch.log(u)))
            top_idx = torch.topk(rank_sc, k=k).indices
            top_lw = mlw[top_idx]
            ns = top_lw.max()
            log_w = torch.where(top_lw > -1e5, top_lw - ns, torch.full_like(top_lw, -1e9))
            ptr_stack = st_all[top_idx]; sp = sp_all[top_idx]; belief = bel_all[top_idx]

        return {"loss": -total_ll / max(t_len, 1), "ptr_prior_hist": ptr_prior_hist}


@torch.no_grad()
def extract_whitebox_tapekv2(model, tok, ctrl: TapeKV2TokenController, bos: List[int], sink: int, window: int, top_layers: int, device: torch.device) -> Dict:
    ctrl.eval()

    def trace_ids(ids: List[int]):
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        _, h_mid, _, _ = forward_frozen_bottom(model, inp, sink, window, top_layers)
        hm = h_mid[0].float()
        t_len = hm.shape[0]
        k = 12
        s_cap = max(t_len + 4, 48)
        z_roles = torch.tanh(ctrl.role_proj(F.layer_norm(hm, (ctrl.d_llm,))))
        z_prev = torch.cat([torch.zeros(1, ctrl.d_role, device=device), z_roles[:-1]], dim=0)
        z_ctrl = torch.cat([z_prev, z_roles], dim=-1)

        ptr_stack = torch.zeros(k, s_cap, dtype=torch.long, device=device)
        sp = torch.zeros(k, dtype=torch.long, device=device)
        belief = F.softmax(ctrl.init_belief_logits, dim=-1).unsqueeze(0).expand(k, ctrl.Q).clone()
        log_w = torch.full((k,), -1e9, device=device); log_w[0] = 0.0
        ar_k = torch.arange(k, device=device)
        pos_w = torch.arange(1, s_cap + 1, dtype=torch.long, device=device) * 2654435761
        k3 = k * 3
        ar_k3 = torch.arange(k3, device=device)
        idx_g = ar_k3[None, :].expand(k3, k3)

        steps_log = []
        for t in range(t_len):
            nw = F.softmax(log_w, dim=-1)
            z_t = z_ctrl[t].unsqueeze(0).expand(k, -1)
            is_empty = (sp == 0)
            la = ctrl.act_net(torch.cat([belief, z_t, is_empty.float().unsqueeze(-1)], dim=-1)).clone()
            la[:, 1] = torch.where(is_empty, torch.full_like(la[:, 1], -1e9), la[:, 1])
            p_act = F.softmax(la, dim=-1)
            log_p_act = F.log_softmax(la, dim=-1)
            mean_p_act = (nw.unsqueeze(-1) * p_act).sum(dim=0).cpu().tolist()
            mean_bel = (nw.unsqueeze(-1) * belief).sum(dim=0).cpu().tolist()
            steps_log.append({
                "p_push": round(mean_p_act[0], 4),
                "p_pop": round(mean_p_act[1], 4),
                "p_noop": round(mean_p_act[2], 4),
                "belief": [round(x, 4) for x in mean_bel],
            })
            c_st, c_sp, c_bel = [], [], []
            for a_idx in range(3):
                if a_idx == 0:
                    st_c = ptr_stack.clone(); st_c[ar_k, sp.clamp(0, s_cap - 1)] = t; sp_c = (sp + 1).clamp(0, s_cap)
                elif a_idx == 1:
                    st_c = ptr_stack; sp_c = (sp - 1).clamp(min=0)
                else:
                    st_c = ptr_stack; sp_c = sp
                if ctrl.identity_noop and a_idx == 2:
                    b_c = belief
                else:
                    T_m = F.softmax(ctrl.trans_logits[a_idx], dim=-1)
                    b_c = torch.bmm(belief.unsqueeze(1), T_m[(sp_c == 0).long()]).squeeze(1)
                c_st.append(st_c); c_sp.append(sp_c); c_bel.append(b_c)
            flat_lw = (log_w.unsqueeze(-1) + log_p_act).reshape(k3)
            st_all = torch.stack(c_st, dim=1).reshape(k3, s_cap)
            sp_all = torch.stack(c_sp, dim=1).reshape(k3)
            bel_all = torch.stack(c_bel, dim=1).reshape(k3, ctrl.Q)
            active = torch.arange(s_cap, device=device)[None, :] < sp_all[:, None]
            sig = sp_all * 1000003 + (((st_all + 1) * active.long() * pos_w[None, :]).sum(dim=-1) % 1000003)
            eq = (sig.unsqueeze(1) == sig.unsqueeze(0)) & (flat_lw.unsqueeze(0) > -1e5)
            first_i = torch.where(eq, idx_g, torch.full_like(idx_g, k3)).min(dim=-1).values
            is_can = (first_i == ar_k3) & (flat_lw > -1e5)
            cm = eq & is_can.unsqueeze(1)
            lwm = torch.where(cm, flat_lw.unsqueeze(0).expand_as(cm), torch.full_like(cm, -1e9, dtype=flat_lw.dtype))
            mlw = torch.where(is_can, torch.logsumexp(lwm, dim=-1), torch.full_like(flat_lw, -1e9))
            mw = F.softmax(lwm, dim=-1) * cm.float()
            bel_all = torch.matmul(mw, bel_all)
            top_lw, top_idx = torch.topk(mlw, k=k)
            ns = top_lw.max()
            log_w = torch.where(top_lw > -1e5, top_lw - ns, torch.full_like(top_lw, -1e9))
            ptr_stack = st_all[top_idx]; sp = sp_all[top_idx]; belief = bel_all[top_idx]
        return steps_log

    rng = np.random.RandomState(8004)
    role_buckets = {r: [] for r in ["BOS", "Det_Init", "Head_Subj", "Prep", "Det_PP", "Distractor_Noun", "Main_Verb"]}
    for _ in range(120):
        pref, vg, _, _ = make_english_pair(rng, 4, split="test", adversarial=True)
        words = pref.split(" ") + [vg.strip()]
        ids = list(bos)
        roles = ["BOS"] * len(bos)
        for wi, w in enumerate(words):
            seg = tok.encode(w if wi == 0 else (" " + w), add_special_tokens=False)
            if wi == 0: rl = "Det_Init"
            elif wi == 1: rl = "Head_Subj"
            elif wi == len(words) - 1: rl = "Main_Verb"
            else:
                rem = (wi - 2) % 3
                rl = ["Prep", "Det_PP", "Distractor_Noun"][rem] if wi < 2 + 12 else "Adverb"
            ids.extend(seg); roles.extend([rl] * len(seg))
        for st, rl in zip(trace_ids(ids), roles):
            if rl in role_buckets:
                role_buckets[rl].append(st)

    summary = {}
    for rl, lst in role_buckets.items():
        if not lst: continue
        bm = np.array([x["belief"] for x in lst])
        summary[rl] = {
            "count": len(lst),
            "p_push": round(float(np.mean([x["p_push"] for x in lst])), 4),
            "p_pop": round(float(np.mean([x["p_pop"] for x in lst])), 4),
            "p_noop": round(float(np.mean([x["p_noop"] for x in lst])), 4),
            "dominant_state": int(np.argmax(bm.mean(axis=0))),
            "mean_belief": [round(float(x), 4) for x in bm.mean(axis=0)],
        }
    return summary


def run_exp5b_for_llm(
    model_label: str,
    model_path: str,
    top_layers: int,
    n_train: int,
    n_wt_train: int,
    epochs: int,
    n_blimp: int,
    n_wt_chunks: int,
    seeds: List[int],
    device: torch.device,
) -> Dict:
    print(f"\n==================== EXP 5B (TapeKV 2.0: h_mid + Identity-NOOP on BLiMP-6 / SVA / WT103): {model_label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    d_llm = mdl.config.hidden_size
    n_total = sum(p.numel() for p in mdl.parameters())
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    sink, window = 1, 4  # Equal KV=9 with H=4 (1 + 4 + 4 = 9)

    blimp_data = {}
    for bt in BLIMP_ALL_6:
        rows = [json.loads(x) for x in open(f"/root/rbptm_a100/data/blimp/{bt}.jsonl")][:n_blimp]
        blimp_data[bt] = [(bos + tok.encode(r["sentence_good"], add_special_tokens=False), bos + tok.encode(r["sentence_bad"], add_special_tokens=False)) for r in rows]

    wt_val_docs = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/val/val.jsonl.gz", "rt")]
    wt_val_all = tok.encode("\n\n".join(wt_val_docs[:20]), add_special_tokens=False)
    wt_test_docs = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/test/test.jsonl.gz", "rt")]
    wt_test_all = tok.encode("\n\n".join(wt_test_docs[:25]), add_special_tokens=False)
    wt_chunks = [bos + wt_test_all[i * 128 : (i + 1) * 128] for i in range(n_wt_chunks)]

    sva_sets = {}
    for d in range(6):
        rng_ev = np.random.RandomState(8000 + d)
        items = []
        for _ in range(120):
            pref, vg, vb, _ = make_english_pair(rng_ev, d, split="test", adversarial=(d > 0))
            items.append((bos + tok.encode(pref, add_special_tokens=False), tok.encode(vg, add_special_tokens=False), tok.encode(vb, add_special_tokens=False)))
        sva_sets[f"D{d}"] = items

    # Precompute SVA training tables (exact same 320 sentences as 1.0!) + 32 short WikiText-val prose snippets
    t0 = time.time()
    rng_tr = np.random.RandomState(2026)
    tr_sva = []
    for i in range(n_train):
        d = [0, 1, 2][i % 3]
        _, _, _, full_s = make_english_pair(rng_tr, d, split="train", adversarial=False)
        ids = bos + tok.encode(full_s, add_special_tokens=False)
        tr_sva.append(precompute_mid_slot_table(mdl, ids, sink, window, top_layers, device))

    tr_wt = []
    for i in range(n_wt_train):
        ch = bos + wt_val_all[i * 36 : i * 36 + 32]
        tr_wt.append(precompute_mid_slot_table(mdl, ch, sink, window, top_layers, device))
    print(f"  Precomputed {len(tr_sva)} SVA + {len(tr_wt)} WT-val mid-layer tables in {time.time()-t0:.1f}s", flush=True)

    # Precompute bottom-layer `h_mid` ONCE for all eval sets so evaluating 2 variants x 3 seeds is blazing fast!
    t_ev_p = time.time()
    sva_hmid = {}
    for dk, items in sva_sets.items():
        sva_hmid[dk] = [forward_frozen_bottom(mdl, torch.tensor([p_ids], device=device), sink, window, top_layers)[1][0].float().detach() for p_ids, _, _ in items]
    blimp_hmid = {}
    for bt, pairs in blimp_data.items():
        blimp_hmid[bt] = [
            (
                forward_frozen_bottom(mdl, torch.tensor([g[:-1]], device=device), sink, window, top_layers)[1][0].float().detach(),
                forward_frozen_bottom(mdl, torch.tensor([b[:-1]], device=device), sink, window, top_layers)[1][0].float().detach(),
            )
            for g, b in pairs
        ]
    wt_hmid = [forward_frozen_bottom(mdl, torch.tensor([ch[:-1]], device=device), sink, window, top_layers)[1][0].float().detach() for ch in wt_chunks]
    print(f"  Cached eval h_mid tensors in {time.time()-t_ev_p:.1f}s", flush=True)

    out_variants = {}
    whitebox_sva = None

    for vname, tr_pool in [("tapekv2_sva_only", tr_sva), ("tapekv2_sva_plus_wt", tr_sva + tr_wt)]:
        h1_runs, h4_runs = [], []
        ctrl_p = 0
        for s in seeds:
            set_seed(s)
            ctrl = TapeKV2TokenController(d_llm, num_states=6, d_role=16, identity_noop=True).to(device)
            ctrl_p = count_params(ctrl)
            opt = torch.optim.AdamW(ctrl.parameters(), lr=5e-3, weight_decay=1e-4)
            tot_st = epochs * len(tr_pool)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_st, eta_min=2e-4)
            rng_s = np.random.RandomState(200 + s)
            ctrl.train()
            si = 0
            for _ in range(epochs):
                for idx in rng_s.permutation(len(tr_pool)):
                    si += 1
                    hm, lo = tr_pool[idx]
                    opt.zero_grad(set_to_none=True)
                    g_cur = 0.25 * max(0.0, 1.0 - (si / tot_st) / 0.6)
                    ctrl.forward_sequence(hm, lo, num_particles=12, gumbel_noise=g_cur)["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
                    opt.step(); sched.step()
            ctrl.eval()

            if vname == "tapekv2_sva_only" and s == seeds[0]:
                whitebox_sva = extract_whitebox_tapekv2(mdl, tok, ctrl, bos, sink, window, top_layers, device)

            with torch.no_grad():
                sva1, sva4 = {}, {}
                for dk, items in sva_sets.items():
                    o1 = o4 = 0
                    for idx_i, (p_ids, vg_ids, vb_ids) in enumerate(items):
                        rp = ctrl.forward_sequence(sva_hmid[dk][idx_i], None, num_particles=12, gumbel_noise=0.0)
                        sl1 = extract_top_h_causal_slots(rp["ptr_prior_hist"], len(p_ids), 1)
                        sl4 = extract_top_h_causal_slots(rp["ptr_prior_hist"], len(p_ids), 4)
                        lp1 = score_seq_with_dynamic_slots(mdl, p_ids + [vg_ids[0]], sl1, sink, window, top_layers, device)[len(p_ids) - 1]
                        lp4 = score_seq_with_dynamic_slots(mdl, p_ids + [vg_ids[0]], sl4, sink, window, top_layers, device)[len(p_ids) - 1]
                        o1 += int(lp1[vg_ids[0]].item() > lp1[vb_ids[0]].item())
                        o4 += int(lp4[vg_ids[0]].item() > lp4[vb_ids[0]].item())
                    sva1[dk] = round(o1 / len(items), 4); sva4[dk] = round(o4 / len(items), 4)

                bl1, bl4 = {}, {}
                for bt, pairs in blimp_data.items():
                    ok1 = ok4 = 0
                    for idx_i, (g_ids, b_ids) in enumerate(pairs):
                        hg, hb = blimp_hmid[bt][idx_i]
                        rg = ctrl.forward_sequence(hg, None, num_particles=12, gumbel_noise=0.0)
                        rb = ctrl.forward_sequence(hb, None, num_particles=12, gumbel_noise=0.0)
                        lpg1 = score_seq_with_dynamic_slots(mdl, g_ids, extract_top_h_causal_slots(rg["ptr_prior_hist"], len(g_ids) - 1, 1), sink, window, top_layers, device)
                        lpb1 = score_seq_with_dynamic_slots(mdl, b_ids, extract_top_h_causal_slots(rb["ptr_prior_hist"], len(b_ids) - 1, 1), sink, window, top_layers, device)
                        lpg4 = score_seq_with_dynamic_slots(mdl, g_ids, extract_top_h_causal_slots(rg["ptr_prior_hist"], len(g_ids) - 1, 4), sink, window, top_layers, device)
                        lpb4 = score_seq_with_dynamic_slots(mdl, b_ids, extract_top_h_causal_slots(rb["ptr_prior_hist"], len(b_ids) - 1, 4), sink, window, top_layers, device)
                        tg = torch.tensor(g_ids[1:], device=device); ag = torch.arange(len(g_ids) - 1, device=device)
                        tb = torch.tensor(b_ids[1:], device=device); ab = torch.arange(len(b_ids) - 1, device=device)
                        ok1 += int(lpg1[ag, tg].sum().item() > lpb1[ab, tb].sum().item())
                        ok4 += int(lpg4[ag, tg].sum().item() > lpb4[ab, tb].sum().item())
                    bl1[bt] = round(ok1 / len(pairs), 4); bl4[bt] = round(ok4 / len(pairs), 4)

                tn1 = tn4 = 0.0; tt = 0
                for idx_i, ch in enumerate(wt_chunks):
                    tl = len(ch) - 1
                    ro = ctrl.forward_sequence(wt_hmid[idx_i], None, num_particles=12, gumbel_noise=0.0)
                    lp1 = score_seq_with_dynamic_slots(mdl, ch, extract_top_h_causal_slots(ro["ptr_prior_hist"], tl, 1), sink, window, top_layers, device)
                    lp4 = score_seq_with_dynamic_slots(mdl, ch, extract_top_h_causal_slots(ro["ptr_prior_hist"], tl, 4), sink, window, top_layers, device)
                    tgt = torch.tensor(ch[1:], device=device); ar = torch.arange(tl, device=device)
                    tn1 += -lp1[ar, tgt].sum().item(); tn4 += -lp4[ar, tgt].sum().item(); tt += tl
                wp1 = round(math.exp(min(tn1 / tt, 20.0)), 2)
                wp4 = round(math.exp(min(tn4 / tt, 20.0)), 2)

            avg1 = round(float(np.mean(list(bl1.values()))), 4)
            avg4 = round(float(np.mean(list(bl4.values()))), 4)
            h1_runs.append({"seed": s, "wikitext103_ppl": wp1, "sva": sva1, "blimp_avg6": avg1, "blimp_6tasks": bl1})
            h4_runs.append({"seed": s, "wikitext103_ppl": wp4, "sva": sva4, "blimp_avg6": avg4, "blimp_6tasks": bl4})
            print(f"  [{vname:19s} H=4 s={s}] WT103={wp4:6.2f} | SVA_D2..5={[sva4[f'D{d}'] for d in range(2,6)]} | BLiMP-Avg6={avg4*100:5.2f}%", flush=True)

        def agg_kv(runs):
            return {
                "trainable_params": ctrl_p,
                "trainable_pct": round(ctrl_p / n_total * 100.0, 5),
                "wikitext103_ppl": summarize_seeds([r["wikitext103_ppl"] for r in runs]),
                "sva": {f"D{d}": summarize_seeds([r["sva"][f"D{d}"] for r in runs]) for d in range(6)},
                "blimp_avg6": summarize_seeds([r["blimp_avg6"] for r in runs]),
                "blimp_6tasks": {bt: summarize_seeds([r["blimp_6tasks"][bt] for r in runs]) for bt in BLIMP_ALL_6},
                "runs": runs,
            }

        out_variants[f"{vname}_h1"] = agg_kv(h1_runs)
        out_variants[f"{vname}_h4"] = agg_kv(h4_runs)

    del mdl
    torch.cuda.empty_cache()
    return {"model_path": model_path, "total_params": n_total, "kv_budget": 9, "methods": out_variants, "whitebox_sva_seed0": whitebox_sva}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, nargs="+", default=["qwen25_3b", "llama31_8b"])
    parser.add_argument("--n_train", type=int, default=320)
    parser.add_argument("--n_wt_train", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--n_blimp", type=int, default=300)
    parser.add_argument("--n_wt_chunks", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp5b_tapekv2_blimp6.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    specs = {
        "qwen25_3b": ("Qwen2.5-3B", "/public/huggingface-models/Qwen/Qwen2.5-3B", 20),
        "llama31_8b": ("Meta-Llama-3.1-8B", "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B", 20),
    }
    out = {"meta": vars(args), "gpu": torch.cuda.get_device_name(0), "models": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for mk in args.models:
        lbl, mpath, tl = specs[mk]
        out["models"][mk] = run_exp5b_for_llm(lbl, mpath, tl, args.n_train, args.n_wt_train, args.epochs, args.n_blimp, args.n_wt_chunks, args.seeds, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print(f"\nSaved A100 Exp 5B (TapeKV 2.0 BLiMP-6) results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
