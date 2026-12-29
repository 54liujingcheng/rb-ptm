"""
Proposal 3 Feasibility Experiment: NO-PTM (Pointer-Payload Decoupled Neural-Oracle PTM)
& Empirical Verification of Write-Once Attention Dilution + Rank-Drift Paradox (PDC)

Two rigorous sub-benchmarks:
  Sub-Exp 3A: High-Rewrite Register Tracking & Concurrent Capacity Sweep
    - Directly tests Theorem 2 (Append-Only Write-Once Attention Dilution vs. Fixed-Matrix
      Gated-DeltaNet Capacity Saturation vs. In-Place Erasable Pointer Tape NO-PTM):
      * Sweep 1 (High-Rewrite): K_reg=8 registers overwritten M in {16, 32, 64, 128, 256} times (train M <= 32)
      * Sweep 2 (Capacity Wall): K_reg in {8, 16, 32, 48} concurrent live registers with d_head=16 / d_model=64

  Sub-Exp 3B: High-Rank Dual-Axis Syntax x Semantics Micro-Language (SynSem-DualOOD, V = 1040!)
    - Explicitly triggers Park & Kim (EMNLP 2025) Probability Distribution Collapse (PDC) in low-state
      single-channel automata while challenging RoPE-Transformer & Gated-DeltaNet on deep OOD nesting (D=0..5)!
    - Four-tier Minimal Quadruplets at every nesting depth D in {0..5}:
        T1: Grammatical + Semantically Plausible   ("subject ... verb_agree plausible_obj")
        T2: Grammatical + Physically Implausible   ("subject ... verb_agree implausible_obj")
        T3: Grammatical + Category Violation       ("subject ... verb_agree category_viol_obj")
        T4: Ungrammatical (Long-Range Number Mismatch across D opposite-number distractor clauses!)
    - Evaluates:
        1. ID (D<=2) & OOD (D=3..5) Perplexity + Emission Matrix Effective Spectral Rank (PDC check!)
        2. Long-Range Agreement Accuracy P(T1)>P(T4) and Full Quadruplet Ordering Accuracy
        3. Ablations: NO-PTM w/o Stochastic Window Dropout, NO-PTM w/o Lexical-Perturbation Invariance
        4. WHITE-BOX CAUSAL POINTER SURGERY: Freeze semantic Transformer context, manually point the
           symbolic tape pointer p* to an opposite-number embedded distractor -> measure Causal Flip Rate
           & Unrelated Semantic Plausibility Retention!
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
    StackRNNLM,
    TapeRNNLM,
    count_params,
    set_seed,
    summarize_seeds,
    von_neumann_effective_rank,
)

# ===========================================================================
# SUB-EXPERIMENT 3A: High-Rewrite Entity/Register Tracking & Capacity Wall
# ===========================================================================

# Token layout for 3A:
#   0: PAD, 1: QUERY_SEP
#   2 .. 2+MAX_REGS-1: REG_0 .. REG_{MAX_REGS-1}
#   2+MAX_REGS .. 2+MAX_REGS+NUM_VALS-1: VAL_0 .. VAL_{NUM_VALS-1}
MAX_REGS = 48
NUM_VALS = 64
REG_OFFSET = 2
VAL_OFFSET = 2 + MAX_REGS
VOCAB_3A = VAL_OFFSET + NUM_VALS  # 114


def sample_rewrite_batch(
    batch_size: int,
    num_regs: int,
    num_writes: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generates sequences of `num_writes` overwrite operations (REG_i, VAL_v) followed by
    `num_regs` final queries (QUERY_SEP, REG_q -> target VAL_latest).
    Also guarantees every register is written at least once before queries.
    Returns:
      x: [B, 2*num_writes + 2*num_regs]
      q_pos: [B, num_regs] indices of REG_q query tokens where latest value must be predicted
      q_tgt: [B, num_regs] ground-truth latest value index in [0, NUM_VALS-1]
    """
    seq_len = 2 * num_writes + 2 * num_regs
    x = np.zeros((batch_size, seq_len), dtype=np.int64)
    q_pos = np.zeros((batch_size, num_regs), dtype=np.int64)
    q_tgt = np.zeros((batch_size, num_regs), dtype=np.int64)

    for b in range(batch_size):
        state = np.zeros(num_regs, dtype=np.int64)
        # First pass initializes every register in random order, remaining writes are random overwrites
        init_order = np.random.permutation(num_regs)
        extra_writes = max(0, num_writes - num_regs)
        if num_writes >= num_regs:
            reg_seq = np.concatenate([init_order, np.random.randint(0, num_regs, size=extra_writes)])
        else:
            reg_seq = init_order[:num_writes]
        val_seq = np.random.randint(0, NUM_VALS, size=num_writes)

        pos = 0
        for r, v in zip(reg_seq, val_seq):
            x[b, pos] = REG_OFFSET + r
            x[b, pos + 1] = VAL_OFFSET + v
            state[r] = v
            pos += 2

        q_order = np.random.permutation(num_regs)
        for j, r in enumerate(q_order):
            x[b, pos] = 1  # QUERY_SEP
            x[b, pos + 1] = REG_OFFSET + r
            q_pos[b, j] = pos + 1
            q_tgt[b, j] = state[r]
            pos += 2

    return (
        torch.tensor(x, dtype=torch.long, device=device),
        torch.tensor(q_pos, dtype=torch.long, device=device),
        torch.tensor(q_tgt, dtype=torch.long, device=device),
    )


class PointerPayloadErasableTape3A(nn.Module):
    """
    NO-PTM Erasable Pointer-Payload Tape for Register/Entity State Tracking:
    - Symbolic Tape M_sym stores K_slots addressable key tags + EXACT source-position pointer pi in Delta^{t-1}
      (with strict IN-PLACE ERASE-AND-OVERWRITE: no append-only stale copies!)
    - Read-Only Payload Bank holds full-rank token embeddings E_{1:t}.
    - At query time, tape returns crisp pointer pi* -> retrieves exact payload e_{p*} from E_{1:t}!
    - Notice: Does NOT hardcode which tokens are registers/values — learns key projection,
      write gate, and pointer update end-to-end by gradient descent!
    """
    def __init__(self, vocab_size: int = VOCAB_3A, out_size: int = NUM_VALS, d_model: int = 64, d_key: int = 32, n_slots: int = 64):
        super().__init__()
        self.d_model = d_model
        self.d_key = d_key
        self.n_slots = n_slots
        self.emb = nn.Embedding(vocab_size, d_model)
        # Lightweight local 1-step encoder (sees prev + curr token to form register-value binding)
        self.local_gru = nn.GRUCell(d_model, d_model)
        # Content-addressable slot keys (learnable slot IDs or dynamic key storage)
        self.key_proj = nn.Linear(d_model, d_key)
        self.query_proj = nn.Linear(d_model, d_key)
        self.write_gate = nn.Linear(d_model, 1)
        self.slot_temp = nn.Parameter(torch.tensor(12.0))
        # Oracle payload classifier given [local_h; retrieved_payload]
        self.oracle_head = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, out_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t_len = x.shape
        device = x.device
        e_all = self.emb(x)  # [B, T, D] read-only payload bank!

        # Dynamic erasable slot table:
        # slot_keys[b, S, d_key] stores normalized address tags;
        # slot_ptrs[b, S, T] stores exact source-position pointer distribution (one-hot on write!)
        # slot_used[b, S] tracks allocated slots
        s_cap = self.n_slots
        slot_keys = torch.zeros(b, s_cap, self.d_key, device=device)
        slot_ptrs = torch.zeros(b, s_cap, t_len, device=device)
        slot_used = torch.zeros(b, s_cap, device=device)
        next_free = torch.zeros(b, dtype=torch.long, device=device)

        h = torch.zeros(b, self.d_model, device=device)
        prev_key = torch.zeros(b, self.d_key, device=device)
        outs = []
        ar_b = torch.arange(b, device=device)
        temp = self.slot_temp.clamp(min=2.0, max=30.0)

        for t in range(t_len):
            e_t = e_all[:, t]
            h = self.local_gru(e_t, h)

            # Key from previous token (register name) and query from current token
            curr_key = F.normalize(self.key_proj(e_t), dim=-1, eps=1e-6)
            curr_q = F.normalize(self.query_proj(e_t), dim=-1, eps=1e-6)
            w_gate = torch.sigmoid(self.write_gate(h))  # [B, 1]

            # Match prev_key against normalized existing used slots for exact cosine IN-PLACE OVERWRITE
            sk_norm = F.normalize(slot_keys, dim=-1, eps=1e-6)
            sim_w = torch.einsum("bd,bsd->bs", prev_key, sk_norm)  # [B, S]
            sim_w_masked = torch.where(slot_used > 0.2, sim_w, torch.full_like(sim_w, -1e4))
            max_sim, best_slot = sim_w_masked.max(dim=-1)  # [B]

            # If existing slot matches strongly (exact repeat register key -> cos_sim ~ 1.0), overwrite in place!
            is_hit = (max_sim > 0.70) & (slot_used.sum(dim=-1) > 0.2)
            target_slot = torch.where(is_hit, best_slot, next_free.clamp(0, s_cap - 1))
            slot_oh = F.one_hot(target_slot, s_cap).float()  # [B, S]

            # One-hot position pointer to current payload position t!
            pos_oh = torch.zeros(b, t_len, device=device)
            pos_oh[:, t] = 1.0

            # In-place erase & overwrite of key and position pointer!
            g = w_gate * slot_oh  # [B, S]
            slot_keys = (1.0 - g.unsqueeze(-1)) * slot_keys + g.unsqueeze(-1) * prev_key.unsqueeze(1)
            slot_ptrs = (1.0 - g.unsqueeze(-1)) * slot_ptrs + g.unsqueeze(-1) * pos_oh.unsqueeze(1)

            # Advance free pointer only when genuinely writing to a fresh slot
            alloc_new = (~is_hit) & (w_gate.squeeze(-1) > 0.5)
            slot_used = torch.clamp(slot_used + g, 0.0, 1.0)
            next_free = next_free + alloc_new.long()

            # Read via content-addressable query against normalized erasable slot table -> crisp position pointer!
            sk_norm_r = F.normalize(slot_keys, dim=-1, eps=1e-6)
            sim_r = torch.einsum("bd,bsd->bs", curr_q, sk_norm_r) * temp
            sim_r = torch.where(slot_used > 0.1, sim_r, torch.full_like(sim_r, -1e4))
            read_w = F.softmax(sim_r, dim=-1)  # [B, S]
            ptr_dist = torch.einsum("bs,bst->bt", read_w, slot_ptrs)  # [B, T]
            # Pointer-Payload Retrieval from read-only payload bank!
            payload = torch.einsum("bt,btd->bd", ptr_dist, e_all)

            outs.append(self.oracle_head(torch.cat([h, payload], dim=-1)))
            prev_key = curr_key

        return torch.stack(outs, dim=1)


def run_subexp_3a(seeds: List[int], steps: int, device: torch.device) -> Dict:
    print("\n================ Proposal 3A: High-Rewrite & Capacity Wall ================", flush=True)
    models_cfg = {
        "rope_transformer": lambda: RoPETransformerLM(VOCAB_3A, NUM_VALS, d_model=64, n_layers=3, n_heads=4).to(device),
        "gated_deltanet": lambda: GatedDeltaNetLM(VOCAB_3A, NUM_VALS, d_model=64, n_layers=2, n_heads=2, d_head=16).to(device),
        "soft_tape_rnn": lambda: TapeRNNLM(VOCAB_3A, NUM_VALS, d_emb=48, d_hidden=128, tape_width=24).to(device),
        "no_ptm_erasable": lambda: PointerPayloadErasableTape3A(VOCAB_3A, NUM_VALS, d_model=64, d_key=32, n_slots=64).to(device),
    }

    res_3a = {"high_rewrite_sweep": {}, "capacity_sweep": {}}

    # Sweep 1: K_reg=8, Train num_writes in [8, 32], Eval M in [16, 32, 64, 128, 256]
    # (Also evaluate Capacity Sweep K_reg in [8, 16, 32, 48] on models trained on K_reg in [4, 24]!)
    for m_name, builder in models_cfg.items():
        rw_runs = []
        cap_runs = []
        for s in seeds:
            set_seed(s)
            model = builder()
            n_params = count_params(model)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

            t0 = time.time()
            model.train()
            for step in range(1, steps + 1):
                # Train on K_reg=8, writes up to 32 (mix K_reg in [6, 16] so model generalizes across register counts)
                k_tr = int(np.random.choice([8, 12, 16]))
                m_tr = int(np.random.randint(k_tr, 33))
                x, q_pos, q_tgt = sample_rewrite_batch(64, k_tr, m_tr, device)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                b_ar = torch.arange(x.shape[0], device=device).unsqueeze(1)
                q_logits = logits[b_ar, q_pos]  # [B, K, NUM_VALS]
                loss = F.cross_entropy(q_logits.reshape(-1, NUM_VALS), q_tgt.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            elapsed = time.time() - t0

            model.eval()
            rw_scores = {}
            cap_scores = {}
            with torch.no_grad():
                # High-Rewrite sweep (K=8, M=16..256)
                for M in [16, 32, 64, 128, 256]:
                    rng_st = np.random.get_state()
                    np.random.seed(8100 + M)
                    x, q_pos, q_tgt = sample_rewrite_batch(128, 8, M, device)
                    np.random.set_state(rng_st)
                    logits = model(x)
                    b_ar = torch.arange(x.shape[0], device=device).unsqueeze(1)
                    preds = logits[b_ar, q_pos].argmax(dim=-1)
                    rw_scores[f"M{M}"] = float((preds == q_tgt).float().mean().item())

                # Concurrent Capacity sweep (K=8, 16, 32, 48 with M=2*K)
                for K in [8, 16, 32, 48]:
                    rng_st = np.random.get_state()
                    np.random.seed(8200 + K)
                    x, q_pos, q_tgt = sample_rewrite_batch(128, K, 2 * K, device)
                    np.random.set_state(rng_st)
                    logits = model(x)
                    b_ar = torch.arange(x.shape[0], device=device).unsqueeze(1)
                    preds = logits[b_ar, q_pos].argmax(dim=-1)
                    cap_scores[f"K{K}"] = float((preds == q_tgt).float().mean().item())

            rw_runs.append({"seed": s, "params": n_params, "train_sec": round(elapsed, 2), "scores": rw_scores})
            cap_runs.append({"seed": s, "scores": cap_scores})
            print(
                f"  [3A] {m_name:16s} seed={s} | params={n_params:6d} | "
                f"M32={rw_scores['M32']:.3f} M128={rw_scores['M128']:.3f} M256={rw_scores['M256']:.3f} | "
                f"K16={cap_scores['K16']:.3f} K32={cap_scores['K32']:.3f} K48={cap_scores['K48']:.3f} | {elapsed:.1f}s",
                flush=True,
            )

        res_3a["high_rewrite_sweep"][m_name] = {
            "params": rw_runs[0]["params"],
            **{k: summarize_seeds([r["scores"][k] for r in rw_runs]) for k in rw_runs[0]["scores"]},
        }
        res_3a["capacity_sweep"][m_name] = {
            **{k: summarize_seeds([r["scores"][k] for r in cap_runs]) for k in cap_runs[0]["scores"]},
        }

    return res_3a


# ===========================================================================
# SUB-EXPERIMENT 3B: High-Rank SynSem-DualOOD (V=1040) + PDC + Causal Pointer Surgery
# ===========================================================================

# Vocabulary layout (V = 1040 high-rank natural-language-like micro-grammar):
#   0: PAD, 1: BOS, 2: EOS
#   3: REL_OPEN ("that" / "who" -> pushes subject onto structural stack)
#   4: REL_CLOSE (clause delimiter / verb phrase marker -> pops stack)
#   5..14: 10 filler/adverbial tokens ("today", "at_canteen", "quietly", ...)
#   15..526:   512 Nouns = 16 semantic classes x 2 grammatical numbers (SG/PL) x 16 lexical items each!
#              noun_id = 15 + sem_cls*32 + num*16 + lex
#   527..782:  256 Verbs = 16 semantic classes x 2 grammatical numbers (SG/PL) x 8 lexical items each!
#              verb_id = 527 + sem_cls*16 + num*8 + lex
#              (Verb's grammatical number MUST match the outermost subject across D embedded clauses!
#               Verb's semantic class is correlated with subject semantic class!)
#   783..1038: 256 Objects = 16 semantic classes x 16 lexical items each!
#              obj_id = 783 + sem_cls*16 + lex
#              (Each verb class c has:
#                 Plausible object class = c                (prob 0.88, e.g. "eat rice")
#                 Physically implausible = (c+1)%16         (prob 0.10, e.g. "eat stone")
#                 Category violation     = (c+8)%16         (prob 0.02, e.g. "eat Wednesday")
#               and within class, Zipf-like lexical item distribution -> genuine HIGH RANK V=1040!)

SYN_PAD = 0
SYN_BOS = 1
SYN_EOS = 2
SYN_OPEN = 3
SYN_CLOSE = 4
SYN_ADV_START = 5
SYN_NUM_ADV = 10
SYN_NOUN_START = 15
SYN_VERB_START = 527
SYN_OBJ_START = 783
SYN_VOCAB = 1040
N_SEM_CLS = 16


def noun_tok(sem_cls: int, num: int, lex: int) -> int:
    return SYN_NOUN_START + sem_cls * 32 + num * 16 + lex


def verb_tok(sem_cls: int, num: int, lex: int) -> int:
    return SYN_VERB_START + sem_cls * 16 + num * 8 + lex


def obj_tok(sem_cls: int, lex: int) -> int:
    return SYN_OBJ_START + sem_cls * 16 + lex


def generate_synsem_sentence(depth: int, force_distractor_opp: bool = True) -> Tuple[List[int], Dict]:
    """
    Generates a center-embedded sentence of nesting depth D:
      S_0  [OPEN S_1 [OPEN S_2 ... V_2 O_2 CLOSE] V_1 O_1 CLOSE]  ADV  V_0  O_0
    Crucial properties:
      - Every outer subject S_0 has grammatical number `num_0 in {0, 1}` and semantic class `cls_0 in {0..15}`.
      - Embedded clause subjects S_1..S_D have OPPOSITE grammatical number `1 - num_0` (adversarial distractors!)
        and different semantic classes!
      - The main verb V_0 (occurring right after all D nested clauses close + 1 adverb!) MUST agree with S_0
        in BOTH grammatical number `num_0` AND semantic class `cls_0`, followed by plausible object O_0!
      - Also records exact token index of S_0, distractor S_1, and main verb/object positions for
        Minimal Quadruplets & Causal Pointer Surgery!
    """
    cls_0 = int(np.random.randint(0, N_SEM_CLS))
    num_0 = int(np.random.randint(0, 2))
    lex_0 = int(np.random.randint(0, 16))
    s0_tok = noun_tok(cls_0, num_0, lex_0)

    tokens = [s0_tok]
    s0_pos = 0
    distractor_pos = None
    distractor_num = 1 - num_0

    def emit_clause(d_rem: int):
        nonlocal distractor_pos
        if d_rem <= 0:
            return
        tokens.append(SYN_OPEN)
        c_emb = (cls_0 + int(np.random.randint(1, N_SEM_CLS))) % N_SEM_CLS
        n_emb = (1 - num_0) if force_distractor_opp else int(np.random.randint(0, 2))
        if distractor_pos is None:
            distractor_pos = len(tokens)
            distractor_num = n_emb
        tokens.append(noun_tok(c_emb, n_emb, int(np.random.randint(0, 16))))
        # Recurse deeper (true center embedding!)
        emit_clause(d_rem - 1)
        # Inner verb + object + close
        tokens.append(verb_tok(c_emb, n_emb, int(np.random.randint(0, 8))))
        # Plausible / implausible object drawn from high-rank selectional preference
        u = np.random.rand()
        o_cls = c_emb if u < 0.88 else ((c_emb + 1) % N_SEM_CLS if u < 0.98 else (c_emb + 8) % N_SEM_CLS)
        tokens.append(obj_tok(o_cls, int(np.random.randint(0, 16))))
        tokens.append(SYN_CLOSE)

    emit_clause(depth)
    # Adverbial buffer separating inner close from main verb
    tokens.append(SYN_ADV_START + int(np.random.randint(0, SYN_NUM_ADV)))
    main_verb_pos = len(tokens)
    v_lex = int(np.random.randint(0, 8))
    tokens.append(verb_tok(cls_0, num_0, v_lex))
    main_obj_pos = len(tokens)
    u = np.random.rand()
    o_cls = cls_0 if u < 0.88 else ((cls_0 + 1) % N_SEM_CLS if u < 0.98 else (cls_0 + 8) % N_SEM_CLS)
    o_lex = int(np.random.randint(0, 16))
    tokens.append(obj_tok(o_cls, o_lex))

    meta = {
        "cls_0": cls_0,
        "num_0": num_0,
        "v_lex": v_lex,
        "o_lex": o_lex,
        "s0_pos": s0_pos,
        "distractor_pos": distractor_pos,
        "distractor_num": distractor_num,
        "main_verb_pos": main_verb_pos,
        "main_obj_pos": main_obj_pos,
    }
    return tokens, meta


def sample_synsem_batch(batch_size: int, depths: List[int], device: torch.device):
    seqs = []
    max_len = 0
    for _ in range(batch_size):
        d = int(np.random.choice(depths))
        toks, _ = generate_synsem_sentence(d, force_distractor_opp=True)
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


def lexical_perturb_batch(inp: torch.Tensor) -> torch.Tensor:
    """
    Constructs a syntactically identical, semantically perturbed sequence x_tilde
    by randomly resampling noun/verb/object lexical classes while preserving grammatical structure!
    Used for Proposal 3's Lexical-Perturbation Structural Invariance Regularization.
    """
    x_p = inp.clone()
    # Perturb nouns (keep grammatical number bit, randomize semantic class & lex!)
    is_n = (inp >= SYN_NOUN_START) & (inp < SYN_VERB_START)
    if is_n.any():
        rel = inp[is_n] - SYN_NOUN_START
        num_bit = (rel % 32) // 16
        new_cls = torch.randint(0, N_SEM_CLS, num_bit.shape, device=inp.device)
        new_lex = torch.randint(0, 16, num_bit.shape, device=inp.device)
        x_p[is_n] = SYN_NOUN_START + new_cls * 32 + num_bit * 16 + new_lex

    # Perturb verbs (keep grammatical number bit, randomize semantic class & lex!)
    is_v = (inp >= SYN_VERB_START) & (inp < SYN_OBJ_START)
    if is_v.any():
        rel = inp[is_v] - SYN_VERB_START
        num_bit = (rel % 16) // 8
        new_cls = torch.randint(0, N_SEM_CLS, num_bit.shape, device=inp.device)
        new_lex = torch.randint(0, 8, num_bit.shape, device=inp.device)
        x_p[is_v] = SYN_VERB_START + new_cls * 16 + num_bit * 8 + new_lex

    # Perturb objects (randomize semantic class & lex)
    is_o = (inp >= SYN_OBJ_START) & (inp < SYN_VOCAB)
    if is_o.any():
        new_cls = torch.randint(0, N_SEM_CLS, (int(is_o.sum().item()),), device=inp.device)
        new_lex = torch.randint(0, 16, (int(is_o.sum().item()),), device=inp.device)
        x_p[is_o] = SYN_OBJ_START + new_cls * 16 + new_lex
    return x_p


class DiscreteBottleneckStackLM(nn.Module):
    """
    Single-channel low-state Discrete-Bottleneck Stack-RNN (|Q|=16 effective bottleneck)
    demonstrating Park & Kim (EMNLP 2025) Probability Distribution Collapse (PDC)
    on high-rank natural language vocabulary V=1040!
    """
    def __init__(self, vocab_size: int = SYN_VOCAB, d_emb: int = 64, d_hidden: int = 128, n_states: int = 16):
        super().__init__()
        self.base = StackRNNLM(vocab_size, n_states, d_emb=d_emb, d_hidden=d_hidden, stack_width=16)
        # Low-rank discrete state emission matrix E in R^{|Q| x V}
        self.state_emit = nn.Linear(n_states, vocab_size, bias=False)

    def forward(self, x: torch.Tensor, return_pre_emit: bool = False):
        state_logits = self.base(x)  # [B, T, |Q|]
        state_probs = F.softmax(state_logits, dim=-1)
        emit_probs = F.softmax(self.state_emit.weight.t(), dim=-1)  # [|Q|, V]
        # Mixture over |Q| discrete states -> rank <= |Q| = 16!
        probs = torch.matmul(state_probs, emit_probs).clamp(min=1e-12)
        log_probs = probs.log()
        if return_pre_emit:
            return log_probs, state_probs
        return log_probs


class NOPTMLanguageModel(nn.Module):
    """
    Proposal 3 Core Architecture: Pointer-Payload Decoupled Neural-Oracle PTM (NO-PTM)

    Orthogonal two-stream decomposition:
      1. Low-Bandwidth Symbolic Pointer Stack/Tape (M_sym):
         - Receives a low-rank structural projection z_t (dim=16) of input embeddings (information bottleneck!)
         - Maintains a differentiable pointer stack storing ONLY exact source-token position pointers pi in Delta^{t-1}
           plus tiny structural control tags (dim=8) — ZERO high-rank lexical payloads on the tape!
         - Returns position pointer distribution pi_t* pointing back to the active governing clause subject!
      2. High-Rank Continuous Semantic Oracle (O_phi):
         - Full-rank RoPE Transformer modeling V=1040 distributional semantics (with Stochastic Window Dropout during training!)
         - Uses returned pointer pi_t* to fetch full-rank entity embedding e_{p*} = sum_tau pi_t*[tau] * e_tau
         - Product-of-Experts (PoE) emission combining structural prior & pointer-conditioned semantic oracle!
    """
    def __init__(
        self,
        vocab_size: int = SYN_VOCAB,
        d_model: int = 96,
        n_layers: int = 3,
        n_heads: int = 4,
        d_struct: int = 16,
        d_ctrl: int = 64,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ctrl = d_ctrl
        self.emb = nn.Embedding(vocab_size, d_model)

        # Stream 1: Low-Bandwidth Symbolic Pointer Stack (M_sym)
        self.struct_bottleneck = nn.Linear(d_model, d_struct)
        self.sym_ctrl = nn.GRUCell(d_struct + d_struct, d_ctrl)
        self.sym_act = nn.Linear(d_ctrl, 3)  # PUSH (push current position pointer), POP, NOOP
        self.sym_tag = nn.Linear(d_ctrl, d_struct)
        self.sym_prior_head = nn.Linear(d_ctrl + d_struct, vocab_size)

        # Stream 2: High-Rank Continuous Semantic Oracle (O_phi)
        self.blocks = nn.ModuleList([RoPECausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.oracle_fuse = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.oracle_head = nn.Linear(d_model, vocab_size)

    def run_symbolic_pointer_tape(self, e_all: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Runs the low-bandwidth symbolic pointer stack over embeddings e_all [B, T, D].
        Returns:
          ptr_dists: [B, T, T] normalized pointer distribution returned at each step t (causal: zeros for >t)
          sym_feats: [B, T, d_ctrl + d_struct] structural features
          act_probs: [B, T, 3] stack action probabilities (for lexical-perturbation invariance loss!)
        """
        b, t_len, _ = e_all.shape
        device = e_all.device
        s_cap = max(t_len + 8, 32)
        d_s = self.struct_bottleneck.out_features

        z_all = torch.tanh(self.struct_bottleneck(e_all))  # [B, T, d_struct] low-bandwidth!
        h = torch.zeros(b, self.d_ctrl, device=device)
        tag_stack = torch.zeros(b, s_cap, d_s, device=device)
        ptr_stack = torch.zeros(b, s_cap, t_len, device=device)

        ptr_list, feat_list, act_list = [], [], []
        zeros_tag = torch.zeros(b, 1, d_s, device=device)
        zeros_ptr = torch.zeros(b, 1, t_len, device=device)

        for t in range(t_len):
            top_tag = tag_stack[:, 0, :]
            h = self.sym_ctrl(torch.cat([z_all[:, t], top_tag], dim=-1), h)
            act = F.softmax(self.sym_act(h), dim=-1)  # [B, 3]: PUSH, POP, NOOP
            new_tag = torch.tanh(self.sym_tag(h)).unsqueeze(1)  # [B, 1, d_s]

            # Crisp one-hot source position pointer pointing to token t!
            pos_oh = torch.zeros(b, 1, t_len, device=device)
            pos_oh[:, 0, t] = 1.0

            # Differentiable pointer-stack update (stores pointers, NOT lexical embeddings!)
            pushed_tag = torch.cat([new_tag, tag_stack[:, :-1, :]], dim=1)
            popped_tag = torch.cat([tag_stack[:, 1:, :], zeros_tag], dim=1)
            tag_stack = (
                act[:, 0:1, None] * pushed_tag
                + act[:, 1:2, None] * popped_tag
                + act[:, 2:3, None] * tag_stack
            )

            pushed_ptr = torch.cat([pos_oh, ptr_stack[:, :-1, :]], dim=1)
            popped_ptr = torch.cat([ptr_stack[:, 1:, :], zeros_ptr], dim=1)
            ptr_stack = (
                act[:, 0:1, None] * pushed_ptr
                + act[:, 1:2, None] * popped_ptr
                + act[:, 2:3, None] * ptr_stack
            )

            ptr_list.append(ptr_stack[:, 0, :])
            feat_list.append(torch.cat([h, tag_stack[:, 0, :]], dim=-1))
            act_list.append(act)

        return (
            torch.stack(ptr_list, dim=1),   # [B, T, T]
            torch.stack(feat_list, dim=1),  # [B, T, d_ctrl + d_struct]
            torch.stack(act_list, dim=1),   # [B, T, 3]
        )

    def forward(
        self,
        x: torch.Tensor,
        sem_window: Optional[int] = None,
        override_ptrs: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        e_all = self.emb(x)  # [B, T, D]
        ptr_dists, sym_feats, act_probs = self.run_symbolic_pointer_tape(e_all)

        # Optional Causal Pointer Surgery override at test time!
        active_ptrs = ptr_dists if override_ptrs is None else override_ptrs
        # Pointer-Payload Retrieval from read-only full-rank embedding table!
        payload = torch.bmm(active_ptrs, e_all)  # [B, T, D]

        # Stream 2: High-Rank Continuous Semantic Oracle
        h_sem = e_all
        for blk in self.blocks:
            h_sem = blk(h_sem, window_size=sem_window)
        h_sem = self.ln_f(h_sem)

        fused = h_sem + self.oracle_fuse(torch.cat([h_sem, payload], dim=-1))
        oracle_logits = self.oracle_head(fused)
        sym_logits = self.sym_prior_head(sym_feats)

        # Product-of-Experts log-probability combination
        poe_logits = F.log_softmax(oracle_logits, dim=-1) + 0.5 * F.log_softmax(sym_logits, dim=-1)
        log_probs = F.log_softmax(poe_logits, dim=-1)

        if return_aux:
            return log_probs, {"ptr_dists": ptr_dists, "act_probs": act_probs, "pre_emit": fused}
        return log_probs


def score_sentence_nll(model: nn.Module, model_name: str, toks: List[int], device: torch.device) -> Tuple[float, torch.Tensor]:
    full = [SYN_BOS] + toks + [SYN_EOS]
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
    with torch.no_grad():
        if model_name.startswith("no_ptm") or model_name == "disc_stack_pdc":
            lp = model(inp)
        else:
            lp = F.log_softmax(model(inp), dim=-1)
        tok_nlls = -lp[0, torch.arange(len(full) - 1, device=device), tgt[0]]
    return float(tok_nlls.mean().item()), lp[0]


def evaluate_synsem_dual_ood(
    model: nn.Module,
    model_name: str,
    depths: List[int],
    n_quads: int = 120,
    device: torch.device = torch.device("cuda"),
) -> Dict:
    model.eval()
    by_depth = {}
    all_emit_vecs = []

    for d in depths:
        rng_st = np.random.get_state()
        np.random.seed(9000 + d)
        agree_ok, sem_rank_ok, quad_ok = 0, 0, 0
        syn_gaps, sem_gaps, nlls = [], [], []

        for q_i in range(n_quads):
            base_toks, meta = generate_synsem_sentence(d, force_distractor_opp=True)
            c0, n0, v_lex, o_lex = meta["cls_0"], meta["num_0"], meta["v_lex"], meta["o_lex"]
            vp, op = meta["main_verb_pos"], meta["main_obj_pos"]

            # Build exact Minimal Quadruplet (identical prefix up to main verb!)
            t1 = list(base_toks)
            t1[vp] = verb_tok(c0, n0, v_lex)
            t1[op] = obj_tok(c0, o_lex)  # Plausible

            t2 = list(t1)
            t2[op] = obj_tok((c0 + 1) % N_SEM_CLS, o_lex)  # Physically implausible

            t3 = list(t1)
            t3[op] = obj_tok((c0 + 8) % N_SEM_CLS, o_lex)  # Category violation

            t4 = list(t1)
            t4[vp] = verb_tok(c0, 1 - n0, v_lex)  # Ungrammatical number mismatch!

            # Batch score all 4 sentences at once on GPU
            fulls = [[SYN_BOS] + s + [SYN_EOS] for s in (t1, t2, t3, t4)]
            inp = torch.tensor([f[:-1] for f in fulls], dtype=torch.long, device=device)
            tgt = torch.tensor([f[1:] for f in fulls], dtype=torch.long, device=device)
            with torch.no_grad():
                if model_name.startswith("no_ptm"):
                    lp, aux = model(inp, return_aux=True)
                    if d == 2 and q_i < 32:
                        all_emit_vecs.append(lp[0].exp().cpu())
                elif model_name == "disc_stack_pdc":
                    lp, _ = model(inp, return_pre_emit=True)
                    if d == 2 and q_i < 32:
                        all_emit_vecs.append(lp[0].exp().cpu())
                else:
                    lp = F.log_softmax(model(inp), dim=-1)
                    if d == 2 and q_i < 32:
                        all_emit_vecs.append(lp[0].exp().cpu())

                # Total sentence log-probability for each of the 4 variants
                ar_t = torch.arange(tgt.shape[1], device=device)
                ll = lp[:, ar_t, :].gather(2, tgt.unsqueeze(-1)).squeeze(-1).sum(dim=-1)  # [4]
                ll1, ll2, ll3, ll4 = [float(v) for v in ll.cpu().tolist()]
                nlls.append(-ll1 / tgt.shape[1])

            if ll1 > ll4:
                agree_ok += 1
            if (ll1 > ll2) and (ll2 > ll3):
                sem_rank_ok += 1
            if (ll1 > ll2) and (ll2 > ll3) and (ll1 > ll4):
                quad_ok += 1
            syn_gaps.append(ll1 - ll4)
            sem_gaps.append(ll1 - ll3)

        np.random.set_state(rng_st)
        by_depth[f"D{d}"] = {
            "ppl": float(math.exp(min(np.mean(nlls), 20.0))),
            "agree_acc": agree_ok / n_quads,
            "sem_rank_acc": sem_rank_ok / n_quads,
            "quad_acc": quad_ok / n_quads,
            "syn_gap": float(np.mean(syn_gaps)),
            "sem_gap": float(np.mean(sem_gaps)),
        }

    # Measure empirical emission probability matrix Von Neumann Effective Rank (PDC diagnostic!)
    emit_eff_rank = 0.0
    if all_emit_vecs:
        mat = torch.cat(all_emit_vecs, dim=0)[:256]  # [256, V]
        emit_eff_rank = float(von_neumann_effective_rank(mat).exp().item())

    res = {"by_depth": by_depth, "emit_eff_rank": round(emit_eff_rank, 2)}

    # White-Box Causal Pointer Surgery for NO-PTM on D=3, 4!
    if model_name.startswith("no_ptm"):
        rng_st = np.random.get_state()
        np.random.seed(9555)
        flip_hits, sem_preserved, total_surg = 0, 0, 0
        for d in [3, 4]:
            for _ in range(60):
                toks, meta = generate_synsem_sentence(d, force_distractor_opp=True)
                c0, n0, v_lex, o_lex = meta["cls_0"], meta["num_0"], meta["v_lex"], meta["o_lex"]
                vp = meta["main_verb_pos"]  # index inside toks -> predicts toks[vp] at inp index vp!
                s0_inp_idx = meta["s0_pos"] + 1  # +1 because BOS is at index 0!
                dist_inp_idx = meta["distractor_pos"] + 1

                full = [SYN_BOS] + toks + [SYN_EOS]
                inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
                with torch.no_grad():
                    lp_orig, aux = model(inp, return_aux=True)
                    ptrs_orig = aux["ptr_dists"]  # [1, T, T]

                    # Check original model predicts correct number n0 at verb position vp
                    v_sg = verb_tok(c0, n0, v_lex)
                    v_opp = verb_tok(c0, 1 - n0, v_lex)
                    if lp_orig[0, vp, v_sg] <= lp_orig[0, vp, v_opp]:
                        continue
                    total_surg += 1

                    # SURGERY: Keep semantic Transformer context 100% frozen; ONLY point ptr_dists[0, vp]
                    # from subject s0_inp_idx -> embedded opposite-number distractor dist_inp_idx!
                    ptrs_surg = ptrs_orig.clone()
                    ptrs_surg[0, vp, :] = 0.0
                    ptrs_surg[0, vp, dist_inp_idx] = 1.0
                    lp_surg = model(inp, override_ptrs=ptrs_surg)

                    # Does verb number flip to opposite number (matching distractor)?
                    if lp_surg[0, vp, v_opp] > lp_surg[0, vp, v_sg]:
                        flip_hits += 1
                    # Does object semantic plausibility ordering remain intact at main_obj_pos?
                    op = meta["main_obj_pos"]
                    if lp_surg[0, op, obj_tok(c0, o_lex)] > lp_surg[0, op, obj_tok((c0 + 8) % N_SEM_CLS, o_lex)]:
                        sem_preserved += 1
        np.random.set_state(rng_st)
        res["causal_pointer_surgery"] = {
            "eligible": total_surg,
            "causal_flip_rate": round(flip_hits / max(total_surg, 1), 4),
            "sem_preserved_rate": round(sem_preserved / max(total_surg, 1), 4),
        }

    return res


def run_subexp_3b(seeds: List[int], steps: int, device: torch.device) -> Dict:
    print("\n================ Proposal 3B: High-Rank Dual-Axis SynSem-OOD (V=1040) ================", flush=True)
    model_names = [
        "disc_stack_pdc",
        "rope_transformer",
        "gated_deltanet",
        "no_ptm_no_windrop",
        "no_ptm_no_inv",
        "no_ptm_full",
    ]
    res_3b = {}

    for m_name in model_names:
        runs = []
        for s in seeds:
            set_seed(s)
            if m_name == "disc_stack_pdc":
                model = DiscreteBottleneckStackLM(SYN_VOCAB, d_emb=64, d_hidden=128, n_states=16).to(device)
            elif m_name == "rope_transformer":
                model = RoPETransformerLM(SYN_VOCAB, SYN_VOCAB, d_model=96, n_layers=3, n_heads=4).to(device)
            elif m_name == "gated_deltanet":
                model = GatedDeltaNetLM(SYN_VOCAB, SYN_VOCAB, d_model=96, n_layers=2, n_heads=4, d_head=16).to(device)
            else:
                # Use 2 semantic Transformer layers so NO-PTM has <= parameters than 3-layer RoPE Transformer!
                model = NOPTMLanguageModel(SYN_VOCAB, d_model=96, n_layers=2, n_heads=4, d_struct=16, d_ctrl=64).to(device)

            n_params = count_params(model)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

            t0 = time.time()
            model.train()
            for step in range(1, steps + 1):
                # Train strictly on shallow nesting depths D in {0, 1, 2}!
                inp, tgt, mask = sample_synsem_batch(48, depths=[0, 1, 2], device=device)
                opt.zero_grad(set_to_none=True)

                if m_name == "disc_stack_pdc":
                    lp = model(inp)
                    loss = F.nll_loss(lp[mask], tgt[mask])
                elif m_name.startswith("no_ptm"):
                    use_windrop = (m_name != "no_ptm_no_windrop")
                    use_inv = (m_name != "no_ptm_no_inv")
                    sem_win = 4 if (use_windrop and np.random.rand() < 0.6) else None
                    lp, aux = model(inp, sem_window=sem_win, return_aux=True)
                    loss = F.nll_loss(lp[mask], tgt[mask])

                    if use_inv and step >= steps // 6:
                        inp_p = lexical_perturb_batch(inp)
                        _, aux_p = model(inp_p, sem_window=sem_win, return_aux=True)
                        # Structural invariance: action probabilities & pointer trajectories must match!
                        a1 = aux["act_probs"][mask].clamp(min=1e-6)
                        a2 = aux_p["act_probs"][mask].clamp(min=1e-6)
                        inv_loss = (a1.detach() * (a1.detach().log() - a2.log())).sum(dim=-1).mean()
                        loss = loss + 0.5 * inv_loss
                else:
                    logits = model(inp)
                    loss = F.cross_entropy(logits[mask], tgt[mask])

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            elapsed = time.time() - t0

            ev = evaluate_synsem_dual_ood(model, m_name, depths=[0, 1, 2, 3, 4, 5], n_quads=100, device=device)
            ev["seed"] = s
            ev["params"] = n_params
            ev["train_sec"] = round(elapsed, 2)
            runs.append(ev)

            bd = ev["by_depth"]
            surg_s = ""
            if "causal_pointer_surgery" in ev:
                cs = ev["causal_pointer_surgery"]
                surg_s = f" | SurgFlip={cs['causal_flip_rate']:.2f} SemKeep={cs['sem_preserved_rate']:.2f}"
            print(
                f"  [3B] {m_name:18s} seed={s} | EmitRank={ev['emit_eff_rank']:5.1f} | "
                f"D2(PPL={bd['D2']['ppl']:5.1f}, Agr={bd['D2']['agree_acc']:.2f}, Q={bd['D2']['quad_acc']:.2f}) | "
                f"D4(Agr={bd['D4']['agree_acc']:.2f}, Q={bd['D4']['quad_acc']:.2f}) | "
                f"D5(Agr={bd['D5']['agree_acc']:.2f}, Q={bd['D5']['quad_acc']:.2f}){surg_s} | {elapsed:.1f}s",
                flush=True,
            )

        summary = {
            "params": runs[0]["params"],
            "emit_eff_rank": summarize_seeds([r["emit_eff_rank"] for r in runs]),
            "by_depth": {},
            "runs": runs,
        }
        for dk in ["D0", "D1", "D2", "D3", "D4", "D5"]:
            summary["by_depth"][dk] = {
                metric: summarize_seeds([r["by_depth"][dk][metric] for r in runs])
                for metric in ["ppl", "agree_acc", "sem_rank_acc", "quad_acc", "syn_gap", "sem_gap"]
            }
        if "causal_pointer_surgery" in runs[0]:
            summary["causal_pointer_surgery"] = {
                "causal_flip_rate": summarize_seeds([r["causal_pointer_surgery"]["causal_flip_rate"] for r in runs]),
                "sem_preserved_rate": summarize_seeds([r["causal_pointer_surgery"]["sem_preserved_rate"] for r in runs]),
            }
        res_3b[m_name] = summary

    return res_3b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps_3a", type=int, default=1200)
    parser.add_argument("--steps_3b", type=int, default=1500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--subexps", type=str, nargs="+", default=["3a", "3b"])
    parser.add_argument("--out", type=str, default="/root/neural_ptm_exp/results_prop3_no_ptm.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"meta": vars(args), "device": str(device)}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    if "3a" in args.subexps:
        results["subexp_3a"] = run_subexp_3a(args.seeds, args.steps_3a, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    if "3b" in args.subexps:
        results["subexp_3b"] = run_subexp_3b(args.seeds, args.steps_3b, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    print(f"\nSaved Proposal 3 results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
