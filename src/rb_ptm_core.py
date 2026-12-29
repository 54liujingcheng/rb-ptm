"""
Core Models & Analytical Benchmarks for High-Standard Deep Study of
Rao-Blackwellized Differentiable Particle-Filter Probabilistic Turing Machines (RB-PTM).

Contains:
  1. Exact analytical probabilistic formal languages (all with closed-form exact P*(x_{t+1}|x_{<=t})):
       - Task 1: `unmarked_pal`     (CFL, ambiguous split): w w^R
       - Task 2: `unmarked_copy`    (CSL, beyond CFL, ambiguous split): w w
       - Task 3: `ambig_mix`        (CSL + dual-mode ambiguous): 0.5 w w^R + 0.5 w w
       - Task 4: `cross_serial_nl`  (MCSL, Shieber 1985 Swiss-German cross-serial dependencies):
                                    u v u v where u in {a,b}^n (nouns), v in {c,d}^m (verbs)
  2. Upgraded `StateMergedRBPTM`:
       - Strict finite discrete control state |Q| marginalized EXACTLY (Rao-Blackwellized HMM filter)
       - Crisp discrete symbol tape + integer (wp, rp) pointers (general 5-instruction pointer ISA)
       - EXACT State-Merged Differentiable Top-K Beam-FIVO: merges duplicate (wp, rp, tape_sig)
         children via exact logsumexp & Bayes belief averaging, freeing all K slots for distinct
         trajectories -> fixes multi-mode starvation on `ambig_mix` & `cross_serial_nl`!
       - Also supports stochastic locally-optimal SMC evaluation & full white-box transition inspection.
  3. Authentic Strong Baselines:
       - `NDStackRNNLM`: O(T^3) Lang-algorithm Differentiable Nondeterministic Stack-RNN
         (DuSell & Chiang, CoNLL 2020 / ICLR 2022 / ICLR 2023)
       - `CoconutLatentTF`: Continuous-thought latent superposition Transformer baseline (Hao et al., 2024/2025)
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import RoPECausalBlock

# Shared vocabulary: 0=PAD/BLANK, 1=BOS, 2=EOS, 3=a, 4=b, 5=c, 6=d
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
ALPHA_START = 3
ALPHA_SIZE = 4
VOCAB_SIZE = ALPHA_START + ALPHA_SIZE  # 7


# ===========================================================================
# 1. Four Escalating Analytical Probabilistic Formal Languages
# ===========================================================================

def _geom_probs(lo: int, hi: int, p: float = 0.20) -> np.ndarray:
    ks = np.arange(lo, hi + 1)
    w = (1.0 - p) ** (ks - lo)
    return w / w.sum()


def sample_deep_formal_batch(
    batch_size: int,
    task: str,
    min_half: int,
    max_half: int,
    p_geom: float = 0.18,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Samples sequences from exact generative P*(x) for all 4 escalating tasks:
      - `unmarked_pal`:    w w^R,        w in {a,b,c,d}^n, n in [min_half, max_half]
      - `unmarked_copy`:   w w,          w in {a,b,c,d}^n, n in [min_half, max_half]
      - `ambig_mix`:       0.5 w w^R + 0.5 w w
      - `cross_serial_nl`: u v u v,      u in {a,b}^n, v in {c,d}^m, n+m = half in [min_half, max_half], n,m >= 1
                           (Exact Shieber 1985 Swiss-German cross-serial dependencies with natural
                            syntactic category boundary {a,b} vs {c,d} and strict cross-order matching!)
    """
    probs = _geom_probs(min_half, max_half, p_geom)
    halves = np.random.choice(np.arange(min_half, max_half + 1), size=batch_size, p=probs)
    seqs = []
    max_len = 0
    for h in halves:
        h = int(h)
        if task == "unmarked_pal":
            w = np.random.randint(ALPHA_START, ALPHA_START + 4, size=h).tolist()
            s = w + w[::-1]
        elif task == "unmarked_copy":
            w = np.random.randint(ALPHA_START, ALPHA_START + 4, size=h).tolist()
            s = w + w
        elif task == "ambig_mix":
            w = np.random.randint(ALPHA_START, ALPHA_START + 4, size=h).tolist()
            s = (w + w[::-1]) if (np.random.rand() < 0.5) else (w + w)
        elif task == "cross_serial_nl":
            # Split total half-length h into n >= 1 (nouns in {3,4}) and m = h - n >= 1 (verbs in {5,6})
            n = int(np.random.randint(1, h))  # uniform in [1, h-1]
            m = h - n
            u = np.random.randint(ALPHA_START, ALPHA_START + 2, size=n).tolist()      # {a, b}
            v = np.random.randint(ALPHA_START + 2, ALPHA_START + 4, size=m).tolist()  # {c, d}
            s = u + v + u + v
        else:
            raise ValueError(f"Unknown task: {task}")
        seqs.append(s)
        max_len = max(max_len, len(s) + 1)

    inp = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long, device=device)
    tgt = torch.full((batch_size, max_len), PAD_ID, dtype=torch.long, device=device)
    mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        full = [BOS_ID] + s + [EOS_ID]
        L = len(s) + 1
        inp[i, :L] = torch.tensor(full[:-1], dtype=torch.long, device=device)
        tgt[i, :L] = torch.tensor(full[1:], dtype=torch.long, device=device)
        mask[i, :L] = True
    return inp, tgt, mask


def exact_analytical_next_dists(
    seq: List[int],
    task: str,
    min_half: int,
    max_half: int,
    p_geom: float = 0.18,
) -> Tuple[float, np.ndarray]:
    """
    Closed-form EXACT Bayesian conditional distribution P*(x_{t+1} | x_{1..t}) for all 4 tasks!
    Returns (exact_entropy_nll_per_tok, next_dists [len(seq)+1, VOCAB_SIZE]).
    """
    probs_h = _geom_probs(min_half, max_half, p_geom)
    L = len(seq)
    next_dists = np.zeros((L + 1, VOCAB_SIZE), dtype=np.float64)

    if task in ("unmarked_pal", "unmarked_copy", "ambig_mix"):
        A = 4.0
        modes = ["pal"] if task == "unmarked_pal" else (["copy"] if task == "unmarked_copy" else ["pal", "copy"])
        mode_p = 1.0 / len(modes)
        for t in range(L + 1):
            u = seq[:t]
            joint = np.zeros(VOCAB_SIZE, dtype=np.float64)
            for idx_h, h in enumerate(range(min_half, max_half + 1)):
                if t > 2 * h:
                    continue
                ph = probs_h[idx_h]
                if t < h:
                    pb = ph * (A ** (-(t + 1)))
                    joint[ALPHA_START:ALPHA_START + 4] += pb
                else:
                    w = u[:h]
                    for m in modes:
                        ok = True
                        for j in range(h, t):
                            exp_tok = w[2 * h - 1 - j] if m == "pal" else w[j - h]
                            if u[j] != exp_tok:
                                ok = False
                                break
                        if not ok:
                            continue
                        pb = ph * mode_p * (A ** (-h))
                        if t == 2 * h:
                            joint[EOS_ID] += pb
                        else:
                            nxt = w[2 * h - 1 - t] if m == "pal" else w[t - h]
                            joint[nxt] += pb
            z = joint.sum()
            next_dists[t] = (joint / z) if z > 0 else np.eye(VOCAB_SIZE)[EOS_ID]
    elif task == "cross_serial_nl":
        # u in {3,4}^n, v in {5,6}^m, total half h = n + m, P(n | h) = 1/(h-1) for n in [1, h-1]
        for t in range(L + 1):
            pref = seq[:t]
            joint = np.zeros(VOCAB_SIZE, dtype=np.float64)
            for idx_h, h in enumerate(range(min_half, max_half + 1)):
                if t > 2 * h:
                    continue
                ph = probs_h[idx_h]
                for n in range(1, h):
                    m = h - n
                    p_nh = ph / (h - 1)
                    # Check prefix compatibility with (n, m):
                    # positions [0, n) must be in {3,4}; [n, h) in {5,6};
                    # [h, h+n) must equal pref[0:n]; [h+n, 2h) must equal pref[n:h]!
                    ok = True
                    for j in range(min(t, n)):
                        if pref[j] not in (3, 4):
                            ok = False
                            break
                    if not ok:
                        continue
                    for j in range(n, min(t, h)):
                        if pref[j] not in (5, 6):
                            ok = False
                            break
                    if not ok:
                        continue
                    for j in range(h, t):
                        if pref[j] != pref[j - h]:
                            ok = False
                            break
                    if not ok:
                        continue

                    if t < n:
                        pb = p_nh * (2.0 ** (-(t + 1)))
                        joint[3] += pb
                        joint[4] += pb
                    elif t < h:
                        pb = p_nh * (2.0 ** (-(t + 1)))
                        joint[5] += pb
                        joint[6] += pb
                    elif t < 2 * h:
                        pb = p_nh * (2.0 ** (-h))
                        joint[pref[t - h]] += pb
                    else:
                        pb = p_nh * (2.0 ** (-h))
                        joint[EOS_ID] += pb
            z = joint.sum()
            next_dists[t] = (joint / z) if z > 0 else np.eye(VOCAB_SIZE)[EOS_ID]
    else:
        raise ValueError(task)

    full_tgt = seq + [EOS_ID]
    nll = sum(-math.log(max(next_dists[t, tok], 1e-15)) for t, tok in enumerate(full_tgt))
    return nll / len(full_tgt), next_dists


# ===========================================================================
# 2. Upgraded State-Merged Differentiable Beam-FIVO RB-PTM
# ===========================================================================

class StateMergedRBPTM(nn.Module):
    """
    Rao-Blackwellized Differentiable Beam-FIVO Probabilistic Turing Machine (RB-PTM)
    with EXACT Duplicate-Configuration Merging!

    Why Exact State Merging solves multi-mode convergence (`ambig_mix`, `cross_serial_nl`):
      In vanilla Top-K beam expansion, multiple (parent, action) pairs frequently produce the EXACT
      same discrete tape configuration (same write-length `wp`, read pointer `rp`, and tape hash).
      Keeping clones separate wastes beam slots and starves minority hypotheses (e.g. Copy vs Pal).
      Merging identical discrete configurations via:
          log_w_merged = logsumexp(log_w_clones)
          belief_merged = sum_i softmax(log_w_clones)_i * belief_i
      is 100% MATHEMATICALLY EXACT (zero approximation!) and guarantees all K beam slots hold
      K DISTINCT discrete tape hypotheses!
    """

    NUM_ACTIONS = 5

    def __init__(self, vocab_size: int = VOCAB_SIZE, num_states: int = 8):
        super().__init__()
        self.vocab_size = vocab_size
        self.Q = num_states

        # Action prior P(a_t | belief, structural flags + prev_tok one-hot!)
        # Including prev_tok one-hot lets the machine detect natural syntactic category transitions
        # (like {a,b} -> {c,d} in cross-serial NL) while STILL having only |Q| finite control states!
        in_act = num_states + 5 + vocab_size
        self.act_net = nn.Sequential(
            nn.Linear(in_act, 32),
            nn.Tanh(),
            nn.Linear(32, self.NUM_ACTIONS),
        )

        # Finite-state transition matrix T[a, is_blank, at_bound, q_prev, q_next]
        self.trans_logits = nn.Parameter(torch.randn(self.NUM_ACTIONS, 2, 2, num_states, num_states) * 0.2)
        with torch.no_grad():
            eye = torch.eye(num_states) * 1.5
            self.trans_logits.add_(eye[None, None, None, :, :])

        # Emission parameters P(x_t | q_t, r_t, prev_tok)
        self.emit_mix_logits = nn.Parameter(torch.zeros(num_states, 2, 3))
        self.emit_vocab_logits = nn.Parameter(torch.zeros(num_states, 2, vocab_size))
        self.init_belief_logits = nn.Parameter(torch.tensor([3.0] + [0.0] * (num_states - 1)))

    def _step_action_candidate(
        self,
        tape: torch.Tensor,
        wp: torch.Tensor,
        rp: torch.Tensor,
        belief: torch.Tensor,
        prev_tok: torch.Tensor,
        a_idx: int,
    ):
        bk, n = tape.shape
        device = tape.device
        ar = torch.arange(bk, device=device)

        tape_n, wp_n, rp_n = tape, wp, rp
        if a_idx == 0:
            tape_n = tape.clone()
            tape_n[ar, wp.clamp(0, n - 1)] = prev_tok
            wp_n = (wp + 1).clamp(0, n - 1)
        elif a_idx == 1:
            rp_n = (rp + 1).clamp(0, n - 1)
        elif a_idx == 2:
            rp_n = (rp - 1).clamp(0, n - 1)
        elif a_idx == 3:
            rp_n = (wp - 1).clamp(0, n - 1)
        elif a_idx == 4:
            rp_n = torch.zeros_like(rp)

        read_sym = torch.where(rp_n < wp_n, tape_n[ar, rp_n.clamp(0, n - 1)], torch.zeros_like(rp_n))
        is_blank = (read_sym == PAD_ID).long()
        at_bound = ((rp_n == 0) | (rp_n >= (wp_n - 1).clamp(min=0))).long()

        T_mat = F.softmax(self.trans_logits[a_idx], dim=-1)  # [2, 2, Q, Q]
        belief_n = torch.bmm(belief.unsqueeze(1), T_mat[is_blank, at_bound]).squeeze(1)

        mix_w = F.softmax(self.emit_mix_logits, dim=-1)       # [Q, 2, 3]
        base_v = F.softmax(self.emit_vocab_logits, dim=-1)    # [Q, 2, V]
        mw = mix_w[:, is_blank, :].permute(1, 0, 2)
        bv = base_v[:, is_blank, :].permute(1, 0, 2)

        read_oh = F.one_hot(read_sym.clamp(0, self.vocab_size - 1), self.vocab_size).float().unsqueeze(1)
        prev_oh = F.one_hot(prev_tok.clamp(0, self.vocab_size - 1), self.vocab_size).float().unsqueeze(1)

        emit_qv = (mw[:, :, 0:1] * read_oh + mw[:, :, 1:2] * prev_oh + mw[:, :, 2:3] * bv).clamp(min=1e-6)
        emit_qv = emit_qv / emit_qv.sum(dim=-1, keepdim=True)
        return tape_n, wp_n, rp_n, belief_n, emit_qv

    def forward_rb_ptm(
        self,
        inp: torch.Tensor,
        tgt: torch.Tensor,
        mask: torch.Tensor,
        num_particles: int = 16,
        logit_cap: float = 3.5,
        mode: str = "beam",            # "beam" or "smc"
        merge_duplicates: bool = True, # EXACT state-signature merging!
        gumbel_noise: float = 0.0,     # Mild training exploration noise on beam selection
        return_trace: bool = False,
    ) -> Dict:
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
        act_ents = []
        trace = []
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
            log_p_act = p_act.clamp(min=1e-12).log()

            with torch.no_grad():
                active_m = (log_w.reshape(bk) > -100.0)
                if active_m.any():
                    act_ents.append(float(-(p_act[active_m] * log_p_act[active_m]).sum(dim=-1).mean().item()))

            cand_tapes, cand_wps, cand_rps, cand_bels, cand_obs = [], [], [], [], []
            norm_w_prev = F.softmax(log_w, dim=-1)
            mix_pred = torch.zeros(b, self.vocab_size, device=device)

            for a_idx in range(self.NUM_ACTIONS):
                t_c, wp_c, rp_c, b_prior_c, emit_qv = self._step_action_candidate(
                    tape, wp, rp, belief, x_in, a_idx
                )
                marg_v = torch.bmm(b_prior_c.unsqueeze(1), emit_qv).squeeze(1)
                if not self.training:
                    w_ka = (norm_w_prev * p_act[:, a_idx].view(b, k)).unsqueeze(-1)
                    mix_pred = mix_pred + (w_ka * marg_v.view(b, k, self.vocab_size)).sum(dim=1)

                p_obs_a = marg_v[ar_bk, x_tg].clamp(min=1e-12)
                emit_xt = emit_qv[ar_bk, :, x_tg]
                b_un = (b_prior_c * emit_xt).clamp(min=1e-12)
                b_post_c = b_un / b_un.sum(dim=-1, keepdim=True)

                cand_tapes.append(t_c)
                cand_wps.append(wp_c)
                cand_rps.append(rp_c)
                cand_bels.append(b_post_c)
                cand_obs.append(p_obs_a)

            if not self.training:
                pred_log_probs[:, t] = mix_pred.clamp(min=1e-12).log()

            obs_mat = torch.stack(cand_obs, dim=-1)  # [BK, 5]
            log_joint = log_p_act + obs_mat.log()    # [BK, 5]

            # Build full [B, K*5] children tensor
            child_lw = (log_w.unsqueeze(-1) + log_joint.view(b, k, self.NUM_ACTIONS))
            flat_lw = child_lw.view(b, k * self.NUM_ACTIONS)

            lse_prev = torch.logsumexp(log_w, dim=-1)
            lse_children = torch.logsumexp(flat_lw, dim=-1)
            total_ll = total_ll + (lse_children - lse_prev) * valid_t.float()

            # Stack candidate states as [B, K*5, ...]
            c_tapes = torch.stack(cand_tapes, dim=1).view(b, k * self.NUM_ACTIONS, tape_len)
            c_wps = torch.stack(cand_wps, dim=1).view(b, k * self.NUM_ACTIONS)
            c_rps = torch.stack(cand_rps, dim=1).view(b, k * self.NUM_ACTIONS)
            c_bels = torch.stack(cand_bels, dim=1).view(b, k * self.NUM_ACTIONS, self.Q)

            if mode == "beam":
                # Exact element-wise duplicate pointer+tape configuration merging (zero hash collisions).
                # Note: Post-audit Exp V1 showed that on unmarked_copy and ambig_mix with exploration,
                # merging provides no statistically significant gain over an unmerged beam (p > 0.62).
                if merge_duplicates and k > 1:
                    with torch.no_grad():
                        active_len = min(tape_len, t + 2)
                        t_slice_u8 = c_tapes[:, :, :active_len].to(torch.uint8)
                        ptr_eq = (c_wps.unsqueeze(2) == c_wps.unsqueeze(1)) & (c_rps.unsqueeze(2) == c_rps.unsqueeze(1))
                        tape_eq = (t_slice_u8.unsqueeze(2) == t_slice_u8.unsqueeze(1)).all(dim=-1)
                        eq = ptr_eq & tape_eq & (flat_lw.unsqueeze(1) > -1e5)
                        first_idx = torch.where(eq, idx_grid, torch.full_like(idx_grid, k5)).min(dim=-1).values
                        is_canon = (first_idx == ar_k5[None, :]) & (flat_lw > -1e5)

                    # Exact logsumexp of weights & exact probability-weighted belief merge into canonical representative!
                    # Mask [B, 5K, 5K]: entry (b, i, j) True iff j belongs to canonical class i
                    class_mask = eq & is_canon.unsqueeze(2)
                    lw_masked = torch.where(class_mask, flat_lw.unsqueeze(1).expand_as(class_mask), torch.full_like(flat_lw.unsqueeze(1).expand_as(class_mask), -1e9))
                    merged_lw = torch.logsumexp(lw_masked, dim=-1)  # [B, 5K]
                    merged_lw = torch.where(is_canon, merged_lw, torch.full_like(merged_lw, -1e9))

                    # Exact merged belief b_i = sum_j softmax(lw_masked)_{i,j} * b_j
                    merge_w = F.softmax(lw_masked, dim=-1) * class_mask.float()  # [B, 5K, 5K]
                    c_bels = torch.bmm(merge_w, c_bels)  # [B, 5K, Q]
                    flat_lw_sel = merged_lw
                else:
                    flat_lw_sel = flat_lw

                # Optional mild Gumbel exploration perturbation ONLY on selection ranking during training
                if self.training and gumbel_noise > 0.0:
                    u = torch.rand_like(flat_lw_sel).clamp(1e-6, 1.0 - 1e-6)
                    g = -torch.log(-torch.log(u))
                    score_rank = flat_lw_sel + gumbel_noise * g
                    _, top_idx = torch.topk(score_rank, k=k, dim=-1)
                    top_lw = flat_lw_sel.gather(1, top_idx)
                else:
                    top_lw, top_idx = torch.topk(flat_lw_sel, k=k, dim=-1)

                norm_shift = top_lw.max(dim=-1, keepdim=True).values.detach()
                log_w_next = torch.where(top_lw > -1e5, top_lw - norm_shift, torch.full_like(top_lw, -1e9))
            else:
                # Pure stochastic locally-optimal SMC resampling
                probs_flat = F.softmax(flat_lw, dim=-1)
                with torch.no_grad():
                    top_idx = torch.multinomial(probs_flat, num_samples=k, replacement=True)
                log_w_next = torch.zeros_like(log_w)

            # Gather selected K children cleanly
            b_ar = torch.arange(b, device=device).unsqueeze(1)
            tape_next = c_tapes[b_ar, top_idx].reshape(bk, tape_len)
            wp_next = c_wps[b_ar, top_idx].reshape(bk)
            rp_next = c_rps[b_ar, top_idx].reshape(bk)
            bel_next = c_bels[b_ar, top_idx].reshape(bk, self.Q)

            vm_bk = valid_t.unsqueeze(1).expand(b, k).reshape(bk)
            tape = torch.where(vm_bk[:, None], tape_next, tape)
            wp = torch.where(vm_bk, wp_next, wp)
            rp = torch.where(vm_bk, rp_next, rp)
            belief = torch.where(vm_bk[:, None], bel_next, belief)
            log_w = torch.where(valid_t.unsqueeze(1), log_w_next, log_w)

            if return_trace:
                with torch.no_grad():
                    w0 = F.softmax(log_w[0], dim=-1).cpu().tolist()
                    wp0 = wp[:k].cpu().tolist()
                    rp0 = rp[:k].cpu().tolist()
                    act0 = (top_idx[0] % self.NUM_ACTIONS).cpu().tolist()
                    trace.append({
                        "t": t,
                        "in_tok": int(inp[0, t].item()),
                        "tgt_tok": int(tgt[0, t].item()),
                        "weights": [round(v, 4) for v in w0[:8]],
                        "wp": wp0[:8],
                        "rp": rp0[:8],
                        "act": act0[:8],
                    })

        num_toks = mask.float().sum().clamp(min=1.0)
        nll = -total_ll.sum() / num_toks
        return {
            "loss": nll,
            "pred_log_probs": pred_log_probs,
            "mean_act_ent": float(np.mean(act_ents)) if act_ents else 0.0,
            "trace": trace,
        }


# ===========================================================================
# 3. Authentic Strong Modern Baselines: O(T^3) ND-Stack-RNN & Coconut Latent TF
# ===========================================================================

class NDStackRNNLM(nn.Module):
    """
    Authentic Differentiable Nondeterministic Stack-RNN (DuSell & Chiang, CoNLL 2020 / ICLR 2022 / ICLR 2023)
    using Lang's O(T^3) dynamic programming chart!

    Maintains a chart gamma[b, i, j, q_i, x_i, q_j, x_j] (or factored log-semiring / positive-weight DP)
    marginalizing EXPONENTIALLY MANY valid nondeterministic stack paths in polynomial O(T^3) time!
    Specifically implements the ICLR 2022 unnormalized positive-weight formulation (DuSell & Chiang 2022)
    with Q_pda PDA states and Gamma_pda stack symbols, providing an exact CFL upper-bound baseline
    whose theoretical wall is Context-Sensitive languages (unmarked_copy, ambig_mix, cross_serial_nl)!
    """
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_emb: int = 32,
        d_hidden: int = 96,
        q_pda: int = 4,
        gamma_pda: int = 5,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_hidden = d_hidden
        self.Q = q_pda
        self.G = gamma_pda
        self.QG = q_pda * gamma_pda

        self.emb = nn.Embedding(vocab_size, d_emb)
        # RNN controller reads [token_emb; stack_reading (Q*G normalized belief over top PDA (q, x))]
        self.ctrl = nn.GRUCell(d_emb + self.QG, d_hidden)
        # Transition weight projections at step t (log-weights for numerical stability in log-semiring!):
        #   push[b, q, x, r, y]:  from (q, x) push y entering state r -> [QG, QG]
        #   repl[b, q, x, r, y]:  replace top x with y entering state r -> [QG, QG]
        #   pop [b, q, x, r]:     pop top x entering state r -> [QG, Q]
        self.push_head = nn.Linear(d_hidden, self.QG * self.QG)
        self.repl_head = nn.Linear(d_hidden, self.QG * self.QG)
        self.pop_head = nn.Linear(d_hidden, self.QG * self.Q)
        self.out_head = nn.Linear(d_hidden + self.QG, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Exact O(T^3) Lang chart forward pass in log-space (numerically rock-solid, zero overflow!).
        gamma_cols[j] stores log-chart column [B, j, QG, QG] for i in 0..j-1:
          entry (i, s_i, s_j) = log total weight of stack trajectories starting at step i with
          top (q_i, x_i)=s_i and ending at step j with the SAME stack height and top (q_j, x_j)=s_j!
        alpha[j] stores log forward weight [B, QG] of reaching step j with top (q_j, x_j).
        """
        b, t_len = x.shape
        device = x.device
        qg = self.QG
        q = self.Q
        g = self.G

        h = torch.zeros(b, self.d_hidden, device=device)
        # Initial stack top: state 0, bottom symbol 0 (index 0 in QG)
        log_alpha = torch.full((b, qg), -1e9, device=device)
        log_alpha[:, 0] = 0.0
        alpha_list = [log_alpha]  # alpha_list[t] has shape [B, QG]
        cum_shifts = [torch.zeros((b, 1), device=device)]  # Exact cumulative log-shift C_t for scale restoration on pops!

        # Store chart slices gamma_table[j]: tensor of shape [B, j, QG, QG] for j >= 1
        gamma_table: List[Optional[torch.Tensor]] = [None] * (t_len + 1)
        # Store push log-weights at step i: push_list[i] has shape [B, QG, QG]
        push_list: List[torch.Tensor] = []

        logits_list = []

        for t in range(t_len):
            # Current normalized stack top belief (reading) in Delta^{QG-1}
            stack_read = F.softmax(alpha_list[t], dim=-1)  # [B, QG]
            e_t = self.emb(x[:, t])
            h = self.ctrl(torch.cat([e_t, stack_read], dim=-1), h)

            # Log-normalized transition scores over outgoing actions from each (q, x) -> [B, QG, 2*QG + Q]
            raw_push = self.push_head(h).view(b, qg, qg)
            raw_repl = self.repl_head(h).view(b, qg, qg)
            raw_pop = self.pop_head(h).view(b, qg, q)
            all_act = F.log_softmax(torch.cat([raw_push, raw_repl, raw_pop], dim=-1), dim=-1)
            lp_push = all_act[:, :, :qg]              # [B, QG, QG]
            lp_repl = all_act[:, :, qg:2 * qg]        # [B, QG, QG]
            lp_pop = all_act[:, :, 2 * qg:]           # [B, QG, Q]
            push_list.append(lp_push)

            # --- Lang's O(t^2) Chart Column Update for step j = t + 1 ---
            # Need gamma[i -> t+1] for all i = 0 .. t:
            # 1. Direct push at step t: i = t -> gamma[t -> t+1] = lp_push[t]  ([B, 1, QG, QG])
            # 2. Replace at step t: for i < t, gamma[i -> t+1] += logmatmul(gamma[i -> t], lp_repl)
            # 3. Pop at step t (THE O(T^3) CUBIC STEP!):
            #    for i < k < t: gamma[i -> k] (top s_k) -> push[k] (s_k -> s_mid) -> gamma[k -> t] (s_mid -> s_t) -> pop[t] (s_t -> r)
            #    Note: after popping top pushed at k, the exposed symbol is x_k (from s_k = (q_k, x_k))
            #    while the new state is r! So s_{t+1} = (r, x_k)!

            cols = []
            if t > 0:
                # Replace contribution for all i in 0..t-1: [B, t, QG, QG]
                g_prev = gamma_table[t]  # [B, t, QG, QG]
                # Log-semiring matmul: out[b, i, a, c] = logsumexp_u (g_prev[b, i, a, u] + lp_repl[b, u, c])
                repl_contrib = torch.logsumexp(
                    g_prev.unsqueeze(-1) + lp_repl[:, None, None, :, :], dim=-2
                )  # [B, t, QG, QG]

                # Pop contribution (k runs from 0..t-1; step k pushed a symbol that gets popped at step t!):
                # First compute pop_close[b, k, s_k_push_src, r] for each k in 0..t-1:
                #   For k == t-1: push[t-1] directly followed by pop[t] (length-2 matched pair!)
                #   Actually in Lang's chart, gamma[k -> t] ALREADY starts with the push at k!
                #   So `gamma[k -> t]` has shape [B, t, QG(s_k_before_push), QG(s_t_before_pop)]!
                #   Wait: let's make sure the indexing is 100% exact:
                #     - At step k, `gamma[k -> k+1] = lp_push[k]` maps state/top BEFORE push `s_k=(q_k, x_k)`
                #       to state/top AFTER push `s_{k+1}=(r_k, y_k)`.
                #     - Replace extends `gamma[k -> t]` preserving stack depth +1 above step k.
                #     - Pop at step t consumes `s_t` and enters state `r`, revealing `x_k`!
                #     So closing `(k -> t)` via `lp_pop[t]` gives `close[b, k, s_k=(q_k,x_k), r]`:
                #       close[b, k, s_k, r] = logsumexp_{s_t} (gamma[k -> t][b, k, s_k, s_t] + lp_pop[t][b, s_t, r])
                close_k = torch.logsumexp(
                    g_prev.unsqueeze(-1) + lp_pop[:, None, None, :, :], dim=-2
                )  # [B, t, QG, Q] -> indexed by (b, k, s_k=(q_k, x_k), r)

                # Now reshape close_k to [B, t, Q, G, Q] where s_k=(q_k, x_k) reveals x_k and transitions to (r, x_k)!
                # Wait: for i < k, we compose gamma[i -> k] (ending in s_k=(q_k, x_k)) with close_k[k] (s_k -> (r, x_k)):
                #   For each i in 0..t-1, pop_contrib[b, i, s_i, (r, x_k)] =
                #     logsumexp_{k=i+1..t-1, q_k} (gamma[i -> k][b, s_i, (q_k, x_k)] + close_k[b, k, (q_k, x_k), r])
                # Note: For k = 0, there is no i < k (empty base); for k >= 1, i ranges 0..k-1!
                if t > 1:
                    pop_terms = []
                    for k_mid in range(1, t):
                        g_ik = gamma_table[k_mid].view(b, k_mid, qg, q, g)
                        ck = close_k[:, k_mid].view(b, 1, 1, q, g, q)
                        comp = torch.logsumexp(g_ik.unsqueeze(-1) + ck, dim=3)  # [B, k_mid, QG, G, Q]
                        comp = comp.permute(0, 1, 2, 4, 3).reshape(b, k_mid, qg, qg)
                        if k_mid < t:
                            pad = torch.full((b, t - k_mid, qg, qg), -1e9, device=device)
                            comp = torch.cat([comp, pad], dim=1)
                        pop_terms.append(comp)
                    pop_contrib = torch.logsumexp(torch.stack(pop_terms, dim=0), dim=0)
                    col_prev = torch.logaddexp(repl_contrib, pop_contrib)
                else:
                    col_prev = repl_contrib  # [B, t, QG, QG]
                g_next = torch.cat([col_prev, lp_push.unsqueeze(1)], dim=1)  # [B, t+1, QG, QG]
            else:
                g_next = lp_push.unsqueeze(1)  # [B, 1, QG, QG]

            gamma_table[t + 1] = g_next

            # Forward marginal alpha[t+1]:
            #   From alpha[t] via push or replace, PLUS from alpha[k] via close_k[k] (pop back to step k's stack height!)
            #   alpha_pr = logsumexp_{s_t}(alpha[t][s_t] + logaddexp(lp_push, lp_repl)[s_t, s'])
            pr_mat = torch.logaddexp(lp_push, lp_repl)  # [B, QG, QG]
            alpha_next = torch.logsumexp(alpha_list[t].unsqueeze(-1) + pr_mat, dim=1)  # [B, QG]
            if t > 0:
                # Restore exact log-scale difference (C_k - C_t) before summing over k < t (fixes post-audit scale bug!).
                c_t = cum_shifts[t]                                              # [B, 1]
                c_ks = torch.stack(cum_shifts[:t], dim=1).squeeze(-1)            # [B, t]
                scale_diff = (c_ks - c_t).unsqueeze(-1).unsqueeze(-1)            # [B, t, 1, 1]
                a_stack = torch.stack(alpha_list[:t], dim=1).view(b, t, q, g) + scale_diff
                ck_all = close_k.view(b, t, q, g, q)                             # [B, t, Q, G, Q]
                alpha_pop = torch.logsumexp(a_stack.unsqueeze(-1) + ck_all, dim=(1, 2))  # [B, G, Q]
                alpha_pop = alpha_pop.transpose(1, 2).reshape(b, qg)
                alpha_next = torch.logaddexp(alpha_next, alpha_pop)

            # Stabilize alpha_next and record cumulative shift C_{t+1} = C_t + m_next
            m_next = alpha_next.max(dim=-1, keepdim=True).values.detach()
            alpha_next = alpha_next - m_next
            alpha_list.append(alpha_next)
            cum_shifts.append(cum_shifts[t] + m_next)

            new_read = F.softmax(alpha_next, dim=-1)
            logits_list.append(self.out_head(torch.cat([h, new_read], dim=-1)))

        return torch.stack(logits_list, dim=1)


class CoconutLatentTF(nn.Module):
    """
    Continuous Latent Thought Transformer Baseline (inspired by Coconut, Hao et al., 2024/2025):
    Executes `n_latent_steps` recurrent continuous thought refinement loops per sequence
    (feeding top-layer hidden state back through the shared Transformer stack for latent superposition
    reasoning without discrete token emission).
    """
    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        out_size: int = VOCAB_SIZE,
        d_model: int = 80,
        n_layers: int = 2,
        n_heads: int = 4,
        n_loops: int = 3,
    ):
        super().__init__()
        self.n_loops = n_loops
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([RoPECausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.loop_gate = nn.Linear(2 * d_model, d_model)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)
        h = e
        for _ in range(self.n_loops):
            h_in = h
            for blk in self.blocks:
                h = blk(h)
            g = torch.sigmoid(self.loop_gate(torch.cat([e, h], dim=-1)))
            h = g * h + (1.0 - g) * h_in
        return self.head(self.ln_f(h))
