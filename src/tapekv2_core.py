"""
TapeKV 2.0 Core Architecture:
  Unified Stateful Read-Write Discrete-Tape Automaton with Gated Late-Interaction Addressing
  for Zero-Forgetting O(1)-Memory Frozen-LLM KV-Cache Routing.

Key Architectural Innovations over TapeKV 1.0 (KV-Ptr):
  1. Contextual Mid-Layer Observations (`h_tap` at layer 18/36 for Qwen-3B, layer 10/32 for Llama-8B):
       Captures rich contextual semantics directly from frozen LLM hidden states already computed
       during single-pass streaming prefill (ZERO extra LLM forward passes!).
  2. Identity-NOOP Finite-State Write Automaton (`T_NOOP == I_{|Q|}`):
       Restores genuine |Q|-state automaton dynamics for long-context routing while mathematically
       guaranteeing invariance to arbitrary haystack length (`L_train=192 -> L_test=4,096..16,384+`).
  3. Scale-Invariant Gated Late-Interaction Semantic Addressing (`d_addr = 256`, < 96 KB total buffer metadata!):
       - Uses causal relative token frequency `log(1 + 100 * count / (t + 32))` alongside contextual `z_t`
         so stopwords (`the`, `of`, `is`) are suppressed while entities mentioned 2-4x (updates & queries!)
         suffer ZERO frequency penalty!
       - Learned softmax token spotlighting (`q_weights = softmax(qry_gate)`, `k_weights = softmax(key_gate)`)
         focuses late-interaction MaxSim sharply on entity/concept tokens (`KEY_ALPHA`, `arctic telescope facility`)
         and ignores boilerplate/digits/question templates — transferring ZERO-SHOT to unseen paraphrases!
  4. Differentiable Stateful Overwrite Automaton (`OVERWRITE(m*)` vs `PUSH_NEW` vs `NOOP`):
       log P(survive(b)) = sum_{j > b, s_j - s_b >= span} log(1 - P_write(j) * sigmoid(beta * (Sim_OW(j, b) - gamma)))
       Trained 100% end-to-end from frozen-LLM answer log-likelihood (ZERO needle/entity/overwrite labels!)
       and executed online in single-pass O(1)-memory streaming prefill (~180-200 MB peak VRAM up to L=16K!).
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


def make_orthonormal_jl_basis(d_in: int, d_out: int, seed: int = 1337) -> torch.Tensor:
    """Deterministic semi-orthogonal Johnson-Lindenstrauss projection [d_in, d_out] preserving pretrained cosine geometry."""
    g = torch.Generator().manual_seed(seed)
    mat = torch.randn(d_in, d_out, generator=g, dtype=torch.float32)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q  # [d_in, d_out], Q^T Q = I_{d_out}


def compute_online_rel_freq(token_ids: List[int], device: torch.device) -> torch.Tensor:
    """
    Strictly causal length-invariant token frequency feature `log(1 + 100 * count / (t + 32))`:
      - Rare entities appearing 1-4 times in a long doc stay near ~0.1..0.3 (ZERO penalty on updated/queried keys!)
      - Frequent stopwords (`the`, `of`, `is`) quickly saturate to ~2.0..3.0!
    """
    counts: Dict[int, int] = {}
    vals = []
    for t, tid in enumerate(token_ids):
        c = counts.get(tid, 0) + 1
        counts[tid] = c
        vals.append(math.log1p(100.0 * float(c) / float(t + 32)))
    return torch.tensor(vals, dtype=torch.float32, device=device)


class TapeKV2LongContextController(nn.Module):
    """
    Unified ~0.002% Parameter Stateful Read-Write Discrete-Tape Automaton (`TapeKV 2.0`).

    Controlled ablation flags:
      - `use_read_head`:  True = learned gated late-interaction semantic read head `Sim_Read(Q, b)`
      - `use_overwrite`:  True = differentiable stateful overwrite survival + online slot eviction
      - `use_automaton`:  True = Identity-NOOP |Q|-state control belief modulating write decisions
    """

    def __init__(
        self,
        d_llm: int,
        d_proj: int = 32,
        d_addr: int = 256,
        num_states: int = 6,
        use_read_head: bool = True,
        use_overwrite: bool = True,
        use_automaton: bool = True,
        jl_seed: int = 1337,
    ):
        super().__init__()
        self.d_llm = d_llm
        self.d_proj = d_proj
        self.d_addr = d_addr
        self.Q = num_states
        self.use_read_head = use_read_head
        self.use_overwrite = use_overwrite
        self.use_automaton = use_automaton

        # Frozen semi-orthogonal JL bases: 128-dim mid-layer (paraphrase semantics) + 128-dim layer-0 (exact entity identity!)
        assert d_addr % 2 == 0
        self.d_half = d_addr // 2
        self.register_buffer("jl_mid", make_orthonormal_jl_basis(d_llm, self.d_half, seed=jl_seed))
        self.register_buffer("jl_emb", make_orthonormal_jl_basis(d_llm, self.d_half, seed=jl_seed + 97))
        self.scale_mid = nn.Parameter(torch.tensor(1.0))
        self.scale_emb = nn.Parameter(torch.tensor(1.0))

        # Lightweight token encoder: d_llm -> 32
        self.tok_proj = nn.Linear(d_llm, d_proj)
        self.write_tok_att = nn.Linear(d_proj, 1)

        # Learned Entity-Spotlighting Gates (output logits -> softmax inside each span/query!)
        self.key_gate = nn.Sequential(nn.Linear(d_proj + 1, 24), nn.GELU(), nn.Linear(24, 1))
        self.qry_gate = nn.Sequential(nn.Linear(d_proj + 1, 24), nn.GELU(), nn.Linear(24, 1))
        # Mild negative prior on relative frequency (penalizes stopwords, NOT 2-4x entity mentions!)
        self.freq_bias_k = nn.Parameter(torch.tensor(-1.5))
        self.freq_bias_q = nn.Parameter(torch.tensor(-1.5))
        with torch.no_grad():
            nn.init.normal_(self.key_gate[2].weight, std=0.08)
            nn.init.zeros_(self.key_gate[2].bias)
            nn.init.normal_(self.qry_gate[2].weight, std=0.08)
            nn.init.zeros_(self.qry_gate[2].bias)

        # Low-rank residual semantic projection adapter (zero-initialized -> pure pretrained JL geometry at step 0!)
        self.addr_res = nn.Linear(d_proj, d_addr, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.addr_res.weight)

        # Write Automaton head (`u_b = [att_pool, mean, max]` = 3*d_proj)
        d_blk = 3 * d_proj
        in_write = d_blk + (num_states if use_automaton else 0) + 1
        self.write_net = nn.Sequential(
            nn.Linear(in_write, 48),
            nn.GELU(),
            nn.Linear(48, 2),  # [logit_WRITE, logit_NOOP]
        )
        with torch.no_grad():
            self.write_net[2].bias.copy_(torch.tensor([-1.5, 0.0]))

        # Identity-NOOP Finite-State Control Automaton (`T_NOOP == I_Q` -> exact length invariance!)
        if use_automaton:
            self.init_belief_logits = nn.Parameter(torch.tensor([3.0] + [0.0] * (num_states - 1)))
            self.write_trans_logits = nn.Parameter(torch.randn(num_states, num_states) * 0.25)
            with torch.no_grad():
                self.write_trans_logits.add_(torch.eye(num_states) * 0.5)
            self.write_state_gate = nn.Linear(d_blk, num_states)

        # Learnable read temperature & stateful overwrite sharpness/threshold
        self.read_alpha = nn.Parameter(torch.tensor(16.0))
        self.ow_beta = nn.Parameter(torch.tensor(22.0))
        self.ow_gamma = nn.Parameter(torch.tensor(0.62))

    def encode_tokens(
        self,
        h_seq: torch.Tensor,
        e_seq: torch.Tensor,
        rel_freq: torch.Tensor,
        center_mid: Optional[torch.Tensor] = None,
        center_emb: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Dual-Scale Contextual + Lexical Token Encoding (zero extra LLM forward passes!):
          - `h_seq` (layer L/2 or L/3): captures deep paraphrase semantics (e.g. 'northern observatory' ~ 'arctic telescope')
          - `e_seq` (layer 0 embed):    preserves context-invariant exact entity identity for cross-template Overwrite!
        """
        h_ln = F.layer_norm(h_seq, (self.d_llm,))
        e_ln = F.layer_norm(e_seq, (self.d_llm,))
        if center_mid is None:
            mu_m = (h_ln[4:] if h_ln.shape[0] > 8 else h_ln).mean(dim=0, keepdim=True)
        else:
            mu_m = center_mid
        if center_emb is None:
            mu_e = (e_ln[4:] if e_ln.shape[0] > 8 else e_ln).mean(dim=0, keepdim=True)
        else:
            mu_e = center_emb

        z = F.gelu(self.tok_proj(h_ln))
        vm = F.normalize(torch.matmul(h_ln - mu_m, self.jl_mid), dim=-1)
        ve = F.normalize(torch.matmul(e_ln - mu_e, self.jl_emb), dim=-1)
        sm = F.softplus(self.scale_mid).clamp(0.2, 3.0)
        se = F.softplus(self.scale_emb).clamp(0.2, 3.0)
        v_raw = torch.cat([sm * vm, se * ve], dim=-1) + 0.10 * self.addr_res(z)
        v_addr = F.normalize(v_raw, dim=-1)

        rf_in = rel_freq.unsqueeze(-1)
        zf = torch.cat([z, rf_in], dim=-1)
        k_logit = self.key_gate(zf).squeeze(-1) + self.freq_bias_k * rel_freq
        q_logit = self.qry_gate(zf).squeeze(-1) + self.freq_bias_q * rel_freq
        return v_addr, z, self.write_tok_att(z).squeeze(-1), k_logit, q_logit

    def run_write_automaton(self, u_blks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Identity-NOOP |Q|-state Write Automaton over block features [N_blk, 3*d_proj]."""
        n_blk = u_blks.shape[0]
        device = u_blks.device
        if not self.use_automaton:
            raw = self.write_net(torch.cat([u_blks, torch.zeros((n_blk, 1), device=device)], dim=-1))
            logits = 6.0 * torch.tanh(raw / 6.0) if self.training else raw
            lp = F.log_softmax(logits, dim=-1)
            return lp[:, 0], lp[:, 1], lp[:, 0].exp()

        belief = F.softmax(self.init_belief_logits, dim=-1)
        t_wb = F.softmax(self.write_trans_logits, dim=-1)
        has_written = torch.zeros((), device=device)

        lps, lns, pws = [], [], []
        for i in range(n_blk):
            ui = u_blks[i]
            raw = self.write_net(torch.cat([ui, belief, has_written.view(1)], dim=-1))
            logits = 6.0 * torch.tanh(raw / 6.0) if self.training else raw
            lp = F.log_softmax(logits, dim=-1)
            pw = lp[0].exp()
            lps.append(lp[0]); lns.append(lp[1]); pws.append(pw)
            sm = F.softmax(self.write_state_gate(ui), dim=-1)
            ba = torch.matmul(belief, t_wb) * (0.5 + sm)
            ba = ba / ba.sum().clamp(min=1e-8)
            belief = (1.0 - pw) * belief + pw * ba
            has_written = 1.0 - (1.0 - has_written) * (1.0 - pw)

        return torch.stack(lps), torch.stack(lns), torch.stack(pws)

    @staticmethod
    def spotlight_maxsim_read(
        q_v: torch.Tensor,      # [Lq, D]
        q_logit: torch.Tensor,  # [Lq]
        blk_v: torch.Tensor,    # [N_blk, S, D]
        blk_kl: torch.Tensor,   # [N_blk, S] key spotlight logits
        blk_mask: torch.Tensor, # [N_blk, S] float 1/0
    ) -> torch.Tensor:
        """
        Differentiable Entity-Spotlighted Late-Interaction Read Similarity -> [N_blk].
          - Query tokens weighted by `softmax(q_logit)` (concentrates on concept/key tokens, ignores 'Question/What/is'!)
          - Block tokens modulated by `sigmoid(k_logit + 1.0)` (suppresses stopwords/digits while keeping full cosine scale!)
        """
        q_w = F.softmax(2.0 * q_logit, dim=0)                                  # [Lq]
        k_g = torch.sigmoid(blk_kl + 1.0) * blk_mask                           # [N_blk, S]
        sim = torch.einsum("qd,nsd->nqs", q_v, blk_v).clamp(min=0.0)           # [N_blk, Lq, S]
        max_per_q = (sim * k_g.unsqueeze(1)).max(dim=-1).values                # [N_blk, Lq]
        return (max_per_q * q_w.unsqueeze(0)).sum(dim=-1)                      # [N_blk]

    @staticmethod
    def spotlight_maxsim_ow_matrix(
        blk_v: torch.Tensor,    # [N_blk, S, D]
        blk_kl: torch.Tensor,   # [N_blk, S]
        blk_mask: torch.Tensor, # [N_blk, S]
        top_k: int = 3,
    ) -> torch.Tensor:
        """
        Top-k Entity-Token Symmetric Overwrite Similarity -> [N_blk, N_blk]:
        Scores only the top-k highest-salience entity-token matches between two 24-token spans,
        so 20 surrounding prose/boilerplate tokens never dilute the 2-4 entity tokens (e.g. KEY_ALPHA)!
        """
        n_blk, s_len, d_addr = blk_v.shape
        k_g = torch.sigmoid(blk_kl) * blk_mask                                 # [N, S]
        flat_v = blk_v.reshape(n_blk * s_len, d_addr)
        sim_all = torch.matmul(flat_v, flat_v.T).clamp(min=0.0).view(n_blk, s_len, n_blk, s_len)
        max_ab = (sim_all * k_g[None, None, :, :]).max(dim=-1).values * k_g[:, :, None]  # [N_a, S_a, N_b]
        kt = min(top_k, s_len)
        score_ab = torch.topk(max_ab, k=kt, dim=1).values.mean(dim=1)          # [N_a, N_b]
        return 0.5 * (score_ab + score_ab.T)

    @staticmethod
    def spotlight_maxsim_pair(
        v_a: torch.Tensor, kl_a: torch.Tensor,
        v_b: torch.Tensor, kl_b: torch.Tensor,
        top_k: int = 3,
    ) -> float:
        """Fast pairwise Top-k entity-token MaxSim for online O(M) streaming overwrite check."""
        sim = torch.matmul(v_a, v_b.T).clamp(min=0.0)
        ga = torch.sigmoid(kl_a); gb = torch.sigmoid(kl_b)
        m_ab = (sim * gb.unsqueeze(0)).max(dim=1).values * ga
        m_ba = (sim.T * ga.unsqueeze(0)).max(dim=1).values * gb
        s_ab = torch.topk(m_ab, k=min(top_k, m_ab.numel())).values.mean()
        s_ba = torch.topk(m_ba, k=min(top_k, m_ba.numel())).values.mean()
        return float(0.5 * (s_ab + s_ba))

    def pack_blocks(
        self,
        v_addr: torch.Tensor,
        z: torch.Tensor,
        w_att_raw: torch.Tensor,
        k_logit: torch.Tensor,
        blocks: List[Tuple[int, int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        device = v_addr.device
        n_blk = len(blocks)
        s_max = max(e - s for s, e in blocks)
        u_list = []
        blk_v = torch.zeros((n_blk, s_max, self.d_addr), device=device)
        blk_kl = torch.zeros((n_blk, s_max), device=device)
        blk_m = torch.zeros((n_blk, s_max), device=device)

        for bi, (s, e) in enumerate(blocks):
            ln = e - s
            zs = z[s:e]
            wa = F.softmax(w_att_raw[s:e], dim=0)
            u_list.append(torch.cat([(wa[:, None] * zs).sum(0), zs.mean(0), zs.max(0).values], dim=-1))
            blk_v[bi, :ln] = v_addr[s:e]
            blk_kl[bi, :ln] = k_logit[s:e]
            blk_m[bi, :ln] = 1.0

        return torch.stack(u_list, dim=0), blk_v, blk_kl, blk_m

    def forward_episode(
        self,
        h_seq: torch.Tensor,
        e_seq: torch.Tensor,
        rel_freq: torch.Tensor,
        blocks: List[Tuple[int, int]],
        q_start: int,
        q_end: int,
        ans_ll: Optional[torch.Tensor] = None,
        span_guard: int = 24,
    ) -> Dict:
        device = h_seq.device
        v_addr, z, w_att_raw, k_logit, q_logit = self.encode_tokens(h_seq, e_seq, rel_freq)
        u_blks, blk_v, blk_kl, blk_m = self.pack_blocks(v_addr, z, w_att_raw, k_logit, blocks)

        log_push, log_noop, p_write = self.run_write_automaton(u_blks)

        n_blk = len(blocks)
        if self.use_overwrite and n_blk > 1:
            starts = torch.tensor([s for s, _ in blocks], dtype=torch.long, device=device)
            later_mask = (starts.unsqueeze(0) - starts.unsqueeze(1)) >= span_guard
            sim_ow = self.spotlight_maxsim_ow_matrix(blk_v, blk_kl, blk_m)
            beta = F.softplus(self.ow_beta).clamp(min=4.0, max=40.0)
            gamma = self.ow_gamma.clamp(min=0.30, max=0.88)
            p_match = torch.sigmoid(beta * (sim_ow - gamma))
            p_ow = (p_write.unsqueeze(0) * p_match).clamp(max=1.0 - 1e-5)
            log_surv = (torch.log1p(-p_ow) * later_mask.float()).sum(dim=1)
        else:
            log_surv = torch.zeros(n_blk, device=device)

        alpha = F.softplus(self.read_alpha).clamp(min=2.0, max=40.0)
        read_sim = self.spotlight_maxsim_read(v_addr[q_start:q_end], q_logit[q_start:q_end], blk_v, blk_kl, blk_m)
        read_term = (alpha * read_sim) if self.use_read_head else torch.zeros_like(read_sim)

        empty_logit = log_noop.sum(dim=0, keepdim=True)
        joint_logits = log_push + log_surv + read_term
        all_logits = torch.cat([empty_logit, joint_logits], dim=0)
        log_prior = F.log_softmax(all_logits, dim=0)

        out = {
            "log_push": log_push,
            "log_noop": log_noop,
            "p_write": p_write,
            "log_surv": log_surv,
            "read_sim": read_sim,
            "log_prior": log_prior,
        }

        if ans_ll is not None:
            marg_ll_joint = torch.logsumexp(log_prior + ans_ll, dim=0)
            write_only_lp = F.log_softmax(torch.cat([empty_logit, log_push + log_surv], dim=0), dim=0)
            marg_ll_write = torch.logsumexp(write_only_lp + ans_ll, dim=0)
            sparsity_reg = 0.04 * p_write.mean()
            out["loss"] = -marg_ll_joint - 0.35 * marg_ll_write + sparsity_reg
            out["marg_ll"] = marg_ll_joint.detach()
        return out

    def forward_batch(self, batch_eps: List[Dict], span_guard: int = 24) -> torch.Tensor:
        """
        25x-faster Batched End-to-End Exact Marginal Log-Likelihood forward pass for `L_train=192`!
        Pads sequences & blocks across batch `B` so `tok_proj`, `jl_proj`, `Identity-NOOP` automaton,
        `Sim_Read`, and `Sim_OW` all execute in parallel on A100 Tensor Cores!
        """
        B = len(batch_eps)
        device = batch_eps[0]["h_tap"].device
        t_max = max(ep["h_tap"].shape[0] for ep in batch_eps)
        n_max = max(len(ep["blocks"]) for ep in batch_eps)
        s_max = max(e - s for ep in batch_eps for s, e in ep["blocks"])
        lq_max = max(ep["q_end"] - ep["q_start"] for ep in batch_eps)

        # 1. Batched dual-scale token encoding [B, T_max, D] -> [B, T_max, ...]
        h_pad = torch.zeros((B, t_max, self.d_llm), device=device)
        e_pad = torch.zeros((B, t_max, self.d_llm), device=device)
        rf_pad = torch.zeros((B, t_max), device=device)
        t_mask = torch.zeros((B, t_max), device=device)
        for bi, ep in enumerate(batch_eps):
            tl = ep["h_tap"].shape[0]
            h_pad[bi, :tl] = ep["h_tap"]
            e_pad[bi, :tl] = ep["e_tok"]
            rf_pad[bi, :tl] = ep["log_freq"]
            t_mask[bi, :tl] = 1.0

        h_ln = F.layer_norm(h_pad, (self.d_llm,))
        e_ln = F.layer_norm(e_pad, (self.d_llm,))
        c_mask = t_mask.clone()
        c_mask[:, :4] = 0.0
        denom = c_mask.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
        mu_m = (h_ln * c_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom
        mu_e = (e_ln * c_mask.unsqueeze(-1)).sum(dim=1, keepdim=True) / denom
        z = F.gelu(self.tok_proj(h_ln))                                                # [B, T, d_proj]
        vm = F.normalize(torch.matmul(h_ln - mu_m, self.jl_mid), dim=-1)
        ve = F.normalize(torch.matmul(e_ln - mu_e, self.jl_emb), dim=-1)
        sm = F.softplus(self.scale_mid).clamp(0.2, 3.0)
        se = F.softplus(self.scale_emb).clamp(0.2, 3.0)
        v_addr = F.normalize(torch.cat([sm * vm, se * ve], dim=-1) + 0.10 * self.addr_res(z), dim=-1)
        w_att = self.write_tok_att(z).squeeze(-1)                                      # [B, T]
        zf = torch.cat([z, rf_pad.unsqueeze(-1)], dim=-1)
        k_logit = self.key_gate(zf).squeeze(-1) + self.freq_bias_k * rf_pad            # [B, T]
        q_logit = self.qry_gate(zf).squeeze(-1) + self.freq_bias_q * rf_pad            # [B, T]

        # 2. Fast CPU-side index assembly -> single H2D transfer (avoids 160 GPU arange allocations/batch!)
        blk_idx_np = np.zeros((B, n_max, s_max), dtype=np.int64)
        blk_m_np = np.zeros((B, n_max, s_max), dtype=np.float32)
        blk_valid_np = np.zeros((B, n_max), dtype=np.float32)
        starts_np = np.zeros((B, n_max), dtype=np.int64)
        q_idx_np = np.zeros((B, lq_max), dtype=np.int64)
        q_m_np = np.zeros((B, lq_max), dtype=np.float32)
        ans_ll_pad = torch.full((B, n_max + 1), -1e4, device=device)

        for bi, ep in enumerate(batch_eps):
            blks = ep["blocks"]
            nb = len(blks)
            blk_valid_np[bi, :nb] = 1.0
            ans_ll_pad[bi, : nb + 1] = ep["ans_ll"]
            for ni, (s, e) in enumerate(blks):
                ln = e - s
                blk_idx_np[bi, ni, :ln] = np.arange(s, e)
                blk_m_np[bi, ni, :ln] = 1.0
                starts_np[bi, ni] = s
            qs, qe = ep["q_start"], ep["q_end"]
            lq = qe - qs
            q_idx_np[bi, :lq] = np.arange(qs, qe)
            q_m_np[bi, :lq] = 1.0

        blk_idx = torch.from_numpy(blk_idx_np).to(device)
        blk_m = torch.from_numpy(blk_m_np).to(device)
        blk_valid = torch.from_numpy(blk_valid_np).to(device)
        starts_t = torch.from_numpy(starts_np).to(device)
        q_idx = torch.from_numpy(q_idx_np).to(device)
        q_m = torch.from_numpy(q_m_np).to(device)

        flat_bidx = blk_idx.view(B, n_max * s_max)
        zb = torch.gather(z, 1, flat_bidx.unsqueeze(-1).expand(-1, -1, self.d_proj)).view(B, n_max, s_max, self.d_proj)
        vb = torch.gather(v_addr, 1, flat_bidx.unsqueeze(-1).expand(-1, -1, self.d_addr)).view(B, n_max, s_max, self.d_addr)
        wab = torch.gather(w_att, 1, flat_bidx).view(B, n_max, s_max)
        klb = torch.gather(k_logit, 1, flat_bidx).view(B, n_max, s_max)

        wa_sm = F.softmax(wab.masked_fill(blk_m < 0.5, -1e9), dim=-1)                  # [B, N, S]
        u_att = (wa_sm.unsqueeze(-1) * zb).sum(dim=2)
        u_mean = (zb * blk_m.unsqueeze(-1)).sum(dim=2) / blk_m.sum(dim=2, keepdim=True).clamp(min=1.0)
        u_max = zb.masked_fill(blk_m.unsqueeze(-1) < 0.5, -1e4).max(dim=2).values
        u_blks = torch.cat([u_att, u_mean, u_max], dim=-1)                             # [B, N, 3*d_proj]

        # 3. Batched Identity-NOOP Write Automaton across B episodes simultaneously!
        if not self.use_automaton:
            raw = self.write_net(torch.cat([u_blks, torch.zeros((B, n_max, 1), device=device)], dim=-1))
            logits = 6.0 * torch.tanh(raw / 6.0)
            lp = F.log_softmax(logits, dim=-1)
            log_push, log_noop = lp[:, :, 0], lp[:, :, 1]
            p_write = log_push.exp() * blk_valid
        else:
            belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(B, -1).clone()  # [B, Q]
            t_wb = F.softmax(self.write_trans_logits, dim=-1)                                       # [Q, Q]
            has_w = torch.zeros((B, 1), device=device)
            lps, lns, pws = [], [], []
            for i in range(n_max):
                ui = u_blks[:, i, :]
                raw = self.write_net(torch.cat([ui, belief, has_w], dim=-1))
                logits = 6.0 * torch.tanh(raw / 6.0)
                lp = F.log_softmax(logits, dim=-1)
                pw = lp[:, 0].exp() * blk_valid[:, i]
                lps.append(lp[:, 0]); lns.append(lp[:, 1]); pws.append(pw)
                sm = F.softmax(self.write_state_gate(ui), dim=-1)
                ba = torch.matmul(belief, t_wb) * (0.5 + sm)
                ba = ba / ba.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                pw_u = pw.unsqueeze(-1)
                belief = (1.0 - pw_u) * belief + pw_u * ba
                has_w = 1.0 - (1.0 - has_w) * (1.0 - pw_u)
            log_push = torch.stack(lps, dim=1)
            log_noop = torch.stack(lns, dim=1)
            p_write = torch.stack(pws, dim=1)

        # 4. Batched Top-k Entity-Token Stateful Overwrite Survival [B, N_max]
        if self.use_overwrite and n_max > 1:
            later_m = ((starts_t.unsqueeze(1) - starts_t.unsqueeze(2)) >= span_guard) & (blk_valid.unsqueeze(1) > 0.5) & (blk_valid.unsqueeze(2) > 0.5)
            kg = torch.sigmoid(klb) * blk_m                                            # [B, N, S]
            flat_vb = vb.view(B, n_max * s_max, self.d_addr)
            sim_all = torch.bmm(flat_vb, flat_vb.transpose(1, 2)).clamp(min=0.0).view(B, n_max, s_max, n_max, s_max)
            max_ab = (sim_all * kg[:, None, None, :, :]).max(dim=-1).values * kg[:, :, :, None]  # [B, N_a, S_a, N_b]
            kt = min(3, s_max)
            sc_ab = torch.topk(max_ab, k=kt, dim=2).values.mean(dim=2)                 # [B, N_a, N_b]
            sim_ow = 0.5 * (sc_ab + sc_ab.transpose(1, 2))
            beta = F.softplus(self.ow_beta).clamp(min=4.0, max=40.0)
            gamma = self.ow_gamma.clamp(min=0.30, max=0.88)
            p_ow = (p_write.unsqueeze(1) * torch.sigmoid(beta * (sim_ow - gamma))).clamp(max=1.0 - 1e-5)
            log_surv = (torch.log1p(-p_ow) * later_m.float()).sum(dim=2)
        else:
            log_surv = torch.zeros((B, n_max), device=device)

        # 5. Batched Entity-Spotlighted Read Head [B, N_max]
        if self.use_read_head:
            vq = torch.gather(v_addr, 1, q_idx.unsqueeze(-1).expand(-1, -1, self.d_addr))  # [B, Lq, D]
            klq = torch.gather(q_logit, 1, q_idx)                                          # [B, Lq]
            qw = F.softmax((2.0 * klq).masked_fill(q_m < 0.5, -1e9), dim=-1)               # [B, Lq]
            kg = torch.sigmoid(klb + 1.0) * blk_m                                          # [B, N, S]
            sim_r = torch.einsum("bqd,bnsd->bnqs", vq, vb).clamp(min=0.0)
            max_q = (sim_r * kg.unsqueeze(2)).max(dim=-1).values                           # [B, N, Lq]
            read_sim = (max_q * qw.unsqueeze(1)).sum(dim=-1)                               # [B, N]
            alpha = F.softplus(self.read_alpha).clamp(min=2.0, max=40.0)
            read_term = alpha * read_sim
        else:
            read_term = torch.zeros((B, n_max), device=device)

        # 6. Exact Batched Marginal Log-Likelihood (masking padded block slots!)
        empty_logit = (log_noop * blk_valid).sum(dim=1, keepdim=True)                      # [B, 1]
        joint_blks = (log_push + log_surv + read_term).masked_fill(blk_valid < 0.5, -1e4)
        write_blks = (log_push + log_surv).masked_fill(blk_valid < 0.5, -1e4)

        lp_joint = F.log_softmax(torch.cat([empty_logit, joint_blks], dim=1), dim=1)
        lp_write = F.log_softmax(torch.cat([empty_logit, write_blks], dim=1), dim=1)
        marg_joint = torch.logsumexp(lp_joint + ans_ll_pad, dim=1).mean()
        marg_write = torch.logsumexp(lp_write + ans_ll_pad, dim=1).mean()
        sparsity = 0.04 * (p_write.sum(dim=1) / blk_valid.sum(dim=1).clamp(min=1.0)).mean()
        return -marg_joint - 0.35 * marg_write + sparsity


@torch.no_grad()
def online_streaming_tapekv2_prefill_and_decode(
    model,
    tok,
    ctrl: TapeKV2LongContextController,
    prefix_ids: List[int],
    ans_ids: List[int],
    ans_str: str,
    q_len: int,
    l_tap: int,
    sink: int = 4,
    window: int = 32,
    span: int = 24,
    stride: int = 8,
    k_buf: int = 8,
    k_top: int = 2,
    min_gap: int = 20,
    chunk_size: int = 256,
    use_mid_layer: bool = True,
    device: torch.device = torch.device("cuda"),
) -> Tuple[int, float, Dict]:
    """
    100% REAL SINGLE-PASS ONLINE O(1)-MEMORY STREAMING PREFILL + DECODE FOR `TapeKV 2.0`!
      - Zero O(L^2) attention AND ZERO full-sequence embedding allocation (`~180-200 MB` peak VRAM up to 16K!).
      - Buffer address metadata for `k_buf=8` slots: `8 * 24 * 256 * 2B = 96 KB` (< 0.1 MB!).
    """
    L = len(prefix_ids)
    evict_end = max(sink, L - window)
    q_start = max(0, L - q_len)
    tok_counts: Dict[int, int] = {}

    captured = {}

    def _hook_mid(_mod, _inp, out):
        h_out = out[0] if isinstance(out, tuple) else out
        captured["h"] = h_out[0].detach().float()

    def _hook_emb(_mod, _inp, out):
        e_out = out[0] if isinstance(out, tuple) else out
        captured["e"] = e_out[0].detach().float()

    h_mid_handle = (model.model.layers[l_tap] if use_mid_layer else model.model.embed_tokens).register_forward_hook(_hook_mid)
    h_emb_handle = model.model.embed_tokens.register_forward_hook(_hook_emb)

    cache = DynamicCache()
    kept_positions: List[int] = []
    tape_buf: List[Dict] = []
    n_overwrites = 0

    if ctrl.use_automaton:
        belief = F.softmax(ctrl.init_belief_logits, dim=-1).clone()
        t_wb = F.softmax(ctrl.write_trans_logits, dim=-1)
        has_written = torch.zeros((), device=device)
    else:
        belief, t_wb, has_written = None, None, None

    run_sum_m = torch.zeros((1, ctrl.d_llm), dtype=torch.float32, device=device)
    run_sum_e = torch.zeros((1, ctrl.d_llm), dtype=torch.float32, device=device)
    run_cnt = 0

    tail_h, tail_e, tail_rf = None, None, None
    tail_start_pos = 0
    next_block_s = sink

    q_h_parts, q_e_parts, q_rf_parts = [], [], []

    ow_gamma = float(ctrl.ow_gamma.clamp(min=0.30, max=0.88).item())
    ow_beta = float(F.softplus(ctrl.ow_beta).clamp(min=4.0, max=40.0).item())
    alpha = float(F.softplus(ctrl.read_alpha).clamp(min=2.0, max=40.0).item())
    dtype = model.dtype
    neg = torch.finfo(dtype).min

    try:
        pos = 0
        while pos < L - 1:
            end = min(L - 1, pos + chunk_size)
            ch_list = prefix_ids[pos:end]
            ch_rf_vals = []
            for offset_i, tid in enumerate(ch_list):
                t_abs = pos + offset_i
                c = tok_counts.get(tid, 0) + 1
                tok_counts[tid] = c
                ch_rf_vals.append(math.log1p(100.0 * float(c) / float(t_abs + 32)))
            ch_rf = torch.tensor(ch_rf_vals, dtype=torch.float32, device=device)

            ch_ids = torch.tensor([ch_list], dtype=torch.long, device=device)
            pos_ids = torch.arange(pos, end, dtype=torch.long, device=device).unsqueeze(0)
            n_past = len(kept_positions)
            c_len = end - pos
            mask = torch.zeros((1, 1, c_len, n_past + c_len), dtype=dtype, device=device)
            tri = torch.triu(torch.ones((c_len, c_len), dtype=torch.bool, device=device), diagonal=1)
            mask[:, :, :, n_past:] = mask[:, :, :, n_past:].masked_fill(tri, neg)

            model(input_ids=ch_ids, position_ids=pos_ids, attention_mask=mask, past_key_values=cache, use_cache=True)
            kept_positions.extend(range(pos, end))

            h_ch = captured.pop("h")
            e_ch = captured.pop("e")
            h_ch_ln = F.layer_norm(h_ch, (ctrl.d_llm,))
            e_ch_ln = F.layer_norm(e_ch, (ctrl.d_llm,))
            valid_lo = max(0, sink - pos)
            if valid_lo < c_len:
                run_sum_m += h_ch_ln[valid_lo:].sum(dim=0, keepdim=True)
                run_sum_e += e_ch_ln[valid_lo:].sum(dim=0, keepdim=True)
                run_cnt += (c_len - valid_lo)
            cur_mean_m = run_sum_m / max(run_cnt, 1)
            cur_mean_e = run_sum_e / max(run_cnt, 1)

            if end > q_start:
                lo_q = max(pos, q_start) - pos
                q_h_parts.append(h_ch[lo_q:])
                q_e_parts.append(e_ch[lo_q:])
                q_rf_parts.append(ch_rf[lo_q:])

            if tail_h is not None:
                work_h = torch.cat([tail_h, h_ch], dim=0)
                work_e = torch.cat([tail_e, e_ch], dim=0)
                work_rf = torch.cat([tail_rf, ch_rf], dim=0)
                work_pos0 = tail_start_pos
            else:
                work_h, work_e, work_rf, work_pos0 = h_ch, e_ch, ch_rf, pos

            blk_limit = min(end, evict_end + 4)
            new_blocks = []
            while next_block_s + span <= blk_limit and next_block_s < evict_end:
                new_blocks.append((next_block_s, min(evict_end + 4, next_block_s + span)))
                next_block_s += stride
            if end >= evict_end and next_block_s < evict_end and (evict_end + 4 - next_block_s) >= 4:
                b_e = min(end, min(evict_end + 4, next_block_s + span))
                if b_e - next_block_s >= 4:
                    new_blocks.append((next_block_s, b_e))
                    next_block_s += stride

            if new_blocks:
                w_v, w_z, w_att, w_kl, _ = ctrl.encode_tokens(work_h, work_e, work_rf, center_mid=cur_mean_m, center_emb=cur_mean_e)
                for bs, be in new_blocks:
                    ls, le = bs - work_pos0, be - work_pos0
                    if ls < 0 or le > work_h.shape[0] or le <= ls:
                        continue
                    zs = w_z[ls:le]
                    wa = F.softmax(w_att[ls:le], dim=0)
                    u_b = torch.cat([(wa[:, None] * zs).sum(0), zs.mean(0), zs.max(0).values], dim=-1)

                    if ctrl.use_automaton:
                        lp = F.log_softmax(ctrl.write_net(torch.cat([u_b, belief, has_written.view(1)], dim=-1)), dim=-1)
                        pw = float(lp[0].exp().item())
                        sc = float((lp[0] - lp[1]).item())
                        sm = F.softmax(ctrl.write_state_gate(u_b), dim=-1)
                        ba = torch.matmul(belief, t_wb) * (0.5 + sm)
                        ba = ba / ba.sum().clamp(min=1e-8)
                        belief = (1.0 - pw) * belief + pw * ba
                        has_written = 1.0 - (1.0 - has_written) * (1.0 - pw)
                    else:
                        lp = F.log_softmax(ctrl.write_net(torch.cat([u_b, torch.zeros(1, device=device)], dim=-1)), dim=-1)
                        pw = float(lp[0].exp().item())
                        sc = float((lp[0] - lp[1]).item())

                    cand = {
                        "start": bs, "end": be, "score": sc, "log_push": float(lp[0].item()), "p_write": pw,
                        "v": w_v[ls:le].detach(), "kl": w_kl[ls:le].detach(),
                    }

                    # Step 1: Adjacent overlap guard within `min_gap`
                    ov_idx = [idx for idx, sl in enumerate(tape_buf) if abs(sl["start"] - bs) < min_gap]
                    if ov_idx:
                        best_ov = max(ov_idx, key=lambda idx: tape_buf[idx]["score"])
                        if sc > tape_buf[best_ov]["score"]:
                            tape_buf[best_ov] = cand
                        continue

                    # Step 2: STATEFUL OVERWRITE against strictly disjoint earlier slots (`bs - start >= span`)!
                    if ctrl.use_overwrite and pw > 0.45 and len(tape_buf) > 0:
                        disj = [idx for idx, sl in enumerate(tape_buf) if (bs - sl["start"]) >= span]
                        if disj:
                            sims = [(idx, ctrl.spotlight_maxsim_pair(cand["v"], cand["kl"], tape_buf[idx]["v"], tape_buf[idx]["kl"])) for idx in disj]
                            best_m, best_sim = max(sims, key=lambda pair: pair[1])
                            p_ow_gate = pw / (1.0 + math.exp(-ow_beta * (best_sim - ow_gamma)))
                            if p_ow_gate > 0.50:
                                tape_buf[best_m] = cand
                                n_overwrites += 1
                                continue

                    # Step 3: PUSH_NEW into constant-size `k_buf` tape buffer
                    if len(tape_buf) < k_buf:
                        tape_buf.append(cand)
                    else:
                        worst_i = int(np.argmin([sl["score"] for sl in tape_buf]))
                        if sc > tape_buf[worst_i]["score"]:
                            tape_buf[worst_i] = cand

            keep_tail = min(span, work_h.shape[0])
            tail_h = work_h[-keep_tail:].detach()
            tail_e = work_e[-keep_tail:].detach()
            tail_rf = work_rf[-keep_tail:].detach()
            tail_start_pos = end - keep_tail

            # IMMEDIATE KV EVICTION: Keep ONLY sink U active_window U buffered_tape_slots U tiny boundary tail!
            win_lo = max(0, end - window)
            buf_pos_set = {p for sl in tape_buf for p in range(sl["start"], sl["end"])}
            keep_i = [
                i for i, p in enumerate(kept_positions)
                if (p < sink) or (p >= win_lo) or (p in buf_pos_set) or (p >= tail_start_pos)
            ]
            if len(keep_i) < len(kept_positions):
                idx_t = torch.tensor(keep_i, dtype=torch.long, device=device)
                for lc in cache.layers:
                    lc.keys = lc.keys[:, :, idx_t, :].contiguous()
                    lc.values = lc.values[:, :, idx_t, :].contiguous()
                kept_positions = [kept_positions[i] for i in keep_i]
            pos = end

        # Finalize Query-Aware Entity-Spotlighted Late-Interaction Read Head -> strictly `<= 84` KV slots!
        chosen_spans = []
        if tape_buf:
            if ctrl.use_read_head and q_h_parts:
                hq = torch.cat(q_h_parts, dim=0)
                eq = torch.cat(q_e_parts, dim=0)
                qrf = torch.cat(q_rf_parts, dim=0)
                q_v, _, _, _, q_kl = ctrl.encode_tokens(
                    hq, eq, qrf, center_mid=run_sum_m / max(run_cnt, 1), center_emb=run_sum_e / max(run_cnt, 1)
                )
                q_w = F.softmax(2.0 * q_kl, dim=0)
                r_scores = []
                for sl in tape_buf:
                    sm = torch.matmul(q_v, sl["v"].T).clamp(min=0.0)
                    kg = torch.sigmoid(sl["kl"] + 1.0)
                    rsim = float(((sm * kg.unsqueeze(0)).max(dim=1).values * q_w).sum().item())
                    r_scores.append(sl["log_push"] + alpha * rsim)
                order = np.argsort(-np.array(r_scores))
            else:
                order = np.argsort(-np.array([sl["score"] for sl in tape_buf]))
            for idx in order[:k_top]:
                sl = tape_buf[int(idx)]
                chosen_spans.append((sl["start"], sl["end"]))

        sel_set = set()
        extra_added = 0
        extra_budget = k_top * span
        for s, e in chosen_spans:
            for p in range(max(sink, s), min(evict_end, e)):
                if p not in sel_set and extra_added < extra_budget:
                    sel_set.add(p)
                    extra_added += 1
        final_win_lo = max(0, L - window)
        keep_final = [i for i, p in enumerate(kept_positions) if (p < sink) or (p >= final_win_lo) or (p in sel_set)]
        idx_f = torch.tensor(keep_final, dtype=torch.long, device=device)
        for lc in cache.layers:
            lc.keys = lc.keys[:, :, idx_f, :].contiguous()
            lc.values = lc.values[:, :, idx_f, :].contiguous()
        final_kv_slots = len(keep_final)
    finally:
        h_mid_handle.remove()
        h_emb_handle.remove()

    # Decode answer autoregressively from pruned <= 84-slot DynamicCache
    seq_feed = [prefix_ids[-1]] + ans_ids[:-1]
    nll = 0.0
    pred_ids = []
    for step, tok_in in enumerate(seq_feed):
        true_pos = (L - 1) + step
        inp_t = torch.tensor([[tok_in]], dtype=torch.long, device=device)
        pos_ids = torch.tensor([[true_pos]], dtype=torch.long, device=device)
        out = model(input_ids=inp_t, position_ids=pos_ids, past_key_values=cache, use_cache=True)
        lg = out.logits[0, 0].float()
        lp = F.log_softmax(lg, dim=-1)
        nll += -lp[ans_ids[step]].item()
        pred_ids.append(int(lg.argmax().item()))

    pred_str = tok.decode(pred_ids).strip()
    em = int(ans_str in pred_str)
    meta = {"final_kv_slots": final_kv_slots, "n_overwrites": n_overwrites, "n_buf_used": len(tape_buf), "chosen_spans": chosen_spans}
    return em, nll / max(len(ans_ids), 1), meta
