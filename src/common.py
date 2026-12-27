"""
Shared baselines, metrics, and utilities for Neural Probabilistic Turing Machine
feasibility experiments on RTX 4090 (PyTorch 2.7 + CUDA).

Includes:
- Vanilla RNN & LSTM
- Gated DeltaNet (ICLR 2025: data-dependent decay + negative-eigenvalue beta in (0, 2) Delta Rule)
- Stack-RNN (Joulin & Mikolov 2015 / Deletang et al. 2023)
- Tape-RNN (Deletang et al. 2023 cyclic shift differentiable tape)
- RoPE Decoder-Only Transformer
- Von Neumann Effective Rank & statistical summary helpers
"""

import math
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def summarize_seeds(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "median": float(med),
        "iqr": float(q75 - q25),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "raw": [float(x) for x in arr],
    }


def von_neumann_effective_rank(states: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Differentiable Von Neumann entropy of normalized eigenvalues of centered state Gram/covariance matrix.
    states: [N, D]
    Returns scalar entropy H (effective rank = exp(H)).
    """
    n, d = states.shape
    x = states - states.mean(dim=0, keepdim=True)
    if n <= d:
        cov = (x @ x.t()) / max(n, 1)
    else:
        cov = (x.t() @ x) / max(n, 1)
    # Symmetric PSD eigvalsh is differentiable and fast for small matrices
    eigvals = torch.linalg.eigvalsh(cov).clamp(min=0.0)
    total = eigvals.sum().clamp(min=eps)
    probs = (eigvals / total).clamp(min=eps)
    entropy = -(probs * probs.log()).sum()
    return entropy


# ---------------------------------------------------------------------------
# RoPE Helper & Decoder-Only Transformer
# ---------------------------------------------------------------------------

def apply_rope(x: torch.Tensor) -> torch.Tensor:
    """
    x: [B, H, T, Dh] (Dh must be even)
    """
    _, _, t, dh = x.shape
    device = x.device
    half = dh // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=x.dtype) / half))
    pos = torch.arange(t, device=device, dtype=x.dtype)
    freqs = torch.outer(pos, inv_freq)  # [T, Dh/2]
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class RoPECausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_mult: int = 2, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_mult * d_model),
            nn.GELU(),
            nn.Linear(mlp_mult * d_model, d_model),
        )
        self.dropout = dropout

    def forward(self, x: torch.Tensor, window_size: Optional[int] = None) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2))  # [B, H, T, Dh]
        k = apply_rope(k.transpose(1, 2))
        v = v.transpose(1, 2)

        if window_size is None:
            attn_out = F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
            )
        else:
            idx = torch.arange(t, device=x.device)
            dist = idx[:, None] - idx[None, :]  # i - j
            mask = (dist >= 0) & (dist < window_size)
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
            )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.proj(attn_out)
        x = x + self.mlp(self.ln2(x))
        return x


class RoPETransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        out_size: int,
        d_model: int = 96,
        n_layers: int = 4,
        n_heads: int = 4,
    ):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([RoPECausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_size)

    def forward(self, x: torch.Tensor, return_states: bool = False):
        h = self.emb(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln_f(h)
        logits = self.head(h)
        if return_states:
            return logits, h
        return logits


# ---------------------------------------------------------------------------
# Gated DeltaNet (ICLR 2025: Negative-Eigenvalue beta in (0, 2) + Decay Gate)
# ---------------------------------------------------------------------------

class GatedDeltaNetCell(nn.Module):
    """
    Multi-head Gated DeltaNet recurrence:
      S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
    where beta_t = 2 * sigmoid(...) in (0, 2) allows negative eigenvalues (Grazzi et al. ICLR 2025)
    for parity / group state tracking!
    """
    def __init__(self, d_in: int, n_heads: int = 4, d_head: int = 16):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = n_heads * d_head
        self.proj_q = nn.Linear(d_in, self.d_state, bias=False)
        self.proj_k = nn.Linear(d_in, self.d_state, bias=False)
        self.proj_v = nn.Linear(d_in, self.d_state, bias=False)
        self.proj_beta = nn.Linear(d_in, n_heads)
        self.proj_alpha = nn.Linear(d_in, n_heads)
        # Initialize decay close to 1 (retain memory) and beta around 1.0
        nn.init.constant_(self.proj_alpha.bias, 2.0)
        nn.init.constant_(self.proj_beta.bias, 0.0)
        self.out_norm = nn.LayerNorm(self.d_state)

    def init_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.n_heads, self.d_head, self.d_head, device=device)

    def step(self, x_t: torch.Tensor, S: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_t: [B, d_in], S: [B, H, Dh, Dh]
        b = x_t.shape[0]
        q = F.normalize(self.proj_q(x_t).view(b, self.n_heads, self.d_head), dim=-1, eps=1e-6)
        k = F.normalize(self.proj_k(x_t).view(b, self.n_heads, self.d_head), dim=-1, eps=1e-6)
        v = self.proj_v(x_t).view(b, self.n_heads, self.d_head)
        beta = 2.0 * torch.sigmoid(self.proj_beta(x_t))[:, :, None]   # [B, H, 1] in (0, 2)
        alpha = torch.sigmoid(self.proj_alpha(x_t))[:, :, None, None]  # [B, H, 1, 1] in (0, 1)

        # S_old @ k: [B, H, Dh]
        Sk = torch.einsum("bhij,bhj->bhi", S, k)
        # Delta update: S_new = alpha * S + (beta * (v - alpha * Sk)) outer k
        delta = beta * (v - alpha.squeeze(-1) * Sk)  # [B, H, Dh]
        S_new = alpha * S + torch.einsum("bhi,bhj->bhij", delta, k)
        y = torch.einsum("bhij,bhj->bhi", S_new, q).reshape(b, self.d_state)
        return self.out_norm(y), S_new


class GatedDeltaNetLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        out_size: int,
        d_model: int = 96,
        n_layers: int = 2,
        n_heads: int = 4,
        d_head: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.emb = nn.Embedding(vocab_size, d_model)
        self.cells = nn.ModuleList([GatedDeltaNetCell(d_model, n_heads, d_head) for _ in range(n_layers)])
        self.projs = nn.ModuleList([nn.Linear(n_heads * d_head, d_model) for _ in range(n_layers)])
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, out_size)

    def init_state(self, batch_size: int, device: torch.device) -> List[torch.Tensor]:
        return [c.init_state(batch_size, device) for c in self.cells]

    def step_tokens(
        self, x_t: torch.Tensor, states: List[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        h = self.emb(x_t)
        new_states = []
        for l in range(self.n_layers):
            y, s_new = self.cells[l].step(h, states[l])
            h = h + self.projs[l](y)
            h = h + self.mlps[l](h)
            new_states.append(s_new)
        h_out = self.ln_f(h)
        logits = self.head(h_out)
        # Flatten recurrent state vector for bisimulation / probing
        flat_s = torch.cat([s.reshape(x_t.shape[0], -1) for s in new_states], dim=-1)
        return logits, flat_s, new_states

    def forward(
        self,
        x: torch.Tensor,
        init_states: Optional[List[torch.Tensor]] = None,
        return_states: bool = False,
    ):
        b, t = x.shape
        states = self.init_state(b, x.device) if init_states is None else init_states
        logits_list, flat_list = [], []
        for step in range(t):
            lg, fs, states = self.step_tokens(x[:, step], states)
            logits_list.append(lg)
            if return_states:
                flat_list.append(fs)
        logits = torch.stack(logits_list, dim=1)
        if return_states:
            return logits, torch.stack(flat_list, dim=1), states
        return logits


# ---------------------------------------------------------------------------
# Vanilla RNN / GRU / LSTM / Stack-RNN / Tape-RNN with Step-level State Access
# ---------------------------------------------------------------------------

class VanillaRNNLM(nn.Module):
    def __init__(self, vocab_size: int, out_size: int, d_emb: int = 48, d_hidden: int = 128):
        super().__init__()
        self.d_hidden = d_hidden
        self.emb = nn.Embedding(vocab_size, d_emb)
        self.cell = nn.RNNCell(d_emb, d_hidden, nonlinearity="tanh")
        self.head = nn.Linear(d_hidden, out_size)

    def init_state(self, b: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(b, self.d_hidden, device=device)

    def step_tokens(self, x_t: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e = self.emb(x_t)
        h_new = self.cell(e, h)
        return self.head(h_new), h_new, h_new

    def forward(self, x: torch.Tensor, init_state: Optional[torch.Tensor] = None, return_states: bool = False):
        b, t = x.shape
        h = self.init_state(b, x.device) if init_state is None else init_state
        lgs, hs = [], []
        for i in range(t):
            lg, h, _ = self.step_tokens(x[:, i], h)
            lgs.append(lg)
            if return_states:
                hs.append(h)
        logits = torch.stack(lgs, dim=1)
        if return_states:
            return logits, torch.stack(hs, dim=1), h
        return logits


class StackRNNLM(nn.Module):
    """Differentiable Stack-RNN (Joulin & Mikolov 2015 / Deletang et al. 2023)."""
    def __init__(
        self,
        vocab_size: int,
        out_size: int,
        d_emb: int = 48,
        d_hidden: int = 128,
        stack_width: int = 16,
    ):
        super().__init__()
        self.d_hidden = d_hidden
        self.stack_width = stack_width
        self.emb = nn.Embedding(vocab_size, d_emb)
        self.ctrl = nn.GRUCell(d_emb + stack_width, d_hidden)
        self.act_proj = nn.Linear(d_hidden, 3)  # PUSH, POP, NOOP
        self.val_proj = nn.Linear(d_hidden, stack_width)
        self.head = nn.Linear(d_hidden + stack_width, out_size)

    def init_state(self, b: int, stack_size: int, device: torch.device):
        h = torch.zeros(b, self.d_hidden, device=device)
        stack = torch.zeros(b, stack_size, self.stack_width, device=device)
        return (h, stack)

    def step_tokens(self, x_t: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]):
        h, stack = state
        b, s, w = stack.shape
        top = stack[:, 0, :]
        e = self.emb(x_t)
        h_new = self.ctrl(torch.cat([e, top], dim=-1), h)
        act = F.softmax(self.act_proj(h_new), dim=-1)  # [B, 3]
        push_v = torch.tanh(self.val_proj(h_new)).unsqueeze(1)  # [B, 1, W]

        zeros = torch.zeros(b, 1, w, device=stack.device, dtype=stack.dtype)
        pushed = torch.cat([push_v, stack[:, :-1, :]], dim=1)
        popped = torch.cat([stack[:, 1:, :], zeros], dim=1)
        stack_new = (
            act[:, 0:1, None] * pushed
            + act[:, 1:2, None] * popped
            + act[:, 2:3, None] * stack
        )
        logits = self.head(torch.cat([h_new, stack_new[:, 0, :]], dim=-1))
        return logits, h_new, (h_new, stack_new)

    def forward(
        self,
        x: torch.Tensor,
        init_state=None,
        return_states: bool = False,
        stack_size: Optional[int] = None,
    ):
        b, t = x.shape
        s_len = max(t + 8, 64) if stack_size is None else stack_size
        state = self.init_state(b, s_len, x.device) if init_state is None else init_state
        lgs, hs = [], []
        for i in range(t):
            lg, h_ctrl, state = self.step_tokens(x[:, i], state)
            lgs.append(lg)
            if return_states:
                hs.append(h_ctrl)
        logits = torch.stack(lgs, dim=1)
        if return_states:
            return logits, torch.stack(hs, dim=1), state
        return logits


class TapeRNNLM(nn.Module):
    """Differentiable Cyclic-Shift Tape-RNN (Deletang et al. 2023)."""
    def __init__(
        self,
        vocab_size: int,
        out_size: int,
        d_emb: int = 48,
        d_hidden: int = 128,
        tape_width: int = 16,
    ):
        super().__init__()
        self.d_hidden = d_hidden
        self.tape_width = tape_width
        self.emb = nn.Embedding(vocab_size, d_emb)
        self.ctrl = nn.GRUCell(d_emb + tape_width, d_hidden)
        # Actions: WRITE_RIGHT, WRITE_LEFT, MOVE_RIGHT, MOVE_LEFT, NOOP
        self.act_proj = nn.Linear(d_hidden, 5)
        self.val_proj = nn.Linear(d_hidden, tape_width)
        self.head = nn.Linear(d_hidden + tape_width, out_size)

    def init_state(self, b: int, tape_len: int, device: torch.device):
        h = torch.zeros(b, self.d_hidden, device=device)
        tape = torch.zeros(b, tape_len, self.tape_width, device=device)
        return (h, tape)

    def step_tokens(self, x_t: torch.Tensor, state: Tuple[torch.Tensor, torch.Tensor]):
        h, tape = state
        read_v = tape[:, 0, :]
        e = self.emb(x_t)
        h_new = self.ctrl(torch.cat([e, read_v], dim=-1), h)
        act = F.softmax(self.act_proj(h_new), dim=-1)  # [B, 5]
        write_v = torch.tanh(self.val_proj(h_new))  # [B, W]

        # Build written tape at cell 0
        p_write = (act[:, 0] + act[:, 1]).unsqueeze(-1)  # [B, 1]
        cell0 = p_write * write_v + (1.0 - p_write) * read_v
        tape_written = torch.cat([cell0.unsqueeze(1), tape[:, 1:, :]], dim=1)

        # Shift weights: right (roll -1), left (roll +1), stay
        p_right = (act[:, 0] + act[:, 2])[:, None, None]
        p_left = (act[:, 1] + act[:, 3])[:, None, None]
        p_stay = act[:, 4:5, None]

        tape_new = (
            p_right * torch.roll(tape_written, shifts=-1, dims=1)
            + p_left * torch.roll(tape_written, shifts=1, dims=1)
            + p_stay * tape_written
        )
        logits = self.head(torch.cat([h_new, tape_new[:, 0, :]], dim=-1))
        return logits, h_new, (h_new, tape_new)

    def forward(
        self,
        x: torch.Tensor,
        init_state=None,
        return_states: bool = False,
        tape_len: Optional[int] = None,
    ):
        b, t = x.shape
        n_len = max(t + 16, 64) if tape_len is None else tape_len
        state = self.init_state(b, n_len, x.device) if init_state is None else init_state
        lgs, hs = [], []
        for i in range(t):
            lg, h_ctrl, state = self.step_tokens(x[:, i], state)
            lgs.append(lg)
            if return_states:
                hs.append(h_ctrl)
        logits = torch.stack(lgs, dim=1)
        if return_states:
            return logits, torch.stack(hs, dim=1), state
        return logits
