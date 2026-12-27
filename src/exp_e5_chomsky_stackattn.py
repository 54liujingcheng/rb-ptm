"""
EXPERIMENT E5 (P1): Extended Context-Sensitive Chomsky Benchmarks + ICLR 2024/2025 Strong Baselines!

Three brand-new Context-Sensitive Language (CSL) benchmarks, ALL with closed-form EXACT Bayesian
conditional distributions P*(x_{t+1} | x_{<=t}) and strictly BEYOND Context-Free Languages:
  1. `anbncn`        (a^n b^n c^n):      The canonical textbook Context-Sensitive Language!
                                         Provably impossible for any PDA / ND-Stack / Stack-Attention.
  2. `triple_copy`   (w w w):            Unmarked 3-segment copy language (w in {a,b,c,d}^n).
                                         Requires multi-pass FIFO tape rewind without midpoint markers!
  3. `pal_then_copy` (w w^R w):          Intra-sequence LIFO + FIFO composition inside ONE string!
                                         Must write w, reverse-verify w^R (Stack), then forward-verify w (Queue)!

Five strong baselines (5 seeds each, trained ONLY on n in [2, 10], tested ID / OOD-Near n in [11, 20] / OOD-Far n in [21, 32]):
  1. `rope_transformer`  (157K params)
  2. `looped_tf`         (ICML 2023 / ICLR 2025 weight-tied Looped Transformer, 6 recurrent loops w/ input injection)
  3. `gated_deltanet`    (ICLR 2025 negative-eigenvalue linear RNN, 96K params)
  4. `stack_attn_tf`     (DuSell & Chiang, ICLR 2024 Stack-Attention Transformer: Transformer + Lang-DP stack!)
  5. `rb_ptm_merged`     (ONLY 2,285 params! State-Merged Beam-FIVO RB-PTM!)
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

from common import GatedDeltaNetLM, RoPECausalBlock, RoPETransformerLM, count_params, set_seed, summarize_seeds
from rb_ptm_core import (
    ALPHA_START,
    BOS_ID,
    EOS_ID,
    PAD_ID,
    VOCAB_SIZE,
    NDStackRNNLM,
    StateMergedRBPTM,
    _geom_probs,
)


# ===========================================================================
# 1. Extended CSL Generators & Closed-Form Exact Analytical P*(x_{t+1}|x_{<=t})
# ===========================================================================

def sample_e5_csl_batch(
    batch_size: int,
    task: str,
    min_n: int,
    max_n: int,
    p_geom: float = 0.20,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = _geom_probs(min_n, max_n, p_geom)
    ns = np.random.choice(np.arange(min_n, max_n + 1), size=batch_size, p=probs)
    seqs = []
    max_len = 0
    for n in ns:
        n = int(n)
        if task == "anbncn":
            # 3=a, 4=b, 5=c
            s = [3] * n + [4] * n + [5] * n
        elif task == "triple_copy":
            w = np.random.randint(ALPHA_START, ALPHA_START + 4, size=n).tolist()
            s = w + w + w
        elif task == "pal_then_copy":
            w = np.random.randint(ALPHA_START, ALPHA_START + 4, size=n).tolist()
            s = w + w[::-1] + w
        else:
            raise ValueError(task)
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


def exact_analytical_e5(
    seq: List[int],
    task: str,
    min_n: int,
    max_n: int,
    p_geom: float = 0.20,
) -> Tuple[float, np.ndarray]:
    probs_n = _geom_probs(min_n, max_n, p_geom)
    L = len(seq)
    next_dists = np.zeros((L + 1, VOCAB_SIZE), dtype=np.float64)

    for t in range(L + 1):
        u = seq[:t]
        joint = np.zeros(VOCAB_SIZE, dtype=np.float64)
        for idx_n, n in enumerate(range(min_n, max_n + 1)):
            if t > 3 * n:
                continue
            pn = probs_n[idx_n]
            if task == "anbncn":
                ok = True
                for j in range(t):
                    exp_c = 3 if j < n else (4 if j < 2 * n else 5)
                    if u[j] != exp_c:
                        ok = False
                        break
                if not ok:
                    continue
                if t < n:
                    joint[3] += pn
                elif t < 2 * n:
                    joint[4] += pn
                elif t < 3 * n:
                    joint[5] += pn
                else:
                    joint[EOS_ID] += pn
            else:
                A = 4.0
                if t < n:
                    pb = pn * (A ** (-(t + 1)))
                    joint[ALPHA_START:ALPHA_START + 4] += pb
                else:
                    w = u[:n]
                    ok = True
                    for j in range(n, t):
                        if j < 2 * n:
                            exp_c = w[j - n] if task == "triple_copy" else w[2 * n - 1 - j]
                        else:
                            exp_c = w[j - 2 * n]
                        if u[j] != exp_c:
                            ok = False
                            break
                    if not ok:
                        continue
                    pb = pn * (A ** (-n))
                    if t == 3 * n:
                        joint[EOS_ID] += pb
                    elif t < 2 * n:
                        nxt = w[t - n] if task == "triple_copy" else w[2 * n - 1 - t]
                        joint[nxt] += pb
                    else:
                        joint[w[t - 2 * n]] += pb
        z = joint.sum()
        next_dists[t] = (joint / z) if z > 0 else np.eye(VOCAB_SIZE)[EOS_ID]

    full_tgt = seq + [EOS_ID]
    nll = sum(-math.log(max(next_dists[t, tok], 1e-15)) for t, tok in enumerate(full_tgt))
    return nll / len(full_tgt), next_dists


# ===========================================================================
# 2. Brand-New Strong 2024-2025 Baselines: Looped-TF & Stack-Attention TF
# ===========================================================================

class LoopedTransformerLM(nn.Module):
    """
    Weight-Shared Looped Transformer (Giannou et al. ICML 2023 / Yang et al. ICLR 2025):
    Executes `n_loops=6` recurrent passes through a shared 2-layer RoPE Transformer block
    with residual input injection at every loop step.
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 80, n_layers: int = 2, n_heads: int = 4, n_loops: int = 6):
        super().__init__()
        self.n_loops = n_loops
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([RoPECausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.inj = nn.Linear(2 * d_model, d_model)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.emb(x)
        h = e
        for _ in range(self.n_loops):
            h = self.inj(torch.cat([h, e], dim=-1))
            for blk in self.blocks:
                h = blk(h)
        return self.head(self.ln_f(h))


class StackAttentionTransformerLM(nn.Module):
    """
    Stack-Attention Transformer (inspired by DuSell & Chiang, ICLR 2024):
    Integrates an exact O(T^3) Lang-DP Nondeterministic Stack module directly alongside
    causal RoPE Transformer self-attention layers, fusing both global attention context and
    exact nondeterministic PDA stack readings!
    """

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 80, n_layers: int = 2, n_heads: int = 4):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pre_blk = RoPECausalBlock(d_model, n_heads)
        self.nd_stack = NDStackRNNLM(vocab_size, d_emb=32, d_hidden=64, q_pda=4, gamma_pda=4)
        self.stack_proj = nn.Linear(vocab_size, d_model)
        self.post_blocks = nn.ModuleList([RoPECausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pre_blk(self.emb(x))
        # Exact O(T^3) nondeterministic stack logits/features projected into Transformer residual stream
        st_feats = self.stack_proj(self.nd_stack(x))
        h = h + st_feats
        for blk in self.post_blocks:
            h = blk(h)
        return self.head(self.ln_f(h))


def build_e5_model(name: str, device: torch.device) -> nn.Module:
    if name == "rope_transformer":
        return RoPETransformerLM(VOCAB_SIZE, VOCAB_SIZE, d_model=80, n_layers=3, n_heads=4).to(device)
    elif name == "looped_tf":
        return LoopedTransformerLM(VOCAB_SIZE, d_model=80, n_layers=2, n_heads=4, n_loops=6).to(device)
    elif name == "gated_deltanet":
        return GatedDeltaNetLM(VOCAB_SIZE, VOCAB_SIZE, d_model=80, n_layers=2, n_heads=4, d_head=16).to(device)
    elif name == "stack_attn_tf":
        return StackAttentionTransformerLM(VOCAB_SIZE, d_model=80, n_layers=2, n_heads=4).to(device)
    elif name == "rb_ptm_merged":
        return StateMergedRBPTM(VOCAB_SIZE, num_states=8).to(device)
    else:
        raise ValueError(name)


def eval_e5_exact_kl(
    model: nn.Module,
    model_name: str,
    task: str,
    min_n: int,
    max_n: int,
    n_samples: int,
    device: torch.device,
    seed: int,
) -> Dict[str, float]:
    rng_st = np.random.get_state()
    np.random.seed(seed)
    inp, tgt, mask = sample_e5_csl_batch(n_samples, task, min_n, max_n, device=device)
    np.random.set_state(rng_st)

    model.eval()
    bs = 16 if (model_name == "stack_attn_tf" and max_n >= 20) else 64
    all_lp = []
    with torch.no_grad():
        for i in range(0, n_samples, bs):
            ib, tb, mb = inp[i:i + bs], tgt[i:i + bs], mask[i:i + bs]
            if model_name == "rb_ptm_merged":
                lp = model.forward_rb_ptm(ib, tb, mb, num_particles=16, mode="beam", merge_duplicates=True)["pred_log_probs"]
            else:
                lp = F.log_softmax(model(ib), dim=-1)
            all_lp.append(lp.cpu().numpy())

    lp = np.concatenate(all_lp, axis=0)
    tgt_np, mask_np = tgt.cpu().numpy(), mask.cpu().numpy()
    kls, tnlls = [], []
    for i in range(n_samples):
        L = int(mask_np[i].sum())
        seq = tgt_np[i, :L - 1].tolist()
        t_nll, true_dists = exact_analytical_e5(seq, task, min_n, max_n)
        tnlls.append(t_nll)
        skl = 0.0
        for t in range(L):
            pt = true_dists[t]
            nz = pt > 1e-15
            skl += max(float(np.sum(pt[nz] * (np.log(pt[nz]) - lp[i, t, nz]))), 0.0)
        kls.append(skl / L)
    return {"exact_kl": float(np.mean(kls)), "true_entropy": float(np.mean(tnlls))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=str, nargs="+", default=["anbncn", "triple_copy", "pal_then_copy"])
    parser.add_argument("--models", type=str, nargs="+", default=["rope_transformer", "looped_tf", "gated_deltanet", "stack_attn_tf", "rb_ptm_merged"])
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", type=str, default="/root/neural_ptm_exp/results_e5_chomsky_csl.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {"meta": vars(args), "device": str(device), "tasks": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    for task in args.tasks:
        results["tasks"][task] = {}
        print(f"\n================ E5 EXTENDED CSL | Task: {task} ================", flush=True)
        for m in args.models:
            runs = []
            m_steps = min(args.steps, 550) if m == "stack_attn_tf" else args.steps
            bs = 32 if m == "stack_attn_tf" else 64
            for s in args.seeds:
                set_seed(s)
                model = build_e5_model(m, device)
                n_params = count_params(model)
                lr = 8e-3 if m == "rb_ptm_merged" else 1.5e-3
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=m_steps, eta_min=lr * 0.05)

                t0 = time.time()
                model.train()
                for step in range(1, m_steps + 1):
                    max_n = 5 if step <= m_steps // 4 else 10
                    inp, tgt, mask = sample_e5_csl_batch(bs, task, 2, max_n, device=device)
                    opt.zero_grad(set_to_none=True)
                    if m == "rb_ptm_merged":
                        g_cur = 0.4 * max(0.0, 1.0 - (step / m_steps) / 0.6)
                        loss = model.forward_rb_ptm(
                            inp, tgt, mask, num_particles=8, logit_cap=3.5, mode="beam", merge_duplicates=True, gumbel_noise=g_cur
                        )["loss"]
                    else:
                        loss = F.cross_entropy(model(inp)[mask], tgt[mask])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sched.step()
                el = time.time() - t0

                r_id = eval_e5_exact_kl(model, m, task, 2, 10, 128, device, 1001)
                r_near = eval_e5_exact_kl(model, m, task, 11, 20, 128, device, 2002)
                n_far = 48 if m == "stack_attn_tf" else 96
                r_far = eval_e5_exact_kl(model, m, task, 21, 32, n_far, device, 3003)
                runs.append({
                    "seed": s,
                    "params": n_params,
                    "train_sec": round(el, 1),
                    "id": r_id,
                    "ood_near": r_near,
                    "ood_far": r_far,
                })
                print(
                    f"  [E5-{task:13s}] {m:16s} seed={s} ({n_params:6d}p) | "
                    f"ID={r_id['exact_kl']:.4f} | Near(L60)={r_near['exact_kl']:.4f} | "
                    f"Far(L96)={r_far['exact_kl']:.4f} | {el:.1f}s",
                    flush=True,
                )
            torch.cuda.empty_cache()
            results["tasks"][task][m] = {
                "params": runs[0]["params"],
                "true_far_H": runs[0]["ood_far"]["true_entropy"],
                "id_kl": summarize_seeds([r["id"]["exact_kl"] for r in runs]),
                "ood_near_kl": summarize_seeds([r["ood_near"]["exact_kl"] for r in runs]),
                "ood_far_kl": summarize_seeds([r["ood_far"]["exact_kl"] for r in runs]),
                "runs": runs,
            }
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
    print(f"\nSaved E5 Extended CSL results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
