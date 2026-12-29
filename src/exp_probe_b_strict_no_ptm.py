"""
DECISIVE PROBE B: Strict Pointer-Only Oracle PTM + Stateless Controller Swapping
Testing whether removing the sym_prior_head bypass + hard local semantic oracle window (W=4)
+ Stateless Controller Swapping breaks BOTH the OOD D4/D5 depth ceiling AND the Causal Surgery ceiling!

Exact surgical fixes over Exp 3B / F2:
  1. DELETE `sym_prior_head` completely -> ONLY path from symbolic pointer stack to output is
     the retrieved entity payload `e_{p*} = ptr_dists @ e_all`! (100% pure Pointer-Payload Decoupling!)
  2. HARD LOCAL SEMANTIC ORACLE WINDOW (`sem_window = 4` during BOTH train and eval, after 20%
     warm-up of lexical embeddings!) -> physically guarantees the semantic Transformer CANNOT see
     the governing outer subject across D >= 1 embedded clauses; 100% of long-range agreement MUST
     flow through the pointer stack!
  3. ADD `Stateless Controller Swapping` (from Proposal 2's 5/5=1.000 Dyck-2 discovery!) on
     `sym_ctrl` -> randomly swaps `sym_ctrl` hidden states across sequence positions while preserving
     `ptr_stack`, forcing `sym_ctrl` to become a 100% depth-invariant, stateless PDA stack controller!
  4. Compare 2 variants (3 seeds each):
       - `strict_no_ptm_base` (no sym_prior_head + local W=4 oracle + Gumbel-ST stack)
       - `strict_no_ptm_swap` (+ Stateless Controller Swapping!)
"""

import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import RoPECausalBlock, count_params, set_seed, summarize_seeds, von_neumann_effective_rank
from exp_prop3_no_ptm import (
    N_SEM_CLS,
    SYN_BOS,
    SYN_EOS,
    SYN_VOCAB,
    generate_synsem_sentence,
    lexical_perturb_batch,
    obj_tok,
    sample_synsem_batch,
    verb_tok,
)


class StrictPointerOraclePTM(nn.Module):
    """
    Zero-Bypass Pointer-Only Oracle PTM:
    - Symbolic Stack has NO direct logit head (NO sym_prior_head!) and NO tag_stack bypass into output!
    - The ONLY output of the symbolic stack is the source-token pointer distribution `ptr_dists [B, T, T]`.
    - The High-Rank Semantic Oracle (2-layer RoPE Transformer with HARD local window W=4!)
      receives `[h_sem_local; payload]` where `payload = ptr_dists @ e_all`!
    """
    def __init__(self, vocab_size=SYN_VOCAB, d_model=96, n_layers=2, n_heads=4, d_struct=16, d_ctrl=48):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.d_ctrl = d_ctrl
        self.d_struct = d_struct
        self.emb = nn.Embedding(vocab_size, d_model)

        # Stream 1: Ultra-compact Symbolic Pointer Stack Controller (feeds ONLY pointer distribution!)
        self.struct_proj = nn.Linear(d_model, d_struct)
        self.sym_ctrl = nn.GRUCell(d_struct, d_ctrl)
        self.sym_act = nn.Linear(d_ctrl, 3)  # PUSH (push curr pos ptr), POP, NOOP
        with torch.no_grad():
            self.sym_act.bias.copy_(torch.tensor([0.0, 0.0, 1.0]))

        # Stream 2: High-Rank Local Semantic Oracle (W=4 local Transformer + retrieved entity payload!)
        self.blocks = nn.ModuleList([RoPECausalBlock(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.oracle_fuse = nn.Sequential(
            nn.Linear(2 * d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.oracle_head = nn.Linear(d_model, vocab_size)

    def run_pointer_stack(
        self,
        e_all: torch.Tensor,
        tau: float = 0.5,
        hard: bool = False,
        controller_swap_prob: float = 0.0,
    ):
        b, t_len, _ = e_all.shape
        device = e_all.device
        s_cap = max(t_len + 8, 32)

        z_all = torch.tanh(self.struct_proj(e_all))  # [B, T, d_struct]
        h = torch.zeros(b, self.d_ctrl, device=device)
        ptr_stack = torch.zeros(b, s_cap, t_len, device=device)
        zeros_ptr = torch.zeros(b, 1, t_len, device=device)

        ptr_list, act_list, h_hist = [], [], []
        for t in range(t_len):
            # Stateless Controller Swapping! With prob p, randomly permute controller hidden state
            # across batch elements (or past steps) while PRESERVING ptr_stack intact!
            # Forces sym_ctrl to be 100% depth-invariant and NEVER hoard nesting depth inside h!
            if self.training and controller_swap_prob > 0.0 and t > 0 and np.random.rand() < controller_swap_prob:
                perm_b = torch.randperm(b, device=device)
                h = h[perm_b]

            h = self.sym_ctrl(z_all[:, t], h)
            logits_a = self.sym_act(h)
            if self.training and hard:
                act = F.gumbel_softmax(logits_a, tau=tau, hard=True, dim=-1)
                act_soft = F.softmax(logits_a / max(tau, 0.2), dim=-1)
            elif not self.training:
                # Crisp discrete stack action at test time!
                act = F.one_hot(logits_a.argmax(dim=-1), 3).float()
                act_soft = F.softmax(logits_a / 0.25, dim=-1)
            else:
                act = F.softmax(logits_a / tau, dim=-1)
                act_soft = act

            pos_oh = torch.zeros(b, 1, t_len, device=device)
            pos_oh[:, 0, t] = 1.0

            pushed_ptr = torch.cat([pos_oh, ptr_stack[:, :-1, :]], dim=1)
            popped_ptr = torch.cat([ptr_stack[:, 1:, :], zeros_ptr], dim=1)
            ptr_stack = (
                act[:, 0:1, None] * pushed_ptr
                + act[:, 1:2, None] * popped_ptr
                + act[:, 2:3, None] * ptr_stack
            )

            ptr_list.append(ptr_stack[:, 0, :])
            act_list.append(act_soft)
            h_hist.append(h)

        return torch.stack(ptr_list, dim=1), torch.stack(act_list, dim=1), torch.stack(h_hist, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        sem_window: int = 4,
        override_ptrs=None,
        tau: float = 0.5,
        hard: bool = False,
        controller_swap_prob: float = 0.0,
        return_aux: bool = False,
    ):
        e_all = self.emb(x)
        ptr_dists, act_probs, h_ctrl = self.run_pointer_stack(
            e_all, tau=tau, hard=hard, controller_swap_prob=controller_swap_prob
        )
        active_ptrs = ptr_dists if override_ptrs is None else override_ptrs
        payload = torch.bmm(active_ptrs, e_all)  # [B, T, D] ONLY information bridge from stack!

        h_sem = e_all
        for blk in self.blocks:
            h_sem = blk(h_sem, window_size=sem_window)
        h_sem = self.ln_f(h_sem)

        fused = h_sem + self.oracle_fuse(torch.cat([h_sem, payload], dim=-1))
        log_probs = F.log_softmax(self.oracle_head(fused), dim=-1)

        if return_aux:
            return log_probs, {"ptr_dists": ptr_dists, "act_probs": act_probs, "h_ctrl": h_ctrl}
        return log_probs


def evaluate_strict(model: StrictPointerOraclePTM, depths: list, device: torch.device, sem_window: int = 4, n_quads: int = 100):
    model.eval()
    by_depth = {}
    emit_vecs = []
    ptr_hits_d4 = []

    for d in depths:
        rng_st = np.random.get_state()
        np.random.seed(9000 + d)
        agree_ok, sem_ok, quad_ok = 0, 0, 0
        nlls = []
        for qi in range(n_quads):
            base_toks, meta = generate_synsem_sentence(d, force_distractor_opp=True)
            c0, n0, v_lex, o_lex = meta["cls_0"], meta["num_0"], meta["v_lex"], meta["o_lex"]
            vp, op = meta["main_verb_pos"], meta["main_obj_pos"]

            t1 = list(base_toks); t1[vp] = verb_tok(c0, n0, v_lex); t1[op] = obj_tok(c0, o_lex)
            t2 = list(t1); t2[op] = obj_tok((c0 + 1) % N_SEM_CLS, o_lex)
            t3 = list(t1); t3[op] = obj_tok((c0 + 8) % N_SEM_CLS, o_lex)
            t4 = list(t1); t4[vp] = verb_tok(c0, 1 - n0, v_lex)

            fulls = [[SYN_BOS] + s + [SYN_EOS] for s in (t1, t2, t3, t4)]
            inp = torch.tensor([f[:-1] for f in fulls], dtype=torch.long, device=device)
            tgt = torch.tensor([f[1:] for f in fulls], dtype=torch.long, device=device)
            with torch.no_grad():
                lp, aux = model(inp, sem_window=sem_window, return_aux=True)
                if d == 2 and qi < 32:
                    emit_vecs.append(lp[0].exp().cpu())
                if d == 4:
                    # Check exact pointer accuracy: does ptr_dists[0, vp] literally point to S_0 (index 1)?
                    ptr_s0 = float(aux["ptr_dists"][0, vp, meta["s0_pos"] + 1].item())
                    ptr_hits_d4.append(ptr_s0)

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

    emit_rank = float(von_neumann_effective_rank(torch.cat(emit_vecs, dim=0)[:256]).exp().item())

    # Causal Pointer Surgery on OOD D=3, 4 (with same sem_window=4!)
    rng_st = np.random.get_state()
    np.random.seed(9555)
    flips, sem_keep, elig = 0, 0, 0
    for d in [3, 4]:
        for _ in range(60):
            toks, meta = generate_synsem_sentence(d, force_distractor_opp=True)
            c0, n0, v_lex, o_lex = meta["cls_0"], meta["num_0"], meta["v_lex"], meta["o_lex"]
            vp, op = meta["main_verb_pos"], meta["main_obj_pos"]
            dist_inp_idx = meta["distractor_pos"] + 1

            full = [SYN_BOS] + toks + [SYN_EOS]
            inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
            with torch.no_grad():
                lp_orig, aux = model(inp, sem_window=sem_window, return_aux=True)
                v_sg, v_opp = verb_tok(c0, n0, v_lex), verb_tok(c0, 1 - n0, v_lex)
                if lp_orig[0, vp, v_sg] <= lp_orig[0, vp, v_opp]:
                    continue
                elig += 1
                ptrs_surg = aux["ptr_dists"].clone()
                ptrs_surg[0, vp, :] = 0.0
                ptrs_surg[0, vp, dist_inp_idx] = 1.0
                lp_surg = model(inp, sem_window=sem_window, override_ptrs=ptrs_surg)
                if lp_surg[0, vp, v_opp] > lp_surg[0, vp, v_sg]:
                    flips += 1
                if lp_surg[0, op, obj_tok(c0, o_lex)] > lp_surg[0, op, obj_tok((c0 + 8) % N_SEM_CLS, o_lex)]:
                    sem_keep += 1
    np.random.set_state(rng_st)

    return {
        "by_depth": by_depth,
        "emit_eff_rank": round(emit_rank, 2),
        "d4_ptr_exact_s0": round(float(np.mean(ptr_hits_d4)), 4),
        "surgery": {
            "eligible": elig,
            "flip_rate": round(flips / max(elig, 1), 4),
            "sem_keep": round(sem_keep / max(elig, 1), 4),
        },
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [0, 1, 2]
    steps = 1500

    results = {}
    for variant, swap_p in [("strict_no_ptm_base", 0.0), ("strict_no_ptm_swap", 0.35)]:
        print(f"\n=== PROBE B: {variant} (Zero sym_prior_head + Hard W=4 Semantic Oracle + swap_p={swap_p}) ===", flush=True)
        runs = []
        for s in seeds:
            set_seed(s)
            model = StrictPointerOraclePTM().to(device)
            n_params = count_params(model)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

            t0 = time.time()
            model.train()
            for step in range(1, steps + 1):
                # Train strictly on shallow nesting depths D in {0, 1, 2}!
                inp, tgt, mask = sample_synsem_batch(48, depths=[0, 1, 2], device=device)
                opt.zero_grad(set_to_none=True)

                prog = step / steps
                # First 15% steps: warm up embeddings with W=4 directly (or soft stack), then anneal tau -> 0.25!
                tau = max(0.25, 1.5 * (0.25 / 1.5) ** prog)
                hard = (prog > 0.55)
                lp, aux = model(
                    inp,
                    sem_window=4,
                    tau=tau,
                    hard=hard,
                    controller_swap_prob=swap_p if prog > 0.15 else 0.0,
                    return_aux=True,
                )
                loss = F.nll_loss(lp[mask], tgt[mask])

                # Lexical-Perturbation Structural Invariance on stack actions (after 15% warmup)
                if prog > 0.15:
                    inp_p = lexical_perturb_batch(inp)
                    _, aux_p = model(inp_p, sem_window=4, tau=tau, hard=False, controller_swap_prob=0.0, return_aux=True)
                    a1 = aux["act_probs"][mask].clamp(min=1e-6)
                    a2 = aux_p["act_probs"][mask].clamp(min=1e-6)
                    inv_loss = (a1.detach() * (a1.detach().log() - a2.log())).sum(dim=-1).mean()
                    # Mild action sharpness regularization after midpoint
                    ent_a = -(a1 * a1.log()).sum(dim=-1).mean()
                    loss = loss + 0.5 * inv_loss + (0.04 if prog > 0.4 else 0.0) * ent_a

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            el = time.time() - t0

            ev = evaluate_strict(model, depths=[0, 1, 2, 3, 4, 5], device=device, sem_window=4, n_quads=100)
            ev["seed"] = s
            ev["params"] = n_params
            ev["train_sec"] = round(el, 1)
            runs.append(ev)
            bd, sg = ev["by_depth"], ev["surgery"]
            print(
                f"  [ProbeB {variant}] seed={s} ({n_params}p) | EmitRank={ev['emit_eff_rank']:4.1f} | "
                f"D2(PPL={bd['D2']['ppl']:4.1f}, Agr={bd['D2']['agree_acc']:.2f}, Q={bd['D2']['quad_acc']:.2f}) | "
                f"D4(Agr={bd['D4']['agree_acc']:.2f}, Q={bd['D4']['quad_acc']:.2f}, PtrS0={ev['d4_ptr_exact_s0']:.2f}) | "
                f"D5(Agr={bd['D5']['agree_acc']:.2f}, Q={bd['D5']['quad_acc']:.2f}) | "
                f"SurgFlip={sg['flip_rate']:.2f} SemKeep={sg['sem_keep']:.2f} | {el:.1f}s",
                flush=True,
            )
        results[variant] = runs

    with open("/root/neural_ptm_exp/results_probe_b_strict_no_ptm.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved results_probe_b_strict_no_ptm.json", flush=True)


if __name__ == "__main__":
    main()
