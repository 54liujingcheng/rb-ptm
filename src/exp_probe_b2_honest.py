"""
DECISIVE PROBE B2: 100% SHORTCUT-FREE Strict Pointer-Only Oracle PTM!

Crucial scientific bug caught in Probe B:
  - Previously, training used `force_distractor_opp=True`, so embedded verb V_1 (distance 3 before V_0)
    ALWAYS had number `1 - num_0` -> a local W=4 Transformer could cheat with 100% accuracy by flipping V_1!
  - Here, TRAINING uses `force_distractor_opp=False` (embedded clause numbers & semantic classes are
    100% INDEPENDENT uniform random -> ZERO mutual information between local window W=4 and outer subject S_0!).
  - EVALUATION still tests ADVERSARIAL opposite-number distractors (`force_distractor_opp=True`) at D=0..5!

Now it is INFORMATION-THEORETICALLY IMPOSSIBLE for any W=4 semantic oracle to exceed 50% agreement
on D >= 1 WITHOUT the symbolic pointer stack literally pointing to S_0 (`PtrS0 -> 1.0`)!

Compares (3 seeds each):
  1. `rope_tf_full` (Full-attention 3L RoPE Transformer on honest training data)
  2. `local_w4_tf` (W=4 Transformer WITHOUT pointer stack -> confirms info-theoretic ceiling = 0.50!)
  3. `strict_no_ptm_base` (Pointer-Only Stack + W=4 Semantic Oracle, swap_p=0.0)
  4. `strict_no_ptm_swap` (Pointer-Only Stack + W=4 Semantic Oracle + Stateless Controller Swapping!)
"""

import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from common import RoPETransformerLM, count_params, set_seed, von_neumann_effective_rank
from exp_prop3_no_ptm import (
    N_SEM_CLS,
    SYN_BOS,
    SYN_EOS,
    SYN_PAD,
    SYN_VOCAB,
    generate_synsem_sentence,
    lexical_perturb_batch,
    obj_tok,
    verb_tok,
)
from exp_probe_b_strict_no_ptm import StrictPointerOraclePTM, evaluate_strict


def sample_honest_synsem_batch(batch_size: int, depths: list, device: torch.device):
    """Training generator with force_distractor_opp=False -> ZERO local-window leakage!"""
    seqs = []
    max_len = 0
    for _ in range(batch_size):
        d = int(np.random.choice(depths))
        toks, _ = generate_synsem_sentence(d, force_distractor_opp=False)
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


def eval_tf_honest(model, depths, device, sem_window=None, n_quads=100):
    model.eval()
    by_depth = {}
    for d in depths:
        rng_st = np.random.get_state()
        np.random.seed(9000 + d)
        agree_ok, quad_ok, nlls = 0, 0, []
        for _ in range(n_quads):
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
                h = model.emb(inp)
                for blk in model.blocks:
                    h = blk(h, window_size=sem_window)
                lp = F.log_softmax(model.head(model.ln_f(h)), dim=-1)
                ar_t = torch.arange(tgt.shape[1], device=device)
                ll = lp[:, ar_t, :].gather(2, tgt.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
                ll1, ll2, ll3, ll4 = [float(v) for v in ll.cpu().tolist()]
                nlls.append(-ll1 / tgt.shape[1])
            if ll1 > ll4:
                agree_ok += 1
            if (ll1 > ll2) and (ll2 > ll3) and (ll1 > ll4):
                quad_ok += 1
        np.random.set_state(rng_st)
        by_depth[f"D{d}"] = {
            "ppl": float(math.exp(min(np.mean(nlls), 20.0))),
            "agree_acc": agree_ok / n_quads,
            "quad_acc": quad_ok / n_quads,
        }
    return {"by_depth": by_depth}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [0, 1, 2]
    steps = 1500
    results = {}

    # Baselines: Full RoPE-TF & Local W=4 TF (info-theoretic sanity check!)
    for b_name, win in [("rope_tf_full", None), ("local_w4_tf", 4)]:
        print(f"\n=== PROBE B2 (100% Shortcut-Free): {b_name} ===", flush=True)
        runs = []
        for s in seeds:
            set_seed(s)
            model = RoPETransformerLM(SYN_VOCAB, SYN_VOCAB, d_model=96, n_layers=3, n_heads=4).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
            t0 = time.time()
            model.train()
            for _ in range(steps):
                inp, tgt, mask = sample_honest_synsem_batch(48, depths=[0, 1, 2], device=device)
                opt.zero_grad(set_to_none=True)
                h = model.emb(inp)
                for blk in model.blocks:
                    h = blk(h, window_size=win)
                logits = model.head(model.ln_f(h))
                loss = F.cross_entropy(logits[mask], tgt[mask])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            el = time.time() - t0
            ev = eval_tf_honest(model, [0, 1, 2, 3, 4, 5], device, sem_window=win)
            ev["seed"] = s
            runs.append(ev)
            bd = ev["by_depth"]
            print(
                f"  [ProbeB2 {b_name:18s}] seed={s} | D2(PPL={bd['D2']['ppl']:4.1f}, Agr={bd['D2']['agree_acc']:.2f}, Q={bd['D2']['quad_acc']:.2f}) | "
                f"D4(Agr={bd['D4']['agree_acc']:.2f}, Q={bd['D4']['quad_acc']:.2f}) | "
                f"D5(Agr={bd['D5']['agree_acc']:.2f}, Q={bd['D5']['quad_acc']:.2f}) | {el:.1f}s",
                flush=True,
            )
        results[b_name] = runs

    # Strict Pointer-Only Oracle PTM (base vs +Stateless Controller Swap)
    for variant, swap_p in [("strict_no_ptm_base", 0.0), ("strict_no_ptm_swap", 0.30)]:
        print(f"\n=== PROBE B2 (100% Shortcut-Free): {variant} (swap_p={swap_p}) ===", flush=True)
        runs = []
        for s in seeds:
            set_seed(s)
            model = StrictPointerOraclePTM().to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)
            t0 = time.time()
            model.train()
            for step in range(1, steps + 1):
                inp, tgt, mask = sample_honest_synsem_batch(48, depths=[0, 1, 2], device=device)
                opt.zero_grad(set_to_none=True)
                prog = step / steps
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
                if prog > 0.15:
                    inp_p = lexical_perturb_batch(inp)
                    _, aux_p = model(inp_p, sem_window=4, tau=tau, hard=False, controller_swap_prob=0.0, return_aux=True)
                    a1 = aux["act_probs"][mask].clamp(min=1e-6)
                    a2 = aux_p["act_probs"][mask].clamp(min=1e-6)
                    inv_loss = (a1.detach() * (a1.detach().log() - a2.log())).sum(dim=-1).mean()
                    ent_a = -(a1 * a1.log()).sum(dim=-1).mean()
                    loss = loss + 0.5 * inv_loss + (0.04 if prog > 0.4 else 0.0) * ent_a
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            el = time.time() - t0
            ev = evaluate_strict(model, [0, 1, 2, 3, 4, 5], device, sem_window=4, n_quads=100)
            ev["seed"] = s
            runs.append(ev)
            bd, sg = ev["by_depth"], ev["surgery"]
            print(
                f"  [ProbeB2 {variant:18s}] seed={s} | EmitRank={ev['emit_eff_rank']:4.1f} | "
                f"D2(PPL={bd['D2']['ppl']:4.1f}, Agr={bd['D2']['agree_acc']:.2f}, Q={bd['D2']['quad_acc']:.2f}) | "
                f"D4(Agr={bd['D4']['agree_acc']:.2f}, Q={bd['D4']['quad_acc']:.2f}, PtrS0={ev['d4_ptr_exact_s0']:.2f}) | "
                f"D5(Agr={bd['D5']['agree_acc']:.2f}, Q={bd['D5']['quad_acc']:.2f}) | "
                f"SurgFlip={sg['flip_rate']:.2f} SemKeep={sg['sem_keep']:.2f} | {el:.1f}s",
                flush=True,
            )
        results[variant] = runs

    with open("/root/neural_ptm_exp/results_probe_b2_honest.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved results_probe_b2_honest.json", flush=True)


if __name__ == "__main__":
    main()
