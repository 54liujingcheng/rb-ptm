"""
A100 EXPERIMENT 1B: Long-Context RULER-Style Passkey & Multi-Key Retrieval inside REAL WikiText-103 Haystacks!
  Models (100% Frozen BF16 on A100-SXM4-80GB):
    1. Qwen2.5-3B        (3.09B, top_layers=20, d=2048)
    2. Meta-Llama-3.1-8B (8.03B, top_layers=20, d=4096)

  Protocol (ZERO Needle-Position Supervision! Pure End-to-End Marginal Log-Likelihood Training!):
    - Realistic StreamingLLM baseline: S = 4 Attention Sinks + W = 32 Local Sliding Window!
    - Real Wikipedia haystacks strictly disjoint:
        * Train ONLY on WikiText-103 `val` paragraphs at SHORT length `L_train = 128` tokens (200 instances)!
        * Test on UNSEEN WikiText-103 `test` paragraphs across 3 lengths (up to 4x OOD extrapolation!):
            - `L = 128` (ID)
            - `L = 256` (2x OOD)
            - `L = 512` (4x OOD — StreamingLLM-W32 sees only 7% of context!)
    - Two RULER Tasks:
        1. `ruler_1key`: 1 random 5-digit passkey planted at arbitrary unaligned depth 15%–65% inside WikiText-103.
        2. `ruler_2key`: 2 distinct labeled keys ("Alpha code: XXXXX", "Beta code: YYYYY") planted at two
           separate random depths; randomly queries Alpha or Beta at the end (tests Multi-Slot H=4 Beam Pointers!).
    - Architecture: Ultra-Lightweight **Overlapping Block-Slot KV-Pointer RB-PTM** (stride=8, span=12 KV tokens;
      ONLY ~0.001%–0.002% trainable params!). Runs in O(L / 8) discrete pointer-stack steps and unmasks
      Top-1 (12 KV slots = 2.3% of L=512) or Top-4 (<=36 KV slots = 7% of L=512) causal beam KV blocks!
"""

import argparse
import gzip
import json
import math
import os
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import count_params, set_seed, summarize_seeds
from exp_a100_1a_modern_llm_kvptr import forward_frozen_bottom, forward_frozen_top_batched


def build_ruler_dataset(
    tok,
    docs: List[str],
    n_samples: int,
    target_len: int,
    task: str,
    seed: int,
    bos: List[int],
    sink: int = 4,
    window: int = 32,
) -> List[Dict]:
    """Builds real WikiText-103 haystack passkey / 2-key retrieval instances with arbitrary unaligned needle depth."""
    rng = np.random.RandomState(seed)
    pool_ids = tok.encode("\n".join(docs), add_special_tokens=False)
    items = []
    for i in range(n_samples):
        if task == "ruler_1key":
            code = f"{int(rng.randint(10000, 99999))}"
            needle = tok.encode(f" Note: the secret passkey is {code}.", add_special_tokens=False)
            query = tok.encode(" Question: what is the secret passkey? Answer: the secret passkey is", add_special_tokens=False)
            ans = tok.encode(f" {code}", add_special_tokens=False)
            hay_need = max(target_len - len(bos) - len(needle) - len(query) - len(ans), 40)
            st = int(rng.randint(0, max(1, len(pool_ids) - hay_need - 5)))
            hay = pool_ids[st : st + hay_need]
            # Place needle strictly outside [0..sink+4] and strictly outside last `window+4` tokens!
            lo_pos = max(sink + 6, int(hay_need * 0.12))
            hi_pos = max(lo_pos + 1, min(hay_need - window - 6, int(hay_need * 0.65)))
            ins = int(rng.randint(lo_pos, hi_pos))
            prefix = bos + hay[:ins] + needle + hay[ins:] + query
            needle_span = (len(bos) + ins, len(bos) + ins + len(needle))
        else:
            # 2-Key RULER: two distinct keys at two separate depths, query randomly selects Alpha or Beta!
            c_a = f"{int(rng.randint(10000, 99999))}"
            c_b = f"{int(rng.randint(10000, 99999))}"
            n_a = tok.encode(f" Alpha secret code is {c_a}.", add_special_tokens=False)
            n_b = tok.encode(f" Beta secret code is {c_b}.", add_special_tokens=False)
            ask_a = bool(rng.rand() < 0.5)
            q_name = "Alpha" if ask_a else "Beta"
            code = c_a if ask_a else c_b
            query = tok.encode(f" Question: what is the {q_name} secret code? Answer: the {q_name} secret code is", add_special_tokens=False)
            ans = tok.encode(f" {code}", add_special_tokens=False)
            hay_need = max(target_len - len(bos) - len(n_a) - len(n_b) - len(query) - len(ans), 48)
            st = int(rng.randint(0, max(1, len(pool_ids) - hay_need - 5)))
            hay = pool_ids[st : st + hay_need]
            p1 = max(sink + 6, int(hay_need * rng.uniform(0.12, 0.28)))
            p2 = max(p1 + 10, min(hay_need - window - 6, int(hay_need * rng.uniform(0.45, 0.68))))
            prefix = bos + hay[:p1] + n_a + hay[p1:p2] + n_b + hay[p2:] + query
            if ask_a:
                needle_span = (len(bos) + p1, len(bos) + p1 + len(n_a))
            else:
                needle_span = (len(bos) + p2 + len(n_a), len(bos) + p2 + len(n_a) + len(n_b))

        items.append({"prefix": prefix, "ans": ans, "code": code, "needle_span": needle_span})
    return items


def make_block_spans(prefix_len: int, stride: int = 8, span: int = 12) -> List[Tuple[int, int]]:
    blocks = []
    for s in range(0, prefix_len, stride):
        blocks.append((s, min(prefix_len, s + span)))
    return blocks


@torch.no_grad()
def precompute_block_obs(
    model,
    item: Dict,
    sink: int,
    window: int,
    top_layers: int,
    stride: int,
    span: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
    """
    Precomputes:
      - `block_feats [N_blk, 2*D]`: mean+max pooled frozen LLM embeddings of each block
      - `ans_log_obs [N_blk + 1]`: exact sum log P_LLM(ans | SWA, block_c) where col 0 = empty SWA!
    """
    full_ids = item["prefix"] + item["ans"]
    p_len = len(item["prefix"])
    a_len = len(item["ans"])
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    t_len = inp.shape[1]

    e_tok, h_mid, pos_emb, m_swa = forward_frozen_bottom(model, inp, sink, window, top_layers)
    blocks = make_block_spans(p_len, stride=stride, span=span)
    n_blk = len(blocks)

    # Pool block embedding features [N_blk, 2*D]
    e_f = e_tok[0].float()
    b_feats = []
    for s, e in blocks:
        seg = e_f[s:e]
        b_feats.append(torch.cat([seg.mean(dim=0), seg.max(dim=0).values], dim=-1))
    b_feats_t = torch.stack(b_feats, dim=0)  # [N_blk, 2*D]

    # Candidate masks: 0 = empty SWA; 1..N_blk = unmask block (s..e) for query/answer positions!
    n_cands = n_blk + 1
    masks = m_swa.expand(n_cands, 1, t_len, t_len).clone()
    for bi, (s, e) in enumerate(blocks):
        masks[bi + 1, 0, e:, s:e] = 0.0

    hx = forward_frozen_top_batched(model, h_mid, pos_emb, masks, top_layers, chunk_size=16)  # [N_blk+1, T, D]
    # Only need logits at answer prediction positions [p_len-1 .. p_len+a_len-2]!
    hx_ans = hx[:, p_len - 1 : p_len - 1 + a_len, :]  # [N_blk+1, a_len, D]
    lg = model.lm_head(hx_ans).float()                # [N_blk+1, a_len, V]
    lp = F.log_softmax(lg, dim=-1)
    ans_t = torch.tensor(item["ans"], dtype=torch.long, device=device)
    ans_ll = lp[:, torch.arange(a_len, device=device), ans_t].sum(dim=-1)  # [N_blk+1]
    return b_feats_t.detach(), ans_ll.detach(), blocks


class BlockKVPointerRBPTM(nn.Module):
    """
    Ultra-Lightweight Block-Slot Discrete Beam-FIVO Pointer-Stack RB-PTM (~0.002% of 3B/8B LLM)!
    Operates at block granularity (O(L / stride) steps), learns purely from end-to-end answer
    log-likelihood (ZERO needle-location labels!) to PUSH salient key-value blocks onto its
    discrete stack and hold them across 4x OOD WikiText-103 haystacks!
    """

    NUM_ACTIONS = 3  # 0: PUSH block b, 1: POP (masked if empty), 2: NOOP

    def __init__(self, d_llm: int, num_states: int = 6, d_role: int = 16):
        super().__init__()
        self.Q = num_states
        self.d_role = d_role
        self.block_proj = nn.Linear(2 * d_llm, d_role)
        self.act_net = nn.Sequential(
            nn.Linear(num_states + d_role + 1, 48),
            nn.Tanh(),
            nn.Linear(48, self.NUM_ACTIONS),
        )
        self.trans_logits = nn.Parameter(torch.randn(self.NUM_ACTIONS, 2, num_states, num_states) * 0.15)
        with torch.no_grad():
            self.trans_logits.add_(torch.eye(num_states)[None, None, :, :] * 1.2)
        self.init_belief_logits = nn.Parameter(torch.zeros(num_states))

    def forward_blocks(
        self,
        b_feats: torch.Tensor,          # [N_blk, 2*D]
        ans_ll: torch.Tensor = None,    # [N_blk + 1] (col 0 = empty, col b+1 = block b)
        num_particles: int = 12,
        gumbel_noise: float = 0.0,
    ) -> Dict:
        n_blk = b_feats.shape[0]
        k = num_particles
        device = b_feats.device
        s_cap = max(n_blk + 4, 32)

        z_blk = torch.tanh(self.block_proj(b_feats))  # [N_blk, d_role]
        ptr_stack = torch.zeros(k, s_cap, dtype=torch.long, device=device)
        sp = torch.zeros(k, dtype=torch.long, device=device)
        belief = F.softmax(self.init_belief_logits, dim=-1).unsqueeze(0).expand(k, self.Q).clone()
        log_w = torch.full((k,), -1e9, device=device)
        log_w[0] = 0.0

        ar_k = torch.arange(k, device=device)
        k3 = k * self.NUM_ACTIONS
        ar_k3 = torch.arange(k3, device=device)
        idx_g = ar_k3[None, :].expand(k3, k3)
        pos_w = torch.arange(1, s_cap + 1, device=device, dtype=torch.long) * 2654435761

        # Step through all blocks causally (pure action prior transitions across haystack!)
        for bi in range(n_blk):
            z_t = z_blk[bi].unsqueeze(0).expand(k, -1)
            is_empty_b = (sp == 0)
            is_empty = is_empty_b.float().unsqueeze(-1)

            raw_a = self.act_net(torch.cat([belief, z_t, is_empty], dim=-1))
            logits_a = (3.5 * torch.tanh(raw_a / 3.5)) if self.training else raw_a
            logits_a = logits_a.clone()
            logits_a[:, 1] = torch.where(is_empty_b, torch.full_like(logits_a[:, 1], -1e9), logits_a[:, 1])
            log_p_act = F.log_softmax(logits_a, dim=-1)  # [K, 3]

            cand_stacks, cand_sps, cand_bels = [], [], []
            for a_idx in range(self.NUM_ACTIONS):
                if a_idx == 0:
                    st_c = ptr_stack.clone()
                    st_c[ar_k, sp.clamp(0, s_cap - 1)] = bi
                    sp_c = (sp + 1).clamp(0, s_cap)
                elif a_idx == 1:
                    st_c = ptr_stack
                    sp_c = (sp - 1).clamp(min=0)
                else:
                    st_c = ptr_stack
                    sp_c = sp
                empty_c = (sp_c == 0).long()
                T_mat = F.softmax(self.trans_logits[a_idx], dim=-1)
                b_c = torch.bmm(belief.unsqueeze(1), T_mat[empty_c]).squeeze(1)
                cand_stacks.append(st_c); cand_sps.append(sp_c); cand_bels.append(b_c)

            flat_lw = (log_w.unsqueeze(-1) + log_p_act).reshape(k3)
            c_stacks = torch.stack(cand_stacks, dim=1).reshape(k3, s_cap)
            c_sps = torch.stack(cand_sps, dim=1).reshape(k3)
            c_bels = torch.stack(cand_bels, dim=1).reshape(k3, self.Q)

            # Exact Hypothesis Recombination (Duplicate-Stack Merging!)
            if k > 1:
                with torch.no_grad():
                    active_cells = torch.arange(s_cap, device=device)[None, :] < c_sps.unsqueeze(-1)
                    st_hash = ((c_stacks + 1) * active_cells.long() * pos_w[None, :]).sum(dim=-1)
                    sig = c_sps * 1000003 + (st_hash % 1000003)
                    eq = (sig.unsqueeze(1) == sig.unsqueeze(0)) & (flat_lw.unsqueeze(0) > -1e5)
                    first_i = torch.where(eq, idx_g, torch.full_like(idx_g, k3)).min(dim=-1).values
                    is_canon = (first_i == ar_k3) & (flat_lw > -1e5)
                class_m = eq & is_canon.unsqueeze(1)
                lw_m = torch.where(class_m, flat_lw.unsqueeze(0).expand_as(class_m), torch.full_like(flat_lw.unsqueeze(0).expand_as(class_m), -1e9))
                merged_lw = torch.where(is_canon, torch.logsumexp(lw_m, dim=-1), torch.full_like(flat_lw, -1e9))
                merge_w = F.softmax(lw_m, dim=-1) * class_m.float()
                c_bels = merge_w @ c_bels
                flat_sel = merged_lw
            else:
                flat_sel = flat_lw

            if self.training and gumbel_noise > 0.0:
                u = torch.rand_like(flat_sel).clamp(1e-6, 1.0 - 1e-6)
                score_r = flat_sel - gumbel_noise * torch.log(-torch.log(u))
                _, top_idx = torch.topk(score_r, k=k, dim=-1)
                top_lw = flat_sel[top_idx]
            else:
                top_lw, top_idx = torch.topk(flat_sel, k=k, dim=-1)

            norm_shift = top_lw.max()
            log_w = torch.where(top_lw > -1e5, top_lw - norm_shift, torch.full_like(top_lw, -1e9))
            ptr_stack = c_stacks[top_idx]
            sp = c_sps[top_idx]
            belief = c_bels[top_idx]

        # Final normalized beam weights over surviving discrete stack hypotheses!
        prior_w = F.softmax(log_w, dim=-1)  # [K]
        top_blk = ptr_stack[ar_k, (sp - 1).clamp(0, s_cap - 1)]
        cols = torch.where(sp > 0, top_blk + 1, torch.zeros_like(top_blk))  # 0=empty, b+1=block b

        # Aggregate posterior mass over ALL blocks currently held on the surviving stacks (for Multi-Slot H=4!)
        block_scores: Dict[int, float] = {}
        with torch.no_grad():
            pw_l = prior_w.tolist()
            for ki in range(k):
                if pw_l[ki] <= 1e-5:
                    continue
                d_k = int(sp[ki].item())
                for depth_i in range(d_k):
                    b_id = int(ptr_stack[ki, depth_i].item())
                    # Give slightly higher weight to top-of-stack entries
                    block_scores[b_id] = block_scores.get(b_id, 0.0) + pw_l[ki] * (1.0 if depth_i == d_k - 1 else 0.7)
        ranked_blocks = [b for b, _ in sorted(block_scores.items(), key=lambda x: -x[1])]

        loss = None
        if ans_ll is not None:
            # Exact marginal log-likelihood over surviving K discrete pointer hypotheses!
            log_post = F.log_softmax(log_w, dim=-1) + ans_ll[cols]
            loss = -torch.logsumexp(log_post, dim=-1)
        return {"loss": loss, "ranked_blocks": ranked_blocks, "top1_col": int(cols[prior_w.argmax()].item())}


@torch.no_grad()
def eval_ruler_item(model, tok, item: Dict, chosen_blocks: List[Tuple[int, int]], mode: str, sink: int, window: int, top_layers: int, device: torch.device) -> Tuple[int, float]:
    """Evaluates Exact Match (greedy argmax over all answer tokens) + Answer NLL for one RULER item."""
    full_ids = item["prefix"] + item["ans"]
    p_len = len(item["prefix"])
    a_len = len(item["ans"])
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    t_len = inp.shape[1]

    if mode == "full":
        lg = model(inp).logits[0, p_len - 1 : p_len - 1 + a_len].float()
    else:
        _, h_mid, pos_emb, m_swa = forward_frozen_bottom(model, inp, sink, window, top_layers)
        mask = m_swa.clone()
        for s, e in chosen_blocks:
            mask[0, 0, e:, s:e] = 0.0
        hx = forward_frozen_top_batched(model, h_mid, pos_emb, mask, top_layers, chunk_size=1)[0]
        lg = model.lm_head(hx[p_len - 1 : p_len - 1 + a_len]).float()

    lp = F.log_softmax(lg, dim=-1)
    ans_t = torch.tensor(item["ans"], dtype=torch.long, device=device)
    nll = -lp[torch.arange(a_len, device=device), ans_t].mean().item()
    pred_ids = lg.argmax(dim=-1).tolist()
    em = int(pred_ids == item["ans"])
    return em, nll


def run_ruler_for_llm(model_label: str, model_path: str, top_layers: int, n_train: int, epochs: int, seeds: List[int], device: torch.device) -> Dict:
    print(f"\n==================== EXP 1B RULER: {model_label} | S=4, W=32, top_layers={top_layers} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    d_llm = mdl.config.hidden_size
    n_total = sum(p.numel() for p in mdl.parameters())
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else [tok.eos_token_id]

    wt_val = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/val/val.jsonl.gz", "rt")]
    wt_test = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/test/test.jsonl.gz", "rt")]

    sink, window, stride, span = 4, 32, 8, 12
    out_tasks = {}

    for task in ["ruler_1key", "ruler_2key"]:
        print(f"\n  --- Task: {task} (Train ONLY on L=128 WikiText-val -> Test L=128, 256, 512 WikiText-test!) ---", flush=True)
        train_items = build_ruler_dataset(tok, wt_val, n_train, 128, task, seed=101, bos=bos, sink=sink, window=window)
        test_by_L = {
            "L128": build_ruler_dataset(tok, wt_test, 60, 128, task, seed=201, bos=bos, sink=sink, window=window),
            "L256": build_ruler_dataset(tok, wt_test, 60, 256, task, seed=301, bos=bos, sink=sink, window=window),
            "L512": build_ruler_dataset(tok, wt_test, 40, 512, task, seed=401, bos=bos, sink=sink, window=window),
        }

        # Precompute train block obs tables ONCE
        t0 = time.time()
        tr_cache = []
        for it in train_items:
            bf, all_ll, _ = precompute_block_obs(mdl, it, sink, window, top_layers, stride, span, device)
            tr_cache.append((bf, all_ll))
        print(f"    Precomputed {len(tr_cache)} L=128 train items in {time.time()-t0:.1f}s", flush=True)

        # Evaluate deterministic baselines: Full-Attn & StreamingLLM(S=4, W=32)
        base_res = {}
        for bmode in ["full", "swa"]:
            b_by_L = {}
            for lk, items in test_by_L.items():
                ems, nlls = [], []
                for it in items:
                    em, nll = eval_ruler_item(mdl, tok, it, [], bmode, sink, window, top_layers, device)
                    ems.append(em); nlls.append(nll)
                b_by_L[lk] = {"em": round(float(np.mean(ems)), 4), "ans_nll": round(float(np.mean(nlls)), 3)}
            base_res[bmode] = b_by_L
            print(f"    [{bmode:10s}] " + " | ".join(f"{lk}: EM={v['em']*100:5.1f}%, NLL={v['ans_nll']:.2f}" for lk, v in b_by_L.items()), flush=True)

        # Precompute test block embeddings ONCE (fast!)
        test_bf = {}
        for lk, items in test_by_L.items():
            lst = []
            for it in items:
                p_len = len(it["prefix"])
                inp = torch.tensor([it["prefix"]], dtype=torch.long, device=device)
                e_f = mdl.model.embed_tokens(inp)[0].float()
                blks = make_block_spans(p_len, stride=stride, span=span)
                bf = torch.stack([torch.cat([e_f[s:e].mean(0), e_f[s:e].max(0).values], -1) for s, e in blks], 0).detach().cpu()
                lst.append((bf, blks))
            test_bf[lk] = lst

        # Train & evaluate OURS: Block KV-Pointer RB-PTM (H=1 block = 12 KV slots & H=4 blocks <= 48 KV slots!)
        h1_runs, h4_runs = [], []
        ctrl_p = 0
        for s in seeds:
            set_seed(s)
            ctrl = BlockKVPointerRBPTM(d_llm, num_states=6, d_role=16).to(device)
            ctrl_p = count_params(ctrl)
            opt = torch.optim.AdamW(ctrl.parameters(), lr=6e-3, weight_decay=1e-4)
            tot_st = epochs * len(tr_cache)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_st, eta_min=3e-4)
            rng_s = np.random.RandomState(500 + s)
            ctrl.train()
            si = 0
            for ep in range(epochs):
                for idx in rng_s.permutation(len(tr_cache)):
                    si += 1
                    bf, all_ll = tr_cache[idx]
                    opt.zero_grad(set_to_none=True)
                    g_cur = 0.35 * max(0.0, 1.0 - (si / tot_st) / 0.6)
                    res = ctrl.forward_blocks(bf, all_ll, num_particles=12, gumbel_noise=g_cur)
                    res["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
                    opt.step()
                    sched.step()
            ctrl.eval()

            r1_by_L, r4_by_L = {}, {}
            with torch.no_grad():
                for lk, items in test_by_L.items():
                    e1s, n1s, e4s, n4s = [], [], [], []
                    for it, (bf_c, blks) in zip(items, test_bf[lk]):
                        ro = ctrl.forward_blocks(bf_c.to(device), None, num_particles=12, gumbel_noise=0.0)
                        rb_ids = ro["ranked_blocks"]
                        sel1 = [blks[rb_ids[0]]] if len(rb_ids) >= 1 else []
                        sel4 = [blks[b] for b in rb_ids[:4]]
                        em1, nl1 = eval_ruler_item(mdl, tok, it, sel1, "ptr", sink, window, top_layers, device)
                        em4, nl4 = eval_ruler_item(mdl, tok, it, sel4, "ptr", sink, window, top_layers, device)
                        e1s.append(em1); n1s.append(nl1); e4s.append(em4); n4s.append(nl4)
                    r1_by_L[lk] = {"em": round(float(np.mean(e1s)), 4), "ans_nll": round(float(np.mean(n1s)), 3)}
                    r4_by_L[lk] = {"em": round(float(np.mean(e4s)), 4), "ans_nll": round(float(np.mean(n4s)), 3)}
            h1_runs.append({"seed": s, "by_L": r1_by_L})
            h4_runs.append({"seed": s, "by_L": r4_by_L})
            print(f"    [KV-Ptr H=1 s={s}] ({ctrl_p}p={ctrl_p/n_total*100:.4f}%) " + " | ".join(f"{lk}: EM={v['em']*100:5.1f}%, NLL={v['ans_nll']:.2f}" for lk, v in r1_by_L.items()), flush=True)
            print(f"    [KV-Ptr H=4 s={s}] (Top-4 blks) " + " | ".join(f"{lk}: EM={v['em']*100:5.1f}%, NLL={v['ans_nll']:.2f}" for lk, v in r4_by_L.items()), flush=True)

        def agg_r(runs):
            return {
                "trainable_params": ctrl_p,
                "trainable_pct": round(ctrl_p / n_total * 100.0, 5),
                "by_L": {
                    lk: {
                        "em": summarize_seeds([r["by_L"][lk]["em"] for r in runs]),
                        "ans_nll": summarize_seeds([r["by_L"][lk]["ans_nll"] for r in runs]),
                    }
                    for lk in ["L128", "L256", "L512"]
                },
                "runs": runs,
            }

        out_tasks[task] = {
            "full_attn": base_res["full"],
            "streaming_swa_w32": base_res["swa"],
            "kv_ptr_block_h1": agg_r(h1_runs),
            "kv_ptr_block_h4": agg_r(h4_runs),
        }

    del mdl
    torch.cuda.empty_cache()
    return {"model_path": model_path, "total_params": n_total, "top_layers": top_layers, "tasks": out_tasks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, nargs="+", default=["qwen25_3b", "llama31_8b"])
    parser.add_argument("--n_train", type=int, default=180)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp1b_ruler.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    specs = {
        "qwen25_3b": ("Qwen2.5-3B", "/public/huggingface-models/Qwen/Qwen2.5-3B", 20),
        "llama31_8b": ("Meta-Llama-3.1-8B", "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B", 22),
    }
    out = {"meta": vars(args), "gpu": torch.cuda.get_device_name(0), "models": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for mk in args.models:
        lbl, mpath, tl = specs[mk]
        out["models"][mk] = run_ruler_for_llm(lbl, mpath, tl, args.n_train, args.epochs, args.seeds, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print(f"\nSaved A100 Exp 1B RULER results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
