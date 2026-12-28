"""
A100 EXPERIMENT 4B (Phase 4): Full 6-Task Official BLiMP Zero-Shot Suite (1,800 Minimal Pairs!)
+ Strict Equal-KV-Budget Sparse Baselines (`StreamingLLM-W8`, `H2O-9`, `SnapKV-9`)
+ White-Box Finite-State & Syntactic-Role Program Extraction Directly on Frozen 3B & 8B LLMs!

Closes THREE top-venue reviewer critiques at once:
  1. Expands BLiMP zero-shot evaluation from 2 tasks -> ALL 6 official BLiMP tasks (300 pairs each = 1,800 pairs!),
     including out-of-phenomenon transfer to Anaphor Number & Gender Agreement (`anaphor_number_agreement`,
     `anaphor_gender_agreement`) despite training ONLY on 320 short synthetic SVA sentences!
  2. Strict Equal-KV-Budget (`9` active KV slots per step in top-20 layers):
       - `full_attn`     (O(T^2) ceiling)
       - `streaming_w4`  (S=1 + W=4 = 5 slots)
       - `streaming_w8`  (S=1 + W=8 = 9 slots — EXACT EQUAL KV BUDGET to KV-Ptr H=4!)
       - `h2o_9`         (S=1 + W=4 + 4 causal heavy-hitter tokens = 9 slots — EXACT EQUAL KV BUDGET!)
       - `snapkv_9`      (S=1 + W=4 + 4 pooled recent-attention tokens = 9 slots — EXACT EQUAL KV BUDGET!)
       - `kv_ptr_h1`     (S=1 + W=4 + 1 learned pointer slot = 6 slots, 0.0008%-0.0011% params, 3 seeds)
       - `kv_ptr_h4`     (S=1 + W=4 + 4 learned pointer slots = 9 slots, EXACT EQUAL KV BUDGET, 3 seeds!)
  3. White-Box Automaton Inspection directly on Frozen `Meta-Llama-3.1-8B` & `Qwen2.5-3B`:
       - Extracts exact mean `P(PUSH / POP / NOOP)` and 6-state belief distribution `b_t(q)` grouped by
         English syntactic role (`BOS`, `Det_Init`, `Head_Subj`, `Prep`, `Det_PP`, `Distractor_Noun`, `Adverb`, `Main_Verb`)
       - Records full token-by-token white-box execution traces on real official BLiMP sentences!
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
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv

from common import count_params, set_seed, summarize_seeds
from exp_a100_1a_modern_llm_kvptr import (
    KVPointerRBPTMController,
    extract_top_h_causal_slots,
    forward_frozen_bottom,
    forward_frozen_top_batched,
    make_english_pair,
    precompute_single_slot_table,
    score_seq_with_dynamic_slots,
)

BLIMP_ALL_6 = [
    "distractor_agreement_relational_noun",
    "distractor_agreement_relative_clause",
    "regular_plural_subject_verb_agreement_2",
    "irregular_plural_subject_verb_agreement_2",
    "anaphor_number_agreement",
    "anaphor_gender_agreement",
]


@torch.no_grad()
def score_seq_equal_kv_baseline(
    model,
    ids: List[int],
    mode: str,
    sink: int,
    window: int,
    extra_k: int,
    top_layers: int,
    device: torch.device,
) -> torch.Tensor:
    """
    Causal equal-KV-budget evaluation (`S=1 + W=4 + 4 = 9` slots at every step t) for:
      - `full`:    Full causal attention
      - `swa_w4`:  S=1, W=4 (5 slots)
      - `swa_w8`:  S=1, W=8 (9 slots — exact equal KV budget!)
      - `h2o`:     At every position t, keeps S=1 + W=4 + Top-4 evicted tokens ranked by causal
                   cumulative attention score from bottom-layer attention weights up to t-1 (strictly causal!)
      - `snapkv`:  At every position t, keeps S=1 + W=4 + Top-4 evicted tokens ranked by pooled
                   attention from local observation window `[t-3..t]` (kernel=3) from bottom-layer attention!
    Returns `[T-1, V]` fp32 log-probs.
    """
    inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    tl = inp.shape[1]
    if mode == "full":
        lg = model(inp).logits[0].float()
        return F.log_softmax(lg, dim=-1)
    if mode == "swa_w4":
        _, hm, pe, ms = forward_frozen_bottom(model, inp, sink, window, top_layers)
        hx = forward_frozen_top_batched(model, hm, pe, ms, top_layers, chunk_size=1)[0]
        return F.log_softmax(model.lm_head(hx).float(), dim=-1)
    if mode == "swa_w8":
        _, hm, pe, ms = forward_frozen_bottom(model, inp, sink, window + extra_k, top_layers)
        hx = forward_frozen_top_batched(model, hm, pe, ms, top_layers, chunk_size=1)[0]
        return F.log_softmax(model.lm_head(hx).float(), dim=-1)

    # For causal H2O and SnapKV: run full causal attention on the bottom layers to extract genuine
    # attention scores (strictly causal at each t!), then apply equal-budget 9-slot mask to top_layers!
    base = model.model
    e_tok = base.embed_tokens(inp)
    dtype = e_tok.dtype
    pos_ids = torch.arange(tl, device=device).unsqueeze(0)
    pos_emb = base.rotary_emb(e_tok, pos_ids)
    cos, sin = pos_emb
    split = len(base.layers) - top_layers

    # Run bottom layers with full causal attention and average their causal attention weights `[tl, tl]`
    neg = torch.finfo(dtype).min
    tri = torch.triu(torch.ones((tl, tl), dtype=torch.bool, device=device), diagonal=1)
    m_causal = torch.zeros((1, 1, tl, tl), dtype=dtype, device=device).masked_fill(tri, neg)

    h = e_tok
    attn_avg = torch.zeros((tl, tl), dtype=torch.float32, device=device)
    for i in range(split):
        layer = base.layers[i]
        res = h
        hn = layer.input_layernorm(h)
        att = layer.self_attn
        nq = model.config.num_attention_heads
        nkv = model.config.num_key_value_heads
        hd = att.head_dim
        q = att.q_proj(hn).view(1, tl, nq, hd).transpose(1, 2)
        k = att.k_proj(hn).view(1, tl, nkv, hd).transpose(1, 2)
        v = att.v_proj(hn).view(1, tl, nkv, hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k_r = repeat_kv(k, att.num_key_value_groups)
        v_r = repeat_kv(v, att.num_key_value_groups)
        sc = torch.matmul(q, k_r.transpose(-2, -1)) * att.scaling + m_causal
        pw = F.softmax(sc.float(), dim=-1)  # [1, H, tl, tl]
        attn_avg += pw.mean(dim=(0, 1))
        ao = torch.matmul(pw.to(dtype), v_r).transpose(1, 2).contiguous().view(1, tl, -1)
        h = res + att.o_proj(ao)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
    attn_avg /= max(split, 1)  # [tl, tl], strictly lower-triangular!

    # Build causal 9-slot mask for top_layers: at each position t, keep sink + window + Top-4 evicted!
    m_top = torch.full((1, 1, tl, tl), neg, dtype=dtype, device=device)
    cum_attn = torch.cumsum(attn_avg, dim=0)  # cum_attn[t, j] = sum_{i<=t} attn[i, j] (exact causal H2O!)
    for t in range(tl):
        lo = max(0, t - window + 1)
        m_top[0, 0, t, lo : t + 1] = 0.0
        if sink > 0:
            m_top[0, 0, t, : min(sink, t + 1)] = 0.0
        ev_hi = lo
        if ev_hi > sink:
            if mode == "h2o":
                scores = cum_attn[t, sink:ev_hi]
            elif mode == "snapkv":
                obs_lo = max(0, t - 3)
                raw = attn_avg[obs_lo : t + 1, sink:ev_hi].mean(dim=0)
                if raw.numel() >= 3:
                    scores = F.avg_pool1d(raw.view(1, 1, -1), kernel_size=3, stride=1, padding=1).view(-1)
                else:
                    scores = raw
            else:
                raise ValueError(mode)
            k_sel = min(extra_k, scores.numel())
            top_j = torch.topk(scores, k=k_sel).indices + sink
            m_top[0, 0, t, top_j] = 0.0

    # Also apply bottom-layer SWA representation for fair top_layers input (matching KV-Ptr's bottom layers!)
    _, h_mid_swa, _, _ = forward_frozen_bottom(model, inp, sink, window, top_layers)
    hx = forward_frozen_top_batched(model, h_mid_swa, pos_emb, m_top, top_layers, chunk_size=1)[0]
    return F.log_softmax(model.lm_head(hx).float(), dim=-1)


@torch.no_grad()
def extract_whitebox_llm_states(
    model,
    tok,
    ctrl: KVPointerRBPTMController,
    bos: List[int],
    blimp_samples: List[str],
    device: torch.device,
) -> Dict:
    """
    White-Box Automaton Inspection directly on Frozen 3B / 8B LLM:
      1. Aggregates exact `P(PUSH)`, `P(POP)`, `P(NOOP)` and 6-state belief `b_t(q)` across English
         syntactic roles over 120 unseen D=4 adversarial sentences!
      2. Extracts full token-by-token execution traces on real official BLiMP sentences!
    """
    ctrl.eval()

    def trace_sentence(ids: List[int]):
        e_tok = model.model.embed_tokens(torch.tensor([ids], dtype=torch.long, device=device))[0].float()
        t_len = e_tok.shape[0]
        k = 12
        s_cap = t_len + 4
        z_roles = torch.tanh(ctrl.role_proj(e_tok))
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
            la = ctrl.act_net(torch.cat([belief, z_t, is_empty.float().unsqueeze(-1)], dim=-1))
            la = la.clone()
            la[:, 1] = torch.where(is_empty, torch.full_like(la[:, 1], -1e9), la[:, 1])
            p_act = F.softmax(la, dim=-1)  # [K, 3]
            log_p_act = F.log_softmax(la, dim=-1)

            mean_p_act = (nw.unsqueeze(-1) * p_act).sum(dim=0).cpu().tolist()
            mean_bel = (nw.unsqueeze(-1) * belief).sum(dim=0).cpu().tolist()

            c_st, c_sp, c_bel, c_top = [], [], [], []
            for a_idx in range(3):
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
                e_c = (sp_c == 0)
                T_m = F.softmax(ctrl.trans_logits[a_idx], dim=-1)
                b_c = torch.bmm(belief.unsqueeze(1), T_m[e_c.long()]).squeeze(1)
                top_i = st_c[ar_k, (sp_c - 1).clamp(0, s_cap - 1)]
                top_slot = torch.where(~e_c, top_i, torch.full_like(top_i, -1))
                c_st.append(st_c); c_sp.append(sp_c); c_bel.append(b_c); c_top.append(top_slot)

            flat_lw = (log_w.unsqueeze(-1) + log_p_act).reshape(k3)
            pw = F.softmax(flat_lw, dim=-1)
            tops_f = torch.stack(c_top, dim=-1).reshape(k3)
            # Best pointed slot at step t
            slot_probs = {}
            for sl, wv in zip(tops_f.tolist(), pw.tolist()):
                slot_probs[sl] = slot_probs.get(sl, 0.0) + wv
            best_sl, best_w = max(slot_probs.items(), key=lambda x: x[1])
            top_tok_str = tok.decode([ids[best_sl]]) if best_sl >= 0 else "<EMPTY>"

            steps_log.append({
                "t": t,
                "token": tok.decode([ids[t]]),
                "p_push": round(mean_p_act[0], 4),
                "p_pop": round(mean_p_act[1], 4),
                "p_noop": round(mean_p_act[2], 4),
                "top_state": int(np.argmax(mean_bel)),
                "belief": [round(x, 4) for x in mean_bel],
                "top_ptr_pos": int(best_sl),
                "top_ptr_tok": top_tok_str,
                "top_ptr_prob": round(float(best_w), 4),
            })

            # Exact Hypothesis Recombination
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

    # 1. Aggregate syntactic role statistics across 120 unseen D=4 sentences
    rng = np.random.RandomState(8004)
    role_buckets = {r: [] for r in ["BOS", "Det_Init", "Head_Subj", "Prep", "Det_PP", "Distractor_Noun", "Main_Verb"]}
    for _ in range(120):
        pref, vg, _, full_s = make_english_pair(rng, 4, split="test", adversarial=True)
        # Build token-role alignment cleanly by encoding segments
        words = pref.split(" ") + [vg.strip()]
        ids = list(bos)
        roles = ["BOS"] * len(bos)
        for wi, w in enumerate(words):
            seg = tok.encode(w if wi == 0 else (" " + w), add_special_tokens=False)
            if wi == 0:
                rl = "Det_Init"
            elif wi == 1:
                rl = "Head_Subj"
            elif wi == len(words) - 1:
                rl = "Main_Verb"
            else:
                rem = (wi - 2) % 3
                rl = ["Prep", "Det_PP", "Distractor_Noun"][rem] if wi < 2 + 12 else "Adverb"
            ids.extend(seg)
            roles.extend([rl] * len(seg))
        tr = trace_sentence(ids)
        for st, rl in zip(tr, roles):
            if rl in role_buckets:
                role_buckets[rl].append(st)

    role_summary = {}
    for rl, lst in role_buckets.items():
        if not lst:
            continue
        bel_mat = np.array([x["belief"] for x in lst])
        role_summary[rl] = {
            "count": len(lst),
            "p_push": round(float(np.mean([x["p_push"] for x in lst])), 4),
            "p_pop": round(float(np.mean([x["p_pop"] for x in lst])), 4),
            "p_noop": round(float(np.mean([x["p_noop"] for x in lst])), 4),
            "mean_belief": [round(float(x), 4) for x in bel_mat.mean(axis=0)],
            "dominant_state": int(np.argmax(bel_mat.mean(axis=0))),
        }

    # 2. Full step-by-step traces on 3 real official BLiMP sentences!
    blimp_traces = []
    for sent in blimp_samples[:3]:
        ids = bos + tok.encode(sent, add_special_tokens=False)
        blimp_traces.append({"sentence": sent, "trace": trace_sentence(ids)})

    return {"syntactic_role_summary": role_summary, "blimp_traces": blimp_traces}


def run_exp4b_for_llm(
    model_label: str,
    model_path: str,
    top_layers: int,
    n_train: int,
    epochs: int,
    n_blimp: int,
    n_wt_chunks: int,
    seeds: List[int],
    device: torch.device,
) -> Dict:
    print(f"\n==================== EXP 4B (All 6 BLiMP + Equal-KV=9 Baselines + White-Box): {model_label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    d_llm = mdl.config.hidden_size
    n_total = sum(p.numel() for p in mdl.parameters())
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []  # Native Sink! (bos=[] for Qwen2.5, [<|begin_of_text|>] for Llama-3.1)
    sink, window, extra_k = 1, 4, 4  # Equal KV budget = 9 slots!

    # 1. Load ALL 6 official BLiMP tasks (300 pairs each = 1,800 pairs!)
    blimp_data = {}
    blimp_sample_sents = []
    for bt in BLIMP_ALL_6:
        rows = [json.loads(x) for x in open(f"/root/rbptm_a100/data/blimp/{bt}.jsonl")][:n_blimp]
        if bt == "distractor_agreement_relative_clause":
            blimp_sample_sents = [r["sentence_good"] for r in rows[:3]]
        blimp_data[bt] = [(bos + tok.encode(r["sentence_good"], add_special_tokens=False), bos + tok.encode(r["sentence_bad"], add_special_tokens=False)) for r in rows]

    # 2. Official WikiText-103 Test chunks + Unseen Adversarial SVA D=0..5 (exact equal-KV comparison!)
    wt_docs = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/test/test.jsonl.gz", "rt")]
    wt_all = tok.encode("\n\n".join(wt_docs[:25]), add_special_tokens=False)
    wt_chunks = [bos + wt_all[i * 128 : (i + 1) * 128] for i in range(n_wt_chunks)]

    sva_sets = {}
    for d in range(6):
        rng_ev = np.random.RandomState(8000 + d)
        items = []
        for _ in range(120):
            pref, vg, vb, _ = make_english_pair(rng_ev, d, split="test", adversarial=(d > 0))
            items.append((bos + tok.encode(pref, add_special_tokens=False), tok.encode(vg, add_special_tokens=False), tok.encode(vb, add_special_tokens=False)))
        sva_sets[f"D{d}"] = items

    # 3. Evaluate ALL 5 deterministic baselines (`full`, `swa_w4`, `swa_w8`, `h2o`, `snapkv`)!
    methods_out = {}
    for bmode in ["full", "swa_w4", "swa_w8", "h2o", "snapkv"]:
        t0 = time.time()
        sva_res = {}
        for dk, items in sva_sets.items():
            ok = 0
            for p_ids, vg_ids, vb_ids in items:
                lpg = score_seq_equal_kv_baseline(mdl, p_ids + vg_ids, bmode, sink, window, extra_k, top_layers, device)
                lpb = score_seq_equal_kv_baseline(mdl, p_ids + vb_ids, bmode, sink, window, extra_k, top_layers, device)
                sg = sum(lpg[len(p_ids) - 1 + j, vg_ids[j]].item() for j in range(len(vg_ids)))
                sb = sum(lpb[len(p_ids) - 1 + j, vb_ids[j]].item() for j in range(len(vb_ids)))
                ok += int(sg > sb)
            sva_res[dk] = round(ok / len(items), 4)
        bl_res = {}
        for bt, pairs in blimp_data.items():
            ok = 0
            for g_ids, b_ids in pairs:
                lpg = score_seq_equal_kv_baseline(mdl, g_ids, bmode, sink, window, extra_k, top_layers, device)
                lpb = score_seq_equal_kv_baseline(mdl, b_ids, bmode, sink, window, extra_k, top_layers, device)
                sg = lpg[torch.arange(len(g_ids) - 1, device=device), torch.tensor(g_ids[1:], device=device)].sum().item()
                sb = lpb[torch.arange(len(b_ids) - 1, device=device), torch.tensor(b_ids[1:], device=device)].sum().item()
                ok += int(sg > sb)
            bl_res[bt] = round(ok / len(pairs), 4)

        tot_nll, tot_tok = 0.0, 0
        for ch in wt_chunks:
            lp = score_seq_equal_kv_baseline(mdl, ch, bmode, sink, window, extra_k, top_layers, device)
            tl = len(ch) - 1
            tot_nll += -lp[torch.arange(tl, device=device), torch.tensor(ch[1:], device=device)].sum().item()
            tot_tok += tl
        wt_ppl = round(math.exp(min(tot_nll / tot_tok, 20.0)), 2)
        avg6 = round(float(np.mean(list(bl_res.values()))), 4)
        methods_out[bmode] = {"trainable_params": 0, "wikitext103_ppl": wt_ppl, "sva": sva_res, "blimp_avg6": avg6, "blimp_6tasks": bl_res}
        print(f"  [{bmode:8s}] WT103={wt_ppl:6.2f} | SVA_D2..5={[sva_res[f'D{d}'] for d in range(2,6)]} | BLiMP-Avg6={avg6*100:5.2f}% | {time.time()-t0:.1f}s", flush=True)

    # 4. Train KV-Pointer RB-PTM ONLY on 320 synthetic D<=2 sentences (ZERO BLiMP/WikiText exposure!)
    rng_tr = np.random.RandomState(2026)
    tr_cache = []
    for i in range(n_train):
        d = [0, 1, 2][i % 3]
        _, _, _, full_s = make_english_pair(rng_tr, d, split="train", adversarial=False)
        ids = bos + tok.encode(full_s, add_special_tokens=False)
        e_tok, log_obs, _ = precompute_single_slot_table(mdl, ids, sink, window, top_layers, device)
        tr_cache.append((e_tok, log_obs))

    # Precompute single-slot tables ONLY for H=1 exact BLiMP? Actually `score_seq_with_dynamic_slots` for H=1 & H=4
    # needs ONLY `e_tok` (super fast, ZERO O(T^2) precomputation across 3,600 BLiMP sentences!) — runs in ~20s per seed!
    h1_runs, h4_runs = [], []
    ctrl_p = 0
    whitebox_s0 = None

    for s in seeds:
        set_seed(s)
        ctrl = KVPointerRBPTMController(d_llm, num_states=6, d_role=16).to(device)
        ctrl_p = count_params(ctrl)
        opt = torch.optim.AdamW(ctrl.parameters(), lr=6e-3, weight_decay=1e-4)
        tot_st = epochs * len(tr_cache)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_st, eta_min=3e-4)
        rng_s = np.random.RandomState(200 + s)
        ctrl.train()
        si = 0
        for _ in range(epochs):
            for idx in rng_s.permutation(len(tr_cache)):
                si += 1
                et, lo = tr_cache[idx]
                opt.zero_grad(set_to_none=True)
                g_cur = 0.25 * max(0.0, 1.0 - (si / tot_st) / 0.6)
                ctrl.forward_sequence(et, lo, num_particles=12, gumbel_noise=g_cur)["loss"].backward()
                torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
                opt.step(); sched.step()
        ctrl.eval()

        if s == seeds[0]:
            whitebox_s0 = extract_whitebox_llm_states(mdl, tok, ctrl, bos, blimp_sample_sents, device)

        with torch.no_grad():
            sva1, sva4 = {}, {}
            for dk, items in sva_sets.items():
                o1 = o4 = 0
                for p_ids, vg_ids, vb_ids in items:
                    ep = mdl.model.embed_tokens(torch.tensor([p_ids], device=device))[0].float()
                    rp = ctrl.forward_sequence(ep, None, num_particles=12, gumbel_noise=0.0)
                    sl1 = extract_top_h_causal_slots(rp["ptr_prior_hist"], len(p_ids), 1)
                    sl4 = extract_top_h_causal_slots(rp["ptr_prior_hist"], len(p_ids), 4)
                    # Evaluate 1st verb token at position len(p_ids) - 1
                    lp1 = score_seq_with_dynamic_slots(mdl, p_ids + [vg_ids[0]], sl1, sink, window, top_layers, device)[len(p_ids) - 1]
                    lp4 = score_seq_with_dynamic_slots(mdl, p_ids + [vg_ids[0]], sl4, sink, window, top_layers, device)[len(p_ids) - 1]
                    o1 += int(lp1[vg_ids[0]].item() > lp1[vb_ids[0]].item())
                    o4 += int(lp4[vg_ids[0]].item() > lp4[vb_ids[0]].item())
                sva1[dk] = round(o1 / len(items), 4); sva4[dk] = round(o4 / len(items), 4)

            bl1, bl4 = {}, {}
            for bt, pairs in blimp_data.items():
                ok1 = ok4 = 0
                for g_ids, b_ids in pairs:
                    eg = mdl.model.embed_tokens(torch.tensor([g_ids[:-1]], device=device))[0].float()
                    eb = mdl.model.embed_tokens(torch.tensor([b_ids[:-1]], device=device))[0].float()
                    rg = ctrl.forward_sequence(eg, None, num_particles=12, gumbel_noise=0.0)
                    rb = ctrl.forward_sequence(eb, None, num_particles=12, gumbel_noise=0.0)
                    slg1 = extract_top_h_causal_slots(rg["ptr_prior_hist"], len(g_ids) - 1, 1)
                    slb1 = extract_top_h_causal_slots(rb["ptr_prior_hist"], len(b_ids) - 1, 1)
                    slg4 = extract_top_h_causal_slots(rg["ptr_prior_hist"], len(g_ids) - 1, 4)
                    slb4 = extract_top_h_causal_slots(rb["ptr_prior_hist"], len(b_ids) - 1, 4)
                    lpg1 = score_seq_with_dynamic_slots(mdl, g_ids, slg1, sink, window, top_layers, device)
                    lpb1 = score_seq_with_dynamic_slots(mdl, b_ids, slb1, sink, window, top_layers, device)
                    lpg4 = score_seq_with_dynamic_slots(mdl, g_ids, slg4, sink, window, top_layers, device)
                    lpb4 = score_seq_with_dynamic_slots(mdl, b_ids, slb4, sink, window, top_layers, device)
                    tg = torch.tensor(g_ids[1:], device=device); ag = torch.arange(len(g_ids) - 1, device=device)
                    tb = torch.tensor(b_ids[1:], device=device); ab = torch.arange(len(b_ids) - 1, device=device)
                    ok1 += int(lpg1[ag, tg].sum().item() > lpb1[ab, tb].sum().item())
                    ok4 += int(lpg4[ag, tg].sum().item() > lpb4[ab, tb].sum().item())
                bl1[bt] = round(ok1 / len(pairs), 4); bl4[bt] = round(ok4 / len(pairs), 4)

            tn1 = tn4 = 0.0; tt = 0
            for ch in wt_chunks:
                tl = len(ch) - 1
                ec = mdl.model.embed_tokens(torch.tensor([ch[:-1]], device=device))[0].float()
                ro = ctrl.forward_sequence(ec, None, num_particles=12, gumbel_noise=0.0)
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
        print(f"  [KV-Ptr H=1 s={s}] WT103={wp1:6.2f} | SVA_D2..5={[sva1[f'D{d}'] for d in range(2,6)]} | BLiMP-Avg6={avg1*100:5.2f}%", flush=True)
        print(f"  [KV-Ptr H=4 s={s}] WT103={wp4:6.2f} | SVA_D2..5={[sva4[f'D{d}'] for d in range(2,6)]} | BLiMP-Avg6={avg4*100:5.2f}%", flush=True)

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

    methods_out["kv_ptr_h1"] = agg_kv(h1_runs)
    methods_out["kv_ptr_h4"] = agg_kv(h4_runs)
    del mdl
    torch.cuda.empty_cache()
    return {"model_path": model_path, "total_params": n_total, "kv_budget": 9, "methods": methods_out, "whitebox_seed0": whitebox_s0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, nargs="+", default=["qwen25_3b", "llama31_8b"])
    parser.add_argument("--n_train", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--n_blimp", type=int, default=300)
    parser.add_argument("--n_wt_chunks", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp4b_blimp6_whitebox.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    specs = {
        "qwen25_3b": ("Qwen2.5-3B", "/public/huggingface-models/Qwen/Qwen2.5-3B", 20),
        "llama31_8b": ("Meta-Llama-3.1-8B", "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B", 24),
    }
    # Use exact same top_layers=20 for both as Exp 1A!
    specs["llama31_8b"] = ("Meta-Llama-3.1-8B", "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B", 20)

    out = {"meta": vars(args), "gpu": torch.cuda.get_device_name(0), "models": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for mk in args.models:
        lbl, mpath, tl = specs[mk]
        out["models"][mk] = run_exp4b_for_llm(lbl, mpath, tl, args.n_train, args.epochs, args.n_blimp, args.n_wt_chunks, args.seeds, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print(f"\nSaved A100 Exp 4B results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
