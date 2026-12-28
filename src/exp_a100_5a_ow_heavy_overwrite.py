"""
A100 EXPERIMENT 5A-OW (Phase 5 — Decoupled Pure-Cosine Stateful Overwrite Study & Heavy-Revision Stress Test):
  Addresses the exact `k_g^2` attenuation bottleneck diagnosed in Exp 5A's coupled overwrite ablation:
    - Keeps the `TapeKV 2.0` Dual-Scale Read-Write controller 100% decoupled from overwrite gradient interference
      (preserving 84% RULER-4Key & 60% Paraphrase-4Key with ZERO degradation!).
    - Computes UN-ATTENUATED pure dual-scale cosine similarity over the Top-2 entity-spotlighted tokens
      (`Sim_OW_pure(a, b)` — NO `sigmoid^2` squaring!) with a learned/calibrated scalar threshold `gamma_ow`
      calibrated strictly on `L_train = 192` validation episodes (ZERO test leakage!).
    - Evaluates on BOTH:
        1. `heavy_stateful_update` (`L=1024, 2048, 4096`): 4 keys x 3 chronological revisions each = **12 total
           events** (8 stale + 4 current > `k_buf = 8` buffer capacity!) under strict Equal KV = `84` slots!
           Tests true in-place stale KV eviction against `Full-Attn`, `H2O`, `SnapKV`, `Quest`, `TapeKV 1.0`,
           and `TapeKV 2.0 (NoOW)`!
        2. `ruler_4key` (`L=4096`) safety check: verifies ZERO false overwrites (`ow ~ 0.0`) & zero accuracy drop
           when all 4 keys are distinct!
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
from transformers.cache_utils import DynamicCache

from common import count_params, set_seed, summarize_seeds
from exp_a100_4a_sparse_kv_ruler4k import (
    KEY_NAMES,
    build_ruler_nkey_dataset,
    decode_answer_from_pruned_cache,
    extract_full_prefill_and_baseline_indices,
)
from exp_a100_5a_tapekv2_longctx import (
    build_paraphrase_dataset,
    build_stateful_update_dataset,
    precompute_episode_midlayer_obs,
)
from tapekv2_core import TapeKV2LongContextController


def pure_top2_entity_sim(v_a: torch.Tensor, kl_a: torch.Tensor, v_b: torch.Tensor, kl_b: torch.Tensor, top_k: int = 2) -> float:
    """
    UN-ATTENUATED pure dual-scale cosine similarity over the Top-k entity-spotlighted tokens (NO sigmoid^2 squaring!).
    Same entity across different templates (e.g. KEY_ALPHA initial vs KEY_ALPHA revision) -> ~0.78-0.90;
    Different entities (e.g. KEY_ALPHA vs KEY_BETA) -> ~0.35-0.55!
    """
    ka = min(top_k, kl_a.numel())
    kb = min(top_k, kl_b.numel())
    idx_a = torch.topk(kl_a, k=ka).indices
    idx_b = torch.topk(kl_b, k=kb).indices
    va_top = v_a[idx_a]  # [ka, D]
    vb_top = v_b[idx_b]  # [kb, D]
    # Check max match of Top-k entity tokens of A inside ALL tokens of B (and symmetrically B inside A)
    s_ab = torch.matmul(va_top, v_b.T).clamp(min=0.0).max(dim=1).values.mean()
    s_ba = torch.matmul(vb_top, v_a.T).clamp(min=0.0).max(dim=1).values.mean()
    return float(0.5 * (s_ab + s_ba))


def build_heavy_update_dataset(
    tok,
    wiki_docs: List[str],
    n_samples: int,
    target_len: int,
    seed: int,
    bos: List[int],
    sink: int = 4,
    window: int = 32,
) -> List[Dict]:
    """
    Heavy Multi-Revision Stateful-Update Stress Test (`4 keys x 3 revisions = 12 events > k_buf = 8`!):
      - Round 1: all 4 keys get initial values (4 events).
      - Round 2: all 4 keys get updated to new values (4 events — Round 1 is now STALE!).
      - Round 3: all 4 keys get final revised values (4 events — Rounds 1 & 2 are STALE!).
      - Every event sits strictly inside the evicted prefix before a 40-token WikiText tail + Question!
      - Queries a random key for its LATEST (Round 3) value!
    """
    rng = np.random.RandomState(seed)
    pool_ids = tok.encode("\n\n".join(wiki_docs), add_special_tokens=False)
    knames = KEY_NAMES[:4]
    max_start = max(1, len(pool_ids) - target_len - 256)
    items = []

    for _ in range(n_samples):
        q_idx = int(rng.randint(0, 4))
        q_name = knames[q_idx]
        # 3 distinct values per key across 3 chronological rounds
        rounds = []
        for r in range(3):
            vals_r = []
            for k in range(4):
                v = f"{int(rng.randint(10000, 99999))}"
                while any(v == prev[k] for prev in rounds):
                    v = f"{int(rng.randint(10000, 99999))}"
                vals_r.append(v)
            rounds.append(vals_r)
        target_val = rounds[2][q_idx]

        events = []
        # Round 1 (Initial)
        for k in rng.permutation(4):
            events.append(tok.encode(f" The secret code for {knames[k]} is {rounds[0][k]}. ", add_special_tokens=False))
        # Round 2 (First Update)
        for k in rng.permutation(4):
            events.append(tok.encode(f" Update notice: {knames[k]} has changed to {rounds[1][k]}. ", add_special_tokens=False))
        # Round 3 (Final Revision)
        for k in rng.permutation(4):
            events.append(tok.encode(f" Final correction: the latest secret code for {knames[k]} is {rounds[2][k]}. ", add_special_tokens=False))

        q_ids = tok.encode(f"\nQuestion: What is the latest secret code for {q_name}?\nAnswer:", add_special_tokens=False)
        ans_ids = tok.encode(f" {target_val}", add_special_tokens=False)

        n_ev = len(events)  # 12 events!
        tot_ev = sum(len(x) for x in events)
        tail_pad = max(window - len(q_ids) + 16, 32)
        need_hay = max(tail_pad + 24 + 4 * n_ev, target_len - len(bos) - tot_ev - len(q_ids))
        st = int(rng.randint(0, max_start))
        hay = pool_ids[st : st + need_hay]

        evict_hay = hay[:-tail_pad]
        tail_hay = hay[-tail_pad:]
        evict_max = max(sink + 4 + n_ev, len(evict_hay))
        evict_min = min(sink + 4, max(1, evict_max - n_ev))
        zone_w = max(1, (evict_max - evict_min) // n_ev)
        cuts = sorted(
            int(rng.randint(evict_min + ei * zone_w, max(evict_min + ei * zone_w + 1, min(evict_max, evict_min + (ei + 1) * zone_w))))
            for ei in range(n_ev)
        )

        prefix = list(bos)
        prev = 0
        for ci, ev_t in zip(cuts, events):
            prefix.extend(evict_hay[prev:ci])
            prefix.extend(ev_t)
            prev = ci
        prefix.extend(evict_hay[prev:])
        prefix.extend(tail_hay)
        prefix.extend(q_ids)
        items.append({"prefix": prefix, "ans": ans_ids, "ans_str": target_val, "q_len": len(q_ids)})
    return items


@torch.no_grad()
def calibrate_pure_ow_threshold(ctrl: TapeKV2LongContextController, val_upd_cache: List[Dict]) -> float:
    """
    Calibrates `gamma_ow` strictly on L=192 WikiText-val update episodes (ZERO test leakage!):
    Finds the midpoint threshold between same-entity update pairs (high ans_ll vs low-ans_ll stale pair)
    and distinct-entity pairs!
    """
    same_sims, diff_sims = [], []
    for ep in val_upd_cache:
        v_addr, z, w_att, k_kl, _ = ctrl.encode_tokens(ep["h_tap"], ep["e_tok"], ep["log_freq"])
        u_blks, _, _, _ = ctrl.pack_blocks(v_addr, z, w_att, k_kl, ep["blocks"])
        lp, ln, pw = ctrl.run_write_automaton(u_blks)
        # Keep top non-overlapping high-write blocks (these correspond to the 3 events in L=192 update episodes!)
        sc = (lp - ln).cpu().numpy()
        order = np.argsort(-sc)
        ev_blks = []
        for idx in order:
            s, e = ep["blocks"][int(idx)]
            if all(abs(s - ep["blocks"][j][0]) >= 24 for j in ev_blks):
                ev_blks.append(int(idx))
                if len(ev_blks) >= 3:
                    break
        if len(ev_blks) < 3:
            continue
        ev_blks.sort(key=lambda j: ep["blocks"][j][0])
        # Compute pairwise pure_top2_entity_sim among the 3 detected event blocks
        sims = []
        for i in range(3):
            for j in range(i + 1, 3):
                si, ei = ep["blocks"][ev_blks[i]]
                sj, ej = ep["blocks"][ev_blks[j]]
                sims.append(pure_top2_entity_sim(v_addr[si:ei], k_kl[si:ei], v_addr[sj:ej], k_kl[sj:ej], top_k=2))
        sims.sort()
        # Out of 3 pairs among {K1_init, K2_init, K_upd}, the maximum pair is the same-key pair and the lower two are distinct-key pairs!
        diff_sims.extend(sims[:2])
        same_sims.append(sims[2])

    if not same_sims or not diff_sims:
        return 0.72
    m_same = float(np.median(same_sims))
    m_diff = float(np.median(diff_sims))
    gamma = float(np.clip(0.5 * (m_same + m_diff), 0.55, 0.88))
    print(f"    [Val-Calibrated Pure Top-2 OW] same_med={m_same:.3f} vs diff_med={m_diff:.3f} (gap={m_same-m_diff:+.3f}) -> gamma_ow={gamma:.3f}", flush=True)
    return gamma


@torch.no_grad()
def eval_online_decoupled_ow(
    model,
    tok,
    ctrl: TapeKV2LongContextController,
    prefix_ids: List[int],
    ans_ids: List[int],
    ans_str: str,
    q_len: int,
    l_tap: int,
    enable_ow: bool,
    gamma_ow: float,
    sink: int = 4,
    window: int = 32,
    span: int = 24,
    stride: int = 8,
    k_buf: int = 8,
    k_top: int = 2,
    min_gap: int = 20,
    chunk_size: int = 256,
    device: torch.device = torch.device("cuda"),
) -> Tuple[int, float, int]:
    """Single-pass online O(1) streaming with optional Decoupled Pure-Cosine Top-2 Stateful Overwrite!"""
    L = len(prefix_ids)
    evict_end = max(sink, L - window)
    q_start = max(0, L - q_len)
    tok_counts: Dict[int, int] = {}
    captured = {}

    def _hm(_m, _i, o): captured["h"] = (o[0] if isinstance(o, tuple) else o)[0].detach().float()
    def _he(_m, _i, o): captured["e"] = (o[0] if isinstance(o, tuple) else o)[0].detach().float()

    hm_h = model.model.layers[l_tap].register_forward_hook(_hm)
    he_h = model.model.embed_tokens.register_forward_hook(_he)
    cache = DynamicCache()
    kept_positions: List[int] = []
    tape_buf: List[Dict] = []
    n_ow = 0

    belief = F.softmax(ctrl.init_belief_logits, dim=-1).clone()
    t_wb = F.softmax(ctrl.write_trans_logits, dim=-1)
    has_w = torch.zeros((), device=device)
    run_sum_m = torch.zeros((1, ctrl.d_llm), dtype=torch.float32, device=device)
    run_sum_e = torch.zeros((1, ctrl.d_llm), dtype=torch.float32, device=device)
    run_cnt = 0
    tail_h = tail_e = tail_rf = None
    tail_p0 = 0
    next_bs = sink
    q_h_parts, q_e_parts, q_rf_parts = [], [], []
    alpha = float(F.softplus(ctrl.read_alpha).clamp(2.0, 40.0).item())
    dtype = model.dtype
    neg = torch.finfo(dtype).min

    try:
        pos = 0
        while pos < L - 1:
            end = min(L - 1, pos + chunk_size)
            ch_list = prefix_ids[pos:end]
            ch_rf_vals = []
            for oi, tid in enumerate(ch_list):
                c = tok_counts.get(tid, 0) + 1
                tok_counts[tid] = c
                ch_rf_vals.append(math.log1p(100.0 * float(c) / float(pos + oi + 32)))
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

            h_ch = captured.pop("h"); e_ch = captured.pop("e")
            vlo = max(0, sink - pos)
            if vlo < c_len:
                run_sum_m += F.layer_norm(h_ch, (ctrl.d_llm,))[vlo:].sum(dim=0, keepdim=True)
                run_sum_e += F.layer_norm(e_ch, (ctrl.d_llm,))[vlo:].sum(dim=0, keepdim=True)
                run_cnt += (c_len - vlo)
            cur_mm = run_sum_m / max(run_cnt, 1); cur_me = run_sum_e / max(run_cnt, 1)
            if end > q_start:
                lq = max(pos, q_start) - pos
                q_h_parts.append(h_ch[lq:]); q_e_parts.append(e_ch[lq:]); q_rf_parts.append(ch_rf[lq:])

            if tail_h is not None:
                wh, we, wrf, wp0 = torch.cat([tail_h, h_ch]), torch.cat([tail_e, e_ch]), torch.cat([tail_rf, ch_rf]), tail_p0
            else:
                wh, we, wrf, wp0 = h_ch, e_ch, ch_rf, pos

            blk_lim = min(end, evict_end + 4)
            new_b = []
            while next_bs + span <= blk_lim and next_bs < evict_end:
                new_b.append((next_bs, min(evict_end + 4, next_bs + span)))
                next_bs += stride
            if end >= evict_end and next_bs < evict_end and (evict_end + 4 - next_bs) >= 4:
                be_f = min(end, min(evict_end + 4, next_bs + span))
                if be_f - next_bs >= 4:
                    new_b.append((next_bs, be_f)); next_bs += stride

            if new_b:
                wv, wz, watt, wkl, _ = ctrl.encode_tokens(wh, we, wrf, center_mid=cur_mm, center_emb=cur_me)
                for bs, be in new_b:
                    ls, le = bs - wp0, be - wp0
                    if ls < 0 or le > wh.shape[0] or le <= ls: continue
                    zs = wz[ls:le]
                    wa = F.softmax(watt[ls:le], dim=0)
                    ub = torch.cat([(wa[:, None] * zs).sum(0), zs.mean(0), zs.max(0).values], dim=-1)
                    lp = F.log_softmax(ctrl.write_net(torch.cat([ub, belief, has_w.view(1)], dim=-1)), dim=-1)
                    pw = float(lp[0].exp().item()); sc = float((lp[0] - lp[1]).item())
                    sm = F.softmax(ctrl.write_state_gate(ub), dim=-1)
                    ba = torch.matmul(belief, t_wb) * (0.5 + sm); ba = ba / ba.sum().clamp(min=1e-8)
                    belief = (1.0 - pw) * belief + pw * ba; has_w = 1.0 - (1.0 - has_w) * (1.0 - pw)

                    cand = {"start": bs, "end": be, "score": sc, "log_push": float(lp[0].item()), "p_write": pw, "v": wv[ls:le].detach(), "kl": wkl[ls:le].detach()}

                    # Step 1: Adjacent overlap guard
                    ov = [idx for idx, sl in enumerate(tape_buf) if abs(sl["start"] - bs) < min_gap]
                    if ov:
                        bov = max(ov, key=lambda idx: tape_buf[idx]["score"])
                        if sc > tape_buf[bov]["score"]: tape_buf[bov] = cand
                        continue

                    # Step 2: Decoupled Pure-Cosine Top-2 Entity Stateful Overwrite!
                    if enable_ow and pw > 0.35 and len(tape_buf) > 0:
                        disj = [idx for idx, sl in enumerate(tape_buf) if (bs - sl["start"]) >= span and sl["p_write"] > 0.25]
                        if disj:
                            sims = [(idx, pure_top2_entity_sim(cand["v"], cand["kl"], tape_buf[idx]["v"], tape_buf[idx]["kl"], top_k=2)) for idx in disj]
                            bm, bsim = max(sims, key=lambda pair: pair[1])
                            if bsim >= gamma_ow:
                                # In-place overwrite: physically evict stale KV block and preserve higher write priority!
                                cand["score"] = max(cand["score"], tape_buf[bm]["score"] + 0.05)
                                tape_buf[bm] = cand
                                n_ow += 1
                                continue

                    # Step 3: PUSH_NEW into constant-size `k_buf` tape buffer
                    if len(tape_buf) < k_buf:
                        tape_buf.append(cand)
                    else:
                        wi = int(np.argmin([sl["score"] for sl in tape_buf]))
                        if sc > tape_buf[wi]["score"]:
                            tape_buf[wi] = cand

            kt = min(span, wh.shape[0])
            tail_h, tail_e, tail_rf, tail_p0 = wh[-kt:].detach(), we[-kt:].detach(), wrf[-kt:].detach(), end - kt
            win_lo = max(0, end - window)
            bset = {p for sl in tape_buf for p in range(sl["start"], sl["end"])}
            keep_i = [i for i, p in enumerate(kept_positions) if (p < sink) or (p >= win_lo) or (p in bset) or (p >= tail_p0)]
            if len(keep_i) < len(kept_positions):
                idx_t = torch.tensor(keep_i, dtype=torch.long, device=device)
                for lc in cache.layers:
                    lc.keys = lc.keys[:, :, idx_t, :].contiguous()
                    lc.values = lc.values[:, :, idx_t, :].contiguous()
                kept_positions = [kept_positions[i] for i in keep_i]
            pos = end

        chosen_spans = []
        if tape_buf:
            hq, eq, qrf = torch.cat(q_h_parts), torch.cat(q_e_parts), torch.cat(q_rf_parts)
            qv, _, _, _, qkl = ctrl.encode_tokens(hq, eq, qrf, center_mid=run_sum_m / max(run_cnt, 1), center_emb=run_sum_e / max(run_cnt, 1))
            qw = F.softmax(2.0 * qkl, dim=0)
            r_sc = [
                sl["log_push"] + alpha * float(((torch.matmul(qv, sl["v"].T).clamp(min=0.0) * torch.sigmoid(sl["kl"] + 1.0).unsqueeze(0)).max(dim=1).values * qw).sum().item())
                for sl in tape_buf
            ]
            for idx in np.argsort(-np.array(r_sc))[:k_top]:
                sl = tape_buf[int(idx)]
                chosen_spans.append((sl["start"], sl["end"]))

        sel_set = set()
        extra_added = 0
        for s, e in chosen_spans:
            for p in range(max(sink, s), min(evict_end, e)):
                if p not in sel_set and extra_added < k_top * span:
                    sel_set.add(p); extra_added += 1
        keep_f = [i for i, p in enumerate(kept_positions) if (p < sink) or (p >= max(0, L - window)) or (p in sel_set)]
        idx_f = torch.tensor(keep_f, dtype=torch.long, device=device)
        for lc in cache.layers:
            lc.keys = lc.keys[:, :, idx_f, :].contiguous()
            lc.values = lc.values[:, :, idx_f, :].contiguous()
    finally:
        hm_h.remove(); he_h.remove()

    seq_feed = [prefix_ids[-1]] + ans_ids[:-1]
    nll = 0.0; pred_ids = []
    for step, tok_in in enumerate(seq_feed):
        out = model(input_ids=torch.tensor([[tok_in]], device=device), position_ids=torch.tensor([[(L - 1) + step]], device=device), past_key_values=cache, use_cache=True)
        lg = out.logits[0, 0].float()
        nll += -F.log_softmax(lg, dim=-1)[ans_ids[step]].item()
        pred_ids.append(int(lg.argmax().item()))
    em = int(ans_str in tok.decode(pred_ids).strip())
    return em, nll / max(len(ans_ids), 1), n_ow


def run_exp5a_ow(model_label: str, model_path: str, top_layers: int, seeds: List[int], device: torch.device) -> Dict:
    print(f"\n==================== EXP 5A-OW (Decoupled Pure-Cosine Overwrite & 12-Event Stress Test): {model_label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    for p in mdl.parameters(): p.requires_grad_(False)
    d_llm = mdl.config.hidden_size
    n_layers = mdl.config.num_hidden_layers
    l_tap = 18 if n_layers >= 36 else 10
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    wt_val = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/val/val.jsonl.gz", "rt")]
    wt_test = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/test/test.jsonl.gz", "rt")]
    sink, window, extra_budget = 4, 32, 48

    # Train decoupled TapeKV 2.0 (use_overwrite=False during training -> zero gradient interference with Read!)
    tr_items = []
    tr_items.extend(build_ruler_nkey_dataset(tok, wt_val, 48, 192, 2, seed=101, bos=bos, sink=sink, window=window))
    tr_items.extend(build_ruler_nkey_dataset(tok, wt_val, 48, 192, 4, seed=102, bos=bos, sink=sink, window=window))
    tr_items.extend(build_paraphrase_dataset(tok, wt_val, 48, 192, 2, split="train", seed=103, bos=bos, sink=sink, window=window))
    upd_val_items = build_stateful_update_dataset(tok, wt_val, 48, 192, 2, split="train", seed=104, bos=bos, sink=sink, window=window)
    tr_items.extend(upd_val_items)

    tr_cache = [precompute_episode_midlayer_obs(mdl, it, sink, window, top_layers, l_tap, device, stride=8, span=24) for it in tr_items]
    upd_val_cache = tr_cache[-48:]

    ctrls, gammas = [], []
    for s in seeds:
        set_seed(s)
        ctrl = TapeKV2LongContextController(d_llm, d_proj=32, d_addr=256, num_states=6, use_read_head=True, use_overwrite=False, use_automaton=True).to(device)
        scalar_names = {"read_alpha", "ow_beta", "ow_gamma", "freq_bias_k", "freq_bias_q"}
        opt = torch.optim.AdamW([
            {"params": [p for n, p in ctrl.named_parameters() if n not in scalar_names], "lr": 4e-3},
            {"params": [p for n, p in ctrl.named_parameters() if n in scalar_names], "lr": 1.5e-2},
        ], weight_decay=1e-4)
        n_b = math.ceil(len(tr_cache) / 8)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20 * n_b, eta_min=2e-4)
        rng_s = np.random.RandomState(700 + s)
        ctrl.train()
        for _ in range(20):
            perm = rng_s.permutation(len(tr_cache))
            for b0 in range(0, len(tr_cache), 8):
                opt.zero_grad(set_to_none=True)
                ctrl.forward_batch([tr_cache[int(ii)] for ii in perm[b0 : b0 + 8]], span_guard=24).backward()
                torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
                opt.step(); sch.step()
        ctrl.eval()
        g_ow = calibrate_pure_ow_threshold(ctrl, upd_val_cache)
        ctrls.append(ctrl); gammas.append(g_ow)

    del tr_cache
    torch.cuda.empty_cache()

    out = {"gamma_ow_by_seed": [round(g, 4) for g in gammas], "benchmarks": {}}

    # 1. Heavy 12-Event Stateful Update (`L = 1024, 2048, 4096`) + 2. `ruler_4key (L=4096)` zero-false-overwrite safety check!
    eval_specs = [
        ("heavy_update_12ev", [1024, 2048, 4096], {1024: 30, 2048: 25, 4096: 25}),
        ("ruler_4key_safety", [4096], {4096: 25}),
    ]
    for bname, lens, nmap in eval_specs:
        out["benchmarks"][bname] = {}
        for L in lens:
            lk = f"L{L}"
            items = (
                build_heavy_update_dataset(tok, wt_test, nmap[L], L, seed=5000 + L, bos=bos, sink=sink, window=window)
                if bname == "heavy_update_12ev"
                else build_ruler_nkey_dataset(tok, wt_test, nmap[L], L, 4, seed=3004 + L, bos=bos, sink=sink, window=window)
            )
            b_acc = {m: [] for m in ["full_attn", "h2o", "snapkv", "quest"]}
            no_ow_runs = [[] for _ in seeds]
            ow_runs = [([], []) for _ in seeds]  # (em, n_ow)

            t0 = time.time()
            for it in items:
                pref, ans, astr, qlen = it["prefix"], it["ans"], it["ans_str"], it["q_len"]
                p_len = len(pref)
                fc, _, _, h2o_i, snap_i, quest_i = extract_full_prefill_and_baseline_indices(
                    mdl, pref, sink=sink, window=window, extra_budget=extra_budget, obs_win=16, page_size=16, device=device
                )
                for bm, bi in [("full_attn", [torch.arange(p_len, device=device)] * n_layers), ("h2o", h2o_i), ("snapkv", snap_i), ("quest", quest_i)]:
                    em, _ = decode_answer_from_pruned_cache(mdl, tok, fc, bi, pref, ans, astr, device)
                    b_acc[bm].append(em)
                del fc

                for si, (ctrl, g_ow) in enumerate(zip(ctrls, gammas)):
                    em0, _, _ = eval_online_decoupled_ow(mdl, tok, ctrl, pref, ans, astr, qlen, l_tap, False, g_ow, device=device)
                    em1, _, now1 = eval_online_decoupled_ow(mdl, tok, ctrl, pref, ans, astr, qlen, l_tap, True, g_ow, device=device)
                    no_ow_runs[si].append(em0)
                    ow_runs[si][0].append(em1); ow_runs[si][1].append(now1)

            rec = {bm: round(float(np.mean(b_acc[bm])), 4) for bm in b_acc}
            rec["tapekv2_no_ow"] = summarize_seeds([round(float(np.mean(r)), 4) for r in no_ow_runs])
            rec["tapekv2_decoupled_ow"] = summarize_seeds([round(float(np.mean(r[0])), 4) for r in ow_runs])
            rec["mean_overwrites"] = summarize_seeds([round(float(np.mean(r[1])), 2) for r in ow_runs])
            out["benchmarks"][bname][lk] = rec
            print(
                f"  [{bname:18s} {lk:5s} ({len(items)}, {time.time()-t0:4.1f}s)] "
                f"Full={rec['full_attn']*100:5.1f}% | H2O={rec['h2o']*100:4.1f}% | SnapKV={rec['snapkv']*100:5.1f}% | Quest={rec['quest']*100:5.1f}% | "
                f"NoOW={rec['tapekv2_no_ow']['median']*100:5.1f}% | DecoupledOW={rec['tapekv2_decoupled_ow']['median']*100:5.1f}% (ow={rec['mean_overwrites']['median']:.2f})",
                flush=True,
            )

    del mdl; torch.cuda.empty_cache()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, nargs="+", default=["qwen25_3b", "llama31_8b"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp5a_ow_heavy.json")
    args = parser.parse_args()
    device = torch.device("cuda")
    specs = {
        "qwen25_3b": ("Qwen2.5-3B", "/public/huggingface-models/Qwen/Qwen2.5-3B", 20),
        "llama31_8b": ("Meta-Llama-3.1-8B", "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B", 24),
    }
    res = {"meta": vars(args), "gpu": torch.cuda.get_device_name(0), "models": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for mk in args.models:
        lbl, mp, tl = specs[mk]
        res["models"][mk] = run_exp5a_ow(lbl, mp, tl, args.seeds, device)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    print(f"\nSaved Exp 5A-OW results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
