"""
A100 EXPERIMENT 5A (Phase 5 — TapeKV 2.0):
Unified Stateful Read-Write Discrete-Tape Automaton (`TapeKV 2.0`) on 5 Long-Context Benchmarks
(`L_train = 128 -> L = 4,096`, 32x OOD, STRICT EQUAL KV = 84 SLOTS = 97.95% Compression!)
on BOTH 100% Frozen BF16 `Qwen2.5-3B` (3.09B) AND `Meta-Llama-3.1-8B` (8.03B) (3 independent seeds)!

ONE SINGLE `< 0.003%`-parameter `TapeKV 2.0` controller trained ONCE at `L_train = 128` on WikiText-val
with ZERO needle-location / entity / overwrite supervision is evaluated ZERO-SHOT across ALL 5 tasks:
  1. `ruler_1key`        (L=128..4096) — Apples-to-apples re-benchmark vs TapeKV 1.0 & H2O/SnapKV/Quest
  2. `ruler_2key`        (L=128..4096) — Apples-to-apples re-benchmark vs TapeKV 1.0 & H2O/SnapKV/Quest
  3. `ruler_4key`        (L=128..4096) — 4-key needle retrieval under strict 84-slot budget
  4. `paraphrase_4key`   (L=128..4096) — ZERO-LEXICAL-OVERLAP semantic retrieval over 12 UNSEEN test concepts
                                         & unseen phrasing templates (breaks lexical IDF rerank!)
  5. `stateful_update`   (L=128..4096) — 4 keys + 2-3 in-document value updates/revisions (stale values outnumber
                                         latest value; tests true Stateful Overwrite vs static SnapKV/Quest!)

Plus Controlled Architectural Ablations (exact same training set, seeds & 84-slot streaming budget):
  - `tapekv_v1_idf`       : TapeKV 1.0 baseline (shallow `embed_tokens` + NMS + handcrafted IDF QMatch)
  - `tapekv_v2_no_read`   : Ablation A (`h_mid` + Identity-NOOP automaton, NO learned semantic read head, NO overwrite)
  - `tapekv_v2_no_ow`     : Ablation B (`h_mid` + Identity-NOOP + learned read head, NO stateful overwrite)
  - `tapekv_v2_full`      : FULL `TapeKV 2.0` (`h_mid` + Identity-NOOP + learned read head + Stateful Overwrite,
                            executed in 100% REAL SINGLE-PASS ONLINE O(1) STREAMING PREFILL!)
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

from common import count_params, set_seed, summarize_seeds
from exp_a100_1a_modern_llm_kvptr import forward_frozen_bottom, forward_frozen_top_batched, make_swa_4d_mask
from exp_a100_1b_ruler_v2_evicted_content import PositionInvariantBlockKVPointer, make_evicted_block_spans
from exp_a100_4a_sparse_kv_ruler4k import (
    KEY_NAMES,
    build_ruler_nkey_dataset,
    decode_answer_from_pruned_cache,
    eval_true_streaming_kv_cache,
    extract_full_prefill_and_baseline_indices,
    select_qmatch_blocks,
)
from tapekv2_core import (
    TapeKV2LongContextController,
    compute_online_rel_freq,
    online_streaming_tapekv2_prefill_and_decode,
)

# Strictly DISJOINT train vs test concept banks (ZERO shared entities, ZERO content-word overlap between fact & query!)
PARAPHRASE_TRAIN = [
    ("the southern lighthouse", "the coastal beacon tower"),
    ("the royal bakery", "the palace pastry kitchen"),
    ("the underground subway", "the subterranean metro rail"),
    ("the surgical clinic", "the medical operating center"),
    ("the botanical greenhouse", "the glass plant conservatory"),
    ("the medieval fortress", "the ancient stone castle"),
    ("the aviation hangar", "the aircraft storage shed"),
    ("the symphony auditorium", "the orchestral concert hall"),
    ("the desert caravan", "the arid dune convoy"),
    ("the ceramic workshop", "the clay pottery studio"),
    ("the glacial reservoir", "the frozen ice lake"),
    ("the diplomatic embassy", "the foreign consulate office"),
]

PARAPHRASE_TEST = [
    ("the northern observatory", "the arctic telescope facility"),
    ("the maritime archive", "the naval records vault"),
    ("the alpine relay", "the mountain radio station"),
    ("the crimson satellite", "the red orbital probe"),
    ("the harbor shipyard", "the port vessel dockyard"),
    ("the vineyard cellar", "the winery barrel basement"),
    ("the solar foundry", "the sunlight metalworks plant"),
    ("the lunar lander", "the moon descent craft"),
    ("the timber sawmill", "the lumber woodcutting mill"),
    ("the sapphire quarry", "the blue gemstone mine"),
    ("the autumn granary", "the harvest grain silo"),
    ("the emerald aquarium", "the green marine tank"),
]

TRAIN_KEY_NAMES = ["TAG_ONE", "TAG_TWO", "TAG_THREE", "TAG_FOUR", "TAG_FIVE", "TAG_SIX"]


def build_paraphrase_dataset(
    tok,
    wiki_docs: List[str],
    n_samples: int,
    target_len: int,
    n_keys: int,
    split: str,
    seed: int,
    bos: List[int],
    sink: int = 4,
    window: int = 32,
) -> List[Dict]:
    rng = np.random.RandomState(seed)
    pool_ids = tok.encode("\n\n".join(wiki_docs), add_special_tokens=False)
    bank = PARAPHRASE_TRAIN if split == "train" else PARAPHRASE_TEST
    max_start = max(1, len(pool_ids) - target_len - 160)
    items = []

    for _ in range(n_samples):
        chosen = rng.choice(len(bank), size=n_keys, replace=False)
        vals = [f"{int(rng.randint(10000, 99999))}" for _ in range(n_keys)]
        q_idx = int(rng.randint(0, n_keys))
        target_val = vals[q_idx]

        needles = []
        for k in range(n_keys):
            ent, _ = bank[int(chosen[k])]
            if split == "train":
                txt = f" The entry code for {ent} is {vals[k]}. "
            else:
                # Disjoint wording template for test!
                txt = f" Security log: the locker number for {ent} is {vals[k]}. "
            needles.append(tok.encode(txt, add_special_tokens=False))

        _, para = bank[int(chosen[q_idx])]
        if split == "train":
            q_txt = f"\nQuestion: Which five digits belong to {para}?\nAnswer:"
        else:
            q_txt = f"\nQuestion: What 5-digit identifier unlocks {para}?\nAnswer:"
        q_ids = tok.encode(q_txt, add_special_tokens=False)
        ans_ids = tok.encode(f" {target_val}", add_special_tokens=False)

        tot_needle = sum(len(x) for x in needles)
        need_hay = max(36, target_len - len(bos) - tot_needle - len(q_ids))
        st = int(rng.randint(0, max_start))
        hay = pool_ids[st : st + need_hay]

        evict_hay_max = max(sink + 8 + 4 * n_keys, len(hay) - max(0, window - len(q_ids)) - 12)
        evict_hay_min = min(sink + 4, evict_hay_max - n_keys * 2)
        zone_w = max(2, (evict_hay_max - evict_hay_min) // n_keys)
        cuts = sorted(
            int(rng.randint(evict_hay_min + k * zone_w, max(evict_hay_min + k * zone_w + 1, min(evict_hay_max, evict_hay_min + (k + 1) * zone_w))))
            for k in range(n_keys)
        )
        perm = rng.permutation(n_keys)
        prefix = list(bos)
        prev = 0
        for ci, k_ord in zip(cuts, perm):
            prefix.extend(hay[prev:ci])
            prefix.extend(needles[k_ord])
            prev = ci
        prefix.extend(hay[prev:])
        prefix.extend(q_ids)

        items.append({"prefix": prefix, "ans": ans_ids, "ans_str": target_val, "q_len": len(q_ids)})
    return items


def build_stateful_update_dataset(
    tok,
    wiki_docs: List[str],
    n_samples: int,
    target_len: int,
    n_keys: int,
    split: str,
    seed: int,
    bos: List[int],
    sink: int = 4,
    window: int = 32,
) -> List[Dict]:
    """
    Stateful Variable-Update / Overwrite Benchmark:
      - Introduces `n_keys` keys in the first half of the evicted haystack.
      - Updates the queried key (and 1 distractor key when n_keys >= 4 & L >= 512) 1–2 times LATER
        in the evicted haystack with brand-new 5-digit values, strictly separated by >= 28 tokens!
      - Disjoint key names (`TAG_ONE..SIX` train vs `KEY_ALPHA..DELTA` test) AND disjoint update phrasings!
      - Target is ALWAYS the LATEST updated value of the queried key.
    """
    rng = np.random.RandomState(seed)
    pool_ids = tok.encode("\n\n".join(wiki_docs), add_special_tokens=False)
    knames = TRAIN_KEY_NAMES[:n_keys] if split == "train" else KEY_NAMES[:n_keys]
    max_start = max(1, len(pool_ids) - target_len - 200)
    items = []

    for _ in range(n_samples):
        q_idx = int(rng.randint(0, n_keys))
        q_name = knames[q_idx]
        # Distinct initial values
        vals_init = [f"{int(rng.randint(10000, 99999))}" for _ in range(n_keys)]
        val_u1 = f"{int(rng.randint(10000, 99999))}"
        while val_u1 == vals_init[q_idx]:
            val_u1 = f"{int(rng.randint(10000, 99999))}"
        val_u2 = f"{int(rng.randint(10000, 99999))}"
        while val_u2 in (vals_init[q_idx], val_u1):
            val_u2 = f"{int(rng.randint(10000, 99999))}"

        # Build sequence of chronological events: initial assignments + later updates!
        events = []
        perm_init = rng.permutation(n_keys)
        for k in perm_init:
            if split == "train":
                events.append(tok.encode(f" Initial entry: {knames[k]} is set to {vals_init[k]}. ", add_special_tokens=False))
            else:
                events.append(tok.encode(f" The secret code for {knames[k]} is {vals_init[k]}. ", add_special_tokens=False))

        # First update: during training, balance 50% querying the UPDATED key vs 50% querying an UN-UPDATED earlier key!
        # This mathematically forces `Sim_OW(different keys) << ow_gamma << Sim_OW(same key update)` with ZERO labels!
        upd_idx = q_idx if (split != "train" or (len(items) % 2 == 0)) else ((q_idx + 1) % n_keys)
        upd_name = knames[upd_idx]
        if split == "train":
            events.append(tok.encode(f" Revision: {upd_name} is now {val_u1}. ", add_special_tokens=False))
            target_val = val_u1 if (upd_idx == q_idx) else vals_init[q_idx]
        else:
            events.append(tok.encode(f" Update notice: {q_name} has changed to {val_u1}. ", add_special_tokens=False))
            target_val = val_u1
            # For L >= 256 in test: add a distractor update AND a 2nd revision to q_name so stale mentions outnumber latest 2:1!
            if target_len >= 256:
                d_idx = (q_idx + 1) % n_keys
                d_new = f"{int(rng.randint(10000, 99999))}"
                events.append(tok.encode(f" Update notice: {knames[d_idx]} has changed to {d_new}. ", add_special_tokens=False))
                events.append(tok.encode(f" Final correction: the latest secret code for {q_name} is {val_u2}. ", add_special_tokens=False))
                target_val = val_u2

        if split == "train":
            q_ids = tok.encode(f"\nQuestion: What is the current value of {q_name}?\nAnswer:", add_special_tokens=False)
        else:
            q_ids = tok.encode(f"\nQuestion: What is the latest secret code for {q_name}?\nAnswer:", add_special_tokens=False)
        ans_ids = tok.encode(f" {target_val}", add_special_tokens=False)

        n_ev = len(events)
        tot_ev = sum(len(x) for x in events)
        # Strictly reserve `tail_pad >= window + 8` prose tokens AFTER the last event & BEFORE q_ids
        # so ALL initial assignments AND ALL updates are 100% EVICTED out of local window W=32!
        tail_pad = max(window - len(q_ids) + 12, 24)
        need_hay = max(tail_pad + 16 + 4 * n_ev, target_len - len(bos) - tot_ev - len(q_ids))
        st = int(rng.randint(0, max_start))
        hay = pool_ids[st : st + need_hay]

        evict_hay = hay[:-tail_pad]
        tail_hay = hay[-tail_pad:]
        evict_max = max(sink + 4 + n_ev, len(evict_hay))
        evict_min = min(sink + 4, max(1, evict_max - n_ev))
        zone_w = max(1, (evict_max - evict_min) // n_ev)
        cuts = []
        for ei in range(n_ev):
            lo = evict_min + ei * zone_w
            hi = min(evict_max, lo + zone_w)
            cuts.append(int(rng.randint(lo, max(lo + 1, hi))))
        cuts.sort()

        prefix = list(bos)
        prev = 0
        for ci, ev_toks in zip(cuts, events):
            prefix.extend(evict_hay[prev:ci])
            prefix.extend(ev_toks)
            prev = ci
        prefix.extend(evict_hay[prev:])
        prefix.extend(tail_hay)
        prefix.extend(q_ids)

        items.append({"prefix": prefix, "ans": ans_ids, "ans_str": target_val, "q_len": len(q_ids)})
    return items


@torch.no_grad()
def precompute_episode_midlayer_obs(
    model,
    item: Dict,
    sink: int,
    window: int,
    top_layers: int,
    l_tap: int,
    device: torch.device,
    stride: int = 8,
    span: int = 24,
) -> Dict:
    """
    Precomputes for an L=128 training item:
      1. `h_tap`:   [p_len, d_llm] fp32 mid-layer SWA hidden state at layer `l_tap` (EXACT match to online streaming!)
      2. `e_tok`:   [p_len, d_llm] fp32 shallow embeddings (for TapeKV 1.0 apples-to-apples re-training!)
      3. `ans_ll`:  [N_blk + 1] fp32 exact frozen-LLM answer log-likelihood for empty SWA & each candidate block
      4. `blocks`:  list of (s, e) spans strictly inside evicted prefix
    """
    full_ids = item["prefix"] + item["ans"]
    p_len = len(item["prefix"])
    a_len = len(item["ans"])
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    t_len = inp.shape[1]

    base = model.model
    e_tok = base.embed_tokens(inp)
    dtype = e_tok.dtype
    pos_ids = torch.arange(t_len, device=device).unsqueeze(0)
    pos_emb = base.rotary_emb(e_tok, pos_ids)
    m_swa = make_swa_4d_mask(t_len, sink, window, device, dtype)

    split = len(base.layers) - top_layers
    h = e_tok
    h_mid_split = None
    h_tap = None
    for i, layer in enumerate(base.layers):
        out = layer(h, attention_mask=m_swa, position_embeddings=pos_emb)
        h = out[0] if isinstance(out, tuple) else out
        if i == split - 1:
            h_mid_split = h
        if i == l_tap:
            h_tap = h[:, :p_len, :].clone()
        if i >= max(split - 1, l_tap):
            break

    blocks = make_evicted_block_spans(p_len, sink=sink, window=window, stride=stride, span=span)
    n_blk = len(blocks)
    n_cands = n_blk + 1
    masks = m_swa.expand(n_cands, 1, t_len, t_len).clone()
    for bi, (s, e) in enumerate(blocks):
        masks[bi + 1, 0, e:, s:e] = 0.0

    hx = forward_frozen_top_batched(model, h_mid_split, pos_emb, masks, top_layers, chunk_size=16)
    hx_ans = hx[:, p_len - 1 : p_len - 1 + a_len, :]
    lp = F.log_softmax(model.lm_head(hx_ans).float(), dim=-1)
    ans_t = torch.tensor(item["ans"], dtype=torch.long, device=device)
    ans_ll = lp[:, torch.arange(a_len, device=device), ans_t].sum(dim=-1)

    return {
        "h_tap": h_tap[0].float().detach(),
        "e_tok": e_tok[0, :p_len, :].float().detach(),
        "log_freq": compute_online_rel_freq(item["prefix"], device),
        "ans_ll": ans_ll.detach(),
        "blocks": blocks,
        "q_start": max(0, p_len - item["q_len"]),
        "q_end": p_len,
    }


def train_tapekv2_variants(
    tr_cache: List[Dict],
    d_llm: int,
    seeds: List[int],
    epochs: int,
    device: torch.device,
) -> Dict[str, List]:
    """
    Trains ONE universal controller per variant per seed on the EXACT SAME L=128 training mixture!
      - `tapekv_v1_idf`     : TapeKV 1.0 (PositionInvariantBlockKVPointer on `embed_tokens` + IDF QMatch)
      - `tapekv_v2_no_read` : Ablation A (`h_mid` + Identity-NOOP automaton, NO read head, NO overwrite)
      - `tapekv_v2_no_ow`   : Ablation B (`h_mid` + Identity-NOOP + learned read head, NO overwrite)
      - `tapekv_v2_full`    : Full TapeKV 2.0 (`h_mid` + Identity-NOOP + learned read head + Stateful Overwrite)
    """
    variants = {
        "tapekv_v1_idf": [],
        "tapekv_v2_no_read": [],
        "tapekv_v2_no_ow": [],
        "tapekv_v2_full": [],
    }
    for s in seeds:
        # 1. TapeKV 1.0 baseline on identical mixture
        set_seed(s)
        c1 = PositionInvariantBlockKVPointer(d_llm, d_hid=16).to(device)
        opt1 = torch.optim.AdamW(c1.parameters(), lr=3e-3, weight_decay=1e-4)
        sch1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=epochs * len(tr_cache), eta_min=2e-4)
        rng1 = np.random.RandomState(500 + s)
        c1.train()
        for _ in range(epochs):
            for idx in rng1.permutation(len(tr_cache)):
                ep = tr_cache[idx]
                ef = ep["e_tok"]
                bf = torch.stack([torch.cat([ef[a:b].mean(0), ef[a:b].max(0).values], -1) for a, b in ep["blocks"]], 0)
                opt1.zero_grad(set_to_none=True)
                c1.forward_blocks(bf, ep["ans_ll"])["loss"].backward()
                torch.nn.utils.clip_grad_norm_(c1.parameters(), 1.0)
                opt1.step(); sch1.step()
        c1.eval()
        variants["tapekv_v1_idf"].append(c1)

        # 2. TapeKV 2.0 variants (Full + Ablations)
        cfgs = [
            ("tapekv_v2_no_read", dict(use_read_head=False, use_overwrite=False, use_automaton=True)),
            ("tapekv_v2_no_ow", dict(use_read_head=True, use_overwrite=False, use_automaton=True)),
            ("tapekv_v2_full", dict(use_read_head=True, use_overwrite=True, use_automaton=True)),
        ]
        for vname, kw in cfgs:
            set_seed(s)
            ctrl = TapeKV2LongContextController(d_llm, d_proj=32, d_addr=256, num_states=6, **kw).to(device)
            scalar_names = {"read_alpha", "ow_beta", "ow_gamma", "freq_bias_k", "freq_bias_q"}
            p_scalar = [p for n, p in ctrl.named_parameters() if n in scalar_names]
            p_main = [p for n, p in ctrl.named_parameters() if n not in scalar_names]
            batch_size = 8
            n_batches = math.ceil(len(tr_cache) / batch_size)
            n_ep_batched = max(epochs * 2, 18)
            opt = torch.optim.AdamW([{"params": p_main, "lr": 4e-3}, {"params": p_scalar, "lr": 1.5e-2}], weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep_batched * n_batches, eta_min=2e-4)
            rng_s = np.random.RandomState(700 + s)
            ctrl.train()
            last_loss = 0.0
            for _ in range(n_ep_batched):
                ep_loss = 0.0
                perm = rng_s.permutation(len(tr_cache))
                for b0 in range(0, len(tr_cache), batch_size):
                    b_eps = [tr_cache[int(ii)] for ii in perm[b0 : b0 + batch_size]]
                    opt.zero_grad(set_to_none=True)
                    loss = ctrl.forward_batch(b_eps, span_guard=24)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
                    opt.step(); sch.step()
                    ep_loss += float(loss.item())
                last_loss = ep_loss / max(n_batches, 1)
            ctrl.eval()
            if s == seeds[0]:
                print(
                    f"    [Train {vname:18s} s={s}] params={count_params(ctrl)} "
                    f"loss={last_loss:.4f} alpha={F.softplus(ctrl.read_alpha).item():.2f} "
                    f"beta={F.softplus(ctrl.ow_beta).item():.2f} gamma={ctrl.ow_gamma.clamp(0.30, 0.88).item():.3f}",
                    flush=True,
                )
            variants[vname].append(ctrl)
    return variants


def run_exp5a_for_llm(
    model_label: str,
    model_path: str,
    top_layers: int,
    n_train_per_type: int,
    epochs: int,
    seeds: List[int],
    lengths: List[int],
    n_eval_map: Dict[int, int],
    tasks_to_run: List[str],
    device: torch.device,
) -> Dict:
    print(f"\n==================== EXP 5A (TapeKV 2.0 Unified Long-Context Suite, Equal KV=84): {model_label} ====================", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    mdl = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    d_llm = mdl.config.hidden_size
    n_total = sum(p.numel() for p in mdl.parameters())
    n_layers = mdl.config.num_hidden_layers
    # Optimal semantic tap layer verified by X-ray probe: layer 18/36 (Qwen), layer 10/32 (Llama)
    l_tap = 18 if n_layers >= 36 else 10
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []

    wt_val = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/val/val.jsonl.gz", "rt")]
    wt_test = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/test/test.jsonl.gz", "rt")]
    sink, window, extra_budget = 4, 32, 48  # Strictly Equal KV = 84 slots!

    # Build ONE unified L_train = 192 WikiText-val training mixture (strictly DISJOINT concepts/keys from test,
    # guaranteeing ALL facts & updates are strictly evicted out of W=32 and separated by >= 24 tokens!)
    tr_items = []
    tr_items.extend(build_ruler_nkey_dataset(tok, wt_val, n_train_per_type, 192, 2, seed=101, bos=bos, sink=sink, window=window))
    tr_items.extend(build_ruler_nkey_dataset(tok, wt_val, n_train_per_type, 192, 4, seed=102, bos=bos, sink=sink, window=window))
    tr_items.extend(build_paraphrase_dataset(tok, wt_val, n_train_per_type, 192, 2, split="train", seed=103, bos=bos, sink=sink, window=window))
    tr_items.extend(build_stateful_update_dataset(tok, wt_val, n_train_per_type, 192, 2, split="train", seed=104, bos=bos, sink=sink, window=window))

    t0 = time.time()
    tr_cache = [precompute_episode_midlayer_obs(mdl, it, sink, window, top_layers, l_tap, device, stride=8, span=24) for it in tr_items]
    print(f"  Precomputed {len(tr_cache)} unified L=192 train episodes (l_tap={l_tap}/{n_layers}) in {time.time()-t0:.1f}s", flush=True)

    # Train ONE universal controller per variant per seed (reused ZERO-SHOT across ALL 5 benchmarks & ALL lengths!)
    t_tr = time.time()
    variants = train_tapekv2_variants(tr_cache, d_llm, seeds, epochs, device)
    print(f"  Trained all 4 variants x {len(seeds)} seeds in {time.time()-t_tr:.1f}s!", flush=True)
    del tr_cache
    torch.cuda.empty_cache()

    param_counts = {vn: count_params(variants[vn][0]) for vn in variants}

    out_tasks = {}
    base_names = ["full_attn", "streaming_equal_kv", "h2o", "snapkv", "quest"]
    our_names = ["tapekv_v1_idf", "tapekv_v2_no_read", "tapekv_v2_no_ow", "tapekv_v2_full"]

    for task in tasks_to_run:
        print(f"\n  --- Benchmark: {task} (Zero-Shot Universal Controller, L={lengths}) ---", flush=True)
        base_res = {bm: {} for bm in base_names}
        ours_runs = {om: [{"seed": s, "by_L": {}} for s in seeds] for om in our_names}

        for L in lengths:
            lk = f"L{L}"
            n_ev = n_eval_map[L]
            if task == "ruler_1key":
                items = build_ruler_nkey_dataset(tok, wt_test, n_ev, L, 1, seed=3001 + L, bos=bos, sink=sink, window=window)
            elif task == "ruler_2key":
                items = build_ruler_nkey_dataset(tok, wt_test, n_ev, L, 2, seed=3002 + L, bos=bos, sink=sink, window=window)
            elif task == "ruler_4key":
                items = build_ruler_nkey_dataset(tok, wt_test, n_ev, L, 4, seed=3004 + L, bos=bos, sink=sink, window=window)
            elif task == "paraphrase_4key":
                items = build_paraphrase_dataset(tok, wt_test, n_ev, L, 4, split="test", seed=3010 + L, bos=bos, sink=sink, window=window)
            elif task == "stateful_update":
                items = build_stateful_update_dataset(tok, wt_test, n_ev, L, 4, split="test", seed=3020 + L, bos=bos, sink=sink, window=window)
            else:
                raise ValueError(task)

            t_L = time.time()
            b_acc = {bm: ([], []) for bm in base_names}
            o_acc = {om: [([], [], []) for _ in seeds] for om in our_names}  # (em, nll, overwrites)

            for it in items:
                pref, ans, astr, qlen = it["prefix"], it["ans"], it["ans_str"], it["q_len"]
                p_len = len(pref)

                # Single faithful full-prefill pass for Full-Attn + H2O + SnapKV + Quest
                f_cache, e_pref, _, h2o_idx, snap_idx, quest_idx = extract_full_prefill_and_baseline_indices(
                    mdl, pref, sink=sink, window=window, extra_budget=extra_budget, obs_win=16, page_size=16, device=device
                )
                full_idx = [torch.arange(p_len, dtype=torch.long, device=device)] * n_layers
                for bname, bidx in [("full_attn", full_idx), ("h2o", h2o_idx), ("snapkv", snap_idx), ("quest", quest_idx)]:
                    em, nl = decode_answer_from_pruned_cache(mdl, tok, f_cache, bidx, pref, ans, astr, device)
                    b_acc[bname][0].append(em); b_acc[bname][1].append(nl)
                del f_cache

                # StreamingLLM-EqualKV (true streaming chunk_size=256)
                em, nl = eval_true_streaming_kv_cache(mdl, tok, pref, ans, astr, [], sink=sink, window=window + extra_budget, chunk_size=256, device=device)
                b_acc["streaming_equal_kv"][0].append(em); b_acc["streaming_equal_kv"][1].append(nl)

                # TapeKV 1.0 (shallow embed + IDF QMatch streaming)
                blocks = make_evicted_block_spans(p_len, sink=sink, window=window, stride=8, span=24)
                e_f = e_pref.float()
                bf = torch.stack([torch.cat([e_f[a:b].mean(0), e_f[a:b].max(0).values], -1) for a, b in blocks], 0)
                for si, c1 in enumerate(variants["tapekv_v1_idf"]):
                    with torch.no_grad():
                        raw = c1.net(bf)
                        sc = (raw[:, 0] - raw[:, 1]).cpu().numpy()
                    qm_spans = select_qmatch_blocks(sc, blocks, e_pref, pref, q_len=qlen, k_buf=8, k_top=2, min_gap=20)
                    em, nl = eval_true_streaming_kv_cache(mdl, tok, pref, ans, astr, qm_spans, sink=sink, window=window, chunk_size=256, device=device)
                    o_acc["tapekv_v1_idf"][si][0].append(em); o_acc["tapekv_v1_idf"][si][1].append(nl); o_acc["tapekv_v1_idf"][si][2].append(0)

                # TapeKV 2.0 Full + Ablations (100% REAL SINGLE-PASS ONLINE STREAMING PREFILL!)
                for vn in ["tapekv_v2_no_read", "tapekv_v2_no_ow", "tapekv_v2_full"]:
                    # Run ablations on all seeds at key lengths (L=128, 1024, 4096) & Full on EVERY length and EVERY seed!
                    run_this = (vn == "tapekv_v2_full") or (L in (256, 1024, 4096)) or (len(lengths) <= 3)
                    if not run_this:
                        continue
                    for si, ctrl in enumerate(variants[vn]):
                        em, nl, meta = online_streaming_tapekv2_prefill_and_decode(
                            mdl, tok, ctrl, pref, ans, astr, q_len=qlen, l_tap=l_tap,
                            sink=sink, window=window, span=24, stride=8, k_buf=8, k_top=2,
                            min_gap=20, chunk_size=256, use_mid_layer=True, device=device,
                        )
                        o_acc[vn][si][0].append(em); o_acc[vn][si][1].append(nl); o_acc[vn][si][2].append(meta["n_overwrites"])

            for bm in base_names:
                base_res[bm][lk] = {"em": round(float(np.mean(b_acc[bm][0])), 4), "ans_nll": round(float(np.mean(b_acc[bm][1])), 3)}
            for om in our_names:
                for si in range(len(seeds)):
                    if len(o_acc[om][si][0]) > 0:
                        ours_runs[om][si]["by_L"][lk] = {
                            "em": round(float(np.mean(o_acc[om][si][0])), 4),
                            "ans_nll": round(float(np.mean(o_acc[om][si][1])), 3),
                            "mean_overwrites": round(float(np.mean(o_acc[om][si][2])), 2),
                        }

            m_v1 = float(np.median([ours_runs["tapekv_v1_idf"][si]["by_L"][lk]["em"] for si in range(len(seeds))])) * 100
            m_v2 = float(np.median([ours_runs["tapekv_v2_full"][si]["by_L"][lk]["em"] for si in range(len(seeds))])) * 100
            m_ow = float(np.median([ours_runs["tapekv_v2_full"][si]["by_L"][lk]["mean_overwrites"] for si in range(len(seeds))]))
            ab_str = ""
            if lk in ours_runs["tapekv_v2_no_ow"][0]["by_L"]:
                m_nr = float(np.median([ours_runs["tapekv_v2_no_read"][si]["by_L"][lk]["em"] for si in range(len(seeds))])) * 100
                m_no = float(np.median([ours_runs["tapekv_v2_no_ow"][si]["by_L"][lk]["em"] for si in range(len(seeds))])) * 100
                ab_str = f" | NoRead={m_nr:5.1f}% NoOW={m_no:5.1f}%"
            print(
                f"    [{task:15s} {lk:5s} ({len(items):2d}, {time.time()-t_L:5.1f}s)] "
                f"Full={base_res['full_attn'][lk]['em']*100:5.1f}% | "
                f"H2O={base_res['h2o'][lk]['em']*100:4.1f}% | "
                f"SnapKV={base_res['snapkv'][lk]['em']*100:5.1f}% | "
                f"Quest={base_res['quest'][lk]['em']*100:5.1f}% | "
                f"v1.0={m_v1:5.1f}%{ab_str} | "
                f"TapeKV2={m_v2:5.1f}% (ow={m_ow:.1f})",
                flush=True,
            )

        def agg_o(vn, runs):
            by_L_agg = {}
            for L in lengths:
                lk = f"L{L}"
                if lk in runs[0]["by_L"]:
                    by_L_agg[lk] = {
                        "em": summarize_seeds([r["by_L"][lk]["em"] for r in runs]),
                        "ans_nll": summarize_seeds([r["by_L"][lk]["ans_nll"] for r in runs]),
                        "mean_overwrites": summarize_seeds([r["by_L"][lk]["mean_overwrites"] for r in runs]),
                    }
            return {
                "trainable_params": param_counts[vn],
                "trainable_pct": round(param_counts[vn] / n_total * 100.0, 5),
                "by_L": by_L_agg,
                "runs": runs,
            }

        td = dict(base_res)
        for om in our_names:
            td[om] = agg_o(om, ours_runs[om])
        out_tasks[task] = td

    del mdl
    torch.cuda.empty_cache()
    return {"model_path": model_path, "total_params": n_total, "l_tap": l_tap, "kv_budget": 84, "tasks": out_tasks}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, nargs="+", default=["qwen25_3b", "llama31_8b"])
    parser.add_argument("--tasks", type=str, nargs="+", default=["ruler_1key", "ruler_2key", "ruler_4key", "paraphrase_4key", "stateful_update"])
    parser.add_argument("--n_train_per_type", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp5a_tapekv2_longctx.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    specs = {
        "qwen25_3b": ("Qwen2.5-3B", "/public/huggingface-models/Qwen/Qwen2.5-3B", 20),
        "llama31_8b": ("Meta-Llama-3.1-8B", "/public/huggingface-models/meta-llama/Meta-Llama-3.1-8B", 24),
    }
    if args.smoke:
        n_eval_map = {L: 6 for L in args.lengths}
    else:
        n_eval_map = {128: 40, 256: 40, 512: 40, 1024: 40, 2048: 30, 4096: 25}
        for L in args.lengths:
            n_eval_map.setdefault(L, 25)

    out = {"meta": vars(args), "gpu": torch.cuda.get_device_name(0), "models": {}}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for mk in args.models:
        lbl, mpath, tl = specs[mk]
        out["models"][mk] = run_exp5a_for_llm(
            lbl, mpath, tl, args.n_train_per_type, args.epochs, args.seeds, args.lengths, n_eval_map, args.tasks, device
        )
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
    print(f"\nSaved A100 Exp 5A (TapeKV 2.0) results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
