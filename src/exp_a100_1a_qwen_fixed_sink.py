"""
A100 EXPERIMENT 1A-FIX: Native First-Token Attention Sink (`bos=[]`) on Frozen Qwen2.5-3B!

Mechanistic Discovery from Exp 1A:
  - Qwen2.5-3B has NO pretrained BOS token (`bos_token_id = None`). Prepending synthetic `<|endoftext|>`
    at j=0 broke StreamingLLM's Attention Sink (`WT103_PPL = 1859.9`), so our unsupervised KV-Pointer
    spent its slot repairing the missing sink (`j=1`, cutting WT103 in half to `784.2`) instead of S_0!
  - Fix: Follow native Qwen2.5 tokenization (`bos=[]`, so `j=0` IS the genuine first token `"The"`,
    functioning as Qwen2.5's true Attention Sink, and `j=1` is the unseen subject noun!).
  - Evaluates exact same 3 benchmarks (Unseen English SVA D=0..5, Zero-Shot Official BLiMP 600 pairs,
    Official WikiText-103 Test PPL) across 3 independent seeds!
"""

import argparse
import gzip
import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import count_params, set_seed, summarize_seeds
from exp_a100_1a_modern_llm_kvptr import (
    KVPointerRBPTMController,
    ResidualMLPAdapter,
    extract_top_h_causal_slots,
    forward_frozen_bottom,
    forward_frozen_top_batched,
    make_english_pair,
    precompute_single_slot_table,
    score_seq_with_dynamic_slots,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_train", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--n_blimp", type=int, default=300)
    parser.add_argument("--n_wt_chunks", type=int, default=32)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=str, default="/root/rbptm_a100/results/results_a100_exp1a_qwen25_native_sink.json")
    args = parser.parse_args()

    device = torch.device("cuda")
    mpath = "/public/huggingface-models/Qwen/Qwen2.5-3B"
    top_layers, sink, window = 20, 1, 4
    tok = AutoTokenizer.from_pretrained(mpath)
    mdl = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, attn_implementation="eager").to(device).eval()
    for p in mdl.parameters():
        p.requires_grad_(False)
    d_llm = mdl.config.hidden_size
    n_total = sum(p.numel() for p in mdl.parameters())
    print(f"\n=== EXP 1A-NATIVE-SINK: Qwen2.5-3B (bos=[], S=1 native first-token sink, W=4, top={top_layers}) ===", flush=True)

    # 1. Train cache (native tokenization, bos=[] -> j=0 is "The", j=1 is subject!)
    rng_tr = np.random.RandomState(2026)
    train_cache = []
    for i in range(args.n_train):
        d = [0, 1, 2][i % 3]
        _, _, _, full_sent = make_english_pair(rng_tr, d, split="train", adversarial=False)
        ids = tok.encode(full_sent, add_special_tokens=False)
        e_tok, log_obs, h_swa = precompute_single_slot_table(mdl, ids, sink, window, top_layers, device)
        tgt = torch.tensor(ids[1:], dtype=torch.long, device=device)
        train_cache.append((e_tok, log_obs, h_swa, tgt))

    # 2. Unseen SVA (D=0..5)
    sva_sets = {}
    for d in range(6):
        rng_ev = np.random.RandomState(8000 + d)
        items = []
        for _ in range(120):
            pref, vg, vb, _ = make_english_pair(rng_ev, d, split="test", adversarial=(d > 0))
            p_ids = tok.encode(pref, add_special_tokens=False)
            vg_ids = tok.encode(vg, add_special_tokens=False)
            vb_ids = tok.encode(vb, add_special_tokens=False)
            items.append((p_ids, vg_ids, vb_ids))
        sva_sets[f"D{d}"] = items

    # 3. Official BLiMP (zero-shot)
    blimp_tasks = ["distractor_agreement_relational_noun", "distractor_agreement_relative_clause"]
    blimp_data = {}
    for bt in blimp_tasks:
        rows = [json.loads(x) for x in open(f"/root/rbptm_a100/data/blimp/{bt}.jsonl")][: args.n_blimp]
        blimp_data[bt] = [(tok.encode(r["sentence_good"], add_special_tokens=False), tok.encode(r["sentence_bad"], add_special_tokens=False)) for r in rows]

    # 4. Official WikiText-103 Test Set (native tokenization, no synthetic <|endoftext|>!)
    wt_docs = [json.loads(x)["text"] for x in gzip.open("/public/huggingface-datasets/allenai/paloma/wikitext_103/test/test.jsonl.gz", "rt")]
    wt_all_ids = tok.encode("\n\n".join(wt_docs[:25]), add_special_tokens=False)
    wt_chunks = [wt_all_ids[i * 128 : (i + 1) * 128] for i in range(args.n_wt_chunks)]

    @torch.no_grad()
    def eval_base(mode: str):
        sva_acc = {}
        for dk, items in sva_sets.items():
            ok = 0
            for p_ids, vg_ids, vb_ids in items:
                def sc(v_ids):
                    seq = p_ids + v_ids
                    if mode == "full":
                        lg = mdl(torch.tensor([seq[:-1]], device=device)).logits[0].float()
                    else:
                        _, hm, pe, ms = forward_frozen_bottom(mdl, torch.tensor([seq[:-1]], device=device), sink, window, top_layers)
                        hx = forward_frozen_top_batched(mdl, hm, pe, ms, top_layers, chunk_size=1)[0]
                        lg = mdl.lm_head(hx).float()
                    lp = F.log_softmax(lg, dim=-1)
                    return sum(lp[len(p_ids) - 1 + j, v_ids[j]].item() for j in range(len(v_ids)))
                ok += int(sc(vg_ids) > sc(vb_ids))
            sva_acc[dk] = ok / len(items)
        bl_acc = {}
        for bt, pairs in blimp_data.items():
            ok = 0
            for g_ids, b_ids in pairs:
                def scs(s_ids):
                    tl = len(s_ids) - 1
                    if mode == "full":
                        lg = mdl(torch.tensor([s_ids[:-1]], device=device)).logits[0].float()
                    else:
                        _, hm, pe, ms = forward_frozen_bottom(mdl, torch.tensor([s_ids[:-1]], device=device), sink, window, top_layers)
                        hx = forward_frozen_top_batched(mdl, hm, pe, ms, top_layers, chunk_size=1)[0]
                        lg = mdl.lm_head(hx).float()
                    lp = F.log_softmax(lg, dim=-1)
                    return lp[torch.arange(tl, device=device), torch.tensor(s_ids[1:], device=device)].sum().item()
                ok += int(scs(g_ids) > scs(b_ids))
            bl_acc[bt] = ok / len(pairs)
        tot_nll, tot_tok = 0.0, 0
        for ch in wt_chunks:
            tl = len(ch) - 1
            if mode == "full":
                lg = mdl(torch.tensor([ch[:-1]], device=device)).logits[0].float()
            else:
                _, hm, pe, ms = forward_frozen_bottom(mdl, torch.tensor([ch[:-1]], device=device), sink, window, top_layers)
                hx = forward_frozen_top_batched(mdl, hm, pe, ms, top_layers, chunk_size=1)[0]
                lg = mdl.lm_head(hx).float()
            lp = F.log_softmax(lg, dim=-1)
            tot_nll += -lp[torch.arange(tl, device=device), torch.tensor(ch[1:], device=device)].sum().item()
            tot_tok += tl
        return {"trainable_params": 0, "wikitext103_ppl": round(math.exp(min(tot_nll / tot_tok, 20.0)), 2), "sva": sva_acc, "blimp_zeroshot": bl_acc}

    res_full = eval_base("full")
    res_swa = eval_base("swa")
    print(f"  [Full-Attn      ] WT103={res_full['wikitext103_ppl']:6.2f} | SVA={ {k: round(v,3) for k,v in res_full['sva'].items()} } | BLiMP={[round(res_full['blimp_zeroshot'][bt],3) for bt in blimp_tasks]}", flush=True)
    print(f"  [StreamingLLM-W4] WT103={res_swa['wikitext103_ppl']:6.2f} | SVA={ {k: round(v,3) for k,v in res_swa['sva'].items()} } | BLiMP={[round(res_swa['blimp_zeroshot'][bt],3) for bt in blimp_tasks]}", flush=True)

    # Precompute caches
    blimp_cached = {}
    for bt, pairs in blimp_data.items():
        c_list = []
        for g_ids, b_ids in pairs:
            eg, logg, hsg = precompute_single_slot_table(mdl, g_ids, sink, window, top_layers, device)
            eb, logb, hsb = precompute_single_slot_table(mdl, b_ids, sink, window, top_layers, device)
            c_list.append((g_ids, eg.cpu(), logg.cpu(), hsg.cpu(), b_ids, eb.cpu(), logb.cpu(), hsb.cpu()))
        blimp_cached[bt] = c_list

    wt_h_swa_cache = []
    for ch in wt_chunks:
        _, hm, pe, ms = forward_frozen_bottom(mdl, torch.tensor([ch[:-1]], device=device), sink, window, top_layers)
        hx = forward_frozen_top_batched(mdl, hm, pe, ms, top_layers, chunk_size=1)[0]
        wt_h_swa_cache.append((hx.detach().cpu(), torch.tensor(ch[1:], dtype=torch.long)))

    sva_cached = {}
    for dk, items in sva_sets.items():
        c_list = []
        for p_ids, vg_ids, vb_ids in items:
            t_p = len(p_ids)
            e_p, h_mid, pos_emb, m_swa = forward_frozen_bottom(mdl, torch.tensor([p_ids], device=device), sink, window, top_layers)
            n_c = t_p + 1
            masks = m_swa.expand(n_c, 1, t_p, t_p).clone()
            for p in range(t_p):
                masks[p + 1, 0, p:, p] = 0.0
            hx = forward_frozen_top_batched(mdl, h_mid, pos_emb, masks, top_layers, chunk_size=32)
            ar_t = torch.arange(t_p - 1, device=device)
            tgt_p = torch.tensor(p_ids[1:], dtype=torch.long, device=device)
            log_obs_p = torch.empty((t_p - 1, n_c), dtype=torch.float32, device=device)
            v_lp = torch.empty((n_c, 2), dtype=torch.float32, device=device)
            for s0 in range(0, n_c, 16):
                s1 = min(n_c, s0 + 16)
                lp = F.log_softmax(mdl.lm_head(hx[s0:s1]).float(), dim=-1)
                log_obs_p[:, s0:s1] = lp[:, ar_t, tgt_p].transpose(0, 1)
                v_lp[s0:s1, 0] = lp[:, t_p - 1, vg_ids[0]]
                v_lp[s0:s1, 1] = lp[:, t_p - 1, vb_ids[0]]
            c_list.append((p_ids, vg_ids, vb_ids, e_p[0].float().cpu(), log_obs_p.cpu(), v_lp.cpu(), hx[0, t_p - 1].detach().cpu()))
        sva_cached[dk] = c_list

    # Residual MLP baseline
    mlp_runs = []
    for s in args.seeds:
        set_seed(s)
        ad = ResidualMLPAdapter(d_llm, rank=32).to(device)
        opt = torch.optim.AdamW(ad.parameters(), lr=1e-3, weight_decay=1e-4)
        rng_s = np.random.RandomState(100 + s)
        ad.train()
        for _ in range(args.epochs):
            for idx in rng_s.permutation(len(train_cache)):
                _, _, hs, tgt = train_cache[idx]
                opt.zero_grad(set_to_none=True)
                lg = F.linear(ad(hs.float()).to(mdl.lm_head.weight.dtype), mdl.lm_head.weight).float()
                F.cross_entropy(lg, tgt).backward()
                torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
                opt.step()
        ad.eval()
        with torch.no_grad():
            sva_m = {dk: sum(int(F.linear(ad(hl.to(device).float().unsqueeze(0)).to(mdl.lm_head.weight.dtype), mdl.lm_head.weight)[0, vg[0]].item() > F.linear(ad(hl.to(device).float().unsqueeze(0)).to(mdl.lm_head.weight.dtype), mdl.lm_head.weight)[0, vb[0]].item()) for _, vg, vb, _, _, _, hl in cl) / len(cl) for dk, cl in sva_cached.items()}
            bl_m = {}
            for bt, cl in blimp_cached.items():
                ok = 0
                for g_ids, _, _, hsg, b_ids, _, _, hsb in cl:
                    def sc_ad(hs, s_ids):
                        lp = F.log_softmax(F.linear(ad(hs.to(device).float()).to(mdl.lm_head.weight.dtype), mdl.lm_head.weight).float(), dim=-1)
                        return lp[torch.arange(len(s_ids)-1, device=device), torch.tensor(s_ids[1:], device=device)].sum().item()
                    ok += int(sc_ad(hsg, g_ids) > sc_ad(hsb, b_ids))
                bl_m[bt] = ok / len(cl)
            tn, tt = 0.0, 0
            for hs, tc in wt_h_swa_cache:
                lp = F.log_softmax(F.linear(ad(hs.to(device).float()).to(mdl.lm_head.weight.dtype), mdl.lm_head.weight).float(), dim=-1)
                tn += -lp[torch.arange(len(tc), device=device), tc.to(device)].sum().item(); tt += len(tc)
            wt_p = round(math.exp(min(tn / tt, 20.0)), 2)
        mlp_runs.append({"seed": s, "wikitext103_ppl": wt_p, "sva": sva_m, "blimp_zeroshot": bl_m})
        print(f"  [ResMLP  s={s}] WT103={wt_p:8.2f} | SVA_D2..5={[round(sva_m[f'D{d}'],3) for d in range(2,6)]} | BLiMP={[round(bl_m[bt],3) for bt in blimp_tasks]}", flush=True)

    # OURS: KV-Pointer RB-PTM (H=1 & H=4)
    h1_runs, h4_runs = [], []
    ctrl_p = 0
    for s in args.seeds:
        set_seed(s)
        ctrl = KVPointerRBPTMController(d_llm, num_states=6, d_role=16).to(device)
        ctrl_p = count_params(ctrl)
        opt = torch.optim.AdamW(ctrl.parameters(), lr=6e-3, weight_decay=1e-4)
        tot_st = args.epochs * len(train_cache)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_st, eta_min=3e-4)
        rng_s = np.random.RandomState(200 + s)
        ctrl.train()
        si = 0
        for _ in range(args.epochs):
            for idx in rng_s.permutation(len(train_cache)):
                si += 1
                et, lo, _, _ = train_cache[idx]
                opt.zero_grad(set_to_none=True)
                g_cur = 0.25 * max(0.0, 1.0 - (si / tot_st) / 0.6)
                ctrl.forward_sequence(et, lo, num_particles=12, gumbel_noise=g_cur)["loss"].backward()
                torch.nn.utils.clip_grad_norm_(ctrl.parameters(), 1.0)
                opt.step(); sched.step()
        ctrl.eval()

        with torch.no_grad():
            sva_h1, sva_h4 = {}, {}
            d4_s0 = []
            for dk, cl in sva_cached.items():
                ok1 = ok4 = 0
                for p_ids, vg_ids, vb_ids, e_p, lo_p, v_lp, _ in cl:
                    t_p = len(p_ids)
                    lo_f = torch.cat([lo_p, torch.zeros((1, t_p + 1))], dim=0).to(device)
                    ro = ctrl.forward_sequence(e_p.to(device), lo_f, num_particles=12, gumbel_noise=0.0)
                    cols_v, ws_v = ro["ptr_prior_hist"][t_p - 1]
                    vlpg = v_lp.to(device); wp = ws_v.clamp(min=1e-12)
                    ok1 += int(torch.logsumexp(wp.log() + vlpg[cols_v, 0], 0).item() > torch.logsumexp(wp.log() + vlpg[cols_v, 1], 0).item())
                    if dk == "D4":
                        # With bos=[], j=0 is "The", j=1 is subject -> col = 1 + 1 = 2!
                        d4_s0.append(float(ws_v[cols_v == 2].sum().item()))
                    sls = extract_top_h_causal_slots(ro["ptr_prior_hist"], t_p, h_slots=4)
                    _, hm, pe, ms = forward_frozen_bottom(mdl, torch.tensor([p_ids], device=device), sink, window, top_layers)
                    m4 = ms.clone()
                    for ti, ss in enumerate(sls):
                        for p in ss:
                            if 0 <= p <= ti: m4[0, 0, ti, p] = 0.0
                    hx4 = forward_frozen_top_batched(mdl, hm, pe, m4, top_layers, chunk_size=1)[0]
                    lg4 = mdl.lm_head(hx4[t_p - 1 : t_p]).float()[0]
                    ok4 += int(lg4[vg_ids[0]].item() > lg4[vb_ids[0]].item())
                sva_h1[dk] = ok1 / len(cl); sva_h4[dk] = ok4 / len(cl)

            bl_h1, bl_h4 = {}, {}
            for bt, cl in blimp_cached.items():
                ok1 = ok4 = 0
                for g_ids, eg, logg, _, b_ids, eb, logb, _ in cl:
                    rg = ctrl.forward_sequence(eg.to(device), logg.to(device), num_particles=12, gumbel_noise=0.0)
                    rb = ctrl.forward_sequence(eb.to(device), logb.to(device), num_particles=12, gumbel_noise=0.0)
                    ok1 += int(rg["total_ll"].item() > rb["total_ll"].item())
                    slg = extract_top_h_causal_slots(rg["ptr_prior_hist"], len(g_ids) - 1, h_slots=4)
                    slb = extract_top_h_causal_slots(rb["ptr_prior_hist"], len(b_ids) - 1, h_slots=4)
                    lpg = score_seq_with_dynamic_slots(mdl, g_ids, slg, sink, window, top_layers, device)
                    lpb = score_seq_with_dynamic_slots(mdl, b_ids, slb, sink, window, top_layers, device)
                    ok4 += int(lpg[torch.arange(len(g_ids)-1, device=device), torch.tensor(g_ids[1:], device=device)].sum().item() > lpb[torch.arange(len(b_ids)-1, device=device), torch.tensor(b_ids[1:], device=device)].sum().item())
                bl_h1[bt] = ok1 / len(cl); bl_h4[bt] = ok4 / len(cl)

            tn1 = tn4 = 0.0; tt = 0
            for ch in wt_chunks:
                tl = len(ch) - 1
                ec = mdl.model.embed_tokens(torch.tensor([ch[:-1]], device=device))[0].float()
                ro = ctrl.forward_sequence(ec, None, num_particles=12, gumbel_noise=0.0)
                lp1 = score_seq_with_dynamic_slots(mdl, ch, extract_top_h_causal_slots(ro["ptr_prior_hist"], tl, 1), sink, window, top_layers, device)
                lp4 = score_seq_with_dynamic_slots(mdl, ch, extract_top_h_causal_slots(ro["ptr_prior_hist"], tl, 4), sink, window, top_layers, device)
                tgt = torch.tensor(ch[1:], device=device); ar = torch.arange(tl, device=device)
                tn1 += -lp1[ar, tgt].sum().item(); tn4 += -lp4[ar, tgt].sum().item(); tt += tl
            wp1, wp4 = round(math.exp(min(tn1 / tt, 20.0)), 2), round(math.exp(min(tn4 / tt, 20.0)), 2)

        ps0 = round(float(np.mean(d4_s0)), 4)
        h1_runs.append({"seed": s, "wikitext103_ppl": wp1, "ood_d4_ptr_s0": ps0, "sva": sva_h1, "blimp_zeroshot": bl_h1})
        h4_runs.append({"seed": s, "wikitext103_ppl": wp4, "ood_d4_ptr_s0": ps0, "sva": sva_h4, "blimp_zeroshot": bl_h4})
        print(f"  [KV-Ptr H=1 s={s}] WT103={wp1:6.2f} PtrS0={ps0:.3f} | SVA_D2..5={[round(sva_h1[f'D{d}'],3) for d in range(2,6)]} | BLiMP={[round(bl_h1[bt],3) for bt in blimp_tasks]}", flush=True)
        print(f"  [KV-Ptr H=4 s={s}] WT103={wp4:6.2f} | SVA_D2..5={[round(sva_h4[f'D{d}'],3) for d in range(2,6)]} | BLiMP={[round(bl_h4[bt],3) for bt in blimp_tasks]}", flush=True)

    def agg(runs, np_):
        return {
            "trainable_params": np_, "trainable_pct": round(np_ / n_total * 100.0, 5),
            "wikitext103_ppl": summarize_seeds([r["wikitext103_ppl"] for r in runs]),
            "sva": {f"D{d}": summarize_seeds([r["sva"][f"D{d}"] for r in runs]) for d in range(6)},
            "blimp_zeroshot": {bt: summarize_seeds([r["blimp_zeroshot"][bt] for r in runs]) for bt in blimp_tasks},
            "ood_d4_ptr_s0": summarize_seeds([r["ood_d4_ptr_s0"] for r in runs]) if "ood_d4_ptr_s0" in runs[0] else None,
            "runs": runs,
        }

    out = {
        "meta": vars(args), "total_params": n_total,
        "methods": {
            "full_attn": res_full, "streaming_swa_w4": res_swa,
            "residual_mlp_adapter": agg(mlp_runs, count_params(ResidualMLPAdapter(d_llm, rank=32))),
            "kv_ptr_rbptm_h1": agg(h1_runs, ctrl_p), "kv_ptr_rbptm_h4": agg(h4_runs, ctrl_p),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved Qwen2.5-3B native-sink results to {args.out}", flush=True)


if __name__ == "__main__":
    main()
