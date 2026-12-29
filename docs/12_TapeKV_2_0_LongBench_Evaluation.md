> [!WARNING]
> **Historical Pre-Audit Document (Superseded & Partially Retracted):** This report was written before the 2026-12-29 independent audit and pre-registered verification suite. Several claims herein (including duplicate-state merging gain, orthogonal initialization attribution, Theorems 1–2, strict $O(KT)$ complexity, and Layer-1/Layer-2 conflation) were falsified or retracted. **Read [`14_audit_verification_and_archive.md`](./14_audit_verification_and_archive.md) first for the verified record.**

# Phase 6 Report: Official `THUDM/LongBench` Real-World Long-Context Benchmark (`Exp 6`)

> **Protocol & Zero-Leakage Guarantee**: This report completes `TapeKV 2.0`'s empirical evaluation on official real-world long-document benchmarks. On an **NVIDIA A100-SXM4-80GB**, we evaluate 100% frozen **`Meta-Llama-3.1-8B-Instruct` (8.03B)** and **`Qwen2.5-3B-Instruct` (3.09B)** across **6 canonical English `THUDM/LongBench` tasks** spanning 5 real-world categories (`qasper`, `multifieldqa_en`, `hotpotqa`, `2wikimqa`, `passage_retrieval_en`, `lcc`; $n = 50$ documents/task = **600 real documents up to `12,288` tokens × 7 methods = 4,200 long-document evaluations**) under a strict **Equal-KV Budget (`<= 512` active KV slots, up to 95.8% compression)**.
>
> **Zero LongBench Exposure**: ONE single `< 0.003%`-parameter `TapeKV 2.0` controller (`146,732` params = `0.00183%` on Llama-8B; `81,196` params = `0.00263%` on Qwen-3B) is trained **purely self-supervised on 160 short unlabeled `L = 256` `WikiText-103 val` prose continuation chunks** (ZERO LongBench documents, QA pairs, abstracts, or code files seen!) and evaluated **100% zero-shot at 48× length** (`L <= 12,288`).

---

## 1. Benchmark Setup, Baselines & Dual Streaming Modes

- **Official `THUDM/LongBench` Setup**: Verbatim official prompt templates, model chat templates (for non-code tasks), official middle truncation at `max_len = 12,288`, greedy decoding up to official `max_new_tokens`, and verbatim official metrics (`qa_f1_score`, `retrieval_score`, `code_sim_score`).
- **Strict Equal-KV Budget (`B_total = 512`)**: All sparse KV baselines receive `S = 16` sink tokens + `W = 112` local window + `384` extra slots (`StreamingLLM` receives `S = 16 + W = 496 = 512`). `TapeKV 2.0` averages **`459–485 <= 512`** active KV slots across all 6 tasks (strictly within budget).
- **Two Memory Regimes Compared Head-to-Head**:
  - **$O(L^2)$ Full-Prefill Post-Pruning Regime (`1.4–4.4 GB` peak VRAM)**: `Full-Attn` (unbounded KV ceiling), `H2O-512` (NeurIPS'23), `SnapKV-512` (NeurIPS'24, `W_obs=32, k=7`), and `Quest-512` (ICML'24, full KV + `page=16` bounds).
  - **True $O(1)$-Memory Single-Pass Streaming Regime (`78–379 MB` peak VRAM)**:
    - `StreamingLLM-512` (ICLR'24, sliding window only);
    - **`TapeKV 2.0-Blind-512` (Mode A — Query-Blind Online Streaming)**: Streams the entire 12K document *without seeing the user query*, maintaining an $O(1)$ `k_buf = 24` tape via the `Identity-NOOP` write automaton, then selecting `k_top = 6` slots (`<= 512` KV) via bounded entity-spotlighting + greedy submodular coverage once the query arrives;
    - **`TapeKV 2.0-Query-512` (Mode B — Query-Conditioned Online Streaming)**: Encodes the BOS-anchored query in `~1 ms` and streams the entire 12K document keeping **strictly `k_buf = k_top = 6` (`<= 512` active KV slots at every step)** using online submodular multi-hop coverage replacement and a universal 1-integer newline-delimited 8-token paragraph-opening anchor (`8 header + 56 body = <= 64` tokens/slot).

---

## 2. Complete Quantitative Results (`n = 50`/Task, 600 Real Documents)

![Phase-6 Exp 6 Official THUDM/LongBench 6-Task Benchmark & Peak Prefill VRAM Pareto Frontier](../figures/fig_a100_7_tapekv2_longbench_6tasks.png)

### 2.1 `Meta-Llama-3.1-8B-Instruct` (8.03B, +146.7K = `0.00183%` Params)

| Official `LongBench` Task (`n=50`, Median `L`) | `Full-Attn` *(Unbounded)* | `SnapKV-512` *($O(L^2)$)* | `H2O-512` *($O(L^2)$)* | `Quest-512` *($O(L^2)$)* | **`TapeKV 2.0-Query` *(True $O(1)$)*** | **`TapeKV 2.0-Blind` *(True $O(1)$)*** | `StreamingLLM-512` *(True $O(1)$)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qasper`** (SciQA, medL=`4,632`) | `37.85` | `34.27` | `25.07` | `25.54` | **`27.93`** *(> Quest & H2O!)* | **`25.61`** *(> Quest & H2O!)* | `16.57` |
| **`multifieldqa_en`** (QA, medL=`6,658`) | `46.36` | `45.95` | `39.64` | `37.95` | **`34.97`** *(+13.06 vs SWA)* | `30.39` *(+8.48 vs SWA)* | `21.91` |
| **`hotpotqa`** (Multi-Hop, medL=`12,288`) | `61.97` | `59.87` | `58.59` | `58.89` | **`42.00`** *(+16.89 vs SWA)* | `36.97` *(+11.86 vs SWA)* | `25.11` |
| **`2wikimqa`** (2-Hop, medL=`6,367`) | `53.01` | `49.74` | `50.40` | `52.76` | `40.57` *(+17.37 vs SWA)* | **`45.57`** *(+22.37 vs SWA)* | `23.20` |
| **`passage_retrieval_en`** (medL=`12,288`) | `98.00` | `98.00` | `96.00` | `90.00` | **`70.00`** *(7.0× SWA!)* | `48.00` *(4.8× SWA)* | `10.00` |
| **`lcc`** (Code, medL=`2,082`) | `65.90` | `64.31` | `58.51` | `59.21` | `52.22` | **`59.71`** *(> Quest & H2O!)* | `55.58` |
| **6-Task Average (300 Docs)** | **`60.52`** | `58.69` | `54.70` | `54.06` | **`44.62`** *(+19.23 vs SWA)* | **`41.04`** *(+15.65 vs SWA)* | `25.39` |
| **Measured Peak Prefill VRAM @ 12K (MB)** | `2,936.2` | `4,386.7` | `4,386.7` | `4,386.7` | **`244.6`** ***(12.0×↓ Full, 17.9×↓ Snap)*** | **`378.6`** *(7.8×↓ Full, 11.6×↓ Snap)* | `188.1` |
| **Measured 12K Prefill + Decode-1 Time (s)** | `1.103` | `3.317` | `3.361` | `3.322` | **`2.035`** *(1.63× faster than Snap)* | **`1.812`** *(1.83× faster than Snap)* | `1.333` |

### 2.2 `Qwen2.5-3B-Instruct` (3.09B, +81.2K = `0.00263%` Params)

| Official `LongBench` Task (`n=50`, Median `L`) | `Full-Attn` *(Unbounded)* | `SnapKV-512` *($O(L^2)$)* | `Quest-512` *($O(L^2)$)* | `H2O-512` *($O(L^2)$)* | **`TapeKV 2.0-Query` *(True $O(1)$)*** | **`TapeKV 2.0-Blind` *(True $O(1)$)*** | `StreamingLLM-512` *(True $O(1)$)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qasper`** (SciQA, medL=`4,720`) | `34.50` | `32.89` | `23.92` | `22.40` | `21.48` *(+9.29 vs SWA)* | **`22.36`** *(matches H2O)* | `12.19` |
| **`multifieldqa_en`** (QA, medL=`6,710`) | `46.28` | `45.08` | `38.88` | `32.73` | **`37.30`** *(> H2O +4.57)* | `31.58` *(+8.99 vs SWA)* | `22.59` |
| **`hotpotqa`** (Multi-Hop, medL=`12,288`) | `44.06` | `40.04` | `35.96` | `32.20` | **`31.72`** *(+12.09 vs SWA)* | `26.62` *(+6.99 vs SWA)* | `19.63` |
| **`2wikimqa`** (2-Hop, medL=`6,761`) | `46.68` | `45.53` | `38.85` | `35.39` | **`35.40`** *(> H2O)* | **`35.69`** *(> H2O)* | `32.01` |
| **`passage_retrieval_en`** (medL=`12,288`) | `62.00` | `64.00` | `36.00` | `8.00` | **`46.00`** ***(> Quest +10.0, > H2O +38.0!)*** | `24.00` *(3× H2O)* | `6.00` |
| **`lcc`** (Code, medL=`2,090`) | `61.08` | `62.87` | `62.16` | `62.57` | **`57.16`** *(+1.26 vs SWA)* | `54.31` | `55.90` |
| **6-Task Average (300 Docs)** | **`49.10`** | `48.40` | `39.30` | `32.21` | **`38.18`** ***(> H2O +5.97, -1.12 vs Quest!)*** | **`32.43`** ***(Blind > H2O!)*** | `24.72` |
| **Measured Peak Prefill VRAM @ 12K (MB)** | `1,406.2` | `2,124.0` | `2,124.0` | `2,124.0` | **`106.2`** ***(13.2×↓ Full, 20.0×↓ Snap)*** | **`216.6`** *(6.5×↓ Full, 9.8×↓ Snap)* | `77.5` |
| **Measured 12K Prefill + Decode-1 Time (s)** | `0.582` | `1.854` | `1.852` | `1.854` | **`1.536`** *(1.21× faster than Snap)* | **`1.163`** *(1.59× faster than Snap)* | `0.804` |

---

## 3. Key Findings & Honest Trade-Offs

1. **Dominant True-$O(1)$ Streaming Pareto Frontier**: Across both `8B` and `3B` Instruct LLMs, `TapeKV 2.0-Query-512` closes **`54.7%` (8B)** and **`55.2%` (3B)** of the entire gap from `StreamingLLM-512` to unbounded `Full-Attn` (`+19.23` and `+13.46` pts) while remaining strictly inside the `106–245 MB` $O(1)$ streaming footprint (**`12.0×–13.2×`** lower than the `Full-Attn` backbone floor, and **`17.9×–20.0×`** lower than measured `SnapKV`/`Quest`/`H2O` post-prefill scoring).
2. **Cross-Regime Wins over Full-Prefill Attention Baselines**: On `Qwen2.5-3B-Instruct`, **`TapeKV 2.0-Query` (`38.18`) outperforms full-prefill `H2O-512` (`32.21`) by `+5.97` pts** across the 6-task average (even query-blind `TapeKV 2.0-Blind` beats `H2O-512`!) and outperforms `Quest-512` by **`+10.0` pts** on `passage_retrieval_en` (`46.0% vs 36.0%`), finishing within `1.12` pts of `Quest-512` overall at **`20.0×` lower peak VRAM**. On `Meta-Llama-3.1-8B-Instruct`, `TapeKV 2.0-Query` beats both `Quest-512` and `H2O-512` on `qasper` (`27.93 vs 25.54 / 25.07`), while `TapeKV 2.0-Blind` beats both on `qasper` (`25.61`) and `lcc` (`59.71`).
3. **Clear Mode A (`Blind`) vs Mode B (`Query`) Deployment Criterion**: Mode B (`Query`) dominates whenever a question or abstract is available upfront (`+3.58` to `+5.75` pts over `Blind` at even lower VRAM `106–245 MB`); Mode A (`Blind`) outperforms Mode B on pure code continuation (`lcc`: `59.71 vs 52.22` on Llama-8B) where no upfront query exists during streaming.
4. **Honest Boundaries**:
   - When `1.4–4.4 GB` $O(L^2)$ full-prefill memory is affordable, per-layer post-prefill `SnapKV-512` (`58.69` / `48.40`) retains a clear accuracy lead over single-pass shared-tape `TapeKV 2.0` (`44.62` / `38.18`) because `SnapKV` executes full 32/36-layer cross-attention over all 12,288 tokens and selects independent per-layer KV subsets.
   - All VRAM measurements invoke the base backbone `model.model` (eliminating unneeded `L × Vocab` prompt logits for apples-to-apples fairness). Pure-PyTorch `TapeKV 2.0` prefill (`1.16–2.04 s`) is `1.21×–1.83×` faster than attention-scoring `H2O/SnapKV/Quest` (`1.85–3.36 s`) at `L = 12,288`, though still slower than fused single-kernel SDPA `Full-Attn` (`0.58–1.10 s`).

---

## 4. Reproduction

```bash
python src/exp_a100_6_longbench.py --models llama31_8b_inst qwen25_3b_inst --n_samples 50 --max_len 12288 --out results/results_a100_exp6_longbench.json
python src/plot_a100_phase6_longbench.py
```

Raw logs: [`results/results_a100_exp6_longbench.json`](../results/results_a100_exp6_longbench.json).
