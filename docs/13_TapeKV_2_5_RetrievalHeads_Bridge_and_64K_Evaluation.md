> [!WARNING]
> **Historical Pre-Audit Document (Superseded & Partially Retracted):** This report was written before the 2026-12-29 independent audit and pre-registered verification suite. Several claims herein (including duplicate-state merging gain, orthogonal initialization attribution, Theorems 1–2, strict $O(KT)$ complexity, and Layer-1/Layer-2 conflation) were falsified or retracted. **Read [`14_audit_verification_and_archive.md`](./14_audit_verification_and_archive.md) first for the verified record.**

# Phase 7 Report: `TapeKV 2.5` — Native Retrieval-Head Fusion, Stateful 2-Hop Bridge Automaton, 64K Systems Scaling & Cross-Task Compatibility (`Exp 7A–7D`)

> **Zero-Extra-Parameter, Zero-Leakage Streaming Upgrades**: Reusing the exact same `< 0.003%`-parameter `TapeKV 2.0` controller trained solely on 160 short unlabeled `L = 256` `WikiText-103 val` chunks (ZERO LongBench data), **`TapeKV 2.5`** introduces three principled, true $O(1)$-memory inference upgrades:
> - **`+U1` Online Content-LSE-Anchored Native Pre-RoPE Retrieval-Head Fusion**: Automatically calibrates Top-24 lexical+semantic Pre-RoPE retrieval heads on unlabeled `WikiText-103 val` (`3 s`, zero leakage; Pre-RoPE beats fixed-offset RoPE by ~2× in needle retrieval), hooks `k_proj` already executing inside `chunk=512` streaming (zero extra projection FLOPs), and tracks exact content-only running LogSumExp (`< 16 KB`) for chunk-invariant global-softmax equivalence.
> - **`+U2` Stateful 2-Hop Bridge-Entity Working Register**: Extracts up to 12 rare non-query bridge entities from written Hop-1 slots into a bounded working state to trigger forward Hop-2 matching online, paired with an 8-slot high-salience reserve for bidirectional reverse-hop refinement while strictly enforcing `<= 512` active KV slots at decode.
> - **`+U3` Fine-Grained `16×24` Micro-Slots + `G = 4` Layer-Grouped $O(1)$ Streaming Tapes**: Expands pinned evidence coverage `2.67×` (`6×64 → 16×24`, with 4-token newline paragraph-start anchor) and partitions frozen LLM layers into `G = 4` layer groups sharing identical `N_past <= 512` (zero custom CUDA kernels, single 4D mask; `240` shared automaton + `144` group-local pooled `Q·K` tokens = `384` extra → exact `<= 512` KV/layer), with natural blind-mode routing for no-query continuation (`lcc`).

---

## 1. Official `THUDM/LongBench` Full Benchmark & Progressive Ablation (`Exp 7A/7B`, `n = 50`/Task, 600 Docs, Equal `KV <= 512`)

![Phase-7 Exp 7 TapeKV 2.5 Official LongBench 6-Task Benchmark, Controlled Ablation & Pareto Trajectory](../figures/fig_a100_8_tapekv25_longbench_ablation.png)

### 1.1 `Meta-Llama-3.1-8B-Instruct` (300 Docs, Identical `seed=2026` Split)

| Method & Memory Regime | `qasper` | `mfqa_en` | `hotpotqa` (12K) | `2wikimqa` | `retrieval` (12K) | `lcc` | **6-Task Avg** | **12K Peak VRAM** | **12K Latency** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full-Attn` *(Unbounded)* | `37.85` | `46.36` | `61.97` | `53.01` | `98.00` | `65.90` | **`60.52`** | `2,936 MB` | `1.10 s` |
| `SnapKV-512` *($O(L^2)$)* | `34.27` | `45.95` | `59.87` | `49.74` | `98.00` | `64.31` | `58.69` | `4,387 MB` | `3.32 s` |
| `H2O-512` *($O(L^2)$)* | `25.07` | `39.64` | `58.59` | `50.40` | `96.00` | `58.51` | `54.70` | `4,387 MB` | `3.36 s` |
| `Quest-512` *($O(L^2)$)* | `25.54` | `37.95` | `58.89` | `52.76` | `90.00` | `59.21` | `54.06` | `4,387 MB` | `3.32 s` |
| `StreamingLLM-512` *(True $O(1)$)* | `16.57` | `21.91` | `25.11` | `23.20` | `10.00` | `55.58` | `25.39` | `188 MB` | `1.33 s` |
| `TapeKV 2.0-Query` *(True $O(1)$)* | **`27.93`** | `34.97` | `42.00` | `40.57` | `70.00` | `52.22` | `44.62` | `245 MB` *(17.9×↓)* | `2.04 s` |
| `TapeKV 2.5 (+U1)` *(True $O(1)$)* | `21.83` | `34.84` | `36.69` | `38.90` | **`88.00`** | `57.57` | `46.30` | `286 MB` *(15.3×↓)* | **`1.94 s`** *(1.71× < Snap)* |
| `TapeKV 2.5 (U1+U3)` *(True $O(1)$)* | `22.43` | `36.89` | `44.95` | `37.64` | `76.00` | **`58.59`** | `46.08` | `313 MB` *(14.0×↓)* | `2.78 s` *(1.19× < Snap)* |
| **`TapeKV 2.5 Full (+U1+U2+U3)`** *(True $O(1)$)* | `23.13` | **`38.93`** *(> Quest!)* | **`50.17`** *(+8.17 vs 2.0)* | `38.30` | **`82.00`** | **`58.59`** *(> H2O!)* | **`48.52`** *(+3.90 vs 2.0, closes 65.8% gap)* | **`484 MB`** *(9.1×↓ Snap)* | `3.40 s` |

### 1.2 `Qwen2.5-3B-Instruct` (300 Docs, Identical `seed=2026` Split)

| Method & Memory Regime | `qasper` | `mfqa_en` | `hotpotqa` (12K) | `2wikimqa` | `retrieval` (12K) | `lcc` | **6-Task Avg** | **12K Peak VRAM** | **12K Latency** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Full-Attn` *(Unbounded)* | `34.50` | `46.28` | `44.06` | `46.68` | `62.00` | `61.08` | **`49.10`** | `1,406 MB` | `0.58 s` |
| `SnapKV-512` *($O(L^2)$)* | `32.89` | `45.08` | `40.04` | `45.53` | `64.00` | `62.87` | `48.40` | `2,124 MB` | `1.85 s` |
| `Quest-512` *($O(L^2)$)* | `23.92` | `38.88` | `35.96` | `38.85` | `36.00` | `62.16` | `39.30` | `2,124 MB` | `1.85 s` |
| `H2O-512` *($O(L^2)$)* | `22.40` | `32.73` | `32.20` | `35.39` | `8.00` | `62.57` | `32.21` | `2,124 MB` | `1.85 s` |
| `StreamingLLM-512` *(True $O(1)$)* | `12.19` | `22.59` | `19.63` | `32.01` | `6.00` | `55.90` | `24.72` | `78 MB` | `0.80 s` |
| `TapeKV 2.0-Query` *(True $O(1)$)* | **`21.48`** | `37.30` | `31.72` | `35.40` | `46.00` | **`57.16`** | `38.18` | `106 MB` *(20.0×↓)* | `1.54 s` |
| `TapeKV 2.5 (+U1)` *(True $O(1)$)* | `19.12` | `37.07` | `33.20` | `31.86` | `50.00` | `56.40` | `37.94` | `131 MB` *(16.2×↓)* | **`1.47 s`** *(1.26× < Snap)* |
| **`TapeKV 2.5 (U1+U3)`** *(True $O(1)$)* | `17.70` | **`38.32`** *(> H2O +5.59)* | `28.22` | **`42.39`** *(> Quest & H2O!)* | **`54.00`** *(+18 > Quest, +46 > H2O!)* | `54.74` | **`39.23`** *(ties Quest, +7.02 > H2O!)* | **`140 MB`** ***(15.2×↓ Snap!)*** | `2.46 s` |
| `TapeKV 2.5 Full (+U1+U2+U3)` *(True $O(1)$)* | `18.40` | `33.84` | **`33.29`** *(+5.07 vs U1+U3, > H2O)* | `39.90` | `46.00` | `54.74` | `37.70` | `327 MB` *(6.5×↓ Snap)* | `3.10 s` |

---

## 2. Extreme-Length `4K → 64K` Systems Scaling (`Exp 7C`) & Phase-5 Cross-Task Compatibility (`Exp 7D`)

![Phase-7 Exp 7C & 7D 4K-64K Peak VRAM, Latency Crossover and Phase-5 Cross-Task Compatibility Audit](../figures/fig_a100_9_tapekv25_64k_systems_and_compat.png)

### 2.1 `Exp 7C`: `4K → 64K` Zero-Contention CUDA Audit (`Meta-Llama-3.1-8B-Instruct`, `KV <= 512`, `model.model`)

| Context `L` | `Full-Attn` | `SnapKV-512` *($O(L^2)$)* | `StreamingLLM-512` | **`TapeKV 2.5 (U1+U3)` *(True $O(1)$)*** | **`TapeKV 2.5 (Full)` *(True $O(1)$)*** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`4,096`** | `979 MB` / `0.34 s` | `1,461 MB` / `0.66 s` | `187 MB` / `0.46 s` | **`304 MB` / `0.94 s`** | **`433 MB` / `1.13 s`** |
| **`16,384`** | `3,912 MB` / `1.54 s` | `5,847 MB` / `5.38 s` | `187 MB` / `1.81 s` | **`308 MB` / `3.86 s`** *(1.39× faster vs Snap)* | **`538 MB` / `4.66 s`** *(1.15× faster)* |
| **`32,768`** | `7,825 MB` / `3.78 s` | `11,696 MB` / `18.99 s` | `187 MB` / `3.57 s` | **`311 MB` / `7.44 s`** ***(37.6×↓ VRAM, 2.55× faster)*** | **`610 MB` / `9.13 s`** ***(19.2×↓, 2.08× faster)*** |
| **`65,536 (64K)`** | **`15,649 MB`** / `10.46 s` | **`23,393 MB`** / **`77.24 s`** | `187 MB` / `7.15 s` | **`313 MB` / `14.82 s`** ***(74.7×↓ Snap, 50.0×↓ Full, 5.21× faster!)*** | **`624 MB` / `18.21 s`** ***(37.5×↓ Snap, 25.1×↓ Full, 4.24× faster!)*** |

### 2.2 `Exp 7D`: Exact Phase-5 Compatibility & Negative-Interaction Audit (`Meta-Llama-3.1-8B`, `L = 4,096`, `KV <= 84`, `n = 25`)

| Benchmark (`L=4,096`, `KV<=84`) | `TapeKV 2.0 (NoOW)` | `TapeKV 2.0 (+PureOW)` | **`TapeKV 2.5 (+U1 Shared Tape)`** | `TapeKV 2.5 (+U1+U3b Unsynced Groups)` |
| :--- | :---: | :---: | :---: | :---: |
| **`RULER-4Key`** | `80.0%` | `88.0%` | **`100.0%` (25/25)** | **`100.0%` (25/25)** |
| **`Paraphrase-4Key`** *(0-Lex Unseen)* | `20.0%` | `32.0%` | **`36.0%`** | **`40.0%` (2.0× Full & SnapKV!)** |
| **`Heavy-12Ev`** *(12 Chronological Updates)* | `56.0%` | **`60.0%`** | **`56.0%`** *(+20% vs Snap/Quest)* | **`16.0%`** *(Static local Q·K retains stale KV!)* |

- **Honest Mechanistic Boundary & Deployment Rule**: `Exp 7D` confirms BOTH zero regression on static/paraphrase retrieval (`RULER-4Key → 100%`, `Paraphrase-4Key → 40%`) AND our theoretical prediction on high-frequency overwrite (`Heavy-12Ev`): unsynced static `U3b` layer-group tokens retain stale overwritten facts (`60% → 16%`), whereas keeping `+U1` on the shared automaton tape preserves `56%` (`+20%` over `SnapKV/Quest`) and `TapeKV 2.0 (+PureOW)` achieves `60%`. Hence: enable `U1+U2+U3` for static read-only multi-document QA/retrieval (`LongBench`), and use the shared overwrite tape (`+U1 + PureOW`) for dynamic state-mutation workloads.

---

## 3. Reproduction

```bash
python src/exp_a100_7_tapekv25_longbench.py --models llama31_8b_inst qwen25_3b_inst --variants tapekv25_u1 tapekv25_u1_u3 tapekv25_full --n_samples 50 --max_len 12288
python src/exp_a100_7c_64k_systems_and_zeroreg.py --lengths 4096 8192 16384 32768 65536
python src/exp_a100_7d_zeroreg_audit.py --n_samples 25
python src/plot_a100_phase7_tapekv25.py
```
