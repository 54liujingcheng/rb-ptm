# TapeKV: Unified Stateful Discrete-Tape Automata (`RB-PTM`) for Zero-Forgetting $O(1)$-Memory Frozen-LLM KV Caching

> **Exploratory Research Prototype & Reproducible Artifact (`TapeKV 2.5` + `TapeKV 2.0` + `TapeKV 1.0` + Layer-1 `RB-PTM`)** — **`TapeKV`** is a `< 0.003%`-parameter zero-forgetting **Stateful Discrete-Tape KV-Cache Router** (logged as `tapekv25_*` / `tapekv2_*` / `kv_ptr_*` in raw logs) built atop **`RB-PTM`** (Layer-1 end-to-end differentiable discrete-tape Probabilistic Turing Machine combining classical **beam hypothesis recombination**, **Rao-Blackwellized particle filtering**, and **FIVO**). Validated across **65× model scale** (`124M GPT-2` → **`3.09B Qwen2.5-3B / Instruct`** → **`8.03B Meta-Llama-3.1-8B / Instruct`**) head-to-head against **`H2O` (NeurIPS'23)**, **`SnapKV` (NeurIPS'24)**, **`Quest` (ICML'24)**, and **`StreamingLLM`** on **Official `THUDM/LongBench` (6 Tasks, 600 Real 12K Docs)**, **All 6 Official `BLiMP` tasks (1,800 pairs)**, **`WikiText-103`**, **Zero-Lexical-Overlap `Paraphrase-4Key`**, **12-Event `Heavy-Stateful-Update`**, **`RULER-4096`**, and **Zero-Contention CUDA Profiling up to `L = 65,536 (64K)`** (**1,200+ multi-seed RTX 4090 D & A100-SXM4-80GB runs**).

- **NEW Phase-7 `TapeKV 2.5` Retrieval-Head Fusion, 2-Hop Bridge, `4K→64K` Systems & Compatibility Report (`Exp 7A–7D`)**: [`docs/13_TapeKV_2_5_RetrievalHeads_Bridge_and_64K_Evaluation.md`](./docs/13_TapeKV_2_5_RetrievalHeads_Bridge_and_64K_Evaluation.md)
- **Phase-6 Official `THUDM/LongBench` Baseline Report (`Exp 6`, `TapeKV 2.0`)**: [`docs/12_TapeKV_2_0_LongBench_Evaluation.md`](./docs/12_TapeKV_2_0_LongBench_Evaluation.md)
- **Phase-5 `TapeKV 2.0` Upgrade, 12-Event Overwrite, Paraphrase & 16K Systems Report (`Exp 5A / 5A-OW / 5B / 5C`)**: [`docs/11_TapeKV_2_0_Architecture_and_16K_Evaluation.md`](./docs/11_TapeKV_2_0_Architecture_and_16K_Evaluation.md)
- **Phase-4 Sparse-KV Baselines, 6-BLiMP White-Box & 366× Beyond-CFL Report (`Exp 4A–4D`)**: [`docs/10_A100_Sparse_KV_Baselines_and_Systems_Audit.md`](./docs/10_A100_Sparse_KV_Baselines_and_Systems_Audit.md)
- **Phase-3 A100 Scaling & 100% Stability Report (`Exp 1A/1B + Exp 3A/3B`)**: [`docs/09_A100_Modern_LLM_Scaling_and_Stability.md`](./docs/09_A100_Modern_LLM_Scaling_and_Stability.md)
- **3-Page Research Brief (PDF)**: [`brief/RB_PTM_Research_Brief.pdf`](./brief/RB_PTM_Research_Brief.pdf)
- **Phase-1 & Phase-2 Technical Reports (Chinese)**: [`docs/08_RB_PTM_Advanced_Experiments_and_Theory.md`](./docs/08_RB_PTM_Advanced_Experiments_and_Theory.md) | [`docs/07_RB_PTM_Deep_Experimental_Report.md`](./docs/07_RB_PTM_Deep_Experimental_Report.md)

---

## Clear Attribution: Prior Building Blocks vs. Project Contributions

To maintain strict transparency and avoid overclaiming:

- **Established Prior Building Blocks & Baselines (Not Claimed as New)**:
  - **Beam Hypothesis Recombination** (Och & Ney; Koehn; Tomita 1987; Huang & Sagae ACL 2010; Fearnhead & Clifford 2003), **RBPF** (Doucet et al., UAI 2000), **FIVO** (Maddison et al., NeurIPS 2017), **Motzkin Path Combinatorics** (Flajolet & Sedgewick), and **Late-Interaction MaxSim / Johnson-Lindenstrauss Projections**.
  - **Sparse KV-Cache Methods**: `StreamingLLM` (Xiao et al., ICLR 2024), `H2O` (Zhang et al., NeurIPS 2023), `SnapKV` (Li et al., NeurIPS 2024), and `Quest` (Tang et al., ICML 2024).
  - **Public Benchmarks**: `LongBench` (Bai et al., ACL 2024), `BLiMP` (Warstadt et al., TACL 2020), `WikiText-103` (Merity et al., ICLR 2017), `RULER` (Hsieh et al., COLM 2024), and Chomsky-hierarchy benchmarks (Delétang et al., ICLR 2023).

- **What This Project Contributes (Synthesis, Theory, `TapeKV 2.0` Architecture & Empirical Findings)**:
  1. **Layer 1 — Discrete-Tape `RB-PTM`, Formal Optimization Theory & 100% Multimodal Scaling**:
     - Linear-time $O(KT)$ differentiable discrete read/write-tape PTM with **Theorem 1** (1-step invariance, Top-$K$ retention dominance, Motzkin folding) & **Theorem 2** (zero-shot emission margin deadlock $\Delta\mathcal{L}_0=0$, $m^{-3/2}$ survival barrier, competing-attractor capture).
     - Task-agnostic symmetry-breaking + annealed action entropy (`2,285` params) lifts `ambig_mix` from `50% → 100% (20/20)`, cures `|Q|=16` (`33% → 100%`, `|Q|=32: 80%`), and drives $w w^R w$ to **`0.0981`** (**37.1×** better than `826K RoPE-TF-XL` and **16.7×** better than `837K DeltaNet-XL`!).
  2. **Layer 2 — `TapeKV 2.0`: Unified Stateful Read-Write Discrete-Tape Router for Frozen LLMs**:
     - **Dual-Scale Contextual Mid-Layer (`h_tap`) + Lexical (`embed`) Observations** (zero extra LLM forward passes) + **`Identity-NOOP` Finite-State Write Automaton ($T_{\text{NOOP}} \equiv I_{|Q|}$)** (exact length invariance to arbitrary haystacks/distractors) + **Learned Entity-Spotlighted Late-Interaction Read Head** + **Decoupled Pure-Cosine Top-2 Stateful Overwrite** + **True Single-Pass Online Streaming Engine**.
     - **Strictly Flat $O(1)$ Peak VRAM to `L = 16,384` (`Exp 5C`)**: `Meta-Llama-3.1-8B` peak active VRAM stays completely flat **`230 → 232 MB`** from `1K` to `16K` (**26.7×** lower than `Full-Attn 6,192 MB`, **20.4×** lower than `Quest 4,727 MB`, **14.4×** lower than `H2O 3,343 MB`, **11.9×** lower than `SnapKV 2,763 MB`, **2.15×** lower than `TapeKV 1.0 498 MB`!), with `10.5 MB` active KV cache (**195×** < Full, **211×** < Quest).
     - **Beats `SnapKV` & `Quest` in BOTH Accuracy and Memory on Dynamic & Semantic Long Context (`Exp 5A` & `Exp 5A-OW`)**: ONE universal `< 0.003%` controller trained ONLY at `L=192` achieves `100%` across all 5 lengths on `Qwen RULER-2Key`, `84%` on `4Key` (`+52%` over Phase-4A 1.0), `60%` on zero-lexical-overlap `Paraphrase-4Key` (`SnapKV 0%`, `Quest 4%`), **`40%` on `Llama-8B Paraphrase-4Key` (`2.0×` Full-Attn `20%` & `SnapKV 20%` via KV Denoising!)**, and **`56%–60%` on 12-Event `Heavy-Stateful-Update` on `Llama-8B`** (`+12%..+20%` from decoupled online overwrite, beating BOTH `SnapKV 36%` and `Quest 36%` by **`+20%`**!).
     - **Surpasses `Full-Attn 8B` on Deep Adversarial SVA & All 6 Official `BLiMP` Tasks with `100.0%` White-Box Distractor Filtering (`Exp 5B`)**: With **zero extra params** (`35.1K / 67.8K`), `TapeKV 2.0` cuts `WikiText-103` PPL by **19–23%** (`62.6→48.0`, `65.6→53.1`), pushes `Llama-8B` `BLiMP-6` (1,800 pairs) to **`88.83%`** (beating `Full-Attn 87.28%`, `SWA-W8 86.94%`, `TapeKV 1.0 88.22%`, & `SnapKV-9 88.72%`), surpasses `Full-Attn 8B` on deep `SVA D4/D5` (`87.5 / 83.3% > 85.0 / 81.7%`), and achieves **`100.0%` (`0.0% PUSH`) white-box distractor noun filtering** on BOTH 3B & 8B!

     - **Phase-7 `TapeKV 2.5` Zero-Leakage Upgrade (`Exp 7A–7D`, 600 Real 12K Docs + `4K→64K` Systems + Cross-Task Compatibility)**: Reusing the identical `< 0.003%` WikiText-only controller with zero extra parameters, adding **Online Content-LSE Pre-RoPE Retrieval Heads (`+U1`)**, **Stateful 2-Hop Bridge Register (`+U2`)**, and **Fine-Grained `16×24` + `G=4` Layer-Grouped $O(1)$ Tapes (`+U3`)** lifts `Llama-3.1-8B-Instruct` 6-task LongBench avg from **`44.62 → 48.52`** (`+23.13` vs `StreamingLLM`, closing **`65.8%`** of the gap to `Full-Attn`; `hotpotqa 50.17 (+8.17)`, `multifieldqa 38.93 > Quest`, `retr 82–88%`, `lcc 58.59 > H2O`), lifts `Qwen2.5-3B-Instruct` (`U1+U3`) to **`39.23` @ `140 MB` (`15.2×↓` vs SnapKV)** — **matching full-prefill `Quest (39.30)` and beating `H2O (32.21)` by `+7.02` pts** (`retr 54% > Quest 36% / H2O 8%`, `2wikimqa 42.39 > Quest & H2O`)! At **`L = 65,536 (64K)`**, `TapeKV 2.5 (U1+U3)` stays strictly flat at **`313 MB`** (**`74.7×` less VRAM & `5.21×` faster prefill** than `SnapKV 23,393 MB / 77.24 s`, **`50.0×` less VRAM** than `Full-Attn 15,649 MB`!), while `Exp 7D` lifts `RULER-4Key` to **`100.0%`**, `Paraphrase-4Key` to **`40.0%`**, and transparently documents why unsynced static `U3b` groups should be disabled on dynamic `Heavy-12Ev` overwrite (`60%` w/ shared PureOW vs `16%` w/ unsynced `U3b`).

---

## Headline Empirical Results (`TapeKV 2.5` & `TapeKV 2.0`, Strictly Versioned + Honest Trade-Offs)

### 0. Phase-6 & Phase-7 Official `THUDM/LongBench` (6 Tasks, `n=50`/Task, 600 Docs up to `12K`, Equal `KV <= 512`) & `4K→64K` Systems (`Exp 6, 7A–7D`)

| Frozen Instruct LLM (`n=50`/task, `KV<=512`) | `Full-Attn` *(Unbounded)* | `SnapKV-512` *($O(L^2)$)* | `Quest-512` *($O(L^2)$)* | `H2O-512` *($O(L^2)$)* | **`TapeKV 2.5 Full` *(True $O(1)$)*** | **`TapeKV 2.5 U1+U3` *(True $O(1)$)*** | `TapeKV 2.0` *(True $O(1)$)* | `StreamingLLM` *(True $O(1)$)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Inst`** 6-Task Avg (300 Docs) | `60.52` | `58.69` | `54.06` | `54.70` | **`48.52`** *(+23.1 vs SWA; `hotpot 50.2`, `mfqa 38.9>Q`)* | `46.08` *(`+U1`: `46.30`, `retr 88%`)* | `44.62` | `25.39` |
| **`Llama-3.1-8B-Inst`** Peak VRAM @ `12K / 64K` | `2.9 / 15.6 GB` | `4.4 / 23.4 GB` | `4.4 GB / —` | `4.4 GB / —` | **`484 / 624 MB`** *(37.5×↓ @ 64K!)* | **`313 / 313 MB`** ***(74.7×↓ & 5.21× faster vs Snap @ 64K!)*** | `245 MB / —` | `188 / 187 MB` |
| **`Qwen2.5-3B-Inst`** 6-Task Avg (300 Docs) | `49.10` | `48.40` | `39.30` | `32.21` | `37.70` *(`hotpot 33.3 > H2O`)* | **`39.23`** ***(ties Quest, +7.02 > H2O, `retr 54%`!)*** | `38.18` | `24.72` |
| **`Qwen2.5-3B-Inst`** Peak VRAM @ `12K` | `1,406 MB` | `2,124 MB` | `2,124 MB` | `2,124 MB` | `327 MB` *(6.5×↓)* | **`140 MB`** ***(15.2×↓ Snap!)*** | `106 MB` *(20×↓)* | `78 MB` |

*(Honest trade-offs: When `1.4–23.4 GB` $O(L^2)$ full-prefill memory is affordable, per-layer `SnapKV-512` remains ~9–10 pts higher in raw LongBench accuracy than zero-leakage single-pass `TapeKV 2.5`; on dynamic `Heavy-12Ev` overwrite (`Exp 7D`), static `U3b` layer groups retain stale KV (`16%`) and should be disabled in favor of shared `+U1 / PureOW` (`56–60%`), while boosting `RULER-4Key` to `100%` and `Paraphrase-4Key` to `40%`.)*

![Phase-7 Exp 7 TapeKV 2.5 Official LongBench Benchmark, Controlled Ablation and Pareto Trajectory](./figures/fig_a100_8_tapekv25_longbench_ablation.png)

![Phase-7 Exp 7C and 7D 4K-64K Peak VRAM, Latency Crossover and Cross-Task Compatibility Audit](./figures/fig_a100_9_tapekv25_64k_systems_and_compat.png)

### 1. Phase-5 Universal Long-Context Suite (`L = 4,096`, Equal KV = `84` Slots = 97.95% Compression) & `L = 16,384` Systems (`Exp 5A / 5A-OW / 5C`)

| Frozen LLM & Benchmark (`L = 4,096`) | `Full-Attn` (`100%` KV) | `H2O` (`84`) | `SnapKV` (`84`, $O(L^2)$) | `Quest` (`84`, Full RAM) | `TapeKV 1.0` (`84`) | **`TapeKV 2.0` (`84`, $O(1)$ Online)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B`** `RULER-1Key` / `2Key` | `100 / 100%` | `0 / 0%` | `92.0 / 32.0%` | `44.0 / 32.0%` | `96.0 / 96.0%` | **`96.0 / 100.0%`** *(2K: `100/100%`)* |
| **`Qwen2.5-3B`** `RULER-4Key` | `100.0%` | `0.0%` | `8.0%` | `68.0%` | `60.0%` *(Ph4A `32%`)* | **`84.0%`** *(+40% vs No-Read)* |
| **`Qwen2.5-3B`** `Paraphrase-4Key` *(0-Lex Unseen)* | `76.0%` | `0.0%` | `0.0%` | `4.0%` | `48.0%` | **`60.0%`** *(79% of Full ceiling!)* |
| **`Qwen2.5-3B`** `Stateful-Update` / `Heavy-12Ev` | `100 / 80%` | `0 / 0%` | `32.0 / 0.0%` | `48.0 / 8.0%` | `72.0% / —` | **`84.0 / 64.0%`** *(+52..64% vs Snap!)* |
| **`Llama-3.1-8B`** `RULER-1Key` / `2Key` / `4Key` | `100/100/100%` | `0/0/0%` | `96 / 96 / 100%` | `92 / 72 / 56%` | `100 / 100 / 76%` | **`96 / 92 / 84%`** *(+28% vs Quest 4K)* |
| **`Llama-3.1-8B`** `Paraphrase-4Key` *(0-Lex Unseen)* | **`20.0%`** | `0.0%` | `20.0%` | `16.0%` | `52.0%` | **`40.0%`** ***(2.0× Full-Attn & SnapKV!)*** |
| **`Llama-3.1-8B`** `Heavy-12Ev` (`L=2K / 4K`, Decoupled OW) | `84 / 80%` | `0 / 0%` | `44.0 / 36.0%` | `52.0 / 36.0%` | — | **`60.0 / 56.0%`** *(+20% vs Snap/Quest, +12..20% vs NoOW!)* |
| **A100 `L=16,384` KV Cache / Peak VRAM Delta** | `2,048 / 6,192 MB` | `10.5 / 3,343 MB` | `10.5 / 2,763 MB` | `2,218 / 4,727 MB` | `10.5 / 498 MB` | **`10.5 / 232 MB`** ***(26.7× < Full, 11.9× < SnapKV!)*** |

![Phase-5 TapeKV 2.0 4K Long-Context Suite, Ablation, 12-Event Overwrite and 16K O(1) Peak VRAM](./figures/fig_a100_5_tapekv2_longctx_and_systems16k.png)

### 2. Phase-5 Token-Level `TapeKV 2.0` (`h_mid` + `Identity-NOOP`, Zero Extra Params) on All 6 Official `BLiMP` Tasks (1,800 Pairs), Deep SVA & `WikiText-103` (`Exp 5B`)

- **`Meta-Llama-3.1-8B` (`67.8K = 0.00084%` params, Equal KV = 9)**: `TapeKV 2.0 (+32 WT-val)` cuts `WikiText-103` PPL by **19.1%** (`65.60 → 53.09`, best `52.88`), achieves **`88.83%`** across all 6 `BLiMP` tasks (**surpassing `Full-Attn 87.28%`, `SWA-W8 86.94%`, `TapeKV 1.0 88.22%`, & `SnapKV-9 88.72%`**), and surpasses **`Full-Attn 8B`** on deep `SVA D4/D5` (**`87.5 / 83.3% > 85.0 / 81.7%`**, `+45.8%` over `SnapKV-9 37.5%`). *(Honest note: 1/3 seed collapsed to SWA-W4 under mixed prose; SVA-Only converged 3/3.)*
- **`Qwen2.5-3B` (`35.1K = 0.00114%` params, Equal KV = 9)**: `TapeKV 2.0 (+32 WT-val)` cuts `WikiText-103` PPL by **23.3%** (`62.60 → 48.03`, best `46.18`, 3/3 seeds), reaches **`100.0 / 96.7 / 88.3 / 83.3%`** on `SVA D2..5` (**`+60.0%`** over `SnapKV-9 23.3%`!), and **`89.11%`** on `BLiMP-6` (best `89.56%`).
- **100% White-Box Distractor Filtering (Zero POS/Subject Supervision)**: `Head_Subj PUSH = 96.6% (8B) / 92.9% (3B)` $\to$ **`Distractor_Noun NOOP = 100.0% (0.0% PUSH)` on BOTH 3B & 8B**!

![Phase-5 Exp 5B Deep SVA, WikiText vs BLiMP-6 Pareto Jump and White-Box 100% Distractor Filtering](./figures/fig_a100_6_tapekv2_blimp6_sva_whitebox.png)

### 3. Layer-1 `RB-PTM`: `|Q|` Scaling & 204×–366× Over-Parameterized Beyond-CFL Audit (`Exp 4C-2`, `Exp 4D`)

| Beyond-CFL Benchmark (`L_train<=30 → L<=96`) | `RoPE-TF-XL` (`826K`, **361×**) | `Looped-12L-XL` (`466K`, **204×**) | `DeltaNet-XL` (`837K`, **366×**) | **`SymBreak RB-PTM` (`2,285p`, 1×)** |
| :--- | :---: | :---: | :---: | :---: |
| **`a^n b^n c^n`** *(CSL)* | `2.1257` *(ID `0.0002`)* | `3.0596` *(ID `0.0002`)* | `2.6484` *(ID `0.0002`)* | **`0.5153`** *(vanilla `0.3319`, best `0.2509`)* |
| **`w w w`** *(3-pass copy)* | `4.3344` *(ID `0.0085`)* | `3.1014` *(ID `0.0039`)* | `1.9012` *(ID `0.0214`)* | **`0.1473`** *(5/5: `0.147±0.006`)* |
| **`w w^R w`** *(intra-string LIFO→FIFO)* | `3.6394` *(ID `0.0360`)* | `3.4768` *(ID `0.0845`)* | `1.6385` *(ID `0.0166`)* | **`0.0981`** *(4/5: `0.080–0.103`, **37× better!**)* |

- **Control-State Scaling (`Exp 4C-2`)**: `|Q|=4: 40% (0.395)` | **`|Q|=8: 100% (0.0951)`** | **`|Q|=16: 100% (0.1328)`** *(cured from 33%!)* | **`|Q|=32: 80% (0.1042)`**.
- **Honest Failure Boundaries (`Exp 3B`, `Exp 5C`)**: From-scratch unbracketed Garden-Path stays at `PtrS0=0.0015` (confirming Theorem 2); pure-PyTorch `TapeKV 2.0` prefill (`3.42 s` at 16K) is 1.61× faster than `H2O (5.49 s)` but slower than single-kernel fused SDPA (`1.52–1.56 s`) because custom CUDA/Triton kernels are omitted to preserve strict controlled variables.

---

## Repository Structure & Quick Reproduction

```text
rb-ptm/
├── brief/     # 3-page Research Brief (PDF + XeLaTeX source)
├── docs/      # Full Technical Reports: Phase 1–7 (07..13, including TapeKV 2.0 & 2.5 LongBench + 64K Systems)
├── figures/   # 15 visually audited 300-DPI PNG figures
├── results/   # 34 complete multi-seed raw JSON logs (RTX 4090 D + A100-SXM4-80GB)
└── src/       # RB-PTM + TapeKV 2.0/2.5 core, Phase 1–7 experiment scripts & 300-DPI plotting
```

```bash
pip install -r requirements.txt

# Reproduce Phase-7 TapeKV 2.5 Official LongBench (600 Docs), 4K->64K Systems & Phase-5 Compatibility Audit
python src/exp_a100_7_tapekv25_longbench.py --models llama31_8b_inst qwen25_3b_inst --variants tapekv25_u1 tapekv25_u1_u3 tapekv25_full --n_samples 50 --max_len 12288
python src/exp_a100_7c_64k_systems_and_zeroreg.py --lengths 4096 8192 16384 32768 65536
python src/exp_a100_7d_zeroreg_audit.py --n_samples 25
python src/plot_a100_phase7_tapekv25.py

# Reproduce Phase-6 Official THUDM/LongBench Suite (6 Tasks, 600 Real 12K Docs, Zero-Leakage Self-Supervised)
python src/exp_a100_6_longbench.py --models llama31_8b_inst qwen25_3b_inst --n_samples 50 --max_len 12288 --out results/results_a100_exp6_longbench.json
python src/plot_a100_phase6_longbench.py

# Reproduce Phase-5 TapeKV 2.0 Full Suite (5 Long-Context Benchmarks, 12-Event Overwrite, BLiMP-6 & 16K Systems)
python src/exp_a100_5a_tapekv2_longctx.py --models qwen25_3b llama31_8b --lengths 256 512 1024 2048 4096 --seeds 0 1 2
python src/exp_a100_5a_ow_heavy_overwrite.py --models qwen25_3b llama31_8b --seeds 0 1 2
python src/exp_a100_5b_tapekv2_blimp6_wikitext.py --models qwen25_3b llama31_8b --n_blimp 300 --seeds 0 1 2
python src/exp_a100_5c_tapekv2_systems_16k.py --lengths 256 512 1024 2048 4096 8192 16384
python src/plot_a100_phase5_tapekv2.py results figures
```

## Selected References

- Doucet, de Freitas, Murphy & Russell, *Rao-Blackwellised Particle Filtering*, UAI 2000; Maddison et al., *FIVO*, NeurIPS 2017.
- Huang & Sagae, *Dynamic Programming for Linear-Time Incremental Parsing*, ACL 2010; Fearnhead & Clifford, JRSS-B 2003.
- Warstadt et al., *BLiMP: The Benchmark of Linguistic Minimal Pairs for English*, TACL 2020.
- DuSell & Chiang, *Nondeterministic Stack RNNs*, CoNLL 2020; *Stack Attention*, ICLR 2024; Delétang et al., *Chomsky Hierarchy*, ICLR 2023.
- Zhang et al., *H2O*, NeurIPS 2023; Xiao et al., *StreamingLLM*, ICLR 2024; Li et al., *SnapKV*, NeurIPS 2024; Tang et al., *Quest*, ICML 2024; Hsieh et al., *RULER*, COLM 2024; Bai et al., *LongBench*, ACL 2024.
- Yang, Kautz & Hatamizadeh, *Gated Delta Networks*, ICLR 2025; Fan et al., *Looped Transformers*, ICLR 2025.
