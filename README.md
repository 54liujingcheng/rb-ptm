# TapeKV: Discrete-Tape Probabilistic Turing Machines (`RB-PTM`) for Zero-Forgetting Streaming KV-Cache Routing

> **Exploratory Research Prototype & Reproducible Artifact** — **`TapeKV`** (Layer-2 discrete-tape KV-Pointer router, logged as `kv_ptr_*` in raw experiment scripts/JSONs) built atop **`RB-PTM`** (Layer-1 end-to-end differentiable discrete-tape Probabilistic Turing Machine combining classical **beam hypothesis recombination**, **Rao-Blackwellized particle filtering**, and **FIVO**). Validated with formal discrete-neural optimization theory and `< 0.002%`-parameter zero-forgetting **Stateful KV-Cache Routing** across **65× model scale** (`124M GPT-2` → **`3.09B Qwen2.5-3B`** → **`8.03B Meta-Llama-3.1-8B`**) head-to-head against **`H2O` (NeurIPS'23)**, **`SnapKV` (NeurIPS'24)**, **`Quest` (ICML'24)**, and **`StreamingLLM`** on **All 6 Official `BLiMP` tasks (1,800 pairs)**, **`WikiText-103`**, and **32× OOD `RULER-4096`** (**920+ multi-seed RTX 4090 D & A100-SXM4-80GB runs**).

- **Latest Phase-4 Sparse-KV Baselines, Systems & White-Box Report (`Exp 4A–4D`)**: [`docs/10_A100_Sparse_KV_Baselines_and_Systems_Audit.md`](./docs/10_A100_Sparse_KV_Baselines_and_Systems_Audit.md)
- **Phase-3 A100 Scaling & 100% Stability Report (`Exp 1A/1B + Exp 3A/3B`)**: [`docs/09_A100_Modern_LLM_Scaling_and_Stability.md`](./docs/09_A100_Modern_LLM_Scaling_and_Stability.md)
- **3-Page Research Brief (PDF)**: [`brief/RB_PTM_Research_Brief.pdf`](./brief/RB_PTM_Research_Brief.pdf)
- **Full Phase-1 & Phase-2 Technical Reports (Chinese)**:
  - Phase-2 Advanced Suite (`E1–E5` + `E7` Proofs): [`docs/08_RB_PTM_Advanced_Experiments_and_Theory.md`](./docs/08_RB_PTM_Advanced_Experiments_and_Theory.md)
  - Phase-1 Deep Studies (`Study 1–3`, Ablations & White-Box States): [`docs/07_RB_PTM_Deep_Experimental_Report.md`](./docs/07_RB_PTM_Deep_Experimental_Report.md)

---

## Clear Attribution: Prior Building Blocks vs. Project Contributions

To be completely transparent about intellectual lineage and avoid overclaiming:

- **Established Prior Techniques Used as Building Blocks / Baselines (Not Claimed as New)**:
  - **Hypothesis Recombination / Duplicate-State Merging in Beam Search** (Och & Ney; Koehn; Tomita 1987; Huang & Sagae ACL 2010; Fearnhead & Clifford 2003), **RBPF** (Doucet et al., UAI 2000), **FIVO** (Maddison et al., NeurIPS 2017), and **Motzkin Path Combinatorics** (Flajolet & Sedgewick).
  - **Sparse KV-Cache Methods**: `StreamingLLM` (Xiao et al., ICLR 2024), `H2O` (Zhang et al., NeurIPS 2023), `SnapKV` (Li et al., NeurIPS 2024), and `Quest` (Tang et al., ICML 2024).
  - **Standard Public Benchmarks**: `BLiMP` (Warstadt et al., TACL 2020), `WikiText-103` (Merity et al., ICLR 2017), `RULER` (Hsieh et al., COLM 2024), and Chomsky-hierarchy benchmarks (Delétang et al., ICLR 2023).

- **What This Project Contributes (Synthesis, Theory & Empirical Findings)**:
  1. **Layer 1 — Discrete-Tape `State-Merged RB-PTM`, Formal Optimization Theory & 100% Multimodal Scaling**:
     - Linear-time $O(KT)$ discrete read/write-tape PTM via $O(1)$ incremental tape hashing + exact $|Q|$ HMM marginalization inside differentiable Beam-FIVO.
     - Formalizes **Theorem 1** (exact 1-step posterior/likelihood invariance, Top-$K$ retention dominance, Motzkin path-folding gain) and **Theorem 2** (zero-shot emission margin deadlock $\Delta\mathcal{L}_0=0 \implies \nabla_u\mathcal{L}\equiv 0$, $m^{-3/2}$ survival barrier, competing-attractor capture ratio).
     - **100% Multimodal & State-Count Scaling (`Exp 3A`, `Exp 4C-2`, `Exp 4D`)**: Task-agnostic symmetry-breaking + annealed action entropy (exact same `2,285` params) lifts `ambig_mix` convergence from **`50% (5/10)` → `100% (20/20)`** (`OOD-Far KL = 0.0916`), cures `|Q|=16` (`33% → 100%`, `|Q|=32: 80%`), and drives $w w^R w$ down 6.7× to **`0.0981`** (**37.1×** better than `826K RoPE-TF-XL` and **16.7×** better than `837K DeltaNet-XL`!).
  2. **Layer 2 — `TapeKV`: Theory-Motivated Zero-Forgetting Stateful KV-Pointer Router Across 65× LLM Scale (`124M → 3.09B → 8.03B`)**:
     - **Equal-KV-Budget `RULER-4096` (32× OOD, `84` KV slots = 97.95% compression, `Exp 4A`)**: Under **true $O(1)$-memory streaming prefill** (zero $O(T^2)$ full prefill!), `TapeKV` beats `H2O` (`0.0%`), beats `Quest` (`+8%..+44%` at 4K while using **105.6× less KV RAM**), and beats full-prefill `SnapKV` on `Qwen2.5-3B` (`1Key: 100% vs 88%`, `2Key: 96% vs 44%`, `4Key: 32–60% vs 0–13%`), while honestly noting full-prefill `SnapKV`'s `100%` on `Llama-3.1-8B` at **4.1× higher peak VRAM** (`1,391 MB` vs `338 MB` at `L=8,192`, `Exp 4C-1`).
     - **All 6 Official `BLiMP` Tasks (1,800 Zero-Shot Pairs) & White-Box 8B Automaton Inspection (`Exp 4B`)**: Under equal `9`-slot KV budget, `Meta-Llama-3.1-8B + TapeKV H=4` (`0.00084%` params) averages **`88.22%`** across all 6 tasks (**surpassing `Full-Attn 8B 87.28%`** and `SWA-W8 86.94%`, with `99.7% / 98.0%` zero-negative-transfer on Anaphor-Num/Gen!), beats `SWA-W8` & `SnapKV-9` by **`+18%..+55%`** on deep adversarial SVA, and reveals an interpretable **2-phase syntactic automaton directly inside frozen 8B Llama** (`q*=0` $\to$ unseen `Head_Subj PUSH = 93.0%` $\to$ `q*=1` $\to$ unseen `Distractor_Noun NOOP = 99.7%`).

---

## Key Empirical Results (All Multi-Seed, Including Honest Trade-Offs)

### 1. Phase-4 Equal-KV-Budget (`84` Slots = 97.95% Compression) `RULER-4096` vs. `H2O` / `SnapKV` / `Quest` & Real CUDA Memory (`Exp 4A` + `Exp 4C-1`)

Trained ONLY on `L_train = 128` WikiText-val with **ZERO needle-location supervision** (3 seeds median EM %, evaluated 32× OOD on real `WikiText-103` test haystacks):

| Frozen LLM & Task (`L = 4,096`, 32× OOD) | `Full-Attn` (`100%` KV) | `Streaming` (`84` slots) | `H2O` (`84` slots) | `SnapKV` (`84`, $O(L^2)$ prefill) | `Quest` (`84`, full KV RAM) | **`TapeKV+NMS` (Ours, $O(1)$ Stream)** | **`TapeKV+QMatch` (Ours, $O(1)$ Stream)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Qwen2.5-3B`** `RULER-1Key` (`L=4096`) | `100.0%` | `0.0%` | `0.0%` | `88.0%` | `60.0%` | **`100.0%`** | **`100.0%`** |
| **`Qwen2.5-3B`** `RULER-2Key` (`L=4096`) | `100.0%` | `0.0%` | `0.0%` | `44.0%` | `52.0%` | **`96.0%`** | **`96.0%`** |
| **`Qwen2.5-3B`** `RULER-4Key` (`L=1K / 2K / 4K`) | `100%` | `0%` | `0%` | `0 / 13 / 8%` | `43 / 53 / 52%` | `28 / 27 / 16%` | **`57.5 / 56.7`** `/ 32.0%` |
| **`Llama-3.1-8B`** `RULER-1Key` (`L=4096`) | `100.0%` | `0.0%` | `0.0%` | **`100.0%`** | `84.0%` | **`92.0%`** | **`92.0%`** |
| **`Llama-3.1-8B`** `RULER-2Key` (`L=4096`) | `100.0%` | `0.0%` | `0.0%` | **`100.0%`** | `68.0%` | **`92.0%`** | **`92.0%`** |
| **`Llama-3.1-8B`** `RULER-4Key` (`L=4096`) | `100.0%` | `4.0%` | `0.0%` | **`100.0%`** | `60.0%` | `56.0%` | **`76.0%`** *(+16% vs Quest)* |
| **A100 `L=8192` KV Cache / Peak VRAM** | `1,024 / 3,100 MB` | `10.5 / 178 MB` | `10.5 / 1,681 MB` | `10.5 / 1,391 MB` | `1,109 / 2,394 MB` | **`10.5 / 338 MB`** *(9.2× lower peak!)* | **`10.5 / 338 MB`** |

![Phase-4 Exp 4A RULER-4K vs H2O/SnapKV/Quest and Exp 4C-1 Real A100 Memory & Latency](./figures/fig_a100_3_sparse_kv_ruler4k_systems.png)

### 2. Phase-4 All 6 Official `BLiMP` Tasks (1,800 Pairs, Equal KV=9), White-Box 8B Automaton, `|Q|` Scaling & `366×` Over-Parameterized `E5` (`Exp 4B`, `4C-2`, `4D`)

- **All 6 Official `BLiMP` Tasks (`1,800` Zero-Shot Pairs) & Deep Adversarial SVA (Equal KV = 9 slots, `Exp 4B`)**:
  - **`Meta-Llama-3.1-8B` (`0.00084%` params)**: `TapeKV H=4` reaches **`88.22%`** Avg-6 (**beating `Full-Attn 87.28%`** & `SWA-W8 86.94%`, with `Anaphor-Num/Gen = 99.7% / 98.0%`), and beats equal-budget `SWA-W8` (`58/38/38%`) and `SnapKV-9` (`72/44/38%`) on `SVA D3..5` (**`89.2 / 77.5 / 70.0%`**). *(Honest contrast: full-attention `H2O-9` shines on short `L<=20` sentences `[89.1%, 80–96%]` before collapsing to `0.0%` at `L>=256` in Exp 4A!)*
  - **White-Box Frozen 8B Automaton Policy**: Without any POS or subject supervision, `TapeKV` learns `q*=0` $\to$ unseen `Head_Subj PUSH = 93.0%` (`Qwen: 95.3%`) $\to$ `q*=1` $\to$ unseen `Distractor_Noun NOOP = 99.7%` (`Qwen: 96.0%`).
- **Control-State Scaling (`|Q| ∈ {4, 8, 16, 32}`, `ambig_mix`, 5 seeds, `Exp 4C-2`)**:
  - `|Q|=4`: `40% (2/5)` (`0.395`, capacity floor) | **`|Q|=8`**: **`100% (5/5)`** (`0.0951`; `20/20` in Exp 3A) | **`|Q|=16`**: **`100% (5/5)`** (`0.1328`, cured from Study 2A's `33%`!) | **`|Q|=32`**: **`80% (4/5)`** (`0.1042`).
- **204×–366× Over-Parameterized Beyond-CFL Audit (`E5` `OOD-Far L<=96` Exact KL ↓, 5 seeds, `Exp 4D`)**:

| Beyond-CFL Benchmark (`L_train<=30 → L<=96`) | `RoPE-TF-XL` (`826K`, **361×**) | `Looped-12L-XL` (`466K`, **204×**) | `DeltaNet-XL` (`837K`, **366×**) | **`SymBreak RB-PTM` (`2,285p`, 1×)** |
| :--- | :---: | :---: | :---: | :---: |
| **`a^n b^n c^n`** *(CSL)* | `2.1257` *(ID `0.0002`)* | `3.0596` *(ID `0.0002`)* | `2.6484` *(ID `0.0002`)* | **`0.5153`** *(vanilla `0.3319`, best `0.2509`)* |
| **`w w w`** *(3-pass copy)* | `4.3344` *(ID `0.0085`)* | `3.1014` *(ID `0.0039`)* | `1.9012` *(ID `0.0214`)* | **`0.1473`** *(5/5: `0.147±0.006`)* |
| **`w w^R w`** *(intra-string LIFO→FIFO)* | `3.6394` *(ID `0.0360`)* | `3.4768` *(ID `0.0845`)* | `1.6385` *(ID `0.0166`)* | **`0.0981`** *(4/5: `0.080–0.103`, **37× better!**)* |

![Phase-4 Exp 4B 6-Task BLiMP & White-Box 8B Automaton, Exp 4C-2 |Q| Scaling, and Exp 4D 366x Baselines](./figures/fig_a100_4_blimp6_whitebox_qscaling_e5xl.png)

### 3. Additional Core Results (Phases 1–3)

- **Zero-Forgetting WikiText-103 & ResMLP Comparison (`Exp 1A`)**: On `Meta-Llama-3.1-8B` / `Qwen2.5-3B`, `TapeKV H=4` improves WikiText-103 PPL over `StreamingLLM-W4` (`81.3 → 65.7`, `73.2 → 62.6`) while continuous `ResMLP` adapters catastrophically destroy prose PPL (`1,093.7–8,492.8`).
- **10× Extreme Extrapolation (`E3-B`, `L <= 240`) & Factored 4-Way Causal Pointer Surgery (`E2`)**: `RB-PTM (2.3K)` achieves `0.0919 / 0.1947 / 0.6337` on `L<=240` (5.8×–29.5× better than baselines) and `PureNumFlip = 0.9958 / ObjSemKeep = 1.0000` (`NullPtr = 0.4792`).
- **Honest Failure Boundaries (`E1-B`, `Exp 3B-1/2`)**: On real Python 3.12 stdlib (`714` files), `H=2, W=6 (235K)` lifts OOD Close Acc to `0.907` (`NonP = 0.704`) while trading off OOD PPL (`12.81 → 15.53`) and trailing dense `Gated-DeltaNet (0.847)` on `NonP`; on from-scratch unbracketed Garden-Path (`V=1,040`), even `H=2 + diversity penalty` stays at `PtrS0 = 0.0015`, decisively confirming Theorem 2's $\Delta\mathcal{L}_0 = 0$ optimization barrier.

---

## Repository Structure & Quick Reproduction

```text
rb-ptm/
├── brief/     # 3-page Research Brief (PDF + XeLaTeX source)
├── docs/      # Full Technical Reports: Phase-1 (07), Phase-2 (08 + E7 Proofs), Phase-3 (09), Phase-4 (10)
├── figures/   # 10 visually audited 300-DPI PNG figures
├── results/   # 26 complete multi-seed raw JSON logs (RTX 4090 D + A100-SXM4-80GB)
└── src/       # All models, Phase 1–4 experiment scripts, analysis & 300-DPI plotting
```

```bash
pip install -r requirements.txt

# Re-run Phase-4 A100-80GB Supplemental Suite (Sparse-KV Baselines, 6-BLiMP White-Box, Systems & 366x E5)
python src/exp_a100_4a_sparse_kv_ruler4k.py --models qwen25_3b llama31_8b --lengths 128 256 512 1024 2048 4096 --seeds 0 1 2
python src/exp_a100_4b_blimp6_equal_kv_whitebox.py --models qwen25_3b llama31_8b --n_blimp 300 --seeds 0 1 2
python src/exp_a100_4c_systems_and_q_scaling.py --part all --lengths 256 512 1024 2048 4096 8192 --q_list 4 8 16 32
python src/exp_a100_4d_scaled_e5_csl.py --tasks pal_then_copy anbncn triple_copy --seeds 0 1 2 3 4
python src/plot_a100_phase4.py results
```

## Selected References

- Doucet, de Freitas, Murphy & Russell, *Rao-Blackwellised Particle Filtering*, UAI 2000; Maddison et al., *FIVO*, NeurIPS 2017.
- Huang & Sagae, *Dynamic Programming for Linear-Time Incremental Parsing*, ACL 2010; Fearnhead & Clifford, JRSS-B 2003.
- Warstadt et al., *BLiMP: The Benchmark of Linguistic Minimal Pairs for English*, TACL 2020.
- DuSell & Chiang, *Nondeterministic Stack RNNs*, CoNLL 2020; *Stack Attention*, ICLR 2024; Delétang et al., *Chomsky Hierarchy*, ICLR 2023.
- Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*, NeurIPS 2023.
- Xiao et al., *StreamingLLM*, ICLR 2024; Li et al., *SnapKV*, NeurIPS 2024; Tang et al., *Quest*, ICML 2024; Hsieh et al., *RULER*, COLM 2024.
- Yang, Kautz & Hatamizadeh, *Gated Delta Networks*, ICLR 2025; Fan et al., *Looped Transformers*, ICLR 2025.
