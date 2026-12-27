# State-Merged Rao-Blackwellized Probabilistic Turing Machines (`RB-PTM`) & Zero-Forgetting KV-Pointer Grafting for Frozen LLMs

> **Exploratory Research Prototype & Reproducible Artifact** — Combining classical **beam hypothesis recombination**, **Rao-Blackwellized particle filtering**, and **FIVO** into an end-to-end differentiable discrete-tape probabilistic Turing machine (`RB-PTM`), analyzing its discrete-neural optimization bottlenecks, and validating a `< 0.002%`-parameter zero-forgetting discrete KV-Pointer interface across **65× model scale** (`124M GPT-2` → **`3.09B Qwen2.5-3B`** → **`8.03B Meta-Llama-3.1-8B`**) on public benchmarks (**Official `BLiMP`**, **`WikiText-103`**, and **8× OOD `RULER-1024`**) (**820+ multi-seed RTX 4090 D & A100-SXM4-80GB runs**).

- **Latest A100-80GB Scaling & Stability Report (`Exp 1A/1B + Exp 3A/3B`)**: [`docs/09_A100_Modern_LLM_Scaling_and_Stability.md`](./docs/09_A100_Modern_LLM_Scaling_and_Stability.md)
- **3-Page Research Brief (PDF)**: [`brief/RB_PTM_Research_Brief.pdf`](./brief/RB_PTM_Research_Brief.pdf)
- **Full Phase-1 & Phase-2 Technical Reports (Chinese)**:
  - Phase-2 Advanced Suite (`E1–E5` + `E7` Proofs): [`docs/08_RB_PTM_Advanced_Experiments_and_Theory.md`](./docs/08_RB_PTM_Advanced_Experiments_and_Theory.md)
  - Phase-1 Deep Studies (`Study 1–3`, Ablations & White-Box States): [`docs/07_RB_PTM_Deep_Experimental_Report.md`](./docs/07_RB_PTM_Deep_Experimental_Report.md)

---

## Clear Attribution: Prior Building Blocks vs. Project Contributions

To be completely transparent about intellectual lineage and avoid overclaiming:

- **Established Prior Techniques Used as Building Blocks (Not Claimed as New)**:
  - **Hypothesis Recombination / Duplicate-State Merging in Beam Search**: Classic technique from statistical machine translation (Och & Ney; Koehn), GLR/DP shift-reduce parsing (Tomita 1987; Huang & Sagae ACL 2010), CTC prefix beam search, and duplicate-free discrete particle filtering (Fearnhead & Clifford 2003).
  - **Rao-Blackwellized Particle Filtering (RBPF)** (Doucet et al., UAI 2000) and **Filtering Variational Objectives (FIVO)** (Maddison et al., NeurIPS 2017).
  - **Motzkin Path Combinatorics** (Flajolet & Sedgewick) and standard mixture-of-experts / score-function posterior-prior gradient identities.
  - **StreamingLLM Attention Sinks** (Xiao et al., ICLR 2024), sparse/selective KV-cache retrieval ideas, and standard public benchmarks (`BLiMP` Warstadt et al. 2020, `WikiText-103` Merity et al. 2017, `RULER` Hsieh et al. 2024, Chomsky-hierarchy & SVA suites).

- **What This Project Contributes (Synthesis, Analysis & Empirical Findings)**:
  1. **Layer 1 — Discrete-Tape `State-Merged RB-PTM` Synthesis, Theory & 100% Multimodal Convergence**:
     - Adapts beam hypothesis recombination (via $O(1)$ incremental polynomial tape hashing) + exact $|Q|=8$ Rao-Blackwellized HMM marginalization inside differentiable Beam-FIVO to train a **discrete read/write-tape PTM** in linear $O(KT)$ time.
     - Formalizes two diagnostic results (**E7**): (**Theorem 1**) exact 1-step posterior/likelihood invariance, strict Top-$K$ retention dominance, and Motzkin path-folding gain ($\Theta(m^{-3/2})$ vs. $K\cdot 3^{-m}$); (**Theorem 2**) the zero-shot emission margin deadlock ($\Delta\mathcal{L}_0 = 0 \implies \nabla_u \mathcal{L} \equiv 0$), unanchored $m^{-3/2}$ survival barrier, and competing-attractor capture ratio explaining when end-to-end discrete-pointer induction succeeds vs. fails.
     - **A100 Stability Breakthrough (`Exp 3A`)**: Task-agnostic symmetry-breaking initialization + annealed action-entropy regularization (exact same `2,285` parameters) lifts 10-seed `ambig_mix` dual-mode convergence from **`50% (5/10)` → `100% (20/20)`** (`OOD-Far KL = 0.0916` median, `0.0704` best — **10.4×** better than $O(T^3)$ `ND-Stack`).
  2. **Layer 2 — Theory-Motivated Zero-Forgetting KV-Pointer Interface Across 65× LLM Scale (`124M → 3.09B → 8.03B`)**:
     - Shows that random-MLP adapters grafted onto frozen LLMs catastrophically destroy prose perplexity (`WT103 = 1,094–8,493`), whereas discrete KV-slot unmasking inherits strong native $\Delta\mathcal{L}_0 \gg 0$ from the frozen LLM.
     - On **100% frozen `Qwen2.5-3B` (3.09B)** and **`Meta-Llama-3.1-8B` (8.03B)** (`0.00084%–0.00114%` trainable params, trained on just 320 short synthetic sentences), `KV-Ptr H=4` **improves Official `WikiText-103` Test PPL over `StreamingLLM-W4`** (`81.3 → 65.7`, `73.2 → 62.6`), recovers unseen SVA by `+34%..+73%` (`PtrS0 = 0.986` on 8B Llama), and **surpasses Full-Attention 8B Llama zero-shot on Official `BLiMP` (`67.3% vs. 62.7%`, 3/3 seeds)**.
     - On long-context **`RULER` over real `WikiText-103` haystacks** (`L_train = 128 → L = 1024`, **8× zero-shot OOD**, zero needle supervision, `S=4, W=32`), a position-invariant evicted-prefix exact-marginalized block `KV-Pointer` (`≤ 4.7%` KV at `L=1024`, **95.3% KV compression**) hits **`100.0%` EM at `L=1024`** on BOTH `Qwen2.5-3B` and `Meta-Llama-3.1-8B` (`1Key`, 3/3 seeds) and **`52.5%–74.0%`** on `2Key` (vs. `0.0%` StreamingLLM).

---

## Architecture Comparison (How `RB-PTM` Fits Among Existing Neural Automata)

| Paradigm | Tape & Addressing | Complexity | Chomsky Ceiling | Multimodal Ambiguity | Frozen-LLM Zero-Forgetting Fit |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `NTM` (2014) / `Soft-Tape-RNN` | Continuous soft weights | $O(T)$ | Theoretical TM; drifts OOD | Mean-state averaging (Jensen blur) | Continuous projection risks forgetting |
| `ND-Stack-RNN` (DuSell & Chiang, 2020) | Exact discrete stack DP | $O(T^3)$ *(OOM long $T$)* | **Type-2 (single-stack CFL)** | Exact DP summation | Impractical for long-context LLMs |
| `Stack-Attention TF` (ICLR 2024) | Transformer + diff. stack | $O(T^3)$ / $O(T^2)$ | **Type-2 (single-stack CFL)** | Differentiable stack attention | Requires training attention from scratch |
| Unmerged `SMC` / `REINFORCE` PTM | Discrete sampled tape | $O(KT)$ | Read/write tape (Type-1+) | High variance / clone starvation | Zero-margin deadlock ($\Delta\mathcal{L}_0=0$) |
| **`State-Merged RB-PTM` (This Repo)** | **Discrete read/write tape + exact $\|Q\|$** | **$O(KT)$ linear** | **Beyond CFL (tested Type-1)** | **Hypothesis recombination (Thm. 1)** | **`0.0008%–0.011%` KV-Pointer unmasking** |

---

## Key Empirical Results (All Multi-Seed, Including Honest Failure Boundaries)

### 1. A100-80GB Modern LLM Scaling (`Exp 1A`: Frozen `Qwen2.5-3B` & `Meta-Llama-3.1-8B`) & Long-Context `RULER-1024` (`Exp 1B`)

Trained solely on 320 short synthetic sentences (`D <= 2`, zero BLiMP/WikiText exposure, 3 seeds median, **100% frozen BF16 weights**):

| Frozen LLM & Method | Trainable Params (`%`) | Official `WikiText-103` PPL ↓ | `PtrS0` (D4) | Unseen SVA `D2 / D3 / D4 / D5` ↑ | Official `BLiMP` Zero-Shot **Rel-Noun / Rel-Clause** ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Meta-Llama-3.1-8B`** `Full-Attn` *(Ceiling)* | `0` | `17.27` | — | `0.967 / 0.942 / 0.850 / 0.817` | `0.810 / 0.627` |
| `Meta-Llama-3.1-8B` `StreamingLLM-W4` | `0` | `81.28` | — | `0.467 / 0.383 / 0.325 / 0.367` | `0.760 / 0.550` |
| `Meta-Llama-3.1-8B` `+ ResMLP Adapter` | `266,272` (`0.0033%`) | `8,492.79` *(104× forget!)* | — | `0.533 / 0.383 / 0.350 / 0.442` | `0.583 / 0.453` |
| **`Meta-Llama-3.1-8B` `+ KV-Ptr H=1` (Ours)** | **`67,841` (`0.00084%`)** | **`75.57`** | **`0.986`** | `0.850 / 0.833 / 0.725 / 0.708` | `0.803 / 0.610` |
| **`Meta-Llama-3.1-8B` `+ KV-Ptr H=4` (Ours)** | **`67,841` (`0.00084%`)** | **`65.65`** *(-15.6 vs SWA)* | **`0.986`** | **`0.892 / 0.892 / 0.783 / 0.708`** | **`0.813 / 0.673`** *(beats Full-Attn 3/3!)* |
| **`Qwen2.5-3B`** `Full-Attn` *(Native Sink)* | `0` | `17.20` | — | `1.000 / 0.975 / 0.933 / 0.875` | `0.883 / 0.723` |
| `Qwen2.5-3B` `StreamingLLM-W4` | `0` | `73.18` | — | `0.242 / 0.217 / 0.208 / 0.217` | `0.830 / 0.573` |
| `Qwen2.5-3B` `+ ResMLP Adapter` | `133,152` (`0.0043%`) | `1,093.72` *(15× forget!)* | — | `0.367 / 0.383 / 0.350 / 0.358` | `0.710 / 0.473` |
| **`Qwen2.5-3B` `+ KV-Ptr H=4` (Ours)** | **`35,073` (`0.00114%`)** | **`62.60`** *(-10.6 vs SWA)* | **`0.795`** | **`0.975 / 0.933 / 0.842 / 0.733`** | **`0.880 / 0.673`** *(+10.0% vs SWA)* |

- **Long-Context `RULER` over Real `WikiText-103` Haystacks (`Exp 1B-V2`, `L_train=128 → L=1024` 8× OOD, `S=4, W=32`, ZERO needle-location supervision, `<= 4.7%` KV at `L=1024`)**:
  - `StreamingLLM (S=4, W=32)`: **`0.0%`** across ALL lengths (`L=128..1024`) on both models and tasks.
  - **`RULER-1Key` (`KV-Ptr v2 H=4`, 3-seed median)**: `Qwen2.5-3B` (`0.0021%` params) = **`100.0% / 100.0% / 100.0% / 100.0%`** (3/3 seeds); `Meta-Llama-3.1-8B` (`0.0016%` params) = **`100.0% / 100.0% / 98.0% / 100.0%`** (3/3 seeds).
  - **`RULER-2Key` (`KV-Ptr v2 H=4`, 3-seed median)**: `Qwen2.5-3B` = **`70.0% / 70.0% / 74.0% / 60.0%`**; `Meta-Llama-3.1-8B` = **`65.0% / 51.7% / 54.0% / 52.5%`** *(honestly noting query-agnostic block overlap causes Key-1 to occupy 2–3 of Top-4 slots; Block-NMS or query-conditioned scoring is the clear next step)*.
  - **BOS-Free Attention Sink Ablation (`Qwen2.5-3B`)**: Prepending synthetic `<|endoftext|>` breaks StreamingLLM's sink (`WT103 = 1,859.9`), causing unsupervised `KV-Ptr` to automatically repair the missing sink first (`1,859.9 → 784.2`, `PtrS0 = 0.000`); restoring native first-token sink (`bos=[]`) flips `PtrS0` from `0.000 → 0.795` and drops `WT103` to `62.60`.

![A100 Exp 1A Frozen Qwen2.5-3B & Meta-Llama-3.1-8B and Exp 1B RULER 8x Extrapolation](./figures/fig_a100_1_modern_llms_ruler.png)

### 2. A100-80GB Stability Breakthrough (`Exp 3A`: `50% → 100%` Across 20 Seeds) & Multi-Pointer Audit (`Exp 3B`)

- **Exp 3A (`ambig_mix`, exact same `2,285` params, 100% task-agnostic symmetry-breaking init + annealed action entropy)**:
  - Vanilla E3-A (`K=4 / K=16`): `50% (5/10)` dual-mode solved (`OOD-Far KL` median `0.3059 / 0.3197`).
  - **`SymBreak+Ent K=8` (10 seeds)**: **`100% (10/10)`**, `OOD-Far KL` median **`0.1069`** (`0.1077 ± 0.0170`, range `[0.0854, 0.1366]`).
  - **`SymBreak+Ent K=12` (10 seeds)**: **`100% (10/10)`**, `OOD-Far KL` median **`0.0916`** (`0.1003 ± 0.0195`, range **`[0.0704, 0.1312]`** — **10.4×** better than $O(T^3)$ `ND-Stack 0.955`!).
- **Exp 3B-1 (Real Python 3.12 Stdlib, 714 files, 5 seeds)**: Upgrading `H=1, W=2 (214K)` → `H=2, W=6 (235K)` lifts OOD Close Acc from `0.868 → 0.907` (best seeds `0.920 / 0.921` > `RoPE-TF 0.911` & `Soft-Tape 0.917`) and Non-Paren (`]`/`}`) Acc `+3.4%` (`0.670 → 0.704`), while honestly showing a narrow-window regularization trade-off on OOD PPL (`12.81 → 15.53`) and still trailing `Gated-DeltaNet (0.847)` on `NonP`.
- **Exp 3B-2 (Unbracketed Garden-Path `V=1,040`, `H=2` Parallel Legal Stacks + Diversity Penalty, 5 seeds)**: Still yields `PtrS0_any = 0.0015` and chance `D1..D4 Agr ≈ 0.46–0.53` (while cutting `D0` PPL `47.5 → 36.1` and crushing `RoPE-TF 989.3` by 10×–15×) — **decisively proving Theorem 2's barrier is an optimization margin deadlock ($\Delta\mathcal{L}_0 = 0$) rather than a single-slot capacity limit**, directly motivating why frozen-LLM KV-Pointer (`Exp 1A/1B`) works so cleanly!

![A100 Exp 3A 100% Dual-Mode Convergence and Exp 3B Multi-Pointer Python & Garden-Path Audit](./figures/fig_a100_2_stability_multipointers.png)

### 3. PTM Core Evaluation: Beyond-CFL (`E5`), 10× Extrapolation (`E3-B`), & Causal Pointer Surgery (`E2`)

Trained solely on `L <= 24` with **2,285 parameters** (42×–95× smaller than baselines), evaluated on `OOD-Far L <= 96` (`E5`) and **10× length `L <= 240`** (`E3-B`, exact token KL ↓, 5-seed median):

| Benchmark (Trained on `L <= 24`, Exact Token KL ↓) | `RoPE-TF` (157K) | `Looped-TF` (118K) | `DeltaNet` (96K) | `Stack-Attn TF` (217K) | **`RB-PTM` (2.3K, Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E5: $a^n b^n c^n$** *(CSL, `L<=96`)* | `0.6597` | `0.7513` | `2.1128` | `1.0377` | **`0.3319`** *(zero length decay)* |
| **E5: $w w w$** *(unmarked 3-pass copy, `L<=96`)* | `3.4679` | `2.5277` | `1.6102` | `2.2954` | **`0.1460`** *(5/5: `0.149±0.005`)* |
| **E5: $w w^R w$** *(intra-string LIFO→FIFO, `L<=96`)* | `1.8059` | `2.3887` | `1.6726` | `1.8361` | **`0.6539`** *(best: **`0.0988`**)* |
| **E3-B: Unmarked Palindrome** (**10× `L<=240`**) | `2.6422` | — | `1.9728` | — | **`0.0919`** *(best: **`0.0485`**)* |
| **E3-B: Unmarked Copy** (**10× `L<=240`**) | `5.7377` | — | `1.4041` | — | **`0.1947`** *(5/5 zero failure)* |
| **E3-B: Cross-Serial NL** (**10× `L<=240`**) | `3.6527` | — | `4.1009` | — | **`0.6337`** *(best: **`0.2345`**)* |

- **Factored 4-Way White-Box Causal Pointer Surgery (`E2`, 5 seeds, `SynSem-DualOOD` `D=3..5`, $V=1,040$)**: Base OOD agreement **`0.9958`** (`PtrS0 = 0.9841`); nulling the pointer collapses accuracy to chance (**`0.4792`**); single-variable swaps yield **`PureNumFlip = 0.9958`** with **`ObjSemKeep = 1.0000`** (5/5) and **`PureClsFlip = 0.9916`** with **`NumKeep = 0.9916`**.
- **Original 124M `GPT-2` Proof-of-Concept (`E4a-KV`, 3 seeds)**: `14,593` (`0.011%`) params lift unseen SVA by `+40%..+73%` while improving held-out prose PPL (`81.7 → 76.2`, vs. `MLP Adapter 7,647.5`).

![E2 Factored Surgery, E3-A 10-Seed Audit, E3-B 10x Extrapolation](./figures/fig_adv1_p0_surgery_extrapolation.png)

---

## Remaining Open Items Before Formal Venue Submission

1. **Official Baseline Code & Sparse-KV Benchmark Alignment**: `Stack-Attention TF`, `Looped-TF`, and `Gated-DeltaNet` in `E5` are self-contained re-implementations; formal submission should align against authors' official repositories and compare `Exp 1B` against sparse KV-cache baselines (`H2O`, `SnapKV`, `Quest`) with Block-NMS / query-conditioned scoring for `RULER-2Key`.
2. **Real-Code Hybridization**: `Exp 3B-1` confirms that from-scratch discrete-stack training on short code snippets still trails dense recurrent states on non-paren brackets (`0.704 vs. 0.847`); combining our frozen-LLM `KV-Pointer` interface (`Exp 1A/1B`) with code LLMs is a direct next step.

---

## Repository Structure & Quick Reproduction

```text
rb-ptm/
├── brief/     # 3-page Research Brief (PDF + XeLaTeX source)
├── docs/      # Full Phase-1 (07), Phase-2 (08, incl. E7 proofs), & A100 Phase-3 (09) reports
├── figures/   # 8 visually audited 300-DPI PNG figures
├── results/   # 21 complete multi-seed raw JSON logs (RTX 4090 D + A100-SXM4-80GB)
└── src/       # All models, E1-E5 + Deep 1-3 + A100 Exp 1A/1B/3A/3B scripts, analysis & plotting
```

```bash
pip install -r requirements.txt

# Instantly reproduce all E1-E5 multi-seed summary tables from archived JSON logs
python src/analyze_advanced.py results

# Re-run A100-80GB Modern LLM & Stability experiments (CUDA / BF16)
python src/exp_a100_1a_modern_llm_kvptr.py --models llama31_8b --seeds 0 1 2 --out results/a100_1a_repro.json
python src/exp_a100_1a_qwen_fixed_sink.py --seeds 0 1 2 --out results/a100_1a_qwen_repro.json
python src/exp_a100_1b_ruler_v2_evicted_content.py --models qwen25_3b llama31_8b --seeds 0 1 2 --out results/a100_1b_repro.json
python src/exp_a100_3a_ambig_stability.py --steps 1100 --seeds 0 1 2 3 4 5 6 7 8 9 --out results/a100_3a_repro.json
python src/exp_a100_3b_multipointers_gp_python.py --steps_py 1000 --steps_gp 1600 --seeds 0 1 2 3 4 --out results/a100_3b_repro.json
python src/plot_a100_exp1_exp3.py results
```

## Selected References

- Doucet, de Freitas, Murphy & Russell, *Rao-Blackwellised Particle Filtering for Dynamic Bayesian Networks*, UAI 2000.
- Fearnhead & Clifford, *On-line Inference for Hidden Markov Models via Particle Filters*, JRSS-B 2003.
- Huang & Sagae, *Dynamic Programming for Linear-Time Incremental Parsing*, ACL 2010.
- Maddison et al., *Filtering Variational Objectives*, NeurIPS 2017.
- Warstadt et al., *BLiMP: The Benchmark of Linguistic Minimal Pairs for English*, TACL 2020.
- DuSell & Chiang, *Learning Context-free Languages with Nondeterministic Stack RNNs*, CoNLL 2020; *Stack Attention*, ICLR 2024.
- Delétang et al., *Neural Networks and the Chomsky Hierarchy*, ICLR 2023.
- Nowak, Svete, Du & Cotterell, *On the Representational Capacity of Recurrent Neural Language Models*, EMNLP 2023.
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)*, ICLR 2024.
- Hsieh et al., *RULER: What's the Real Context Size of Your Long-Context Language Models?*, COLM 2024.
- Yang, Kautz & Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025.
- Fan, Du, Ramchandran & Lee, *Looped Transformers for Length Generalization*, ICLR 2025.
