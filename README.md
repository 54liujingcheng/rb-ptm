# State-Merged Rao-Blackwellized Probabilistic Turing Machines (`RB-PTM`) & Zero-Forgetting KV-Pointer Grafting for Frozen LLMs

> **Exploratory Research Prototype & Reproducible Artifact** — Combining classical **beam hypothesis recombination**, **Rao-Blackwellized particle filtering**, and **FIVO** into an end-to-end differentiable discrete-tape probabilistic Turing machine (`RB-PTM`), analyzing its discrete-neural optimization bottlenecks, and testing a `0.011%`-parameter zero-forgetting KV-pointer interface on frozen `124M GPT-2` (**760+ multi-seed RTX 4090 D runs**).

- **3-Page Research Brief (PDF)**: [`brief/RB_PTM_Research_Brief.pdf`](./brief/RB_PTM_Research_Brief.pdf)
- **Full Technical Reports (Chinese)**:
  - Phase-2 Advanced Suite (`E1–E5` + `E7` Proofs): [`docs/08_RB_PTM_Advanced_Experiments_and_Theory.md`](./docs/08_RB_PTM_Advanced_Experiments_and_Theory.md)
  - Phase-1 Deep Studies (`Study 1–3`, Ablations & White-Box States): [`docs/07_RB_PTM_Deep_Experimental_Report.md`](./docs/07_RB_PTM_Deep_Experimental_Report.md)

---

## Clear Attribution: Prior Building Blocks vs. Project Contributions

To be completely transparent about intellectual lineage and avoid overclaiming:

- **Established Prior Techniques Used as Building Blocks (Not Claimed as New)**:
  - **Hypothesis Recombination / Duplicate-State Merging in Beam Search**: Classic technique from statistical machine translation (Och & Ney; Koehn), GLR/DP shift-reduce parsing (Tomita 1987; Huang & Sagae 2010), CTC prefix beam search, and duplicate-free discrete particle filtering (Fearnhead & Clifford 2003).
  - **Rao-Blackwellized Particle Filtering (RBPF)** (Doucet et al. 2000) and **Filtering Variational Objectives (FIVO)** (Maddison et al., NeurIPS 2017).
  - **Motzkin Path Combinatorics** (Flajolet & Sedgewick) and standard mixture-of-experts / score-function posterior-prior gradient identities.
  - **StreamingLLM Attention Sinks** (Xiao et al., ICLR 2024), sparse/selective KV-cache retrieval ideas, standard Chomsky-hierarchy / English SVA benchmarks (Linzen et al. 2016; Delétang et al., ICLR 2023), and causal interchange interventions.

- **What This Project Contributes (Synthesis, Analysis & Empirical Findings)**:
  1. **Layer 1 — Discrete-Tape `State-Merged RB-PTM` Synthesis & Optimization Analysis**:
     - Adapts beam hypothesis recombination (via $O(1)$ incremental polynomial tape hashing) + exact $|Q|=8$ Rao-Blackwellized HMM marginalization inside differentiable Beam-FIVO to train a **discrete read/write-tape PTM** in linear $O(KT)$ time.
     - Formalizes two diagnostic results (**E7**): (**Theorem 1**) exact 1-step posterior/likelihood invariance, strict Top-$K$ retention dominance, and Motzkin path-folding gain ($\Theta(m^{-3/2})$ vs. $K\cdot 3^{-m}$ for unmerged beam on a 3-action stack); (**Theorem 2**) the zero-shot emission margin deadlock ($\Delta\mathcal{L}_0 = 0 \implies \nabla_u \mathcal{L} \equiv 0$), unanchored $m^{-3/2}$ survival barrier, and competing-attractor capture ratio explaining when end-to-end discrete-pointer induction succeeds vs. fails.
  2. **Layer 2 — Theory-Motivated Zero-Forgetting KV-Pointer Interface (`E4a-KV`)**:
     - Rather than grafting arbitrarily, shows that naive random-MLP residual grafting onto frozen `GPT-2` fails precisely due to Theorem 2 ($\Delta\mathcal{L}_0 = 0$) and causes catastrophic prose forgetting (`PPL = 349–7,647`), whereas unmasking a single native KV slot provides strong step-0 margin (`D4: 5.0% → 87.5%`), enabling a `14,593`-parameter (`0.011%`) discrete pointer controller to lift unseen-lexicon SVA by `+40%..+73%` while keeping held-out prose PPL intact (`81.7 → 76.2`).

---

## Architecture Comparison (How `RB-PTM` Fits Among Existing Neural Automata)

| Paradigm | Tape & Addressing | Complexity | Chomsky Ceiling | Multimodal Ambiguity | Frozen-LLM Zero-Forgetting Fit |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `NTM` (2014) / `Soft-Tape-RNN` | Continuous soft weights | $O(T)$ | Theoretical TM; drifts OOD | Mean-state averaging (Jensen blur) | Continuous projection risks forgetting |
| `ND-Stack-RNN` (DuSell & Chiang, 2020) | Exact discrete stack DP | $O(T^3)$ *(OOM long $T$)* | **Type-2 (single-stack CFL)** | Exact DP summation | Impractical for long-context LLMs |
| `Stack-Attention TF` (ICLR 2024) | Transformer + diff. stack | $O(T^3)$ / $O(T^2)$ | **Type-2 (single-stack CFL)** | Differentiable stack attention | Requires training attention from scratch |
| Unmerged `SMC` / `REINFORCE` PTM | Discrete sampled tape | $O(KT)$ | Read/write tape (Type-1+) | High variance / clone starvation | Zero-margin deadlock ($\Delta\mathcal{L}_0=0$) |
| **`State-Merged RB-PTM` (This Repo)** | **Discrete read/write tape + exact $\|Q\|$** | **$O(KT)$ linear** | **Beyond CFL (tested Type-1)** | **Hypothesis recombination (Thm. 1)** | **`0.011%` KV-Pointer unmasking** |

---

## Key Empirical Results (All Multi-Seed, Including Honest Failure Boundaries)

### 1. PTM Core Evaluation: Beyond-CFL (`E5`), 10× Extrapolation (`E3-B`), & Causal Pointer Surgery (`E2`)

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
- **10-Seed Dual-Mode Audit (`E3-A`, 20 runs on `ambig_mix`)**: Honestly observes **`50% (5/10)`** dual-mode convergence at both `K_train=4` and `K_train=16` (the remaining single-mode seeds `~0.47` still outperform `ND-Stack 0.96` and `DeltaNet 1.03` by 2×).

![E2 Factored Surgery, E3-A 10-Seed Audit, E3-B 10x Extrapolation](./figures/fig_adv1_p0_surgery_extrapolation.png)

### 2. Theory-Motivated Frozen `124M GPT-2` (`E4a-KV`) & Real Python 3.12 Code (`E4b`)

Keeping **100% of pretrained `GPT-2 (124M)` weights frozen** ($V = 50,257$), unmasking 1 discrete KV slot in the top-8 layers jumps `D4` zero-shot accuracy from `5.0% → 87.5%` (native $\Delta\mathcal{L}_0 \gg 0$). Training only a **`14,593`-parameter (`0.011%`)** discrete pointer controller across 3 seeds recovers unseen-lexicon English SVA by **+40% to +73%** with **zero catastrophic forgetting**:

| Model (`124M GPT-2` 100% Frozen) | Trainable Params | Held-Out Prose PPL ↓ | `D=0` | `D=1` | `D=2` | **`D=3` (OOD)** | **`D=4` (OOD)** | **`D=5` (OOD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GPT-2 Full-Attn` *(Ceiling, $O(T^2)$)* | `0` | `61.4` | `1.000` | `1.000` | `1.000` | `0.992` | `1.000` | `0.958` |
| `StreamingLLM-W4` *(Zero-Shot)* | `0` | `81.7` | `1.000` | `0.875` | `0.092` | `0.092` | `0.100` | `0.125` |
| `+ Continuous MLP Adapter` | `394,240` (`0.32%`) | `7,647.5` | `0.975` | `0.883` | `0.283` | `0.317` | `0.242` | `0.317` |
| `+ Random-MLP RB-PTM` *(Thm. 2: $\Delta\mathcal{L}_0=0$)* | `359,816` (`0.29%`) | `349.2` | `0.975` | `0.833` | `0.242` | `0.242` | `0.217` | `0.317` |
| **`+ KV-Pointer RB-PTM (Ours, 3-seed Med)`** | **`14,593` (`0.011%`)** | **`76.2`** | **`1.000`** | **`0.908`** | **`0.792`** | **`0.717`** | **`0.608`** | **`0.517`** |

- **Real Python 3.12 Standard Library (`E4b`, 714 files, 70/30 file-disjoint OOD `D >= 3`, $V=512$, 5 seeds)**: Smallest-parameter `Oracle-RB-PTM (214K)` achieves the lowest **`OOD-Deep PPL = 12.81`** (`Soft-Tape 13.31`, `RoPE-TF 15.87`, `DeltaNet 16.76`), while honestly exhibiting a narrow local-window (`W=2`) trade-off on non-paren closing accuracy (`NonP = 0.670` vs. `DeltaNet 0.847`).

![E4a Frozen 124M GPT-2 and E4b Real Python 3.12 Stdlib](./figures/fig_adv2_p1_real_gpt2_python.png)

### 3. Honest Failure Boundary Verification (`E1-B` Unbracketed Garden-Path & Theorem 2)

Masking illegal empty-stack `POP` (`E1-B`) cuts unbracketed reduced-relative Garden-Path OOD PPL (`V=1,040`) by **2×–16×** (`D1..D4 = 29.1 / 61.9 / 91.0 / 118.8` vs. `RoPE-TF 56.0 / 989.3 / 984.9`), yet `PtrS0 = 0.00` and `D1..D4 Agr ≈ 0.50` — quantitatively matching Theorem 2's competing-attractor criterion (the nearer 2-token `V_amb→N_pp` dependency at $m=2$ carries $>60\times$ numerator gradient dominance over the unanchored $m=4$ subject dependency with $p_0(4)=0.0519$).

![E5 Beyond-CFL Benchmarks and E1-B Garden-Path Phase Boundary](./figures/fig_adv3_e5_csl_e1_phase.png)

---

## Honest Limitations & Open Next Steps

1. **LLM Scale & Standard Public Benchmarks**: `E4a-KV` is a proof-of-concept on `124M GPT-2` with controlled unseen-lexicon SVA and held-out prose; validating multi-pointer (4–8 head) `KV-Pointer` on modern open-source LLMs (`Qwen-2.5` / `Llama-3`, 1B–8B) and public benchmarks (`BLiMP`, `WikiText-103` / `PG-19`, `RULER`) is the critical next step.
2. **Official Baseline Code Alignment**: `Stack-Attention TF`, `Looped-TF`, and `Gated-DeltaNet` in `E5` are self-contained clean re-implementations; formal submission requires strict alignment against authors' official repositories.
3. **Multimodal Convergence & Multi-Pointer Separation**: Improving `ambig_mix` dual-mode convergence beyond `50%` (e.g., antisymmetric action initialization / annealed beam exploration) and extending single-stack `Oracle-RB-PTM` to multi-pointer slots to address `E1-B` / `E4b`.

---

## Repository Structure & Quick Reproduction

```text
rb-ptm/
├── brief/     # 3-page Research Brief (PDF + XeLaTeX source)
├── docs/      # Full Phase-1 (07) & Phase-2 (08, incl. E7 proofs) technical reports
├── figures/   # 6 visually audited 300-DPI PNG figures
├── results/   # 15 complete multi-seed raw JSON logs
└── src/       # All models, E1-E5 + Deep 1-3 experiment scripts, analysis & plotting
```

```bash
pip install -r requirements.txt

# Instantly reproduce all E1-E5 multi-seed summary tables from archived JSON logs
python src/analyze_advanced.py results

# Re-run key GPU experiments (RTX 4090 / CUDA)
python src/exp_e2_clean_surgery.py --steps 1600 --seeds 0 1 2 3 4 --out results/e2_repro.json
python src/exp_e3_stability_extreme.py --part 3b --steps_3b 1000 --seeds_3b 0 1 2 3 4 --out results/e3b_repro.json
python src/exp_e4a_kv_pointer_gpt2.py --model_path openai-community/gpt2 --seeds 0 1 2 --out results/e4a_kv_repro.json
python src/exp_e4b_real_python_code.py --steps 1000 --seeds 0 1 2 3 4 --out results/e4b_repro.json
python src/exp_e5_chomsky_stackattn.py --tasks anbncn triple_copy pal_then_copy --steps 800 --seeds 0 1 2 3 4 --out results/e5_repro.json
```

## Selected References

- Doucet, de Freitas, Murphy & Russell, *Rao-Blackwellised Particle Filtering for Dynamic Bayesian Networks*, UAI 2000.
- Fearnhead & Clifford, *On-line Inference for Hidden Markov Models via Particle Filters*, JRSS-B 2003.
- Huang & Sagae, *Dynamic Programming for Linear-Time Incremental Parsing*, ACL 2010.
- Maddison et al., *Filtering Variational Objectives*, NeurIPS 2017.
- DuSell & Chiang, *Learning Context-free Languages with Nondeterministic Stack RNNs*, CoNLL 2020; *Stack Attention*, ICLR 2024.
- Delétang et al., *Neural Networks and the Chomsky Hierarchy*, ICLR 2023.
- Nowak, Svete, Du & Cotterell, *On the Representational Capacity of Recurrent Neural Language Models*, EMNLP 2023.
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)*, ICLR 2024.
- Yang, Kautz & Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025.
- Fan, Du, Ramchandran & Lee, *Looped Transformers for Length Generalization*, ICLR 2025.
