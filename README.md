# State-Merged Rao-Blackwellized Probabilistic Turing Machines (`RB-PTM`) & Zero-Forgetting KV-Pointer Grafting for Frozen LLMs

> **Research Prototype & Reproducible Artifact** — Exploring exact discrete-tape probabilistic Turing machines (`State-Merged Beam-FIVO RB-PTM`) and ultra-lightweight (`0.011%` parameters) zero-forgetting KV-pointer grafting on frozen pretrained LLMs (`124M GPT-2`), backed by **760+ multi-seed RTX 4090 D runs** and **two formal mathematical theorems**.

- **Executive 3-Page Research Brief (PDF)**: [`brief/RB_PTM_Research_Brief.pdf`](./brief/RB_PTM_Research_Brief.pdf)
- **Full Technical Reports (Chinese)**:
  - Phase-2 Advanced Suite (`E1–E5` + `E7` Formal Proofs): [`docs/08_RB_PTM_Advanced_Experiments_and_Theory.md`](./docs/08_RB_PTM_Advanced_Experiments_and_Theory.md)
  - Phase-1 Deep Studies (`Study 1–3`, Ablations & White-Box State Extraction): [`docs/07_RB_PTM_Deep_Experimental_Report.md`](./docs/07_RB_PTM_Deep_Experimental_Report.md)

---

## Key Contributions & Verified Multi-Seed Results

### 1. Zero-Forgetting KV-Pointer Grafting on Frozen 124M `GPT-2` (`E4a-KV`, $V = 50,257$)

Keeping **100% of pretrained `GPT-2 (124M)` weights frozen**, attaching a **`14,593`-parameter (`0.011%`)** discrete pointer controller that selectively unmasks a single historical KV slot in the top-8 layers recovers long-range subject-verb agreement across **unseen real English nouns** (`D = 2..5` adversarial opposite-number PP attractors) by **+40% to +73%** over `StreamingLLM-W4`, while **improving** held-out real English prose perplexity (`81.7 → 76.2`, zero catastrophic forgetting vs. `7,647.5` for a 394K continuous MLP adapter).

| Model (124M GPT-2 100% Frozen) | Trainable Params | Held-Out Prose PPL ↓ | `D=0` | `D=1` | `D=2` | **`D=3` (OOD)** | **`D=4` (OOD)** | **`D=5` (OOD)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `GPT-2 Full-Attn` *(Ceiling, $O(T^2)$)* | `0` | `61.4` | `1.000` | `1.000` | `1.000` | `0.992` | `1.000` | `0.958` |
| `StreamingLLM-W4` *(Zero-Shot)* | `0` | `81.7` | `1.000` | `0.875` | `0.092` | `0.092` | `0.100` | `0.125` |
| `+ Continuous MLP Adapter` | `394,240` (`0.32%`) | `7,647.5` | `0.975` | `0.883` | `0.283` | `0.317` | `0.242` | `0.317` |
| `+ Random-MLP RB-PTM` *(Thm. 2a $\Delta\mathcal{L}_0=0$)* | `359,816` (`0.29%`) | `349.2` | `0.975` | `0.833` | `0.242` | `0.242` | `0.217` | `0.317` |
| **`+ KV-Pointer RB-PTM (Ours, 3-seed Med)`** | **`14,593` (`0.011%`)** | **`76.2`** | **`1.000`** | **`0.908`** | **`0.792`** | **`0.717`** | **`0.608`** | **`0.517`** |

![E4a Frozen 124M GPT-2 and E4b Real Python 3.12 Stdlib](./figures/fig_adv2_p1_real_gpt2_python.png)

### 2. 10× Extrapolation (`L <= 240`) & Beyond-CFL Separation vs. 2024 `Stack-Attention TF` (`E3-B`, `E5`)

Trained solely on `L <= 24` with **2,285 parameters** (42×–95× smaller than baselines), `State-Merged RB-PTM` extrapolates 10× to `L <= 240` and decisively separates Type-1 Context-Sensitive Languages (CSL) from Type-2 differentiable-stack architectures (`Stack-Attention TF`, ICLR 2024; `Looped-TF`, ICLR 2025):

| Benchmark (Trained on `L <= 24`, Exact Token KL ↓, 5-Seed Median) | `RoPE-TF` (157K) | `Looped-TF` (118K) | `DeltaNet` (96K) | `Stack-Attn TF` (217K) | **`RB-PTM` (2.3K, Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **E5: $a^n b^n c^n$** (`OOD-Far L<=96`) | `0.6597` | `0.7513` | `2.1128` | `1.0377` | **`0.3319`** *(zero decay)* |
| **E5: $w w w$** (`OOD-Far L<=96`, unmarked 3-pass copy) | `3.4679` | `2.5277` | `1.6102` | `2.2954` | **`0.1460`** *(5/5: `0.149±0.005`)* |
| **E5: $w w^R w$** (`OOD-Far L<=96`, intra-string LIFO→FIFO) | `1.8059` | `2.3887` | `1.6726` | `1.8361` | **`0.6539`** *(best: **`0.0988`**)* |
| **E3-B: Unmarked Palindrome** (**10× `L<=240`**) | `2.6422` | — | `1.9728` | — | **`0.0919`** *(best: **`0.0485`**)* |
| **E3-B: Unmarked Copy** (**10× `L<=240`**) | `5.7377` | — | `1.4041` | — | **`0.1947`** *(5/5 zero failure)* |
| **E3-B: Cross-Serial NL** (**10× `L<=240`**) | `3.6527` | — | `4.1009` | — | **`0.6337`** *(best: **`0.2345`**)* |

![E5 Beyond-CFL Benchmarks and E1-B Garden-Path Phase Boundary](./figures/fig_adv3_e5_csl_e1_phase.png)

### 3. White-Box Causal Pointer Surgery (`E2`), Real Python 3.12 Code (`E4b`), and Formal Theorems (`E7`)

- **Factored 4-Way White-Box Causal Surgery (`E2`, 5 seeds)**: On OOD `SynSem-DualOOD` (`D=3..5`, $V=1,040$), base agreement is **`0.9958`** (`PtrS0 = 0.9841`). Nulling the pointer collapses accuracy to chance (**`0.4792`**); single-variable pointer swaps achieve **`PureNumFlip = 0.9958`** with **`ObjSemKeep = 1.0000`** (5/5) and **`PureClsFlip = 0.9916`** with **`NumKeep = 0.9916`**.
- **Real Python 3.12 Standard Library (`E4b`, 714 files, file-disjoint OOD `D >= 3`, 5 seeds)**: Smallest-parameter `Oracle-RB-PTM (214K)` achieves the best **`OOD-Deep PPL = 12.81`** (`Soft-Tape 13.31`, `RoPE-TF 15.87`, `DeltaNet 16.76`), while candidly reporting its narrow `W=2` local-context trade-off on non-paren closing accuracy (`NonP = 0.670`).
- **Formal Theory (`E7`, see [`docs/08_RB_PTM_Advanced_Experiments_and_Theory.md`](./docs/08_RB_PTM_Advanced_Experiments_and_Theory.md))**:
  - **Theorem 1**: Zero-approximation posterior & marginal-likelihood invariance, strict Top-$K$ retention dominance ($S_K^{\text{merge}} \ge S_K^{\text{raw}}$), and exponential-to-polynomial Motzkin path collapse ($\Omega(3^m / (K m^{3/2}))$) of exact duplicate-configuration merging.
  - **Theorem 2**: Exact score-function zero-margin deadlock ($\Delta\mathcal{L}_t = 0 \implies \nabla_u \mathcal{L} \equiv 0$), Motzkin survival barrier ($p_0(m) = \Theta(m^{-3/2})$), sample-complexity bound $\Omega(N_{\text{lex}} m^{3/2} / (e^\Delta - 1))$, and competing-attractor capture criterion quantitatively explaining both `E4a-KV`'s breakthrough and `E1-B`'s honest boundary (`D1..D3 PPL` cut 2×–16× while `PtrS0 = 0.00`).

![E2 Factored Surgery, E3-A 10-Seed Audit, E3-B 10x Extrapolation](./figures/fig_adv1_p0_surgery_extrapolation.png)

---

## Repository Structure

```text
rb-ptm/
├── brief/
│   ├── RB_PTM_Research_Brief.pdf                     # 3-page Executive Research Brief (PDF)
│   └── RB_PTM_Research_Brief.tex                     # XeLaTeX source
├── docs/
│   ├── 08_RB_PTM_Advanced_Experiments_and_Theory.md  # Full E1-E5 + E7 Theorems & Proofs
│   └── 07_RB_PTM_Deep_Experimental_Report.md         # Phase-1 Deep Studies 1-3 & White-Box States
├── figures/                                          # 6 visually audited 300-DPI PNG figures
├── results/                                          # 14 complete multi-seed raw JSON logs
└── src/                                              # All models, experiments, analysis & plotting scripts
```

## Quick Reproduction

```bash
pip install -r requirements.txt

# 1. Instantly verify all multi-seed summary tables from archived JSON logs
python src/analyze_advanced.py results

# 2. Reproduce key GPU experiments (RTX 4090 / CUDA)
python src/exp_e2_clean_surgery.py --steps 1600 --seeds 0 1 2 3 4 --out results/e2_repro.json
python src/exp_e3_stability_extreme.py --part 3b --steps_3b 1000 --seeds_3b 0 1 2 3 4 --out results/e3b_repro.json
python src/exp_e4a_kv_pointer_gpt2.py --model_path openai-community/gpt2 --seeds 0 1 2 --out results/e4a_kv_repro.json
python src/exp_e4b_real_python_code.py --steps 1000 --seeds 0 1 2 3 4 --out results/e4b_repro.json
python src/exp_e5_chomsky_stackattn.py --tasks anbncn triple_copy pal_then_copy --steps 800 --seeds 0 1 2 3 4 --out results/e5_repro.json
```

## Selected References

- Maddison et al., *Filtering Variational Objectives*, NeurIPS 2017.
- DuSell & Chiang, *Learning Context-free Languages with Nondeterministic Stack RNNs*, CoNLL 2020; *Stack Attention*, ICLR 2024.
- Delétang et al., *Neural Networks and the Chomsky Hierarchy*, ICLR 2023.
- Nowak, Svete, Du & Cotterell, *On the Representational Capacity of Recurrent Neural Language Models*, EMNLP 2023.
- Xiao et al., *Efficient Streaming Language Models with Attention Sinks (StreamingLLM)*, ICLR 2024.
- Yang, Kautz & Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025.
- Fan, Du, Ramchandran & Lee, *Looped Transformers for Length Generalization*, ICLR 2025.
