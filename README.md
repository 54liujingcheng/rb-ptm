# Append-Only Discrete Tape Search & `TapeKV` Exploratory Prototype `[ARCHIVED / DISCONTINUED]`

> **Archival & Correction Notice (2026-12-29):** This repository is **discontinued and archived** following an independent technical audit and a pre-registered 10-GPU verification suite ([`docs/14_audit_verification_and_archive.md`](./docs/14_audit_verification_and_archive.md)).
>
> Earlier versions of this README and historical reports (`docs/07`–`docs/13`, `brief/`) contained **overstated claims, misattributed causal mechanisms, mathematical flaws in Theorems 1–2, and implementation bugs** (hardcoded `merge_duplicates=True` in evaluation, a log-scale shift bug in `NDStackRNNLM`, polynomial hash collisions in state comparison, and 3 missing helper modules in `src/`). Those bugs have been patched in `src/`, all falsified or overstated claims are retracted below, and the full post-audit empirical record is preserved for transparency.

---

## 1. What Was Falsified or Retracted (Post-Audit)

Full 10-seed verification results (`10× RTX 3080 Ti`, [`src/exp_v_audit_verification.py`](./src/exp_v_audit_verification.py), [`results/results_v_audit_verification.json`](./results/results_v_audit_verification.json)):

1. **Duplicate State-Signature Merging (`Exp V1`):** Once `merge_duplicates` is properly disabled at both training and evaluation, exact element-wise merging gives **no statistically significant improvement** over an unmerged beam on `unmarked_copy` (`ww`) or `ambig_mix` (`ww ∪ ww^R`) under equal steps (`Wilcoxon p = 0.8457`), equal GPU time (`p = 0.6250–0.8457`), or against a wider unmerged beam `K=16` (`p = 0.6250–0.6953`, where `no_merge_K16_wide` achieves `10/10` pass rate on `unmarked_copy` vs. `8/10` for `exact_merge_K8`).
2. **Orthogonal Symmetry-Breaking Attribution (`Exp V2`):** Single-factor decomposition on `ambig_mix` (10 seeds, fixed 1,000 steps, frozen `seed=3003` evaluator) shows orthogonal initialization alone (`only_symbreak_K4`) yields only `2/10` (`med_KL = 0.4685` vs. baseline `1/10`). The actual driver of stability is **valid-token action-entropy + Gumbel exploration** (`only_entropy_K4`: `9/10` both branches `< 0.25`, `med_KL = 0.1366`), reaching `10/10` with `K=8` and **merging disabled**.
3. **Theorems 1 & 2 (Retracted):** Concrete counterexamples refute lossless finite-beam merging (`K=1`: `1/9` vs. `2/9`, plus nonlinear `act_net` breaking multi-step equivalence) and the strict FIVO variational lower-bound claim (deterministic Top-K truncation + renormalization can overestimate marginal likelihood, e.g. `0.9 > 0.58`). The Motzkin asymptotic prefactor also missed a factor of 3, and zero initial margin gradient does not prove permanent deadlock.
4. **Architecture Scope & Complexity Claims (Retracted):** The Layer-1 model is an **append-only discrete tape model with an explicit copy channel and 5 fixed pointer actions** — not a general Probabilistic Turing Machine. Exact element-wise comparison in the dense PyTorch implementation is not strict $O(KT)$. Claims of "first beyond-CFL extrapolation" (delimited copy was already shown in prior work such as Delétang et al., ICLR 2023 and DuSell & Chiang, ICLR 2023), "zero variance", and "zero-forgetting universal LLM KV compression" are withdrawn.
5. **Generalization Failures (`Exp V3B`):**
   - **Zero-shot unseen alphabet (`{3..6} → {7..10}`):** `0.0%` exact-match (`~30.2%` token acc) for both original and symbol-agnostic controllers (`in_oh=0`), because the closed-vocabulary base emission table suppresses unseen symbols during the write phase and hijacks particle weights.
   - **Zero-shot rule recombination (`ambig_mix → www` / `w w^R w`):** `0.0%` third-segment exact match (despite `86–87%` token acc), as the model strongly predicts `EOS` after segment 2.

---

## 2. What Empirically Held Up (Narrow Scope)

### Layer 1: Append-Only Discrete Tape Model (`~2,285` Params, `Exp V1 / V2 / V3`)

| Benchmark (`L_train <= 24`, `L_test = 50..76` unless noted) | `single_K1` | `no_merge_K8` (No Merge) | `exact_merge_K8` | `no_merge_K16_wide` |
| :--- | :---: | :---: | :---: | :---: |
| **`unmarked_copy` (`ww`, 10 seeds)** — Med KL (`<0.25` pass) | `0.8176` (`0/10`) | **`0.1763`** (`8/10`) | `0.1978` (`8/10`) | `0.1765` (**`10/10`**) |
| **`unmarked_copy`** — Open-Loop Free-Gen EM / EOS (`L=50..76`) | `0.0% / 0.0%` | `85.9% / 85.9%` | `85.9% / 85.9%` | `84.4% / 84.4%` |
| **`unmarked_copy`** — `L=200..230` (`8.3×`) Med KL / Free-Gen EM | `0.8488` / `0.0%` | `0.2146` / `70.3%` | `0.2436` / `76.6%` | **`0.2068`** / `71.9%` |
| **`ambig_mix` (`ww ∪ ww^R`, 10 seeds)** — Med KL (BOTH `<0.25`) | `0.8229` (`0/10`) | **`0.1255`** (**`10/10`**) | `0.1227` (`9/10`) | `0.1229` (`9/10`) |
| **`ambig_mix`** — Open-Loop Free-Gen EM / EOS (`L=50..76`) | `0.0% / 0.0%` | `29.7% / 48.4%` | `31.2% / 46.9%` | **`42.2% / 50.0%`** |

- **Additional verified stress tests (`no_merge_K8`, 5 seeds):**
  - **1-Bit-Corrupted Negative Recognition (`unmarked_copy`):** `100.0%` pairwise accuracy at both `L=60` (ROC-AUC `94.9%`, margin `+8.14 nats`) and `L=200` (ROC-AUC `90.7%`, margin `+8.06 nats`).
  - **Zero-Shot Distractor Insertion (`w + c + w`):** `98.6%` second-half token accuracy, `64.6%` exact second-half match.
  - **Equal-Sample Comparison vs. Bug-Fixed `NDStackRNNLM` (`Exp V3A`, `51,200` samples, 5 seeds):** `FixedExactNDStackRNNLM` (verified `3.70e-08` vs. brute force) scored `0.8925 / 1.2173 / 0.8878` on `unmarked_pal / unmarked_copy / ambig_mix` within `800` steps (single LR, reflecting lower sample efficiency rather than theoretical impossibility on CFL `unmarked_pal`). On `unmarked_pal` (5 seeds), `exact_merge` solved `5/5` (`0.0968`) vs. `1/5` (`0.7831`) for `no_merge` at `K=8`; wider unmerged beams were not tested on `unmarked_pal`.

### Layer 2: `TapeKV` Exploratory LLM KV-Cache Prototype (Mechanistically Separate from Layer 1)

Layer-2 scripts (`exp_a100_4*` through `exp_a100_7*`) implement lightweight KV-cache selection heuristics on frozen LLMs (`Qwen2.5-3B`, `Meta-Llama-3.1-8B`). They are **independent engineering prototypes**, not discrete Turing machines, and should be evaluated separately from Layer 1:
- On 6-task `THUDM/LongBench` (`n=50`/task, `KV <= 512`, `docs/12`–`docs/13`), single-pass `TapeKV 2.5` (`48.52` @ `484 MB` on Llama-3.1-8B-Instruct) substantially improves over `StreamingLLM` (`25.39`) with flat $O(1)$ prefill memory (`313 MB` at `64K` for `U1+U3`), but remains ~10 points behind $O(L^2)$ full-prefill `SnapKV-512` (`58.69`).
- Comparisons against learned KV selectors (`KVzip`, `KV Policy`, `LKV`) and full official long-context suites (`RULER`, `InfiniteBench`) were not completed prior to archival.

---

## 3. Repository Structure & Reproducing the Post-Audit Verification

```text
rb-ptm/
├── docs/
│   ├── 14_audit_verification_and_archive.md   # Primary post-audit report & retractions (READ THIS FIRST)
│   └── 07..13_*.md                            # Historical pre-audit reports (superseded by doc 14)
├── brief/                                     # Historical pre-audit 3-page brief (superseded by doc 14)
├── figures/                                   # Historical figures
├── results/
│   ├── results_v_audit_verification.json      # Post-audit Exp V1/V2/V3 raw 10-GPU verification logs
│   └── *.json                                 # Historical experiment logs
└── src/
    ├── exp_v_audit_verification.py            # Bug-free pre-registered verification suite + unit tests
    ├── rb_ptm_core.py                         # Patched: exact tape equality + fixed NDStackRNNLM shift
    ├── exp_deep1_chomsky_rbptm.py             # Patched: merge_duplicates propagated to evaluator
    └── ...                                    # All standalone scripts (missing helper modules restored)
```

```bash
pip install -r requirements.txt

# Run mandatory pre-flight unit tests only (~2 seconds)
python src/exp_v_audit_verification.py --parts unit_only

# Reproduce full post-audit Exp V1 + V2 + V3 suite (auto-uses available CUDA GPUs)
python src/exp_v_audit_verification.py --parts v1 v2 v3 --n_seeds 10 --steps_3a 800 --out results/results_v_audit_verification.json
```

## Selected References

- Doucet, de Freitas, Murphy & Russell, *Rao-Blackwellised Particle Filtering*, UAI 2000; Maddison et al., *FIVO*, NeurIPS 2017.
- Huang & Sagae, *Dynamic Programming for Linear-Time Incremental Parsing*, ACL 2010; Fearnhead & Clifford, JRSS-B 2003.
- DuSell & Chiang, *Nondeterministic Stack RNNs*, CoNLL 2020; *The Surprising Computational Power of Nondeterministic Stack RNNs*, ICLR 2023; *Stack Attention*, ICLR 2024.
- Delétang et al., *Neural Networks and the Chomsky Hierarchy*, ICLR 2023.
- Zhang et al., *H2O*, NeurIPS 2023; Xiao et al., *StreamingLLM*, ICLR 2024; Li et al., *SnapKV*, NeurIPS 2024; Tang et al., *Quest*, ICML 2024; Bai et al., *LongBench*, ACL 2024.
