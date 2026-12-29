# Post-Audit Verification Report & Archival Notice (`Exp V1 / V2 / V3`)

> **Project Status: ARCHIVED / DISCONTINUED (2026-12-29)**
> Following an independent code, mathematical, and empirical audit, we ran a bug-free, pre-registered verification suite ([`src/exp_v_audit_verification.py`](../src/exp_v_audit_verification.py)) across 10× NVIDIA RTX 3080 Ti GPUs (raw logs: [`results/results_v_audit_verification.json`](../results/results_v_audit_verification.json)). Several core claims from earlier project documents (`docs/07`–`docs/13` and `brief/`) did not survive controlled testing or contained mathematical counterexamples and implementation bugs. Those claims are formally retracted below, the code bugs have been patched, and the project is now archived.

---

## 1. Summary of Retracted / Falsified Claims

| Earlier Claim (Pre-Audit Docs `07`–`13` & `brief/`) | Audit & Verification Finding | Status |
| :--- | :--- | :--- |
| **Duplicate state-signature merging is a core driver of performance** | `exp_deep1_chomsky_rbptm.py:97` previously hardcoded `merge_duplicates=True` during evaluation. With both train & eval switches cleanly matched across 10 seeds (`Exp V1`), exact merging yields **no statistically significant gain** over unmerged beams on `unmarked_copy` or `ambig_mix` (Wilcoxon `p = 0.625–0.846`), and underperforms a wider unmerged beam (`K=16`) on pass rate and free-generation EM. | **Falsified / Retracted** |
| **Orthogonal symmetry-breaking initialization (`SymmetryBrokenRBPTM`) drove `ambig_mix` from `4/10 → 10/10`** | Single-factor decomposition (`Exp V2`, 10 seeds, fixed 1,000 steps, frozen `seed=3003` evaluator) shows `only_symbreak_K4` achieves only `2/10` (`med_KL = 0.4685`), nearly identical to `base_K4_nomerge` (`1/10`). The actual driver is **action-entropy + Gumbel exploration** (`only_entropy_K4`: `9/10` BOTH branches `< 0.25`, `med_KL = 0.1366`), reaching `10/10` with `K=8` and **merging turned off**. | **Misattributed / Corrected** |
| **Theorem 1 (lossless finite-beam merging) & Theorem 2 (strict FIVO lower bound, Motzkin constant, permanent deadlock)** | Concrete counterexamples show: (a) finite-beam merging loses paths pruned earlier (`K=1`: `1/9` vs `2/9`), and nonlinear `act_net` breaks multi-step equivalence; (b) deterministic Top-K truncation + renormalization can overestimate true marginal likelihood (`0.9 > 0.58`), so it is **not** a strict variational lower bound; (c) the Motzkin asymptotic prefactor missed a factor of 3 (`3√3 / (2√π)` rather than `√3 / (2√π)`); (d) zero initial emission margin gradient does not prove permanent optimization deadlock. | **Retracted** |
| **General Probabilistic Turing Machine with strict $O(KT)$ complexity & zero hash collisions** | The Layer-1 model is an **append-only discrete tape model with an explicit copy channel and 5 fixed pointer actions**, not a general Turing machine (no arbitrary overwrite or multi-step internal computation). The original hash signature (`% 1000003`) collided on pairs such as `3345` vs `4435`; exact element-wise comparison requires $O(K^2 T^2)$ work in the current dense PyTorch implementation (not strict $O(KT)$). | **Retracted / Scoped** |
| **"First beyond-CFL length extrapolation" / "Zero variance" / "Zero forgetting" / "95.3% universal LLM KV compression"** | Delétang et al. (ICLR 2023) and DuSell & Chiang (ICLR 2023) already demonstrated delimited copy beyond CFL; `w w w` KL had std `0.0048` (not zero variance); early `E5` training length upper bound was `30` (`n=2..10`, 3 segments), not `24`; Layer-2 `TapeKV` is a separate KV-cache routing heuristic (not a Turing machine) and does not establish universal "zero forgetting" across standard long-context tasks. | **Retracted** |
| **Unbiased comparison against `NDStackRNNLM`** | The earlier `NDStackRNNLM` implementation in `rb_ptm_core.py:656–668` had a log-scale shift bug on pop closures (returning `0.5238` instead of exact `10/18 = 0.5556` at step 2 with zero parameters) and received `4×` fewer training samples (`bs=32, 600 steps`) than the tape model (`bs=64, 1,200 steps`). | **Bug Fixed & Re-Tested** |
| **General algorithmic / alphabet-agnostic induction** | On zero-shot unseen alphabet (`{3,4,5,6}` train → `{7,8,9,10}` test), both the original model and a symbol-agnostic controller (`in_oh=0`) score **`0.0%` EM** (`~30.2%` token accuracy) because the closed-vocabulary base emission table assigns near-zero likelihood to unseen symbols during the write phase, hijacking particle weights. Zero-shot 2-segment → 3-segment recombination (`ambig_mix → www / w w^R w`) also scores **`0.0%` full-segment EM**. | **Limitation Confirmed** |

---

## 2. Pre-Flight Unit Tests (All Passed Before Verification Runs)

All checks ran on CUDA (`RTX 3080 Ti`) prior to `Exp V1 / V2 / V3`:

1. **Exact Element-Wise Tape Equality**: Distinguishes `3345` vs `4435` (`eq == False`, `0%` hash collisions).
2. **Fixed `NDStackRNNLM` vs. Exact Brute-Force Path Enumeration (`t = 1..4`)**:
   - All-zero parameters (`Q=1, G=2`, step 2 analytical target `10/18 = 0.555556`): `max |chart - brute_force| = 4.05e-08`.
   - Random non-zero parameters (`Q=2, G=2`): `max |chart - brute_force| = 3.70e-08`.
3. **Vectorized vs. Step-by-Step Reference `ExactAppendTapeModel`**:
   - `merge=False`: `lp_err = 2.38e-07`, `ll_err = 0.00e+00`, `grad_err = 2.42e-08`.
   - `merge=True`: `lp_err = 2.38e-07`, `ll_err = 0.00e+00`, `grad_err = 7.45e-09`.

---

## 3. Verified Empirical Results (`10× RTX 3080 Ti`, `results_v_audit_verification.json`)

### 3.1 `Exp V1`: Multi-Path Beam (`K > 1`) vs. Exact State Merging (10 Seeds `0..9`, Matched Train & Eval Switches)

Trained on `L <= 24` (`1,000` steps, batch `64`; `no_merge_K8_tmatch` trained for measured equal GPU wall-clock time). Tested on frozen `seed=3003` (`128` strings, `L = 50..76`) and `seed=8888` (`48` strings, `L = 200..230`). `FreeEM / FreeEOS` denote **open-loop autoregressive generation** conditioned on `[BOS] + w + [seq[half]]` with zero teacher forcing for the remaining suffix + `EOS`.

#### Task A: `unmarked_copy` (`w w`, 10 Seeds)

| Configuration | `L=50..76` Med KL (IQR) | `<0.25` Pass | TF 2nd-EM / EOS | **Free-Gen EM / EOS** | `L=200..230` Med KL / **Free-Gen EM** | Med GPU Time (Steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_K1` (`K=1`, no merge) | `0.8176` (`0.0494`) | `0/10` | `0.0% / 0.0%` | `0.0% / 0.0%` | `0.8488` / `0.0%` | `175.8 s` (`1,000`) |
| `no_merge_K8` (`merge=False` both) | **`0.1763`** (`0.0195`) | `8/10` | `58.6% / 98.4%` | `85.9% / 85.9%` | `0.2146` / `70.3%` | `200.1 s` (`1,000`) |
| `exact_merge_K8` (`merge=True` both) | `0.1978` (`0.0807`) | `8/10` | `59.0% / 100.0%` | `85.9% / 85.9%` | `0.2436` / `76.6%` | `220.3 s` (`1,000`) |
| `no_merge_K16_wide` (`K_tr=16, K_ev=32`) | `0.1765` (`0.0735`) | **`10/10`** | `59.0% / 99.2%` | `84.4% / 84.4%` | **`0.2068`** / `71.9%` | `231.0 s` (`1,000`) |
| `no_merge_K8_tmatch` (equal GPU time) | `0.1820` (`0.0430`) | `8/10` | `58.6% / 98.0%` | **`87.5% / 87.5%`** | `0.2359` / `62.5%` | `230.1 s` (`1,101`) |

- **Paired tests (`exact_merge_K8 - control`)**:
  - vs. `no_merge_K8` (same steps): wins `6/10`, median diff `-0.0040`, mean diff `+0.0050`, Wilcoxon **`p = 0.8457`**.
  - vs. `no_merge_K8_tmatch` (equal GPU time): wins `6/10`, median diff `-0.0170`, Wilcoxon **`p = 0.8457`**.
  - vs. `no_merge_K16_wide`: wins `5/10`, median diff `+0.0034`, Wilcoxon **`p = 0.6250`**.
- **Cross-evaluation of `exact_merge_K8` weights**: disabling merging at test time changes median KL from `0.1978` to `0.1982` (median delta `+0.00058`); dropping beam width to `K=1` degrades KL to `1.2485`.

#### Task B: `ambig_mix` (`0.5 w w + 0.5 w w^R`, 10 Seeds)

| Configuration | `L=50..76` Med KL (Mean) | `copy / pal` Med KL | Overall `<0.25` | **BOTH `<0.25`** | **Free-Gen EM / EOS** | Med GPU Time (Steps) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `single_K1` | `0.8229` (`0.8169`) | `0.8197 / 0.8234` | `0/10` | `0/10` | `0.0% / 0.0%` | `189.1 s` (`1,000`) |
| `no_merge_K8` | `0.1255` (`0.1255`) | `0.1065 / 0.1411` | **`10/10`** | **`10/10`** | `29.7% / 48.4%` | `213.6 s` (`1,000`) |
| `exact_merge_K8` | `0.1227` (`0.1672`) | `0.1026 / 0.1426` | `9/10` | `9/10` *(seed 0 `pal=0.825`)* | `31.2% / 46.9%` | `231.5 s` (`1,000`) |
| `no_merge_K16_wide` | `0.1229` (`0.1278`) | `0.1014 / 0.1319` | `10/10` | `9/10` | **`42.2% / 50.0%`** | `231.6 s` (`1,000`) |
| `no_merge_K8_tmatch` | `0.1278` (`0.1287`) | `0.1129 / 0.1381` | **`10/10`** | **`10/10`** | `31.2% / 50.0%` | `226.6 s` (`1,084`) |

- **Paired tests (`exact_merge_K8 - control`)**: vs. `no_merge_K8` (`p = 0.8457`), vs. `no_merge_K8_tmatch` (`p = 0.6250`), vs. `no_merge_K16_wide` (`p = 0.6953`).
- **Cross-evaluation of `exact_merge_K8` weights**: disabling merging at test time changes median KL from `0.1227` to `0.1236` (median delta `+0.00001`); dropping to `K=1` degrades KL to `1.8796`.

---

### 3.2 `Exp V2`: Single-Factor Stability Decomposition on `ambig_mix` (10 Seeds, 1,000 Steps, Frozen `seed=3003` Evaluator)

Entropy regularization computed strictly over valid non-padding tokens.

| Variant | Med KL | `copy_kl` Med | `pal_kl` Med | Overall `<0.25` | **BOTH `<0.25`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base_K4_nomerge` | `0.4814` | `0.1288` | `0.7975` | `2/10` | `1/10` |
| `only_symbreak_K4` (orthogonal + trans init only) | `0.4685` | `0.1248` | `0.7885` | `2/10` | `2/10` |
| `only_K8_nomerge` (`K=4 → K=8` only) | `0.4746` | `0.1396` | `0.7634` | `4/10` | `4/10` |
| `base_K4_exactmerge` (exact merge only) | `0.3247` | `0.1185` | `0.4995` | `5/10` | `4/10` |
| **`only_entropy_K4`** (**valid-token entropy + Gumbel only**, `K=4`, no merge, no symbreak) | **`0.1366`** | **`0.1123`** | **`0.1550`** | **`9/10`** | **`9/10`** |
| **`full_recipe_nomerge`** (`K=8` + symbreak + entropy/Gumbel, **no merge**) | **`0.1255`** | **`0.1065`** | **`0.1411`** | **`10/10`** | **`10/10`** |
| `full_recipe_exactmerge` (full recipe + exact merge) | `0.1227` | `0.1026` | `0.1426` | `9/10` | `9/10` |

---

### 3.3 `Exp V3A`: Equal-Sample Comparison vs. Fixed `NDStackRNNLM` (`800 × 64 = 51,200` Samples, 5 Seeds, `L = 50..76`)

| Task | `FixedExactNDStack` (`129.6K`) | `RoPE-TF` (`156.6K`) | `Gated-DeltaNet` (`96.0K`) | `append_tape_nomerge` (`2,285p`) | `append_tape_exactmerge` (`2,285p`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `unmarked_pal` *(CFL)* | `0.8925` (`0.0%` EM) | `1.3836` (`0.0%`) | `1.0486` (`0.0%`) | `0.7831` (`1/5` pass) | **`0.0968`** (`5/5`, `56.2%` EM) |
| `unmarked_copy` *(CSL)* | `1.2173` (`0.0%` EM) | `2.2325` (`0.0%`) | `1.1710` (`0.0%`) | **`0.1503`** (`56.2%` EM) | `0.1760` (`55.2%` EM) |
| `ambig_mix` | `0.8878` (`0.0%` EM) | `1.1814` (`0.0%`) | `0.9948` (`0.0%`) | **`0.1427`** (`17.7%` EM) | `0.1453` (`20.8%` EM) |

*Scope notes*:
- Even with the Lang-chart scale bug fixed (`3.70e-08` vs. brute force), `FixedExactNDStackRNNLM` did not converge on `unmarked_pal` within `51,200` samples (`800` steps, single LR `3e-3`). This reflects higher sample efficiency of the explicit pointer/copy tape prior under small step budgets, **not** an impossibility result for nondeterministic stacks on `unmarked_pal` (CFL).
- On `unmarked_pal` (5 seeds), `exact_merge` solved `5/5` vs. `1/5` for `no_merge` at `K=8` (`800` steps), suggesting merging can occasionally assist palindrome search when exploration/beam diversity is limited; however, we did not test wider unmerged beams or tuned exploration on `unmarked_pal`, and merging showed zero gain across 10 seeds on `unmarked_copy` and `ambig_mix`.

---

### 3.4 `Exp V3B` & Stress Tests (5 Seeds, `no_merge_K8` Unless Noted)

- **Length Extrapolation Curve (`unmarked_copy`, `L = 20 → 200`)**:
  - `L=20`: KL `0.1909`, Free-Gen EM/EOS `93.8%`, TF-EOS `100.0%`
  - `L=40`: KL `0.2217`, Free-Gen EM/EOS `84.4%`, TF-EOS `100.0%`
  - `L=60`: KL `0.2244`, Free-Gen EM/EOS `90.6%`, TF-EOS `100.0%`
  - `L=100`: KL `0.2104`, Free-Gen EM/EOS `87.5%`, TF-EOS `100.0%`
  - `L=200` (`8.3×` train length): KL `0.2209`, Free-Gen EM/EOS `59.4%`, TF-EOS `100.0%`
- **Hard 1-Bit-Corrupted Negative Recognition (`unmarked_copy`)**:
  - `L=60`: Pairwise accuracy **`100.0%`**, ROC-AUC `94.9%`, median log-likelihood margin `+8.14 nats`.
  - `L=200`: Pairwise accuracy **`100.0%`**, ROC-AUC `90.7%`, median margin `+8.06 nats`.
- **Zero-Shot Distractor Insertion (`w + c + w`, trained only on `w w`)**:
  - Second-half token accuracy `98.6%`, exact second-half EM `64.6%`.
- **Zero-Shot Unseen Rule Recombination (`ambig_mix` → `w w w` / `w w^R w`) — FAILED ON FULL EM**:
  - `w w w`: seg-2 token acc `96.4%`, seg-3 token acc `87.2%`, **seg-3 full EM `0.0%`**.
  - `w w^R w`: seg-2 token acc `89.0%`, seg-3 token acc `86.6%`, **seg-3 full EM `0.0%`**.
- **Zero-Shot Unseen Alphabet (`{3,4,5,6}` → `{7,8,9,10}`) — FAILED**:
  - `original_symbol_aware_ctrl`: Seen EM `68.8%` (`98.3%` tok) → **Unseen EM `0.0%` (`30.5%` tok)**.
  - `symbol_agnostic_ctrl` (`in_oh` zeroed): Seen EM `67.2%` (`98.9%` tok) → **Unseen EM `0.0%` (`30.2%` tok)**.

---

## 4. Layer-1 vs. Layer-2 Separation (`TapeKV` Exploratory Prototype)

Earlier documents combined Layer-1 (small append-only discrete tape models for formal languages) and Layer-2 (`TapeKV 1.0 / 2.0 / 2.5`, lightweight KV-cache selection heuristics on frozen LLMs) into a single "RB-PTM" narrative. These are **mechanistically distinct systems** and should not be conflated.

For Layer-2 (`docs/10`–`docs/13`), earlier evaluations remain archived as exploratory engineering logs, with the following explicit caveats:
- On official 6-task `THUDM/LongBench` (`docs/12`–`docs/13`), single-pass `TapeKV 2.5` (`48.52` on Llama-3.1-8B-Instruct) trails full-prefill `SnapKV-512` (`58.69`) by ~10 points in accuracy while trading off prefill peak memory (`313–484 MB` vs. `4.4 GB` at 12K).
- Learned KV-cache selection literature (e.g., `KVzip`, `KV Policy`, `LKV`) and full official long-context suites (`RULER`, `InfiniteBench`, end-to-end decode throughput under equal total cache bytes) were not systematically benchmarked before discontinuation.

---

## 5. Code Fixes Applied in This Archival Commit

1. Copied the 3 missing helper modules (`exp_prop3_no_ptm.py`, `exp_probe_b2_honest.py`, `exp_probe_b_strict_no_ptm.py`) into `src/` so every script in `src/` runs standalone without outer workspace path hacks.
2. Fixed hardcoded `merge_duplicates=True` in `src/exp_deep1_chomsky_rbptm.py` and propagated `merge_duplicates=merge_d` in `src/exp_deep2_ablations_mechanistics.py`.
3. Fixed the `NDStackRNNLM` cumulative log-scale shift bug and replaced modulo-hash equality with exact element-wise equality in `src/rb_ptm_core.py`.
4. Added the pre-registered verification suite `src/exp_v_audit_verification.py` and raw verification results `results/results_v_audit_verification.json`.
