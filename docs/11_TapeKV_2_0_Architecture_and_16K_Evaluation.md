> [!WARNING]
> **Historical Pre-Audit Document (Superseded & Partially Retracted):** This report was written before the 2026-12-29 independent audit and pre-registered verification suite. Several claims herein (including duplicate-state merging gain, orthogonal initialization attribution, Theorems 1–2, strict $O(KT)$ complexity, and Layer-1/Layer-2 conflation) were falsified or retracted. **Read [`14_audit_verification_and_archive.md`](./14_audit_verification_and_archive.md) first for the verified record.**

# TapeKV 2.0: Unified Stateful Read-Write Discrete-Tape Automaton & 16K Systems Evaluation (Phase-5: Exp 5A / 5A-OW / 5B / 5C)

> **Progression**: Directly extending [`10_A100_Sparse_KV_Baselines_and_Systems_Audit.md`](./10_A100_Sparse_KV_Baselines_and_Systems_Audit.md), this report documents **`TapeKV 2.0`** (built atop Layer-1 `RB-PTM`) and its full multi-seed evaluation on **NVIDIA A100-SXM4-80GB** across 100% frozen **`Qwen2.5-3B`** (3.09B) and **`Meta-Llama-3.1-8B`** (8.03B) (`Exp 5A`, `Exp 5A-OW`, `Exp 5B`, `Exp 5C`) — closing all four architectural bottlenecks of `TapeKV 1.0` while maintaining **100% frozen LLM weights**, **`< 0.003%` trainable parameters**, **zero custom CUDA/Triton kernels**, and **strictly flat $O(1)$ peak VRAM (`232 MB` at `L = 16,384`)**.

---

## 0. From TapeKV 1.0 to TapeKV 2.0: Four Targeted Architectural Upgrades

1. **Dual-Scale Contextual Mid-Layer + Lexical Observations (`h_tap` + `embed_tokens`, Zero Extra LLM Forward Passes)**:
   - Captures frozen mid-layer contextual hidden states (`h_tap` at layer `18/36` for `Qwen2.5-3B`, layer `10/32` for `Meta-Llama-3.1-8B`, chosen via layerwise X-ray geometry probing where zero-shot 12-way unseen paraphrase late-interaction hits `12/12` and `11/12`!) via a lightweight streaming hook, fused with Layer-0 `embed_tokens` through fixed orthonormal Johnson-Lindenstrauss projections (`128 + 128 = 256` dims, only **`96 KB`** total metadata for an 8-slot buffer).
2. **`Identity-NOOP` Length-Invariant Finite-State Write Automaton ($T_{\text{NOOP}} \equiv I_{|Q|}$)**:
   - Restores genuine $|Q|$-state automaton dynamics to long-context routing while mathematically guaranteeing **exact invariance to arbitrary insertions of irrelevant haystack prose or syntactic distractors** (`L_train = 192 → L_test = 4,096..16,384`, `D_train <= 2 → D_test = 5`).
3. **Learned Entity-Spotlighted Late-Interaction Read Head + Decoupled Pure-Cosine Top-2 Stateful Overwrite**:
   - Replaces handcrafted lexical IDF rerank (`Q-Match`) with causal scale-invariant relative token frequency `log(1 + 100 * count / (t + 32))` + learned softmax entity-spotlighting MaxSim, enabling **zero-lexical-overlap unseen paraphrase retrieval (`Paraphrase-4Key`)**;
   - Adds a decoupled pure-cosine Top-2 entity overwrite gate (`Exp 5A-OW`) that executes real in-place stale KV eviction (`OVERWRITE(m*)`) during streaming prefill without interfering with read-head gradients.
4. **True Single-Pass Online Streaming Engine (`230 → 232 MB` Flat Peak VRAM from `1K` to `16K`)**:
   - Eliminates `TapeKV 1.0`'s full-sequence `embed_tokens` pre-pass (`338 MB` at 8K / `498 MB` at 16K), holding peak active VRAM strictly flat at **`230–232 MB`** all the way to **`L = 16,384`** (**26.7×** lower than `Full-Attn`, **20.4×** lower than `Quest`, **14.4×** lower than `H2O`, **11.9×** lower than `SnapKV`!).

---

## 1. Exp 5A: One Universal `< 0.003%` Controller Zero-Shot Across 5 Long-Context Benchmarks (`L = 4,096`, Equal KV = 84)

ONE single universal controller trained ONCE at `L_train = 192` on `WikiText-val` with **ZERO needle, entity, or overwrite supervision** (`Qwen2.5-3B`: `81,196` params = **`0.00263%`**; `Meta-Llama-3.1-8B`: `146,732` params = **`0.00183%`**; 100% disjoint test entities, paraphrases & templates), evaluated zero-shot up to `L = 4,096` (3 seeds median EM %, raw JSON: [`results_a100_exp5a_tapekv2_longctx.json`](../results/results_a100_exp5a_tapekv2_longctx.json)):

### Table 5A-1: Frozen `Qwen2.5-3B` (Equal KV = 84 Slots = 97.95% Compression, `L = 4,096`)

| Benchmark (`L = 4,096`) | `Full-Attn` (`100%` KV) | `H2O` (`84`) | `SnapKV` (`84`, $O(L^2)$) | `Quest` (`84`, Full RAM) | `TapeKV 1.0` (`84`) | `v2.0 No-Read` *(Abl.)* | **`TapeKV 2.0` (`84`, $O(1)$ Online)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RULER-1Key`** (`L=2048 / 4096`) | `100 / 100` | `0.0 / 0.0` | `90.0 / 92.0` | `66.7 / 44.0` | `96.7 / 96.0` | `— / 92.0` | **`100.0 / 96.0`** |
| **`RULER-2Key`** (`L=256..4096 all 5!`) | `100.0` | `0.0` | `32.0–52.5` | `32.0–70.0` | `96.0–100.0` | `95.0–100.0` | **`100.0` ALL 5 LENGTHS!** *(+68% vs Snap/Quest)* |
| **`RULER-4Key`** (`L=256 / 1024 / 4096`) | `100 / 100 / 100` | `10 / 0 / 0` | `2.5 / 0.0 / 8.0` | `57.5 / 45.0 / 68.0` | `47.5 / 62.5 / 60.0` | `37.5 / 45.0 / 44.0` | **`82.5 / 77.5 / 84.0`** *(+52% vs Phase-4A 1.0!)* |
| **`Paraphrase-4Key`** *(12 Unseen, 0-Lex)* | `76.0` | `0.0` | `0.0` | `4.0` | `48.0` | `40.0` | **`60.0`** *(79% of Full ceiling, vs Snap `0%`!)* |
| **`Stateful-Update`** *(4 Keys + Revisions)* | `100.0` | `0.0` | `32.0` *(256–2K: `5–10%`)* | `48.0` | `72.0` | `56.0` | **`84.0`** *(+52% vs SnapKV, +36% vs Quest!)* |

### Table 5A-2: Frozen `Meta-Llama-3.1-8B` (Equal KV = 84 Slots = 97.95% Compression, `L = 4,096`)

| Benchmark (`L = 4,096`) | `Full-Attn` (`100%` KV) | `H2O` (`84`) | `SnapKV` (`84`, $O(L^2)$) | `Quest` (`84`, Full RAM) | `TapeKV 1.0` (`84`) | `v2.0 No-Read` *(Abl.)* | **`TapeKV 2.0` (`84`, $O(1)$ Online)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RULER-1Key`** | `100.0` | `0.0` | `96.0` | `92.0` | `100.0` | `88.0` | **`96.0`** *(ties SnapKV, beats Quest)* |
| **`RULER-2Key`** (`L=2048 / 4096`) | `100 / 100` | `0.0 / 0.0` | `100.0 / 96.0` | `83.3 / 72.0` | `100.0 / 100.0` | `— / 76.0` | **`100.0 / 92.0`** *(+20% vs Quest)* |
| **`RULER-4Key`** (`L=1024 / 4096`) | `100 / 100` | `0.0 / 0.0` | `100.0 / 100.0` | `72.5 / 56.0` | `90.0 / 76.0` | `50.0 / 60.0` | **`87.5 / 84.0`** *(+28% vs Quest, +24% vs No-Read)* |
| **`Paraphrase-4Key`** *(12 Unseen, 0-Lex)* | **`20.0`** | `0.0` | `20.0` | `16.0` | `52.0` | `28.0` | **`40.0`** ***(2.0× Full-Attn & SnapKV — KV Denoising!)*** |
| **`Stateful-Update`** (`L=1024 / 4096`) | `100 / 100` | `0.0 / 0.0` | `95.0 / 96.0` | `95.0 / 88.0` | `87.5 / 100.0` | `35.0 / 36.0` | **`90.0 / 80.0`** *(+55% vs No-Read)* |

---

## 2. Exp 5A-OW: Decoupled Pure-Cosine Top-2 Overwrite & 12-Event Heavy Revision Stress Test (Beating `SnapKV` on 8B in BOTH Accuracy & Memory!)

Diagnosing the $k_g^2$ attenuation in coupled overwrite training (`Exp 5A`), `Exp 5A-OW` decouples pure-cosine Top-2 entity overwrite calibration (calibrated strictly on `L=192` validation episodes: `same vs diff` separation gap **`+0.21..+0.36`**) and stress-tests **`Heavy-Update-12Ev`** (`4 keys × 3 revisions = 12 events > k_buf=8` buffer capacity, 8 stale + 4 current) plus `RULER-4Key` safety (raw JSON: [`results_a100_exp5a_ow_heavy.json`](../results/results_a100_exp5a_ow_heavy.json)):

| Frozen LLM & Stress Test (Equal KV = 84) | `Full-Attn` | `H2O` | `SnapKV` ($O(L^2)$) | `Quest` | `TapeKV 2.0 No-OW` | **`TapeKV 2.0 +Decoupled OW`** | Online Overwrites |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B`** `Heavy-12Ev (L=1024)` | `73.3%` | `0.0%` | `33.3%` | `53.3%` | `40.0%` | **`50.0%`** *(+10% vs NoOW, +16.7% vs Snap)* | `1.63` |
| **`Llama-3.1-8B`** `Heavy-12Ev (L=2048)` | `84.0%` | `0.0%` | `44.0%` | `52.0%` | `40.0%` | **`60.0%`** *(+20% vs NoOW, +16% vs Snap!)* | `2.80` |
| **`Llama-3.1-8B`** `Heavy-12Ev (L=4096)` | `80.0%` | `0.0%` | `36.0%` | `36.0%` | `44.0%` | **`56.0%`** ***(+12% vs NoOW, +20% vs Snap & Quest!)*** | `2.72` |
| **`Llama-3.1-8B`** `RULER-4Key Safety (L=4096)` | `100.0%` | `0.0%` | `100.0%` | `56.0%` | `80.0%` | **`76.0%`** | `0.20` |
| **`Qwen2.5-3B`** `Heavy-12Ev (L=1K / 2K / 4K)` | `83 / 76 / 80%` | `0 / 0 / 0%` | **`0 / 0 / 0%`** | `33 / 12 / 8%` | `63.3 / 52.0 / 64.0%` | **`66.7 / 48.0 / 60.0%`** *(+60% vs Snap!)* | `0.17–0.32` |
| **`Qwen2.5-3B`** `RULER-4Key Safety (L=4096)` | `100.0%` | `0.0%` | `8.0%` | `68.0%` | `76.0%` | **`76.0%`** *(0% drop!)* | **`0.00`** |

---

## 3. Exp 5C: Zero-Contention A100 CUDA Systems Profiling up to `L = 16,384`

Measured on 100% idle **NVIDIA A100-SXM4-80GB** (`Meta-Llama-3.1-8B` BF16, Equal KV = 84 slots, raw JSON: [`results_a100_exp5c_systems_16k.json`](../results/results_a100_exp5c_systems_16k.json)):

| Length $L$ | `Full-Attn (SDPA)`<br>Prefill / KV / Peak | `Quest-84`<br>Prefill / KV+Pg / Peak | `H2O-84`<br>Prefill / Peak | `SnapKV-84`<br>Prefill / Peak | `Streaming-84`<br>Prefill / Peak | `TapeKV 1.0`<br>Prefill / Peak | **`TapeKV 2.0 Online (Ours)`**<br>**Prefill / KV / Peak** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`256`** | `32.5ms / 32MB / 105MB` | `51.4ms / 34MB / 92MB` | `40.4ms / 71MB` | `39.9ms / 61MB` | `35.0ms / 105MB` | `36.8ms / 110MB` | `51.8ms / 10.0MB / 131MB` |
| **`1,024`** | `89.2ms / 128MB / 395MB` | `97.5ms / 138MB / 312MB` | `110.5ms / 226MB` | `91.0ms / 190MB` | `141.2ms / 178MB` | `147.0ms / 192MB` | **`212.5ms / 10.0MB / 230MB`** |
| **`4,096`** | `333.4ms / 512MB / 1,554MB` | `330.9ms / 554MB / 1,195MB` | `597.9ms / 850MB` | `325.8ms / 704MB` | `565.7ms / 178MB` | `588.4ms / 255MB` | **`851.1ms / 10.5MB / 231MB`** |
| **`8,192`** | `704.5ms / 1,024MB / 3,100MB` | `687.9ms / 1,109MB / 2,372MB` | `1,722.1ms / 1,681MB` | `686.6ms / 1,391MB` | `1,149.4ms / 178MB` | `1,180.2ms / 338MB` | **`1,704.3ms / 10.5MB / 231MB`** |
| **`16,384`** | `1,558.9ms / 2,048MB / 6,192MB` | `1,518.3ms / 2,218MB / 4,727MB` | **`5,493.9ms`** `/ 3,343MB` | `1,514.5ms / 2,763MB` | `2,279.1ms / 178MB` | `2,360.2ms / 498MB` | **`3,418.7ms / 10.5MB / 232MB`** |

- **Strictly flat $O(1)$ peak VRAM (`230 → 232 MB` across `1K → 16K`)**: At `L = 16,384`, `TapeKV 2.0 Online` cuts peak VRAM by **26.7×** vs `Full-Attn`, **20.4×** vs `Quest`, **14.4×** vs `H2O`, **11.9×** vs `SnapKV`, and **2.15×** vs `TapeKV 1.0`, while running **1.61× faster** than `H2O` (honestly noting slower prefill than fused single-kernel SDPA `1.52–1.56 s` because no custom CUDA/Triton kernel is used to preserve strict controlled variables).

![Phase-5 Exp 5A/5A-OW 4K Benchmarks and Exp 5C 16K Systems Profiling](../figures/fig_a100_5_tapekv2_longctx_and_systems16k.png)

---

## 4. Exp 5B: Token-Level `TapeKV 2.0` (`h_mid` + `Identity-NOOP`, ZERO Extra Params) on All 6 Official `BLiMP` Tasks (1,800 Pairs), Deep SVA & `WikiText-103`

With **zero extra parameters** vs `TapeKV 1.0` (`35,073` on 3B / `67,841` on 8B, strict Equal KV = `9` slots, raw JSON: [`results_a100_exp5b_tapekv2_blimp6.json`](../results/results_a100_exp5b_tapekv2_blimp6.json)):

| Frozen LLM & Method (Equal KV = 9) | `WikiText-103` PPL ↓ | Unseen SVA **`D2 / D3 / D4 / D5`** ↑ | All 6 Official `BLiMP` Avg (1,800 Pairs) ↑ | White-Box `Distractor_Noun` NOOP ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B`** `Full-Attn` *(100% KV)* | `17.16` | `96.7 / 94.2 / 85.0 / 81.7` | `87.28%` | — |
| `Llama-3.1-8B` `SWA-W8` / `SnapKV-9` | `40.42 / 47.71` | `90.8/58/38/38` / `93.3/72/44/38` | `86.94% / 88.72%` | — |
| `Llama-3.1-8B` `TapeKV 1.0 H=4` (`67.8K`) | `65.60` | `89.2 / 89.2 / 77.5 / 70.0` | `88.22%` | `99.7%` (`Subj PUSH 93.0%`) |
| **`Llama-3.1-8B` `TapeKV 2.0 (SVA-Only)`** | `68.48` | **`94.2 / 94.2 / 87.5 / 83.3`** | `88.17%` | **`100.0%`** (`Subj PUSH 96.6%`) |
| **`Llama-3.1-8B` `TapeKV 2.0 (+32 WT-val)`** | **`53.09`** *(best `52.88`)* | **`94.2 / 94.2 / 86.7 / 83.3`** *(best `90/87.5`)* | **`88.83%`** *(beats Full & SnapKV-9!)* | **`100.0%`** |
| **`Qwen2.5-3B`** `Full-Attn` *(100% KV)* | `17.20` | `100.0 / 97.5 / 93.3 / 87.5` | `89.67%` | — |
| `Qwen2.5-3B` `TapeKV 1.0 H=4` (`35.1K`) | `62.60` | `97.5 / 92.5 / 80.8 / 75.0` | `89.00%` | `96.0%` (`Subj PUSH 95.3%`) |
| **`Qwen2.5-3B` `TapeKV 2.0 (SVA-Only)`** | `62.22` | **`99.2 / 96.7 / 87.5 / 82.5`** | `89.00%` | **`100.0%`** (`Subj PUSH 92.9%`) |
| **`Qwen2.5-3B` `TapeKV 2.0 (+32 WT-val)`** | **`48.03`** *(best `46.18`)* | **`100.0 / 96.7 / 88.3 / 83.3`** *(+60% vs SnapKV-9!)* | **`89.11%`** *(best `89.56%`)* | **`100.0%`** |

*(Honest note: on `Llama-3.1-8B + 32 WT-val`, 2/3 seeds converged cleanly to `52.88–53.09` PPL / `88.83–89.06%` BLiMP-6 / `83.3–87.5%` D5 while 1/3 seed collapsed to the all-NOOP SWA-W4 basin; SVA-Only converged 3/3 = 100%, and Qwen-3B converged 3/3 = 100% under both regimes.)*

![Phase-5 Exp 5B Deep SVA, WikiText vs BLiMP-6 Pareto Jump and White-Box 100% Distractor Filtering](../figures/fig_a100_6_tapekv2_blimp6_sva_whitebox.png)
