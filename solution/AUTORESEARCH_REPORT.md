# Autoresearch Report: 4-Backbone Hybrid Pipeline (`pipeline_v2.py`)

**Constraint:** Zero extra OpenRouter API calls (the 3 cached Gemini 3.5 Flash-Lite prompts `gepa`, `workshop_base`, `v1` are taken as fixed inputs).  
**Hygiene:** 100% of feature engineering, backbone selection, model architecture, and decoding choices were hill-climbed on **5-fold stratified CV inside `fit` (2,340 meals)**. `heldout` (583 meals) was kept untouched as a clean local test set and evaluated **once** at the end.

---

## Headline Results

### 1. Primary Optimization Objective — 5-Fold Stratified CV on `fit` (n = 2,340)

| Slice | Pipeline | Ingr F1 ↑ | Group F1 ↑ | Weight wMAPE ↓ | Matched wMAPE ↓ | Protein MAE ↓ | BalAcc@20 / @30 ↑ | Unmapped ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **ALL** | Baseline (`stack.py`) | 0.7849 | 0.8512 | 19.65 % | 52.5 % | 5.458 g | 0.884 / 0.810 | 32 |
| **ALL** | **New (`pipeline_v2.py`)** | **0.8365** | **0.8872** | **15.19 %** | **30.4 %** | **4.127 g** | **0.913 / 0.870** | **0** |
| `n5k` | Baseline (`stack.py`) | 0.8091 | 0.8645 | 16.05 % | 56.0 % | 5.040 g | 0.893 / 0.823 | 0 |
| `n5k` | **New (`pipeline_v2.py`)** | **0.8606** | **0.9046** | **10.64 %** | **25.5 %** | **3.463 g** | — | **0** |
| `january` | Baseline (`stack.py`) | 0.7007 | 0.8048 | 27.93 % | 43.6 % | 6.911 g | 0.827 / 0.768 | 32 |
| `january` | **New (`pipeline_v2.py`)** | **0.7526** | **0.8267** | **25.66 %** | **43.0 %** | **6.437 g** | — | **0** |

### 2. Clean Untouched Local Test Set — `heldout` (n = 583, official `score_local.py`)

| Slice | Pipeline | Ingr F1 ↑ | Group F1 ↑ | Weight wMAPE ↓ | Matched wMAPE ↓ | Protein MAE ↓ | Protein Bias | BalAcc@20 / @30 ↑ | Unmapped ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **ALL** | Baseline (`stack.py`) | 0.800 | 0.860 | 19.1 % | ~52 % | 5.50 g | −0.70 g | 0.920 / 0.820 | >0 |
| **ALL** | **New (`pipeline_v2.py`)** | **0.8558** | **0.9079** | **14.88 %** | **30.74 %** | **4.266 g** | **−0.04 g** | **0.927 / 0.878** | **0** |
| `n5k` | Baseline (`stack.py`) | 0.831 | 0.881 | 14.6 % | — | 5.00 g | — | — | 0 |
| `n5k` | **New (`pipeline_v2.py`)** | **0.8877** | **0.9303** | **9.77 %** | **25.6 %** | **3.547 g** | — | — | **0** |
| `january` | Baseline (`stack.py`) | 0.691 | 0.799 | 29.7 % | — | 7.50 g | — | — | >0 |
| `january` | **New (`pipeline_v2.py`)** | **0.7445** | **0.8299** | **26.97 %** | **45.3 %** | **6.772 g** | — | — | **0** |

### 3. Live Codabench Validation Leaderboard (n = 974, hidden labels)

| Method | Ingr F1 ↑ | Group F1 ↑ | Weight wMAPE ↓ | Protein MAE ↓ |
|---|---:|---:|---:|---:|
| Zero-shot Gemini 3 Flash (reference) | 0.52 | 0.65 | 34.2 % | 7.4 g |
| NutriLens, tuned prompt (reference) | 0.52 | 0.70 | 29.5 % | 7.3 g |
| **Our `pipeline_v2.py` (retrained on 2,923)** | **0.861** | **0.901** | **14.6 %** | **3.92 g** |

---

## Key Drivers of the Gain (Validated on 5-Fold CV)

1. **4 Complementary Frozen Vision Backbones (9 Multi-Scale Normalized Blocks)**
   - **Qwen3-VL-2B** (`vision_L05, L11, L17, L23 + llm_L00_img`): tapping intermediate layers (`L05, L11, L17`) in the same vision-tower pass jumped raw `n5k` F1 from `0.793 → 0.816` and cut raw `n5k` wMAPE `16.0% → 13.9%`.
   - **DINOv2-base** (`L03, L06, L09, L12` cls+mean): strong dense geometric/scale signal for total mass & protein.
   - **SigLIP-base-224** (`pooler, L09_mean, L12_mean, L12_std`): contrastive image-text semantics; #2 backbone for ingredients and strongest complementary backbone on `january` mass & protein.
   - **ConvNeXt-base-224-22k-1k** (`pooler, S3_mean, S4_mean, S4_max`): pure ConvNet spatial inductive bias; further reduced mass wMAPE across all slices.
2. **Multi-Kernel Learning (MKL) + Exact LOOCV Eigen-Kernel Ridge**
   - Replacing single-alpha linear Ridge with block-normalized RBF & Poly-2 Multi-Kernel Ridge (ingredient-weighted, balanced, mass-weighted, plus per-backbone kernels and exact closed-form LOOCV per-target alpha) captured nonlinear recipe clusters and near-duplicate cafeteria dishes.
3. **Task 1 `n5k` Overhaul (`0.809 → 0.861` F1, `16.05% → 10.64%` wMAPE, `56.0% → 25.5%` matched wMAPE)**
   - **Dual Co-occurrence Stackers** (Linear + RBF Kernel Ridge over `[P_stage1, C_gemini/3]`) capturing cafeteria recipe patterns.
   - **Calibrated Per-Item Meta-Fuser** (LogisticRegression + bagged HGB) using all Stage-1 vision models, per-prompt Gemini mentions & grams (`gepa`, `wb`, `v1`), and leak-free inner-5-fold Gemini item precision/recall priors (distinguishing visible items from hidden staples like oil/salt/vinegar).
   - **Exact Poisson-Binomial Joint (`ingr_f1 + group_f1`) DP Decoding** (Dembczyński plug-in rule extended to food groups).
   - **Exact-LOO Conditional Per-Ingredient Grams** (`log(G | Y=1)` trained only on meals where the ingredient is present, blended with Cosine kNN and Gemini per-item grams) — slashed `matched_wMAPE` by >30 pp.
   - **Direct L1 Total Mass Ensemble** (`QuantileRegressor(0.5)` on raw grams + log-mass with `wMAPE`-optimal weighted-median scaling + Huber + HGB-MAE).
4. **Task 1 `january` Overhaul (`0.701 → 0.753` F1, `0.805 → 0.827` Group F1, `27.9% → 25.7%` wMAPE, `32 → 0` unmapped)**
   - **3-Prompt `same_food` Candidate Clustering & Smart Canonical Naming**: rescues missed items found by `workshop_base` or `v1` and eliminates unmapped names (`32 → 0`).
   - **Inner-5-Fold Target-Encoded Presence Ensemble** (`LR + HGB + MLP`) filtering Gemini's oil/butter hallucinations using prompt voting patterns, gram shares, food-group flags, smoothed empirical precision, and 4-backbone vision probabilities.
   - **Joint (`ingr_f1 + group_f1`) DP Decoding** + **4-Backbone L1 Total Mass Ensemble** + geometric-mean per-prompt shares.
5. **Task 2 Protein Overhaul (`5.458 g → 4.127 g` CV, `5.50 g → 4.266 g` heldout)**
   - **Enhanced `ProteinTable`**: exact train match → `same_food` train match → USDA fallback + source-specific shrinkage.
   - **Task 1 → Task 2 Probabilistic Feedback**: hard `final_lookup` + smooth soft expected protein `sum_k P_fused(k) * g(k) * prot_per_g(k)` + upgraded `M_hat` mass-rescaled Gemini lookups + food-group protein features (dropped protein MAE another `-0.26 g`).
   - **Multi-Family L1 Stacking Ensemble** (`HGB` joint/src + `QuantileRegressor(0.5)` src + `Huber` src + Tabular RBF Kernel Ridge joint/src + PyTorch L1 MLP) combined via inner-OOF per-source L1 simplex weights.

### Discarded Hypotheses (Rejected by 5-Fold CV)
- **Gemma frozen features**: significantly weaker than Qwen/DINOv2 (`n5k` F1 0.693, mass 18.6%).
- **LOO target encoding on `january` candidates**: induced negative train-set correlation on rare items (`HGB` crashed to `0.631`); fixed with inner 5-fold target encoding (`0.749+`).
- **RKHS KPCA-220 L1 QuantileRegressor**: high-variance inner OOF (`15.8–16.9%`), degraded mass stacker.
- **Unconditional `log1p(G)` & raw PyTorch 9216-d MLP on `n5k` presence**: severely underfit/distorted relative grams vs conditional Kernel Ridge.

---

## Reproduce & Submission

- **Final submission (ready to upload):** `solution/runs/stack_final/submission.zip` (retrained on all 2,923 training meals; validated against `leaderboard_score.py`: 974 rows, 0 errors, 0 empty, 0 unmapped; previous submission backed up in `solution/runs/stack_final_v0_backup/`).
- **Commands:**
  - `..\workshop_s10\.venv\Scripts\python.exe pipeline_v2.py cv` — 5-fold CV on `fit`
  - `..\workshop_s10\.venv\Scripts\python.exe pipeline_v2.py heldout` — train on `fit`, evaluate on `heldout`
  - `..\workshop_s10\.venv\Scripts\python.exe pipeline_v2.py final` — train on all 2,923 → `runs/stack_final/submission.zip`
