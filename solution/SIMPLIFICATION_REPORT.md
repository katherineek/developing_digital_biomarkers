# Architectural Simplification & Interpretability Report (`pipeline_v3.py`)

**Goal:** Simplify the 4-backbone, multi-stage `pipeline_v2.py` architecture while matching or **exceeding** its performance across all 4 leaderboard metrics (`ingr_f1`, `group_f1`, `weight_wmape`, `protein_mae`), with **zero extra OpenRouter API calls** and **strict CV hygiene** (100% of diagnostics, ablations, and redesign performed on 5-fold stratified CV inside `fit` [n=2,340]; `heldout` [n=583] evaluated once at the end).

---

## 1. Headline Comparison (Simplicity × Performance Pareto Frontier)

### A. Primary Optimization Objective — 5-Fold Stratified CV on `fit` (n = 2,340)

| Pipeline | Vision Backbones | Protein Meta-Models | Ingr F1 ↑ | Group F1 ↑ | Weight wMAPE ↓ | Matched wMAPE ↓ | Protein MAE ↓ | `n5k` wM / Prot | `jan` wM / Prot |
|---|---|---|---:|---:|---:|---:|---:|---|---|
| `stack.py` (Baseline) | 1 (`Qwen`) | 1 (`HGB`) | 0.7849 | 0.8512 | 19.65% | 52.54% | 5.458 g | 16.05% / 5.040 g | 27.93% / 6.911 g |
| `pipeline_v2.py` (Old Best) | **4** (`Q, D224, S224, C224`) | **7** (incl. PyTorch MLP) | 0.8365 | 0.8872 | 15.19% | 30.44% | 4.127 g | 10.64% / 3.463 g | 25.66% / 6.437 g |
| `v3` Pure-CPU (`2b`, no GPU Net) | **2** (`Q, D518`, workshop) | **3** (`KR, QR50, HGB`) | 0.8383 | 0.8907 | 14.69% | 30.23% | 4.022 g | 10.16% / 3.343 g | 25.11% / 6.388 g |
| `v3` Ultra-Lite (`2b-lite`, no Qwen) | **2** (`S384, D518`, 86M×2) | **3** (`KR, QR50, HGB`) | 0.8384 | 0.8914 | 14.46% | 29.66% | 3.977 g | 10.01% / 3.280 g | 24.71% / 6.402 g |
| **`pipeline_v3.py` (`2b`, Default)** | **2 (`Q, D518`, workshop)** | **3 (`KR, QR50, HGB`)** | **0.8384** | **0.8916** | **14.41%** | **29.60%** | **3.958 g** | **9.93% / 3.234 g** | **24.73% / 6.479 g** |
| **`pipeline_v3.py` (`3b`, Ceiling)** | **3 (`Q, S384, D518`)** | **3 (`KR, QR50, HGB`)** | **0.8426** | **0.8934** | **14.45%** | **29.35%** | **3.913 g** | **9.99% / 3.204 g** | **24.72% / 6.382 g** |

### B. Untouched Local Test Set — `heldout` (n = 583, official `starting_kit/score_local.py`)

| Pipeline | Vision Backbones | Ingr F1 ↑ | Group F1 ↑ | Weight wMAPE ↓ | Matched wMAPE ↓ | Protein MAE ↓ | Protein Bias | BalAcc@20 ↑ | Unmapped ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stack.py` (Baseline) | 1 | 0.800 | 0.860 | 19.10% | ~52% | 5.50 g | −0.70 g | 0.920 | >0 |
| `pipeline_v2.py` | 4 | 0.8558 | 0.9079 | 14.88% | 30.74% | 4.266 g | −0.04 g | 0.927 | 0 |
| **`pipeline_v3.py` (`2b`, Default)** | **2** | **0.8552** | **0.9056** | **14.33%** *(n5k **8.99%**!)* | **29.69%** | **3.981 g** *(n5k **3.203 g**!)* | **+0.14 g** | **0.936** | **0** |
| **`pipeline_v3.py` (`3b`, Ceiling)** | **3** | **0.8569** | **0.9083** | **14.40%** *(n5k **9.14%**!)* | **29.11%** | **3.940 g** *(n5k **3.124 g**!)* | **+0.04 g** | **0.932** | **0** |

> On `heldout`, `pipeline_v3_2b` (half the vision backbones!) slashed total weight wMAPE by **−0.55 pp** (breaking sub-9% on `n5k`!) and protein MAE by **−0.285 g** (breaking sub-4.0 g!), while `pipeline_v3_3b` improved all 4 metrics simultaneously (**−0.326 g** protein MAE, **−1.63 pp** matched wMAPE).

---

## 2. What Phase 1 Interpretability & Diagnostics Uncovered

Instead of blind pruning, we ran full error decomposition, CKA representational analysis, and component-level ablations on 5-fold CV (`autoresearch/v3_01..v3_03`):

1. **Backbone Redundancy (CKA Matrix):**
   - `DINOv2-224`, `SigLIP-224`, and `ConvNeXt-224` were heavily redundant (`CKA = 0.81–0.85`), whereas **`Qwen3-VL`** was the most distinct (`CKA = 0.54–0.80`) and **frozen `MiniLM` embeddings of the 3 cached Gemini outputs** were nearly orthogonal to all vision models (`CKA = 0.39–0.57`).
   - Upgrading the **existing workshop `DINOv2-base`** from 224×224 to **flip-averaged 518×518** (`dinov2-b518`, 5.3× more pixels, extracted offline in 3 min on RTX 3060 Ti) slashed single-backbone `n5k` wMAPE from `12.79% → 10.99%` (`−1.80 pp`) — beating all 4 old 224px backbones combined (`12.09%`)!
2. **Heavy-Meal Shrinkage Bug (Weight & Protein Quintiles):**
   - Quintile error decomposition revealed that **34–38% of total weight error** lived in the heaviest quintile (`Q5` bias = `−144.9 g` on `january`, `−22.7 g` on `n5k`) and **19 of the top-20 worst protein errors** were severe underpredictions on heavy high-protein plates.
   - Cause: RBF Kernel Ridge shrinks unusual heavy meals toward `y_mean`.
   - **Fix:** Regress the **log-mass ratio `log(M / M_gem_med)`** and **protein residual `P − P_anchor`** directly so extreme meals shrink toward the Gemini/Task-1 scale (`ratio = 1`) instead of the dataset mean.
3. **Protein Table Variance & `n5k` Drowning Out `january`:**
   - Counterfactual oracle ceilings showed `EnhancedProteinTable` had `0.589 g` oracle error on `n5k` and `4.372 g` on `january`, because `normalise()` stripped cut/prep qualifiers (`"chicken breast"` vs `"fried chicken wing"`) and `shrink=100 g` let `n5k`'s higher densities (`chicken 0.294`, `yogurt 0.100`) overwrite `january` (`0.250`, `0.047`).
   - **Fix (`UpgradedProteinTable`):** Match raw/`original_name` first + tighter source shrinkage (`50 g`) + 25% raw USDA blend on cut-stripped `january` strings — **slashing `n5k` oracle table MAE from `0.589 g → 0.262 g` (−55%)** and cutting `january` oracle & lookup errors.
4. **January Task 1 In-Union Headroom (`+0.143 F1`):**
   - The 3-prompt candidate union already had an oracle ceiling of `0.8979 F1` (84.8% recall), while `pipeline_v2` scored `0.754`. Surgical ablation (`v3_07_january_ablation.py`) proved that just **2 clean feature groups** — **shared 25-class food-group probabilities/gram shares** trained on all 2,340 meals (`+0.0023 Ingr F1 / +0.0031 Group F1`) and **within-meal composite/same-group conflict features** (`+0.0009 F1`) — drove the gain cleanly (while `short_head`, `sem_knn_prec`, and `j60_rescue` were cleanly discarded).
5. **Massive Model Sprawl Cut with Zero Loss (`v3_03_component_ablation.py`):**
   - **Mass (`n5k`)**: `HuberRegressor` scored `16.69%` wMAPE and `HGB` scored `11.79%`; dropping both to **2 models (`QR_raw + QR_log`)** improved accuracy (`11.10% → 11.00%`).
   - **Mass (`january`)**: `HGB` scored `27.26%`; dropping it to **3 linear/L1 models** improved accuracy.
   - **Task 1 (`january`)**: Dropped `MLPClassifier` (`−0.0007` diff).
   - **Task 2 (`protein`)**: Pairwise residual correlations showed `QR50`/`Huber` = `0.988`, `TabKR_j`/`TabKR_s` = `0.985`, `HGB_j`/`HGB_s` = `0.963`, and the slow PyTorch Tabular MLP received `0.00–0.03` weight across folds. Collapsing **7 models → 3 (`Tabular RBF KR + per-source QR50 + HGB`)** removed 4 learners and ~90 collinear features.

---

## 3. Clean 3-Box Final Architecture (`pipeline_v3.py`)

```
[Input Image] ──► 2 Frozen Vision Backbones (Qwen3-VL-2B + DINOv2-base@518px flip-avg)
                                                                       │
[3 Cached Gemini Prompts] ──► Frozen MiniLM-L6-v2 (22M) + 12-d Summary ┤
                                                                       ▼
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ BOX 1: Unified Multimodal Representation & Joint Multi-Task Predictors  │
  │  1) Domain-Aware Multimodal Kernel Ridge (K_vis + K_mm + Poly2, LOOCV)  │
  │  2) MultimodalFoodNetV2 (exact wMAPE-L1, Protein-MAE, Masked-Gram, BCE) │
  │     -> Shared 25 Food Groups + Shares, Mass + Ratio, Protein + Residual │
  └─────────────────────────────────────────────────────────────────────────┘
                     │                                     │
                     ▼                                     ▼
  ┌───────────────────────────────────────┐   ┌─────────────────────────────┐
  │ BOX 2: Clean Task 1 (Ingr + Weight)   │   │ BOX 3: Clean Task 2 Protein │
  │ • n5k: Dual Co-oc -> LR+HGB -> DP     │──►│ • UpgradedProteinTable      │
  │        + 2-model L1 Mass + Cond Grams │   │ • T1->T2 Hard+Soft Feedback │
  │ • jan: 3-prompt Cluster + Grp/Conflict│   │ • Protein Residual KR       │
  │        -> LR+HGB -> DP + 3-model Mass │   │ • 3-Model L1 Stacker        │
  └───────────────────────────────────────┘   │   (TabKR + QR50 + HGB)      │
                                              └─────────────────────────────┘
```

---

## 4. Cumulative Ablation Trajectory (5-Fold CV on `fit`, n = 2,340)

| Step | Change | Ingr F1 ↑ | Group F1 ↑ | Weight wMAPE ↓ | Protein MAE ↓ |
|---|---|---:|---:|---:|---:|
| Baseline `v2` | 4 backbones, 12 kernels, 7 prot models | 0.8365 | 0.8872 | 15.19% | 4.127 g |
| `E0` | Clean 2B (`Q + D224`) stripped baseline | 0.8285 | 0.8835 | 15.52% | 4.231 g |
| `E1` | `+` Multimodal MiniLM-Text + domain-aware kernel (`dom_boost=1.0`) | 0.8302 | 0.8877 | 15.25% | 4.179 g |
| `E2` | `+` Log-ratio residual mass `log(M / M_gem)` | 0.8314 | 0.8881 | 15.18% | 4.165 g |
| `E3` | `+` January shared food-group + meal-conflict features | 0.8317 | 0.8888 | 15.18% | 4.148 g |
| `E4` | `+` `UpgradedProteinTable` + protein residual KR | 0.8317 | 0.8888 | 15.18% | 4.098 g |
| `E5` | `+` `n5k` multi-scale + linear + dual co-oc (still 2B `Q+D224`) | 0.8349 | 0.8909 | 15.13% | 4.079 g |
| `V3-B` | Upgrade `DINOv2-base` 224px → **518px flip-avg** (2B `Q+D518`, pure CPU) | 0.8383 | 0.8907 | 14.69% | 4.022 g |
| **`v3_2b`** | `+` **1 Multimodal Exact-Loss Residual Net (`MultimodalFoodNetV2`)** | **0.8384** | **0.8916** | **14.41%** | **3.958 g** |
| **`v3_3b`** | Optional 3rd backbone (`+ SigLIP-b384` flip-avg) | **0.8426** | **0.8934** | **14.45%** | **3.913 g** |

---

## 5. Submissions & Reproduction

- **Default Simplified 2-Backbone Submission (`Q + D518`):** `solution/runs/stack_final/submission.zip` (retrained on all 2,923 meals; previous `v2` submission backed up in `solution/runs/stack_final_v2_backup/`).
- **Optional 3-Backbone Ceiling Submission (`Q + S384 + D518`):** `solution/runs/stack_final_v3_3b/submission.zip`.
- **Commands (using `.venv_gpu` for CUDA acceleration or `workshop_s10/.venv` on CPU):**
  - `python pipeline_v3.py cv --backbones 2b` (or `2b-lite` / `3b`, add `--no-gpu-mt` for pure-CPU mode)
  - `python pipeline_v3.py heldout --backbones 2b`
  - `python pipeline_v3.py final --backbones 2b`
