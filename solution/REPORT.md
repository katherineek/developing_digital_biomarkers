# Status report: hybrid pipeline for Task 1 + protein (2026-12-02)

## Result

All numbers: trained on the 2,340 **fit** meals, scored on the 583 **heldout** training meals with the
official `score_local.py`. Leaderboard references are scored on the hidden validation set, so they are
only roughly comparable.

| Method | Ingredient F1 ↑ | Group F1 ↑ | Weight wMAPE ↓ | Protein MAE ↓ |
|---|---|---|---|---|
| No-skill baseline (leaderboard) | 0.19 | 0.27 | 49.8 % | 14.6 g |
| Zero-shot Gemini 3 Flash (leaderboard) | 0.52 | 0.65 | 34.2 % | 7.4 g |
| NutriLens, tuned prompt (leaderboard) | 0.52 | 0.70 | 29.5 % | 7.3 g |
| Gemini 3.5 Flash-Lite alone (ours; GEPA prompt, protein from v1) | 0.61 | 0.73 | 31.0 % | 7.6 g |
| Frozen Qwen features + ridge head alone (ours) | 0.71 | 0.78 | 21.2 % | 6.8 g |
| **Hybrid (ours)** | **0.80** | **0.86** | **19.1 %** | **5.5 g** |

Hybrid per source: n5k (cafeteria) 0.83 / 0.88 / 14.6 % / 5.0 g; january (everyday) 0.69 / 0.80 / 29.7 % / 7.5 g.
Protein decision metric (balanced accuracy): 0.92 at 20 g, 0.82 at 30 g. Protein bias −0.7 g.
Heldout was used to choose settings, so expect the leaderboard to come out slightly lower.

**Submission ready (not uploaded):** `runs/stack_final/submission.zip`, the same pipeline retrained on all
2,923 training meals. Format checked: 974 rows, valid dicts, protein ≥ 0. Predicted weights, item counts and
protein per source match the training distribution.

## Architecture

```
photo ─┬─ Gemini 3.5 Flash-Lite × 3 prompts ──► ingredients+grams, protein guess   (frozen, API)
       └─ Qwen3-VL-2B vision tower ──► 3072-d features                              (frozen, local)
              ├─ head B: ridge, trained on n5k meals, 200-ingredient vocabulary ─► presence, grams, total
              └─ head A: ridge, trained on all meals ─► total weight
Task 1  n5k     : fusion LR(head-B prob, #Gemini prompts naming the item) ≥ 0.40 → grams from head B
        january : Gemini GEPA names; total = 0.93 × √(Gemini total × head-A total)
Task 2  protein : gradient boosting (MAE loss) on 14 inputs: Gemini protein ×3, ingredient-lookup
                  protein ×3, Gemini grams ×3, head-A total, final-list lookup, ridge(features→protein), source
```
- **Features:** `vision_L23`, the last vision block mean-pooled over patches (1024-d), plus `llm_L00_img`, the
  merger output, i.e. the image tokens as the LLM receives them, mean-pooled (2048-d).
- **Stacking inputs are out-of-fold:** within the training data, every head prediction used to train the
  fusion and protein models comes from a head that didn't see that meal.
- **Protein per gram:** from the training labels' own components, with the USDA FNDDS database as fallback.

## What was tested (all on heldout)

| Question | Finding |
|---|---|
| Prompt variants v1–v4, workshop GEPA, workshop baseline (150 meals, then 583) | Flat: 0.52–0.61 ingredient F1. GEPA best overall and on january; source hints (v4) hurt |
| Temperature 0 vs 1 | No difference beyond noise; kept 0 (reproducible) |
| Features: DINOv2-base vs Qwen vision vs Qwen merger vs combos | Qwen vision + merger best (ingredient F1 0.71); DINOv2-base 0.64 |
| Head: ridge vs logistic vs MLP; vocabulary 120/200/300; threshold | Ridge, 200, 0.40, **trained on n5k only** for n5k photos (0.828) |
| Head on january photos | Poor (0.38), so Gemini handles january |
| Fusion with Gemini mentions (n5k) | +0.003 ingredient F1, +0.004 group F1 (small) |
| January grams: Gemini vs blended with head total | wMAPE 32.7 % → 29.7 % with a 50/50 geometric blend |
| Protein model variants (loss, trees, extra PCA features) | All within ±0.05 g; squared loss worse (6.0 g) |

## Cost and reproducibility
- Gemini: 3,897 photos × 3 prompts plus experiments, about **$6.3** on OpenRouter. All answers are cached.
  Every run's `meta.json` records the model, settings, prompt hash, UTC call times, tokens and cost.
- Qwen features for validation: extracted locally on CPU (~1 h). They match the workshop's training
  features exactly (cosine 1.000).
- **Rules:** the benchmark rules name the Gemini *free tier*. We used the same model through paid
  OpenRouter. This should be stated in the report.

## Open ideas (not done)
- Upload `submission.zip` to get the real leaderboard score (5 uploads a day).
- January photos are the weak spot (F1 0.69, wMAPE 30 %, protein 7.5 g). Options: a stronger VLM just for
  them (e.g. Gemini 3 Flash), or fusion for january too.
- Class data (released 25.11): run the same pipeline, then the protein decision metrics (sensitivity/specificity at 20/30 g).
- For the report: ablation table above, error analysis (which ingredients are missed, e.g. invisible oil/salt).
