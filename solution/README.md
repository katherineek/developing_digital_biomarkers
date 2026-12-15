# Solution: Task 1 (ingredients + grams) and Task 2 (protein)

Three versions of the same idea: Gemini 3.5 Flash-Lite lists the ingredients with grams and a protein
estimate (3 prompts, answers cached), and small models trained on frozen image/text features of similar
training meals correct those answers. All three use the same cached Gemini answers (no new API calls).

| Pipeline | What it is | Held-back protein MAE (583 meals) |
|---|---|---|
| `pipeline_simple.py` | **the pipeline in the report**: 4 steps, one similarity model (kernel ridge), CPU only, ~1.5 min for 5-fold CV | 4.65 g |
| `pipeline_v3.py` (`--backbones 2b`) | best-performing version: Qwen3-VL + DINOv2-518 + MiniLM, several kernels, a small neural net | 3.98 g |
| `pipeline_v2.py` | earlier 4-backbone version (Qwen3-VL, DINOv2, SigLIP, ConvNeXt), multi-stage stacking | 4.27 g |

Design notes: [SIMPLE_REPORT.md](SIMPLE_REPORT.md) (simple pipeline), [SIMPLIFICATION_REPORT.md](SIMPLIFICATION_REPORT.md) (v2 → v3).

Python: `../workshop_s10/.venv/Scripts/python.exe` · keys from `../.env` (`OPENROUTER_API_KEY`), see the top-level README.

## Reproduce

| Step | Command | Notes |
|---|---|---|
| 1. Gemini answers | `python predict.py --prompt gepa,workshop_base,v1 --split fit` (then `heldout`, `val`, `test`) | cached in `cache/calls/`; reruns are free. Call dates and settings in `runs/g35fl__*/meta.json` |
| 2. Image features | `python extract_features.py qwenfast --split val`, `python autoresearch/gpu_extract_siglip384.py dinov2-b518`, `python autoresearch/extract_test_features.py ...` | frozen encoders, no training; training features for Qwen ship with the workshop cache |
| 3. Text features | `python autoresearch/extract_gemini_text.py` | MiniLM embeddings of the cached Gemini answers |
| 4a. Simple pipeline | `python pipeline_simple.py cv` / `heldout` / `final_test` | `final_test` writes `runs/stack_simple_test/submission.zip` |
| 4b. Pipeline v3 | `python pipeline_v3.py cv --backbones 2b` / `heldout` / `final` | `final` writes `runs/stack_final/submission.zip` |
| 4c. Pipeline v2 | `python pipeline_v2.py cv` / `heldout` / `final` | needs `autoresearch/extract_extra_backbones.py` for SigLIP/ConvNeXt |
| Ablation | `python ablation.py` | protein MAE with one part removed, paired bootstrap CI -> `runs/ablation/` |
| Report figure | `python ../report/make_results_figures.py` | Bland-Altman + predicted vs true -> `report/fig_agreement.pdf` |

## Files

| File | What |
|---|---|
| `pipeline_simple.py`, `pipeline_v3.py`, `pipeline_v2.py` | the three pipelines |
| `ablation.py` | ablation study of the simple pipeline (report, Table 5) |
| `predict.py` | Gemini calls, parallel and cached; writes `runs/<run>/answers.jsonl` + `meta.json` |
| `extract_features.py`, `autoresearch/extract_*.py`, `autoresearch/gpu_extract_siglip384.py` | frozen feature extraction |
| `autoresearch/cv_eval.py`, `autoresearch/fast_utils.py` | folds, official scoring, shared helpers |
| `common.py`, `post.py` | paths, splits, model client, answer parsing |
| `prompts/` | the three prompts used (`gepa` = optimised, `workshop_base` = baseline, `v1` = dietitian) |
| `runs/stack_simple_heldout/protein_heldout.csv` | per-meal held-back predictions of the simple pipeline (all report numbers on held-back meals) |
| `runs/ablation/` | per-meal cross-validation predictions and the ablation summary |
| `runs/stack_simple_test/`, `runs/stack_final*/` | submitted predictions (validation + class test) |
| `runs/stack_dev_v2/`, `runs/stack_dev_v3_2b/` | held-back predictions of v2 and v3 |

Rule: tune only on `fit` (5-fold CV); `heldout` is scored once at the end; never tune on validation or class data.
