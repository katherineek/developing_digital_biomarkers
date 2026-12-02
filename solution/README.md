# Solution: Task 1 (ingredients + grams) and Task 2 (protein)

Hybrid of a VLM (Gemini 3.5 Flash-Lite) and a small model trained on frozen Qwen3-VL vision features.
Built on `../workshop_s10/foodlab` (VLM wrappers, leaderboard scoring, USDA DB, heads).
Results and design: see [REPORT.md](REPORT.md).

Python: `../workshop_s10/.venv/Scripts/python.exe` · keys from `../.env` (`OPENROUTER_API_KEY`)

## Reproduce the submission

| Step | Command | Notes |
|---|---|---|
| 1. Gemini answers | `python predict.py --prompt gepa,workshop_base,v1 --split heldout` (then `fit`, `val`) | cached in `cache/calls/`; reruns are free |
| 2. Validation features | `HF_HUB_OFFLINE=1 python extract_features.py qwenfast --split val` | ~1 h on CPU; training features ship in `../workshop_s10/cache/features/qwen.npz` |
| 3. Honest estimate | `python stack.py dev` | train on fit split, score on heldout (583 meals) |
| 4. Submission | `python stack.py final` | train on all 2,923 meals -> `runs/stack_final/submission.zip` |
| Check | `python ../starting_kit/score_local.py --data ../food_benchmark --predictions runs/stack_dev/heldout_predictions.csv` | official scorer |

## Files

| File | What |
|---|---|
| `stack.py` | **the full pipeline** (heads, fusion, January weight correction, protein model) |
| `predict.py` | Gemini calls through OpenRouter, parallel, cached; writes `runs/<run>/answers.jsonl` + `meta.json` (model, settings, call dates, tokens, cost) |
| `extract_features.py` | frozen Qwen3-VL vision features (vision tower only; identical to the workshop features, cosine 1.000) |
| `common.py`, `post.py` | paths, splits, OpenRouter client, answer parsing, protein-per-gram table |
| `prompts/*.txt` | prompt variants (`{source_hint}` is filled per photo) |
| `compare.py`, `evaluate.py`, `submit.py` | Gemini-only comparison / scoring / submission (stage-1 tools) |
| `heads_eval.py`, `exp_*.py` | experiments behind the design choices (results in `runs/*.csv`, `runs/exp_task1.txt`) |

Rule: tune only on `fit`/`heldout` (training data); never on validation.
