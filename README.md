# developing_digital_biomarkers

## NEEDED TO REPLICATE AND RUN:

The code in `solution/` expects these folders **next to `solution/`** (same parent folder). They are **not in this repo**; copy them from the course materials:

| Folder | What it is | Used for |
|---|---|---|
| `workshop_s10/foodlab/` | the workshop's Python package (model wrappers, data loading, scoring code) | imported by every script (`solution/common.py`) |
| `workshop_s10/cache/features/qwen.npz` | precomputed image features for the training meals (~120 MB) | training the pipelines (`pipeline_simple.py`, `pipeline_v2.py`, `pipeline_v3.py`) |
| `food_benchmark/` | the benchmark data (`training_meals.csv`, images, `validation_template.csv`, ...) | everything |
| `starting_kit/` | the official scorer (`score_local.py`) | checking results only |

Also needed: a `.env` file in that parent folder (never commit it) with

```
OPENROUTER_API_KEY=...
FOOD_DATA=<full path to the food_benchmark folder>
```

Expected layout:

```
<parent folder>/
├── .env
├── food_benchmark/
├── starting_kit/
├── workshop_s10/
│   ├── foodlab/
│   └── cache/features/qwen.npz
└── solution/        <- this repo's folder
```

How to run: see `solution/README.md`.
