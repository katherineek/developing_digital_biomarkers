# The simplified pipeline (`pipeline_simple.py`)

One file (~430 lines instead of ~1,480), four steps, no chains of models, no neural net, no GPU.
It uses the same cached inputs as `pipeline_v3.py` (3 Gemini prompts, Qwen + DINOv2-518 + MiniLM
features), so nothing has to be re-extracted. A full 5-fold CV run takes ~1.5 min on CPU (v3: ~14 min on GPU).

```mermaid
flowchart TD
    P["📷 Meal photo"] --> G["Gemini, 3 prompts<br/>(foods + grams + protein guess)"]
    P --> F["Fingerprint<br/>Qwen 25% + DINOv2-518 50% + MiniLM text 25%"]
    G --> S1["STEP 1: merge the 3 lists<br/>(same food across prompts = 1 candidate)"]
    F --> S2["STEP 2: ONE similarity model (kernel ridge)<br/>from similar training meals: weight, protein,<br/>and for the 300 common foods: in the meal? what share?"]
    S1 --> S3
    S2 --> S3["STEP 3: ONE keep/drop classifier (logistic regression)<br/>candidates snapped onto the label names;<br/>cafeteria: + common foods similar meals have"]
    S3 --> T1["✅ Task 1: kept foods, grams = share × total weight"]
    S2 --> S4["STEP 4: ONE median regression each for weight and protein<br/>(similarity model + Gemini's own estimates)"]
    G --> S4
    S4 --> T1
    S4 --> T2["✅ Task 2: protein<br/>(cafeteria: mixed 60/40 with a lookup on our Task 1 list)"]
```

Steps 2-4 are fitted once per photo type (cafeteria `n5k` / everyday `january`). The similarity
model's predictions for training meals are exact leave-one-out, so steps 3-4 can learn from them
without any extra cross-validation folds (v3 needed nested 5-fold "out-of-fold" chains).

## Results

5-fold CV on the 2,340 `fit` meals (used for all choices):

| | Ingredient F1 ↑ | Group F1 ↑ | Weight error ↓ | Protein MAE ↓ |
|---|---|---|---|---|
| `pipeline_v3.py` (2b) | 0.838 | 0.892 | 14.4% | 3.96 g |
| **`pipeline_simple.py`** | **0.812** | **0.867** | **15.8%** | **4.56 g** |
| simple, everyday photos only | 0.747 (v3 0.759) | 0.804 | 25.4% (v3 24.7%) | 6.47 g (v3 6.48) |

583 held-back meals, scored once at the end (official scorer):

| | Ingredient F1 | Group F1 | Weight error | Protein MAE |
|---|---|---|---|---|
| v3, all | 0.855 | 0.906 | 14.3% | 3.98 g |
| simple, all | 0.831 | 0.888 | 15.4% | 4.65 g |
| v3, everyday (n=130) | 0.744 | 0.828 | 27.0% | 6.70 g |
| simple, everyday (n=130) | 0.757 | 0.819 | 27.1% | 7.05 g |
| v3, cafeteria (n=453) | 0.887 | 0.928 | 9.0% | 3.20 g |
| simple, cafeteria (n=453) | 0.852 | 0.908 | 10.4% | 3.96 g |

**In short:** on everyday photos (the kind the class test has) the simple pipeline is about as good
as v3. The cost is on cafeteria photos, where v3's extra machinery (several kernels, the neural net,
the fixed 215-food list with co-occurrence features) still buys ~0.035 F1 and ~0.75 g protein.

## What was cut, and what it cost (5-fold CV)

| Simplification | Effect |
|---|---|
| Neural net (MultimodalFoodNetV2) removed | part of the gap above; no GPU needed |
| Many kernels with tuned weights → one kernel on one joined fingerprint | part of the gap above |
| All out-of-fold model chains removed (exact leave-one-out instead) | none measurable |
| Separate cafeteria method (fixed 215-food list) → same candidate method for both | part of the cafeteria F1 gap |
| Boosted trees → logistic regression for keep/drop | none (F1 +0.002) |
| "Best expected F1" subset search → fixed 0.4 cutoff | small |
| 3 protein models → 1 median regression | part of the protein gap |

## What was tried and kept (dropping it costs too much)

| Kept | Cost of dropping it |
|---|---|
| Snapping Gemini's names onto label names | weight error 15.8% → 34.8%, F1 −0.02 |
| Extra candidates for cafeteria photos | cafeteria F1 0.83 → 0.61 |
| All 3 fingerprint blocks | −0.005 to −0.02 F1 |
| All 3 Gemini prompts (vs 1) | everyday F1 −0.04 |
| Similarity model fitted per photo type | weight error +0.5 points |

Bugs found on the way (both silently cost a lot): the keep/drop labels compared raw names with the
scorer's normalised names, and a "how often is this food right" feature leaked the label.
