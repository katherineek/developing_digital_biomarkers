# Our current approach, explained

**Goal:** from one meal photo, predict

1. **Task 1:** a list of ingredients with grams, e.g. `{"white rice": 150, "chicken": 120, "olive oil": 8}`
2. **Task 2:** the meal's protein in grams.

**Idea in one sentence:** a big general model (Gemini) *describes* the photo, a small model trained on
*our* data learns this dataset's habits, and a few tiny models at the end combine both.

```
photo ─┬─► Gemini (3 prompts) ─────────────► 3 ingredient lists + 3 protein guesses
       └─► Qwen vision tower ─► features ─► small "heads" ─► ingredient probabilities, grams, total weight
                                                       │
       source (n5k = cafeteria / january = everyday) ──┤
                                                       ▼
            Task 1: fusion (n5k) or Gemini + weight correction (january)
            Task 2: protein model (gradient boosting)
```

Nothing big is trained. Gemini and Qwen stay frozen (unchanged). We only train small models that take
seconds to fit.

## 1. Data
- **Training meals:** 2,923 photos with the true ingredient list, grams and nutrients.
- **Two sources:** *n5k* (cafeteria meals, very consistent) and *january*
  (everyday meals, very varied).
- **Leaderboard photos:** 974 photos without labels, for the final submission.

## 2. Two kinds of input

### 2a. Gemini answers (the "describer")
Gemini 3.5 Flash-Lite answers 3 differently worded prompts for each photo (temperature 0, so the answers
don't change between runs). Each answer has ingredients, grams and a protein guess. Three opinions are better
than one: where they agree, we can trust them more.

### 2b. Frozen image features (the "fingerprint")
We run the photo through the **vision part of Qwen3-VL-2B** (an open model) and read out its internal
numbers. The result is a list of 3,072 numbers per photo: a compact *fingerprint* of what's on the plate.
Photos of similar meals have similar fingerprints, which makes it easy to learn on top of them.

(Technically: the average over all image patches, taken at two places inside the model: after the last
vision layer and right where the image is handed to the language part.)

## 3. The heads: from fingerprint to ingredients
A small model can't write free text, so we give it a **fixed vocabulary**: the 200 most common ingredient
names in the training labels. For each photo the head predicts:
- for each of the 200 ingredients: **is it on the plate?** (a probability between 0 and 1)
- for each of the 200 ingredients: **how many grams?**
- the **total weight** of the meal.

**The head is a ridge regression:** a linear model (a weighted sum of the fingerprint numbers) with a penalty
that keeps the weights small, so it doesn't just memorise the training meals. It fits in about one second.
Grams are predicted on a log scale, because a 5 g error matters for salt but not for a 400 g pizza.

**From head output to an ingredient list:** keep every ingredient with probability ≥ 0.40, take their
predicted grams, and scale them so they add up to the predicted total weight.

We train **two** heads:

| Head | Trained on | Used for |
|---|---|---|
| **B** | cafeteria (n5k) meals only | ingredient lists for cafeteria photos |
| **A** | all meals | only its total-weight estimate (January photos, protein model) |

Why: on cafeteria photos the head is excellent (ingredient F1 0.83 vs Gemini 0.59). It learns things like
"these dishes always contain olive oil and salt". On everyday photos it's poor (0.38), because there are
far fewer and far more varied training examples.

## 4. Fusion: head and Gemini vote (cafeteria photos)
Sometimes the head isn't sure about an ingredient that Gemini clearly sees, or the other way round. A small
**fusion model** decides, for every photo and every ingredient, whether it goes in the final list. It looks at:
- how confident the head is about the ingredient;
- how many of the 3 Gemini prompts named it (0 to 3). Names are matched with the leaderboard's own rules,
  so "grilled chicken breast" counts as "chicken".

It is a **logistic regression** (a simple yes/no model) shared by all 200 ingredients:

$$
p^{\text{fused}} = \sigma\big(\beta_0 + \beta_1\,\ell + \beta_2\,c + \beta_3\,\ell c + \beta_4\,[c=0]\big)
$$

- $\ell$: the head's confidence (its probability, rewritten as log-odds so it can be any number)
- $c$: how many of the 3 Gemini prompts named the ingredient (0 to 3)
- $\ell c$: lets Gemini's vote count more or less depending on how sure the head is
- $[c=0]$: 1 if no prompt named it, else 0 (an extra penalty for "Gemini saw nothing")
- $\sigma$: squashes any number into a probability between 0 and 1
- $\beta_0 \dots \beta_4$: the only 5 numbers the model learns

In words: start from the head's confidence, push it up when Gemini agrees, push it down when no
prompt mentions the item. Again, the ingredient is kept if the result is ≥ 0.40.

## 5. January weight correction (everyday photos)
On everyday photos we take **Gemini's ingredient names and their proportions**, but not its total weight,
which tends to be too high. Instead we combine two independent weight estimates, Gemini's ($G$) and head A's
($M$):

$$
\text{total} = 0.93 \cdot \sqrt{G \cdot M}
$$

- $\sqrt{G \cdot M}$ is the **geometric mean**. It averages *relative* errors: if one estimate is 30 % too
  high and the other 30 % too low, they cancel.
- **0.93** is a correction factor: the typical ratio of true weight to this estimate on the training
  January meals.

Each Gemini ingredient keeps its share of the meal; only the total changes.

## 6. The protein model (Task 2)
First, a simple **lookup**: for each ingredient, grams × protein per gram, added up over the meal:

$$
\text{protein}_{\text{lookup}} = \sum_{i \,\in\, \text{ingredients}} \text{grams}_i \times \text{protein per gram}(\text{name}_i)
$$

The "protein per gram" of a name (e.g. "chicken") is taken from the training labels themselves, so it uses
the same nutrient database as the hidden answers. For names not seen in training it falls back to the USDA
food database.

Then a **gradient-boosting model** gets 14 different estimates per meal and learns how to combine them:

| Input | What it is |
|---|---|
| Gemini protein ×3 | each prompt's own protein number |
| lookup protein ×3 | each Gemini ingredient list through the lookup |
| Gemini total grams ×3 | each prompt's total weight |
| final-list lookup | our Task 1 answer through the lookup |
| head-A total weight | the head's weight estimate |
| feature protein | a separate ridge regression: fingerprint → protein |
| source | cafeteria or everyday |

**Gradient boosting:** many small decision trees (400), each one fixing the errors of the ones before it.
It learns rules like "on everyday photos, Gemini over-estimates protein, so lower it". It is trained to
minimise the **average absolute error in grams**, which is exactly the leaderboard's metric (MAE). This is
also less thrown off by a few extreme meals than squared error (5.5 g vs 6.0 g in our test).

## 7. The one trick that keeps it honest: out-of-fold predictions
The fusion and protein models learn from the **head's predictions**. But a head predicting meals it was
trained on is unrealistically good, and the models on top would learn to trust it too much. So for the
training meals we use **out-of-fold predictions**:
1. Split the training meals into 5 parts.
2. For each part, train a head on the other 4 parts and predict this part.
3. Now every training meal has a prediction from a head that **never saw it**, just like a new photo.

## 8. How we know it works
- **Development:** train everything on 2,340 training meals and test on 583 *other* training meals, whose
  answers we know but never trained on. Scored with the official `score_local.py`.
- **Final submission:** retrain on all 2,923 training meals and predict the 974 leaderboard photos.

**What the scores mean:**
- **Ingredient F1** (higher is better, max 1): how well the predicted ingredient names match the true ones.
  It punishes both missed ingredients and extra wrong ones. For each meal:

  $$
  \text{precision} = \frac{\text{correct predicted}}{\text{all predicted}}, \qquad
  \text{recall} = \frac{\text{correct predicted}}{\text{all true}}, \qquad
  F1 = \frac{2 \cdot \text{precision} \cdot \text{recall}}{\text{precision} + \text{recall}}
  $$

  Precision: how many of our guesses were right. Recall: how many of the true ingredients we found.
  The score is the average F1 over all meals.
- **Group F1:** the same, but on food groups (e.g. "grains", "meat") instead of exact names.
- **Weight error** (lower is better): how far off the grams are, in % of the true weight.
- **Protein MAE** (lower is better): the average protein error in grams.

| | Ingredient F1 ↑ | Group F1 ↑ | Weight error ↓ | Protein MAE ↓ |
|---|---|---|---|---|
| Gemini alone | 0.61 | 0.73 | 31 % | 7.6 g |
| Fingerprint + head alone | 0.71 | 0.78 | 21 % | 6.8 g |
| **Everything combined** | **0.80** | **0.86** | **19 %** | **5.5 g** |

## 9. Takeaways
1. **Each part brings something the other lacks.** Gemini has general knowledge and handles everyday photos.
   The head knows this dataset and is precise on cafeteria photos. The small models at the end learn when to
   trust which.
2. **Weak spot: everyday (january) photos.** Ingredient F1 0.69 and protein error 7.5 g, versus 0.83 and
   5.0 g on cafeteria photos.
