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

Nothing big is trained. Gemini and Qwen stay frozen; we only train small models that take seconds to fit.

---

## 1. Two kinds of input

### 1a. Gemini answers (the "describer")
Gemini 3.5 Flash-Lite (temperature 0) answers 3 differently worded prompts for each photo. Each answer has
ingredients, grams and a protein guess. Three opinions are better than one: where they agree, we can trust
them more.

### 1b. Frozen image features (the "fingerprint")
We run the photo through the **vision part of Qwen3-VL-2B** (an open model) and read out its internal
numbers. The model cuts the photo into small 16×16-pixel patches and refines each patch over 24 layers. We
average over all patches in two places:

- `vision_L23`: after the last vision layer (1024 numbers)
- `llm_L00_img`: after the "merger", i.e. the image exactly as the language model would receive it (2048 numbers)

Together this is one vector $x \in \mathbb{R}^{3072}$ per photo: a compact *fingerprint* of what's on the plate.
Photos of similar meals have similar fingerprints, which is what makes learning on top of them easy.

---

## 2. The heads: from fingerprint to ingredients

A small model can't write free text, so we give it a **fixed vocabulary**: the $K = 200$ most common
ingredient names in the training labels. For each photo it predicts:

- $p_k$: is ingredient $k$ on the plate? (200 numbers between 0 and 1)
- $\hat g_k$: how many grams of ingredient $k$ (200 numbers)
- $\hat M$: the total weight of the meal (1 number)

**The head is a ridge regression**, the simplest possible model: a weighted sum of the features. All 401
outputs are fitted at once. We first standardise the features ($z = (x-\mu)/\sigma$), then

$$
\hat y = W^\top z + b, \qquad
W = \arg\min_W \; \lVert Y - ZW \rVert^2 + \alpha \lVert W \rVert^2, \quad \alpha = 100 .
$$

Here $Y$ holds the targets of all training meals: 0/1 for presence, and $\log(1+\text{grams})$ for amounts.
Logs are used because grams are skewed: a 5 g error matters on salt, not on a 400 g pizza. The
$\alpha$ term keeps the weights small so the model doesn't memorise the training meals. There's a closed-form
solution, so fitting takes about one second.

**From head output to an ingredient list:** keep every ingredient with $p_k \ge 0.40$, take their predicted
grams, and rescale them so they add up to the predicted total weight:

$$
g_k^{\text{final}} = \hat g_k \cdot \frac{\hat M}{\sum_{j \text{ kept}} \hat g_j} .
$$

We train **two** heads:

| Head | Trained on | Used for |
|---|---|---|
| **B** | cafeteria (n5k) meals only | ingredient lists for cafeteria photos |
| **A** | all meals | only its total-weight estimate $\hat M$ (January photos, protein model) |

Why: on cafeteria photos the head is excellent (ingredient F1 0.83 vs Gemini 0.59). It learns things like
"these dishes always contain olive oil and salt". On everyday photos it's poor (0.38), because there are
far fewer and far more varied training examples.

---

## 3. Fusion: head and Gemini vote (cafeteria photos)

Sometimes the head isn't sure about an ingredient that Gemini clearly sees, or the other way round. The
**fusion model** settles this for every (photo, ingredient) pair. Its inputs:

- $\ell = \log\frac{p}{1-p}$: the head's confidence, on log-odds scale
- $c \in \{0,1,2,3\}$: how many of the 3 Gemini prompts named this ingredient. Names are matched with the
  leaderboard's own rules, so "grilled chicken breast" counts as "chicken".

It is **one logistic regression shared by all 200 ingredients** (only 5 numbers to learn):

$$
p^{\text{fused}} = \sigma\!\big(\beta_0 + \beta_1 \ell + \beta_2 c + \beta_3\,\ell c + \beta_4\,\mathbb{1}[c=0]\big),
\qquad \sigma(t) = \frac{1}{1+e^{-t}} .
$$

Read it as: start from the head's confidence, push it up when Gemini agrees, down when no prompt mentions
the item. The cut-off is then $p^{\text{fused}} \ge 0.40$, as before.

---

## 4. January weight correction (everyday photos)

On everyday photos we take **Gemini's ingredient names and their proportions** (GEPA prompt), but not its
total weight, which tends to be too high. Instead we combine two independent total-weight estimates,
Gemini's $G$ and head A's $\hat M$, with a **geometric mean**, then apply a correction factor $s$:

$$
T = s\cdot\sqrt{G \cdot \hat M}, \qquad
s = \operatorname{median}_{\text{training january meals}} \frac{M_{\text{true}}}{\sqrt{G\cdot \hat M}} \;(\approx 0.93).
$$

The geometric mean averages *relative* errors: if one estimate is 30 % too high and the other 30 % too low,
they cancel. Each Gemini ingredient keeps its share: $g_i^{\text{final}} = g_i \cdot T / G$.

---

## 5. The protein model (Task 2)

First, a simple **lookup**: protein = grams × protein per gram, summed over the ingredients:

$$
\text{protein}_{\text{lookup}} = \sum_i g_i \,\rho(n_i), \qquad
\rho(n) = \frac{\sum \text{protein of all training components named } n}{\sum \text{grams of those components}} .
$$

$\rho$ comes from the training labels themselves, so it uses the same nutrient database as the hidden truth.
For names it hasn't seen, it falls back to the USDA database.

Then we give a **gradient-boosting model** 14 estimates per meal and let it learn how to combine them:

| Input | What it is |
|---|---|
| Gemini protein ×3 | each prompt's own protein number |
| lookup protein ×3 | each Gemini ingredient list through $\rho$ |
| Gemini total grams ×3 | each prompt's total |
| final-list lookup | our Task 1 answer through $\rho$ |
| head-A total weight | $\hat M$ |
| feature protein | a separate ridge regression: fingerprint → $\log(1+\text{protein})$ |
| source | cafeteria or everyday |

Gradient boosting means many small decision trees (400 of them, each with at most 15 leaves), added up.
Each new tree fixes the remaining errors of the previous ones. It learns rules like "on everyday photos,
Gemini over-estimates protein, so lower it". It is trained to minimise the **absolute** error, exactly the
leaderboard's metric (MAE):

$$
\min_f \; \frac{1}{N}\sum_{n=1}^{N} \big|\,y_n - f(\text{inputs}_n)\,\big| .
$$

Absolute error is also less thrown off by a few extreme meals than squared error (5.5 g vs 6.0 g in our test).

---

## 6. The one trick that keeps it honest: out-of-fold predictions

The fusion and protein models learn from the **head's predictions**. But a head predicting meals it was
trained on is unrealistically good, and the models on top would learn to over-trust it. So for the
training meals we use **5-fold out-of-fold predictions**:

1. Split the training meals into 5 parts.
2. For each part, train a head on the other 4 parts and predict this part.
3. Now every training meal has a head prediction from a head that **never saw it**, just like a new photo.

---

## 7. How we know it works

- **Development:** train everything on 2,340 training meals (the "fit" split) and test on 583 *other*
  training meals ("heldout"), whose labels we know but never trained on. Scored with the official
  `score_local.py`.
- **Final submission:** retrain on all 2,923 training meals and predict the 974 leaderboard photos.

| | Ingredient F1 ↑ | Group F1 ↑ | Weight error ↓ | Protein MAE ↓ |
|---|---|---|---|---|
| Gemini alone | 0.61 | 0.73 | 31 % | 7.6 g |
| Fingerprint + head alone | 0.71 | 0.78 | 21 % | 6.8 g |
| **Everything combined** | **0.80** | **0.86** | **19 %** | **5.5 g** |

Each part brings something the other lacks:
- **Gemini:** general knowledge; handles everyday photos.
- **Head:** knows this dataset; precise on cafeteria photos.
- **Small models at the end:** learn when to trust which.

**Weak spot:** everyday (january) photos, with ingredient F1 0.69 and protein error 7.5 g, versus 0.83 and 5.0 g on
cafeteria photos.
