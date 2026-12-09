# Our current approach, in pictures (`pipeline_v3.py`)

This describes the **newest** pipeline: [pipeline_v3.py](pipeline_v3.py), default setting `--backbones 2b`.
Full numbers and the story of how we got here: [SIMPLIFICATION_REPORT.md](SIMPLIFICATION_REPORT.md).
(The older [CURRENT_APPROACH.md](CURRENT_APPROACH.md) describes the first version, `stack.py`.)

**Goal:** one meal photo in →
**Task 1:** ingredients with grams (e.g. `rice 150 g, chicken 120 g`) and
**Task 2:** protein in grams.

**In one sentence:** Gemini *describes* the photo, two frozen image models turn it into a *fingerprint*, small
models trained on *our* data learn this dataset's habits, and a few final models combine everything.

### How we got here (short history)

| Version | Image models ("backbones") | Note |
|---|---|---|
| `stack.py` | 1: Qwen | first version |
| `pipeline_v2.py` | **4**: Qwen + DINOv2 + SigLIP + ConvNeXt (all at 224 px) | better, but big and messy |
| **`pipeline_v3.py`** | **2**: Qwen + DINOv2 at **518 px** | **simpler AND better on all 4 scores** |

Main finding: DINOv2, SigLIP and ConvNeXt at 224 px mostly "saw the same thing" (redundant). One DINOv2 at
a higher resolution (518 px) beat all three of them together.

---

## 1. The big picture

```mermaid
flowchart TD
    P["📷 Meal photo"]

    subgraph IN["Step 0: describe the photo (all frozen, nothing big is trained)"]
        G["Gemini 3.5 Flash-Lite<br/>3 prompts → 3 ingredient lists<br/>+ grams + protein guess"]
        Q["Qwen3-VL-2B vision part<br/>'what is it?' (meaning)"]
        D["DINOv2-base at 518 px<br/>'how big / what shape?' (geometry)"]
        T["MiniLM text model<br/>turns Gemini's answers into numbers"]
    end

    P --> G
    P --> Q
    P --> D
    G --> T

    Q --> B1
    D --> B1
    T --> B1
    G --> B1

    B1["BOX 1: shared 'understanding'<br/>similarity model + small neural net<br/>→ weight, protein, food groups"]

    B1 --> S{"Which kind of photo?"}
    S -- "Cafeteria (n5k)" --> B2A["BOX 2A: pick ingredients<br/>from a fixed list of 215"]
    S -- "Everyday (january)" --> B2B["BOX 2B: pick from<br/>Gemini's suggestions"]

    B2A --> T1["✅ Task 1: ingredient list with grams"]
    B2B --> T1

    T1 --> B3["BOX 3: protein<br/>3 models, blended"]
    B1 --> B3
    G --> B3
    B3 --> T2["✅ Task 2: protein in grams"]
```

---

## 2. Step 0: the inputs

| Input | What it is | Why we need it |
|---|---|---|
| **Gemini** (3 prompts) | 3 ingredient lists with grams and a protein guess (cached, temperature 0) | general world knowledge, names the food |
| **Qwen3-VL-2B** (vision part) | fingerprint of the photo, read from several layers | understands *what* the food is |
| **DINOv2-base, 518 px** | fingerprint of the photo, averaged over the photo and its mirror image | sees *shapes and portion sizes* well |
| **MiniLM** (small text model) | turns Gemini's text answers into numbers | lets us compare meals by what Gemini *said* |
| **Gemini summary** | 12 numbers, e.g. Gemini's weights, protein, how much the 3 prompts disagree | quick overview for the models |

A **fingerprint** is a long list of numbers that describes the photo. Similar meals get similar fingerprints.

**Frozen** means we use these models as they are and never train them.

---

## 3. BOX 1: shared "understanding" of the meal

Two models look at **all** inputs together and each predict the same things.

```mermaid
flowchart LR
    IN["Fingerprints<br/>(Qwen + DINOv2)<br/>+ Gemini text numbers<br/>+ Gemini summary"]

    IN --> KR["Similarity model<br/>(kernel ridge)"]
    IN --> NN["Small neural net<br/>(MultimodalFoodNetV2, GPU)"]

    KR --> OUT["• total weight<br/>• how far off Gemini's weight is<br/>• protein, and how far off Gemini's is<br/>• which of 25 food groups are present<br/>• how big a share each group has"]
    NN --> OUT
```

- **Similarity model (kernel ridge):** predicts a new meal from the training meals that look most similar
  to it. It is "domain-aware": a cafeteria photo counts as more similar to other cafeteria photos.
- **Small neural net:** trained directly on the scores we're judged on (weight error, protein error),
  all at once.
- **The trick that fixed heavy meals:** we don't predict the weight directly. We predict **how much
  Gemini's weight should be corrected** (e.g. "×1.2"). Before this fix, the models pulled big meals toward
  the average weight, so heavy plates came out far too light.

---

## 4. BOX 2A: cafeteria photos (n5k)

Cafeteria meals are very consistent, so we use a **fixed list of the 215 most common ingredients**.

```mermaid
flowchart TD
    A["For each of the 215 ingredients:<br/>probability from 5 similarity models<br/>+ the neural net"] --> F
    B["How many of the 3 Gemini prompts<br/>named this ingredient? (0–3)"] --> F
    C["Food-group probabilities<br/>(from Box 1)"] --> F
    F["Fusion: 2 yes/no models vote<br/>(logistic regression 25 % +<br/>gradient boosting 75 %)"]
    F --> DP["Choose the ingredient set with the<br/>best expected F1 score"]
    W["Total weight:<br/>2 median-regression models"] --> L
    GR["Grams per ingredient:<br/>blend of similar meals,<br/>neural net and Gemini"] --> L
    DP --> L["Final list:<br/>grams scaled to add up<br/>to the total weight"]
```

- **Best expected F1:** we don't keep "everything above 40 %". Instead we pick the set of ingredients that
  gives the best score on average, given all the probabilities.
- **Median regression:** a linear model that is not thrown off by a few extreme meals.

---

## 5. BOX 2B: everyday photos (january)

Everyday meals are too varied for a fixed list, so we start from **what Gemini suggested**.

```mermaid
flowchart TD
    G["3 Gemini lists"] --> CL["Group the same food across prompts<br/>('grilled chicken' + 'chicken breast'<br/>= 1 candidate)"]
    CL --> FE["For each candidate:<br/>• how many prompts named it<br/>• do the fingerprints agree it's there?<br/>• food-group probability (Box 1)<br/>• conflicts with other items in the meal?"]
    FE --> CLF["Keep or drop?<br/>(logistic regression + gradient boosting)"]
    CLF --> DP["Choose the set with the<br/>best expected F1 score"]
    M["Total weight:<br/>3 regression models<br/>(Gemini weight + Box 1 corrections)"] --> L
    DP --> L["Final list:<br/>Gemini's shares × our total weight"]
```

---

## 6. BOX 3: protein (Task 2)

```mermaid
flowchart TD
    subgraph EST["~40 protein 'opinions' per meal"]
        A1["Lookup on our Task 1 list<br/>(grams × protein per gram)"]
        A2["Gemini's own protein guesses × 3"]
        A3["Lookup on each Gemini list × 3"]
        A4["Box 1 predictions<br/>(similarity model + neural net)"]
        A5["Correction model:<br/>'how wrong is the lookup<br/>for meals like this?'"]
    end
    EST --> H["Gradient boosting<br/>(trees)"]
    EST --> QR["Median regression<br/>(one per source)"]
    EST --> K["Similarity model<br/>(kernel ridge)"]
    H --> BL["Weighted average<br/>(different weights for<br/>cafeteria and everyday)"]
    QR --> BL
    K --> BL
    BL --> OUT["Protein in grams"]
```

- **Lookup:** for each ingredient, `grams × protein per gram`, added up. The "protein per gram" table comes from
  the training labels and now **keeps details like "chicken breast" vs "fried chicken wing"** (before, both
  became "chicken"). This alone halved the lookup error on cafeteria meals.
- v2 had 7 protein models. Most were near-copies of each other, so v3 keeps just **3**.

---

## 7. The honesty trick: out-of-fold predictions (used everywhere)

The later models learn from the earlier models' predictions. A model predicting meals it was **trained on**
looks too good, and the models after it would learn to trust it too much. So every training meal gets
predictions from a model that **never saw it**:

```mermaid
flowchart LR
    ALL["Training meals"] --> S5["Split into 5 parts"]
    S5 --> R["5 times: train on 4 parts,<br/>predict the 5th"]
    R --> OOF["Every meal has an 'unseen'<br/>prediction, just like a new photo"]
    OOF --> TOP["Train the next stage on these"]
```

(The similarity models use an exact shortcut that gives the same "leave this meal out" result without
retraining.)

---

## 8. Does it work?

Measured once on 583 training meals we held back (never used for any tuning), scored with the official
`score_local.py`:

| | Backbones | Ingredient F1 ↑ | Group F1 ↑ | Weight error ↓ | Protein MAE ↓ |
|---|---|---|---|---|---|
| `stack.py` (first version) | 1 | 0.800 | 0.860 | 19.1 % | 5.50 g |
| `pipeline_v2.py` | 4 | 0.856 | 0.908 | 14.9 % | 4.27 g |
| **`pipeline_v3.py` (2 backbones, default)** | **2** | **0.855** | **0.906** | **14.3 %** | **3.98 g** |
| `pipeline_v3.py` (3 backbones, optional) | 3 | 0.857 | 0.908 | 14.4 % | 3.94 g |

- **F1** (max 1): how well the predicted ingredient names match the true ones. Punishes both missed and extra items.
- **Weight error:** how far off the grams are, in % of the true weight.
- **Protein MAE:** average protein error in grams.

**In short:** half as many image models as v2, the same ingredient scores, and better weight and protein.

**Weak spot:** everyday (january) photos still have about 25 % weight error and 6.4 g protein error, compared with
about 10 % and 3.2 g on cafeteria photos.

**Other settings** (`--backbones`): `2b-lite` = SigLIP + DINOv2 (two small models, no Qwen) and `3b` = all
three. `--no-gpu-mt` skips the neural net, so it runs on CPU only and is slightly worse.
