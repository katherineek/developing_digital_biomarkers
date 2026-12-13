"""Extract frozen semantic text embeddings (all-MiniLM-L6-v2) of the 3 cached Gemini outputs.

100% leak-free: only encodes each meal's own cached Gemini prompt predictions (0 API calls, 0 labels).
Produces 4 L2-normalized 384-d embeddings per meal (all 2,923 train + 974 val = 3,897 meals):
  - gepa_txt : sorted "item Xg, ..." + direct protein from gepa
  - wb_txt   : sorted "item Xg, ..." + direct protein from workshop_base
  - v1_txt   : sorted "item Xg, ..." + direct protein from v1
  - items_only: deduplicated union of ingredient names across all 3 prompts (pure food semantics)

Saves to solution/cache/features/gemini_minilm_all.npz.
"""
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import HERE as SOL_HERE, bench, test_ids, validation_ids  # noqa: E402
from cv_eval import load_all_gemini  # noqa: E402
from fast_utils import normalise  # noqa: E402

OUT_PATH = os.path.join(SOL_HERE, "cache", "features", "gemini_minilm_all.npz")


def fmt_prompt(gdict, prot):
    if not gdict:
        return "empty meal"
    parts = [f"{k} {int(round(v))}g" for k, v in sorted(gdict.items(), key=lambda kv: -kv[1])]
    s = ", ".join(parts)
    if prot is not None:
        s += f"; protein {int(round(prot))}g"
    return s


def fmt_union_items(gem, m):
    seen = {}
    for p in ("gepa", "workshop_base", "v1"):
        for k, v in gem[p].get(m, ({}, None))[0].items():
            nk = normalise(k) or k.lower().strip()
            seen[nk] = seen.get(nk, 0.0) + float(v)
    if not seen:
        return "empty meal"
    return ", ".join(k for k, _ in sorted(seen.items(), key=lambda kv: -kv[1]))


def encode_texts(texts, tok, mdl, batch=128):
    embs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            h = mdl(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        embs.append(pooled.numpy().astype(np.float16))
    return np.concatenate(embs, axis=0)


def main():
    torch.set_num_threads(2)
    t0 = time.time()
    b = bench()
    ids = list(b.meals.index) + list(validation_ids()) + list(test_ids())
    gem = load_all_gemini()
    tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    mdl = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True).eval()

    out = {"ids": np.array(ids)}
    for key, p in [("gepa_txt", "gepa"), ("wb_txt", "workshop_base"), ("v1_txt", "v1")]:
        texts = [fmt_prompt(*gem[p].get(m, ({}, None))) for m in ids]
        out[key] = encode_texts(texts, tok, mdl)
        print(f"  Encoded {key}: {out[key].shape} ({time.time()-t0:.1f}s)", flush=True)
    texts_u = [fmt_union_items(gem, m) for m in ids]
    out["items_only"] = encode_texts(texts_u, tok, mdl)
    print(f"  Encoded items_only: {out['items_only'].shape} ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(OUT_PATH, **out)
    print(f"Saved -> {OUT_PATH} ({os.path.getsize(OUT_PATH)/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
