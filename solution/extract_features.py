"""Frozen features for the validation photos (training features ship with the workshop cache).

    python extract_features.py qwen --split val            # -> cache/features/qwen_val.npz
    python extract_features.py qwen --check 8              # re-extract 8 training photos, compare to the cache

Uses exactly the workshop's extraction functions (same layers, pooling and image size), so the
validation features live in the same space as the training features the heads are trained on.
Saves partial progress every 50 images and resumes from it.
"""
import argparse
import os
import time

import numpy as np

from common import HERE, bench, image_path, validation_ids
from foodlab import features as F
from foodlab.vlm import load_vlm

OUT = os.path.join(HERE, "cache", "features")


_qwen = None


def extract_qwen_vision(paths, batch=4):
    """Fast path: run ONLY Qwen3-VL's vision tower (no 1.7B language model).

    vision_L23  = mean over patches of the last vision block (what the workshop's hook read)
    llm_L00_img = mean of the merged/projected image tokens = the LLM's layer-0 input at image positions
    Same image preprocessing as foodlab (thumbnail to 768 px, then the Qwen processor).
    """
    import torch
    from PIL import Image
    global _qwen
    if _qwen is None:
        _qwen = load_vlm("qwen", device="cpu").load()
        torch.set_num_threads(os.cpu_count())
    vlm = _qwen
    model = vlm.model.model if hasattr(vlm.model, "model") else vlm.model
    out = {"vision_L23": [], "llm_L00_img": []}
    for i in range(0, len(paths), batch):
        imgs = []
        for p in paths[i:i + batch]:
            img = Image.open(p).convert("RGB")
            img.thumbnail((vlm.max_image_side, vlm.max_image_side))
            imgs.append(img)
        enc = vlm.processor.image_processor(images=imgs, return_tensors="pt")
        with torch.no_grad():
            vo = model.visual(enc["pixel_values"].type(model.visual.dtype), grid_thw=enc["image_grid_thw"],
                              return_dict=True)
        n_patch = enc["image_grid_thw"].prod(-1).tolist()
        n_merged = [n // model.visual.spatial_merge_size ** 2 for n in n_patch]
        for h in torch.split(vo.last_hidden_state.float(), n_patch):
            out["vision_L23"].append(h.mean(0).numpy())
        for h in torch.split(vo.pooler_output.float(), n_merged):
            out["llm_L00_img"].append(h.mean(0).numpy())
    return {k: np.stack(v) for k, v in out.items()}


def extract(name, paths):
    if name == "qwenfast":
        return extract_qwen_vision(paths)
    if name.startswith("dinov2"):
        layers = None if name.endswith("small") else [0, 3, 6, 9, 12]
        return F.extract_dino(paths, "facebook/" + name, layers=layers, device="cpu", progress=False)
    vlm = load_vlm(name, device="cpu")
    return F.extract_vlm(vlm, paths, progress=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--split", default="val")
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=50)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if a.check:
        ids_c, cached = F.load_features("qwen" if a.name == "qwenfast" else a.name)
        ids = ids_c[:a.check]
        t = time.time()
        new = extract(a.name, [image_path(m) for m in ids])
        print("%.1fs per image" % ((time.time() - t) / len(ids)))
        for k in new:
            c = cached[k][:a.check]
            cos = np.sum(new[k] * c, 1) / (np.linalg.norm(new[k], axis=1) * np.linalg.norm(c, axis=1))
            print("  %-14s cosine to cached: min %.4f mean %.4f" % (k, cos.min(), cos.mean()))
        return

    ids = validation_ids() if a.split == "val" else list(bench().meals.index)
    path = os.path.join(OUT, "%s_%s.npz" % (a.name, a.split))
    done_ids, done = [], {}
    if os.path.exists(path):
        z = np.load(path)
        done_ids = [str(i) for i in z["ids"]]
        done = {k: [z[k].astype(np.float32)] for k in z.files if k != "ids"}
    todo = [m for m in ids if m not in set(done_ids)]
    print("%d done, %d to go" % (len(done_ids), len(todo)), flush=True)
    t = time.time()
    for i in range(0, len(todo), a.chunk):
        part = todo[i:i + a.chunk]
        f = extract(a.name, [image_path(m) for m in part])
        for k, v in f.items():
            done.setdefault(k, []).append(v)
        done_ids += part
        np.savez_compressed(path, ids=np.array(done_ids),
                            **{k: np.concatenate(v).astype(np.float16) for k, v in done.items()})
        print("  %d/%d  %.1fs/img" % (len(done_ids), len(ids), (time.time() - t) / (i + len(part))), flush=True)
    print("saved", path)


if __name__ == "__main__":
    main()
