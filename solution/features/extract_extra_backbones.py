"""Extract complementary frozen vision backbones for ALL train (2,923) + val (974) images.

Backbones:
  - siglip-b224   : google/siglip-base-patch16-224 (pooler + L09_mean + L12_mean + L12_std) -> 3072-d
  - convnext-b224 : facebook/convnext-base-224-22k-1k (stage3_mean + stage4_mean + stage4_max + pooler) -> 3584-d

Saves to solution/cache/features/{name}_{train,val}.npz with checkpointing & resume.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
sys.path.insert(0, SOL)

from common import HERE as SOL_HERE, bench, image_path, validation_ids  # noqa: E402

OUT = os.path.join(SOL_HERE, "cache", "features")


def extract_siglip(paths, proc, model, batch=32):
    out = {"pooler": [], "L09_mean": [], "L12_mean": [], "L12_std": []}
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        with torch.no_grad():
            vo = model.vision_model(**proc(images=imgs, return_tensors="pt"), output_hidden_states=True)
        out["pooler"].append(vo.pooler_output.float().numpy())
        h9 = vo.hidden_states[9].float()
        h12 = vo.hidden_states[-1].float()
        out["L09_mean"].append(h9.mean(1).numpy())
        out["L12_mean"].append(h12.mean(1).numpy())
        out["L12_std"].append(h12.std(1).numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def extract_convnext(paths, proc, model, batch=32):
    out = {"pooler": [], "S3_mean": [], "S4_mean": [], "S4_max": []}
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        with torch.no_grad():
            res = model(**proc(images=imgs, return_tensors="pt"), output_hidden_states=True)
        out["pooler"].append(res.pooler_output.float().numpy())
        # hidden_states: [stem, stage1, stage2, stage3(512,14,14), stage4(1024,7,7)]
        s3 = res.hidden_states[-2].float()
        s4 = res.hidden_states[-1].float()
        out["S3_mean"].append(s3.mean(dim=(2, 3)).numpy())
        out["S4_mean"].append(s4.mean(dim=(2, 3)).numpy())
        out["S4_max"].append(s4.amax(dim=(2, 3)).numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


SPECS = {
    "siglip-b224": ("google/siglip-base-patch16-224", extract_siglip),
    "convnext-b224": ("facebook/convnext-base-224-22k-1k", extract_convnext),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(SPECS.keys()))
    ap.add_argument("--split", choices=["train", "val", "both"], default="both")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=128)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    os.makedirs(OUT, exist_ok=True)
    mid, fn = SPECS[a.name]
    print(f"[{a.name}] loading {mid} (threads={a.threads})...", flush=True)
    proc = AutoImageProcessor.from_pretrained(mid)
    model = AutoModel.from_pretrained(mid).eval()

    splits = ["train", "val"] if a.split == "both" else [a.split]
    for sp in splits:
        ids = list(bench().meals.index) if sp == "train" else validation_ids()
        path = os.path.join(OUT, f"{a.name}_{sp}.npz")
        done_ids, done = [], {}
        if os.path.exists(path):
            z = np.load(path)
            done_ids = [str(x) for x in z["ids"]]
            done = {k: [z[k].astype(np.float32)] for k in z.files if k != "ids"}
        todo = [m for m in ids if m not in set(done_ids)]
        print(f"[{a.name}:{sp}] {len(done_ids)} done, {len(todo)} to go", flush=True)
        if not todo:
            continue
        t0 = time.time()
        for i in range(0, len(todo), a.chunk):
            part = todo[i:i + a.chunk]
            f = fn([image_path(m) for m in part], proc, model, batch=32)
            for k, v in f.items():
                done.setdefault(k, []).append(v)
            done_ids += part
            np.savez_compressed(path, ids=np.array(done_ids),
                                **{k: np.concatenate(v).astype(np.float16) for k, v in done.items()})
            rate = (time.time() - t0) / (i + len(part))
            eta = rate * (len(todo) - i - len(part)) / 60.0
            print(f"  [{a.name}:{sp}] {len(done_ids)}/{len(ids)} ({rate:.3f}s/img, ETA {eta:.1f}m)", flush=True)
        print(f"[{a.name}:{sp}] DONE -> {path}", flush=True)


if __name__ == "__main__":
    main()
