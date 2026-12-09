"""Fast GPU extraction of high-res frozen vision backbones (with horizontal-flip TTA averaging).

Runs in ~25-40s on RTX 3060 Ti (fp16) for all 3,897 train + val images!
Supports:
  - siglip-b384 : google/siglip-base-patch16-384 (already in local HF cache!)
  - convnext-b384 : facebook/convnext-base-224-22k-1k evaluated at native 384x384 (already in local HF cache!)
  - dinov2-b518 : facebook/dinov2-base evaluated at 518x518 (already in local HF cache!)
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)

from common import HERE as SOL_HERE, bench, image_path, validation_ids  # noqa: E402

OUT = os.path.join(SOL_HERE, "cache", "features")


def extract_siglip384(paths, proc, model, device, batch=32):
    out = {"pooler": [], "L09_mean": [], "L12_mean": [], "L12_std": []}
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        flips = [ImageOps.mirror(im) for im in imgs]
        res_pair = []
        for grp in (imgs, flips):
            inp = proc(images=grp, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                vo = model.vision_model(**inp, output_hidden_states=True)
            h9 = vo.hidden_states[9].float()
            h12 = vo.hidden_states[-1].float()
            res_pair.append({
                "pooler": vo.pooler_output.float().cpu().numpy(),
                "L09_mean": h9.mean(1).cpu().numpy(),
                "L12_mean": h12.mean(1).cpu().numpy(),
                "L12_std": h12.std(1).cpu().numpy(),
            })
        for k in out:
            out[k].append(0.5 * (res_pair[0][k] + res_pair[1][k]))
    return {k: np.concatenate(v) for k, v in out.items()}


def extract_convnext384(paths, proc, model, device, batch=32):
    out = {"pooler": [], "S3_mean": [], "S4_mean": [], "S4_max": []}
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        flips = [ImageOps.mirror(im) for im in imgs]
        res_pair = []
        for grp in (imgs, flips):
            inp = proc(images=grp, size={"shortest_edge": 384}, crop_size={"height": 384, "width": 384}, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                res = model(**inp, output_hidden_states=True)
            s3 = res.hidden_states[-2].float()
            s4 = res.hidden_states[-1].float()
            res_pair.append({
                "pooler": res.pooler_output.float().cpu().numpy(),
                "S3_mean": s3.mean(dim=(2, 3)).cpu().numpy(),
                "S4_mean": s4.mean(dim=(2, 3)).cpu().numpy(),
                "S4_max": s4.amax(dim=(2, 3)).cpu().numpy(),
            })
        for k in out:
            out[k].append(0.5 * (res_pair[0][k] + res_pair[1][k]))
    return {k: np.concatenate(v) for k, v in out.items()}


def extract_dinov2_518(paths, proc, model, device, batch=24):
    out = {"L06_cls": [], "L06_mean": [], "L09_cls": [], "L09_mean": [], "L12_cls": [], "L12_mean": []}
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        flips = [ImageOps.mirror(im) for im in imgs]
        res_pair = []
        for grp in (imgs, flips):
            inp = proc(images=grp, size={"shortest_edge": 518}, crop_size={"height": 518, "width": 518}, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                res = model(**inp, output_hidden_states=True)
            d = {}
            for li, name in [(6, "L06"), (9, "L09"), (12, "L12")]:
                h = res.hidden_states[li].float()
                d[name + "_cls"] = h[:, 0].cpu().numpy()
                d[name + "_mean"] = h[:, 1:].mean(1).cpu().numpy()
            res_pair.append(d)
        for k in out:
            out[k].append(0.5 * (res_pair[0][k] + res_pair[1][k]))
    return {k: np.concatenate(v) for k, v in out.items()}


SPECS = {
    "siglip-b384":   ("google/siglip-base-patch16-384", extract_siglip384, 32),
    "convnext-b384": ("facebook/convnext-base-224-22k-1k", extract_convnext384, 32),
    "dinov2-b518":   ("facebook/dinov2-base", extract_dinov2_518, 16),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(SPECS.keys()))
    a = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA not available!"
    device = torch.device("cuda")
    mid, fn, bs = SPECS[a.name]
    print(f"[{a.name}] loading {mid} on {torch.cuda.get_device_name(0)}...", flush=True)
    proc = AutoImageProcessor.from_pretrained(mid, local_files_only=True)
    model = AutoModel.from_pretrained(mid, local_files_only=True).to(device).eval()

    os.makedirs(OUT, exist_ok=True)
    for sp, ids in [("train", list(bench().meals.index)), ("val", list(validation_ids()))]:
        t0 = time.time()
        path = os.path.join(OUT, f"{a.name}_{sp}.npz")
        paths = [image_path(m) for m in ids]
        feats = fn(paths, proc, model, device, batch=bs)
        np.savez_compressed(path, ids=np.array(ids), **{k: v.astype(np.float16) for k, v in feats.items()})
        print(f"  [{a.name}:{sp}] {len(ids)} imgs -> {path} ({os.path.getsize(path)/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
