"""Extract flagship high-res frozen vision backbones on RTX 3060 Ti (fp16, flip-TTA averaged).

Backbones:
  - siglip-so400m-384 : google/siglip-so400m-patch14-384 (400M vision, 384x384, 729 patches, 1152-d)
                        Extracts: pooler, L18_mean, L24_mean, L27_mean, L27_std (flip-averaged)
  - dinov2-large      : facebook/dinov2-large (304M vision, 336x336, dense geometry/scale, 1024-d)
                        Extracts: L12_cls/mean, L18_cls/mean, L24_cls/mean (flip-averaged)
  - eva02-l-336       : timm eva02_large_patch14_448.mim_m38m_ft_in22k_in1k (if needed)

Saves to solution/cache/features/{name}_{train,val}.npz.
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


def extract_siglip_so400m(paths, proc, model, device, batch=16):
    out = {"pooler": [], "L18_mean": [], "L24_mean": [], "L27_mean": [], "L27_std": []}
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        flips = [ImageOps.mirror(im) for im in imgs]
        pair = []
        for grp in (imgs, flips):
            inp = proc(images=grp, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                vo = model.vision_model(**inp, output_hidden_states=True)
            h18 = vo.hidden_states[18].float()
            h24 = vo.hidden_states[24].float()
            h27 = vo.hidden_states[-1].float()
            pair.append({
                "pooler": vo.pooler_output.float().cpu().numpy(),
                "L18_mean": h18.mean(1).cpu().numpy(),
                "L24_mean": h24.mean(1).cpu().numpy(),
                "L27_mean": h27.mean(1).cpu().numpy(),
                "L27_std": h27.std(1).cpu().numpy(),
            })
        for k in out:
            out[k].append(0.5 * (pair[0][k] + pair[1][k]))
        if (i // batch) % 40 == 0:
            print(f"    {min(i+batch, len(paths))}/{len(paths)}", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


def extract_dinov2_large(paths, proc, model, device, batch=24):
    out = {"L12_cls": [], "L12_mean": [], "L18_cls": [], "L18_mean": [], "L24_cls": [], "L24_mean": []}
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        flips = [ImageOps.mirror(im) for im in imgs]
        pair = []
        for grp in (imgs, flips):
            inp = proc(images=grp, size={"shortest_edge": 336}, crop_size={"height": 336, "width": 336}, return_tensors="pt").to(device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                res = model(**inp, output_hidden_states=True)
            d = {}
            for li, nm in [(12, "L12"), (18, "L18"), (24, "L24")]:
                h = res.hidden_states[li].float()
                d[nm + "_cls"] = h[:, 0].cpu().numpy()
                d[nm + "_mean"] = h[:, 1:].mean(1).cpu().numpy()
            pair.append(d)
        for k in out:
            out[k].append(0.5 * (pair[0][k] + pair[1][k]))
        if (i // batch) % 40 == 0:
            print(f"    {min(i+batch, len(paths))}/{len(paths)}", flush=True)
    return {k: np.concatenate(v) for k, v in out.items()}


SPECS = {
    "siglip-so400m-384": ("google/siglip-so400m-patch14-384", extract_siglip_so400m, 16),
    "dinov2-large":      ("facebook/dinov2-large", extract_dinov2_large, 24),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=list(SPECS.keys()))
    a = ap.parse_args()
    assert torch.cuda.is_available(), "CUDA required!"
    device = torch.device("cuda")
    mid, fn, bs = SPECS[a.name]
    print(f"[{a.name}] loading {mid} on {torch.cuda.get_device_name(0)}...", flush=True)
    proc = AutoImageProcessor.from_pretrained(mid)
    model = AutoModel.from_pretrained(mid, torch_dtype=torch.float16).to(device).eval()

    os.makedirs(OUT, exist_ok=True)
    for sp, ids in [("train", list(bench().meals.index)), ("val", list(validation_ids()))]:
        path = os.path.join(OUT, f"{a.name}_{sp}.npz")
        if os.path.exists(path):
            print(f"  [{a.name}:{sp}] already exists -> {path}", flush=True)
            continue
        t0 = time.time()
        feats = fn([image_path(m) for m in ids], proc, model, device, batch=bs)
        np.savez_compressed(path, ids=np.array(ids), **{k: v.astype(np.float16) for k, v in feats.items()})
        print(f"  [{a.name}:{sp}] DONE {len(ids)} imgs -> {path} ({os.path.getsize(path)/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
