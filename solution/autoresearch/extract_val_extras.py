"""Extract extra frozen vision features on `val` (974 images) matching workshop_s10/cache/features/*.npz.

Supports:
  - dinov2-base  : layers [0, 3, 6, 9, 12] (cls + mean) -> solution/cache/features/dinov2-base_val.npz
  - qwenvis      : vision_L05, vision_L11, vision_L17, vision_L23, llm_L00_img -> solution/cache/features/qwenvis_val.npz

Both match workshop_s10/cache/features/{dinov2-base,qwen}.npz with cosine ~ 1.0000.
Saves progress every chunk and resumes automatically.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
sys.path.insert(0, SOL)

from common import HERE as SOL_HERE, image_path, validation_ids  # noqa: E402
from foodlab import features as F  # noqa: E402
from foodlab.vlm import load_vlm  # noqa: E402

OUT = os.path.join(SOL_HERE, "cache", "features")


_QWEN = None


def extract_qwenvis(paths, batch=4, threads=8):
    from PIL import Image
    global _QWEN
    if _QWEN is None:
        torch.set_num_threads(threads)
        _QWEN = load_vlm("qwen", device="cpu").load()
    vlm = _QWEN
    model = vlm.model.model if hasattr(vlm.model, "model") else vlm.model
    blocks = model.visual.blocks
    n_v = len(blocks)
    # Match workshop foodlab.features.extract_vlm exact layer indices:
    # sorted({n_v // 4 - 1, n_v // 2 - 1, 3 * n_v // 4 - 1, n_v - 1}) -> [5, 11, 17, 23] for n_v=24
    vis_layers = sorted({n_v // 4 - 1, n_v // 2 - 1, 3 * n_v // 4 - 1, n_v - 1})
    grabbed = {}

    def make_hook(li):
        def fn(_m, _inp, output):
            grabbed[li] = (output[0] if isinstance(output, (tuple, list)) else output).detach()
        return fn

    handles = [blocks[li].register_forward_hook(make_hook(li)) for li in vis_layers]
    out = {f"vision_L{li:02d}": [] for li in vis_layers}
    out["llm_L00_img"] = []
    try:
        for i in range(0, len(paths), batch):
            imgs = []
            for p in paths[i:i + batch]:
                img = Image.open(p).convert("RGB")
                img.thumbnail((vlm.max_image_side, vlm.max_image_side))
                imgs.append(img)
            enc = vlm.processor.image_processor(images=imgs, return_tensors="pt")
            with torch.no_grad():
                vo = model.visual(
                    enc["pixel_values"].type(model.visual.dtype),
                    grid_thw=enc["image_grid_thw"],
                    return_dict=True,
                )
            n_patch = enc["image_grid_thw"].prod(-1).tolist()
            n_merged = [n // model.visual.spatial_merge_size ** 2 for n in n_patch]
            for li in vis_layers:
                h_all = grabbed[li].float().reshape(-1, grabbed[li].shape[-1])
                for h in torch.split(h_all, n_patch):
                    out[f"vision_L{li:02d}"].append(h.mean(0).numpy())
            for h in torch.split(vo.pooler_output.float(), n_merged):
                out["llm_L00_img"].append(h.mean(0).numpy())
    finally:
        for hnd in handles:
            hnd.remove()
    return {k: np.stack(v) for k, v in out.items()}


_DINO = None


def extract_dinov2_base(paths, batch=16, threads=8):
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel
    global _DINO
    if _DINO is None:
        torch.set_num_threads(threads)
        proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
        model = AutoModel.from_pretrained("facebook/dinov2-base").eval()
        _DINO = (proc, model)
    proc, model = _DINO
    layers = [0, 3, 6, 9, 12]
    out = {}
    for i in range(0, len(paths), batch):
        imgs = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        with torch.no_grad():
            hs = model(**proc(images=imgs, return_tensors="pt"), output_hidden_states=True).hidden_states
        for li in layers:
            h = hs[li].float()
            out.setdefault(f"L{li:02d}_cls", []).append(h[:, 0].numpy())
            out.setdefault(f"L{li:02d}_mean", []).append(h[:, 1:].mean(1).numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def run_extract(name, paths, threads=8):
    if name == "qwenvis":
        return extract_qwenvis(paths, batch=4, threads=threads)
    if name == "dinov2-base":
        return extract_dinov2_base(paths, batch=16, threads=threads)
    raise ValueError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["qwenvis", "dinov2-base"])
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=48)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if a.check:
        ids_c, cached = F.load_features("qwen" if a.name == "qwenvis" else a.name)
        ids = ids_c[:a.check]
        t0 = time.time()
        new = run_extract(a.name, [image_path(m) for m in ids], threads=a.threads)
        print(f"{a.name}: {(time.time() - t0) / len(ids):.2f}s/img", flush=True)
        for k in sorted(new):
            c = cached[k][:a.check]
            cos = np.sum(new[k] * c, 1) / (np.linalg.norm(new[k], axis=1) * np.linalg.norm(c, axis=1) + 1e-8)
            print(f"  {k:14s}: min={cos.min():.5f} mean={cos.mean():.5f}", flush=True)
        return

    ids = validation_ids()
    path = os.path.join(OUT, f"{a.name}_val.npz")
    done_ids, done = [], {}
    if os.path.exists(path):
        z = np.load(path)
        done_ids = [str(i) for i in z["ids"]]
        done = {k: [z[k].astype(np.float32)] for k in z.files if k != "ids"}
    todo = [m for m in ids if m not in set(done_ids)]
    print(f"[{a.name}] {len(done_ids)} done, {len(todo)} to go", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), a.chunk):
        part = todo[i:i + a.chunk]
        f = run_extract(a.name, [image_path(m) for m in part], threads=a.threads)
        for k, v in f.items():
            done.setdefault(k, []).append(v)
        done_ids += part
        np.savez_compressed(path, ids=np.array(done_ids),
                            **{k: np.concatenate(v).astype(np.float16) for k, v in done.items()})
        rate = (time.time() - t0) / (i + len(part))
        eta = rate * (len(todo) - i - len(part)) / 60.0
        print(f"  [{a.name}] {len(done_ids)}/{len(ids)} ({rate:.2f}s/img, ETA {eta:.1f}m)", flush=True)
    print(f"[{a.name}] DONE -> {path}", flush=True)


if __name__ == "__main__":
    main()
