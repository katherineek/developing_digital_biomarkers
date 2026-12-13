"""Extract the pipeline_v3 '2b' vision features for the 522 class-test photos.

Reuses the exact extraction code used for train/val:
  - qwenvis     : extract_val_extras.extract_qwenvis       -> cache/features/qwenvis_test.npz
  - dinov2-b518 : gpu_extract_siglip384.extract_dinov2_518 -> cache/features/dinov2-b518_test.npz
                  (flip-averaged 518 px; runs on CUDA if available, else CPU in fp32)

fast_utils.load_backbone_dict merges these *_test.npz files next to the *_val.npz ones.

    python autoresearch/extract_test_features.py dinov2-b518
    python autoresearch/extract_test_features.py qwenvis
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
for p in (SOL, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import HERE as SOL_HERE, image_path, test_ids  # noqa: E402

OUT = os.path.join(SOL_HERE, "cache", "features")


def run(name, paths, threads):
    if name == "qwenvis":
        from extract_val_extras import extract_qwenvis
        return extract_qwenvis(paths, batch=4, threads=threads)
    from transformers import AutoImageProcessor, AutoModel
    from gpu_extract_siglip384 import extract_dinov2_518
    torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base", local_files_only=True)
    model = AutoModel.from_pretrained("facebook/dinov2-base", local_files_only=True).to(device).eval()
    return extract_dinov2_518(paths, proc, model, device, batch=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["qwenvis", "dinov2-b518"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=48)
    a = ap.parse_args()
    ids = test_ids()
    path = os.path.join(OUT, f"{a.name}_test.npz")
    part_path = path.replace(".npz", ".partial.npz")
    done_ids, done = [], {}
    if os.path.exists(part_path):  # resume after an interruption
        z = np.load(part_path)
        done_ids = [str(m) for m in z["ids"]]
        done = {k: [z[k]] for k in z.files if k != "ids"}
    todo = [m for m in ids if m not in set(done_ids)]
    print(f"[{a.name}] {len(done_ids)} done, {len(todo)} to go", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), a.chunk):
        part = todo[i:i + a.chunk]
        for k, v in run(a.name, [image_path(m) for m in part], a.threads).items():
            done.setdefault(k, []).append(v.astype(np.float16))
        done_ids += part
        np.savez_compressed(part_path, ids=np.array(done_ids), **{k: np.concatenate(v) for k, v in done.items()})
        rate = (time.time() - t0) / (i + len(part))
        print(f"  [{a.name}] {len(done_ids)}/{len(ids)} ({rate:.2f}s/img, ETA {rate * (len(todo) - i - len(part)) / 60:.1f}m)", flush=True)
    order = {m: j for j, m in enumerate(done_ids)}
    sel = [order[m] for m in ids]
    z = np.load(part_path)
    np.savez_compressed(path, ids=np.array(ids), **{k: z[k][sel] for k in z.files if k != "ids"})
    os.remove(part_path)
    print(f"[{a.name}] {len(ids)} imgs -> {path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
