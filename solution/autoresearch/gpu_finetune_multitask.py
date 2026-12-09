"""End-to-End Multi-Task Fine-Tuning of a SINGLE Vision Backbone on RTX 3060 Ti (8GB VRAM).

Strict CV hygiene:
  - Fixed cosine schedule + EMA (ZERO early-stopping peeking at validation fold!).
  - NO RandomResizedCrop (preserving full plate area & ingredients for exact mass/portion learning!).
  - Supports: `siglip_b384` (384x384), `convnext_b384` (384x384), `dinov2_b336` (336x336).

Outputs saved to solution/autoresearch/v3_cache/ft_{arch}_{mode}.pkl:
  - Per-meal OOF / test predictions: mass_dir, mass_rat, prot_dir, prot_dens, P_grp(25), G_grp(25), emb_ft
  - Per-fold n5k vocab + P_n5 + G_n5 (aligned to exact fold vocab from H.Targets(b, n5_tr, k=215))
"""
import argparse
import copy
import os
import pickle
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from common import bench, image_path, source_of, validation_ids  # noqa: E402
from cv_eval import get_cv_folds, get_fit_ids, get_heldout_ids, get_scorer, load_all_gemini  # noqa: E402
from foodlab import heads as H  # noqa: E402

CACHE_DIR = os.path.join(HERE, "v3_cache")
os.makedirs(CACHE_DIR, exist_ok=True)
PROMPTS = ("gepa", "workshop_base", "v1")


def letterbox_pad(img, size, fill=(128, 128, 128)):
    """Aspect-ratio-preserving resize + pad so portrait january plates aren't squished!"""
    w, h = img.size
    scale = size / max(w, h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    im = img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return canvas


class MealDataset(Dataset):
    """Pre-caches letterboxed RGB uint8 images in RAM (~1 GB for 2,340 imgs) so GPU runs at ~98% util!"""
    _IMG_RAM_CACHE = {}

    def __init__(self, ids, arch, img_size, mean, std, train=True, targets=None, letterbox=True):
        self.ids = ids
        self.paths = [image_path(m) for m in ids]
        self.src = np.array([1 if source_of(m) == "january" else 0 for m in ids], dtype=np.int64)
        self.img_size = img_size
        self.letterbox = letterbox
        self.train = train
        self.targets = targets
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

        cache_key = (img_size, letterbox)
        if cache_key not in MealDataset._IMG_RAM_CACHE:
            MealDataset._IMG_RAM_CACHE[cache_key] = {}
        rcache = MealDataset._IMG_RAM_CACHE[cache_key]

        ars = []
        for m, p in zip(ids, self.paths):
            if m not in rcache:
                with Image.open(p) as im:
                    w, h = im.size
                    im = im.convert("RGB")
                    im_r = letterbox_pad(im, img_size) if letterbox else im.resize((img_size, img_size), Image.BICUBIC)
                rcache[m] = (np.array(im_r, dtype=np.uint8), float(np.log(max(w, 1) / max(h, 1))))
            ars.append(rcache[m][1])
        self.rcache = rcache
        self.log_ar = np.array(ars, dtype=np.float32)

        if train:
            # Fast tensor-level augmentations (NO RandomResizedCrop! Keep full plate & ingredients intact!)
            self.tf = transforms.Compose([
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomApply([transforms.RandomAffine(degrees=15, translate=(0.04, 0.04), scale=(0.95, 1.05))], p=0.6),
                transforms.RandomApply([transforms.ColorJitter(0.15, 0.15, 0.12, 0.02)], p=0.5),
            ])
        else:
            self.tf = None

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        arr = self.rcache[self.ids[idx]][0]
        # uint8 [H, W, 3] -> float32 [3, H, W] in [0, 1]
        t = torch.from_numpy(arr).permute(2, 0, 1)
        if self.train and self.tf is not None:
            t = self.tf(t)
        x = (t.float().div_(255.0) - self.mean) / self.std
        item = {
            "x": x,
            "src": self.src[idx],
            "log_ar": self.log_ar[idx],
            "idx": idx,
        }
        if not self.train:
            tf = torch.flip(torch.from_numpy(arr).permute(2, 0, 1), dims=[2])
            item["x_flip"] = (tf.float().div_(255.0) - self.mean) / self.std
        if self.targets is not None:
            for k, arr_t in self.targets.items():
                item[k] = arr_t[idx]
        return item


class MultiTaskFoodNet(nn.Module):
    def __init__(self, arch, n_grps, n_n5k=215):
        super().__init__()
        self.arch = arch
        if arch == "siglip_b384":
            full = AutoModel.from_pretrained("google/siglip-base-patch16-384", local_files_only=True)
            self.backbone = full.vision_model
            self.feat_dim = 768 * 3  # pooler + L12_mean + L12_std
        elif arch == "convnext_b384":
            self.backbone = AutoModel.from_pretrained("facebook/convnext-base-224-22k-1k", local_files_only=True)
            self.feat_dim = 1024 * 2 + 512  # S4_mean + S4_max + S3_mean
        elif arch == "dinov2_b336":
            self.backbone = AutoModel.from_pretrained("facebook/dinov2-base", local_files_only=True)
            self.feat_dim = 768 * 2  # L12_cls + L12_mean
        else:
            raise ValueError(arch)

        hid = 512
        self.src_film = nn.Embedding(2, hid * 2)
        self.ar_proj = nn.Linear(1, hid)
        self.neck = nn.Sequential(
            nn.LayerNorm(self.feat_dim),
            nn.Dropout(0.25),
            nn.Linear(self.feat_dim, hid),
            nn.GELU(),
            nn.LayerNorm(hid),
        )
        self.drop = nn.Dropout(0.20)
        # Task heads
        self.head_mass = nn.Linear(hid, 2)      # [log_M, log(M / M_gem)]
        self.head_prot = nn.Linear(hid, 2)      # [raw_P, raw_dens]
        self.head_grp_y = nn.Linear(hid, n_grps)
        self.head_grp_g = nn.Linear(hid, n_grps)
        self.head_n5_y = nn.Linear(hid, n_n5k)
        self.head_n5_g = nn.Linear(hid, n_n5k)
        self.head_aux = nn.Linear(hid, 3)       # [log1p(kcal), log1p(carb), log1p(fat)]

        # Initialize mass/prot bias nicely
        nn.init.constant_(self.head_mass.bias[0], 5.4)  # exp(5.4) ~ 220g
        nn.init.constant_(self.head_mass.bias[1], 0.0)

    def extract_feat(self, x):
        if self.arch == "siglip_b384":
            vo = self.backbone(pixel_values=x, output_hidden_states=True)
            h12 = vo.hidden_states[-1]
            return torch.cat([vo.pooler_output, h12.mean(1), h12.std(1)], dim=1)
        elif self.arch == "convnext_b384":
            res = self.backbone(pixel_values=x, output_hidden_states=True)
            s3 = res.hidden_states[-2]
            s4 = res.hidden_states[-1]
            return torch.cat([s4.mean(dim=(2, 3)), s4.amax(dim=(2, 3)), s3.mean(dim=(2, 3))], dim=1)
        elif self.arch == "dinov2_b336":
            res = self.backbone(pixel_values=x, output_hidden_states=True)
            h12 = res.hidden_states[-1]
            return torch.cat([h12[:, 0], h12[:, 1:].mean(1)], dim=1)

    def forward(self, x, src, log_ar):
        f = self.extract_feat(x)
        h = self.neck(f)
        film = self.src_film(src)
        gamma, beta = film.chunk(2, dim=-1)
        h = h * (1.0 + 0.1 * gamma) + 0.1 * beta + 0.1 * self.ar_proj(log_ar.unsqueeze(-1))
        hd = self.drop(h)
        m_out = self.head_mass(hd)
        p_out = self.head_prot(hd)
        return {
            "emb": h,
            "log_m": m_out[:, 0],
            "log_m_rat": m_out[:, 1],
            "prot_dir": F.softplus(p_out[:, 0]) * 20.0,
            "prot_dens": torch.sigmoid(p_out[:, 1]) * 0.55,
            "grp_logits": self.head_grp_y(hd),
            "grp_shares": F.softmax(self.head_grp_g(hd), dim=-1),
            "n5_logits": self.head_n5_y(hd),
            "n5_log_g": self.head_n5_g(hd),
            "aux": self.head_aux(hd),
        }


def get_img_cfg(arch):
    if arch == "siglip_b384":
        return 384, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 16
    elif arch == "convnext_b384":
        return 384, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 16
    elif arch == "dinov2_b336":
        return 336, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 16
    raise ValueError(arch)


def train_and_predict_fold(arch, tr_ids, va_ids, all_groups, g2i, gem, epochs=14, lr_bb=4e-5, lr_head=6e-4, seed=42, letterbox=True):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    b = bench()
    sc = get_scorer()
    mapper = sc.mapper
    n_grps = len(all_groups)

    # Strict fold-local n5k vocab (k=215)
    n5_tr_ids = [m for m in tr_ids if source_of(m) == "n5k"]
    t_n5 = H.Targets(b, n5_tr_ids, k=215)
    K5 = len(t_n5.vocab)
    Y5_tr_sub, G5_tr_sub, _ = t_n5.matrices(n5_tr_ids)
    n5_map = {m: i for i, m in enumerate(n5_tr_ids)}

    # Build target tensors for tr_ids
    N = len(tr_ids)
    ym = b.meals.loc[tr_ids, "total_mass_g"].values.astype(np.float32)
    yp = b.meals.loc[tr_ids, "protein_g"].values.astype(np.float32)
    gm = np.array([max(float(np.median([sum(gem[p].get(m, ({}, None))[0].values()) for p in PROMPTS])), 10.0) for m in tr_ids], dtype=np.float32)
    aux = np.column_stack([
        np.log1p(np.maximum(b.meals.loc[tr_ids, "energy_kcal"].values, 0.0)),
        np.log1p(np.maximum(b.meals.loc[tr_ids, "carb_g"].values, 0.0)),
        np.log1p(np.maximum(b.meals.loc[tr_ids, "fat_g"].values, 0.0)),
    ]).astype(np.float32)
    aux_mu, aux_sd = aux.mean(0), aux.std(0) + 1e-6
    aux_z = (aux - aux_mu) / aux_sd

    Y_grp = np.zeros((N, n_grps), dtype=np.float32)
    G_grp = np.zeros((N, n_grps), dtype=np.float32)
    Y_n5 = np.zeros((N, K5), dtype=np.float32)
    G_n5 = np.zeros((N, K5), dtype=np.float32)
    is_n5 = np.zeros(N, dtype=np.float32)
    for i, m in enumerate(tr_ids):
        tot = max(float(ym[i]), 1.0)
        for nm, gr in sc.truth[m]:
            if nm:
                g = mapper(nm)
                if g in g2i:
                    Y_grp[i, g2i[g]] = 1.0
                    G_grp[i, g2i[g]] += gr / tot
        if m in n5_map:
            is_n5[i] = 1.0
            Y_n5[i] = Y5_tr_sub[n5_map[m]]
            G_n5[i] = G5_tr_sub[n5_map[m]]

    targets = {
        "ym": ym, "yp": yp, "gm": gm, "aux": aux_z,
        "Y_grp": Y_grp, "G_grp": G_grp, "Y_n5": Y_n5, "G_n5": G_n5, "is_n5": is_n5,
    }
    img_size, mean, std, bs = get_img_cfg(arch)
    ds_tr = MealDataset(tr_ids, arch, img_size, mean, std, train=True, targets=targets, letterbox=letterbox)
    ds_va = MealDataset(va_ids, arch, img_size, mean, std, train=False, targets=None, letterbox=letterbox)
    dl_tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
    dl_va = DataLoader(ds_va, batch_size=bs * 2, shuffle=False, num_workers=0, pin_memory=True)

    model = MultiTaskFoodNet(arch, n_grps, K5).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    bb_params = list(model.backbone.parameters())
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": lr_bb},
        {"params": head_params, "lr": lr_head},
    ], weight_decay=0.03)

    total_steps = epochs * len(dl_tr)
    warm_steps = int(1.5 * len(dl_tr))
    scaler = torch.amp.GradScaler("cuda")
    m_scale_n5 = float(ym[is_n5 > 0.5].mean())
    m_scale_ja = float(ym[is_n5 < 0.5].mean()) if (is_n5 < 0.5).any() else m_scale_n5

    step = 0
    for ep in range(epochs):
        t_ep = time.time()
        model.train()
        ep_loss = 0.0
        for batch in dl_tr:
            step += 1
            if step <= warm_steps:
                lr_mult = step / max(warm_steps, 1)
            else:
                prog = (step - warm_steps) / max(total_steps - warm_steps, 1)
                lr_mult = 0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * prog))
            opt.param_groups[0]["lr"] = lr_bb * lr_mult
            opt.param_groups[1]["lr"] = lr_head * lr_mult

            x = batch["x"].to(device, non_blocking=True)
            src = batch["src"].to(device, non_blocking=True)
            log_ar = batch["log_ar"].to(device, non_blocking=True)
            ym_b = batch["ym"].to(device, non_blocking=True)
            yp_b = batch["yp"].to(device, non_blocking=True)
            gm_b = batch["gm"].to(device, non_blocking=True)
            aux_b = batch["aux"].to(device, non_blocking=True)
            yg_b = batch["Y_grp"].to(device, non_blocking=True)
            gg_b = batch["G_grp"].to(device, non_blocking=True)
            yn5_b = batch["Y_n5"].to(device, non_blocking=True)
            gn5_b = batch["G_n5"].to(device, non_blocking=True)
            isn5_b = batch["is_n5"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(x, src, log_ar)
                # 1) Mass loss (exact wMAPE-aligned + log SmoothL1 + ratio-residual!)
                m_dir = torch.exp(out["log_m"].clamp(1.0, 8.0))
                m_rat = gm_b * torch.exp(out["log_m_rat"].clamp(-2.0, 2.0))
                m_norm = torch.where(src == 0, torch.full_like(ym_b, m_scale_n5), torch.full_like(ym_b, m_scale_ja))
                l_mass = (
                    (torch.abs(m_dir - ym_b) / m_norm).mean()
                    + 0.4 * F.smooth_l1_loss(out["log_m"], torch.log(ym_b.clamp(min=2.0)))
                    + 0.6 * (torch.abs(m_rat - ym_b) / m_norm).mean()
                )
                # 2) Protein loss (exact L1 MAE + density*mass!)
                p_dxm = out["prot_dens"] * m_dir.detach()
                l_prot = (
                    torch.abs(out["prot_dir"] - yp_b).mean() / 15.0
                    + 0.5 * torch.abs(p_dxm - yp_b).mean() / 15.0
                    + 0.3 * F.smooth_l1_loss(out["prot_dens"], (yp_b / ym_b.clamp(min=10.0)).clamp(0, 0.55)) * 10.0
                )
                # 3) Shared 25 Food Groups
                l_grp = F.binary_cross_entropy_with_logits(out["grp_logits"], yg_b) * 2.5 + F.l1_loss(out["grp_shares"], gg_b) * 5.0
                # 4) n5k 215-vocab presence + masked conditional grams
                if isn5_b.sum() > 0:
                    m5 = isn5_b > 0.5
                    l_n5_y = F.binary_cross_entropy_with_logits(out["n5_logits"][m5], yn5_b[m5]) * 10.0
                    pos_mask = yn5_b[m5] > 0.5
                    if pos_mask.any():
                        l_n5_g = F.smooth_l1_loss(out["n5_log_g"][m5][pos_mask], torch.log(gn5_b[m5][pos_mask].clamp(min=0.5))) * 0.5
                    else:
                        l_n5_g = 0.0
                else:
                    l_n5_y = l_n5_g = 0.0
                # 5) Aux macros
                l_aux = F.smooth_l1_loss(out["aux"], aux_b) * 0.25
                loss = l_mass + l_prot + l_grp + l_n5_y + l_n5_g + l_aux

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            # EMA update
            ema_decay = min(0.992, (1 + step) / (10 + step))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_decay).add_(pm.data, alpha=1.0 - ema_decay)
            ep_loss += float(loss.item())
        if (ep + 1) in (1, 5, 10, epochs):
            print(f"    ep {ep+1:2d}/{epochs} loss={ep_loss/len(dl_tr):.4f} ({time.time()-t_ep:.1f}s/ep)", flush=True)

    # Inference with 2x flip TTA using EMA model!
    ema_model.eval()
    gm_va = np.array([max(float(np.median([sum(gem[p].get(m, ({}, None))[0].values()) for p in PROMPTS])), 10.0) for m in va_ids], dtype=np.float32)
    Nva = len(va_ids)
    res = {
        "mass_dir": np.zeros(Nva, dtype=np.float32),
        "mass_rat": np.zeros(Nva, dtype=np.float32),
        "prot_dir": np.zeros(Nva, dtype=np.float32),
        "prot_dens": np.zeros(Nva, dtype=np.float32),
        "P_grp": np.zeros((Nva, n_grps), dtype=np.float32),
        "G_grp": np.zeros((Nva, n_grps), dtype=np.float32),
        "P_n5": np.zeros((Nva, K5), dtype=np.float32),
        "G_n5": np.zeros((Nva, K5), dtype=np.float32),
        "emb": np.zeros((Nva, 512), dtype=np.float32),
        "n5_vocab": list(t_n5.vocab),
    }
    with torch.no_grad():
        for batch in dl_va:
            idxs = batch["idx"].numpy()
            src = batch["src"].to(device)
            log_ar = batch["log_ar"].to(device)
            o1, o2 = None, None
            with torch.amp.autocast("cuda", dtype=torch.float16):
                o1 = ema_model(batch["x"].to(device), src, log_ar)
                o2 = ema_model(batch["x_flip"].to(device), src, log_ar)
            lm = 0.5 * (o1["log_m"].float() + o2["log_m"].float()).cpu().numpy()
            lr = 0.5 * (o1["log_m_rat"].float() + o2["log_m_rat"].float()).cpu().numpy()
            res["mass_dir"][idxs] = np.exp(np.clip(lm, 1.0, 8.0))
            res["mass_rat"][idxs] = gm_va[idxs] * np.exp(np.clip(lr, -2.0, 2.0))
            res["prot_dir"][idxs] = 0.5 * (o1["prot_dir"].float() + o2["prot_dir"].float()).cpu().numpy()
            res["prot_dens"][idxs] = 0.5 * (o1["prot_dens"].float() + o2["prot_dens"].float()).cpu().numpy()
            res["P_grp"][idxs] = 0.5 * (torch.sigmoid(o1["grp_logits"].float()) + torch.sigmoid(o2["grp_logits"].float())).cpu().numpy()
            res["G_grp"][idxs] = 0.5 * (o1["grp_shares"].float() + o2["grp_shares"].float()).cpu().numpy()
            res["P_n5"][idxs] = 0.5 * (torch.sigmoid(o1["n5_logits"].float()) + torch.sigmoid(o2["n5_logits"].float())).cpu().numpy()
            res["G_n5"][idxs] = np.exp(np.clip(0.5 * (o1["n5_log_g"].float() + o2["n5_log_g"].float()).cpu().numpy(), -0.7, 6.9))
            res["emb"][idxs] = 0.5 * (o1["emb"].float() + o2["emb"].float()).cpu().numpy()

    del model, ema_model, opt
    torch.cuda.empty_cache()
    return res


def run_cv(arch, epochs=14, lr_bb=4e-5, letterbox=True):
    t0 = time.time()
    b = bench()
    sc = get_scorer()
    fit_ids = get_fit_ids()
    folds = get_cv_folds()
    gem = load_all_gemini()
    all_groups = sorted({g for m in fit_ids for g in sc.groups.get(m, set())})
    g2i = {g: j for j, g in enumerate(all_groups)}

    print(f"=== GPU MULTI-TASK FINE-TUNE 5-FOLD CV: {arch} (epochs={epochs}, lr_bb={lr_bb}, letterbox={letterbox}) ===", flush=True)
    fold_outs = []
    oof = {k: {} for k in ("mass_dir", "mass_rat", "prot_dir", "prot_dens", "P_grp", "G_grp", "emb")}
    n5_f1s = []

    for fi, (tr, va) in enumerate(folds):
        tf = time.time()
        res = train_and_predict_fold(arch, tr, va, all_groups, g2i, gem, epochs=epochs, lr_bb=lr_bb, seed=42 + fi, letterbox=letterbox)
        fold_outs.append({"va": va, "res": res})
        for i, m in enumerate(va):
            for k in oof:
                oof[k][m] = res[k][i]

        # Fold quick score
        ym_va = b.meals.loc[va, "total_mass_g"].values
        yp_va = b.meals.loc[va, "protein_g"].values
        is_n5 = np.array([source_of(m) == "n5k" for m in va])
        wm5 = 100 * np.abs(res["mass_dir"][is_n5] - ym_va[is_n5]).sum() / ym_va[is_n5].sum()
        wmj = 100 * np.abs(res["mass_dir"][~is_n5] - ym_va[~is_n5]).sum() / ym_va[~is_n5].sum()
        wmj_r = 100 * np.abs(res["mass_rat"][~is_n5] - ym_va[~is_n5]).sum() / ym_va[~is_n5].sum()
        pm5 = np.abs(res["prot_dir"][is_n5] - yp_va[is_n5]).mean()
        pmj = np.abs(res["prot_dir"][~is_n5] - yp_va[~is_n5]).mean()

        # n5k F1 on va n5k
        n5_tr = [m for m in tr if source_of(m) == "n5k"]
        n5_va = [m for m in va if source_of(m) == "n5k"]
        t_n5 = H.Targets(b, n5_tr, k=215)
        Y5_va, _, _ = t_n5.matrices(n5_va)
        pb = (res["P_n5"][is_n5] > 0.35).astype(float)
        tp = (pb * Y5_va).sum(1)
        f1 = np.mean(np.where(pb.sum(1) + Y5_va.sum(1) > 0, 2 * tp / np.maximum(pb.sum(1) + Y5_va.sum(1), 1), 1.0))
        n5_f1s.append(float(f1))

        print(f"  Fold {fi+1}/5 ({time.time()-tf:.1f}s) | n5F1={f1:.4f} | "
              f"wM: n5={wm5:5.2f}% ja_dir={wmj:5.2f}% ja_rat={wmj_r:5.2f}% | "
              f"P_MAE: n5={pm5:5.3f}g ja={pmj:5.3f}g", flush=True)

    # Full 5-fold OOF summary
    ym_all = b.meals.loc[fit_ids, "total_mass_g"].values
    yp_all = b.meals.loc[fit_ids, "protein_g"].values
    is_n5_all = np.array([source_of(m) == "n5k" for m in fit_ids])
    md = np.array([oof["mass_dir"][m] for m in fit_ids])
    mr = np.array([oof["mass_rat"][m] for m in fit_ids])
    pd_ = np.array([oof["prot_dir"][m] for m in fit_ids])
    pdx = np.array([oof["prot_dens"][m] * oof["mass_dir"][m] for m in fit_ids])
    pbl = 0.5 * pd_ + 0.5 * pdx
    Pg = np.array([oof["P_grp"][m] for m in fit_ids])
    Yg = np.zeros_like(Pg)
    for i, m in enumerate(fit_ids):
        for g in sc.groups.get(m, set()):
            Yg[i, g2i[g]] = 1.0
    gb = (Pg > 0.42).astype(float)
    tp_g = (gb * Yg).sum(1)
    gf1_all = np.mean(np.where(gb.sum(1) + Yg.sum(1) > 0, 2 * tp_g / np.maximum(gb.sum(1) + Yg.sum(1), 1), 1.0))
    gf1_ja = np.mean(np.where(gb[~is_n5_all].sum(1) + Yg[~is_n5_all].sum(1) > 0,
                              2 * tp_g[~is_n5_all] / np.maximum(gb[~is_n5_all].sum(1) + Yg[~is_n5_all].sum(1), 1), 1.0))

    print(f"\n>>> [{arch}] SINGLE FINE-TUNED BACKBONE PURE-VISION 5-FOLD OOF ({time.time()-t0:.0f}s):")
    print(f"    n5k IngrF1={np.mean(n5_f1s):.4f} | GrpF1={gf1_all:.4f} (ja={gf1_ja:.4f})")
    print(f"    Mass DIR wMAPE: ALL={100*np.abs(md-ym_all).sum()/ym_all.sum():.2f}%  n5={100*np.abs(md[is_n5_all]-ym_all[is_n5_all]).sum()/ym_all[is_n5_all].sum():.2f}%  ja={100*np.abs(md[~is_n5_all]-ym_all[~is_n5_all]).sum()/ym_all[~is_n5_all].sum():.2f}%")
    print(f"    Mass RAT wMAPE: ALL={100*np.abs(mr-ym_all).sum()/ym_all.sum():.2f}%  n5={100*np.abs(mr[is_n5_all]-ym_all[is_n5_all]).sum()/ym_all[is_n5_all].sum():.2f}%  ja={100*np.abs(mr[~is_n5_all]-ym_all[~is_n5_all]).sum()/ym_all[~is_n5_all].sum():.2f}%")
    print(f"    Prot DIR MAE:   ALL={np.abs(pd_-yp_all).mean():.3f}g  n5={np.abs(pd_[is_n5_all]-yp_all[is_n5_all]).mean():.3f}g  ja={np.abs(pd_[~is_n5_all]-yp_all[~is_n5_all]).mean():.3f}g")
    print(f"    Prot BL  MAE:   ALL={np.abs(pbl-yp_all).mean():.3f}g  n5={np.abs(pbl[is_n5_all]-yp_all[is_n5_all]).mean():.3f}g  ja={np.abs(pbl[~is_n5_all]-yp_all[~is_n5_all]).mean():.3f}g")

    out_path = os.path.join(CACHE_DIR, f"ft_{arch}_cv.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({"arch": arch, "all_groups": all_groups, "oof": oof, "fold_outs": fold_outs}, f)
    print(f"    Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("arch", choices=["siglip_b384", "convnext_b384", "dinov2_b336"])
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--lr_bb", type=float, default=4e-5)
    ap.add_argument("--no_letterbox", action="store_true")
    a = ap.parse_args()
    run_cv(a.arch, epochs=a.epochs, lr_bb=a.lr_bb, letterbox=not a.no_letterbox)
