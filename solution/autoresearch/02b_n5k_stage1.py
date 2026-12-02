"""Phase 2B-1: Stage-1 vision models on `n5k` (5-fold CV on fit, n=1,818).

Tests:
  - EigenRidge (linear, zscore & zscore_l2) on qwen_vis_all and qwen_vis_all+dino_b
  - EigenKernelRidge (RBF, Laplace, Poly2) across gammas
  - Multi-task PyTorch MLP (BCE presence + masked Huber grams + L1 log-mass)
  - Softmax Cosine kNN
  - Ensemble of diverse Stage-1 models
  - Global threshold vs Exact Poisson-Binomial Expected F1 maximization (Dembczynski)
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(6)

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
sys.path.insert(0, SOL)
sys.path.insert(0, HERE)

from common import bench, source_of  # noqa: E402
from cv_eval import get_cv_folds, get_fit_ids, get_scorer  # noqa: E402
from fast_utils import EigenKernelRidge, EigenRidge, load_features_matrix, optimal_f1_subset  # noqa: E402
from foodlab import heads as H  # noqa: E402

Q_VIS = [("qwen", ["vision_L05", "vision_L11", "vision_L17", "vision_L23", "llm_L00_img"])]
D_912 = [("dinov2-base", ["L09_cls", "L09_mean", "L12_cls", "L12_mean"])]
D_ALL = [("dinov2-base", ["L03_cls", "L03_mean", "L06_cls", "L06_mean", "L09_cls", "L09_mean", "L12_cls", "L12_mean"])]
QD_912 = Q_VIS + D_912
QD_ALL = Q_VIS + D_ALL


def fit_predict_mlp(X_tr, Y_tr, G_tr, M_tr, X_va, hidden=512, dropout=0.35, epochs=70, lr=8e-4, wd=2e-2, seed=0):
    torch.manual_seed(seed)
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Z_tr = torch.tensor((X_tr - mu) / sd, dtype=torch.float32)
    Z_va = torch.tensor((X_va - mu) / sd, dtype=torch.float32)
    Yt = torch.tensor(Y_tr, dtype=torch.float32)
    Gt = torch.tensor(np.log1p(G_tr), dtype=torch.float32)
    Mt = torch.tensor(np.log1p(M_tr), dtype=torch.float32)
    k = Y_tr.shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Dropout(0.15),
                nn.Linear(Z_tr.shape[1], hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden // 2),
                nn.LayerNorm(hidden // 2),
                nn.GELU(),
                nn.Dropout(dropout * 0.7),
            )
            self.p = nn.Linear(hidden // 2, k)
            self.g = nn.Linear(hidden // 2, k)
            self.m = nn.Linear(hidden // 2, 1)

        def forward(self, x):
            h = self.net(x)
            return self.p(h), self.g(h), self.m(h).squeeze(-1)

    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    bs = 64
    steps = epochs * ((len(Z_tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    bce = nn.BCEWithLogitsLoss()
    l1 = nn.SmoothL1Loss(reduction="none", beta=0.2)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(Z_tr))
        for i in range(0, len(Z_tr), bs):
            idx = perm[i:i + bs]
            p, g, m = model(Z_tr[idx])
            pres = Yt[idx]
            loss_p = bce(p, pres) * 10.0
            loss_g = (l1(g, Gt[idx]) * pres).sum() / pres.sum().clamp(min=1.0)
            loss_m = l1(m, Mt[idx]).mean() * 3.0
            loss = loss_p + loss_g + loss_m
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()

    model.eval()
    with torch.no_grad():
        p, g, m = model(Z_va)
    return torch.sigmoid(p).numpy(), np.expm1(g.numpy()), np.expm1(m.numpy())


def fit_predict_knn(X_tr, Y_tr, G_tr, M_tr, X_va, k=15, temp=15.0):
    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-6
    Z_tr = (X_tr - mu) / sd
    Z_va = (X_va - mu) / sd
    Z_tr = Z_tr / (np.linalg.norm(Z_tr, axis=1, keepdims=True) + 1e-8)
    Z_va = Z_va / (np.linalg.norm(Z_va, axis=1, keepdims=True) + 1e-8)
    sim = Z_va @ Z_tr.T
    nn_idx = np.argsort(-sim, axis=1)[:, :k]
    s = np.take_along_axis(sim, nn_idx, 1)
    w = np.exp(temp * (s - s.max(axis=1, keepdims=True)))
    w = w / w.sum(axis=1, keepdims=True)
    P = (Y_tr[nn_idx] * w[..., None]).sum(1)
    G = (G_tr[nn_idx] * w[..., None]).sum(1) / np.maximum((Y_tr[nn_idx] * w[..., None]).sum(1), 1e-6)
    M = np.expm1((np.log1p(M_tr)[nn_idx] * w).sum(1))
    return P.astype(np.float32), G.astype(np.float32), M.astype(np.float32)


def eval_stage1(name, oof_P, oof_G, oof_M, oof_vocabs, oof_Ytrue, n5_ids, b, sc):
    # Fast vectorized threshold sweep (0.01s), then exact Scorer.score once!
    best_thr, best_if1 = 0.40, -1.0
    for thr in (0.25, 0.30, 0.35, 0.40, 0.45):
        f1s = []
        for m in n5_ids:
            p = oof_P[m]
            yt = oof_Ytrue[m]
            yp = p >= thr
            if not yp.any():
                yp = np.zeros_like(yp)
                yp[int(np.argmax(p))] = True
            tp = int((yp & yt).sum())
            den = int(yp.sum() + yt.sum())
            f1s.append(1.0 if den == 0 else 2.0 * tp / den)
        mf1 = float(np.mean(f1s))
        if mf1 > best_if1:
            best_if1, best_thr = mf1, thr

    preds = {m: H.to_ingredients(oof_vocabs[m], oof_P[m], oof_G[m], oof_M[m], best_thr) for m in n5_ids}
    best_r = sc.score(preds)
    # Also test DP-F1 ONLY via fast exact check (great for calibrated MLP/kNN/ens)
    f1s_dp = []
    for m in n5_ids:
        yt = oof_Ytrue[m]
        keep = optimal_f1_subset(oof_P[m], min_items=1)
        yp = np.zeros(len(yt), dtype=bool)
        yp[keep] = True
        tp = int((yp & yt).sum())
        den = int(yp.sum() + yt.sum())
        f1s_dp.append(1.0 if den == 0 else 2.0 * tp / den)
    dp_if1 = float(np.mean(f1s_dp))

    print(f"  {name:34s} | thr={best_thr:.2f}: if1={best_r['ingredient_f1']:.4f} gf1={best_r['group_f1']:.4f} "
          f"wM={best_r['weight_wmape']:.2f}% mM={best_r['matched_wmape']:.1f}% | DP-if1={dp_if1:.4f}", flush=True)
    return best_r


def main():
    b = bench()
    sc = get_scorer()
    folds = get_cv_folds()
    n5_ids = [m for m in get_fit_ids() if source_of(m) == "n5k"]

    # Preload matrices once
    X_q = {m: x for m, x in zip(n5_ids, load_features_matrix(Q_VIS, n5_ids))}
    X_qd = {m: x for m, x in zip(n5_ids, load_features_matrix(QD_912, n5_ids))}
    X_qda = {m: x for m, x in zip(n5_ids, load_features_matrix(QD_ALL, n5_ids))}

    def stack_X(d, ids):
        return np.stack([d[m] for m in ids])

    models_oof = {}
    oof_vocabs = {}
    oof_Ytrue = {}
    t_all_folds = []
    for tr, va in folds:
        tr_n5 = [m for m in tr if source_of(m) == "n5k"]
        va_n5 = [m for m in va if source_of(m) == "n5k"]
        t_n5 = H.Targets(b, tr_n5, k=215)
        Y, G, M = t_n5.matrices(tr_n5)
        Y_va, _, _ = t_n5.matrices(va_n5)
        for i, m in enumerate(va_n5):
            oof_vocabs[m] = t_n5.vocab
            oof_Ytrue[m] = Y_va[i] > 0.5
        t_all_folds.append((tr_n5, va_n5, t_n5, Y, G, M))

    def run_model(name, fn):
        t0 = time.time()
        oP, oG, oM = {}, {}, {}
        for tr_n5, va_n5, t_n5, Y, G, M in t_all_folds:
            P, Gp, Mp = fn(tr_n5, va_n5, Y, G, M)
            for i, m in enumerate(va_n5):
                oP[m], oG[m], oM[m] = P[i], Gp[i], float(Mp[i])
        models_oof[name] = (oP, oG, oM)
        eval_stage1(f"{name} ({time.time()-t0:.1f}s)", oP, oG, oM, oof_vocabs, oof_Ytrue, n5_ids, b, sc)

    print("=== Phase 2B-1: Stage-1 Vision Models on n5k (5-fold CV, n=1,818) ===", flush=True)

    alphas_lin = (30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0)
    alphas_k = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)

    def make_ridge(Xmap, norm="zscore", alphas=alphas_lin):
        def fn(tr_n5, va_n5, Y, G, M):
            T = np.hstack([Y, np.log1p(G), np.log1p(M)[:, None]])
            mod = EigenRidge(alphas=alphas, per_target=True, norm=norm).fit(stack_X(Xmap, tr_n5), T)
            out = mod.predict(stack_X(Xmap, va_n5))
            k = Y.shape[1]
            return out[:, :k].clip(0, 1), np.expm1(out[:, k:2 * k]), np.expm1(out[:, -1])
        return fn

    def make_kridge(Xmap, kernel="rbf", gamma=1.0, degree=2):
        def fn(tr_n5, va_n5, Y, G, M):
            T = np.hstack([Y, np.log1p(G), np.log1p(M)[:, None]])
            mod = EigenKernelRidge(kernel=kernel, gamma=gamma, degree=degree,
                                   alphas=alphas_k, per_target=True, norm="zscore_l2").fit(stack_X(Xmap, tr_n5), T)
            out = mod.predict(stack_X(Xmap, va_n5))
            k = Y.shape[1]
            return out[:, :k].clip(0, 1), np.expm1(out[:, k:2 * k]), np.expm1(out[:, -1])
        return fn

    run_model("ridge_qvis_zscore", make_ridge(X_q, "zscore", alphas_lin))
    run_model("ridge_qd912_zscore", make_ridge(X_qd, "zscore", alphas_lin))
    run_model("ridge_qdall_zscore", make_ridge(X_qda, "zscore", alphas_lin))
    run_model("rbf_qvis_g1.0", make_kridge(X_q, "rbf", 1.0))
    run_model("rbf_qd912_g0.5", make_kridge(X_qd, "rbf", 0.5))
    run_model("rbf_qd912_g1.0", make_kridge(X_qd, "rbf", 1.0))
    run_model("rbf_qd912_g2.0", make_kridge(X_qd, "rbf", 2.0))
    run_model("rbf_qdall_g1.0", make_kridge(X_qda, "rbf", 1.0))
    run_model("laplace_qd912_g1.0", make_kridge(X_qd, "laplace", 1.0))
    run_model("poly2_qd912", make_kridge(X_qd, "poly", 1.0, degree=2))
    run_model("knn15_qd912", lambda tr, va, Y, G, M: fit_predict_knn(stack_X(X_qd, tr), Y, G, M, stack_X(X_qd, va), k=15, temp=15.0))
    run_model("mlp_qd912_s0", lambda tr, va, Y, G, M: fit_predict_mlp(stack_X(X_qd, tr), Y, G, M, stack_X(X_qd, va), seed=0))
    run_model("mlp_qd912_s1", lambda tr, va, Y, G, M: fit_predict_mlp(stack_X(X_qd, tr), Y, G, M, stack_X(X_qd, va), seed=1))

    # Test Stage-1 ensembles!
    print("\n--- Stage-1 Ensembles ---", flush=True)
    for ename, weights in [
        ("ens_rbf_mlp", [("rbf_qd912_g1.0", 0.5), ("mlp_qd912_s0", 0.25), ("mlp_qd912_s1", 0.25)]),
        ("ens_rbf_lap_mlp", [("rbf_qd912_g1.0", 0.35), ("laplace_qd912_g1.0", 0.25), ("mlp_qd912_s0", 0.2), ("mlp_qd912_s1", 0.2)]),
        ("ens_all_diverse", [("ridge_qd912_zscore", 0.15), ("rbf_qd912_g1.0", 0.30), ("laplace_qd912_g1.0", 0.20),
                             ("rbf_qvis_g1.0", 0.10), ("mlp_qd912_s0", 0.125), ("mlp_qd912_s1", 0.125)]),
    ]:
        oP, oG, oM = {}, {}, {}
        for m in n5_ids:
            oP[m] = sum(w * models_oof[k][0][m] for k, w in weights)
            oG[m] = sum(w * models_oof[k][1][m] for k, w in weights)
            oM[m] = float(np.exp(sum(w * np.log(max(models_oof[k][2][m], 1.0)) for k, w in weights)))
        eval_stage1(ename, oP, oG, oM, oof_vocabs, oof_Ytrue, n5_ids, b, sc)


if __name__ == "__main__":
    main()
