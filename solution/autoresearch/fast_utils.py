"""Fast, leak-free utilities for autoresearch: cached backbones, shared FoodDB, dual/eigen Ridge."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOL = os.path.dirname(HERE)
if SOL not in sys.path:
    sys.path.insert(0, SOL)

from common import HERE as SOL_HERE, bench  # noqa: E402
from foodlab import features as F  # noqa: E402
from foodlab.kb import FoodDB  # noqa: E402
from matching import normalise as _raw_normalise, same_food  # noqa: E402

_NORM_CACHE = {}


def normalise(name):
    res = _NORM_CACHE.get(name)
    if res is None:
        res = _raw_normalise(name)
        _NORM_CACHE[name] = res
    return res


_VOCAB_MATCH_CACHE = {}


def fast_match_to_vocab(pred_names_norm, vocab_norm_tuple):
    """Exact bipartite matching between vocab_norm_tuple and pred_names_norm, accelerated by pre-caching."""
    # Cache per (pred_name_norm, vocab_norm_tuple) which vocab indices match via same_food
    v_info = _VOCAB_MATCH_CACHE.get(vocab_norm_tuple)
    if v_info is None:
        exact = {v: i for i, v in enumerate(vocab_norm_tuple) if v}
        # Pre-index by first char and head word for fast candidate lookup
        by_head = {}
        by_first = {}
        for i, v in enumerate(vocab_norm_tuple):
            if not v:
                continue
            by_head.setdefault(v.split()[-1], []).append(i)
            by_first.setdefault(v[0], []).append(i)
        v_info = (exact, by_head, by_first, {})
        _VOCAB_MATCH_CACHE[vocab_norm_tuple] = v_info

    exact, by_head, by_first, p_cache = v_info
    p_list = sorted(set(pred_names_norm) - {""})
    if not p_list:
        return []

    # 1. Exact matches first (identical to matching._pairs)
    pairs = []
    used_v = set()
    used_p = set()
    for b in p_list:
        vi = exact.get(b)
        if vi is not None and vi not in used_v:
            pairs.append((vi, b))
            used_v.add(vi)
            used_p.add(b)

    rem_p = [b for b in p_list if b not in used_p]
    if not rem_p:
        return pairs

    # 2. Rule-based matches using cached adjacency per pred string
    adj_v = {}
    for pj, b in enumerate(rem_p):
        hits = p_cache.get(b)
        if hits is None:
            # Candidate vocab items: same head, same first char, or GENERIC link
            cands = set(by_head.get(b.split()[-1], ())) | set(by_first.get(b[0], ()))
            # Include all vocab items if b might match via GENERIC (small set)
            hits = [vi for vi, v in enumerate(vocab_norm_tuple) if v and same_food(b, v)]
            p_cache[b] = hits
        for vi in hits:
            if vi not in used_v:
                adj_v.setdefault(vi, []).append(pj)

    if not adj_v:
        return pairs

    owner = [-1] * len(rem_p)
    v_order = sorted(adj_v.keys(), key=lambda vi: vocab_norm_tuple[vi])

    def augment(vi, seen):
        for pj in adj_v[vi]:
            if pj not in seen:
                seen.add(pj)
                if owner[pj] == -1 or augment(owner[pj], seen):
                    owner[pj] = vi
                    return True
        return False

    for vi in v_order:
        augment(vi, set())

    for pj, vi in enumerate(owner):
        if vi != -1:
            pairs.append((vi, rem_p[pj]))
    return pairs


def fast_mention_features(gem, ids, vocab, prompts=("gepa", "workshop_base", "v1")):
    """Returns:
      M_p: dict[prompt -> float32 (N, K)] binary indicator that prompt matched vocab item k
      G_p: dict[prompt -> float32 (N, K)] predicted grams from prompt for vocab item k
      C:   float32 (N, K) total mention count across prompts (exact match to stack.mention_matrix)
    """
    vn_tuple = tuple(normalise(v) for v in vocab)
    N, K = len(ids), len(vocab)
    M_p = {p: np.zeros((N, K), dtype=np.float32) for p in prompts}
    G_p = {p: np.zeros((N, K), dtype=np.float32) for p in prompts}
    C = np.zeros((N, K), dtype=np.float32)
    for r, m in enumerate(ids):
        for p in prompts:
            gdict = gem[p].get(m, ({}, None))[0]
            if not gdict:
                continue
            # Aggregate grams by normalised pred name
            p_grams = {}
            for raw_n, gr in gdict.items():
                nn = normalise(raw_n)
                if nn:
                    p_grams[nn] = p_grams.get(nn, 0.0) + float(gr)
            for vi, pn in fast_match_to_vocab(list(p_grams.keys()), vn_tuple):
                M_p[p][r, vi] = 1.0
                G_p[p][r, vi] = p_grams[pn]
                C[r, vi] += 1.0
    return M_p, G_p, C

_FOOD_DB = None
_USDA_MEMO = {}
_FEAT_CACHE = {}


def get_food_db():
    global _FOOD_DB
    if _FOOD_DB is None:
        _FOOD_DB = FoodDB()
    return _FOOD_DB


def usda_protein_per_gram(name):
    """Cached USDA FNDDS protein/g lookup (external public DB, zero leakage)."""
    k = normalise(name) or name.lower().strip()
    if k not in _USDA_MEMO:
        db = get_food_db()
        _USDA_MEMO[k] = float(db.match(name).protein_g) / 100.0
    return _USDA_MEMO[k]


def usda_nutrients_per_gram(name):
    """Cached USDA FNDDS (kcal, carb, protein, fiber) per gram."""
    k = ("nut", normalise(name) or name.lower().strip())
    if k not in _USDA_MEMO:
        m = get_food_db().match(name)
        _USDA_MEMO[k] = (
            float(m.energy_kcal) / 100.0,
            float(m.carb_g) / 100.0,
            float(m.protein_g) / 100.0,
            float(m.fiber_g) / 100.0,
        )
    return _USDA_MEMO[k]


class FastProteinTable:
    """Drop-in fast version of post.ProteinTable with shared USDA cache."""

    def __init__(self, pool_ids):
        b = bench()
        c = b.components[b.components.meal_id.isin(set(pool_ids))]
        c = c.assign(key=c.component.map(lambda s: normalise(str(s))))
        g = c.groupby("key")[["protein_g", "grams"]].sum()
        g = g[g.grams > 0]
        self.train = (g.protein_g / g.grams).to_dict()
        # Also keep raw component counts for shrinkage/stats if needed
        self.counts = c.groupby("key")["grams"].count().to_dict()

    def per_gram(self, name):
        k = normalise(name)
        if k in self.train:
            return self.train[k]
        return usda_protein_per_gram(name)

    def total(self, ingredients):
        return sum(g * self.per_gram(n) for n, g in ingredients.items())


def load_backbone_dict(name):
    """Load train (and val if present) features for a backbone, cached in RAM."""
    if name not in _FEAT_CACHE:
        sol_tr = os.path.join(SOL_HERE, "cache", "features", f"{name}_train.npz")
        if os.path.exists(sol_tr):
            zt = np.load(sol_tr)
            tr_ids = [str(x) for x in zt["ids"]]
            tr = {k: zt[k].astype(np.float32) for k in zt.files if k != "ids"}
        else:
            tr_ids, tr = F.load_features(name)
        rows = {m: i for i, m in enumerate(tr_ids)}
        if name == "qwen":
            vpath_vis = os.path.join(SOL_HERE, "cache", "features", "qwenvis_val.npz")
            val_file = "qwenvis_val.npz" if os.path.exists(vpath_vis) else "qwenfast_val.npz"
        else:
            val_file = {
                "dinov2-base": "dinov2-base_val.npz",
                "dinov2-small": "dinov2-small_val.npz",
                "gemma": "gemmafast_val.npz",
            }.get(name, f"{name}_val.npz")
        vpath = os.path.join(SOL_HERE, "cache", "features", val_file)
        vrows, vdata = {}, {}
        if os.path.exists(vpath):
            z = np.load(vpath)
            vrows = {str(m): i for i, m in enumerate(z["ids"])}
            vdata = {k: z[k].astype(np.float32) for k in z.files if k != "ids"}
        # Class-test photos (added 09.12): merged into the same lookup as validation.
        tpath = os.path.join(SOL_HERE, "cache", "features", ("qwenvis" if name == "qwen" else name) + "_test.npz")
        if os.path.exists(tpath) and vdata:
            zt2 = np.load(tpath)
            off = len(vrows)
            vrows.update({str(m): off + i for i, m in enumerate(zt2["ids"])})
            vdata = {k: np.vstack([v, zt2[k].astype(np.float32)]) for k, v in vdata.items() if k in zt2.files}
        _FEAT_CACHE[name] = (rows, tr, vrows, vdata)
    return _FEAT_CACHE[name]


def load_features_matrix(spec, ids):
    """spec: list of (backbone_name, [layer_keys]) -> float32 [len(ids), D]."""
    parts = []
    for bname, keys in spec:
        rows, tr, vrows, vdata = load_backbone_dict(bname)
        for k in keys:
            arr_tr = tr[k]
            arr_val = vdata.get(k)
            out = np.empty((len(ids), arr_tr.shape[1]), dtype=np.float32)
            for i, m in enumerate(ids):
                if m in rows:
                    out[i] = arr_tr[rows[m]]
                elif m in vrows and arr_val is not None:
                    out[i] = arr_val[vrows[m]]
                else:
                    raise KeyError(f"Missing feature {bname}:{k} for {m}")
            parts.append(out)
    return np.hstack(parts)


class EigenRidge:
    """Exact dual-space ridge via eigendecomposition of K = Z Z^T (unpenalized intercept).

    Supports:
      - O(n^3) solve independent of feature dimension D (massive speedup when D >> n)
      - Exact closed-form LOOCV alpha selection per target column or globally
      - Optional blockwise L2 normalization or standardization
    """

    def __init__(self, alphas=(30.0, 100.0, 300.0, 1000.0, 3000.0), per_target=False, norm="zscore"):
        self.alphas = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
        self.per_target = per_target
        self.norm = norm

    def _transform(self, X, fit=False):
        X = X.astype(np.float64, copy=False)
        if self.norm == "zscore":
            if fit:
                self.mu = X.mean(0)
                self.sd = X.std(0) + 1e-6
            return (X - self.mu) / self.sd
        elif self.norm == "l2":
            norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
            Z = X / norms
            if fit:
                self.mu = Z.mean(0)
            return Z - self.mu
        elif self.norm == "zscore_l2":
            if fit:
                self.mu0 = X.mean(0)
                self.sd0 = X.std(0) + 1e-6
            Z = (X - self.mu0) / self.sd0
            Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
            if fit:
                self.mu = Z.mean(0)
            return Z - self.mu
        else:
            if fit:
                self.mu = X.mean(0)
            return X - self.mu

    def fit(self, X, Y):
        Y = np.asarray(Y, dtype=np.float64)
        self._1d = Y.ndim == 1
        if self._1d:
            Y = Y[:, None]
        n, m = Y.shape
        Z = self._transform(X, fit=True)
        self.Z_tr = Z
        self.y_mean = Y.mean(0)
        Yc = Y - self.y_mean
        K = Z @ Z.T
        eigvals, Q = np.linalg.eigh(K)
        eigvals = np.maximum(eigvals, 0.0)
        QtY = Q.T @ Yc  # (n, m)
        Q2 = Q ** 2     # (n, n)

        if len(self.alphas) == 1:
            best_a = np.full(m, self.alphas[0])
            a = self.alphas[0]
            f = eigvals / (eigvals + a)
            h_diag = (1.0 / n) + Q2 @ f
            denom = np.maximum(1.0 - h_diag, 1e-6)[:, None]
            res = Q @ ((1.0 - f)[:, None] * QtY)
            loo_pred = Y - res / denom
        else:
            losses = np.empty((len(self.alphas), m), dtype=np.float64)
            loo_all = []
            for ai, a in enumerate(self.alphas):
                f = eigvals / (eigvals + a)           # (n,)
                h_diag = (1.0 / n) + Q2 @ f           # (n,) exact hat diag incl. intercept
                denom = np.maximum(1.0 - h_diag, 1e-6)[:, None]
                res = Q @ ((1.0 - f)[:, None] * QtY)
                loo_err = res / denom
                losses[ai] = (loo_err ** 2).mean(0)
                loo_all.append(Y - loo_err)
            if self.per_target:
                best_idx = np.argmin(losses, axis=0)
                best_a = self.alphas[best_idx]
                loo_pred = np.column_stack([loo_all[best_idx[j]][:, j] for j in range(m)])
            else:
                bi = int(np.argmin(losses.mean(1)))
                best_a = np.full(m, self.alphas[bi])
                loo_pred = loo_all[bi]

        self.best_alpha_ = best_a
        self.loo_pred_ = loo_pred[:, 0] if self._1d else loo_pred
        # Compute dual coefficients C = Q @ diag(1/(s+a)) @ QtY  (n, m)
        inv = 1.0 / (eigvals[:, None] + best_a[None, :])
        self.dual_coef_ = Q @ (inv * QtY)  # (n, m)
        return self

    def predict(self, X):
        Z = self._transform(X, fit=False)
        pred = self.y_mean + (Z @ self.Z_tr.T) @ self.dual_coef_
        return pred[:, 0] if self._1d else pred


class EigenKernelRidge:
    """Exact kernel ridge regression via eigendecomposition of K (RBF or Cosine-Poly), with LOOCV alpha.

    For RBF on standardized + L2-normalized features (or raw standardized):
      K(x, y) = exp(-gamma * ||x - y||^2 / d_scale)
    Unpenalized intercept handled via kernel centering + exact hat diagonal LOOCV.
    """

    def __init__(self, kernel="rbf", gamma=1.0, degree=2, alphas=(0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0),
                 per_target=True, norm="zscore_l2"):
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.alphas = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
        self.per_target = per_target
        self.norm = norm

    def _transform(self, X, fit=False):
        X = X.astype(np.float64, copy=False)
        if self.norm == "zscore_l2":
            if fit:
                self.mu0 = X.mean(0)
                self.sd0 = X.std(0) + 1e-6
            Z = (X - self.mu0) / self.sd0
            Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8)
            return Z
        elif self.norm == "l2":
            return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        elif self.norm == "zscore":
            if fit:
                self.mu0 = X.mean(0)
                self.sd0 = X.std(0) + 1e-6
            return (X - self.mu0) / self.sd0
        return X

    def _kernel(self, A, B):
        if self.kernel == "rbf":
            # Squared Euclidean distance
            aa = np.sum(A * A, axis=1, keepdims=True)
            bb = np.sum(B * B, axis=1, keepdims=True).T
            d2 = np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)
            scale = self.d_scale_
            return np.exp(-self.gamma * d2 / scale)
        elif self.kernel == "poly":
            return (1.0 + self.gamma * (A @ B.T)) ** self.degree
        elif self.kernel == "laplace":
            aa = np.sum(A * A, axis=1, keepdims=True)
            bb = np.sum(B * B, axis=1, keepdims=True).T
            d = np.sqrt(np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0))
            return np.exp(-self.gamma * d / np.sqrt(self.d_scale_))
        raise ValueError(self.kernel)

    def fit(self, X, Y):
        Y = np.asarray(Y, dtype=np.float64)
        self._1d = Y.ndim == 1
        if self._1d:
            Y = Y[:, None]
        n, m = Y.shape
        Z = self._transform(X, fit=True)
        self.Z_tr = Z
        # Median/mean squared distance scale for dimensionless gamma
        self.d_scale_ = float(np.mean(np.sum((Z - Z.mean(0)) ** 2, axis=1)) * 2.0) + 1e-8
        K = self._kernel(Z, Z)
        # Center kernel matrix (equivalent to unpenalized intercept in RKHS)
        self.k_col_mean_ = K.mean(0)
        self.k_mean_ = float(K.mean())
        Kc = K - self.k_col_mean_[None, :] - self.k_col_mean_[:, None] + self.k_mean_

        self.y_mean = Y.mean(0)
        Yc = Y - self.y_mean

        eigvals, Q = np.linalg.eigh(Kc)
        eigvals = np.maximum(eigvals, 0.0)
        QtY = Q.T @ Yc
        Q2 = Q ** 2

        if len(self.alphas) == 1:
            best_a = np.full(m, self.alphas[0])
            a = self.alphas[0]
            f = eigvals / (eigvals + a)
            h_diag = (1.0 / n) + Q2 @ f
            denom = np.maximum(1.0 - h_diag, 1e-6)[:, None]
            res = Q @ ((1.0 - f)[:, None] * QtY)
            loo_pred = Y - res / denom
        else:
            losses = np.empty((len(self.alphas), m), dtype=np.float64)
            loo_all = []
            for ai, a in enumerate(self.alphas):
                f = eigvals / (eigvals + a)
                h_diag = (1.0 / n) + Q2 @ f
                denom = np.maximum(1.0 - h_diag, 1e-6)[:, None]
                res = Q @ ((1.0 - f)[:, None] * QtY)
                loo_err = res / denom
                losses[ai] = (loo_err ** 2).mean(0)
                loo_all.append(Y - loo_err)
            if self.per_target:
                best_idx = np.argmin(losses, axis=0)
                best_a = self.alphas[best_idx]
                loo_pred = np.column_stack([loo_all[best_idx[j]][:, j] for j in range(m)])
            else:
                bi = int(np.argmin(losses.mean(1)))
                best_a = np.full(m, self.alphas[bi])
                loo_pred = loo_all[bi]

        self.best_alpha_ = best_a
        self.loo_pred_ = loo_pred[:, 0] if self._1d else loo_pred
        inv = 1.0 / (eigvals[:, None] + best_a[None, :])
        self.dual_coef_ = Q @ (inv * QtY)
        return self

    def predict(self, X):
        Z = self._transform(X, fit=False)
        K_te = self._kernel(Z, self.Z_tr)
        # Center test kernel
        Kc_te = K_te - K_te.mean(1, keepdims=True) - self.k_col_mean_[None, :] + self.k_mean_
        pred = self.y_mean + Kc_te @ self.dual_coef_
        return pred[:, 0] if self._1d else pred


def optimal_f1_subset(probs, min_items=1, p_cutoff=0.02, max_m=30, power=1.0, scale=1.0):
    """Exact instance-wise expected F1 maximization (Dembczynski plug-in rule) via Poisson-Binomial DP.

    Given calibrated marginal probabilities `probs` for a single meal, finds k* that maximizes
    E[2*TP / (|Y| + k)] when picking the top-k items sorted by probability.
    Returns indices of selected items.
    """
    p = np.asarray(probs, dtype=np.float64)
    if power != 1.0 or scale != 1.0:
        p = np.clip((p ** power) * scale, 1e-6, 1.0 - 1e-6)
    else:
        p = np.clip(p, 0.0, 1.0)
    order = np.argsort(-p)
    ps = p[order]
    # Keep active candidates with p >= p_cutoff (capped at max_m for speed)
    m = int(np.searchsorted(-ps, -p_cutoff))
    m = max(m, min_items)
    m = min(m, len(ps), max_m)
    # Residual expected count from tail items (< p_cutoff) treated as deterministic offset mu_tail
    mu_tail = float(ps[m:].sum())
    pa = ps[:m]

    # Prefix PMFs: pref[k] = PMF of sum_{i=0}^{k-1} Y_i (length k+1)
    pref = [np.array([1.0])]
    cur = np.array([1.0])
    for i in range(m):
        pi = pa[i]
        nxt = np.zeros(len(cur) + 1)
        nxt[:-1] += cur * (1.0 - pi)
        nxt[1:] += cur * pi
        cur = nxt
        pref.append(cur)

    # Suffix PMFs: suff[k] = PMF of sum_{i=k}^{m-1} Y_i (length m-k+1)
    suff = [None] * (m + 1)
    cur = np.array([1.0])
    suff[m] = cur
    for i in range(m - 1, -1, -1):
        pi = pa[i]
        nxt = np.zeros(len(cur) + 1)
        nxt[:-1] += cur * (1.0 - pi)
        nxt[1:] += cur * pi
        cur = nxt
        suff[i] = cur

    best_k = min_items
    best_ef1 = -1.0
    for k in range(min_items, m + 1):
        pa_pmf = pref[k]      # a in 0..k
        pb_pmf = suff[k]      # b in 0..m-k
        a = np.arange(k + 1, dtype=np.float64)[:, None]
        b = np.arange(len(pb_pmf), dtype=np.float64)[None, :]
        denom = a + b + k + mu_tail
        f1_mat = np.where(denom > 0, 2.0 * a / denom, 1.0)
        ef1 = float((pa_pmf[:, None] * pb_pmf[None, :] * f1_mat).sum())
        if ef1 > best_ef1:
            best_ef1 = ef1
            best_k = k
    return order[:best_k]


def weighted_median_scale(y_true, y_pred):
    """Exact minimizer s* of sum_i |y_true_i - s * y_pred_i| (optimal for wMAPE)."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.maximum(np.asarray(y_pred, dtype=np.float64), 1e-6)
    ratios = y / p
    order = np.argsort(ratios)
    ratios = ratios[order]
    weights = p[order]
    cum = np.cumsum(weights)
    idx = int(np.searchsorted(cum, 0.5 * cum[-1]))
    idx = min(idx, len(ratios) - 1)
    return float(ratios[idx])


def _pb_pmf(probs):
    cur = np.array([1.0], dtype=np.float64)
    for pi in probs:
        nxt = np.zeros(len(cur) + 1, dtype=np.float64)
        nxt[:-1] += cur * (1.0 - pi)
        nxt[1:] += cur * pi
        cur = nxt
    return cur


def _expected_f1_set(probs, selected_idx, mu_tail=0.0):
    sel = set(selected_idx)
    p_in = [probs[i] for i in selected_idx]
    p_out = [probs[i] for i in range(len(probs)) if i not in sel]
    pa = _pb_pmf(p_in)
    pb = _pb_pmf(p_out)
    k = len(p_in)
    a = np.arange(len(pa), dtype=np.float64)[:, None]
    b = np.arange(len(pb), dtype=np.float64)[None, :]
    denom = a + b + k + mu_tail
    f1_mat = np.where(denom > 0, 2.0 * a / denom, 1.0)
    return float((pa[:, None] * pb[None, :] * f1_mat).sum())


def optimal_joint_f1_subset(probs, groups, group_weight=0.6, min_items=1, p_cutoff=0.03, max_m=24,
                            unmapped_tag="unmapped", temp_bias=0.0):
    """Maximize E[ingr_f1(S)] + group_weight * E[group_f1(S)] over candidate subset S.

    Uses exact Poisson-Binomial DP on active candidates, initialized at best prefix then
    refined by greedy single-item add/remove hill climbing.
    """
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    if temp_bias != 0.0:
        logit = np.log(p / (1.0 - p)) + temp_bias
        p = 1.0 / (1.0 + np.exp(-logit))
    order = np.argsort(-p)
    ps = p[order]
    m = int(np.searchsorted(-ps, -p_cutoff))
    m = max(min(m, len(ps), max_m), min(min_items, len(ps)))
    mu_tail = float(ps[m:].sum())
    act_idx = order[:m]
    act_p = p[act_idx]
    act_g = [groups[i] for i in act_idx]

    # Precompute group -> active indices and group true-presence probabilities
    g_map = {}
    for loc_i, g in enumerate(act_g):
        if g and g != unmapped_tag:
            g_map.setdefault(g, []).append(loc_i)
    # Include tail probabilities in group presence too
    g_prob = {}
    for g in g_map:
        q = 1.0
        for loc_i in g_map[g]:
            q *= (1.0 - act_p[loc_i])
        g_prob[g] = 1.0 - q
    # Any groups only in tail contribute to mu_g_tail
    tail_g_q = {}
    for idx_t in order[m:]:
        g = groups[idx_t]
        if g and g != unmapped_tag:
            if g in g_prob:
                g_prob[g] = 1.0 - (1.0 - g_prob[g]) * (1.0 - p[idx_t])
            else:
                tail_g_q[g] = tail_g_q.get(g, 1.0) * (1.0 - p[idx_t])
    mu_g_tail = sum(1.0 - q for q in tail_g_q.values())
    g_names = list(g_prob.keys())
    g_p_arr = [g_prob[g] for g in g_names]
    g_name_to_i = {g: i for i, g in enumerate(g_names)}

    def utility(sel_loc):
        u = _expected_f1_set(act_p, sel_loc, mu_tail)
        if group_weight > 0 and g_names:
            sel_g = sorted({g_name_to_i[act_g[i]] for i in sel_loc if act_g[i] in g_name_to_i})
            u += group_weight * _expected_f1_set(g_p_arr, sel_g, mu_g_tail)
        return u

    # Start with best prefix
    best_sel = list(range(min_items))
    best_u = utility(best_sel)
    for k in range(min_items + 1, m + 1):
        cand = list(range(k))
        u = utility(cand)
        if u > best_u:
            best_u = u
            best_sel = cand

    # 1-step greedy add/remove refinement (captures rare food-group additions!)
    sel_set = set(best_sel)
    improved = True
    iters = 0
    while improved and iters < 6:
        improved = False
        iters += 1
        # Try adding one unselected item
        for j in range(m):
            if j not in sel_set and act_p[j] >= 0.12:
                cand = sorted(sel_set | {j})
                u = utility(cand)
                if u > best_u + 1e-6:
                    best_u = u
                    sel_set = set(cand)
                    improved = True
        # Try removing one selected item
        if len(sel_set) > min_items:
            for j in list(sel_set):
                cand = sorted(sel_set - {j})
                u = utility(cand)
                if u > best_u + 1e-6:
                    best_u = u
                    sel_set = set(cand)
                    improved = True

    return act_idx[sorted(sel_set)]
