# =============================================================================
#  SPARSITY-AWARE HYBRID COLLABORATIVE FILTERING WITH GROUP-CONDITIONAL CONFORMAL INTERVALS
#
#  1. BASE MODELS            User-KNNBaseline, Item-KNNBaseline, SVD++ (as in the paper)
#  2. BLENDS (all trained on OUT-OF-FOLD predictions of the 80% training split)
#       Static Hybrid        fixed convex weights chosen on the OOF predictions
#       FWLS                 feature-weighted linear stacking (Sill et al., 2009) -- the closest
#                            existing method; same meta-features as the gate, so the comparison is fair
#       Gated Hybrid (A)     w_m(u,i) = softmax_m(theta_m' phi(u,i)), starts at the static blend
#       Cell-Cov Hybrid (B)  covariance-optimal weights per (user-activity x item-popularity) cell
#                            (additional variant; it is computed and saved but not reported in the paper)
#       Stacking (HGB)       gradient boosting on the residual of the static blend
#  3. UNCERTAINTY            split-conformal 90% prediction intervals around the hybrids:
#       Global CP            one residual quantile for everybody (marginal coverage only)
#       Mondrian CP          separate quantile per item-popularity OR user-activity bucket
#                            (disjoint groups: fixing one sparsity dimension leaves the other exposed)
#       Mondrian CP (u x i)  one quantile per user-bucket x item-bucket cell (valid on both margins,
#                            but cells can be tiny)  <- the strongest simple baseline
#       Overlap-group CP     quantile regression of |residual| on the indicators of user-sparsity AND
#                            item-sparsity groups (overlapping groups; approximate group-conditional
#                            validity, Jung et al. 2023 style; exact finite-sample version needs the
#                            augmented construction of Gibbs et al. 2023)
#       Adaptive CP          residuals normalised by a learned difficulty score sigma(x); the
#                            "context only" variant drops model-dependent features that shift
#                            between out-of-fold and final models
#     evaluated for COVERAGE and WIDTH inside every sparsity stratum and every user x item cell.
#  3b. FWLS AND RECALIBRATION CONTROLS.  extra rows: Static + Affine, Gated + Affine (global linear
#     calibration) and FWLS (sum-to-one) separate "context" from "bias correction / non-convexity".
#  4. EVALUATION             repeated random splits, Nadeau-Bengio corrected t-test, Wilcoxon,
#                            paired bootstrap CIs per stratum, ablation, checkpointing.
#
#  Scope notes:
#   * Context-dependent blending is NOT new (FWLS, Sill et al. 2009; context-aware ensembles).
#   * Conformal prediction for recommenders is NOT new (e.g. Kagita et al. 2017).
#   * The study is about WHEN a global blend fails and whether interval coverage holds under sparsity.
#   * Base-model hyperparameters were tuned on the seed-42 training split and reused for all seeds, so for the
#     other seeds some test ratings were among the tuning data (stated in the paper).
# =============================================================================
import os
import time
import pickle
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import KFold as SkKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor

from surprise import Dataset, Reader, KNNBaseline, SVDpp, SVD, BaselineOnly, NMF, CoClustering
from surprise.model_selection import KFold

warnings.filterwarnings("ignore")

# =============================================================================
#                                CONFIGURATION
# =============================================================================
DATASET = "ml-100k"           # "ml-100k" | "ml-1m" | "custom"
SEEDS = list(range(42, 52))   # 10 seeds; finished seeds load their base-model checkpoints
N_FOLDS = 3                   # folds for out-of-fold (OOF) predictions
SUFFIX = "_cg_v2"             # change ONLY if you change the base models (forces full retraining)
META_VERSION = "meta4"        # change to re-run only the meta-learning/evaluation stage
BOOTSTRAP_B = 1000            # bootstrap resamples for strata confidence intervals
CP_ALPHAS = [0.10]            # conformal miscoverage levels (0.10 -> 90% intervals)
MIN_CAL_CELL = 30             # smallest calibration cell for Mondrian CP (else fall back to global)
INCLUDE_EXTRA_BASELINES = True   # BaselineOnly, SVD, NMF, CoClustering (test only)
RUN_ABLATION = True

# Folder that holds the dataset AND the cache of trained base models.
# Expected layout:  <BASE_DIR>/ml-100k/u.data   (download ml-100k from https://grouplens.org/datasets/movielens/100k/)
# Set the environment variable CG_BASE_DIR, or edit the default below (default: ./cg_data next to this script).
# Results and cached predictions are written to <BASE_DIR>/checkpoints_cg/. With an empty cache every seed is
# trained from scratch (about 35 minutes per seed).
try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:                      # running inside a notebook cell
    _HERE = os.getcwd()
BASE_DIR = os.environ.get("CG_BASE_DIR", os.path.join(_HERE, "cg_data"))
DATASETS = {
    "ml-100k": dict(path=f"{BASE_DIR}/ml-100k/u.data", sep="\t", header=None,
                    cols=[0, 1, 2], rating_scale=(1, 5), min_user=0, min_item=0),
    "ml-1m":   dict(path=f"{BASE_DIR}/ml-1m/ratings.dat", sep="::", header=None,
                    cols=[0, 1, 2], rating_scale=(1, 5), min_user=0, min_item=0),
    # Any other dataset (Amazon, Yelp, Book-Crossing ...) exported to a CSV with
    # user, item, rating columns. Iterative k-core filtering is applied.
    "custom":  dict(path=f"{BASE_DIR}/custom/ratings.csv", sep=",", header=0,
                    cols=["user", "item", "rating"], rating_scale=(1, 5),
                    min_user=5, min_item=5),
}

HP = {
    "ml-100k": dict(user=dict(k=50, min_k=15), item=dict(k=55, min_k=15),
                    svdpp=dict(n_factors=80, n_epochs=60, lr_all=0.004, reg_all=0.10)),
}
HP_DEFAULT = dict(user=dict(k=50, min_k=15), item=dict(k=55, min_k=15),
                  svdpp=dict(n_factors=80, n_epochs=40, lr_all=0.004, reg_all=0.10))

CHECKPOINT_DIR = f"{BASE_DIR}/checkpoints_cg/{DATASET}"
RESULTS_DIR = os.path.join(CHECKPOINT_DIR, "results")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

PCOLS = ["p_user", "p_item", "p_svd"]
FEATURE_GROUPS = {
    "user activity": [0], "item popularity": [1], "rating spread": [2, 3],
    "user/item mean": [4, 5], "model disagreement": [6], "neighborhood size": [7, 8],
}
LAMBDA_GRID = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
FWLS_ALPHAS = [0.01, 1.0, 100.0, 1e4]

USER_EDGES, USER_LABELS = [0, 30, 60, 120, np.inf], ["<30", "30-59", "60-119", "120+"]
ITEM_EDGES, ITEM_LABELS = [0, 5, 20, 100, np.inf], ["<5", "5-19", "20-99", "100+"]

MODEL_ORDER = ["User-KNN", "Item-KNN", "SVD++", "BaselineOnly", "SVD (biased MF)", "NMF",
               "CoClustering", "Static Hybrid", "Static + Affine", "FWLS", "FWLS (sum-to-one)",
               "Gated Hybrid (A)", "Gated + Affine",
               "Cell-Cov Hybrid (B)", "Stacking (HGB)"]
COMPS = [("Gated Hybrid (A)", "Static Hybrid"), ("Gated Hybrid (A)", "FWLS"),
         ("Gated Hybrid (A)", "SVD++"), ("FWLS", "Static Hybrid"), ("Static Hybrid", "SVD++"),
         ("Cell-Cov Hybrid (B)", "Static Hybrid"), ("Stacking (HGB)", "Static Hybrid"),
         ("Gated + Affine", "FWLS"), ("Gated + Affine", "Gated Hybrid (A)"),
         ("Static + Affine", "Static Hybrid"), ("FWLS (sum-to-one)", "Static Hybrid"),
         ("Gated Hybrid (A)", "FWLS (sum-to-one)")]
BOOT_COMPS = [("Gated Hybrid (A)", "Static Hybrid"), ("Gated Hybrid (A)", "SVD++"),
              ("Gated Hybrid (A)", "FWLS"), ("Gated + Affine", "FWLS")]
CP_METHODS = ["Global CP / SVD++", "Global CP / Static", "Global CP / Gated",
              "Mondrian CP (item) / Gated", "Mondrian CP (user) / Gated",
              "Mondrian CP (user x item) / Gated", "Overlap-group CP (QR) / Gated",
              "Adaptive CP (all feats) / Gated", "Adaptive CP (context only) / Gated"]


# =============================================================================
#                              CHECKPOINT HELPERS
# =============================================================================
def save_object(obj, name):
    with open(os.path.join(CHECKPOINT_DIR, name + SUFFIX), "wb") as f:
        pickle.dump(obj, f)


def load_object(name):
    path = os.path.join(CHECKPOINT_DIR, name + SUFFIX)
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


# =============================================================================
#                                   DATA
# =============================================================================
def load_ratings(name):
    cfg = DATASETS[name]
    kw = dict(sep=cfg["sep"], header=cfg["header"])
    if cfg["sep"] == "::":
        kw["engine"] = "python"
    df = pd.read_csv(cfg["path"], **kw)
    df = df[cfg["cols"]].copy()
    df.columns = ["user", "item", "rating"]
    df = df.drop_duplicates(["user", "item"]).reset_index(drop=True)
    mu_, mi_ = cfg["min_user"], cfg["min_item"]
    if mu_ > 0 or mi_ > 0:
        while True:
            n0 = len(df)
            df = df[df.groupby("user")["item"].transform("size") >= mu_]
            df = df[df.groupby("item")["user"].transform("size") >= mi_]
            if len(df) == n0:
                break
    return df.reset_index(drop=True), cfg["rating_scale"]


def split_data(df, seed):
    idx = np.random.RandomState(seed).permutation(len(df))
    thr = int(0.8 * len(df))
    return df.iloc[idx[:thr]].reset_index(drop=True), df.iloc[idx[thr:]].reset_index(drop=True)


# =============================================================================
#                              BASE MODELS (Surprise)
# =============================================================================
def base_model_specs(hp, seed):
    knn_sim = lambda ub: {"name": "pearson_baseline", "user_based": ub}
    return [
        ("user", KNNBaseline, dict(**hp["user"], sim_options=knn_sim(True), verbose=False)),
        ("item", KNNBaseline, dict(**hp["item"], sim_options=knn_sim(False), verbose=False)),
        ("svd", SVDpp, dict(**hp["svdpp"], random_state=seed, verbose=False)),
    ]


def extra_model_specs(seed):
    return [("BaselineOnly", BaselineOnly, dict(verbose=False)),
            ("SVD (biased MF)", SVD, dict(random_state=seed, verbose=False))]


def new_extra_specs(seed):
    return [("NMF", NMF, dict(random_state=seed, verbose=False)),
            ("CoClustering", CoClustering, dict(random_state=seed, verbose=False))]


def _extract(preds):
    est = np.array([p.est for p in preds], dtype=float)
    k = np.array([p.details.get("actual_k", 0) if isinstance(p.details, dict) else 0
                  for p in preds], dtype=float)
    return est, k


def compute_base(train_df, test_df, seed, tag, hp, scale):
    """OOF predictions on the training split + test predictions from models refit
    on the whole training split. Cached per fold, so it is resumable."""
    reader = Reader(rating_scale=scale)
    data = Dataset.load_from_df(train_df[["user", "item", "rating"]], reader)
    specs = base_model_specs(hp, seed)

    kf = KFold(n_splits=N_FOLDS, random_state=seed, shuffle=True)
    parts = []
    for f, (trf, tef) in enumerate(kf.split(data), 1):
        key = f"{tag}_oof_fold{f}"
        part = load_object(key)
        if part is None:
            t0 = time.time()
            cols = {"uid": [x[0] for x in tef], "iid": [x[1] for x in tef],
                    "r": [float(x[2]) for x in tef]}
            for name, cls, params in specs:
                algo = cls(**params)
                algo.fit(trf)
                est, k = _extract(algo.test(tef))
                cols["p_" + name] = est
                cols["k_" + name] = k
            part = pd.DataFrame(cols)
            save_object(part, key)
            print(f"      OOF fold {f}/{N_FOLDS} done ({time.time() - t0:.0f}s)")
        else:
            print(f"      OOF fold {f}/{N_FOLDS} loaded from checkpoint")
        parts.append(part)
    oof = pd.concat(parts, ignore_index=True)

    key = f"{tag}_test_base"
    test_pred = load_object(key)
    if test_pred is None:
        t0 = time.time()
        full = data.build_full_trainset()
        testlist = list(zip(test_df["user"], test_df["item"], test_df["rating"]))
        cols = {"uid": test_df["user"].to_numpy(), "iid": test_df["item"].to_numpy(),
                "r": test_df["rating"].to_numpy(float)}
        for name, cls, params in specs:
            algo = cls(**params)
            algo.fit(full)
            est, k = _extract(algo.test(testlist))
            cols["p_" + name] = est
            cols["k_" + name] = k
        if INCLUDE_EXTRA_BASELINES:
            for name, cls, params in extra_model_specs(seed):
                algo = cls(**params)
                algo.fit(full)
                cols["p_" + name], _ = _extract(algo.test(testlist))
        test_pred = pd.DataFrame(cols)
        save_object(test_pred, key)
        print(f"      final base models refit + test prediction ({time.time() - t0:.0f}s)")
    return oof, test_pred


def compute_new_extras(train_df, test_df, seed, tag, scale):
    """NMF and CoClustering (test only). Separate cache so older checkpoints stay valid."""
    key = f"{tag}_test_extra2"
    out = load_object(key)
    if out is not None:
        return out
    t0 = time.time()
    reader = Reader(rating_scale=scale)
    data = Dataset.load_from_df(train_df[["user", "item", "rating"]], reader)
    full = data.build_full_trainset()
    testlist = list(zip(test_df["user"], test_df["item"], test_df["rating"]))
    cols = {}
    for name, cls, params in new_extra_specs(seed):
        algo = cls(**params)
        algo.fit(full)
        cols["p_" + name], _ = _extract(algo.test(testlist))
    out = pd.DataFrame(cols)
    save_object(out, key)
    print(f"      NMF + CoClustering baselines ({time.time() - t0:.0f}s)")
    return out


# =============================================================================
#                       CONTEXT FEATURES (no test leakage)
# =============================================================================
def entity_stats(train_df, col):
    g = train_df.groupby(col)["rating"]
    return pd.DataFrame({"n": g.size().astype(float), "s": g.sum(),
                         "q": (train_df["rating"] ** 2).groupby(train_df[col]).sum()})


def _side(n, s, q, mu, shrink=5.0):
    n = np.asarray(n, float)
    safe = np.maximum(n, 1.0)
    mean = (s + shrink * mu) / (n + shrink)
    var = np.where(n > 1, np.maximum(q / safe - (s / safe) ** 2, 0.0), 0.0)
    return np.log1p(np.maximum(n, 0.0)), np.sqrt(var), mean - mu


def build_matrices(rows, su, si, mu, loo):
    """loo=True for OOF rows: the row's own rating is removed from the user/item
    statistics (leave-one-out) so features look exactly like they do for unseen test rows."""
    a = su.reindex(rows["uid"].to_numpy()).fillna(0.0).to_numpy()
    b = si.reindex(rows["iid"].to_numpy()).fillna(0.0).to_numpy()
    y = rows["r"].to_numpy(float)
    if loo:
        adj = np.column_stack([np.ones_like(y), y, y ** 2])
        a, b = a - adj, b - adj
    nu, s_u, q_u = a.T
    ni, s_i, q_i = b.T
    lnu, sdu, mdu = _side(nu, s_u, q_u, mu)
    lni, sdi, mdi = _side(ni, s_i, q_i, mu)
    P = rows[PCOLS].to_numpy(float)
    disagree = P.std(axis=1)
    ku, ki = np.log1p(rows["k_user"].to_numpy()), np.log1p(rows["k_item"].to_numpy())
    Phi = np.column_stack([lnu, lni, sdu, sdi, mdu, mdi, disagree, ku, ki])
    return Phi, P, y, np.maximum(nu, 0), np.maximum(ni, 0)


class Standardizer:
    def fit(self, X):
        self.m, self.s = X.mean(0), np.maximum(X.std(0), 1e-8)
        return self

    def transform(self, X):
        return (X - self.m) / self.s


# =============================================================================
#                       STATIC HYBRID (fixed convex weights)
# =============================================================================
def search_static_weights(P, y):
    best, best_w = np.inf, (1 / 3, 1 / 3, 1 / 3)
    for a in np.round(np.arange(0, 1.01, 0.1), 2):
        for b in np.round(np.arange(0, 1.01, 0.1), 2):
            g = round(1.0 - a - b, 2)
            if g < 0:
                continue
            r = np.sqrt(np.mean((P @ np.array([a, b, g]) - y) ** 2))
            if r < best:
                best, best_w = r, (a, b, g)
    return np.array(best_w), best


# =============================================================================
#                   FWLS BASELINE (Sill et al., 2009)
# =============================================================================
class FWLS:
    """Blend weights are LINEAR functions of meta-features: w_m(x) = sum_j v_mj f_j(x),
    f_0 = 1. Fitted by ridge least squares on products p_m(x) * f_j(x). Unconstrained."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    @staticmethod
    def _design(Z, P):
        N, F = Z.shape
        Z1 = np.hstack([Z, np.ones((N, 1))])
        return (P[:, :, None] * Z1[:, None, :]).reshape(N, P.shape[1] * (F + 1))

    def fit(self, Z, P, y):
        X = self._design(Z, P)
        A = X.T @ X + self.alpha * np.eye(X.shape[1])
        self.v = np.linalg.solve(A, X.T @ y)
        return self

    def predict(self, Z, P):
        return self._design(Z, P) @ self.v


class FWLSSum1:
    """FWLS with weights constrained to sum to one for every x and nested at the static blend:
    w(x) = w0 + delta(x), delta_m(x) = sum_j v_mj f_j(x) for m = 1, 2, delta_3 = -(delta_1 + delta_2).
    Equivalent to y_hat = P w0 + sum_{m=1,2} delta_m(x) (p_m - p_3). Weights may leave [0, 1]."""

    def __init__(self, alpha=1.0, w0=None):
        self.alpha, self.w0 = alpha, np.asarray(w0, float)

    @staticmethod
    def _design(Z, P):
        N, F = Z.shape
        Z1 = np.hstack([Z, np.ones((N, 1))])
        D = P[:, :2] - P[:, [2]]
        return (D[:, :, None] * Z1[:, None, :]).reshape(N, 2 * (F + 1))

    def fit(self, Z, P, y):
        X = self._design(Z, P)
        t = y - P @ self.w0
        A = X.T @ X + self.alpha * np.eye(X.shape[1])
        self.v = np.linalg.solve(A, X.T @ t)
        return self

    def predict(self, Z, P):
        return P @ self.w0 + self._design(Z, P) @ self.v


def fit_affine(pred, y):
    """Global linear calibration y ~ a + b * pred (2 parameters)."""
    A = np.column_stack([np.ones_like(pred), pred])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def apply_affine(coef, pred, lo, hi):
    return np.clip(coef[0] + coef[1] * pred, lo, hi)


def select_fwls_alpha(Z, P, y, seed, lo, hi, make=None):
    make = make or (lambda a: FWLS(alpha=a))
    kf = SkKFold(3, shuffle=True, random_state=seed)
    best_a, best = None, np.inf
    for a in FWLS_ALPHAS:
        mse = []
        for tr, va in kf.split(Z):
            m = make(a).fit(Z[tr], P[tr], y[tr])
            yh = np.clip(m.predict(Z[va], P[va]), lo, hi)
            mse.append(np.mean((yh - y[va]) ** 2))
        s = np.sqrt(np.mean(mse))
        if s < best:
            best_a, best = a, s
    return best_a, best


# =============================================================================
#                   METHOD A: GATED (softmax) HYBRID
# =============================================================================
def softmax(Z):
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


class GatedHybrid:
    def __init__(self, lam=1e-2, max_iter=200):
        self.lam, self.max_iter = lam, max_iter

    def fit(self, Phi, P, y, w0):
        N, F = Phi.shape
        M = P.shape[1]
        Phi1 = np.hstack([Phi, np.ones((N, 1))])
        mask = np.ones((M, F + 1))
        mask[:, -1] = 0.0                       # bias is not penalised
        th0 = np.zeros((M, F + 1))
        th0[:, -1] = np.log(np.clip(w0, 1e-3, None))   # start at the static hybrid
        lam = self.lam

        def fun(t):
            th = t.reshape(M, F + 1)
            W = softmax(Phi1 @ th.T)
            yhat = (W * P).sum(1)
            e = yhat - y
            loss = np.mean(e ** 2) + lam * np.sum((th * mask) ** 2)
            dZ = (2.0 / N) * e[:, None] * W * (P - yhat[:, None])
            g = dZ.T @ Phi1 + 2.0 * lam * th * mask
            return loss, g.ravel()

        res = minimize(fun, th0.ravel(), jac=True, method="L-BFGS-B",
                       options={"maxiter": self.max_iter})
        self.theta = res.x.reshape(M, F + 1)
        return self

    def predict(self, Phi, P):
        Phi1 = np.hstack([Phi, np.ones((len(Phi), 1))])
        W = softmax(Phi1 @ self.theta.T)
        return (W * P).sum(1), W


def select_lambda(Phi, P, y, w0, seed):
    kf = SkKFold(3, shuffle=True, random_state=seed)
    best_lam, best = None, np.inf
    for lam in LAMBDA_GRID:
        mse = []
        for tr, va in kf.split(Phi):
            m = GatedHybrid(lam=lam).fit(Phi[tr], P[tr], y[tr], w0)
            yh, _ = m.predict(Phi[va], P[va])
            mse.append(np.mean((yh - y[va]) ** 2))
        score = np.sqrt(np.mean(mse))
        if score < best:
            best_lam, best = lam, score
    return best_lam, best


def crossfit_gated(Z, P, y, w0, lam, seed, n_splits=3):
    """Cross-fitted gated predictions on the OOF rows (so calibration residuals are honest)."""
    out = np.empty(len(y))
    kf = SkKFold(n_splits, shuffle=True, random_state=seed + 1)
    for tr, va in kf.split(Z):
        g = GatedHybrid(lam=lam).fit(Z[tr], P[tr], y[tr], w0)
        out[va], _ = g.predict(Z[va], P[va])
    return out


# =============================================================================
#              METHOD B: COVARIANCE-OPTIMAL WEIGHTS PER CELL
# =============================================================================
def simplex_min_quad(M):
    m = M.shape[0]
    res = minimize(lambda w: w @ M @ w, np.full(m, 1.0 / m), jac=lambda w: 2 * M @ w,
                   bounds=[(0, 1)] * m, method="SLSQP",
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}])
    w = np.clip(res.x, 0, None)
    return w / w.sum()


class CellCovHybrid:
    def __init__(self, n_bins=4, kappa=500.0, ridge=1e-3):
        self.n_bins, self.kappa, self.ridge = n_bins, kappa, ridge

    def _cell(self, ucnt, icnt):
        ub = np.searchsorted(self.ue, ucnt, side="right")
        ib = np.searchsorted(self.ie, icnt, side="right")
        return ub * (len(self.ie) + 1) + ib

    def fit(self, ucnt, icnt, P, y, w_global):
        qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.ue, self.ie = np.unique(np.quantile(ucnt, qs)), np.unique(np.quantile(icnt, qs))
        self.w_global = np.asarray(w_global, float)
        cells = self._cell(ucnt, icnt)
        m = P.shape[1]
        self.table = {}
        for c in np.unique(cells):
            idx = cells == c
            n = idx.sum()
            E = P[idx] - y[idx, None]
            M = E.T @ E / n
            M = M + self.ridge * np.trace(M) / m * np.eye(m)
            w = simplex_min_quad(M)
            lam = self.kappa / (self.kappa + n)          # shrink small cells to global
            self.table[c] = (1 - lam) * w + lam * self.w_global
        return self

    def predict(self, ucnt, icnt, P):
        cells = self._cell(ucnt, icnt)
        W = np.tile(self.w_global, (len(cells), 1))
        for c, w in self.table.items():
            W[cells == c] = w
        return (W * P).sum(1), W


# =============================================================================
#                      CONFORMAL PREDICTION INTERVALS
#   Calibration data = OOF residuals of the 80% training split (the test split is never used).
#   OOF models were trained on 2/3 of the training split, so their residuals can differ in scale from
#   those of the final models. The same-regime check below (run_same_regime) compares this protocol with
#   one in which calibration and test residuals come from the same fitted predictor.
# =============================================================================
def conformal_quantile(scores, alpha):
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if n == 0 or k > n:
        return np.inf
    return float(np.sort(scores)[k - 1])


def _clip_interval(center, half, lo, hi):
    half = np.where(np.isfinite(half), half, hi - lo)
    return np.clip(center - half, lo, hi), np.clip(center + half, lo, hi)


def cp_global(res_cal, center_t, alpha, lo, hi):
    q = conformal_quantile(np.abs(res_cal), alpha)
    return _clip_interval(center_t, np.full(len(center_t), q), lo, hi)


def cp_mondrian(res_cal, cell_cal, center_t, cell_t, alpha, lo, hi):
    q_global = conformal_quantile(np.abs(res_cal), alpha)
    half = np.full(len(center_t), q_global)
    for c in np.unique(cell_t):
        m_cal = cell_cal == c
        if m_cal.sum() >= MIN_CAL_CELL:
            half[cell_t == c] = conformal_quantile(np.abs(res_cal[m_cal]), alpha)
    return _clip_interval(center_t, half, lo, hi)


def _cells(ub, ib):
    return np.array([f"{u}|{i}" for u, i in zip(ub, ib)])


def cp_mondrian_cross(res_cal, ub_cal, ib_cal, center_t, ub_t, ib_t, alpha, lo, hi):
    """Mondrian CP on the user-bucket x item-bucket cells. Exact coverage per cell, hence on both
    margins. Cells with fewer than MIN_CAL_CELL calibration rows fall back to the LARGER of the
    two marginal quantiles (conservative)."""
    a = np.abs(res_cal)
    ub_cal, ib_cal = np.asarray(ub_cal), np.asarray(ib_cal)
    q_global = conformal_quantile(a, alpha)
    q_user = {c: conformal_quantile(a[ub_cal == c], alpha) for c in np.unique(ub_cal)}
    q_item = {c: conformal_quantile(a[ib_cal == c], alpha) for c in np.unique(ib_cal)}
    cell_cal, cell_t = _cells(ub_cal, ib_cal), _cells(ub_t, ib_t)
    half = np.full(len(center_t), q_global)
    for c in np.unique(cell_t):
        mt = cell_t == c
        m_cal = cell_cal == c
        if m_cal.sum() >= MIN_CAL_CELL:
            half[mt] = conformal_quantile(a[m_cal], alpha)
        else:
            u, i = c.split("|")
            half[mt] = max(q_user.get(u, q_global), q_item.get(i, q_global))
    return _clip_interval(center_t, half, lo, hi)


def _group_design(ub, ib):
    U = (np.asarray(ub)[:, None] == np.array(USER_LABELS)[None, :]).astype(float)
    I = (np.asarray(ib)[:, None] == np.array(ITEM_LABELS)[None, :]).astype(float)
    return np.hstack([U, I])


def cp_overlap_qr(res_cal, ub_cal, ib_cal, center_t, ub_t, ib_t, alpha, lo, hi):
    """Overlapping-group conformal: the interval half-width is f(x) = a_{user bucket} + b_{item bucket},
    fitted by quantile regression (level 1-alpha) of |residual| on the indicators of ALL user-sparsity
    and item-sparsity groups at once. Every calibration row belongs to two groups (one per dimension).
    Validity is approximate, with error of order (#groups / group size); verify empirically."""
    X = _group_design(ub_cal, ib_cal)
    qr = QuantileRegressor(quantile=1 - alpha, alpha=0.0, fit_intercept=False, solver="highs")
    qr.fit(X, np.abs(res_cal))
    half = np.maximum(_group_design(ub_t, ib_t) @ qr.coef_, 0.0)
    return _clip_interval(center_t, half, lo, hi)


def cp_adaptive(Z_o, cen_o, y_o, Z_t, cen_t, alpha, lo, hi, seed, cols=None):
    """Normalised conformal: score = |residual| / sigma(x). sigma(x) is learned on one half of the
    calibration rows, the quantile is taken on the other half. cols restricts the context features
    (cols=[0..5] drops model disagreement and neighborhood size, which are computed by models trained
    on different amounts of data for calibration rows and test rows)."""
    if cols is not None:
        Z_o, Z_t = Z_o[:, cols], Z_t[:, cols]
    rng = np.random.RandomState(seed + 7)
    idx = rng.permutation(len(y_o))
    A, B = idx[: len(idx) // 2], idx[len(idx) // 2:]
    X_o, X_t = np.column_stack([Z_o, cen_o]), np.column_stack([Z_t, cen_t])
    res = np.abs(y_o - cen_o)
    sig = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                        min_samples_leaf=100, l2_regularization=1.0,
                                        random_state=seed)
    sig.fit(X_o[A], res[A])
    s_B = np.maximum(sig.predict(X_o[B]), 0.05)
    s_t = np.maximum(sig.predict(X_t), 0.05)
    q = conformal_quantile(res[B] / s_B, alpha)
    return _clip_interval(cen_t, q * s_t, lo, hi)


def conformal_suite(y_o, cen_o, y_t, cen_t, Z_o, Z_t, ub_o, ib_o, ub_t, ib_t, lo, hi, seed):
    rows = []
    cells_t = _cells(ub_t, ib_t)
    for alpha in CP_ALPHAS:
        iv = {}
        for name in ("SVD++", "Static", "Gated"):
            iv[f"Global CP / {name}"] = cp_global(y_o - cen_o[name], cen_t[name], alpha, lo, hi)
        res_g = y_o - cen_o["Gated"]
        iv["Mondrian CP (item) / Gated"] = cp_mondrian(res_g, ib_o, cen_t["Gated"], ib_t, alpha, lo, hi)
        iv["Mondrian CP (user) / Gated"] = cp_mondrian(res_g, ub_o, cen_t["Gated"], ub_t, alpha, lo, hi)
        iv["Mondrian CP (user x item) / Gated"] = cp_mondrian_cross(
            res_g, ub_o, ib_o, cen_t["Gated"], ub_t, ib_t, alpha, lo, hi)
        iv["Overlap-group CP (QR) / Gated"] = cp_overlap_qr(
            res_g, ub_o, ib_o, cen_t["Gated"], ub_t, ib_t, alpha, lo, hi)
        iv["Adaptive CP (all feats) / Gated"] = cp_adaptive(
            Z_o, cen_o["Gated"], y_o, Z_t, cen_t["Gated"], alpha, lo, hi, seed)
        iv["Adaptive CP (context only) / Gated"] = cp_adaptive(
            Z_o, cen_o["Gated"], y_o, Z_t, cen_t["Gated"], alpha, lo, hi, seed, cols=[0, 1, 2, 3, 4, 5])
        for meth, (L, U) in iv.items():
            cov = ((y_t >= L) & (y_t <= U)).astype(float)
            wid = U - L
            rows.append(dict(method=meth, alpha=alpha, dim="overall", bucket="all",
                             coverage=cov.mean(), width=wid.mean(), n=len(y_t)))
            for dim, b in (("user activity", ub_t), ("item popularity", ib_t)):
                for lab in np.unique(b):
                    m = b == lab
                    rows.append(dict(method=meth, alpha=alpha, dim=dim, bucket=lab,
                                     coverage=cov[m].mean(), width=wid[m].mean(), n=int(m.sum())))
            for lab in np.unique(cells_t):
                m = cells_t == lab
                rows.append(dict(method=meth, alpha=alpha, dim="user x item cell", bucket=lab,
                                 coverage=cov[m].mean(), width=wid[m].mean(), n=int(m.sum())))
    return pd.DataFrame(rows)


# =============================================================================
#                                 METRICS
# =============================================================================
def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mae(y, p):
    return float(np.mean(np.abs(y - p)))


def ranking_metrics(uids, est, r, k=10, thr=3.0):
    """Candidates = each user's held-out rated items (NOT the full catalogue).
    Averages are weighted by the number of relevant items."""
    df = pd.DataFrame({"u": uids, "est": est, "r": r})
    P, R, N, W = [], [], [], []
    for _, g in df.groupby("u"):
        rel_total = int((g["r"] >= thr).sum())
        if rel_total == 0:
            continue
        top = g.sort_values("est", ascending=False, kind="mergesort").head(k)
        rel = (top["r"].to_numpy() >= thr).astype(float)
        P.append(rel.sum() / len(top))
        R.append(rel.sum() / rel_total)
        dcg = (rel / np.log2(np.arange(2, len(rel) + 2))).sum()
        idcg = (1.0 / np.log2(np.arange(2, min(rel_total, k) + 2))).sum()
        N.append(dcg / idcg)
        W.append(rel_total)
    p, r_, n_ = (np.average(x, weights=W) for x in (P, R, N))
    f1 = 2 * p * r_ / (p + r_) if (p + r_) > 0 else 0.0
    return p, r_, f1, n_


def boot_delta_rmse(se_a, se_b, B, rng, chunk=200):
    """Paired bootstrap over test rows: RMSE(a) - RMSE(b) with a 95% percentile interval."""
    n = len(se_a)
    obs = float(np.sqrt(se_a.mean()) - np.sqrt(se_b.mean()))
    out = np.empty(B)
    for s in range(0, B, chunk):
        c = min(chunk, B - s)
        idx = rng.randint(0, n, size=(c, n))
        out[s:s + c] = np.sqrt(se_a[idx].mean(1)) - np.sqrt(se_b[idx].mean(1))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return obs, float(lo), float(hi)


# =============================================================================
#                          ONE FULL EXPERIMENT (1 seed)
# =============================================================================
def run_seed(df, scale, seed, hp):
    tag = f"{DATASET}_seed{seed}"
    res_key = f"{tag}_result_{META_VERSION}"
    cached = load_object(res_key)
    if cached is not None:
        print(f"   seed {seed}: loaded finished result from checkpoint")
        return cached

    t_start = time.time()
    lo, hi = scale
    train_df, test_df = split_data(df, seed)
    mu = train_df["rating"].mean()
    su, si = entity_stats(train_df, "user"), entity_stats(train_df, "item")

    oof, test = compute_base(train_df, test_df, seed, tag, hp, scale)
    extras_new = compute_new_extras(train_df, test_df, seed, tag, scale) if INCLUDE_EXTRA_BASELINES else None

    Phi_o, P_o, y_o, nu_o, ni_o = build_matrices(oof, su, si, mu, loo=True)
    Phi_t, P_t, y_t, nu_t, ni_t = build_matrices(test, su, si, mu, loo=False)
    sc = Standardizer().fit(Phi_o)
    Z_o, Z_t = sc.transform(Phi_o), sc.transform(Phi_t)

    # ---- static hybrid (original method)
    w_static, oof_static_rmse = search_static_weights(P_o, y_o)
    static_o, static_t = P_o @ w_static, P_t @ w_static

    # ---- FWLS baseline (same meta-features as the gate)
    fw_alpha, _ = select_fwls_alpha(Z_o, P_o, y_o, seed, lo, hi)
    fw = FWLS(alpha=fw_alpha).fit(Z_o, P_o, y_o)
    fwls_t = np.clip(fw.predict(Z_t, P_t), lo, hi)

    # ---- FWLS with weights constrained to sum to one (nested at the static blend)
    fs1_alpha, _ = select_fwls_alpha(Z_o, P_o, y_o, seed, lo, hi,
                                     make=lambda a: FWLSSum1(alpha=a, w0=w_static))
    fs1 = FWLSSum1(alpha=fs1_alpha, w0=w_static).fit(Z_o, P_o, y_o)
    fwls_s1_t = np.clip(fs1.predict(Z_t, P_t), lo, hi)

    # ---- Method A: gated hybrid
    lam, cv_rmse = select_lambda(Z_o, P_o, y_o, w_static, seed)
    gate = GatedHybrid(lam=lam).fit(Z_o, P_o, y_o, w_static)
    gated_t, W_gate = gate.predict(Z_t, P_t)
    # cross-fitted gated predictions on the OOF rows (honest calibration residuals + affine fit)
    gated_o_cf = crossfit_gated(Z_o, P_o, y_o, w_static, lam, seed)

    # ---- "context or calibration?" controls: global affine recalibration (2 parameters only)
    aff_s, aff_g = fit_affine(static_o, y_o), fit_affine(gated_o_cf, y_o)
    static_aff_t = apply_affine(aff_s, static_t, lo, hi)
    gated_aff_t = apply_affine(aff_g, gated_t, lo, hi)

    # ---- Method B: covariance-optimal weights per cell
    cell = CellCovHybrid().fit(nu_o, ni_o, P_o, y_o, w_static)
    cell_t, W_cell = cell.predict(nu_t, ni_t, P_t)

    # ---- Method C: stacking on residuals of the static blend
    hgb = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=100,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=20, random_state=seed)
    hgb.fit(np.hstack([Z_o, P_o]), y_o - static_o)
    stack_t = np.clip(static_t + hgb.predict(np.hstack([Z_t, P_t])), lo, hi)

    preds = {"User-KNN": test["p_user"].to_numpy(), "Item-KNN": test["p_item"].to_numpy(),
             "SVD++": test["p_svd"].to_numpy()}
    for extra in ("BaselineOnly", "SVD (biased MF)"):
        if "p_" + extra in test.columns:
            preds[extra] = test["p_" + extra].to_numpy()
    if extras_new is not None:
        for extra in ("NMF", "CoClustering"):
            preds[extra] = extras_new["p_" + extra].to_numpy()
    preds.update({"Static Hybrid": static_t, "Static + Affine": static_aff_t, "FWLS": fwls_t,
                  "FWLS (sum-to-one)": fwls_s1_t, "Gated + Affine": gated_aff_t,
                  "Gated Hybrid (A)": gated_t,
                  "Cell-Cov Hybrid (B)": cell_t, "Stacking (HGB)": stack_t})

    # ---- accuracy + ranking metrics
    uids = test["uid"].to_numpy()
    rows = []
    for name, p in preds.items():
        pr, rc, f1, nd = ranking_metrics(uids, p, y_t)
        rows.append(dict(model=name, RMSE=rmse(y_t, p), MAE=mae(y_t, p),
                         **{"P@10": pr, "R@10": rc, "F1@10": f1, "NDCG@10": nd}))
    metrics = pd.DataFrame(rows)

    # ---- sparsity strata (TRAIN-split counts of the test pair's user / item)
    n_user_tr = su["n"].reindex(uids).fillna(0).to_numpy()
    n_item_tr = si["n"].reindex(test["iid"].to_numpy()).fillna(0).to_numpy()
    ub = pd.cut(n_user_tr, USER_EDGES, labels=USER_LABELS, right=False).astype(str)
    ib = pd.cut(n_item_tr, ITEM_EDGES, labels=ITEM_LABELS, right=False).astype(str)
    srows = []
    for dim, b in (("user activity", ub), ("item popularity", ib)):
        for lab in np.unique(b):
            m = b == lab
            for name, p in preds.items():
                srows.append(dict(dim=dim, bucket=lab, model=name, n=int(m.sum()),
                                  rmse=rmse(y_t[m], p[m])))
    strata = pd.DataFrame(srows)

    # ---- how the gate behaves (mean weights per bucket)
    wrows = []
    for dim, b in (("user activity", ub), ("item popularity", ib)):
        for lab in np.unique(b):
            m = b == lab
            wrows.append(dict(dim=dim, bucket=lab, w_user=W_gate[m, 0].mean(),
                              w_item=W_gate[m, 1].mean(), w_svd=W_gate[m, 2].mean()))
    gate_weights = pd.DataFrame(wrows)

    # ---- paired tests on squared errors of the 20% test set (within this seed)
    se = {k: (y_t - v) ** 2 for k, v in preds.items()}
    sq_tests = []
    for a, b in COMPS:
        t, p = stats.ttest_rel(se[a], se[b])
        sq_tests.append(dict(a=a, b=b, delta_rmse=rmse(y_t, preds[a]) - rmse(y_t, preds[b]),
                             p_value=float(p)))

    # ---- bootstrap CIs of the RMSE difference inside each stratum
    rng = np.random.RandomState(seed)
    boot_rows = []
    for comp_a, comp_b in BOOT_COMPS:
        for dim, b in (("user activity", ub), ("item popularity", ib)):
            for lab in np.unique(b):
                m = b == lab
                d_, lo_, hi_ = boot_delta_rmse(se[comp_a][m], se[comp_b][m], BOOTSTRAP_B, rng)
                boot_rows.append(dict(dim=dim, bucket=lab, a=comp_a, b=comp_b,
                                      n=int(m.sum()), delta=d_, lo=lo_, hi=hi_))
    strata_ci = pd.DataFrame(boot_rows)

    # ---- conformal intervals around the hybrids (calibrated on OOF residuals only)
    ub_o = pd.cut(nu_o, USER_EDGES, labels=USER_LABELS, right=False).astype(str)
    ib_o = pd.cut(ni_o, ITEM_EDGES, labels=ITEM_LABELS, right=False).astype(str)
    cen_o = {"SVD++": P_o[:, 2], "Static": static_o, "Gated": gated_o_cf}
    cen_t = {"SVD++": P_t[:, 2], "Static": static_t, "Gated": gated_t}
    cp_df = conformal_suite(y_o, cen_o, y_t, cen_t, Z_o, Z_t, ub_o, ib_o, ub, ib, lo, hi, seed)

    # ---- ablation of feature groups (gate re-fit with one group removed)
    ablation = {}
    if RUN_ABLATION:
        for gname, cols in FEATURE_GROUPS.items():
            keep = [j for j in range(Z_o.shape[1]) if j not in cols]
            g2 = GatedHybrid(lam=lam).fit(Z_o[:, keep], P_o, y_o, w_static)
            yh, _ = g2.predict(Z_t[:, keep], P_t)
            ablation[f"without {gname}"] = rmse(y_t, yh)

    result = dict(seed=seed, metrics=metrics, strata=strata, gate_weights=gate_weights,
                  sq_tests=pd.DataFrame(sq_tests), ablation=ablation, strata_ci=strata_ci, cp=cp_df,
                  w_static=w_static, lam=lam, fwls_alpha=fw_alpha, oof_static_rmse=oof_static_rmse,
                  oof_gated_cv_rmse=cv_rmse,
                  mean_gate_w=W_gate.mean(0), mean_cell_w=W_cell.mean(0),
                  gate_theta=gate.theta, n_train=len(train_df), n_test=len(test_df),
                  seconds=time.time() - t_start)
    save_object(result, res_key)
    return result


# =============================================================================
#                              AGGREGATION / REPORT
# =============================================================================
def fmt(x, s):
    return f"{x:.4f} ± {s:.4f}" if np.isfinite(s) else f"{x:.4f}"


def paired_across_seeds(wide, a, b, ratio=0.25):
    """ratio = n_test / n_train. Repeated random splits overlap, so the plain paired t-test
    understates variance; nb_corrected_p is the Nadeau-Bengio (2003) corrected resampled t-test."""
    x, y = wide[a].to_numpy(), wide[b].to_numpy()
    d = x - y
    out = dict(a=a, b=b, mean_diff=d.mean(), wins=int((d < 0).sum()), n_seeds=len(d))
    if len(d) > 1:
        out["t_p"] = float(stats.ttest_rel(x, y).pvalue)
        if d.var(ddof=1) > 0:
            tstat = d.mean() / np.sqrt((1.0 / len(d) + ratio) * d.var(ddof=1))
            out["nb_corrected_p"] = float(2 * stats.t.sf(abs(tstat), len(d) - 1))
        try:
            out["wilcoxon_p"] = float(stats.wilcoxon(x, y).pvalue)
        except ValueError:
            out["wilcoxon_p"] = np.nan
        if d.std(ddof=1) > 0:
            lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
            out["ci95"] = f"[{lo:+.4f}, {hi:+.4f}]"
    return out


def aggregate(results):
    seeds = sorted(results)
    metr = pd.concat([results[s]["metrics"].assign(seed=s) for s in seeds])
    present = [m for m in MODEL_ORDER if m in set(metr["model"])]
    cols = ["RMSE", "MAE", "P@10", "R@10", "F1@10", "NDCG@10"]

    summ = []
    for m in present:
        sub = metr[metr["model"] == m]
        row = {"Model": m}
        for c in cols:
            row[c] = fmt(sub[c].mean(), sub[c].std(ddof=1) if len(sub) > 1 else np.nan)
        summ.append(row)
    summ = pd.DataFrame(summ)

    print("\n" + "=" * 100)
    print(f"RESULTS OVER {len(seeds)} SEEDS {seeds}  |  dataset = {DATASET}  (mean ± std, 20% hold-out)")
    print("=" * 100)
    print(summ.to_string(index=False))
    summ.to_csv(os.path.join(RESULTS_DIR, "summary_mean_std.csv"), index=False)
    with open(os.path.join(RESULTS_DIR, "summary_table.tex"), "w") as f:
        f.write(summ.to_latex(index=False, escape=False))

    # ---- paired significance across seeds
    wide_rmse = metr.pivot(index="seed", columns="model", values="RMSE")
    wide_mae = metr.pivot(index="seed", columns="model", values="MAE")
    ratio = results[seeds[0]]["n_test"] / results[seeds[0]]["n_train"]
    trows = []
    for metric_name, wide in (("RMSE", wide_rmse), ("MAE", wide_mae)):
        for a, b in COMPS:
            trows.append(dict(metric=metric_name, **paired_across_seeds(wide, a, b, ratio)))
    tests = pd.DataFrame(trows)
    print("\n" + "=" * 100)
    print("PAIRED TESTS ACROSS SEEDS  (mean_diff < 0 means the first model is better)")
    print("Report nb_corrected_p (Nadeau-Bengio). Smallest possible two-sided Wilcoxon p = 2/2^n (n=10 seeds -> about 0.002).")
    print("=" * 100)
    print(tests.to_string(index=False))
    tests.to_csv(os.path.join(RESULTS_DIR, "paired_tests_across_seeds.csv"), index=False)

    sq = pd.concat([results[s]["sq_tests"].assign(seed=s) for s in seeds])
    sq_sum = sq.groupby(["a", "b"]).agg(mean_delta_rmse=("delta_rmse", "mean"),
                                        seeds_p_lt_0_05=("p_value", lambda x: int((x < 0.05).sum())),
                                        median_p=("p_value", "median")).reset_index()
    print("\nPAIRED t-TEST ON SQUARED ERRORS WITHIN EACH SEED")
    print(sq_sum.to_string(index=False))
    sq.to_csv(os.path.join(RESULTS_DIR, "paired_tests_within_seed.csv"), index=False)

    # ---- sparsity strata
    st = pd.concat([results[s]["strata"] for s in seeds])
    st_mean = st.groupby(["dim", "bucket", "model"]).agg(rmse=("rmse", "mean"), n=("n", "mean")).reset_index()
    show = ["SVD++", "Static Hybrid", "Static + Affine", "FWLS", "FWLS (sum-to-one)",
            "Gated Hybrid (A)", "Gated + Affine", "Stacking (HGB)"]
    pivot = st_mean.pivot_table(index=["dim", "bucket"], columns="model", values="rmse")[show]
    pivot["n_test (avg)"] = st_mean.groupby(["dim", "bucket"])["n"].first()
    pivot["gain Gated vs Static"] = pivot["Gated Hybrid (A)"] - pivot["Static Hybrid"]
    pivot["gain Gated vs FWLS"] = pivot["Gated Hybrid (A)"] - pivot["FWLS"]
    pivot["gain Gated vs SVD++"] = pivot["Gated Hybrid (A)"] - pivot["SVD++"]
    order = {l: i for i, l in enumerate(USER_LABELS + ITEM_LABELS)}
    pivot = pivot.reset_index()
    pivot = pivot.sort_values(["dim", "bucket"], key=lambda c: c.map(order) if c.name == "bucket" else c)
    print("\n" + "=" * 100)
    print("SPARSITY STRATA  (mean RMSE over seeds; negative gain = gated is better)")
    print("=" * 100)
    print(pivot.round(4).to_string(index=False))
    pivot.to_csv(os.path.join(RESULTS_DIR, "strata_rmse.csv"), index=False)

    # ---- bootstrap CIs per stratum
    ci = pd.concat([results[s]["strata_ci"].assign(seed=s) for s in seeds])
    ci["ci_excludes_0"] = ((ci["hi"] < 0) | (ci["lo"] > 0)).astype(int)
    ci_sum = ci.groupby(["a", "b", "dim", "bucket"]).agg(
        n_test=("n", "mean"), mean_delta=("delta", "mean"), mean_ci_lo=("lo", "mean"),
        mean_ci_hi=("hi", "mean"), seeds_ci_excl_0=("ci_excludes_0", "sum")).reset_index()
    ci_sum["o"] = ci_sum["bucket"].map(order)
    ci_sum = ci_sum.sort_values(["a", "b", "dim", "o"]).drop(columns="o")
    print("\n" + "=" * 100)
    print(f"PAIRED BOOTSTRAP 95% CI OF RMSE DIFFERENCE PER STRATUM ({BOOTSTRAP_B} resamples per seed; "
          f"averaged over seeds; negative = first model better)")
    print("=" * 100)
    print(ci_sum.round(4).to_string(index=False))
    ci_sum.to_csv(os.path.join(RESULTS_DIR, "strata_bootstrap_ci.csv"), index=False)

    # ---- conformal prediction: coverage and width
    cp = pd.concat([results[s]["cp"].assign(seed=s) for s in seeds])
    for alpha in CP_ALPHAS:
        c = cp[cp["alpha"] == alpha]
        ov = c[c["dim"] == "overall"].groupby("method").agg(
            coverage_mean=("coverage", "mean"), coverage_std=("coverage", "std"),
            width_mean=("width", "mean"), width_std=("width", "std")).reset_index()
        ov["o"] = ov["method"].map({m: i for i, m in enumerate(CP_METHODS)})
        ov = ov.sort_values("o").drop(columns="o")
        print("\n" + "=" * 100)
        print(f"CONFORMAL INTERVALS  target coverage = {1 - alpha:.0%}   (mean over {len(seeds)} seeds)")
        print("=" * 100)
        print(ov.round(4).to_string(index=False))
        ov.to_csv(os.path.join(RESULTS_DIR, f"cp_overall_alpha{alpha}.csv"), index=False)
        for dim, labels in (("item popularity", ITEM_LABELS), ("user activity", USER_LABELS)):
            sub = c[c["dim"] == dim]
            for val, name in (("coverage", "COVERAGE"), ("width", "WIDTH")):
                t = sub.pivot_table(index="method", columns="bucket", values=val, aggfunc="mean")
                t = t.reindex(index=[m for m in CP_METHODS if m in t.index], columns=labels)
                if val == "coverage":
                    t["worst bucket"] = t.min(axis=1)
                print(f"\n{name} BY {dim.upper()} (target {1 - alpha:.0%})" if val == "coverage"
                      else f"\n{name} BY {dim.upper()}")
                print(t.round(4).to_string())
                t.to_csv(os.path.join(RESULTS_DIR, f"cp_{val}_by_{dim.split()[0]}_alpha{alpha}.csv"))

        # worst-group coverage: the number that decides whether overlapping groups are really handled
        marg = c[c["dim"].isin(["item popularity", "user activity"])]
        worst8 = marg.groupby(["method", "dim", "bucket"])["coverage"].mean().groupby("method").min()
        cellc = c[c["dim"] == "user x item cell"].groupby(["method", "bucket"]).agg(
            cov=("coverage", "mean"), n=("n", "mean")).reset_index()
        worstc = cellc[cellc["n"] >= 10].groupby("method")["cov"].min()
        wsum = pd.DataFrame({"worst of 8 marginal groups": worst8,
                             "worst user x item cell (avg n>=10)": worstc})
        wsum = wsum.reindex([m for m in CP_METHODS if m in wsum.index])
        print(f"\nWORST-GROUP COVERAGE (target {1 - alpha:.0%}; cell coverage is noisy, averaged over seeds)")
        print(wsum.round(4).to_string())
        wsum.to_csv(os.path.join(RESULTS_DIR, f"cp_worst_group_alpha{alpha}.csv"))

    # ---- ablation
    if RUN_ABLATION and results[seeds[0]]["ablation"]:
        ab = pd.DataFrame([r["ablation"] for r in results.values()])
        ab["Full gated model"] = [results[s]["metrics"].set_index("model").loc["Gated Hybrid (A)", "RMSE"]
                                  for s in seeds]
        ab_sum = ab.agg(["mean", "std"]).T
        print("\n" + "=" * 100)
        print("ABLATION OF GATE FEATURES (test RMSE, mean over seeds; higher than full = feature helps)")
        print("=" * 100)
        print(ab_sum.round(4).to_string())
        ab_sum.to_csv(os.path.join(RESULTS_DIR, "ablation.csv"))

    # ---- weights
    w_static = np.array([results[s]["w_static"] for s in seeds])
    w_gate = np.array([results[s]["mean_gate_w"] for s in seeds])
    w_cell = np.array([results[s]["mean_cell_w"] for s in seeds])
    print("\nMean blend weights over seeds [User-KNN, Item-KNN, SVD++]")
    print("  static (OOF grid): ", np.round(w_static.mean(0), 3))
    print("  gated  (test avg): ", np.round(w_gate.mean(0), 3))
    print("  cell   (test avg): ", np.round(w_cell.mean(0), 3))
    print("  chosen lambdas   : ", [results[s]["lam"] for s in seeds])
    print("  chosen FWLS alpha: ", [results[s]["fwls_alpha"] for s in seeds])

    make_figures(results, st_mean, cp)
    metr.to_csv(os.path.join(RESULTS_DIR, "per_seed_metrics.csv"), index=False)
    cp.to_csv(os.path.join(RESULTS_DIR, "cp_per_seed.csv"), index=False)
    print(f"\nAll tables saved in: {RESULTS_DIR}")


# Exploratory diagnostic figures. The two figures in the paper are drawn by make_figures.py
# (separate file) from the CSV files in the results folder.
def make_figures(results, st_mean, cp):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seeds = sorted(results)
    # Fig 1: RMSE difference vs SVD++ per stratum
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (dim, labels) in zip(axes, (("user activity", USER_LABELS), ("item popularity", ITEM_LABELS))):
        sub = st_mean[st_mean["dim"] == dim].pivot(index="bucket", columns="model", values="rmse").reindex(labels)
        width = 0.2
        for j, m in enumerate(["Static Hybrid", "FWLS", "Gated Hybrid (A)", "Cell-Cov Hybrid (B)"]):
            ax.bar(np.arange(len(labels)) + (j - 1.5) * width, sub[m] - sub["SVD++"], width, label=m)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_xlabel(f"{dim} (# training ratings)")
        ax.set_ylabel("RMSE difference vs SVD++ (negative = better)")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig_strata_gain_vs_svdpp.png"), dpi=200)
    plt.close()

    # Fig 2: how the gate redistributes weight across contexts
    gw = pd.concat([results[s]["gate_weights"] for s in seeds]).groupby(["dim", "bucket"]).mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (dim, labels) in zip(axes, (("user activity", USER_LABELS), ("item popularity", ITEM_LABELS))):
        sub = gw[gw["dim"] == dim].set_index("bucket").reindex(labels)
        ax.plot(labels, sub["w_user"], "o-", label="User-KNN")
        ax.plot(labels, sub["w_item"], "s-", label="Item-KNN")
        ax.plot(labels, sub["w_svd"], "^-", label="SVD++")
        ax.set_xlabel(f"{dim} (# training ratings)")
        ax.set_ylabel("mean gate weight")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig_gate_weights_by_context.png"), dpi=200)
    plt.close()

    # Fig 3: conformal coverage by sparsity stratum
    alpha = CP_ALPHAS[0]
    c = cp[cp["alpha"] == alpha]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, (dim, labels) in zip(axes, (("item popularity", ITEM_LABELS), ("user activity", USER_LABELS))):
        t = c[c["dim"] == dim].pivot_table(index="method", columns="bucket", values="coverage", aggfunc="mean")
        t = t.reindex(index=[m for m in CP_METHODS if m in t.index], columns=labels)
        for m in ["Global CP / Gated", "Mondrian CP (item) / Gated", "Mondrian CP (user) / Gated",
                  "Mondrian CP (user x item) / Gated", "Overlap-group CP (QR) / Gated",
                  "Adaptive CP (context only) / Gated"]:
            if m in t.index:
                ax.plot(labels, t.loc[m], "o-", label=m)
        ax.axhline(1 - alpha, color="k", ls="--", lw=0.8, label=f"target {1 - alpha:.0%}")
        ax.set_xlabel(f"{dim} (# training ratings)")
        ax.set_ylabel("empirical coverage")
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "fig_conformal_coverage_by_stratum.png"), dpi=200)
    plt.close()


# =============================================================================
#        SAME-REGIME CALIBRATION CHECK  (answers: "are calibration and test residuals
#        produced by models trained under the same regime?")
#
#  Main protocol: calibration scores = OOF residuals of models trained on 2/3 of the training
#  split; test predictions come from models trained on ALL of it (a regime mismatch).
#
#  Check: the 80% training split is divided into a PROPER-TRAINING part and a CALIBRATION part
#  (CAL_FRAC). Base models, blend weights, gate and (for the old protocol) OOF residuals use the
#  proper-training part only. The final base models, trained on the whole proper-training part,
#  predict BOTH the calibration part and the test split, so calibration and test residuals come
#  from the same fitted predictor and, because the two parts are random draws from the same
#  ratings, are exchangeable. Intervals are then built both ways on the SAME models and the SAME
#  test ratings:
#      "same-regime"  calibration scores from the held-out calibration part
#      "OOF"          calibration scores from OOF residuals of the proper-training part (main protocol)
# =============================================================================
CAL_FRAC = 0.25               # share of the 80% training split held out for calibration
SR_SEEDS = list(SEEDS)        # use e.g. SEEDS[:5] for a shorter run
SR_VERSION = "samereg1"       # change to re-run only this evaluation, keeping the base-model checkpoints
RUN_SAME_REGIME = True


def _extra_center_rows(res_cal, center_t, y_t, ub_cal, ib_cal, ub_t, ib_t, lo, hi):
    """Global CP and user x item Mondrian CP around the recalibrated gated blend (same row format as conformal_suite)."""
    alpha = CP_ALPHAS[0]
    cells_t = _cells(ub_t, ib_t)
    iv = {"Global CP / Gated+Affine": cp_global(res_cal, center_t, alpha, lo, hi),
          "Mondrian CP (user x item) / Gated+Affine": cp_mondrian_cross(
              res_cal, ub_cal, ib_cal, center_t, ub_t, ib_t, alpha, lo, hi)}
    rows = []
    for meth, (L, U) in iv.items():
        cov = ((y_t >= L) & (y_t <= U)).astype(float)
        wid = U - L
        rows.append(dict(method=meth, alpha=alpha, dim="overall", bucket="all",
                         coverage=cov.mean(), width=wid.mean(), n=len(y_t)))
        for dim, b in (("user activity", ub_t), ("item popularity", ib_t)):
            for lab in np.unique(b):
                m = b == lab
                rows.append(dict(method=meth, alpha=alpha, dim=dim, bucket=lab,
                                 coverage=cov[m].mean(), width=wid[m].mean(), n=int(m.sum())))
        for lab in np.unique(cells_t):
            m = cells_t == lab
            rows.append(dict(method=meth, alpha=alpha, dim="user x item cell", bucket=lab,
                             coverage=cov[m].mean(), width=wid[m].mean(), n=int(m.sum())))
    return pd.DataFrame(rows)


def run_same_regime(df, scale, seed, hp):
    global INCLUDE_EXTRA_BASELINES
    tag = f"{DATASET}_seed{seed}_sr"
    key = f"{tag}_result_{SR_VERSION}"
    cached = load_object(key)
    if cached is not None:
        print(f"   seed {seed}: same-regime result loaded from checkpoint")
        return cached

    t_start = time.time()
    lo, hi = scale
    train_df, test_df = split_data(df, seed)                       # identical outer split as the main run
    idx = np.random.RandomState(seed + 1000).permutation(len(train_df))
    n_cal = int(round(CAL_FRAC * len(train_df)))
    cal_df = train_df.iloc[idx[:n_cal]].reset_index(drop=True)
    prop_df = train_df.iloc[idx[n_cal:]].reset_index(drop=True)
    ev_df = pd.concat([cal_df, test_df], ignore_index=True)        # rows [:n_cal] calibration, rest test

    mu = prop_df["rating"].mean()
    su, si = entity_stats(prop_df, "user"), entity_stats(prop_df, "item")

    keep = INCLUDE_EXTRA_BASELINES
    INCLUDE_EXTRA_BASELINES = False                                # extra baselines are not needed here
    try:
        oof, ev = compute_base(prop_df, ev_df, seed, tag, hp, scale)
    finally:
        INCLUDE_EXTRA_BASELINES = keep

    Phi_o, P_o, y_o, nu_o, ni_o = build_matrices(oof, su, si, mu, loo=True)
    Phi_e, P_e, y_e, nu_e, ni_e = build_matrices(ev, su, si, mu, loo=False)
    sc = Standardizer().fit(Phi_o)
    Z_o, Z_e = sc.transform(Phi_o), sc.transform(Phi_e)

    w_static, _ = search_static_weights(P_o, y_o)
    lam, _ = select_lambda(Z_o, P_o, y_o, w_static, seed)
    gate = GatedHybrid(lam=lam).fit(Z_o, P_o, y_o, w_static)
    gated_e, _ = gate.predict(Z_e, P_e)
    static_e = P_e @ w_static
    gated_o_cf = crossfit_gated(Z_o, P_o, y_o, w_static, lam, seed)
    static_o = P_o @ w_static

    c, t = slice(0, n_cal), slice(n_cal, None)
    cen_e = {"SVD++": P_e[:, 2], "Static": static_e, "Gated": gated_e}
    cen_c = {k: v[c] for k, v in cen_e.items()}
    cen_t = {k: v[t] for k, v in cen_e.items()}
    cen_o = {"SVD++": P_o[:, 2], "Static": static_o, "Gated": gated_o_cf}
    y_c, y_t = y_e[c], y_e[t]

    ub_e = pd.cut(nu_e, USER_EDGES, labels=USER_LABELS, right=False).astype(str)
    ib_e = pd.cut(ni_e, ITEM_EDGES, labels=ITEM_LABELS, right=False).astype(str)
    ub_o = pd.cut(nu_o, USER_EDGES, labels=USER_LABELS, right=False).astype(str)
    ib_o = pd.cut(ni_o, ITEM_EDGES, labels=ITEM_LABELS, right=False).astype(str)

    cp_sr = conformal_suite(y_c, cen_c, y_t, cen_t, Z_e[c], Z_e[t], ub_e[c], ib_e[c],
                            ub_e[t], ib_e[t], lo, hi, seed).assign(protocol="same-regime")
    cp_oof = conformal_suite(y_o, cen_o, y_t, cen_t, Z_o, Z_e[t], ub_o, ib_o,
                             ub_e[t], ib_e[t], lo, hi, seed).assign(protocol="OOF")
    # primary point predictor of the paper (gated blend + global affine recalibration) as an extra centre
    aff_g = fit_affine(gated_o_cf, y_o)
    ga_c = apply_affine(aff_g, cen_c["Gated"], lo, hi)
    ga_t = apply_affine(aff_g, cen_t["Gated"], lo, hi)
    ga_o = apply_affine(aff_g, gated_o_cf, lo, hi)
    cp_x = pd.concat([
        _extra_center_rows(y_c - ga_c, ga_t, y_t, ub_e[c], ib_e[c], ub_e[t], ib_e[t], lo, hi).assign(protocol="same-regime"),
        _extra_center_rows(y_o - ga_o, ga_t, y_t, ub_o, ib_o, ub_e[t], ib_e[t], lo, hi).assign(protocol="OOF"),
    ], ignore_index=True)
    cp = pd.concat([cp_sr, cp_oof, cp_x], ignore_index=True)

    a = CP_ALPHAS[0]
    diag = dict(
        n_prop=len(prop_df), n_cal=n_cal, n_test=len(test_df),
        rmse_oof_gated=rmse(y_o, gated_o_cf), rmse_cal_gated=rmse(y_c, cen_c["Gated"]),
        rmse_test_gated=rmse(y_t, cen_t["Gated"]),
        rmse_test_svdpp=rmse(y_t, cen_t["SVD++"]), rmse_test_static=rmse(y_t, cen_t["Static"]),
        q_oof=conformal_quantile(np.abs(y_o - gated_o_cf), a),
        q_cal=conformal_quantile(np.abs(y_c - cen_c["Gated"]), a),
        aff_a=float(aff_g[0]), aff_b=float(aff_g[1]),
        test_slope=float(fit_affine(cen_t["Gated"], y_t)[1]),
        rmse_test_gated_aff=rmse(y_t, ga_t), rmse_test_gated_raw=rmse(y_t, cen_t["Gated"]),
    )
    result = dict(seed=seed, cp=cp, diag=diag, seconds=time.time() - t_start)
    save_object(result, key)
    return result


def aggregate_same_regime(sr):
    seeds = sorted(sr)
    cp = pd.concat([sr[s]["cp"].assign(seed=s) for s in seeds])
    diag = pd.DataFrame([sr[s]["diag"] | {"seed": s} for s in seeds])
    alpha = CP_ALPHAS[0]
    cp = cp[cp["alpha"] == alpha]

    print("\n" + "=" * 100)
    print(f"SAME-REGIME CALIBRATION CHECK  (seeds {seeds}; calibration share = {CAL_FRAC:.0%} of the training split)")
    print("=" * 100)
    print("\nDIAGNOSTICS (mean over seeds): residual scale of the gated blend on OOF rows, calibration rows, test rows")
    cols = ["rmse_oof_gated", "rmse_cal_gated", "rmse_test_gated", "rmse_test_gated_aff",
            "q_oof", "q_cal", "aff_a", "aff_b", "test_slope"]
    d = diag[cols].agg(["mean", "std"]).T
    print(d.round(4).to_string())
    print(f"  mean n_prop={diag['n_prop'].mean():.0f}, n_cal={diag['n_cal'].mean():.0f}, n_test={diag['n_test'].mean():.0f}")
    print(f"  global 90% quantile, OOF / same-regime = {(diag['q_oof'] / diag['q_cal']).mean():.4f}")
    d.to_csv(os.path.join(RESULTS_DIR, "same_regime_diagnostics.csv"))

    rows = []
    for (proto, meth), g in cp.groupby(["protocol", "method"]):
        ov = g[g["dim"] == "overall"]
        marg = g[g["dim"].isin(["item popularity", "user activity"])]
        worst8 = marg.groupby(["dim", "bucket"])["coverage"].mean().min()
        cell = g[g["dim"] == "user x item cell"].groupby("bucket").agg(cov=("coverage", "mean"), n=("n", "mean"))
        item = g[g["dim"] == "item popularity"].groupby("bucket")["coverage"].mean()
        user = g[g["dim"] == "user activity"].groupby("bucket")["coverage"].mean()
        rows.append({"protocol": proto, "method": meth,
                     "overall_cov": ov["coverage"].mean(), "overall_cov_sd": ov["coverage"].std(ddof=1),
                     "width": ov["width"].mean(), "item<5": item.get("<5", np.nan),
                     "item5-19": item.get("5-19", np.nan), "user<30": user.get("<30", np.nan),
                     "worst_of_8": worst8, "worst_cell": cell[cell["n"] >= 10]["cov"].min()})
    tab = pd.DataFrame(rows)
    SR_METHODS = CP_METHODS + ["Global CP / Gated+Affine", "Mondrian CP (user x item) / Gated+Affine"]
    tab["o"] = tab["method"].map({m: i for i, m in enumerate(SR_METHODS)})
    tab = tab.sort_values(["protocol", "o"]).drop(columns="o")
    print("\nCOVERAGE OF 90% INTERVALS (mean over seeds; same models and same test ratings in both protocols)")
    print(tab.round(4).to_string(index=False))
    tab.to_csv(os.path.join(RESULTS_DIR, "same_regime_coverage.csv"), index=False)

    p = tab.pivot(index="method", columns="protocol", values=["overall_cov", "worst_of_8", "worst_cell", "width"])
    p = p.reindex([m for m in SR_METHODS if m in p.index])
    diff = pd.DataFrame({k: p[(k, "same-regime")] - p[(k, "OOF")]
                         for k in ["overall_cov", "worst_of_8", "worst_cell", "width"]})
    print("\nDIFFERENCE (same-regime minus OOF protocol)")
    print(diff.round(4).to_string())
    diff.to_csv(os.path.join(RESULTS_DIR, "same_regime_minus_oof.csv"))


# =============================================================================
#                                    MAIN
# =============================================================================
def main():
    print("=" * 100)
    print(f"CG-HYBRID FINAL  |  dataset={DATASET}  seeds={SEEDS}  checkpoints={CHECKPOINT_DIR}")
    print("=" * 100)
    n_ckpt = len([f for f in os.listdir(CHECKPOINT_DIR) if ("_oof_fold" in f or "_test_base" in f)])
    print(f"Cached base-model files found: {n_ckpt}")
    if n_ckpt == 0:
        print("WARNING: no cached base models in this folder -> every seed is trained from scratch "
              "(about 35 minutes per seed). If you have earlier checkpoints, copy the 'checkpoints_cg' "
              "folder here or point BASE_DIR to the old folder.")
    import sys, sklearn, surprise, scipy
    print(f"Versions: python {sys.version.split()[0]} | numpy {np.__version__} | pandas {pd.__version__} | "
          f"scipy {scipy.__version__} | scikit-learn {sklearn.__version__} | scikit-surprise {surprise.__version__}")
    df, scale = load_ratings(DATASET)
    print(f"Loaded {len(df):,} ratings | {df['user'].nunique():,} users | {df['item'].nunique():,} items "
          f"| density {len(df) / (df['user'].nunique() * df['item'].nunique()):.4%}")
    hp = HP.get(DATASET, HP_DEFAULT)
    print("Base-model hyperparameters:", hp)

    results = {}
    for i, seed in enumerate(SEEDS, 1):
        print(f"\n>>> Seed {seed}  ({i}/{len(SEEDS)})")
        results[seed] = run_seed(df, scale, seed, hp)
        r = results[seed]["metrics"].set_index("model")
        print(f"   RMSE  SVD++={r.loc['SVD++', 'RMSE']:.4f} | Static={r.loc['Static Hybrid', 'RMSE']:.4f} | "
              f"FWLS={r.loc['FWLS', 'RMSE']:.4f} | Gated={r.loc['Gated Hybrid (A)', 'RMSE']:.4f} | "
              f"Cell={r.loc['Cell-Cov Hybrid (B)', 'RMSE']:.4f} | Stack={r.loc['Stacking (HGB)', 'RMSE']:.4f} | "
              f"GatedAff={r.loc['Gated + Affine', 'RMSE']:.4f} | "
              f"FWLSsum1={r.loc['FWLS (sum-to-one)', 'RMSE']:.4f}")

    aggregate(results)

    if RUN_SAME_REGIME:
        print("\n" + "=" * 100)
        print("SAME-REGIME CALIBRATION CHECK (extra base models are trained on the proper-training part; "
              "roughly the cost of one more full seed each)")
        print("=" * 100)
        sr = {}
        for i, seed in enumerate(SR_SEEDS, 1):
            print(f"\n>>> same-regime seed {seed}  ({i}/{len(SR_SEEDS)})")
            sr[seed] = run_same_regime(df, scale, seed, hp)
        aggregate_same_regime(sr)

    print("\n" + "=" * 100)
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()