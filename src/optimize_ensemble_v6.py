"""
Step 4b: Upgraded Leave-One-Fold-Out (LOFO) 5-Fold Ensemble, Stacking & Post-Processing Optimizer (V6)
=====================================================================================================
Compares M1, M1b (TopK Sparse), M2 (Horizon Grouped), M3 (Regime Grouped), M4 (NonNeg Ridge),
M5 (Horizon x Regime), and M6 (Ultra-Regularized Residual LGB Stacker) strictly via 5-Fold LOFO CV.
Runs August-Safety subset selection (All vs No-P13 vs 2014+ only), log-vs-sales power mixing,
and causal post-processing ablation, then locks work_v6/ensemble_config.json with active_pillars.
"""

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import Ridge

from src.cv_utils_v6 import FOLDS, OOF_DIR, WORK_DIR, ensure_canonical_fold_keys
from src.validation import compute_rmsle


def load_all_cached_pillars(keys_list: List[pd.DataFrame]) -> Tuple[List[str], List[np.ndarray]]:
    f1_files = sorted(OOF_DIR.glob("*_f1.npy"))
    names = []
    for p in f1_files:
        name = p.name[:-7]
        if all((OOF_DIR / f"{name}_f{fi}.npy").exists() for fi in range(1, 6)):
            names.append(name)
    fold_mats = []
    for fi in range(1, 6):
        cols = [np.load(OOF_DIR / f"{n}_f{fi}.npy").astype(np.float64) for n in names]
        fold_mats.append(np.column_stack(cols))
    return names, fold_mats


def fit_simplex_l2(
    X: np.ndarray, y_log: np.ndarray, lam: float, w_prior: Optional[np.ndarray] = None
) -> np.ndarray:
    M = X.shape[1]
    if w_prior is None:
        w_prior = np.full(M, 1.0 / M, dtype=np.float64)
    w_init = np.full(M, 1.0 / M, dtype=np.float64) if np.sum(w_prior) <= 1e-8 else w_prior.copy()
    XtX = (X.T @ X) / len(y_log)
    Xty = (X.T @ y_log) / len(y_log)
    yty = float(np.dot(y_log, y_log) / len(y_log))

    def obj(w):
        mse = float(w @ XtX @ w - 2.0 * np.dot(w, Xty) + yty)
        reg = lam * float(np.sum((w - w_prior) ** 2))
        return mse + reg

    def jac(w):
        return 2.0 * (XtX @ w - Xty) + 2.0 * lam * (w - w_prior)

    res = minimize(
        obj,
        w_init,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * M,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-11, "maxiter": 600},
    )
    w = np.clip(res.x, 0.0, 1.0)
    return w / np.sum(w)


def _horizon_groups(keys_list: List[pd.DataFrame]) -> List[np.ndarray]:
    h_days = []
    for kdf, (vs, _) in zip(keys_list, FOLDS):
        d = ((pd.to_datetime(kdf["date"]) - pd.Timestamp(vs)).dt.days + 1).to_numpy()
        h_days.append(np.where(d <= 7, 0, np.where(d <= 14, 1, 2)))
    return h_days


def _intermittent_masks(keys_list: List[pd.DataFrame], raw_train: pd.DataFrame) -> List[np.ndarray]:
    masks = []
    for kdf, (vs, _) in zip(keys_list, FOLDS):
        tr_sub = raw_train[(raw_train["date"] < pd.Timestamp(vs)) & (raw_train["date"] >= pd.Timestamp("2016-01-01"))]
        zr = tr_sub.groupby("family")["sales"].apply(lambda s: (s == 0).mean())
        interm_fams = set(zr[zr > 0.08].index)
        masks.append(kdf["family"].isin(interm_fams).to_numpy())
    return masks


def eval_lofo_m1_global(
    fold_mats: List[np.ndarray],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    lams: List[float],
    prior_mode: str = "uniform",
) -> Dict:
    M = fold_mats[0].shape[1]
    wp = np.zeros(M, dtype=np.float64) if prior_mode == "zero" else np.full(M, 1.0 / M, dtype=np.float64)
    best = None
    for lam in lams:
        oof_preds, fold_scores, fold_ws = [], [], []
        for k in range(5):
            X_tr = np.vstack([fold_mats[i] for i in range(5) if i != k])
            y_tr = np.concatenate([y_logs[i] for i in range(5) if i != k])
            w = fit_simplex_l2(X_tr, y_tr, lam=lam, w_prior=wp)
            p_val = np.clip(fold_mats[k] @ w, 0.0, None)
            oof_preds.append(p_val)
            fold_scores.append(compute_rmsle(y_sales[k], np.expm1(p_val)))
            fold_ws.append(w)
        m5 = float(np.mean(fold_scores))
        if best is None or m5 < best["mean_5f"]:
            best = {
                "method": f"M1_Global_{prior_mode}",
                "param": {"lam": lam, "prior": prior_mode},
                "folds": fold_scores,
                "mean_3f": float(np.mean(fold_scores[:3])),
                "mean_5f": m5,
                "std_5f": float(np.std(fold_scores)),
                "oof": oof_preds,
                "oof_w": fold_ws,
            }
    return best


def eval_lofo_m1b_topk(
    fold_mats: List[np.ndarray],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    thresh_list: List[float],
    lams: List[float],
) -> Dict:
    M = fold_mats[0].shape[1]
    best = None
    for thresh in thresh_list:
        for lam in lams:
            oof_preds, fold_scores = [], []
            for k in range(5):
                X_tr = np.vstack([fold_mats[i] for i in range(5) if i != k])
                y_tr = np.concatenate([y_logs[i] for i in range(5) if i != k])
                w0 = fit_simplex_l2(X_tr, y_tr, lam=0.0, w_prior=np.zeros(M))
                keep = np.where(w0 >= thresh)[0]
                if len(keep) == 0:
                    keep = np.array([int(np.argmax(w0))])
                wk = fit_simplex_l2(X_tr[:, keep], y_tr, lam=lam, w_prior=np.zeros(len(keep)))
                w_full = np.zeros(M, dtype=np.float64)
                w_full[keep] = wk
                p_val = np.clip(fold_mats[k] @ w_full, 0.0, None)
                oof_preds.append(p_val)
                fold_scores.append(compute_rmsle(y_sales[k], np.expm1(p_val)))
            m5 = float(np.mean(fold_scores))
            if best is None or m5 < best["mean_5f"]:
                best = {
                    "method": "M1b_TopK_Sparse",
                    "param": {"thresh": thresh, "lam": lam},
                    "folds": fold_scores,
                    "mean_3f": float(np.mean(fold_scores[:3])),
                    "mean_5f": m5,
                    "std_5f": float(np.std(fold_scores)),
                    "oof": oof_preds,
                }
    return best


def eval_lofo_m2_horizon_grouped(
    fold_mats: List[np.ndarray],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    keys_list: List[pd.DataFrame],
    lam_glob: float,
    lam_gs: List[float],
    prior_mode: str = "uniform",
) -> Dict:
    M = fold_mats[0].shape[1]
    wp = np.zeros(M, dtype=np.float64) if prior_mode == "zero" else np.full(M, 1.0 / M, dtype=np.float64)
    h_days = _horizon_groups(keys_list)
    best = None
    for lg in lam_gs:
        oof_preds, fold_scores, fold_w_groups = [], [], []
        for k in range(5):
            X_tr = np.vstack([fold_mats[i] for i in range(5) if i != k])
            y_tr = np.concatenate([y_logs[i] for i in range(5) if i != k])
            g_tr = np.concatenate([h_days[i] for i in range(5) if i != k])
            w_glob = fit_simplex_l2(X_tr, y_tr, lam=lam_glob, w_prior=wp)

            p_val = np.zeros(len(y_logs[k]), dtype=np.float64)
            w_g_dict = {}
            for gid in (0, 1, 2):
                wg = fit_simplex_l2(X_tr[g_tr == gid], y_tr[g_tr == gid], lam=lg, w_prior=w_glob)
                m_val = h_days[k] == gid
                p_val[m_val] = np.clip(fold_mats[k][m_val] @ wg, 0.0, None)
                w_g_dict[gid] = wg
            oof_preds.append(p_val)
            fold_scores.append(compute_rmsle(y_sales[k], np.expm1(p_val)))
            fold_w_groups.append(w_g_dict)
        m5 = float(np.mean(fold_scores))
        if best is None or m5 < best["mean_5f"]:
            best = {
                "method": f"M2_Horizon_{prior_mode}",
                "param": {"lam_glob": lam_glob, "lam_g": lg, "prior": prior_mode},
                "folds": fold_scores,
                "mean_3f": float(np.mean(fold_scores[:3])),
                "mean_5f": m5,
                "std_5f": float(np.std(fold_scores)),
                "oof": oof_preds,
                "oof_wg": fold_w_groups,
                "group_ids": h_days,
            }
    return best


def eval_lofo_m3_regime_grouped(
    fold_mats: List[np.ndarray],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    keys_list: List[pd.DataFrame],
    raw_train: pd.DataFrame,
    lam_glob: float,
    lam_gs: List[float],
    prior_mode: str = "zero",
) -> Dict:
    M = fold_mats[0].shape[1]
    wp = np.zeros(M, dtype=np.float64) if prior_mode == "zero" else np.full(M, 1.0 / M, dtype=np.float64)
    interm_masks = _intermittent_masks(keys_list, raw_train)
    best = None
    for lg in lam_gs:
        oof_preds, fold_scores = [], []
        for k in range(5):
            X_tr = np.vstack([fold_mats[i] for i in range(5) if i != k])
            y_tr = np.concatenate([y_logs[i] for i in range(5) if i != k])
            r_tr = np.concatenate([interm_masks[i] for i in range(5) if i != k])
            w_glob = fit_simplex_l2(X_tr, y_tr, lam=lam_glob, w_prior=wp)
            p_val = np.zeros(len(y_logs[k]), dtype=np.float64)
            for is_int in (False, True):
                wg = fit_simplex_l2(X_tr[r_tr == is_int], y_tr[r_tr == is_int], lam=lg, w_prior=w_glob)
                m_val = interm_masks[k] == is_int
                p_val[m_val] = np.clip(fold_mats[k][m_val] @ wg, 0.0, None)
            oof_preds.append(p_val)
            fold_scores.append(compute_rmsle(y_sales[k], np.expm1(p_val)))
        m5 = float(np.mean(fold_scores))
        if best is None or m5 < best["mean_5f"]:
            best = {
                "method": "M3_Regime_Grouped",
                "param": {"lam_glob": lam_glob, "lam_g": lg, "prior": prior_mode},
                "folds": fold_scores,
                "mean_3f": float(np.mean(fold_scores[:3])),
                "mean_5f": m5,
                "std_5f": float(np.std(fold_scores)),
                "oof": oof_preds,
            }
    return best


def eval_lofo_m4_ridge_stacker(
    fold_mats: List[np.ndarray],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    alphas: List[float],
) -> Dict:
    best = None
    for alpha in alphas:
        oof_preds, fold_scores = [], []
        for k in range(5):
            X_tr = np.vstack([fold_mats[i] for i in range(5) if i != k])
            y_tr = np.concatenate([y_logs[i] for i in range(5) if i != k])
            mdl = Ridge(alpha=alpha, positive=True, fit_intercept=False)
            mdl.fit(X_tr, y_tr)
            p_val = np.clip(mdl.predict(fold_mats[k]), 0.0, None)
            oof_preds.append(p_val)
            fold_scores.append(compute_rmsle(y_sales[k], np.expm1(p_val)))
        m5 = float(np.mean(fold_scores))
        if best is None or m5 < best["mean_5f"]:
            best = {
                "method": "M4_NonNeg_Ridge",
                "param": {"alpha": alpha},
                "folds": fold_scores,
                "mean_3f": float(np.mean(fold_scores[:3])),
                "mean_5f": m5,
                "std_5f": float(np.std(fold_scores)),
                "oof": oof_preds,
            }
    return best


def eval_lofo_m5_horizon_x_regime(
    fold_mats: List[np.ndarray],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    keys_list: List[pd.DataFrame],
    raw_train: pd.DataFrame,
    lam_glob: float,
    lam_h: float,
    lam_hrs: List[float],
    prior_mode: str = "zero",
) -> Dict:
    M = fold_mats[0].shape[1]
    wp = np.zeros(M, dtype=np.float64) if prior_mode == "zero" else np.full(M, 1.0 / M, dtype=np.float64)
    h_days = _horizon_groups(keys_list)
    interm_masks = _intermittent_masks(keys_list, raw_train)

    best = None
    for l_hr in lam_hrs:
        oof_preds, fold_scores = [], []
        for k in range(5):
            X_tr = np.vstack([fold_mats[i] for i in range(5) if i != k])
            y_tr = np.concatenate([y_logs[i] for i in range(5) if i != k])
            h_tr = np.concatenate([h_days[i] for i in range(5) if i != k])
            r_tr = np.concatenate([interm_masks[i] for i in range(5) if i != k])
            w_glob = fit_simplex_l2(X_tr, y_tr, lam=lam_glob, w_prior=wp)

            p_val = np.zeros(len(y_logs[k]), dtype=np.float64)
            for gid in (0, 1, 2):
                wh = fit_simplex_l2(X_tr[h_tr == gid], y_tr[h_tr == gid], lam=lam_h, w_prior=w_glob)
                for is_int in (False, True):
                    mtr = (h_tr == gid) & (r_tr == is_int)
                    mva = (h_days[k] == gid) & (interm_masks[k] == is_int)
                    whr = fit_simplex_l2(X_tr[mtr], y_tr[mtr], lam=l_hr, w_prior=wh)
                    p_val[mva] = np.clip(fold_mats[k][mva] @ whr, 0.0, None)
            oof_preds.append(p_val)
            fold_scores.append(compute_rmsle(y_sales[k], np.expm1(p_val)))
        m5 = float(np.mean(fold_scores))
        if best is None or m5 < best["mean_5f"]:
            best = {
                "method": "M5_Horizon_x_Regime",
                "param": {"lam_glob": lam_glob, "lam_h": lam_h, "lam_hr": l_hr, "prior": prior_mode},
                "folds": fold_scores,
                "mean_3f": float(np.mean(fold_scores[:3])),
                "mean_5f": m5,
                "std_5f": float(np.std(fold_scores)),
                "oof": oof_preds,
            }
    return best


def eval_lofo_m6_residual_lgb(
    fold_mats: List[np.ndarray],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    keys_list: List[pd.DataFrame],
    raw_train: pd.DataFrame,
    m2_res: Dict,
) -> Dict:
    h_exact = [
        ((pd.to_datetime(kdf["date"]) - pd.Timestamp(vs)).dt.days + 1).to_numpy(dtype=np.float32)
        for kdf, (vs, _) in zip(keys_list, FOLDS)
    ]
    h_days = m2_res["group_ids"]
    interm_masks = _intermittent_masks(keys_list, raw_train)
    lam_glob = m2_res["param"]["lam_glob"]
    lam_g = m2_res["param"]["lam_g"]
    M = fold_mats[0].shape[1]
    wp = np.zeros(M) if m2_res["param"]["prior"] == "zero" else np.full(M, 1.0 / M)

    oof_preds, fold_scores = [], []
    for k in range(5):
        # Strictly inner-LOFO M2 predictions over the 4 training folds so residual targets have zero in-fold overfit
        tr_idx = [i for i in range(5) if i != k]
        # Identify top-8 pillars by fold-k M2 weight for compact residual meta features
        wg_mean = np.mean([m2_res["oof_wg"][k][g] for g in (0, 1, 2)], axis=0)
        top_cols = np.argsort(-wg_mean)[:min(8, M)]

        inner_p_list, inner_x_list, inner_y_list = [], [], []
        for val_i in tr_idx:
            sub_tr = [j for j in tr_idx if j != val_i]
            X_sub = np.vstack([fold_mats[j] for j in sub_tr])
            y_sub = np.concatenate([y_logs[j] for j in sub_tr])
            h_sub = np.concatenate([h_days[j] for j in sub_tr])
            w_glob = fit_simplex_l2(X_sub, y_sub, lam=lam_glob, w_prior=wp)
            p_in = np.zeros(len(y_logs[val_i]), dtype=np.float64)
            for gid in (0, 1, 2):
                wg = fit_simplex_l2(X_sub[h_sub == gid], y_sub[h_sub == gid], lam=lam_g, w_prior=w_glob)
                mv = h_days[val_i] == gid
                p_in[mv] = np.clip(fold_mats[val_i][mv] @ wg, 0.0, None)
            X_top = fold_mats[val_i][:, top_cols]
            row_std = np.std(X_top, axis=1, keepdims=True)
            row_rng = (np.max(X_top, axis=1) - np.min(X_top, axis=1))[:, None]
            mf = np.column_stack([X_top, row_std, row_rng, h_exact[val_i][:, None], interm_masks[val_i].astype(np.float32)[:, None]])
            inner_x_list.append(mf)
            inner_p_list.append(p_in)
            inner_y_list.append(y_logs[val_i] - p_in)

        X_meta_tr = np.vstack(inner_x_list)
        y_res_tr = np.concatenate(inner_y_list)
        mdl = lgb.train(
            {
                "objective": "regression", "learning_rate": 0.02, "max_depth": 3,
                "num_leaves": 7, "min_data_in_leaf": 2000, "lambda_l2": 500.0,
                "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
                "random_state": 42, "verbosity": -1, "n_jobs": 16,
            },
            lgb.Dataset(X_meta_tr, label=y_res_tr),
            num_boost_round=120,
        )
        X_top_k = fold_mats[k][:, top_cols]
        mf_k = np.column_stack([
            X_top_k,
            np.std(X_top_k, axis=1, keepdims=True),
            (np.max(X_top_k, axis=1) - np.min(X_top_k, axis=1))[:, None],
            h_exact[k][:, None],
            interm_masks[k].astype(np.float32)[:, None],
        ])
        p_m2_k = m2_res["oof"][k]
        p_val = np.clip(p_m2_k + mdl.predict(mf_k), 0.0, None)
        oof_preds.append(p_val)
        fold_scores.append(compute_rmsle(y_sales[k], np.expm1(p_val)))

    return {
        "method": "M6_Residual_LGB_Stacker",
        "param": {"rounds": 120, "depth": 3, "l2": 500},
        "folds": fold_scores,
        "mean_3f": float(np.mean(fold_scores[:3])),
        "mean_5f": float(np.mean(fold_scores)),
        "std_5f": float(np.std(fold_scores)),
        "oof": oof_preds,
    }


def evaluate_pool(
    label: str,
    sub_names: List[str],
    all_names: List[str],
    fold_mats_all: List[np.ndarray],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    keys_list: List[pd.DataFrame],
    raw_train: pd.DataFrame,
    full_suite: bool = True,
) -> Tuple[Dict, List[np.ndarray]]:
    name_to_idx = {n: i for i, n in enumerate(all_names)}
    cols = [name_to_idx[n] for n in sub_names]
    fm = [m[:, cols] for m in fold_mats_all]

    m1_u = eval_lofo_m1_global(fm, y_logs, y_sales, [0.0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2], "uniform")
    m1_z = eval_lofo_m1_global(fm, y_logs, y_sales, [0.0, 1e-4, 5e-4, 1e-3, 3e-3, 1e-2], "zero")
    best_m1 = m1_z if m1_z["mean_5f"] <= m1_u["mean_5f"] else m1_u

    m2_z = eval_lofo_m2_horizon_grouped(fm, y_logs, y_sales, keys_list, m1_z["param"]["lam"], [1e-3, 5e-3, 1e-2, 3e-2], "zero")
    m2_u = eval_lofo_m2_horizon_grouped(fm, y_logs, y_sales, keys_list, m1_u["param"]["lam"], [1e-3, 5e-3, 1e-2, 3e-2], "uniform")
    best_m2 = m2_z if m2_z["mean_5f"] <= m2_u["mean_5f"] else m2_u

    cands = [m1_u, m1_z, m2_u, m2_z]
    if full_suite:
        m1b = eval_lofo_m1b_topk(fm, y_logs, y_sales, [0.003, 0.005, 0.01], [0.0, 1e-4, 5e-4])
        m3 = eval_lofo_m3_regime_grouped(fm, y_logs, y_sales, keys_list, raw_train, best_m1["param"]["lam"], [1e-3, 5e-3, 1e-2, 3e-2], best_m1["param"]["prior"])
        m4 = eval_lofo_m4_ridge_stacker(fm, y_logs, y_sales, [10.0, 100.0, 500.0, 2000.0, 10000.0])
        m5 = eval_lofo_m5_horizon_x_regime(
            fm, y_logs, y_sales, keys_list, raw_train,
            best_m2["param"]["lam_glob"], best_m2["param"]["lam_g"], [0.005, 0.015, 0.04, 0.1], best_m2["param"]["prior"]
        )
        m6 = eval_lofo_m6_residual_lgb(fm, y_logs, y_sales, keys_list, raw_train, best_m2)
        cands.extend([m1b, m3, m4, m5, m6])

    print(f"\n=== LOFO SUITE [{label}] ({len(sub_names)} pillars) ===", flush=True)
    for c in cands:
        print(
            f"  {c['method']:<24s} {str(c['param']):<38s} | F1={c['folds'][0]:.5f} | 3F={c['mean_3f']:.5f} | 5F={c['mean_5f']:.5f} +/- {c['std_5f']:.5f}",
            flush=True,
        )

    # Gate M6 strictly: keep linear/simplex winner unless M6 beats it by >= 0.0005 on 5F AND does not worsen F1
    non_m6 = [c for c in cands if c["method"] != "M6_Residual_LGB_Stacker"]
    best_lin = min(non_m6, key=lambda c: c["mean_5f"])
    winner = best_lin
    for c in cands:
        if c["method"] == "M6_Residual_LGB_Stacker":
            if (c["mean_5f"] <= best_lin["mean_5f"] - 0.0005) and (c["folds"][0] <= best_lin["folds"][0] + 1e-6):
                winner = c
    return winner, fm


def main():
    keys_list = ensure_canonical_fold_keys("data")
    all_names, fold_mats_all = load_all_cached_pillars(keys_list)
    y_logs = [k["log_sales"].to_numpy(dtype=np.float64) for k in keys_list]
    y_sales = [k["sales"].to_numpy(dtype=np.float64) for k in keys_list]

    print("=" * 100)
    print(f"LOADED {len(all_names)} CACHED 5-FOLD PILLARS")
    print("=" * 100)
    rows = []
    for j, name in enumerate(all_names):
        sc = [compute_rmsle(y_sales[k], np.expm1(fold_mats_all[k][:, j])) for k in range(5)]
        rows.append((name, sc[0], np.mean(sc[:3]), np.mean(sc), np.std(sc), sc))
    rows.sort(key=lambda r: r[3])
    for name, f1, m3, m5, s5, _ in rows:
        print(f"  {name:<28s} | F1={f1:.5f} | 3F={m3:.5f} | 5F={m5:.5f} +/- {s5:.5f}")

    # Residual (error) correlation vs best pillar
    y_all = np.concatenate(y_logs)
    best_p = rows[0][0]
    err_df = pd.DataFrame({n: np.concatenate([fold_mats_all[k][:, i] for k in range(5)]) - y_all for i, n in enumerate(all_names)})
    print(f"\n=== Residual (Error) Correlation vs Best Pillar ({best_p}) ===")
    print(err_df.corr()[best_p].sort_values().round(4).to_string())

    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])

    # Full suite on all cached pillars
    win_all, _ = evaluate_pool("ALL_PILLARS", all_names, all_names, fold_mats_all, y_logs, y_sales, keys_list, raw_train, full_suite=True)

    # August-Safety subset comparisons
    no_p13_names = [n for n in all_names if n != "P13_DL_Seq2Seq_MultiOut_16"]
    win_no13, _ = evaluate_pool("NO_P13_AUGUST_SAFE", no_p13_names, all_names, fold_mats_all, y_logs, y_sales, keys_list, raw_train, full_suite=True)

    p14_only_names = [n for n in all_names if n.endswith("_14")]
    win_2014, _ = evaluate_pool("2014_PLUS_ONLY", p14_only_names, all_names, fold_mats_all, y_logs, y_sales, keys_list, raw_train, full_suite=False)

    print("\n" + "=" * 100)
    print("SUBSET DIAGNOSTIC SUMMARY:")
    print(f"  ALL_PILLARS    ({len(all_names):2d}): {win_all['method']} | F1={win_all['folds'][0]:.5f} | 3F={win_all['mean_3f']:.5f} | 5F={win_all['mean_5f']:.5f}")
    print(f"  NO_P13_AUG_SAFE({len(no_p13_names):2d}): {win_no13['method']} | F1={win_no13['folds'][0]:.5f} | 3F={win_no13['mean_3f']:.5f} | 5F={win_no13['mean_5f']:.5f}")
    print(f"  2014_PLUS_ONLY ({len(p14_only_names):2d}): {win_2014['method']} | F1={win_2014['folds'][0]:.5f} | 3F={win_2014['mean_3f']:.5f} | 5F={win_2014['mean_5f']:.5f}")

    # Apply explicit plan lock rule for No-P13
    if (win_no13["mean_5f"] <= win_all["mean_5f"] + 0.00005) and (win_no13["folds"][0] <= win_all["folds"][0] - 0.0003):
        sel_names, winner = no_p13_names, win_no13
        pool_label = "NO_P13_AUGUST_SAFE"
    elif win_no13["mean_5f"] < win_all["mean_5f"]:
        sel_names, winner = no_p13_names, win_no13
        pool_label = "NO_P13_AUGUST_SAFE"
    else:
        sel_names, winner = all_names, win_all
        pool_label = "ALL_PILLARS"

    # Also check if 2014_PLUS_ONLY cleanly dominates both on 5F or matches within 0.00005 with >= 0.0005 F1 gain
    if win_2014["mean_5f"] < winner["mean_5f"] or (
        (win_2014["mean_5f"] <= winner["mean_5f"] + 0.00005) and (win_2014["folds"][0] <= winner["folds"][0] - 0.0005)
    ):
        sel_names, winner = p14_only_names, win_2014
        pool_label = "2014_PLUS_ONLY"

    print(f"\n>>> LOCKED POOL & WINNER: [{pool_label}] {winner['method']} | F1={winner['folds'][0]:.5f} | 3F={winner['mean_3f']:.5f} | 5F={winner['mean_5f']:.5f}")

    # Log-vs-Sales Power Mix (beta) check on LOFO OOF (if group/global weights are available)
    name_to_idx = {n: i for i, n in enumerate(all_names)}
    sel_fm = [m[:, [name_to_idx[n] for n in sel_names]] for m in fold_mats_all]
    best_beta = 0.0
    base_oofs = [p.copy() for p in winner["oof"]]
    if "oof_wg" in winner or "oof_w" in winner:
        print("\n=== Log-vs-Sales Power Mix (beta) LOFO Check ===")
        base_f1, base_5f = winner["folds"][0], winner["mean_5f"]
        for beta in [0.0, 0.1, 0.2, 0.3, 0.4]:
            if beta == 0.0:
                print(f"  beta={beta:.1f}: F1={base_f1:.5f} | 3F={winner['mean_3f']:.5f} | 5F={base_5f:.5f}")
                continue
            b_oofs, b_sc = [], []
            for k in range(5):
                X_k = sel_fm[k]
                S_k = np.expm1(X_k)
                if "oof_wg" in winner:
                    g_k = winner["group_ids"][k]
                    p_lin = np.zeros(len(y_logs[k]), dtype=np.float64)
                    for gid in (0, 1, 2):
                        mv = g_k == gid
                        p_lin[mv] = np.log1p(np.clip(S_k[mv] @ winner["oof_wg"][k][gid], 0.0, None))
                else:
                    p_lin = np.log1p(np.clip(S_k @ winner["oof_w"][k], 0.0, None))
                pk = (1.0 - beta) * base_oofs[k] + beta * p_lin
                b_oofs.append(pk)
                b_sc.append(compute_rmsle(y_sales[k], np.expm1(pk)))
            m5b = float(np.mean(b_sc))
            print(f"  beta={beta:.1f}: F1={b_sc[0]:.5f} | 3F={np.mean(b_sc[:3]):.5f} | 5F={m5b:.5f}")
            if (m5b <= base_5f - 0.00005) and (b_sc[0] < base_f1):
                base_5f = m5b
                base_f1 = b_sc[0]
                best_beta = beta
                best_oofs_beta = b_oofs
        if best_beta > 0.0:
            base_oofs = best_oofs_beta
            print(f"  -> KEPT mix_beta = {best_beta:.1f}")
        else:
            print("  -> KEPT mix_beta = 0.0 (pure log-space geometric blend)")

    # Causal Post-Processing Ablation
    print("\n" + "=" * 100)
    print("LOFO POST-PROCESSING ABLATION (STRICTLY CAUSAL PER FOLD)")
    print("=" * 100)
    base_5f = float(np.mean([compute_rmsle(y_sales[k], np.expm1(base_oofs[k])) for k in range(5)]))
    best_zero_rule = "none"
    best_zero_5f = base_5f
    best_oofs = base_oofs
    for win_days in [None, 365, 180, 90]:
        rule_name = "none" if win_days is None else f"zero_{win_days}d_excl_school"
        if win_days is None:
            sc = [compute_rmsle(y_sales[k], np.expm1(base_oofs[k])) for k in range(5)]
            cand_oofs = base_oofs
        else:
            cand_oofs, sc = [], []
            for k in range(5):
                vs_dt = pd.Timestamp(FOLDS[k][0])
                cut_dt = vs_dt - pd.Timedelta(days=win_days)
                tr_sub = raw_train[(raw_train["date"] < vs_dt) & (raw_train["date"] >= cut_dt)]
                ssum = tr_sub.groupby(["store_nbr", "family"])["sales"].sum()
                z_keys = set(ssum[ssum <= 1e-6].index)
                p_k = base_oofs[k].copy()
                kdf = keys_list[k]
                z_mask = np.array(
                    [((int(st), str(fam)) in z_keys) and (str(fam) != "SCHOOL AND OFFICE SUPPLIES")
                     for st, fam in zip(kdf["store_nbr"], kdf["family"])]
                )
                p_k[z_mask] = 0.0
                cand_oofs.append(p_k)
                sc.append(compute_rmsle(y_sales[k], np.expm1(p_k)))
        m5 = float(np.mean(sc))
        print(f"  Zero Rule [{rule_name:<22s}]: F1={sc[0]:.5f} | 3F={np.mean(sc[:3]):.5f} | 5F={m5:.5f}")
        if m5 < best_zero_5f - 1e-6:
            best_zero_5f = m5
            best_zero_rule = rule_name
            best_oofs = cand_oofs

    best_eps = 0.0
    best_eps_5f = best_zero_5f
    for eps in [0.0, 0.005, 0.01, 0.02, 0.05]:
        sc, cand_oofs = [], []
        for k in range(5):
            sp = np.expm1(best_oofs[k])
            if eps > 0:
                sp = np.where(sp < eps, 0.0, sp)
            cand_oofs.append(np.log1p(sp))
            sc.append(compute_rmsle(y_sales[k], sp))
        m5 = float(np.mean(sc))
        print(f"  Clip eps={eps:<5.3f}                : F1={sc[0]:.5f} | 3F={np.mean(sc[:3]):.5f} | 5F={m5:.5f}")
        if eps > 0 and m5 < best_eps_5f - 1e-5:
            best_eps_5f = m5
            best_eps = eps
            best_oofs = cand_oofs

    cal_sc, cal_alphas = [], []
    for k in range(5):
        p_tr = np.concatenate([best_oofs[i] for i in range(5) if i != k])
        y_tr = np.concatenate([y_logs[i] for i in range(5) if i != k])
        alpha = float(np.dot(p_tr, y_tr) / np.dot(p_tr, p_tr))
        cal_alphas.append(alpha)
        p_val = np.clip(best_oofs[k] * alpha, 0.0, None)
        cal_sc.append(compute_rmsle(y_sales[k], np.expm1(p_val)))
    cal_5f = float(np.mean(cal_sc))
    use_cal = cal_5f <= best_eps_5f - 1e-4
    print(f"  LOFO Calib (mean alpha={np.mean(cal_alphas):.5f}): F1={cal_sc[0]:.5f} | 3F={np.mean(cal_sc[:3]):.5f} | 5F={cal_5f:.5f} -> {'KEEP' if use_cal else 'SKIP'}")
    final_oofs = [np.clip(best_oofs[k] * cal_alphas[k], 0.0, None) for k in range(5)] if use_cal else best_oofs

    final_scores = [compute_rmsle(y_sales[k], np.expm1(final_oofs[k])) for k in range(5)]
    print("\n" + "=" * 100)
    print(f"FINAL V6 LOFO ENSEMBLE: F1={final_scores[0]:.5f} | 3F={np.mean(final_scores[:3]):.5f} | 5F={np.mean(final_scores):.5f} +/- {np.std(final_scores):.5f}")
    print("=" * 100)

    # Fit final full-5-fold weights for the selected pool + prune tiny weights (< 0.005)
    X_all = np.vstack(sel_fm)
    y_all = np.concatenate(y_logs)
    M = len(sel_names)
    p_mode = winner["param"].get("prior", "zero")
    wp_all = np.zeros(M) if p_mode == "zero" else np.full(M, 1.0 / M)

    method = winner["method"]
    lam_g0 = winner["param"].get("lam", winner["param"].get("lam_glob", 0.0))
    w_global = fit_simplex_l2(X_all, y_all, lam=lam_g0, w_prior=wp_all)
    group_weights_raw = None

    if method.startswith("M2_Horizon"):
        h_all = np.concatenate(_horizon_groups(keys_list))
        lg = winner["param"]["lam_g"]
        group_weights_raw = {}
        for gid, glbl in [(0, "W1_d1_7"), (1, "W2_d8_14"), (2, "W3_d15_16")]:
            wg = fit_simplex_l2(X_all[h_all == gid], y_all[h_all == gid], lam=lg, w_prior=w_global)
            group_weights_raw[glbl] = {n: float(w) for n, w in zip(sel_names, wg)}
    elif method == "M3_Regime_Grouped":
        tr_16 = raw_train[raw_train["date"] >= pd.Timestamp("2016-01-01")]
        zr = tr_16.groupby("family")["sales"].apply(lambda s: (s == 0).mean())
        interm_fams = sorted(zr[zr > 0.08].index.tolist())
        r_all = np.concatenate([kdf["family"].isin(set(interm_fams)).to_numpy() for kdf in keys_list])
        lg = winner["param"]["lam_g"]
        group_weights_raw = {
            "continuous": {n: float(w) for n, w in zip(sel_names, fit_simplex_l2(X_all[~r_all], y_all[~r_all], lam=lg, w_prior=w_global))},
            "intermittent": {n: float(w) for n, w in zip(sel_names, fit_simplex_l2(X_all[r_all], y_all[r_all], lam=lg, w_prior=w_global))},
        }
    elif method == "M5_Horizon_x_Regime":
        h_all = np.concatenate(_horizon_groups(keys_list))
        tr_16 = raw_train[raw_train["date"] >= pd.Timestamp("2016-01-01")]
        zr = tr_16.groupby("family")["sales"].apply(lambda s: (s == 0).mean())
        interm_fams = sorted(zr[zr > 0.08].index.tolist())
        r_all = np.concatenate([kdf["family"].isin(set(interm_fams)).to_numpy() for kdf in keys_list])
        lh, lhr = winner["param"]["lam_h"], winner["param"]["lam_hr"]
        group_weights_raw = {}
        for gid, glbl in [(0, "W1_d1_7"), (1, "W2_d8_14"), (2, "W3_d15_16")]:
            wh = fit_simplex_l2(X_all[h_all == gid], y_all[h_all == gid], lam=lh, w_prior=w_global)
            for is_int, rlbl in [(False, "cont"), (True, "interm")]:
                m = (h_all == gid) & (r_all == is_int)
                whr = fit_simplex_l2(X_all[m], y_all[m], lam=lhr, w_prior=wh)
                group_weights_raw[f"{glbl}_{rlbl}"] = {n: float(w) for n, w in zip(sel_names, whr)}
    elif method == "M1b_TopK_Sparse":
        keep = np.where(w_global >= winner["param"]["thresh"])[0]
        wk = fit_simplex_l2(X_all[:, keep], y_all, lam=winner["param"]["lam"], w_prior=np.zeros(len(keep)))
        w_global = np.zeros(M, dtype=np.float64)
        w_global[keep] = wk
    elif method == "M4_NonNeg_Ridge":
        mdl = Ridge(alpha=winner["param"]["alpha"], positive=True, fit_intercept=False)
        mdl.fit(X_all, y_all)
        w_global = mdl.coef_

    # Determine active_pillars (max weight >= 0.005 across global or any group) and re-normalize cleanly
    g_raw_dict = {n: float(w) for n, w in zip(sel_names, w_global)}
    max_w_per_pillar = {n: g_raw_dict[n] for n in sel_names}
    if group_weights_raw is not None:
        for gd in group_weights_raw.values():
            for n, w in gd.items():
                if w > max_w_per_pillar[n]:
                    max_w_per_pillar[n] = w

    active_pillars = [n for n in sel_names if max_w_per_pillar[n] >= 0.005]

    def _renorm(d: Dict[str, float]) -> Dict[str, float]:
        sub = {n: float(d.get(n, 0.0)) for n in active_pillars}
        s = sum(sub.values())
        return {n: (v / s if s > 0 else 1.0 / len(active_pillars)) for n, v in sub.items()}

    active_global = _renorm(g_raw_dict)
    active_groups = {gk: _renorm(gd) for gk, gd in group_weights_raw.items()} if group_weights_raw else None

    print(f"\n=== Active Pillars (max_w >= 0.005): {len(active_pillars)} ===")
    for n in sorted(active_pillars, key=lambda x: -active_global[x]):
        print(f"  {n:<28s} | global={active_global[n]:.4f} | max_w={max_w_per_pillar[n]:.4f}")

    # Horizon & Family Breakdown on Final OOF
    pooled_dfs = []
    for k in range(5):
        vs_dt = pd.Timestamp(FOLDS[k][0])
        df_k = keys_list[k].copy()
        df_k["pred_log"] = final_oofs[k]
        df_k["sle"] = (df_k["pred_log"] - df_k["log_sales"]) ** 2
        df_k["h"] = (pd.to_datetime(df_k["date"]) - vs_dt).dt.days + 1
        pooled_dfs.append(df_k)
    vdf = pd.concat(pooled_dfs, ignore_index=True)
    print("\n--- Horizon Day Breakdown (h=1..16) ---")
    print(vdf.groupby("h")["sle"].apply(lambda x: np.sqrt(np.mean(x))).round(5).to_string())
    print("\n--- Top 10 Families by MSE Share ---")
    fb = vdf.groupby("family").agg(
        rmsle=("sle", lambda x: np.sqrt(np.mean(x))),
        mse_share=("sle", lambda x: 100.0 * x.sum() / vdf["sle"].sum()),
        bias=("pred_log", lambda x: np.mean(x) - np.mean(vdf.loc[x.index, "log_sales"])),
    ).sort_values("mse_share", ascending=False)
    print(fb.head(10).round(4).to_string())

    config = {
        "pool_label": pool_label,
        "pillars": sel_names,
        "active_pillars": active_pillars,
        "lofo_winner": method,
        "lofo_param": winner["param"],
        "lofo_folds": final_scores,
        "lofo_mean_3f": float(np.mean(final_scores[:3])),
        "lofo_mean_5f": float(np.mean(final_scores)),
        "lofo_std_5f": float(np.std(final_scores)),
        "mix_beta": best_beta,
        "zero_rule": best_zero_rule,
        "clip_eps": best_eps,
        "alpha_cal": float(np.mean(cal_alphas)) if use_cal else 1.0,
        "global_weights": active_global,
        "max_weight_per_active_pillar": {n: float(max_w_per_pillar[n]) for n in active_pillars},
    }
    if active_groups is not None:
        config["group_weights"] = active_groups
    if "interm_fams" in locals():
        config["intermittent_families"] = interm_fams

    with open(WORK_DIR / "ensemble_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    np.save(WORK_DIR / "oof_ensemble_v6.npy", np.concatenate(final_oofs).astype(np.float32))
    print(f"\n[SAVED] {WORK_DIR / 'ensemble_config.json'}")


if __name__ == "__main__":
    main()
