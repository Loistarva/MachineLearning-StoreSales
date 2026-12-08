"""
Step 3: Train & Cache V10 Breakthrough 5-Fold CV Pillars (Pillar-by-Pillar 4BW_EXACT & 3W_CB)
================================================================================================
Uses Stage-0 Gate verified levers:
  - Pure G_V10_FEATS + Seasonal-Similarity Weighting (hl=240..250, alpha=2.0..2.5, xmas=0.4)
  - k_dow-pure HORIZON_BUCKETS_4BW_EXACT & HORIZON_BUCKETS_3W_CB
  - Stage-1 Smooth Ridge (Global & Per-Family) + Stage-2 GBDT Hurdle-Residual
  - LightGBM Piecewise-Linear Trees (linear_tree=True)

Pillars (Phase 1 -> Early-Stop ROI Check -> Phase 2):
  Phase 1:
    1. P28_XGB_GPU_RidgeResid_4BW_14   (Stage-1 Global Smooth Ridge + XGB CUDA Hurdle-Residual)
    2. P30_LGB_LinearTree_4BW_Seas_14  (LightGBM linear_tree=True)
    3. P25_XGB_GPU_4BW_Seas_14         (XGBoost CUDA Hurdle)
  Phase 2:
    4. P26_LGB_4BW_Seas_14             (LightGBM CPU Hurdle)
    5. P29_LGB_Fam_RidgeResid_4BW_14   (33 Per-Family Stage-1 Ridge + LGB Hurdle-Residual)
    6. P27_CB_GPU_3WPool_Seas_14       (CatBoost GPU Oblivious-Tree Hurdle on 3W_CB)
"""

import argparse
import gc
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cv_utils_v6 import (
    FOLDS,
    OOF_DIR,
    WORK_DIR,
    align_and_save_oof,
    ensure_canonical_fold_keys,
    is_pillar_cached,
    log_pillar_summary,
)
from src.features_v4 import build_clean_train_mask
from src.features_v5_surgical import (
    G_V10_FEATS,
    build_base_panel_v5,
    extract_eval_exact_horizon_v5,
    extract_horizon_features_v5,
    fit_predict_stage1_ridge,
    fit_predict_stage1_ridge_per_family,
    seasonal_exp_decay,
)
from src.train_cv_gpu_pillars_v6 import add_cb_interactions

TMP_V10 = WORK_DIR / "_tmp_v10"
TMP_V10.mkdir(parents=True, exist_ok=True)

# k_dow-pure 4-Bucket Exact Horizon Architecture (~2.0M-3.0M rows per bucket -> fast & fresh!)
HORIZON_BUCKETS_4BW_EXACT: List[Tuple[str, List[int], List[int], int]] = [
    ("W1a", [1, 2], [1, 2], 2),
    ("W1b", [3, 5, 7], [3, 4, 5, 6, 7], 2),
    ("W2", [8, 11, 14], [8, 9, 10, 11, 12, 13, 14], 2),
    ("W3", [15, 16], [15, 16], 2),
]

# Stride-3 3-Week Pooled Exact Horizon Architecture for CatBoost GPU (~2.0M rows per bucket!)
HORIZON_BUCKETS_3W_CB: List[Tuple[str, List[int], List[int], int]] = [
    ("C1", [1, 4, 7], list(range(1, 8)), 3),
    ("C2", [8, 11, 14], list(range(8, 15)), 3),
    ("C3", [15, 16], [15, 16], 2),
]


def _bucket_ckpt_paths(pillar: str, b_name: str, fi: int) -> Tuple[Path, Path]:
    return (
        TMP_V10 / f"{pillar}_{b_name}_f{fi}_keys.pkl",
        TMP_V10 / f"{pillar}_{b_name}_f{fi}_pred.npy",
    )


def _load_bucket(pillar: str, b_name: str, fi: int):
    kp, pp = _bucket_ckpt_paths(pillar, b_name, fi)
    if kp.exists() and pp.exists():
        return pd.read_pickle(kp), np.load(pp)
    return None, None


def _save_bucket(pillar: str, b_name: str, fi: int, va_keys: pd.DataFrame, pred: np.ndarray):
    kp, pp = _bucket_ckpt_paths(pillar, b_name, fi)
    va_keys[["date", "store_nbr", "family"]].to_pickle(kp)
    np.save(pp, pred.astype(np.float32))


def _assemble_pillar_from_buckets(pillar: str, buckets, keys_list: List[pd.DataFrame], elapsed_s: float):
    for fi in range(1, 6):
        k_parts, p_parts = [], []
        for b_name, _, _, _ in buckets:
            vk, pr = _load_bucket(pillar, b_name, fi)
            assert vk is not None and pr is not None, f"Missing bucket {b_name} fold {fi} for {pillar}"
            k_parts.append(vk)
            p_parts.append(pr)
        align_and_save_oof(pillar, fi, pd.concat(k_parts, ignore_index=True), np.concatenate(p_parts), keys_list[fi - 1])
    log_pillar_summary(pillar, keys_list, elapsed_s)


def quick_incremental_lofo_check(keys_list: List[pd.DataFrame]) -> Tuple[float, float]:
    """Checks V6 base vs V6 + all cached V10 pillars via 5-Fold LOFO simplex blend."""
    v6_oof = np.load(WORK_DIR / "oof_ensemble_v6.npy").astype(np.float64)
    y_all = np.log1p(np.concatenate([k["sales"].to_numpy(dtype=np.float64) for k in keys_list]))
    fold_ids = np.concatenate([np.full(len(k), i + 1) for i, k in enumerate(keys_list)])
    f1_m = fold_ids == 1

    v10_pillars = [
        p for p in [
            "P28_XGB_GPU_RidgeResid_4BW_14",
            "P30_LGB_LinearTree_4BW_Seas_14",
            "P25_XGB_GPU_4BW_Seas_14",
            "P26_LGB_4BW_Seas_14",
            "P29_LGB_Fam_RidgeResid_4BW_14",
            "P27_CB_GPU_3WPool_Seas_14",
        ]
        if is_pillar_cached(p)
    ]
    base_5f = float(np.sqrt(np.mean((v6_oof - y_all) ** 2)))
    base_f1 = float(np.sqrt(np.mean((v6_oof[f1_m] - y_all[f1_m]) ** 2)))
    if not v10_pillars:
        return base_5f, base_f1

    mats = [v6_oof]
    names = ["V6"]
    for p in v10_pillars:
        mats.append(np.concatenate([np.load(OOF_DIR / f"{p}_f{i}.npy").astype(np.float64) for i in range(1, 6)]))
        names.append(p)
    M = np.vstack(mats)
    K = M.shape[0]
    oof_blend = np.zeros_like(y_all)
    w_hist = []
    for fi in range(1, 6):
        tr = fold_ids != fi
        va = fold_ids == fi
        Xtr = M[:, tr]
        ytr = y_all[tr]
        w0 = np.zeros(K); w0[0] = 0.4; w0[1:] = 0.6 / max(1, K - 1)
        res = minimize(
            lambda w: float(np.mean((w @ Xtr - ytr) ** 2)) + 1e-4 * float(np.sum(w ** 2)),
            w0, bounds=[(0.0, 1.0)] * K,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            method="SLSQP",
        )
        oof_blend[va] = res.x @ M[:, va]
        w_hist.append(res.x)

    new_5f = float(np.sqrt(np.mean((oof_blend - y_all) ** 2)))
    new_f1 = float(np.sqrt(np.mean((oof_blend[f1_m] - y_all[f1_m]) ** 2)))
    mw = np.mean(w_hist, axis=0)
    w_str = ", ".join(f"{n.split('_')[0]}={w:.3f}" for n, w in zip(names, mw) if w > 0.01)
    print(f"  [INCR LOFO] V6=({base_5f:.5f} | F1={base_f1:.5f}) -> V6+V10=({new_5f:.5f} [{new_5f-base_5f:+.5f}] | F1={new_f1:.5f} [{new_f1-base_f1:+.5f}]) | w=[{w_str}]", flush=True)
    return new_5f, new_f1


def extract_bucket_pool(panel: Dict, train_hs: List[int], stride: int, keep_cols: List[str]) -> pd.DataFrame:
    tr_parts = []
    for h_idx, h_val in enumerate(train_hs):
        tr_h, _, _, _ = extract_horizon_features_v5(
            panel, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm = build_clean_train_mask(tr_h)
        if stride > 1:
            d_ord = (tr_h["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
            cm &= ((d_ord + h_val) % stride == 0)
        tr_parts.append(tr_h.iloc[cm][keep_cols])
        del tr_h
    out = pd.concat(tr_parts, ignore_index=True)
    del tr_parts
    gc.collect()
    return out


def fit_predict_xgb_hurdle_v10(tr_df, va_df, feat_cols, w, seed, r_tr=None, r_va=None):
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    d_va = xgb.DMatrix(va_df[feat_cols], enable_categorical=True)
    p_base = {
        "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
        "subsample": 0.80, "colsample_bytree": 0.60, "min_child_weight": 50,
        "reg_alpha": 1.0, "reg_lambda": 10.0, "max_bin": 256, "verbosity": 0,
    }
    dc = xgb.QuantileDMatrix(tr_df[feat_cols], label=yb, weight=w, enable_categorical=True, max_bin=256)
    mc = xgb.train(dict(p_base, objective="binary:logistic", eval_metric="logloss", max_depth=6, learning_rate=0.05, seed=seed), dc, num_boost_round=360)
    p_pos = mc.predict(d_va).astype(np.float64)
    del dc, mc

    y_tr = tr_df["log_sales"].to_numpy(dtype=np.float32)
    y_fit = y_tr if r_tr is None else (y_tr - r_tr)
    dr = xgb.QuantileDMatrix(tr_df.iloc[pm][feat_cols], label=y_fit[pm], weight=w[pm], enable_categorical=True, max_bin=256)
    mr = xgb.train(dict(p_base, objective="reg:squarederror", eval_metric="rmse", max_depth=8, learning_rate=0.04, seed=seed + 100), dr, num_boost_round=750)
    mu = mr.predict(d_va).astype(np.float64)
    del dr, mr, d_va
    gc.collect()

    if r_va is None:
        return p_pos * np.clip(mu, 0.0, None)
    return p_pos * np.clip(r_va + mu, 0.0, None)


def fit_predict_lgb_hurdle_v10(tr_df, va_df, feat_cols, cat_cols, w, seed):
    cats = [c for c in cat_cols if c in feat_cols]
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    dc = lgb.Dataset(tr_df[feat_cols], label=yb, weight=w, categorical_feature=cats, free_raw_data=True)
    mc = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
            "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80,
            "lambda_l2": 5.0, "random_state": seed, "verbosity": -1, "n_jobs": 16,
        },
        dc, num_boost_round=400,
    )
    p_pos = mc.predict(va_df[feat_cols]).astype(np.float64)
    del dc, mc

    dr = lgb.Dataset(
        tr_df.iloc[pm][feat_cols],
        label=tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm], categorical_feature=cats, free_raw_data=True,
    )
    mr = lgb.train(
        {
            "objective": "regression", "metric": "rmse", "learning_rate": 0.035,
            "num_leaves": 127, "max_depth": 10, "feature_fraction": 0.55,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100,
            "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": seed + 1000, "verbosity": -1, "n_jobs": 16,
        },
        dr, num_boost_round=850,
    )
    mu = np.clip(mr.predict(va_df[feat_cols]).astype(np.float64), 0.0, None)
    del dr, mr
    gc.collect()
    return p_pos * mu


def fit_predict_lgb_linear_tree_v10(tr_df, va_df, feat_cols, cat_cols, w, seed):
    cats = [c for c in cat_cols if c in feat_cols]
    num_c = [c for c in feat_cols if c not in cats]
    X_tr = tr_df[feat_cols].copy()
    X_va = va_df[feat_cols].copy()
    meds = X_tr[num_c].median().fillna(0.0)
    X_tr[num_c] = X_tr[num_c].fillna(meds)
    X_va[num_c] = X_va[num_c].fillna(meds)

    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    dc = lgb.Dataset(X_tr, label=yb, weight=w, categorical_feature=cats, free_raw_data=True)
    mc = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
            "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80,
            "lambda_l2": 5.0, "random_state": seed, "verbosity": -1, "n_jobs": 16,
        },
        dc, num_boost_round=350,
    )
    p_pos = mc.predict(X_va).astype(np.float64)
    del dc, mc

    dr = lgb.Dataset(
        X_tr.iloc[pm],
        label=tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm], categorical_feature=cats, free_raw_data=True,
    )
    mr = lgb.train(
        {
            "objective": "regression", "metric": "rmse", "linear_tree": True, "linear_lambda": 1.0,
            "learning_rate": 0.04, "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.60,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 200,
            "lambda_l2": 10.0, "random_state": seed + 1000, "verbosity": -1, "n_jobs": 16,
        },
        dr, num_boost_round=600,
    )
    mu = np.clip(mr.predict(X_va).astype(np.float64), 0.0, None)
    del X_tr, X_va, dr, mr
    gc.collect()
    return p_pos * mu


def fit_predict_lgb_fam_ridgeresid_v10(tr_df, va_df, feat_cols, cat_cols, w, seed):
    r_tr, r_va = fit_predict_stage1_ridge_per_family(tr_df, va_df, w, alpha=40.0)
    fam_feats = [c for c in feat_cols if c != "family"]
    fam_cats = [c for c in cat_cols if c != "family" and c in fam_feats]
    tr_fam = tr_df["family"].astype(str).to_numpy()
    va_fam = va_df["family"].astype(str).to_numpy()
    yb_all = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    y_res_all = tr_df["log_sales"].to_numpy(dtype=np.float32) - r_tr

    out = np.zeros(len(va_df), dtype=np.float64)
    for fam in sorted(np.unique(tr_fam)):
        m_tr = tr_fam == fam
        m_va = va_fam == fam
        if not m_va.any():
            continue
        yb = yb_all[m_tr]
        pr = float(np.mean(yb))
        if pr < 1e-4:
            continue
        w_f = w[m_tr]
        tr_sub = tr_df.iloc[m_tr]
        va_sub = va_df.iloc[m_va]
        r_va_f = r_va[m_va]

        if pr > 0.995:
            p_pos = np.ones(len(va_sub), dtype=np.float64)
        else:
            dc = lgb.Dataset(tr_sub[fam_feats], label=yb, weight=w_f, categorical_feature=fam_cats, free_raw_data=True)
            mc = lgb.train(
                {
                    "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.04,
                    "num_leaves": 31, "max_depth": 7, "feature_fraction": 0.65,
                    "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 35,
                    "lambda_l2": 5.0, "random_state": seed, "verbosity": -1, "n_jobs": 16,
                },
                dc, num_boost_round=300,
            )
            p_pos = mc.predict(va_sub[fam_feats]).astype(np.float64)
            del dc, mc

        pm = yb > 0.5
        dr = lgb.Dataset(
            tr_sub.iloc[pm][fam_feats], label=y_res_all[m_tr][pm],
            weight=w_f[pm], categorical_feature=fam_cats, free_raw_data=True,
        )
        mr = lgb.train(
            {
                "objective": "regression", "metric": "rmse", "learning_rate": 0.035,
                "num_leaves": 47, "max_depth": 8, "feature_fraction": 0.65,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 40,
                "lambda_l1": 0.5, "lambda_l2": 8.0, "random_state": seed + 500, "verbosity": -1, "n_jobs": 16,
            },
            dr, num_boost_round=550,
        )
        delta_hat = mr.predict(va_sub[fam_feats]).astype(np.float64)
        out[m_va] = p_pos * np.clip(r_va_f + delta_hat, 0.0, None)
        del dr, mr
    gc.collect()
    return out


def fit_predict_cb_gpu_hurdle_v10(tr_df, va_df, feat_cols, cb_cats, w, seed):
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.int32)
    pm = yb == 1
    pool_va = Pool(va_df[feat_cols], cat_features=cb_cats)

    pool_clf = Pool(tr_df[feat_cols], label=yb, cat_features=cb_cats, weight=w)
    clf = CatBoostClassifier(
        iterations=600, learning_rate=0.055, depth=8, l2_leaf_reg=8.0,
        border_count=128, max_ctr_complexity=2, task_type="GPU", gpu_ram_part=0.70,
        random_seed=seed, verbose=False,
    )
    clf.fit(pool_clf)
    p_pos = clf.predict_proba(pool_va)[:, 1].astype(np.float64)
    del pool_clf, clf
    gc.collect()

    pool_reg = Pool(
        tr_df.iloc[pm][feat_cols],
        label=tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        cat_features=cb_cats, weight=w[pm],
    )
    reg = CatBoostRegressor(
        iterations=1200, learning_rate=0.05, depth=8, l2_leaf_reg=8.0,
        loss_function="RMSE", border_count=128, max_ctr_complexity=2,
        task_type="GPU", gpu_ram_part=0.70, random_seed=seed + 100, verbose=False,
    )
    reg.fit(pool_reg)
    mu = np.clip(reg.predict(pool_va).astype(np.float64), 0.0, None)
    del pool_reg, pool_va, reg
    gc.collect()
    return p_pos * mu


def run_single_pillar(
    pillar: str,
    buckets: List[Tuple[str, List[int], List[int], int]],
    panel: Dict,
    va_exacts: List[pd.DataFrame],
    keys_list: List[pd.DataFrame],
    fc_h: List[str],
    keep_cols: List[str],
    cc: List[str],
):
    if is_pillar_cached(pillar):
        print(f"[SKIP] {pillar} already cached in work_v6/oof/.", flush=True)
        return

    print(f"\n==================== TRAINING {pillar} ====================", flush=True)
    t_pil = time.time()
    is_cb = pillar.startswith("P27_CB")
    cb_cats = ["store_nbr", "family", "city", "state", "type", "cluster", "store_family", "fam_dow"]
    fc_cb = fc_h + ["store_family", "fam_dow"]

    for b_name, train_hs, eval_ds, stride in buckets:
        if all(_bucket_ckpt_paths(pillar, b_name, fi)[1].exists() for fi in range(1, 6)):
            print(f"  [{pillar} {b_name}] already checkpointed, skipping.", flush=True)
            continue

        tb = time.time()
        tr_pool = extract_bucket_pool(panel, train_hs, stride, keep_cols)
        if is_cb:
            tr_pool = add_cb_interactions(tr_pool)
            for c_n in cb_cats:
                tr_pool[c_n] = tr_pool[c_n].astype(str)
        print(f"  [{pillar} {b_name}] hs={train_hs} stride={stride} rows={len(tr_pool):,} (ext {time.time()-tb:.1f}s)", flush=True)

        for fi, (vs, ve) in enumerate(FOLDS, 1):
            if _bucket_ckpt_paths(pillar, b_name, fi)[1].exists():
                continue
            tf = time.time()
            vs_dt = pd.Timestamp(vs)
            tdoy = (vs_dt + pd.Timedelta(days=8)).dayofyear
            va_sub = va_exacts[fi - 1][va_exacts[fi - 1]["d_off"].isin(eval_ds)].copy()
            tr_f = tr_pool[tr_pool["date"] < vs_dt]

            hl = 250.0 if pillar == "P26_LGB_4BW_Seas_14" else 240.0
            alpha = 2.5 if pillar == "P26_LGB_4BW_Seas_14" else 2.0
            w = seasonal_exp_decay(tr_f["date"], tdoy, halflife=hl, alpha=alpha, xmas_down=0.4)

            if pillar == "P28_XGB_GPU_RidgeResid_4BW_14":
                r_tr, r_va = fit_predict_stage1_ridge(tr_f, va_sub, w, alpha=150.0)
                pr = fit_predict_xgb_hurdle_v10(tr_f, va_sub, fc_h, w, seed=1028 + fi * 10, r_tr=r_tr, r_va=r_va)
            elif pillar == "P30_LGB_LinearTree_4BW_Seas_14":
                pr = fit_predict_lgb_linear_tree_v10(tr_f, va_sub, fc_h, cc, w, seed=1030 + fi * 10)
            elif pillar == "P25_XGB_GPU_4BW_Seas_14":
                pr = fit_predict_xgb_hurdle_v10(tr_f, va_sub, fc_h, w, seed=1025 + fi * 10)
            elif pillar == "P26_LGB_4BW_Seas_14":
                pr = fit_predict_lgb_hurdle_v10(tr_f, va_sub, fc_h, cc, w, seed=1026 + fi * 10)
            elif pillar == "P29_LGB_Fam_RidgeResid_4BW_14":
                pr = fit_predict_lgb_fam_ridgeresid_v10(tr_f, va_sub, fc_h, cc, w, seed=1029 + fi * 10)
            elif pillar == "P27_CB_GPU_3WPool_Seas_14":
                va_cb = add_cb_interactions(va_sub)
                for c_n in cb_cats:
                    va_cb[c_n] = va_cb[c_n].astype(str)
                pr = fit_predict_cb_gpu_hurdle_v10(tr_f, va_cb, fc_cb, cb_cats, w, seed=1027 + fi * 10)
            else:
                raise ValueError(f"Unknown pillar: {pillar}")

            _save_bucket(pillar, b_name, fi, va_sub, pr)
            print(f"    {b_name} f{fi} done ({time.time()-tf:.1f}s)", flush=True)

        del tr_pool
        gc.collect()

    _assemble_pillar_from_buckets(pillar, buckets, keys_list, time.time() - t_pil)
    quick_incremental_lofo_check(keys_list)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", default="all", choices=["phase1", "phase2", "all"])
    args = parser.parse_args()

    t_start = time.time()
    keys_list = ensure_canonical_fold_keys("data")
    panel = build_base_panel_v5("data", promo_mode="raw")
    cc = panel["cat_cols"]
    fc_h = list(G_V10_FEATS) + ["horizon"]
    keep_cols = list(dict.fromkeys(fc_h + ["date", "sales", "log_sales"]))

    print("\n>>> Pre-extracting exact-horizon validation windows (5 folds)...", flush=True)
    va_exacts = []
    for vs, ve in FOLDS:
        vs_dt = pd.Timestamp(vs)
        vx, _ = extract_eval_exact_horizon_v5(panel, vs, ve, val_end_date=ve)
        vx["d_off"] = (vx["date"] - vs_dt).dt.days + 1
        va_exacts.append(vx)

    phase1 = [
        ("P28_XGB_GPU_RidgeResid_4BW_14", HORIZON_BUCKETS_4BW_EXACT),
        ("P30_LGB_LinearTree_4BW_Seas_14", HORIZON_BUCKETS_4BW_EXACT),
        ("P25_XGB_GPU_4BW_Seas_14", HORIZON_BUCKETS_4BW_EXACT),
    ]
    phase2 = [
        ("P26_LGB_4BW_Seas_14", HORIZON_BUCKETS_4BW_EXACT),
        ("P29_LGB_Fam_RidgeResid_4BW_14", HORIZON_BUCKETS_4BW_EXACT),
        ("P27_CB_GPU_3WPool_Seas_14", HORIZON_BUCKETS_3W_CB),
    ]

    if args.group in ("phase1", "all"):
        for pname, bkts in phase1:
            run_single_pillar(pname, bkts, panel, va_exacts, keys_list, fc_h, keep_cols, cc)

    if args.group in ("phase2", "all"):
        for pname, bkts in phase2:
            run_single_pillar(pname, bkts, panel, va_exacts, keys_list, fc_h, keep_cols, cc)

    print(f"\n=== GROUP '{args.group}' COMPLETE in {(time.time()-t_start)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
