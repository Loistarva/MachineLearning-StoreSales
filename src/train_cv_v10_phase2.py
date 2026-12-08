"""
Step 3B (Phase 2): Upgrade Remaining Per-Family, Recursive, and CatBoost Slots
=============================================================================
Block A (shared h=1 extraction, Seasonal Recursive):
  1. P31_LGB_Fam_Rec_Seas_14        (33 Per-Family Seasonal 1-Step Recursive LightGBM)
  2. P32_XGB_GPU_Rec_Seas_14        (Global Seasonal 1-Step Recursive XGBoost CUDA)
  3. P33_LGB_LinearTree_Rec_Seas_14 (Global Seasonal 1-Step Recursive LightGBM linear_tree=True)

Block B (shared HORIZON_BUCKETS_4BW_EXACT, Per-Family Extrapolating):
  4. P29_LGB_Fam_RidgeResid_4BW_14  (33 Per-Family Stage-1 Ridge + LGB Hurdle-Residual)
  5. P34_LGB_Fam_LinearTree_4BW_Seas_14 (33 Per-Family LightGBM linear_tree=True)

Block C (HORIZON_BUCKETS_3W_CB, CatBoost GPU depth=7):
  6. P27_CB_GPU_3WPool_Seas_14      (CatBoost GPU Oblivious-Tree Hurdle, depth=7)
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
    fit_predict_stage1_ridge_per_family,
    seasonal_exp_decay,
)
from src.train_cv_gpu_pillars_v6 import add_cb_interactions
from src.train_cv_v6_boost_trees import run_honest_recursive_rollout
from src.train_cv_v10_breakthrough import (
    HORIZON_BUCKETS_3W_CB,
    HORIZON_BUCKETS_4BW_EXACT,
    TMP_V10,
    _assemble_pillar_from_buckets,
    _bucket_ckpt_paths,
    _save_bucket,
    extract_bucket_pool,
    fit_predict_lgb_fam_ridgeresid_v10,
)


def quick_phase2_lofo_check(keys_list: List[pd.DataFrame]):
    """Checks V6 base vs M2_Horizon across V6+V8+all cached V10 pillars."""
    v6_oof = np.load(WORK_DIR / "oof_ensemble_v6.npy").astype(np.float64)
    oof_df = pd.concat([k.assign(fold=i + 1, h=(k["date"] - k["date"].min()).dt.days + 1) for i, k in enumerate(keys_list)], ignore_index=True)
    y_all = np.log1p(oof_df["sales"].to_numpy(dtype=np.float64))
    fold_ids = oof_df["fold"].to_numpy()
    h_all = oof_df["h"].to_numpy()

    candidates = [
        "P01_LGB_Glob_h16_14", "P04_LGB_Fam_h16_14", "P05_LGB_Fam_4BW_14",
        "P11b_CB_GPU_h16_14", "P14b_LGB_Glob_Rec_14", "P14c_LGB_Fam_Rec_14",
        "P19_XGB_GPU_Glob_Rec_14",
        "P25_XGB_GPU_4BW_Seas_14", "P30_LGB_LinearTree_4BW_Seas_14", "P28_XGB_GPU_RidgeResid_4BW_14",
        "P31_LGB_Fam_Rec_Seas_14", "P32_XGB_GPU_Rec_Seas_14", "P33_LGB_LinearTree_Rec_Seas_14",
        "P29_LGB_Fam_RidgeResid_4BW_14", "P34_LGB_Fam_LinearTree_4BW_Seas_14", "P27_CB_GPU_3WPool_Seas_14",
    ]
    active = [p for p in candidates if is_pillar_cached(p)]
    M = np.vstack([np.concatenate([np.load(OOF_DIR / f"{p}_f{i}.npy").astype(np.float64) for i in range(1, 6)]) for p in active])
    K = len(active)
    BUCKETS = [("D1-2", [1, 2]), ("D3-7", [3, 4, 5, 6, 7]), ("D8-14", [8, 9, 10, 11, 12, 13, 14]), ("D15-16", [15, 16])]

    oof_m2 = np.zeros_like(y_all)
    w_hist = []
    for fi in range(1, 6):
        tr = fold_ids != fi
        va = fold_ids == fi
        Xtr, ytr = M[:, tr], y_all[tr]
        htr, hva = h_all[tr], h_all[va]
        u = np.ones(K) / K
        wg = minimize(lambda w: float(np.mean((w @ Xtr - ytr) ** 2)) + 5e-4 * float(np.sum((w - u) ** 2)), u,
                      bounds=[(0, 1)] * K, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1}, method="SLSQP").x
        w_hist.append(wg)
        p_va = np.zeros(va.sum())
        for _, ds in BUCKETS:
            mt, mv = np.isin(htr, ds), np.isin(hva, ds)
            wb = minimize(lambda w: float(np.mean((w @ Xtr[:, mt] - ytr[mt]) ** 2)) + 1e-3 * float(np.sum((w - wg) ** 2)), wg,
                          bounds=[(0, 1)] * K, constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1}, method="SLSQP").x
            p_va[mv] = wb @ M[:, va][:, mv]
        oof_m2[va] = p_va

    b5 = float(np.sqrt(np.mean((v6_oof - y_all) ** 2)))
    b3 = float(np.sqrt(np.mean((v6_oof[fold_ids <= 3] - y_all[fold_ids <= 3]) ** 2)))
    b1 = float(np.sqrt(np.mean((v6_oof[fold_ids == 1] - y_all[fold_ids == 1]) ** 2)))
    n5 = float(np.sqrt(np.mean((oof_m2 - y_all) ** 2)))
    n3 = float(np.sqrt(np.mean((oof_m2[fold_ids <= 3] - y_all[fold_ids <= 3]) ** 2)))
    n1 = float(np.sqrt(np.mean((oof_m2[fold_ids == 1] - y_all[fold_ids == 1]) ** 2)))
    mw = np.mean(w_hist, axis=0)
    top_w = ", ".join(f"{p.split('_')[0]}={w:.3f}" for p, w in sorted(zip(active, mw), key=lambda x: -x[1]) if w >= 0.03)
    print(f"  [M2 LOFO ({K}p)] V6=({b5:.5f}|3F={b3:.5f}|F1={b1:.5f}) -> M2=({n5:.5f}[{n5-b5:+.5f}]|3F={n3:.5f}[{n3-b3:+.5f}]|F1={n1:.5f}[{n1-b1:+.5f}]) | top=[{top_w}]", flush=True)


# =============================================================================
# BLOCK A: RECURSIVE MODEL BUILDERS (h=1, strictly causal during 16d rollout)
# =============================================================================
def fit_lgb_fam_rec_seas_fn(tr_f: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], tdoy: int, seed: int):
    fam_feats = [c for c in feat_cols if c != "family"]
    fam_cats = [c for c in cat_cols if c != "family" and c in fam_feats]
    tr_fam = tr_f["family"].astype(str).to_numpy()
    fam_models = {}

    for fam in sorted(np.unique(tr_fam)):
        m_tr = tr_fam == fam
        tr_sub = tr_f.iloc[m_tr]
        w = seasonal_exp_decay(tr_sub["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4)
        yb = (tr_sub["sales"].to_numpy() > 0).astype(np.float32)
        pr = float(np.mean(yb))
        if pr < 1e-4:
            fam_models[fam] = None
            continue
        pm = yb > 0.5
        tr_pos = tr_sub.iloc[pm]
        d_reg = lgb.Dataset(
            tr_pos[fam_feats], label=tr_pos["log_sales"].to_numpy(dtype=np.float32),
            weight=w[pm], categorical_feature=fam_cats, free_raw_data=True,
        )
        mc = None
        if pr <= 0.995:
            d_clf = lgb.Dataset(tr_sub[fam_feats], label=yb, weight=w, categorical_feature=fam_cats, free_raw_data=True)
            mc = lgb.train(
                {
                    "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.04,
                    "num_leaves": 31, "max_depth": 7, "feature_fraction": 0.65,
                    "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 35,
                    "lambda_l2": 5.0, "random_state": seed, "verbosity": -1, "n_jobs": 16,
                },
                d_clf, num_boost_round=300,
            )
            del d_clf
        mr = lgb.train(
            {
                "objective": "regression", "metric": "rmse", "learning_rate": 0.035,
                "num_leaves": 47, "max_depth": 8, "feature_fraction": 0.65,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 40,
                "lambda_l1": 0.5, "lambda_l2": 8.0, "random_state": seed + 500, "verbosity": -1, "n_jobs": 16,
            },
            d_reg, num_boost_round=550,
        )
        fam_models[fam] = (mc, mr)
        del d_reg

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        va_fam = va_x["family"].astype(str).to_numpy()
        out = np.zeros(len(va_x), dtype=np.float64)
        for fam in np.unique(va_fam):
            pair = fam_models.get(fam)
            if pair is None:
                continue
            mc, mr = pair
            m_va = va_fam == fam
            vx = va_x.iloc[m_va][fam_feats]
            p_pos = 1.0 if mc is None else mc.predict(vx).astype(np.float64)
            mu_pos = np.clip(mr.predict(vx).astype(np.float64), 0.0, None)
            out[m_va] = p_pos * mu_pos
        return out

    return _pred


def fit_xgb_gpu_rec_seas_fn(tr_f: pd.DataFrame, feat_cols: List[str], tdoy: int, seed: int):
    w = seasonal_exp_decay(tr_f["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4)
    yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    p_base = {
        "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
        "subsample": 0.80, "colsample_bytree": 0.60, "min_child_weight": 50,
        "reg_alpha": 1.0, "reg_lambda": 10.0, "max_bin": 256, "verbosity": 0,
    }
    dc = xgb.QuantileDMatrix(tr_f[feat_cols], label=yb, weight=w, enable_categorical=True, max_bin=256)
    mc = xgb.train(dict(p_base, objective="binary:logistic", eval_metric="logloss", max_depth=6, learning_rate=0.05, seed=seed), dc, num_boost_round=360)
    del dc
    dr = xgb.QuantileDMatrix(tr_f.iloc[pm][feat_cols], label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32), weight=w[pm], enable_categorical=True, max_bin=256)
    mr = xgb.train(dict(p_base, objective="reg:squarederror", eval_metric="rmse", max_depth=8, learning_rate=0.04, seed=seed + 100), dr, num_boost_round=750)
    del dr
    gc.collect()

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        dv = xgb.DMatrix(va_x[feat_cols], enable_categorical=True)
        p_pos = mc.predict(dv).astype(np.float64)
        mu = np.clip(mr.predict(dv).astype(np.float64), 0.0, None)
        return p_pos * mu

    return _pred


def fit_lgb_lintree_rec_seas_fn(tr_f: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], tdoy: int, seed: int):
    cats = [c for c in cat_cols if c in feat_cols]
    num_c = [c for c in feat_cols if c not in cats]
    X_tr = tr_f[feat_cols].copy()
    meds = X_tr[num_c].median().fillna(0.0)
    X_tr[num_c] = X_tr[num_c].fillna(meds)

    w = seasonal_exp_decay(tr_f["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4)
    yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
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
    del dc
    dr = lgb.Dataset(
        X_tr.iloc[pm], label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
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
    del X_tr, dr
    gc.collect()

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        vx = va_x[feat_cols].copy()
        vx[num_c] = vx[num_c].fillna(meds)
        p_pos = mc.predict(vx).astype(np.float64)
        mu = np.clip(mr.predict(vx).astype(np.float64), 0.0, None)
        return p_pos * mu

    return _pred


# =============================================================================
# BLOCK B & C: PER-FAMILY LINEAR TREE & CATBOOST GPU DEPTH=7
# =============================================================================
def fit_predict_lgb_fam_lintree_v10(tr_df, va_df, feat_cols, cat_cols, w, seed):
    fam_feats = [c for c in feat_cols if c != "family"]
    fam_cats = [c for c in cat_cols if c != "family" and c in fam_feats]
    num_c = [c for c in fam_feats if c not in fam_cats]
    tr_fam = tr_df["family"].astype(str).to_numpy()
    va_fam = va_df["family"].astype(str).to_numpy()
    yb_all = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    y_all_tr = tr_df["log_sales"].to_numpy(dtype=np.float32)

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
        X_tr_f = tr_df.iloc[m_tr][fam_feats].copy()
        X_va_f = va_df.iloc[m_va][fam_feats].copy()
        meds = X_tr_f[num_c].median().fillna(0.0)
        X_tr_f[num_c] = X_tr_f[num_c].fillna(meds)
        X_va_f[num_c] = X_va_f[num_c].fillna(meds)

        if pr > 0.995:
            p_pos = np.ones(len(X_va_f), dtype=np.float64)
        else:
            dc = lgb.Dataset(X_tr_f, label=yb, weight=w_f, categorical_feature=fam_cats, free_raw_data=True)
            mc = lgb.train(
                {
                    "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.04,
                    "num_leaves": 31, "max_depth": 7, "feature_fraction": 0.65,
                    "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 35,
                    "lambda_l2": 5.0, "random_state": seed, "verbosity": -1, "n_jobs": 16,
                },
                dc, num_boost_round=280,
            )
            p_pos = mc.predict(X_va_f).astype(np.float64)
            del dc, mc

        pm = yb > 0.5
        n_pos = int(pm.sum())
        min_leaf_r = 100 if n_pos >= 1500 else max(15, n_pos // 12)
        dr = lgb.Dataset(
            X_tr_f.iloc[pm], label=y_all_tr[m_tr][pm],
            weight=w_f[pm], categorical_feature=fam_cats, free_raw_data=True,
        )
        mr = lgb.train(
            {
                "objective": "regression", "metric": "rmse", "linear_tree": True, "linear_lambda": 1.0,
                "learning_rate": 0.04, "num_leaves": 31, "max_depth": 7, "feature_fraction": 0.65,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": min_leaf_r,
                "lambda_l2": 10.0, "random_state": seed + 500, "verbosity": -1, "n_jobs": 16,
            },
            dr, num_boost_round=500,
        )
        mu = np.clip(mr.predict(X_va_f).astype(np.float64), 0.0, None)
        out[m_va] = p_pos * mu
        del X_tr_f, X_va_f, dr, mr
    gc.collect()
    return out


def fit_predict_cb_gpu_depth7_v10(tr_df, va_df, feat_cols, cb_cats, w, seed):
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.int32)
    pm = yb == 1
    pool_va = Pool(va_df[feat_cols], cat_features=cb_cats)

    pool_clf = Pool(tr_df[feat_cols], label=yb, cat_features=cb_cats, weight=w)
    clf = CatBoostClassifier(
        iterations=600, learning_rate=0.055, depth=7, l2_leaf_reg=6.0,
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
        iterations=1200, learning_rate=0.055, depth=7, l2_leaf_reg=6.0,
        loss_function="RMSE", border_count=128, max_ctr_complexity=2,
        task_type="GPU", gpu_ram_part=0.70, random_seed=seed + 100, verbose=False,
    )
    reg.fit(pool_reg)
    mu = np.clip(reg.predict(pool_va).astype(np.float64), 0.0, None)
    del pool_reg, pool_va, reg
    gc.collect()
    return p_pos * mu


def run_single_4bw_or_cb_pillar(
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
            w = seasonal_exp_decay(tr_f["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4)

            if pillar == "P29_LGB_Fam_RidgeResid_4BW_14":
                pr = fit_predict_lgb_fam_ridgeresid_v10(tr_f, va_sub, fc_h, cc, w, seed=1029 + fi * 10)
            elif pillar == "P34_LGB_Fam_LinearTree_4BW_Seas_14":
                pr = fit_predict_lgb_fam_lintree_v10(tr_f, va_sub, fc_h, cc, w, seed=1034 + fi * 10)
            elif pillar == "P27_CB_GPU_3WPool_Seas_14":
                va_cb = add_cb_interactions(va_sub)
                for c_n in cb_cats:
                    va_cb[c_n] = va_cb[c_n].astype(str)
                pr = fit_predict_cb_gpu_depth7_v10(tr_f, va_cb, fc_cb, cb_cats, w, seed=1027 + fi * 10)
            else:
                raise ValueError(pillar)

            _save_bucket(pillar, b_name, fi, va_sub, pr)
            print(f"    {b_name} f{fi} done ({time.time()-tf:.1f}s)", flush=True)

        del tr_pool
        gc.collect()

    _assemble_pillar_from_buckets(pillar, buckets, keys_list, time.time() - t_pil)
    quick_phase2_lofo_check(keys_list)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", default="all", choices=["A", "B", "C", "all"])
    args = parser.parse_args()

    t_start = time.time()
    keys_list = ensure_canonical_fold_keys("data")
    panel = build_base_panel_v5("data", promo_mode="raw")
    cc = panel["cat_cols"]
    fc_h = list(G_V10_FEATS) + ["horizon"]
    keep_cols = list(dict.fromkeys(fc_h + ["date", "sales", "log_sales"]))

    # =========================================================================
    # BLOCK A: 3 Seasonal 1-Step Recursive Pillars (shared h=1 extraction!)
    # =========================================================================
    rec_pillars = [
        ("P31_LGB_Fam_Rec_Seas_14", 1031),
        ("P32_XGB_GPU_Rec_Seas_14", 1032),
        ("P33_LGB_LinearTree_Rec_Seas_14", 1033),
    ]
    if args.block in ("A", "all") and any(not is_pillar_cached(p) for p, _ in rec_pillars):
        print("\n>>> Extracting shared h=1 panel (2014-05-01+) for Seasonal Recursive Pillars...", flush=True)
        tr_h1, _, _, _ = extract_horizon_features_v5(
            panel, horizon=1, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm1 = build_clean_train_mask(tr_h1)

        for pname, base_seed in rec_pillars:
            if is_pillar_cached(pname):
                print(f"[SKIP] {pname} already cached.", flush=True)
                continue
            print(f"\n==================== TRAINING {pname} ====================", flush=True)
            t0 = time.time()
            for fi, (vs, ve) in enumerate(FOLDS, 1):
                tf = time.time()
                vs_dt = pd.Timestamp(vs)
                tdoy = (vs_dt + pd.Timedelta(days=8)).dayofyear
                tr_f = tr_h1.iloc[(tr_h1["date"] < vs_dt).to_numpy() & cm1]
                if pname == "P31_LGB_Fam_Rec_Seas_14":
                    pred_fn = fit_lgb_fam_rec_seas_fn(tr_f, G_V10_FEATS, cc, tdoy, base_seed + fi * 10)
                elif pname == "P32_XGB_GPU_Rec_Seas_14":
                    pred_fn = fit_xgb_gpu_rec_seas_fn(tr_f, G_V10_FEATS, tdoy, base_seed + fi * 10)
                else:
                    pred_fn = fit_lgb_lintree_rec_seas_fn(tr_f, G_V10_FEATS, cc, tdoy, base_seed + fi * 10)

                p_rec, va_keys = run_honest_recursive_rollout(panel, vs, ve, G_V10_FEATS, pred_fn)
                f_score = align_and_save_oof(pname, fi, va_keys, p_rec, keys_list[fi - 1])
                print(f"    Fold {fi} ({vs}..{ve}) RMSLE = {f_score:.5f} ({time.time()-tf:.1f}s)", flush=True)
                del pred_fn
                gc.collect()

            summ = log_pillar_summary(pname, keys_list, time.time() - t0)
            assert summ["mean_5f"] <= 0.385, f"Sanity check failed for {pname}: 5F={summ['mean_5f']}"
            quick_phase2_lofo_check(keys_list)

        del tr_h1
        gc.collect()

    # Pre-extract exact-h val windows if running B or C
    if args.block in ("B", "C", "all"):
        print("\n>>> Pre-extracting exact-horizon validation windows (5 folds)...", flush=True)
        va_exacts = []
        for vs, ve in FOLDS:
            vs_dt = pd.Timestamp(vs)
            vx, _ = extract_eval_exact_horizon_v5(panel, vs, ve, val_end_date=ve)
            vx["d_off"] = (vx["date"] - vs_dt).dt.days + 1
            va_exacts.append(vx)

        if args.block in ("B", "all"):
            for pname in ["P29_LGB_Fam_RidgeResid_4BW_14", "P34_LGB_Fam_LinearTree_4BW_Seas_14"]:
                run_single_4bw_or_cb_pillar(pname, HORIZON_BUCKETS_4BW_EXACT, panel, va_exacts, keys_list, fc_h, keep_cols, cc)

        if args.block in ("C", "all"):
            run_single_4bw_or_cb_pillar("P27_CB_GPU_3WPool_Seas_14", HORIZON_BUCKETS_3W_CB, panel, va_exacts, keys_list, fc_h, keep_cols, cc)

    print(f"\n=== PHASE 2 ('{args.block}') COMPLETE in {(time.time()-t_start)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
