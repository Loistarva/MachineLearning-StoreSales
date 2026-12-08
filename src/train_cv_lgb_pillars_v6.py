"""
Step 3A: Train & Cache 10 Diverse LightGBM Pillars on 5-Fold Rolling-Origin CV
==============================================================================
Pillars:
  1. P01_LGB_Glob_h16_14      (Global Hurdle, h=16, 2014-05-01+, hl=180d, 2 seeds)
  2. P02_LGB_3WPool_ExactH_14 (Stride-2 3-Week Pooled Exact-H Hurdle, 2014-05-01+, hl=170d)
  3. P03_LGB_4BW_Aligned_15   (Week-Aligned 4-Bucket h=2,7,14,16, 2015-01-01+, hl=140d)
  4. P04_LGB_Fam_h16_14       (33 Per-Family Hurdle, h=16, 2014-05-01+, hl=200d, 2 seeds)
  5. P05_LGB_Fam_4BW_14       (33 Per-Family Week-Aligned 4-Bucket h=2,7,14,16, 2014-05-01+, hl=180d)
  6. P06_LGB_Fam_ShortHL_16   (33 Per-Family Short-HL Regime-Adaptive, 2016-01-01+, hl=65d, h=7,14,16)
  7. P07_LGB_Hybrid_Resid_15  (Two-Stage Causal Deseasonalized Anchor + Residual GBDT Hurdle, h=7,14,16)
  8. P08a_LGB_DirectMSE_15    (Non-Hurdle Direct MSE on log1p, h=7,14,16, 2015-01-01+)
  9. P08b_LGB_Tweedie_15      (Non-Hurdle Direct Tweedie p=1.35 on sales, h=7,14,16, 2015-01-01+)
 10. P14_LGB_Recursive_16     (Clean Leakage-Free Recursive 1-Step h=1 stepped 16d, 2015-01-01+)
"""

import gc
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb

from src.cv_utils_v6 import (
    FOLDS,
    G_CORE_V4,
    align_and_save_oof,
    ensure_canonical_fold_keys,
    exp_decay,
    is_pillar_cached,
    log_pillar_summary,
    patch_boundary_promo_leads,
)
from src.exp_verify_rec_and_drop import run_honest_recursive_fold
from src.features_v4 import (
    build_base_panel_v4,
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)


def fit_predict_lgb_global_hurdle(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: List[str],
    cat_cols: List[str],
    halflife: float,
    seeds: List[int],
    clf_rounds: int,
    reg_rounds: int,
    lr_clf: float = 0.04,
    lr_reg: float = 0.03,
    num_leaves_reg: int = 127,
) -> np.ndarray:
    w = exp_decay(tr_df["date"], halflife)
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    cats = [c for c in cat_cols if c in feat_cols]

    d_clf = lgb.Dataset(tr_df[feat_cols], label=yb, weight=w, categorical_feature=cats, free_raw_data=False)
    d_reg = lgb.Dataset(
        tr_df.iloc[pm][feat_cols],
        label=tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm],
        categorical_feature=cats,
        free_raw_data=False,
    )

    seed_preds = []
    for sd in seeds:
        m_clf = lgb.train(
            {
                "objective": "binary", "metric": "binary_logloss", "learning_rate": lr_clf,
                "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80,
                "lambda_l2": 5.0, "random_state": sd, "verbosity": -1, "n_jobs": 16,
            },
            d_clf,
            num_boost_round=clf_rounds,
        )
        p_pos = m_clf.predict(va_df[feat_cols]).astype(np.float64)

        m_reg = lgb.train(
            {
                "objective": "regression", "metric": "rmse", "learning_rate": lr_reg,
                "num_leaves": num_leaves_reg, "max_depth": 10, "feature_fraction": 0.55,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100,
                "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": sd + 1000, "verbosity": -1, "n_jobs": 16,
            },
            d_reg,
            num_boost_round=reg_rounds,
        )
        mu_pos = np.clip(m_reg.predict(va_df[feat_cols]).astype(np.float64), 0.0, None)
        seed_preds.append(p_pos * mu_pos)
    del d_clf, d_reg
    return np.mean(seed_preds, axis=0)


def fit_predict_lgb_fam_hurdle(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: List[str],
    cat_cols: List[str],
    halflife: float,
    seeds: List[int],
    clf_rounds: int,
    reg_rounds: int,
) -> np.ndarray:
    fam_feats = [c for c in feat_cols if c != "family"]
    fam_cats = [c for c in cat_cols if c != "family" and c in fam_feats]
    tr_fam = tr_df["family"].astype(str).to_numpy()
    va_fam = va_df["family"].astype(str).to_numpy()

    seed_preds = [np.zeros(len(va_df), dtype=np.float64) for _ in seeds]
    for fam in sorted(np.unique(va_fam)):
        m_tr = tr_fam == fam
        m_va = va_fam == fam
        tr_sub, va_sub = tr_df.iloc[m_tr], va_df.iloc[m_va]
        w = exp_decay(tr_sub["date"], halflife)
        yb = (tr_sub["sales"].to_numpy() > 0).astype(np.float32)
        pr = float(np.mean(yb))
        if pr < 1e-4:
            continue
        pm = yb > 0.5
        tr_pos = tr_sub.iloc[pm]
        d_reg = lgb.Dataset(
            tr_pos[fam_feats], label=tr_pos["log_sales"].to_numpy(dtype=np.float32),
            weight=w[pm], categorical_feature=fam_cats, free_raw_data=False,
        )
        d_clf = None if pr > 0.995 else lgb.Dataset(
            tr_sub[fam_feats], label=yb, weight=w, categorical_feature=fam_cats, free_raw_data=False
        )
        for s_idx, sd in enumerate(seeds):
            if d_clf is None:
                p_pos = np.ones(len(va_sub), dtype=np.float64)
            else:
                m_clf = lgb.train(
                    {
                        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.035,
                        "num_leaves": 31, "max_depth": 7, "feature_fraction": 0.65,
                        "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 35,
                        "lambda_l2": 5.0, "random_state": sd, "verbosity": -1, "n_jobs": 16,
                    },
                    d_clf,
                    num_boost_round=clf_rounds,
                )
                p_pos = m_clf.predict(va_sub[fam_feats]).astype(np.float64)

            m_reg = lgb.train(
                {
                    "objective": "regression", "metric": "rmse", "learning_rate": 0.03,
                    "num_leaves": 47, "max_depth": 8, "feature_fraction": 0.65,
                    "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 40,
                    "lambda_l1": 0.5, "lambda_l2": 8.0, "random_state": sd + 500, "verbosity": -1, "n_jobs": 16,
                },
                d_reg,
                num_boost_round=reg_rounds,
            )
            mu_pos = np.clip(m_reg.predict(va_sub[fam_feats]).astype(np.float64), 0.0, None)
            seed_preds[s_idx][m_va] = p_pos * mu_pos
    return np.mean(seed_preds, axis=0)


def build_causal_anchor(df: pd.DataFrame) -> np.ndarray:
    a1 = df["anchor_deseas"].to_numpy(dtype=np.float32)
    a2 = df["orig_dow_ewm_4"].to_numpy(dtype=np.float32)
    a3 = df["orig_ewm_015"].to_numpy(dtype=np.float32)
    v1, v2 = ~np.isnan(a1), ~np.isnan(a2)
    anc = np.where(v1 & v2, 0.55 * a1 + 0.45 * a2, np.where(v2, a2, np.where(v1, a1, a3)))
    return np.nan_to_num(anc, nan=0.0).astype(np.float32)


def main():
    keys_list = ensure_canonical_fold_keys("data")
    panel = build_base_panel_v4("data", promo_mode="raw")
    cc = panel["cat_cols"]

    # 1. P01_LGB_Glob_h16_14 & P04_LGB_Fam_h16_14 (share 2014-05-01+ h=16 extraction!)
    need_p01 = not is_pillar_cached("P01_LGB_Glob_h16_14")
    need_p04 = not is_pillar_cached("P04_LGB_Fam_h16_14")
    if need_p01 or need_p04:
        tr14, _, _, _ = extract_horizon_features_v4(
            panel, horizon=16, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm14 = build_clean_train_mask(tr14)
        if need_p01:
            t0 = time.time()
            for fi, (vs, ve) in enumerate(FOLDS, 1):
                vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
                tr_f = tr14.iloc[(tr14["date"] < vs_dt).to_numpy() & cm14]
                va_f = patch_boundary_promo_leads(tr14[(tr14["date"] >= vs_dt) & (tr14["date"] <= ve_dt)], panel, ve)
                p = fit_predict_lgb_global_hurdle(tr_f, va_f, G_CORE_V4, cc, 180.0, [42, 1042], 600, 1200, 0.04, 0.03)
                align_and_save_oof("P01_LGB_Glob_h16_14", fi, va_f, p, keys_list[fi - 1])
            log_pillar_summary("P01_LGB_Glob_h16_14", keys_list, time.time() - t0)

        if need_p04:
            t0 = time.time()
            for fi, (vs, ve) in enumerate(FOLDS, 1):
                vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
                tr_f = tr14.iloc[(tr14["date"] < vs_dt).to_numpy() & cm14]
                va_f = patch_boundary_promo_leads(tr14[(tr14["date"] >= vs_dt) & (tr14["date"] <= ve_dt)], panel, ve)
                p = fit_predict_lgb_fam_hurdle(tr_f, va_f, G_CORE_V4, cc, 200.0, [303], 360, 620)
                align_and_save_oof("P04_LGB_Fam_h16_14", fi, va_f, p, keys_list[fi - 1])
            log_pillar_summary("P04_LGB_Fam_h16_14", keys_list, time.time() - t0)
        del tr14
        gc.collect()

    # 2. P02_LGB_3WPool_ExactH_14 (Stride-2 3-Week Pooled Exact-Horizon, 2014-05-01+)
    if not is_pillar_cached("P02_LGB_3WPool_ExactH_14"):
        t0 = time.time()
        fc_h = list(G_CORE_V4) + ["horizon"]
        keep_cols = list(dict.fromkeys(fc_h + ["date", "sales", "log_sales"]))
        week_groups = [
            ([1, 3, 5, 7], list(range(1, 8)), True),
            ([8, 10, 12, 14], list(range(8, 15)), True),
            ([15, 16], [15, 16], False),
        ]
        va_exacts = []
        for vs, ve in FOLDS:
            vs_dt = pd.Timestamp(vs)
            vx, _ = extract_eval_exact_horizon(panel, vs, ve, val_end_date=ve)
            vx["d_off"] = (vx["date"] - vs_dt).dt.days + 1
            va_exacts.append(vx)

        fold_va_parts = [[] for _ in FOLDS]
        fold_p_parts = [[] for _ in FOLDS]
        for train_hs, eval_ds, use_stride2 in week_groups:
            tr_parts = []
            for h_val in train_hs:
                tr_h, _, _, _ = extract_horizon_features_v4(
                    panel, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
                )
                cm = build_clean_train_mask(tr_h)
                if use_stride2:
                    d_ord = (tr_h["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
                    cm &= ((d_ord + h_val) % 2 == 0)
                tr_parts.append(tr_h.iloc[cm][keep_cols])
                del tr_h
            tr_pool_all = pd.concat(tr_parts, ignore_index=True)
            del tr_parts
            gc.collect()

            for fi, (vs, ve) in enumerate(FOLDS):
                vs_dt = pd.Timestamp(vs)
                tr_f = tr_pool_all[tr_pool_all["date"] < vs_dt]
                va_sub = va_exacts[fi][va_exacts[fi]["d_off"].isin(eval_ds)]
                p = fit_predict_lgb_global_hurdle(tr_f, va_sub, fc_h, cc, 170.0, [101], 340, 680, 0.06, 0.045)
                fold_va_parts[fi].append(va_sub[["date", "store_nbr", "family"]])
                fold_p_parts[fi].append(p)
            del tr_pool_all
            gc.collect()

        for fi in range(1, 6):
            va_cat = pd.concat(fold_va_parts[fi - 1], ignore_index=True)
            p_cat = np.concatenate(fold_p_parts[fi - 1])
            align_and_save_oof("P02_LGB_3WPool_ExactH_14", fi, va_cat, p_cat, keys_list[fi - 1])
        log_pillar_summary("P02_LGB_3WPool_ExactH_14", keys_list, time.time() - t0)

    # 3. Bucketed models sharing h in [2, 7, 14, 16]:
    #    P03_LGB_4BW_Aligned_15 (h=2,7,14,16), P05_LGB_Fam_4BW_14 (h=2,7,14,16),
    #    P06_LGB_Fam_ShortHL_16 (h=7,14,16), P07_LGB_Hybrid_Resid_15 (h=7,14,16),
    #    P08a_LGB_DirectMSE_15 (h=7,14,16), P08b_LGB_Tweedie_15 (h=7,14,16)
    bucket_pillars = [
        "P03_LGB_4BW_Aligned_15", "P05_LGB_Fam_4BW_14", "P06_LGB_Fam_ShortHL_16",
        "P07_LGB_Hybrid_Resid_15", "P08a_LGB_DirectMSE_15", "P08b_LGB_Tweedie_15",
    ]
    if any(not is_pillar_cached(p) for p in bucket_pillars):
        timers = {p: 0.0 for p in bucket_pillars}
        res_va = {p: [[] for _ in FOLDS] for p in bucket_pillars}
        res_pr = {p: [[] for _ in FOLDS] for p in bucket_pillars}

        h_specs = [
            (2, [1, 2], None),
            (7, list(range(3, 8)), list(range(1, 8))),
            (14, list(range(8, 15)), list(range(8, 15))),
            (16, [15, 16], [15, 16]),
        ]
        fc_hyb = G_CORE_V4 + ["anchor_deseas", "sf_yoy_364", "cf_orig_dow"]
        for h_val, d_4b, d_3b in h_specs:
            print(f"\n>>> Extracting h={h_val} for bucketed LGB pillars...", flush=True)
            tr_14, _, _, _ = extract_horizon_features_v4(
                panel, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
            )
            cm14 = build_clean_train_mask(tr_14)

            if not is_pillar_cached("P05_LGB_Fam_4BW_14"):
                t0 = time.time()
                for fi, (vs, ve) in enumerate(FOLDS, 1):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_14.iloc[(tr_14["date"] < vs_dt).to_numpy() & cm14]
                    dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_4b]
                    va_f = patch_boundary_promo_leads(tr_14[tr_14["date"].isin(dts)], panel, ve)
                    p = fit_predict_lgb_fam_hurdle(tr_f, va_f, G_CORE_V4, cc, 180.0, [404], 300, 520)
                    res_va["P05_LGB_Fam_4BW_14"][fi - 1].append(va_f[["date", "store_nbr", "family"]])
                    res_pr["P05_LGB_Fam_4BW_14"][fi - 1].append(p)
                timers["P05_LGB_Fam_4BW_14"] += time.time() - t0
                print(f"  [h={h_val}] P05_LGB_Fam_4BW_14 cum={timers['P05_LGB_Fam_4BW_14']:.1f}s", flush=True)

            # Slice to 2015-01-01+ for 2015 pillars
            m15 = (tr_14["date"] >= pd.Timestamp("2015-01-01")).to_numpy()
            tr_15 = tr_14.iloc[m15]
            cm15 = cm14[m15]
            del tr_14
            gc.collect()

            if not is_pillar_cached("P03_LGB_4BW_Aligned_15"):
                t0 = time.time()
                for fi, (vs, ve) in enumerate(FOLDS, 1):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_15.iloc[(tr_15["date"] < vs_dt).to_numpy() & cm15]
                    dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_4b]
                    va_f = patch_boundary_promo_leads(tr_15[tr_15["date"].isin(dts)], panel, ve)
                    p = fit_predict_lgb_global_hurdle(tr_f, va_f, G_CORE_V4, cc, 140.0, [202], 260, 500, 0.07, 0.055)
                    res_va["P03_LGB_4BW_Aligned_15"][fi - 1].append(va_f[["date", "store_nbr", "family"]])
                    res_pr["P03_LGB_4BW_Aligned_15"][fi - 1].append(p)
                timers["P03_LGB_4BW_Aligned_15"] += time.time() - t0
                print(f"  [h={h_val}] P03_LGB_4BW_Aligned_15 cum={timers['P03_LGB_4BW_Aligned_15']:.1f}s", flush=True)

            if not is_pillar_cached("P07_LGB_Hybrid_Resid_15"):
                t0 = time.time()
                for fi, (vs, ve) in enumerate(FOLDS, 1):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_15.iloc[(tr_15["date"] < vs_dt).to_numpy() & cm15]
                    dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_4b]
                    va_f = patch_boundary_promo_leads(tr_15[tr_15["date"].isin(dts)], panel, ve)
                    w = exp_decay(tr_f["date"], 150.0)
                    yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
                    pm = yb > 0.5
                    m_clf = lgb.train(
                        {"objective": "binary", "learning_rate": 0.07, "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80, "lambda_l2": 5.0, "random_state": 606, "verbosity": -1, "n_jobs": 16},
                        lgb.Dataset(tr_f[fc_hyb], label=yb, weight=w, categorical_feature=cc, free_raw_data=True), num_boost_round=260,
                    )
                    p_pos = m_clf.predict(va_f[fc_hyb]).astype(np.float64)
                    anc_tr = build_causal_anchor(tr_f.iloc[pm])
                    anc_va = build_causal_anchor(va_f)
                    y_res = tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32) - anc_tr
                    m_reg = lgb.train(
                        {"objective": "regression", "learning_rate": 0.055, "num_leaves": 95, "max_depth": 9, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100, "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": 1606, "verbosity": -1, "n_jobs": 16},
                        lgb.Dataset(tr_f.iloc[pm][fc_hyb], label=y_res, weight=w[pm], categorical_feature=cc, free_raw_data=True), num_boost_round=520,
                    )
                    mu_pos = np.clip(anc_va + m_reg.predict(va_f[fc_hyb]).astype(np.float64), 0.0, None)
                    res_va["P07_LGB_Hybrid_Resid_15"][fi - 1].append(va_f[["date", "store_nbr", "family"]])
                    res_pr["P07_LGB_Hybrid_Resid_15"][fi - 1].append(p_pos * mu_pos)
                timers["P07_LGB_Hybrid_Resid_15"] += time.time() - t0
                print(f"  [h={h_val}] P07_LGB_Hybrid_Resid_15 cum={timers['P07_LGB_Hybrid_Resid_15']:.1f}s", flush=True)

            if not is_pillar_cached("P08a_LGB_DirectMSE_15"):
                t0 = time.time()
                for fi, (vs, ve) in enumerate(FOLDS, 1):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_15.iloc[(tr_15["date"] < vs_dt).to_numpy() & cm15]
                    dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_4b]
                    va_f = patch_boundary_promo_leads(tr_15[tr_15["date"].isin(dts)], panel, ve)
                    w = exp_decay(tr_f["date"], 140.0)
                    m_mse = lgb.train(
                        {"objective": "regression", "learning_rate": 0.06, "num_leaves": 127, "max_depth": 10, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100, "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": 707, "verbosity": -1, "n_jobs": 16},
                        lgb.Dataset(tr_f[G_CORE_V4], label=tr_f["log_sales"].to_numpy(dtype=np.float32), weight=w, categorical_feature=cc, free_raw_data=True), num_boost_round=520,
                    )
                    p = np.clip(m_mse.predict(va_f[G_CORE_V4]).astype(np.float64), 0.0, None)
                    res_va["P08a_LGB_DirectMSE_15"][fi - 1].append(va_f[["date", "store_nbr", "family"]])
                    res_pr["P08a_LGB_DirectMSE_15"][fi - 1].append(p)
                timers["P08a_LGB_DirectMSE_15"] += time.time() - t0
                print(f"  [h={h_val}] P08a_LGB_DirectMSE_15 cum={timers['P08a_LGB_DirectMSE_15']:.1f}s", flush=True)

            if not is_pillar_cached("P06_LGB_Fam_ShortHL_16"):
                m16 = (tr_15["date"] >= pd.Timestamp("2016-01-01")).to_numpy()
                tr_16 = tr_15.iloc[m16]
                cm16 = cm15[m16]
                t0 = time.time()
                for fi, (vs, ve) in enumerate(FOLDS, 1):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_16.iloc[(tr_16["date"] < vs_dt).to_numpy() & cm16]
                    dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_4b]
                    va_f = patch_boundary_promo_leads(tr_16[tr_16["date"].isin(dts)], panel, ve)
                    p = fit_predict_lgb_fam_hurdle(tr_f, va_f, G_CORE_V4, cc, 65.0, [505], 300, 520)
                    res_va["P06_LGB_Fam_ShortHL_16"][fi - 1].append(va_f[["date", "store_nbr", "family"]])
                    res_pr["P06_LGB_Fam_ShortHL_16"][fi - 1].append(p)
                timers["P06_LGB_Fam_ShortHL_16"] += time.time() - t0
                print(f"  [h={h_val}] P06_LGB_Fam_ShortHL_16 cum={timers['P06_LGB_Fam_ShortHL_16']:.1f}s", flush=True)
                del tr_16

            if d_3b is not None:
                if not is_pillar_cached("P08b_LGB_Tweedie_15"):
                    t0 = time.time()
                    for fi, (vs, ve) in enumerate(FOLDS, 1):
                        vs_dt = pd.Timestamp(vs)
                        tr_f = tr_15.iloc[(tr_15["date"] < vs_dt).to_numpy() & cm15]
                        dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_3b]
                        va_f = patch_boundary_promo_leads(tr_15[tr_15["date"].isin(dts)], panel, ve)
                        w = exp_decay(tr_f["date"], 140.0)
                        m_tw = lgb.train(
                            {"objective": "tweedie", "tweedie_variance_power": 1.35, "learning_rate": 0.06, "num_leaves": 95, "max_depth": 9, "feature_fraction": 0.60, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100, "lambda_l2": 8.0, "random_state": 808, "verbosity": -1, "n_jobs": 16},
                            lgb.Dataset(tr_f[G_CORE_V4], label=tr_f["sales"].to_numpy(dtype=np.float32), weight=w, categorical_feature=cc, free_raw_data=True), num_boost_round=450,
                        )
                        p_sales = np.clip(m_tw.predict(va_f[G_CORE_V4]).astype(np.float64), 0.0, None)
                        res_va["P08b_LGB_Tweedie_15"][fi - 1].append(va_f[["date", "store_nbr", "family"]])
                        res_pr["P08b_LGB_Tweedie_15"][fi - 1].append(np.log1p(p_sales))
                    timers["P08b_LGB_Tweedie_15"] += time.time() - t0
                    print(f"  [h={h_val}] P08b_LGB_Tweedie_15 cum={timers['P08b_LGB_Tweedie_15']:.1f}s", flush=True)

            del tr_15
            gc.collect()

        for pname in bucket_pillars:
            if not is_pillar_cached(pname):
                for fi in range(1, 6):
                    va_cat = pd.concat(res_va[pname][fi - 1], ignore_index=True)
                    p_cat = np.concatenate(res_pr[pname][fi - 1])
                    align_and_save_oof(pname, fi, va_cat, p_cat, keys_list[fi - 1])
                log_pillar_summary(pname, keys_list, timers[pname])

    # 4. P14_LGB_Recursive_16 (Clean Leakage-Free Recursive 1-Step)
    if not is_pillar_cached("P14_LGB_Recursive_16"):
        t0 = time.time()
        tr_h1, _, _, _ = extract_horizon_features_v4(
            panel, horizon=1, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm1 = build_clean_train_mask(tr_h1)
        for fi, (vs, ve) in enumerate(FOLDS, 1):
            vs_dt = pd.Timestamp(vs)
            tr_f = tr_h1.iloc[(tr_h1["date"] < vs_dt).to_numpy() & cm1]
            w = exp_decay(tr_f["date"], 150.0)
            yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
            pm = yb > 0.5
            m_clf = lgb.train(
                {"objective": "binary", "learning_rate": 0.055, "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80, "lambda_l2": 5.0, "random_state": 909, "verbosity": -1, "n_jobs": 16},
                lgb.Dataset(tr_f[G_CORE_V4], label=yb, weight=w, categorical_feature=cc, free_raw_data=True), num_boost_round=380,
            )
            m_reg = lgb.train(
                {"objective": "regression", "learning_rate": 0.045, "num_leaves": 127, "max_depth": 10, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100, "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": 1909, "verbosity": -1, "n_jobs": 16},
                lgb.Dataset(tr_f.iloc[pm][G_CORE_V4], label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32), weight=w[pm], categorical_feature=cc, free_raw_data=True), num_boost_round=700,
            )
            p_rec, _, _ = run_honest_recursive_fold(panel, vs, ve, G_CORE_V4, train_models=(m_clf, m_reg))
            # Build matching date, store_nbr, family order from run_honest_recursive_fold
            val_dates = pd.date_range(vs, ve)
            grid0 = panel["df_grid"].iloc[0:len(panel["df_grid"]):panel["n_dates"]]
            s_stores = grid0["store_nbr"].astype(int).to_numpy()
            s_fams = grid0["family"].astype(str).to_numpy()
            va_keys = pd.DataFrame({
                "date": np.repeat(val_dates.to_numpy(), len(s_stores)),
                "store_nbr": np.tile(s_stores, len(val_dates)),
                "family": np.tile(s_fams, len(val_dates)),
            })
            align_and_save_oof("P14_LGB_Recursive_16", fi, va_keys, p_rec, keys_list[fi - 1])
        log_pillar_summary("P14_LGB_Recursive_16", keys_list, time.time() - t0)


if __name__ == "__main__":
    main()
