"""
Step 3B Boost: Train & Cache 7 High-ROI 2014-05-01+ Diverse Pillars on 5-Fold CV
=================================================================================
Pillars:
  1. P14b_LGB_Glob_Rec_14        (Global 1-Step Recursive, h=1, 2014-05-01+, hl=200d, 2 seeds)
  2. P14c_LGB_Fam_Rec_14         (33 Per-Family 1-Step Recursive, h=1, 2014-05-01+, hl=200d)
  3. P15_XGB_GPU_h16_14          (XGBoost CUDA h=16 Hurdle, 2014-05-01+, hl=190d, 2 seeds)
  4. P11b_CB_GPU_h16_14          (CatBoost GPU Depth=8 h=16 Hurdle, 2014-05-01+, hl=190d, 2 seeds)
  5. P11c_CB_GPU_3WPool_14       (CatBoost GPU Stride-2 3WPool Exact-H, 2014-05-01+, hl=175d)
  6. P16_LGB_Fam_3WPool_14       (33 Per-Family Stride-2 3WPool Exact-H, 2014-05-01+, hl=190d)
  7. P17_LGB_ExtraTrees_3WPool_14(LightGBM ExtraTrees Stride-2 3WPool Exact-H, 2014-05-01+, hl=180d)
"""

import gc
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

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
from src.features_v2 import _compute_days_since_positive
from src.features_v4 import (
    build_base_panel_v4,
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)
from src.train_cv_gpu_pillars_v6 import add_cb_interactions, fit_predict_xgb_hurdle
from src.train_cv_lgb_pillars_v6 import fit_predict_lgb_fam_hurdle, fit_predict_lgb_global_hurdle


def run_honest_recursive_rollout(
    panel: Dict,
    vs: str,
    ve: str,
    feat_cols: List[str],
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Strictly leakage-free 16-day 1-step recursive rollout over [vs, ve] (works on both CV and Test).
    All lag, rolling, EWM, zero-ratio, DOW, YoY growth, and cross-series features are
    recomputed cleanly at each day from history <= vs-1 + model predictions up to t-1.
    """
    vs_dt = pd.Timestamp(vs)
    all_dates = pd.DatetimeIndex(panel["all_dates"])
    vs_idx = int(np.searchsorted(all_dates.to_numpy(), np.datetime64(vs_dt)))

    tr_tpl, te_tpl, _, _ = extract_horizon_features_v4(
        panel, horizon=1, start_date=vs, end_date=ve, val_end_date=ve, drop_store52_dummy=False
    )
    va_tpl = tr_tpl if len(tr_tpl) > 0 else te_tpl
    assert len(va_tpl) == 28512, f"Expected 28512 rollout template rows, got {len(va_tpl)}"
    va_tpl = va_tpl.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)

    n_series = panel["n_series"]
    grid0 = panel["df_grid"].iloc[0:len(panel["df_grid"]):panel["n_dates"]].copy()
    s_stores = grid0["store_nbr"].astype(int).to_numpy()
    s_fams = grid0["family"].astype(str).to_numpy()
    s_states = grid0["state"].astype(str).to_numpy()

    tr_ewm_frozen = panel["tr_ewm"].iloc[vs_idx - 1].to_dict()
    tr_dow_frozen_mat = panel["tr_dow_df"].iloc[vs_idx - 7:vs_idx]

    sim_log = panel["mat_log"].to_numpy(dtype=np.float32).copy()
    sim_log[vs_idx:, :] = np.nan

    uniq_fams = np.unique(s_fams)
    uniq_stores = np.unique(s_stores)
    uniq_sf = list(set(zip(s_states, s_fams)))
    fam_masks = {f: (s_fams == f) for f in uniq_fams}
    st_masks = {s: (s_stores == s) for s in uniq_stores}
    sf_masks = {(st, f): ((s_states == st) & (s_fams == f)) for (st, f) in uniq_sf}

    win_start = max(0, vs_idx - 120)
    buf_log = sim_log[win_start:vs_idx].copy()

    val_preds = []
    val_key_parts = []
    for d_off in range(16):
        cur_idx = vs_idx + d_off
        cur_dt = all_dates[cur_idx]
        va_d = va_tpl[va_tpl["date"] == cur_dt].sort_values(["store_nbr", "family"]).copy()
        assert (va_d["store_nbr"].astype(int).to_numpy() == s_stores).all()
        assert (va_d["family"].astype(str).to_numpy() == s_fams).all()

        win_df = pd.DataFrame(buf_log)
        va_d["lag_h_0"] = buf_log[-1]
        va_d["lag_h_1"] = buf_log[-2]
        va_d["lag_h_2"] = buf_log[-3]
        va_d["lag_h_7"] = buf_log[-8]
        va_d["lag_h_14"] = buf_log[-15]
        va_d["same_dow_lag_1"] = buf_log[-7]
        va_d["same_dow_lag_2"] = buf_log[-14]
        va_d["same_dow_lag_3"] = buf_log[-21]
        va_d["same_dow_lag_4"] = buf_log[-28]

        yoy_rmean_28_prev = (va_d["orig_rmean_28"] - va_d["yoy_growth_28"]).to_numpy(dtype=np.float32)
        va_d["orig_ewm_03"] = win_df.ewm(alpha=0.30, min_periods=1).mean().iloc[-1].to_numpy(dtype=np.float32)
        va_d["orig_ewm_015"] = win_df.ewm(alpha=0.15, min_periods=1).mean().iloc[-1].to_numpy(dtype=np.float32)
        va_d["orig_ewm_005"] = win_df.ewm(alpha=0.05, min_periods=1).mean().iloc[-1].to_numpy(dtype=np.float32)
        va_d["orig_rmean_7"] = win_df.iloc[-7:].mean().to_numpy(dtype=np.float32)
        va_d["orig_rmean_14"] = win_df.iloc[-14:].mean().to_numpy(dtype=np.float32)
        va_d["orig_rmean_28"] = win_df.iloc[-28:].mean().to_numpy(dtype=np.float32)
        va_d["orig_rmean_56"] = win_df.iloc[-56:].mean().to_numpy(dtype=np.float32)
        va_d["orig_rmean_112"] = win_df.iloc[-112:].mean().to_numpy(dtype=np.float32)
        va_d["orig_rmedian_14"] = win_df.iloc[-14:].median().to_numpy(dtype=np.float32)
        va_d["orig_rmedian_28"] = win_df.iloc[-28:].median().to_numpy(dtype=np.float32)
        va_d["orig_rstd_7"] = win_df.iloc[-7:].std().fillna(0.0).to_numpy(dtype=np.float32)
        va_d["orig_rstd_28"] = win_df.iloc[-28:].std().fillna(0.0).to_numpy(dtype=np.float32)
        va_d["orig_rmin_28"] = win_df.iloc[-28:].min().to_numpy(dtype=np.float32)
        va_d["orig_rmax_28"] = win_df.iloc[-28:].max().to_numpy(dtype=np.float32)
        va_d["yoy_growth_28"] = (va_d["orig_rmean_28"].to_numpy(dtype=np.float32) - yoy_rmean_28_prev).astype(np.float32)
        va_d["yoy_adjusted_anchor"] = (
            va_d["yoy_dow_mean_3"].to_numpy(dtype=np.float32) + va_d["yoy_growth_28"].to_numpy(dtype=np.float32)
        ).astype(np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            d4 = np.stack([buf_log[-7 * i] for i in range(1, 5)], axis=0)
            d8 = np.stack([buf_log[-7 * i] for i in range(1, 9)], axis=0)
            va_d["orig_dow_mean_4"] = np.nanmean(d4, axis=0)
            va_d["orig_dow_mean_8"] = np.nanmean(d8, axis=0)
            va_d["orig_dow_median_4"] = np.nanmedian(d4, axis=0)
            va_d["orig_dow_std_4"] = np.nan_to_num(np.nanstd(d4, axis=0), nan=0.0)
            w4 = np.array([0.40, 0.27, 0.18, 0.15], dtype=np.float32)[:, None]
            v4 = ~np.isnan(d4)
            ws = np.sum(np.where(v4, w4, 0.0), axis=0)
            va_d["orig_dow_ewm_4"] = np.where(ws > 0, np.nansum(np.where(v4, d4 * w4, 0.0), axis=0) / ws, np.nan)

        is_z = np.where(np.isnan(buf_log), np.nan, (buf_log <= 0.01).astype(np.float32))
        z_df = pd.DataFrame(is_z)
        va_d["orig_zero_ratio_7"] = z_df.iloc[-7:].mean().to_numpy(dtype=np.float32)
        va_d["orig_zero_ratio_28"] = z_df.iloc[-28:].mean().to_numpy(dtype=np.float32)
        va_d["orig_zero_ratio_56"] = z_df.iloc[-56:].mean().to_numpy(dtype=np.float32)
        dsp = _compute_days_since_positive(
            np.where(np.isnan(buf_log), np.nan, np.expm1(buf_log) * (buf_log > 0.01)), cap=120
        )[-1]
        va_d["orig_days_since_pos"] = dsp

        va_d["trend_ewm_ratio"] = (va_d["orig_ewm_03"] - va_d["orig_ewm_005"]).astype(np.float32)
        va_d["trend_7_28"] = (va_d["orig_rmean_7"] - va_d["orig_rmean_28"]).astype(np.float32)
        va_d["trend_28_112"] = (va_d["orig_rmean_28"] - va_d["orig_rmean_112"]).astype(np.float32)
        va_d["dow_vs_mean28"] = (va_d["orig_dow_ewm_4"] - va_d["orig_rmean_28"]).astype(np.float32)

        fam_ewm_vec = np.zeros(n_series, dtype=np.float32)
        fam_dow_vec = np.zeros(n_series, dtype=np.float32)
        st_ewm_vec = np.zeros(n_series, dtype=np.float32)
        st_dow_vec = np.zeros(n_series, dtype=np.float32)
        sf_dow_vec = np.zeros(n_series, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for f, m in fam_masks.items():
                f_daily = np.nanmean(buf_log[:, m], axis=1)
                fam_ewm_vec[m] = pd.Series(f_daily).ewm(alpha=0.20, min_periods=1).mean().iloc[-1]
                fam_dow_vec[m] = np.nanmean(f_daily[[-7, -14, -21, -28]])
            for s, m in st_masks.items():
                s_daily = np.nanmean(buf_log[:, m], axis=1)
                st_ewm_vec[m] = pd.Series(s_daily).ewm(alpha=0.20, min_periods=1).mean().iloc[-1]
                st_dow_vec[m] = np.nanmean(s_daily[[-7, -14, -21, -28]])
            for sf, m in sf_masks.items():
                sf_daily = np.nanmean(buf_log[:, m], axis=1)
                sf_dow_vec[m] = np.nanmean(sf_daily[[-7, -14, -21, -28]])

        va_d["fam_orig_ewm"] = fam_ewm_vec
        va_d["fam_orig_dow"] = fam_dow_vec
        va_d["st_orig_ewm"] = st_ewm_vec
        va_d["st_orig_dow"] = st_dow_vec
        va_d["sf_orig_dow"] = sf_dow_vec
        va_d["series_vs_fam_dow"] = (va_d["orig_dow_mean_4"] - va_d["fam_orig_dow"]).astype(np.float32)
        va_d["series_vs_sf_dow"] = (va_d["orig_dow_mean_4"] - va_d["sf_orig_dow"]).astype(np.float32)

        va_d["tr_orig_ewm"] = va_d["store_nbr"].astype(int).map(tr_ewm_frozen).to_numpy(dtype=np.float32)
        tr_match_row = tr_dow_frozen_mat.iloc[d_off % 7].to_dict()
        va_d["tr_orig_dow"] = va_d["store_nbr"].astype(int).map(tr_match_row).to_numpy(dtype=np.float32)

        pred_d = np.clip(predict_fn(va_d[feat_cols]), 0.0, None).astype(np.float32)
        buf_log = np.vstack([buf_log, pred_d[None, :]])
        val_preds.append(pred_d)
        val_key_parts.append(va_d[["date", "store_nbr", "family"]])

    return np.concatenate(val_preds), pd.concat(val_key_parts, ignore_index=True)


def fit_lgb_global_rec_models(tr_f: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], halflife: float, seeds: List[int]):
    w = exp_decay(tr_f["date"], halflife)
    yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    cats = [c for c in cat_cols if c in feat_cols]
    d_clf = lgb.Dataset(tr_f[feat_cols], label=yb, weight=w, categorical_feature=cats, free_raw_data=False)
    d_reg = lgb.Dataset(
        tr_f.iloc[pm][feat_cols],
        label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm],
        categorical_feature=cats,
        free_raw_data=False,
    )
    models = []
    for sd in seeds:
        m_clf = lgb.train(
            {
                "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
                "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80,
                "lambda_l2": 5.0, "random_state": sd, "verbosity": -1, "n_jobs": 16,
            },
            d_clf,
            num_boost_round=420,
        )
        m_reg = lgb.train(
            {
                "objective": "regression", "metric": "rmse", "learning_rate": 0.04,
                "num_leaves": 127, "max_depth": 10, "feature_fraction": 0.55,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100,
                "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": sd + 1000, "verbosity": -1, "n_jobs": 16,
            },
            d_reg,
            num_boost_round=800,
        )
        models.append((m_clf, m_reg))
    del d_clf, d_reg

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        out = []
        for mc, mr in models:
            p = mc.predict(va_x[feat_cols]).astype(np.float64)
            mu = np.clip(mr.predict(va_x[feat_cols]).astype(np.float64), 0.0, None)
            out.append(p * mu)
        return np.mean(out, axis=0)

    return _pred


def fit_lgb_fam_rec_models(tr_f: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], halflife: float, seeds: List[int]):
    fam_feats = [c for c in feat_cols if c != "family"]
    fam_cats = [c for c in cat_cols if c != "family" and c in fam_feats]
    tr_fam = tr_f["family"].astype(str).to_numpy()
    fam_models = {}

    for fam in sorted(np.unique(tr_fam)):
        m_tr = tr_fam == fam
        tr_sub = tr_f.iloc[m_tr]
        w = exp_decay(tr_sub["date"], halflife)
        yb = (tr_sub["sales"].to_numpy() > 0).astype(np.float32)
        pr = float(np.mean(yb))
        if pr < 1e-4:
            fam_models[fam] = None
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
        seed_pairs = []
        for sd in seeds:
            if d_clf is None:
                mc = None
            else:
                mc = lgb.train(
                    {
                        "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.04,
                        "num_leaves": 31, "max_depth": 7, "feature_fraction": 0.65,
                        "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 35,
                        "lambda_l2": 5.0, "random_state": sd, "verbosity": -1, "n_jobs": 16,
                    },
                    d_clf,
                    num_boost_round=300,
                )
            mr = lgb.train(
                {
                    "objective": "regression", "metric": "rmse", "learning_rate": 0.035,
                    "num_leaves": 47, "max_depth": 8, "feature_fraction": 0.65,
                    "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 40,
                    "lambda_l1": 0.5, "lambda_l2": 8.0, "random_state": sd + 500, "verbosity": -1, "n_jobs": 16,
                },
                d_reg,
                num_boost_round=550,
            )
            seed_pairs.append((mc, mr))
        fam_models[fam] = seed_pairs
        del d_reg, d_clf

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        va_fam = va_x["family"].astype(str).to_numpy()
        out = np.zeros(len(va_x), dtype=np.float64)
        for fam in np.unique(va_fam):
            pairs = fam_models.get(fam)
            if pairs is None:
                continue
            m_va = va_fam == fam
            vx = va_x.iloc[m_va][fam_feats]
            sp = []
            for mc, mr in pairs:
                p_pos = 1.0 if mc is None else mc.predict(vx).astype(np.float64)
                mu_pos = np.clip(mr.predict(vx).astype(np.float64), 0.0, None)
                sp.append(p_pos * mu_pos)
            out[m_va] = np.mean(sp, axis=0)
        return out

    return _pred


def fit_predict_cb_gpu_hurdle(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: List[str],
    cat_cols: List[str],
    halflife: float,
    seeds: List[int],
    depth: int,
    lr: float,
    clf_iters: int,
    reg_iters: int,
) -> np.ndarray:
    w = exp_decay(tr_df["date"], halflife)
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.int32)
    pm = yb == 1
    pool_va = Pool(va_df[feat_cols], cat_features=cat_cols)
    seed_preds = []

    for sd in seeds:
        pool_clf = Pool(tr_df[feat_cols], label=yb, cat_features=cat_cols, weight=w)
        clf = CatBoostClassifier(
            iterations=clf_iters, learning_rate=lr, depth=depth, l2_leaf_reg=6.0,
            border_count=128, max_ctr_complexity=2, task_type="GPU", gpu_ram_part=0.70,
            random_seed=sd, verbose=False,
        )
        clf.fit(pool_clf)
        p_pos = clf.predict_proba(pool_va)[:, 1].astype(np.float64)
        del pool_clf, clf
        gc.collect()

        pool_reg = Pool(
            tr_df.iloc[pm][feat_cols],
            label=tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
            cat_features=cat_cols,
            weight=w[pm],
        )
        reg = CatBoostRegressor(
            iterations=reg_iters, learning_rate=lr, depth=depth, l2_leaf_reg=6.0,
            loss_function="RMSE", border_count=128, max_ctr_complexity=2,
            task_type="GPU", gpu_ram_part=0.70, random_seed=sd + 100, verbose=False,
        )
        reg.fit(pool_reg)
        mu_pos = np.clip(reg.predict(pool_va).astype(np.float64), 0.0, None)
        del pool_reg, reg
        gc.collect()
        seed_preds.append(p_pos * mu_pos)

    del pool_va
    gc.collect()
    return np.mean(seed_preds, axis=0)


def fit_predict_lgb_extratrees_hurdle(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: List[str],
    cat_cols: List[str],
    halflife: float,
    seed: int,
) -> np.ndarray:
    w = exp_decay(tr_df["date"], halflife)
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    cats = [c for c in cat_cols if c in feat_cols]

    m_clf = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
            "num_leaves": 95, "max_depth": 10, "extra_trees": True,
            "feature_fraction": 0.70, "bagging_fraction": 0.80, "bagging_freq": 1,
            "min_data_in_leaf": 60, "lambda_l2": 5.0, "random_state": seed, "verbosity": -1, "n_jobs": 16,
        },
        lgb.Dataset(tr_df[feat_cols], label=yb, weight=w, categorical_feature=cats, free_raw_data=True),
        num_boost_round=450,
    )
    p_pos = m_clf.predict(va_df[feat_cols]).astype(np.float64)

    m_reg = lgb.train(
        {
            "objective": "regression", "metric": "rmse", "learning_rate": 0.04,
            "num_leaves": 159, "max_depth": 12, "extra_trees": True,
            "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1,
            "min_data_in_leaf": 80, "lambda_l1": 1.0, "lambda_l2": 10.0,
            "random_state": seed + 1000, "verbosity": -1, "n_jobs": 16,
        },
        lgb.Dataset(
            tr_df.iloc[pm][feat_cols],
            label=tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
            weight=w[pm],
            categorical_feature=cats,
            free_raw_data=True,
        ),
        num_boost_round=900,
    )
    mu_pos = np.clip(m_reg.predict(va_df[feat_cols]).astype(np.float64), 0.0, None)
    del m_clf, m_reg
    return p_pos * mu_pos


def main():
    keys_list = ensure_canonical_fold_keys("data")
    panel = build_base_panel_v4("data", promo_mode="raw")
    cc = panel["cat_cols"]

    # =========================================================================
    # BLOCK A: P14b_LGB_Glob_Rec_14 & P14c_LGB_Fam_Rec_14 (shared h=1, 2014-05-01+)
    # =========================================================================
    need_p14b = not is_pillar_cached("P14b_LGB_Glob_Rec_14")
    need_p14c = not is_pillar_cached("P14c_LGB_Fam_Rec_14")
    if need_p14b or need_p14c:
        print("\n>>> Extracting h=1 (2014-05-01+) for Recursive Pillars P14b & P14c...", flush=True)
        tr_h1, _, _, _ = extract_horizon_features_v4(
            panel, horizon=1, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm1 = build_clean_train_mask(tr_h1)

        if need_p14b:
            t0 = time.time()
            for fi, (vs, ve) in enumerate(FOLDS, 1):
                vs_dt = pd.Timestamp(vs)
                tr_f = tr_h1.iloc[(tr_h1["date"] < vs_dt).to_numpy() & cm1]
                pred_fn = fit_lgb_global_rec_models(tr_f, G_CORE_V4, cc, 200.0, [909, 1909])
                p_rec, va_keys = run_honest_recursive_rollout(panel, vs, ve, G_CORE_V4, pred_fn)
                align_and_save_oof("P14b_LGB_Glob_Rec_14", fi, va_keys, p_rec, keys_list[fi - 1])
                del pred_fn
                gc.collect()
            log_pillar_summary("P14b_LGB_Glob_Rec_14", keys_list, time.time() - t0)

        if need_p14c:
            t0 = time.time()
            # Mandatory strict mutation zero-leakage gate on Fold 1 for Per-Family Recursive
            vs0, ve0 = FOLDS[0]
            vs0_dt = pd.Timestamp(vs0)
            tr_f0 = tr_h1.iloc[(tr_h1["date"] < vs0_dt).to_numpy() & cm1]
            pred_fn0 = fit_lgb_fam_rec_models(tr_f0, G_CORE_V4, cc, 200.0, [959])
            p_clean0, va_keys0 = run_honest_recursive_rollout(panel, vs0, ve0, G_CORE_V4, pred_fn0)

            orig_read_csv = pd.read_csv
            def mutated_read_csv(path, *args, **kwargs):
                df = orig_read_csv(path, *args, **kwargs)
                if str(path).endswith("train.csv"):
                    df.loc[df["date"] >= vs0_dt, "sales"] = 999999.0
                elif str(path).endswith("transactions.csv"):
                    df.loc[df["date"] >= vs0_dt, "transactions"] = 999999
                return df
            pd.read_csv = mutated_read_csv
            try:
                panel_mut = build_base_panel_v4("data", promo_mode="raw")
            finally:
                pd.read_csv = orig_read_csv
            p_mut0, _ = run_honest_recursive_rollout(panel_mut, vs0, ve0, G_CORE_V4, pred_fn0)
            max_diff = float(np.max(np.abs(p_clean0 - p_mut0)))
            assert np.allclose(p_clean0, p_mut0, atol=1e-7, rtol=1e-7), f"P14c leak! max_diff={max_diff}"
            print(f"[OK] P14c_LGB_Fam_Rec_14 MUTATION ZERO-LEAKAGE TEST PASSED (max_diff={max_diff:.2e})", flush=True)
            del panel_mut, pred_fn0
            gc.collect()

            align_and_save_oof("P14c_LGB_Fam_Rec_14", 1, va_keys0, p_clean0, keys_list[0])
            for fi, (vs, ve) in enumerate(FOLDS[1:], 2):
                vs_dt = pd.Timestamp(vs)
                tr_f = tr_h1.iloc[(tr_h1["date"] < vs_dt).to_numpy() & cm1]
                pred_fn = fit_lgb_fam_rec_models(tr_f, G_CORE_V4, cc, 200.0, [959])
                p_rec, va_keys = run_honest_recursive_rollout(panel, vs, ve, G_CORE_V4, pred_fn)
                align_and_save_oof("P14c_LGB_Fam_Rec_14", fi, va_keys, p_rec, keys_list[fi - 1])
                del pred_fn
                gc.collect()
            log_pillar_summary("P14c_LGB_Fam_Rec_14", keys_list, time.time() - t0)

        del tr_h1
        gc.collect()

    # =========================================================================
    # BLOCK B: P15_XGB_GPU_h16_14 & P11b_CB_GPU_h16_14 (shared h=16, 2014-05-01+)
    # =========================================================================
    need_p15 = not is_pillar_cached("P15_XGB_GPU_h16_14")
    need_p11b = not is_pillar_cached("P11b_CB_GPU_h16_14")
    if need_p15 or need_p11b:
        print("\n>>> Extracting h=16 (2014-05-01+) for P15_XGB_GPU & P11b_CB_GPU...", flush=True)
        tr_h16, _, _, _ = extract_horizon_features_v4(
            panel, horizon=16, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm16 = build_clean_train_mask(tr_h16)

        if need_p15:
            t0 = time.time()
            for fi, (vs, ve) in enumerate(FOLDS, 1):
                vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
                tr_f = tr_h16.iloc[(tr_h16["date"] < vs_dt).to_numpy() & cm16]
                va_f = patch_boundary_promo_leads(tr_h16[(tr_h16["date"] >= vs_dt) & (tr_h16["date"] <= ve_dt)], panel, ve)
                p_s1 = fit_predict_xgb_hurdle(
                    tr_f, va_f, G_CORE_V4, 190.0, 777, 600, 1150,
                    {"learning_rate": 0.04, "max_depth": 7},
                    {"learning_rate": 0.03, "max_depth": 8},
                )
                p_s2 = fit_predict_xgb_hurdle(
                    tr_f, va_f, G_CORE_V4, 190.0, 1777, 600, 1150,
                    {"learning_rate": 0.04, "max_depth": 7},
                    {"learning_rate": 0.03, "max_depth": 8},
                )
                align_and_save_oof("P15_XGB_GPU_h16_14", fi, va_f, 0.5 * (p_s1 + p_s2), keys_list[fi - 1])
            log_pillar_summary("P15_XGB_GPU_h16_14", keys_list, time.time() - t0)

        if need_p11b:
            t0 = time.time()
            fc_cb_base = G_CORE_V4 + ["sf_yoy_364", "cf_orig_dow", "yoy_lag_728"]
            fc_cb = fc_cb_base + ["store_family", "fam_dow"]
            cb_cats = ["store_nbr", "family", "city", "state", "type", "cluster", "store_family", "fam_dow"]
            tr_cb_all = add_cb_interactions(tr_h16[list(dict.fromkeys(fc_cb_base + ["date", "sales", "log_sales"]))])
            for c in cb_cats:
                tr_cb_all[c] = tr_cb_all[c].astype(str)
            del tr_h16
            gc.collect()

            for fi, (vs, ve) in enumerate(FOLDS, 1):
                vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
                tr_f = tr_cb_all.iloc[(tr_cb_all["date"] < vs_dt).to_numpy() & cm16]
                va_f = patch_boundary_promo_leads(tr_cb_all[(tr_cb_all["date"] >= vs_dt) & (tr_cb_all["date"] <= ve_dt)], panel, ve)
                p = fit_predict_cb_gpu_hurdle(
                    tr_f, va_f, fc_cb, cb_cats, 190.0, [42, 1042], depth=8, lr=0.055, clf_iters=850, reg_iters=1350
                )
                align_and_save_oof("P11b_CB_GPU_h16_14", fi, va_f, p, keys_list[fi - 1])
            del tr_cb_all
            gc.collect()
            log_pillar_summary("P11b_CB_GPU_h16_14", keys_list, time.time() - t0)
        else:
            del tr_h16
            gc.collect()

    # =========================================================================
    # BLOCK C: Shared Stride-2 3WPool (2014-05-01+) -> P11c, P16, P17
    # =========================================================================
    pool_pillars = ["P11c_CB_GPU_3WPool_14", "P16_LGB_Fam_3WPool_14", "P17_LGB_ExtraTrees_3WPool_14"]
    if any(not is_pillar_cached(p) for p in pool_pillars):
        print("\n>>> Running Shared Stride-2 3WPool (2014-05-01+) for P11c, P16, P17...", flush=True)
        timers = {p: 0.0 for p in pool_pillars}
        res_va = {p: [[] for _ in FOLDS] for p in pool_pillars}
        res_pr = {p: [[] for _ in FOLDS] for p in pool_pillars}

        fc_h = list(G_CORE_V4) + ["horizon"]
        fc_cb_base = list(G_CORE_V4) + ["sf_yoy_364", "cf_orig_dow", "yoy_lag_728", "horizon"]
        fc_cb = fc_cb_base + ["store_family", "fam_dow"]
        cb_cats = ["store_nbr", "family", "city", "state", "type", "cluster", "store_family", "fam_dow"]
        keep_cols = list(dict.fromkeys(fc_cb_base + ["date", "sales", "log_sales"]))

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

            if not is_pillar_cached("P16_LGB_Fam_3WPool_14"):
                t0 = time.time()
                for fi, (vs, ve) in enumerate(FOLDS):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_pool_all[tr_pool_all["date"] < vs_dt]
                    va_sub = va_exacts[fi][va_exacts[fi]["d_off"].isin(eval_ds)]
                    p = fit_predict_lgb_fam_hurdle(tr_f, va_sub, fc_h, cc, 190.0, [516], 320, 560)
                    res_va["P16_LGB_Fam_3WPool_14"][fi].append(va_sub[["date", "store_nbr", "family"]])
                    res_pr["P16_LGB_Fam_3WPool_14"][fi].append(p)
                timers["P16_LGB_Fam_3WPool_14"] += time.time() - t0
                print(f"  [3WPool {train_hs}] P16_LGB_Fam_3WPool_14 cum={timers['P16_LGB_Fam_3WPool_14']:.1f}s", flush=True)

            if not is_pillar_cached("P17_LGB_ExtraTrees_3WPool_14"):
                t0 = time.time()
                for fi, (vs, ve) in enumerate(FOLDS):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_pool_all[tr_pool_all["date"] < vs_dt]
                    va_sub = va_exacts[fi][va_exacts[fi]["d_off"].isin(eval_ds)]
                    p = fit_predict_lgb_extratrees_hurdle(tr_f, va_sub, fc_h, cc, 180.0, 617)
                    res_va["P17_LGB_ExtraTrees_3WPool_14"][fi].append(va_sub[["date", "store_nbr", "family"]])
                    res_pr["P17_LGB_ExtraTrees_3WPool_14"][fi].append(p)
                timers["P17_LGB_ExtraTrees_3WPool_14"] += time.time() - t0
                print(f"  [3WPool {train_hs}] P17_LGB_ExtraTrees_3WPool_14 cum={timers['P17_LGB_ExtraTrees_3WPool_14']:.1f}s", flush=True)

            if not is_pillar_cached("P11c_CB_GPU_3WPool_14"):
                t0 = time.time()
                tr_cb_pool = add_cb_interactions(tr_pool_all)
                del tr_pool_all
                gc.collect()
                for c in cb_cats:
                    tr_cb_pool[c] = tr_cb_pool[c].astype(str)
                for fi, (vs, ve) in enumerate(FOLDS):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_cb_pool[tr_cb_pool["date"] < vs_dt]
                    va_sub = add_cb_interactions(va_exacts[fi][va_exacts[fi]["d_off"].isin(eval_ds)])
                    for c in cb_cats:
                        va_sub[c] = va_sub[c].astype(str)
                    p = fit_predict_cb_gpu_hurdle(
                        tr_f, va_sub, fc_cb, cb_cats, 175.0, [242], depth=7, lr=0.06, clf_iters=650, reg_iters=1050
                    )
                    res_va["P11c_CB_GPU_3WPool_14"][fi].append(va_sub[["date", "store_nbr", "family"]])
                    res_pr["P11c_CB_GPU_3WPool_14"][fi].append(p)
                del tr_cb_pool
                gc.collect()
                timers["P11c_CB_GPU_3WPool_14"] += time.time() - t0
                print(f"  [3WPool {train_hs}] P11c_CB_GPU_3WPool_14 cum={timers['P11c_CB_GPU_3WPool_14']:.1f}s", flush=True)
            else:
                del tr_pool_all
                gc.collect()

        for pname in pool_pillars:
            if not is_pillar_cached(pname):
                for fi in range(1, 6):
                    va_cat = pd.concat(res_va[pname][fi - 1], ignore_index=True)
                    p_cat = np.concatenate(res_pr[pname][fi - 1])
                    align_and_save_oof(pname, fi, va_cat, p_cat, keys_list[fi - 1])
                log_pillar_summary(pname, keys_list, timers[pname])


if __name__ == "__main__":
    main()
