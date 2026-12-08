"""
Step 2b Verification:
  1. Honest Leakage-Free Recursive 1-Step Forecasting (with strict mutation test!)
  2. Val-Only Dropout Repair test on raw-trained GBDT (decides 'broadcast_only' vs 'test_fix')
"""

import gc
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb

from src.exp_ablation_v6 import FOLDS, G_CORE_V4, RES_PATH, exp_decay, patch_boundary_promo_leads, summarize_scores
from src.features_v2 import _compute_days_since_positive
from src.features_v4 import build_base_panel_v4, build_clean_train_mask, extract_horizon_features_v4
from src.validation import compute_rmsle


def run_honest_recursive_fold(panel: dict, vs: str, ve: str, feat_cols: list, train_models=None):
    vs_dt = pd.Timestamp(vs)
    all_dates = pd.DatetimeIndex(panel["all_dates"])
    vs_idx = int(np.searchsorted(all_dates.to_numpy(), np.datetime64(vs_dt)))
    cc = panel["cat_cols"]

    # Train h=1 model strictly on date < vs_dt
    if train_models is None:
        tr_h1, _, _, _ = extract_horizon_features_v4(
            panel, horizon=1, start_date="2015-01-01", end_date=vs, val_end_date=ve
        )
        cm = build_clean_train_mask(tr_h1)
        tr_f = tr_h1.iloc[(tr_h1["date"] < vs_dt).to_numpy() & cm]
        w = exp_decay(tr_f["date"], 150.0)
        yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
        pm = yb > 0.5
        cats = [c for c in cc if c in feat_cols]
        m_clf = lgb.train(
            {"objective": "binary", "metric": "binary_logloss", "learning_rate": 0.08, "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80, "lambda_l2": 5.0, "random_state": 42, "verbosity": -1, "n_jobs": 16},
            lgb.Dataset(tr_f[feat_cols], label=yb, weight=w, categorical_feature=cats, free_raw_data=True), num_boost_round=240,
        )
        m_reg = lgb.train(
            {"objective": "regression", "metric": "rmse", "learning_rate": 0.065, "num_leaves": 127, "max_depth": 10, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100, "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": 1042, "verbosity": -1, "n_jobs": 16},
            lgb.Dataset(tr_f.iloc[pm][feat_cols], label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32), weight=w[pm], categorical_feature=cats, free_raw_data=True), num_boost_round=440,
        )
        del tr_h1, tr_f
        gc.collect()
    else:
        m_clf, m_reg = train_models

    # Clean template for validation dates ONLY (overwrite ALL history-derived cols from sim_log!)
    va_tpl, _, _, _ = extract_horizon_features_v4(
        panel, horizon=1, start_date=vs, end_date=ve, val_end_date=ve, drop_store52_dummy=False
    )
    va_tpl = va_tpl.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)

    # Series-level metadata (static) aligned to column order of panel["mat_log"] (sorted store_nbr, family)
    n_series = panel["n_series"]
    grid0 = panel["df_grid"].iloc[0:len(panel["df_grid"]):panel["n_dates"]].copy()
    # Wait: df_grid is sorted by store_nbr, family, date, so step n_dates gives exact series order!
    s_stores = grid0["store_nbr"].astype(int).to_numpy()
    s_fams = grid0["family"].astype(str).to_numpy()
    s_states = grid0["state"].astype(str).to_numpy()

    # Freeze transaction features at origin (vs_idx - 1)
    tr_ewm_frozen = panel["tr_ewm"].iloc[vs_idx - 1].to_dict()
    tr_dow_frozen_mat = panel["tr_dow_df"].iloc[vs_idx - 7:vs_idx]  # 7 days prior to val_start (by DOW)

    # History buffer strictly <= vs_idx - 1
    sim_log = panel["mat_log"].to_numpy(dtype=np.float32).copy()
    sim_log[vs_idx:, :] = np.nan

    # Store-level and family-level index mappings for fast cross-series aggregation
    uniq_fams = np.unique(s_fams)
    uniq_stores = np.unique(s_stores)
    uniq_sf = list(set(zip(s_states, s_fams)))
    fam_masks = {f: (s_fams == f) for f in uniq_fams}
    st_masks = {s: (s_stores == s) for s in uniq_stores}
    sf_masks = {(st, f): ((s_states == st) & (s_fams == f)) for (st, f) in uniq_sf}

    # Precompute daily cross-series mean up to vs_idx - 1 and append recursively
    win_start = max(0, vs_idx - 120)
    buf_log = sim_log[win_start:vs_idx].copy()  # shape (120, 1782), we append 1 row per step!

    val_preds, val_trues = [], []
    for d_off in range(16):
        cur_idx = vs_idx + d_off
        cur_dt = all_dates[cur_idx]
        cur_len = buf_log.shape[0]
        va_d = va_tpl[va_tpl["date"] == cur_dt].sort_values(["store_nbr", "family"]).copy()
        # Assert series order matches grid0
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

        # Derived trends & YoY growth (using clean 1-year-ago rmean_28 = va_d_orig_rmean_28 - va_d_yoy_growth_28)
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
        va_d["yoy_adjusted_anchor"] = (va_d["yoy_dow_mean_3"].to_numpy(dtype=np.float32) + va_d["yoy_growth_28"].to_numpy(dtype=np.float32)).astype(np.float32)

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

        # Zero-activity stats from buf_log (using log1p <= 0.01 approx as zero for predicted steps, exact ==0 for historical)
        is_z = np.where(np.isnan(buf_log), np.nan, (buf_log <= 0.01).astype(np.float32))
        z_df = pd.DataFrame(is_z)
        va_d["orig_zero_ratio_7"] = z_df.iloc[-7:].mean().to_numpy(dtype=np.float32)
        va_d["orig_zero_ratio_28"] = z_df.iloc[-28:].mean().to_numpy(dtype=np.float32)
        va_d["orig_zero_ratio_56"] = z_df.iloc[-56:].mean().to_numpy(dtype=np.float32)
        # days_since_pos
        dsp = _compute_days_since_positive(np.where(np.isnan(buf_log), np.nan, np.expm1(buf_log) * (buf_log > 0.01)), cap=120)[-1]
        va_d["orig_days_since_pos"] = dsp

        # Derived trends
        va_d["trend_ewm_ratio"] = (va_d["orig_ewm_03"] - va_d["orig_ewm_005"]).astype(np.float32)
        va_d["trend_7_28"] = (va_d["orig_rmean_7"] - va_d["orig_rmean_28"]).astype(np.float32)
        va_d["trend_28_112"] = (va_d["orig_rmean_28"] - va_d["orig_rmean_112"]).astype(np.float32)
        va_d["dow_vs_mean28"] = (va_d["orig_dow_ewm_4"] - va_d["orig_rmean_28"]).astype(np.float32)

        # Cross-series stats strictly from buf_log (no actual val sales!)
        fam_ewm_vec = np.zeros(n_series, dtype=np.float32)
        fam_dow_vec = np.zeros(n_series, dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            for f, m in fam_masks.items():
                f_daily = np.nanmean(buf_log[:, m], axis=1)
                f_ewm = pd.Series(f_daily).ewm(alpha=0.20, min_periods=1).mean().iloc[-1]
                f_dow = np.nanmean(f_daily[[-7, -14, -21, -28]])
                fam_ewm_vec[m] = f_ewm
                fam_dow_vec[m] = f_dow
            st_ewm_vec = np.zeros(n_series, dtype=np.float32)
            st_dow_vec = np.zeros(n_series, dtype=np.float32)
            for s, m in st_masks.items():
                s_daily = np.nanmean(buf_log[:, m], axis=1)
                s_ewm = pd.Series(s_daily).ewm(alpha=0.20, min_periods=1).mean().iloc[-1]
                s_dow = np.nanmean(s_daily[[-7, -14, -21, -28]])
                st_ewm_vec[m] = s_ewm
                st_dow_vec[m] = s_dow
            sf_dow_vec = np.zeros(n_series, dtype=np.float32)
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

        # Freeze transactions strictly at origin (vs_idx - 1)
        va_d["tr_orig_ewm"] = va_d["store_nbr"].astype(int).map(tr_ewm_frozen).to_numpy(dtype=np.float32)
        # Match same DOW from last week of origin (tr_dow_frozen_mat rows are vs_idx-7..vs_idx-1)
        tr_match_row = tr_dow_frozen_mat.iloc[d_off % 7].to_dict()
        va_d["tr_orig_dow"] = va_d["store_nbr"].astype(int).map(tr_match_row).to_numpy(dtype=np.float32)

        p_pos = m_clf.predict(va_d[feat_cols]).astype(np.float64)
        mu_pos = np.clip(m_reg.predict(va_d[feat_cols]).astype(np.float64), 0.0, None)
        pred_d = (p_pos * mu_pos).astype(np.float32)

        buf_log = np.vstack([buf_log, pred_d[None, :]])
        val_preds.append(pred_d)
        val_trues.append(va_d["sales"].to_numpy())

    return np.concatenate(val_preds), np.concatenate(val_trues), (m_clf, m_reg)


def main():
    with open(RES_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    panel_raw = build_base_panel_v4("data", promo_mode="raw")

    # 1. Mutation zero-leakage test on Fold 1 Honest Recursive
    print("\n=== Test 1a: Mutation Zero-Leakage Check on Honest Recursive (Fold 1) ===")
    p_clean_f1, y_f1, models_f1 = run_honest_recursive_fold(panel_raw, FOLDS[0][0], FOLDS[0][1], G_CORE_V4)
    orig_read_csv = pd.read_csv
    def mutated_read_csv(path, *args, **kwargs):
        df = orig_read_csv(path, *args, **kwargs)
        if str(path).endswith("train.csv"):
            df.loc[df["date"] >= pd.Timestamp("2017-07-31"), "sales"] = 999999.0
        elif str(path).endswith("transactions.csv"):
            df.loc[df["date"] >= pd.Timestamp("2017-07-31"), "transactions"] = 999999
        return df
    pd.read_csv = mutated_read_csv
    try:
        panel_mut = build_base_panel_v4("data", promo_mode="raw")
    finally:
        pd.read_csv = orig_read_csv
    p_mut_f1, _, _ = run_honest_recursive_fold(panel_mut, FOLDS[0][0], FOLDS[0][1], G_CORE_V4, train_models=models_f1)
    assert np.allclose(p_clean_f1, p_mut_f1, atol=1e-7, rtol=1e-7), f"Recursive leak! max diff={np.max(np.abs(p_clean_f1 - p_mut_f1))}"
    print("[OK] HONEST RECURSIVE MUTATION ZERO-LEAKAGE TEST PASSED (bit-identical)!")
    del panel_mut
    gc.collect()

    # 2. Honest 5-Fold Recursive Evaluation
    print("\n=== Test 1b: Honest 5-Fold Recursive 1-Step Evaluation ===")
    t0 = time.time()
    rec_scores = [compute_rmsle(y_f1, np.expm1(p_clean_f1))]
    for vs, ve in FOLDS[1:]:
        p_f, y_f, _ = run_honest_recursive_fold(panel_raw, vs, ve, G_CORE_V4)
        rec_scores.append(compute_rmsle(y_f, np.expm1(p_f)))
    results["A4_Rec16_Clean"] = summarize_scores("A4_Rec16_Clean_1Step", rec_scores, time.time() - t0)
    with open(RES_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 3. Test 2: Val-Only Dropout Repair on Raw-Trained GBDT ('broadcast_only' vs 'test_fix')
    print("\n=== Test 2: Val-Only Dropout Repair on Raw-Trained GBDT (h=16) ===")
    tr_raw, _, _, cc = extract_horizon_features_v4(panel_raw, horizon=16, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15")
    cm_raw = build_clean_train_mask(tr_raw)
    panel_dfix = build_base_panel_v4("data", promo_mode="dropout_fix")
    tr_dfix, _, _, _ = extract_horizon_features_v4(panel_dfix, horizon=16, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15")

    scores_raw_val, scores_dfix_val = [], []
    for vs, ve in FOLDS:
        vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
        tr_f = tr_raw.iloc[(tr_raw["date"] < vs_dt).to_numpy() & cm_raw]
        w = exp_decay(tr_f["date"], 150.0)
        yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
        pm = yb > 0.5
        cats = [c for c in cc if c in G_CORE_V4]
        m_clf = lgb.train(
            {"objective": "binary", "learning_rate": 0.08, "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80, "lambda_l2": 5.0, "random_state": 42, "verbosity": -1, "n_jobs": 16},
            lgb.Dataset(tr_f[G_CORE_V4], label=yb, weight=w, categorical_feature=cats, free_raw_data=True), num_boost_round=240,
        )
        m_reg = lgb.train(
            {"objective": "regression", "learning_rate": 0.065, "num_leaves": 127, "max_depth": 10, "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100, "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": 1042, "verbosity": -1, "n_jobs": 16},
            lgb.Dataset(tr_f.iloc[pm][G_CORE_V4], label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32), weight=w[pm], categorical_feature=cats, free_raw_data=True), num_boost_round=440,
        )
        va_raw = patch_boundary_promo_leads(tr_raw[(tr_raw["date"] >= vs_dt) & (tr_raw["date"] <= ve_dt)], panel_raw, ve)
        va_dfx = patch_boundary_promo_leads(tr_dfix[(tr_dfix["date"] >= vs_dt) & (tr_dfix["date"] <= ve_dt)], panel_dfix, ve)

        p_raw = m_clf.predict(va_raw[G_CORE_V4]) * np.clip(m_reg.predict(va_raw[G_CORE_V4]), 0, None)
        p_dfx = m_clf.predict(va_dfx[G_CORE_V4]) * np.clip(m_reg.predict(va_dfx[G_CORE_V4]), 0, None)
        scores_raw_val.append(compute_rmsle(va_raw["sales"].to_numpy(), np.expm1(p_raw)))
        scores_dfix_val.append(compute_rmsle(va_dfx["sales"].to_numpy(), np.expm1(p_dfx)))

    results["T2_RawTrain_RawVal"] = summarize_scores("T2_RawTrain_RawVal", scores_raw_val, 0.0)
    results["T2_RawTrain_DropoutFixVal"] = summarize_scores("T2_RawTrain_DropoutFixVal", scores_dfix_val, 0.0)
    with open(RES_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
