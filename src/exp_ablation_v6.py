"""
V6 Grandmaster 5-Fold Rolling-Origin Ablation Study & Promo-Corruption Proof
===========================================================================
Evaluates every data fix, feature group, horizon strategy, residual formulation,
and 2017-08-16 broadcast corruption recovery on strictly leakage-free 5-Fold CV.
Saves incremental checkpoints to work_v6/ablation_results.json.
"""

import gc
import json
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

from src.features_v2 import STORE_OPENINGS, build_base_panel, extract_horizon_features
from src.features_v4 import (
    build_base_panel_v4,
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)
from src.validation import compute_rmsle

WORK_DIR = Path("work_v6")
WORK_DIR.mkdir(parents=True, exist_ok=True)
RES_PATH = WORK_DIR / "ablation_results.json"

FOLDS = [
    ("2017-07-31", "2017-08-15"),
    ("2017-07-15", "2017-07-30"),
    ("2017-06-29", "2017-07-14"),
    ("2017-06-13", "2017-06-28"),
    ("2017-05-28", "2017-06-12"),
]

G_CORE_V4 = [
    "store_nbr", "family", "onpromotion", "city", "state", "type", "cluster",
    "year", "month", "day", "dayofweek", "dayofyear", "is_weekend", "is_month_start", "is_month_end",
    "fourier_sin_7_1", "fourier_cos_7_1", "fourier_sin_7_2", "fourier_cos_7_2", "fourier_sin_7_3", "fourier_cos_7_3",
    "fourier_sin_30_1", "fourier_cos_30_1", "fourier_sin_30_2", "fourier_cos_30_2",
    "fourier_sin_365_1", "fourier_cos_365_1", "fourier_sin_365_2", "fourier_cos_365_2",
    "fourier_sin_365_3", "fourier_cos_365_3", "fourier_sin_365_4", "fourier_cos_365_4",
    "fourier_sin_365_5", "fourier_cos_365_5",
    "is_payday", "days_to_next_payday", "days_since_last_payday",
    "is_payday_minus_1", "is_payday_plus_1", "is_payday_plus_2", "is_payday_window",
    "earthquake_decay", "is_earthquake_window",
    "oil_price", "oil_rolling_mean_7", "oil_rolling_mean_30", "oil_rolling_std_30", "oil_diff_30", "oil_lag_16",
    "is_true_nat_holiday", "is_regional_holiday", "is_local_holiday", "is_work_day", "is_additional_holiday",
    "is_true_holiday", "days_to_next_nat_holiday", "days_since_last_nat_holiday", "is_nat_holiday_eve",
    "is_sierra_school",
    "log1p_promo", "has_promo", "promo_lag_1", "promo_lag_7", "promo_lag_14", "promo_lag_16",
    "promo_lead_1", "promo_lead_2",
    "promo_rolling_mean_7", "promo_rolling_mean_14", "promo_rolling_mean_28", "promo_ratio",
    "promo_dow_mean_4", "promo_dow_ratio", "promo_family_sum", "promo_store_sum", "promo_family_share",
    "yoy_lag_364", "yoy_lag_357", "yoy_lag_371", "yoy_window_15", "yoy_dow_mean_3",
    "lag_h_0", "lag_h_1", "lag_h_2", "lag_h_7", "lag_h_14",
    "same_dow_lag_1", "same_dow_lag_2", "same_dow_lag_3", "same_dow_lag_4",
    "orig_ewm_03", "orig_ewm_015", "orig_ewm_005",
    "orig_rmean_7", "orig_rmean_14", "orig_rmean_28", "orig_rmean_56", "orig_rmean_112",
    "orig_rmedian_14", "orig_rmedian_28", "orig_rstd_7", "orig_rstd_28", "orig_rmin_28", "orig_rmax_28",
    "orig_zero_ratio_7", "orig_zero_ratio_28", "orig_zero_ratio_56", "orig_days_since_pos",
    "orig_dow_mean_4", "orig_dow_mean_8", "orig_dow_median_4", "orig_dow_std_4", "orig_dow_ewm_4",
    "yoy_growth_28", "yoy_adjusted_anchor",
    "fam_orig_ewm", "fam_orig_dow", "st_orig_ewm", "st_orig_dow", "tr_orig_ewm", "tr_orig_dow",
    "sf_orig_dow", "trend_ewm_ratio", "trend_7_28", "trend_28_112", "dow_vs_mean28",
    "series_vs_fam_dow", "series_vs_sf_dow",
]

G_DESEAS = [
    "orig_ewm_05", "orig_deseas_ewm_04", "orig_deseas_ewm_02", "orig_deseas_ewm_008",
    "orig_deseas_rmean_7", "orig_dow_effect_28", "anchor_deseas", "anchor_deseas_fast", "deseas_trend_7_28",
]

G_HURDLE_EXTRA = [
    "orig_pos_rmean_28", "orig_pos_ewm_015", "orig_dow_zero_4", "orig_dow_zero_8",
    "orig_dow_pos_mean_4", "orig_zero_ratio_14", "orig_zero_ratio_112", "orig_ewm_zero_015",
    "orig_rq25_28", "orig_rq75_28", "orig_series_age", "log1p_days_since_pos",
]

G_PROMO_EXTRA = [
    "orig_sales_when_promo", "orig_sales_when_nopromo", "promo_lift_hist", "promo_matched_anchor",
    "promo_diff_dow", "promo_diff_lag1", "store_promo_vs_dow_ratio", "promo_lead_sum_3",
    "school_x_promo", "is_promo_dropout_repaired",
]

G_CROSS_YOY = [
    "cf_orig_dow", "cf_orig_ewm", "tf_orig_dow", "sf_orig_ewm", "sf_trend_7_28",
    "fam_trend_7_28", "tr_trend_7_28", "sf_yoy_364", "yoy_lag_728", "yoy_lag_365", "series_vs_cf_dow",
]

G_CALENDAR_EXTRA = [
    "is_midmonth_payday", "is_month_end_payday", "days_to_eom", "is_post_payday_1_3",
    "effective_payday", "is_costa_school", "school_doy_progress", "is_long_weekend",
    "is_event", "log1p_store_age",
]


def exp_decay(dates: pd.Series, hl: float = 150.0) -> np.ndarray:
    d_ago = (dates.max() - dates).dt.days.to_numpy(dtype=np.float32)
    return np.exp(-np.log(2.0) * d_ago / hl)


def patch_boundary_promo_leads(va_df: pd.DataFrame, panel: Dict, val_end: str) -> pd.DataFrame:
    """Fast O(1) patch of promo_lead_1 / promo_lead_2 / promo_lead_sum_3 on the last 2 days of val."""
    ve_dt = pd.Timestamp(val_end)
    ve_m1 = ve_dt - pd.Timedelta(days=1)
    m1 = va_df["date"] == ve_dt
    m2 = va_df["date"] == ve_m1
    if not (m1.any() or m2.any()):
        return va_df
    va = va_df.copy()
    p_mat = panel["promo_mat"]
    all_d = p_mat.index
    stores = panel["unique_stores"]
    fams = panel["unique_families"]
    key_df = pd.MultiIndex.from_product([stores, fams], names=["store_nbr", "family"]).to_frame(index=False)

    if m1.any():
        idx_l6 = all_d.get_loc(ve_dt) - 6
        idx_l5 = all_d.get_loc(ve_dt) - 5
        l6_df = key_df.assign(l1=p_mat.iloc[idx_l6].to_numpy(dtype=np.float32), l2=p_mat.iloc[idx_l5].to_numpy(dtype=np.float32))
        sub = va.loc[m1, ["store_nbr", "family"]].astype({"store_nbr": int, "family": str}).merge(l6_df, on=["store_nbr", "family"], how="left")
        va.loc[m1, "promo_lead_1"] = sub["l1"].to_numpy(dtype=np.float32)
        va.loc[m1, "promo_lead_2"] = sub["l2"].to_numpy(dtype=np.float32)
    if m2.any():
        idx_l5 = all_d.get_loc(ve_m1) - 5
        l5_df = key_df.assign(l2=p_mat.iloc[idx_l5].to_numpy(dtype=np.float32))
        sub = va.loc[m2, ["store_nbr", "family"]].astype({"store_nbr": int, "family": str}).merge(l5_df, on=["store_nbr", "family"], how="left")
        va.loc[m2, "promo_lead_2"] = sub["l2"].to_numpy(dtype=np.float32)
    if "promo_lead_sum_3" in va.columns:
        va["promo_lead_sum_3"] = np.log1p(va["onpromotion"] + va["promo_lead_1"] + va["promo_lead_2"]).astype(np.float32)
    return va


def train_eval_lgb_hurdle(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: List[str],
    cat_cols: List[str],
    halflife: float = 150.0,
    clf_rounds: int = 240,
    reg_rounds: int = 440,
    lr_clf: float = 0.08,
    lr_reg: float = 0.065,
    residual_col: str = None,
) -> np.ndarray:
    w = exp_decay(tr_df["date"], halflife)
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    cats = [c for c in cat_cols if c in feat_cols]

    m_clf = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": lr_clf,
            "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80,
            "lambda_l2": 5.0, "random_state": 42, "verbosity": -1, "n_jobs": 16,
        },
        lgb.Dataset(tr_df[feat_cols], label=yb, weight=w, categorical_feature=cats, free_raw_data=True),
        num_boost_round=clf_rounds,
    )
    p_pos = m_clf.predict(va_df[feat_cols]).astype(np.float64)

    if residual_col is None:
        y_reg = tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32)
        m_reg = lgb.train(
            {
                "objective": "regression", "metric": "rmse", "learning_rate": lr_reg,
                "num_leaves": 127, "max_depth": 10, "feature_fraction": 0.55,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100,
                "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": 1042, "verbosity": -1, "n_jobs": 16,
            },
            lgb.Dataset(tr_df.iloc[pm][feat_cols], label=y_reg, weight=w[pm], categorical_feature=cats, free_raw_data=True),
            num_boost_round=reg_rounds,
        )
        mu_pos = np.clip(m_reg.predict(va_df[feat_cols]).astype(np.float64), 0.0, None)
    else:
        anc_tr = np.nan_to_num(tr_df.iloc[pm][residual_col].to_numpy(dtype=np.float32), nan=0.0)
        anc_va = np.nan_to_num(va_df[residual_col].to_numpy(dtype=np.float32), nan=0.0)
        y_reg = tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32) - anc_tr
        m_reg = lgb.train(
            {
                "objective": "regression", "metric": "rmse", "learning_rate": lr_reg,
                "num_leaves": 127, "max_depth": 10, "feature_fraction": 0.55,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 100,
                "lambda_l1": 1.0, "lambda_l2": 10.0, "random_state": 1042, "verbosity": -1, "n_jobs": 16,
            },
            lgb.Dataset(tr_df.iloc[pm][feat_cols], label=y_reg, weight=w[pm], categorical_feature=cats, free_raw_data=True),
            num_boost_round=reg_rounds,
        )
        mu_pos = np.clip(anc_va + m_reg.predict(va_df[feat_cols]).astype(np.float64), 0.0, None)

    return p_pos * mu_pos


def summarize_scores(name: str, fold_scores: List[float], elapsed: float) -> Dict:
    f1 = fold_scores[0]
    m3 = float(np.mean(fold_scores[:3]))
    m5 = float(np.mean(fold_scores))
    s5 = float(np.std(fold_scores))
    print(f"[{name}] F1={f1:.5f} | 3F={m3:.5f} | 5F={m5:.5f} +/- {s5:.5f} | folds={[round(x,5) for x in fold_scores]} ({elapsed:.1f}s)", flush=True)
    return {"name": name, "fold1": f1, "mean_3f": m3, "mean_5f": m5, "std_5f": s5, "folds": fold_scores, "time_s": round(elapsed, 1)}


def save_results(results: Dict):
    with open(RES_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def eval_fast_v2_h16() -> Dict:
    t0 = time.time()
    panel = build_base_panel("data")
    tr, _, fc, cc = extract_horizon_features(panel, horizon=16, start_date="2015-01-01")
    open_map = {st: pd.Timestamp(dt) for st, dt in STORE_OPENINGS.items()}
    open_dt = tr["store_nbr"].astype(int).map(lambda s: open_map.get(s, pd.Timestamp("2013-01-01")))
    st_sum = tr.groupby(["date", "store_nbr"], observed=True)["sales"].transform("sum")
    clean_m = ((tr["date"] >= open_dt) & ~((tr["date"].dt.month == 1) & (tr["date"].dt.day == 1)) & (st_sum > 1e-3)).to_numpy()
    scores = []
    for vs, ve in FOLDS:
        vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
        tr_f = tr.iloc[(tr["date"] < vs_dt).to_numpy() & clean_m]
        va_f = tr[(tr["date"] >= vs_dt) & (tr["date"] <= ve_dt)]
        p_log = train_eval_lgb_hurdle(tr_f, va_f, fc, cc)
        scores.append(compute_rmsle(va_f["sales"].to_numpy(), np.expm1(p_log)))
    del panel, tr
    gc.collect()
    return summarize_scores("A0_Fast_V5_Baseline_v2_h16", scores, time.time() - t0)


def eval_v4_h16_hoisted(
    tr_all: pd.DataFrame,
    panel: Dict,
    name: str,
    feat_cols: List[str],
    drop_pre_books: bool = False,
    drop_pre_liq: bool = False,
    residual_col: str = None,
) -> Dict:
    t0 = time.time()
    cc = panel["cat_cols"]
    cm = build_clean_train_mask(tr_all, drop_pre_books=drop_pre_books, drop_pre_liquor_sun=drop_pre_liq)
    scores = []
    for vs, ve in FOLDS:
        vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
        tr_f = tr_all.iloc[(tr_all["date"] < vs_dt).to_numpy() & cm]
        va_f = patch_boundary_promo_leads(tr_all[(tr_all["date"] >= vs_dt) & (tr_all["date"] <= ve_dt)], panel, ve)
        p_log = train_eval_lgb_hurdle(tr_f, va_f, feat_cols, cc, residual_col=residual_col)
        scores.append(compute_rmsle(va_f["sales"].to_numpy(), np.expm1(p_log)))
    return summarize_scores(name, scores, time.time() - t0)


def eval_buckets_v4(panel: Dict, name: str, buckets: List[Tuple[int, List[int]]], feat_cols: List[str]) -> Dict:
    t0 = time.time()
    cc = panel["cat_cols"]
    fold_preds = [[] for _ in FOLDS]
    fold_trues = [[] for _ in FOLDS]
    for h_val, days_list in buckets:
        tr_all, _, _, _ = extract_horizon_features_v4(panel, horizon=h_val, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15")
        cm = build_clean_train_mask(tr_all)
        for fi, (vs, ve) in enumerate(FOLDS):
            vs_dt = pd.Timestamp(vs)
            tr_f = tr_all.iloc[(tr_all["date"] < vs_dt).to_numpy() & cm]
            dts = [vs_dt + pd.Timedelta(days=d - 1) for d in days_list]
            va_f = patch_boundary_promo_leads(tr_all[tr_all["date"].isin(dts)], panel, ve)
            p_log = train_eval_lgb_hurdle(tr_f, va_f, feat_cols, cc)
            fold_preds[fi].append(p_log)
            fold_trues[fi].append(va_f["sales"].to_numpy())
        del tr_all
        gc.collect()
    scores = [compute_rmsle(np.concatenate(fold_trues[fi]), np.expm1(np.concatenate(fold_preds[fi]))) for fi in range(len(FOLDS))]
    return summarize_scores(name, scores, time.time() - t0)


def eval_3w_pool_v4(panel: Dict, name: str, feat_cols: List[str], residual_col: str = None) -> Dict:
    t0 = time.time()
    cc = panel["cat_cols"]
    fc_with_h = list(feat_cols) + (["horizon"] if "horizon" not in feat_cols else [])
    keep_cols = list(dict.fromkeys(fc_with_h + ["date", "sales", "log_sales"]))
    week_groups = [
        ([1, 4, 7], list(range(1, 8))),
        ([8, 11, 14], list(range(8, 15))),
        ([15, 16], [15, 16]),
    ]
    # Pre-extract exact-horizon validation frames once per fold
    va_exacts = []
    for vs, ve in FOLDS:
        vs_dt = pd.Timestamp(vs)
        vx, _ = extract_eval_exact_horizon(panel, vs, ve, val_end_date=ve)
        vx["d_off"] = (vx["date"] - vs_dt).dt.days + 1
        va_exacts.append(vx)

    fold_preds = [[] for _ in FOLDS]
    fold_trues = [[] for _ in FOLDS]
    for train_hs, eval_ds in week_groups:
        tr_parts = []
        for h_val in train_hs:
            tr_h, _, _, _ = extract_horizon_features_v4(panel, horizon=h_val, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15")
            cm = build_clean_train_mask(tr_h)
            tr_parts.append(tr_h.iloc[cm][keep_cols])
            del tr_h
        tr_pool_all = pd.concat(tr_parts, ignore_index=True)
        del tr_parts
        gc.collect()

        for fi, (vs, ve) in enumerate(FOLDS):
            vs_dt = pd.Timestamp(vs)
            tr_f = tr_pool_all[tr_pool_all["date"] < vs_dt]
            va_sub = va_exacts[fi][va_exacts[fi]["d_off"].isin(eval_ds)]
            p_log = train_eval_lgb_hurdle(tr_f, va_sub, fc_with_h, cc, residual_col=residual_col)
            fold_preds[fi].append(p_log)
            fold_trues[fi].append(va_sub["sales"].to_numpy())
        del tr_pool_all
        gc.collect()

    scores = [compute_rmsle(np.concatenate(fold_trues[fi]), np.expm1(np.concatenate(fold_preds[fi]))) for fi in range(len(FOLDS))]
    return summarize_scores(name, scores, time.time() - t0)


def eval_recursive_1step_v4(panel: Dict, name: str, feat_cols: List[str]) -> Dict:
    t0 = time.time()
    cc = panel["cat_cols"]
    all_dates = pd.DatetimeIndex(panel["all_dates"])
    tr_h1, _, _, _ = extract_horizon_features_v4(panel, horizon=1, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15")
    cm = build_clean_train_mask(tr_h1)
    scores = []

    for vs, ve in FOLDS:
        vs_dt = pd.Timestamp(vs)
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

        va_tpl = patch_boundary_promo_leads(tr_h1[(tr_h1["date"] >= vs_dt) & (tr_h1["date"] <= pd.Timestamp(ve))], panel, ve)
        vs_idx = int(np.searchsorted(all_dates.to_numpy(), np.datetime64(vs_dt)))
        sim_log = panel["mat_log"].to_numpy(dtype=np.float32).copy()
        sim_log[vs_idx:, :] = np.nan

        val_preds, val_trues = [], []
        for d_off in range(16):
            cur_idx = vs_idx + d_off
            cur_dt = all_dates[cur_idx]
            va_d = va_tpl[va_tpl["date"] == cur_dt].copy()
            win = pd.DataFrame(sim_log[max(0, cur_idx - 120):cur_idx])
            va_d["lag_h_0"] = sim_log[cur_idx - 1]
            va_d["lag_h_1"] = sim_log[cur_idx - 2]
            va_d["lag_h_2"] = sim_log[cur_idx - 3]
            va_d["lag_h_7"] = sim_log[cur_idx - 8]
            va_d["lag_h_14"] = sim_log[cur_idx - 15]
            va_d["same_dow_lag_1"] = sim_log[cur_idx - 7]
            va_d["same_dow_lag_2"] = sim_log[cur_idx - 14]
            va_d["same_dow_lag_3"] = sim_log[cur_idx - 21]
            va_d["same_dow_lag_4"] = sim_log[cur_idx - 28]
            va_d["orig_ewm_05"] = win.ewm(alpha=0.50, min_periods=1).mean().iloc[-1].to_numpy(dtype=np.float32)
            va_d["orig_ewm_03"] = win.ewm(alpha=0.30, min_periods=1).mean().iloc[-1].to_numpy(dtype=np.float32)
            va_d["orig_ewm_015"] = win.ewm(alpha=0.15, min_periods=1).mean().iloc[-1].to_numpy(dtype=np.float32)
            va_d["orig_ewm_005"] = win.ewm(alpha=0.05, min_periods=1).mean().iloc[-1].to_numpy(dtype=np.float32)
            va_d["orig_rmean_7"] = win.iloc[-7:].mean().to_numpy(dtype=np.float32)
            va_d["orig_rmean_14"] = win.iloc[-14:].mean().to_numpy(dtype=np.float32)
            va_d["orig_rmean_28"] = win.iloc[-28:].mean().to_numpy(dtype=np.float32)
            va_d["orig_rmean_56"] = win.iloc[-56:].mean().to_numpy(dtype=np.float32)
            va_d["orig_rmean_112"] = win.iloc[-112:].mean().to_numpy(dtype=np.float32)
            va_d["orig_rmedian_14"] = win.iloc[-14:].median().to_numpy(dtype=np.float32)
            va_d["orig_rmedian_28"] = win.iloc[-28:].median().to_numpy(dtype=np.float32)
            va_d["orig_rstd_7"] = win.iloc[-7:].std().fillna(0.0).to_numpy(dtype=np.float32)
            va_d["orig_rstd_28"] = win.iloc[-28:].std().fillna(0.0).to_numpy(dtype=np.float32)
            va_d["orig_rmin_28"] = win.iloc[-28:].min().to_numpy(dtype=np.float32)
            va_d["orig_rmax_28"] = win.iloc[-28:].max().to_numpy(dtype=np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                d4 = np.stack([sim_log[cur_idx - 7 * i] for i in range(1, 5)], axis=0)
                va_d["orig_dow_mean_4"] = np.nanmean(d4, axis=0)
                va_d["orig_dow_median_4"] = np.nanmedian(d4, axis=0)
                va_d["orig_dow_std_4"] = np.nan_to_num(np.nanstd(d4, axis=0), nan=0.0)
                w4 = np.array([0.40, 0.27, 0.18, 0.15], dtype=np.float32)[:, None]
                v4 = ~np.isnan(d4)
                ws = np.sum(np.where(v4, w4, 0.0), axis=0)
                va_d["orig_dow_ewm_4"] = np.where(ws > 0, np.nansum(np.where(v4, d4 * w4, 0.0), axis=0) / ws, np.nan)
            if "anchor_deseas" in va_d.columns:
                va_d["anchor_deseas"] = va_d["orig_ewm_015"] + (va_d["orig_dow_mean_4"] - va_d["orig_rmean_28"]).fillna(0.0)
            if "anchor_deseas_fast" in va_d.columns:
                va_d["anchor_deseas_fast"] = va_d["orig_ewm_03"] + (va_d["orig_dow_mean_4"] - va_d["orig_rmean_28"]).fillna(0.0)

            p_pos = m_clf.predict(va_d[feat_cols]).astype(np.float64)
            mu_pos = np.clip(m_reg.predict(va_d[feat_cols]).astype(np.float64), 0.0, None)
            pred_d = (p_pos * mu_pos).astype(np.float32)
            va_sorted = va_d.assign(_s=va_d["store_nbr"].astype(int), _f=va_d["family"].astype(str), pred=pred_d).sort_values(["_s", "_f"])
            sim_log[cur_idx, :] = va_sorted["pred"].to_numpy(dtype=np.float32)
            val_preds.append(pred_d)
            val_trues.append(va_d["sales"].to_numpy())
        scores.append(compute_rmsle(np.concatenate(val_trues), np.expm1(np.concatenate(val_preds))))
    del tr_h1
    gc.collect()
    return summarize_scores(name, scores, time.time() - t0)


def run_2017_08_16_simulation(feat_cols: List[str]) -> Dict:
    print("\n=== A6: 2017-08-16 Broadcast Corruption Simulation on Ground-Truth Wednesday 2017-08-02 ===")
    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"])
    p_aug16 = raw_test[raw_test["date"] == "2017-08-16"][["store_nbr", "family", "onpromotion"]].copy()

    panel_clean = build_base_panel_v4("data", promo_mode="dropout_fix")
    tr_f1, _, _, cc = extract_horizon_features_v4(
        panel_clean, horizon=3, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15"
    )
    cm = build_clean_train_mask(tr_f1)
    tr_fit = tr_f1.iloc[(tr_f1["date"] < pd.Timestamp("2017-07-31")).to_numpy() & cm]
    va_clean = tr_f1[tr_f1["date"] == pd.Timestamp("2017-08-02")].copy()

    w = exp_decay(tr_fit["date"], 150.0)
    yb = (tr_fit["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    cats = [c for c in cc if c in feat_cols]
    m_clf = lgb.train(
        {"objective": "binary", "learning_rate": 0.06, "num_leaves": 63, "feature_fraction": 0.65, "bagging_fraction": 0.8, "bagging_freq": 1, "min_data_in_leaf": 80, "lambda_l2": 5.0, "verbosity": -1, "n_jobs": 16, "seed": 42},
        lgb.Dataset(tr_fit[feat_cols], label=yb, weight=w, categorical_feature=cats), num_boost_round=350,
    )
    m_reg = lgb.train(
        {"objective": "regression", "learning_rate": 0.05, "num_leaves": 127, "feature_fraction": 0.55, "bagging_fraction": 0.8, "bagging_freq": 1, "min_data_in_leaf": 100, "lambda_l2": 10.0, "verbosity": -1, "n_jobs": 16, "seed": 1042},
        lgb.Dataset(tr_fit.iloc[pm][feat_cols], label=tr_fit.iloc[pm]["log_sales"].to_numpy(dtype=np.float32), weight=w[pm], categorical_feature=cats), num_boost_round=650,
    )
    y_true = va_clean["sales"].to_numpy()
    p_clean = m_clf.predict(va_clean[feat_cols]) * np.clip(m_reg.predict(va_clean[feat_cols]), 0, None)
    rmsle_clean = compute_rmsle(y_true, np.expm1(p_clean))
    del panel_clean, tr_f1, tr_fit
    gc.collect()

    orig_read_csv = pd.read_csv
    def corrupt_read_csv(path, *args, **kwargs):
        df = orig_read_csv(path, *args, **kwargs)
        if str(path).endswith("train.csv"):
            m = df["date"] == pd.Timestamp("2017-08-02")
            sub = df.loc[m, ["store_nbr", "family"]].merge(p_aug16, on=["store_nbr", "family"], how="left")
            df.loc[m, "onpromotion"] = sub["onpromotion"].to_numpy()
        return df

    results_sim = {"rmsle_2017_08_02_clean_truth": rmsle_clean}
    for mode, key in [("dropout_fix", "rmsle_2017_08_02_corrupted_unrepaired"), ("full_fix", "rmsle_2017_08_02_corrupted_full_fix")]:
        pd.read_csv = corrupt_read_csv
        try:
            p_sim = build_base_panel_v4("data", promo_mode=mode)
        finally:
            pd.read_csv = orig_read_csv
        va_sim, _, _, _ = extract_horizon_features_v4(
            p_sim, horizon=3, start_date="2017-08-02", end_date="2017-08-02", val_end_date="2017-08-15", drop_store52_dummy=False
        )
        p_s = m_clf.predict(va_sim[feat_cols]) * np.clip(m_reg.predict(va_sim[feat_cols]), 0, None)
        results_sim[key] = compute_rmsle(va_sim["sales"].to_numpy(), np.expm1(p_s))
        del p_sim, va_sim
        gc.collect()

    print(f"  2017-08-02 Ground-Truth Clean Promos : {results_sim['rmsle_2017_08_02_clean_truth']:.5f}")
    print(f"  2017-08-02 With 08-16 Corruption (No Fix): {results_sim['rmsle_2017_08_02_corrupted_unrepaired']:.5f}")
    print(f"  2017-08-02 With 08-16 Corruption + full_fix: {results_sim['rmsle_2017_08_02_corrupted_full_fix']:.5f}")
    return results_sim


def main():
    results = {}
    if RES_PATH.exists():
        with open(RES_PATH, "r", encoding="utf-8") as f:
            results = json.load(f)

    if "A0_fast" not in results:
        results["A0_fast"] = eval_fast_v2_h16()
        save_results(results)

    if "A1" not in results:
        p_raw = build_base_panel_v4("data", promo_mode="raw")
        tr_raw, _, _, _ = extract_horizon_features_v4(p_raw, horizon=16, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15")
        results["A1"] = eval_v4_h16_hoisted(tr_raw, p_raw, "A1_V4_Closure_CleanHol_RawPromo", G_CORE_V4)
        save_results(results)
        del tr_raw, p_raw
        gc.collect()

    p_dfix = build_base_panel_v4("data", promo_mode="dropout_fix")
    tr_dfix, _, _, _ = extract_horizon_features_v4(p_dfix, horizon=16, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15")

    if "A2" not in results:
        results["A2"] = eval_v4_h16_hoisted(tr_dfix, p_dfix, "A2_V4_DropoutFix", G_CORE_V4)
        save_results(results)

    best_5f = results["A2"]["mean_5f"] if results["A2"]["mean_5f"] <= results["A1"]["mean_5f"] else results["A1"]["mean_5f"]
    best_promo_mode = "dropout_fix" if results["A2"]["mean_5f"] <= results["A1"]["mean_5f"] else "raw"
    results["best_promo_mode_for_gbdt"] = best_promo_mode
    print(f"\n[Ablation Gate] After A2: best_5f={best_5f:.5f}, best_promo_mode={best_promo_mode}", flush=True)

    if best_promo_mode == "raw":
        del tr_dfix, p_dfix
        gc.collect()
        panel_ab = build_base_panel_v4("data", promo_mode="raw")
        tr_ab, _, _, _ = extract_horizon_features_v4(panel_ab, horizon=16, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15")
    else:
        panel_ab = p_dfix
        tr_ab = tr_dfix

    base_feats = list(G_CORE_V4)
    groups = [
        ("A3a_Deseas", G_DESEAS),
        ("A3b_HurdleExtra", G_HURDLE_EXTRA),
        ("A3c_PromoExtra", G_PROMO_EXTRA),
        ("A3d_CrossYoY", G_CROSS_YOY),
        ("A3e_CalExtra", G_CALENDAR_EXTRA),
    ]
    for g_name, g_cols in groups:
        if g_name not in results:
            cand_feats = base_feats + g_cols
            res_g = eval_v4_h16_hoisted(tr_ab, panel_ab, g_name, cand_feats)
            res_g["kept"] = bool(res_g["mean_5f"] <= best_5f + 1e-5)
            results[g_name] = res_g
            save_results(results)
        if results[g_name]["kept"]:
            base_feats = base_feats + g_cols
            best_5f = min(best_5f, results[g_name]["mean_5f"])
            print(f"  -> KEPT {g_name} (5F={results[g_name]['mean_5f']:.5f})", flush=True)
        else:
            print(f"  -> PRUNED {g_name} (5F={results[g_name]['mean_5f']:.5f} > best={best_5f:.5f})", flush=True)

    results["selected_features_v4"] = base_feats
    save_results(results)

    if "A5_ResidAnchor" not in results and "anchor_deseas" in base_feats:
        results["A5_ResidAnchor"] = eval_v4_h16_hoisted(tr_ab, panel_ab, "A5_ResidAnchor_h16", base_feats, residual_col="anchor_deseas")
        save_results(results)
    if "A5_CleanLaunch" not in results:
        results["A5_CleanLaunch"] = eval_v4_h16_hoisted(tr_ab, panel_ab, "A5_CleanLaunch_h16", base_feats, drop_pre_books=True, drop_pre_liq=True)
        save_results(results)

    del tr_ab
    gc.collect()

    if "A4_4B" not in results:
        results["A4_4B"] = eval_buckets_v4(panel_ab, "A4_4B_V5Buckets", [(2, [1, 2]), (4, [3, 4]), (8, [5, 6, 7, 8]), (16, list(range(9, 17)))], base_feats)
        save_results(results)
    if "A4_7B" not in results:
        results["A4_7B"] = eval_buckets_v4(panel_ab, "A4_7B_WeekAligned", [(1, [1]), (2, [2]), (4, [3, 4]), (7, [5, 6, 7]), (10, [8, 9, 10]), (14, [11, 12, 13, 14]), (16, [15, 16])], base_feats)
        save_results(results)
    if "A4_3WPool" not in results:
        results["A4_3WPool"] = eval_3w_pool_v4(panel_ab, "A4_3WPool_ExactH", base_feats)
        save_results(results)
    if "A4_Rec16" not in results:
        results["A4_Rec16"] = eval_recursive_1step_v4(panel_ab, "A4_Rec16_1Step", base_feats)
        save_results(results)

    del panel_ab
    gc.collect()

    if "A6_Sim" not in results:
        results["A6_Sim"] = run_2017_08_16_simulation(base_feats)
        save_results(results)

    print("\n" + "=" * 90)
    print("V6 5-FOLD ABLATION SUMMARY")
    print("=" * 90)
    for k, v in results.items():
        if isinstance(v, dict) and "mean_5f" in v:
            print(f"{v['name']:<32s} | F1={v['fold1']:.5f} | 3F={v['mean_3f']:.5f} | 5F={v['mean_5f']:.5f} +/- {v['std_5f']:.5f}")


if __name__ == "__main__":
    main()
