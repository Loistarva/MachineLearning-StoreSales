"""
Full V5 CleanTrain Hurdle Super-Ensemble Production Script
=========================================================
Built strictly on leakage-free LOFO-CV verification (LOFO Mean = 0.37684, Fold 1 Aug = 0.38040 vs V3 0.37805 / 0.38279)
and eliminates both:
1. V4's two regression root causes (harmful features_v3 additions + 2-segment SCHOOL weight overfitting on 47/48 non-school fold days).
2. The single-day promo-logging dropout false-closure bug (e.g., 2017-08-29 Store 8 & 2017-08-17 Stores 7,8,24,42):
   - Uses `CleanTrain` (drops all STORE_OPENINGS pre-opening dummy rows, Jan 1 closures, and full-store zero-sale closure days).
   - Uses `GlitchFix` (causal historical promo repair for isolated single-day store promo dropouts) exclusively for Ridge & NN-ResMLP.

Architecture (9 Verified Pillars, Global L2=0.005 Simplex Weights):
  1. Clean_Glob_14     (0.1273): LightGBM Global Hurdle, 2014-05-01+ (3 August cycles), half=180d, h=16 (3-seed bagged)
  2. Clean_4B_14       (0.1672): LightGBM 4-Bucket Global Hurdle, 2014-05-01+, half=180d, h=2,4,8 (2-seed) + h=16 (reuses Clean_Glob_14)
  3. Clean_Fam_14      (0.2104): LightGBM 33 Per-Family Hurdle, 2014-05-01+, half=200d, h=16 (3-seed bagged)
  4. Clean_Fam_3B_14   (0.2185): LightGBM 33 Per-Family 3-Bucket Hurdle, 2014-05-01+, half=200d, h=4,8 (2-seed) + h=16 (reuses Clean_Fam_14)
  5. Clean_4B_15       (0.1360): LightGBM 4-Bucket Global Hurdle, 2015-01-01+, half=150d, h=2,4,8,16 (2-seed bagged)
  6. Clean_XGB_15      (0.0616): XGBoost Hist Hurdle, 2015-01-01+, half=150d, h=16 (2-seed bagged)
  7. Clean_CB_16       (0.0266): CatBoost Oblivious-Tree Hurdle, 2016-01-01+, half=120d, depth=6, h=16
  8. Clean_GF_Ridge_15 (0.0504): 33 Per-Family Interaction Ridge, 2015-01-01+, half=120d, CleanTrain + GlitchFix
  9. Clean_GF_NN_16    (0.0020): TabularResNet Residual Anchor MLP, 2016-01-01+, half=90d, 3-seed bagged, CleanTrain + GlitchFix
"""

import gc
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, r"c:\Users\Laptop K1\Desktop\MachineLearning")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.features_v2 import (
    STORE_OPENINGS,
    _add_exogenous_features,
    _add_promotion_features_fast,
    _compute_days_since_positive,
    _compute_dow_stats,
    build_base_panel,
    extract_horizon_features,
)

PROJECT_ROOT = Path(r"c:\Users\Laptop K1\Desktop\MachineLearning")
SUB_DIR = PROJECT_ROOT / "submissions"
CACHE_DIR = Path(r"C:\Users\Laptop K1\.gemini\antigravity\brain\067cb059-6fb4-445d-9cc3-d9154bffff67\scratch\v5_test_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
SUB_DIR.mkdir(parents=True, exist_ok=True)

WEIGHTS = {
    "Clean_Glob_14":     0.1273,
    "Clean_4B_14":       0.1672,
    "Clean_Fam_14":      0.2104,
    "Clean_Fam_3B_14":   0.2185,
    "Clean_4B_15":       0.1360,
    "Clean_XGB_15":      0.0616,
    "Clean_CB_16":       0.0266,
    "Clean_GF_Ridge_15": 0.0504,
    "Clean_GF_NN_16":    0.0020,
}


def exp_decay_weight(dates_series: pd.Series, halflife_days: float) -> np.ndarray:
    max_d = dates_series.max()
    days_ago = (max_d - dates_series).dt.days.to_numpy(dtype=np.float32)
    return np.exp(-np.log(2.0) * days_ago / halflife_days)


def build_clean_open_mask(df: pd.DataFrame) -> np.ndarray:
    """Keeps strictly active open-store operating days (drops all pre-opening, Jan 1, and full-store zero-sales closures)."""
    open_map = {st: pd.Timestamp(dt) for st, dt in STORE_OPENINGS.items()}
    open_dt = df["store_nbr"].astype(int).map(lambda s: open_map.get(s, pd.Timestamp("2013-01-01")))
    not_preopen = df["date"] >= open_dt
    not_jan1 = ~((df["date"].dt.month == 1) & (df["date"].dt.day == 1))
    st_daily_sales = df.groupby(["date", "store_nbr"], observed=True)["sales"].transform("sum")
    store_open = st_daily_sales > 1e-3
    return (not_preopen & not_jan1 & store_open).to_numpy()


def align_to_test_keys(va_df: pd.DataFrame, preds: np.ndarray, test_keys: pd.DataFrame) -> np.ndarray:
    df_p = pd.DataFrame({
        "store_nbr": va_df["store_nbr"].astype(int).to_numpy(),
        "family": va_df["family"].astype(str).to_numpy(),
        "date": va_df["date"].to_numpy(),
        "pred": preds.astype(np.float64),
    })
    merged = test_keys.merge(df_p, on=["store_nbr", "family", "date"], how="left")
    assert merged["pred"].isna().sum() == 0, "NaNs found aligning test predictions!"
    return merged["pred"].to_numpy(dtype=np.float64)


def build_base_panel_glitchfix(data_dir: str = "data") -> Dict:
    """Identical to build_base_panel, repairing isolated single-day store promo dropouts for linear/NN models using historical t-7/t-14 promos."""
    t0 = time.time()
    data_path = Path(data_dir)
    raw_train = pd.read_csv(data_path / "train.csv", parse_dates=["date"])
    raw_test = pd.read_csv(data_path / "test.csv", parse_dates=["date"])
    raw_stores = pd.read_csv(data_path / "stores.csv")
    raw_oil = pd.read_csv(data_path / "oil.csv", parse_dates=["date"])
    raw_holidays = pd.read_csv(data_path / "holidays_events.csv", parse_dates=["date"])
    raw_trans = pd.read_csv(data_path / "transactions.csv", parse_dates=["date"])

    test = raw_test.copy()
    test["sales"] = np.nan
    combined = pd.concat([raw_train, test], ignore_index=True)

    all_dates = pd.date_range(combined["date"].min(), combined["date"].max())
    unique_stores = np.sort(combined["store_nbr"].unique())
    unique_families = np.sort(combined["family"].unique())

    grid = pd.MultiIndex.from_product(
        [unique_stores, unique_families, all_dates],
        names=["store_nbr", "family", "date"],
    ).to_frame(index=False)
    df_grid = pd.merge(grid, combined, on=["store_nbr", "family", "date"], how="left")
    df_grid = df_grid.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    train_end_date = raw_train["date"].max()
    train_mask = df_grid["date"] <= train_end_date
    df_grid.loc[train_mask, "sales"] = df_grid.loc[train_mask, "sales"].fillna(0.0)
    df_grid.loc[train_mask, "onpromotion"] = df_grid.loc[train_mask, "onpromotion"].fillna(0.0)

    n_series = len(unique_stores) * len(unique_families)
    n_dates = len(all_dates)

    promo_mat = df_grid["onpromotion"].to_numpy(dtype=np.float32).reshape(n_series, n_dates).T
    store_ids = df_grid["store_nbr"].to_numpy().reshape(n_series, n_dates)[:, 0]
    dates_vec = pd.DatetimeIndex(all_dates)
    not_jan1_d = ~((dates_vec.month == 1) & (dates_vec.day == 1))
    after_promo_era = dates_vec >= pd.Timestamp("2014-05-01")
    open_map = {st: pd.Timestamp(dt) for st, dt in STORE_OPENINGS.items()}

    repaired_days = 0
    for st in unique_stores:
        st_cols = store_ids == st
        st_open_dt = open_map.get(int(st), pd.Timestamp("2013-01-01"))
        st_daily_p = promo_mat[:, st_cols].sum(axis=1)
        p_lag1 = np.roll(st_daily_p, 1); p_lag1[0] = 0.0
        p_lead1 = np.roll(st_daily_p, -1); p_lead1[-1] = 0.0
        glitch_d = (
            after_promo_era
            & (dates_vec >= st_open_dt)
            & not_jan1_d
            & (st_daily_p <= 3.0)
            & (p_lag1 >= 20.0)
            & (p_lead1 >= 20.0)
        )
        for d_i in np.where(glitch_d)[0]:
            lag7 = promo_mat[d_i - 7, st_cols] if d_i >= 7 else 0.0
            lag14 = promo_mat[d_i - 14, st_cols] if d_i >= 14 else lag7
            base = np.round(0.6 * lag7 + 0.4 * lag14).astype(np.float32)
            promo_mat[d_i, st_cols] = np.maximum(promo_mat[d_i, st_cols], base)
            repaired_days += 1
    df_grid["onpromotion"] = promo_mat.T.reshape(-1)
    print(f"[GlitchFix] Repaired {repaired_days} isolated single-day store promo dropouts.")

    sales_clean = df_grid["sales"].to_numpy(dtype=np.float32).copy()
    dates_arr = df_grid["date"].to_numpy()
    stores_arr = df_grid["store_nbr"].to_numpy()
    for st, open_str in STORE_OPENINGS.items():
        open_dt = np.datetime64(pd.Timestamp(open_str))
        sales_clean[(stores_arr == st) & (dates_arr < open_dt)] = np.nan
    log_sales_clean = np.log1p(sales_clean).astype(np.float32)
    df_grid["log_sales"] = np.log1p(df_grid["sales"]).astype(np.float32)

    df_grid = _add_exogenous_features(df_grid, raw_stores, raw_oil, raw_holidays)
    df_grid = _add_promotion_features_fast(df_grid, n_dates, n_series)

    mat_sales = sales_clean.reshape(n_series, n_dates).T
    mat_log = pd.DataFrame(log_sales_clean.reshape(n_series, n_dates).T)
    orig_mats = {}
    orig_mats["ewm_03"] = mat_log.ewm(alpha=0.30, min_periods=1).mean().astype(np.float32)
    orig_mats["ewm_015"] = mat_log.ewm(alpha=0.15, min_periods=1).mean().astype(np.float32)
    orig_mats["ewm_005"] = mat_log.ewm(alpha=0.05, min_periods=1).mean().astype(np.float32)
    orig_mats["rmean_7"] = mat_log.rolling(7, min_periods=1).mean().astype(np.float32)
    orig_mats["rmean_14"] = mat_log.rolling(14, min_periods=1).mean().astype(np.float32)
    orig_mats["rmean_28"] = mat_log.rolling(28, min_periods=1).mean().astype(np.float32)
    orig_mats["rmean_56"] = mat_log.rolling(56, min_periods=1).mean().astype(np.float32)
    orig_mats["rmean_112"] = mat_log.rolling(112, min_periods=1).mean().astype(np.float32)
    orig_mats["rmedian_14"] = mat_log.rolling(14, min_periods=1).median().astype(np.float32)
    orig_mats["rmedian_28"] = mat_log.rolling(28, min_periods=1).median().astype(np.float32)
    orig_mats["rstd_7"] = mat_log.rolling(7, min_periods=1).std().fillna(0.0).astype(np.float32)
    orig_mats["rstd_28"] = mat_log.rolling(28, min_periods=1).std().fillna(0.0).astype(np.float32)
    orig_mats["rmin_28"] = mat_log.rolling(28, min_periods=1).min().astype(np.float32)
    orig_mats["rmax_28"] = mat_log.rolling(28, min_periods=1).max().astype(np.float32)
    orig_mats.update(_compute_dow_stats(mat_log))
    is_zero_df = pd.DataFrame(np.where(np.isnan(mat_sales), np.nan, (mat_sales == 0).astype(np.float32)))
    orig_mats["zero_ratio_7"] = is_zero_df.rolling(7, min_periods=1).mean().astype(np.float32)
    orig_mats["zero_ratio_28"] = is_zero_df.rolling(28, min_periods=1).mean().astype(np.float32)
    orig_mats["zero_ratio_56"] = is_zero_df.rolling(56, min_periods=1).mean().astype(np.float32)
    orig_mats["days_since_pos"] = pd.DataFrame(_compute_days_since_positive(mat_sales, cap=120), dtype=np.float32)

    df_grid["clean_log_sales"] = log_sales_clean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fam_daily = df_grid.groupby(["date", "family"], observed=True)["clean_log_sales"].mean().unstack("family")
        fam_ewm = fam_daily.ewm(alpha=0.20, min_periods=1).mean()
        fam_dow_df = pd.DataFrame(np.nanmean(np.stack([fam_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0), index=fam_daily.index, columns=fam_daily.columns, dtype=np.float32)

        st_daily = df_grid.groupby(["date", "store_nbr"], observed=True)["clean_log_sales"].mean().unstack("store_nbr")
        st_ewm = st_daily.ewm(alpha=0.20, min_periods=1).mean()
        st_dow_df = pd.DataFrame(np.nanmean(np.stack([st_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0), index=st_daily.index, columns=st_daily.columns, dtype=np.float32)

        sf_daily = df_grid.groupby(["date", "state", "family"], observed=True)["clean_log_sales"].mean().unstack(["state", "family"])
        sf_dow_df = pd.DataFrame(np.nanmean(np.stack([sf_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0), index=sf_daily.index, columns=sf_daily.columns, dtype=np.float32)

        tr_piv = raw_trans.pivot(index="date", columns="store_nbr", values="transactions").reindex(all_dates)
        tr_piv.index.name = "date"
        for st, open_str in STORE_OPENINGS.items():
            if st in tr_piv.columns:
                tr_piv.loc[tr_piv.index < pd.Timestamp(open_str), st] = np.nan
        tr_log = np.log1p(tr_piv)
        tr_ewm = tr_log.ewm(alpha=0.20, min_periods=1).mean()
        tr_dow_df = pd.DataFrame(np.nanmean(np.stack([tr_log.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0), index=tr_log.index, columns=tr_log.columns, dtype=np.float32)

    s52_dummy = (df_grid["store_nbr"] == 52) & (df_grid["date"] < pd.Timestamp("2017-04-20"))
    def _flat(m_df):
        return m_df.to_numpy(dtype=np.float32).T.reshape(-1)
    yoy_364 = _flat(mat_log.shift(364))
    yoy_357 = _flat(mat_log.shift(357))
    yoy_371 = _flat(mat_log.shift(371))
    df_grid["yoy_lag_364"] = yoy_364
    df_grid["yoy_lag_357"] = yoy_357
    df_grid["yoy_lag_371"] = yoy_371
    df_grid["yoy_window_15"] = _flat(orig_mats["rmean_14"].shift(357))
    with np.errstate(all="ignore"):
        df_grid["yoy_dow_mean_3"] = np.nanmean(np.vstack([yoy_357, yoy_364, yoy_371]), axis=0).astype(np.float32)
    df_grid = df_grid.drop(columns=["clean_log_sales"])
    cat_cols = ["store_nbr", "family", "city", "state", "type", "cluster"]
    for col in cat_cols:
        df_grid[col] = df_grid[col].astype("category")
    print(f"[GlitchFix] Panel ready in {time.time() - t0:.2f}s.")
    return {
        "df_grid": df_grid, "mat_log": mat_log, "orig_mats": orig_mats,
        "fam_ewm": fam_ewm, "fam_dow_df": fam_dow_df, "st_ewm": st_ewm, "st_dow_df": st_dow_df,
        "sf_dow_df": sf_dow_df, "tr_ewm": tr_ewm, "tr_dow_df": tr_dow_df, "s52_dummy": s52_dummy,
        "n_series": n_series, "n_dates": n_dates, "all_dates": all_dates,
        "unique_stores": unique_stores, "unique_families": unique_families, "cat_cols": cat_cols,
    }


def fit_predict_lgb_global_hurdle(tr_fit: pd.DataFrame, te_df: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], halflife: float, seeds: List[int], clf_rounds: int = 650, reg_rounds: int = 1250) -> np.ndarray:
    w = exp_decay_weight(tr_fit["date"], halflife)
    y_bin = (tr_fit["sales"].to_numpy() > 0).astype(np.float32)
    pos_m = y_bin > 0.5
    tr_pos = tr_fit.iloc[pos_m]

    d_clf = lgb.Dataset(tr_fit[feat_cols], label=y_bin, weight=w, categorical_feature=cat_cols, free_raw_data=False)
    d_reg = lgb.Dataset(tr_pos[feat_cols], label=tr_pos["log_sales"], weight=w[pos_m], categorical_feature=cat_cols, free_raw_data=False)

    seed_preds = []
    for i, sd in enumerate(seeds):
        p_clf = {
            "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
            "learning_rate": 0.04, "num_leaves": 63, "max_depth": 8,
            "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1,
            "min_data_in_leaf": 80, "lambda_l2": 5.0,
            "random_state": sd, "verbosity": -1, "n_jobs": -1,
        }
        m_clf = lgb.train(p_clf, d_clf, num_boost_round=clf_rounds)
        p_pos = m_clf.predict(te_df[feat_cols]).astype(np.float64)

        p_reg = {
            "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
            "learning_rate": 0.03, "num_leaves": 127, "max_depth": 10,
            "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
            "min_data_in_leaf": 100, "lambda_l1": 1.0, "lambda_l2": 10.0,
            "random_state": sd + 1000, "verbosity": -1, "n_jobs": -1,
        }
        m_reg = lgb.train(p_reg, d_reg, num_boost_round=reg_rounds)
        mu_pos = np.clip(m_reg.predict(te_df[feat_cols]).astype(np.float64), 0.0, None)
        seed_preds.append(p_pos * mu_pos)
    return np.mean(seed_preds, axis=0)


def fit_predict_lgb_fam_hurdle(tr_fit: pd.DataFrame, te_df: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], halflife: float, seeds: List[int]) -> np.ndarray:
    fam_feats = [c for c in feat_cols if c != "family"]
    fam_cats = [c for c in cat_cols if c != "family"]
    tr_fam = tr_fit["family"].astype(str).to_numpy()
    te_fam = te_df["family"].astype(str).to_numpy()

    seed_preds = [np.zeros(len(te_df), dtype=np.float64) for _ in seeds]
    for fam in sorted(np.unique(te_fam)):
        m_tr, m_te = (tr_fam == fam), (te_fam == fam)
        tr_sub, te_sub = tr_fit.iloc[m_tr], te_df.iloc[m_te]
        w = exp_decay_weight(tr_sub["date"], halflife)
        y_bin = (tr_sub["sales"].to_numpy() > 0).astype(np.float32)
        pr = float(np.mean(y_bin))
        if pr < 1e-4:
            continue
        pos_m = y_bin > 0.5
        tr_pos = tr_sub.iloc[pos_m]
        d_reg = lgb.Dataset(tr_pos[fam_feats], label=tr_pos["log_sales"], weight=w[pos_m], categorical_feature=fam_cats, free_raw_data=False)
        d_clf = None if pr > 0.995 else lgb.Dataset(tr_sub[fam_feats], label=y_bin, weight=w, categorical_feature=fam_cats, free_raw_data=False)

        for s_idx, sd in enumerate(seeds):
            if d_clf is None:
                p_pos = np.ones(len(te_sub), dtype=np.float64)
            else:
                m_clf = lgb.train({
                    "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.035, "num_leaves": 31, "max_depth": 7,
                    "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 35, "lambda_l2": 5.0,
                    "random_state": sd, "verbosity": -1, "n_jobs": -1,
                }, d_clf, num_boost_round=420)
                p_pos = m_clf.predict(te_sub[fam_feats]).astype(np.float64)

            m_reg = lgb.train({
                "objective": "regression", "metric": "rmse", "learning_rate": 0.03, "num_leaves": 47, "max_depth": 8,
                "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 40, "lambda_l1": 0.5, "lambda_l2": 8.0,
                "random_state": sd + 500, "verbosity": -1, "n_jobs": -1,
            }, d_reg, num_boost_round=700)
            mu_pos = np.clip(m_reg.predict(te_sub[fam_feats]).astype(np.float64), 0.0, None)
            seed_preds[s_idx][m_te] = p_pos * mu_pos
    return np.mean(seed_preds, axis=0)


def fit_predict_xgb_hurdle(tr_fit: pd.DataFrame, te_df: pd.DataFrame, feat_cols: List[str], seeds: List[int]) -> np.ndarray:
    w = exp_decay_weight(tr_fit["date"], 150.0)
    y_bin = (tr_fit["sales"].to_numpy() > 0).astype(np.float32)
    pos_m = y_bin > 0.5
    tr_pos = tr_fit.iloc[pos_m]

    d_clf = xgb.DMatrix(tr_fit[feat_cols], label=y_bin, weight=w, enable_categorical=True)
    d_reg = xgb.DMatrix(tr_pos[feat_cols], label=tr_pos["log_sales"], weight=w[pos_m], enable_categorical=True)
    d_te = xgb.DMatrix(te_df[feat_cols], enable_categorical=True)

    seed_preds = []
    for sd in seeds:
        bst_clf = xgb.train({
            "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
            "learning_rate": 0.04, "max_depth": 7, "subsample": 0.80, "colsample_bytree": 0.65,
            "min_child_weight": 60, "reg_alpha": 0.5, "reg_lambda": 5.0, "max_cat_to_onehot": 6,
            "seed": sd, "nthread": -1,
        }, d_clf, num_boost_round=650)
        p_pos = bst_clf.predict(d_te).astype(np.float64)

        bst_reg = xgb.train({
            "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist",
            "learning_rate": 0.03, "max_depth": 8, "subsample": 0.80, "colsample_bytree": 0.55,
            "min_child_weight": 100, "reg_alpha": 1.0, "reg_lambda": 10.0, "max_cat_to_onehot": 6,
            "seed": sd + 100, "nthread": -1,
        }, d_reg, num_boost_round=1200)
        mu_pos = np.clip(bst_reg.predict(d_te).astype(np.float64), 0.0, None)
        seed_preds.append(p_pos * mu_pos)
    return np.mean(seed_preds, axis=0)


def fit_predict_cb_hurdle(tr_fit: pd.DataFrame, te_df: pd.DataFrame, feat_cols: List[str], cat_cols: List[str]) -> np.ndarray:
    w = exp_decay_weight(tr_fit["date"], 120.0)
    y_bin = (tr_fit["sales"].to_numpy() > 0).astype(np.int32)
    tr_X, te_X = tr_fit[feat_cols].copy(), te_df[feat_cols].copy()
    for cc in cat_cols:
        tr_X[cc] = tr_X[cc].astype(str)
        te_X[cc] = te_X[cc].astype(str)

    clf = CatBoostClassifier(iterations=650, learning_rate=0.07, depth=6, l2_leaf_reg=6.0, random_seed=42, thread_count=-1, verbose=False)
    clf.fit(tr_X, y_bin, cat_features=cat_cols, sample_weight=w)
    p_pos = clf.predict_proba(te_X)[:, 1].astype(np.float64)

    pos_m = y_bin == 1
    reg = CatBoostRegressor(iterations=850, learning_rate=0.07, depth=6, l2_leaf_reg=6.0, loss_function="RMSE", random_seed=142, thread_count=-1, verbose=False)
    reg.fit(tr_X.iloc[pos_m], tr_fit["log_sales"].iloc[pos_m], cat_features=cat_cols, sample_weight=w[pos_m])
    mu_pos = np.clip(reg.predict(te_X).astype(np.float64), 0.0, None)
    return p_pos * mu_pos


def fit_predict_ridge(tr_fit: pd.DataFrame, te_df: pd.DataFrame) -> np.ndarray:
    num_cols = [
        "orig_dow_ewm_4", "orig_ewm_015", "orig_rmean_28",
        "log1p_promo", "promo_rolling_mean_7", "promo_store_sum", "is_payday",
        "is_payday_minus_1", "is_payday_plus_1", "is_month_end",
        "is_holiday", "is_nat_holiday_eve", "is_school_season",
        "fourier_sin_7_1", "fourier_cos_7_1", "fourier_sin_7_2", "fourier_cos_7_2",
        "fourier_sin_30_1", "fourier_cos_30_1", "yoy_dow_mean_3", "yoy_adjusted_anchor",
    ]
    te_pred = np.zeros(len(te_df), dtype=np.float64)
    tr_fam, te_fam = tr_fit["family"].astype(str).to_numpy(), te_df["family"].astype(str).to_numpy()
    for fam in sorted(np.unique(te_fam)):
        tr_sub, te_sub = tr_fit.iloc[tr_fam == fam], te_df.iloc[te_fam == fam]
        w = exp_decay_weight(tr_sub["date"], 120.0)
        tr_cat = pd.DataFrame({
            "store_nbr": tr_sub["store_nbr"].astype(str),
            "dow": tr_sub["dayofweek"].astype(str),
            "st_school": tr_sub["store_nbr"].astype(str) + "_" + tr_sub["is_school_season"].astype(str),
            "pay_me": tr_sub["is_payday"].astype(str) + "_" + tr_sub["is_month_end"].astype(str),
        })
        te_cat = pd.DataFrame({
            "store_nbr": te_sub["store_nbr"].astype(str),
            "dow": te_sub["dayofweek"].astype(str),
            "st_school": te_sub["store_nbr"].astype(str) + "_" + te_sub["is_school_season"].astype(str),
            "pay_me": te_sub["is_payday"].astype(str) + "_" + te_sub["is_month_end"].astype(str),
        })
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        c_tr, c_te = ohe.fit_transform(tr_cat), ohe.transform(te_cat)
        x_tr, x_te = tr_sub[num_cols].to_numpy(dtype=np.float32), te_sub[num_cols].to_numpy(dtype=np.float32)
        meds = np.where(np.isnan(np.nanmedian(x_tr, axis=0)), 0.0, np.nanmedian(x_tr, axis=0))
        for m in (x_tr, x_te):
            nm = np.isnan(m)
            if nm.any():
                m[nm] = np.take(meds, np.where(nm)[1])
        sc_num = StandardScaler()
        X_tr = np.hstack([sc_num.fit_transform(x_tr), c_tr])
        X_te = np.hstack([sc_num.transform(x_te), c_te])
        mdl = Ridge(alpha=60.0, random_state=42)
        mdl.fit(X_tr, tr_sub["log_sales"].to_numpy(dtype=np.float32), sample_weight=w)
        te_pred[te_fam == fam] = np.clip(mdl.predict(X_te), 0.0, None).astype(np.float64)
    return te_pred


class TabularResNet(nn.Module):
    def __init__(self, cat_dims, n_cont, hidden=256):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n_cat, min(16, (n_cat + 1) // 2 + 2)) for n_cat in cat_dims])
        in_dim = sum(e.embedding_dim for e in self.embs) + n_cont
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(), nn.Dropout(0.15),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x_cat, x_cont, anchor):
        e = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        h = self.in_proj(torch.cat(e + [x_cont], dim=1))
        h = self.act(h + self.block1(h))
        return anchor + self.head(h).squeeze(-1)


def _build_anchor(df: pd.DataFrame) -> np.ndarray:
    a1 = df["orig_dow_ewm_4"].to_numpy(dtype=np.float32)
    a2 = df["orig_ewm_015"].to_numpy(dtype=np.float32)
    a3 = df["orig_rmean_14"].to_numpy(dtype=np.float32)
    v1, v2 = ~np.isnan(a1), ~np.isnan(a2)
    anchor = np.where(v1 & v2, 0.55 * a1 + 0.45 * a2, np.where(v2, a2, np.where(v1, a1, a3)))
    return np.nan_to_num(anchor, nan=0.0).astype(np.float32)


def fit_predict_nn(tr_fit: pd.DataFrame, te_df: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], seeds: List[int]) -> np.ndarray:
    cont_cols = [c for c in feat_cols if c not in cat_cols]
    tr_cats, te_cats, cat_dims = [], [], []
    for c in cat_cols:
        tr_c = tr_fit[c].cat.codes.to_numpy(dtype=np.int64)
        te_c = te_df[c].cat.codes.to_numpy(dtype=np.int64)
        tr_cats.append(tr_c); te_cats.append(te_c)
        cat_dims.append(max(int(tr_c.max()), int(te_c.max())) + 1)
    tr_cat_mat, te_cat_mat = np.column_stack(tr_cats), np.column_stack(te_cats)

    tr_cont = tr_fit[cont_cols].to_numpy(dtype=np.float32).copy()
    te_cont = te_df[cont_cols].to_numpy(dtype=np.float32).copy()
    meds = np.nanmedian(tr_cont, axis=0)
    meds = np.where(np.isnan(meds), 0.0, meds)
    for mat in (tr_cont, te_cont):
        nm = np.isnan(mat)
        if nm.any():
            mat[nm] = np.take(meds, np.where(nm)[1])
    scaler = StandardScaler()
    tr_cont = np.clip(scaler.fit_transform(tr_cont), -10.0, 10.0).astype(np.float32)
    te_cont = np.clip(scaler.transform(te_cont), -10.0, 10.0).astype(np.float32)

    tr_anc, te_anc = _build_anchor(tr_fit), _build_anchor(te_df)
    w_tr = exp_decay_weight(tr_fit["date"], 90.0)
    w_tr = (w_tr / np.mean(w_tr)).astype(np.float32)
    y_tr = tr_fit["log_sales"].to_numpy(dtype=np.float32)

    te_cat_t, te_cont_t, te_anc_t = torch.from_numpy(te_cat_mat), torch.from_numpy(te_cont), torch.from_numpy(te_anc)
    seed_preds = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        dl = DataLoader(TensorDataset(torch.from_numpy(tr_cat_mat), torch.from_numpy(tr_cont), torch.from_numpy(tr_anc), torch.from_numpy(y_tr), torch.from_numpy(w_tr)), batch_size=8192, shuffle=True)
        mdl = TabularResNet(cat_dims, len(cont_cols), hidden=256)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8)
        for _ in range(8):
            mdl.train()
            for bc, bx, ba, by, bw in dl:
                opt.zero_grad()
                loss = torch.mean(bw * (mdl(bc, bx, ba) - by) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sched.step()
        mdl.eval()
        with torch.no_grad():
            preds = [mdl(te_cat_t[s:s+16384], te_cont_t[s:s+16384], te_anc_t[s:s+16384]).numpy() for s in range(0, len(te_df), 16384)]
            seed_preds.append(np.clip(np.concatenate(preds), 0.0, None).astype(np.float64))
    return np.mean(seed_preds, axis=0)


def main():
    t_start = time.time()
    raw_test = pd.read_csv(PROJECT_ROOT / "data" / "test.csv", parse_dates=["date"])
    test_keys = raw_test[["id", "store_nbr", "family", "date"]].copy()
    test_keys["store_nbr"] = test_keys["store_nbr"].astype(int)
    test_keys["family"] = test_keys["family"].astype(str)
    test_start = pd.Timestamp("2017-08-16")
    d_off = ((test_keys["date"] - test_start).dt.days + 1).to_numpy()

    def load_or_run(name: str, fn):
        p = CACHE_DIR / f"v5_test_{name}.npy"
        if p.exists():
            arr = np.load(p)
            assert len(arr) == len(test_keys)
            print(f"[CACHE] Loaded {name} from {p.name}", flush=True)
            return arr
        tf = time.time()
        print(f"\n>>> Training {name} ...", flush=True)
        arr = fn()
        assert len(arr) == len(test_keys) and np.isfinite(arr).all()
        np.save(p, arr)
        print(f"<<< Finished & cached {name} in {time.time() - tf:.1f}s (mean log1p={arr.mean():.4f})", flush=True)
        return arr

    # Check if any pure-panel models still need computation
    pure_names = ["Clean_Glob_14", "Clean_Fam_14", "Clean_4B_14", "Clean_Fam_3B_14", "Clean_4B_15", "Clean_XGB_15", "Clean_CB_16"]
    preds = {}
    if any(not (CACHE_DIR / f"v5_test_{n}.npy").exists() for n in pure_names):
        panel = build_base_panel(str(PROJECT_ROOT / "data"))

        # h=16 (2014-05-01+): powers Glob_14, Fam_14, and back half of 4B_14 & Fam_3B_14!
        if any(not (CACHE_DIR / f"v5_test_{n}.npy").exists() for n in ["Clean_Glob_14", "Clean_Fam_14", "Clean_4B_14", "Clean_Fam_3B_14", "Clean_4B_15", "Clean_XGB_15"]):
            tr14, te14, fc14, cc14 = extract_horizon_features(panel, horizon=16, start_date="2014-05-01")
            tr14_clean = tr14.iloc[build_clean_open_mask(tr14)]

            preds["Clean_Glob_14"] = load_or_run("Clean_Glob_14", lambda: align_to_test_keys(te14, fit_predict_lgb_global_hurdle(tr14_clean, te14, fc14, cc14, 180.0, [333, 1333, 2333], 700, 1350), test_keys))
            preds["Clean_Fam_14"] = load_or_run("Clean_Fam_14", lambda: align_to_test_keys(te14, fit_predict_lgb_fam_hurdle(tr14_clean, te14, fc14, cc14, 200.0, [101, 1101, 2101]), test_keys))

            if any(not (CACHE_DIR / f"v5_test_{n}.npy").exists() for n in ["Clean_4B_15", "Clean_XGB_15"]):
                tr15 = tr14[tr14["date"] >= "2015-01-01"]
                te15 = te14
                tr15_clean = tr15.iloc[build_clean_open_mask(tr15)]
                preds["Clean_XGB_15"] = load_or_run("Clean_XGB_15", lambda: align_to_test_keys(te15, fit_predict_xgb_hurdle(tr15_clean, te15, fc14, [777, 1777]), test_keys))
                h16_15_cache = CACHE_DIR / "v5_test_helper_h16_15.npy"
                if not (CACHE_DIR / "v5_test_Clean_4B_15.npy").exists():
                    if h16_15_cache.exists():
                        h16_15 = np.load(h16_15_cache)
                    else:
                        print(">>> Training Clean_Glob_15 (for Clean_4B_15 days 9..16) ...", flush=True)
                        h16_15 = align_to_test_keys(te15, fit_predict_lgb_global_hurdle(tr15_clean, te15, fc14, cc14, 150.0, [433, 1433], 650, 1250), test_keys)
                        np.save(h16_15_cache, h16_15)
            del tr14, tr14_clean
            gc.collect()

        # CatBoost (2016-01-01+, h=16)
        if not (CACHE_DIR / "v5_test_Clean_CB_16.npy").exists():
            tr16, te16, fc16, cc16 = extract_horizon_features(panel, horizon=16, start_date="2016-01-01")
            tr16_clean = tr16.iloc[build_clean_open_mask(tr16)]
            preds["Clean_CB_16"] = load_or_run("Clean_CB_16", lambda: align_to_test_keys(te16, fit_predict_cb_hurdle(tr16_clean, te16, fc16, cc16), test_keys))
            del tr16, tr16_clean
            gc.collect()

        # Multi-horizon buckets h=2, h=4, h=8
        if any(not (CACHE_DIR / f"v5_test_{n}.npy").exists() for n in ["Clean_4B_14", "Clean_Fam_3B_14", "Clean_4B_15"]):
            p_4b14 = preds["Clean_Glob_14"].copy()
            p_f3b14 = preds["Clean_Fam_14"].copy()
            p_4b15 = np.load(CACHE_DIR / "v5_test_helper_h16_15.npy").copy() if not (CACHE_DIR / "v5_test_Clean_4B_15.npy").exists() else np.load(CACHE_DIR / "v5_test_Clean_4B_15.npy")

            for safe_h in (2, 4, 8):
                print(f"\n>>> Extracting horizon h={safe_h} for multi-bucket pillars ...", flush=True)
                tr_h, te_h, fc_h, cc_h = extract_horizon_features(panel, horizon=safe_h, start_date="2014-05-01")
                tr_h_14_clean = tr_h.iloc[build_clean_open_mask(tr_h)]

                if safe_h in (2, 4, 8) and not (CACHE_DIR / "v5_test_Clean_4B_14.npy").exists():
                    offs = [1, 2] if safe_h == 2 else ([3, 4] if safe_h == 4 else [5, 6, 7, 8])
                    dts = [test_start + pd.Timedelta(days=d - 1) for d in offs]
                    te_sub = te_h[te_h["date"].isin(dts)]
                    sub_p = align_to_test_keys(te_sub, fit_predict_lgb_global_hurdle(tr_h_14_clean, te_sub, fc_h, cc_h, 180.0, [700 + safe_h, 1700 + safe_h], 650, 1250), test_keys[np.isin(d_off, offs)])
                    p_4b14[np.isin(d_off, offs)] = sub_p

                if safe_h in (4, 8) and not (CACHE_DIR / "v5_test_Clean_Fam_3B_14.npy").exists():
                    offs = [1, 2, 3, 4] if safe_h == 4 else [5, 6, 7, 8]
                    dts = [test_start + pd.Timedelta(days=d - 1) for d in offs]
                    te_sub = te_h[te_h["date"].isin(dts)]
                    sub_p = align_to_test_keys(te_sub, fit_predict_lgb_fam_hurdle(tr_h_14_clean, te_sub, fc_h, cc_h, 200.0, [101 + safe_h, 1101 + safe_h]), test_keys[np.isin(d_off, offs)])
                    p_f3b14[np.isin(d_off, offs)] = sub_p

                if safe_h in (2, 4, 8) and not (CACHE_DIR / "v5_test_Clean_4B_15.npy").exists():
                    offs = [1, 2] if safe_h == 2 else ([3, 4] if safe_h == 4 else [5, 6, 7, 8])
                    dts = [test_start + pd.Timedelta(days=d - 1) for d in offs]
                    te_sub = te_h[te_h["date"].isin(dts)]
                    tr_h_15 = tr_h[tr_h["date"] >= "2015-01-01"]
                    tr_h_15_clean = tr_h_15.iloc[build_clean_open_mask(tr_h_15)]
                    sub_p = align_to_test_keys(te_sub, fit_predict_lgb_global_hurdle(tr_h_15_clean, te_sub, fc_h, cc_h, 150.0, [800 + safe_h, 1800 + safe_h], 650, 1250), test_keys[np.isin(d_off, offs)])
                    p_4b15[np.isin(d_off, offs)] = sub_p
                    del tr_h_15, tr_h_15_clean

                del tr_h, tr_h_14_clean
                gc.collect()

            preds["Clean_4B_14"] = load_or_run("Clean_4B_14", lambda: p_4b14)
            preds["Clean_Fam_3B_14"] = load_or_run("Clean_Fam_3B_14", lambda: p_f3b14)
            preds["Clean_4B_15"] = load_or_run("Clean_4B_15", lambda: p_4b15)

        del panel
        gc.collect()

    # Load any pure-panel cached models
    for n in pure_names:
        if n not in preds:
            preds[n] = np.load(CACHE_DIR / f"v5_test_{n}.npy")

    # GlitchFix panel ONLY for linear / neural pillars (Ridge & NN)
    if any(not (CACHE_DIR / f"v5_test_{n}.npy").exists() for n in ["Clean_GF_Ridge_15", "Clean_GF_NN_16"]):
        panel_gf = build_base_panel_glitchfix(str(PROJECT_ROOT / "data"))
        if not (CACHE_DIR / "v5_test_Clean_GF_Ridge_15.npy").exists():
            tr15g, te15g, _, _ = extract_horizon_features(panel_gf, horizon=16, start_date="2015-01-01")
            tr15g_c = tr15g.iloc[build_clean_open_mask(tr15g)]
            preds["Clean_GF_Ridge_15"] = load_or_run("Clean_GF_Ridge_15", lambda: align_to_test_keys(te15g, fit_predict_ridge(tr15g_c, te15g), test_keys))
            del tr15g, tr15g_c
            gc.collect()
        if not (CACHE_DIR / "v5_test_Clean_GF_NN_16.npy").exists():
            tr16g, te16g, fc16g, cc16g = extract_horizon_features(panel_gf, horizon=16, start_date="2016-01-01")
            tr16g_c = tr16g.iloc[build_clean_open_mask(tr16g)]
            preds["Clean_GF_NN_16"] = load_or_run("Clean_GF_NN_16", lambda: align_to_test_keys(te16g, fit_predict_nn(tr16g_c, te16g, fc16g, cc16g, [42, 2026, 777]), test_keys))
            del tr16g, tr16g_c
            gc.collect()
        del panel_gf
        gc.collect()

    for n in WEIGHTS:
        if n not in preds:
            preds[n] = np.load(CACHE_DIR / f"v5_test_{n}.npy")

    # Blend in log1p space with normalized verified Global L2=0.005 weights
    w_sum = sum(WEIGHTS.values())
    blend_log = np.zeros(len(test_keys), dtype=np.float64)
    for name, w in WEIGHTS.items():
        blend_log += (w / w_sum) * np.clip(preds[name], 0.0, None)
    pred_sales = np.clip(np.expm1(blend_log), 0.0, None)

    assert len(pred_sales) == 28512
    assert np.isfinite(pred_sales).all() and (pred_sales >= 0).all()

    sub = pd.DataFrame({"id": test_keys["id"].astype(int), "sales": pred_sales})
    sample_sub = pd.read_csv(PROJECT_ROOT / "data" / "sample_submission.csv")
    assert sub.shape == sample_sub.shape
    assert (sub["id"].to_numpy() == sample_sub["id"].to_numpy()).all()
    for fname in ["submission.csv", "submission_final.csv", "submission_v5_hurdle.csv"]:
        out_path = SUB_DIR / fname
        sub.to_csv(out_path, index=False)
        print(f"[SAVED] {out_path}")

    # Verification summary vs V3 (0.39725) & Test sanity checks
    v3_path = SUB_DIR / "submission_v3_hurdle.csv"
    v3 = pd.read_csv(v3_path) if v3_path.exists() else None
    chk = test_keys.assign(v5=pred_sales)
    if v3 is not None:
        chk["v3"] = v3["sales"].to_numpy()
    print(f"\n=== V5 Submission Summary (Total Time: {(time.time() - t_start) / 60:.1f} min) ===")
    print(f"Rows={len(sub)}, Mean={pred_sales.mean():.2f}, Median={np.median(pred_sales):.2f}, Min={pred_sales.min():.4f}, Max={pred_sales.max():.2f}, <0.01={(pred_sales < 0.01).sum()}")

    print("\n--- Store 8 Glitch Check (Aug 22 vs Aug 29 [promo=0]) ---")
    s8 = chk[(chk["store_nbr"] == 8) & (chk["date"].isin(pd.to_datetime(["2017-08-22", "2017-08-29"])))]
    print(s8.groupby("date")[["v5"] + (["v3"] if v3 is not None else [])].sum().round(1).to_string())

    print("\n--- Aug 17 Stores [7, 8, 24, 42] (promo=1 glitch) vs Aug 24 ---")
    au17 = chk[(chk["store_nbr"].isin([7, 8, 24, 42])) & (chk["date"].isin(pd.to_datetime(["2017-08-17", "2017-08-24"])))]
    print(au17.groupby(["store_nbr", "date"])[["v5"] + (["v3"] if v3 is not None else [])].sum().round(1).to_string())

    print("\n--- SCHOOL AND OFFICE SUPPLIES Daily Sum (Aug 16..31) ---")
    sch = chk[chk["family"] == "SCHOOL AND OFFICE SUPPLIES"].groupby("date")[["v5"] + (["v3"] if v3 is not None else [])].sum().round(1)
    print(sch.to_string())


if __name__ == "__main__":
    main()
