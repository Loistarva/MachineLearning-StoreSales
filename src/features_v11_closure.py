"""
Store Sales V11 Complete Store Closure Masking, Causal Interpolation & Sparse18 Engine
======================================================================================
Upgrades src.features_v4 cleanly without altering V6-V10 reproducibility:
  1. Complete Store Closure + Partial-Outage Masking:
     - Masks all zero-sales store-days, pre-opening periods, Jan 1, Dec 25, AND severe
       partial outages (0 < st_sales < 0.15 * causal store_median measured < med_cutoff)
       in `is_store_open_day` (so build_clean_train_mask sets sample_weight = 0).
  2. Strictly Causal Closure Interpolation (mat_log_interp):
     - Forward pass up to train_end_date filling closed/outage cells causally from
       t-7 -> t-14 -> t-21 -> t-28 -> t-1 -> 0.0 (leaving Test dates untouched as NaN).
     - Recomputes continuous rolling/EWM/DOW/deseasonalized/cross-series matrices from
       mat_log_interp while preserving true intermittency metrics (zero_ratio_*, ewm_zero_015,
       dow_zero_*, days_since_pos, pos_*) on closure-masked mat_sales_clean (NaN on closures).
     - Recovers Store 18 & Store 25 Aug-Oct 2016 renovation YoY via causal 2-year blend
       (0.5 * mat_log_interp[t-364] + 0.5 * mat_log_interp[t-728]) whenever 1y prior was closed.
  3. Surgical Sparse18 Intermittent-Demand Feature Helper & Earthquake-Dampened Seasonal Decay.
"""

import warnings
from typing import Dict, List

import numpy as np
import pandas as pd

from src.cv_utils_v6 import G_CORE_V4
from src.features_v2 import STORE_OPENINGS, _compute_dow_stats
from src.features_v4 import build_base_panel_v4

SPARSE18_SURGICAL_FEATS: List[str] = [
    "log1p_days_since_pos",
    "nonzero_rate_14d",
    "nonzero_rate_28d",
    "nonzero_rate_56d",
    "orig_ewm_zero_015",
    "orig_dow_zero_4",
    "orig_pos_ewm_015",
    "croston_log_ewm",
    "store_promo_spillover",
    "store_promo_vs_dow_ratio",
]


def seasonal_exp_decay_v11(
    dates: pd.Series,
    target_doy: int,
    halflife: float = 240.0,
    alpha: float = 2.0,
    xmas_down: float = 0.4,
    eq_down: float = 0.35,
) -> np.ndarray:
    """Strictly causal recency decay boosted near target_doy, dampened on Dec-Jan & April 2016 earthquake."""
    d_ago = (dates.max() - dates).dt.days.to_numpy(dtype=np.float32)
    w = np.exp(-np.log(2.0) * d_ago / float(halflife))
    if alpha > 0.0:
        doy = dates.dt.dayofyear.to_numpy(dtype=np.float32)
        c_sim = np.maximum(0.0, np.cos(2.0 * np.pi * (doy - float(target_doy)) / 365.25))
        w = w * (1.0 + float(alpha) * (c_sim ** 2))
    if xmas_down < 1.0:
        m = dates.dt.month.to_numpy()
        d = dates.dt.day.to_numpy()
        is_xmas = ((m == 12) & (d >= 18)) | ((m == 1) & (d <= 5))
        w = np.where(is_xmas, w * float(xmas_down), w)
    if eq_down < 1.0:
        is_eq = (dates >= pd.Timestamp("2016-04-16")) & (dates <= pd.Timestamp("2016-05-16"))
        w = np.where(is_eq.to_numpy(), w * float(eq_down), w)
    return w.astype(np.float32)


def add_sparse18_surgical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds verified surgical intermittent-demand features for Sparse18 models."""
    d = df.copy()
    d["nonzero_rate_14d"] = (1.0 - d["orig_zero_ratio_14"].fillna(0.5)).astype(np.float32)
    d["nonzero_rate_28d"] = (1.0 - d["orig_zero_ratio_28"].fillna(0.5)).astype(np.float32)
    d["nonzero_rate_56d"] = (1.0 - d["orig_zero_ratio_56"].fillna(0.5)).astype(np.float32)
    d["croston_log_ewm"] = (
        (1.0 - d["orig_ewm_zero_015"].fillna(0.5)) * d["orig_pos_ewm_015"].fillna(0.0)
    ).astype(np.float32)
    st_tot = np.expm1(d["promo_store_sum"].to_numpy(dtype=np.float32))
    own_p = d["onpromotion"].to_numpy(dtype=np.float32)
    d["store_promo_spillover"] = np.log1p(np.maximum(st_tot - own_p, 0.0)).astype(np.float32)
    return d


def build_base_panel_v11(
    data_dir: str = "data",
    promo_mode: str = "raw",
    med_cutoff: str = "2017-05-01",
    partial_ratio: float = 0.15,
) -> Dict:
    """
    Wraps build_base_panel_v4 and upgrades closure masking, causal interpolation across
    closures/outages, cross-series clean aggregates, and Store 18/25 YoY 2-year recovery.
    """
    panel = build_base_panel_v4(data_dir=data_dir, promo_mode=promo_mode)
    df_grid = panel["df_grid"]
    n_dates = panel["n_dates"]
    n_series = panel["n_series"]
    all_dates = pd.DatetimeIndex(panel["all_dates"])
    unique_stores = panel["unique_stores"]
    train_end_dt = pd.Timestamp("2017-08-15")
    train_end_idx = int(np.where(all_dates <= train_end_dt)[0][-1])

    # Series ordering along mat_log columns matches df_grid sorted by (store_nbr, family, date)
    st_ids = df_grid["store_nbr"].to_numpy(dtype=np.int32).reshape(n_series, n_dates)[:, 0]
    sales_raw_mat = df_grid["sales"].to_numpy(dtype=np.float32, copy=True).reshape(n_series, n_dates).T
    open_mat_flat = df_grid["is_store_open_day"].to_numpy(dtype=np.int8, copy=True).reshape(n_series, n_dates).T
    mat_log_clean = panel["mat_log"].to_numpy(dtype=np.float32, copy=True)

    # Strict causal store medians measured strictly on < med_cutoff
    med_cut_mask = all_dates < pd.Timestamp(med_cutoff)
    partial_mask_mat = np.zeros((n_dates, n_series), dtype=bool)
    store_open_mat = np.ones((n_dates, len(unique_stores)), dtype=bool)
    is_jan1 = (all_dates.month == 1) & (all_dates.day == 1)
    is_dec25 = (all_dates.month == 12) & (all_dates.day == 25)
    open_map = {int(st): pd.Timestamp(dt) for st, dt in STORE_OPENINGS.items()}

    n_partial_st_days = 0
    for si, st in enumerate(unique_stores):
        scols = st_ids == st
        st_sum = np.nansum(sales_raw_mat[:, scols], axis=1)
        pos_med_vals = st_sum[med_cut_mask & (st_sum > 0)]
        st_med = float(np.median(pos_med_vals)) if len(pos_med_vals) > 0 else 0.0
        bad_partial = (np.arange(n_dates) <= train_end_idx) & (st_sum > 0) & (st_sum < partial_ratio * st_med)
        n_partial_st_days += int(bad_partial.sum())
        if bad_partial.any():
            partial_mask_mat[np.ix_(bad_partial, scols)] = True
            mat_log_clean[np.ix_(bad_partial, scols)] = np.nan
            open_mat_flat[np.ix_(bad_partial, scols)] = 0

        open_dt = open_map.get(int(st), pd.Timestamp("2013-01-01"))
        bad_store = (
            (np.arange(n_dates) <= train_end_idx)
            & ((all_dates < open_dt) | is_jan1 | is_dec25 | (st_sum <= 1e-3) | bad_partial)
        )
        store_open_mat[bad_store, si] = False

    closed_full_st_days = int((~store_open_mat[: train_end_idx + 1]).sum()) - n_partial_st_days
    df_grid["is_store_open_day"] = open_mat_flat.T.reshape(-1)
    panel["store_open_mat"] = store_open_mat

    # Strictly causal closure interpolation on mat_log (t=0..train_end_idx only!)
    mat_log_interp = mat_log_clean.copy()
    for t in range(train_end_idx + 1):
        na_m = np.isnan(mat_log_interp[t])
        if na_m.any():
            filled = np.full(int(na_m.sum()), np.nan, dtype=np.float32)
            for lag in (7, 14, 21, 28, 1):
                if t - lag >= 0:
                    cand = mat_log_interp[t - lag, na_m]
                    need = np.isnan(filled)
                    filled[need] = cand[need]
            mat_log_interp[t, na_m] = np.nan_to_num(filled, nan=0.0)

    mat_interp_df = pd.DataFrame(mat_log_interp, index=panel["mat_log"].index, columns=panel["mat_log"].columns, dtype=np.float32)
    panel["mat_log"] = mat_interp_df
    panel["mat_log_clean_only"] = pd.DataFrame(mat_log_clean, index=panel["mat_log"].index, columns=panel["mat_log"].columns, dtype=np.float32)

    # Recompute continuous rolling/EWM/DOW/deseas orig_mats cleanly over interpolated closures
    # while KEEPING zero_ratio/days_since_pos/pos_* untouched on closure-masked mat_sales_clean!
    om = panel["orig_mats"]
    om["ewm_05"] = mat_interp_df.ewm(alpha=0.50, min_periods=1).mean().astype(np.float32)
    om["ewm_03"] = mat_interp_df.ewm(alpha=0.30, min_periods=1).mean().astype(np.float32)
    om["ewm_015"] = mat_interp_df.ewm(alpha=0.15, min_periods=1).mean().astype(np.float32)
    om["ewm_005"] = mat_interp_df.ewm(alpha=0.05, min_periods=1).mean().astype(np.float32)
    om["rmean_7"] = mat_interp_df.rolling(7, min_periods=1).mean().astype(np.float32)
    om["rmean_14"] = mat_interp_df.rolling(14, min_periods=1).mean().astype(np.float32)
    om["rmean_28"] = mat_interp_df.rolling(28, min_periods=1).mean().astype(np.float32)
    om["rmean_56"] = mat_interp_df.rolling(56, min_periods=1).mean().astype(np.float32)
    om["rmean_112"] = mat_interp_df.rolling(112, min_periods=1).mean().astype(np.float32)
    om["rmedian_14"] = mat_interp_df.rolling(14, min_periods=1).median().astype(np.float32)
    om["rmedian_28"] = mat_interp_df.rolling(28, min_periods=1).median().astype(np.float32)
    om["rq25_28"] = mat_interp_df.rolling(28, min_periods=1).quantile(0.25).astype(np.float32)
    om["rq75_28"] = mat_interp_df.rolling(28, min_periods=1).quantile(0.75).astype(np.float32)
    om["rstd_7"] = mat_interp_df.rolling(7, min_periods=1).std().fillna(0.0).astype(np.float32)
    om["rstd_28"] = mat_interp_df.rolling(28, min_periods=1).std().fillna(0.0).astype(np.float32)
    om["rmin_28"] = mat_interp_df.rolling(28, min_periods=1).min().astype(np.float32)
    om["rmax_28"] = mat_interp_df.rolling(28, min_periods=1).max().astype(np.float32)

    resid_28 = mat_interp_df - om["rmean_28"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dow_eff_arr = np.nanmean(
            np.stack([resid_28.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0),
            axis=0,
        )
        om.update(_compute_dow_stats(mat_interp_df))
    dow_eff_df = pd.DataFrame(dow_eff_arr, index=mat_interp_df.index, columns=mat_interp_df.columns, dtype=np.float32).fillna(0.0)
    deseas_log = mat_interp_df - dow_eff_df.shift(7).fillna(0.0)
    om["dow_effect_28"] = dow_eff_df
    om["deseas_ewm_04"] = deseas_log.ewm(alpha=0.40, min_periods=1).mean().astype(np.float32)
    om["deseas_ewm_02"] = deseas_log.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
    om["deseas_ewm_008"] = deseas_log.ewm(alpha=0.08, min_periods=1).mean().astype(np.float32)
    om["deseas_rmean_7"] = deseas_log.rolling(7, min_periods=1).mean().astype(np.float32)

    # Recover YoY lags cleanly using mat_log_interp + causal 2-year blend when 1y prior was closed!
    clean_df = pd.DataFrame(mat_log_clean, dtype=np.float32)

    def _yoy_recover(lag1y: int, lag2y: int) -> np.ndarray:
        v1 = mat_interp_df.shift(lag1y).to_numpy(dtype=np.float32)
        c1 = clean_df.shift(lag1y).to_numpy(dtype=np.float32)
        c2 = clean_df.shift(lag2y).to_numpy(dtype=np.float32)
        need_blend = np.isnan(c1) & (~np.isnan(c2))
        out = np.where(need_blend, 0.5 * np.nan_to_num(v1, nan=c2) + 0.5 * c2, v1)
        return out.T.reshape(-1).astype(np.float32)

    yoy_364 = _yoy_recover(364, 728)
    yoy_357 = _yoy_recover(357, 721)
    yoy_371 = _yoy_recover(371, 735)
    df_grid["yoy_lag_364"] = yoy_364
    df_grid["yoy_lag_357"] = yoy_357
    df_grid["yoy_lag_371"] = yoy_371
    df_grid["yoy_lag_365"] = _yoy_recover(365, 730)
    df_grid["yoy_lag_728"] = clean_df.shift(728).to_numpy(dtype=np.float32).T.reshape(-1)
    df_grid["yoy_window_15"] = om["rmean_14"].shift(357).to_numpy(dtype=np.float32).T.reshape(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df_grid["yoy_dow_mean_3"] = np.nanmean(np.vstack([yoy_357, yoy_364, yoy_371]), axis=0).astype(np.float32)

    # Recompute cross-series aggregates excluding partial outages
    df_grid["_v11_clean_log"] = mat_log_clean.T.reshape(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fam_daily = df_grid.groupby(["date", "family"], observed=True)["_v11_clean_log"].mean().unstack("family")
        panel["fam_ewm"] = fam_daily.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
        panel["fam_rm7"] = fam_daily.rolling(7, min_periods=1).mean().astype(np.float32)
        panel["fam_rm28"] = fam_daily.rolling(28, min_periods=1).mean().astype(np.float32)
        panel["fam_dow_df"] = pd.DataFrame(
            np.nanmean(np.stack([fam_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=fam_daily.index, columns=fam_daily.columns, dtype=np.float32,
        )

        st_daily = df_grid.groupby(["date", "store_nbr"], observed=True)["_v11_clean_log"].mean().unstack("store_nbr")
        panel["st_ewm"] = st_daily.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
        panel["st_dow_df"] = pd.DataFrame(
            np.nanmean(np.stack([st_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=st_daily.index, columns=st_daily.columns, dtype=np.float32,
        )

        sf_daily = df_grid.groupby(["date", "state", "family"], observed=True)["_v11_clean_log"].mean().unstack(["state", "family"])
        panel["sf_ewm"] = sf_daily.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
        panel["sf_rm7"] = sf_daily.rolling(7, min_periods=1).mean().astype(np.float32)
        panel["sf_rm28"] = sf_daily.rolling(28, min_periods=1).mean().astype(np.float32)
        panel["sf_dow_df"] = pd.DataFrame(
            np.nanmean(np.stack([sf_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=sf_daily.index, columns=sf_daily.columns, dtype=np.float32,
        )
        sf_yoy_df = sf_daily.shift(364).astype(np.float32)

        cf_daily = df_grid.groupby(["date", "cluster", "family"], observed=True)["_v11_clean_log"].mean().unstack(["cluster", "family"])
        panel["cf_ewm"] = cf_daily.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
        panel["cf_dow_df"] = pd.DataFrame(
            np.nanmean(np.stack([cf_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=cf_daily.index, columns=cf_daily.columns, dtype=np.float32,
        )

        tf_daily = df_grid.groupby(["date", "type", "family"], observed=True)["_v11_clean_log"].mean().unstack(["type", "family"])
        panel["tf_dow_df"] = pd.DataFrame(
            np.nanmean(np.stack([tf_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=tf_daily.index, columns=tf_daily.columns, dtype=np.float32,
        )

    sf_yoy_s = sf_yoy_df.stack(level=[0, 1], future_stack=True).rename("sf_yoy_364").reset_index()
    sf_yoy_s["state"] = sf_yoy_s["state"].astype(str)
    sf_yoy_s["family"] = sf_yoy_s["family"].astype(str)
    df_grid["state_str"] = df_grid["state"].astype(str)
    df_grid["family_str"] = df_grid["family"].astype(str)
    sf_yoy_s = sf_yoy_s.rename(columns={"state": "state_str", "family": "family_str"})
    df_grid = df_grid.drop(columns=["sf_yoy_364", "_v11_clean_log"]).merge(
        sf_yoy_s, on=["date", "state_str", "family_str"], how="left"
    ).drop(columns=["state_str", "family_str"])
    panel["df_grid"] = df_grid

    print(
        f"[features_v11] Closure Masking & Causal Interp ready: "
        f"full_zero_closure_st_days={closed_full_st_days}, partial_outage_st_days={n_partial_st_days}",
        flush=True,
    )
    return panel
