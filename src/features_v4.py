"""
Store Sales - Time Series Forecasting
Next-Gen Vectorized Multi-Horizon Feature Engineering Engine (v4 - V6 Super-Pipeline)
======================================================================================
Strictly zero-leakage, memory-efficient (float32), vectorized (< 10s base panel).

Key Upgrades over features_v2 / features_v3:
  1. Complete Closure Masking in sales_clean:
     - Masks pre-opening periods (STORE_OPENINGS), Jan 1, Dec 25, AND all full-store
       zero-sales renovation/closure days (e.g. Store 18 2016-08-15..2016-12-02,
       Store 25 2016-08-22..2016-10-26, Stores 1, 12, 14, 17, 24, 30, 43) as NaN
       BEFORE computing any rolling, EWMA, DOW, YoY, zero-ratio, or cross-series matrix.
  2. Algorithmic Promo Anomaly Handling (promo_mode = 'raw' | 'dropout_fix' | 'full_fix'):
     - 'dropout_fix': Repairs isolated single-day store promo dropouts (p <= 3 when
       adjacent days >= 20 on open stores) using causal 0.6*p(t-7) + 0.4*p(t-14).
     - 'full_fix': Also detects chain-wide catalog promo broadcast dumps
       (>= 16 families having >= 50 stores with promo > 0; triggers ONLY on 2017-08-16
       in the entire 2013-2017 dataset) and caps each cell at round(0.5*p(t-7)+0.5*p(t+7)),
       preserving real single-store mega-promos (e.g. 2017-08-30 Stores 10,16,36 & 08-31 Store 33).
     - Boundary-safe promo_lead_1 / promo_lead_2: replaces unknown boundary leads
       (> val_end_date) with same next-weekday promo from 1 week earlier (shift(6)/shift(5)).
  3. Clean Holiday & Calendar Parsing:
     - Strictly separates true Holidays/Transfers/Bridges from Events, Additional, Work Days.
     - Adds post-payday days 1-3/16-18, effective_payday (Friday before weekend payday),
       long weekends, and complete Sierra/Amazonia & Costa school season flags.
  4. Deseasonalized Level & Momentum + Promo-Conditioned Historical Sales:
     - Causal 28-day DOW profile + deseasonalized EWMAs -> anchor_deseas & anchor_deseas_fast.
     - Causal promo-conditioned sales EWMAs (when promo>0 vs promo==0) -> promo_lift_hist.
  5. Richer Cross-Sectional & Multi-Year Anchors:
     - Cluster x Family, Store Type x Family, State x Family (incl. sf_yoy_364),
       plus 2-year YoY fallback (yoy_lag_728) for stores closed 1 year prior.
  6. Exact Horizon Evaluation Extractor:
     - extract_eval_exact_horizon() aligns every day d=1..16 to exact horizon h=d
       and exact k_dow in {7, 14, 21}.
"""

import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.features_v2 import STORE_OPENINGS, _compute_days_since_positive, _compute_dow_stats


SIERRA_AMAZON_STATES = [
    "Pichincha", "Cotopaxi", "Tungurahua", "Imbabura",
    "Chimborazo", "Pastaza", "Morona Santiago", "Bolivar", "Azuay", "Loja",
]
COSTA_STATES = [
    "Guayas", "Manabi", "El Oro", "Los Rios",
    "Esmeraldas", "Santa Elena", "Santo Domingo de los Tsachilas",
]


def _repair_promotions(
    df_grid: pd.DataFrame,
    n_dates: int,
    n_series: int,
    all_dates: pd.DatetimeIndex,
    train_end_date: pd.Timestamp,
    promo_mode: str,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Applies algorithmic promotion repair according to promo_mode."""
    promo_raw = df_grid["onpromotion"].to_numpy(dtype=np.float32)
    dropout_flag = np.zeros(len(df_grid), dtype=np.int8)
    if promo_mode == "raw":
        df_grid["is_promo_dropout_repaired"] = dropout_flag
        return df_grid, promo_raw.reshape(n_series, n_dates).T

    promo_mat = promo_raw.copy().reshape(n_series, n_dates).T  # (n_dates, n_series)
    sales_raw_mat = df_grid["sales"].to_numpy(dtype=np.float32).reshape(n_series, n_dates).T
    store_ids = df_grid["store_nbr"].to_numpy(dtype=np.int32).reshape(n_series, n_dates)[:, 0]
    fam_ids = df_grid["family"].astype(str).to_numpy().reshape(n_series, n_dates)[:, 0]
    dates_vec = pd.DatetimeIndex(all_dates)

    not_jan1_d = ~((dates_vec.month == 1) & (dates_vec.day == 1))
    not_dec25_d = ~((dates_vec.month == 12) & (dates_vec.day == 25))
    after_promo_era = dates_vec >= pd.Timestamp("2014-05-01")
    open_map = {st: pd.Timestamp(dt) for st, dt in STORE_OPENINGS.items()}

    # Identify closed store-days in train so we never repair a genuinely closed store
    with np.errstate(all="ignore"):
        train_date_mask = dates_vec <= train_end_date
        st_open_mat = np.ones((n_dates, len(np.unique(store_ids))), dtype=bool)

    unique_stores = np.unique(store_ids)
    dropout_mat = np.zeros_like(promo_mat, dtype=np.int8)
    repaired_dropouts = 0
    if promo_mode in ("dropout_fix", "full_fix", "test_fix"):
        for st in unique_stores:
            st_cols = store_ids == st
            st_open_dt = open_map.get(int(st), pd.Timestamp("2013-01-01"))
            st_daily_p = promo_mat[:, st_cols].sum(axis=1)
            st_daily_s = np.nansum(sales_raw_mat[:, st_cols], axis=1)
            is_open_d = (dates_vec >= st_open_dt) & not_jan1_d & not_dec25_d
            is_open_d = is_open_d & ((~train_date_mask) | (st_daily_s > 1e-3))
            if promo_mode == "test_fix":
                is_open_d = is_open_d & (~train_date_mask)

            p_lag1 = np.roll(st_daily_p, 1)
            p_lag1[0] = 0.0
            p_lead1 = np.roll(st_daily_p, -1)
            p_lead1[-1] = 0.0

            glitch_d = (
                after_promo_era
                & is_open_d
                & (st_daily_p <= 3.0)
                & (p_lag1 >= 20.0)
                & (p_lead1 >= 20.0)
            )
            for d_i in np.where(glitch_d)[0]:
                lag7 = promo_mat[d_i - 7, st_cols] if d_i >= 7 else 0.0
                lag14 = promo_mat[d_i - 14, st_cols] if d_i >= 14 else lag7
                base = np.round(0.6 * lag7 + 0.4 * lag14).astype(np.float32)
                promo_mat[d_i, st_cols] = np.maximum(promo_mat[d_i, st_cols], base)
                dropout_mat[d_i, st_cols] = 1
                repaired_dropouts += 1

    repaired_broadcast = 0
    if promo_mode in ("full_fix", "broadcast_only", "test_fix"):
        # Detect chain-wide catalog broadcast dumps: >=16 families have >=50 stores with promo>0
        unique_fams = np.unique(fam_ids)
        fam_store_pos = np.zeros((n_dates, len(unique_fams)), dtype=np.int32)
        for fi, fam in enumerate(unique_fams):
            f_cols = fam_ids == fam
            fam_store_pos[:, fi] = (promo_mat[:, f_cols] > 0).sum(axis=1)
        n_fams_broad = (fam_store_pos >= 50).sum(axis=1)
        broad_idx = np.where((dates_vec >= pd.Timestamp("2016-01-01")) & (n_fams_broad >= 16))[0]

        for d_i in broad_idx:
            p_prev = promo_mat[d_i - 7] if d_i >= 7 else promo_mat[d_i]
            has_next = (d_i + 7 < n_dates) and ((d_i + 7) not in broad_idx)
            if has_next:
                ref = np.round(0.5 * p_prev + 0.5 * promo_mat[d_i + 7]).astype(np.float32)
            else:
                ref = p_prev.astype(np.float32)
            promo_mat[d_i] = np.minimum(promo_mat[d_i], ref)
            repaired_broadcast += 1

    print(
        f"[features_v4] Promo mode='{promo_mode}': "
        f"repaired {repaired_dropouts} store-day dropouts, {repaired_broadcast} broadcast days."
    )
    df_grid["onpromotion"] = promo_mat.T.reshape(-1)
    df_grid["is_promo_dropout_repaired"] = dropout_mat.T.reshape(-1)
    return df_grid, promo_mat


def _add_exogenous_features_v4(
    df: pd.DataFrame,
    raw_stores: pd.DataFrame,
    raw_oil: pd.DataFrame,
    raw_holidays: pd.DataFrame,
) -> pd.DataFrame:
    df = df.merge(raw_stores, on="store_nbr", how="left")

    d = df["date"]
    df["year"] = d.dt.year.astype(np.int16)
    df["month"] = d.dt.month.astype(np.int8)
    df["day"] = d.dt.day.astype(np.int8)
    df["dayofweek"] = d.dt.dayofweek.astype(np.int8)
    df["dayofyear"] = d.dt.dayofyear.astype(np.int16)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(np.int8)
    df["is_month_start"] = d.dt.is_month_start.astype(np.int8)
    df["is_month_end"] = d.dt.is_month_end.astype(np.int8)

    for k in [1, 2, 3]:
        df[f"fourier_sin_7_{k}"] = np.sin(2 * np.pi * k * df["dayofweek"] / 7.0).astype(np.float32)
        df[f"fourier_cos_7_{k}"] = np.cos(2 * np.pi * k * df["dayofweek"] / 7.0).astype(np.float32)
    for k in [1, 2]:
        df[f"fourier_sin_30_{k}"] = np.sin(2 * np.pi * k * (df["day"] - 1) / 30.4).astype(np.float32)
        df[f"fourier_cos_30_{k}"] = np.cos(2 * np.pi * k * (df["day"] - 1) / 30.4).astype(np.float32)
    for k in [1, 2, 3, 4, 5]:
        df[f"fourier_sin_365_{k}"] = np.sin(2 * np.pi * k * (df["dayofyear"] - 1) / 365.25).astype(np.float32)
        df[f"fourier_cos_365_{k}"] = np.cos(2 * np.pi * k * (df["dayofyear"] - 1) / 365.25).astype(np.float32)

    # Enhanced Ecuadorian Payday Features
    days_in_m = d.dt.days_in_month
    day = df["day"]
    dow = df["dayofweek"]
    df["is_payday"] = ((day == 15) | (df["is_month_end"] == 1)).astype(np.int8)
    df["is_midmonth_payday"] = (day == 15).astype(np.int8)
    df["is_month_end_payday"] = df["is_month_end"].astype(np.int8)
    df["days_to_eom"] = (days_in_m - day).astype(np.int8)
    df["days_to_next_payday"] = np.where(day <= 15, 15 - day, days_in_m - day).astype(np.int8)
    df["days_since_last_payday"] = np.where(day < 15, day, day - 15).astype(np.int8)
    df["is_payday_minus_1"] = (df["days_to_next_payday"] == 1).astype(np.int8)
    df["is_payday_plus_1"] = (df["days_since_last_payday"] == 1).astype(np.int8)
    df["is_payday_plus_2"] = (df["days_since_last_payday"] == 2).astype(np.int8)
    df["is_payday_window"] = ((df["days_since_last_payday"] <= 2) | (df["days_to_next_payday"] <= 1)).astype(np.int8)
    df["is_post_payday_1_3"] = day.isin([1, 2, 3, 16, 17, 18]).astype(np.int8)
    # Effective payday: Friday before a weekend 15th or weekend month-end
    df["effective_payday"] = (
        (df["is_payday"] == 1)
        | ((dow == 4) & (df["days_to_next_payday"].isin([1, 2])))
    ).astype(np.int8)

    # Store age (days open)
    open_map = {st: pd.Timestamp(dt) for st, dt in STORE_OPENINGS.items()}
    open_dt = df["store_nbr"].map(lambda s: open_map.get(s, pd.Timestamp("2013-01-01")))
    days_open = np.maximum((d - open_dt).dt.days.to_numpy(dtype=np.float32), 0.0)
    df["log1p_store_age"] = np.log1p(days_open).astype(np.float32)

    # Earthquake decay (2016-04-16)
    eq_date = pd.Timestamp("2016-04-16")
    days_since_eq = (d - eq_date).dt.days
    state_w = np.where(
        df["state"].isin(["Manabi", "Guayas"]), 2.0,
        np.where(df["state"].isin(["Esmeraldas", "Pichincha", "Santo Domingo de los Tsachilas"]), 1.5, 1.0),
    )
    df["earthquake_decay"] = np.where(
        d >= eq_date, state_w * np.exp(-np.maximum(days_since_eq, 0) / 30.0), 0.0
    ).astype(np.float32)
    df["is_earthquake_window"] = ((d >= eq_date) & (days_since_eq <= 30)).astype(np.int8)

    # Oil features (daily calendar ffill/bfill)
    min_d, max_d = df["date"].min(), df["date"].max()
    cal = pd.DataFrame({"date": pd.date_range(min_d, max_d)})
    oil_m = cal.merge(raw_oil, on="date", how="left")
    oil_m["oil_price"] = oil_m["dcoilwtico"].ffill().bfill().astype(np.float32)
    oil_m["oil_rolling_mean_7"] = oil_m["oil_price"].rolling(7, min_periods=1).mean().astype(np.float32)
    oil_m["oil_rolling_mean_30"] = oil_m["oil_price"].rolling(30, min_periods=1).mean().astype(np.float32)
    oil_m["oil_rolling_std_30"] = oil_m["oil_price"].rolling(30, min_periods=1).std().fillna(0.0).astype(np.float32)
    oil_m["oil_diff_30"] = (oil_m["oil_price"] - oil_m["oil_rolling_mean_30"]).astype(np.float32)
    oil_m["oil_lag_16"] = oil_m["oil_price"].shift(16).bfill().astype(np.float32)
    df = df.merge(
        oil_m[["date", "oil_price", "oil_rolling_mean_7", "oil_rolling_mean_30", "oil_rolling_std_30", "oil_diff_30", "oil_lag_16"]],
        on="date", how="left",
    )

    # Clean Holiday Parsing (strictly separating true Holidays/Transfers/Bridges from Events/Additional/WorkDay)
    hols = raw_holidays.copy()
    active_hols = hols[~hols["transferred"]].copy()
    true_hol_rows = active_hols[active_hols["type"].isin(["Holiday", "Transfer", "Bridge"])]
    non_work_rows = active_hols[active_hols["type"] != "Work Day"]

    nat_true = true_hol_rows[true_hol_rows["locale"] == "National"][["date"]].drop_duplicates()
    nat_true["is_true_nat_holiday"] = 1
    df = df.merge(nat_true, on="date", how="left")
    df["is_true_nat_holiday"] = df["is_true_nat_holiday"].fillna(0).astype(np.int8)

    reg_true = non_work_rows[non_work_rows["locale"] == "Regional"][["date", "locale_name"]].drop_duplicates()
    reg_true.columns = ["date", "state"]
    reg_true["is_regional_holiday"] = 1
    df = df.merge(reg_true, on=["date", "state"], how="left")
    df["is_regional_holiday"] = df["is_regional_holiday"].fillna(0).astype(np.int8)

    loc_true = non_work_rows[non_work_rows["locale"] == "Local"][["date", "locale_name"]].drop_duplicates()
    loc_true.columns = ["date", "city"]
    loc_true["is_local_holiday"] = 1
    df = df.merge(loc_true, on=["date", "city"], how="left")
    df["is_local_holiday"] = df["is_local_holiday"].fillna(0).astype(np.int8)

    ev_rows = active_hols[active_hols["type"] == "Event"][["date"]].drop_duplicates()
    ev_rows["is_event"] = 1
    df = df.merge(ev_rows, on="date", how="left")
    df["is_event"] = df["is_event"].fillna(0).astype(np.int8)

    add_rows = active_hols[active_hols["type"] == "Additional"][["date"]].drop_duplicates()
    add_rows["is_additional_holiday"] = 1
    df = df.merge(add_rows, on="date", how="left")
    df["is_additional_holiday"] = df["is_additional_holiday"].fillna(0).astype(np.int8)

    wd_rows = active_hols[active_hols["type"] == "Work Day"][["date"]].drop_duplicates()
    wd_rows["is_work_day"] = 1
    df = df.merge(wd_rows, on="date", how="left")
    df["is_work_day"] = df["is_work_day"].fillna(0).astype(np.int8)

    df["is_true_holiday"] = (
        (df["is_true_nat_holiday"] == 1)
        | (df["is_regional_holiday"] == 1)
        | (df["is_local_holiday"] == 1)
    ).astype(np.int8)

    nat_dates = np.sort(nat_true["date"].to_numpy())
    cal_dates = cal["date"].to_numpy()
    idx_next = np.searchsorted(nat_dates, cal_dates, side="left")
    days_to_hol = np.full(len(cal_dates), 30, dtype=np.int16)
    vn = idx_next < len(nat_dates)
    days_to_hol[vn] = np.minimum(
        ((nat_dates[idx_next[vn]] - cal_dates[vn]) / np.timedelta64(1, "D")).astype(np.int32), 30
    )
    idx_prev = np.searchsorted(nat_dates, cal_dates, side="right") - 1
    days_since_hol = np.full(len(cal_dates), 30, dtype=np.int16)
    vp = idx_prev >= 0
    days_since_hol[vp] = np.minimum(
        ((cal_dates[vp] - nat_dates[idx_prev[vp]]) / np.timedelta64(1, "D")).astype(np.int32), 30
    )
    cal["days_to_next_nat_holiday"] = days_to_hol.astype(np.int8)
    cal["days_since_last_nat_holiday"] = days_since_hol.astype(np.int8)
    cal["is_nat_holiday_eve"] = (days_to_hol == 1).astype(np.int8)
    cal_dow = cal["date"].dt.dayofweek
    cal["is_long_weekend"] = (
        (cal_dow >= 5)
        & ((cal["days_since_last_nat_holiday"] <= 2) | (cal["days_to_next_nat_holiday"] <= 2))
    ).astype(np.int8)
    df = df.merge(
        cal[["date", "days_to_next_nat_holiday", "days_since_last_nat_holiday", "is_nat_holiday_eve", "is_long_weekend"]],
        on="date", how="left",
    )

    # School season (complete Sierra/Amazonia + Costa)
    is_school_fam = df["family"] == "SCHOOL AND OFFICE SUPPLIES"
    df["is_sierra_school"] = np.where(
        is_school_fam & df["month"].isin([8, 9]) & df["state"].isin(SIERRA_AMAZON_STATES), 1, 0
    ).astype(np.int8)
    df["is_costa_school"] = np.where(
        is_school_fam & df["month"].isin([4, 5]) & df["state"].isin(COSTA_STATES), 1, 0
    ).astype(np.int8)
    # Smooth progress inside Sierra Aug-Sep school ramp (Aug 1 = 0.0 -> Sep 30 = 1.0)
    aug_start = pd.to_datetime(df["year"].astype(str) + "-08-01")
    ramp = np.clip((d - aug_start).dt.days.to_numpy(dtype=np.float32) / 60.0, 0.0, 1.0)
    df["school_doy_progress"] = np.where(df["is_sierra_school"] == 1, ramp, 0.0).astype(np.float32)

    return df


def _add_promotion_features_v4(df: pd.DataFrame, promo_mat: np.ndarray) -> pd.DataFrame:
    """Computes strictly non-boundary-leaking promotion features (leads handled per val_end_date at extraction)."""
    p_df = pd.DataFrame(promo_mat)  # (n_dates, n_series)

    def _flat(m_df: pd.DataFrame) -> np.ndarray:
        return m_df.to_numpy(dtype=np.float32).T.reshape(-1)

    df["log1p_promo"] = np.log1p(df["onpromotion"]).astype(np.float32)
    df["has_promo"] = (df["onpromotion"] > 0).astype(np.int8)
    df["school_x_promo"] = ((df["is_sierra_school"] | df["is_costa_school"]).astype(np.float32) * df["log1p_promo"]).astype(np.float32)

    df["promo_lag_1"] = _flat(p_df.shift(1).fillna(0.0))
    df["promo_lag_7"] = _flat(p_df.shift(7).fillna(0.0))
    df["promo_lag_14"] = _flat(p_df.shift(14).fillna(0.0))
    df["promo_lag_16"] = _flat(p_df.shift(16).fillna(0.0))

    df["promo_rolling_mean_7"] = _flat(p_df.rolling(7, min_periods=1).mean())
    df["promo_rolling_mean_14"] = _flat(p_df.rolling(14, min_periods=1).mean())
    df["promo_rolling_mean_28"] = _flat(p_df.rolling(28, min_periods=1).mean())
    df["promo_ratio"] = (df["onpromotion"] / (df["promo_rolling_mean_28"] + 1.0)).astype(np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p_dow = np.nanmean(np.stack([p_df.shift(7 * i).to_numpy(dtype=np.float32) for i in range(1, 5)], axis=0), axis=0)
    p_dow_flat = np.where(np.isnan(p_dow), 0.0, p_dow).T.reshape(-1)
    df["promo_dow_mean_4"] = p_dow_flat
    df["promo_dow_ratio"] = (df["onpromotion"] / (df["promo_dow_mean_4"] + 1.0)).astype(np.float32)
    df["promo_diff_dow"] = (df["log1p_promo"] - np.log1p(df["promo_dow_mean_4"])).astype(np.float32)
    df["promo_diff_lag1"] = (df["log1p_promo"] - np.log1p(df["promo_lag_1"])).astype(np.float32)

    fam_promo = df.groupby(["date", "family"], observed=True)["onpromotion"].transform("sum").astype(np.float32)
    store_promo = df.groupby(["date", "store_nbr"], observed=True)["onpromotion"].transform("sum").astype(np.float32)
    df["promo_family_sum"] = np.log1p(fam_promo).astype(np.float32)
    df["promo_store_sum"] = np.log1p(store_promo).astype(np.float32)
    df["promo_family_share"] = (df["onpromotion"] / (fam_promo + 1.0)).astype(np.float32)

    # Store total promo vs store's own 4-week same-DOW promo mean (captures Stores 10,16,33,36 real mega-promo events)
    st_p_mat = df["onpromotion"].to_numpy(dtype=np.float32).reshape(promo_mat.shape[1], promo_mat.shape[0]).T
    # Aggregate store totals on (n_dates, n_stores) via pandas for clarity & exactness
    st_daily_p = df.groupby(["date", "store_nbr"], observed=True)["onpromotion"].sum().unstack("store_nbr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st_dow_p = np.nanmean(np.stack([st_daily_p.shift(7 * i).to_numpy(dtype=np.float32) for i in range(1, 5)], axis=0), axis=0)
    st_dow_p_df = pd.DataFrame(np.where(np.isnan(st_dow_p), 0.0, st_dow_p), index=st_daily_p.index, columns=st_daily_p.columns)
    st_ratio_df = (st_daily_p / (st_dow_p_df + 1.0)).astype(np.float32)
    st_ratio_long = st_ratio_df.stack().rename("store_promo_vs_dow_ratio").reset_index()
    df = df.merge(st_ratio_long, on=["date", "store_nbr"], how="left")
    df["store_promo_vs_dow_ratio"] = df["store_promo_vs_dow_ratio"].fillna(1.0).astype(np.float32)

    return df


def _compute_series_age(sales_mat: np.ndarray) -> np.ndarray:
    """Vectorized log1p(days since first positive sale) across (n_dates, n_series)."""
    n_dates, n_series = sales_mat.shape
    first_pos_idx = np.full(n_series, n_dates, dtype=np.int32)
    for j in range(n_series):
        pos = np.where((~np.isnan(sales_mat[:, j])) & (sales_mat[:, j] > 0))[0]
        if len(pos) > 0:
            first_pos_idx[j] = pos[0]
    t_idx = np.arange(n_dates, dtype=np.int32)[:, None]
    age = np.maximum(t_idx - first_pos_idx[None, :], 0).astype(np.float32)
    return np.log1p(age).astype(np.float32)


def build_base_panel_v4(data_dir: str = "data", promo_mode: str = "full_fix") -> Dict:
    """
    Loads data once and precomputes all closure-masked origin matrices & exogenous features.
    """
    t0 = time.time()
    data_path = Path(data_dir)
    print(f"[features_v4] Loading raw files from {data_path} (promo_mode='{promo_mode}')...")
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
    assert len(df_grid) == n_series * n_dates

    # Store daily sales in train (used both for closure masking in sales_clean AND CleanTrain mask)
    st_daily_sales = df_grid.groupby(["date", "store_nbr"], observed=True)["sales"].transform("sum").to_numpy(dtype=np.float32)

    # Algorithmic promo repair
    df_grid, promo_mat = _repair_promotions(df_grid, n_dates, n_series, all_dates, train_end_date, promo_mode)

    # Complete closure masking in sales_clean (NaN on pre-open, Jan 1, Dec 25, AND all full-store zero-sale closures!)
    sales_clean = df_grid["sales"].to_numpy(dtype=np.float32).copy()
    dates_arr = df_grid["date"].to_numpy()
    stores_arr = df_grid["store_nbr"].to_numpy()

    is_jan1 = (df_grid["date"].dt.month == 1) & (df_grid["date"].dt.day == 1)
    is_dec25 = (df_grid["date"].dt.month == 12) & (df_grid["date"].dt.day == 25)
    is_closed_train = (df_grid["date"] <= train_end_date) & (st_daily_sales <= 1e-3)
    mask_preopen = np.zeros(len(df_grid), dtype=bool)
    for st, open_str in STORE_OPENINGS.items():
        open_dt = np.datetime64(pd.Timestamp(open_str))
        mask_preopen |= (stores_arr == st) & (dates_arr < open_dt)

    closed_mask = mask_preopen | is_jan1.to_numpy() | is_dec25.to_numpy() | is_closed_train.to_numpy()
    sales_clean[closed_mask] = np.nan

    df_grid["is_store_open_day"] = (~closed_mask).astype(np.int8)
    log_sales_clean = np.log1p(sales_clean).astype(np.float32)
    df_grid["log_sales"] = np.log1p(df_grid["sales"]).astype(np.float32)

    # Add exogenous & promotion features
    df_grid = _add_exogenous_features_v4(df_grid, raw_stores, raw_oil, raw_holidays)
    df_grid = _add_promotion_features_v4(df_grid, promo_mat)

    mat_sales = sales_clean.reshape(n_series, n_dates).T
    mat_log = pd.DataFrame(log_sales_clean.reshape(n_series, n_dates).T)

    # Positive-only log sales matrix (NaN whenever sales == 0 or closed)
    pos_log_clean = np.where((~np.isnan(sales_clean)) & (sales_clean > 0), log_sales_clean, np.nan).astype(np.float32)
    mat_pos_log = pd.DataFrame(pos_log_clean.reshape(n_series, n_dates).T)

    # Promo-conditioned historical log sales (strictly causal ffill)
    p_pos_mask = (~np.isnan(mat_sales)) & (promo_mat > 0)
    p_neg_mask = (~np.isnan(mat_sales)) & (promo_mat == 0)
    mat_log_promo = pd.DataFrame(np.where(p_pos_mask, log_sales_clean.reshape(n_series, n_dates).T, np.nan))
    mat_log_nopromo = pd.DataFrame(np.where(p_neg_mask, log_sales_clean.reshape(n_series, n_dates).T, np.nan))

    orig_mats = {}
    orig_mats["series_age"] = pd.DataFrame(_compute_series_age(mat_sales), dtype=np.float32)
    orig_mats["ewm_05"] = mat_log.ewm(alpha=0.50, min_periods=1).mean().astype(np.float32)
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
    orig_mats["rq25_28"] = mat_log.rolling(28, min_periods=1).quantile(0.25).astype(np.float32)
    orig_mats["rq75_28"] = mat_log.rolling(28, min_periods=1).quantile(0.75).astype(np.float32)
    orig_mats["rstd_7"] = mat_log.rolling(7, min_periods=1).std().fillna(0.0).astype(np.float32)
    orig_mats["rstd_28"] = mat_log.rolling(28, min_periods=1).std().fillna(0.0).astype(np.float32)
    orig_mats["rmin_28"] = mat_log.rolling(28, min_periods=1).min().astype(np.float32)
    orig_mats["rmax_28"] = mat_log.rolling(28, min_periods=1).max().astype(np.float32)

    # Conditional positive magnitude & promo-conditioned means
    orig_mats["pos_rmean_28"] = mat_pos_log.rolling(28, min_periods=1).mean().ffill().astype(np.float32)
    orig_mats["pos_ewm_015"] = mat_pos_log.ewm(alpha=0.15, min_periods=1).mean().ffill().astype(np.float32)
    orig_mats["sales_when_promo"] = mat_log_promo.ewm(alpha=0.15, min_periods=1).mean().ffill().astype(np.float32)
    orig_mats["sales_when_nopromo"] = mat_log_nopromo.ewm(alpha=0.15, min_periods=1).mean().ffill().astype(np.float32)

    # Causal Deseasonalized Level & Momentum
    resid_28 = mat_log - orig_mats["rmean_28"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dow_eff_arr = np.nanmean(
            np.stack([resid_28.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0),
            axis=0,
        )
    dow_eff_df = pd.DataFrame(dow_eff_arr, index=mat_log.index, columns=mat_log.columns, dtype=np.float32).fillna(0.0)
    deseas_log = mat_log - dow_eff_df.shift(7).fillna(0.0)
    orig_mats["dow_effect_28"] = dow_eff_df
    orig_mats["deseas_ewm_04"] = deseas_log.ewm(alpha=0.40, min_periods=1).mean().astype(np.float32)
    orig_mats["deseas_ewm_02"] = deseas_log.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
    orig_mats["deseas_ewm_008"] = deseas_log.ewm(alpha=0.08, min_periods=1).mean().astype(np.float32)
    orig_mats["deseas_rmean_7"] = deseas_log.rolling(7, min_periods=1).mean().astype(np.float32)

    # Same-DOW stats
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        orig_mats.update(_compute_dow_stats(mat_log))
        dp4 = np.nanmean(np.stack([mat_pos_log.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0)
    orig_mats["dow_pos_mean_4"] = pd.DataFrame(dp4, index=mat_log.index, columns=mat_log.columns, dtype=np.float32)

    # Zero / intermittency matrices
    is_zero_df = pd.DataFrame(np.where(np.isnan(mat_sales), np.nan, (mat_sales == 0).astype(np.float32)))
    orig_mats["zero_ratio_7"] = is_zero_df.rolling(7, min_periods=1).mean().astype(np.float32)
    orig_mats["zero_ratio_14"] = is_zero_df.rolling(14, min_periods=1).mean().astype(np.float32)
    orig_mats["zero_ratio_28"] = is_zero_df.rolling(28, min_periods=1).mean().astype(np.float32)
    orig_mats["zero_ratio_56"] = is_zero_df.rolling(56, min_periods=1).mean().astype(np.float32)
    orig_mats["zero_ratio_112"] = is_zero_df.rolling(112, min_periods=1).mean().astype(np.float32)
    orig_mats["ewm_zero_015"] = is_zero_df.ewm(alpha=0.15, min_periods=1).mean().astype(np.float32)
    orig_mats["days_since_pos"] = pd.DataFrame(_compute_days_since_positive(mat_sales, cap=120), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z4 = np.nanmean(np.stack([is_zero_df.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0)
        z8 = np.nanmean(np.stack([is_zero_df.shift(7 * i).to_numpy(dtype=np.float32) for i in range(8)], axis=0), axis=0)
    orig_mats["dow_zero_4"] = pd.DataFrame(z4, index=mat_log.index, columns=mat_log.columns, dtype=np.float32)
    orig_mats["dow_zero_8"] = pd.DataFrame(z8, index=mat_log.index, columns=mat_log.columns, dtype=np.float32)

    # Cross-series aggregations
    print("[features_v4] Computing cross-series (Family, Store, State-Family, Cluster-Family, Type-Family, Trans) matrices...")
    df_grid["clean_log_sales"] = log_sales_clean
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        fam_daily = df_grid.groupby(["date", "family"], observed=True)["clean_log_sales"].mean().unstack("family")
        fam_ewm = fam_daily.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
        fam_rm7 = fam_daily.rolling(7, min_periods=1).mean().astype(np.float32)
        fam_rm28 = fam_daily.rolling(28, min_periods=1).mean().astype(np.float32)
        fam_dow_df = pd.DataFrame(
            np.nanmean(np.stack([fam_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=fam_daily.index, columns=fam_daily.columns, dtype=np.float32,
        )

        st_daily = df_grid.groupby(["date", "store_nbr"], observed=True)["clean_log_sales"].mean().unstack("store_nbr")
        st_ewm = st_daily.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
        st_dow_df = pd.DataFrame(
            np.nanmean(np.stack([st_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=st_daily.index, columns=st_daily.columns, dtype=np.float32,
        )

        sf_daily = df_grid.groupby(["date", "state", "family"], observed=True)["clean_log_sales"].mean().unstack(["state", "family"])
        sf_ewm = sf_daily.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
        sf_rm7 = sf_daily.rolling(7, min_periods=1).mean().astype(np.float32)
        sf_rm28 = sf_daily.rolling(28, min_periods=1).mean().astype(np.float32)
        sf_dow_df = pd.DataFrame(
            np.nanmean(np.stack([sf_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=sf_daily.index, columns=sf_daily.columns, dtype=np.float32,
        )
        sf_yoy_df = sf_daily.shift(364).astype(np.float32)

        cf_daily = df_grid.groupby(["date", "cluster", "family"], observed=True)["clean_log_sales"].mean().unstack(["cluster", "family"])
        cf_ewm = cf_daily.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
        cf_dow_df = pd.DataFrame(
            np.nanmean(np.stack([cf_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=cf_daily.index, columns=cf_daily.columns, dtype=np.float32,
        )

        tf_daily = df_grid.groupby(["date", "type", "family"], observed=True)["clean_log_sales"].mean().unstack(["type", "family"])
        tf_dow_df = pd.DataFrame(
            np.nanmean(np.stack([tf_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=tf_daily.index, columns=tf_daily.columns, dtype=np.float32,
        )

        tr_piv = raw_trans.pivot(index="date", columns="store_nbr", values="transactions").reindex(all_dates)
        tr_piv.index.name = "date"
        for st, open_str in STORE_OPENINGS.items():
            if st in tr_piv.columns:
                tr_piv.loc[tr_piv.index < pd.Timestamp(open_str), st] = np.nan
        tr_piv = tr_piv.where(tr_piv > 0, np.nan)
        tr_log = np.log1p(tr_piv)
        tr_ewm = tr_log.ewm(alpha=0.20, min_periods=1).mean().astype(np.float32)
        tr_rm7 = tr_log.rolling(7, min_periods=1).mean().astype(np.float32)
        tr_rm28 = tr_log.rolling(28, min_periods=1).mean().astype(np.float32)
        tr_dow_df = pd.DataFrame(
            np.nanmean(np.stack([tr_log.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0),
            index=tr_log.index, columns=tr_log.columns, dtype=np.float32,
        )

    # Store 52 dummy mask
    s52_dummy = (df_grid["store_nbr"] == 52) & (df_grid["date"] < pd.Timestamp("2017-04-20"))

    def _flat(m_df: pd.DataFrame) -> np.ndarray:
        return m_df.to_numpy(dtype=np.float32).T.reshape(-1)

    yoy_364 = _flat(mat_log.shift(364))
    yoy_365 = _flat(mat_log.shift(365))
    yoy_357 = _flat(mat_log.shift(357))
    yoy_371 = _flat(mat_log.shift(371))
    yoy_728 = _flat(mat_log.shift(728))
    df_grid["yoy_lag_364"] = yoy_364
    df_grid["yoy_lag_365"] = yoy_365
    df_grid["yoy_lag_357"] = yoy_357
    df_grid["yoy_lag_371"] = yoy_371
    df_grid["yoy_lag_728"] = yoy_728
    df_grid["yoy_window_15"] = _flat(orig_mats["rmean_14"].shift(357))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        df_grid["yoy_dow_mean_3"] = np.nanmean(np.vstack([yoy_357, yoy_364, yoy_371]), axis=0).astype(np.float32)

    # State-family YoY mapped directly onto df_grid (since shift 364 is safe for any h <= 16)
    sf_yoy_s = sf_yoy_df.stack(level=[0, 1], future_stack=True).rename("sf_yoy_364").reset_index()
    sf_yoy_s["state"] = sf_yoy_s["state"].astype(str)
    sf_yoy_s["family"] = sf_yoy_s["family"].astype(str)
    df_grid = df_grid.merge(sf_yoy_s, on=["date", "state", "family"], how="left")

    df_grid = df_grid.drop(columns=["clean_log_sales"])

    cat_cols = ["store_nbr", "family", "city", "state", "type", "cluster"]
    for col in cat_cols:
        df_grid[col] = df_grid[col].astype("category")

    print(f"[features_v4] Base panel ready in {time.time() - t0:.2f}s (rows={len(df_grid):,}).")
    return {
        "df_grid": df_grid,
        "mat_log": mat_log,
        "promo_mat": pd.DataFrame(promo_mat, index=all_dates),
        "orig_mats": orig_mats,
        "fam_ewm": fam_ewm,
        "fam_rm7": fam_rm7,
        "fam_rm28": fam_rm28,
        "fam_dow_df": fam_dow_df,
        "st_ewm": st_ewm,
        "st_dow_df": st_dow_df,
        "sf_ewm": sf_ewm,
        "sf_rm7": sf_rm7,
        "sf_rm28": sf_rm28,
        "sf_dow_df": sf_dow_df,
        "cf_ewm": cf_ewm,
        "cf_dow_df": cf_dow_df,
        "tf_dow_df": tf_dow_df,
        "tr_ewm": tr_ewm,
        "tr_rm7": tr_rm7,
        "tr_rm28": tr_rm28,
        "tr_dow_df": tr_dow_df,
        "s52_dummy": s52_dummy,
        "n_series": n_series,
        "n_dates": n_dates,
        "all_dates": all_dates,
        "unique_stores": unique_stores,
        "unique_families": unique_families,
        "cat_cols": cat_cols,
    }


def _apply_boundary_safe_promo_leads(
    df: pd.DataFrame,
    promo_mat_df: pd.DataFrame,
    val_end_date: Optional[str],
    date_mask: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Computes promo_lead_1, promo_lead_2, and promo_lead_sum_3 strictly respecting val_end_date:
    on dates where t+1 > val_end_date (or t+2 > val_end_date), replaces unknown future promo
    with same next-weekday promo from 1 week earlier (shift(6) / shift(5)), never 0 or future leak!
    """
    v_end = pd.Timestamp(val_end_date) if val_end_date is not None else promo_mat_df.index.max()
    lead1_raw = promo_mat_df.shift(-1)
    lead2_raw = promo_mat_df.shift(-2)
    lag6 = promo_mat_df.shift(6).fillna(0.0)
    lag5 = promo_mat_df.shift(5).fillna(0.0)

    d_idx = promo_mat_df.index
    use_l1_fallback = d_idx >= v_end
    use_l2_fallback = d_idx >= (v_end - pd.Timedelta(days=1))

    l1_mat = lead1_raw.to_numpy(dtype=np.float32).copy()
    l2_mat = lead2_raw.to_numpy(dtype=np.float32).copy()
    l1_mat[use_l1_fallback] = lag6.to_numpy(dtype=np.float32)[use_l1_fallback]
    l2_mat[use_l2_fallback] = lag5.to_numpy(dtype=np.float32)[use_l2_fallback]
    l1_mat = np.nan_to_num(l1_mat, nan=0.0)
    l2_mat = np.nan_to_num(l2_mat, nan=0.0)

    l1_flat = l1_mat.T.reshape(-1)
    l2_flat = l2_mat.T.reshape(-1)
    if date_mask is not None:
        l1_flat = l1_flat[date_mask]
        l2_flat = l2_flat[date_mask]

    df["promo_lead_1"] = l1_flat.astype(np.float32)
    df["promo_lead_2"] = l2_flat.astype(np.float32)
    df["promo_lead_sum_3"] = np.log1p(df["onpromotion"] + df["promo_lead_1"] + df["promo_lead_2"]).astype(np.float32)
    return df


def _finalize_derived_horizon_features(
    df: pd.DataFrame, h: int, k_dow: int, panel: Dict, d_mask: np.ndarray
) -> pd.DataFrame:
    """Adds cross-series merges and derived interaction features cleanly after filtering."""
    fam_agg = (
        panel["fam_ewm"].shift(h).iloc[d_mask].stack().rename("fam_orig_ewm").to_frame()
        .join(panel["fam_dow_df"].shift(k_dow).iloc[d_mask].stack().rename("fam_orig_dow"))
        .join((panel["fam_rm7"].shift(h) - panel["fam_rm28"].shift(h)).iloc[d_mask].stack().rename("fam_trend_7_28"))
        .reset_index()
    )
    st_agg = (
        panel["st_ewm"].shift(h).iloc[d_mask].stack().rename("st_orig_ewm").to_frame()
        .join(panel["st_dow_df"].shift(k_dow).iloc[d_mask].stack().rename("st_orig_dow"))
        .join(panel["tr_ewm"].shift(h).iloc[d_mask].stack().rename("tr_orig_ewm"))
        .join(panel["tr_dow_df"].shift(k_dow).iloc[d_mask].stack().rename("tr_orig_dow"))
        .join((panel["tr_rm7"].shift(h) - panel["tr_rm28"].shift(h)).iloc[d_mask].stack().rename("tr_trend_7_28"))
        .reset_index()
    )
    sf_agg = (
        panel["sf_dow_df"].shift(k_dow).iloc[d_mask].stack(level=[0, 1], future_stack=True).rename("sf_orig_dow").to_frame()
        .join(panel["sf_ewm"].shift(h).iloc[d_mask].stack(level=[0, 1], future_stack=True).rename("sf_orig_ewm"))
        .join((panel["sf_rm7"].shift(h) - panel["sf_rm28"].shift(h)).iloc[d_mask].stack(level=[0, 1], future_stack=True).rename("sf_trend_7_28"))
        .reset_index()
    )
    cf_agg = (
        panel["cf_dow_df"].shift(k_dow).iloc[d_mask].stack(level=[0, 1], future_stack=True).rename("cf_orig_dow").to_frame()
        .join(panel["cf_ewm"].shift(h).iloc[d_mask].stack(level=[0, 1], future_stack=True).rename("cf_orig_ewm"))
        .reset_index()
    )
    tf_agg = (
        panel["tf_dow_df"].shift(k_dow).iloc[d_mask].stack(level=[0, 1], future_stack=True).rename("tf_orig_dow").reset_index()
    )

    for c in ["family", "store_nbr", "state", "type"]:
        df[c] = df[c].astype(int if c == "store_nbr" else str)
    df["cluster"] = df["cluster"].astype(int)
    fam_agg["family"] = fam_agg["family"].astype(str)
    st_agg["store_nbr"] = st_agg["store_nbr"].astype(int)
    sf_agg["state"] = sf_agg["state"].astype(str)
    sf_agg["family"] = sf_agg["family"].astype(str)
    cf_agg["cluster"] = cf_agg["cluster"].astype(int)
    cf_agg["family"] = cf_agg["family"].astype(str)
    tf_agg["type"] = tf_agg["type"].astype(str)
    tf_agg["family"] = tf_agg["family"].astype(str)

    df = df.merge(fam_agg, on=["date", "family"], how="left")
    df = df.merge(st_agg, on=["date", "store_nbr"], how="left")
    df = df.merge(sf_agg, on=["date", "state", "family"], how="left")
    df = df.merge(cf_agg, on=["date", "cluster", "family"], how="left")
    df = df.merge(tf_agg, on=["date", "type", "family"], how="left")

    # Derived anchors & momentum
    df["trend_ewm_ratio"] = (df["orig_ewm_03"] - df["orig_ewm_005"]).astype(np.float32)
    df["trend_7_28"] = (df["orig_rmean_7"] - df["orig_rmean_28"]).astype(np.float32)
    df["trend_28_112"] = (df["orig_rmean_28"] - df["orig_rmean_112"]).astype(np.float32)
    df["dow_vs_mean28"] = (df["orig_dow_ewm_4"] - df["orig_rmean_28"]).astype(np.float32)

    df["anchor_deseas"] = (df["orig_deseas_ewm_02"] + df["orig_dow_effect_28"].fillna(0.0)).astype(np.float32)
    df["anchor_deseas_fast"] = (df["orig_deseas_ewm_04"] + df["orig_dow_effect_28"].fillna(0.0)).astype(np.float32)
    df["deseas_trend_7_28"] = (df["orig_deseas_rmean_7"] - df["orig_rmean_28"]).astype(np.float32)

    df["promo_lift_hist"] = (df["orig_sales_when_promo"] - df["orig_sales_when_nopromo"]).fillna(0.0).astype(np.float32)
    df["promo_matched_anchor"] = np.where(
        df["onpromotion"] > 0,
        np.where(np.isnan(df["orig_sales_when_promo"]), df["orig_ewm_015"], df["orig_sales_when_promo"]),
        np.where(np.isnan(df["orig_sales_when_nopromo"]), df["orig_ewm_015"], df["orig_sales_when_nopromo"]),
    ).astype(np.float32)

    df["series_vs_fam_dow"] = (df["orig_dow_mean_4"] - df["fam_orig_dow"]).astype(np.float32)
    df["series_vs_sf_dow"] = (df["orig_dow_mean_4"] - df["sf_orig_dow"]).astype(np.float32)
    df["series_vs_cf_dow"] = (df["orig_dow_mean_4"] - df["cf_orig_dow"]).astype(np.float32)
    df["log1p_days_since_pos"] = np.log1p(df["orig_days_since_pos"]).astype(np.float32)
    df["horizon"] = np.int8(h)

    for col in panel["cat_cols"]:
        df[col] = df[col].astype("category")
    return df


_ORIG_H_COLS = [
    "series_age",
    "ewm_05", "ewm_03", "ewm_015", "ewm_005",
    "rmean_7", "rmean_14", "rmean_28", "rmean_56", "rmean_112",
    "rmedian_14", "rmedian_28", "rq25_28", "rq75_28",
    "rstd_7", "rstd_28", "rmin_28", "rmax_28",
    "pos_rmean_28", "pos_ewm_015",
    "sales_when_promo", "sales_when_nopromo",
    "deseas_ewm_04", "deseas_ewm_02", "deseas_ewm_008", "deseas_rmean_7",
    "zero_ratio_7", "zero_ratio_14", "zero_ratio_28", "zero_ratio_56", "zero_ratio_112",
    "ewm_zero_015", "days_since_pos",
]
_ORIG_KDOW_COLS = [
    "dow_mean_4", "dow_mean_8", "dow_median_4", "dow_std_4", "dow_ewm_4",
    "dow_zero_4", "dow_zero_8", "dow_pos_mean_4", "dow_effect_28",
]


def extract_horizon_features_v4(
    panel: Dict,
    horizon: int = 16,
    start_date: str = "2015-01-01",
    end_date: Optional[str] = None,
    val_end_date: Optional[str] = None,
    drop_store52_dummy: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Extracts leakage-free train_df and test_df for a specific forecast horizon h in [1..16].
    """
    h = int(horizon)
    k_dow = ((h - 1) // 7 + 1) * 7

    df_full = panel["df_grid"]
    all_dates = pd.DatetimeIndex(panel["all_dates"])
    d_mask = all_dates >= pd.Timestamp(start_date)
    if end_date is not None:
        d_mask &= all_dates <= pd.Timestamp(end_date)

    # Full-grid mask combining date slice and optional Store 52 dummy removal
    grid_d_mask = np.tile(d_mask, panel["n_series"])
    keep_mask = grid_d_mask.copy()
    if drop_store52_dummy:
        keep_mask &= (~panel["s52_dummy"]).to_numpy()
    sub_mask = keep_mask[grid_d_mask]

    df = df_full.iloc[keep_mask].copy()
    mat_log = panel["mat_log"]
    orig_mats = panel["orig_mats"]

    def _flat(m_df: pd.DataFrame) -> np.ndarray:
        arr = m_df.iloc[d_mask].to_numpy(dtype=np.float32).T.reshape(-1)
        return arr if sub_mask.all() else arr[sub_mask]

    df["lag_h_0"] = _flat(mat_log.shift(h))
    df["lag_h_1"] = _flat(mat_log.shift(h + 1))
    df["lag_h_2"] = _flat(mat_log.shift(h + 2))
    df["lag_h_7"] = _flat(mat_log.shift(h + 7))
    df["lag_h_14"] = _flat(mat_log.shift(h + 14))

    df["same_dow_lag_1"] = _flat(mat_log.shift(k_dow))
    df["same_dow_lag_2"] = _flat(mat_log.shift(k_dow + 7))
    df["same_dow_lag_3"] = _flat(mat_log.shift(k_dow + 14))
    df["same_dow_lag_4"] = _flat(mat_log.shift(k_dow + 21))

    for name in _ORIG_H_COLS:
        df[f"orig_{name}"] = _flat(orig_mats[name].shift(h))
    for name in _ORIG_KDOW_COLS:
        df[f"orig_{name}"] = _flat(orig_mats[name].shift(k_dow))

    df["yoy_growth_28"] = (df["orig_rmean_28"] - _flat(orig_mats["rmean_28"].shift(364 + h))).astype(np.float32)
    df["yoy_adjusted_anchor"] = (df["yoy_dow_mean_3"] + df["yoy_growth_28"]).astype(np.float32)

    df = _apply_boundary_safe_promo_leads(df, panel["promo_mat"], val_end_date, date_mask=keep_mask)
    df = _finalize_derived_horizon_features(df, h, k_dow, panel, d_mask)

    train_df = df[df["date"] <= "2017-08-15"].copy()
    test_df = df[df["date"] >= "2017-08-16"].copy()

    drop_cols = ["id", "date", "sales", "log_sales", "is_store_open_day"]
    feature_cols = [c for c in train_df.columns if c not in drop_cols]
    return train_df, test_df, feature_cols, panel["cat_cols"]


def extract_eval_exact_horizon(
    panel: Dict,
    eval_start: str,
    eval_end: str,
    val_end_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Extracts the 16-day evaluation/test window where EACH day d in [1..16] uses its EXACT
    horizon h = d (and exact k_dow = ((d-1)//7 + 1)*7), guaranteeing zero leakage and the
    freshest possible origin features for every forecast step.
    """
    es = pd.Timestamp(eval_start)
    ee = pd.Timestamp(eval_end)
    v_end = val_end_date if val_end_date is not None else eval_end
    all_dates = pd.DatetimeIndex(panel["all_dates"])
    eval_dates = pd.date_range(es, ee)
    assert len(eval_dates) == 16, f"Expected 16 eval days, got {len(eval_dates)}"

    parts = []
    feature_cols = None
    for d_idx, dt in enumerate(eval_dates, 1):
        dt_str = dt.strftime("%Y-%m-%d")
        # Extract single date at exact horizon h = d_idx
        df_all, te_all, fc, _ = extract_horizon_features_v4(
            panel,
            horizon=d_idx,
            start_date=dt_str,
            end_date=dt_str,
            val_end_date=v_end,
            drop_store52_dummy=False,
        )
        day_df = df_all if len(df_all) > 0 else te_all
        parts.append(day_df)
        if feature_cols is None:
            feature_cols = fc

    out = pd.concat(parts, ignore_index=True)
    for col in panel["cat_cols"]:
        out[col] = out[col].astype("category")
    return out, feature_cols


def build_clean_train_mask(
    df: pd.DataFrame,
    drop_pre_books: bool = False,
    drop_pre_liquor_sun: bool = False,
) -> np.ndarray:
    """Returns boolean mask keeping strictly clean active operating training rows."""
    mask = df["is_store_open_day"].to_numpy(dtype=np.int8) == 1
    if drop_pre_books:
        is_pre_books = (df["family"].astype(str) == "BOOKS") & (df["date"] < pd.Timestamp("2016-10-08"))
        mask &= ~is_pre_books.to_numpy()
    if drop_pre_liquor_sun:
        is_pre_liq = (
            (df["family"].astype(str) == "LIQUOR,WINE,BEER")
            & (df["dayofweek"] == 6)
            & (df["date"] < pd.Timestamp("2016-06-01"))
        )
        mask &= ~is_pre_liq.to_numpy()
    return mask
