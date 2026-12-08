"""
Store Sales - Time Series Forecasting
Vectorized Multi-Horizon Feature Engineering Engine (v2)
Features:
  - Pure vectorized matrix operations (< 5s runtime)
  - Strict zero-leakage horizon-aware origin shifting (supports h=1..16 or h=16 global)
  - Pre-opening NaN masking for new stores (Store 52, etc.)
  - Same-Day-of-Week rolling averages & EWMAs
  - Year-over-Year seasonal anchors & growth ratios
  - Intermittent / Zero-sales activity ratios & days since positive sale
  - Store transactions foot-traffic features
  - Cross-series Family, Store, State-Family aggregates
  - Holiday proximity, Payday-weekend interactions & Promotion campaign totals
"""

import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd


STORE_OPENINGS = {
    20: "2015-02-13",
    21: "2015-07-24",
    22: "2015-10-09",
    29: "2015-03-20",
    36: "2013-05-09",
    42: "2015-08-21",
    52: "2017-04-20",
    53: "2014-05-29",
}


def _compute_days_since_positive(sales_mat: np.ndarray, cap: int = 120) -> np.ndarray:
    """
    Vectorized calculation across (N_dates, N_series) of days since sales > 0.
    NaN entries (pre-opening / test) propagate as NaN or reset safely.
    """
    n_dates, n_series = sales_mat.shape
    out = np.full((n_dates, n_series), float(cap), dtype=np.float32)
    cur = np.full(n_series, float(cap), dtype=np.float32)
    for t in range(n_dates):
        row = sales_mat[t]
        is_nan = np.isnan(row)
        is_pos = (~is_nan) & (row > 0)
        cur = np.where(is_pos, 0.0, np.minimum(cur + 1.0, float(cap)))
        out[t] = np.where(is_nan, np.nan, cur)
    return out


def _compute_dow_stats(mat_df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Computes Same-Day-of-Week statistics at origin u across (N_dates, N_series):
      - dow_mean_4: nanmean of shifts [0, 7, 14, 21]
      - dow_mean_8: nanmean of shifts [0, 7, ..., 49]
      - dow_median_4: nanmedian of shifts [0, 7, 14, 21]
      - dow_std_4: nanstd of shifts [0, 7, 14, 21]
      - dow_ewm_4: normalized exponential decay [0.40, 0.27, 0.18, 0.15]
    """
    vals4 = np.stack([mat_df.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0)
    vals8 = np.stack([mat_df.shift(7 * i).to_numpy(dtype=np.float32) for i in range(8)], axis=0)

    with np.errstate(all="ignore"):
        m4 = np.nanmean(vals4, axis=0)
        m8 = np.nanmean(vals8, axis=0)
        med4 = np.nanmedian(vals4, axis=0)
        std4 = np.nanstd(vals4, axis=0)

        weights = np.array([0.40, 0.27, 0.18, 0.15], dtype=np.float32)[:, None, None]
        valid = ~np.isnan(vals4)
        w_sum = np.sum(np.where(valid, weights, 0.0), axis=0)
        ewm4 = np.where(w_sum > 0, np.nansum(np.where(valid, vals4 * weights, 0.0), axis=0) / w_sum, np.nan)

    std4 = np.where(np.isnan(std4), 0.0, std4)
    idx, cols = mat_df.index, mat_df.columns
    return {
        "dow_mean_4": pd.DataFrame(m4, index=idx, columns=cols, dtype=np.float32),
        "dow_mean_8": pd.DataFrame(m8, index=idx, columns=cols, dtype=np.float32),
        "dow_median_4": pd.DataFrame(med4, index=idx, columns=cols, dtype=np.float32),
        "dow_std_4": pd.DataFrame(std4, index=idx, columns=cols, dtype=np.float32),
        "dow_ewm_4": pd.DataFrame(ewm4, index=idx, columns=cols, dtype=np.float32),
    }


def _add_exogenous_features(
    df: pd.DataFrame,
    raw_stores: pd.DataFrame,
    raw_oil: pd.DataFrame,
    raw_holidays: pd.DataFrame,
) -> pd.DataFrame:
    """Adds all strictly future-known / exogenous features once to the grid."""
    # Store metadata
    df = df.merge(raw_stores, on="store_nbr", how="left")

    # Calendar & Fourier
    d = df["date"]
    df["year"] = d.dt.year.astype(np.int16)
    df["month"] = d.dt.month.astype(np.int8)
    df["day"] = d.dt.day.astype(np.int8)
    df["dayofweek"] = d.dt.dayofweek.astype(np.int8)
    df["dayofyear"] = d.dt.dayofyear.astype(np.int16)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(np.int8)
    df["is_month_start"] = d.dt.is_month_start.astype(np.int8)
    df["is_month_end"] = d.dt.is_month_end.astype(np.int8)

    # Weekly, Monthly, Annual Fourier
    for k in [1, 2, 3]:
        df[f"fourier_sin_7_{k}"] = np.sin(2 * np.pi * k * df["dayofweek"] / 7.0).astype(np.float32)
        df[f"fourier_cos_7_{k}"] = np.cos(2 * np.pi * k * df["dayofweek"] / 7.0).astype(np.float32)
    for k in [1, 2]:
        df[f"fourier_sin_30_{k}"] = np.sin(2 * np.pi * k * (df["day"] - 1) / 30.4).astype(np.float32)
        df[f"fourier_cos_30_{k}"] = np.cos(2 * np.pi * k * (df["day"] - 1) / 30.4).astype(np.float32)
    for k in [1, 2, 3, 4, 5]:
        df[f"fourier_sin_365_{k}"] = np.sin(2 * np.pi * k * (df["dayofyear"] - 1) / 365.25).astype(np.float32)
        df[f"fourier_cos_365_{k}"] = np.cos(2 * np.pi * k * (df["dayofyear"] - 1) / 365.25).astype(np.float32)

    # Ecuadorian bi-weekly payday & weekend payday effects
    days_in_m = d.dt.days_in_month
    day = df["day"]
    df["is_payday"] = ((day == 15) | (df["is_month_end"] == 1)).astype(np.int8)
    df["days_to_next_payday"] = np.where(day <= 15, 15 - day, days_in_m - day).astype(np.int8)
    df["days_since_last_payday"] = np.where(day < 15, day, day - 15).astype(np.int8)
    df["is_payday_minus_1"] = (df["days_to_next_payday"] == 1).astype(np.int8)
    df["is_payday_plus_1"] = (df["days_since_last_payday"] == 1).astype(np.int8)
    df["is_payday_plus_2"] = (df["days_since_last_payday"] == 2).astype(np.int8)
    df["is_payday_window"] = ((df["days_since_last_payday"] <= 2) | (df["days_to_next_payday"] <= 1)).astype(np.int8)

    # Earthquake decay
    eq_date = pd.Timestamp("2016-04-16")
    days_since_eq = (d - eq_date).dt.days
    state_w = np.where(
        df["state"].isin(["Manabi", "Guayas"]), 2.0,
        np.where(df["state"].isin(["Esmeraldas", "Pichincha", "Santo Domingo de los Tsachilas"]), 1.5, 1.0)
    )
    df["earthquake_decay"] = np.where(
        d >= eq_date, state_w * np.exp(-np.maximum(days_since_eq, 0) / 30.0), 0.0
    ).astype(np.float32)
    df["is_earthquake_window"] = ((d >= eq_date) & (days_since_eq <= 30)).astype(np.int8)

    # Oil features (daily calendar interpolation)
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
        on="date", how="left"
    )

    # Holidays with Ecuador transfer, Work Day, Additional, Bridge, and Proximity
    hols = raw_holidays.copy()
    active_hols = hols[~hols["transferred"]].copy()
    real_holidays = active_hols[active_hols["type"] != "Work Day"]

    nat = real_holidays[real_holidays["locale"] == "National"][["date"]].drop_duplicates()
    nat["is_national_holiday"] = 1
    df = df.merge(nat, on="date", how="left")
    df["is_national_holiday"] = df["is_national_holiday"].fillna(0).astype(np.int8)

    reg = real_holidays[real_holidays["locale"] == "Regional"][["date", "locale_name"]].drop_duplicates()
    reg.columns = ["date", "state"]
    reg["is_regional_holiday"] = 1
    df = df.merge(reg, on=["date", "state"], how="left")
    df["is_regional_holiday"] = df["is_regional_holiday"].fillna(0).astype(np.int8)

    loc = real_holidays[real_holidays["locale"] == "Local"][["date", "locale_name"]].drop_duplicates()
    loc.columns = ["date", "city"]
    loc["is_local_holiday"] = 1
    df = df.merge(loc, on=["date", "city"], how="left")
    df["is_local_holiday"] = df["is_local_holiday"].fillna(0).astype(np.int8)

    wd = active_hols[active_hols["type"] == "Work Day"][["date"]].drop_duplicates()
    wd["is_work_day"] = 1
    df = df.merge(wd, on="date", how="left")
    df["is_work_day"] = df["is_work_day"].fillna(0).astype(np.int8)

    add_h = active_hols[active_hols["type"] == "Additional"][["date"]].drop_duplicates()
    add_h["is_additional_holiday"] = 1
    df = df.merge(add_h, on="date", how="left")
    df["is_additional_holiday"] = df["is_additional_holiday"].fillna(0).astype(np.int8)

    df["is_holiday"] = (
        (df["is_national_holiday"] == 1) |
        (df["is_regional_holiday"] == 1) |
        (df["is_local_holiday"] == 1)
    ).astype(np.int8)

    # Days to/since national holiday
    nat_dates = np.sort(nat["date"].to_numpy())
    cal_dates = cal["date"].to_numpy()
    idx_next = np.searchsorted(nat_dates, cal_dates, side="left")
    days_to_hol = np.full(len(cal_dates), 30, dtype=np.int16)
    valid_next = idx_next < len(nat_dates)
    days_to_hol[valid_next] = np.minimum(
        ((nat_dates[idx_next[valid_next]] - cal_dates[valid_next]) / np.timedelta64(1, "D")).astype(np.int32),
        30,
    )
    idx_prev = np.searchsorted(nat_dates, cal_dates, side="right") - 1
    days_since_hol = np.full(len(cal_dates), 30, dtype=np.int16)
    valid_prev = idx_prev >= 0
    days_since_hol[valid_prev] = np.minimum(
        ((cal_dates[valid_prev] - nat_dates[idx_prev[valid_prev]]) / np.timedelta64(1, "D")).astype(np.int32),
        30,
    )
    cal["days_to_next_nat_holiday"] = days_to_hol.astype(np.int8)
    cal["days_since_last_nat_holiday"] = days_since_hol.astype(np.int8)
    cal["is_nat_holiday_eve"] = (days_to_hol == 1).astype(np.int8)
    df = df.merge(cal[["date", "days_to_next_nat_holiday", "days_since_last_nat_holiday", "is_nat_holiday_eve"]], on="date", how="left")

    # School back-to-school flag (Sierra/Amazonia Aug-Sep)
    sierra_amazon = [
        "Pichincha", "Cotopaxi", "Tungurahua", "Imbabura",
        "Chimborazo", "Pastaza", "Morona Santiago"
    ]
    df["is_school_season"] = np.where(
        (df["family"] == "SCHOOL AND OFFICE SUPPLIES") &
        (df["month"].isin([8, 9])) &
        (df["state"].isin(sierra_amazon)),
        1, 0
    ).astype(np.int8)

    return df


def _add_promotion_features_fast(df: pd.DataFrame, n_dates: int, n_series: int) -> pd.DataFrame:
    """Matrix-vectorized promotion features (onpromotion is future-known in test)."""
    df["log1p_promo"] = np.log1p(df["onpromotion"]).astype(np.float32)
    df["has_promo"] = (df["onpromotion"] > 0).astype(np.int8)

    p_mat = df["onpromotion"].to_numpy(dtype=np.float32).reshape(n_series, n_dates).T
    p_df = pd.DataFrame(p_mat)

    def _flat(m_df: pd.DataFrame) -> np.ndarray:
        return m_df.to_numpy(dtype=np.float32).T.reshape(-1)

    df["promo_lag_1"] = _flat(p_df.shift(1).fillna(0.0))
    df["promo_lag_7"] = _flat(p_df.shift(7).fillna(0.0))
    df["promo_lag_14"] = _flat(p_df.shift(14).fillna(0.0))
    df["promo_lag_16"] = _flat(p_df.shift(16).fillna(0.0))
    df["promo_lead_1"] = _flat(p_df.shift(-1).fillna(0.0))
    df["promo_lead_2"] = _flat(p_df.shift(-2).fillna(0.0))

    df["promo_rolling_mean_7"] = _flat(p_df.rolling(7, min_periods=1).mean())
    df["promo_rolling_mean_14"] = _flat(p_df.rolling(14, min_periods=1).mean())
    df["promo_rolling_mean_28"] = _flat(p_df.rolling(28, min_periods=1).mean())
    df["promo_ratio"] = (df["onpromotion"] / (df["promo_rolling_mean_28"] + 1.0)).astype(np.float32)

    # Same-DOW promo rolling mean (4 weeks)
    p_dow = np.nanmean(np.stack([p_df.shift(7 * i).to_numpy(dtype=np.float32) for i in range(1, 5)], axis=0), axis=0)
    p_dow_flat = np.where(np.isnan(p_dow), 0.0, p_dow).T.reshape(-1)
    df["promo_dow_mean_4"] = p_dow_flat
    df["promo_dow_ratio"] = (df["onpromotion"] / (df["promo_dow_mean_4"] + 1.0)).astype(np.float32)

    # Cross-series promo intensity today (family total & store total)
    fam_promo = df.groupby(["date", "family"], observed=True)["onpromotion"].transform("sum").astype(np.float32)
    store_promo = df.groupby(["date", "store_nbr"], observed=True)["onpromotion"].transform("sum").astype(np.float32)
    df["promo_family_sum"] = np.log1p(fam_promo).astype(np.float32)
    df["promo_store_sum"] = np.log1p(store_promo).astype(np.float32)
    df["promo_family_share"] = (df["onpromotion"] / (fam_promo + 1.0)).astype(np.float32)

    return df


def build_base_panel(data_dir: str = "data") -> Dict:
    """
    Loads data once and precomputes all origin matrices & exogenous features
    in ~4-6 seconds for ultra-fast multi-horizon and multi-fold extraction.
    """
    t0 = time.time()
    data_path = Path(data_dir)
    print(f"[features_v2] Loading raw files from {data_path}...")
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
        names=["store_nbr", "family", "date"]
    ).to_frame(index=False)

    df_grid = pd.merge(grid, combined, on=["store_nbr", "family", "date"], how="left")
    df_grid = df_grid.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    train_end_date = raw_train["date"].max()
    train_mask = df_grid["date"] <= train_end_date
    df_grid.loc[train_mask, "sales"] = df_grid.loc[train_mask, "sales"].fillna(0.0)
    df_grid.loc[train_mask, "onpromotion"] = df_grid.loc[train_mask, "onpromotion"].fillna(0.0)

    n_series = len(unique_stores) * len(unique_families)  # 1782
    n_dates = len(all_dates)  # 1704
    assert len(df_grid) == n_series * n_dates

    # Clean sales copy for lag calculation (mask pre-opening zeros as NaN so they don't pollute rolling stats!)
    sales_clean = df_grid["sales"].to_numpy(dtype=np.float32).copy()
    dates_arr = df_grid["date"].to_numpy()
    stores_arr = df_grid["store_nbr"].to_numpy()
    for st, open_str in STORE_OPENINGS.items():
        open_dt = np.datetime64(pd.Timestamp(open_str))
        mask_pre = (stores_arr == st) & (dates_arr < open_dt)
        sales_clean[mask_pre] = np.nan

    log_sales_clean = np.log1p(sales_clean).astype(np.float32)

    # Keep true log_sales target for training rows
    df_grid["log_sales"] = np.log1p(df_grid["sales"]).astype(np.float32)

    # Add exogenous & fast promotions on grid
    print("[features_v2] Adding exogenous, calendar, holiday, oil & promo features...")
    df_grid = _add_exogenous_features(df_grid, raw_stores, raw_oil, raw_holidays)
    df_grid = _add_promotion_features_fast(df_grid, n_dates, n_series)

    # Reshape target matrices into (N_dates, N_series) DataFrames for O(1) vectorized rolling/shift
    print("[features_v2] Computing vectorized origin rolling, EWMA, YoY & zero-activity matrices...")
    mat_sales = sales_clean.reshape(n_series, n_dates).T
    mat_log = pd.DataFrame(log_sales_clean.reshape(n_series, n_dates).T)

    # Target origin matrices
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

    # Same-DOW stats
    dow_stats = _compute_dow_stats(mat_log)
    orig_mats.update(dow_stats)

    # Intermittent / zero-sales activity matrices
    is_zero_mat = np.where(np.isnan(mat_sales), np.nan, (mat_sales == 0).astype(np.float32))
    is_zero_df = pd.DataFrame(is_zero_mat)
    orig_mats["zero_ratio_7"] = is_zero_df.rolling(7, min_periods=1).mean().astype(np.float32)
    orig_mats["zero_ratio_28"] = is_zero_df.rolling(28, min_periods=1).mean().astype(np.float32)
    orig_mats["zero_ratio_56"] = is_zero_df.rolling(56, min_periods=1).mean().astype(np.float32)
    orig_mats["days_since_pos"] = pd.DataFrame(_compute_days_since_positive(mat_sales, cap=120), dtype=np.float32)

    # Cross-series aggregations mapped back to (N_dates, N_series) for super-fast shifting
    print("[features_v2] Computing cross-series (Family, Store, State-Family, Transactions) matrices...")
    df_grid["clean_log_sales"] = log_sales_clean

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        # Family level (date, family)
        fam_daily = df_grid.groupby(["date", "family"], observed=True)["clean_log_sales"].mean().unstack("family")
        fam_ewm = fam_daily.ewm(alpha=0.20, min_periods=1).mean()
        fam_dow = np.nanmean(np.stack([fam_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0)
        fam_dow_df = pd.DataFrame(fam_dow, index=fam_daily.index, columns=fam_daily.columns, dtype=np.float32)

        # Store level (date, store_nbr)
        st_daily = df_grid.groupby(["date", "store_nbr"], observed=True)["clean_log_sales"].mean().unstack("store_nbr")
        st_ewm = st_daily.ewm(alpha=0.20, min_periods=1).mean()
        st_dow = np.nanmean(np.stack([st_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0)
        st_dow_df = pd.DataFrame(st_dow, index=st_daily.index, columns=st_daily.columns, dtype=np.float32)

        # State-Family level (date, state, family)
        sf_daily = df_grid.groupby(["date", "state", "family"], observed=True)["clean_log_sales"].mean().unstack(["state", "family"])
        sf_dow = np.nanmean(np.stack([sf_daily.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0)
        sf_dow_df = pd.DataFrame(sf_dow, index=sf_daily.index, columns=sf_daily.columns, dtype=np.float32)

        # Transactions level (date, store_nbr)
        tr_piv = raw_trans.pivot(index="date", columns="store_nbr", values="transactions").reindex(all_dates)
        tr_piv.index.name = "date"
        for st, open_str in STORE_OPENINGS.items():
            if st in tr_piv.columns:
                tr_piv.loc[tr_piv.index < pd.Timestamp(open_str), st] = np.nan
        tr_log = np.log1p(tr_piv)
        tr_ewm = tr_log.ewm(alpha=0.20, min_periods=1).mean()
        tr_dow = np.nanmean(np.stack([tr_log.shift(7 * i).to_numpy(dtype=np.float32) for i in range(4)], axis=0), axis=0)
        tr_dow_df = pd.DataFrame(tr_dow, index=tr_log.index, columns=tr_log.columns, dtype=np.float32)

    # Store 52 dummy mask
    s52_dummy = (df_grid["store_nbr"] == 52) & (df_grid["date"] < pd.Timestamp("2017-04-20"))

    # Add YoY lags (357, 364, 371) directly (identical for all horizons h <= 16)
    def _flat(m_df: pd.DataFrame) -> np.ndarray:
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

    # Cast categoricals
    cat_cols = ["store_nbr", "family", "city", "state", "type", "cluster"]
    for col in cat_cols:
        df_grid[col] = df_grid[col].astype("category")

    print(f"[features_v2] Base panel precomputed in {time.time() - t0:.2f}s.")
    return {
        "df_grid": df_grid,
        "mat_log": mat_log,
        "orig_mats": orig_mats,
        "fam_ewm": fam_ewm,
        "fam_dow_df": fam_dow_df,
        "st_ewm": st_ewm,
        "st_dow_df": st_dow_df,
        "sf_dow_df": sf_dow_df,
        "tr_ewm": tr_ewm,
        "tr_dow_df": tr_dow_df,
        "s52_dummy": s52_dummy,
        "n_series": n_series,
        "n_dates": n_dates,
        "all_dates": all_dates,
        "unique_stores": unique_stores,
        "unique_families": unique_families,
        "cat_cols": cat_cols,
    }


def extract_horizon_features(
    panel: Dict,
    horizon: int = 16,
    start_date: str = "2016-01-01",
    drop_store52_dummy: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Constructs leakage-free train_df and test_df for a specific forecast horizon h in [1..16].
    When horizon=16, replicates a universal horizon-agnostic feature set (all lags >= 16).
    When horizon=h (1..16), uses the exact freshest lags >= h available at forecast origin!
    """
    h = int(horizon)
    k_dow = ((h - 1) // 7 + 1) * 7  # 7 for h=1..7, 14 for h=8..14, 21 for h=15..16

    df = panel["df_grid"].copy()
    mat_log = panel["mat_log"]
    orig_mats = panel["orig_mats"]
    n_series = panel["n_series"]
    n_dates = panel["n_dates"]

    def _flat(m_df: pd.DataFrame) -> np.ndarray:
        return m_df.to_numpy(dtype=np.float32).T.reshape(-1)

    # 1. Exact origin-shifted lags
    df["lag_h_0"] = _flat(mat_log.shift(h))
    df["lag_h_1"] = _flat(mat_log.shift(h + 1))
    df["lag_h_2"] = _flat(mat_log.shift(h + 2))
    df["lag_h_7"] = _flat(mat_log.shift(h + 7))
    df["lag_h_14"] = _flat(mat_log.shift(h + 14))

    # Same-day-of-week lags >= h
    df["same_dow_lag_1"] = _flat(mat_log.shift(k_dow))
    df["same_dow_lag_2"] = _flat(mat_log.shift(k_dow + 7))
    df["same_dow_lag_3"] = _flat(mat_log.shift(k_dow + 14))
    df["same_dow_lag_4"] = _flat(mat_log.shift(k_dow + 21))

    # 2. Origin rolling / EWMA / median / zero-activity shifted by h
    for name in [
        "ewm_03", "ewm_015", "ewm_005",
        "rmean_7", "rmean_14", "rmean_28", "rmean_56", "rmean_112",
        "rmedian_14", "rmedian_28",
        "rstd_7", "rstd_28", "rmin_28", "rmax_28",
        "zero_ratio_7", "zero_ratio_28", "zero_ratio_56", "days_since_pos"
    ]:
        df[f"orig_{name}"] = _flat(orig_mats[name].shift(h))

    # 3. Same-DOW rolling statistics shifted by k_dow (guarantees same weekday & <= origin!)
    for name in ["dow_mean_4", "dow_mean_8", "dow_median_4", "dow_std_4", "dow_ewm_4"]:
        df[f"orig_{name}"] = _flat(orig_mats[name].shift(k_dow))

    # Momentum / Trend & YoY Growth ratios
    df["trend_ewm_ratio"] = (df["orig_ewm_03"] - df["orig_ewm_005"]).astype(np.float32)
    df["trend_7_28"] = (df["orig_rmean_7"] - df["orig_rmean_28"]).astype(np.float32)
    df["trend_28_112"] = (df["orig_rmean_28"] - df["orig_rmean_112"]).astype(np.float32)
    df["dow_vs_mean28"] = (df["orig_dow_ewm_4"] - df["orig_rmean_28"]).astype(np.float32)
    df["yoy_growth_28"] = (df["orig_rmean_28"] - _flat(orig_mats["rmean_28"].shift(364 + h))).astype(np.float32)
    df["yoy_adjusted_anchor"] = (df["yoy_dow_mean_3"] + df["yoy_growth_28"]).astype(np.float32)

    # 4. Cross-series aggregations shifted by h / k_dow
    # Build (date, series) lookup using numpy indexing (O(N), < 0.05s)
    # Map family, store, state-family via fast merge on date + key
    fam_ewm_s = panel["fam_ewm"].shift(h).stack().rename("fam_orig_ewm").reset_index()
    fam_dow_s = panel["fam_dow_df"].shift(k_dow).stack().rename("fam_orig_dow").reset_index()
    fam_agg = fam_ewm_s.merge(fam_dow_s, on=["date", "family"], how="left")

    st_ewm_s = panel["st_ewm"].shift(h).stack().rename("st_orig_ewm").reset_index()
    st_dow_s = panel["st_dow_df"].shift(k_dow).stack().rename("st_orig_dow").reset_index()
    tr_ewm_s = panel["tr_ewm"].shift(h).stack().rename("tr_orig_ewm").reset_index()
    tr_dow_s = panel["tr_dow_df"].shift(k_dow).stack().rename("tr_orig_dow").reset_index()
    st_agg = st_ewm_s.merge(st_dow_s, on=["date", "store_nbr"], how="left") \
                     .merge(tr_ewm_s, on=["date", "store_nbr"], how="left") \
                     .merge(tr_dow_s, on=["date", "store_nbr"], how="left")

    sf_dow_s = panel["sf_dow_df"].shift(k_dow).stack(level=[0, 1], future_stack=True).rename("sf_orig_dow").reset_index()

    # Filter before merging to save time & memory
    keep_mask = df["date"] >= pd.Timestamp(start_date)
    if drop_store52_dummy:
        keep_mask = keep_mask & (~panel["s52_dummy"])
    df = df[keep_mask].copy()

    # Ensure matching categorical / object types for fast merge
    for c in ["family", "store_nbr", "state"]:
        df[c] = df[c].astype(str if c != "store_nbr" else int)
    fam_agg["family"] = fam_agg["family"].astype(str)
    st_agg["store_nbr"] = st_agg["store_nbr"].astype(int)
    sf_dow_s["state"] = sf_dow_s["state"].astype(str)
    sf_dow_s["family"] = sf_dow_s["family"].astype(str)

    df = df.merge(fam_agg, on=["date", "family"], how="left")
    df = df.merge(st_agg, on=["date", "store_nbr"], how="left")
    df = df.merge(sf_dow_s, on=["date", "state", "family"], how="left")

    # Series share vs family & state-family
    df["series_vs_fam_dow"] = (df["orig_dow_mean_4"] - df["fam_orig_dow"]).astype(np.float32)
    df["series_vs_sf_dow"] = (df["orig_dow_mean_4"] - df["sf_orig_dow"]).astype(np.float32)

    # Restore categorical dtypes
    for col in panel["cat_cols"]:
        df[col] = df[col].astype("category")

    train_df = df[df["date"] <= "2017-08-15"].copy()
    test_df = df[df["date"] >= "2017-08-16"].copy()

    drop_cols = ["id", "date", "sales", "log_sales"]
    feature_cols = [c for c in train_df.columns if c not in drop_cols]
    return train_df, test_df, feature_cols, panel["cat_cols"]
