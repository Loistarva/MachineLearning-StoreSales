"""
Store Sales - Time Series Forecasting
Advanced Feature Engineering Module
Phase 4 & Phase 5 Implementation
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import pandas as pd
import numpy as np


def load_raw_data(data_dir: str = "data") -> Dict[str, pd.DataFrame]:
    """Loads raw competition CSV files."""
    data_path = Path(data_dir)
    print("Loading raw CSV files from", data_path, "...")
    raw = {
        "train": pd.read_csv(data_path / "train.csv", parse_dates=["date"]),
        "test": pd.read_csv(data_path / "test.csv", parse_dates=["date"]),
        "stores": pd.read_csv(data_path / "stores.csv"),
        "oil": pd.read_csv(data_path / "oil.csv", parse_dates=["date"]),
        "holidays": pd.read_csv(data_path / "holidays_events.csv", parse_dates=["date"]),
    }
    return raw


def build_complete_grid(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs a complete, contiguous daily Cartesian product grid:
      dates (2013-01-01 to 2017-08-31) x 54 stores x 33 families = 3,036,528 rows.
    
    Guarantees:
      - Christmas dates (missing in train) are filled with sales=0, onpromotion=0.
      - Exact rectangular grid ensures all shift/lag/rolling operations are strictly aligned.
    """
    print("Building complete rectangular time-series grid...")
    test = test_df.copy()
    test["sales"] = np.nan
    
    combined = pd.concat([train_df, test], ignore_index=True)
    min_date = combined["date"].min()
    max_date = combined["date"].max()
    all_dates = pd.date_range(min_date, max_date)
    
    unique_stores = combined["store_nbr"].unique()
    unique_families = combined["family"].unique()
    
    grid = pd.MultiIndex.from_product(
        [all_dates, unique_stores, unique_families],
        names=["date", "store_nbr", "family"]
    ).to_frame().reset_index(drop=True)
    
    df_grid = pd.merge(grid, combined, on=["date", "store_nbr", "family"], how="left")
    
    # Fill sales and promotion for training dates
    train_end_date = train_df["date"].max()
    train_mask = df_grid["date"] <= train_end_date
    df_grid.loc[train_mask, "sales"] = df_grid.loc[train_mask, "sales"].fillna(0.0)
    df_grid.loc[train_mask, "onpromotion"] = df_grid.loc[train_mask, "onpromotion"].fillna(0.0)
    
    # Sort strictly by store, family, date
    df_grid = df_grid.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    return df_grid


def add_safe_target_lags_and_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers safe target lags (>= 16 days) and rolling statistics on lag_16.
    
    Guarantees:
      - Strict zero-leakage for a 16-day forecast origin:
        For any horizon h in [1, 16], (t - 16) is strictly in the past before forecast origin!
    """
    print("Engineering target lags (>= 16) and rolling statistics...")
    df["log_sales"] = np.log1p(df["sales"])
    grouped = df.groupby(["store_nbr", "family"])
    
    # Direct lags
    target_lags = [16, 17, 18, 21, 28, 35, 42]
    for lag in target_lags:
        df[f"log_sales_lag_{lag}"] = grouped["log_sales"].shift(lag)
        
    # Rolling statistics based strictly on lag_16
    lag_16 = df["log_sales_lag_16"]
    df["log_sales_rolling_mean_7"] = grouped["log_sales_lag_16"].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    df["log_sales_rolling_mean_14"] = grouped["log_sales_lag_16"].transform(
        lambda x: x.rolling(14, min_periods=1).mean()
    )
    df["log_sales_rolling_mean_28"] = grouped["log_sales_lag_16"].transform(
        lambda x: x.rolling(28, min_periods=1).mean()
    )
    df["log_sales_rolling_std_7"] = grouped["log_sales_lag_16"].transform(
        lambda x: x.rolling(7, min_periods=1).std()
    ).fillna(0.0)
    df["log_sales_rolling_std_28"] = grouped["log_sales_lag_16"].transform(
        lambda x: x.rolling(28, min_periods=1).std()
    ).fillna(0.0)
    df["log_sales_rolling_min_28"] = grouped["log_sales_lag_16"].transform(
        lambda x: x.rolling(28, min_periods=1).min()
    )
    df["log_sales_rolling_max_28"] = grouped["log_sales_lag_16"].transform(
        lambda x: x.rolling(28, min_periods=1).max()
    )
    
    # Momentum and difference features
    df["log_sales_diff_16_21"] = df["log_sales_lag_16"] - df["log_sales_lag_21"]
    df["log_sales_diff_16_28"] = df["log_sales_lag_16"] - df["log_sales_lag_28"]
    df["log_sales_diff_mean28"] = df["log_sales_lag_16"] - df["log_sales_rolling_mean_28"]
    
    return df


def add_promotion_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers promotion features:
      - onpromotion, log1p_promo, has_promo
      - promo_lag_16, promo_lead_1 (known from test schedule)
      - promo rolling means (7, 14, 28) and promo intensity ratio
    """
    print("Engineering promotion interactions...")
    grouped = df.groupby(["store_nbr", "family"])
    
    df["log1p_promo"] = np.log1p(df["onpromotion"])
    df["has_promo"] = (df["onpromotion"] > 0).astype(int)
    
    df["promo_lag_16"] = grouped["onpromotion"].shift(16).fillna(0.0)
    df["promo_lead_1"] = grouped["onpromotion"].shift(-1).fillna(0.0)
    
    df["promo_rolling_mean_7"] = grouped["onpromotion"].transform(
        lambda x: x.rolling(7, min_periods=1).mean()
    )
    df["promo_rolling_mean_14"] = grouped["onpromotion"].transform(
        lambda x: x.rolling(14, min_periods=1).mean()
    )
    df["promo_rolling_mean_28"] = grouped["onpromotion"].transform(
        lambda x: x.rolling(28, min_periods=1).mean()
    )
    df["promo_ratio"] = df["onpromotion"] / (df["promo_rolling_mean_28"] + 1.0)
    
    return df


def add_calendar_and_fourier_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers Calendar and Fourier cyclical features:
      - Weekly Fourier: T=7, k=1, 2, 3
      - Monthly Fourier: T=30.4, k=1, 2
      - Annual Fourier: T=365.25, k=1, 2, 3, 4, 5
      - Standard calendar: year, month, day, dayofweek, dayofyear, is_weekend, etc.
    """
    print("Engineering calendar and Fourier cyclical terms...")
    date = df["date"]
    df["year"] = date.dt.year
    df["month"] = date.dt.month
    df["day"] = date.dt.day
    df["dayofweek"] = date.dt.dayofweek
    df["dayofyear"] = date.dt.dayofyear
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_month_start"] = date.dt.is_month_start.astype(int)
    df["is_month_end"] = date.dt.is_month_end.astype(int)
    
    # Weekly Fourier (T=7, k=1, 2, 3)
    for k in [1, 2, 3]:
        df[f"fourier_sin_7_{k}"] = np.sin(2 * np.pi * k * df["dayofweek"] / 7.0)
        df[f"fourier_cos_7_{k}"] = np.cos(2 * np.pi * k * df["dayofweek"] / 7.0)
        
    # Monthly Fourier (T=30.4, k=1, 2)
    for k in [1, 2]:
        df[f"fourier_sin_30_{k}"] = np.sin(2 * np.pi * k * (df["day"] - 1) / 30.4)
        df[f"fourier_cos_30_{k}"] = np.cos(2 * np.pi * k * (df["day"] - 1) / 30.4)
        
    # Annual Fourier (T=365.25, k=1, 2, 3, 4, 5)
    for k in [1, 2, 3, 4, 5]:
        df[f"fourier_sin_365_{k}"] = np.sin(2 * np.pi * k * (df["dayofyear"] - 1) / 365.25)
        df[f"fourier_cos_365_{k}"] = np.cos(2 * np.pi * k * (df["dayofyear"] - 1) / 365.25)
        
    return df


def add_payday_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers Ecuadorian bi-weekly payday features (15th and month-end).
    """
    print("Engineering payday features...")
    days_in_m = df["date"].dt.days_in_month
    day = df["day"]
    
    df["is_payday"] = ((day == 15) | (df["is_month_end"] == 1)).astype(int)
    df["days_to_next_payday"] = np.where(day <= 15, 15 - day, days_in_m - day)
    df["days_since_last_payday"] = np.where(day < 15, day, day - 15)
    df["is_payday_minus_1"] = np.where(df["days_to_next_payday"] == 1, 1, 0)
    df["is_payday_plus_1"] = np.where(df["days_since_last_payday"] == 1, 1, 0)
    
    return df


def add_earthquake_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers earthquake decay factor for 2016-04-16 disaster:
      - Exponential decay (tau=30 days)
      - Weighted by province vulnerability: Manabi & Guayas = 2.0x, Esmeraldas & Pichincha = 1.5x
    """
    print("Engineering earthquake decay features...")
    eq_date = pd.Timestamp("2016-04-16")
    days_since_eq = (df["date"] - eq_date).dt.days
    
    state_weights = np.where(
        df["state"].isin(["Manabi", "Guayas"]), 2.0,
        np.where(df["state"].isin(["Esmeraldas", "Pichincha", "Santo Domingo de los Tsachilas"]), 1.5, 1.0)
    )
    
    df["earthquake_decay"] = np.where(
        df["date"] >= eq_date,
        state_weights * np.exp(-np.maximum(days_since_eq, 0) / 30.0),
        0.0
    )
    df["is_earthquake_window"] = np.where(
        (df["date"] >= eq_date) & (days_since_eq <= 30), 1, 0
    )
    return df


def add_oil_features(df: pd.DataFrame, oil_df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers oil price features with daily calendar ffill/bfill interpolation:
      - oil_price, oil_rolling_mean_7, oil_rolling_mean_30, oil_rolling_std_30, oil_lag_16
    """
    print("Engineering oil price features...")
    oil = oil_df.copy()
    min_date = df["date"].min()
    max_date = df["date"].max()
    full_cal = pd.DataFrame({"date": pd.date_range(min_date, max_date)})
    
    oil_merged = pd.merge(full_cal, oil, on="date", how="left")
    oil_merged["oil_price"] = oil_merged["dcoilwtico"].ffill().bfill()
    oil_merged["oil_rolling_mean_7"] = oil_merged["oil_price"].rolling(7, min_periods=1).mean()
    oil_merged["oil_rolling_mean_30"] = oil_merged["oil_price"].rolling(30, min_periods=1).mean()
    oil_merged["oil_rolling_std_30"] = oil_merged["oil_price"].rolling(30, min_periods=1).std().fillna(0.0)
    oil_merged["oil_lag_16"] = oil_merged["oil_price"].shift(16).bfill()
    
    df = df.merge(
        oil_merged[["date", "oil_price", "oil_rolling_mean_7", "oil_rolling_mean_30", "oil_rolling_std_30", "oil_lag_16"]],
        on="date",
        how="left"
    )
    return df


def add_holiday_features(df: pd.DataFrame, holidays_df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers holiday indicators respecting holiday transfer rules and locales:
      - is_national_holiday
      - is_regional_holiday (matches state)
      - is_local_holiday (matches city)
      - is_holiday (any active holiday)
    """
    print("Engineering holiday features...")
    hols = holidays_df.copy()
    # Filter out transferred holidays
    active_hols = hols[~hols["transferred"]].copy()
    
    # 1. National
    nat = active_hols[active_hols["locale"] == "National"][["date"]].drop_duplicates()
    nat["is_national_holiday"] = 1
    df = df.merge(nat, on="date", how="left")
    df["is_national_holiday"] = df["is_national_holiday"].fillna(0).astype(int)
    
    # 2. Regional
    reg = active_hols[active_hols["locale"] == "Regional"][["date", "locale_name"]].drop_duplicates()
    reg.columns = ["date", "state"]
    reg["is_regional_holiday"] = 1
    df = df.merge(reg, on=["date", "state"], how="left")
    df["is_regional_holiday"] = df["is_regional_holiday"].fillna(0).astype(int)
    
    # 3. Local
    loc = active_hols[active_hols["locale"] == "Local"][["date", "locale_name"]].drop_duplicates()
    loc.columns = ["date", "city"]
    loc["is_local_holiday"] = 1
    df = df.merge(loc, on=["date", "city"], how="left")
    df["is_local_holiday"] = df["is_local_holiday"].fillna(0).astype(int)
    
    # Combined flag
    df["is_holiday"] = (
        (df["is_national_holiday"] == 1) |
        (df["is_regional_holiday"] == 1) |
        (df["is_local_holiday"] == 1)
    ).astype(int)
    
    return df


def build_features(
    data_dir: str = "data",
    start_date: str = "2016-01-01",
    drop_store52_dummy: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """
    Main feature pipeline:
      1. Loads raw CSVs
      2. Creates complete rectangular time-series grid
      3. Generates all feature groups
      4. Merges stores, oil, and holidays
      5. Filters training dataset from start_date (default 2016-01-01)
      6. Drops dummy pre-opening records of Store 52
      7. Returns (train_df, test_df, feature_cols, categorical_cols)
    """
    raw = load_raw_data(data_dir)
    
    # Grid
    df = build_complete_grid(raw["train"], raw["test"])
    
    # Lags & rolling stats
    df = add_safe_target_lags_and_rolling(df)
    
    # Promotions
    df = add_promotion_features(df)
    
    # Calendar & Fourier
    df = add_calendar_and_fourier_features(df)
    
    # Payday
    df = add_payday_features(df)
    
    # Store metadata
    df = df.merge(raw["stores"], on="store_nbr", how="left")
    
    # Earthquake
    df = add_earthquake_features(df)
    
    # Oil
    df = add_oil_features(df, raw["oil"])
    
    # Holidays
    df = add_holiday_features(df, raw["holidays"])
    
    # Cast categoricals
    cat_cols = ["store_nbr", "family", "city", "state", "type", "cluster"]
    for col in cat_cols:
        df[col] = df[col].astype("category")
        
    print(f"\nFiltering dataset (start_date >= {start_date})...")
    # Store 52 dummy filter
    if drop_store52_dummy:
        s52_dummy = (df["store_nbr"] == 52) & (df["date"] < "2017-04-20")
        num_s52_dropped = s52_dummy.sum()
        df = df[~s52_dummy]
        print(f"Dropped {num_s52_dropped:,} dummy zero rows for Store 52 prior to 2017-04-20.")
        
    df = df[df["date"] >= start_date].copy()
    
    # Split train and test
    train_split_mask = df["date"] <= "2017-08-15"
    test_split_mask = df["date"] >= "2017-08-16"
    
    train_df = df[train_split_mask].copy()
    test_df = df[test_split_mask].copy()
    
    drop_from_features = ["id", "date", "sales", "log_sales"]
    feature_cols = [c for c in train_df.columns if c not in drop_from_features]
    
    print(f"Feature engineering pipeline completed successfully!")
    print(f"  - Train rows : {len(train_df):,} (Range: {train_df['date'].min().strftime('%Y-%m-%d')} to {train_df['date'].max().strftime('%Y-%m-%d')})")
    print(f"  - Test rows  : {len(test_df):,} (Range: {test_df['date'].min().strftime('%Y-%m-%d')} to {test_df['date'].max().strftime('%Y-%m-%d')})")
    print(f"  - Total Features: {len(feature_cols)}")
    print(f"  - Categorical Columns: {cat_cols}")
    
    return train_df, test_df, feature_cols, cat_cols


def main():
    parser = argparse.ArgumentParser(description="Build Store Sales Features")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--start_date", type=str, default="2016-01-01", help="Start date for training data")
    args = parser.parse_args()
    
    train_df, test_df, feature_cols, cat_cols = build_features(
        data_dir=args.data_dir,
        start_date=args.start_date,
        drop_store52_dummy=True,
    )
    print("\nFeature preview (first 10 features):", feature_cols[:10])


if __name__ == "__main__":
    main()
