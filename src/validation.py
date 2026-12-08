"""
Store Sales - Time Series Forecasting
Leakage-Free Validation Strategy & Framework
Phase 3 Implementation
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Tuple, List, Dict, Generator, Union

import pandas as pd
import numpy as np


def compute_rmsle(y_true: Union[np.ndarray, pd.Series], y_pred: Union[np.ndarray, pd.Series]) -> float:
    """
    Computes Root Mean Squared Logarithmic Error (RMSLE).
    Metric: RMSLE = sqrt(mean((log(1 + max(prediction, 0)) - log(1 + actual))^2))
    
    Guarantees:
      - Negative predictions are automatically clipped to 0.
      - Handles both numpy arrays and pandas Series.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    
    # Clip negative predictions to 0 as sales cannot be negative
    y_pred = np.clip(y_pred, 0.0, None)
    y_true = np.clip(y_true, 0.0, None)
    
    log_true = np.log1p(y_true)
    log_pred = np.log1p(y_pred)
    
    return float(np.sqrt(np.mean((log_pred - log_true) ** 2)))


def get_holdout_16d(df: Union[pd.DataFrame, str, Path]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits the competition training data into:
      1. Training set: All observations strictly before 2017-07-31
      2. Validation set: The final 16 consecutive days (2017-07-31 to 2017-08-15)
      
    This matches the exact 16-day horizon of the test set (2017-08-16 to 2017-08-31).
    
    Anti-Leakage Guarantees:
      - Max training date (2017-07-30) < Min validation date (2017-07-31)
      - Validation length is exactly 16 calendar days
      - Rectangular grid: 54 stores x 33 families x 16 days = 28,512 rows
    """
    if isinstance(df, (str, Path)):
        df = pd.read_csv(df)
    
    # Ensure date column is formatted as string YYYY-MM-DD for consistent filtering
    if not pd.api.types.is_string_dtype(df["date"]):
        dates = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    else:
        dates = df["date"]
    
    val_start = "2017-07-31"
    val_end = "2017-08-15"
    
    val_mask = (dates >= val_start) & (dates <= val_end)
    train_mask = dates < val_start
    
    train_split = df[train_mask].copy()
    val_split = df[val_mask].copy()
    
    # Integrity checks
    val_days = val_split["date"].nunique()
    expected_rows = 54 * 33 * 16  # 28,512
    
    assert val_days == 16, f"Expected 16 days in validation, but got {val_days} days!"
    assert len(val_split) == expected_rows, f"Expected {expected_rows} rows in val, got {len(val_split)}!"
    assert train_split["date"].max() < val_split["date"].min(), "Temporal leakage detected! Train overlap."
    
    return train_split, val_split


def get_rolling_origin_splits(
    df: Union[pd.DataFrame, str, Path],
    n_folds: int = 4,
    horizon: int = 16,
) -> Generator[Tuple[pd.DataFrame, pd.DataFrame, Dict], None, None]:
    """
    Generates rolling-origin (expanding window) temporal cross-validation folds.
    Each validation fold is an exact 16-day continuous horizon.
    
    Folds generated backwards from train end (2017-08-15):
      - Fold 1: Val 2017-07-31 to 2017-08-15 (16d) | Train <= 2017-07-30
      - Fold 2: Val 2017-07-15 to 2017-07-30 (16d) | Train <= 2017-07-14
      - Fold 3: Val 2017-06-29 to 2017-07-14 (16d) | Train <= 2017-06-28
      - Fold 4: Val 2017-06-13 to 2017-06-28 (16d) | Train <= 2017-06-12
    """
    if isinstance(df, (str, Path)):
        df = pd.read_csv(df)
        
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date_dt"] = pd.to_datetime(df["date"])
    else:
        df["date_dt"] = df["date"]
        
    all_dates = pd.Series(df["date_dt"].drop_duplicates().sort_values().values)
    total_dates = len(all_dates)
    
    for fold in range(n_folds):
        val_end_idx = total_dates - 1 - (fold * horizon)
        val_start_idx = val_end_idx - horizon + 1
        
        if val_start_idx <= 0:
            raise ValueError(f"Not enough dates to construct fold {fold + 1} with horizon {horizon}")
            
        val_start_date = all_dates.iloc[val_start_idx]
        val_end_date = all_dates.iloc[val_end_idx]
        
        train_mask = df["date_dt"] < val_start_date
        val_mask = (df["date_dt"] >= val_start_date) & (df["date_dt"] <= val_end_date)
        
        train_split = df[train_mask].drop(columns=["date_dt"], errors="ignore")
        val_split = df[val_mask].drop(columns=["date_dt"], errors="ignore")
        
        fold_info = {
            "fold": fold + 1,
            "train_start": str(train_split["date"].min()),
            "train_end": str(train_split["date"].max()),
            "val_start": str(val_start_date.strftime("%Y-%m-%d")),
            "val_end": str(val_end_date.strftime("%Y-%m-%d")),
            "train_rows": len(train_split),
            "val_rows": len(val_split),
            "val_days": val_split["date"].nunique(),
        }
        
        yield train_split, val_split, fold_info


def evaluate_breakdown(
    val_df: pd.DataFrame,
    y_pred: np.ndarray,
    actual_col: str = "sales",
) -> Dict[str, pd.DataFrame]:
    """
    Evaluates RMSLE across multiple dimensions:
      1. Horizon day (h=1 to h=16)
      2. Product Family
      3. Store Number
    """
    val = val_df.copy()
    val["y_pred"] = np.clip(y_pred, 0.0, None)
    val["log_true"] = np.log1p(val[actual_col])
    val["log_pred"] = np.log1p(val["y_pred"])
    val["squared_log_error"] = (val["log_pred"] - val["log_true"]) ** 2
    
    # 1. By Horizon
    val["date_dt"] = pd.to_datetime(val["date"])
    min_date = val["date_dt"].min()
    val["horizon_day"] = (val["date_dt"] - min_date).dt.days + 1
    by_horizon = val.groupby("horizon_day")["squared_log_error"].mean().apply(np.sqrt).reset_index()
    by_horizon.columns = ["horizon_day", "rmsle"]
    
    # 2. By Family
    by_family = val.groupby("family")["squared_log_error"].mean().apply(np.sqrt).reset_index()
    by_family.columns = ["family", "rmsle"]
    by_family = by_family.sort_values("rmsle", ascending=False)
    
    # 3. By Store
    by_store = val.groupby("store_nbr")["squared_log_error"].mean().apply(np.sqrt).reset_index()
    by_store.columns = ["store_nbr", "rmsle"]
    by_store = by_store.sort_values("rmsle", ascending=False)
    
    return {
        "by_horizon": by_horizon,
        "by_family": by_family,
        "by_store": by_store,
    }


def run_baseline_benchmarks(train_split: pd.DataFrame, val_split: pd.DataFrame) -> Dict[str, float]:
    """
    Evaluates mandatory Phase 4 benchmark baselines on the holdout 16-day validation set:
      1. Naive (Forecast Origin Day -1 flat sales repeated for all 16 days)
      2. Same Weekday Last Week (Lag 7 from forecast origin)
      3. Same Weekday 2 Weeks Ago (Lag 14 from forecast origin)
      4. 4-Week Seasonal Median (Median of same day-of-week over past 28 days)
      5. 4-Week Seasonal Mean (Mean of same day-of-week over past 28 days)
    """
    print("\n" + "=" * 80)
    print("MANDATORY BASELINE BENCHMARKS ON 16-DAY HOLDOUT (2017-07-31 to 2017-08-15)")
    print("=" * 80)
    
    results = {}
    y_val = val_split["sales"].values
    
    trn = train_split.copy()
    trn["date_dt"] = pd.to_datetime(trn["date"])
    trn["dayofweek"] = trn["date_dt"].dt.dayofweek
    
    val = val_split.copy()
    val["date_dt"] = pd.to_datetime(val["date"])
    val["dayofweek"] = val["date_dt"].dt.dayofweek
    
    # Forecast origin is 2017-07-30 (last day before validation)
    origin_date = trn["date_dt"].max()
    
    # ----------------------------------------------------
    # Baseline 1: Naive (Day -1 flat sales)
    # ----------------------------------------------------
    day_minus_1 = trn[trn["date_dt"] == origin_date]
    pred_naive_df = val.merge(
        day_minus_1[["store_nbr", "family", "sales"]],
        on=["store_nbr", "family"],
        how="left",
        suffixes=("", "_pred"),
    )
    score_naive = compute_rmsle(y_val, pred_naive_df["sales_pred"].fillna(0))
    results["1. Naive (Day -1 Flat)"] = score_naive
    
    # ----------------------------------------------------
    # Baseline 2: Same Weekday Last Week (Lag 7)
    # ----------------------------------------------------
    last_week_start = origin_date - pd.Timedelta(days=6)
    last_week_data = trn[trn["date_dt"] >= last_week_start]
    pred_lag7_df = val.merge(
        last_week_data[["store_nbr", "family", "dayofweek", "sales"]],
        on=["store_nbr", "family", "dayofweek"],
        how="left",
        suffixes=("", "_pred"),
    )
    score_lag7 = compute_rmsle(y_val, pred_lag7_df["sales_pred"].fillna(0))
    results["2. Same Weekday Last Week (Lag 7)"] = score_lag7
    
    # ----------------------------------------------------
    # Baseline 3: Same Weekday 2 Weeks Ago (Lag 14)
    # ----------------------------------------------------
    w2_start = origin_date - pd.Timedelta(days=13)
    w2_end = origin_date - pd.Timedelta(days=7)
    w2_data = trn[(trn["date_dt"] >= w2_start) & (trn["date_dt"] <= w2_end)]
    pred_lag14_df = val.merge(
        w2_data[["store_nbr", "family", "dayofweek", "sales"]],
        on=["store_nbr", "family", "dayofweek"],
        how="left",
        suffixes=("", "_pred"),
    )
    score_lag14 = compute_rmsle(y_val, pred_lag14_df["sales_pred"].fillna(0))
    results["3. Same Weekday 2 Weeks Ago (Lag 14)"] = score_lag14
    
    # ----------------------------------------------------
    # Baseline 4: 4-Week Seasonal Median
    # ----------------------------------------------------
    w4_start = origin_date - pd.Timedelta(days=27)
    w4_data = trn[trn["date_dt"] >= w4_start]
    w4_median = w4_data.groupby(["store_nbr", "family", "dayofweek"])["sales"].median().reset_index()
    pred_median_df = val.merge(
        w4_median,
        on=["store_nbr", "family", "dayofweek"],
        how="left",
        suffixes=("", "_pred"),
    )
    score_median = compute_rmsle(y_val, pred_median_df["sales_pred"].fillna(0))
    results["4. 4-Week Seasonal Median"] = score_median
    
    # ----------------------------------------------------
    # Baseline 5: 4-Week Seasonal Mean
    # ----------------------------------------------------
    w4_mean = w4_data.groupby(["store_nbr", "family", "dayofweek"])["sales"].mean().reset_index()
    pred_mean_df = val.merge(
        w4_mean,
        on=["store_nbr", "family", "dayofweek"],
        how="left",
        suffixes=("", "_pred"),
    )
    score_mean = compute_rmsle(y_val, pred_mean_df["sales_pred"].fillna(0))
    results["5. 4-Week Seasonal Mean"] = score_mean
    
    # Print formatted leaderboard
    print(f"{'Baseline Strategy':<40} {'Holdout RMSLE':<15} {'Status'}")
    print("-" * 65)
    sorted_res = sorted(results.items(), key=lambda x: x[1])
    best_score = sorted_res[0][1]
    for name, sc in sorted_res:
        tag = "<- BEST BASELINE" if sc == best_score else ""
        print(f"{name:<40} {sc:.5f}         {tag}")
        
    return results


def main():
    parser = argparse.ArgumentParser(description="Leakage-Free Validation Module")
    parser.add_argument("--data_path", type=str, default="data/train.csv", help="Path to train.csv")
    parser.add_argument("--test_rolling", action="store_true", help="Test rolling-origin temporal splits")
    args = parser.parse_args()
    
    print("=" * 80)
    print("PHASE 3: LEAKAGE-FREE VALIDATION FRAMEWORK INITIALIZATION")
    print("=" * 80)
    
    print(f"Loading data from {args.data_path}...")
    df = pd.read_csv(args.data_path)
    
    # Test primary 16-day holdout
    print("\n[Step 1] Testing Primary Holdout Function: get_holdout_16d(df)...")
    train_split, val_split = get_holdout_16d(df)
    print(f"  - Train Split Range: {train_split['date'].min()} to {train_split['date'].max()} ({len(train_split):,} rows)")
    print(f"  - Val Split Range  : {val_split['date'].min()} to {val_split['date'].max()} ({len(val_split):,} rows, {val_split['date'].nunique()} days)")
    print(f"  - Validation Shape matches test.csv: {len(val_split) == 28512} (16 days x 54 stores x 33 families)")
    print("  - ZERO-LEAKAGE ASSERTION: PASSED!")
    
    # Run baseline benchmarks on 16d holdout
    print("\n[Step 2] Benchmarking Statistical Baselines...")
    run_baseline_benchmarks(train_split, val_split)
    
    # Test rolling-origin temporal splits
    print("\n[Step 3] Testing Multi-Fold Rolling-Origin Cross-Validation (4 Folds x 16 Days)...")
    folds = list(get_rolling_origin_splits(df, n_folds=4, horizon=16))
    for trn_f, val_f, info in folds:
        print(f"  Fold {info['fold']}: Train [{info['train_start']} -> {info['train_end']}] ({info['train_rows']:,} rows) "
              f"| Val [{info['val_start']} -> {info['val_end']}] ({info['val_rows']:,} rows, {info['val_days']} days)")
    print("  - ROLLING-ORIGIN EXPANDING CV: FULLY OPERATIONAL!")
    
    print("\n" + "=" * 80)
    print("VALIDATION PROTOCOL IS STRICT, LEAKAGE-FREE, AND READY FOR MODELING!")
    print("=" * 80)


if __name__ == "__main__":
    main()
