"""
Store Sales - Time Series Forecasting
Smart Zero-Sales & Post-Processing Module
Phase 8 Implementation
"""

import os
import sys
from pathlib import Path
from typing import Set, Tuple, Union

import pandas as pd
import numpy as np


def get_dormant_zero_series(df_train: pd.DataFrame, days_threshold: int = 30) -> Tuple[Set[Tuple[int, str]], Set[Tuple[int, str]], Set[Tuple[int, str]]]:
    """
    Identifies series to be zeroed out:
      1. Historically all-zero series (never sold a single item in entire training history)
      2. Dormant series with 0 total sales in the final `days_threshold` (default 30 days) of training data.
      
    CRITICAL DOMAIN EXCEPTION:
      Strictly EXCLUDES 'SCHOOL AND OFFICE SUPPLIES' from the 30-day dormant rule to prevent
      eradicating seasonal August back-to-school demand surges.
    """
    train = df_train.copy()
    if not pd.api.types.is_datetime64_any_dtype(train["date"]):
        train["date_dt"] = pd.to_datetime(train["date"])
    else:
        train["date_dt"] = train["date"]
        
    # 1. Historically all-zero series
    hist_sums = train.groupby(["store_nbr", "family"])["sales"].sum()
    all_zero_series = set(hist_sums[hist_sums == 0].index)
    
    # 2. Last N days dormant series
    max_date = train["date_dt"].max()
    cutoff_date = max_date - pd.Timedelta(days=days_threshold - 1)
    
    recent_train = train[train["date_dt"] >= cutoff_date]
    recent_sums = recent_train.groupby(["store_nbr", "family"])["sales"].sum().reset_index()
    
    # Strictly exclude SCHOOL AND OFFICE SUPPLIES
    dormant_candidates = recent_sums[
        (recent_sums["sales"] == 0) & 
        (recent_sums["family"] != "SCHOOL AND OFFICE SUPPLIES")
    ]
    dormant_series = set(zip(dormant_candidates["store_nbr"], dormant_candidates["family"]))
    
    combined_zeros = all_zero_series.union(dormant_series)
    return all_zero_series, dormant_series, combined_zeros


def apply_zero_rules(
    df_pred: pd.DataFrame,
    df_train: pd.DataFrame,
    sales_col: str = "sales",
    days_threshold: int = 30,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Applies Kaggle Grandmaster smart zero-sales post-processing rules:
      1. Forces sales = 0.0 for all 53 historically all-zero series (never sold since 2013).
      2. Forces sales = 0.0 for discontinued series with 0 sales in the last 30 days of train.
      3. CRITICAL: Strictly EXCLUDES 'SCHOOL AND OFFICE SUPPLIES' to preserve August demand surge.
      4. Clips negative predictions to 0.0: np.clip(sales, 0, None).
    
    Args:
      df_pred: DataFrame with predictions containing at least ['store_nbr', 'family', sales_col].
      df_train: Historical training DataFrame strictly before forecast origin.
      sales_col: Name of the sales prediction column.
      days_threshold: Window in days to check for dormant sales (default 30).
      verbose: Whether to log statistics.
      
    Returns:
      df_pred with modified sales column.
    """
    df_out = df_pred.copy()
    
    # Clip negative values and NaNs
    df_out[sales_col] = np.clip(df_out[sales_col].fillna(0.0), 0.0, None)
    
    # Identify zero series from valid historical training data
    all_zero_series, dormant_series, combined_zeros = get_dormant_zero_series(
        df_train, days_threshold=days_threshold
    )
    
    pairs = list(zip(df_out["store_nbr"].astype(int), df_out["family"].astype(str)))
    zero_mask = np.array([p in combined_zeros for p in pairs])
    
    num_zeroed = zero_mask.sum()
    df_out.loc[zero_mask, sales_col] = 0.0
    
    # Final clip guarantee
    df_out[sales_col] = np.clip(df_out[sales_col], 0.0, None)
    
    if verbose:
        print(f"[Smart Zero-Sales Post-Processing]:")
        print(f"  - Historically All-Zero Series : {len(all_zero_series)} series")
        print(f"  - 30-Day Dormant Series (excl. School Supplies): {len(dormant_series)} series")
        print(f"  - Total Targeted Series        : {len(combined_zeros)} series")
        print(f"  - Predictions Forced to 0.0    : {num_zeroed:,} / {len(df_out):,} rows ({num_zeroed/len(df_out)*100:.2f}%)")
        print(f"  - 'SCHOOL AND OFFICE SUPPLIES'  : 100% PROTECTED from zeroing rules.")
        
    return df_out


if __name__ == "__main__":
    print("Testing post_processing module...")
    train = pd.read_csv("data/train.csv")
    all_z, dorm_z, comb_z = get_dormant_zero_series(train, days_threshold=30)
    print(f"Verified: {len(all_z)} historically all-zero, {len(dorm_z)} dormant, {len(comb_z)} total unique zero series.")
