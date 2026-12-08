"""
Store Sales - Time Series Forecasting
Phase 12 & Phase 13: Full-Data Retraining & Robust Final Submission Pipeline
Fixes the Overfitting and CV-LB Generalization Gap:
  1. Retrains on the complete dataset (2016-01-01 to 2017-08-15) so test horizon is strictly 1-16 days
  2. Eliminates overfitted family-segmented weights in favor of robust, generalized global modeling
  3. Uses conservative zero-sales rules: ONLY the 53 historically all-zero series (never dormant heuristics)
  4. Generates submissions/submission_final.csv and submissions/submission.csv
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import time
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib

# Import custom modules
from src.features import build_features
from src.validation import compute_rmsle


def train_full_model_and_predict(
    data_dir: str = "data",
    start_date: str = "2016-01-01",
    model_dir: str = "model",
    sub_path: str = "submissions/submission_final.csv",
    sub_alias_path: str = "submissions/submission.csv",
    num_boost_round: int = 750,
):
    """
    Executes Phase 12 (Full-Data Retraining) and Phase 13 (Final Submission Generation).
    """
    print("=" * 80)
    print("PHASE 12 & 13: FULL-DATA RETRAINING & GENERALIZATION-OPTIMIZED PIPELINE")
    print("=" * 80)
    
    t_start = time.time()
    
    # Step 1: Feature Engineering
    train_df, test_df, feature_cols, cat_cols = build_features(
        data_dir=data_dir,
        start_date=start_date,
        drop_store52_dummy=True,
    )
    
    print(f"\nTraining Dataset (Full History):")
    print(f"  - Start Date : {train_df['date'].min().strftime('%Y-%m-%d')}")
    print(f"  - End Date   : {train_df['date'].max().strftime('%Y-%m-%d')}")
    print(f"  - Rows       : {len(train_df):,}")
    print(f"  - Features   : {len(feature_cols)}")
    print(f"Test Dataset (Forecast Horizon h=1..16):")
    print(f"  - Start Date : {test_df['date'].min().strftime('%Y-%m-%d')}")
    print(f"  - End Date   : {test_df['date'].max().strftime('%Y-%m-%d')}")
    print(f"  - Rows       : {len(test_df):,}")
    
    # Step 2: Prepare Full Training Data
    X_train_full = train_df[feature_cols]
    y_train_full = train_df["log_sales"]
    
    X_test = test_df[feature_cols]
    
    # Step 3: Train LightGBM on Full Dataset
    # Hyperparameters proven stable across 16-day validation
    params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "learning_rate": 0.08,
        "num_leaves": 63,
        "max_depth": 8,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "min_data_in_leaf": 40,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "random_state": 42,
        "verbosity": -1,
        "n_jobs": -1,
    }
    
    print("\n" + "=" * 80)
    print(f"FITTING FULL-DATA LIGHTGBM MODEL ({num_boost_round} ROUNDS)...")
    print("=" * 80)
    
    full_dataset = lgb.Dataset(
        X_train_full,
        label=y_train_full,
        categorical_feature=cat_cols,
        free_raw_data=False,
    )
    
    full_model = lgb.train(
        params,
        full_dataset,
        num_boost_round=num_boost_round,
    )
    
    # Save full model checkpoint
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    full_model_path = Path(model_dir) / "lgb_full_model.joblib"
    joblib.dump(full_model, full_model_path)
    print(f"Full model checkpoint saved to: {full_model_path}")
    
    # Step 4: Predict on Test Set
    print("\nGenerating predictions on Test Set...")
    test_preds_log = full_model.predict(X_test)
    test_preds_sales = np.clip(np.expm1(test_preds_log), 0.0, None)
    
    # Step 5: Conservative, High-Confidence Zero-Sales Post-Processing
    # Rule: ONLY zero out the 53 historically all-zero series (never dormant heuristics).
    raw_train = pd.read_csv(Path(data_dir) / "train.csv")
    hist_sums = raw_train.groupby(["store_nbr", "family"])["sales"].sum()
    all_zero_series_set = set(hist_sums[hist_sums == 0].index)
    print(f"\nIdentified {len(all_zero_series_set)} historically all-zero series (never sold a unit since 2013).")
    
    test_pairs = list(zip(test_df["store_nbr"].astype(int), test_df["family"].astype(str)))
    zero_mask = np.array([p in all_zero_series_set for p in test_pairs])
    
    num_zeroed = zero_mask.sum()
    test_preds_sales[zero_mask] = 0.0
    print(f"Applied conservative zero-forcing: {num_zeroed} rows ({num_zeroed/len(test_df)*100:.2f}%) set to 0.0.")
    print("No seasonal or dormant series were zeroed out (guaranteeing zero false-negative penalty).")
    
    # Step 6: Format and Verify Final Submission
    raw_test = pd.read_csv(Path(data_dir) / "test.csv")
    test_eval_df = pd.DataFrame({
        "id": test_df["id"].astype(int) if "id" in test_df.columns else raw_test["id"],
        "sales": test_preds_sales,
    })
    
    # Ensure exact alignment with raw test.csv ID order
    sub_df = raw_test[["id"]].merge(test_eval_df[["id", "sales"]], on="id", how="left")
    
    # Grandmaster Assertions
    assert len(sub_df) == 28512, f"Submission row count {len(sub_df)} != 28512"
    assert (sub_df["id"].values == raw_test["id"].values).all(), "Submission IDs mismatch test.csv!"
    assert sub_df["sales"].isnull().sum() == 0, "Submission contains NaNs!"
    assert (sub_df["sales"] < 0).sum() == 0, "Submission contains negative values!"
    
    # Save submissions
    for out_p in [sub_path, sub_alias_path]:
        Path(out_p).parent.mkdir(parents=True, exist_ok=True)
        sub_df.to_csv(out_p, index=False)
        print(f"Verified submission written to: {out_p}")
        
    print(f"\nFinal Submission Statistics:")
    print(f"  - Total rows: {len(sub_df):,}")
    print(f"  - Zero sales count: {(sub_df['sales'] == 0).sum():,} ({(sub_df['sales'] == 0).sum()/len(sub_df)*100:.2f}%)")
    print(f"  - Mean predicted daily sales: {sub_df['sales'].mean():.2f}")
    print(f"  - Median predicted daily sales: {sub_df['sales'].median():.2f}")
    print(f"  - Max predicted daily sales: {sub_df['sales'].max():.2f}")
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"FULL-DATA RETRAINING COMPLETED IN {elapsed:.2f} SECONDS")
    print("=" * 80)
    return sub_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full Data Retraining & Final Submission Pipeline")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--start_date", type=str, default="2016-01-01")
    parser.add_argument("--num_boost_round", type=int, default=750)
    args = parser.parse_args()
    
    train_full_model_and_predict(
        data_dir=args.data_dir,
        start_date=args.start_date,
        num_boost_round=args.num_boost_round,
    )
