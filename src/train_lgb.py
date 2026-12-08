"""
Store Sales - Time Series Forecasting
LightGBM Baseline Training & Validation Pipeline
Phase 6 Implementation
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
from typing import Tuple, Dict, List

import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib

# Import validation metrics and feature builder
from src.features import build_features
from src.validation import compute_rmsle, evaluate_breakdown


def train_and_validate_lgb(
    data_dir: str = "data",
    start_date: str = "2016-01-01",
    model_save_path: str = "model/lgb_model.joblib",
    submission_path: str = "submissions/submission_lgb_baseline.csv",
) -> Tuple[lgb.Booster, Dict[str, float], pd.DataFrame]:
    """
    Executes Phase 6 LightGBM training and rigorous validation:
      1. Builds complete engineered features (Phase 4 & 5)
      2. Strictly isolates 16-day holdout validation (2017-07-31 to 2017-08-15)
      3. Trains LightGBM with objective='regression', metric='rmse' on log1p(sales)
      4. Evaluates RMSLE on validation and zero-clipping post-processing
      5. Reports Top 15 Feature Importances (Gain and Split)
      6. Evaluates breakdown by horizon (h=1..16) and by family
      7. Saves model artifact and generates test submission
    """
    print("=" * 80)
    print("PHASE 6: LIGHTGBM BASELINE TRAINING & 16-DAY HOLDOUT EVALUATION")
    print("=" * 80)
    
    t_start = time.time()
    
    # Step 1: Feature Engineering
    train_df, test_df, feature_cols, cat_cols = build_features(
        data_dir=data_dir,
        start_date=start_date,
        drop_store52_dummy=True,
    )
    
    # Step 2: Leakage-free 16-day Holdout Split
    val_start = "2017-07-31"
    val_end = "2017-08-15"
    
    train_split = train_df[train_df["date"] < val_start].copy()
    val_split = train_df[(train_df["date"] >= val_start) & (train_df["date"] <= val_end)].copy()
    
    print("\n" + "=" * 80)
    print("VALIDATION SPLIT VERIFICATION")
    print("=" * 80)
    print(f"Train split range : {train_split['date'].min().strftime('%Y-%m-%d')} to {train_split['date'].max().strftime('%Y-%m-%d')} ({len(train_split):,} rows)")
    print(f"Val split range   : {val_split['date'].min().strftime('%Y-%m-%d')} to {val_split['date'].max().strftime('%Y-%m-%d')} ({len(val_split):,} rows, {val_split['date'].nunique()} days)")
    assert len(val_split) == 54 * 33 * 16, f"Expected 28,512 validation rows, got {len(val_split)}"
    assert train_split["date"].max() < val_split["date"].min(), "Leakage detected!"
    print("Anti-leakage temporal split integrity verified: PASSED!")
    
    # Identify known all-zero series from historical train data
    raw_train = pd.read_csv(Path(data_dir) / "train.csv")
    series_sums = raw_train.groupby(["store_nbr", "family"])["sales"].sum()
    all_zero_series_set = set(series_sums[series_sums == 0].index)
    print(f"Identified {len(all_zero_series_set)} historically all-zero series for post-processing check.")
    
    # Step 3: Dataset Preparation
    X_train = train_split[feature_cols]
    y_train = train_split["log_sales"]
    
    X_val = val_split[feature_cols]
    y_val_actual = val_split["sales"].values
    y_val_log = np.log1p(y_val_actual)
    
    trn_data = lgb.Dataset(X_train, label=y_train, categorical_feature=cat_cols, free_raw_data=False)
    val_data = lgb.Dataset(X_val, label=y_val_log, reference=trn_data, categorical_feature=cat_cols, free_raw_data=False)
    
    # Hyperparameters tuned for Retail Time Series Forecasting
    params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "learning_rate": 0.08,
        "num_leaves": 63,
        "max_depth": 8,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_data_in_leaf": 50,
        "lambda_l1": 0.1,
        "lambda_l2": 1.0,
        "seed": 42,
        "verbose": -1,
        "n_jobs": -1,
    }
    
    print("\n" + "=" * 80)
    print("TRAINING LIGHTGBM MODEL...")
    print("=" * 80)
    print("Hyperparameters:")
    for k, v in params.items():
        print(f"  {k}: {v}")
        
    evals_result = {}
    model = lgb.train(
        params,
        trn_data,
        num_boost_round=1200,
        valid_sets=[trn_data, val_data],
        valid_names=["train", "valid"],
        callbacks=[
            lgb.early_stopping(stopping_rounds=60, verbose=False),
            lgb.record_evaluation(evals_result),
        ],
    )
    
    best_iteration = model.best_iteration
    best_val_rmse = evals_result["valid"]["rmse"][best_iteration - 1]
    print(f"\nTraining completed! Best Iteration: {best_iteration} | Best Valid RMSE: {best_val_rmse:.5f}")
    
    # Step 4: Out-of-Fold Validation Evaluation
    preds_log = model.predict(X_val, num_iteration=best_iteration)
    preds_sales_raw = np.clip(np.expm1(preds_log), 0.0, None)
    
    raw_rmsle = compute_rmsle(y_val_actual, preds_sales_raw)
    
    # Post-processing: Zero-out predictions for 53 known all-zero series
    val_pairs = list(zip(val_split["store_nbr"].astype(int), val_split["family"].astype(str)))
    is_all_zero_mask = np.array([pair in all_zero_series_set for pair in val_pairs])
    
    preds_sales_post = preds_sales_raw.copy()
    preds_sales_post[is_all_zero_mask] = 0.0
    post_rmsle = compute_rmsle(y_val_actual, preds_sales_post)
    
    print("\n" + "=" * 80)
    print("VALIDATION PERFORMANCE & BENCHMARK COMPARISON")
    print("=" * 80)
    
    benchmarks = [
        ("Naive (Day -1 Flat)", 0.65948),
        ("Same Weekday 2 Weeks Ago (Lag 14)", 0.62893),
        ("Same Weekday Last Week (Lag 7)", 0.61704),
        ("4-Week Seasonal Median", 0.54860),
        ("4-Week Seasonal Mean (Best Statistical)", 0.53113),
        ("LightGBM Baseline (Raw)", raw_rmsle),
        ("LightGBM Baseline (Post-processed All-Zero)", post_rmsle),
    ]
    
    print(f"{'Model / Strategy':<45} {'Holdout RMSLE':<15} {'Improvement vs Best Baseline'}")
    print("-" * 80)
    best_baseline = 0.53113
    for name, sc in benchmarks:
        diff_pct = ((best_baseline - sc) / best_baseline) * 100
        diff_str = f"+{diff_pct:.2f}% improvement" if diff_pct > 0 else (f"{diff_pct:.2f}%" if diff_pct < 0 else "Baseline Bar")
        tag = "<- NEW LEADER!" if sc == min(b[1] for b in benchmarks) else ""
        print(f"{name:<45} {sc:.5f}         {diff_str:<20} {tag}")
        
    # Step 5: Feature Importances
    print("\n" + "=" * 80)
    print("TOP 15 MOST IMPORTANT FEATURES (LIGHTGBM GAIN IMPORTANCE)")
    print("=" * 80)
    gain_importance = model.feature_importance(importance_type="gain")
    split_importance = model.feature_importance(importance_type="split")
    
    feat_imp_df = pd.DataFrame({
        "feature": feature_cols,
        "gain": gain_importance,
        "split": split_importance,
    }).sort_values("gain", ascending=False).reset_index(drop=True)
    
    total_gain = feat_imp_df["gain"].sum()
    feat_imp_df["gain_pct"] = (feat_imp_df["gain"] / total_gain) * 100
    
    print(f"{'Rank':<5} {'Feature Name':<35} {'Gain Pct':<12} {'Split Count'}")
    print("-" * 65)
    for idx, row in feat_imp_df.head(15).iterrows():
        print(f"{idx + 1:<5} {row['feature']:<35} {row['gain_pct']:>6.2f}%       {int(row['split']):>8,d}")
        
    # Step 6: Horizon and Family Breakdown
    print("\n" + "=" * 80)
    print("DETAILED BREAKDOWN EVALUATION")
    print("=" * 80)
    breakdown = evaluate_breakdown(val_split, preds_sales_post)
    
    print("\n[RMSLE by Horizon Day (h = 1 to 16)]:")
    print("h=1..4   : " + ", ".join(f"d{int(r['horizon_day'])}: {r['rmsle']:.4f}" for _, r in breakdown["by_horizon"].iloc[0:4].iterrows()))
    print("h=5..8   : " + ", ".join(f"d{int(r['horizon_day'])}: {r['rmsle']:.4f}" for _, r in breakdown["by_horizon"].iloc[4:8].iterrows()))
    print("h=9..12  : " + ", ".join(f"d{int(r['horizon_day'])}: {r['rmsle']:.4f}" for _, r in breakdown["by_horizon"].iloc[8:12].iterrows()))
    print("h=13..16 : " + ", ".join(f"d{int(r['horizon_day'])}: {r['rmsle']:.4f}" for _, r in breakdown["by_horizon"].iloc[12:16].iterrows()))
    
    print("\n[Top 5 Best Predicted Product Families (Lowest RMSLE)]:")
    for _, r in breakdown["by_family"].tail(5).iloc[::-1].iterrows():
        print(f"  * {r['family']:<30}: RMSLE = {r['rmsle']:.4f}")
        
    print("\n[Top 5 Hardest Product Families (Highest RMSLE)]:")
    for _, r in breakdown["by_family"].head(5).iterrows():
        print(f"  * {r['family']:<30}: RMSLE = {r['rmsle']:.4f}")
        
    # Step 7: Save Model Artifact
    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_save_path)
    print(f"\nModel artifact successfully saved to: {model_save_path}")
    
    # Step 8: Generate Test Predictions & Submission Verification
    print("\n" + "=" * 80)
    print("GENERATING TEST SET SUBMISSION (VERIFICATION)")
    print("=" * 80)
    X_test = test_df[feature_cols]
    test_preds_log = model.predict(X_test, num_iteration=best_iteration)
    test_preds_sales = np.clip(np.expm1(test_preds_log), 0.0, None)
    
    # Post-process all-zero series in test
    test_pairs = list(zip(test_df["store_nbr"].astype(int), test_df["family"].astype(str)))
    test_all_zero_mask = np.array([pair in all_zero_series_set for pair in test_pairs])
    test_preds_sales[test_all_zero_mask] = 0.0
    
    raw_test = pd.read_csv(Path(data_dir) / "test.csv")
    sub_df_pred = pd.DataFrame({
        "id": test_df["id"].astype(int) if "id" in test_df.columns else raw_test["id"],
        "sales": test_preds_sales,
    })
    # Strictly align row ordering to test.csv / sample_submission.csv IDs
    sub_df = raw_test[["id"]].merge(sub_df_pred, on="id", how="left")
    
    # Integrity checks on submission
    assert len(sub_df) == 28512, f"Submission row count {len(sub_df)} != 28512"
    assert (sub_df["id"].values == raw_test["id"].values).all(), "Submission IDs do not match test.csv!"
    assert sub_df["sales"].isnull().sum() == 0, "Submission contains NaNs!"
    assert (sub_df["sales"] < 0).sum() == 0, "Submission contains negative values!"
    
    Path(submission_path).parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(submission_path, index=False)
    print(f"Submission generated and verified: {submission_path}")
    print(f"  - Rows: {len(sub_df):,}")
    print(f"  - Nulls: {sub_df['sales'].isnull().sum()}")
    print(f"  - Negative values: {(sub_df['sales'] < 0).sum()}")
    print(f"  - Sales range: min={sub_df['sales'].min():.2f}, mean={sub_df['sales'].mean():.2f}, max={sub_df['sales'].max():.2f}")
    
    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"SPRINT 2 COMPLETED IN {elapsed:.2f} SECONDS | FINAL HOLDOUT RMSLE: {post_rmsle:.5f}")
    print("=" * 80)
    
    metrics = {
        "raw_rmsle": raw_rmsle,
        "post_rmsle": post_rmsle,
        "best_iteration": best_iteration,
        "best_val_rmse": best_val_rmse,
    }
    return model, metrics, feat_imp_df


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM Baseline Model")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--start_date", type=str, default="2016-01-01", help="Training start date")
    parser.add_argument("--model_path", type=str, default="model/lgb_model.joblib", help="Model save path")
    parser.add_argument("--sub_path", type=str, default="submissions/submission_lgb_baseline.csv", help="Submission save path")
    args = parser.parse_args()
    
    train_and_validate_lgb(
        data_dir=args.data_dir,
        start_date=args.start_date,
        model_save_path=args.model_path,
        submission_path=args.sub_path,
    )


if __name__ == "__main__":
    main()
