"""
Store Sales - Time Series Forecasting
CatBoost Native Categorical Model Training Pipeline
Phase 9 Implementation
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
from catboost import CatBoostRegressor, Pool

# Import custom modules
from src.features import build_features
from src.validation import compute_rmsle, evaluate_breakdown
from src.post_processing import apply_zero_rules


def train_catboost_model(
    data_dir: str = "data",
    start_date: str = "2016-01-01",
    model_dir: str = "model",
    val_preds_path: str = "model/val_preds_cb.npy",
    test_preds_path: str = "model/test_preds_cb.npy",
) -> Tuple[CatBoostRegressor, Dict[str, float]]:
    """
    Trains CatBoost Regressor using native categorical handling:
      - Categorical features: ['store_nbr', 'family', 'city', 'state', 'type', 'cluster']
      - Target: log1p(sales) with RMSE loss
      - Evaluates on 16-day holdout validation (2017-07-31 to 2017-08-15)
      - Saves out-of-fold validation and test log predictions to .npy files for ensembling
    """
    print("=" * 80)
    print("PHASE 9: CATBOOST NATIVE CATEGORICAL MODEL TRAINING")
    print("=" * 80)
    
    t_start = time.time()
    
    # Step 1: Feature Engineering
    train_df, test_df, feature_cols, cat_cols = build_features(
        data_dir=data_dir,
        start_date=start_date,
        drop_store52_dummy=True,
    )
    
    # Step 2: Ensure categorical columns are strings for CatBoost Pool
    print("\nPreparing categorical features for CatBoost...")
    for col in cat_cols:
        train_df[col] = train_df[col].astype(str)
        test_df[col] = test_df[col].astype(str)
        
    # Step 3: Leakage-free Holdout Split
    val_start = "2017-07-31"
    val_end = "2017-08-15"
    
    train_split = train_df[train_df["date"] < val_start].copy()
    val_split = train_df[(train_df["date"] >= val_start) & (train_df["date"] <= val_end)].copy()
    
    assert len(val_split) == 54 * 33 * 16, f"Expected 28,512 validation rows, got {len(val_split)}"
    assert train_split["date"].max() < val_split["date"].min(), "Temporal leakage detected!"
    
    X_train = train_split[feature_cols]
    y_train = train_split["log_sales"]
    
    X_val = val_split[feature_cols]
    y_val_actual = val_split["sales"].values
    y_val_log = np.log1p(y_val_actual)
    
    X_test = test_df[feature_cols]
    
    print(f"Train rows : {len(X_train):,} | Features: {len(feature_cols)} | Categoricals: {cat_cols}")
    print(f"Val rows   : {len(X_val):,} (Range: {val_start} to {val_end})")
    print(f"Test rows  : {len(X_test):,}")
    
    # Step 4: Construct CatBoost Pools
    print("\nConstructing CatBoost training and validation pools...")
    trn_pool = Pool(X_train, y_train, cat_features=cat_cols)
    val_pool = Pool(X_val, y_val_log, cat_features=cat_cols)
    test_pool = Pool(X_test, cat_features=cat_cols)
    
    # Step 5: Hyperparameters & Training
    cb_params = {
        "iterations": 750,
        "learning_rate": 0.08,
        "depth": 7,
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "random_seed": 42,
        "verbose": 50,
        "early_stopping_rounds": 40,
        "thread_count": -1,
        "task_type": "CPU",
    }
    
    print("\n" + "=" * 80)
    print("FITTING CATBOOST REGRESSOR...")
    print("=" * 80)
    cb_model = CatBoostRegressor(**cb_params)
    cb_model.fit(trn_pool, eval_set=val_pool, use_best_model=True)
    
    best_iter = cb_model.get_best_iteration()
    best_score = cb_model.get_best_score()["validation"]["RMSE"]
    print(f"\nCatBoost training complete! Best Iteration: {best_iter} | Best Validation RMSE: {best_score:.5f}")
    
    # Step 6: Predictions & Predictions Saving
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    
    val_preds_log = cb_model.predict(val_pool)
    test_preds_log = cb_model.predict(test_pool)
    
    # Save raw log predictions for ensemble
    np.save(val_preds_path, val_preds_log)
    np.save(test_preds_path, test_preds_log)
    print(f"Saved validation log predictions to: {val_preds_path}")
    print(f"Saved test log predictions to: {test_preds_path}")
    
    # Save model artifact
    cb_model_path = Path(model_dir) / "catboost_model.cbm"
    cb_model.save_model(str(cb_model_path))
    print(f"Saved CatBoost model artifact to: {cb_model_path}")
    
    # Step 7: Evaluation & Post-Processing
    val_sales_raw = np.clip(np.expm1(val_preds_log), 0.0, None)
    raw_rmsle = compute_rmsle(y_val_actual, val_sales_raw)
    
    val_eval_df = val_split[["store_nbr", "family"]].copy()
    val_eval_df["sales"] = val_sales_raw
    
    raw_train = pd.read_csv(Path(data_dir) / "train.csv")
    raw_train_pre_val = raw_train[raw_train["date"] < val_start]
    
    val_post_df = apply_zero_rules(
        df_pred=val_eval_df,
        df_train=raw_train_pre_val,
        sales_col="sales",
        days_threshold=30,
        verbose=True,
    )
    
    post_rmsle = compute_rmsle(y_val_actual, val_post_df["sales"].values)
    
    # Special focus: SCHOOL AND OFFICE SUPPLIES
    school_mask = (val_split["family"] == "SCHOOL AND OFFICE SUPPLIES").values
    school_actual = y_val_actual[school_mask]
    school_pred = val_post_df.loc[school_mask, "sales"].values
    school_rmsle = compute_rmsle(school_actual, school_pred)
    
    print("\n" + "=" * 80)
    print("CATBOOST VALIDATION PERFORMANCE")
    print("=" * 80)
    print(f"CatBoost Raw Holdout RMSLE            : {raw_rmsle:.5f}")
    print(f"CatBoost Post-processed Holdout RMSLE : {post_rmsle:.5f}")
    print(f"'SCHOOL AND OFFICE SUPPLIES' RMSLE    : {school_rmsle:.5f}")
    
    # Top 15 Feature Importances
    print("\n" + "=" * 80)
    print("TOP 15 MOST IMPORTANT FEATURES (CATBOOST FEATURE IMPORTANCE)")
    print("=" * 80)
    feature_importances = cb_model.get_feature_importance()
    feat_imp_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": feature_importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    
    for idx, row in feat_imp_df.head(15).iterrows():
        print(f"{idx + 1:<3} {row['feature']:<35} Importance: {row['importance']:>6.2f}%")
        
    elapsed = time.time() - t_start
    print(f"\nPhase 9 completed in {elapsed:.2f} seconds.")
    
    metrics = {
        "raw_rmsle": raw_rmsle,
        "post_rmsle": post_rmsle,
        "school_rmsle": school_rmsle,
        "best_iteration": best_iter,
    }
    return cb_model, metrics


def main():
    parser = argparse.ArgumentParser(description="Train CatBoost Native Categorical Model")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--start_date", type=str, default="2016-01-01", help="Training start date")
    parser.add_argument("--model_dir", type=str, default="model", help="Model directory")
    args = parser.parse_args()
    
    train_catboost_model(
        data_dir=args.data_dir,
        start_date=args.start_date,
        model_dir=args.model_dir,
    )


if __name__ == "__main__":
    main()
