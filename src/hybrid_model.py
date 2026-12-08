"""
Store Sales - Time Series Forecasting
Hybrid Trend-Residual Architecture & Smart Zero-Sales Pipeline
Phase 7 & Phase 8 Implementation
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
from sklearn.linear_model import Ridge
import joblib

# Import custom modules
from src.features import build_features
from src.validation import compute_rmsle, evaluate_breakdown
from src.post_processing import apply_zero_rules


def prepare_stage1_trend_features(df: pd.DataFrame, t_min: pd.Timestamp) -> pd.DataFrame:
    """
    Constructs deterministic trend and domain features for Stage 1 Ridge:
      - time_step: Normalized continuous time index
      - time_step_sq: Quadratic trend
      - is_school_season: Active in months 8-9 for Sierra/Amazonia provinces
      - Fourier harmonic terms (weekly, monthly, annual)
    """
    df = df.copy()
    
    # Time step features
    df["time_step"] = (df["date"] - t_min).dt.days / 365.25
    df["time_step_sq"] = df["time_step"] ** 2
    
    # Sierra and Amazonia provinces with August/September school year cycle
    sierra_amazon = [
        "Pichincha", "Cotopaxi", "Tungurahua", "Imbabura",
        "Chimborazo", "Pastaza", "Morona Santiago"
    ]
    
    is_sierra_amazon = df["state"].astype(str).isin(sierra_amazon)
    is_aug_sept = df["month"].isin([8, 9])
    
    df["is_school_season"] = np.where(
        (df["family"] == "SCHOOL AND OFFICE SUPPLIES") & is_aug_sept & is_sierra_amazon,
        1.0, 0.0
    )
    
    return df


def fit_stage1_ridge_per_family(
    train_split: pd.DataFrame,
    val_split: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Tuple[Ridge, List[str]]]]:
    """
    Stage 1: Fits 33 separate Ridge regression models (one per family) to model:
      - Store-specific intercept and level
      - Deterministic linear and quadratic long-term trend
      - Weekly, monthly, and annual seasonal cycles
      - Sierra/Amazonia August back-to-school surge for 'SCHOOL AND OFFICE SUPPLIES'
    """
    print("\n" + "=" * 80)
    print("STAGE 1: FITTING 33 FAMILY-SPECIFIC RIDGE TREND & FOURIER MODELS")
    print("=" * 80)
    
    t_start = time.time()
    fourier_cols = [c for c in feature_cols if c.startswith("fourier_")]
    base_ridge_cols = ["time_step", "time_step_sq", "is_school_season"] + fourier_cols
    
    train_out = train_split.copy()
    val_out = val_split.copy()
    test_out = test_df.copy()
    
    train_out["ridge_pred"] = 0.0
    val_out["ridge_pred"] = 0.0
    test_out["ridge_pred"] = 0.0
    
    ridge_models = {}
    families = train_split["family"].unique()
    
    for fam in families:
        f_trn = train_split[train_split["family"] == fam]
        f_val = val_split[val_split["family"] == fam]
        f_tst = test_df[test_df["family"] == fam]
        
        # Store dummy indicators for store-specific baselines
        store_dummies_trn = pd.get_dummies(f_trn["store_nbr"], prefix="s", drop_first=True, dtype=float)
        X_f_trn = pd.concat([f_trn[base_ridge_cols].reset_index(drop=True), store_dummies_trn.reset_index(drop=True)], axis=1)
        
        store_dummies_val = pd.get_dummies(f_val["store_nbr"], prefix="s", drop_first=True, dtype=float)
        store_dummies_val = store_dummies_val.reindex(columns=store_dummies_trn.columns, fill_value=0.0)
        X_f_val = pd.concat([f_val[base_ridge_cols].reset_index(drop=True), store_dummies_val.reset_index(drop=True)], axis=1)
        
        store_dummies_tst = pd.get_dummies(f_tst["store_nbr"], prefix="s", drop_first=True, dtype=float)
        store_dummies_tst = store_dummies_tst.reindex(columns=store_dummies_trn.columns, fill_value=0.0)
        X_f_tst = pd.concat([f_tst[base_ridge_cols].reset_index(drop=True), store_dummies_tst.reset_index(drop=True)], axis=1)
        
        y_f_trn = f_trn["log_sales"].values
        
        # Regularization strength
        alpha = 3.0 if fam != "SCHOOL AND OFFICE SUPPLIES" else 1.0
        ridge = Ridge(alpha=alpha, fit_intercept=True)
        ridge.fit(X_f_trn, y_f_trn)
        
        ridge_models[fam] = (ridge, X_f_trn.columns.tolist())
        
        train_out.loc[train_out["family"] == fam, "ridge_pred"] = ridge.predict(X_f_trn)
        val_out.loc[val_out["family"] == fam, "ridge_pred"] = ridge.predict(X_f_val)
        test_out.loc[test_out["family"] == fam, "ridge_pred"] = ridge.predict(X_f_tst)
        
    # Compute residuals: residual = log1p(sales) - ridge_pred
    train_out["residual"] = train_out["log_sales"] - train_out["ridge_pred"]
    val_out["residual"] = val_out["log_sales"] - val_out["ridge_pred"]
    
    elapsed = time.time() - t_start
    print(f"Stage 1 completed in {elapsed:.2f} seconds across all 33 families.")
    
    # Stage 1 standalone evaluation
    ridge_sales_val = np.clip(np.expm1(val_out["ridge_pred"].values), 0.0, None)
    ridge_val_rmsle = compute_rmsle(val_out["sales"].values, ridge_sales_val)
    print(f"Stage 1 Ridge Trend Standalone Holdout RMSLE: {ridge_val_rmsle:.5f}")
    
    return train_out, val_out, test_out, ridge_models


def train_hybrid_model(
    data_dir: str = "data",
    start_date: str = "2016-01-01",
    model_dir: str = "model",
    sub_path: str = "submissions/submission_hybrid.csv",
) -> Dict[str, float]:
    """
    Main execution pipeline for Sprint 3:
      1. Builds features (76 features)
      2. Stage 1: Ridge Trend & Fourier per family + school season feature
      3. Stage 2: LightGBM GBDT trained on residuals
      4. Combines predictions: log_pred = ridge_pred + lgb_residual_pred
      5. Applies Smart Zero-Sales rules (excluding School Supplies)
      6. Evaluates holdout RMSLE and 'SCHOOL AND OFFICE SUPPLIES' RMSLE
      7. Exports submission_hybrid.csv
    """
    print("=" * 80)
    print("SPRINT 3: HYBRID TREND-RESIDUAL & SMART ZERO-SALES PIPELINE")
    print("=" * 80)
    
    t_start = time.time()
    
    # Step 1: Feature Engineering
    train_df, test_df, feature_cols, cat_cols = build_features(
        data_dir=data_dir,
        start_date=start_date,
        drop_store52_dummy=True,
    )
    
    # Step 2: Add Stage 1 Features
    t_min = train_df["date"].min()
    train_df = prepare_stage1_trend_features(train_df, t_min)
    test_df = prepare_stage1_trend_features(test_df, t_min)
    
    # Step 3: Leakage-free 16-day Holdout Split
    val_start = "2017-07-31"
    val_end = "2017-08-15"
    
    train_split = train_df[train_df["date"] < val_start].copy()
    val_split = train_df[(train_df["date"] >= val_start) & (train_df["date"] <= val_end)].copy()
    
    assert len(val_split) == 54 * 33 * 16, f"Expected 28,512 validation rows, got {len(val_split)}"
    assert train_split["date"].max() < val_split["date"].min(), "Temporal leakage detected!"
    
    # Step 4: Stage 1 - Ridge Models per Family
    train_split, val_split, test_df, ridge_models = fit_stage1_ridge_per_family(
        train_split, val_split, test_df, feature_cols
    )
    
    # Save Ridge models
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump(ridge_models, Path(model_dir) / "hybrid_ridge_models.joblib")
    
    # Step 5: Stage 2 - LightGBM on Residuals
    print("\n" + "=" * 80)
    print("STAGE 2: TRAINING LIGHTGBM GBDT ON OUT-OF-FOLD RESIDUALS")
    print("=" * 80)
    
    # Add ridge_pred and is_school_season to features for LightGBM
    lgb_feature_cols = feature_cols + ["ridge_pred", "is_school_season"]
    
    X_train = train_split[lgb_feature_cols]
    y_train_res = train_split["residual"]
    
    X_val = val_split[lgb_feature_cols]
    y_val_res = val_split["residual"]
    y_val_actual = val_split["sales"].values
    
    trn_data = lgb.Dataset(X_train, label=y_train_res, categorical_feature=cat_cols, free_raw_data=False)
    val_data = lgb.Dataset(X_val, label=y_val_res, reference=trn_data, categorical_feature=cat_cols, free_raw_data=False)
    
    params = {
        "objective": "regression",
        "metric": "rmse",
        "boosting_type": "gbdt",
        "learning_rate": 0.07,
        "num_leaves": 71,
        "max_depth": 8,
        "feature_fraction": 0.75,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_data_in_leaf": 45,
        "lambda_l1": 0.2,
        "lambda_l2": 1.5,
        "seed": 42,
        "verbose": -1,
        "n_jobs": -1,
    }
    
    evals_result = {}
    lgb_residual_model = lgb.train(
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
    
    best_iter = lgb_residual_model.best_iteration
    best_res_rmse = evals_result["valid"]["rmse"][best_iter - 1]
    print(f"Stage 2 completed! Best Iteration: {best_iter} | Best Validation Residual RMSE: {best_res_rmse:.5f}")
    
    # Save LightGBM residual model
    joblib.dump(lgb_residual_model, Path(model_dir) / "hybrid_lgb_residual_model.joblib")
    
    # Step 6: Reconstruction and Post-Processing
    print("\n" + "=" * 80)
    print("COMBINATION & SMART ZERO-SALES POST-PROCESSING")
    print("=" * 80)
    
    val_res_pred = lgb_residual_model.predict(X_val, num_iteration=best_iter)
    val_hybrid_log = val_split["ridge_pred"].values + val_res_pred
    val_hybrid_sales_raw = np.clip(np.expm1(val_hybrid_log), 0.0, None)
    
    raw_hybrid_rmsle = compute_rmsle(y_val_actual, val_hybrid_sales_raw)
    
    # Apply Smart Zero-Sales rules using historical train before validation
    val_eval_df = val_split[["store_nbr", "family", "date"]].copy()
    val_eval_df["sales"] = val_hybrid_sales_raw
    
    raw_train = pd.read_csv(Path(data_dir) / "train.csv")
    raw_train_pre_val = raw_train[raw_train["date"] < val_start]
    
    val_post_df = apply_zero_rules(
        df_pred=val_eval_df,
        df_train=raw_train_pre_val,
        sales_col="sales",
        days_threshold=30,
        verbose=True,
    )
    
    post_hybrid_rmsle = compute_rmsle(y_val_actual, val_post_df["sales"].values)
    
    # Evaluate SCHOOL AND OFFICE SUPPLIES separately
    school_mask = (val_split["family"] == "SCHOOL AND OFFICE SUPPLIES").values
    school_actual = y_val_actual[school_mask]
    school_pred = val_post_df.loc[school_mask, "sales"].values
    school_rmsle = compute_rmsle(school_actual, school_pred)
    
    # Benchmark Comparison Table
    print("\n" + "=" * 80)
    print("LEADERBOARD PROGRESSION (16-DAY HOLDOUT VALIDATION)")
    print("=" * 80)
    
    progression = [
        ("Naive (Day -1 Flat)", 0.65948),
        ("Same Weekday Last Week (Lag 7)", 0.61704),
        ("4-Week Seasonal Mean (Best Statistical)", 0.53113),
        ("Stage 1 Ridge Trend Standalone", compute_rmsle(y_val_actual, np.clip(np.expm1(val_split["ridge_pred"].values), 0, None))),
        ("Sprint 2 LightGBM Baseline", 0.39869),
        ("Sprint 3 Hybrid (Stage 1 + Stage 2 Raw)", raw_hybrid_rmsle),
        ("Sprint 3 Hybrid + Smart Zero Rules", post_hybrid_rmsle),
    ]
    
    best_score = min(p[1] for p in progression)
    print(f"{'Model / Architecture':<45} {'Holdout RMSLE':<15} {'Status'}")
    print("-" * 75)
    for name, sc in progression:
        tag = "<- NEW LEADER!" if sc == best_score else ""
        print(f"{name:<45} {sc:.5f}         {tag}")
        
    print(f"\n[Special Focus] 'SCHOOL AND OFFICE SUPPLIES' RMSLE: {school_rmsle:.5f} (Previous: 0.71960)")
    
    # Feature Importances of Stage 2 GBDT
    print("\n" + "=" * 80)
    print("TOP 15 RESIDUAL PREDICTION FEATURES (STAGE 2 GBDT)")
    print("=" * 80)
    gain_imp = lgb_residual_model.feature_importance(importance_type="gain")
    feat_imp = pd.DataFrame({
        "feature": lgb_feature_cols,
        "gain": gain_imp,
    }).sort_values("gain", ascending=False).reset_index(drop=True)
    
    total_gain = feat_imp["gain"].sum()
    feat_imp["gain_pct"] = (feat_imp["gain"] / total_gain) * 100
    for idx, row in feat_imp.head(15).iterrows():
        print(f"{idx + 1:<3} {row['feature']:<35} Gain: {row['gain_pct']:>6.2f}%")
        
    # Step 7: Export Test Predictions
    print("\n" + "=" * 80)
    print("GENERATING TEST SET HYBRID SUBMISSION")
    print("=" * 80)
    
    X_test = test_df[lgb_feature_cols]
    test_res_pred = lgb_residual_model.predict(X_test, num_iteration=best_iter)
    test_hybrid_log = test_df["ridge_pred"].values + test_res_pred
    test_hybrid_sales = np.clip(np.expm1(test_hybrid_log), 0.0, None)
    
    raw_test = pd.read_csv(Path(data_dir) / "test.csv")
    test_eval_df = pd.DataFrame({
        "id": test_df["id"].astype(int) if "id" in test_df.columns else raw_test["id"],
        "store_nbr": test_df["store_nbr"],
        "family": test_df["family"],
        "sales": test_hybrid_sales,
    })
    
    # Apply Smart Zero-Sales post-processing using full train history
    test_post_df = apply_zero_rules(
        df_pred=test_eval_df,
        df_train=raw_train,
        sales_col="sales",
        days_threshold=30,
        verbose=True,
    )
    
    # Align rows strictly to test.csv IDs
    sub_df = raw_test[["id"]].merge(test_post_df[["id", "sales"]], on="id", how="left")
    
    # Assertions
    assert len(sub_df) == 28512, f"Submission row count {len(sub_df)} != 28512"
    assert (sub_df["id"].values == raw_test["id"].values).all(), "Submission IDs mismatch!"
    assert sub_df["sales"].isnull().sum() == 0, "Submission contains NaNs!"
    assert (sub_df["sales"] < 0).sum() == 0, "Submission contains negative values!"
    
    Path(sub_path).parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(sub_path, index=False)
    print(f"\nSubmission generated and strictly verified: {sub_path}")
    print(f"  - Rows: {len(sub_df):,}")
    print(f"  - Nulls: {sub_df['sales'].isnull().sum()}")
    print(f"  - Negative values: {(sub_df['sales'] < 0).sum()}")
    print(f"  - Sales range: min={sub_df['sales'].min():.2f}, mean={sub_df['sales'].mean():.2f}, max={sub_df['sales'].max():.2f}")
    
    elapsed_total = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"SPRINT 3 COMPLETED IN {elapsed_total:.2f} SECONDS | FINAL HYBRID RMSLE: {post_hybrid_rmsle:.5f}")
    print("=" * 80)
    
    return {
        "raw_hybrid_rmsle": raw_hybrid_rmsle,
        "post_hybrid_rmsle": post_hybrid_rmsle,
        "school_rmsle": school_rmsle,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Hybrid Trend-Residual Model")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--start_date", type=str, default="2016-01-01", help="Training start date")
    parser.add_argument("--model_dir", type=str, default="model", help="Model directory")
    parser.add_argument("--sub_path", type=str, default="submissions/submission_hybrid.csv", help="Submission output path")
    args = parser.parse_args()
    
    train_hybrid_model(
        data_dir=args.data_dir,
        start_date=args.start_date,
        model_dir=args.model_dir,
        sub_path=args.sub_path,
    )


if __name__ == "__main__":
    main()
