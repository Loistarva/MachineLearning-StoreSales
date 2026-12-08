"""
Store Sales - Time Series Forecasting
Optimal Constrained Ensembling (SLSQP) & Pillar Blending
Phase 11 Implementation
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
from scipy.optimize import minimize
import joblib

# Import custom modules
from src.features import build_features
from src.validation import compute_rmsle, evaluate_breakdown
from src.post_processing import apply_zero_rules
from src.hybrid_model import prepare_stage1_trend_features


def load_or_generate_lgb_predictions(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    model_path: str = "model/lgb_model.joblib",
    val_cache: str = "model/val_preds_lgb.npy",
    test_cache: str = "model/test_preds_lgb.npy",
) -> Tuple[np.ndarray, np.ndarray]:
    """Loads or computes validation and test log predictions from Sprint 2 LightGBM model."""
    if Path(val_cache).exists() and Path(test_cache).exists():
        print(f"Loading cached LightGBM predictions from {val_cache}...")
        return np.load(val_cache), np.load(test_cache)
        
    print("Generating LightGBM predictions from saved model...")
    model = joblib.load(model_path)
    val_split = train_df[(train_df["date"] >= "2017-07-31") & (train_df["date"] <= "2017-08-15")]
    
    val_preds = model.predict(val_split[feature_cols])
    test_preds = model.predict(test_df[feature_cols])
    
    np.save(val_cache, val_preds)
    np.save(test_cache, test_preds)
    return val_preds, test_preds


def load_or_generate_hybrid_predictions(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    ridge_path: str = "model/hybrid_ridge_models.joblib",
    lgb_res_path: str = "model/hybrid_lgb_residual_model.joblib",
    val_cache: str = "model/val_preds_hybrid.npy",
    test_cache: str = "model/test_preds_hybrid.npy",
) -> Tuple[np.ndarray, np.ndarray]:
    """Loads or computes validation and test log predictions from Sprint 3 Hybrid model."""
    if Path(val_cache).exists() and Path(test_cache).exists():
        print(f"Loading cached Hybrid predictions from {val_cache}...")
        return np.load(val_cache), np.load(test_cache)
        
    print("Generating Hybrid predictions from saved Ridge and GBDT models...")
    ridge_models = joblib.load(ridge_path)
    lgb_res_model = joblib.load(lgb_res_path)
    
    t_min = train_df["date"].min()
    trn_aug = prepare_stage1_trend_features(train_df, t_min)
    tst_aug = prepare_stage1_trend_features(test_df, t_min)
    
    val_split = trn_aug[(trn_aug["date"] >= "2017-07-31") & (trn_aug["date"] <= "2017-08-15")].copy()
    test_split = tst_aug.copy()
    
    fourier_cols = [c for c in feature_cols if c.startswith("fourier_")]
    base_ridge_cols = ["time_step", "time_step_sq", "is_school_season"] + fourier_cols
    
    val_split["ridge_pred"] = 0.0
    test_split["ridge_pred"] = 0.0
    
    for fam in val_split["family"].unique():
        ridge, cols = ridge_models[fam]
        
        f_val = val_split[val_split["family"] == fam]
        dummies_val = pd.get_dummies(f_val["store_nbr"], prefix="s", drop_first=True, dtype=float)
        X_val = pd.concat([f_val[base_ridge_cols].reset_index(drop=True), dummies_val.reset_index(drop=True)], axis=1)
        X_val = X_val.reindex(columns=cols, fill_value=0.0)
        val_split.loc[val_split["family"] == fam, "ridge_pred"] = ridge.predict(X_val)
        
        f_tst = test_split[test_split["family"] == fam]
        dummies_tst = pd.get_dummies(f_tst["store_nbr"], prefix="s", drop_first=True, dtype=float)
        X_tst = pd.concat([f_tst[base_ridge_cols].reset_index(drop=True), dummies_tst.reset_index(drop=True)], axis=1)
        X_tst = X_tst.reindex(columns=cols, fill_value=0.0)
        test_split.loc[test_split["family"] == fam, "ridge_pred"] = ridge.predict(X_tst)
        
    lgb_feature_cols = feature_cols + ["ridge_pred", "is_school_season"]
    val_res = lgb_res_model.predict(val_split[lgb_feature_cols])
    test_res = lgb_res_model.predict(test_split[lgb_feature_cols])
    
    val_preds = val_split["ridge_pred"].values + val_res
    test_preds = test_split["ridge_pred"].values + test_res
    
    np.save(val_cache, val_preds)
    np.save(test_cache, test_preds)
    return val_preds, test_preds


def optimize_ensemble_weights(
    val_preds_matrix: np.ndarray,
    y_val_actual: np.ndarray,
    val_eval_df: pd.DataFrame,
    raw_train_pre_val: pd.DataFrame,
) -> Tuple[np.ndarray, float]:
    """
    Finds optimal weights (w1, w2, w3) via SLSQP constrained optimization directly on RMSLE:
      Objective: RMSLE(y_val, apply_zero_rules(expm1(sum(w_i * log_pred_i))))
      Constraints: sum(w) = 1.0, 0.0 <= w_i <= 1.0
    """
    print("\n" + "=" * 80)
    print("SLSQP CONSTRAINED OPTIMIZATION: FINDING OPTIMAL ENSEMBLE WEIGHTS")
    print("=" * 80)
    
    def objective_fn(weights: np.ndarray) -> float:
        w = weights / np.sum(weights)
        ens_log = np.dot(val_preds_matrix, w)
        ens_sales = np.clip(np.expm1(ens_log), 0.0, None)
        
        eval_df = val_eval_df.copy()
        eval_df["sales"] = ens_sales
        eval_df = apply_zero_rules(eval_df, raw_train_pre_val, sales_col="sales", verbose=False)
        
        return compute_rmsle(y_val_actual, eval_df["sales"].values)
        
    init_weights = np.array([1.0 / val_preds_matrix.shape[1]] * val_preds_matrix.shape[1])
    bounds = [(0.0, 1.0) for _ in range(val_preds_matrix.shape[1])]
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    
    res = minimize(
        objective_fn,
        init_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-6, "maxiter": 200, "disp": False},
    )
    
    optimal_weights = res.x / np.sum(res.x)
    best_rmsle = res.fun
    
    return optimal_weights, best_rmsle


def optimize_family_specific_weights(
    val_split: pd.DataFrame,
    test_df: pd.DataFrame,
    val_matrix: np.ndarray,
    test_matrix: np.ndarray,
    y_val_actual: np.ndarray,
    raw_train_pre_val: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray], float]:
    """
    Optimizes SLSQP ensemble weights independently for each of the 33 product families.
    Returns:
      opt_val_log, opt_test_log, family_weights_dict, family_segment_rmsle
    """
    families = val_split["family"].unique()
    opt_val_log = np.zeros(len(val_split))
    opt_test_log = np.zeros(len(test_df))
    family_weights = {}
    
    for fam in families:
        v_idx = (val_split["family"] == fam).values
        t_idx = (test_df["family"] == fam).values
        
        y_f = y_val_actual[v_idx]
        M_v_f = val_matrix[v_idx]
        M_t_f = test_matrix[t_idx]
        
        def obj_f(w: np.ndarray) -> float:
            w_norm = w / np.sum(w)
            pred_f = np.clip(np.expm1(np.dot(M_v_f, w_norm)), 0.0, None)
            return compute_rmsle(y_f, pred_f)
            
        bounds = [(0.0, 1.0) for _ in range(val_matrix.shape[1])]
        constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
        
        res = minimize(
            obj_f,
            [1.0 / val_matrix.shape[1]] * val_matrix.shape[1],
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-6, "maxiter": 100, "disp": False},
        )
        
        w_f = res.x / np.sum(res.x)
        family_weights[fam] = w_f
        
        opt_val_log[v_idx] = np.dot(M_v_f, w_f)
        opt_test_log[t_idx] = np.dot(M_t_f, w_f)
        
    eval_df = val_split[["store_nbr", "family"]].copy()
    eval_df["sales"] = np.clip(np.expm1(opt_val_log), 0.0, None)
    eval_df = apply_zero_rules(eval_df, raw_train_pre_val, sales_col="sales", verbose=False)
    
    fam_rmsle = compute_rmsle(y_val_actual, eval_df["sales"].values)
    return opt_val_log, opt_test_log, family_weights, fam_rmsle


def run_ensemble_pipeline(
    data_dir: str = "data",
    start_date: str = "2016-01-01",
    sub_path: str = "submissions/submission_ensemble_optimal.csv",
    use_family_segments: bool = False,
):
    """Executes Sprint 4 multi-model ensembling and optimal submission generation."""
    print("=" * 80)
    print("SPRINT 4: THREE-PILLAR ENSEMBLE & SLSQP CONSTRAINED OPTIMIZATION")
    print("=" * 80)
    
    t_start = time.time()
    
    # Step 1: Feature Engineering
    train_df, test_df, feature_cols, cat_cols = build_features(
        data_dir=data_dir,
        start_date=start_date,
        drop_store52_dummy=True,
    )
    
    val_start = "2017-07-31"
    val_end = "2017-08-15"
    val_split = train_df[(train_df["date"] >= val_start) & (train_df["date"] <= val_end)].copy()
    y_val_actual = val_split["sales"].values
    
    raw_train = pd.read_csv(Path(data_dir) / "train.csv")
    raw_train_pre_val = raw_train[raw_train["date"] < val_start]
    
    # Step 2: Load/Generate Predictions of 3 Pillars
    print("\nLoading Pillar Model Predictions...")
    # Model 1: Direct LightGBM
    val_p_lgb, test_p_lgb = load_or_generate_lgb_predictions(train_df, test_df, feature_cols)
    # Model 2: Two-Stage Hybrid
    val_p_hyb, test_p_hyb = load_or_generate_hybrid_predictions(train_df, test_df, feature_cols)
    # Model 3: CatBoost Native Categorical
    cb_val_cache = "model/val_preds_cb.npy"
    cb_test_cache = "model/test_preds_cb.npy"
    if not (Path(cb_val_cache).exists() and Path(cb_test_cache).exists()):
        raise FileNotFoundError("CatBoost predictions not found! Run src/train_catboost.py first.")
    val_p_cb = np.load(cb_val_cache)
    test_p_cb = np.load(cb_test_cache)
    
    print(f"Pillar 1 (Direct LightGBM) : Val shape={val_p_lgb.shape}, Test shape={test_p_lgb.shape}")
    print(f"Pillar 2 (Hybrid Model)    : Val shape={val_p_hyb.shape}, Test shape={test_p_hyb.shape}")
    print(f"Pillar 3 (CatBoost Model)  : Val shape={val_p_cb.shape}, Test shape={test_p_cb.shape}")
    
    # Step 3: Evaluate Individual Standalone Performances
    val_eval_df = val_split[["store_nbr", "family"]].copy()
    
    def score_single(preds_log):
        df_tmp = val_eval_df.copy()
        df_tmp["sales"] = np.clip(np.expm1(preds_log), 0, None)
        df_tmp = apply_zero_rules(df_tmp, raw_train_pre_val, sales_col="sales", verbose=False)
        return compute_rmsle(y_val_actual, df_tmp["sales"].values)
        
    rmsle_lgb = score_single(val_p_lgb)
    rmsle_hyb = score_single(val_p_hyb)
    rmsle_cb = score_single(val_p_cb)
    
    # Equal-weighted baseline ensemble
    val_equal_log = (val_p_lgb + val_p_hyb + val_p_cb) / 3.0
    rmsle_equal = score_single(val_equal_log)
    
    # Step 4: SLSQP Optimization
    val_matrix = np.column_stack([val_p_lgb, val_p_hyb, val_p_cb])
    test_matrix = np.column_stack([test_p_lgb, test_p_hyb, test_p_cb])
    
    opt_weights, opt_rmsle = optimize_ensemble_weights(
        val_matrix, y_val_actual, val_eval_df, raw_train_pre_val
    )
    w_lgb, w_hyb, w_cb = opt_weights
    
    # Family-specific segment optimization
    fam_val_log, fam_test_log, fam_weights, fam_rmsle = optimize_family_specific_weights(
        val_split, test_df, val_matrix, test_matrix, y_val_actual, raw_train_pre_val
    )
    
    # Step 5: Leaderboard Progression
    print("\n" + "=" * 80)
    print("LEADERBOARD PROGRESSION (16-DAY HOLDOUT VALIDATION)")
    print("=" * 80)
    
    leaderboard = [
        ("Naive (Day -1 Flat)", 0.65948),
        ("Same Weekday Last Week (Lag 7)", 0.61704),
        ("4-Week Seasonal Mean (Best Statistical)", 0.53113),
        ("Pillar 3: CatBoost Alone", rmsle_cb),
        ("Pillar 1: Direct LightGBM Alone", rmsle_lgb),
        ("Pillar 2: Hybrid Ridge + GBDT Alone", rmsle_hyb),
        ("Equal Ensemble (1/3 LGB + 1/3 Hyb + 1/3 CB)", rmsle_equal),
        ("Global SLSQP Ensemble Blend", opt_rmsle),
        ("Family-Segmented SLSQP Ensemble", fam_rmsle),
    ]
    
    best_sc = min(l[1] for l in leaderboard)
    print(f"{'Model / Architecture':<45} {'Holdout RMSLE':<15} {'Status'}")
    print("-" * 75)
    for name, sc in leaderboard:
        tag = "<- NEW LEADER!" if sc == best_sc else ""
        print(f"{name:<45} {sc:.5f}         {tag}")
        
    print(f"\n[Global Optimal Weight Distribution]:")
    print(f"  * Direct LightGBM Weight (w1) : {w_lgb * 100:>6.2f}%")
    print(f"  * Two-Stage Hybrid Weight (w2): {w_hyb * 100:>6.2f}%")
    print(f"  * CatBoost Weight (w3)        : {w_cb * 100:>6.2f}%")
    print(f"  * Sum of Weights             : {np.sum(opt_weights):.4f}")
    
    # Choose final ensemble mode (if use_family_segments, use segment predictions)
    if use_family_segments or fam_rmsle < opt_rmsle:
        print(f"\n[Decision]: Family-Segmented SLSQP achieved superior RMSLE ({fam_rmsle:.5f} vs {opt_rmsle:.5f}). Generating final submission with Family-Segmented blend.")
        final_test_log = fam_test_log
        final_val_log = fam_val_log
        final_rmsle = fam_rmsle
    else:
        final_test_log = np.dot(test_matrix, opt_weights)
        final_val_log = np.dot(val_matrix, opt_weights)
        final_rmsle = opt_rmsle
        
    # Special focus: School Supplies on final ensemble
    final_val_df = val_eval_df.copy()
    final_val_df["sales"] = np.clip(np.expm1(final_val_log), 0, None)
    final_val_df = apply_zero_rules(final_val_df, raw_train_pre_val, sales_col="sales", verbose=False)
    
    school_mask = (val_split["family"] == "SCHOOL AND OFFICE SUPPLIES").values
    school_actual = y_val_actual[school_mask]
    school_pred = final_val_df.loc[school_mask, "sales"].values
    school_rmsle = compute_rmsle(school_actual, school_pred)
    print(f"\n[Special Focus] 'SCHOOL AND OFFICE SUPPLIES' RMSLE: {school_rmsle:.5f} (Sprint 2 was 0.71960)")
    
    # Step 6: Generate Final Optimal Submission
    print("\n" + "=" * 80)
    print("GENERATING FINAL ENSEMBLE TEST SUBMISSION")
    print("=" * 80)
    
    test_opt_sales = np.clip(np.expm1(final_test_log), 0.0, None)
    
    raw_test = pd.read_csv(Path(data_dir) / "test.csv")
    test_eval_df = pd.DataFrame({
        "id": test_df["id"].astype(int) if "id" in test_df.columns else raw_test["id"],
        "store_nbr": test_df["store_nbr"],
        "family": test_df["family"],
        "sales": test_opt_sales,
    })
    
    test_post_df = apply_zero_rules(
        df_pred=test_eval_df,
        df_train=raw_train,
        sales_col="sales",
        days_threshold=30,
        verbose=True,
    )
    
    sub_df = raw_test[["id"]].merge(test_post_df[["id", "sales"]], on="id", how="left")
    
    # Strict Grandmaster Assertions
    assert len(sub_df) == 28512, f"Submission row count {len(sub_df)} != 28512"
    assert (sub_df["id"].values == raw_test["id"].values).all(), "Submission IDs mismatch!"
    assert sub_df["sales"].isnull().sum() == 0, "Submission contains NaNs!"
    assert (sub_df["sales"] < 0).sum() == 0, "Submission contains negative values!"
    
    Path(sub_path).parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(sub_path, index=False)
    print(f"\nUltimate submission generated and verified: {sub_path}")
    print(f"  - Rows: {len(sub_df):,}")
    print(f"  - Nulls: {sub_df['sales'].isnull().sum()}")
    print(f"  - Negative values: {(sub_df['sales'] < 0).sum()}")
    print(f"  - Sales range: min={sub_df['sales'].min():.2f}, mean={sub_df['sales'].mean():.2f}, max={sub_df['sales'].max():.2f}")
    
    elapsed_total = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"SPRINT 4 COMPLETED IN {elapsed_total:.2f} SECONDS | FINAL OPTIMAL RMSLE: {final_rmsle:.5f}")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Three-Pillar SLSQP Optimal Ensembling")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--start_date", type=str, default="2016-01-01", help="Training start date")
    parser.add_argument("--sub_path", type=str, default="submissions/submission_ensemble_optimal.csv", help="Submission output path")
    parser.add_argument("--use_family_segments", action="store_true", help="Use family-specific SLSQP ensembling")
    args = parser.parse_args()
    
    run_ensemble_pipeline(
        data_dir=args.data_dir,
        start_date=args.start_date,
        sub_path=args.sub_path,
        use_family_segments=args.use_family_segments,
    )


if __name__ == "__main__":
    main()
