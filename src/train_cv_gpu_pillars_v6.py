"""
Step 3B: Train & Cache GPU Pillars (XGBoost CUDA + CatBoost GPU) on 5-Fold CV
=============================================================================
Pillars:
  - P09_XGB_GPU_3WPool_14    (XGBoost CUDA Stride-2 3WPool Exact-Horizon Hurdle, 2014-05-01+)
  - P10_XGB_GPU_Lossguide_15 (XGBoost CUDA grow_policy='lossguide' Hurdle, h=7,14,16, 2015-01-01+)
  - P10b_XGB_GPU_Direct_15   (XGBoost CUDA grow_policy='lossguide' Direct MSE, h=7,14,16, 2015-01-01+)
  - P11_CB_GPU_MH_Hurdle_15  (CatBoost GPU Depth=7 with store_family & fam_dow interactions, h=7,14,16)
"""

import gc
import sys
import time
import warnings
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool

from src.cv_utils_v6 import (
    FOLDS,
    G_CORE_V4,
    align_and_save_oof,
    ensure_canonical_fold_keys,
    exp_decay,
    is_pillar_cached,
    log_pillar_summary,
    patch_boundary_promo_leads,
)
from src.features_v4 import (
    build_base_panel_v4,
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)


def fit_predict_xgb_hurdle(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: List[str],
    halflife: float,
    seed: int,
    clf_rounds: int,
    reg_rounds: int,
    params_clf_extra: dict,
    params_reg_extra: dict,
) -> np.ndarray:
    w = exp_decay(tr_df["date"], halflife)
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5

    d_clf = xgb.QuantileDMatrix(tr_df[feat_cols], label=yb, weight=w, enable_categorical=True, max_bin=256)
    d_va = xgb.DMatrix(va_df[feat_cols], enable_categorical=True)
    p_clf = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
        "subsample": 0.80, "colsample_bytree": 0.65, "min_child_weight": 60,
        "reg_alpha": 0.5, "reg_lambda": 5.0, "seed": seed,
    }
    p_clf.update(params_clf_extra)
    bst_clf = xgb.train(p_clf, d_clf, num_boost_round=clf_rounds)
    p_pos = bst_clf.predict(d_va).astype(np.float64)
    del d_clf, bst_clf
    gc.collect()

    d_reg = xgb.QuantileDMatrix(
        tr_df.iloc[pm][feat_cols],
        label=tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm],
        enable_categorical=True,
        max_bin=256,
    )
    p_reg = {
        "objective": "reg:squarederror", "eval_metric": "rmse",
        "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
        "subsample": 0.80, "colsample_bytree": 0.55, "min_child_weight": 100,
        "reg_alpha": 1.0, "reg_lambda": 10.0, "seed": seed + 100,
    }
    p_reg.update(params_reg_extra)
    bst_reg = xgb.train(p_reg, d_reg, num_boost_round=reg_rounds)
    mu_pos = np.clip(bst_reg.predict(d_va).astype(np.float64), 0.0, None)
    del d_reg, bst_reg, d_va
    gc.collect()
    return p_pos * mu_pos


def add_cb_interactions(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["store_family"] = out["store_nbr"].astype(str) + "_" + out["family"].astype(str)
    out["fam_dow"] = out["family"].astype(str) + "_" + out["dayofweek"].astype(str)
    return out


def main():
    keys_list = ensure_canonical_fold_keys("data")
    panel = build_base_panel_v4("data", promo_mode="raw")

    # 1. P09_XGB_GPU_3WPool_14 (Stride-2 3-Week Pooled Exact-Horizon, 2014-05-01+)
    if not is_pillar_cached("P09_XGB_GPU_3WPool_14"):
        t0 = time.time()
        fc_h = list(G_CORE_V4) + ["horizon"]
        keep_cols = list(dict.fromkeys(fc_h + ["date", "sales", "log_sales"]))
        week_groups = [
            ([1, 3, 5, 7], list(range(1, 8)), True),
            ([8, 10, 12, 14], list(range(8, 15)), True),
            ([15, 16], [15, 16], False),
        ]
        va_exacts = []
        for vs, ve in FOLDS:
            vs_dt = pd.Timestamp(vs)
            vx, _ = extract_eval_exact_horizon(panel, vs, ve, val_end_date=ve)
            vx["d_off"] = (vx["date"] - vs_dt).dt.days + 1
            va_exacts.append(vx)

        fold_va_parts = [[] for _ in FOLDS]
        fold_p_parts = [[] for _ in FOLDS]
        for train_hs, eval_ds, use_stride2 in week_groups:
            tr_parts = []
            for h_val in train_hs:
                tr_h, _, _, _ = extract_horizon_features_v4(
                    panel, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
                )
                cm = build_clean_train_mask(tr_h)
                if use_stride2:
                    d_ord = (tr_h["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
                    cm &= ((d_ord + h_val) % 2 == 0)
                tr_parts.append(tr_h.iloc[cm][keep_cols])
                del tr_h
            tr_pool_all = pd.concat(tr_parts, ignore_index=True)
            del tr_parts
            gc.collect()

            for fi, (vs, ve) in enumerate(FOLDS):
                vs_dt = pd.Timestamp(vs)
                tr_f = tr_pool_all[tr_pool_all["date"] < vs_dt]
                va_sub = va_exacts[fi][va_exacts[fi]["d_off"].isin(eval_ds)]
                p = fit_predict_xgb_hurdle(
                    tr_f, va_sub, fc_h, 160.0, 777, 550, 1000,
                    {"learning_rate": 0.045, "max_depth": 7},
                    {"learning_rate": 0.035, "max_depth": 8},
                )
                fold_va_parts[fi].append(va_sub[["date", "store_nbr", "family"]])
                fold_p_parts[fi].append(p)
            del tr_pool_all
            gc.collect()

        for fi in range(1, 6):
            va_cat = pd.concat(fold_va_parts[fi - 1], ignore_index=True)
            p_cat = np.concatenate(fold_p_parts[fi - 1])
            align_and_save_oof("P09_XGB_GPU_3WPool_14", fi, va_cat, p_cat, keys_list[fi - 1])
        log_pillar_summary("P09_XGB_GPU_3WPool_14", keys_list, time.time() - t0)

    # 2. P10_XGB_GPU_Lossguide_15, P10b_XGB_GPU_Direct_15, P11_CB_GPU_MH_Hurdle_15 (share h=7, 14, 16)
    gpu_3b = ["P10_XGB_GPU_Lossguide_15", "P10b_XGB_GPU_Direct_15", "P11_CB_GPU_MH_Hurdle_15"]
    if any(not is_pillar_cached(p) for p in gpu_3b):
        timers = {p: 0.0 for p in gpu_3b}
        res_va = {p: [[] for _ in FOLDS] for p in gpu_3b}
        res_pr = {p: [[] for _ in FOLDS] for p in gpu_3b}
        fc_cb_base = G_CORE_V4 + ["sf_yoy_364", "cf_orig_dow", "yoy_lag_728"]
        fc_cb = fc_cb_base + ["store_family", "fam_dow"]
        cb_cats = ["store_nbr", "family", "city", "state", "type", "cluster", "store_family", "fam_dow"]

        for h_val, d_list in [(7, list(range(1, 8))), (14, list(range(8, 15))), (16, [15, 16])]:
            tr_15, _, _, _ = extract_horizon_features_v4(
                panel, horizon=h_val, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15"
            )
            cm15 = build_clean_train_mask(tr_15)

            if not is_pillar_cached("P10_XGB_GPU_Lossguide_15"):
                t0 = time.time()
                for fi, (vs, ve) in enumerate(FOLDS, 1):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_15.iloc[(tr_15["date"] < vs_dt).to_numpy() & cm15]
                    dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_list]
                    va_f = patch_boundary_promo_leads(tr_15[tr_15["date"].isin(dts)], panel, ve)
                    p = fit_predict_xgb_hurdle(
                        tr_f, va_f, G_CORE_V4, 130.0, 888, 500, 900,
                        {"learning_rate": 0.045, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 63},
                        {"learning_rate": 0.035, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 95},
                    )
                    res_va["P10_XGB_GPU_Lossguide_15"][fi - 1].append(va_f[["date", "store_nbr", "family"]])
                    res_pr["P10_XGB_GPU_Lossguide_15"][fi - 1].append(p)
                timers["P10_XGB_GPU_Lossguide_15"] += time.time() - t0

            if not is_pillar_cached("P10b_XGB_GPU_Direct_15"):
                t0 = time.time()
                for fi, (vs, ve) in enumerate(FOLDS, 1):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_15.iloc[(tr_15["date"] < vs_dt).to_numpy() & cm15]
                    dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_list]
                    va_f = patch_boundary_promo_leads(tr_15[tr_15["date"].isin(dts)], panel, ve)
                    w = exp_decay(tr_f["date"], 130.0)
                    d_tr = xgb.QuantileDMatrix(
                        tr_f[G_CORE_V4], label=tr_f["log_sales"].to_numpy(dtype=np.float32),
                        weight=w, enable_categorical=True, max_bin=256,
                    )
                    d_va = xgb.DMatrix(va_f[G_CORE_V4], enable_categorical=True)
                    bst = xgb.train(
                        {
                            "objective": "reg:squarederror", "eval_metric": "rmse",
                            "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
                            "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 95,
                            "learning_rate": 0.035, "subsample": 0.80, "colsample_bytree": 0.55,
                            "min_child_weight": 100, "reg_alpha": 1.0, "reg_lambda": 10.0, "seed": 1888,
                        },
                        d_tr,
                        num_boost_round=950,
                    )
                    p = np.clip(bst.predict(d_va).astype(np.float64), 0.0, None)
                    del d_tr, d_va, bst
                    gc.collect()
                    res_va["P10b_XGB_GPU_Direct_15"][fi - 1].append(va_f[["date", "store_nbr", "family"]])
                    res_pr["P10b_XGB_GPU_Direct_15"][fi - 1].append(p)
                timers["P10b_XGB_GPU_Direct_15"] += time.time() - t0

            if not is_pillar_cached("P11_CB_GPU_MH_Hurdle_15"):
                t0 = time.time()
                tr_cb_all = add_cb_interactions(tr_15[list(dict.fromkeys(fc_cb_base + ["date", "sales", "log_sales"]))])
                for cc_name in cb_cats:
                    tr_cb_all[cc_name] = tr_cb_all[cc_name].astype(str)
                for fi, (vs, ve) in enumerate(FOLDS, 1):
                    vs_dt = pd.Timestamp(vs)
                    tr_f = tr_cb_all.iloc[(tr_cb_all["date"] < vs_dt).to_numpy() & cm15]
                    dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_list]
                    va_f = patch_boundary_promo_leads(tr_cb_all[tr_cb_all["date"].isin(dts)], panel, ve)
                    w = exp_decay(tr_f["date"], 140.0)
                    yb = (tr_f["sales"].to_numpy() > 0).astype(np.int32)
                    pm = yb == 1

                    pool_clf = Pool(tr_f[fc_cb], label=yb, cat_features=cb_cats, weight=w)
                    pool_va = Pool(va_f[fc_cb], cat_features=cb_cats)
                    clf = CatBoostClassifier(
                        iterations=750, learning_rate=0.06, depth=7, l2_leaf_reg=6.0,
                        border_count=128, max_ctr_complexity=2, task_type="GPU", gpu_ram_part=0.70,
                        random_seed=42, verbose=False,
                    )
                    clf.fit(pool_clf)
                    p_pos = clf.predict_proba(pool_va)[:, 1].astype(np.float64)
                    del pool_clf, clf
                    gc.collect()

                    pool_reg = Pool(
                        tr_f.iloc[pm][fc_cb],
                        label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
                        cat_features=cb_cats,
                        weight=w[pm],
                    )
                    reg = CatBoostRegressor(
                        iterations=1100, learning_rate=0.06, depth=7, l2_leaf_reg=6.0,
                        loss_function="RMSE", border_count=128, max_ctr_complexity=2,
                        task_type="GPU", gpu_ram_part=0.70, random_seed=142, verbose=False,
                    )
                    reg.fit(pool_reg)
                    mu_pos = np.clip(reg.predict(pool_va).astype(np.float64), 0.0, None)
                    del pool_reg, pool_va, reg
                    gc.collect()

                    res_va["P11_CB_GPU_MH_Hurdle_15"][fi - 1].append(va_f[["date", "store_nbr", "family"]])
                    res_pr["P11_CB_GPU_MH_Hurdle_15"][fi - 1].append(p_pos * mu_pos)
                del tr_cb_all
                gc.collect()
                timers["P11_CB_GPU_MH_Hurdle_15"] += time.time() - t0

            del tr_15
            gc.collect()

        for pname in gpu_3b:
            if not is_pillar_cached(pname):
                for fi in range(1, 6):
                    va_cat = pd.concat(res_va[pname][fi - 1], ignore_index=True)
                    p_cat = np.concatenate(res_pr[pname][fi - 1])
                    align_and_save_oof(pname, fi, va_cat, p_cat, keys_list[fi - 1])
                log_pillar_summary(pname, keys_list, timers[pname])


if __name__ == "__main__":
    main()
