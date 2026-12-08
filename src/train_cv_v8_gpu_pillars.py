"""
V8 GPU Edition Step 1: Train & Cache 5 New 2014-05-01+ RTX 4060 GPU Pillars on 5-Fold CV
=========================================================================================
Pillars:
  1. P19_XGB_GPU_Glob_Rec_14        (XGBoost CUDA Global 1-Step Recursive, 2014-05-01+, hl=200d, 2 seeds)
  2. P20_XGB_GPU_Fam_Rec_14         (33 Per-Family XGBoost CUDA 1-Step Recursive, 2014-05-01+, hl=200d)
  3. P21_CB_GPU_Glob_Rec_14         (CatBoost GPU Global 1-Step Recursive, 2014-05-01+, hl=200d + mutation check)
  4. P22_XGB_GPU_Fam_h16_14         (33 Per-Family XGBoost CUDA h=16 Hurdle, 2014-05-01+, hl=200d, 2 seeds)
  5. P23_XGB_GPU_Lossguide_3WPool_14(XGBoost CUDA Lossguide Stride-2 3WPool Exact-H + anchor_deseas, hl=170d)
"""

import gc
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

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
from src.train_cv_gpu_pillars_v6 import add_cb_interactions, fit_predict_xgb_hurdle
from src.train_cv_v6_boost_trees import run_honest_recursive_rollout


def fit_xgb_global_rec_models(
    tr_f: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], halflife: float, seeds: List[int]
):
    w = exp_decay(tr_f["date"], halflife)
    yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    cat_dtypes = {c: tr_f[c].dtype for c in cat_cols if c in feat_cols}

    d_clf = xgb.QuantileDMatrix(tr_f[feat_cols], label=yb, weight=w, enable_categorical=True, max_bin=256)
    d_reg = xgb.QuantileDMatrix(
        tr_f.iloc[pm][feat_cols],
        label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm],
        enable_categorical=True,
        max_bin=256,
    )
    models = []
    for sd in seeds:
        bst_clf = xgb.train(
            {
                "objective": "binary:logistic", "eval_metric": "logloss",
                "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
                "learning_rate": 0.045, "max_depth": 7, "subsample": 0.80,
                "colsample_bytree": 0.65, "min_child_weight": 60,
                "reg_alpha": 0.5, "reg_lambda": 5.0, "seed": sd,
            },
            d_clf,
            num_boost_round=550,
        )
        bst_reg = xgb.train(
            {
                "objective": "reg:squarederror", "eval_metric": "rmse",
                "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
                "learning_rate": 0.035, "max_depth": 8, "subsample": 0.80,
                "colsample_bytree": 0.55, "min_child_weight": 100,
                "reg_alpha": 1.0, "reg_lambda": 10.0, "seed": sd + 100,
            },
            d_reg,
            num_boost_round=1050,
        )
        models.append((bst_clf, bst_reg))
    del d_clf, d_reg
    gc.collect()

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        vx = va_x[feat_cols].copy()
        for c, dt in cat_dtypes.items():
            vx[c] = vx[c].astype(dt)
        d_va = xgb.DMatrix(vx, enable_categorical=True)
        out = []
        for mc, mr in models:
            p = mc.predict(d_va).astype(np.float64)
            mu = np.clip(mr.predict(d_va).astype(np.float64), 0.0, None)
            out.append(p * mu)
        return np.mean(out, axis=0)

    return _pred, models


def fit_xgb_fam_models(
    tr_f: pd.DataFrame,
    feat_cols: List[str],
    cat_cols: List[str],
    halflife: float,
    seeds: List[int],
    clf_rounds: int,
    reg_rounds: int,
    clf_lr: float = 0.045,
    reg_lr: float = 0.035,
):
    fam_feats = [c for c in feat_cols if c != "family"]
    cat_dtypes = {c: tr_f[c].dtype for c in cat_cols if c in fam_feats}
    tr_fam = tr_f["family"].astype(str).to_numpy()
    fam_models = {}

    for fam in sorted(np.unique(tr_fam)):
        m_tr = tr_fam == fam
        tr_sub = tr_f.iloc[m_tr]
        w = exp_decay(tr_sub["date"], halflife)
        yb = (tr_sub["sales"].to_numpy() > 0).astype(np.float32)
        pr = float(np.mean(yb))
        if pr < 1e-4:
            fam_models[fam] = None
            continue
        pm = yb > 0.5
        tr_pos = tr_sub.iloc[pm]

        d_reg = xgb.QuantileDMatrix(
            tr_pos[fam_feats], label=tr_pos["log_sales"].to_numpy(dtype=np.float32),
            weight=w[pm], enable_categorical=True, max_bin=256,
        )
        d_clf = None if pr > 0.995 else xgb.QuantileDMatrix(
            tr_sub[fam_feats], label=yb, weight=w, enable_categorical=True, max_bin=256,
        )
        seed_pairs = []
        for sd in seeds:
            if d_clf is None:
                mc = None
            else:
                mc = xgb.train(
                    {
                        "objective": "binary:logistic", "eval_metric": "logloss",
                        "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
                        "learning_rate": clf_lr, "max_depth": 6, "subsample": 0.80,
                        "colsample_bytree": 0.65, "min_child_weight": 35,
                        "reg_alpha": 0.3, "reg_lambda": 5.0, "seed": sd,
                    },
                    d_clf,
                    num_boost_round=clf_rounds,
                )
            mr = xgb.train(
                {
                    "objective": "reg:squarederror", "eval_metric": "rmse",
                    "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
                    "learning_rate": reg_lr, "max_depth": 7, "subsample": 0.80,
                    "colsample_bytree": 0.65, "min_child_weight": 45,
                    "reg_alpha": 0.5, "reg_lambda": 8.0, "seed": sd + 500,
                },
                d_reg,
                num_boost_round=reg_rounds,
            )
            seed_pairs.append((mc, mr))
        fam_models[fam] = seed_pairs
        del d_reg, d_clf
    gc.collect()

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        va_fam = va_x["family"].astype(str).to_numpy()
        out = np.zeros(len(va_x), dtype=np.float64)
        for fam in np.unique(va_fam):
            pairs = fam_models.get(fam)
            if pairs is None:
                continue
            m_va = va_fam == fam
            vx = va_x.iloc[m_va][fam_feats].copy()
            for c, dt in cat_dtypes.items():
                vx[c] = vx[c].astype(dt)
            d_va = xgb.DMatrix(vx, enable_categorical=True)
            sp = []
            for mc, mr in pairs:
                p_pos = 1.0 if mc is None else mc.predict(d_va).astype(np.float64)
                mu_pos = np.clip(mr.predict(d_va).astype(np.float64), 0.0, None)
                sp.append(p_pos * mu_pos)
            out[m_va] = np.mean(sp, axis=0)
        return out

    return _pred, fam_models


def fit_cb_gpu_rec_models(tr_f: pd.DataFrame, halflife: float, seeds: List[int]):
    fc_cb_base = G_CORE_V4 + ["sf_yoy_364", "yoy_lag_728"]
    fc_cb = fc_cb_base + ["store_family", "fam_dow"]
    cb_cats = ["store_nbr", "family", "city", "state", "type", "cluster", "store_family", "fam_dow"]

    tr_cb = add_cb_interactions(tr_f[list(dict.fromkeys(fc_cb_base + ["date", "sales", "log_sales"]))])
    for c in cb_cats:
        tr_cb[c] = tr_cb[c].astype(str)

    w = exp_decay(tr_cb["date"], halflife)
    yb = (tr_cb["sales"].to_numpy() > 0).astype(np.int32)
    pm = yb == 1

    models = []
    for sd in seeds:
        pool_clf = Pool(tr_cb[fc_cb], label=yb, cat_features=cb_cats, weight=w)
        clf = CatBoostClassifier(
            iterations=650, learning_rate=0.06, depth=7, l2_leaf_reg=6.0,
            border_count=128, max_ctr_complexity=2, task_type="GPU", gpu_ram_part=0.70,
            random_seed=sd, verbose=False,
        )
        clf.fit(pool_clf)
        del pool_clf
        gc.collect()

        pool_reg = Pool(
            tr_cb.iloc[pm][fc_cb],
            label=tr_cb.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
            cat_features=cb_cats,
            weight=w[pm],
        )
        reg = CatBoostRegressor(
            iterations=1050, learning_rate=0.06, depth=7, l2_leaf_reg=6.0,
            loss_function="RMSE", border_count=128, max_ctr_complexity=2,
            task_type="GPU", gpu_ram_part=0.70, random_seed=sd + 100, verbose=False,
        )
        reg.fit(pool_reg)
        del pool_reg
        gc.collect()
        models.append((clf, reg))

    del tr_cb
    gc.collect()

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        vx = add_cb_interactions(va_x)
        for c in cb_cats:
            vx[c] = vx[c].astype(str)
        p_va = Pool(vx[fc_cb], cat_features=cb_cats)
        out = []
        for mc, mr in models:
            p = mc.predict_proba(p_va)[:, 1].astype(np.float64)
            mu = np.clip(mr.predict(p_va).astype(np.float64), 0.0, None)
            out.append(p * mu)
        return np.mean(out, axis=0)

    return _pred, models, fc_cb_base


def main():
    t_start = time.time()
    keys_list = ensure_canonical_fold_keys("data")
    panel = build_base_panel_v4("data", promo_mode="raw")
    cc = panel["cat_cols"]

    # =========================================================================
    # BLOCK 1: Recursive h=1 (2014-05-01+) -> P19, P20, P21
    # =========================================================================
    need_p19 = not is_pillar_cached("P19_XGB_GPU_Glob_Rec_14")
    need_p20 = not is_pillar_cached("P20_XGB_GPU_Fam_Rec_14")
    need_p21 = not is_pillar_cached("P21_CB_GPU_Glob_Rec_14")

    if need_p19 or need_p20 or need_p21:
        print("\n>>> [V8 BLOCK 1] Extracting h=1 (2014-05-01+) for GPU Recursive Pillars P19, P20, P21...", flush=True)
        tr_h1, _, _, _ = extract_horizon_features_v4(
            panel, horizon=1, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm1 = build_clean_train_mask(tr_h1)

        if need_p19:
            t0 = time.time()
            for fi, (vs, ve) in enumerate(FOLDS, 1):
                vs_dt = pd.Timestamp(vs)
                tr_f = tr_h1.iloc[(tr_h1["date"] < vs_dt).to_numpy() & cm1]
                pred_fn, mdls = fit_xgb_global_rec_models(tr_f, G_CORE_V4, cc, 200.0, [1901, 2901])
                p_rec, va_keys = run_honest_recursive_rollout(panel, vs, ve, G_CORE_V4, pred_fn)
                align_and_save_oof("P19_XGB_GPU_Glob_Rec_14", fi, va_keys, p_rec, keys_list[fi - 1])
                del pred_fn, mdls
                gc.collect()
            log_pillar_summary("P19_XGB_GPU_Glob_Rec_14", keys_list, time.time() - t0)

        if need_p20:
            t0 = time.time()
            for fi, (vs, ve) in enumerate(FOLDS, 1):
                vs_dt = pd.Timestamp(vs)
                tr_f = tr_h1.iloc[(tr_h1["date"] < vs_dt).to_numpy() & cm1]
                pred_fn, mdls = fit_xgb_fam_models(tr_f, G_CORE_V4, cc, 200.0, [2001], clf_rounds=360, reg_rounds=650)
                p_rec, va_keys = run_honest_recursive_rollout(panel, vs, ve, G_CORE_V4, pred_fn)
                align_and_save_oof("P20_XGB_GPU_Fam_Rec_14", fi, va_keys, p_rec, keys_list[fi - 1])
                del pred_fn, mdls
                gc.collect()
            log_pillar_summary("P20_XGB_GPU_Fam_Rec_14", keys_list, time.time() - t0)

        if need_p21:
            t0 = time.time()
            # Mandatory Fold 1 mutation zero-leakage gate for CatBoost GPU Recursive
            vs0, ve0 = FOLDS[0]
            vs0_dt = pd.Timestamp(vs0)
            tr_f0 = tr_h1.iloc[(tr_h1["date"] < vs0_dt).to_numpy() & cm1]
            pred_fn0, mdls0, fc_cb_rec = fit_cb_gpu_rec_models(tr_f0, 200.0, [2101])
            p_clean0, va_keys0 = run_honest_recursive_rollout(panel, vs0, ve0, fc_cb_rec, pred_fn0)

            orig_read_csv = pd.read_csv
            def mutated_read_csv(path, *args, **kwargs):
                df = orig_read_csv(path, *args, **kwargs)
                if str(path).endswith("train.csv"):
                    df.loc[df["date"] >= vs0_dt, "sales"] = 999999.0
                elif str(path).endswith("transactions.csv"):
                    df.loc[df["date"] >= vs0_dt, "transactions"] = 999999
                return df
            pd.read_csv = mutated_read_csv
            try:
                panel_mut = build_base_panel_v4("data", promo_mode="raw")
            finally:
                pd.read_csv = orig_read_csv
            p_mut0, _ = run_honest_recursive_rollout(panel_mut, vs0, ve0, fc_cb_rec, pred_fn0)
            max_diff = float(np.max(np.abs(p_clean0 - p_mut0)))
            assert np.allclose(p_clean0, p_mut0, atol=1e-6, rtol=1e-6), f"P21 leak! max_diff={max_diff}"
            print(f"[OK] P21_CB_GPU_Glob_Rec_14 MUTATION ZERO-LEAKAGE TEST PASSED (max_diff={max_diff:.2e})", flush=True)
            del panel_mut, pred_fn0, mdls0
            gc.collect()

            align_and_save_oof("P21_CB_GPU_Glob_Rec_14", 1, va_keys0, p_clean0, keys_list[0])
            for fi, (vs, ve) in enumerate(FOLDS[1:], 2):
                vs_dt = pd.Timestamp(vs)
                tr_f = tr_h1.iloc[(tr_h1["date"] < vs_dt).to_numpy() & cm1]
                pred_fn, mdls, _ = fit_cb_gpu_rec_models(tr_f, 200.0, [2101])
                p_rec, va_keys = run_honest_recursive_rollout(panel, vs, ve, fc_cb_rec, pred_fn)
                align_and_save_oof("P21_CB_GPU_Glob_Rec_14", fi, va_keys, p_rec, keys_list[fi - 1])
                del pred_fn, mdls
                gc.collect()
            log_pillar_summary("P21_CB_GPU_Glob_Rec_14", keys_list, time.time() - t0)

        del tr_h1
        gc.collect()

    # =========================================================================
    # BLOCK 2: h=16 (2014-05-01+) -> P22_XGB_GPU_Fam_h16_14
    # =========================================================================
    if not is_pillar_cached("P22_XGB_GPU_Fam_h16_14"):
        t0 = time.time()
        print("\n>>> [V8 BLOCK 2] Extracting h=16 (2014-05-01+) for P22_XGB_GPU_Fam_h16_14...", flush=True)
        tr_h16, _, _, _ = extract_horizon_features_v4(
            panel, horizon=16, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm16 = build_clean_train_mask(tr_h16)
        for fi, (vs, ve) in enumerate(FOLDS, 1):
            vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
            tr_f = tr_h16.iloc[(tr_h16["date"] < vs_dt).to_numpy() & cm16]
            va_f = patch_boundary_promo_leads(tr_h16[(tr_h16["date"] >= vs_dt) & (tr_h16["date"] <= ve_dt)], panel, ve)
            pred_fn, mdls = fit_xgb_fam_models(
                tr_f, G_CORE_V4, cc, 200.0, [2201, 3201], clf_rounds=380, reg_rounds=700, clf_lr=0.04, reg_lr=0.035
            )
            p = pred_fn(va_f)
            align_and_save_oof("P22_XGB_GPU_Fam_h16_14", fi, va_f, p, keys_list[fi - 1])
            del pred_fn, mdls
            gc.collect()
        del tr_h16
        gc.collect()
        log_pillar_summary("P22_XGB_GPU_Fam_h16_14", keys_list, time.time() - t0)

    # =========================================================================
    # BLOCK 3: Stride-2 3WPool (2014-05-01+) -> P23_XGB_GPU_Lossguide_3WPool_14
    # =========================================================================
    if not is_pillar_cached("P23_XGB_GPU_Lossguide_3WPool_14"):
        t0 = time.time()
        print("\n>>> [V8 BLOCK 3] Running P23_XGB_GPU_Lossguide_3WPool_14 (2014-05-01+)...", flush=True)
        fc_23 = G_CORE_V4 + ["horizon", "sf_yoy_364", "cf_orig_dow", "yoy_lag_728", "anchor_deseas"]
        keep_cols = list(dict.fromkeys(fc_23 + ["date", "sales", "log_sales"]))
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

            cat_dtypes = {c: tr_pool_all[c].dtype for c in cc if c in fc_23}
            for fi, (vs, ve) in enumerate(FOLDS):
                vs_dt = pd.Timestamp(vs)
                tr_f = tr_pool_all[tr_pool_all["date"] < vs_dt]
                va_sub = va_exacts[fi][va_exacts[fi]["d_off"].isin(eval_ds)].copy()
                for c, dt in cat_dtypes.items():
                    va_sub[c] = va_sub[c].astype(dt)
                p = fit_predict_xgb_hurdle(
                    tr_f, va_sub, fc_23, 170.0, 2301, 550, 1000,
                    {"learning_rate": 0.045, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 79},
                    {"learning_rate": 0.035, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 111},
                )
                fold_va_parts[fi].append(va_sub[["date", "store_nbr", "family"]])
                fold_p_parts[fi].append(p)
            del tr_pool_all
            gc.collect()
            print(f"  [P23 3WPool {train_hs}] completed", flush=True)

        for fi in range(1, 6):
            va_cat = pd.concat(fold_va_parts[fi - 1], ignore_index=True)
            p_cat = np.concatenate(fold_p_parts[fi - 1])
            align_and_save_oof("P23_XGB_GPU_Lossguide_3WPool_14", fi, va_cat, p_cat, keys_list[fi - 1])
        log_pillar_summary("P23_XGB_GPU_Lossguide_3WPool_14", keys_list, time.time() - t0)

    print(f"\n[DONE V8 CV GPU PILLARS] Total elapsed: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
