"""
V8 GPU Edition Step 3: Full-Data Multi-Seed GPU Inference for Active Pillars & Export
=====================================================================================
Reads work_v6/ensemble_config_v8.json, reuses ALL already-cached test arrays in
work_v6/test/ (using 5-seed P14b_LGB_Glob_Rec_14_5seed.npy), trains ONLY missing active
V8 GPU pillars among {P15, P19, P20, P21, P22, P23} on 100% clean data <= 2017-08-15
with promo_mode='test_fix', and exports submissions/submission_v8_gpu.csv.
"""

import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.cv_utils_v6 import G_CORE_V4, TEST_DIR, WORK_DIR
from src.features_v4 import (
    build_base_panel_v4,
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)
from src.optimize_ensemble_v7 import _group_ids
from src.train_cv_gpu_pillars_v6 import fit_predict_xgb_hurdle
from src.train_cv_v6_boost_trees import run_honest_recursive_rollout
from src.train_cv_v8_gpu_pillars import (
    fit_cb_gpu_rec_models,
    fit_xgb_fam_models,
    fit_xgb_global_rec_models,
)
from src.train_full_v6_grandmaster import align_and_save_test


def _test_file_for(pillar: str) -> Path:
    if pillar == "P14b_LGB_Glob_Rec_14" and (TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy").exists():
        return TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy"
    return TEST_DIR / f"{pillar}.npy"


def main():
    t_all = time.time()
    with open(WORK_DIR / "ensemble_config_v8.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    active: List[str] = cfg["active_pillars"]
    active_set = set(active)
    max_w: Dict[str, float] = cfg["max_weight_per_active_pillar"]

    print(f"=== V8 GPU FULL-DATA RETRAINING ({len(active)} active pillars, winner={cfg['winner_label']}) ===")
    missing = [p for p in active if not _test_file_for(p).exists()]
    print(f"  Already cached test pillars: {len(active) - len(missing)} | Need full-data training: {missing}", flush=True)

    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    raw_test["store_nbr"] = raw_test["store_nbr"].astype(np.int32)
    raw_test["family"] = raw_test["family"].astype(str)
    test_keys = raw_test[["id", "date", "store_nbr", "family"]].copy()
    assert len(test_keys) == 28512

    if missing:
        panel_tf = build_base_panel_v4("data", promo_mode="test_fix")
        cc = panel_tf["cat_cols"]
        missing_set = set(missing)

        # BLOCK 1: Recursive h=1 (P19, P20, P21)
        rec_need = [p for p in ["P19_XGB_GPU_Glob_Rec_14", "P20_XGB_GPU_Fam_Rec_14", "P21_CB_GPU_Glob_Rec_14"] if p in missing_set]
        if rec_need:
            print("\n>>> [V8 FULL BLOCK 1] Extracting h=1 (2014-05-01..2017-08-15)...", flush=True)
            tr_h1, _, _, _ = extract_horizon_features_v4(
                panel_tf, horizon=1, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
            )
            tr_h1 = tr_h1.iloc[build_clean_train_mask(tr_h1)]

            if "P19_XGB_GPU_Glob_Rec_14" in rec_need:
                t0 = time.time()
                seeds = [1901, 2901, 3901] if max_w["P19_XGB_GPU_Glob_Rec_14"] >= 0.06 else [1901, 2901]
                pred_fn, mdls = fit_xgb_global_rec_models(tr_h1, G_CORE_V4, cc, 200.0, seeds)
                p_rec, te_keys = run_honest_recursive_rollout(panel_tf, "2017-08-16", "2017-08-31", G_CORE_V4, pred_fn)
                align_and_save_test("P19_XGB_GPU_Glob_Rec_14", te_keys, p_rec, test_keys)
                del pred_fn, mdls
                gc.collect()
                print(f"  P19 done in {time.time() - t0:.1f}s (seeds={seeds})", flush=True)

            if "P20_XGB_GPU_Fam_Rec_14" in rec_need:
                t0 = time.time()
                seeds = [2001, 3001, 4001] if max_w["P20_XGB_GPU_Fam_Rec_14"] >= 0.06 else [2001, 3001]
                pred_fn, mdls = fit_xgb_fam_models(tr_h1, G_CORE_V4, cc, 200.0, seeds, clf_rounds=360, reg_rounds=650)
                p_rec, te_keys = run_honest_recursive_rollout(panel_tf, "2017-08-16", "2017-08-31", G_CORE_V4, pred_fn)
                align_and_save_test("P20_XGB_GPU_Fam_Rec_14", te_keys, p_rec, test_keys)
                del pred_fn, mdls
                gc.collect()
                print(f"  P20 done in {time.time() - t0:.1f}s (seeds={seeds})", flush=True)

            if "P21_CB_GPU_Glob_Rec_14" in rec_need:
                t0 = time.time()
                seeds = [2101, 3101]
                pred_fn, mdls, fc_cb_rec = fit_cb_gpu_rec_models(tr_h1, 200.0, seeds)
                p_rec, te_keys = run_honest_recursive_rollout(panel_tf, "2017-08-16", "2017-08-31", fc_cb_rec, pred_fn)
                align_and_save_test("P21_CB_GPU_Glob_Rec_14", te_keys, p_rec, test_keys)
                del pred_fn, mdls
                gc.collect()
                print(f"  P21 done in {time.time() - t0:.1f}s (seeds={seeds})", flush=True)

            del tr_h1
            gc.collect()

        # BLOCK 2: h=16 (P15, P22)
        h16_need = [p for p in ["P15_XGB_GPU_h16_14", "P22_XGB_GPU_Fam_h16_14"] if p in missing_set]
        if h16_need:
            print("\n>>> [V8 FULL BLOCK 2] Extracting h=16 (2014-05-01..2017-08-31)...", flush=True)
            tr_df, te_df, _, _ = extract_horizon_features_v4(
                panel_tf, horizon=16, start_date="2014-05-01", end_date="2017-08-31",
                val_end_date="2017-08-31", drop_store52_dummy=False,
            )
            tr_df = tr_df.iloc[build_clean_train_mask(tr_df)]
            assert len(te_df) == 28512

            if "P15_XGB_GPU_h16_14" in h16_need:
                t0 = time.time()
                seeds = [777, 1777, 2777] if max_w["P15_XGB_GPU_h16_14"] >= 0.06 else [777, 1777]
                ps = [
                    fit_predict_xgb_hurdle(
                        tr_df, te_df, G_CORE_V4, 190.0, sd, 600, 1150,
                        {"learning_rate": 0.04, "max_depth": 7},
                        {"learning_rate": 0.03, "max_depth": 8},
                    )
                    for sd in seeds
                ]
                align_and_save_test("P15_XGB_GPU_h16_14", te_df, np.mean(ps, axis=0), test_keys)
                print(f"  P15 done in {time.time() - t0:.1f}s (seeds={seeds})", flush=True)

            if "P22_XGB_GPU_Fam_h16_14" in h16_need:
                t0 = time.time()
                seeds = [2201, 3201, 4201] if max_w["P22_XGB_GPU_Fam_h16_14"] >= 0.06 else [2201, 3201]
                pred_fn, mdls = fit_xgb_fam_models(
                    tr_df, G_CORE_V4, cc, 200.0, seeds, clf_rounds=380, reg_rounds=700, clf_lr=0.04, reg_lr=0.035
                )
                p = pred_fn(te_df)
                align_and_save_test("P22_XGB_GPU_Fam_h16_14", te_df, p, test_keys)
                del pred_fn, mdls
                gc.collect()
                print(f"  P22 done in {time.time() - t0:.1f}s (seeds={seeds})", flush=True)

            del tr_df, te_df
            gc.collect()

        # BLOCK 3: Stride-2 3WPool Lossguide (P23)
        if "P23_XGB_GPU_Lossguide_3WPool_14" in missing_set:
            t0 = time.time()
            print("\n>>> [V8 FULL BLOCK 3] Running P23_XGB_GPU_Lossguide_3WPool_14...", flush=True)
            fc_23 = G_CORE_V4 + ["horizon", "sf_yoy_364", "cf_orig_dow", "yoy_lag_728", "anchor_deseas"]
            keep_cols = list(dict.fromkeys(fc_23 + ["date", "sales", "log_sales"]))
            te_exact, _ = extract_eval_exact_horizon(panel_tf, "2017-08-16", "2017-08-31", val_end_date="2017-08-31")
            assert len(te_exact) == 28512
            te_exact["d_off"] = (te_exact["date"] - pd.Timestamp("2017-08-16")).dt.days + 1
            seeds = [2301, 3301]
            res_df, res_pr = [], []
            for train_hs, eval_ds, use_stride2 in [
                ([1, 3, 5, 7], list(range(1, 8)), True),
                ([8, 10, 12, 14], list(range(8, 15)), True),
                ([15, 16], [15, 16], False),
            ]:
                parts = []
                for h_val in train_hs:
                    th, _, _, _ = extract_horizon_features_v4(
                        panel_tf, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
                    )
                    cm = build_clean_train_mask(th)
                    if use_stride2:
                        d_ord = (th["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
                        cm &= ((d_ord + h_val) % 2 == 0)
                    parts.append(th.iloc[cm][keep_cols])
                    del th
                tr_pool = pd.concat(parts, ignore_index=True)
                del parts
                gc.collect()
                cat_dtypes = {c: tr_pool[c].dtype for c in cc if c in fc_23}
                te_sub = te_exact[te_exact["d_off"].isin(eval_ds)].copy()
                for c, dt in cat_dtypes.items():
                    te_sub[c] = te_sub[c].astype(dt)
                ps = [
                    fit_predict_xgb_hurdle(
                        tr_pool, te_sub, fc_23, 170.0, sd, 550, 1000,
                        {"learning_rate": 0.045, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 79},
                        {"learning_rate": 0.035, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 111},
                    )
                    for sd in seeds
                ]
                res_df.append(te_sub[["date", "store_nbr", "family"]])
                res_pr.append(np.mean(ps, axis=0))
                del tr_pool
                gc.collect()
            align_and_save_test("P23_XGB_GPU_Lossguide_3WPool_14", pd.concat(res_df, ignore_index=True), np.concatenate(res_pr), test_keys)
            print(f"  P23 done in {time.time() - t0:.1f}s (seeds={seeds})", flush=True)

        del panel_tf
        gc.collect()

    # -------------------------------------------------------------------------
    # ASSEMBLE FINAL V8 ENSEMBLE + POST-PROCESSING
    # -------------------------------------------------------------------------
    print("\n>>> Assembling final V8 GPU ensemble predictions...", flush=True)
    test_cols = {p: np.load(_test_file_for(p)).astype(np.float64) for p in active}
    X_test = np.column_stack([test_cols[p] for p in active])
    fb_active: List[str] = cfg["active_tree_fallback"]
    X_fb = np.column_stack([test_cols[p] for p in fb_active])

    ng = int(cfg["n_groups"])
    g_labels: List[str] = cfg["group_labels"]
    gw = cfg["group_weights"]
    fb_w = cfg["school_fallback_weights"]
    gate_school = bool(cfg["gate_school"])

    d_test = ((test_keys["date"] - pd.Timestamp("2017-08-16")).dt.days + 1).to_numpy()
    g_test = np.zeros(len(test_keys), dtype=np.int32) if ng == 1 else _group_ids(d_test, ng)
    sch_test = (test_keys["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()

    pred_log = np.zeros(len(test_keys), dtype=np.float64)
    for gi, gl in enumerate(g_labels):
        mv = g_test == gi
        w = np.array([gw[gl][p] for p in active], dtype=np.float64)
        w = w / w.sum()
        if gate_school:
            wf = np.array([fb_w[gl][p] for p in fb_active], dtype=np.float64)
            wf = wf / wf.sum()
            pred_log[mv & (~sch_test)] = np.clip(X_test[mv & (~sch_test)] @ w, 0.0, None)
            pred_log[mv & sch_test] = np.clip(X_fb[mv & sch_test] @ wf, 0.0, None)
        else:
            pred_log[mv] = np.clip(X_test[mv] @ w, 0.0, None)

    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    cut_dt = pd.Timestamp("2017-08-16") - pd.Timedelta(days=90)
    tr_sub = raw_train[(raw_train["date"] <= pd.Timestamp("2017-08-15")) & (raw_train["date"] >= cut_dt)]
    ssum = tr_sub.groupby(["store_nbr", "family"])["sales"].sum()
    z_keys = set(ssum[ssum <= 1e-6].index)
    z_mask = np.array(
        [((int(st), str(fam)) in z_keys) and (str(fam) != "SCHOOL AND OFFICE SUPPLIES")
         for st, fam in zip(test_keys["store_nbr"], test_keys["family"])]
    )
    pred_log[z_mask] = 0.0
    sales_pred = np.clip(np.expm1(np.clip(pred_log, 0.0, None)), 0.0, None)

    out_path = Path("submissions/submission_v8_gpu.csv")
    pd.DataFrame({"id": test_keys["id"].to_numpy(dtype=np.int64), "sales": sales_pred}).to_csv(out_path, index=False)
    print(
        f"[EXPORTED V8] {out_path} ({len(sales_pred)} rows, total_sales={sales_pred.sum():,.2f}, "
        f"zeroed={int(z_mask.sum())}) in {time.time() - t_all:.1f}s"
    )


if __name__ == "__main__":
    main()
