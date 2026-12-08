"""
Step 5: Full-Data Multi-Seed Retraining & Submission Export (V6 Grandmaster)
============================================================================
Reads work_v6/ensemble_config.json, retrains ONLY active_pillars on 100% of clean
training data <= 2017-08-15 with multi-seed bagging, caches test predictions to
work_v6/test/{pillar}.npy aligned to exact data/test.csv ID order (3000888..3029399),
applies LOFO-winning ensemble & causal post-processing, and exports final submissions.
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

from src.cv_utils_v6 import G_CORE_V4, TEST_DIR, WORK_DIR, exp_decay
from src.features_v4 import (
    build_base_panel_v4,
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)
from src.train_cv_gpu_pillars_v6 import add_cb_interactions, fit_predict_xgb_hurdle
from src.train_cv_lgb_pillars_v6 import fit_predict_lgb_fam_hurdle, fit_predict_lgb_global_hurdle
from src.train_cv_v6_boost_trees import (
    fit_lgb_fam_rec_models,
    fit_lgb_global_rec_models,
    fit_predict_cb_gpu_hurdle,
    run_honest_recursive_rollout,
)


def align_and_save_test(
    pillar_name: str,
    df_pred: pd.DataFrame,
    preds_log: np.ndarray,
    test_keys: pd.DataFrame,
) -> np.ndarray:
    tmp = pd.DataFrame({
        "date": pd.to_datetime(df_pred["date"]).to_numpy(),
        "store_nbr": df_pred["store_nbr"].astype(np.int32).to_numpy(),
        "family": df_pred["family"].astype(str).to_numpy(),
        "pred": np.clip(preds_log.astype(np.float64), 0.0, None),
    })
    merged = test_keys[["id", "date", "store_nbr", "family"]].merge(
        tmp, on=["date", "store_nbr", "family"], how="left"
    )
    assert len(merged) == 28512, f"{pillar_name}: expected 28512 rows, got {len(merged)}"
    assert merged["pred"].isna().sum() == 0, f"{pillar_name}: NaNs after test alignment!"
    arr = merged["pred"].to_numpy(dtype=np.float32)
    assert np.isfinite(arr).all(), f"{pillar_name}: Inf in test predictions!"
    np.save(TEST_DIR / f"{pillar_name}.npy", arr)
    print(
        f"[TEST CACHED] {pillar_name:<28s} | mean_log={arr.mean():.4f} | sum_sales={np.expm1(arr.astype(np.float64)).sum():,.0f}",
        flush=True,
    )
    return arr


def main():
    t_all = time.time()
    with open(WORK_DIR / "ensemble_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    active: List[str] = cfg["active_pillars"]
    active_set = set(active)
    max_w: Dict[str, float] = cfg["max_weight_per_active_pillar"]
    print(f"=== V6 FULL-DATA RETRAINING ({len(active)} active pillars, winner={cfg['lofo_winner']}) ===")
    for p in active:
        print(f"  - {p:<28s} (global_w={cfg['global_weights'][p]:.4f}, max_w={max_w[p]:.4f})")

    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    raw_test["store_nbr"] = raw_test["store_nbr"].astype(np.int32)
    raw_test["family"] = raw_test["family"].astype(str)
    test_keys = raw_test[["id", "date", "store_nbr", "family"]].copy()
    assert len(test_keys) == 28512

    need_any = any(not (TEST_DIR / f"{p}.npy").exists() for p in active)
    if need_any:
        panel_gbdt = build_base_panel_v4("data", promo_mode="test_fix")
        cc = panel_gbdt["cat_cols"]

        # Verify promo_mode='test_fix' diagnostics
        dg = panel_gbdt["df_grid"]
        p_aug16 = dg[dg["date"] == pd.Timestamp("2017-08-16")]["onpromotion"].sum()
        p_st8_17 = dg[(dg["date"] == pd.Timestamp("2017-08-17")) & (dg["store_nbr"] == 8)]["onpromotion"].sum()
        p_st8_29 = dg[(dg["date"] == pd.Timestamp("2017-08-29")) & (dg["store_nbr"] == 8)]["onpromotion"].sum()
        p_st36_30 = dg[(dg["date"] == pd.Timestamp("2017-08-30")) & (dg["store_nbr"] == 36)]["onpromotion"].sum()
        p_st33_31 = dg[(dg["date"] == pd.Timestamp("2017-08-31")) & (dg["store_nbr"] == 33)]["onpromotion"].sum()
        print(
            f"[PROMO CHECK test_fix] Aug16_total={p_aug16:,.0f} (raw=30,539) | "
            f"Aug17_St8={p_st8_17:.0f} | Aug29_St8={p_st8_29:.0f} | "
            f"Aug30_St36={p_st36_30:.0f} | Aug31_St33={p_st33_31:.0f}",
            flush=True,
        )

        # ---------------------------------------------------------------------
        # BLOCK 1: Recursive h=1 (P14b_LGB_Glob_Rec_14, P14c_LGB_Fam_Rec_14)
        # ---------------------------------------------------------------------
        rec_need = [p for p in ["P14b_LGB_Glob_Rec_14", "P14c_LGB_Fam_Rec_14"] if p in active_set and not (TEST_DIR / f"{p}.npy").exists()]
        if rec_need:
            print("\n>>> [FULL BLOCK 1] Extracting h=1 (2014-05-01..2017-08-15) for Recursive Pillars...", flush=True)
            tr_h1, _, _, _ = extract_horizon_features_v4(
                panel_gbdt, horizon=1, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
            )
            tr_h1 = tr_h1.iloc[build_clean_train_mask(tr_h1)]

            if "P14b_LGB_Glob_Rec_14" in rec_need:
                t0 = time.time()
                seeds = [909, 1909, 2909] if max_w["P14b_LGB_Glob_Rec_14"] >= 0.06 else [909, 1909]
                pred_fn = fit_lgb_global_rec_models(tr_h1, G_CORE_V4, cc, 200.0, seeds)
                p_rec, te_keys = run_honest_recursive_rollout(panel_gbdt, "2017-08-16", "2017-08-31", G_CORE_V4, pred_fn)
                align_and_save_test("P14b_LGB_Glob_Rec_14", te_keys, p_rec, test_keys)
                del pred_fn
                gc.collect()
                print(f"  P14b done in {time.time() - t0:.1f}s", flush=True)

            if "P14c_LGB_Fam_Rec_14" in rec_need:
                t0 = time.time()
                seeds = [959, 1959, 2959] if max_w["P14c_LGB_Fam_Rec_14"] >= 0.06 else [959, 1959]
                pred_fn = fit_lgb_fam_rec_models(tr_h1, G_CORE_V4, cc, 200.0, seeds)
                p_rec, te_keys = run_honest_recursive_rollout(panel_gbdt, "2017-08-16", "2017-08-31", G_CORE_V4, pred_fn)
                align_and_save_test("P14c_LGB_Fam_Rec_14", te_keys, p_rec, test_keys)
                del pred_fn
                gc.collect()
                print(f"  P14c done in {time.time() - t0:.1f}s", flush=True)

            del tr_h1
            gc.collect()

        # ---------------------------------------------------------------------
        # BLOCK 2: Single-Horizon h=16 (P01, P04, P15, P11b)
        # ---------------------------------------------------------------------
        h16_list = ["P01_LGB_Glob_h16_14", "P04_LGB_Fam_h16_14", "P15_XGB_GPU_h16_14", "P11b_CB_GPU_h16_14"]
        h16_need = [p for p in h16_list if p in active_set and not (TEST_DIR / f"{p}.npy").exists()]
        if h16_need:
            print("\n>>> [FULL BLOCK 2] Extracting h=16 (2014-05-01..2017-08-31)...", flush=True)
            tr_df, te_df, _, _ = extract_horizon_features_v4(
                panel_gbdt, horizon=16, start_date="2014-05-01", end_date="2017-08-31",
                val_end_date="2017-08-31", drop_store52_dummy=False,
            )
            tr_df = tr_df.iloc[build_clean_train_mask(tr_df)]
            assert len(te_df) == 28512, f"Expected 28512 test rows, got {len(te_df)}"

            if "P01_LGB_Glob_h16_14" in h16_need:
                t0 = time.time()
                seeds = [42, 1042, 2042] if max_w["P01_LGB_Glob_h16_14"] >= 0.06 else [42, 1042]
                p = fit_predict_lgb_global_hurdle(tr_df, te_df, G_CORE_V4, cc, 180.0, seeds, 600, 1200, 0.04, 0.03)
                align_and_save_test("P01_LGB_Glob_h16_14", te_df, p, test_keys)
                print(f"  P01 done in {time.time() - t0:.1f}s", flush=True)

            if "P04_LGB_Fam_h16_14" in h16_need:
                t0 = time.time()
                seeds = [303, 1303, 2303] if max_w["P04_LGB_Fam_h16_14"] >= 0.06 else [303, 1303]
                p = fit_predict_lgb_fam_hurdle(tr_df, te_df, G_CORE_V4, cc, 200.0, seeds, 360, 620)
                align_and_save_test("P04_LGB_Fam_h16_14", te_df, p, test_keys)
                print(f"  P04 done in {time.time() - t0:.1f}s", flush=True)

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
                print(f"  P15 done in {time.time() - t0:.1f}s", flush=True)

            if "P11b_CB_GPU_h16_14" in h16_need:
                t0 = time.time()
                fc_cb_base = G_CORE_V4 + ["sf_yoy_364", "cf_orig_dow", "yoy_lag_728"]
                fc_cb = fc_cb_base + ["store_family", "fam_dow"]
                cb_cats = ["store_nbr", "family", "city", "state", "type", "cluster", "store_family", "fam_dow"]
                tr_cb = add_cb_interactions(tr_df[list(dict.fromkeys(fc_cb_base + ["date", "sales", "log_sales"]))])
                te_cb = add_cb_interactions(te_df[list(dict.fromkeys(fc_cb_base + ["date", "store_nbr", "family"]))])
                del tr_df, te_df
                gc.collect()
                for c in cb_cats:
                    tr_cb[c] = tr_cb[c].astype(str)
                    te_cb[c] = te_cb[c].astype(str)
                seeds = [42, 1042] if max_w["P11b_CB_GPU_h16_14"] >= 0.06 else [42]
                p = fit_predict_cb_gpu_hurdle(
                    tr_cb, te_cb, fc_cb, cb_cats, 190.0, seeds, depth=8, lr=0.055, clf_iters=850, reg_iters=1350
                )
                align_and_save_test("P11b_CB_GPU_h16_14", te_cb, p, test_keys)
                del tr_cb, te_cb
                gc.collect()
                print(f"  P11b done in {time.time() - t0:.1f}s", flush=True)
            else:
                del tr_df, te_df
                gc.collect()

        # ---------------------------------------------------------------------
        # BLOCK 3: Stride-2 3-Week Pooled Exact-Horizon (P02, P09)
        # ---------------------------------------------------------------------
        pool_need = [p for p in ["P02_LGB_3WPool_ExactH_14", "P09_XGB_GPU_3WPool_14"] if p in active_set and not (TEST_DIR / f"{p}.npy").exists()]
        if pool_need:
            print("\n>>> [FULL BLOCK 3] Running Shared Stride-2 3WPool Exact-Horizon (2014-05-01+)...", flush=True)
            fc_h = list(G_CORE_V4) + ["horizon"]
            keep_cols = list(dict.fromkeys(fc_h + ["date", "sales", "log_sales"]))
            te_exact, _ = extract_eval_exact_horizon(panel_gbdt, "2017-08-16", "2017-08-31", val_end_date="2017-08-31")
            assert len(te_exact) == 28512
            te_exact["d_off"] = (te_exact["date"] - pd.Timestamp("2017-08-16")).dt.days + 1

            week_groups = [
                ([1, 3, 5, 7], list(range(1, 8)), True),
                ([8, 10, 12, 14], list(range(8, 15)), True),
                ([15, 16], [15, 16], False),
            ]
            res_df = {p: [] for p in pool_need}
            res_pr = {p: [] for p in pool_need}

            t_p02, t_p09 = time.time(), time.time()
            for train_hs, eval_ds, use_stride2 in week_groups:
                parts = []
                for h_val in train_hs:
                    th, _, _, _ = extract_horizon_features_v4(
                        panel_gbdt, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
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
                te_sub = te_exact[te_exact["d_off"].isin(eval_ds)]

                if "P02_LGB_3WPool_ExactH_14" in pool_need:
                    seeds = [101, 1101] if max_w["P02_LGB_3WPool_ExactH_14"] >= 0.06 else [101]
                    p = fit_predict_lgb_global_hurdle(tr_pool, te_sub, fc_h, cc, 170.0, seeds, 340, 680, 0.06, 0.045)
                    res_df["P02_LGB_3WPool_ExactH_14"].append(te_sub[["date", "store_nbr", "family"]])
                    res_pr["P02_LGB_3WPool_ExactH_14"].append(p)

                if "P09_XGB_GPU_3WPool_14" in pool_need:
                    seeds = [777, 1777] if max_w["P09_XGB_GPU_3WPool_14"] >= 0.06 else [777]
                    ps = [
                        fit_predict_xgb_hurdle(
                            tr_pool, te_sub, fc_h, 160.0, sd, 550, 1000,
                            {"learning_rate": 0.045, "max_depth": 7},
                            {"learning_rate": 0.035, "max_depth": 8},
                        )
                        for sd in seeds
                    ]
                    res_df["P09_XGB_GPU_3WPool_14"].append(te_sub[["date", "store_nbr", "family"]])
                    res_pr["P09_XGB_GPU_3WPool_14"].append(np.mean(ps, axis=0))

                del tr_pool
                gc.collect()
                print(f"  [3WPool {train_hs}] completed", flush=True)

            for p in pool_need:
                align_and_save_test(p, pd.concat(res_df[p], ignore_index=True), np.concatenate(res_pr[p]), test_keys)

        # ---------------------------------------------------------------------
        # BLOCK 4: 4-Bucket Week-Aligned Per-Family (P05_LGB_Fam_4BW_14)
        # ---------------------------------------------------------------------
        if "P05_LGB_Fam_4BW_14" in active_set and not (TEST_DIR / "P05_LGB_Fam_4BW_14.npy").exists():
            t0 = time.time()
            print("\n>>> [FULL BLOCK 4] Running P05_LGB_Fam_4BW_14 (2014-05-01+)...", flush=True)
            h_specs = [(2, [1, 2]), (7, list(range(3, 8))), (14, list(range(8, 15))), (16, [15, 16])]
            seeds = [404, 1404] if max_w["P05_LGB_Fam_4BW_14"] >= 0.06 else [404]
            te_parts, pr_parts = [], []
            for h_val, d_list in h_specs:
                tr_b, te_b, _, _ = extract_horizon_features_v4(
                    panel_gbdt, horizon=h_val, start_date="2014-05-01", end_date="2017-08-31",
                    val_end_date="2017-08-31", drop_store52_dummy=False,
                )
                tr_b = tr_b.iloc[build_clean_train_mask(tr_b)]
                dts = [pd.Timestamp("2017-08-16") + pd.Timedelta(days=d - 1) for d in d_list]
                te_sub = te_b[te_b["date"].isin(dts)]
                p = fit_predict_lgb_fam_hurdle(tr_b, te_sub, G_CORE_V4, cc, 180.0, seeds, 300, 520)
                te_parts.append(te_sub[["date", "store_nbr", "family"]])
                pr_parts.append(p)
                del tr_b, te_b
                gc.collect()
                print(f"  [P05 h={h_val}] done", flush=True)
            align_and_save_test("P05_LGB_Fam_4BW_14", pd.concat(te_parts, ignore_index=True), np.concatenate(pr_parts), test_keys)
            print(f"  P05 done in {time.time() - t0:.1f}s", flush=True)

        del panel_gbdt
        gc.collect()

    # -------------------------------------------------------------------------
    # ASSEMBLE FINAL ENSEMBLE + POST-PROCESSING
    # -------------------------------------------------------------------------
    print("\n>>> Assembling final V6 ensemble predictions...", flush=True)
    test_mat = np.column_stack([np.load(TEST_DIR / f"{p}.npy").astype(np.float64) for p in active])
    method = cfg["lofo_winner"]
    mix_beta = float(cfg.get("mix_beta", 0.0))

    d_off = ((test_keys["date"] - pd.Timestamp("2017-08-16")).dt.days + 1).to_numpy()
    if method.startswith("M2_Horizon"):
        gw = cfg["group_weights"]
        g_idx = np.where(d_off <= 7, 0, np.where(d_off <= 14, 1, 2))
        g_names = ["W1_d1_7", "W2_d8_14", "W3_d15_16"]
        pred_log = np.zeros(len(test_keys), dtype=np.float64)
        pred_sales_lin = np.zeros(len(test_keys), dtype=np.float64)
        for gid, gnm in enumerate(g_names):
            m = g_idx == gid
            w = np.array([gw[gnm][p] for p in active], dtype=np.float64)
            w = w / w.sum()
            pred_log[m] = np.clip(test_mat[m] @ w, 0.0, None)
            if mix_beta > 0.0:
                pred_sales_lin[m] = np.log1p(np.clip(np.expm1(test_mat[m]) @ w, 0.0, None))
        if mix_beta > 0.0:
            pred_log = (1.0 - mix_beta) * pred_log + mix_beta * pred_sales_lin
    else:
        w = np.array([cfg["global_weights"][p] for p in active], dtype=np.float64)
        w = w / w.sum()
        pred_log = np.clip(test_mat @ w, 0.0, None)
        if mix_beta > 0.0:
            pred_log = (1.0 - mix_beta) * pred_log + mix_beta * np.log1p(np.clip(np.expm1(test_mat) @ w, 0.0, None))

    # Apply strictly causal zero rule on train <= 2017-08-15
    zero_rule = cfg.get("zero_rule", "none")
    n_zeroed = 0
    if zero_rule != "none":
        win_days = int(zero_rule.split("_")[1].replace("d", ""))
        raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
        cut_dt = pd.Timestamp("2017-08-16") - pd.Timedelta(days=win_days)
        tr_sub = raw_train[(raw_train["date"] <= pd.Timestamp("2017-08-15")) & (raw_train["date"] >= cut_dt)]
        ssum = tr_sub.groupby(["store_nbr", "family"])["sales"].sum()
        z_keys = set(ssum[ssum <= 1e-6].index)
        z_mask = np.array(
            [((int(st), str(fam)) in z_keys) and (str(fam) != "SCHOOL AND OFFICE SUPPLIES")
             for st, fam in zip(test_keys["store_nbr"], test_keys["family"])]
        )
        n_zeroed = int(z_mask.sum())
        pred_log[z_mask] = 0.0
        print(f"[POST-PROC] Applied '{zero_rule}': zeroed {n_zeroed} inactive test cells ({n_zeroed // 16} series).")

    alpha_cal = float(cfg.get("alpha_cal", 1.0))
    if abs(alpha_cal - 1.0) > 1e-6:
        pred_log = np.clip(pred_log * alpha_cal, 0.0, None)

    sales_pred = np.expm1(np.clip(pred_log, 0.0, None))
    clip_eps = float(cfg.get("clip_eps", 0.0))
    if clip_eps > 0.0:
        sales_pred = np.where(sales_pred < clip_eps, 0.0, sales_pred)
    sales_pred = np.clip(sales_pred, 0.0, None)

    sub_df = pd.DataFrame({"id": test_keys["id"].to_numpy(dtype=np.int64), "sales": sales_pred})
    sub_dir = Path("submissions")
    sub_dir.mkdir(parents=True, exist_ok=True)
    for out_name in ["submission.csv", "submission_final.csv", "submission_v6_grandmaster.csv"]:
        out_path = sub_dir / out_name
        sub_df.to_csv(out_path, index=False)
        print(f"[EXPORTED] {out_path} ({len(sub_df)} rows, total_sales={sub_df['sales'].sum():,.2f})", flush=True)

    print(f"\n[DONE] Full-data retraining & export finished in {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
