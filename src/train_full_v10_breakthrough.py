"""
Step 5: Full-Data 2-Seed Retraining (promo_mode='test_fix'), Ensemble Export & Audits (V10)
==========================================================================================
Reads work_v6/ensemble_config_v10.json, reuses ALL already-cached test arrays in
work_v6/test/, trains ONLY missing active pillars on 100% clean data <= 2017-08-15
with promo_mode='test_fix' and 2-seed bagging (seasonal target_doy=236 for V10 pillars),
blends via M4_50M2_50M3 + zero_90d_excl_school, exports submissions/submission_v10_breakthrough.csv,
and prints the V10 vs V6 Physics Diff Audit.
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
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)
from src.features_v5_surgical import (
    G_V10_FEATS,
    build_base_panel_v5,
    extract_eval_exact_horizon_v5,
    fit_predict_stage1_ridge,
    seasonal_exp_decay,
)
from src.train_cv_gpu_pillars_v6 import add_cb_interactions, fit_predict_xgb_hurdle
from src.train_cv_v6_boost_trees import run_honest_recursive_rollout
from src.train_full_v6_grandmaster import align_and_save_test
from src.train_cv_v10_breakthrough import (
    HORIZON_BUCKETS_3W_CB,
    HORIZON_BUCKETS_4BW_EXACT,
    extract_bucket_pool,
    fit_predict_lgb_linear_tree_v10,
    fit_predict_xgb_hurdle_v10,
)
from src.train_cv_v10_phase2 import (
    fit_lgb_fam_rec_seas_fn,
    fit_lgb_lintree_rec_seas_fn,
    fit_predict_cb_gpu_depth7_v10,
    fit_predict_lgb_fam_lintree_v10,
    fit_xgb_gpu_rec_seas_fn,
)

HORIZON_GROUPS = [
    ("D1-2", [1, 2]),
    ("D3-7", [3, 4, 5, 6, 7]),
    ("D8-14", [8, 9, 10, 11, 12, 13, 14]),
    ("D15-16", [15, 16]),
]


def _test_file_for(pillar: str) -> Path:
    if pillar == "P14b_LGB_Glob_Rec_14" and (TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy").exists():
        return TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy"
    return TEST_DIR / f"{pillar}.npy"


def main():
    t_all = time.time()
    with open(WORK_DIR / "ensemble_config_v10.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    active: List[str] = cfg["active_pillars"]
    max_w: Dict[str, float] = cfg["max_weight_per_active_pillar"]
    print(f"=== V10 BREAKTHROUGH FULL-DATA RETRAINING ({len(active)} active pillars, winner={cfg['winner_label']}) ===")
    missing = [p for p in active if not _test_file_for(p).exists()]
    print(f"  Cached test pillars: {len(active) - len(missing)} | Need full-data 2-seed training: {missing}", flush=True)

    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    raw_test["store_nbr"] = raw_test["store_nbr"].astype(np.int32)
    raw_test["family"] = raw_test["family"].astype(str)
    test_keys = raw_test[["id", "date", "store_nbr", "family"]].copy()
    assert len(test_keys) == 28512

    target_doy = int(pd.Timestamp("2017-08-24").dayofyear)  # midpoint of Aug 16..31 (236)

    if missing:
        panel_tf = build_base_panel_v5("data", promo_mode="test_fix")
        cc = panel_tf["cat_cols"]
        missing_set = set(missing)
        fc_h = list(G_V10_FEATS) + ["horizon"]
        keep_cols = list(dict.fromkeys(fc_h + ["date", "sales", "log_sales"]))

        # Verify promo_mode='test_fix' diagnostics
        dg = panel_tf["df_grid"]
        p_aug16 = dg[dg["date"] == pd.Timestamp("2017-08-16")]["onpromotion"].sum()
        p_st36_30 = dg[(dg["date"] == pd.Timestamp("2017-08-30")) & (dg["store_nbr"] == 36)]["onpromotion"].sum()
        p_st33_31 = dg[(dg["date"] == pd.Timestamp("2017-08-31")) & (dg["store_nbr"] == 33)]["onpromotion"].sum()
        print(f"  [PROMO test_fix] Aug16_total={p_aug16:,.0f} (raw=30,539) | Aug30_St36={p_st36_30:.0f} | Aug31_St33={p_st33_31:.0f}", flush=True)

        # ---------------------------------------------------------------------
        # BLOCK 1: Seasonal Recursive Pillars (P31, P32, P33 - 2 seeds each)
        # ---------------------------------------------------------------------
        rec_need = [p for p in ["P31_LGB_Fam_Rec_Seas_14", "P32_XGB_GPU_Rec_Seas_14", "P33_LGB_LinearTree_Rec_Seas_14"] if p in missing_set]
        if rec_need:
            print("\n>>> [V10 FULL BLOCK 1] Extracting h=1 (2014-05-01..2017-08-15) for Seasonal Recursive Pillars...", flush=True)
            tr_h1, _, _, _ = extract_horizon_features_v4(
                panel_tf, horizon=1, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
            )
            tr_h1 = tr_h1.iloc[build_clean_train_mask(tr_h1)]

            for pname, base_sd in [("P31_LGB_Fam_Rec_Seas_14", 5131), ("P32_XGB_GPU_Rec_Seas_14", 5132), ("P33_LGB_LinearTree_Rec_Seas_14", 5133)]:
                if pname not in rec_need:
                    continue
                t0 = time.time()
                seed_preds = []
                te_keys_ref = None
                for s_off in [0, 1000]:
                    if pname == "P31_LGB_Fam_Rec_Seas_14":
                        pfn = fit_lgb_fam_rec_seas_fn(tr_h1, G_V10_FEATS, cc, target_doy, base_sd + s_off)
                    elif pname == "P32_XGB_GPU_Rec_Seas_14":
                        pfn = fit_xgb_gpu_rec_seas_fn(tr_h1, G_V10_FEATS, target_doy, base_sd + s_off)
                    else:
                        pfn = fit_lgb_lintree_rec_seas_fn(tr_h1, G_V10_FEATS, cc, target_doy, base_sd + s_off)
                    pr, tk = run_honest_recursive_rollout(panel_tf, "2017-08-16", "2017-08-31", G_V10_FEATS, pfn)
                    seed_preds.append(pr)
                    te_keys_ref = tk
                    del pfn
                    gc.collect()
                align_and_save_test(pname, te_keys_ref, np.mean(seed_preds, axis=0), test_keys)
                print(f"  {pname} done in {time.time()-t0:.1f}s (2 seeds)", flush=True)

            del tr_h1
            gc.collect()

        # ---------------------------------------------------------------------
        # BLOCK 2: Legacy XGB h=16 (P15 - 2 seeds)
        # ---------------------------------------------------------------------
        if "P15_XGB_GPU_h16_14" in missing_set:
            t0 = time.time()
            print("\n>>> [V10 FULL BLOCK 2] Training P15_XGB_GPU_h16_14 (2 seeds)...", flush=True)
            tr_df, te_df, _, _ = extract_horizon_features_v4(
                panel_tf, horizon=16, start_date="2014-05-01", end_date="2017-08-31", val_end_date="2017-08-31", drop_store52_dummy=False
            )
            tr_df = tr_df.iloc[build_clean_train_mask(tr_df)]
            ps = [
                fit_predict_xgb_hurdle(
                    tr_df, te_df, G_CORE_V4, 190.0, sd, 600, 1150,
                    {"learning_rate": 0.04, "max_depth": 7},
                    {"learning_rate": 0.03, "max_depth": 8},
                )
                for sd in [777, 1777]
            ]
            align_and_save_test("P15_XGB_GPU_h16_14", te_df, np.mean(ps, axis=0), test_keys)
            del tr_df, te_df
            gc.collect()
            print(f"  P15 done in {time.time()-t0:.1f}s", flush=True)

        # Pre-extract exact-horizon test dataframe once if any 4BW or 3W pillar is needed
        te_exact, _ = extract_eval_exact_horizon_v5(panel_tf, "2017-08-16", "2017-08-31", val_end_date="2017-08-31")
        assert len(te_exact) == 28512
        te_exact["d_off"] = (te_exact["date"] - pd.Timestamp("2017-08-16")).dt.days + 1

        # ---------------------------------------------------------------------
        # BLOCK 3: Shared HORIZON_BUCKETS_4BW_EXACT (P25, P28, P30, P34 - 2 seeds each)
        # ---------------------------------------------------------------------
        need_4bw = [
            p for p in [
                "P25_XGB_GPU_4BW_Seas_14",
                "P28_XGB_GPU_RidgeResid_4BW_14",
                "P30_LGB_LinearTree_4BW_Seas_14",
                "P34_LGB_Fam_LinearTree_4BW_Seas_14",
            ]
            if p in missing_set
        ]
        if need_4bw:
            print(f"\n>>> [V10 FULL BLOCK 3] Shared 4BW_EXACT retraining for {need_4bw} (2 seeds each)...", flush=True)
            res_df = {p: [] for p in need_4bw}
            res_pr = {p: [] for p in need_4bw}
            timers = {p: 0.0 for p in need_4bw}

            for b_name, train_hs, eval_ds, stride in HORIZON_BUCKETS_4BW_EXACT:
                tb = time.time()
                tr_pool = extract_bucket_pool(panel_tf, train_hs, stride, keep_cols)
                cat_dtypes = {c: tr_pool[c].dtype for c in cc if c in fc_h}
                te_sub = te_exact[te_exact["d_off"].isin(eval_ds)].copy()
                for c, dt in cat_dtypes.items():
                    te_sub[c] = te_sub[c].astype(dt)
                w240 = seasonal_exp_decay(tr_pool["date"], target_doy, halflife=240.0, alpha=2.0, xmas_down=0.4)
                print(f"  [4BW {b_name}] rows={len(tr_pool):,} (ext {time.time()-tb:.1f}s)", flush=True)

                if "P25_XGB_GPU_4BW_Seas_14" in need_4bw:
                    t0 = time.time()
                    ps = [fit_predict_xgb_hurdle_v10(tr_pool, te_sub, fc_h, w240, seed=sd) for sd in [5025, 6025]]
                    res_df["P25_XGB_GPU_4BW_Seas_14"].append(te_sub[["date", "store_nbr", "family"]])
                    res_pr["P25_XGB_GPU_4BW_Seas_14"].append(np.mean(ps, axis=0))
                    timers["P25_XGB_GPU_4BW_Seas_14"] += time.time() - t0

                if "P28_XGB_GPU_RidgeResid_4BW_14" in need_4bw:
                    t0 = time.time()
                    r_tr, r_te = fit_predict_stage1_ridge(tr_pool, te_sub, w240, alpha=150.0)
                    ps = [fit_predict_xgb_hurdle_v10(tr_pool, te_sub, fc_h, w240, seed=sd, r_tr=r_tr, r_va=r_te) for sd in [5028, 6028]]
                    res_df["P28_XGB_GPU_RidgeResid_4BW_14"].append(te_sub[["date", "store_nbr", "family"]])
                    res_pr["P28_XGB_GPU_RidgeResid_4BW_14"].append(np.mean(ps, axis=0))
                    timers["P28_XGB_GPU_RidgeResid_4BW_14"] += time.time() - t0

                if "P30_LGB_LinearTree_4BW_Seas_14" in need_4bw:
                    t0 = time.time()
                    ps = [fit_predict_lgb_linear_tree_v10(tr_pool, te_sub, fc_h, cc, w240, seed=sd) for sd in [5030, 6030]]
                    res_df["P30_LGB_LinearTree_4BW_Seas_14"].append(te_sub[["date", "store_nbr", "family"]])
                    res_pr["P30_LGB_LinearTree_4BW_Seas_14"].append(np.mean(ps, axis=0))
                    timers["P30_LGB_LinearTree_4BW_Seas_14"] += time.time() - t0

                if "P34_LGB_Fam_LinearTree_4BW_Seas_14" in need_4bw:
                    t0 = time.time()
                    ps = [fit_predict_lgb_fam_lintree_v10(tr_pool, te_sub, fc_h, cc, w240, seed=sd) for sd in [5034, 6034]]
                    res_df["P34_LGB_Fam_LinearTree_4BW_Seas_14"].append(te_sub[["date", "store_nbr", "family"]])
                    res_pr["P34_LGB_Fam_LinearTree_4BW_Seas_14"].append(np.mean(ps, axis=0))
                    timers["P34_LGB_Fam_LinearTree_4BW_Seas_14"] += time.time() - t0

                del tr_pool
                gc.collect()

            for p in need_4bw:
                align_and_save_test(p, pd.concat(res_df[p], ignore_index=True), np.concatenate(res_pr[p]), test_keys)
                print(f"  {p} full train time = {timers[p]:.1f}s", flush=True)

        # ---------------------------------------------------------------------
        # BLOCK 4: P23_XGB_GPU_Lossguide_3WPool_14 (2 seeds)
        # ---------------------------------------------------------------------
        if "P23_XGB_GPU_Lossguide_3WPool_14" in missing_set:
            t0 = time.time()
            print("\n>>> [V10 FULL BLOCK 4] Training P23_XGB_GPU_Lossguide_3WPool_14 (2 seeds)...", flush=True)
            fc_23 = G_CORE_V4 + ["horizon", "sf_yoy_364", "cf_orig_dow", "yoy_lag_728", "anchor_deseas"]
            keep_23 = list(dict.fromkeys(fc_23 + ["date", "sales", "log_sales"]))
            te_23_ex, _ = extract_eval_exact_horizon(panel_tf, "2017-08-16", "2017-08-31", val_end_date="2017-08-31")
            te_23_ex["d_off"] = (te_23_ex["date"] - pd.Timestamp("2017-08-16")).dt.days + 1
            res_df23, res_pr23 = [], []
            for train_hs, eval_ds, use_s2 in [([1, 3, 5, 7], list(range(1, 8)), True), ([8, 10, 12, 14], list(range(8, 15)), True), ([15, 16], [15, 16], False)]:
                parts = []
                for h_val in train_hs:
                    th, _, _, _ = extract_horizon_features_v4(
                        panel_tf, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
                    )
                    cm = build_clean_train_mask(th)
                    if use_s2:
                        d_ord = (th["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
                        cm &= ((d_ord + h_val) % 2 == 0)
                    parts.append(th.iloc[cm][keep_23])
                    del th
                tr_pool = pd.concat(parts, ignore_index=True)
                del parts; gc.collect()
                cat_dtypes = {c: tr_pool[c].dtype for c in cc if c in fc_23}
                te_sub = te_23_ex[te_23_ex["d_off"].isin(eval_ds)].copy()
                for c, dt in cat_dtypes.items():
                    te_sub[c] = te_sub[c].astype(dt)
                ps = [
                    fit_predict_xgb_hurdle(
                        tr_pool, te_sub, fc_23, 170.0, sd, 550, 1000,
                        {"learning_rate": 0.045, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 79},
                        {"learning_rate": 0.035, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 111},
                    )
                    for sd in [2301, 3301]
                ]
                res_df23.append(te_sub[["date", "store_nbr", "family"]])
                res_pr23.append(np.mean(ps, axis=0))
                del tr_pool; gc.collect()
            align_and_save_test("P23_XGB_GPU_Lossguide_3WPool_14", pd.concat(res_df23, ignore_index=True), np.concatenate(res_pr23), test_keys)
            del te_23_ex; gc.collect()
            print(f"  P23 done in {time.time()-t0:.1f}s", flush=True)

        # ---------------------------------------------------------------------
        # BLOCK 5: P27_CB_GPU_3WPool_Seas_14 (depth=7, 2 seeds)
        # ---------------------------------------------------------------------
        if "P27_CB_GPU_3WPool_Seas_14" in missing_set:
            t0 = time.time()
            print("\n>>> [V10 FULL BLOCK 5] Training P27_CB_GPU_3WPool_Seas_14 (2 seeds)...", flush=True)
            cb_cats = ["store_nbr", "family", "city", "state", "type", "cluster", "store_family", "fam_dow"]
            fc_cb = fc_h + ["store_family", "fam_dow"]
            res_df27, res_pr27 = [], []
            for b_name, train_hs, eval_ds, stride in HORIZON_BUCKETS_3W_CB:
                tr_pool = add_cb_interactions(extract_bucket_pool(panel_tf, train_hs, stride, keep_cols))
                te_sub = add_cb_interactions(te_exact[te_exact["d_off"].isin(eval_ds)].copy())
                for c_n in cb_cats:
                    tr_pool[c_n] = tr_pool[c_n].astype(str)
                    te_sub[c_n] = te_sub[c_n].astype(str)
                w240 = seasonal_exp_decay(tr_pool["date"], target_doy, halflife=240.0, alpha=2.0, xmas_down=0.4)
                ps = [fit_predict_cb_gpu_depth7_v10(tr_pool, te_sub, fc_cb, cb_cats, w240, seed=sd) for sd in [5027, 6027]]
                res_df27.append(te_sub[["date", "store_nbr", "family"]])
                res_pr27.append(np.mean(ps, axis=0))
                del tr_pool; gc.collect()
            align_and_save_test("P27_CB_GPU_3WPool_Seas_14", pd.concat(res_df27, ignore_index=True), np.concatenate(res_pr27), test_keys)
            print(f"  P27 done in {time.time()-t0:.1f}s", flush=True)

        del panel_tf, te_exact
        gc.collect()

    # =========================================================================
    # ASSEMBLE FINAL V10 ENSEMBLE (M4_50M2_50M3 + zero_90d_excl_school)
    # =========================================================================
    print("\n>>> Assembling final V10 Breakthrough ensemble predictions...", flush=True)
    test_cols = {p: np.load(_test_file_for(p)).astype(np.float64) for p in active}
    X_test = np.column_stack([test_cols[p] for p in active])

    d_off_te = ((raw_test["date"] - pd.Timestamp("2017-08-16")).dt.days + 1).to_numpy()
    dense_set = set(cfg["dense_staple_families"])
    is_dense_te = raw_test["family"].isin(dense_set).to_numpy()

    w_h = cfg["weights_by_horizon"]
    w_rh = cfg["weights_by_regime_horizon"]
    method = cfg["method"]

    pred_log = np.zeros(len(raw_test), dtype=np.float64)
    for bname, ds in HORIZON_GROUPS:
        mh = np.isin(d_off_te, ds)
        if method in ("M2_HorizonSmooth_L2", "M4_Blend_M2_M3"):
            wv_m2 = np.array([w_h[bname][p] for p in active], dtype=np.float64)
            p_m2 = np.clip(X_test[mh] @ wv_m2, 0.0, None)
        if method in ("M3_Regime2xHorizon_L2", "M4_Blend_M2_M3"):
            p_m3 = np.zeros(mh.sum(), dtype=np.float64)
            for rname, rflag in [("dense", True), ("sparse", False)]:
                mr_sub = is_dense_te[mh] == rflag
                wv_m3 = np.array([w_rh[rname][bname][p] for p in active], dtype=np.float64)
                p_m3[mr_sub] = np.clip(X_test[mh][mr_sub] @ wv_m3, 0.0, None)
        if method == "M4_Blend_M2_M3":
            pred_log[mh] = 0.5 * p_m2 + 0.5 * p_m3
        elif method == "M3_Regime2xHorizon_L2":
            pred_log[mh] = p_m3
        elif method == "M2_HorizonSmooth_L2":
            pred_log[mh] = p_m2
        else:
            wv_g = np.array([cfg["global_weights"][p] for p in active], dtype=np.float64)
            pred_log[mh] = np.clip(X_test[mh] @ wv_g, 0.0, None)

    # Apply strict causal zero_90d_excl_school
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    cut_dt = pd.Timestamp("2017-08-16") - pd.Timedelta(days=90)
    ssum = raw_train[raw_train["date"] >= cut_dt].groupby(["store_nbr", "family"])["sales"].sum()
    z_keys = set(ssum[ssum <= 1e-6].index)
    z_mask = np.array(
        [((int(st), str(fam)) in z_keys) and (str(fam) != "SCHOOL AND OFFICE SUPPLIES")
         for st, fam in zip(raw_test["store_nbr"], raw_test["family"])]
    )
    pred_log[z_mask] = 0.0

    # Apply calibration only if accepted by LOFO Gate
    cal = cfg["calibration"]
    if cal["mode"] == "global_linear":
        a, b = cal["params"]
        m_pos = (~z_mask) & (pred_log > 1e-4)
        pred_log[m_pos] = np.clip(a * pred_log[m_pos] + b, 0.0, None)
    elif cal["mode"] == "regime_linear":
        for rname, rflag in [("dense", True), ("sparse", False)]:
            a, b = cal["params"][rname]
            m_pos = (~z_mask) & (pred_log > 1e-4) & (is_dense_te == rflag)
            pred_log[m_pos] = np.clip(a * pred_log[m_pos] + b, 0.0, None)

    pred_sales = np.clip(np.expm1(pred_log), 0.0, None)
    assert len(pred_sales) == 28512 and np.isfinite(pred_sales).all()

    out_dir = Path("submissions")
    out_dir.mkdir(exist_ok=True)
    sub = pd.DataFrame({"id": raw_test["id"].to_numpy(), "sales": pred_sales})
    sub_v10 = out_dir / "submission_v10_breakthrough.csv"
    sub.to_csv(sub_v10, index=False)
    print(f"[EXPORTED] {sub_v10} (mean_sales={pred_sales.mean():.2f}, sum={pred_sales.sum():,.1f}, zeros={(pred_sales<=1e-6).sum()})")

    # =========================================================================
    # V10 vs V6 PHYSICS DIFF AUDIT
    # =========================================================================
    v6_sub = pd.read_csv(out_dir / "submission_v6_grandmaster.csv").sort_values("id").reset_index(drop=True)
    df_cmp = raw_test.copy()
    df_cmp["v6"] = v6_sub["sales"].to_numpy(dtype=np.float64)
    df_cmp["v10"] = pred_sales
    l6, l10 = np.log1p(df_cmp["v6"]), np.log1p(df_cmp["v10"])
    print("\n=== V10 vs V6 PHYSICS DIFF AUDIT ===")
    print(f"  Overall log1p corr(V10, V6) = {np.corrcoef(l10, l6)[0,1]:.6f} | mean|diff log1p|={np.mean(np.abs(l10-l6)):.5f}")
    print(f"  Total Test Sales: V6={df_cmp['v6'].sum():,.0f} -> V10={df_cmp['v10'].sum():,.0f} ({100*(df_cmp['v10'].sum()/df_cmp['v6'].sum()-1):+.2f}%)")

    # Dense vs Sparse shift
    print(f"  Dense Staples/d  : V6={df_cmp[is_dense_te].groupby('date')['v6'].sum().mean():,.0f} -> V10={df_cmp[is_dense_te].groupby('date')['v10'].sum().mean():,.0f}")
    print(f"  Sparse/Interm/d  : V6={df_cmp[~is_dense_te].groupby('date')['v6'].sum().mean():,.0f} -> V10={df_cmp[~is_dense_te].groupby('date')['v10'].sum().mean():,.0f}")

    # SCHOOL Aug 16-31 physics check
    sch_tr17 = raw_train[(raw_train["family"] == "SCHOOL AND OFFICE SUPPLIES") & (raw_train["date"] >= "2017-08-01")]
    sch_te = df_cmp[df_cmp["family"] == "SCHOOL AND OFFICE SUPPLIES"]
    print(f"  SCHOOL Total/day : Aug1-15 actual={sch_tr17.groupby('date')['sales'].sum().mean():,.1f}/d | V6={sch_te.groupby('date')['v6'].sum().mean():,.1f}/d | V10={sch_te.groupby('date')['v10'].sum().mean():,.1f}/d")
    for st in [44, 45, 46, 47, 48, 49, 50]:
        a1 = sch_tr17[sch_tr17["store_nbr"] == st]["sales"].mean()
        v6_m = sch_te[sch_te["store_nbr"] == st]["v6"].mean()
        v10_m = sch_te[sch_te["store_nbr"] == st]["v10"].mean()
        print(f"    Store {st}: Aug1-15={a1:5.1f}/d | V6={v6_m:5.1f}/d ({v6_m/a1:.2f}x) | V10={v10_m:5.1f}/d ({v10_m/a1:.2f}x)")

    # Horizon day-by-day totals comparison
    print("\n  Daily Total Sales (Aug 16..31) V6 vs V10:")
    d_cmp = df_cmp.groupby("date")[["v6", "v10"]].sum()
    d_cmp["pct_diff"] = 100.0 * (d_cmp["v10"] / d_cmp["v6"] - 1.0)
    print(d_cmp.round(1).to_string())

    print(f"\n=== V10 FULL RETRAINING COMPLETE in {(time.time()-t_all)/60:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
