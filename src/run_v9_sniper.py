"""
V9 Sniper Pipeline (< 8 min, 100% cache reuse where available):
=============================================================
1. Trains & caches P24_Rec_Recent_2016Plus (LGB + XGBoost CUDA Global Recursive h=1,
   post-earthquake 2016-06-01..2017-08-15, halflife=90d) on 5-Fold CV.
2. Runs V6-anchored 5-Fold LOFO optimization combining V6's 8 pillars + P19 + P23 + P24
   with strict Dual-Gate: BOTH 5F LOFO < 0.3736709 AND Fold 1 < 0.3766202.
3. If Dual-Gate passes, runs full-data inference (promo_mode='test_fix') ONLY for active
   pillars missing from work_v6/test/, and exports submissions/submission_v9_sniper.csv.
"""

import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from src.cv_utils_v6 import (
    FOLDS,
    G_CORE_V4,
    OOF_DIR,
    TEST_DIR,
    WORK_DIR,
    align_and_save_oof,
    ensure_canonical_fold_keys,
    exp_decay,
    is_pillar_cached,
    log_pillar_summary,
)
from src.features_v4 import (
    build_base_panel_v4,
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)
from src.optimize_ensemble_v6 import fit_simplex_l2
from src.optimize_ensemble_v7 import _group_ids
from src.train_cv_gpu_pillars_v6 import fit_predict_xgb_hurdle
from src.train_cv_v6_boost_trees import run_honest_recursive_rollout
from src.train_full_v6_grandmaster import align_and_save_test
from src.validation import compute_rmsle


V6_8 = [
    "P01_LGB_Glob_h16_14",
    "P02_LGB_3WPool_ExactH_14",
    "P04_LGB_Fam_h16_14",
    "P05_LGB_Fam_4BW_14",
    "P09_XGB_GPU_3WPool_14",
    "P11b_CB_GPU_h16_14",
    "P14b_LGB_Glob_Rec_14",
    "P14c_LGB_Fam_Rec_14",
]
V6_REF_5F = 0.3736709347245558
V6_REF_F1 = 0.3766202177844888


def fit_p24_recent_rec_models(
    tr_f: pd.DataFrame, cat_cols: List[str], seeds_lgb: List[int], seeds_xgb: List[int], halflife: float = 90.0
):
    """Fits fast LightGBM + XGBoost CUDA Global Recursive h=1 hurdle models on post-earthquake data."""
    w = exp_decay(tr_f["date"], halflife)
    yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    cats = [c for c in cat_cols if c in G_CORE_V4]
    cat_dtypes = {c: tr_f[c].dtype for c in cats}

    # LightGBM Global h=1
    d_clf_lgb = lgb.Dataset(tr_f[G_CORE_V4], label=yb, weight=w, categorical_feature=cats, free_raw_data=False)
    d_reg_lgb = lgb.Dataset(
        tr_f.iloc[pm][G_CORE_V4],
        label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm],
        categorical_feature=cats,
        free_raw_data=False,
    )
    lgb_models = []
    for sd in seeds_lgb:
        mc = lgb.train(
            {
                "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.055,
                "num_leaves": 47, "max_depth": 7, "feature_fraction": 0.65,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 50,
                "lambda_l2": 5.0, "random_state": sd, "verbosity": -1, "n_jobs": 16,
            },
            d_clf_lgb,
            num_boost_round=320,
        )
        mr = lgb.train(
            {
                "objective": "regression", "metric": "rmse", "learning_rate": 0.045,
                "num_leaves": 95, "max_depth": 9, "feature_fraction": 0.55,
                "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 60,
                "lambda_l1": 1.0, "lambda_l2": 8.0, "random_state": sd + 100, "verbosity": -1, "n_jobs": 16,
            },
            d_reg_lgb,
            num_boost_round=600,
        )
        lgb_models.append((mc, mr))
    del d_clf_lgb, d_reg_lgb

    # XGBoost CUDA Global h=1
    d_clf_xgb = xgb.QuantileDMatrix(tr_f[G_CORE_V4], label=yb, weight=w, enable_categorical=True, max_bin=256)
    d_reg_xgb = xgb.QuantileDMatrix(
        tr_f.iloc[pm][G_CORE_V4],
        label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm],
        enable_categorical=True,
        max_bin=256,
    )
    xgb_models = []
    for sd in seeds_xgb:
        mc = xgb.train(
            {
                "objective": "binary:logistic", "eval_metric": "logloss",
                "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
                "learning_rate": 0.05, "max_depth": 6, "subsample": 0.80,
                "colsample_bytree": 0.65, "min_child_weight": 50,
                "reg_alpha": 0.5, "reg_lambda": 5.0, "seed": sd,
            },
            d_clf_xgb,
            num_boost_round=380,
        )
        mr = xgb.train(
            {
                "objective": "reg:squarederror", "eval_metric": "rmse",
                "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
                "learning_rate": 0.04, "max_depth": 7, "subsample": 0.80,
                "colsample_bytree": 0.55, "min_child_weight": 70,
                "reg_alpha": 1.0, "reg_lambda": 8.0, "seed": sd + 100,
            },
            d_reg_xgb,
            num_boost_round=700,
        )
        xgb_models.append((mc, mr))
    del d_clf_xgb, d_reg_xgb
    gc.collect()

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        vx = va_x[G_CORE_V4].copy()
        for c, dt in cat_dtypes.items():
            vx[c] = vx[c].astype(dt)
        p_lgb = np.mean([mc.predict(vx) * np.clip(mr.predict(vx), 0.0, None) for mc, mr in lgb_models], axis=0)
        d_va = xgb.DMatrix(vx, enable_categorical=True)
        p_xgb = np.mean([mc.predict(d_va) * np.clip(mr.predict(d_va), 0.0, None) for mc, mr in xgb_models], axis=0)
        return 0.5 * p_lgb + 0.5 * p_xgb

    return _pred, (lgb_models, xgb_models)


def step_train_p24_cv(keys_list: List[pd.DataFrame]):
    if is_pillar_cached("P24_Rec_Recent_2016Plus"):
        print("[SKIP] P24_Rec_Recent_2016Plus already cached in work_v6/oof/.", flush=True)
        return
    t0 = time.time()
    print("\n>>> [V9 STEP 1] Training P24_Rec_Recent_2016Plus (2016-06-01+, hl=90d, LGB+XGB GPU Rec h=1)...", flush=True)
    panel_raw = build_base_panel_v4("data", promo_mode="raw")
    cc = panel_raw["cat_cols"]
    tr_h1, _, _, _ = extract_horizon_features_v4(
        panel_raw, horizon=1, start_date="2016-06-01", end_date="2017-08-15", val_end_date="2017-08-15"
    )
    cm1 = build_clean_train_mask(tr_h1)
    for fi, (vs, ve) in enumerate(FOLDS, 1):
        vs_dt = pd.Timestamp(vs)
        tr_f = tr_h1.iloc[(tr_h1["date"] < vs_dt).to_numpy() & cm1]
        pred_fn, mdls = fit_p24_recent_rec_models(tr_f, cc, [2401], [2402], halflife=90.0)
        p_rec, va_keys = run_honest_recursive_rollout(panel_raw, vs, ve, G_CORE_V4, pred_fn)
        align_and_save_oof("P24_Rec_Recent_2016Plus", fi, va_keys, p_rec, keys_list[fi - 1])
        del pred_fn, mdls
        gc.collect()
    del panel_raw, tr_h1
    gc.collect()
    log_pillar_summary("P24_Rec_Recent_2016Plus", keys_list, time.time() - t0)


def fit_v6_anchored_groups(
    X_main: np.ndarray,
    X_v6: np.ndarray,
    y: np.ndarray,
    g_arr: np.ndarray,
    ng: int,
    lam_v6: float,
    lam_g: float,
    lam_sm: float,
) -> np.ndarray:
    M = X_main.shape[1]
    w_v6_glob = fit_simplex_l2(X_v6, y, lam=0.0005)
    wp_glob = np.zeros(M, dtype=np.float64)
    wp_glob[:8] = w_v6_glob
    w_glob = fit_simplex_l2(X_main, y, lam=lam_v6, w_prior=wp_glob)

    W = np.tile(w_glob, (ng, 1))
    for _ in range(3):
        for g in range(ng):
            wg_v6 = fit_simplex_l2(X_v6[g_arr == g], y[g_arr == g], lam=0.001, w_prior=w_v6_glob)
            wp_g = np.zeros(M, dtype=np.float64)
            wp_g[:8] = wg_v6
            num = lam_v6 * wp_g + lam_g * w_glob
            den = lam_v6 + lam_g
            if g > 0 and lam_sm > 0:
                num = num + lam_sm * W[g - 1]
                den += lam_sm
            if g < ng - 1 and lam_sm > 0:
                num = num + lam_sm * W[g + 1]
                den += lam_sm
            W[g] = fit_simplex_l2(X_main[g_arr == g], y[g_arr == g], lam=den, w_prior=num / den)
    return W


def eval_v9_lofo(
    pool_names: List[str],
    sch_pool_names: List[str],
    fm_all: Dict[str, List[np.ndarray]],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    h_days: List[np.ndarray],
    is_sch: List[np.ndarray],
    z_masks: List[np.ndarray],
    ng: int,
    lam_v6: float,
    lam_g: float,
    lam_sm: float,
    gate_school: bool,
) -> Dict:
    fm = [np.column_stack([fm_all[n][k] for n in pool_names]) for k in range(5)]
    fm_sch = [np.column_stack([fm_all[n][k] for n in sch_pool_names]) for k in range(5)]
    fm_v6 = [np.column_stack([fm_all[n][k] for n in V6_8]) for k in range(5)]

    oofs, scores, w_means = [], [], []
    for k in range(5):
        Xtr = np.vstack([fm[i] for i in range(5) if i != k])
        Xtr_s = np.vstack([fm_sch[i] for i in range(5) if i != k])
        Xtr_v6 = np.vstack([fm_v6[i] for i in range(5) if i != k])
        ytr = np.concatenate([y_logs[i] for i in range(5) if i != k])
        htr = np.concatenate([h_days[i] for i in range(5) if i != k])
        gtr = _group_ids(htr, ng)
        gva = _group_ids(h_days[k], ng)
        sch_tr = np.concatenate([is_sch[i] for i in range(5) if i != k])

        m_fit = (~sch_tr) if gate_school else np.ones(len(ytr), dtype=bool)
        W = fit_v6_anchored_groups(Xtr[m_fit], Xtr_v6[m_fit], ytr[m_fit], gtr[m_fit], ng, lam_v6, lam_g, lam_sm)
        Ws = fit_v6_anchored_groups(Xtr_s, Xtr_v6, ytr, gtr, ng, lam_v6, lam_g, lam_sm)

        pval = np.zeros(len(y_logs[k]), dtype=np.float64)
        for g in range(ng):
            mv = gva == g
            if gate_school:
                ms = is_sch[k]
                pval[mv & (~ms)] = np.clip(fm[k][mv & (~ms)] @ W[g], 0.0, None)
                pval[mv & ms] = np.clip(fm_sch[k][mv & ms] @ Ws[g], 0.0, None)
            else:
                pval[mv] = np.clip(fm[k][mv] @ W[g], 0.0, None)
        pval[z_masks[k]] = 0.0
        oofs.append(pval)
        scores.append(compute_rmsle(y_sales[k], np.expm1(pval)))
        w_means.append(W.mean(axis=0))

    return {
        "pool": pool_names,
        "sch_pool": sch_pool_names,
        "ng": ng,
        "lam_v6": lam_v6,
        "lam_g": lam_g,
        "lam_sm": lam_sm,
        "gate_school": gate_school,
        "folds": scores,
        "mean_3f": float(np.mean(scores[:3])),
        "mean_5f": float(np.mean(scores)),
        "std_5f": float(np.std(scores)),
        "mean_w": np.mean(w_means, axis=0),
        "oofs": oofs,
    }


def _test_file_for(pillar: str) -> Path:
    if pillar == "P14b_LGB_Glob_Rec_14" and (TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy").exists():
        return TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy"
    return TEST_DIR / f"{pillar}.npy"


def main():
    t_all = time.time()
    keys_list = ensure_canonical_fold_keys("data")
    step_train_p24_cv(keys_list)

    all_sniper_cols = V6_8 + [
        "P19_XGB_GPU_Glob_Rec_14",
        "P23_XGB_GPU_Lossguide_3WPool_14",
        "P24_Rec_Recent_2016Plus",
    ]
    fm_all = {n: [np.load(OOF_DIR / f"{n}_f{fi}.npy").astype(np.float64) for fi in range(1, 6)] for n in all_sniper_cols}
    y_logs = [k["log_sales"].to_numpy(dtype=np.float64) for k in keys_list]
    y_sales = [k["sales"].to_numpy(dtype=np.float64) for k in keys_list]
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])

    print("\n=== V9 SNIPER CANDIDATE PILLAR 5-FOLD CV SUMMARY ===")
    for n in ["P19_XGB_GPU_Glob_Rec_14", "P14b_LGB_Glob_Rec_14", "P23_XGB_GPU_Lossguide_3WPool_14", "P24_Rec_Recent_2016Plus"]:
        sc = [compute_rmsle(y_sales[k], np.expm1(fm_all[n][k])) for k in range(5)]
        print(f"  {n:<32s} | F1={sc[0]:.5f} | 3F={np.mean(sc[:3]):.5f} | 5F={np.mean(sc):.5f} | folds={[round(x,5) for x in sc]}")

    z_masks, h_days, is_sch = [], [], []
    for k in range(5):
        vs_dt = pd.Timestamp(FOLDS[k][0])
        cut_dt = vs_dt - pd.Timedelta(days=90)
        tr_sub = raw_train[(raw_train["date"] < vs_dt) & (raw_train["date"] >= cut_dt)]
        ssum = tr_sub.groupby(["store_nbr", "family"])["sales"].sum()
        z_keys = set(ssum[ssum <= 1e-6].index)
        kdf = keys_list[k]
        z_masks.append(
            np.array(
                [((int(st), str(fam)) in z_keys) and (str(fam) != "SCHOOL AND OFFICE SUPPLIES")
                 for st, fam in zip(kdf["store_nbr"], kdf["family"])]
            )
        )
        h_days.append(((pd.to_datetime(kdf["date"]) - vs_dt).dt.days + 1).to_numpy())
        is_sch.append((kdf["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy())

    # Part B: V6-Anchored LOFO Grid Search
    p19 = ["P19_XGB_GPU_Glob_Rec_14"]
    p23 = ["P23_XGB_GPU_Lossguide_3WPool_14"]
    p24 = ["P24_Rec_Recent_2016Plus"]
    pool_specs = [
        ("V9_P19", V6_8 + p19, V6_8 + p19, False),
        ("V9_P19_P23", V6_8 + p19 + p23, V6_8 + p19 + p23, False),
        ("V9_P19_P24_GS", V6_8 + p19 + p24, V6_8 + p19, True),
        ("V9_P19_P24_NoGS", V6_8 + p19 + p24, V6_8 + p19 + p24, False),
        ("V9_P19_P23_P24_GS", V6_8 + p19 + p23 + p24, V6_8 + p19 + p23, True),
        ("V9_P19_P23_P24_NoGS", V6_8 + p19 + p23 + p24, V6_8 + p19 + p23 + p24, False),
    ]

    print("\n" + "=" * 105)
    print(f"V9 SNIPER V6-ANCHORED LOFO SEARCH (Dual Gate: 5F < {V6_REF_5F:.7f} AND F1 < {V6_REF_F1:.7f})")
    print("=" * 105)
    cands = []
    for plbl, pool, sp_pool, gs in pool_specs:
        for ng in (3, 4):
            for lv6 in (0.002, 0.005, 0.012, 0.025):
                res = eval_v9_lofo(pool, sp_pool, fm_all, y_logs, y_sales, h_days, is_sch, z_masks, ng, lv6, 0.001, 0.001, gs)
                dual = (res["mean_5f"] < V6_REF_5F - 1e-6) and (res["folds"][0] < V6_REF_F1 - 1e-6)
                extra_w = {pool[i]: round(float(res["mean_w"][i]), 3) for i in range(8, len(pool))}
                lbl = f"{plbl}_{ng}g_lv6_{lv6}"
                cands.append((lbl, dual, res))
                print(
                    f"  {lbl:<32s} | F1={res['folds'][0]:.6f} | 3F={res['mean_3f']:.5f} | 5F={res['mean_5f']:.7f} | "
                    f"extra={extra_w} {'[DUAL-GATE PASS]' if dual else ''}",
                    flush=True,
                )

    passing = [(l, r) for l, ok, r in cands if ok]
    if not passing:
        print("\n[DUAL-GATE FAILED] No V9 candidate beat V6 on BOTH 5F (<0.373671) and F1 (<0.376620). Skipping export.")
        return

    # Select lowest 5F among Dual-Gate winners (tie-break lowest F1)
    best_lbl, best_res = min(passing, key=lambda lr: (lr[1]["mean_5f"], lr[1]["folds"][0]))
    print("\n" + "=" * 105)
    print(
        f"V9 SNIPER WINNER: {best_lbl} | F1={best_res['folds'][0]:.6f} (vs V6 {V6_REF_F1:.6f}) | "
        f"3F={best_res['mean_3f']:.5f} | 5F={best_res['mean_5f']:.7f} (delta vs V6 = {best_res['mean_5f'] - V6_REF_5F:+.7f})"
    )
    print("=" * 105)

    # Fit final 5-fold weights and prune tiny weights (< 0.003)
    pool = best_res["pool"]
    sch_pool = best_res["sch_pool"]
    ng = best_res["ng"]
    X_all = np.vstack([np.column_stack([fm_all[n][k] for n in pool]) for k in range(5)])
    X_sch = np.vstack([np.column_stack([fm_all[n][k] for n in sch_pool]) for k in range(5)])
    X_v6 = np.vstack([np.column_stack([fm_all[n][k] for n in V6_8]) for k in range(5)])
    y_all = np.concatenate(y_logs)
    g_all = _group_ids(np.concatenate(h_days), ng)
    sch_all = np.concatenate(is_sch)
    m_fit = (~sch_all) if best_res["gate_school"] else np.ones(len(y_all), dtype=bool)

    W_fin = fit_v6_anchored_groups(X_all[m_fit], X_v6[m_fit], y_all[m_fit], g_all[m_fit], ng, best_res["lam_v6"], best_res["lam_g"], best_res["lam_sm"])
    Ws_fin = fit_v6_anchored_groups(X_sch, X_v6, y_all, g_all, ng, best_res["lam_v6"], best_res["lam_g"], best_res["lam_sm"])
    g_labels = ["D1_2", "D3_7", "D8_14", "D15_16"] if ng == 4 else ["W1_d1_7", "W2_d8_14", "W3_d15_16"]

    max_w = {n: float(np.max(W_fin[:, i])) for i, n in enumerate(pool)}
    for i, n in enumerate(sch_pool):
        max_w[n] = max(max_w.get(n, 0.0), float(np.max(Ws_fin[:, i])))
    active = [n for n in pool if max_w[n] >= 0.003]
    active_sch = [n for n in sch_pool if n in active]

    def _norm(names_full, w_row, keep_names):
        d = {n: float(w_row[i]) for i, n in enumerate(names_full) if n in keep_names}
        s = sum(d.values())
        return {n: (v / s if s > 0 else 1.0 / len(keep_names)) for n, v in d.items()}

    gw_dict = {gl: _norm(pool, W_fin[gi], active) for gi, gl in enumerate(g_labels)}
    sw_dict = {gl: _norm(sch_pool, Ws_fin[gi], active_sch) for gi, gl in enumerate(g_labels)}

    w_df = pd.DataFrame({gl: [gw_dict[gl][p] for p in active] for gl in g_labels}, index=active)
    w_df["mean"] = w_df.mean(axis=1)
    print(f"\n=== V9 Active Pillars ({len(active)}) ===")
    print(w_df.sort_values("mean", ascending=False).round(4).to_string())

    v9_cfg = {
        "winner_label": best_lbl,
        "dual_gate_passed": True,
        "pillars": pool,
        "active_pillars": active,
        "active_school_pillars": active_sch,
        "n_groups": ng,
        "group_labels": g_labels,
        "lam_v6": best_res["lam_v6"],
        "lam_g": best_res["lam_g"],
        "lam_sm": best_res["lam_sm"],
        "gate_school": best_res["gate_school"],
        "zero_rule": "zero_90d_excl_school",
        "lofo_folds": best_res["folds"],
        "lofo_mean_3f": best_res["mean_3f"],
        "lofo_mean_5f": best_res["mean_5f"],
        "lofo_std_5f": best_res["std_5f"],
        "v6_ref_5f": V6_REF_5F,
        "v6_ref_f1": V6_REF_F1,
        "group_weights": gw_dict,
        "school_fallback_weights": sw_dict,
    }
    with open(WORK_DIR / "ensemble_config_v9.json", "w", encoding="utf-8") as f:
        json.dump(v9_cfg, f, indent=2)
    np.save(WORK_DIR / "oof_ensemble_v9.npy", np.concatenate(best_res["oofs"]).astype(np.float32))

    # Part C: Full-Data Inference ONLY for active pillars missing from work_v6/test/
    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    raw_test["store_nbr"] = raw_test["store_nbr"].astype(np.int32)
    raw_test["family"] = raw_test["family"].astype(str)
    test_keys = raw_test[["id", "date", "store_nbr", "family"]].copy()

    missing = [p for p in active if not _test_file_for(p).exists()]
    print(f"\n>>> [V9 TEST INFERENCE] Active={len(active)} | Cached={len(active) - len(missing)} | Missing={missing}", flush=True)
    if missing:
        panel_tf = build_base_panel_v4("data", promo_mode="test_fix")
        cc = panel_tf["cat_cols"]
        if "P24_Rec_Recent_2016Plus" in missing:
            t0 = time.time()
            tr_24, _, _, _ = extract_horizon_features_v4(
                panel_tf, horizon=1, start_date="2016-06-01", end_date="2017-08-15", val_end_date="2017-08-15"
            )
            tr_24 = tr_24.iloc[build_clean_train_mask(tr_24)]
            pred_fn, mdls = fit_p24_recent_rec_models(tr_24, cc, [2401, 3401], [2402, 3402], halflife=90.0)
            p_rec, te_keys = run_honest_recursive_rollout(panel_tf, "2017-08-16", "2017-08-31", G_CORE_V4, pred_fn)
            align_and_save_test("P24_Rec_Recent_2016Plus", te_keys, p_rec, test_keys)
            del tr_24, pred_fn, mdls
            gc.collect()
            print(f"  Full-data P24 done in {time.time() - t0:.1f}s", flush=True)

        if "P23_XGB_GPU_Lossguide_3WPool_14" in missing:
            t0 = time.time()
            fc_23 = G_CORE_V4 + ["horizon", "sf_yoy_364", "cf_orig_dow", "yoy_lag_728", "anchor_deseas"]
            keep_cols = list(dict.fromkeys(fc_23 + ["date", "sales", "log_sales"]))
            te_exact, _ = extract_eval_exact_horizon(panel_tf, "2017-08-16", "2017-08-31", val_end_date="2017-08-31")
            te_exact["d_off"] = (te_exact["date"] - pd.Timestamp("2017-08-16")).dt.days + 1
            res_df, res_pr = [], []
            for train_hs, eval_ds, use_stride2 in [([1,3,5,7], list(range(1,8)), True), ([8,10,12,14], list(range(8,15)), True), ([15,16], [15,16], False)]:
                parts = []
                for hv in train_hs:
                    th, _, _, _ = extract_horizon_features_v4(panel_tf, horizon=hv, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15")
                    cm = build_clean_train_mask(th)
                    if use_stride2:
                        d_ord = (th["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
                        cm &= ((d_ord + hv) % 2 == 0)
                    parts.append(th.iloc[cm][keep_cols])
                    del th
                tr_p = pd.concat(parts, ignore_index=True)
                del parts
                gc.collect()
                cat_dtypes = {c: tr_p[c].dtype for c in cc if c in fc_23}
                te_sub = te_exact[te_exact["d_off"].isin(eval_ds)].copy()
                for c, dt in cat_dtypes.items():
                    te_sub[c] = te_sub[c].astype(dt)
                p = fit_predict_xgb_hurdle(
                    tr_p, te_sub, fc_23, 170.0, 2301, 550, 1000,
                    {"learning_rate": 0.045, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 79},
                    {"learning_rate": 0.035, "grow_policy": "lossguide", "max_depth": 12, "max_leaves": 111},
                )
                res_df.append(te_sub[["date", "store_nbr", "family"]])
                res_pr.append(p)
                del tr_p
                gc.collect()
            align_and_save_test("P23_XGB_GPU_Lossguide_3WPool_14", pd.concat(res_df, ignore_index=True), np.concatenate(res_pr), test_keys)
            print(f"  Full-data P23 done in {time.time() - t0:.1f}s", flush=True)

        del panel_tf
        gc.collect()

    # Assemble & Export submissions/submission_v9_sniper.csv
    test_cols = {p: np.load(_test_file_for(p)).astype(np.float64) for p in active}
    X_test = np.column_stack([test_cols[p] for p in active])
    X_sch_test = np.column_stack([test_cols[p] for p in active_sch])
    d_test = ((test_keys["date"] - pd.Timestamp("2017-08-16")).dt.days + 1).to_numpy()
    g_test = _group_ids(d_test, ng)
    sch_test = (test_keys["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()

    pred_log = np.zeros(len(test_keys), dtype=np.float64)
    for gi, gl in enumerate(g_labels):
        mv = g_test == gi
        w = np.array([gw_dict[gl][p] for p in active], dtype=np.float64)
        w = w / w.sum()
        if best_res["gate_school"]:
            ws = np.array([sw_dict[gl][p] for p in active_sch], dtype=np.float64)
            ws = ws / ws.sum()
            pred_log[mv & (~sch_test)] = np.clip(X_test[mv & (~sch_test)] @ w, 0.0, None)
            pred_log[mv & sch_test] = np.clip(X_sch_test[mv & sch_test] @ ws, 0.0, None)
        else:
            pred_log[mv] = np.clip(X_test[mv] @ w, 0.0, None)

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

    out_path = Path("submissions/submission_v9_sniper.csv")
    pd.DataFrame({"id": test_keys["id"].to_numpy(dtype=np.int64), "sales": sales_pred}).to_csv(out_path, index=False)
    print(f"[EXPORTED V9] {out_path} ({len(sales_pred)} rows, total_sales={sales_pred.sum():,.2f}, zeroed={int(z_mask.sum())})")
    print(f"[DONE V9 SNIPER] Total elapsed: {time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
