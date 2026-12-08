"""
Stage-0 Fast Verification Gate for V10 Breakthrough
=====================================================
Tests on F1_Aug17 (2017-07-31..08-15), F2_Jul17 (2017-07-15..07-30), and FS_Aug16 (2016-08-16..08-31):
  Gate A: G0 (G_CORE_V4 + exp_decay(190)) vs G1 (G_CORE_V4 + Seasonal) vs G2 (G_CORE_V4 + 12 Surgical + Seasonal)
  Gate B: Stage-1 Smooth Ridge + Stage-2 XGBoost CUDA Hurdle-Residual (and inspect Aug 16-31 SCHOOL!)
  Gate C: LightGBM Piecewise Linear Trees (linear_tree=True)
  Gate D: Fixed TabResNetMH (bounded 3*tanh residual + cross-series context)
"""

import gc
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cv_utils_v6 import G_CORE_V4, exp_decay, patch_boundary_promo_leads
from src.features_v4 import build_base_panel_v4, build_clean_train_mask, extract_horizon_features_v4

TEST_FOLDS = [
    ("F1_Aug17", "2017-07-31", "2017-08-15"),
    ("F2_Jul17", "2017-07-15", "2017-07-30"),
    ("FS_Aug16", "2016-08-16", "2016-08-31"),
]

SIERRA_STATES = {
    "Pichincha", "Cotopaxi", "Tungurahua", "Imbabura", "Chimborazo",
    "Pastaza", "Morona Santiago", "Bolivar", "Azuay", "Loja",
}

SURGICAL_14 = [
    "same_dom_lag_1", "same_dom_lag_2",
    "promo_z_time28", "promo_lag_364", "promo_diff_yoy364", "promo_diff_kdow",
    "kdow_was_nat_hol", "kdow_was_payday",
    "store_yoy_growth_28", "fam_yoy_growth_28",
    "zero_ratio_365", "poisson_p0_14",
    "sierra_school_jul15", "school_days_to_sep1",
]


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.clip(y_pred, 0.0, None) - y_true) ** 2)))


def seasonal_exp_decay(dates: pd.Series, target_doy: int, hl: float = 240.0, alpha: float = 2.0, xmas_down: float = 0.4) -> np.ndarray:
    d_ago = (dates.max() - dates).dt.days.to_numpy(dtype=np.float32)
    w = np.exp(-np.log(2.0) * d_ago / float(hl))
    if alpha > 0.0:
        doy = dates.dt.dayofyear.to_numpy(dtype=np.float32)
        c_sim = np.maximum(0.0, np.cos(2.0 * np.pi * (doy - float(target_doy)) / 365.25))
        w = w * (1.0 + float(alpha) * (c_sim ** 2))
    if xmas_down < 1.0:
        m = dates.dt.month.to_numpy()
        d = dates.dt.day.to_numpy()
        is_xmas = ((m == 12) & (d >= 18)) | ((m == 1) & (d <= 5))
        w = np.where(is_xmas, w * float(xmas_down), w)
    return w.astype(np.float32)


def attach_surgical_14(df: pd.DataFrame, panel: Dict, h: int = 16, start_date: str = "2014-05-01", end_date: str = "2017-08-31") -> pd.DataFrame:
    """Computes strictly causal 14 surgical features onto extracted df matching date range."""
    df_g = panel["df_grid"]
    n_s, n_d = panel["n_series"], panel["n_dates"]
    all_dates = pd.DatetimeIndex(panel["all_dates"])
    d_to_i = {d: i for i, d in enumerate(all_dates)}
    k_dow = ((h - 1) // 7 + 1) * 7

    mat_log = panel["mat_log"]
    ml_arr = mat_log.to_numpy(dtype=np.float32)
    mat_sales = np.expm1(ml_arr)
    mat_sales[np.isnan(ml_arr)] = np.nan
    promo_mat = panel["promo_mat"].to_numpy(dtype=np.float32)
    P_log = np.log1p(promo_mat)
    p_df = pd.DataFrame(P_log)

    nat_hol_mat = df_g["is_true_nat_holiday"].to_numpy(dtype=np.float32).reshape(n_s, n_d).T
    pay_mat = df_g["is_payday"].to_numpy(dtype=np.float32).reshape(n_s, n_d).T

    d_mask = (all_dates >= pd.Timestamp(start_date)) & (all_dates <= pd.Timestamp(end_date))
    # Map rows via (store_nbr, family, date) or fast boolean mask aligned with extract_horizon_features_v4
    grid_d_mask = np.tile(d_mask, n_s)
    keep_mask = grid_d_mask & (~panel["s52_dummy"]).to_numpy()
    # Check alignment when filtering df (extract_horizon_features_v4 returns 2014-05-01..2017-08-31 split)
    sub_mask = keep_mask[grid_d_mask]

    def _f(arr_2d: np.ndarray) -> np.ndarray:
        a = arr_2d[d_mask].T.reshape(-1)
        return a if sub_mask.all() else a[sub_mask]

    # Exact alignment to df length:
    # 1, 2: same_dom_lag_1, same_dom_lag_2
    dom1_idx = np.array([d_to_i.get(d - pd.DateOffset(months=1), 0) for d in all_dates])
    dom2_idx = np.array([d_to_i.get(d - pd.DateOffset(months=2), 0) for d in all_dates])
    sd1 = ml_arr[dom1_idx, :]; sd1[:35, :] = np.nan
    sd2 = ml_arr[dom2_idx, :]; sd2[:70, :] = np.nan

    # 3, 4, 5: promo z/yoy/kdow
    pm28 = p_df.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)
    ps28 = p_df.rolling(28, min_periods=1).std().fillna(0.0).to_numpy(dtype=np.float32)
    p_z28 = (P_log - pm28) / (ps28 + 0.1)
    p_yoy = p_df.shift(364).fillna(0.0).to_numpy(dtype=np.float32)
    p_dyoy = P_log - p_yoy
    p_dkdow = P_log - p_df.shift(k_dow).fillna(0.0).to_numpy(dtype=np.float32)

    # 6, 7: kdow lag contamination
    kh_hol = pd.DataFrame(nat_hol_mat).shift(k_dow).fillna(0.0).to_numpy(dtype=np.float32)
    kh_pay = pd.DataFrame(pay_mat).shift(k_dow).fillna(0.0).to_numpy(dtype=np.float32)

    # 8, 9: Store & Family YoY growth
    grid0 = df_g.iloc[0:len(df_g):n_d]
    st_ids = grid0["store_nbr"].astype(int).to_numpy()
    fam_ids = grid0["family"].astype(str).to_numpy()
    st_yoy = np.zeros((n_d, n_s), dtype=np.float32)
    fam_yoy = np.zeros((n_d, n_s), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for st in np.unique(st_ids):
            m = st_ids == st
            sd = pd.Series(np.nanmean(ml_arr[:, m], axis=1)).rolling(28, min_periods=7).mean()
            st_yoy[:, m] = (sd - sd.shift(364)).to_numpy(dtype=np.float32)[:, None]
        for fm in np.unique(fam_ids):
            m = fam_ids == fm
            fd = pd.Series(np.nanmean(ml_arr[:, m], axis=1)).rolling(28, min_periods=7).mean()
            fam_yoy[:, m] = (fd - fd.shift(364)).to_numpy(dtype=np.float32)[:, None]
    st_yoy_h = pd.DataFrame(st_yoy).shift(h).to_numpy(dtype=np.float32)
    fam_yoy_h = pd.DataFrame(fam_yoy).shift(h).to_numpy(dtype=np.float32)

    # 10, 11: zero_ratio_365, poisson_p0_14
    iz_df = pd.DataFrame(np.where(np.isnan(mat_sales), np.nan, (mat_sales == 0).astype(np.float32)))
    zr365_h = iz_df.rolling(365, min_periods=30).mean().shift(h).to_numpy(dtype=np.float32)
    p0_14_h = np.exp(-pd.DataFrame(mat_sales).rolling(14, min_periods=1).mean().fillna(0.0).shift(h).to_numpy(dtype=np.float32))

    # Assign onto df (note df rows are sorted by store, family, date just like keep_mask)
    df["same_dom_lag_1"] = _f(sd1)
    df["same_dom_lag_2"] = _f(sd2)
    df["promo_z_time28"] = _f(p_z28)
    df["promo_lag_364"] = _f(p_yoy)
    df["promo_diff_yoy364"] = _f(p_dyoy)
    df["promo_diff_kdow"] = _f(p_dkdow)
    df["kdow_was_nat_hol"] = _f(kh_hol)
    df["kdow_was_payday"] = _f(kh_pay)
    df["store_yoy_growth_28"] = _f(st_yoy_h)
    df["fam_yoy_growth_28"] = _f(fam_yoy_h)
    df["zero_ratio_365"] = _f(zr365_h)
    df["poisson_p0_14"] = _f(p0_14_h)

    is_sch_s = (df["family"].astype(str) == "SCHOOL AND OFFICE SUPPLIES") & df["state"].astype(str).isin(SIERRA_STATES)
    df["sierra_school_jul15"] = (is_sch_s & (df["dayofyear"] >= 196) & (df["dayofyear"] <= 275)).astype(np.int8)
    df["school_days_to_sep1"] = np.where(is_sch_s, np.clip(df["dayofyear"] - 244, -60, 60), -99).astype(np.float32)
    return df


def build_ridge_design(df: pd.DataFrame, fam_cats: List[str], type_cats: List[str]) -> np.ndarray:
    """Builds smooth extrapolatable linear design matrix for Stage-1 Ridge."""
    num_cols = [
        "orig_ewm_015", "orig_rmean_14", "orig_rmean_28", "orig_dow_ewm_4",
        "yoy_dow_mean_3", "yoy_growth_28", "yoy_adjusted_anchor",
        "log1p_promo", "promo_diff_yoy364",
        "is_payday", "is_post_payday_1_3", "is_true_nat_holiday", "is_local_holiday",
        "sierra_school_jul15", "school_days_to_sep1",
        "fourier_sin_7_1", "fourier_cos_7_1", "fourier_sin_7_2", "fourier_cos_7_2",
        "fourier_sin_365_1", "fourier_cos_365_1", "fourier_sin_365_2", "fourier_cos_365_2",
    ]
    X_num = np.nan_to_num(df[num_cols].to_numpy(dtype=np.float32), nan=0.0)
    # Center doy relative to 244 inside school_days_to_sep1 to avoid -99 skewing Ridge
    s_idx = num_cols.index("school_days_to_sep1")
    is_sch_s = df["sierra_school_jul15"].to_numpy(dtype=np.float32)
    X_num[:, s_idx] = np.where(is_sch_s > 0.5, (df["dayofyear"].to_numpy(dtype=np.float32) - 210.0) / 30.0, 0.0)
    sch_x_p = is_sch_s * df["log1p_promo"].to_numpy(dtype=np.float32)

    fam_s = pd.Categorical(df["family"].astype(str), categories=fam_cats).codes
    typ_s = pd.Categorical(df["type"].astype(str), categories=type_cats).codes
    dow_s = df["dayofweek"].to_numpy(dtype=np.int32)

    F_oh = np.eye(len(fam_cats), dtype=np.float32)[fam_s]
    T_oh = np.eye(len(type_cats), dtype=np.float32)[typ_s]
    D_oh = np.eye(7, dtype=np.float32)[dow_s]

    # Interactions: family x log1p_promo & family x is_payday
    lp = df["log1p_promo"].to_numpy(dtype=np.float32)[:, None]
    pd_f = df["is_payday"].to_numpy(dtype=np.float32)[:, None]
    F_promo = F_oh * lp
    F_pay = F_oh * pd_f

    return np.hstack([X_num, sch_x_p[:, None], F_oh, T_oh, D_oh, F_promo, F_pay]).astype(np.float32)


def fit_predict_stage1_ridge(tr_df: pd.DataFrame, va_df: pd.DataFrame, w_tr: np.ndarray, alpha: float = 150.0) -> Tuple[np.ndarray, np.ndarray]:
    fam_cats = sorted(tr_df["family"].astype(str).unique().tolist())
    type_cats = sorted(tr_df["type"].astype(str).unique().tolist())
    X_tr = build_ridge_design(tr_df, fam_cats, type_cats)
    X_va = build_ridge_design(va_df, fam_cats, type_cats)
    y_tr = tr_df["log_sales"].to_numpy(dtype=np.float32)
    reg = Ridge(alpha=alpha, solver="lsqr")
    reg.fit(X_tr, y_tr, sample_weight=w_tr)
    p_tr = np.clip(reg.predict(X_tr), 0.0, None).astype(np.float32)
    p_va = np.clip(reg.predict(X_va), 0.0, None).astype(np.float32)
    return p_tr, p_va


def run_xgb_hurdle(tr_df, va_df, cols, w, mode="hurdle", r_tr=None, r_va=None, seed=42):
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    p_base = {
        "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
        "subsample": 0.80, "colsample_bytree": 0.60, "min_child_weight": 50,
        "reg_alpha": 1.0, "reg_lambda": 10.0, "max_bin": 256, "seed": seed, "verbosity": 0,
    }
    d_va = xgb.DMatrix(va_df[cols], enable_categorical=True)
    dc = xgb.QuantileDMatrix(tr_df[cols], label=yb, weight=w, enable_categorical=True, max_bin=256)
    mc = xgb.train(dict(p_base, objective="binary:logistic", max_depth=6, learning_rate=0.05), dc, num_boost_round=320)
    p_pos = mc.predict(d_va).astype(np.float64)
    del dc, mc

    y_tr = tr_df["log_sales"].to_numpy(dtype=np.float32)
    y_target = y_tr if mode == "hurdle" else (y_tr - r_tr)
    dr = xgb.QuantileDMatrix(tr_df.iloc[pm][cols], label=y_target[pm], weight=w[pm], enable_categorical=True, max_bin=256)
    mr = xgb.train(dict(p_base, objective="reg:squarederror", max_depth=8, learning_rate=0.045, seed=seed + 100), dr, num_boost_round=650)
    pred_reg = mr.predict(d_va).astype(np.float64)
    del dr, mr, d_va
    gc.collect()

    if mode == "hurdle":
        return p_pos * np.clip(pred_reg, 0.0, None)
    return p_pos * np.clip(r_va + pred_reg, 0.0, None)


def main():
    t0 = time.time()
    print("=== V10 STAGE-0 FAST VERIFICATION GATE ===", flush=True)
    panel = build_base_panel_v4("data", promo_mode="test_fix")

    tr_all, te_all, fc_v4, cat_cols = extract_horizon_features_v4(
        panel, horizon=16, start_date="2014-05-01", end_date="2017-08-31", val_end_date="2017-08-31", drop_store52_dummy=True
    )
    all_df = pd.concat([tr_all, te_all], ignore_index=True)
    del tr_all, te_all; gc.collect()
    all_df = attach_surgical_14(all_df, panel, h=16, start_date="2014-05-01", end_date="2017-08-31")
    for c in cat_cols:
        all_df[c] = all_df[c].astype("category")

    tr_part = all_df[all_df["date"] <= "2017-08-15"].copy()
    te_part = all_df[all_df["date"] >= "2017-08-16"].copy()
    del all_df; gc.collect()
    clean_mask = build_clean_train_mask(tr_part)

    v4_cols = [c for c in G_CORE_V4 if c in fc_v4]
    v5_cols = v4_cols + SURGICAL_14
    print(f"Panel & h=16 ready in {time.time()-t0:.1f}s | v4={len(v4_cols)}, v5={len(v5_cols)}", flush=True)

    # Pre-slice TEST_FOLDS once
    folds = {}
    for fname, vs, ve in TEST_FOLDS:
        vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
        tr_m = (tr_part["date"] < vs_dt) & clean_mask
        va_m = (tr_part["date"] >= vs_dt) & (tr_part["date"] <= ve_dt)
        if fname == "FS_Aug16":
            va_m = va_m & (tr_part["is_store_open_day"] == 1)
        va_f = tr_part.loc[va_m].copy()
        patch_boundary_promo_leads(va_f, panel, ve)
        folds[fname] = (tr_part.loc[tr_m], va_f, va_f["log_sales"].to_numpy(dtype=np.float32), (vs_dt + pd.Timedelta(days=8)).dayofyear)

    def _run_suite(label, cols, seasonal=True, mode="hurdle"):
        t1 = time.time()
        sc, pr = {}, {}
        for fname, _, _ in TEST_FOLDS:
            tr_f, va_f, y_va, tdoy = folds[fname]
            w = seasonal_exp_decay(tr_f["date"], tdoy, hl=240.0, alpha=2.0, xmas_down=0.4) if seasonal else exp_decay(tr_f["date"], 190.0)
            if mode == "ridge_hurdle":
                r_tr, r_va = fit_predict_stage1_ridge(tr_f, va_f, w, alpha=150.0)
                p = run_xgb_hurdle(tr_f, va_f, cols, w, mode="ridge_hurdle", r_tr=r_tr, r_va=r_va)
            else:
                p = run_xgb_hurdle(tr_f, va_f, cols, w, mode="hurdle")
            sc[fname] = rmsle(y_va, p)
            pr[fname] = (y_va, p)
        m3 = np.mean(list(sc.values()))
        print(f"  {label:38s} | F1={sc['F1_Aug17']:.5f} | F2={sc['F2_Jul17']:.5f} | FS16={sc['FS_Aug16']:.5f} | Mean={m3:.5f} ({time.time()-t1:.0f}s)", flush=True)
        return sc, pr

    print("\n--- GATE A: Features & Seasonal Weighting (XGB CUDA h=16) ---", flush=True)
    sc_g0, pr_g0 = _run_suite("G0: V4 + ExpDecay(190)", v4_cols, seasonal=False)
    sc_g1, pr_g1 = _run_suite("G1: V4 + Seasonal(240, a=2.0)", v4_cols, seasonal=True)
    sc_g2, pr_g2 = _run_suite("G2: V4+14Surg + Seasonal(240, a=2.0)", v5_cols, seasonal=True)

    g2_wins = (np.mean(list(sc_g2.values())) < np.mean(list(sc_g1.values()))) and (sc_g2["F1_Aug17"] <= sc_g1["F1_Aug17"] + 0.0002)
    best_cols = v5_cols if g2_wins else v4_cols
    best_pr = pr_g2 if g2_wins else pr_g1
    best_sc = sc_g2 if g2_wins else sc_g1
    print(f"==> GATE A WINNER: {'G2 (V4+14 Surgical)' if g2_wins else 'G1 (Pure V4)'}", flush=True)

    print("\n--- GATE B: Stage-1 Smooth Ridge + Stage-2 XGB Hurdle-Residual ---", flush=True)
    sc_rb, pr_rb = _run_suite("RB: Ridge + XGB HurdleResid", best_cols, seasonal=True, mode="ridge_hurdle")
    # Blend check 50/50 G_best + RB
    rb_bl = {k: rmsle(best_pr[k][0], 0.6 * best_pr[k][1] + 0.4 * pr_rb[k][1]) for k in best_pr}
    print(f"  Blend 60% Best + 40% RidgeHurdle       | F1={rb_bl['F1_Aug17']:.5f} | F2={rb_bl['F2_Jul17']:.5f} | FS16={rb_bl['FS_Aug16']:.5f} | Mean={np.mean(list(rb_bl.values())):.5f}", flush=True)
    gate_b_pass = np.mean(list(rb_bl.values())) < np.mean(list(best_sc.values())) and rb_bl["F1_Aug17"] <= best_sc["F1_Aug17"] + 0.0001
    print(f"==> GATE B PASS: {gate_b_pass}", flush=True)

    # Check Test 2017-08-16..31 Quito/Ambato SCHOOL predictions between G1/G2 and RidgeHurdle!
    if True:
        tr_full = tr_part.loc[clean_mask]
        tdoy_te = pd.Timestamp("2017-08-24").dayofyear
        w_full = seasonal_exp_decay(tr_full["date"], tdoy_te, hl=240.0, alpha=2.0, xmas_down=0.4)
        te_f = te_part.copy()
        patch_boundary_promo_leads(te_f, panel, "2017-08-31")
        r_tr_f, r_te_f = fit_predict_stage1_ridge(tr_full, te_f, w_full, alpha=150.0)
        p_te_tree = run_xgb_hurdle(tr_full, te_f, best_cols, w_full, mode="hurdle")
        p_te_rh = run_xgb_hurdle(tr_full, te_f, best_cols, w_full, mode="ridge_hurdle", r_tr=r_tr_f, r_va=r_te_f)
        te_f["s_tree"] = np.expm1(p_te_tree)
        te_f["s_rh"] = np.expm1(p_te_rh)
        sch_m = te_f["family"].astype(str) == "SCHOOL AND OFFICE SUPPLIES"
        print(f"  [Test Aug16-31 SCHOOL total/day]: PureTree={te_f.loc[sch_m].groupby('date')['s_tree'].sum().mean():.1f}/d | RidgeHurdle={te_f.loc[sch_m].groupby('date')['s_rh'].sum().mean():.1f}/d", flush=True)
        top_st = [45, 47, 48, 50]
        for st in top_st:
            m_st = sch_m & (te_f["store_nbr"] == st)
            aug1_15 = tr_full[(tr_full["family"].astype(str) == "SCHOOL AND OFFICE SUPPLIES") & (tr_full["store_nbr"] == st) & (tr_full["date"] >= "2017-08-01")]["sales"].mean()
            print(f"    Store {st}: Aug1-15={aug1_15:.1f}/d | Test Tree={te_f.loc[m_st, 's_tree'].mean():.1f}/d | Test RidgeHurdle={te_f.loc[m_st, 's_rh'].mean():.1f}/d", flush=True)

    print("\n--- GATE C: LightGBM Linear Trees (linear_tree=True) ---", flush=True)
    t_c = time.time()
    cats_c = [c for c in cat_cols if c in best_cols]
    sc_lt, pr_lt = {}, {}
    for fname, _, _ in TEST_FOLDS:
        tr_f, va_f, y_va, tdoy = folds[fname]
        w = seasonal_exp_decay(tr_f["date"], tdoy, hl=240.0, alpha=2.0, xmas_down=0.4)
        # Impute NaNs on numeric cols for linear_tree=True!
        X_tr = tr_f[best_cols].copy()
        X_va = va_f[best_cols].copy()
        num_c = [c for c in best_cols if c not in cats_c]
        meds = X_tr[num_c].median().fillna(0.0)
        X_tr[num_c] = X_tr[num_c].fillna(meds)
        X_va[num_c] = X_va[num_c].fillna(meds)

        yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
        pm = yb > 0.5
        dc = lgb.Dataset(X_tr, label=yb, weight=w, categorical_feature=cats_c, free_raw_data=True)
        dr = lgb.Dataset(X_tr.iloc[pm], label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32), weight=w[pm], categorical_feature=cats_c, free_raw_data=True)
        mc = lgb.train({"objective":"binary","learning_rate":0.05,"num_leaves":63,"max_depth":8,"feature_fraction":0.65,"bagging_fraction":0.8,"bagging_freq":1,"min_data_in_leaf":80,"lambda_l2":5.0,"random_state":42,"verbosity":-1,"n_jobs":16}, dc, num_boost_round=320)
        mr = lgb.train({"objective":"regression","linear_tree":True,"linear_lambda":1.0,"learning_rate":0.04,"num_leaves":63,"max_depth":8,"feature_fraction":0.60,"bagging_fraction":0.8,"bagging_freq":1,"min_data_in_leaf":200,"lambda_l2":10.0,"random_state":1042,"verbosity":-1,"n_jobs":16}, dr, num_boost_round=550)
        p = mc.predict(X_va) * np.clip(mr.predict(X_va), 0.0, None)
        sc_lt[fname] = rmsle(y_va, p)
        pr_lt[fname] = (y_va, p)
        del X_tr, X_va, dc, dr, mc, mr; gc.collect()
    print(f"  LGB LinearTree(63L)                    | F1={sc_lt['F1_Aug17']:.5f} | F2={sc_lt['F2_Jul17']:.5f} | FS16={sc_lt['FS_Aug16']:.5f} | Mean={np.mean(list(sc_lt.values())):.5f} ({time.time()-t_c:.0f}s)", flush=True)
    lt_bl = {k: rmsle(best_pr[k][0], 0.7 * best_pr[k][1] + 0.3 * pr_lt[k][1]) for k in best_pr}
    gate_c_pass = np.mean(list(lt_bl.values())) < np.mean(list(best_sc.values())) and lt_bl["F1_Aug17"] <= best_sc["F1_Aug17"] + 0.0001
    print(f"  Blend 70% Best + 30% LinearTree        | F1={lt_bl['F1_Aug17']:.5f} | F2={lt_bl['F2_Jul17']:.5f} | FS16={lt_bl['FS_Aug16']:.5f} | Mean={np.mean(list(lt_bl.values())):.5f} -> PASS={gate_c_pass}", flush=True)

    print(f"\n=== STAGE-0 COMPLETE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
