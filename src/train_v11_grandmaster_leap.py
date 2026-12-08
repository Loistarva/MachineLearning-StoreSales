"""
Store Sales V11 Grandmaster Leap Pipeline
=========================================
Integrates 4 new verified structural breakthroughs while reusing all 18 V10 cached pillars:
  1. Stage `p35`    : P35_CrossSeries_MultiOut_Ridge (Spatial-Temporal 1,782x16 Multi-Output
                      Ridge with 21d closure-interpolated lags, City/Cluster/Type spatial peers,
                      Top-16 causal SVD macro factors, 7 store-specific DOW EWM anchors, future
                      promos [test_fix on Test], payday, holidays, Sierra/Costa school x promo)
                      + 100x future-sales mutation zero-leakage assertion.
  2. Stage `rec`    : P37_V11Clean_XGB_GPU_Rec_Seas_14 & P38_V11Clean_LGB_LinTree_Rec_Seas_14
                      (Full 33-family recursive models trained on closure-masked/interpolated panel
                       + Store 18/25 YoY 2y recovery + earthquake dampening).
  3. Stage `sparse` : P36a_Sparse18_XGB_4BW_14 & P36b_Sparse18_LGB_LinTree_4BW_14
                      (Dedicated 18-Sparse-Family Hurdle models with surgical intermittent features
                       [days_since_pos, nonzero_rate_14/28/56d, croston_log_ewm, promo_spillover]
                       on HORIZON_BUCKETS_4BW_EXACT, strictly isolated to Sparse18 regime).
  4. Stage `opt`    : 2-Regime x 4-Horizon LOFO Optimization + Strict LOFO Hurdle/Jensen
                      Post-Calibration Gate (accepts calibration iff both 5F & F1 strictly improve
                      over uncalibrated without hurting 3F) + Hard Gate (< 0.373373 5F & <= 0.376284 F1).
  5. Stage `full`   : 2-Seed Full-Data Retraining (promo_mode='test_fix'), Export of
                      submissions/submission_v11_leap.csv, & V11 vs V10 Physics Diff Audit.
"""

import argparse
import gc
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.optimize import minimize

from src.cv_utils_v6 import (
    FOLDS,
    OOF_DIR,
    TEST_DIR,
    WORK_DIR,
    align_and_save_oof,
    ensure_canonical_fold_keys,
    is_pillar_cached,
    log_pillar_summary,
)
from src.features_v2 import STORE_OPENINGS
from src.features_v4 import (
    COSTA_STATES,
    SIERRA_AMAZON_STATES,
    build_base_panel_v4,
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)
from src.features_v5_surgical import G_V10_FEATS
from src.features_v11_closure import (
    SPARSE18_SURGICAL_FEATS,
    add_sparse18_surgical_features,
    build_base_panel_v11,
    seasonal_exp_decay_v11,
)
from src.optimize_ensemble_v10 import HORIZON_GROUPS, _eval_fold_metrics, _solve_simplex_l2, compute_dense_staple_families
from src.train_cv_v6_boost_trees import run_honest_recursive_rollout
from src.train_cv_v10_breakthrough import HORIZON_BUCKETS_4BW_EXACT
from src.train_full_v6_grandmaster import align_and_save_test
from src.validation import compute_rmsle

TMP_V11 = WORK_DIR / "_tmp_v11"
TMP_V11.mkdir(parents=True, exist_ok=True)

P35_NAME = "P35_CrossSeries_MultiOut_Ridge"
P36A_NAME = "P36a_Sparse18_XGB_4BW_14"
P36B_NAME = "P36b_Sparse18_LGB_LinTree_4BW_14"
P37_NAME = "P37_V11Clean_XGB_GPU_Rec_Seas_14"
P38_NAME = "P38_V11Clean_LGB_LinTree_Rec_Seas_14"

V10_REF_5F = 0.3733734825926932
V10_REF_3F = 0.3735159068007181
V10_REF_F1 = 0.3762837069582927


def _load_raw_test_keys() -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    raw_test["store_nbr"] = raw_test["store_nbr"].astype(np.int32)
    raw_test["family"] = raw_test["family"].astype(str)
    return raw_test, raw_test[["id", "date", "store_nbr", "family"]].copy()


def _test_file_for(pillar: str) -> Path:
    if pillar == "P14b_LGB_Glob_Rec_14" and (TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy").exists():
        return TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy"
    return TEST_DIR / f"{pillar}.npy"


# =============================================================================
# STAGE 1: P35_CrossSeries_MultiOut_Ridge (Spatial-Temporal 1,782 x 16)
# =============================================================================
def _build_p35_tensors(
    promo_mode: str = "raw",
    raw_train_override: Optional[pd.DataFrame] = None,
) -> Dict:
    t0 = time.time()
    raw_train = (
        raw_train_override.copy()
        if raw_train_override is not None
        else pd.read_csv("data/train.csv", parse_dates=["date"])
    )
    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"])
    raw_stores = pd.read_csv("data/stores.csv").sort_values("store_nbr").reset_index(drop=True)
    raw_hol = pd.read_csv("data/holidays_events.csv", parse_dates=["date"])

    all_dates = pd.date_range(raw_train["date"].min(), raw_test["date"].max())
    stores = np.sort(raw_train["store_nbr"].unique())
    fams = np.sort(raw_train["family"].unique())
    n_dates, n_stores, n_fams = len(all_dates), len(stores), len(fams)
    n_series = n_stores * n_fams
    train_end_idx = int(np.where(all_dates == raw_train["date"].max())[0][0])

    col_mi = pd.MultiIndex.from_product([stores, fams], names=["store_nbr", "family"])
    tr_piv = raw_train.pivot(index="date", columns=["store_nbr", "family"], values="sales").reindex(index=all_dates)
    tr_piv.columns = pd.MultiIndex.from_tuples(tr_piv.columns, names=["store_nbr", "family"])
    tr_piv = tr_piv.reindex(columns=col_mi)

    if promo_mode == "raw":
        pr_comb = pd.concat([
            raw_train[["date", "store_nbr", "family", "onpromotion"]],
            raw_test[["date", "store_nbr", "family", "onpromotion"]],
        ])
        pr_piv = pr_comb.pivot(index="date", columns=["store_nbr", "family"], values="onpromotion").reindex(
            index=all_dates, columns=col_mi
        ).fillna(0.0)
        promo_mat = np.log1p(pr_piv.to_numpy(dtype=np.float32, copy=True))
    else:
        # Use exact V4 test_fix promo_mat (sorted by store_nbr, family along columns)
        p_v4 = build_base_panel_v4("data", promo_mode=promo_mode)
        promo_mat = np.log1p(p_v4["promo_mat"].to_numpy(dtype=np.float32, copy=True))
        del p_v4

    sales_mat = tr_piv.to_numpy(dtype=np.float32, copy=True)
    sales_mat[: train_end_idx + 1] = np.nan_to_num(sales_mat[: train_end_idx + 1], nan=0.0)
    st_ids = np.array([c[0] for c in col_mi])

    # Precompute daily store sales sums + fixed holidays/openings (causal partial outage evaluated per cutoff!)
    is_jan1 = (all_dates.month == 1) & (all_dates.day == 1)
    is_dec25 = (all_dates.month == 12) & (all_dates.day == 25)
    st_sum_mat = np.zeros((n_dates, n_stores), dtype=np.float32)
    for si, st in enumerate(stores):
        st_sum_mat[:, si] = np.nansum(sales_mat[:, st_ids == st], axis=1)

    cities = raw_stores["city"].to_numpy()
    clusters = raw_stores["cluster"].to_numpy()
    types = raw_stores["type"].to_numpy()
    states = raw_stores["state"].to_numpy()
    W_city = (cities[:, None] == cities[None, :]).astype(np.float32)
    np.fill_diagonal(W_city, 0)
    W_city /= np.maximum(W_city.sum(axis=1, keepdims=True), 1.0)
    W_clus = (clusters[:, None] == clusters[None, :]).astype(np.float32)
    np.fill_diagonal(W_clus, 0)
    W_clus /= np.maximum(W_clus.sum(axis=1, keepdims=True), 1.0)
    W_type = (types[:, None] == types[None, :]).astype(np.float32)
    np.fill_diagonal(W_type, 0)
    W_type /= np.maximum(W_type.sum(axis=1, keepdims=True), 1.0)

    dow = all_dates.dayofweek.to_numpy()
    day = all_dates.day.to_numpy()
    month = all_dates.month.to_numpy()
    dim = all_dates.days_in_month.to_numpy()
    doy = all_dates.dayofyear.to_numpy()
    is_pay = ((day == 15) | (day == dim)).astype(np.float32)
    is_post_pay = np.isin(day, [1, 2, 3, 16, 17, 18]).astype(np.float32)
    act_h = raw_hol[(~raw_hol["transferred"]) & (raw_hol["type"].isin(["Holiday", "Transfer", "Bridge"]))]
    nat_set = set(act_h[act_h["locale"] == "National"]["date"])
    is_nat = np.array([1.0 if d in nat_set else 0.0 for d in all_dates], dtype=np.float32)
    is_nat_eve = np.roll(is_nat, -1)
    is_nat_eve[-1] = 0.0
    date_to_idx = {d: i for i, d in enumerate(all_dates)}
    st_hol = np.zeros((n_dates, n_stores), dtype=np.float32)
    for r in act_h[act_h["locale"] == "Local"].itertuples():
        if r.date in date_to_idx:
            st_hol[date_to_idx[r.date], cities == r.locale_name] = 1.0
    for r in act_h[act_h["locale"] == "Regional"].itertuples():
        if r.date in date_to_idx:
            st_hol[date_to_idx[r.date], states == r.locale_name] = 1.0
    is_eq = ((all_dates >= pd.Timestamp("2016-04-16")) & (all_dates <= pd.Timestamp("2016-05-16"))).astype(np.float32)
    is_sierra_st = np.isin(states, SIERRA_AMAZON_STATES).astype(np.float32)
    is_costa_st = np.isin(states, COSTA_STATES).astype(np.float32)
    sch_mat = (
        (np.isin(month, [8, 9])[:, None] * is_sierra_st[None, :])
        + (np.isin(month, [4, 5])[:, None] * is_costa_st[None, :])
    ).astype(np.float32)

    P3 = promo_mat.reshape(n_dates, n_stores, n_fams)
    P_city = np.einsum("ij,tjf->tif", W_city, P3)
    st_promo_sum = np.log1p(np.expm1(P3).sum(axis=2))
    skey_map = {(int(st), str(f)): (si, fi_) for si, st in enumerate(stores) for fi_, f in enumerate(fams)}

    print(f"[P35 Tensors] Base tensors ready in {time.time() - t0:.2f}s (promo_mode='{promo_mode}')", flush=True)
    return {
        "all_dates": all_dates, "stores": stores, "fams": fams, "st_ids": st_ids,
        "n_dates": n_dates, "n_stores": n_stores, "n_fams": n_fams, "n_series": n_series,
        "train_end_idx": train_end_idx, "sales_mat": sales_mat, "st_sum_mat": st_sum_mat,
        "is_jan1": is_jan1, "is_dec25": is_dec25, "W_city": W_city, "W_clus": W_clus, "W_type": W_type,
        "dow": dow, "doy": doy, "is_pay": is_pay, "is_post_pay": is_post_pay,
        "is_nat": is_nat, "is_nat_eve": is_nat_eve, "st_hol": st_hol, "is_eq": is_eq, "sch_mat": sch_mat,
        "P3": P3, "P_city": P_city, "st_promo_sum": st_promo_sum,
        "date_to_idx": date_to_idx, "skey_map": skey_map,
    }


def _fit_predict_p35_cutoff(T: Dict, t_orig_va: int) -> np.ndarray:
    """
    Strictly causal Cross-Series Spatial-Temporal Multi-Output Ridge for any origin t_orig_va
    predicting dates [t_orig_va + 1 .. t_orig_va + 16] across all 54 stores x 33 families.
    Bags two proven configs: 0.4*(dow_b=10, alpha=120, hl=240) + 0.6*(dow_b=20, alpha=200, hl=210).
    """
    all_dates = T["all_dates"]
    n_dates, n_stores, n_fams, n_series = T["n_dates"], T["n_stores"], T["n_fams"], T["n_series"]
    sales_mat, st_ids, stores, fams = T["sales_mat"], T["st_ids"], T["stores"], T["fams"]
    is_jan1, is_dec25 = T["is_jan1"], T["is_dec25"]

    # Strictly causal closure masking + interpolation computed ONLY up to t_orig_va!
    mat_clean = np.full((n_dates, n_series), np.nan, dtype=np.float32)
    mat_clean[: t_orig_va + 1] = np.log1p(sales_mat[: t_orig_va + 1])
    mat_clean[is_jan1 | is_dec25, :] = np.nan
    store_open_mat = np.ones((n_dates, n_stores), dtype=bool)
    store_open_mat[is_jan1 | is_dec25, :] = False

    for si, st in enumerate(stores):
        scols = st_ids == st
        st_sum = T["st_sum_mat"][:, si]
        pos_hist = st_sum[: t_orig_va + 1]
        pos_nz = pos_hist[pos_hist > 0]
        med = float(np.median(pos_nz)) if len(pos_nz) > 0 else 0.0
        open_dt = pd.Timestamp(STORE_OPENINGS.get(int(st), "2013-01-01"))
        bad = (
            (np.arange(n_dates) <= t_orig_va)
            & ((all_dates < open_dt) | (st_sum <= 1e-3) | (st_sum < 0.15 * med))
        )
        mat_clean[np.ix_(bad, scols)] = np.nan
        store_open_mat[bad, si] = False

    mat_imp = mat_clean.copy()
    for t in range(t_orig_va + 1):
        na_m = np.isnan(mat_imp[t])
        if na_m.any():
            filled = np.full(int(na_m.sum()), np.nan, dtype=np.float32)
            for lag in (7, 14, 21, 28, 1):
                if t - lag >= 0:
                    cand = mat_imp[t - lag, na_m]
                    need = np.isnan(filled)
                    filled[need] = cand[need]
            mat_imp[t, na_m] = np.nan_to_num(filled, nan=0.0)

    # Zero future beyond t_orig_va so no accidental read can leak
    mat_imp[t_orig_va + 1 :] = 0.0

    S3 = mat_imp.reshape(n_dates, n_stores, n_fams)
    O3 = store_open_mat
    st_mean_log = S3.mean(axis=2)

    S_df = pd.DataFrame(mat_imp)
    ewm30 = S_df.ewm(alpha=0.30, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(n_dates, n_stores, n_fams)
    ewm15 = S_df.ewm(alpha=0.15, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(n_dates, n_stores, n_fams)
    ewm05 = S_df.ewm(alpha=0.05, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(n_dates, n_stores, n_fams)
    rm28 = S_df.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(n_dates, n_stores, n_fams)
    Z_ewm = (
        pd.DataFrame((mat_imp <= 1e-6).astype(np.float32))
        .ewm(alpha=0.12, min_periods=1)
        .mean()
        .to_numpy(dtype=np.float32)
        .reshape(n_dates, n_stores, n_fams)
    )

    dow_ewm = np.zeros_like(mat_imp)
    wsum = np.zeros((n_dates, 1), dtype=np.float32)
    for m, wt in enumerate([0.32, 0.24, 0.17, 0.12, 0.07, 0.04, 0.025, 0.015]):
        sh = S_df.shift(7 * m).to_numpy(dtype=np.float32)
        valid = ~np.isnan(sh)
        dow_ewm += np.where(valid, sh * wt, 0.0)
        wsum += wt * (np.arange(n_dates)[:, None] >= 7 * m)
    dow_ewm = (dow_ewm / np.maximum(wsum, 1e-6)).reshape(n_dates, n_stores, n_fams)

    # YoY with causal 2y blend fallback on closures 1y ago
    S_clean_df = pd.DataFrame(mat_clean)

    def _yoy_c(lag1: int, lag2: int) -> np.ndarray:
        v1 = S_df.shift(lag1).to_numpy(dtype=np.float32)
        c1 = S_clean_df.shift(lag1).to_numpy(dtype=np.float32)
        c2 = S_clean_df.shift(lag2).to_numpy(dtype=np.float32)
        need = np.isnan(c1) & (~np.isnan(c2))
        out = np.where(need, 0.5 * np.nan_to_num(v1, nan=c2) + 0.5 * c2, v1)
        return np.nan_to_num(out, nan=0.0).reshape(n_dates, n_stores, n_fams)

    yoy3 = (_yoy_c(357, 721) + _yoy_c(364, 728) + _yoy_c(371, 735)) / 3.0

    S_city = np.einsum("ij,tjf->tif", T["W_city"], S3)
    S_clus = np.einsum("ij,tjf->tif", T["W_clus"], S3)
    S_type = np.einsum("ij,tjf->tif", T["W_type"], S3)
    S_fam_mean = S3.mean(axis=1, keepdims=True)
    St_city_traf = st_mean_log @ T["W_city"].T

    t_start = T["date_to_idx"][pd.Timestamp("2014-06-01")]
    t_end_tr = t_orig_va - 16
    tr_origs = np.arange(t_start, t_end_tr + 1)
    valid_o = np.ones(len(tr_origs), dtype=bool)
    for h in range(1, 17):
        valid_o &= (~is_jan1[tr_origs + h]) & (~is_dec25[tr_origs + h])
    tr_origs = tr_origs[valid_o]
    T_tr = len(tr_origs)

    M_hist = mat_imp[t_start : t_orig_va + 1] - ewm15[t_start : t_orig_va + 1].reshape(-1, n_series)
    _, _, Vt = np.linalg.svd(M_hist[::2], full_matrices=False)
    V16 = Vt[:16].T.astype(np.float32)
    F16 = ((mat_imp - ewm15.reshape(n_dates, n_series)) @ V16).astype(np.float32)

    dow, doy = T["dow"], T["doy"]
    is_pay, is_post_pay = T["is_pay"], T["is_post_pay"]
    is_nat, is_nat_eve = T["is_nat"], T["is_nat_eve"]
    is_eq, st_hol, sch_mat = T["is_eq"], T["st_hol"], T["sch_mat"]
    P3, P_city, st_promo_sum = T["P3"], T["P_city"], T["st_promo_sum"]

    cal_orig_tr = np.hstack([
        np.eye(7, dtype=np.float32)[dow[tr_origs]],
        np.column_stack([is_pay[tr_origs + h] for h in range(1, 17)]),
        np.column_stack([is_post_pay[tr_origs + h] for h in range(1, 17)]),
        np.column_stack([is_nat[tr_origs + h] for h in range(1, 17)]),
        np.column_stack([is_nat_eve[tr_origs + h] for h in range(1, 17)]),
        np.column_stack([np.sin(2 * np.pi * k * doy[tr_origs + 8] / 365.25) for k in (1, 2, 3)]),
        np.column_stack([np.cos(2 * np.pi * k * doy[tr_origs + 8] / 365.25) for k in (1, 2, 3)]),
        F16[tr_origs], F16[tr_origs - 1], F16[tr_origs - 7],
    ]).astype(np.float32)
    cal_orig_va = np.hstack([
        np.eye(7, dtype=np.float32)[dow[[t_orig_va]]],
        np.column_stack([is_pay[[t_orig_va + h]] for h in range(1, 17)]),
        np.column_stack([is_post_pay[[t_orig_va + h]] for h in range(1, 17)]),
        np.column_stack([is_nat[[t_orig_va + h]] for h in range(1, 17)]),
        np.column_stack([is_nat_eve[[t_orig_va + h]] for h in range(1, 17)]),
        np.column_stack([np.sin(2 * np.pi * k * doy[[t_orig_va + 8]] / 365.25) for k in (1, 2, 3)]),
        np.column_stack([np.cos(2 * np.pi * k * doy[[t_orig_va + 8]] / 365.25) for k in (1, 2, 3)]),
        F16[[t_orig_va]], F16[[t_orig_va - 1]], F16[[t_orig_va - 7]],
    ]).astype(np.float32)

    st_tr = np.concatenate([
        np.stack([st_mean_log[tr_origs - k] for k in (0, 1, 2, 3, 6, 7, 14)], axis=-1),
        np.stack([St_city_traf[tr_origs - k] for k in (0, 7)], axis=-1),
        np.stack([st_promo_sum[tr_origs + h] for h in range(1, 17)], axis=-1),
        np.stack([st_hol[tr_origs + h] for h in range(1, 17)], axis=-1),
    ], axis=-1).astype(np.float32)
    st_va = np.concatenate([
        np.stack([st_mean_log[[t_orig_va - k]] for k in (0, 1, 2, 3, 6, 7, 14)], axis=-1),
        np.stack([St_city_traf[[t_orig_va - k]] for k in (0, 7)], axis=-1),
        np.stack([st_promo_sum[[t_orig_va + h]] for h in range(1, 17)], axis=-1),
        np.stack([st_hol[[t_orig_va + h]] for h in range(1, 17)], axis=-1),
    ], axis=-1).astype(np.float32)

    open_tr = O3[tr_origs].astype(np.float32)
    for h in range(1, 17):
        open_tr *= O3[tr_origs + h].astype(np.float32)
    st_oh = np.eye(n_stores, dtype=np.float32)

    age = (t_orig_va - tr_origs).astype(np.float64)
    tdoy = doy[t_orig_va + 8]
    odoy = doy[tr_origs + 8]
    csim = np.maximum(0.0, np.cos(2.0 * np.pi * (odoy - tdoy) / 365.25))

    configs = [
        (0.40, 10.0, 120.0, 240.0),
        (0.60, 20.0, 200.0, 210.0),
    ]
    w_orig_cfgs = []
    for _, dow_b, _, hl in configs:
        wo = np.exp(-np.log(2.0) * age / hl) * (1.0 + 2.0 * (csim ** 2))
        wo = np.where(is_eq[tr_origs + 8] > 0.5, wo * 0.25, wo)
        wo = np.where(dow[tr_origs] == dow[t_orig_va], wo * dow_b, wo)
        w_orig_cfgs.append(wo)

    y_hat_all = np.zeros((16, n_stores, n_fams), dtype=np.float64)
    cal_rep_tr = np.broadcast_to(cal_orig_tr[:, None, :], (T_tr, n_stores, cal_orig_tr.shape[1]))
    cal_rep_va = np.broadcast_to(cal_orig_va[:, None, :], (1, n_stores, cal_orig_va.shape[1]))
    st_oh_tr = np.broadcast_to(st_oh[None, :, :], (T_tr, n_stores, n_stores))
    d_tr_arr = np.repeat(all_dates[tr_origs], n_stores)

    for f_i in range(n_fams):
        own_tr = np.stack([S3[tr_origs - k, :, f_i] for k in range(21)], axis=-1)
        own_va = np.stack([S3[[t_orig_va - k], :, f_i] for k in range(21)], axis=-1)
        dow7_tr = np.stack([dow_ewm[tr_origs - k, :, f_i] for k in range(7)], axis=-1)
        dow7_va = np.stack([dow_ewm[[t_orig_va - k], :, f_i] for k in range(7)], axis=-1)
        if fams[f_i] == "SCHOOL AND OFFICE SUPPLIES":
            sch_tr = np.stack([sch_mat[tr_origs + h] * P3[tr_origs + h, :, f_i] for h in (1, 8, 16)], axis=-1)
            sch_va = np.stack([sch_mat[[t_orig_va + h]] * P3[[t_orig_va + h], :, f_i] for h in (1, 8, 16)], axis=-1)
        else:
            sch_tr = np.zeros((T_tr, n_stores, 3), dtype=np.float32)
            sch_va = np.zeros((1, n_stores, 3), dtype=np.float32)

        peer_tr = np.stack(
            [S_city[tr_origs - k, :, f_i] for k in (0, 1, 7, 14, 20)]
            + [S_clus[tr_origs - k, :, f_i] for k in (0, 7, 14)]
            + [S_type[tr_origs - k, :, f_i] for k in (0, 7)]
            + [np.broadcast_to(S_fam_mean[tr_origs - k, :, f_i], (T_tr, n_stores)) for k in (0, 1, 7, 14)]
            + [ewm30[tr_origs, :, f_i], ewm15[tr_origs, :, f_i], ewm05[tr_origs, :, f_i], rm28[tr_origs, :, f_i], Z_ewm[tr_origs, :, f_i]]
            + [yoy3[tr_origs + h, :, f_i] for h in range(1, 17)]
            + [P3[tr_origs + h, :, f_i] for h in range(1, 17)]
            + [P_city[tr_origs + h, :, f_i] for h in (1, 4, 8, 12, 16)],
            axis=-1,
        )
        peer_va = np.stack(
            [S_city[[t_orig_va - k], :, f_i] for k in (0, 1, 7, 14, 20)]
            + [S_clus[[t_orig_va - k], :, f_i] for k in (0, 7, 14)]
            + [S_type[[t_orig_va - k], :, f_i] for k in (0, 7)]
            + [np.broadcast_to(S_fam_mean[[t_orig_va - k], :, f_i], (1, n_stores)) for k in (0, 1, 7, 14)]
            + [ewm30[[t_orig_va], :, f_i], ewm15[[t_orig_va], :, f_i], ewm05[[t_orig_va], :, f_i], rm28[[t_orig_va], :, f_i], Z_ewm[[t_orig_va], :, f_i]]
            + [yoy3[[t_orig_va + h], :, f_i] for h in range(1, 17)]
            + [P3[[t_orig_va + h], :, f_i] for h in range(1, 17)]
            + [P_city[[t_orig_va + h], :, f_i] for h in (1, 4, 8, 12, 16)],
            axis=-1,
        )

        Xtr = np.concatenate([own_tr, dow7_tr, sch_tr, peer_tr, st_tr, cal_rep_tr, st_oh_tr], axis=-1).reshape(T_tr * n_stores, -1)
        Xva = np.concatenate([own_va, dow7_va, sch_va, peer_va, st_va, cal_rep_va, st_oh[None, :, :]], axis=-1).reshape(n_stores, -1)
        Ytr = np.stack([S3[tr_origs + h, :, f_i] for h in range(1, 17)], axis=-1).reshape(T_tr * n_stores, 16)
        Xva_b = np.hstack([Xva, np.ones((n_stores, 1), dtype=np.float32)]).astype(np.float64)

        pred_acc = np.zeros((16, n_stores), dtype=np.float64)
        for ci, (blend_w, _, alpha, _) in enumerate(configs):
            wf = (w_orig_cfgs[ci][:, None] * open_tr).reshape(-1)
            if fams[f_i] == "BOOKS":
                wf = np.where(d_tr_arr < pd.Timestamp("2016-10-08"), 0.0, wf)
            if fams[f_i] == "LIQUOR,WINE,BEER":
                wf = np.where(d_tr_arr < pd.Timestamp("2016-06-01"), wf * 0.2, wf)
            keep = wf > 1e-8
            wk = wf[keep]
            wk = wk / np.mean(wk)
            sw = np.sqrt(wk).astype(np.float32)[:, None]
            Xw_b = np.hstack([Xtr[keep] * sw, sw])
            Yw = Ytr[keep] * sw
            XtX = (Xw_b.T @ Xw_b).astype(np.float64)
            reg_d = np.full(XtX.shape[0], float(alpha), dtype=np.float64)
            reg_d[-1] = 1e-6
            XtX[np.diag_indices_from(XtX)] += reg_d
            B = np.linalg.solve(XtX, (Xw_b.T @ Yw).astype(np.float64))
            pred_acc += blend_w * np.clip(Xva_b @ B, 0.0, None).T

        y_hat_all[:, :, f_i] = pred_acc

    return np.clip(y_hat_all, 0.0, None)


def stage_p35(keys_list: List[pd.DataFrame]):
    t0 = time.time()
    print("\n=== [V11 STAGE 1] P35_CrossSeries_MultiOut_Ridge (5-Fold CV + Mutation Audit + Full Test) ===", flush=True)

    # 1. Zero-Leakage Mutation Test on Fold 1 (2017-07-31..08-15)
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    raw_mut = raw_train.copy()
    raw_mut.loc[raw_mut["date"] >= pd.Timestamp("2017-07-31"), "sales"] *= 100.0
    T_raw = _build_p35_tensors(promo_mode="raw", raw_train_override=raw_train)
    T_mut = _build_p35_tensors(promo_mode="raw", raw_train_override=raw_mut)

    t_vs1 = T_raw["date_to_idx"][pd.Timestamp(FOLDS[0][0])]
    yhat_orig = _fit_predict_p35_cutoff(T_raw, t_vs1 - 1)
    yhat_mut = _fit_predict_p35_cutoff(T_mut, t_vs1 - 1)
    p35_mut_diff = float(np.max(np.abs(yhat_orig - yhat_mut)))
    print(f"  [ZERO-LEAK AUDIT] P35 100x future-sales mutation diff on Fold 1 = {p35_mut_diff:.2e}", flush=True)
    assert p35_mut_diff == 0.0, f"Leakage in P35: diff={p35_mut_diff}"
    del T_mut, raw_mut
    gc.collect()

    # 2. 5-Fold CV OOF
    if is_pillar_cached(P35_NAME):
        print(f"  [CACHED] {P35_NAME} 5-Fold OOF already exists.", flush=True)
    else:
        for fi, (vs, ve) in enumerate(FOLDS, 1):
            t_vs = T_raw["date_to_idx"][pd.Timestamp(vs)]
            y_hat = yhat_orig if fi == 1 else _fit_predict_p35_cutoff(T_raw, t_vs - 1)
            kdf = keys_list[fi - 1]
            h_idx = (kdf["date"] - pd.Timestamp(vs)).dt.days.to_numpy()
            si_idx = np.array([T_raw["skey_map"][(int(st), str(f))][0] for st, f in zip(kdf["store_nbr"], kdf["family"])])
            fi_idx = np.array([T_raw["skey_map"][(int(st), str(f))][1] for st, f in zip(kdf["store_nbr"], kdf["family"])])
            pred_f = y_hat[h_idx, si_idx, fi_idx]
            sc = align_and_save_oof(P35_NAME, fi, kdf, pred_f, kdf)
            print(f"  {P35_NAME} Fold {fi} RMSLE = {sc:.5f}", flush=True)
        log_pillar_summary(P35_NAME, keys_list, time.time() - t0)

    del T_raw
    gc.collect()

    # 3. Full-Data Test (promo_mode='test_fix')
    if (TEST_DIR / f"{P35_NAME}.npy").exists():
        print(f"  [CACHED] {TEST_DIR / (P35_NAME + '.npy')} already exists.", flush=True)
    else:
        T_tf = _build_p35_tensors(promo_mode="test_fix", raw_train_override=raw_train)
        y_hat_te = _fit_predict_p35_cutoff(T_tf, T_tf["train_end_idx"])
        raw_test, test_keys = _load_raw_test_keys()
        h_idx = (raw_test["date"] - pd.Timestamp("2017-08-16")).dt.days.to_numpy()
        si_idx = np.array([T_tf["skey_map"][(int(st), str(f))][0] for st, f in zip(raw_test["store_nbr"], raw_test["family"])])
        fi_idx = np.array([T_tf["skey_map"][(int(st), str(f))][1] for st, f in zip(raw_test["store_nbr"], raw_test["family"])])
        align_and_save_test(P35_NAME, raw_test, y_hat_te[h_idx, si_idx, fi_idx], test_keys)
        del T_tf
        gc.collect()


# =============================================================================
# STAGE 2: V11 CLOSURE-CLEANED RECURSIVE PILLARS (P37 XGB CUDA & P38 LGB LinearTree)
# =============================================================================
def _fit_p37_xgb_rec(tr_f: pd.DataFrame, feat_cols: List[str], tdoy: int, seed: int):
    w = seasonal_exp_decay_v11(tr_f["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)
    yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    p_base = {
        "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
        "subsample": 0.80, "colsample_bytree": 0.60, "min_child_weight": 50,
        "reg_alpha": 1.0, "reg_lambda": 10.0, "max_bin": 256, "verbosity": 0,
    }
    dc = xgb.QuantileDMatrix(tr_f[feat_cols], label=yb, weight=w, enable_categorical=True, max_bin=256)
    mc = xgb.train(dict(p_base, objective="binary:logistic", eval_metric="logloss", max_depth=6, learning_rate=0.05, seed=seed), dc, num_boost_round=360)
    del dc
    dr = xgb.QuantileDMatrix(
        tr_f.iloc[pm][feat_cols], label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm], enable_categorical=True, max_bin=256,
    )
    mr = xgb.train(dict(p_base, objective="reg:squarederror", eval_metric="rmse", max_depth=8, learning_rate=0.04, seed=seed + 100), dr, num_boost_round=750)
    del dr
    gc.collect()

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        dv = xgb.DMatrix(va_x[feat_cols], enable_categorical=True)
        return mc.predict(dv).astype(np.float64) * np.clip(mr.predict(dv).astype(np.float64), 0.0, None)

    return _pred


def _fit_p38_lgb_lt_rec(tr_f: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], tdoy: int, seed: int):
    cats = [c for c in cat_cols if c in feat_cols]
    num_c = [c for c in feat_cols if c not in cats]
    X_tr = tr_f[feat_cols].copy()
    meds = X_tr[num_c].median().fillna(0.0)
    X_tr[num_c] = X_tr[num_c].fillna(meds)

    w = seasonal_exp_decay_v11(tr_f["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)
    yb = (tr_f["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    dc = lgb.Dataset(X_tr, label=yb, weight=w, categorical_feature=cats, free_raw_data=True)
    mc = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
            "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.65,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80,
            "lambda_l2": 5.0, "random_state": seed, "verbosity": -1, "n_jobs": 16,
        },
        dc, num_boost_round=350,
    )
    del dc
    dr = lgb.Dataset(
        X_tr.iloc[pm], label=tr_f.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm], categorical_feature=cats, free_raw_data=True,
    )
    mr = lgb.train(
        {
            "objective": "regression", "metric": "rmse", "linear_tree": True, "linear_lambda": 1.0,
            "learning_rate": 0.04, "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.60,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 200,
            "lambda_l2": 10.0, "random_state": seed + 1000, "verbosity": -1, "n_jobs": 16,
        },
        dr, num_boost_round=600,
    )
    del X_tr, dr
    gc.collect()

    def _pred(va_x: pd.DataFrame) -> np.ndarray:
        vx = va_x[feat_cols].copy()
        vx[num_c] = vx[num_c].fillna(meds)
        return mc.predict(vx).astype(np.float64) * np.clip(mr.predict(vx).astype(np.float64), 0.0, None)

    return _pred


def stage_rec(panel_v11: Dict, keys_list: List[pd.DataFrame]):
    need = [p for p in (P37_NAME, P38_NAME) if not is_pillar_cached(p)]
    if not need:
        print("\n=== [V11 STAGE 2] Recursive Pillars (P37, P38) already cached ===", flush=True)
        return

    print(f"\n=== [V11 STAGE 2] Closure-Cleaned Recursive Pillars: {need} ===", flush=True)
    tr_h1, _, _, _ = extract_horizon_features_v4(
        panel_v11, horizon=1, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
    )
    tr_h1 = tr_h1.iloc[build_clean_train_mask(tr_h1, drop_pre_books=True, drop_pre_liquor_sun=True)].reset_index(drop=True)
    cc = panel_v11["cat_cols"]

    if P37_NAME in need:
        t0 = time.time()
        for fi, (vs, ve) in enumerate(FOLDS, 1):
            tdoy = int((pd.Timestamp(vs) + pd.Timedelta(days=7)).dayofyear)
            tr_f = tr_h1[tr_h1["date"] < pd.Timestamp(vs)]
            pfn = _fit_p37_xgb_rec(tr_f, G_V10_FEATS, tdoy, seed=6137 + fi)
            pr, vk = run_honest_recursive_rollout(panel_v11, vs, ve, G_V10_FEATS, pfn)
            sc = align_and_save_oof(P37_NAME, fi, vk, pr, keys_list[fi - 1])
            print(f"  {P37_NAME} F{fi}={sc:.5f}", flush=True)
            del pfn
            gc.collect()
        log_pillar_summary(P37_NAME, keys_list, time.time() - t0)

    if P38_NAME in need:
        t0 = time.time()
        for fi, (vs, ve) in enumerate(FOLDS, 1):
            tdoy = int((pd.Timestamp(vs) + pd.Timedelta(days=7)).dayofyear)
            tr_f = tr_h1[tr_h1["date"] < pd.Timestamp(vs)]
            pfn = _fit_p38_lgb_lt_rec(tr_f, G_V10_FEATS, cc, tdoy, seed=6138 + fi)
            pr, vk = run_honest_recursive_rollout(panel_v11, vs, ve, G_V10_FEATS, pfn)
            sc = align_and_save_oof(P38_NAME, fi, vk, pr, keys_list[fi - 1])
            print(f"  {P38_NAME} F{fi}={sc:.5f}", flush=True)
            del pfn
            gc.collect()
        log_pillar_summary(P38_NAME, keys_list, time.time() - t0)

    del tr_h1
    gc.collect()


# =============================================================================
# STAGE 3: DEDICATED SPARSE18 HURDLE PILLARS (P36a XGB & P36b LGB LinearTree)
# =============================================================================
def _fit_predict_p36a_xgb(tr_df: pd.DataFrame, va_df: pd.DataFrame, feat_cols: List[str], w: np.ndarray, seed: int) -> np.ndarray:
    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    d_va = xgb.DMatrix(va_df[feat_cols], enable_categorical=True)
    p_base = {
        "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
        "subsample": 0.80, "colsample_bytree": 0.50, "min_child_weight": 80,
        "reg_alpha": 2.0, "reg_lambda": 25.0, "max_bin": 256, "verbosity": 0,
    }
    dc = xgb.QuantileDMatrix(tr_df[feat_cols], label=yb, weight=w, enable_categorical=True, max_bin=256)
    mc = xgb.train(dict(p_base, objective="binary:logistic", eval_metric="logloss", max_depth=6, learning_rate=0.04, seed=seed), dc, num_boost_round=450)
    p_pos = mc.predict(d_va).astype(np.float64)
    del dc, mc

    dr = xgb.QuantileDMatrix(
        tr_df.iloc[pm][feat_cols], label=tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm], enable_categorical=True, max_bin=256,
    )
    mr = xgb.train(dict(p_base, objective="reg:squarederror", eval_metric="rmse", max_depth=7, learning_rate=0.035, seed=seed + 100), dr, num_boost_round=800)
    mu = np.clip(mr.predict(d_va).astype(np.float64), 0.0, None)
    del dr, mr, d_va
    gc.collect()
    return p_pos * mu


def _fit_predict_p36b_lgb_lt(tr_df: pd.DataFrame, va_df: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], w: np.ndarray, seed: int) -> np.ndarray:
    cats = [c for c in cat_cols if c in feat_cols]
    num_c = [c for c in feat_cols if c not in cats]
    X_tr = tr_df[feat_cols].copy()
    X_va = va_df[feat_cols].copy()
    meds = X_tr[num_c].median().fillna(0.0)
    X_tr[num_c] = X_tr[num_c].fillna(meds)
    X_va[num_c] = X_va[num_c].fillna(meds)

    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    dc = lgb.Dataset(X_tr, label=yb, weight=w, categorical_feature=cats, free_raw_data=True)
    mc = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.04,
            "num_leaves": 47, "max_depth": 7, "feature_fraction": 0.55,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 80,
            "lambda_l2": 10.0, "random_state": seed, "verbosity": -1, "n_jobs": 16,
        },
        dc, num_boost_round=400,
    )
    p_pos = mc.predict(X_va).astype(np.float64)
    del dc, mc

    dr = lgb.Dataset(
        X_tr.iloc[pm], label=tr_df.iloc[pm]["log_sales"].to_numpy(dtype=np.float32),
        weight=w[pm], categorical_feature=cats, free_raw_data=True,
    )
    mr = lgb.train(
        {
            "objective": "regression", "metric": "rmse", "linear_tree": True, "linear_lambda": 2.0,
            "learning_rate": 0.035, "num_leaves": 47, "max_depth": 7, "feature_fraction": 0.55,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 180,
            "lambda_l2": 15.0, "random_state": seed + 1000, "verbosity": -1, "n_jobs": 16,
        },
        dr, num_boost_round=650,
    )
    mu = np.clip(mr.predict(X_va).astype(np.float64), 0.0, None)
    del X_tr, X_va, dr, mr
    gc.collect()
    return p_pos * mu


def _extract_sparse_bucket_pool(panel_v11: Dict, train_hs: List[int], stride: int, keep_cols_base: List[str], dense_set: set) -> pd.DataFrame:
    parts = []
    for h_val in train_hs:
        tr_h, _, _, _ = extract_horizon_features_v4(
            panel_v11, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm = build_clean_train_mask(tr_h, drop_pre_books=True) & (~tr_h["family"].astype(str).isin(dense_set).to_numpy())
        if stride > 1:
            d_ord = (tr_h["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
            cm &= ((d_ord + h_val) % stride == 0)
        sub = add_sparse18_surgical_features(tr_h.iloc[cm])
        parts.append(sub[keep_cols_base + SPARSE18_SURGICAL_FEATS])
        del tr_h, sub
    out = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()
    return out


def _ckpt_v11_paths(pillar: str, b_name: str, fi: int) -> Tuple[Path, Path]:
    return (
        TMP_V11 / f"{pillar}_{b_name}_f{fi}_keys.pkl",
        TMP_V11 / f"{pillar}_{b_name}_f{fi}_pred.npy",
    )


def stage_sparse(panel_v11: Dict, keys_list: List[pd.DataFrame], dense_set: set):
    need = [p for p in (P36A_NAME, P36B_NAME) if not is_pillar_cached(p)]
    if not need:
        print("\n=== [V11 STAGE 3] Dedicated Sparse18 Pillars (P36a, P36b) already cached ===", flush=True)
        return

    print(f"\n=== [V11 STAGE 3] Dedicated Sparse18 Pillars (4BW_EXACT): {need} ===", flush=True)
    t_all = time.time()
    cc = panel_v11["cat_cols"]
    fc_sp = list(G_V10_FEATS) + ["horizon"] + SPARSE18_SURGICAL_FEATS
    keep_base = list(dict.fromkeys(list(G_V10_FEATS) + ["horizon", "date", "sales", "log_sales"]))

    # Precompute Sparse18 validation splits across all 5 folds
    va_sp_folds = {}
    for fi, (vs, ve) in enumerate(FOLDS, 1):
        ev, _ = extract_eval_exact_horizon(panel_v11, vs, ve, val_end_date=ve)
        ev_sp = add_sparse18_surgical_features(ev[~ev["family"].astype(str).isin(dense_set)].copy())
        ev_sp["d_off"] = (ev_sp["date"] - pd.Timestamp(vs)).dt.days + 1
        va_sp_folds[fi] = ev_sp

    for b_name, train_hs, eval_ds, stride in HORIZON_BUCKETS_4BW_EXACT:
        todo_folds = []
        for fi in range(1, 6):
            for p in need:
                kp, pp = _ckpt_v11_paths(p, b_name, fi)
                if not (kp.exists() and pp.exists()):
                    todo_folds.append(fi)
                    break
        if not todo_folds:
            print(f"  [4BW {b_name}] already checkpointed across all 5 folds.", flush=True)
            continue

        tb = time.time()
        tr_pool = _extract_sparse_bucket_pool(panel_v11, train_hs, stride, keep_base, dense_set)
        cat_dtypes = {c: tr_pool[c].dtype for c in cc if c in fc_sp}
        print(f"  [4BW Sparse18 {b_name}] rows={len(tr_pool):,} (ext {time.time() - tb:.1f}s)", flush=True)

        for fi in range(1, 6):
            vs, _ = FOLDS[fi - 1]
            tdoy = int((pd.Timestamp(vs) + pd.Timedelta(days=7)).dayofyear)
            tr_sub = tr_pool[tr_pool["date"] < pd.Timestamp(vs)]
            va_sub = va_sp_folds[fi][va_sp_folds[fi]["d_off"].isin(eval_ds)].copy()
            for c, dt in cat_dtypes.items():
                va_sub[c] = va_sub[c].astype(dt)
            w = seasonal_exp_decay_v11(tr_sub["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)

            for pname, fn in [(P36A_NAME, _fit_predict_p36a_xgb), (P36B_NAME, _fit_predict_p36b_lgb_lt)]:
                if pname not in need:
                    continue
                kp, pp = _ckpt_v11_paths(pname, b_name, fi)
                if kp.exists() and pp.exists():
                    continue
                if pname == P36A_NAME:
                    pr = fn(tr_sub, va_sub, fc_sp, w, seed=6136 + fi)
                else:
                    pr = fn(tr_sub, va_sub, fc_sp, cc, w, seed=6236 + fi)
                va_sub[["date", "store_nbr", "family"]].to_pickle(kp)
                np.save(pp, pr.astype(np.float32))
                print(f"    {pname} [{b_name} F{fi}] done ({len(pr)} rows)", flush=True)

        del tr_pool
        gc.collect()

    # Stitch Sparse18 predictions into canonical 28,512-row OOF files (Dense15 positions = 0.0!)
    v10_oof = np.load(WORK_DIR / "oof_ensemble_v10.npy").astype(np.float64)
    for pname in need:
        sp_scores = []
        v10_sp_scores = []
        for fi in range(1, 6):
            k_parts, p_parts = [], []
            for b_name, _, _, _ in HORIZON_BUCKETS_4BW_EXACT:
                kp, pp = _ckpt_v11_paths(pname, b_name, fi)
                k_parts.append(pd.read_pickle(kp))
                p_parts.append(np.load(pp))
            sp_df = pd.DataFrame({
                "date": pd.to_datetime(pd.concat(k_parts, ignore_index=True)["date"]).to_numpy(),
                "store_nbr": pd.concat(k_parts, ignore_index=True)["store_nbr"].astype(np.int32).to_numpy(),
                "family": pd.concat(k_parts, ignore_index=True)["family"].astype(str).to_numpy(),
                "pred": np.clip(np.concatenate(p_parts).astype(np.float64), 0.0, None),
            })
            kdf = keys_list[fi - 1]
            merged = kdf[["date", "store_nbr", "family", "sales"]].merge(
                sp_df, on=["date", "store_nbr", "family"], how="left"
            )
            sp_mask = ~kdf["family"].isin(dense_set).to_numpy()
            assert merged.loc[sp_mask, "pred"].isna().sum() == 0, f"NaNs on Sparse18 for {pname} F{fi}"
            arr = merged["pred"].fillna(0.0).to_numpy(dtype=np.float32)
            np.save(OOF_DIR / f"{pname}_f{fi}.npy", arr)
            sp_scores.append(compute_rmsle(kdf["sales"].to_numpy()[sp_mask], np.expm1(arr[sp_mask].astype(np.float64))))
            v10_f = v10_oof[(fi - 1) * 28512 : fi * 28512][sp_mask]
            v10_sp_scores.append(compute_rmsle(kdf["sales"].to_numpy()[sp_mask], np.expm1(v10_f)))

        print(
            f"  [SPARSE18-ONLY {pname}] F1={sp_scores[0]:.5f} (V10={v10_sp_scores[0]:.5f}) | "
            f"3F={np.mean(sp_scores[:3]):.5f} (V10={np.mean(v10_sp_scores[:3]):.5f}) | "
            f"5F={np.mean(sp_scores):.5f} (V10={np.mean(v10_sp_scores):.5f})",
            flush=True,
        )
        # Also record metadata into pillar_cv_summary.json
        summary_path = WORK_DIR / "pillar_cv_summary.json"
        summary = json.load(open(summary_path, "r", encoding="utf-8")) if summary_path.exists() else {}
        summary[pname] = {
            "scope": "sparse18_only",
            "fold1": sp_scores[0],
            "mean_3f": float(np.mean(sp_scores[:3])),
            "mean_5f": float(np.mean(sp_scores)),
            "std_5f": float(np.std(sp_scores)),
            "folds": sp_scores,
            "time_s": round(time.time() - t_all, 1),
        }
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


# =============================================================================
# STAGE 4: V11 LOFO OPTIMIZATION & HURDLE/JENSEN POST-CALIBRATION GATE
# =============================================================================
def _apply_cal_params(pred: np.ndarray, is_dense: np.ndarray, cal: Dict) -> np.ndarray:
    mode = cal["mode"]
    out = pred.copy()
    if mode == "none":
        return out
    nz = out > 0.0
    if mode == "global_shift_shrink":
        out[nz] = np.clip(out[nz] + cal["b"], 0.0, None)
        return out
    if mode == "regime_shift_shrink":
        md = nz & is_dense
        ms = nz & (~is_dense)
        out[md] = np.clip(out[md] + cal["b_dense"], 0.0, None)
        out[ms] = np.clip(out[ms] + cal["b_sparse"], 0.0, None)
        return out
    if mode == "hurdle_jensen_low":
        for fl, key in [(True, "dense"), (False, "sparse")]:
            m = is_dense == fl
            b, c, t0 = cal[key]["b"], cal[key]["c"], cal[key]["t0"]
            pv = out[m]
            out[m] = np.where(pv > t0, np.clip(pv + b + c * np.exp(-pv / 0.5), 0.0, None), 0.0)
        return out
    return out


def stage_opt(keys_list: List[pd.DataFrame], dense_set: set) -> Tuple[Dict, bool]:
    print("\n=== [V11 STAGE 4] 2-Regime x 4-Horizon LOFO Optimization & Calibration Gate ===", flush=True)
    with open(WORK_DIR / "ensemble_config_v10.json", "r", encoding="utf-8") as f:
        cfg_v10 = json.load(f)

    v10_pillars = list(cfg_v10["active_pillars"])
    new_33 = [p for p in (P35_NAME, P37_NAME, P38_NAME) if is_pillar_cached(p)]
    new_sp = [p for p in (P36A_NAME, P36B_NAME) if is_pillar_cached(p)]
    pool_33 = v10_pillars + new_33
    pool_all = pool_33 + new_sp

    oof_df = pd.concat(
        [k.assign(fold=i + 1, h=(k["date"] - k["date"].min()).dt.days + 1) for i, k in enumerate(keys_list)],
        ignore_index=True,
    )
    y_all = np.log1p(oof_df["sales"].to_numpy(dtype=np.float64))
    y_sales = oof_df["sales"].to_numpy(dtype=np.float64)
    fold_ids = oof_df["fold"].to_numpy()
    h_all = oof_df["h"].to_numpy()
    is_dense = oof_df["family"].astype(str).isin(dense_set).to_numpy()

    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    z90 = np.zeros(len(oof_df), dtype=bool)
    for fi, kdf in enumerate(keys_list, 1):
        vs = kdf["date"].min()
        tr_sub = raw_train[(raw_train["date"] < vs) & (raw_train["date"] >= vs - pd.Timedelta(days=90))]
        ssum = tr_sub.groupby(["store_nbr", "family"])["sales"].sum()
        z_keys = set(ssum[ssum <= 1e-6].index)
        fm = fold_ids == fi
        sub = oof_df.loc[fm]
        z90[fm] = np.array([((int(st), str(f)) in z_keys) and (str(f) != "SCHOOL AND OFFICE SUPPLIES") for st, f in zip(sub["store_nbr"], sub["family"])])

    arrays = {
        p: np.concatenate([np.load(OOF_DIR / f"{p}_f{fi}.npy").astype(np.float64) for fi in range(1, 6)])
        for p in pool_all
    }
    sp_mask = ~is_dense
    print("=== NEW V11 PILLARS DIAGNOSTIC ===")
    for p in new_33:
        m = _eval_fold_metrics(arrays[p], y_sales, fold_ids)
        print(f"  {p:34s} | All33: F1={m['fold1']:.5f} 3F={m['mean_3f']:.5f} 5F={m['mean_5f']:.5f}")
    for p in new_sp:
        fs_sp = [compute_rmsle(y_sales[(fold_ids == fi) & sp_mask], np.expm1(arrays[p][(fold_ids == fi) & sp_mask])) for fi in range(1, 6)]
        print(f"  {p:34s} | Sp18 : F1={fs_sp[0]:.5f} 3F={np.mean(fs_sp[:3]):.5f} 5F={np.mean(fs_sp):.5f}")

    def eval_lofo_cfg(p_33: List[str], p_sp: List[str]):
        M33 = np.vstack([arrays[p] for p in p_33])
        Msp = np.vstack([arrays[p] for p in p_sp])
        K33, Ksp = len(p_33), len(p_sp)
        u33, usp = np.ones(K33) / K33, np.ones(Ksp) / Ksp
        idx_map_33 = {p: i for i, p in enumerate(p_33)}
        # Uniform prior lifted to Ksp on shared indices
        prior_33_to_sp = np.zeros(Ksp, dtype=np.float64)

        cands = []
        # M2 horizon candidates (33-family pool only)
        m2_oofs = {}
        for lg_ in (5e-4, 1e-3, 2e-3):
            oof2 = np.zeros_like(y_all)
            for fi in range(1, 6):
                tr, va = fold_ids != fi, fold_ids == fi
                wg = _solve_simplex_l2(M33[:, tr], y_all[tr], u33, 5e-4)
                p_va = np.zeros(va.sum())
                for _, ds in HORIZON_GROUPS:
                    mt, mv = tr & np.isin(h_all, ds), np.isin(h_all[va], ds)
                    wb = _solve_simplex_l2(M33[:, mt], y_all[mt], wg, lg_)
                    p_va[mv] = np.clip(wb @ M33[:, va][:, mv], 0.0, None)
                oof2[va] = p_va
            oof2[z90] = 0.0
            m2_oofs[lg_] = oof2
            cands.append((f"M2_H(lg={lg_})", "M2", {"lg": lg_, "alpha_m3": 0.0}, oof2, _eval_fold_metrics(oof2, y_sales, fold_ids)))

        # M3 regime2 x horizon candidates (dense uses p_33, sparse uses p_sp including P36a/P36b!)
        for lr_ in (1e-3, 2e-3, 3e-3):
            for lg_ in (5e-4, 1e-3, 2e-3):
                oof3 = np.zeros_like(y_all)
                for fi in range(1, 6):
                    tr, va = fold_ids != fi, fold_ids == fi
                    w_all33 = _solve_simplex_l2(M33[:, tr], y_all[tr], u33, 5e-4)
                    # Prior on sparse pool matches w_all33 on shared pillars
                    pr_sp = prior_33_to_sp.copy()
                    for pi, p in enumerate(p_sp):
                        if p in idx_map_33:
                            pr_sp[pi] = w_all33[idx_map_33[p]]
                    pr_sp = pr_sp / np.maximum(pr_sp.sum(), 1e-12)
                    # Dense regime
                    w_dense = _solve_simplex_l2(M33[:, tr & is_dense], y_all[tr & is_dense], w_all33, lr_)
                    # Sparse regime (shrunk toward mixed pr_sp + small uniform)
                    pr_sp_mix = 0.85 * pr_sp + 0.15 * usp
                    w_sparse = _solve_simplex_l2(Msp[:, tr & sp_mask], y_all[tr & sp_mask], pr_sp_mix, lr_)
                    p_va = np.zeros(va.sum())
                    for _, ds in HORIZON_GROUPS:
                        md_t, md_v = tr & is_dense & np.isin(h_all, ds), is_dense[va] & np.isin(h_all[va], ds)
                        wbd = _solve_simplex_l2(M33[:, md_t], y_all[md_t], w_dense, lg_)
                        p_va[md_v] = np.clip(wbd @ M33[:, va][:, md_v], 0.0, None)
                        ms_t, ms_v = tr & sp_mask & np.isin(h_all, ds), sp_mask[va] & np.isin(h_all[va], ds)
                        wbs = _solve_simplex_l2(Msp[:, ms_t], y_all[ms_t], w_sparse, lg_)
                        p_va[ms_v] = np.clip(wbs @ Msp[:, va][:, ms_v], 0.0, None)
                    oof3[va] = p_va
                oof3[z90] = 0.0
                for a_m3 in (0.5, 0.7, 1.0):
                    if a_m3 == 1.0:
                        oc = oof3
                        nm = f"M3_Reg(lr={lr_},lg={lg_})"
                    else:
                        oof2_ref = m2_oofs[lg_]
                        oc = a_m3 * oof3 + (1.0 - a_m3) * oof2_ref
                        nm = f"M4_{int(a_m3*100)}M3(lr={lr_},lg={lg_})"
                    cands.append((nm, "M4", {"lr": lr_, "lg": lg_, "alpha_m3": a_m3}, oc, _eval_fold_metrics(oc, y_sales, fold_ids)))

        valid = [c for c in cands if c[4]["fold1"] <= V10_REF_F1]
        if not valid:
            valid = cands
        best = min(valid, key=lambda c: 0.6 * c[4]["mean_5f"] + 0.4 * c[4]["fold1"])

        # Fit final weights on all 5 folds for best config
        prm = best[2]
        w_all33 = _solve_simplex_l2(M33, y_all, u33, 5e-4)
        wb_h = {}
        max_w = {p: 0.0 for p in p_sp}
        for bname, ds in HORIZON_GROUPS:
            mb = np.isin(h_all, ds)
            wb = _solve_simplex_l2(M33[:, mb], y_all[mb], w_all33, prm["lg"])
            wb_h[bname] = {p: float(w) for p, w in zip(p_33, wb)}
            for p, w in zip(p_33, wb):
                wb_h[bname].setdefault(p, float(w))
                max_w[p] = max(max_w[p], float(w) * (1.0 - prm["alpha_m3"]))
            for p in p_sp:
                wb_h[bname].setdefault(p, 0.0)

        w_reg_h = {"dense": {}, "sparse": {}}
        if prm["alpha_m3"] > 0.0:
            w_dense = _solve_simplex_l2(M33[:, is_dense], y_all[is_dense], w_all33, prm["lr"])
            pr_sp = np.array([w_all33[idx_map_33[p]] if p in idx_map_33 else 0.0 for p in p_sp])
            pr_sp = 0.85 * (pr_sp / np.maximum(pr_sp.sum(), 1e-12)) + 0.15 * usp
            w_sparse = _solve_simplex_l2(Msp[:, sp_mask], y_all[sp_mask], pr_sp, prm["lr"])
            for bname, ds in HORIZON_GROUPS:
                md = is_dense & np.isin(h_all, ds)
                wbd = _solve_simplex_l2(M33[:, md], y_all[md], w_dense, prm["lg"])
                w_reg_h["dense"][bname] = {p: (float(wbd[idx_map_33[p]]) if p in idx_map_33 else 0.0) for p in p_sp}
                ms = sp_mask & np.isin(h_all, ds)
                wbs = _solve_simplex_l2(Msp[:, ms], y_all[ms], w_sparse, prm["lg"])
                w_reg_h["sparse"][bname] = {p: float(w) for p, w in zip(p_sp, wbs)}
                for p in p_sp:
                    max_w[p] = max(max_w[p], max(w_reg_h["dense"][bname][p], w_reg_h["sparse"][bname][p]) * max(prm["alpha_m3"], 0.5))

        return best, wb_h, w_reg_h, max_w, cands

    best_full, wbh_f, wrh_f, maxw_f, _ = eval_lofo_cfg(pool_33, pool_all)
    pruned_sp = [p for p in pool_all if maxw_f[p] >= 0.012 or p in (P35_NAME, P36A_NAME, P36B_NAME)]
    # Check strictly pruned pool (dropping weak < 0.012 regardless)
    pruned_strict = [p for p in pool_all if maxw_f[p] >= 0.012]
    pruned_strict_33 = [p for p in pool_33 if p in pruned_strict]

    best_use, wbh_use, wrh_use, maxw_use, p33_use, psp_use = best_full, wbh_f, wrh_f, maxw_f, pool_33, pool_all
    if 6 <= len(pruned_strict) < len(pool_all) and len(pruned_strict_33) >= 4:
        b_p, wbh_p, wrh_p, maxw_p, _ = eval_lofo_cfg(pruned_strict_33, pruned_strict)
        print(
            f"  Full Pool ({len(pool_all)}p)  : {best_full[0]} | 5F={best_full[4]['mean_5f']:.6f} | 3F={best_full[4]['mean_3f']:.6f} | F1={best_full[4]['fold1']:.6f}"
        )
        print(
            f"  Pruned Pool ({len(pruned_strict)}p): {b_p[0]} | 5F={b_p[4]['mean_5f']:.6f} | 3F={b_p[4]['mean_3f']:.6f} | F1={b_p[4]['fold1']:.6f}"
        )
        if b_p[4]["mean_5f"] <= best_full[4]["mean_5f"] + 1e-5 and b_p[4]["fold1"] <= best_full[4]["fold1"] + 1e-5:
            best_use, wbh_use, wrh_use, maxw_use, p33_use, psp_use = b_p, wbh_p, wrh_p, maxw_p, pruned_strict_33, pruned_strict

    oof_raw = best_use[3]
    met_raw = best_use[4]
    print(
        f"\n[V11 UNCALIBRATED] {best_use[0]} ({len(psp_use)} active pillars): "
        f"5F={met_raw['mean_5f']:.6f} ({met_raw['mean_5f']-V10_REF_5F:+.6f}) | "
        f"3F={met_raw['mean_3f']:.6f} ({met_raw['mean_3f']-V10_REF_3F:+.6f}) | "
        f"F1={met_raw['fold1']:.6f} ({met_raw['fold1']-V10_REF_F1:+.6f})",
        flush=True,
    )

    # Strictly LOFO Hurdle / Jensen Post-Calibration Gate
    cal_cands = [("none", None, oof_raw, met_raw)]
    for shr in (0.35, 0.50, 0.65):
        oc = np.zeros_like(oof_raw)
        for fi in range(1, 6):
            tr, va = fold_ids != fi, fold_ids == fi
            b = float(np.mean(y_all[tr] - oof_raw[tr])) * shr
            oc[va] = _apply_cal_params(oof_raw[va], is_dense[va], {"mode": "global_shift_shrink", "b": b})
        oc[z90] = 0.0
        cal_cands.append((f"global_shift(shr={shr})", ("global_shift_shrink", shr), oc, _eval_fold_metrics(oc, y_sales, fold_ids)))

    for shr in (0.35, 0.50):
        oc = np.zeros_like(oof_raw)
        for fi in range(1, 6):
            tr, va = fold_ids != fi, fold_ids == fi
            bd = float(np.mean(y_all[tr & is_dense] - oof_raw[tr & is_dense])) * shr
            bs = float(np.mean(y_all[tr & sp_mask] - oof_raw[tr & sp_mask])) * shr
            oc[va] = _apply_cal_params(oof_raw[va], is_dense[va], {"mode": "regime_shift_shrink", "b_dense": bd, "b_sparse": bs})
        oc[z90] = 0.0
        cal_cands.append((f"regime_shift(shr={shr})", ("regime_shift_shrink", shr), oc, _eval_fold_metrics(oc, y_sales, fold_ids)))

    # Non-linear Hurdle/Jensen near zero
    oc_hj = np.zeros_like(oof_raw)
    for fi in range(1, 6):
        tr, va = fold_ids != fi, fold_ids == fi
        cal_f = {"mode": "hurdle_jensen_low"}
        for fl, key in [(True, "dense"), (False, "sparse")]:
            m = tr & (is_dense == fl)
            pt, yt = oof_raw[m], y_all[m]
            ep = np.exp(-pt / 0.5)
            def _l(th):
                b, c, t0 = th
                pr = np.where(pt > t0, np.clip(pt + b + c * ep, 0.0, None), 0.0)
                return float(np.mean((pr - yt) ** 2)) + 5e-3 * (b ** 2 + c ** 2 + t0 ** 2)
            rx = minimize(_l, [0.0, 0.0, 0.0], bounds=[(-0.04, 0.04), (-0.08, 0.08), (0.0, 0.12)], method="L-BFGS-B").x
            cal_f[key] = {"b": float(rx[0]), "c": float(rx[1]), "t0": float(rx[2])}
        oc_hj[va] = _apply_cal_params(oof_raw[va], is_dense[va], cal_f)
    oc_hj[z90] = 0.0
    cal_cands.append(("hurdle_jensen_low", ("hurdle_jensen_low", None), oc_hj, _eval_fold_metrics(oc_hj, y_sales, fold_ids)))

    print("\n=== STRICTLY LOFO CALIBRATION GATE ===")
    best_cal = cal_cands[0]
    for nm, spec, oc, cm in cal_cands:
        ok = (cm["mean_5f"] < met_raw["mean_5f"]) and (cm["fold1"] < met_raw["fold1"]) and (cm["mean_3f"] <= met_raw["mean_3f"] + 1e-6)
        tag = "[ACCEPTABLE]" if ok else ("[BASE]" if nm == "none" else "[REJECT]")
        print(f"  {nm:26s} | 5F={cm['mean_5f']:.6f} ({cm['mean_5f']-met_raw['mean_5f']:+.6f}) | 3F={cm['mean_3f']:.6f} | F1={cm['fold1']:.6f} ({cm['fold1']-met_raw['fold1']:+.6f}) {tag}")
        if ok and cm["mean_5f"] < best_cal[3]["mean_5f"]:
            best_cal = (nm, spec, oc, cm)

    # Fit winning calibration on all 5 OOF folds for Test inference
    if best_cal[0] == "none":
        final_cal = {"mode": "none"}
    elif best_cal[1][0] == "global_shift_shrink":
        shr = best_cal[1][1]
        final_cal = {"mode": "global_shift_shrink", "b": float(np.mean(y_all - oof_raw)) * shr, "shrink": shr}
    elif best_cal[1][0] == "regime_shift_shrink":
        shr = best_cal[1][1]
        final_cal = {
            "mode": "regime_shift_shrink",
            "b_dense": float(np.mean(y_all[is_dense] - oof_raw[is_dense])) * shr,
            "b_sparse": float(np.mean(y_all[sp_mask] - oof_raw[sp_mask])) * shr,
            "shrink": shr,
        }
    else:
        final_cal = {"mode": "hurdle_jensen_low"}
        for fl, key in [(True, "dense"), (False, "sparse")]:
            m = is_dense == fl
            pt, yt = oof_raw[m], y_all[m]
            ep = np.exp(-pt / 0.5)
            def _lf(th):
                b, c, t0 = th
                pr = np.where(pt > t0, np.clip(pt + b + c * ep, 0.0, None), 0.0)
                return float(np.mean((pr - yt) ** 2)) + 5e-3 * (b ** 2 + c ** 2 + t0 ** 2)
            rx = minimize(_lf, [0.0, 0.0, 0.0], bounds=[(-0.04, 0.04), (-0.08, 0.08), (0.0, 0.12)], method="L-BFGS-B").x
            final_cal[key] = {"b": float(rx[0]), "c": float(rx[1]), "t0": float(rx[2])}

    oof_final = best_cal[2]
    met_final = best_cal[3]
    np.save(WORK_DIR / "oof_ensemble_v11.npy", oof_final.astype(np.float32))

    # Summarize effective weights
    eff_global = {p: 0.0 for p in psp_use}
    for p in psp_use:
        vals_d = [wrh_use["dense"][b][p] for b, _ in HORIZON_GROUPS] if prm_val(best_use)["alpha_m3"] > 0 else [0.0]
        vals_s = [wrh_use["sparse"][b][p] for b, _ in HORIZON_GROUPS] if prm_val(best_use)["alpha_m3"] > 0 else [0.0]
        vals_h = [wbh_use[b][p] for b, _ in HORIZON_GROUPS]
        a3 = best_use[2]["alpha_m3"]
        eff_global[p] = float((1.0 - a3) * np.mean(vals_h) + a3 * (0.45 * np.mean(vals_d) + 0.55 * np.mean(vals_s)))

    cfg_v11 = {
        "winner_label": f"{best_use[0]} + cal={best_cal[0]}",
        "method": best_use[1],
        "params": best_use[2],
        "active_pillars": psp_use,
        "global_33_pillars": p33_use,
        "dense_staple_families": sorted(list(dense_set)),
        "lofo_folds": met_final["folds"],
        "lofo_mean_3f": met_final["mean_3f"],
        "lofo_mean_5f": met_final["mean_5f"],
        "lofo_std_5f": met_final["std_5f"],
        "uncal_mean_5f": met_raw["mean_5f"],
        "uncal_fold1": met_raw["fold1"],
        "calibration": final_cal,
        "zero_rule": "zero_90d_excl_school",
        "effective_weights_summary": eff_global,
        "max_weight_per_active_pillar": maxw_use,
        "weights_by_horizon": wbh_use,
        "weights_by_regime_horizon": wrh_use,
    }
    with open(WORK_DIR / "ensemble_config_v11.json", "w", encoding="utf-8") as f:
        json.dump(cfg_v11, f, indent=2)

    print("\n=== V11 ACTIVE PILLAR EFFECTIVE WEIGHTS ===")
    for p, wv in sorted(eff_global.items(), key=lambda x: -x[1]):
        tag = "[V11]" if p.startswith(("P35", "P36", "P37", "P38")) else "[V10]"
        print(f"  {tag} {p:34s}: eff_w={wv:.4f} | max_w={maxw_use[p]:.4f}")

    passed = (met_final["mean_5f"] < V10_REF_5F) and (met_final["fold1"] <= V10_REF_F1)
    print(
        f"\n>>> [V11 PROMOTION GATE] 5F={met_final['mean_5f']:.6f} vs V10 {V10_REF_5F:.6f} ({met_final['mean_5f']-V10_REF_5F:+.6f}) | "
        f"3F={met_final['mean_3f']:.6f} ({met_final['mean_3f']-V10_REF_3F:+.6f}) | "
        f"F1={met_final['fold1']:.6f} vs V10 {V10_REF_F1:.6f} ({met_final['fold1']-V10_REF_F1:+.6f}) => "
        f"{'PASS (PROMOTE TO FULL EXPORT)' if passed else 'FAIL (STOP BEFORE EXPORT)'}",
        flush=True,
    )
    return cfg_v11, passed


def prm_val(best_tuple):
    return best_tuple[2]


# =============================================================================
# STAGE 5: FULL-DATA 2-SEED RETRAINING & SUBMISSION V11 EXPORT
# =============================================================================
def stage_full(cfg: Optional[Dict] = None):
    t_all = time.time()
    if cfg is None:
        with open(WORK_DIR / "ensemble_config_v11.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

    if not (cfg["lofo_mean_5f"] < V10_REF_5F and cfg["lofo_folds"][0] <= V10_REF_F1):
        raise RuntimeError(
            f"Hard Gate Blocked Export: V11 5F={cfg['lofo_mean_5f']:.6f}, F1={cfg['lofo_folds'][0]:.6f} "
            f"did not beat V10 ({V10_REF_5F:.6f} / {V10_REF_F1:.6f})."
        )

    active: List[str] = cfg["active_pillars"]
    missing = [p for p in active if not _test_file_for(p).exists()]
    print(f"\n=== [V11 STAGE 5] FULL-DATA RETRAINING ({len(active)} active, cached={len(active)-len(missing)}, train={missing}) ===", flush=True)

    raw_test, test_keys = _load_raw_test_keys()
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    dense_set = set(cfg["dense_staple_families"])
    target_doy = int(pd.Timestamp("2017-08-24").dayofyear)

    if missing:
        if P35_NAME in missing:
            T_tf = _build_p35_tensors(promo_mode="test_fix", raw_train_override=raw_train)
            y_hat_te = _fit_predict_p35_cutoff(T_tf, T_tf["train_end_idx"])
            h_idx = (raw_test["date"] - pd.Timestamp("2017-08-16")).dt.days.to_numpy()
            si_idx = np.array([T_tf["skey_map"][(int(st), str(f))][0] for st, f in zip(raw_test["store_nbr"], raw_test["family"])])
            fi_idx = np.array([T_tf["skey_map"][(int(st), str(f))][1] for st, f in zip(raw_test["store_nbr"], raw_test["family"])])
            align_and_save_test(P35_NAME, raw_test, y_hat_te[h_idx, si_idx, fi_idx], test_keys)
            del T_tf
            gc.collect()

        need_panel_pillars = [p for p in missing if p != P35_NAME]
        if need_panel_pillars:
            panel_tf = build_base_panel_v11("data", promo_mode="test_fix", med_cutoff="2017-05-01")
            cc = panel_tf["cat_cols"]

            rec_need = [p for p in (P37_NAME, P38_NAME) if p in need_panel_pillars]
            if rec_need:
                tr_h1, _, _, _ = extract_horizon_features_v4(
                    panel_tf, horizon=1, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
                )
                tr_h1 = tr_h1.iloc[build_clean_train_mask(tr_h1, drop_pre_books=True, drop_pre_liquor_sun=True)].reset_index(drop=True)
                for pname in rec_need:
                    t0 = time.time()
                    seed_preds, tk_ref = [], None
                    for sd in (6237, 7237):
                        pfn = (
                            _fit_p37_xgb_rec(tr_h1, G_V10_FEATS, target_doy, sd)
                            if pname == P37_NAME
                            else _fit_p38_lgb_lt_rec(tr_h1, G_V10_FEATS, cc, target_doy, sd)
                        )
                        pr, tk = run_honest_recursive_rollout(panel_tf, "2017-08-16", "2017-08-31", G_V10_FEATS, pfn)
                        seed_preds.append(pr)
                        tk_ref = tk
                        del pfn
                        gc.collect()
                    align_and_save_test(pname, tk_ref, np.mean(seed_preds, axis=0), test_keys)
                    print(f"  {pname} full-data done in {time.time() - t0:.1f}s (2 seeds)", flush=True)
                del tr_h1
                gc.collect()

            sp_need = [p for p in (P36A_NAME, P36B_NAME) if p in need_panel_pillars]
            if sp_need:
                fc_sp = list(G_V10_FEATS) + ["horizon"] + SPARSE18_SURGICAL_FEATS
                keep_base = list(dict.fromkeys(list(G_V10_FEATS) + ["horizon", "date", "sales", "log_sales"]))
                te_ex, _ = extract_eval_exact_horizon(panel_tf, "2017-08-16", "2017-08-31", val_end_date="2017-08-31")
                te_sp_full = add_sparse18_surgical_features(te_ex[~te_ex["family"].astype(str).isin(dense_set)].copy())
                te_sp_full["d_off"] = (te_sp_full["date"] - pd.Timestamp("2017-08-16")).dt.days + 1
                te_dn_stub = te_ex[te_ex["family"].astype(str).isin(dense_set)][["date", "store_nbr", "family"]].copy()

                res_df = {p: [te_dn_stub] for p in sp_need}
                res_pr = {p: [np.zeros(len(te_dn_stub), dtype=np.float64)] for p in sp_need}
                for b_name, train_hs, eval_ds, stride in HORIZON_BUCKETS_4BW_EXACT:
                    tr_pool = _extract_sparse_bucket_pool(panel_tf, train_hs, stride, keep_base, dense_set)
                    cat_dtypes = {c: tr_pool[c].dtype for c in cc if c in fc_sp}
                    te_sub = te_sp_full[te_sp_full["d_off"].isin(eval_ds)].copy()
                    for c, dt in cat_dtypes.items():
                        te_sub[c] = te_sub[c].astype(dt)
                    w = seasonal_exp_decay_v11(tr_pool["date"], target_doy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)
                    for pname in sp_need:
                        ps = [
                            (
                                _fit_predict_p36a_xgb(tr_pool, te_sub, fc_sp, w, sd)
                                if pname == P36A_NAME
                                else _fit_predict_p36b_lgb_lt(tr_pool, te_sub, fc_sp, cc, w, sd)
                            )
                            for sd in (7136, 8136)
                        ]
                        res_df[pname].append(te_sub[["date", "store_nbr", "family"]])
                        res_pr[pname].append(np.mean(ps, axis=0))
                    del tr_pool
                    gc.collect()
                for pname in sp_need:
                    align_and_save_test(pname, pd.concat(res_df[pname], ignore_index=True), np.concatenate(res_pr[pname]), test_keys)

            del panel_tf
            gc.collect()

    # Assemble final V11 ensemble
    test_cols = {p: np.load(_test_file_for(p)).astype(np.float64) for p in active}
    X_test = np.column_stack([test_cols[p] for p in active])
    d_off_te = ((raw_test["date"] - pd.Timestamp("2017-08-16")).dt.days + 1).to_numpy()
    is_dense_te = raw_test["family"].isin(dense_set).to_numpy()
    alpha_m3 = float(cfg["params"]["alpha_m3"])
    w_h = cfg["weights_by_horizon"]
    w_rh = cfg["weights_by_regime_horizon"]

    pred_log = np.zeros(len(raw_test), dtype=np.float64)
    for bname, ds in HORIZON_GROUPS:
        mh = np.isin(d_off_te, ds)
        p_m2 = np.zeros(mh.sum(), dtype=np.float64)
        if alpha_m3 < 1.0:
            wv_m2 = np.array([w_h[bname][p] for p in active], dtype=np.float64)
            p_m2 = np.clip(X_test[mh] @ wv_m2, 0.0, None)
        p_m3 = np.zeros(mh.sum(), dtype=np.float64)
        if alpha_m3 > 0.0:
            for rname, rflag in [("dense", True), ("sparse", False)]:
                mr_sub = is_dense_te[mh] == rflag
                wv_m3 = np.array([w_rh[rname][bname][p] for p in active], dtype=np.float64)
                p_m3[mr_sub] = np.clip(X_test[mh][mr_sub] @ wv_m3, 0.0, None)
        pred_log[mh] = (1.0 - alpha_m3) * p_m2 + alpha_m3 * p_m3

    # Strict causal zero_90d_excl_school + accepted LOFO calibration
    cut_dt = pd.Timestamp("2017-08-16") - pd.Timedelta(days=90)
    ssum = raw_train[raw_train["date"] >= cut_dt].groupby(["store_nbr", "family"])["sales"].sum()
    z_keys = set(ssum[ssum <= 1e-6].index)
    z_mask = np.array([((int(st), str(fam)) in z_keys) and (str(fam) != "SCHOOL AND OFFICE SUPPLIES") for st, fam in zip(raw_test["store_nbr"], raw_test["family"])])
    pred_log[z_mask] = 0.0
    pred_log = _apply_cal_params(pred_log, is_dense_te, cfg["calibration"])
    pred_log[z_mask] = 0.0

    pred_sales = np.clip(np.expm1(pred_log), 0.0, None)
    sub_out = pd.DataFrame({"id": raw_test["id"].to_numpy(), "sales": pred_sales})
    out_path = Path("submissions/submission_v11_leap.csv")
    sub_out.to_csv(out_path, index=False)
    print(f"\n[EXPORTED] {out_path} (rows={len(sub_out)}, mean={pred_sales.mean():.2f}, sum={pred_sales.sum():,.1f}, zeros={(pred_sales==0).sum()})")

    # Physics Diff Audit: V11 vs V10 & V6
    v10 = pd.read_csv("submissions/submission_v10_breakthrough.csv").sort_values("id").reset_index(drop=True)
    v6 = pd.read_csv("submissions/submission_v6_grandmaster.csv").sort_values("id").reset_index(drop=True)
    l11 = np.log1p(sub_out["sales"].to_numpy())
    l10 = np.log1p(v10["sales"].to_numpy())
    l6 = np.log1p(v6["sales"].to_numpy())
    print("\n=== V11 vs V10 / V6 PHYSICS DIFF AUDIT ===")
    print(f"  corr_log1p(V11, V10) = {np.corrcoef(l11, l10)[0,1]:.6f} | mean|diff log1p(V11,V10)| = {np.mean(np.abs(l11-l10)):.5f}")
    print(f"  corr_log1p(V11, V6)  = {np.corrcoef(l11, l6)[0,1]:.6f} | mean|diff log1p(V11,V6)|  = {np.mean(np.abs(l11-l6)):.5f}")

    comp = raw_test[["date", "store_nbr", "family"]].copy()
    comp["v10"] = v10["sales"].to_numpy()
    comp["v11"] = sub_out["sales"].to_numpy()
    for st in (18, 25, 52):
        act16 = raw_train[(raw_train["store_nbr"] == st) & (raw_train["date"] >= "2017-07-31")]["sales"].sum()
        p10 = comp[comp["store_nbr"] == st]["v10"].sum()
        p11 = comp[comp["store_nbr"] == st]["v11"].sum()
        print(f"  Store {st}: Jul31-Aug15={act16:,.0f} | V10={p10:,.0f} ({p10/act16:.3f}x) | V11={p11:,.0f} ({p11/act16:.3f}x)")

    sch = comp[comp["family"] == "SCHOOL AND OFFICE SUPPLIES"]
    print(f"  SCHOOL Total/day: V10={sch['v10'].sum()/16.0:,.1f} | V11={sch['v11'].sum()/16.0:,.1f}")
    print(f"  2017-08-16 Day-1 Total: V10={comp[comp['date']=='2017-08-16']['v10'].sum():,.0f} | V11={comp[comp['date']=='2017-08-16']['v11'].sum():,.0f}")
    print(f"\n=== V11 GRANDMASTER LEAP STAGE COMPLETE in {(time.time() - t_all)/60.0:.1f} min ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "p35", "rec", "sparse", "opt", "full"])
    args = ap.parse_args()

    keys_list = ensure_canonical_fold_keys("data")
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    dense_set = set(compute_dense_staple_families(raw_train))

    if args.stage in ("all", "p35"):
        stage_p35(keys_list)

    panel_v11 = None
    if args.stage in ("all", "rec", "sparse"):
        need_rec = args.stage in ("all", "rec") and any(not is_pillar_cached(p) for p in (P37_NAME, P38_NAME))
        need_sp = args.stage in ("all", "sparse") and any(not is_pillar_cached(p) for p in (P36A_NAME, P36B_NAME))
        if need_rec or need_sp:
            panel_v11 = build_base_panel_v11("data", promo_mode="raw", med_cutoff="2017-05-01")

    if args.stage in ("all", "rec") and panel_v11 is not None:
        stage_rec(panel_v11, keys_list)
    elif args.stage == "rec":
        print("  [SKIP] Recursive pillars already cached.")

    if args.stage in ("all", "sparse") and panel_v11 is not None:
        stage_sparse(panel_v11, keys_list, dense_set)
    elif args.stage == "sparse":
        print("  [SKIP] Sparse18 pillars already cached.")

    if panel_v11 is not None:
        del panel_v11
        gc.collect()

    if args.stage in ("all", "opt"):
        cfg, passed = stage_opt(keys_list, dense_set)
        if args.stage == "all":
            if passed:
                stage_full(cfg)
            else:
                print("\n[STOPPED] V11 Promotion Gate did NOT pass. Submission not exported.", flush=True)
                sys.exit(2)
    elif args.stage == "full":
        stage_full(None)


if __name__ == "__main__":
    main()
