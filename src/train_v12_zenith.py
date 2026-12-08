"""
Store Sales V12 Zenith Pipeline
===============================
Targets genuine further CV/LB improvement beyond V11 (5F=0.373279 / F1=0.375873):
  1. Stage `p39`        : P39_FootTraffic_PromoShift_Spatial_Ridge (2-Stage Out-of-Fold
                          Store Foot-Traffic Forecaster on transactions.csv + Origin-to-Target
                          Promo Shift + Spatial-Temporal 1,782x16 Multi-Output Ridge)
                          + 100x future-sales/transactions mutation zero-leakage test.
  2. Stage `exact16`    : P40_XGB_GPU_Exact16H_Hurdle_Seas & P41_XGB_GPU_Exact16H_Direct_Seas
                          (Dedicated per-horizon h=1..16 models eliminating sawtooth bucket bias
                           + Pure Direct log1p(sales) RMSE breaking 94.6% Hurdle homogeneity).
  3. Stage `direct_div` : P42_LGB_LinTree_Direct_4BW_Seas & P43_CB_GPU_Direct_3WPool_Seas
                          (Direct-RMSE Piecewise-Linear Trees & CatBoost GPU diversity).
  4. Stage `dl`         : P44_DL_Seq2Seq_Seas_V12 (Seasonally weighted, closure-interpolated,
                          YoY + promo-shift enriched 16-day PyTorch TCN+DLinear Forecaster).
  5. Stage `opt`        : Convex Simplex LOFO Meta-Optimizer + Causal School-Gate Check +
                          Strictly-LOFO Calibration Gate + Hard Promotion Gate (< V11 5F & F1).
  6. Stage `full`       : Full-Data 2-Seed Retraining (promo_mode='test_fix'), Export of
                          submissions/submission_v12_zenith.csv & V12 vs V11/V10/V6 Physics Audit.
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
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostRegressor, Pool
from scipy.optimize import minimize

torch.set_num_threads(16)

from src.cv_utils_v6 import (
    FOLDS,
    OOF_DIR,
    TEST_DIR,
    WORK_DIR,
    align_and_save_oof,
    ensure_canonical_fold_keys,
    is_pillar_cached,
    log_pillar_summary,
    patch_boundary_promo_leads,
)
from src.features_v2 import STORE_OPENINGS
from src.features_v4 import build_clean_train_mask, extract_eval_exact_horizon, extract_horizon_features_v4
from src.features_v5_surgical import G_V10_FEATS
from src.features_v11_closure import build_base_panel_v11, seasonal_exp_decay_v11
from src.optimize_ensemble_v10 import HORIZON_GROUPS, _eval_fold_metrics, _solve_simplex_l2, compute_dense_staple_families
from src.train_cv_gpu_pillars_v6 import add_cb_interactions
from src.train_cv_v10_breakthrough import HORIZON_BUCKETS_3W_CB, HORIZON_BUCKETS_4BW_EXACT, extract_bucket_pool
from src.train_full_v6_grandmaster import align_and_save_test
from src.train_v11_grandmaster_leap import _apply_cal_params, _build_p35_tensors, _test_file_for
from src.validation import compute_rmsle

TMP_V12 = WORK_DIR / "_tmp_v12"
TMP_V12.mkdir(parents=True, exist_ok=True)

P39_NAME = "P39_FootTraffic_PromoShift_Spatial_Ridge"
P40_NAME = "P40_XGB_GPU_Exact16H_Hurdle_Seas"
P41_NAME = "P41_XGB_GPU_Exact16H_Direct_Seas"
P42_NAME = "P42_LGB_LinTree_Direct_4BW_Seas"
P43_NAME = "P43_CB_GPU_Direct_3WPool_Seas"
P44_NAME = "P44_DL_Seq2Seq_Seas_V12"

V11_REF_5F = 0.3732793785592102
V11_REF_3F = 0.37336560708115024
V11_REF_F1 = 0.3758728442581768


def _load_raw_test_keys() -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    raw_test["store_nbr"] = raw_test["store_nbr"].astype(np.int32)
    raw_test["family"] = raw_test["family"].astype(str)
    return raw_test, raw_test[["id", "date", "store_nbr", "family"]].copy()


# =============================================================================
# STAGE 1: P39_FootTraffic_PromoShift_Spatial_Ridge (2-Stage OOF Foot Traffic)
# =============================================================================
def _build_p39_data(
    promo_mode: str = "raw",
    raw_train_override: Optional[pd.DataFrame] = None,
    raw_trans_override: Optional[pd.DataFrame] = None,
) -> Dict:
    T = _build_p35_tensors(promo_mode=promo_mode, raw_train_override=raw_train_override)
    raw_trans = raw_trans_override if raw_trans_override is not None else pd.read_csv("data/transactions.csv", parse_dates=["date"])
    tr_piv = raw_trans.pivot(index="date", columns="store_nbr", values="transactions").reindex(
        index=T["all_dates"], columns=T["stores"]
    )
    T["tr_mat_raw"] = tr_piv.to_numpy(dtype=np.float32, copy=True)

    n_dates, n_stores, n_fams = T["n_dates"], T["n_stores"], T["n_fams"]
    P3 = T["P3"]
    T["P_rm14"] = (
        pd.DataFrame(P3.reshape(n_dates, -1)).rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32).reshape(n_dates, n_stores, n_fams)
    )
    FamP = P3.mean(axis=1, keepdims=True)
    T["FamP"] = FamP
    T["FamP_rm14"] = pd.DataFrame(FamP[:, 0, :]).rolling(14, min_periods=1).mean().to_numpy(dtype=np.float32)[:, None, :]
    return T


def _fit_predict_p39_cutoff(T: Dict, t_orig_va: int) -> np.ndarray:
    all_dates = T["all_dates"]
    stores, fams = T["stores"], T["fams"]
    n_dates, n_stores, n_fams, n_series = T["n_dates"], T["n_stores"], T["n_fams"], T["n_series"]
    is_jan1, is_dec25 = T["is_jan1"], T["is_dec25"]

    tc = np.full((n_dates, n_stores), np.nan, dtype=np.float32)
    sub_r = T["tr_mat_raw"][: t_orig_va + 1]
    tc[: t_orig_va + 1] = np.where((~np.isnan(sub_r)) & (sub_r > 0), np.log1p(sub_r), np.nan)
    tc[is_jan1 | is_dec25, :] = np.nan

    mat_clean = np.full((n_dates, n_series), np.nan, dtype=np.float32)
    mat_clean[: t_orig_va + 1] = np.log1p(T["sales_mat"][: t_orig_va + 1])
    mat_clean[is_jan1 | is_dec25, :] = np.nan
    store_open_mat = np.ones((n_dates, n_stores), dtype=bool)
    store_open_mat[is_jan1 | is_dec25, :] = False

    for si, st in enumerate(stores):
        scols = T["st_ids"] == st
        st_s = T["st_sum_mat"][:, si]
        pos = st_s[: t_orig_va + 1]
        med = float(np.median(pos[pos > 0])) if (pos > 0).any() else 0.0
        open_dt = pd.Timestamp(STORE_OPENINGS.get(int(st), "2013-01-01"))
        bad = (np.arange(n_dates) <= t_orig_va) & ((all_dates < open_dt) | (st_s <= 1e-3) | (st_s < 0.15 * med))
        tc[bad, si] = np.nan
        mat_clean[np.ix_(bad, scols)] = np.nan
        store_open_mat[bad, si] = False

    ti = tc.copy()
    mat_imp = mat_clean.copy()
    for t in range(t_orig_va + 1):
        na_t = np.isnan(ti[t])
        if na_t.any():
            fl = np.full(int(na_t.sum()), np.nan, dtype=np.float32)
            for lag in (7, 14, 21, 28, 1):
                if t - lag >= 0:
                    c = ti[t - lag, na_t]
                    nd = np.isnan(fl)
                    fl[nd] = c[nd]
            ti[t, na_t] = np.nan_to_num(fl, nan=7.0)
        na_m = np.isnan(mat_imp[t])
        if na_m.any():
            fl2 = np.full(int(na_m.sum()), np.nan, dtype=np.float32)
            for lag in (7, 14, 21, 28, 1):
                if t - lag >= 0:
                    c2 = mat_imp[t - lag, na_m]
                    nd2 = np.isnan(fl2)
                    fl2[nd2] = c2[nd2]
            mat_imp[t, na_m] = np.nan_to_num(fl2, nan=0.0)
    ti[t_orig_va + 1 :] = 0.0
    mat_imp[t_orig_va + 1 :] = 0.0

    # Stage-1 Causal 5-Block Out-of-Fold Foot-Traffic Forecaster
    t_df = pd.DataFrame(ti)
    t_ewm15 = t_df.ewm(alpha=0.15, min_periods=1).mean().to_numpy(dtype=np.float32)
    t_dow = np.zeros_like(ti)
    ws = np.zeros((n_dates, 1), dtype=np.float32)
    for m, wt in enumerate([0.35, 0.25, 0.18, 0.12, 0.10]):
        sh = t_df.shift(7 * m).to_numpy(dtype=np.float32)
        v = ~np.isnan(sh)
        t_dow += np.where(v, sh * wt, 0.0)
        ws += wt * (np.arange(n_dates)[:, None] >= 7 * m)
    t_dow /= np.maximum(ws, 1e-6)
    t_yoy = np.nan_to_num(t_df.shift(364).to_numpy(dtype=np.float32), nan=0.0)
    t_city = ti @ T["W_city"].T

    t_start = T["date_to_idx"][pd.Timestamp("2014-06-01")]
    tr_origs = np.arange(t_start, t_orig_va - 15)
    vo = np.ones(len(tr_origs), dtype=bool)
    for h in range(1, 17):
        vo &= (~is_jan1[tr_origs + h]) & (~is_dec25[tr_origs + h])
    tr_origs = tr_origs[vo]
    To = len(tr_origs)
    st_oh = np.eye(n_stores, dtype=np.float32)

    def _mkX_tr(origs: np.ndarray) -> np.ndarray:
        No = len(origs)
        cal = np.hstack([
            np.eye(7, dtype=np.float32)[T["dow"][origs]],
            np.column_stack([T["is_pay"][origs + h] for h in range(1, 17)]),
            np.column_stack([T["is_post_pay"][origs + h] for h in range(1, 17)]),
            np.column_stack([T["is_nat"][origs + h] for h in range(1, 17)]),
            np.column_stack([T["is_nat_eve"][origs + h] for h in range(1, 17)]),
        ]).astype(np.float32)
        return np.concatenate([
            np.stack([ti[origs - k] for k in range(14)], axis=-1),
            np.stack([t_dow[origs - k] for k in range(7)], axis=-1),
            np.stack([t_city[origs - k] for k in (0, 1, 7)], axis=-1),
            t_ewm15[origs, :, None],
            np.stack([t_yoy[origs + h] for h in (1, 8, 16)], axis=-1),
            np.stack([T["st_promo_sum"][origs + h] for h in range(1, 17)], axis=-1),
            np.stack([T["st_hol"][origs + h] for h in range(1, 17)], axis=-1),
            np.broadcast_to(cal[:, None, :], (No, n_stores, cal.shape[1])),
            np.broadcast_to(st_oh[None, :, :], (No, n_stores, n_stores)),
        ], axis=-1).reshape(No * n_stores, -1)

    age = (t_orig_va - tr_origs).astype(np.float64)
    csim = np.maximum(0.0, np.cos(2 * np.pi * (T["doy"][tr_origs + 8] - T["doy"][t_orig_va + 8]) / 365.25))
    wo_tr = np.exp(-np.log(2.0) * age / 210.0) * (1.0 + 2.0 * (csim ** 2))
    wo_tr = np.where(T["is_eq"][tr_origs + 8] > 0.5, wo_tr * 0.25, wo_tr)
    wo_tr = np.where(T["dow"][tr_origs] == T["dow"][t_orig_va], wo_tr * 15.0, wo_tr)
    open_tr_m = store_open_mat[tr_origs].astype(np.float32)
    for h in range(1, 17):
        open_tr_m *= store_open_mat[tr_origs + h].astype(np.float32)

    Xtr_t = _mkX_tr(tr_origs)
    Xva_t = _mkX_tr(np.array([t_orig_va]))
    Ytr_t = np.stack([ti[tr_origs + h] for h in range(1, 17)], axis=-1).reshape(To * n_stores, 16)
    wft = (wo_tr[:, None] * open_tr_m).reshape(-1)

    hat_tr_tr = np.zeros((To, n_stores, 16), dtype=np.float32)
    blk_edges = np.linspace(0, To, 6, dtype=int)
    for bi in range(5):
        b0, b1 = blk_edges[bi], blk_edges[bi + 1]
        tr_mb = np.ones(To, dtype=bool)
        tr_mb[max(0, b0 - 16) : min(To, b1 + 16)] = False
        rm = np.repeat(tr_mb, n_stores) & (wft > 1e-8)
        swb = np.sqrt(wft[rm] / np.mean(wft[rm])).astype(np.float32)[:, None]
        Xwbb = np.hstack([Xtr_t[rm] * swb, swb])
        XtXb = (Xwbb.T @ Xwbb).astype(np.float64)
        rdb = np.full(XtXb.shape[0], 140.0)
        rdb[-1] = 1e-6
        XtXb[np.diag_indices_from(XtXb)] += rdb
        Bb = np.linalg.solve(XtXb, (Xwbb.T @ (Ytr_t[rm] * swb)).astype(np.float64))
        va_sl = np.hstack([Xtr_t[b0 * n_stores : b1 * n_stores], np.ones(((b1 - b0) * n_stores, 1), dtype=np.float32)])
        hat_tr_tr[b0:b1] = np.clip(va_sl.astype(np.float64) @ Bb, 0.0, None).reshape(b1 - b0, n_stores, 16).astype(np.float32)

    kpt = wft > 1e-8
    swt = np.sqrt(wft[kpt] / np.mean(wft[kpt])).astype(np.float32)[:, None]
    Xwbt = np.hstack([Xtr_t[kpt] * swt, swt])
    XtXt = (Xwbt.T @ Xwbt).astype(np.float64)
    rdt = np.full(XtXt.shape[0], 140.0)
    rdt[-1] = 1e-6
    XtXt[np.diag_indices_from(XtXt)] += rdt
    Bt = np.linalg.solve(XtXt, (Xwbt.T @ (Ytr_t[kpt] * swt)).astype(np.float64))
    hat_tr_va = (
        np.clip(np.hstack([Xva_t, np.ones((n_stores, 1), dtype=np.float32)]).astype(np.float64) @ Bt, 0.0, None)
        .reshape(1, n_stores, 16)
        .astype(np.float32)
    )

    # Stage-2 Spatial-Temporal 1,782x16 Multi-Output Sales Ridge
    S3 = mat_imp.reshape(n_dates, n_stores, n_fams)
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
        v = ~np.isnan(sh)
        dow_ewm += np.where(v, sh * wt, 0.0)
        wsum += wt * (np.arange(n_dates)[:, None] >= 7 * m)
    dow_ewm = (dow_ewm / np.maximum(wsum, 1e-6)).reshape(n_dates, n_stores, n_fams)

    S_clean_df = pd.DataFrame(mat_clean)

    def _yoy_c(l1: int, l2: int) -> np.ndarray:
        v1 = S_df.shift(l1).to_numpy(dtype=np.float32)
        c1 = S_clean_df.shift(l1).to_numpy(dtype=np.float32)
        c2 = S_clean_df.shift(l2).to_numpy(dtype=np.float32)
        return np.nan_to_num(
            np.where(np.isnan(c1) & (~np.isnan(c2)), 0.5 * np.nan_to_num(v1, nan=c2) + 0.5 * c2, v1), nan=0.0
        ).reshape(n_dates, n_stores, n_fams)

    yoy3 = (_yoy_c(357, 721) + _yoy_c(364, 728) + _yoy_c(371, 735)) / 3.0
    S_city = np.einsum("ij,tjf->tif", T["W_city"], S3)
    S_clus = np.einsum("ij,tjf->tif", T["W_clus"], S3)
    S_type = np.einsum("ij,tjf->tif", T["W_type"], S3)
    S_fam_mean = S3.mean(axis=1, keepdims=True)
    St_city_traf = st_mean_log @ T["W_city"].T

    M_hist = mat_imp[t_start : t_orig_va + 1] - ewm15[t_start : t_orig_va + 1].reshape(-1, n_series)
    _, _, Vt = np.linalg.svd(M_hist[::2], full_matrices=False)
    V16 = Vt[:16].T.astype(np.float32)
    F16 = ((mat_imp - ewm15.reshape(n_dates, n_series)) @ V16).astype(np.float32)

    cal_orig_tr = np.hstack([
        np.eye(7, dtype=np.float32)[T["dow"][tr_origs]],
        np.column_stack([T["is_pay"][tr_origs + h] for h in range(1, 17)]),
        np.column_stack([T["is_post_pay"][tr_origs + h] for h in range(1, 17)]),
        np.column_stack([T["is_nat"][tr_origs + h] for h in range(1, 17)]),
        np.column_stack([T["is_nat_eve"][tr_origs + h] for h in range(1, 17)]),
        np.column_stack([np.sin(2 * np.pi * k * T["doy"][tr_origs + 8] / 365.25) for k in (1, 2, 3)]),
        np.column_stack([np.cos(2 * np.pi * k * T["doy"][tr_origs + 8] / 365.25) for k in (1, 2, 3)]),
        F16[tr_origs], F16[tr_origs - 1], F16[tr_origs - 7],
    ]).astype(np.float32)
    cal_orig_va = np.hstack([
        np.eye(7, dtype=np.float32)[T["dow"][[t_orig_va]]],
        np.column_stack([T["is_pay"][[t_orig_va + h]] for h in range(1, 17)]),
        np.column_stack([T["is_post_pay"][[t_orig_va + h]] for h in range(1, 17)]),
        np.column_stack([T["is_nat"][[t_orig_va + h]] for h in range(1, 17)]),
        np.column_stack([T["is_nat_eve"][[t_orig_va + h]] for h in range(1, 17)]),
        np.column_stack([np.sin(2 * np.pi * k * T["doy"][[t_orig_va + 8]] / 365.25) for k in (1, 2, 3)]),
        np.column_stack([np.cos(2 * np.pi * k * T["doy"][[t_orig_va + 8]] / 365.25) for k in (1, 2, 3)]),
        F16[[t_orig_va]], F16[[t_orig_va - 1]], F16[[t_orig_va - 7]],
    ]).astype(np.float32)

    st_tr = np.concatenate([
        np.stack([st_mean_log[tr_origs - k] for k in (0, 1, 2, 3, 6, 7, 14)], axis=-1),
        np.stack([St_city_traf[tr_origs - k] for k in (0, 7)], axis=-1),
        np.stack([T["st_promo_sum"][tr_origs + h] for h in range(1, 17)], axis=-1),
        np.stack([T["st_hol"][tr_origs + h] for h in range(1, 17)], axis=-1),
        hat_tr_tr,
        hat_tr_tr - t_ewm15[tr_origs, :, None],
    ], axis=-1).astype(np.float32)
    st_va = np.concatenate([
        np.stack([st_mean_log[[t_orig_va - k]] for k in (0, 1, 2, 3, 6, 7, 14)], axis=-1),
        np.stack([St_city_traf[[t_orig_va - k]] for k in (0, 7)], axis=-1),
        np.stack([T["st_promo_sum"][[t_orig_va + h]] for h in range(1, 17)], axis=-1),
        np.stack([T["st_hol"][[t_orig_va + h]] for h in range(1, 17)], axis=-1),
        hat_tr_va,
        hat_tr_va - t_ewm15[[t_orig_va], :, None],
    ], axis=-1).astype(np.float32)

    configs = [(0.40, 10.0, 140.0, 240.0), (0.60, 20.0, 220.0, 210.0)]
    w_cfgs = []
    for _, db, _, hl in configs:
        wo = np.exp(-np.log(2.0) * age / hl) * (1.0 + 2.0 * (csim ** 2))
        wo = np.where(T["is_eq"][tr_origs + 8] > 0.5, wo * 0.25, wo)
        wo = np.where(T["dow"][tr_origs] == T["dow"][t_orig_va], wo * db, wo)
        w_cfgs.append(wo)

    cal_rep_tr = np.broadcast_to(cal_orig_tr[:, None, :], (To, n_stores, cal_orig_tr.shape[1]))
    cal_rep_va = np.broadcast_to(cal_orig_va[:, None, :], (1, n_stores, cal_orig_va.shape[1]))
    st_oh_tr = np.broadcast_to(st_oh[None, :, :], (To, n_stores, n_stores))
    d_tr_arr = np.repeat(all_dates[tr_origs], n_stores)
    P3, P_rm14, FamP, FamP_rm14 = T["P3"], T["P_rm14"], T["FamP"], T["FamP_rm14"]

    y_hat_all = np.zeros((16, n_stores, n_fams), dtype=np.float64)
    for f_i in range(n_fams):
        own_tr = np.stack([S3[tr_origs - k, :, f_i] for k in range(21)], axis=-1)
        own_va = np.stack([S3[[t_orig_va - k], :, f_i] for k in range(21)], axis=-1)
        dow7_tr = np.stack([dow_ewm[tr_origs - k, :, f_i] for k in range(7)], axis=-1)
        dow7_va = np.stack([dow_ewm[[t_orig_va - k], :, f_i] for k in range(7)], axis=-1)
        if fams[f_i] == "SCHOOL AND OFFICE SUPPLIES":
            sch_tr = np.stack([T["sch_mat"][tr_origs + h] * P3[tr_origs + h, :, f_i] for h in (1, 8, 16)], axis=-1)
            sch_va = np.stack([T["sch_mat"][[t_orig_va + h]] * P3[[t_orig_va + h], :, f_i] for h in (1, 8, 16)], axis=-1)
        else:
            sch_tr = np.zeros((To, n_stores, 3), dtype=np.float32)
            sch_va = np.zeros((1, n_stores, 3), dtype=np.float32)
        p_orig_tr = P_rm14[tr_origs, :, f_i]
        p_orig_va = P_rm14[[t_orig_va], :, f_i]
        fp_orig_tr = np.broadcast_to(FamP_rm14[tr_origs, :, f_i], (To, n_stores))
        fp_orig_va = np.broadcast_to(FamP_rm14[[t_orig_va], :, f_i], (1, n_stores))

        peer_tr = np.stack(
            [S_city[tr_origs - k, :, f_i] for k in (0, 1, 7, 14, 20)]
            + [S_clus[tr_origs - k, :, f_i] for k in (0, 7, 14)]
            + [S_type[tr_origs - k, :, f_i] for k in (0, 7)]
            + [np.broadcast_to(S_fam_mean[tr_origs - k, :, f_i], (To, n_stores)) for k in (0, 1, 7, 14)]
            + [ewm30[tr_origs, :, f_i], ewm15[tr_origs, :, f_i], ewm05[tr_origs, :, f_i], rm28[tr_origs, :, f_i], Z_ewm[tr_origs, :, f_i], p_orig_tr, fp_orig_tr]
            + [yoy3[tr_origs + h, :, f_i] for h in range(1, 17)]
            + [P3[tr_origs + h, :, f_i] for h in range(1, 17)]
            + [P3[tr_origs + h, :, f_i] - p_orig_tr for h in (1, 8, 16)]
            + [np.broadcast_to(FamP[tr_origs + h, :, f_i], (To, n_stores)) - fp_orig_tr for h in (1, 8, 16)]
            + [T["P_city"][tr_origs + h, :, f_i] for h in (1, 4, 8, 12, 16)],
            axis=-1,
        )
        peer_va = np.stack(
            [S_city[[t_orig_va - k], :, f_i] for k in (0, 1, 7, 14, 20)]
            + [S_clus[[t_orig_va - k], :, f_i] for k in (0, 7, 14)]
            + [S_type[[t_orig_va - k], :, f_i] for k in (0, 7)]
            + [np.broadcast_to(S_fam_mean[[t_orig_va - k], :, f_i], (1, n_stores)) for k in (0, 1, 7, 14)]
            + [ewm30[[t_orig_va], :, f_i], ewm15[[t_orig_va], :, f_i], ewm05[[t_orig_va], :, f_i], rm28[[t_orig_va], :, f_i], Z_ewm[[t_orig_va], :, f_i], p_orig_va, fp_orig_va]
            + [yoy3[[t_orig_va + h], :, f_i] for h in range(1, 17)]
            + [P3[[t_orig_va + h], :, f_i] for h in range(1, 17)]
            + [P3[[t_orig_va + h], :, f_i] - p_orig_va for h in (1, 8, 16)]
            + [np.broadcast_to(FamP[[t_orig_va + h], :, f_i], (1, n_stores)) - fp_orig_va for h in (1, 8, 16)]
            + [T["P_city"][[t_orig_va + h], :, f_i] for h in (1, 4, 8, 12, 16)],
            axis=-1,
        )

        Xtr = np.concatenate([own_tr, dow7_tr, sch_tr, peer_tr, st_tr, cal_rep_tr, st_oh_tr], axis=-1).reshape(To * n_stores, -1)
        Xva = np.concatenate([own_va, dow7_va, sch_va, peer_va, st_va, cal_rep_va, st_oh[None, :, :]], axis=-1).reshape(n_stores, -1)
        Ytr = np.stack([S3[tr_origs + h, :, f_i] for h in range(1, 17)], axis=-1).reshape(To * n_stores, 16)
        Xva_b = np.hstack([Xva, np.ones((n_stores, 1), dtype=np.float32)]).astype(np.float64)

        pred_acc = np.zeros((16, n_stores), dtype=np.float64)
        for ci, (bw, _, alpha, _) in enumerate(configs):
            wf = (w_cfgs[ci][:, None] * open_tr_m).reshape(-1)
            if fams[f_i] == "BOOKS":
                wf = np.where(d_tr_arr < pd.Timestamp("2016-10-08"), 0.0, wf)
            if fams[f_i] == "LIQUOR,WINE,BEER":
                wf = np.where(d_tr_arr < pd.Timestamp("2016-06-01"), wf * 0.2, wf)
            kp = wf > 1e-8
            wk = wf[kp] / np.mean(wf[kp])
            sw = np.sqrt(wk).astype(np.float32)[:, None]
            Xwb = np.hstack([Xtr[kp] * sw, sw])
            XtX = (Xwb.T @ Xwb).astype(np.float64)
            rd = np.full(XtX.shape[0], float(alpha))
            rd[-1] = 1e-6
            XtX[np.diag_indices_from(XtX)] += rd
            B = np.linalg.solve(XtX, (Xwb.T @ (Ytr[kp] * sw)).astype(np.float64))
            pred_acc += bw * np.clip(Xva_b @ B, 0.0, None).T
        y_hat_all[:, :, f_i] = pred_acc

    return np.clip(y_hat_all, 0.0, None)


def stage_p39(keys_list: List[pd.DataFrame]):
    t0 = time.time()
    print(f"\n=== [V12 STAGE 1] {P39_NAME} (5-Fold CV + 100x Mutation Audit + Full Test) ===", flush=True)
    need_oof = not is_pillar_cached(P39_NAME)
    need_test = not (TEST_DIR / f"{P39_NAME}.npy").exists()
    if not (need_oof or need_test):
        print(f"  [CACHED] {P39_NAME} OOF & Test already exist.", flush=True)
        return

    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    raw_trans = pd.read_csv("data/transactions.csv", parse_dates=["date"])

    if need_oof:
        # Strict 100x future-sales + future-transactions mutation check on Fold 1
        raw_tr_m = raw_train.copy()
        raw_tr_m.loc[raw_tr_m["date"] >= pd.Timestamp("2017-07-31"), "sales"] *= 100.0
        raw_tx_m = raw_trans.copy()
        raw_tx_m.loc[raw_tx_m["date"] >= pd.Timestamp("2017-07-31"), "transactions"] *= 100.0

        T_raw = _build_p39_data("raw", raw_train, raw_trans)
        T_mut = _build_p39_data("raw", raw_tr_m, raw_tx_m)
        t_vs1 = T_raw["date_to_idx"][pd.Timestamp(FOLDS[0][0])]
        yh_orig = _fit_predict_p39_cutoff(T_raw, t_vs1 - 1)
        yh_mut = _fit_predict_p39_cutoff(T_mut, t_vs1 - 1)
        diff = float(np.max(np.abs(yh_orig - yh_mut)))
        print(f"  [ZERO-LEAK AUDIT] P39 100x future sales+transactions mutation diff = {diff:.2e}", flush=True)
        assert diff == 0.0, f"Leakage in P39: diff={diff}"
        del T_mut, raw_tr_m, raw_tx_m
        gc.collect()

        for fi, (vs, ve) in enumerate(FOLDS, 1):
            t_vs = T_raw["date_to_idx"][pd.Timestamp(vs)]
            y_hat = yh_orig if fi == 1 else _fit_predict_p39_cutoff(T_raw, t_vs - 1)
            kdf = keys_list[fi - 1]
            h_idx = (kdf["date"] - pd.Timestamp(vs)).dt.days.to_numpy()
            si_idx = np.array([T_raw["skey_map"][(int(st), str(f))][0] for st, f in zip(kdf["store_nbr"], kdf["family"])])
            fi_idx = np.array([T_raw["skey_map"][(int(st), str(f))][1] for st, f in zip(kdf["store_nbr"], kdf["family"])])
            sc = align_and_save_oof(P39_NAME, fi, kdf, y_hat[h_idx, si_idx, fi_idx], kdf)
            print(f"  {P39_NAME} Fold {fi} RMSLE = {sc:.5f}", flush=True)
        log_pillar_summary(P39_NAME, keys_list, time.time() - t0)
        del T_raw
        gc.collect()

    if need_test:
        T_tf = _build_p39_data("test_fix", raw_train, raw_trans)
        y_hat_te = _fit_predict_p39_cutoff(T_tf, T_tf["train_end_idx"])
        raw_test, test_keys = _load_raw_test_keys()
        h_idx = (raw_test["date"] - pd.Timestamp("2017-08-16")).dt.days.to_numpy()
        si_idx = np.array([T_tf["skey_map"][(int(st), str(f))][0] for st, f in zip(raw_test["store_nbr"], raw_test["family"])])
        fi_idx = np.array([T_tf["skey_map"][(int(st), str(f))][1] for st, f in zip(raw_test["store_nbr"], raw_test["family"])])
        align_and_save_test(P39_NAME, raw_test, y_hat_te[h_idx, si_idx, fi_idx], test_keys)
        del T_tf
        gc.collect()


# =============================================================================
# STAGE 2: EXACT 16-HORIZON XGBOOST CUDA PILLARS (P40 Hurdle & P41 Direct)
# =============================================================================
def _fit_predict_xgb_exact_h(
    tr_df: pd.DataFrame, va_df: pd.DataFrame, feat_cols: List[str], w: np.ndarray, seed: int, direct: bool
) -> np.ndarray:
    p_xgb = {
        "tree_method": "hist", "device": "cuda", "max_cat_to_onehot": 6,
        "subsample": 0.80, "colsample_bytree": 0.58, "min_child_weight": 55,
        "reg_alpha": 1.5, "reg_lambda": 12.0, "max_bin": 256, "verbosity": 0,
    }
    dv = xgb.DMatrix(va_df[feat_cols], enable_categorical=True)
    y_tr = tr_df["log_sales"].to_numpy(dtype=np.float32)

    if direct:
        dd = xgb.QuantileDMatrix(tr_df[feat_cols], label=y_tr, weight=w, enable_categorical=True, max_bin=256)
        md = xgb.train(dict(p_xgb, objective="reg:squarederror", eval_metric="rmse", max_depth=8, learning_rate=0.038, seed=seed), dd, num_boost_round=720)
        pred = np.clip(md.predict(dv).astype(np.float64), 0.0, None)
        del dd, md, dv
        gc.collect()
        return pred

    yb = (tr_df["sales"].to_numpy() > 0).astype(np.float32)
    pm = yb > 0.5
    dc = xgb.QuantileDMatrix(tr_df[feat_cols], label=yb, weight=w, enable_categorical=True, max_bin=256)
    mc = xgb.train(dict(p_xgb, objective="binary:logistic", eval_metric="logloss", max_depth=6, learning_rate=0.045, seed=seed), dc, num_boost_round=340)
    p_pos = mc.predict(dv).astype(np.float64)
    del dc, mc
    dr = xgb.QuantileDMatrix(tr_df.iloc[pm][feat_cols], label=y_tr[pm], weight=w[pm], enable_categorical=True, max_bin=256)
    mr = xgb.train(dict(p_xgb, objective="reg:squarederror", eval_metric="rmse", max_depth=8, learning_rate=0.038, seed=seed + 100), dr, num_boost_round=700)
    mu = np.clip(mr.predict(dv).astype(np.float64), 0.0, None)
    del dr, mr, dv
    gc.collect()
    return p_pos * mu


def _exh_ckpt(pillar: str, h_val: int, fi: int) -> Tuple[Path, Path]:
    return TMP_V12 / f"{pillar}_h{h_val}_f{fi}_keys.pkl", TMP_V12 / f"{pillar}_h{h_val}_f{fi}_pred.npy"


def stage_exact16(panel_v11: Dict, keys_list: List[pd.DataFrame]):
    need = [p for p in (P40_NAME, P41_NAME) if not is_pillar_cached(p)]
    if not need:
        print(f"\n=== [V12 STAGE 2] {P40_NAME} & {P41_NAME} already cached ===", flush=True)
        return

    print(f"\n=== [V12 STAGE 2] Exact-16H Training (G_V10_FEATS + Origin-DOW Boost): {need} ===", flush=True)
    t_all = time.time()
    fc = list(G_V10_FEATS)
    keep_cols = list(dict.fromkeys(fc + ["date", "sales", "log_sales", "is_store_open_day"]))

    for h_val in range(1, 17):
        missing_pairs = [
            (p, fi)
            for p in need
            for fi in range(1, 6)
            if not (_exh_ckpt(p, h_val, fi)[0].exists() and _exh_ckpt(p, h_val, fi)[1].exists())
        ]
        if not missing_pairs:
            print(f"  [Exact h={h_val:2d}] all 5 folds already checkpointed.", flush=True)
            continue

        th_t0 = time.time()
        tr_h, _, _, _ = extract_horizon_features_v4(
            panel_v11, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15", drop_store52_dummy=False
        )
        tr_h = tr_h[keep_cols].copy()

        for fi, (vs, ve) in enumerate(FOLDS, 1):
            todo_p = [p for (p, f_idx) in missing_pairs if f_idx == fi]
            if not todo_p:
                continue
            vs_dt = pd.Timestamp(vs)
            dt_target = vs_dt + pd.Timedelta(days=h_val - 1)
            tdoy = int((vs_dt + pd.Timedelta(days=7)).dayofyear)
            orig_dow = (vs_dt - pd.Timedelta(days=1)).dayofweek
            tr_ve_str = str((vs_dt - pd.Timedelta(days=1)).date())

            va_d = patch_boundary_promo_leads(tr_h[tr_h["date"] == dt_target], panel_v11, ve)
            tr_raw = tr_h[tr_h["date"] < vs_dt]
            cm = build_clean_train_mask(tr_raw, drop_pre_books=True, drop_pre_liquor_sun=True)
            t0_dow = (tr_raw["date"] - pd.Timedelta(days=h_val)).dt.dayofweek.to_numpy()
            d_ord = (tr_raw["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
            cm &= (t0_dow == orig_dow) | (d_ord % 3 == 0)
            tr_sub = patch_boundary_promo_leads(tr_raw.iloc[cm], panel_v11, tr_ve_str)

            w = seasonal_exp_decay_v11(tr_sub["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)
            t0_dow_sub = (tr_sub["date"] - pd.Timedelta(days=h_val)).dt.dayofweek.to_numpy()
            w_dow = np.where(t0_dow_sub == orig_dow, w * 2.0, w).astype(np.float32)

            if P40_NAME in todo_p:
                pr = _fit_predict_xgb_exact_h(tr_sub, va_d, fc, w_dow, seed=7040 + h_val * 10 + fi, direct=False)
                kp, pp = _exh_ckpt(P40_NAME, h_val, fi)
                va_d[["date", "store_nbr", "family"]].to_pickle(kp)
                np.save(pp, pr.astype(np.float32))
            if P41_NAME in todo_p:
                pr = _fit_predict_xgb_exact_h(tr_sub, va_d, fc, w_dow, seed=7041 + h_val * 10 + fi, direct=True)
                kp, pp = _exh_ckpt(P41_NAME, h_val, fi)
                va_d[["date", "store_nbr", "family"]].to_pickle(kp)
                np.save(pp, pr.astype(np.float32))

        del tr_h
        gc.collect()
        print(f"  [Exact h={h_val:2d}/16] finished in {time.time() - th_t0:.1f}s", flush=True)

    for p in need:
        for fi in range(1, 6):
            k_parts, p_parts = [], []
            for h_val in range(1, 17):
                kp, pp = _exh_ckpt(p, h_val, fi)
                k_parts.append(pd.read_pickle(kp))
                p_parts.append(np.load(pp))
            align_and_save_oof(p, fi, pd.concat(k_parts, ignore_index=True), np.concatenate(p_parts), keys_list[fi - 1])
        log_pillar_summary(p, keys_list, time.time() - t_all)


# =============================================================================
# STAGE 3: DIRECT-RMSE LINEARTREE (P42) & CATBOOST GPU DIRECT (P43)
# =============================================================================
def _fit_predict_lgb_lt_direct(
    tr_df: pd.DataFrame, va_df: pd.DataFrame, feat_cols: List[str], cat_cols: List[str], w: np.ndarray, seed: int
) -> np.ndarray:
    cats = [c for c in cat_cols if c in feat_cols]
    num_c = [c for c in feat_cols if c not in cats]
    X_tr = tr_df[feat_cols].copy()
    X_va = va_df[feat_cols].copy()
    meds = X_tr[num_c].median().fillna(0.0)
    X_tr[num_c] = X_tr[num_c].fillna(meds)
    X_va[num_c] = X_va[num_c].fillna(meds)

    dr = lgb.Dataset(
        X_tr, label=tr_df["log_sales"].to_numpy(dtype=np.float32), weight=w, categorical_feature=cats, free_raw_data=True
    )
    mr = lgb.train(
        {
            "objective": "regression", "metric": "rmse", "linear_tree": True, "linear_lambda": 1.5,
            "learning_rate": 0.04, "num_leaves": 63, "max_depth": 8, "feature_fraction": 0.60,
            "bagging_fraction": 0.80, "bagging_freq": 1, "min_data_in_leaf": 200,
            "lambda_l2": 12.0, "random_state": seed, "verbosity": -1, "n_jobs": 16,
        },
        dr,
        num_boost_round=650,
    )
    pred = np.clip(mr.predict(X_va).astype(np.float64), 0.0, None)
    del X_tr, X_va, dr, mr
    gc.collect()
    return pred


def _fit_predict_cb_gpu_direct(
    tr_df: pd.DataFrame, va_df: pd.DataFrame, feat_cols: List[str], cb_cats: List[str], w: np.ndarray, seed: int
) -> np.ndarray:
    pool_va = Pool(va_df[feat_cols], cat_features=cb_cats)
    pool_reg = Pool(
        tr_df[feat_cols], label=tr_df["log_sales"].to_numpy(dtype=np.float32), cat_features=cb_cats, weight=w
    )
    reg = CatBoostRegressor(
        iterations=1250, learning_rate=0.055, depth=7, l2_leaf_reg=6.0,
        loss_function="RMSE", border_count=128, max_ctr_complexity=2,
        task_type="GPU", gpu_ram_part=0.70, random_seed=seed, verbose=False,
    )
    reg.fit(pool_reg)
    pred = np.clip(reg.predict(pool_va).astype(np.float64), 0.0, None)
    del pool_reg, pool_va, reg
    gc.collect()
    return pred


def _bkt_ckpt(pillar: str, b_name: str, fi: int) -> Tuple[Path, Path]:
    return TMP_V12 / f"{pillar}_{b_name}_f{fi}_keys.pkl", TMP_V12 / f"{pillar}_{b_name}_f{fi}_pred.npy"


def stage_direct_div(panel_v11: Dict, keys_list: List[pd.DataFrame]):
    need = [p for p in (P42_NAME, P43_NAME) if not is_pillar_cached(p)]
    if not need:
        print(f"\n=== [V12 STAGE 3] {P42_NAME} & {P43_NAME} already cached ===", flush=True)
        return

    print(f"\n=== [V12 STAGE 3] Direct-RMSE LinearTree & CatBoost GPU Diversity: {need} ===", flush=True)
    cc = panel_v11["cat_cols"]
    fc_h = list(G_V10_FEATS) + ["horizon"]
    keep_cols = list(dict.fromkeys(fc_h + ["date", "sales", "log_sales"]))

    va_exact_folds = {}
    for fi, (vs, ve) in enumerate(FOLDS, 1):
        ev, _ = extract_eval_exact_horizon(panel_v11, vs, ve, val_end_date=ve)
        ev["d_off"] = (ev["date"] - pd.Timestamp(vs)).dt.days + 1
        va_exact_folds[fi] = ev

    if P42_NAME in need:
        t0 = time.time()
        for b_name, train_hs, eval_ds, stride in HORIZON_BUCKETS_4BW_EXACT:
            if all(_bkt_ckpt(P42_NAME, b_name, fi)[0].exists() and _bkt_ckpt(P42_NAME, b_name, fi)[1].exists() for fi in range(1, 6)):
                continue
            tr_pool = extract_bucket_pool(panel_v11, train_hs, stride, keep_cols)
            cat_dtypes = {c: tr_pool[c].dtype for c in cc if c in fc_h}
            t0_dow_all = (pd.to_datetime(tr_pool["date"]) - pd.to_timedelta(tr_pool["horizon"].astype(int), unit="D")).dt.dayofweek.to_numpy()
            for fi, (vs, _) in enumerate(FOLDS, 1):
                kp, pp = _bkt_ckpt(P42_NAME, b_name, fi)
                if kp.exists() and pp.exists():
                    continue
                vs_dt = pd.Timestamp(vs)
                tdoy = int((vs_dt + pd.Timedelta(days=7)).dayofyear)
                orig_dow = (vs_dt - pd.Timedelta(days=1)).dayofweek
                m_tr = (tr_pool["date"] < vs_dt).to_numpy(copy=True)
                m_tr &= ~(
                    ((tr_pool["family"].astype(str) == "BOOKS") & (tr_pool["date"] < pd.Timestamp("2016-10-08"))).to_numpy()
                    | (
                        (tr_pool["family"].astype(str) == "LIQUOR,WINE,BEER")
                        & (pd.to_datetime(tr_pool["date"]).dt.dayofweek == 6)
                        & (tr_pool["date"] < pd.Timestamp("2016-06-01"))
                    ).to_numpy()
                )
                tr_sub = tr_pool.iloc[m_tr]
                va_sub = va_exact_folds[fi][va_exact_folds[fi]["d_off"].isin(eval_ds)].copy()
                for c, dt in cat_dtypes.items():
                    va_sub[c] = va_sub[c].astype(dt)
                w = seasonal_exp_decay_v11(tr_sub["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)
                w = np.where(t0_dow_all[m_tr] == orig_dow, w * 2.0, w).astype(np.float32)
                pr = _fit_predict_lgb_lt_direct(tr_sub, va_sub, fc_h, cc, w, seed=7042 + fi)
                va_sub[["date", "store_nbr", "family"]].to_pickle(kp)
                np.save(pp, pr.astype(np.float32))
                print(f"    {P42_NAME} [{b_name} F{fi}] done", flush=True)
            del tr_pool
            gc.collect()
        for fi in range(1, 6):
            k_parts, p_parts = [], []
            for b_name, _, _, _ in HORIZON_BUCKETS_4BW_EXACT:
                kp, pp = _bkt_ckpt(P42_NAME, b_name, fi)
                k_parts.append(pd.read_pickle(kp))
                p_parts.append(np.load(pp))
            align_and_save_oof(P42_NAME, fi, pd.concat(k_parts, ignore_index=True), np.concatenate(p_parts), keys_list[fi - 1])
        log_pillar_summary(P42_NAME, keys_list, time.time() - t0)

    if P43_NAME in need:
        t0 = time.time()
        cb_cats = ["store_nbr", "family", "city", "state", "type", "cluster", "store_family", "fam_dow"]
        fc_cb = fc_h + ["store_family", "fam_dow"]
        for b_name, train_hs, eval_ds, stride in HORIZON_BUCKETS_3W_CB:
            if all(_bkt_ckpt(P43_NAME, b_name, fi)[0].exists() and _bkt_ckpt(P43_NAME, b_name, fi)[1].exists() for fi in range(1, 6)):
                continue
            tr_pool = add_cb_interactions(extract_bucket_pool(panel_v11, train_hs, stride, keep_cols))
            for cn in cb_cats:
                tr_pool[cn] = tr_pool[cn].astype(str)
            t0_dow_all = (pd.to_datetime(tr_pool["date"]) - pd.to_timedelta(tr_pool["horizon"].astype(int), unit="D")).dt.dayofweek.to_numpy()
            for fi, (vs, _) in enumerate(FOLDS, 1):
                kp, pp = _bkt_ckpt(P43_NAME, b_name, fi)
                if kp.exists() and pp.exists():
                    continue
                vs_dt = pd.Timestamp(vs)
                tdoy = int((vs_dt + pd.Timedelta(days=7)).dayofyear)
                orig_dow = (vs_dt - pd.Timedelta(days=1)).dayofweek
                m_tr = (tr_pool["date"] < vs_dt).to_numpy(copy=True)
                tr_sub = tr_pool.iloc[m_tr]
                va_sub = add_cb_interactions(va_exact_folds[fi][va_exact_folds[fi]["d_off"].isin(eval_ds)].copy())
                for cn in cb_cats:
                    va_sub[cn] = va_sub[cn].astype(str)
                w = seasonal_exp_decay_v11(tr_sub["date"], tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)
                w = np.where(t0_dow_all[m_tr] == orig_dow, w * 2.0, w).astype(np.float32)
                pr = _fit_predict_cb_gpu_direct(tr_sub, va_sub, fc_cb, cb_cats, w, seed=7043 + fi)
                va_sub[["date", "store_nbr", "family"]].to_pickle(kp)
                np.save(pp, pr.astype(np.float32))
                print(f"    {P43_NAME} [{b_name} F{fi}] done", flush=True)
            del tr_pool
            gc.collect()
        for fi in range(1, 6):
            k_parts, p_parts = [], []
            for b_name, _, _, _ in HORIZON_BUCKETS_3W_CB:
                kp, pp = _bkt_ckpt(P43_NAME, b_name, fi)
                k_parts.append(pd.read_pickle(kp))
                p_parts.append(np.load(pp))
            align_and_save_oof(P43_NAME, fi, pd.concat(k_parts, ignore_index=True), np.concatenate(p_parts), keys_list[fi - 1])
        log_pillar_summary(P43_NAME, keys_list, time.time() - t0)


# =============================================================================
# STAGE 4: SEASONAL CLOSURE-INTERPOLATED PYTORCH SEQ2SEQ (P44_DL_Seq2Seq_Seas_V12)
# =============================================================================
class Seq2SeqV12Net(nn.Module):
    def __init__(self, cat_dims: List[int], c_past: int = 6, c_fut: int = 12, hidden: int = 128):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n, min(16, (n + 1) // 2 + 2)) for n in cat_dims])
        emb_dim = sum(e.embedding_dim for e in self.embs)
        self.tcn = nn.Sequential(
            nn.Conv1d(c_past, 64, kernel_size=3, padding=1, dilation=1), nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=4, dilation=4), nn.SiLU(),
        )
        self.ctx_proj = nn.Sequential(nn.Linear(emb_dim + 192, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.step_head = nn.Sequential(
            nn.Linear(hidden + c_fut + 1, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Dropout(0.10), nn.Linear(hidden, 64), nn.SiLU(),
        )
        self.head_delta = nn.Linear(64, 1)
        self.head_prob = nn.Linear(64, 1)

    def forward(self, x_cat, x_past, x_fut, skip):
        z = self.tcn(x_past.transpose(1, 2))
        z_sum = torch.cat([z[:, :, -1], z.mean(dim=-1), z.std(dim=-1)], dim=1)
        embs = torch.cat([emb(x_cat[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        ctx = self.ctx_proj(torch.cat([embs, z_sum], dim=1)).unsqueeze(1).expand(-1, 16, -1)
        h = self.step_head(torch.cat([ctx, x_fut, skip.unsqueeze(-1)], dim=-1))
        delta = self.head_delta(h).squeeze(-1)
        p_pos = torch.sigmoid(self.head_prob(h).squeeze(-1))
        return p_pos * torch.relu(skip + delta)


def _prepare_seq_v12(panel_v11: Dict) -> Dict:
    df_g = panel_v11["df_grid"]
    n_dates, n_series = panel_v11["n_dates"], panel_v11["n_series"]

    def _mat(col: str, dtype=np.float32) -> np.ndarray:
        return df_g[col].to_numpy(dtype=dtype).reshape(n_series, n_dates).T

    mat_log_interp = panel_v11["mat_log"].to_numpy(dtype=np.float32, copy=True)
    mat_clean_only = panel_v11["mat_log_clean_only"].to_numpy(dtype=np.float32, copy=True)
    mat_is_open = _mat("is_store_open_day", np.float32)
    mat_log_raw = _mat("log_sales", np.float32)

    # Zero indicator strictly from clean (non-closure) matrix!
    mat_is_zero = np.where(np.isnan(mat_clean_only), 0.0, (mat_clean_only <= 1e-6).astype(np.float32))
    mat_log_filled = np.nan_to_num(mat_log_interp, nan=0.0)

    # Target validity mask (also excludes pre-2016-10 BOOKS and pre-2016-06 Sunday LIQUOR)
    first_rows = df_g.iloc[0:len(df_g):n_dates]
    series_stores = first_rows["store_nbr"].astype(int).to_numpy()
    series_fams = first_rows["family"].astype(str).to_numpy()
    all_dates = pd.DatetimeIndex(panel_v11["all_dates"])
    open_target = mat_is_open.copy()
    is_books = series_fams == "BOOKS"
    is_liq = series_fams == "LIQUOR,WINE,BEER"
    open_target[np.ix_(all_dates < pd.Timestamp("2016-10-08"), is_books)] = 0.0
    open_target[np.ix_((all_dates < pd.Timestamp("2016-06-01")) & (all_dates.dayofweek == 6), is_liq)] = 0.0

    mat_promo = _mat("log1p_promo", np.float32)
    mat_pdiff_dow = _mat("promo_diff_dow", np.float32)
    mat_pstore = _mat("promo_store_sum", np.float32)
    mat_sin_dow = _mat("fourier_sin_7_1", np.float32)
    mat_cos_dow = _mat("fourier_cos_7_1", np.float32)
    mat_sin_doy = _mat("fourier_sin_365_1", np.float32)
    mat_cos_doy = _mat("fourier_cos_365_1", np.float32)
    mat_payday = _mat("is_payday", np.float32)
    mat_post_pay = _mat("is_post_payday_1_3", np.float32)
    mat_hol = _mat("is_true_holiday", np.float32)
    mat_school = (_mat("is_sierra_school", np.float32) + _mat("is_costa_school", np.float32)).clip(0.0, 1.0)
    mat_yoy3 = np.nan_to_num(_mat("yoy_dow_mean_3", np.float32), nan=0.0)

    past_tensor = np.stack([mat_log_filled, mat_is_zero, mat_is_open, mat_promo, mat_sin_dow, mat_cos_dow], axis=-1).astype(np.float32)
    fut_tensor = np.stack([
        mat_promo / 5.0, mat_pstore / 7.0, mat_sin_dow, mat_cos_dow,
        mat_payday, mat_post_pay, mat_hol, mat_school, mat_sin_doy, mat_cos_doy,
        mat_yoy3 / 6.0, mat_pdiff_dow / 4.0,
    ], axis=-1).astype(np.float32)

    cat_cols = ["store_nbr", "family", "city", "state", "type", "cluster"]
    s_cats = [first_rows[c].cat.codes.to_numpy(dtype=np.int64) for c in cat_cols]
    cat_dims = [int(df_g[c].cat.categories.size) for c in cat_cols]

    # Precompute 8-week causal same-DOW EWM matrix on mat_log_interp!
    m_df = pd.DataFrame(mat_log_interp)
    dow_ewm_mat = np.zeros_like(mat_log_interp)
    wsum = np.zeros((n_dates, 1), dtype=np.float32)
    for m, wt in enumerate([0.32, 0.24, 0.17, 0.12, 0.07, 0.04, 0.025, 0.015]):
        sh = m_df.shift(7 * m).to_numpy(dtype=np.float32)
        v = ~np.isnan(sh)
        dow_ewm_mat += np.where(v, sh * wt, 0.0)
        wsum += wt * (np.arange(n_dates)[:, None] >= 7 * m)
    dow_ewm_mat = np.nan_to_num(dow_ewm_mat / np.maximum(wsum, 1e-6), nan=0.0).astype(np.float32)

    return {
        "all_dates": all_dates, "n_dates": n_dates, "n_series": n_series,
        "past": torch.from_numpy(past_tensor), "fut": torch.from_numpy(fut_tensor),
        "dow_ewm_mat": dow_ewm_mat, "mat_log_raw": mat_log_raw, "mat_is_open": mat_is_open,
        "open_target": open_target, "series_cats": torch.from_numpy(np.column_stack(s_cats)),
        "cat_dims": cat_dims, "series_stores": series_stores, "series_fams": series_fams,
    }


def _compute_skip_v12(dow_ewm_mat: np.ndarray, orig_idx: np.ndarray, ser_idx: np.ndarray) -> torch.Tensor:
    B = len(orig_idx)
    out = np.zeros((B, 16), dtype=np.float32)
    for d in range(16):
        k_dow = ((d // 7) + 1) * 7
        src_t = orig_idx + 1 + d - k_dow
        out[:, d] = dow_ewm_mat[src_t, ser_idx]
    return torch.from_numpy(out)


def _train_predict_dl_v12_cutoff(seq: Dict, target_start_dt: str, seeds: List[int]) -> Tuple[pd.DataFrame, np.ndarray]:
    all_dates = seq["all_dates"]
    vs_dt = pd.Timestamp(target_start_dt)
    vs_idx = int(np.searchsorted(all_dates.to_numpy(), np.datetime64(vs_dt)))
    orig_val_idx = vs_idx - 1
    orig_dow = int(all_dates[orig_val_idx].dayofweek)
    tdoy = int((vs_dt + pd.Timedelta(days=7)).dayofyear)

    start_tr_idx = int(np.searchsorted(all_dates.to_numpy(), np.datetime64(pd.Timestamp("2014-07-01"))))
    cand_origs = np.arange(start_tr_idx, vs_idx - 16, dtype=np.int64)
    # Include ALL matching origin-DOW dates + stride-3 of other days (~620 origins)
    orig_dows = all_dates[cand_origs].dayofweek.to_numpy()
    valid_origs = cand_origs[(orig_dows == orig_dow) | (cand_origs % 3 == 0)]

    n_series = seq["n_series"]
    og, sg = np.meshgrid(valid_origs, np.arange(n_series, dtype=np.int64), indexing="ij")
    og_flat = og.reshape(-1)
    sg_flat = sg.reshape(-1)
    is_open = seq["mat_is_open"][og_flat, sg_flat] > 0.5
    og_flat = og_flat[is_open]
    sg_flat = sg_flat[is_open]

    w_dates = seasonal_exp_decay_v11(
        pd.Series(all_dates[og_flat + 8]), tdoy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35
    )
    is_match_dow = (all_dates[og_flat].dayofweek.to_numpy() == orig_dow)
    w_samples = np.where(is_match_dow, w_dates * 2.0, w_dates).astype(np.float32)
    w_samples = (w_samples / np.mean(w_samples)).astype(np.float32)

    off56 = torch.arange(-55, 1, dtype=torch.long)
    off16 = torch.arange(1, 17, dtype=torch.long)
    past_t, fut_t, cat_t = seq["past"], seq["fut"], seq["series_cats"]
    y_mat = torch.from_numpy(seq["mat_log_raw"])
    open_tgt = torch.from_numpy(seq["open_target"])

    skips_tr = _compute_skip_v12(seq["dow_ewm_mat"], og_flat, sg_flat)
    val_origs = np.full(n_series, orig_val_idx, dtype=np.int64)
    val_sers = np.arange(n_series, dtype=np.int64)
    skips_va = _compute_skip_v12(seq["dow_ewm_mat"], val_origs, val_sers)

    va_cat = cat_t[val_sers]
    va_past = past_t[torch.from_numpy(val_origs)[:, None] + off56[None, :], torch.from_numpy(val_sers)[:, None]]
    va_fut = fut_t[torch.from_numpy(val_origs)[:, None] + off16[None, :], torch.from_numpy(val_sers)[:, None]]

    N = len(og_flat)
    batch_size = 4096
    n_epochs = 8
    seed_preds = []
    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        mdl = Seq2SeqV12Net(seq["cat_dims"], c_past=6, c_fut=12, hidden=128)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)
        for ep in range(n_epochs):
            mdl.train()
            perm = np.random.permutation(N)
            for st_i in range(0, N, batch_size):
                idx = perm[st_i : st_i + batch_size]
                ob = torch.from_numpy(og_flat[idx])
                sb = torch.from_numpy(sg_flat[idx])
                pred = mdl(
                    cat_t[sb],
                    past_t[ob[:, None] + off56[None, :], sb[:, None]],
                    fut_t[ob[:, None] + off16[None, :], sb[:, None]],
                    skips_tr[idx],
                )
                yb = y_mat[ob[:, None] + off16[None, :], sb[:, None]]
                mb = open_tgt[ob[:, None] + off16[None, :], sb[:, None]]
                wb = torch.from_numpy(w_samples[idx])[:, None] * mb
                loss = torch.sum(wb * (pred - yb) ** 2) / (torch.sum(wb) + 1e-6)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sched.step()
        mdl.eval()
        with torch.no_grad():
            p_va = mdl(va_cat, va_past, va_fut, skips_va).numpy().astype(np.float64)
        seed_preds.append(np.clip(p_va, 0.0, None))

    val_dates = pd.date_range(vs_dt, vs_dt + pd.Timedelta(days=15))
    va_keys = pd.DataFrame({
        "date": np.tile(val_dates.to_numpy(), n_series),
        "store_nbr": np.repeat(seq["series_stores"], 16),
        "family": np.repeat(seq["series_fams"], 16),
    })
    return va_keys, np.mean(seed_preds, axis=0).reshape(-1)


def stage_dl(panel_v11: Dict, keys_list: List[pd.DataFrame]):
    if is_pillar_cached(P44_NAME):
        print(f"\n=== [V12 STAGE 4] {P44_NAME} already cached ===", flush=True)
        return
    t0 = time.time()
    print(f"\n=== [V12 STAGE 4] Seasonally-Weighted Closure-Clean PyTorch Seq2Seq ({P44_NAME}) ===", flush=True)
    seq = _prepare_seq_v12(panel_v11)
    for fi, (vs, ve) in enumerate(FOLDS, 1):
        tf = time.time()
        va_keys, p_vec = _train_predict_dl_v12_cutoff(seq, vs, seeds=[42, 2026])
        sc = align_and_save_oof(P44_NAME, fi, va_keys, p_vec, keys_list[fi - 1])
        print(f"  [{P44_NAME} Fold {fi}] RMSLE = {sc:.5f} ({time.time() - tf:.1f}s)", flush=True)
    log_pillar_summary(P44_NAME, keys_list, time.time() - t0)
    del seq
    gc.collect()


# =============================================================================
# STAGE 5: V12 LOFO META-OPTIMIZATION & STRICTLY LOFO CALIBRATION GATE
# =============================================================================
def _apply_cal_v12(pred: np.ndarray, is_dense: np.ndarray, h_arr: np.ndarray, cal: Dict) -> np.ndarray:
    mode = cal["mode"]
    if mode in ("none", "global_shift_shrink", "regime_shift_shrink", "hurdle_jensen_low"):
        return _apply_cal_params(pred, is_dense, cal)
    if mode == "horizon_group_shift":
        out = pred.copy()
        nz = out > 0.0
        b_map = cal["b_by_group"]
        for bname, ds in HORIZON_GROUPS:
            mh = nz & np.isin(h_arr, ds)
            out[mh] = np.clip(out[mh] + float(b_map[bname]), 0.0, None)
        return out
    return pred


def stage_opt(keys_list: List[pd.DataFrame], dense_set: set) -> Tuple[Dict, bool]:
    print("\n=== [V12 STAGE 5] Convex LOFO Meta-Optimizer & Strict Calibration Gate ===", flush=True)
    with open(WORK_DIR / "ensemble_config_v11.json", "r", encoding="utf-8") as f:
        cfg_v11 = json.load(f)

    v11_glob = list(cfg_v11["global_33_pillars"])
    new_33 = [p for p in (P39_NAME, P40_NAME, P41_NAME, P42_NAME, P43_NAME, P44_NAME) if is_pillar_cached(p)]
    pool_33 = v11_glob + new_33
    pool_sp = pool_33 + (["P36b_Sparse18_LGB_LinTree_4BW_14"] if is_pillar_cached("P36b_Sparse18_LGB_LinTree_4BW_14") else [])

    oof_df = pd.concat(
        [k.assign(fold=i + 1, h=(k["date"] - k["date"].min()).dt.days + 1) for i, k in enumerate(keys_list)],
        ignore_index=True,
    )
    y_all = np.log1p(oof_df["sales"].to_numpy(dtype=np.float64))
    y_sales = oof_df["sales"].to_numpy(dtype=np.float64)
    fold_ids = oof_df["fold"].to_numpy()
    h_all = oof_df["h"].to_numpy()
    is_dense = oof_df["family"].astype(str).isin(dense_set).to_numpy()
    sp_mask = ~is_dense
    is_school = (oof_df["family"].astype(str) == "SCHOOL AND OFFICE SUPPLIES").to_numpy()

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
        for p in pool_sp
    }

    # Check if P44_DL needs causal School fallback (replacing P44 on SCHOOL with P30 if P44 SCHOOL F1 > 0.55)
    dl_school_gate = False
    if P44_NAME in arrays:
        sc_f1 = compute_rmsle(y_sales[(fold_ids == 1) & is_school], np.expm1(arrays[P44_NAME][(fold_ids == 1) & is_school]))
        print(f"  [{P44_NAME} SCHOOL F1 Check] RMSLE={sc_f1:.5f} (threshold=0.55)", flush=True)
        if sc_f1 > 0.55 and "P30_LGB_LinearTree_4BW_Seas_14" in arrays:
            arrays[P44_NAME][is_school] = arrays["P30_LGB_LinearTree_4BW_Seas_14"][is_school]
            dl_school_gate = True
            print(f"  [CAUSAL GATE APPLIED] Gated {P44_NAME} on SCHOOL to P30_LGB_LinearTree_4BW_Seas_14", flush=True)

    print("=== NEW V12 PILLARS 5-FOLD CV SUMMARY ===")
    for p in new_33:
        m = _eval_fold_metrics(arrays[p], y_sales, fold_ids)
        md = compute_rmsle(y_sales[is_dense], np.expm1(arrays[p][is_dense]))
        ms = compute_rmsle(y_sales[sp_mask], np.expm1(arrays[p][sp_mask]))
        print(f"  {p:40s} | All={m['mean_5f']:.5f} (F1={m['fold1']:.5f}) | Dn={md:.5f} | Sp={ms:.5f}")

    def eval_pool(p_33: List[str], p_sp: List[str]):
        M33 = np.vstack([arrays[p] for p in p_33])
        Msp = np.vstack([arrays[p] for p in p_sp])
        K33, Ksp = len(p_33), len(p_sp)
        u33, usp = np.ones(K33) / K33, np.ones(Ksp) / Ksp
        idx33 = {p: i for i, p in enumerate(p_33)}
        cands = []

        m2_map = {}
        for lg_ in (5e-4, 1e-3, 2e-3):
            oof2 = np.zeros_like(y_all)
            for fi in range(1, 6):
                tr, va = fold_ids != fi, fold_ids == fi
                wg = _solve_simplex_l2(M33[:, tr], y_all[tr], u33, 5e-4)
                pva = np.zeros(va.sum())
                for _, ds in HORIZON_GROUPS:
                    mt, mv = tr & np.isin(h_all, ds), np.isin(h_all[va], ds)
                    wb = _solve_simplex_l2(M33[:, mt], y_all[mt], wg, lg_)
                    pva[mv] = np.clip(wb @ M33[:, va][:, mv], 0.0, None)
                oof2[va] = pva
            oof2[z90] = 0.0
            m2_map[lg_] = oof2
            cands.append((f"M2_H(lg={lg_})", "M2", {"lg": lg_, "alpha_m3": 0.0}, oof2, _eval_fold_metrics(oof2, y_sales, fold_ids)))

        for lr_ in (1.5e-3, 3e-3):
            for lg_ in (5e-4, 1e-3):
                oof3 = np.zeros_like(y_all)
                for fi in range(1, 6):
                    tr, va = fold_ids != fi, fold_ids == fi
                    w_all33 = _solve_simplex_l2(M33[:, tr], y_all[tr], u33, 5e-4)
                    pr_sp = np.array([w_all33[idx33[p]] if p in idx33 else 0.0 for p in p_sp])
                    pr_sp = 0.85 * (pr_sp / np.maximum(pr_sp.sum(), 1e-12)) + 0.15 * usp
                    w_dense = _solve_simplex_l2(M33[:, tr & is_dense], y_all[tr & is_dense], w_all33, lr_)
                    w_sparse = _solve_simplex_l2(Msp[:, tr & sp_mask], y_all[tr & sp_mask], pr_sp, lr_)
                    pva = np.zeros(va.sum())
                    for _, ds in HORIZON_GROUPS:
                        mdt, mdv = tr & is_dense & np.isin(h_all, ds), is_dense[va] & np.isin(h_all[va], ds)
                        wbd = _solve_simplex_l2(M33[:, mdt], y_all[mdt], w_dense, lg_)
                        pva[mdv] = np.clip(wbd @ M33[:, va][:, mdv], 0.0, None)
                        mst, msv = tr & sp_mask & np.isin(h_all, ds), sp_mask[va] & np.isin(h_all[va], ds)
                        wbs = _solve_simplex_l2(Msp[:, mst], y_all[mst], w_sparse, lg_)
                        pva[msv] = np.clip(wbs @ Msp[:, va][:, msv], 0.0, None)
                    oof3[va] = pva
                oof3[z90] = 0.0
                for a_m3 in (0.35, 0.50, 0.65, 0.80):
                    oc = (1.0 - a_m3) * m2_map[lg_] + a_m3 * oof3
                    nm = f"M4_{int(a_m3*100)}M3(lr={lr_},lg={lg_})"
                    cands.append((nm, "M4", {"lr": lr_, "lg": lg_, "alpha_m3": a_m3}, oc, _eval_fold_metrics(oc, y_sales, fold_ids)))

        valid = [c for c in cands if c[4]["fold1"] <= 0.37624]
        if not valid:
            valid = cands
        best = min(valid, key=lambda c: 0.6 * c[4]["mean_5f"] + 0.4 * c[4]["fold1"])

        prm = best[2]
        w_all33 = _solve_simplex_l2(M33, y_all, u33, 5e-4)
        wb_h = {}
        max_w = {p: 0.0 for p in p_sp}
        for bname, ds in HORIZON_GROUPS:
            mb = np.isin(h_all, ds)
            wb = _solve_simplex_l2(M33[:, mb], y_all[mb], w_all33, prm["lg"])
            wb_h[bname] = {p: float(w) for p, w in zip(p_33, wb)}
            for p, w in zip(p_33, wb):
                max_w[p] = max(max_w[p], float(w) * (1.0 - prm["alpha_m3"]))
            for p in p_sp:
                wb_h[bname].setdefault(p, 0.0)

        w_reg_h = {"dense": {}, "sparse": {}}
        if prm["alpha_m3"] > 0.0:
            w_dense = _solve_simplex_l2(M33[:, is_dense], y_all[is_dense], w_all33, prm["lr"])
            pr_sp = np.array([w_all33[idx33[p]] if p in idx33 else 0.0 for p in p_sp])
            pr_sp = 0.85 * (pr_sp / np.maximum(pr_sp.sum(), 1e-12)) + 0.15 * usp
            w_sparse = _solve_simplex_l2(Msp[:, sp_mask], y_all[sp_mask], pr_sp, prm["lr"])
            for bname, ds in HORIZON_GROUPS:
                wbd = _solve_simplex_l2(M33[:, is_dense & np.isin(h_all, ds)], y_all[is_dense & np.isin(h_all, ds)], w_dense, prm["lg"])
                w_reg_h["dense"][bname] = {p: (float(wbd[idx33[p]]) if p in idx33 else 0.0) for p in p_sp}
                wbs = _solve_simplex_l2(Msp[:, sp_mask & np.isin(h_all, ds)], y_all[sp_mask & np.isin(h_all, ds)], w_sparse, prm["lg"])
                w_reg_h["sparse"][bname] = {p: float(w) for p, w in zip(p_sp, wbs)}
                for p in p_sp:
                    max_w[p] = max(max_w[p], max(w_reg_h["dense"][bname][p], w_reg_h["sparse"][bname][p]) * max(prm["alpha_m3"], 0.5))

        return best, wb_h, w_reg_h, max_w

    best_full, wbh_f, wrh_f, maxw_f = eval_pool(pool_33, pool_sp)
    pruned_sp = [p for p in pool_sp if maxw_f[p] >= 0.010]
    pruned_33 = [p for p in pool_33 if p in pruned_sp]

    best_use, wbh_use, wrh_use, maxw_use, p33_use, psp_use = best_full, wbh_f, wrh_f, maxw_f, pool_33, pool_sp
    if 6 <= len(pruned_sp) < len(pool_sp) and len(pruned_33) >= 4:
        b_p, wbh_p, wrh_p, maxw_p = eval_pool(pruned_33, pruned_sp)
        print(f"  Full Pool ({len(pool_sp)}p)  : {best_full[0]} | 5F={best_full[4]['mean_5f']:.6f} | 3F={best_full[4]['mean_3f']:.6f} | F1={best_full[4]['fold1']:.6f}")
        print(f"  Pruned Pool ({len(pruned_sp)}p): {b_p[0]} | 5F={b_p[4]['mean_5f']:.6f} | 3F={b_p[4]['mean_3f']:.6f} | F1={b_p[4]['fold1']:.6f}")
        if b_p[4]["mean_5f"] <= best_full[4]["mean_5f"] + 1e-5 and b_p[4]["fold1"] <= best_full[4]["fold1"] + 1e-5:
            best_use, wbh_use, wrh_use, maxw_use, p33_use, psp_use = b_p, wbh_p, wrh_p, maxw_p, pruned_33, pruned_sp

    oof_raw = best_use[3]
    met_raw = best_use[4]
    print(f"\n[V12 UNCALIBRATED] {best_use[0]} ({len(psp_use)} active): 5F={met_raw['mean_5f']:.6f} | 3F={met_raw['mean_3f']:.6f} | F1={met_raw['fold1']:.6f}", flush=True)

    # Strictly LOFO Calibration Gate
    cal_cands = [("none", None, oof_raw, met_raw)]
    for shr in (0.45, 0.60, 0.70):
        oc = np.zeros_like(oof_raw)
        for fi in range(1, 6):
            tr, va = fold_ids != fi, fold_ids == fi
            b = float(np.mean(y_all[tr] - oof_raw[tr])) * shr
            oc[va] = _apply_cal_v12(oof_raw[va], is_dense[va], h_all[va], {"mode": "global_shift_shrink", "b": b})
        oc[z90] = 0.0
        cal_cands.append((f"global_shift(shr={shr})", ("global_shift_shrink", shr), oc, _eval_fold_metrics(oc, y_sales, fold_ids)))

    for shr in (0.45, 0.60):
        oc = np.zeros_like(oof_raw)
        for fi in range(1, 6):
            tr, va = fold_ids != fi, fold_ids == fi
            bd = float(np.mean(y_all[tr & is_dense] - oof_raw[tr & is_dense])) * shr
            bs = float(np.mean(y_all[tr & sp_mask] - oof_raw[tr & sp_mask])) * shr
            oc[va] = _apply_cal_v12(oof_raw[va], is_dense[va], h_all[va], {"mode": "regime_shift_shrink", "b_dense": bd, "b_sparse": bs})
        oc[z90] = 0.0
        cal_cands.append((f"regime_shift(shr={shr})", ("regime_shift_shrink", shr), oc, _eval_fold_metrics(oc, y_sales, fold_ids)))

    for shr, tau_h in [(0.55, 4000.0)]:
        oc = np.zeros_like(oof_raw)
        for fi in range(1, 6):
            tr, va = fold_ids != fi, fold_ids == fi
            r_tr = y_all[tr] - oof_raw[tr]
            b0 = float(np.mean(r_tr)) * shr
            r1 = r_tr - b0
            b_map = {}
            for bname, ds in HORIZON_GROUPS:
                mh = np.isin(h_all[tr], ds)
                b_map[bname] = float(b0 + r1[mh].sum() / (mh.sum() + tau_h))
            oc[va] = _apply_cal_v12(oof_raw[va], is_dense[va], h_all[va], {"mode": "horizon_group_shift", "b_by_group": b_map})
        oc[z90] = 0.0
        cal_cands.append((f"horizon_shift(shr={shr})", ("horizon_group_shift", (shr, tau_h)), oc, _eval_fold_metrics(oc, y_sales, fold_ids)))

    print("\n=== STRICTLY LOFO CALIBRATION GATE ===")
    best_cal = cal_cands[0]
    for nm, spec, oc, cm in cal_cands:
        ok = (cm["mean_5f"] < met_raw["mean_5f"]) and (cm["fold1"] < met_raw["fold1"]) and (cm["mean_3f"] <= met_raw["mean_3f"] + 1e-6)
        tag = "[ACCEPTABLE]" if ok else ("[BASE]" if nm == "none" else "[REJECT]")
        print(f"  {nm:26s} | 5F={cm['mean_5f']:.6f} ({cm['mean_5f']-met_raw['mean_5f']:+.6f}) | 3F={cm['mean_3f']:.6f} | F1={cm['fold1']:.6f} ({cm['fold1']-met_raw['fold1']:+.6f}) {tag}")
        if ok and cm["mean_5f"] < best_cal[3]["mean_5f"]:
            best_cal = (nm, spec, oc, cm)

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
        shr, tau_h = best_cal[1][1]
        r_all = y_all - oof_raw
        b0 = float(np.mean(r_all)) * shr
        r1 = r_all - b0
        b_map = {bn: float(b0 + r1[np.isin(h_all, ds)].sum() / (np.isin(h_all, ds).sum() + tau_h)) for bn, ds in HORIZON_GROUPS}
        final_cal = {"mode": "horizon_group_shift", "b_by_group": b_map, "shrink": shr, "tau_h": tau_h}

    oof_final = best_cal[2]
    met_final = best_cal[3]
    np.save(WORK_DIR / "oof_ensemble_v12.npy", oof_final.astype(np.float32))

    eff_global = {}
    a3 = float(best_use[2]["alpha_m3"])
    for p in psp_use:
        vh = np.mean([wbh_use[b][p] for b, _ in HORIZON_GROUPS])
        vd = np.mean([wrh_use["dense"][b][p] for b, _ in HORIZON_GROUPS]) if a3 > 0 else 0.0
        vs = np.mean([wrh_use["sparse"][b][p] for b, _ in HORIZON_GROUPS]) if a3 > 0 else 0.0
        eff_global[p] = float((1.0 - a3) * vh + a3 * (0.45 * vd + 0.55 * vs))

    cfg_v12 = {
        "winner_label": f"{best_use[0]} + cal={best_cal[0]}",
        "method": best_use[1],
        "params": best_use[2],
        "active_pillars": psp_use,
        "global_33_pillars": p33_use,
        "dl_school_gate": dl_school_gate,
        "dense_staple_families": sorted(list(dense_set)),
        "lofo_folds": met_final["folds"],
        "lofo_mean_3f": met_final["mean_3f"],
        "lofo_mean_5f": met_final["mean_5f"],
        "lofo_std_5f": met_final["std_5f"],
        "calibration": final_cal,
        "zero_rule": "zero_90d_excl_school",
        "effective_weights_summary": eff_global,
        "max_weight_per_active_pillar": maxw_use,
        "weights_by_horizon": wbh_use,
        "weights_by_regime_horizon": wrh_use,
    }
    with open(WORK_DIR / "ensemble_config_v12.json", "w", encoding="utf-8") as f:
        json.dump(cfg_v12, f, indent=2)

    print("\n=== V12 ACTIVE PILLAR EFFECTIVE WEIGHTS ===")
    for p, wv in sorted(eff_global.items(), key=lambda x: -x[1]):
        tag = "[V12]" if p.startswith(("P39", "P40", "P41", "P42", "P43", "P44")) else ("[V11]" if p.startswith(("P35","P36","P37","P38")) else "[V10]")
        print(f"  {tag} {p:40s}: eff_w={wv:.4f} | max_w={maxw_use[p]:.4f}")

    passed = (met_final["mean_5f"] < V11_REF_5F) and (met_final["fold1"] <= V11_REF_F1)
    print(
        f"\n>>> [V12 PROMOTION GATE] 5F={met_final['mean_5f']:.6f} vs V11 {V11_REF_5F:.6f} ({met_final['mean_5f']-V11_REF_5F:+.6f}) | "
        f"3F={met_final['mean_3f']:.6f} ({met_final['mean_3f']-V11_REF_3F:+.6f}) | "
        f"F1={met_final['fold1']:.6f} vs V11 {V11_REF_F1:.6f} ({met_final['fold1']-V11_REF_F1:+.6f}) => "
        f"{'PASS (PROMOTE TO FULL EXPORT)' if passed else 'FAIL (STOP BEFORE EXPORT)'}",
        flush=True,
    )
    return cfg_v12, passed


# =============================================================================
# STAGE 6: FULL-DATA 2-SEED RETRAINING & EXPORT
# =============================================================================
def stage_full(cfg: Optional[Dict] = None):
    t_all = time.time()
    if cfg is None:
        with open(WORK_DIR / "ensemble_config_v12.json", "r", encoding="utf-8") as f:
            cfg = json.load(f)

    if not (cfg["lofo_mean_5f"] < V11_REF_5F and cfg["lofo_folds"][0] <= V11_REF_F1):
        raise RuntimeError(
            f"Hard Gate Blocked Export: V12 5F={cfg['lofo_mean_5f']:.6f}, F1={cfg['lofo_folds'][0]:.6f} "
            f"did not beat V11 ({V11_REF_5F:.6f} / {V11_REF_F1:.6f})."
        )

    active: List[str] = cfg["active_pillars"]
    missing = [p for p in active if not _test_file_for(p).exists()]
    print(f"\n=== [V12 STAGE 6] FULL-DATA RETRAINING ({len(active)} active, cached={len(active)-len(missing)}, train={missing}) ===", flush=True)

    raw_test, test_keys = _load_raw_test_keys()
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    dense_set = set(cfg["dense_staple_families"])
    target_doy = int(pd.Timestamp("2017-08-24").dayofyear)
    orig_dow = pd.Timestamp("2017-08-15").dayofweek  # Tuesday (1)

    if missing:
        if P39_NAME in missing:
            raw_trans = pd.read_csv("data/transactions.csv", parse_dates=["date"])
            T_tf = _build_p39_data("test_fix", raw_train, raw_trans)
            y_hat_te = _fit_predict_p39_cutoff(T_tf, T_tf["train_end_idx"])
            h_idx = (raw_test["date"] - pd.Timestamp("2017-08-16")).dt.days.to_numpy()
            si_idx = np.array([T_tf["skey_map"][(int(st), str(f))][0] for st, f in zip(raw_test["store_nbr"], raw_test["family"])])
            fi_idx = np.array([T_tf["skey_map"][(int(st), str(f))][1] for st, f in zip(raw_test["store_nbr"], raw_test["family"])])
            align_and_save_test(P39_NAME, raw_test, y_hat_te[h_idx, si_idx, fi_idx], test_keys)
            del T_tf
            gc.collect()

        need_panel = [p for p in missing if p != P39_NAME]
        if need_panel:
            panel_tf = build_base_panel_v11("data", promo_mode="test_fix", med_cutoff="2017-05-01")
            cc = panel_tf["cat_cols"]
            fc = list(G_V10_FEATS)
            fc_h = fc + ["horizon"]
            keep_h = list(dict.fromkeys(fc_h + ["date", "sales", "log_sales"]))

            # Exact-16H full-data retraining (2 seeds per h)
            need_e16 = [p for p in (P40_NAME, P41_NAME) if p in need_panel]
            if need_e16:
                res_df = {p: [] for p in need_e16}
                res_pr = {p: [] for p in need_e16}
                for h_val in range(1, 17):
                    dt_te = pd.Timestamp("2017-08-16") + pd.Timedelta(days=h_val - 1)
                    tr_h, te_h, _, _ = extract_horizon_features_v4(
                        panel_tf, horizon=h_val, start_date="2014-05-01", end_date="2017-08-31", val_end_date="2017-08-31", drop_store52_dummy=False
                    )
                    te_d = patch_boundary_promo_leads(te_h[te_h["date"] == dt_te], panel_tf, "2017-08-31")
                    cm = build_clean_train_mask(tr_h, drop_pre_books=True, drop_pre_liquor_sun=True)
                    t0_dow = (tr_h["date"] - pd.Timedelta(days=h_val)).dt.dayofweek.to_numpy()
                    d_ord = (tr_h["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
                    cm &= (t0_dow == orig_dow) | (d_ord % 3 == 0)
                    tr_sub = patch_boundary_promo_leads(tr_h.iloc[cm], panel_tf, "2017-08-15")
                    del tr_h, te_h
                    w = seasonal_exp_decay_v11(tr_sub["date"], target_doy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)
                    t0_dow_sub = (tr_sub["date"] - pd.Timedelta(days=h_val)).dt.dayofweek.to_numpy()
                    w_dow = np.where(t0_dow_sub == orig_dow, w * 2.0, w).astype(np.float32)

                    for pname, is_dir in [(P40_NAME, False), (P41_NAME, True)]:
                        if pname not in need_e16:
                            continue
                        ps = [_fit_predict_xgb_exact_h(tr_sub, te_d, fc, w_dow, seed=sd + h_val * 10, direct=is_dir) for sd in (8040, 9040)]
                        res_df[pname].append(te_d[["date", "store_nbr", "family"]])
                        res_pr[pname].append(np.mean(ps, axis=0))
                    del tr_sub, te_d
                    gc.collect()
                    print(f"  [Full Exact16 h={h_val:2d}/16] done", flush=True)
                for p in need_e16:
                    align_and_save_test(p, pd.concat(res_df[p], ignore_index=True), np.concatenate(res_pr[p]), test_keys)

            # Direct-RMSE LinearTree / CatBoost GPU
            te_exact, _ = extract_eval_exact_horizon(panel_tf, "2017-08-16", "2017-08-31", val_end_date="2017-08-31")
            te_exact["d_off"] = (te_exact["date"] - pd.Timestamp("2017-08-16")).dt.days + 1

            if P42_NAME in need_panel:
                res_d42, res_p42 = [], []
                for b_name, train_hs, eval_ds, stride in HORIZON_BUCKETS_4BW_EXACT:
                    tr_pool = extract_bucket_pool(panel_tf, train_hs, stride, keep_h)
                    m_tr = ~(
                        ((tr_pool["family"].astype(str) == "BOOKS") & (tr_pool["date"] < pd.Timestamp("2016-10-08"))).to_numpy()
                        | (
                            (tr_pool["family"].astype(str) == "LIQUOR,WINE,BEER")
                            & (pd.to_datetime(tr_pool["date"]).dt.dayofweek == 6)
                            & (tr_pool["date"] < pd.Timestamp("2016-06-01"))
                        ).to_numpy()
                    )
                    tr_pool = tr_pool.iloc[m_tr]
                    cat_dtypes = {c: tr_pool[c].dtype for c in cc if c in fc_h}
                    te_sub = te_exact[te_exact["d_off"].isin(eval_ds)].copy()
                    for c, dt in cat_dtypes.items():
                        te_sub[c] = te_sub[c].astype(dt)
                    w = seasonal_exp_decay_v11(tr_pool["date"], target_doy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)
                    t0_dow_b = (pd.to_datetime(tr_pool["date"]) - pd.to_timedelta(tr_pool["horizon"].astype(int), unit="D")).dt.dayofweek.to_numpy()
                    w = np.where(t0_dow_b == orig_dow, w * 2.0, w).astype(np.float32)
                    ps = [_fit_predict_lgb_lt_direct(tr_pool, te_sub, fc_h, cc, w, seed=sd) for sd in (8042, 9042)]
                    res_d42.append(te_sub[["date", "store_nbr", "family"]])
                    res_p42.append(np.mean(ps, axis=0))
                    del tr_pool
                    gc.collect()
                align_and_save_test(P42_NAME, pd.concat(res_d42, ignore_index=True), np.concatenate(res_p42), test_keys)

            if P43_NAME in need_panel:
                cb_cats = ["store_nbr", "family", "city", "state", "type", "cluster", "store_family", "fam_dow"]
                fc_cb = fc_h + ["store_family", "fam_dow"]
                res_d43, res_p43 = [], []
                for b_name, train_hs, eval_ds, stride in HORIZON_BUCKETS_3W_CB:
                    tr_pool = add_cb_interactions(extract_bucket_pool(panel_tf, train_hs, stride, keep_h))
                    te_sub = add_cb_interactions(te_exact[te_exact["d_off"].isin(eval_ds)].copy())
                    for cn in cb_cats:
                        tr_pool[cn] = tr_pool[cn].astype(str)
                        te_sub[cn] = te_sub[cn].astype(str)
                    w = seasonal_exp_decay_v11(tr_pool["date"], target_doy, halflife=240.0, alpha=2.0, xmas_down=0.4, eq_down=0.35)
                    t0_dow_b = (pd.to_datetime(tr_pool["date"]) - pd.to_timedelta(tr_pool["horizon"].astype(int), unit="D")).dt.dayofweek.to_numpy()
                    w = np.where(t0_dow_b == orig_dow, w * 2.0, w).astype(np.float32)
                    ps = [_fit_predict_cb_gpu_direct(tr_pool, te_sub, fc_cb, cb_cats, w, seed=sd) for sd in (8043, 9043)]
                    res_d43.append(te_sub[["date", "store_nbr", "family"]])
                    res_p43.append(np.mean(ps, axis=0))
                    del tr_pool
                    gc.collect()
                align_and_save_test(P43_NAME, pd.concat(res_d43, ignore_index=True), np.concatenate(res_p43), test_keys)

            if P44_NAME in need_panel:
                seq = _prepare_seq_v12(panel_tf)
                vk, pv = _train_predict_dl_v12_cutoff(seq, "2017-08-16", seeds=[42, 2026])
                align_and_save_test(P44_NAME, vk, pv, test_keys)
                del seq
                gc.collect()

            del panel_tf, te_exact
            gc.collect()

    # Assemble final V12 ensemble predictions
    test_cols = {p: np.load(_test_file_for(p)).astype(np.float64) for p in active}
    if cfg.get("dl_school_gate", False) and P44_NAME in test_cols and "P30_LGB_LinearTree_4BW_Seas_14" in test_cols:
        is_sch_te = (raw_test["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()
        test_cols[P44_NAME][is_sch_te] = test_cols["P30_LGB_LinearTree_4BW_Seas_14"][is_sch_te]

    X_test = np.column_stack([test_cols[p] for p in active])
    d_off_te = ((raw_test["date"] - pd.Timestamp("2017-08-16")).dt.days + 1).to_numpy()
    is_dense_te = raw_test["family"].isin(dense_set).to_numpy()
    alpha_m3 = float(cfg["params"]["alpha_m3"])
    w_h = cfg["weights_by_horizon"]
    w_rh = cfg["weights_by_regime_horizon"]

    pred_log = np.zeros(len(raw_test), dtype=np.float64)
    for bname, ds in HORIZON_GROUPS:
        mh = np.isin(d_off_te, ds)
        p_m2 = np.clip(X_test[mh] @ np.array([w_h[bname][p] for p in active], dtype=np.float64), 0.0, None) if alpha_m3 < 1.0 else 0.0
        p_m3 = np.zeros(mh.sum(), dtype=np.float64)
        if alpha_m3 > 0.0:
            for rname, rflag in [("dense", True), ("sparse", False)]:
                mr_sub = is_dense_te[mh] == rflag
                p_m3[mr_sub] = np.clip(X_test[mh][mr_sub] @ np.array([w_rh[rname][bname][p] for p in active], dtype=np.float64), 0.0, None)
        pred_log[mh] = (1.0 - alpha_m3) * p_m2 + alpha_m3 * p_m3

    cut_dt = pd.Timestamp("2017-08-16") - pd.Timedelta(days=90)
    ssum = raw_train[raw_train["date"] >= cut_dt].groupby(["store_nbr", "family"])["sales"].sum()
    z_keys = set(ssum[ssum <= 1e-6].index)
    z_mask = np.array([((int(st), str(fam)) in z_keys) and (str(fam) != "SCHOOL AND OFFICE SUPPLIES") for st, fam in zip(raw_test["store_nbr"], raw_test["family"])])
    pred_log[z_mask] = 0.0
    pred_log = _apply_cal_v12(pred_log, is_dense_te, d_off_te, cfg["calibration"])
    pred_log[z_mask] = 0.0

    pred_sales = np.clip(np.expm1(pred_log), 0.0, None)
    sub_out = pd.DataFrame({"id": raw_test["id"].to_numpy(), "sales": pred_sales})
    out_path = Path("submissions/submission_v12_zenith.csv")
    sub_out.to_csv(out_path, index=False)
    print(f"\n[EXPORTED] {out_path} (rows={len(sub_out)}, mean={pred_sales.mean():.2f}, sum={pred_sales.sum():,.1f}, zeros={(pred_sales==0).sum()})")

    # Physics Diff Audit vs V11 / V10 / V6
    v11 = pd.read_csv("submissions/submission_v11_leap.csv").sort_values("id").reset_index(drop=True)
    v10 = pd.read_csv("submissions/submission_v10_breakthrough.csv").sort_values("id").reset_index(drop=True)
    v6 = pd.read_csv("submissions/submission_v6_grandmaster.csv").sort_values("id").reset_index(drop=True)
    l12 = np.log1p(sub_out["sales"].to_numpy())
    l11 = np.log1p(v11["sales"].to_numpy())
    l10 = np.log1p(v10["sales"].to_numpy())
    l6 = np.log1p(v6["sales"].to_numpy())
    print("\n=== V12 vs V11 / V10 / V6 PHYSICS DIFF AUDIT ===")
    print(f"  corr_log1p(V12, V11) = {np.corrcoef(l12, l11)[0,1]:.6f} | mean|diff log1p| = {np.mean(np.abs(l12-l11)):.5f}")
    print(f"  corr_log1p(V12, V10) = {np.corrcoef(l12, l10)[0,1]:.6f} | mean|diff log1p| = {np.mean(np.abs(l12-l10)):.5f}")
    print(f"  corr_log1p(V12, V6)  = {np.corrcoef(l12, l6)[0,1]:.6f}  | mean|diff log1p| = {np.mean(np.abs(l12-l6)):.5f}")
    comp = raw_test[["date", "store_nbr", "family"]].copy()
    comp["v11"] = v11["sales"].to_numpy()
    comp["v12"] = sub_out["sales"].to_numpy()
    sch = comp[comp["family"] == "SCHOOL AND OFFICE SUPPLIES"]
    print(f"  SCHOOL Total/day: V11={sch['v11'].sum()/16.0:,.1f} | V12={sch['v12'].sum()/16.0:,.1f}")
    print(f"  2017-08-16 Day-1 Total: V11={comp[comp['date']=='2017-08-16']['v11'].sum():,.0f} | V12={comp[comp['date']=='2017-08-16']['v12'].sum():,.0f}")
    print(f"\n=== V12 ZENITH COMPLETE in {(time.time() - t_all)/60.0:.1f} min ===", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "p39", "exact16", "direct_div", "dl", "opt", "full"])
    args = ap.parse_args()

    keys_list = ensure_canonical_fold_keys("data")
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    dense_set = set(compute_dense_staple_families(raw_train))

    if args.stage in ("all", "p39"):
        stage_p39(keys_list)

    panel_v11 = None
    if args.stage in ("all", "exact16", "direct_div", "dl"):
        need_e = args.stage in ("all", "exact16") and any(not is_pillar_cached(p) for p in (P40_NAME, P41_NAME))
        need_d = args.stage in ("all", "direct_div") and any(not is_pillar_cached(p) for p in (P42_NAME, P43_NAME))
        need_dl = args.stage in ("all", "dl") and (not is_pillar_cached(P44_NAME))
        if need_e or need_d or need_dl:
            panel_v11 = build_base_panel_v11("data", promo_mode="raw", med_cutoff="2017-05-01")

    if args.stage in ("all", "exact16") and panel_v11 is not None:
        stage_exact16(panel_v11, keys_list)
    if args.stage in ("all", "direct_div") and panel_v11 is not None:
        stage_direct_div(panel_v11, keys_list)
    if args.stage in ("all", "dl") and panel_v11 is not None:
        stage_dl(panel_v11, keys_list)

    if panel_v11 is not None:
        del panel_v11
        gc.collect()

    if args.stage in ("all", "opt"):
        cfg, passed = stage_opt(keys_list, dense_set)
        if args.stage == "all":
            if passed:
                stage_full(cfg)
            else:
                print("\n[STOPPED] V12 Promotion Gate did NOT pass. Submission not exported.", flush=True)
                sys.exit(2)
    elif args.stage == "full":
        stage_full(None)


if __name__ == "__main__":
    main()
