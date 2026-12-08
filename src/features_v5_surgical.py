"""
Store Sales V10 Surgical Feature Engine, Seasonal Weighting & Stage-1 Ridge Extrapolator
========================================================================================
Wraps src.features_v4 cleanly without altering V6-V9 reproducibility.
Stage-0 Gate A proved pure G_CORE_V4 + Seasonal-Similarity Weighting outperforms
unpruned surgical additions on 3-Fold (F1, F2, FS16) mean, while Stage-0 Gate B proved
Stage-1 Smooth Ridge + Stage-2 GBDT Hurdle-Residual fixes tree extrapolation ceilings
(especially 2017 Sierra SCHOOL AND OFFICE SUPPLIES).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.cv_utils_v6 import G_CORE_V4
from src.features_v4 import (
    SIERRA_AMAZON_STATES,
    build_base_panel_v4,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)

G_V10_FEATS: List[str] = list(G_CORE_V4)
SIERRA_STATE_SET = set(SIERRA_AMAZON_STATES)


def build_base_panel_v5(data_dir: str = "data", promo_mode: str = "raw") -> Dict:
    """Wraps build_base_panel_v4 for V10 pipelines."""
    return build_base_panel_v4(data_dir=data_dir, promo_mode=promo_mode)


def extract_horizon_features_v5(
    panel: Dict,
    horizon: int = 16,
    start_date: str = "2014-05-01",
    end_date: Optional[str] = None,
    val_end_date: Optional[str] = None,
    drop_store52_dummy: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str]]:
    """Extracts V10 horizon dataframe keeping strictly verified G_V10_FEATS + Ridge helpers."""
    tr_df, te_df, _, cat_cols = extract_horizon_features_v4(
        panel,
        horizon=horizon,
        start_date=start_date,
        end_date=end_date,
        val_end_date=val_end_date,
        drop_store52_dummy=drop_store52_dummy,
    )
    return tr_df, te_df, list(G_V10_FEATS), cat_cols


def extract_eval_exact_horizon_v5(
    panel: Dict,
    eval_start: str,
    eval_end: str,
    val_end_date: Optional[str] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Extracts 16-day evaluation window aligned to exact h=1..16."""
    df_ev, _ = extract_eval_exact_horizon(
        panel, eval_start=eval_start, eval_end=eval_end, val_end_date=val_end_date
    )
    return df_ev, list(G_V10_FEATS)


def seasonal_exp_decay(
    dates: pd.Series,
    target_doy: int,
    halflife: float = 240.0,
    alpha: float = 2.0,
    xmas_down: float = 0.4,
) -> np.ndarray:
    """Strictly causal recency decay boosted around target_doy and dampened on Dec-Jan peaks."""
    d_ago = (dates.max() - dates).dt.days.to_numpy(dtype=np.float32)
    w = np.exp(-np.log(2.0) * d_ago / float(halflife))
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


def _build_ridge_design(
    df: pd.DataFrame, fam_cats: List[str], type_cats: List[str]
) -> np.ndarray:
    """Smooth extrapolatable linear basis strictly using causal origin + known calendar/promo features."""
    num_cols = [
        "orig_ewm_015", "orig_rmean_14", "orig_rmean_28", "orig_dow_ewm_4",
        "yoy_dow_mean_3", "yoy_growth_28", "yoy_adjusted_anchor",
        "log1p_promo", "is_payday",
        "is_true_nat_holiday", "is_local_holiday",
        "fourier_sin_7_1", "fourier_cos_7_1", "fourier_sin_7_2", "fourier_cos_7_2",
        "fourier_sin_365_1", "fourier_cos_365_1", "fourier_sin_365_2", "fourier_cos_365_2",
    ]
    X_num = np.nan_to_num(df[num_cols].to_numpy(dtype=np.float32), nan=0.0)
    is_post_pay = df["day"].isin([1, 2, 3, 16, 17, 18]).to_numpy(dtype=np.float32)

    is_sch_sierra = (
        (df["family"].astype(str) == "SCHOOL AND OFFICE SUPPLIES")
        & df["state"].astype(str).isin(SIERRA_STATE_SET)
    ).to_numpy(dtype=np.float32)
    doy = df["dayofyear"].to_numpy(dtype=np.float32)
    in_jul15_sep = is_sch_sierra * ((doy >= 196) & (doy <= 275)).astype(np.float32)
    sch_ramp = in_jul15_sep * ((doy - 210.0) / 30.0)
    lp_vec = df["log1p_promo"].to_numpy(dtype=np.float32)
    sch_promo = in_jul15_sep * lp_vec

    fam_codes = pd.Categorical(df["family"].astype(str), categories=fam_cats).codes
    typ_codes = pd.Categorical(df["type"].astype(str), categories=type_cats).codes
    dow_codes = df["dayofweek"].to_numpy(dtype=np.int32)

    F_oh = np.eye(len(fam_cats), dtype=np.float32)[fam_codes]
    T_oh = np.eye(len(type_cats), dtype=np.float32)[typ_codes]
    D_oh = np.eye(7, dtype=np.float32)[dow_codes]

    F_promo = F_oh * lp_vec[:, None]
    F_pay = F_oh * df["is_payday"].to_numpy(dtype=np.float32)[:, None]

    return np.hstack([
        X_num,
        is_post_pay[:, None],
        in_jul15_sep[:, None],
        sch_ramp[:, None],
        sch_promo[:, None],
        F_oh,
        T_oh,
        D_oh,
        F_promo,
        F_pay,
    ]).astype(np.float32)


def fit_predict_stage1_ridge(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    sample_weight: np.ndarray,
    alpha: float = 150.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits strictly causal global Stage-1 Ridge baseline and returns (p_tr, p_va) clipped >= 0."""
    fam_cats = sorted(tr_df["family"].astype(str).unique().tolist())
    type_cats = sorted(tr_df["type"].astype(str).unique().tolist())
    X_tr = _build_ridge_design(tr_df, fam_cats, type_cats)
    X_va = _build_ridge_design(va_df, fam_cats, type_cats)
    y_tr = tr_df["log_sales"].to_numpy(dtype=np.float32)
    reg = Ridge(alpha=float(alpha), solver="lsqr")
    reg.fit(X_tr, y_tr, sample_weight=sample_weight)
    p_tr = np.clip(reg.predict(X_tr), 0.0, None).astype(np.float32)
    p_va = np.clip(reg.predict(X_va), 0.0, None).astype(np.float32)
    return p_tr, p_va


def fit_predict_stage1_ridge_per_family(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    sample_weight: np.ndarray,
    alpha: float = 40.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fits strictly causal 33 per-family Stage-1 Ridge baselines (dedicated slope per family)."""
    num_cols = [
        "orig_ewm_015", "orig_rmean_14", "orig_rmean_28", "orig_dow_ewm_4",
        "yoy_dow_mean_3", "yoy_growth_28", "yoy_adjusted_anchor",
        "log1p_promo", "is_payday",
        "is_true_nat_holiday", "is_local_holiday",
        "fourier_sin_7_1", "fourier_cos_7_1",
        "fourier_sin_365_1", "fourier_cos_365_1", "fourier_sin_365_2", "fourier_cos_365_2",
    ]
    type_cats = sorted(tr_df["type"].astype(str).unique().tolist())

    def _fam_X(df: pd.DataFrame) -> np.ndarray:
        Xn = np.nan_to_num(df[num_cols].to_numpy(dtype=np.float32), nan=0.0)
        is_pp = df["day"].isin([1, 2, 3, 16, 17, 18]).to_numpy(dtype=np.float32)
        is_sch_s = ((df["family"].astype(str) == "SCHOOL AND OFFICE SUPPLIES") & df["state"].astype(str).isin(SIERRA_STATE_SET)).to_numpy(dtype=np.float32)
        doy = df["dayofyear"].to_numpy(dtype=np.float32)
        jul_sep = is_sch_s * ((doy >= 196) & (doy <= 275)).astype(np.float32)
        ramp = jul_sep * ((doy - 210.0) / 30.0)
        Tc = np.eye(len(type_cats), dtype=np.float32)[pd.Categorical(df["type"].astype(str), categories=type_cats).codes]
        Dc = np.eye(7, dtype=np.float32)[df["dayofweek"].to_numpy(dtype=np.int32)]
        return np.hstack([Xn, is_pp[:, None], jul_sep[:, None], ramp[:, None], Tc, Dc]).astype(np.float32)

    X_tr_all = _fam_X(tr_df)
    X_va_all = _fam_X(va_df)
    y_tr_all = tr_df["log_sales"].to_numpy(dtype=np.float32)
    tr_fam = tr_df["family"].astype(str).to_numpy()
    va_fam = va_df["family"].astype(str).to_numpy()

    p_tr = np.zeros(len(tr_df), dtype=np.float32)
    p_va = np.zeros(len(va_df), dtype=np.float32)
    for fam in np.unique(tr_fam):
        mt = tr_fam == fam
        mv = va_fam == fam
        reg = Ridge(alpha=float(alpha), solver="lsqr")
        reg.fit(X_tr_all[mt], y_tr_all[mt], sample_weight=sample_weight[mt])
        p_tr[mt] = np.clip(reg.predict(X_tr_all[mt]), 0.0, None).astype(np.float32)
        if mv.any():
            p_va[mv] = np.clip(reg.predict(X_va_all[mv]), 0.0, None).astype(np.float32)
    return p_tr, p_va
