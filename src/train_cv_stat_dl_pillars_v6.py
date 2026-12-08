"""
Step 3C: Train & Cache Statistical & Sequence Deep Learning Pillars on 5-Fold CV
=================================================================================
Uses promo_mode='dropout_fix' (GlitchFix) cleanly so isolated store promo dropouts
do not corrupt smooth linear/neural responses.

Pillars:
  - P12_Ridge_MH_Interact_15     (33 Per-Family Interaction Ridge across h=7,14,16, hl=110d)
  - P13_DL_Seq2Seq_MultiOut_16   (PyTorch 16-Day Simultaneous Multi-Output Dilated 1D-TCN
                                  + DLinear Seasonal Skip + Entity Embeddings + Future Decoder)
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
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
import torch.nn as nn

torch.set_num_threads(16)

from src.cv_utils_v6 import (
    FOLDS,
    align_and_save_oof,
    ensure_canonical_fold_keys,
    exp_decay,
    is_pillar_cached,
    log_pillar_summary,
    patch_boundary_promo_leads,
)
from src.features_v4 import build_base_panel_v4, build_clean_train_mask, extract_horizon_features_v4


def fit_predict_ridge_family(tr_fit: pd.DataFrame, va_df: pd.DataFrame) -> np.ndarray:
    num_cols = [
        "anchor_deseas", "orig_dow_ewm_4", "orig_ewm_015", "orig_rmean_28",
        "sf_yoy_364", "yoy_dow_mean_3", "yoy_adjusted_anchor",
        "log1p_promo", "promo_diff_dow", "promo_rolling_mean_7", "promo_store_sum",
        "is_payday", "is_payday_minus_1", "is_payday_plus_1", "is_month_end",
        "is_true_holiday", "is_nat_holiday_eve", "is_sierra_school",
        "fourier_sin_7_1", "fourier_cos_7_1", "fourier_sin_7_2", "fourier_cos_7_2",
        "fourier_sin_30_1", "fourier_cos_30_1",
    ]
    va_pred = np.zeros(len(va_df), dtype=np.float64)
    tr_fam = tr_fit["family"].astype(str).to_numpy()
    va_fam = va_df["family"].astype(str).to_numpy()
    for fam in sorted(np.unique(va_fam)):
        m_tr = tr_fam == fam
        m_va = va_fam == fam
        tr_sub, va_sub = tr_fit.iloc[m_tr], va_df.iloc[m_va]
        w = exp_decay(tr_sub["date"], 110.0)
        tr_cat = pd.DataFrame({
            "store_nbr": tr_sub["store_nbr"].astype(str),
            "dow": tr_sub["dayofweek"].astype(str),
            "st_dow": tr_sub["store_nbr"].astype(str) + "_" + tr_sub["dayofweek"].astype(str),
            "st_school": tr_sub["store_nbr"].astype(str) + "_" + tr_sub["is_sierra_school"].astype(str),
            "pay_me": tr_sub["is_payday"].astype(str) + "_" + tr_sub["is_month_end"].astype(str),
        })
        va_cat = pd.DataFrame({
            "store_nbr": va_sub["store_nbr"].astype(str),
            "dow": va_sub["dayofweek"].astype(str),
            "st_dow": va_sub["store_nbr"].astype(str) + "_" + va_sub["dayofweek"].astype(str),
            "st_school": va_sub["store_nbr"].astype(str) + "_" + va_sub["is_sierra_school"].astype(str),
            "pay_me": va_sub["is_payday"].astype(str) + "_" + va_sub["is_month_end"].astype(str),
        })
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        c_tr, c_va = ohe.fit_transform(tr_cat), ohe.transform(va_cat)
        x_tr = tr_sub[num_cols].to_numpy(dtype=np.float32).copy()
        x_va = va_sub[num_cols].to_numpy(dtype=np.float32).copy()
        meds = np.where(np.isnan(np.nanmedian(x_tr, axis=0)), 0.0, np.nanmedian(x_tr, axis=0))
        for m in (x_tr, x_va):
            nm = np.isnan(m)
            if nm.any():
                m[nm] = np.take(meds, np.where(nm)[1])
        sc = StandardScaler()
        X_tr = np.hstack([sc.fit_transform(x_tr), c_tr])
        X_va = np.hstack([sc.transform(x_va), c_va])
        mdl = Ridge(alpha=60.0, random_state=42)
        mdl.fit(X_tr, tr_sub["log_sales"].to_numpy(dtype=np.float32), sample_weight=w)
        va_pred[m_va] = np.clip(mdl.predict(X_va), 0.0, None).astype(np.float64)
    return va_pred


class Seq2SeqTCNDLinear(nn.Module):
    """
    16-Day Simultaneous Multi-Output Forecaster:
      - Entity embeddings (store, family, city, state, type, cluster)
      - Dilated 1D-TCN encoder over past 56 days
      - Future 16-day exogenous step MLP + joint horizon context
      - DLinear same-DOW 4-week skip connection + dual Hurdle output (p_pos * relu(skip + delta))
    """

    def __init__(self, cat_dims: List[int], c_past: int, c_fut: int, hidden: int = 128):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n, min(16, (n + 1) // 2 + 2)) for n in cat_dims])
        emb_dim = sum(e.embedding_dim for e in self.embs)

        self.tcn = nn.Sequential(
            nn.Conv1d(c_past, 64, kernel_size=3, padding=1, dilation=1),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv1d(64, 64, kernel_size=3, padding=4, dilation=4),
            nn.SiLU(),
        )
        # Summarize past: last step + global avg + global std -> 64*3 = 192
        ctx_in = emb_dim + 192
        self.ctx_proj = nn.Sequential(nn.Linear(ctx_in, hidden), nn.LayerNorm(hidden), nn.SiLU())

        self.step_head = nn.Sequential(
            nn.Linear(hidden + c_fut + 1, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 64),
            nn.SiLU(),
        )
        self.head_delta = nn.Linear(64, 1)
        self.head_prob = nn.Linear(64, 1)

    def forward(self, x_cat, x_past, x_fut, skip):
        # x_past: (B, 56, C_past) -> Conv1d expects (B, C_past, 56)
        z = self.tcn(x_past.transpose(1, 2))
        z_sum = torch.cat([z[:, :, -1], z.mean(dim=-1), z.std(dim=-1)], dim=1)
        embs = torch.cat([emb(x_cat[:, i]) for i, emb in enumerate(self.embs)], dim=1)
        ctx = self.ctx_proj(torch.cat([embs, z_sum], dim=1))  # (B, hidden)
        ctx_rep = ctx.unsqueeze(1).expand(-1, 16, -1)  # (B, 16, hidden)
        step_in = torch.cat([ctx_rep, x_fut, skip.unsqueeze(-1)], dim=-1)  # (B, 16, hidden + c_fut + 1)
        h = self.step_head(step_in)
        delta = self.head_delta(h).squeeze(-1)
        p_pos = torch.sigmoid(self.head_prob(h).squeeze(-1))
        mu_pos = torch.relu(skip + delta)
        return p_pos * mu_pos


def prepare_sequence_tensors(panel: Dict):
    """Precomputes compact (N_dates, N_series, C) tensors in ~1s for zero-overhead slicing."""
    df_g = panel["df_grid"]
    n_dates = panel["n_dates"]
    n_series = panel["n_series"]
    all_dates = pd.DatetimeIndex(panel["all_dates"])

    # Reshape helpers (df_grid is sorted store_nbr, family, date)
    def _mat(col: str, dtype=np.float32) -> np.ndarray:
        return df_g[col].to_numpy(dtype=dtype).reshape(n_series, n_dates).T

    mat_log_clean = panel["mat_log"].to_numpy(dtype=np.float32)
    mat_is_open = _mat("is_store_open_day", np.float32)
    mat_log_raw = _mat("log_sales", np.float32)
    mat_sales_raw = _mat("sales", np.float32)
    mat_is_zero = np.where(np.isnan(mat_log_clean), 1.0, (mat_log_clean <= 1e-6).astype(np.float32))
    mat_log_filled = np.nan_to_num(mat_log_clean, nan=0.0)
    mat_promo = _mat("log1p_promo", np.float32)
    mat_pstore = _mat("promo_store_sum", np.float32)
    mat_sin_dow = _mat("fourier_sin_7_1", np.float32)
    mat_cos_dow = _mat("fourier_cos_7_1", np.float32)
    mat_sin_doy = _mat("fourier_sin_365_1", np.float32)
    mat_cos_doy = _mat("fourier_cos_365_1", np.float32)
    mat_payday = _mat("is_payday", np.float32)
    mat_post_pay = _mat("is_post_payday_1_3", np.float32)
    mat_hol = _mat("is_true_holiday", np.float32)
    mat_school = _mat("is_sierra_school", np.float32)

    past_tensor = np.stack([
        mat_log_filled, mat_is_zero, mat_is_open, mat_promo, mat_sin_dow, mat_cos_dow
    ], axis=-1).astype(np.float32)  # (N_dates, N_series, 6)

    fut_tensor = np.stack([
        mat_promo / 5.0, mat_pstore / 7.0, mat_sin_dow, mat_cos_dow,
        mat_payday, mat_post_pay, mat_hol, mat_school, mat_sin_doy, mat_cos_doy,
    ], axis=-1).astype(np.float32)  # (N_dates, N_series, 10)

    # Static categorical codes per series (N_series, 6)
    cat_cols = ["store_nbr", "family", "city", "state", "type", "cluster"]
    s_cats = []
    cat_dims = []
    first_rows = df_g.iloc[0:len(df_g):n_dates]
    for c in cat_cols:
        codes = first_rows[c].cat.codes.to_numpy(dtype=np.int64)
        s_cats.append(codes)
        cat_dims.append(int(df_g[c].cat.categories.size))
    series_cats = np.column_stack(s_cats)  # (N_series, 6)

    series_stores = first_rows["store_nbr"].astype(int).to_numpy()
    series_fams = first_rows["family"].astype(str).to_numpy()
    open_map = {"20": "2015-02-13", "21": "2015-07-24", "22": "2015-10-09", "29": "2015-03-20",
                "36": "2013-05-09", "42": "2015-08-21", "52": "2017-04-20", "53": "2014-05-29"}

    return {
        "all_dates": all_dates,
        "n_dates": n_dates,
        "n_series": n_series,
        "past": torch.from_numpy(past_tensor),
        "fut": torch.from_numpy(fut_tensor),
        "mat_log_clean": mat_log_clean,
        "mat_log_raw": mat_log_raw,
        "mat_is_open": mat_is_open,
        "series_cats": torch.from_numpy(series_cats),
        "cat_dims": cat_dims,
        "series_stores": series_stores,
        "series_fams": series_fams,
    }


def compute_dlinear_skip_batch(mat_log_clean: np.ndarray, orig_idx: np.ndarray, ser_idx: np.ndarray) -> torch.Tensor:
    """Strictly causal 4-week same-DOW mean skip for all 16 horizon steps (B, 16)."""
    B = len(orig_idx)
    out = np.zeros((B, 16), dtype=np.float32)
    for d in range(16):
        k_dow = ((d // 7) + 1) * 7
        target_t = orig_idx + 1 + d
        vals = np.stack([
            mat_log_clean[target_t - k_dow, ser_idx],
            mat_log_clean[target_t - k_dow - 7, ser_idx],
            mat_log_clean[target_t - k_dow - 14, ser_idx],
            mat_log_clean[target_t - k_dow - 21, ser_idx],
        ], axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(vals, axis=0)
        out[:, d] = np.nan_to_num(m, nan=0.0)
    return torch.from_numpy(out)


def train_predict_seq2seq_fold(seq_data: Dict, val_start: str, val_end: str, seeds: List[int]) -> tuple:
    all_dates = seq_data["all_dates"]
    vs_dt = pd.Timestamp(val_start)
    vs_idx = int(np.searchsorted(all_dates.to_numpy(), np.datetime64(vs_dt)))
    orig_val_idx = vs_idx - 1  # last observed date < val_start

    start_train_idx = int(np.searchsorted(all_dates.to_numpy(), np.datetime64(pd.Timestamp("2015-06-01"))))
    # Valid origins: stride-2, strictly orig_t + 16 < vs_idx (so target window <= vs_idx - 1!)
    valid_origs = np.arange(start_train_idx, vs_idx - 16, 2, dtype=np.int64)
    n_series = seq_data["n_series"]

    # Build valid (orig_t, ser_s) pairs where at least origin store is open (not Store 52 pre-open)
    og, sg = np.meshgrid(valid_origs, np.arange(n_series, dtype=np.int64), indexing="ij")
    og_flat = og.reshape(-1)
    sg_flat = sg.reshape(-1)
    # Filter pre-opening / closed origins
    is_open_orig = seq_data["mat_is_open"][og_flat, sg_flat] > 0.5
    og_flat = og_flat[is_open_orig]
    sg_flat = sg_flat[is_open_orig]

    # Sample weights (halflife=120d) & target mask (exclude Jan 1 / Dec 25 / closed days inside 16d target)
    days_ago = (orig_val_idx - og_flat).astype(np.float32)
    w_samples = np.exp(-np.log(2.0) * days_ago / 120.0)
    w_samples = (w_samples / np.mean(w_samples)).astype(np.float32)

    off56 = torch.arange(-55, 1, dtype=torch.long)  # length 56 ending at orig_t
    off16 = torch.arange(1, 17, dtype=torch.long)   # length 16 starting at orig_t + 1

    past_t = seq_data["past"]
    fut_t = seq_data["fut"]
    cat_t = seq_data["series_cats"]
    y_mat = torch.from_numpy(seq_data["mat_log_raw"])
    open_mat = torch.from_numpy(seq_data["mat_is_open"])

    # Precompute skips for training pairs & validation pairs
    skips_tr = compute_dlinear_skip_batch(seq_data["mat_log_clean"], og_flat, sg_flat)
    val_origs = np.full(n_series, orig_val_idx, dtype=np.int64)
    val_sers = np.arange(n_series, dtype=np.int64)
    skips_va = compute_dlinear_skip_batch(seq_data["mat_log_clean"], val_origs, val_sers)

    va_cat = cat_t[val_sers]
    va_past = past_t[torch.from_numpy(val_origs)[:, None] + off56[None, :], torch.from_numpy(val_sers)[:, None]]
    va_fut = fut_t[torch.from_numpy(val_origs)[:, None] + off16[None, :], torch.from_numpy(val_sers)[:, None]]

    N = len(og_flat)
    batch_size = 2048
    n_epochs = 10
    seed_preds = []

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        mdl = Seq2SeqTCNDLinear(seq_data["cat_dims"], c_past=6, c_fut=10, hidden=128)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

        for ep in range(n_epochs):
            mdl.train()
            perm = np.random.permutation(N)
            for start in range(0, N, batch_size):
                idx = perm[start:start + batch_size]
                ob = torch.from_numpy(og_flat[idx])
                sb = torch.from_numpy(sg_flat[idx])
                xb_cat = cat_t[sb]
                xb_past = past_t[ob[:, None] + off56[None, :], sb[:, None]]
                xb_fut = fut_t[ob[:, None] + off16[None, :], sb[:, None]]
                xb_skip = skips_tr[idx]
                yb = y_mat[ob[:, None] + off16[None, :], sb[:, None]]
                mb = open_mat[ob[:, None] + off16[None, :], sb[:, None]]
                wb = torch.from_numpy(w_samples[idx])[:, None] * mb

                opt.zero_grad()
                pred = mdl(xb_cat, xb_past, xb_fut, xb_skip)
                loss = torch.sum(wb * (pred - yb) ** 2) / (torch.sum(wb) + 1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sched.step()

        mdl.eval()
        with torch.no_grad():
            p_va = mdl(va_cat, va_past, va_fut, skips_va).numpy().astype(np.float64)  # (N_series, 16)
        seed_preds.append(np.clip(p_va, 0.0, None))

    pred_mat = np.mean(seed_preds, axis=0)  # (N_series, 16)
    val_dates = pd.date_range(val_start, val_end)
    va_keys = pd.DataFrame({
        "date": np.tile(val_dates.to_numpy(), n_series),
        "store_nbr": np.repeat(seq_data["series_stores"], 16),
        "family": np.repeat(seq_data["series_fams"], 16),
    })
    return va_keys, pred_mat.reshape(-1)


def main():
    keys_list = ensure_canonical_fold_keys("data")
    panel_gf = build_base_panel_v4("data", promo_mode="dropout_fix")

    # 1. P12_Ridge_MH_Interact_15 (33 Per-Family Interaction Ridge across h=7,14,16)
    if not is_pillar_cached("P12_Ridge_MH_Interact_15"):
        t0 = time.time()
        res_va = [[] for _ in FOLDS]
        res_pr = [[] for _ in FOLDS]
        for h_val, d_list in [(7, list(range(1, 8))), (14, list(range(8, 15))), (16, [15, 16])]:
            tr_15, _, _, _ = extract_horizon_features_v4(
                panel_gf, horizon=h_val, start_date="2015-01-01", end_date="2017-08-15", val_end_date="2017-08-15"
            )
            cm15 = build_clean_train_mask(tr_15)
            for fi, (vs, ve) in enumerate(FOLDS, 1):
                vs_dt = pd.Timestamp(vs)
                tr_f = tr_15.iloc[(tr_15["date"] < vs_dt).to_numpy() & cm15]
                dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_list]
                va_f = patch_boundary_promo_leads(tr_15[tr_15["date"].isin(dts)], panel_gf, ve)
                p = fit_predict_ridge_family(tr_f, va_f)
                res_va[fi - 1].append(va_f[["date", "store_nbr", "family"]])
                res_pr[fi - 1].append(p)
            del tr_15
            gc.collect()
        for fi in range(1, 6):
            va_cat = pd.concat(res_va[fi - 1], ignore_index=True)
            p_cat = np.concatenate(res_pr[fi - 1])
            align_and_save_oof("P12_Ridge_MH_Interact_15", fi, va_cat, p_cat, keys_list[fi - 1])
        log_pillar_summary("P12_Ridge_MH_Interact_15", keys_list, time.time() - t0)

    # 2. P13_DL_Seq2Seq_MultiOut_16 (PyTorch 16-Day Multi-Output TCN + DLinear)
    if not is_pillar_cached("P13_DL_Seq2Seq_MultiOut_16"):
        t0 = time.time()
        seq_data = prepare_sequence_tensors(panel_gf)
        for fi, (vs, ve) in enumerate(FOLDS, 1):
            va_keys, p_vec = train_predict_seq2seq_fold(seq_data, vs, ve, seeds=[42, 2026])
            sc = align_and_save_oof("P13_DL_Seq2Seq_MultiOut_16", fi, va_keys, p_vec, keys_list[fi - 1])
            print(f"  [Seq2Seq Fold {fi}] RMSLE = {sc:.5f}", flush=True)
        log_pillar_summary("P13_DL_Seq2Seq_MultiOut_16", keys_list, time.time() - t0)


if __name__ == "__main__":
    main()
