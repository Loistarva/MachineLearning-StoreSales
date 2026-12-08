"""
Step 3C Boost: Train & Cache P18_DL_TabResNet_4BW_14 (PyTorch Tabular ResNet + Learned Skip)
===========================================================================================
Trained on 2014-05-01+ (capturing all 3 August School & YoY cycles!) with full YoY,
promo_mode='dropout_fix', entity embeddings, 2 Pre-Norm Residual Blocks, learned 3-anchor
skip weighting, and Hurdle output across 4 week-aligned horizon buckets.
"""

import gc
import sys
import time
import warnings
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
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

DL_CAT_COLS: List[str] = ["store_nbr", "family", "city", "state", "type", "cluster"]

DL_NUM_COLS: List[str] = [
    "dayofweek", "is_weekend", "is_month_start", "is_month_end",
    "fourier_sin_7_1", "fourier_cos_7_1", "fourier_sin_7_2", "fourier_cos_7_2",
    "fourier_sin_30_1", "fourier_cos_30_1", "fourier_sin_365_1", "fourier_cos_365_1",
    "fourier_sin_365_2", "fourier_cos_365_2",
    "is_payday", "days_to_next_payday", "days_since_last_payday",
    "is_payday_minus_1", "is_payday_plus_1", "is_true_holiday",
    "days_to_next_nat_holiday", "days_since_last_nat_holiday", "is_nat_holiday_eve",
    "is_sierra_school", "is_costa_school", "school_doy_progress",
    "earthquake_decay", "oil_diff_30",
    "log1p_promo", "has_promo", "promo_lag_1", "promo_lag_7", "promo_lead_1",
    "promo_rolling_mean_7", "promo_rolling_mean_28", "promo_diff_dow",
    "promo_store_sum", "promo_family_sum", "store_promo_vs_dow_ratio",
    "yoy_lag_364", "yoy_dow_mean_3", "yoy_growth_28", "yoy_adjusted_anchor",
    "yoy_lag_728", "sf_yoy_364",
    "lag_h_0", "lag_h_1", "lag_h_7", "same_dow_lag_1", "same_dow_lag_2",
    "orig_ewm_03", "orig_ewm_015", "orig_ewm_005",
    "orig_rmean_7", "orig_rmean_28", "orig_rmean_112", "orig_rstd_28",
    "orig_zero_ratio_7", "orig_zero_ratio_28", "orig_zero_ratio_56", "orig_days_since_pos",
    "orig_dow_mean_4", "orig_dow_mean_8", "orig_dow_ewm_4",
    "anchor_deseas", "promo_lift_hist",
    "fam_orig_ewm", "fam_orig_dow", "st_orig_ewm", "st_orig_dow",
    "tr_orig_ewm", "tr_orig_dow", "sf_orig_dow", "cf_orig_dow",
    "trend_ewm_ratio", "trend_7_28", "trend_28_112", "dow_vs_mean28", "series_vs_fam_dow",
]

SKIP_COLS: List[str] = ["anchor_deseas", "orig_dow_ewm_4", "yoy_adjusted_anchor"]


class PreNormResBlock(nn.Module):
    def __init__(self, hidden: int, dropout: float = 0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x):
        return x + self.net(x)


class TabResNetHurdle(nn.Module):
    def __init__(self, cat_dims: List[int], n_num: int, hidden: int = 256):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(n, min(16, (n + 1) // 2 + 2)) for n in cat_dims])
        in_dim = n_num + sum(e.embedding_dim for e in self.embs)
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.block1 = PreNormResBlock(hidden, dropout=0.10)
        self.block2 = PreNormResBlock(hidden, dropout=0.10)
        self.head_norm = nn.LayerNorm(hidden)
        self.head_delta = nn.Linear(hidden, 1)
        self.head_prob = nn.Linear(hidden, 1)
        self.head_skip_w = nn.Linear(hidden, 3)

    def forward(self, x_cat, x_num, skip_raw):
        embs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        h = self.in_proj(torch.cat([x_num] + embs, dim=1))
        h = self.head_norm(self.block2(self.block1(h)))
        skip_w = torch.softmax(self.head_skip_w(h), dim=-1)
        skip = torch.sum(skip_w * skip_raw, dim=-1)
        delta = self.head_delta(h).squeeze(-1)
        p_pos = torch.sigmoid(self.head_prob(h).squeeze(-1))
        mu_pos = torch.relu(skip + delta)
        return p_pos * mu_pos


def extract_skip_raw(df: pd.DataFrame) -> np.ndarray:
    fallback = np.nan_to_num(df["orig_ewm_015"].to_numpy(dtype=np.float32), nan=0.0)
    cols = []
    for c in SKIP_COLS:
        v = df[c].to_numpy(dtype=np.float32).copy()
        m = np.isnan(v)
        if m.any():
            v[m] = fallback[m]
        cols.append(v)
    return np.column_stack(cols).astype(np.float32)


def prepare_fold_tensors(tr_df: pd.DataFrame, eval_df: pd.DataFrame) -> Tuple:
    x_tr = tr_df[DL_NUM_COLS].to_numpy(dtype=np.float32).copy()
    x_va = eval_df[DL_NUM_COLS].to_numpy(dtype=np.float32).copy()
    meds = np.nanmedian(x_tr, axis=0)
    meds = np.where(np.isnan(meds), 0.0, meds).astype(np.float32)
    for arr in (x_tr, x_va):
        nm = np.isnan(arr)
        if nm.any():
            arr[nm] = np.take(meds, np.where(nm)[1])
    mean = np.mean(x_tr, axis=0, dtype=np.float64).astype(np.float32)
    std = np.std(x_tr, axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-5, 1.0, std).astype(np.float32)
    x_tr = np.clip((x_tr - mean) / std, -8.0, 8.0).astype(np.float32)
    x_va = np.clip((x_va - mean) / std, -8.0, 8.0).astype(np.float32)

    c_tr = np.column_stack([tr_df[c].cat.codes.to_numpy(dtype=np.int64) for c in DL_CAT_COLS])
    c_va = np.column_stack([eval_df[c].cat.codes.to_numpy(dtype=np.int64) for c in DL_CAT_COLS])
    s_tr = extract_skip_raw(tr_df)
    s_va = extract_skip_raw(eval_df)
    y_tr = tr_df["log_sales"].to_numpy(dtype=np.float32)
    w_tr = exp_decay(tr_df["date"], 180.0).astype(np.float32)
    w_tr = (w_tr / np.mean(w_tr)).astype(np.float32)
    return (
        torch.from_numpy(c_tr), torch.from_numpy(x_tr), torch.from_numpy(s_tr),
        torch.from_numpy(y_tr), torch.from_numpy(w_tr),
        torch.from_numpy(c_va), torch.from_numpy(x_va), torch.from_numpy(s_va),
    )


def fit_predict_tab_resnet_bucket(
    tr_df: pd.DataFrame, eval_df: pd.DataFrame, cat_dims: List[int], seeds: List[int], n_epochs: int = 10
) -> np.ndarray:
    c_tr, x_tr, s_tr, y_tr, w_tr, c_va, x_va, s_va = prepare_fold_tensors(tr_df, eval_df)
    N = len(tr_df)
    batch_size = 4096
    seed_preds = []

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        mdl = TabResNetHurdle(cat_dims, n_num=len(DL_NUM_COLS), hidden=256)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=3e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

        for _ in range(n_epochs):
            mdl.train()
            perm = torch.randperm(N)
            for start in range(0, N, batch_size):
                idx = perm[start:start + batch_size]
                opt.zero_grad()
                pred = mdl(c_tr[idx], x_tr[idx], s_tr[idx])
                wb = w_tr[idx]
                loss = torch.sum(wb * (pred - y_tr[idx]) ** 2) / (torch.sum(wb) + 1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sched.step()

        mdl.eval()
        with torch.no_grad():
            preds = []
            for start in range(0, len(eval_df), 8192):
                preds.append(
                    mdl(c_va[start:start + 8192], x_va[start:start + 8192], s_va[start:start + 8192]).numpy()
                )
            p_va = np.concatenate(preds).astype(np.float64)
        seed_preds.append(np.clip(p_va, 0.0, None))
        del mdl, opt, sched

    del c_tr, x_tr, s_tr, y_tr, w_tr, c_va, x_va, s_va
    gc.collect()
    return np.mean(seed_preds, axis=0)


def main():
    if is_pillar_cached("P18_DL_TabResNet_4BW_14"):
        print("[SKIP] P18_DL_TabResNet_4BW_14 already cached.")
        return

    t0 = time.time()
    keys_list = ensure_canonical_fold_keys("data")
    panel = build_base_panel_v4("data", promo_mode="dropout_fix")
    cat_dims = [int(panel["df_grid"][c].astype("category").cat.categories.size) for c in DL_CAT_COLS]

    res_va = [[] for _ in FOLDS]
    res_pr = [[] for _ in FOLDS]
    h_specs = [(2, [1, 2]), (7, list(range(3, 8))), (14, list(range(8, 15))), (16, [15, 16])]

    for h_val, d_list in h_specs:
        tb = time.time()
        df14, _, _, _ = extract_horizon_features_v4(
            panel, horizon=h_val, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        cm14 = build_clean_train_mask(df14)
        # Keep 100% recent rows (>= 2016-11-01) and stride-2 older rows (< 2016-11-01) for speed + full Aug cycles
        d_ord = (df14["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
        is_recent = (df14["date"] >= pd.Timestamp("2016-11-01")).to_numpy()
        tr_keep_mask = cm14 & (is_recent | (d_ord % 2 == 0))

        for fi, (vs, ve) in enumerate(FOLDS, 1):
            vs_dt = pd.Timestamp(vs)
            tr_f = df14.iloc[(df14["date"] < vs_dt).to_numpy() & tr_keep_mask]
            dts = [vs_dt + pd.Timedelta(days=d - 1) for d in d_list]
            va_f = patch_boundary_promo_leads(df14[df14["date"].isin(dts)], panel, ve)
            p = fit_predict_tab_resnet_bucket(tr_f, va_f, cat_dims, seeds=[42, 1042], n_epochs=10)
            res_va[fi - 1].append(va_f[["date", "store_nbr", "family"]])
            res_pr[fi - 1].append(p)
        del df14
        gc.collect()
        print(f"  [TabResNet h={h_val}] bucket finished in {time.time() - tb:.1f}s", flush=True)

    for fi in range(1, 6):
        va_cat = pd.concat(res_va[fi - 1], ignore_index=True)
        p_cat = np.concatenate(res_pr[fi - 1])
        align_and_save_oof("P18_DL_TabResNet_4BW_14", fi, va_cat, p_cat, keys_list[fi - 1])
    log_pillar_summary("P18_DL_TabResNet_4BW_14", keys_list, time.time() - t0)


if __name__ == "__main__":
    main()
