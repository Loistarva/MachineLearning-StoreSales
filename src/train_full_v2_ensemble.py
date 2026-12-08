"""
Phase 12 Full-Data Retraining & Multi-Architecture V2 Ensemble
==============================================================
Trains 6 CV-validated diverse model pillars on 100% of clean training data
(2016-01-01 to 2017-08-15, Store 52 pre-opening dummy rows dropped):
  1. LGB_DeepWide (Global h=16, half=120d, leaves=127, 2-seed bagged)  [weight=0.2947]
  2. LGB_4B_Deep  (4-Bucket Direct h=4/8/12/16, half=120d, leaves=127) [weight=0.2286]
  3. CatBoost     (Global h=16, half=90d, depth=7, native cats)         [weight=0.1555]
  4. LGB_4B_63    (4-Bucket Direct h=4/8/12/16, half=90d, leaves=63)    [weight=0.1461]
  5. NN_ResMLP    (PyTorch TabularResNet Anchor, half=90d, 2-seed)      [weight=0.1065]
  6. LGB_Direct_63(Global h=16, half=90d, leaves=63)                    [weight=0.0685]

All weights were strictly validated via Leave-One-Fold-Out (LOFO) 3-Fold
Rolling-Origin Cross-Validation (LOFO Mean RMSLE = 0.38276, All-OOF = 0.38203).

Outputs:
  - submissions/submission.csv
  - submissions/submission_final.csv
  - submissions/submission_v2_ensemble.csv
"""

import sys
import time
import warnings
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler

from src.features_v2 import build_base_panel, extract_horizon_features


WEIGHTS = {
    "LGB_DeepWide": 0.2947,
    "LGB_4B_Deep": 0.2286,
    "CatBoost": 0.1555,
    "LGB_4B_63": 0.1461,
    "NN_ResMLP": 0.1065,
    "LGB_Direct_63": 0.0685,
}
_w_sum = sum(WEIGHTS.values())
WEIGHTS = {k: v / _w_sum for k, v in WEIGHTS.items()}


def exp_decay_weight(dates_series: pd.Series, halflife_days: float) -> np.ndarray:
    max_d = dates_series.max()
    days_ago = (max_d - dates_series).dt.days.to_numpy(dtype=np.float32)
    return np.exp(-np.log(2.0) * days_ago / halflife_days)


def build_anchor(df: pd.DataFrame) -> np.ndarray:
    a1 = df["orig_dow_ewm_4"].to_numpy(dtype=np.float32)
    a2 = df["orig_ewm_015"].to_numpy(dtype=np.float32)
    a3 = df["orig_rmean_14"].to_numpy(dtype=np.float32)
    valid1 = ~np.isnan(a1)
    valid2 = ~np.isnan(a2)
    anchor = np.where(
        valid1 & valid2,
        0.55 * a1 + 0.45 * a2,
        np.where(valid2, a2, np.where(valid1, a1, a3)),
    )
    return np.nan_to_num(anchor, nan=0.0).astype(np.float32)


class TabularResNet(nn.Module):
    def __init__(self, cat_dims, n_cont, hidden=256):
        super().__init__()
        self.embs = nn.ModuleList(
            [nn.Embedding(n_cat, min(16, (n_cat + 1) // 2 + 2)) for n_cat in cat_dims]
        )
        emb_dim = sum(e.embedding_dim for e in self.embs)
        in_dim = emb_dim + n_cont
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.act = nn.SiLU()
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x_cat, x_cont, anchor):
        e = [emb(x_cat[:, i]) for i, emb in enumerate(self.embs)]
        x = torch.cat(e + [x_cont], dim=1)
        h = self.in_proj(x)
        h = self.act(h + self.block1(h))
        delta = self.head(h).squeeze(-1)
        return anchor + delta


def train_predict_nn(train_df, test_df, feat_cols, cat_cols, seeds=(42, 2026)):
    cont_cols = [c for c in feat_cols if c not in cat_cols]

    # Ensure identical categorical codes between train and test
    tr_cats, te_cats, cat_dims = [], [], []
    for c in cat_cols:
        tr_c = train_df[c].cat.codes.to_numpy(dtype=np.int64)
        te_c = test_df[c].cat.codes.to_numpy(dtype=np.int64)
        tr_cats.append(tr_c)
        te_cats.append(te_c)
        cat_dims.append(max(int(tr_c.max()), int(te_c.max())) + 1)
    tr_cat_mat = np.column_stack(tr_cats)
    te_cat_mat = np.column_stack(te_cats)

    tr_cont = train_df[cont_cols].to_numpy(dtype=np.float32).copy()
    te_cont = test_df[cont_cols].to_numpy(dtype=np.float32).copy()
    meds = np.nanmedian(tr_cont, axis=0)
    meds = np.where(np.isnan(meds), 0.0, meds)
    nan_tr = np.isnan(tr_cont)
    nan_te = np.isnan(te_cont)
    if nan_tr.any():
        tr_cont[nan_tr] = np.take(meds, np.where(nan_tr)[1])
    if nan_te.any():
        te_cont[nan_te] = np.take(meds, np.where(nan_te)[1])

    scaler = StandardScaler()
    tr_cont = np.clip(scaler.fit_transform(tr_cont), -10.0, 10.0).astype(np.float32)
    te_cont = np.clip(scaler.transform(te_cont), -10.0, 10.0).astype(np.float32)

    tr_anc = build_anchor(train_df)
    te_anc = build_anchor(test_df)
    w_tr = exp_decay_weight(train_df["date"], 90.0)
    w_tr = (w_tr / np.mean(w_tr)).astype(np.float32)
    y_tr = train_df["log_sales"].to_numpy(dtype=np.float32)

    te_cat_t = torch.from_numpy(te_cat_mat)
    te_cont_t = torch.from_numpy(te_cont)
    te_anc_t = torch.from_numpy(te_anc)

    seed_preds = []
    for sd in seeds:
        ts = time.time()
        torch.manual_seed(sd)
        np.random.seed(sd)
        ds_tr = TensorDataset(
            torch.from_numpy(tr_cat_mat),
            torch.from_numpy(tr_cont),
            torch.from_numpy(tr_anc),
            torch.from_numpy(y_tr),
            torch.from_numpy(w_tr),
        )
        dl_tr = DataLoader(ds_tr, batch_size=8192, shuffle=True)

        model = TabularResNet(cat_dims, len(cont_cols), hidden=256)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=8)

        for ep in range(1, 9):
            model.train()
            for bc, bx, ba, by, bw in dl_tr:
                opt.zero_grad()
                pred = model(bc, bx, ba)
                loss = torch.mean(bw * (pred - by) ** 2)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            preds = []
            for s in range(0, len(test_df), 16384):
                e = s + 16384
                preds.append(model(te_cat_t[s:e], te_cont_t[s:e], te_anc_t[s:e]).numpy())
            p_log = np.concatenate(preds).astype(np.float32)
        seed_preds.append(p_log)
        print(f"    NN_ResMLP seed={sd} done in {time.time() - ts:.1f}s", flush=True)

    return np.mean(seed_preds, axis=0).astype(np.float32)


def train_predict_4bucket(panel, base_test_ids, buckets, params_base, halflife_days, num_boost_round, label):
    test_start = pd.Timestamp("2017-08-16")
    parts = []
    for safe_h, day_offsets in buckets:
        tb = time.time()
        tr_h, te_h, feat_cols, cat_cols = extract_horizon_features(panel, horizon=safe_h, start_date="2016-01-01")
        target_dates = [test_start + pd.Timedelta(days=d - 1) for d in day_offsets]
        te_sub = te_h[te_h["date"].isin(target_dates)].copy()
        w = exp_decay_weight(tr_h["date"], halflife_days)

        d_tr = lgb.Dataset(
            tr_h[feat_cols], label=tr_h["log_sales"], weight=w,
            categorical_feature=cat_cols, free_raw_data=False
        )
        p = dict(params_base)
        p["random_state"] = params_base["random_state"] + safe_h * 17
        m = lgb.train(p, d_tr, num_boost_round=num_boost_round)
        p_log = m.predict(te_sub[feat_cols]).astype(np.float32)
        parts.append(pd.DataFrame({
            "id": te_sub["id"].astype(np.int64).to_numpy(),
            "pred": p_log,
        }))
        print(f"    {label} bucket safe_h={safe_h:2d} (days {day_offsets}) done in {time.time() - tb:.1f}s", flush=True)

    full_df = base_test_ids.merge(pd.concat(parts, ignore_index=True), on="id", how="left")
    assert full_df["pred"].isna().sum() == 0, f"{label} produced NaNs!"
    return full_df["pred"].to_numpy(dtype=np.float32)


def main():
    t0 = time.time()
    print("=== Phase 12 Full-Data Retraining: V2 Multi-Architecture Ensemble ===", flush=True)
    panel = build_base_panel("data")
    train_df16, test_df16, feat16, cat16 = extract_horizon_features(panel, horizon=16, start_date="2016-01-01")

    raw_test = pd.read_csv(ROOT_DIR / "data" / "test.csv", usecols=["id", "date", "store_nbr", "family"])
    base_test_ids = raw_test[["id"]].copy()

    # Align helper for h=16 predictions -> exact raw_test["id"] order
    def align_h16(p_log_h16):
        df_tmp = pd.DataFrame({
            "id": test_df16["id"].astype(np.int64).to_numpy(),
            "pred": p_log_h16,
        })
        merged = base_test_ids.merge(df_tmp, on="id", how="left")
        assert merged["pred"].isna().sum() == 0
        return merged["pred"].to_numpy(dtype=np.float32)

    preds_test = {}

    # [1] LGB_DeepWide (2-seed bagged, half=120d, 1900 rounds)
    print("\n[1/6] Training LGB_DeepWide (2 seeds, half=120d, 1900 rounds)...", flush=True)
    t1 = time.time()
    w120 = exp_decay_weight(train_df16["date"], 120.0)
    d_tr120 = lgb.Dataset(train_df16[feat16], label=train_df16["log_sales"], weight=w120, categorical_feature=cat16, free_raw_data=False)
    dw_seeds = []
    for sd in [2026, 42]:
        params_dw = {
            "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
            "learning_rate": 0.03, "num_leaves": 127, "max_depth": 10,
            "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
            "min_data_in_leaf": 120, "lambda_l1": 1.0, "lambda_l2": 10.0,
            "random_state": sd, "verbosity": -1, "n_jobs": -1,
        }
        m_dw = lgb.train(params_dw, d_tr120, num_boost_round=1900)
        dw_seeds.append(m_dw.predict(test_df16[feat16]).astype(np.float32))
    preds_test["LGB_DeepWide"] = align_h16(np.mean(dw_seeds, axis=0))
    print(f"    LGB_DeepWide done in {time.time() - t1:.1f}s", flush=True)

    # [2] LGB_Direct_63 (half=90d, 1100 rounds)
    print("\n[2/6] Training LGB_Direct_63 (half=90d, 1100 rounds)...", flush=True)
    t2 = time.time()
    w90 = exp_decay_weight(train_df16["date"], 90.0)
    d_tr90 = lgb.Dataset(train_df16[feat16], label=train_df16["log_sales"], weight=w90, categorical_feature=cat16, free_raw_data=False)
    params_63 = {
        "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
        "learning_rate": 0.04, "num_leaves": 63, "max_depth": 8,
        "feature_fraction": 0.70, "bagging_fraction": 0.80, "bagging_freq": 1,
        "min_data_in_leaf": 80, "lambda_l1": 0.5, "lambda_l2": 5.0,
        "random_state": 42, "verbosity": -1, "n_jobs": -1,
    }
    m_63 = lgb.train(params_63, d_tr90, num_boost_round=1100)
    preds_test["LGB_Direct_63"] = align_h16(m_63.predict(test_df16[feat16]).astype(np.float32))
    print(f"    LGB_Direct_63 done in {time.time() - t2:.1f}s", flush=True)

    # [3] LGB_4B_Deep (4 buckets, half=120d, 1700 rounds)
    print("\n[3/6] Training LGB_4B_Deep (4 buckets, half=120d, 1700 rounds)...", flush=True)
    buckets = [(4, [1, 2, 3, 4]), (8, [5, 6, 7, 8]), (12, [9, 10, 11, 12]), (16, [13, 14, 15, 16])]
    params_4b_dw = {
        "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
        "learning_rate": 0.03, "num_leaves": 127, "max_depth": 10,
        "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
        "min_data_in_leaf": 120, "lambda_l1": 1.0, "lambda_l2": 10.0,
        "random_state": 3000, "verbosity": -1, "n_jobs": -1,
    }
    preds_test["LGB_4B_Deep"] = train_predict_4bucket(
        panel, base_test_ids, buckets, params_4b_dw, 120.0, 1700, "LGB_4B_Deep"
    )

    # [4] LGB_4B_63 (4 buckets, half=90d, 1000 rounds)
    print("\n[4/6] Training LGB_4B_63 (4 buckets, half=90d, 1000 rounds)...", flush=True)
    preds_test["LGB_4B_63"] = train_predict_4bucket(
        panel, base_test_ids, buckets, params_63, 90.0, 1000, "LGB_4B_63"
    )

    # [5] NN_ResMLP (2 seeds, half=90d)
    print("\n[5/6] Training PyTorch TabularResNet (2 seeds, half=90d, 8 epochs)...", flush=True)
    preds_test["NN_ResMLP"] = align_h16(
        train_predict_nn(train_df16, test_df16, feat16, cat16, seeds=(42, 2026))
    )

    # [6] CatBoost (half=90d, depth=7, 1200 rounds)
    print("\n[6/6] Training CatBoost V2 (half=90d, depth=7, 1200 rounds)...", flush=True)
    t6 = time.time()
    tr_cb = train_df16[feat16].copy()
    te_cb = test_df16[feat16].copy()
    for cc in cat16:
        tr_cb[cc] = tr_cb[cc].astype(str)
        te_cb[cc] = te_cb[cc].astype(str)
    cb_model = CatBoostRegressor(
        iterations=1200,
        learning_rate=0.06,
        depth=7,
        l2_leaf_reg=6.0,
        loss_function="RMSE",
        random_seed=42,
        thread_count=-1,
        verbose=200,
    )
    cb_model.fit(tr_cb, train_df16["log_sales"], cat_features=cat16, sample_weight=w90)
    preds_test["CatBoost"] = align_h16(cb_model.predict(te_cb).astype(np.float32))
    print(f"    CatBoost done in {time.time() - t6:.1f}s", flush=True)

    # Diagnostics across models
    print("\n=== Test Prediction Correlation Matrix (log1p space) ===", flush=True)
    pred_df = pd.DataFrame(preds_test)
    print(pred_df.corr().round(4), flush=True)

    # Blend in log1p space
    blend_log = np.zeros(len(raw_test), dtype=np.float64)
    for k, wt in WEIGHTS.items():
        blend_log += wt * preds_test[k].astype(np.float64)

    sales_pred = np.clip(np.expm1(blend_log), 0.0, None)

    # Post-processing (strictly CV-verified safe rules):
    # 1. All-zero series since 2016-01-01
    # 2. Dormant 90d series (date >= 2017-05-18), strictly EXCLUDING 'SCHOOL AND OFFICE SUPPLIES'
    hist_sum = train_df16.groupby(["store_nbr", "family"], observed=True)["sales"].sum()
    zero_2016_keys = set(hist_sum[hist_sum <= 1e-6].index)

    cutoff_90 = pd.Timestamp("2017-08-15") - pd.Timedelta(days=89)
    rec_90_sum = train_df16[train_df16["date"] >= cutoff_90].groupby(["store_nbr", "family"], observed=True)["sales"].sum()
    dormant_90_keys = set(rec_90_sum[rec_90_sum <= 1e-6].index)

    zero_count_hist, zero_count_dormant = 0, 0
    for idx, (st, fam) in enumerate(zip(raw_test["store_nbr"], raw_test["family"])):
        key = (st, fam)
        if key in zero_2016_keys:
            sales_pred[idx] = 0.0
            zero_count_hist += 1
        elif (key in dormant_90_keys) and (fam != "SCHOOL AND OFFICE SUPPLIES"):
            sales_pred[idx] = 0.0
            zero_count_dormant += 1

    print(
        f"\n[Post-Processing] Clipped negative=0, forced {zero_count_hist} all-zero rows & "
        f"{zero_count_dormant} 90d-dormant (excl. School) rows to 0.0.",
        flush=True,
    )

    sub = pd.DataFrame({"id": raw_test["id"].astype(np.int64), "sales": sales_pred})

    # Strict Integrity Assertions
    assert len(sub) == 28512, f"Expected 28512 rows, got {len(sub)}"
    assert list(sub.columns) == ["id", "sales"]
    assert np.array_equal(sub["id"].to_numpy(), raw_test["id"].to_numpy())
    assert not sub["sales"].isna().any(), "Submission contains NaNs!"
    assert np.isfinite(sub["sales"].to_numpy()).all(), "Submission contains Infs!"
    assert (sub["sales"] >= 0.0).all(), "Submission contains negatives!"

    out_dir = ROOT_DIR / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["submission.csv", "submission_final.csv", "submission_v2_ensemble.csv"]:
        sub.to_csv(out_dir / fname, index=False)

    print("\n=== Submission Summary Statistics ===", flush=True)
    print(sub["sales"].describe(percentiles=[0.25, 0.5, 0.75, 0.99]), flush=True)

    # Check Back-to-School spike prediction sanity on 2017-08-16..31
    raw_test["pred_sales"] = sales_pred
    school_mean = raw_test[raw_test["family"] == "SCHOOL AND OFFICE SUPPLIES"].groupby("date")["pred_sales"].mean()
    print("\n=== SCHOOL AND OFFICE SUPPLIES Mean Predicted Sales (Test Aug 16-31) ===", flush=True)
    print(school_mean.round(2), flush=True)

    print(f"\nALL DONE in {(time.time() - t0)/60:.1f} minutes! Saved verified submission.csv & submission_final.csv.", flush=True)


if __name__ == "__main__":
    main()
