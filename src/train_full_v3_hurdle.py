"""
Phase 12 Full-Data Retraining: V3 Multi-Architecture Hurdle Super-Ensemble
========================================================================
Trains 7 CV-validated diverse model pillars on 100% of clean training data
up to 2017-08-15 (Store 52 pre-opening dummy rows dropped):
  1. LGB_Fam_Hurdle_15  (33 Per-Family Hurdle LightGBMs, 2015+, 2-seed)  [w=0.3096]
  2. LGB_4B_Hurdle_15   (4-Bucket Direct Horizon Hurdle, 2015+)          [w=0.2418]
  3. LGB_5B_Hurdle_16   (5-Bucket Direct Horizon Hurdle, 2016+)          [w=0.1556]
  4. LGB_Hurdle_15      (Global Deep-Wide Hurdle, 2015+, 2-seed)         [w=0.1366]
  5. Ridge_Interact_15  (33 Per-Family Interaction Ridge, 2015+)         [w=0.0682]
  6. NN_ResMLP_16       (PyTorch TabularResNet Anchor, 2016+, 2-seed)    [w=0.0491]
  7. XGB_Hurdle_15      (XGBoost Hist Hurdle, 2015+)                     [w=0.0392]

Validated via Leave-One-Fold-Out (LOFO) 3-Fold Rolling-Origin CV:
  LOFO Mean RMSLE = 0.37809 (All-OOF = 0.37754, Fold 1 = 0.38288)
  vs V2 Ensemble (LB 0.40266): LOFO Mean = 0.38276, Fold 1 = 0.39134.

Outputs:
  - submissions/submission.csv
  - submissions/submission_final.csv
  - submissions/submission_v3_hurdle.csv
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
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.features_v2 import build_base_panel, extract_horizon_features


WEIGHTS = {
    "LGB_Fam_Hurdle_15": 0.3096,
    "LGB_4B_Hurdle_15": 0.2418,
    "LGB_5B_Hurdle_16": 0.1556,
    "LGB_Hurdle_15": 0.1366,
    "Ridge_Interact_15": 0.0682,
    "NN_ResMLP_16": 0.0491,
    "XGB_Hurdle_15": 0.0392,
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


def align_to_test(base_test_ids: pd.DataFrame, ids_arr: np.ndarray, pred_arr: np.ndarray) -> np.ndarray:
    df_tmp = pd.DataFrame({
        "id": ids_arr.astype(np.int64),
        "pred": pred_arr.astype(np.float32),
    })
    merged = base_test_ids.merge(df_tmp, on="id", how="left")
    assert merged["pred"].isna().sum() == 0, "NaNs found during test alignment!"
    return merged["pred"].to_numpy(dtype=np.float32)


def train_predict_global_hurdle(train_df, test_df, feat_cols, cat_cols, half_life=150.0, seeds=(333, 1337)):
    w = exp_decay_weight(train_df["date"], half_life)
    y_bin = (train_df["sales"].to_numpy() > 0).astype(np.float32)
    pos_mask = y_bin > 0.5
    tr_pos = train_df.iloc[pos_mask]

    d_clf = lgb.Dataset(train_df[feat_cols], label=y_bin, weight=w, categorical_feature=cat_cols, free_raw_data=False)
    d_reg = lgb.Dataset(tr_pos[feat_cols], label=tr_pos["log_sales"], weight=w[pos_mask], categorical_feature=cat_cols, free_raw_data=False)

    seed_preds = []
    for sd in seeds:
        ts = time.time()
        p_clf = {
            "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
            "learning_rate": 0.04, "num_leaves": 63, "max_depth": 8,
            "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1,
            "min_data_in_leaf": 80, "lambda_l2": 5.0,
            "random_state": sd, "verbosity": -1, "n_jobs": -1,
        }
        m_clf = lgb.train(p_clf, d_clf, num_boost_round=800)
        p_pos = m_clf.predict(test_df[feat_cols]).astype(np.float64)

        p_reg = {
            "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
            "learning_rate": 0.03, "num_leaves": 127, "max_depth": 10,
            "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
            "min_data_in_leaf": 100, "lambda_l1": 1.0, "lambda_l2": 10.0,
            "random_state": sd + 111, "verbosity": -1, "n_jobs": -1,
        }
        m_reg = lgb.train(p_reg, d_reg, num_boost_round=1500)
        mu_pos = np.clip(m_reg.predict(test_df[feat_cols]).astype(np.float64), 0.0, None)
        seed_preds.append((p_pos * mu_pos).astype(np.float32))
        print(f"    LGB_Hurdle_15 seed={sd} done in {time.time()-ts:.1f}s", flush=True)

    return np.mean(seed_preds, axis=0).astype(np.float32)


def train_predict_per_family_hurdle(train_df, test_df, feat_cols, cat_cols, half_life=150.0, seeds=(101, 202)):
    fam_feats = [c for c in feat_cols if c != "family"]
    fam_cats = [c for c in cat_cols if c != "family"]
    tr_fam = train_df["family"].astype(str).to_numpy()
    te_fam = test_df["family"].astype(str).to_numpy()
    families = sorted(np.unique(te_fam))

    seed_preds = []
    for sd in seeds:
        ts = time.time()
        te_pred = np.zeros(len(test_df), dtype=np.float32)
        for fam in families:
            m_tr = tr_fam == fam
            m_te = te_fam == fam
            tr_sub = train_df.iloc[m_tr]
            te_sub = test_df.iloc[m_te]
            w = exp_decay_weight(tr_sub["date"], half_life)
            y_bin = (tr_sub["sales"].to_numpy() > 0).astype(np.float32)

            pos_rate = float(np.mean(y_bin))
            if pos_rate < 1e-4:
                te_pred[m_te] = 0.0
                continue

            if pos_rate > 0.995:
                p_pos = np.ones(len(te_sub), dtype=np.float64)
            else:
                d_clf = lgb.Dataset(tr_sub[fam_feats], label=y_bin, weight=w, categorical_feature=fam_cats, free_raw_data=False)
                p_clf = {
                    "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
                    "learning_rate": 0.04, "num_leaves": 31, "max_depth": 7,
                    "feature_fraction": 0.70, "bagging_fraction": 0.80, "bagging_freq": 1,
                    "min_data_in_leaf": 35, "lambda_l2": 5.0,
                    "random_state": sd, "verbosity": -1, "n_jobs": -1,
                }
                m_clf = lgb.train(p_clf, d_clf, num_boost_round=350)
                p_pos = m_clf.predict(te_sub[fam_feats]).astype(np.float64)

            pos_mask = y_bin > 0.5
            tr_pos = tr_sub.iloc[pos_mask]
            d_reg = lgb.Dataset(tr_pos[fam_feats], label=tr_pos["log_sales"], weight=w[pos_mask], categorical_feature=fam_cats, free_raw_data=False)
            p_reg = {
                "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
                "learning_rate": 0.035, "num_leaves": 31, "max_depth": 7,
                "feature_fraction": 0.70, "bagging_fraction": 0.80, "bagging_freq": 1,
                "min_data_in_leaf": 35, "lambda_l1": 0.5, "lambda_l2": 5.0,
                "random_state": sd + 100, "verbosity": -1, "n_jobs": -1,
            }
            m_reg = lgb.train(p_reg, d_reg, num_boost_round=550)
            mu_pos = np.clip(m_reg.predict(te_sub[fam_feats]).astype(np.float64), 0.0, None)
            te_pred[m_te] = (p_pos * mu_pos).astype(np.float32)

        seed_preds.append(te_pred)
        print(f"    LGB_Fam_Hurdle_15 seed={sd} done in {time.time()-ts:.1f}s", flush=True)

    return np.mean(seed_preds, axis=0).astype(np.float32)


def train_predict_bucket_hurdle(
    panel, base_test_ids, buckets, start_date, half_life,
    clf_rounds, reg_rounds, reg_lr, seed_base, label
):
    test_start = pd.Timestamp("2017-08-16")
    parts = []
    for safe_h, day_offsets in buckets:
        tb = time.time()
        tr_h, te_h, feat_cols, cat_cols = extract_horizon_features(panel, horizon=safe_h, start_date=start_date)
        target_dates = [test_start + pd.Timedelta(days=d - 1) for d in day_offsets]
        te_sub = te_h[te_h["date"].isin(target_dates)].copy()
        w = exp_decay_weight(tr_h["date"], half_life)
        y_bin = (tr_h["sales"].to_numpy() > 0).astype(np.float32)

        d_clf = lgb.Dataset(tr_h[feat_cols], label=y_bin, weight=w, categorical_feature=cat_cols, free_raw_data=False)
        p_clf = {
            "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
            "learning_rate": 0.04, "num_leaves": 63, "max_depth": 8,
            "feature_fraction": 0.65, "bagging_fraction": 0.80, "bagging_freq": 1,
            "min_data_in_leaf": 80, "lambda_l2": 5.0,
            "random_state": seed_base + safe_h, "verbosity": -1, "n_jobs": -1,
        }
        m_clf = lgb.train(p_clf, d_clf, num_boost_round=clf_rounds)
        p_pos = m_clf.predict(te_sub[feat_cols]).astype(np.float64)

        pos_mask = y_bin > 0.5
        tr_pos = tr_h.iloc[pos_mask]
        d_reg = lgb.Dataset(tr_pos[feat_cols], label=tr_pos["log_sales"], weight=w[pos_mask], categorical_feature=cat_cols, free_raw_data=False)
        p_reg = {
            "objective": "regression", "metric": "rmse", "boosting_type": "gbdt",
            "learning_rate": reg_lr, "num_leaves": 127, "max_depth": 10,
            "feature_fraction": 0.55, "bagging_fraction": 0.80, "bagging_freq": 1,
            "min_data_in_leaf": 100, "lambda_l1": 1.0, "lambda_l2": 10.0,
            "random_state": seed_base + 100 + safe_h, "verbosity": -1, "n_jobs": -1,
        }
        m_reg = lgb.train(p_reg, d_reg, num_boost_round=reg_rounds)
        mu_pos = np.clip(m_reg.predict(te_sub[feat_cols]).astype(np.float64), 0.0, None)

        parts.append(pd.DataFrame({
            "id": te_sub["id"].astype(np.int64).to_numpy(),
            "pred": (p_pos * mu_pos).astype(np.float32),
        }))
        print(f"    {label} bucket safe_h={safe_h:2d} (days {day_offsets}) done in {time.time()-tb:.1f}s", flush=True)

    merged = base_test_ids.merge(pd.concat(parts, ignore_index=True), on="id", how="left")
    assert merged["pred"].isna().sum() == 0, f"{label} produced NaNs!"
    return merged["pred"].to_numpy(dtype=np.float32)


def train_predict_xgb_hurdle(train_df, test_df, feat_cols, half_life=150.0):
    t0 = time.time()
    w = exp_decay_weight(train_df["date"], half_life)
    y_bin = (train_df["sales"].to_numpy() > 0).astype(np.float32)

    d_clf = xgb.DMatrix(train_df[feat_cols], label=y_bin, weight=w, enable_categorical=True)
    d_te = xgb.DMatrix(test_df[feat_cols], enable_categorical=True)
    p_clf = {
        "objective": "binary:logistic", "eval_metric": "logloss", "tree_method": "hist",
        "learning_rate": 0.04, "max_depth": 7, "subsample": 0.80, "colsample_bytree": 0.65,
        "min_child_weight": 60, "reg_alpha": 0.5, "reg_lambda": 5.0, "max_cat_to_onehot": 6,
        "seed": 777, "nthread": -1,
    }
    bst_clf = xgb.train(p_clf, d_clf, num_boost_round=650)
    p_pos = bst_clf.predict(d_te).astype(np.float64)

    pos_mask = y_bin > 0.5
    tr_pos = train_df.iloc[pos_mask]
    d_reg = xgb.DMatrix(tr_pos[feat_cols], label=tr_pos["log_sales"], weight=w[pos_mask], enable_categorical=True)
    p_reg = {
        "objective": "reg:squarederror", "eval_metric": "rmse", "tree_method": "hist",
        "learning_rate": 0.03, "max_depth": 8, "subsample": 0.80, "colsample_bytree": 0.55,
        "min_child_weight": 100, "reg_alpha": 1.0, "reg_lambda": 10.0, "max_cat_to_onehot": 6,
        "seed": 888, "nthread": -1,
    }
    bst_reg = xgb.train(p_reg, d_reg, num_boost_round=1200)
    mu_pos = np.clip(bst_reg.predict(d_te).astype(np.float64), 0.0, None)
    print(f"    XGB_Hurdle_15 done in {time.time()-t0:.1f}s", flush=True)
    return (p_pos * mu_pos).astype(np.float32)


def train_predict_ridge(train_df, test_df, half_life=120.0):
    t0 = time.time()
    num_cols = [
        "orig_dow_ewm_4", "orig_ewm_015", "orig_rmean_28",
        "log1p_promo", "promo_rolling_mean_7", "is_payday",
        "is_payday_minus_1", "is_payday_plus_1", "is_month_end",
        "is_holiday", "is_nat_holiday_eve", "is_school_season",
        "fourier_sin_7_1", "fourier_cos_7_1", "fourier_sin_7_2", "fourier_cos_7_2",
        "fourier_sin_30_1", "fourier_cos_30_1",
        "yoy_dow_mean_3", "yoy_adjusted_anchor",
    ]
    te_pred = np.zeros(len(test_df), dtype=np.float32)
    tr_fam = train_df["family"].astype(str).to_numpy()
    te_fam = test_df["family"].astype(str).to_numpy()
    families = sorted(np.unique(te_fam))

    for fam in families:
        m_tr = tr_fam == fam
        m_te = te_fam == fam
        tr_sub = train_df.iloc[m_tr]
        te_sub = test_df.iloc[m_te]
        w = exp_decay_weight(tr_sub["date"], half_life)

        tr_cat_df = pd.DataFrame({
            "store_nbr": tr_sub["store_nbr"].astype(str),
            "dow": tr_sub["dayofweek"].astype(str),
            "st_school": tr_sub["store_nbr"].astype(str) + "_" + tr_sub["is_school_season"].astype(str),
            "pay_me": tr_sub["is_payday"].astype(str) + "_" + tr_sub["is_month_end"].astype(str),
        })
        te_cat_df = pd.DataFrame({
            "store_nbr": te_sub["store_nbr"].astype(str),
            "dow": te_sub["dayofweek"].astype(str),
            "st_school": te_sub["store_nbr"].astype(str) + "_" + te_sub["is_school_season"].astype(str),
            "pay_me": te_sub["is_payday"].astype(str) + "_" + te_sub["is_month_end"].astype(str),
        })

        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        cat_tr = ohe.fit_transform(tr_cat_df)
        cat_te = ohe.transform(te_cat_df)

        x_tr_num = tr_sub[num_cols].to_numpy(dtype=np.float32)
        x_te_num = te_sub[num_cols].to_numpy(dtype=np.float32)
        meds = np.nanmedian(x_tr_num, axis=0)
        meds = np.where(np.isnan(meds), 0.0, meds)
        for mat in (x_tr_num, x_te_num):
            nan_m = np.isnan(mat)
            if nan_m.any():
                mat[nan_m] = np.take(meds, np.where(nan_m)[1])

        sc_x = StandardScaler()
        x_tr_num = sc_x.fit_transform(x_tr_num)
        x_te_num = sc_x.transform(x_te_num)

        reg = Ridge(alpha=40.0)
        reg.fit(np.hstack([cat_tr, x_tr_num]), tr_sub["log_sales"].to_numpy(dtype=np.float32), sample_weight=w)
        te_pred[m_te] = np.clip(reg.predict(np.hstack([cat_te, x_te_num])), 0.0, None).astype(np.float32)

    print(f"    Ridge_Interact_15 done in {time.time()-t0:.1f}s", flush=True)
    return te_pred


def train_predict_nn(train_df, test_df, feat_cols, cat_cols, seeds=(42, 2026)):
    cont_cols = [c for c in feat_cols if c not in cat_cols]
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
        print(f"    NN_ResMLP_16 seed={sd} done in {time.time() - ts:.1f}s", flush=True)

    return np.mean(seed_preds, axis=0).astype(np.float32)


def main():
    t0 = time.time()
    print("=== Phase 12 Full-Data Retraining: V3 Hurdle Super-Ensemble ===", flush=True)
    panel = build_base_panel("data")
    raw_test = pd.read_csv(ROOT_DIR / "data" / "test.csv", usecols=["id", "date", "store_nbr", "family"])
    base_test_ids = raw_test[["id"]].copy()

    # Extract 2015-01-01+ h=16
    trn_15, te_15, feat15, cat15 = extract_horizon_features(panel, horizon=16, start_date="2015-01-01")
    te15_ids = te_15["id"].to_numpy()
    preds_test = {}

    print("\n[1/7] Training LGB_Fam_Hurdle_15 (2 seeds, 2015+, half=150d)...", flush=True)
    preds_test["LGB_Fam_Hurdle_15"] = align_to_test(
        base_test_ids, te15_ids,
        train_predict_per_family_hurdle(trn_15, te_15, feat15, cat15, half_life=150.0, seeds=(101, 2026))
    )

    print("\n[2/7] Training LGB_Hurdle_15 (2 seeds, 2015+, half=150d)...", flush=True)
    preds_test["LGB_Hurdle_15"] = align_to_test(
        base_test_ids, te15_ids,
        train_predict_global_hurdle(trn_15, te_15, feat15, cat15, half_life=150.0, seeds=(333, 2026))
    )

    print("\n[3/7] Training Ridge_Interact_15 (2015+, half=120d)...", flush=True)
    preds_test["Ridge_Interact_15"] = align_to_test(
        base_test_ids, te15_ids,
        train_predict_ridge(trn_15, te_15, half_life=120.0)
    )

    print("\n[4/7] Training XGB_Hurdle_15 (2015+, half=150d)...", flush=True)
    preds_test["XGB_Hurdle_15"] = align_to_test(
        base_test_ids, te15_ids,
        train_predict_xgb_hurdle(trn_15, te_15, feat15, half_life=150.0)
    )

    # Free 2015 h=16 frames to keep memory tidy
    del trn_15, te_15

    print("\n[5/7] Training LGB_4B_Hurdle_15 (4 buckets h=2,4,8,16, 2015+, half=150d)...", flush=True)
    buckets_4b = [(2, [1, 2]), (4, [3, 4]), (8, [5, 6, 7, 8]), (16, [9, 10, 11, 12, 13, 14, 15, 16])]
    preds_test["LGB_4B_Hurdle_15"] = train_predict_bucket_hurdle(
        panel, base_test_ids, buckets_4b, "2015-01-01", 150.0, 700, 1350, 0.03, 700, "LGB_4B_Hurdle_15"
    )

    print("\n[6/7] Training LGB_5B_Hurdle_16 (5 buckets h=2,4,8,12,16, 2016+, half=120d)...", flush=True)
    buckets_5b = [(2, [1, 2]), (4, [3, 4]), (8, [5, 6, 7, 8]), (12, [9, 10, 11, 12]), (16, [13, 14, 15, 16])]
    preds_test["LGB_5B_Hurdle_16"] = train_predict_bucket_hurdle(
        panel, base_test_ids, buckets_5b, "2016-01-01", 120.0, 600, 1100, 0.035, 500, "LGB_5B_Hurdle_16"
    )

    print("\n[7/7] Training NN_ResMLP_16 (2 seeds, 2016+, half=90d)...", flush=True)
    trn_16, te_16, feat16, cat16 = extract_horizon_features(panel, horizon=16, start_date="2016-01-01")
    preds_test["NN_ResMLP_16"] = align_to_test(
        base_test_ids, te_16["id"].to_numpy(),
        train_predict_nn(trn_16, te_16, feat16, cat16, seeds=(42, 2026))
    )

    print("\n=== Test Prediction Correlation Matrix (log1p space) ===", flush=True)
    print(pd.DataFrame(preds_test).corr().round(4), flush=True)

    blend_log = np.zeros(len(raw_test), dtype=np.float64)
    for k, wt in WEIGHTS.items():
        blend_log += wt * preds_test[k].astype(np.float64)

    sales_pred = np.clip(np.expm1(blend_log), 0.0, None)

    # Conservative CV-verified zero-sales post-processing
    hist_sum = trn_16.groupby(["store_nbr", "family"], observed=True)["sales"].sum()
    zero_2016_keys = set(hist_sum[hist_sum <= 1e-6].index)

    cutoff_90 = pd.Timestamp("2017-08-15") - pd.Timedelta(days=89)
    rec_90_sum = trn_16[trn_16["date"] >= cutoff_90].groupby(["store_nbr", "family"], observed=True)["sales"].sum()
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
        f"\n[Post-Processing] Clipped <0 -> 0, forced {zero_count_hist} all-zero rows & "
        f"{zero_count_dormant} 90d-dormant (excl. School) rows to 0.0.",
        flush=True,
    )

    sub = pd.DataFrame({"id": raw_test["id"].astype(np.int64), "sales": sales_pred})

    assert len(sub) == 28512, f"Expected 28512 rows, got {len(sub)}"
    assert list(sub.columns) == ["id", "sales"]
    assert np.array_equal(sub["id"].to_numpy(), raw_test["id"].to_numpy())
    assert not sub["sales"].isna().any()
    assert np.isfinite(sub["sales"].to_numpy()).all()
    assert (sub["sales"] >= 0.0).all()

    out_dir = ROOT_DIR / "submissions"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ["submission.csv", "submission_final.csv", "submission_v3_hurdle.csv"]:
        sub.to_csv(out_dir / fname, index=False)

    print("\n=== V3 Hurdle Ensemble Submission Summary ===", flush=True)
    print(sub["sales"].describe(percentiles=[0.25, 0.5, 0.75, 0.99]), flush=True)

    raw_test["pred_sales"] = sales_pred
    print("\n=== Total Predicted Daily Sales (Aug 16-31) ===", flush=True)
    print(raw_test.groupby("date")["pred_sales"].sum().round(0), flush=True)
    print("\n=== SCHOOL AND OFFICE SUPPLIES Mean Predicted Sales (Aug 16-31) ===", flush=True)
    print(raw_test[raw_test["family"] == "SCHOOL AND OFFICE SUPPLIES"].groupby("date")["pred_sales"].mean().round(2), flush=True)

    print(f"\nALL DONE in {(time.time() - t0)/60:.1f} minutes! Saved verified submission.csv.", flush=True)


if __name__ == "__main__":
    main()
