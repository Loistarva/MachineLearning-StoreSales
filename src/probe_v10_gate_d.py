"""
Stage-0 Part 2: Gate D (Fixed Bounded-Residual TabResNetMH) + Safe Surgical Subset Check
"""

import gc
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch.set_num_threads(16)

from src.cv_utils_v6 import G_CORE_V4, patch_boundary_promo_leads
from src.features_v4 import build_base_panel_v4, build_clean_train_mask, extract_horizon_features_v4
from src.probe_v10_gate import SIERRA_STATES, TEST_FOLDS, rmsle

SAFE_SURGICAL_11 = [
    "same_dom_lag_1", "same_dom_lag_2",
    "promo_z_time28", "promo_lag_364", "promo_diff_yoy364", "promo_diff_kdow",
    "kdow_was_nat_hol", "kdow_was_payday",
    "poisson_p0_14",
    "sierra_school_jul15", "school_days_to_sep1",
]


class BoundedTabResNetMH(nn.Module):
    """Differentiable Hurdle Multi-Horizon NN with bounded 3*tanh residual & cross-series context."""
    def __init__(self, ctx_dim: int, fut_dim: int, hid: int = 128):
        super().__init__()
        self.emb_st = nn.Embedding(54, 10)
        self.emb_fm = nn.Embedding(33, 10)
        self.emb_sa = nn.Embedding(16, 4)
        self.emb_ty = nn.Embedding(5, 3)
        self.emb_cl = nn.Embedding(17, 4)
        self.ctx_norm = nn.LayerNorm(ctx_dim)
        self.fut_norm = nn.LayerNorm(fut_dim)
        self.ctx_net = nn.Sequential(
            nn.Linear(ctx_dim + 31, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
        )
        self.fut_proj = nn.Linear(fut_dim, hid)
        self.h_emb = nn.Embedding(16, hid)
        self.ln_m = nn.LayerNorm(hid)
        self.mix16 = nn.Conv1d(hid, hid, kernel_size=3, padding=1, groups=hid)
        self.head = nn.Sequential(
            nn.Linear(hid, 64),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(64, 2),
        )
        self.act = nn.SiLU()
        self.drop = nn.Dropout(0.10)

    def forward(self, x_ctx, x_fut, base_lvl, cats):
        emb = torch.cat([
            self.emb_st(cats[:, 0]), self.emb_fm(cats[:, 1]),
            self.emb_sa(cats[:, 2]), self.emb_ty(cats[:, 3]), self.emb_cl(cats[:, 4]),
        ], dim=1)
        xc = self.ctx_norm(x_ctx)
        xf = self.fut_norm(x_fut)
        ctx = self.ctx_net(torch.cat([xc, emb], dim=1)).unsqueeze(1)
        z = self.act(self.ln_m(ctx + self.fut_proj(xf) + self.h_emb.weight.unsqueeze(0)))
        z = z + self.drop(self.act(self.mix16(z.transpose(1, 2)).transpose(1, 2)))
        out2 = self.head(z)
        # Strictly bounded residual around anchor (+/- 3.0 in log space) -> cannot explode!
        delta = 3.0 * torch.tanh(out2[:, :, 0] / 3.0)
        mu = torch.clamp(base_lvl.unsqueeze(1) + delta, min=0.0)
        p_pos = torch.sigmoid(out2[:, :, 1] + 2.0)
        return p_pos * mu


def main():
    t0 = time.time()
    panel = build_base_panel_v4("data", promo_mode="test_fix")

    # PART 2: Gate D - BoundedTabResNetMH with cross-series context on F1_Aug17 & FS_Aug16
    print("\n--- GATE D: Fixed BoundedTabResNetMH (3*tanh residual + cross-series context) ---", flush=True)
    df_g = panel["df_grid"]
    n_s, n_d = panel["n_series"], panel["n_dates"]
    all_dates = pd.DatetimeIndex(panel["all_dates"])
    d_to_i = {d: i for i, d in enumerate(all_dates)}

    mat_log = panel["mat_log"].to_numpy(dtype=np.float32)
    is_open = df_g["is_store_open_day"].to_numpy(dtype=np.float32).reshape(n_s, n_d).T
    mat_log_0 = np.nan_to_num(mat_log, nan=0.0)
    promo_raw = panel["promo_mat"].to_numpy(dtype=np.float32)
    P_log = np.log1p(promo_raw)
    p_df = pd.DataFrame(P_log)
    P_z = np.clip((P_log - p_df.rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)) / (p_df.rolling(28, min_periods=1).std().fillna(0.0).to_numpy(dtype=np.float32) + 0.1), -5.0, 5.0)
    P_yoy_diff = np.clip(P_log - p_df.shift(364).fillna(0.0).to_numpy(dtype=np.float32), -5.0, 5.0)

    om = panel["orig_mats"]
    ewm50 = om["ewm_05"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    ewm15 = om["ewm_015"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    ewm05 = om["ewm_005"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    rm7 = om["rmean_7"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    rm14 = om["rmean_14"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    rm28 = om["rmean_28"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    rm56 = om["rmean_56"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    rm112 = om["rmean_112"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    rmed28 = om["rmedian_28"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    rstd28 = om["rstd_28"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    zr7 = om["zero_ratio_7"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    zr28 = om["zero_ratio_28"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    zr112 = om["zero_ratio_112"].ffill().fillna(0.0).to_numpy(dtype=np.float32)
    dsp = np.log1p(om["days_since_pos"].ffill().fillna(0.0).to_numpy(dtype=np.float32))
    plift = np.clip(om["sales_when_promo"].ffill().fillna(0.0).to_numpy(dtype=np.float32) - om["sales_when_nopromo"].ffill().fillna(0.0).to_numpy(dtype=np.float32), -2.0, 2.0)
    base_level = 0.55 * ewm15 + 0.45 * rm28

    # Cross-series context aligned cleanly to grid
    grid0 = df_g.iloc[0:len(df_g):n_d].reset_index(drop=True)
    st_cat = pd.Categorical(grid0["store_nbr"]).codes.astype(np.int64)
    fam_cat = pd.Categorical(grid0["family"]).codes.astype(np.int64)
    state_cat = pd.Categorical(grid0["state"]).codes.astype(np.int64)
    type_cat = pd.Categorical(grid0["type"]).codes.astype(np.int64)
    clust_cat = pd.Categorical(grid0["cluster"]).codes.astype(np.int64)

    fam_ewm_arr = np.column_stack([panel["fam_ewm"][f].ffill().fillna(0.0).to_numpy(dtype=np.float32) for f in grid0["family"].astype(str)])
    st_ewm_arr = np.column_stack([panel["st_ewm"][s].ffill().fillna(0.0).to_numpy(dtype=np.float32) for s in grid0["store_nbr"].astype(int)])
    sf_ewm_arr = np.column_stack([panel["sf_ewm"][(st, f)].ffill().fillna(0.0).to_numpy(dtype=np.float32) for st, f in zip(grid0["state"].astype(str), grid0["family"].astype(str))])
    tr_ewm_arr = np.column_stack([panel["tr_ewm"][s].ffill().fillna(0.0).to_numpy(dtype=np.float32) for s in grid0["store_nbr"].astype(int)])
    fam_promo_sum = np.log1p(df_g["promo_family_sum"].to_numpy(dtype=np.float32)).reshape(n_s, n_d).T
    st_promo_sum = np.log1p(df_g["promo_store_sum"].to_numpy(dtype=np.float32)).reshape(n_s, n_d).T

    yoy364 = pd.DataFrame(mat_log).shift(364).to_numpy(dtype=np.float32)
    yoy357 = pd.DataFrame(mat_log).shift(357).to_numpy(dtype=np.float32)
    yoy371 = pd.DataFrame(mat_log).shift(371).to_numpy(dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yoy_dow3 = np.nanmean(np.stack([yoy357, yoy364, yoy371], axis=0), axis=0)
    dom1_idx = np.array([d_to_i.get(d - pd.DateOffset(months=1), 0) for d in all_dates])
    same_dom1 = mat_log[dom1_idx, :]; same_dom1[:35, :] = np.nan

    nat_hol = df_g["is_true_nat_holiday"].to_numpy(dtype=np.float32).reshape(n_s, n_d).T
    loc_hol = ((df_g["is_local_holiday"] == 1) | (df_g["is_regional_holiday"] == 1)).to_numpy(dtype=np.float32).reshape(n_s, n_d).T
    payday = df_g["is_payday"].to_numpy(dtype=np.float32).reshape(n_s, n_d).T
    postpay = df_g["is_post_payday_1_3"].to_numpy(dtype=np.float32).reshape(n_s, n_d).T
    is_sierra_st = grid0["state"].astype(str).isin(SIERRA_STATES).to_numpy()
    is_sch_fam = (grid0["family"].astype(str) == "SCHOOL AND OFFICE SUPPLIES").to_numpy()
    doy_arr = all_dates.dayofyear.to_numpy(dtype=np.float32)
    dow_arr = all_dates.dayofweek.to_numpy(dtype=np.int64)
    day_arr = all_dates.day.to_numpy(dtype=np.float32)
    sierra_sch_mat = (((doy_arr >= 196) & (doy_arr <= 275))[:, None] & (is_sierra_st & is_sch_fam)[None, :]).astype(np.float32)
    sch_prog_mat = (np.clip((doy_arr - 196.0) / 50.0, 0.0, 1.5)[:, None] * sierra_sch_mat).astype(np.float32)

    dow_oh = np.eye(7, dtype=np.float32)[dow_arr]
    date_cyc = np.column_stack([
        dow_oh,
        np.sin(2*np.pi*(day_arr-1)/30.4), np.cos(2*np.pi*(day_arr-1)/30.4),
        np.sin(2*np.pi*(doy_arr-1)/365.25), np.cos(2*np.pi*(doy_arr-1)/365.25),
        np.sin(4*np.pi*(doy_arr-1)/365.25), np.cos(4*np.pi*(doy_arr-1)/365.25),
    ]).astype(np.float32)

    dow_offsets = np.zeros((16, 4), dtype=np.int64)
    for step in range(16):
        k1 = (step // 7 + 1) * 7
        o1 = (step + 1) - k1
        dow_offsets[step] = [o1, o1 - 7, o1 - 14, o1 - 21]

    def build_samples(origin_indices, target_doy=None, is_train=True):
        xc_l, xf_l, y_l, m_l, b_l, c_l, w_l = [], [], [], [], [], [], []
        max_o = max(origin_indices)
        static_cats = np.stack([st_cat, fam_cat, state_cat, type_cat, clust_cat], axis=1)
        for oi in origin_indices:
            f_sl = slice(oi + 1, oi + 17)
            b = base_level[oi]
            last7 = mat_log_0[oi - 6 : oi + 1].T - b[:, None]
            xc = np.column_stack([
                b, ewm50[oi] - b, ewm15[oi] - b, ewm05[oi] - b,
                rm7[oi] - b, rm14[oi] - b, rm28[oi] - b, rm56[oi] - b, rm112[oi] - b,
                rmed28[oi] - b, rstd28[oi], zr7[oi], zr28[oi], zr112[oi], dsp[oi],
                plift[oi], P_log[oi],
                fam_ewm_arr[oi], st_ewm_arr[oi], sf_ewm_arr[oi], tr_ewm_arr[oi],
                last7,
            ]).astype(np.float32)  # 28 dims

            p_sdow = np.clip(mat_log_0[oi + dow_offsets, :].transpose(2, 0, 1) - b[:, None, None], -4.0, 4.0)
            p_sdow_p = P_log[oi + dow_offsets[:, 0], :].T
            p_sdow_h = nat_hol[oi + dow_offsets[:, 0], :].T
            yoy364_c = np.clip(np.nan_to_num(yoy364[f_sl].T - b[:, None], nan=0.0), -4.0, 4.0)
            yoy364_ok = (~np.isnan(yoy364[f_sl].T)).astype(np.float32)
            yoy_d3_c = np.clip(np.nan_to_num(yoy_dow3[f_sl].T - b[:, None], nan=0.0), -4.0, 4.0)
            dom1_c = np.clip(np.nan_to_num(same_dom1[f_sl].T - b[:, None], nan=0.0), -4.0, 4.0)
            dom1_ok = (~np.isnan(same_dom1[f_sl].T)).astype(np.float32)
            dc_f = np.broadcast_to(date_cyc[f_sl][None, :, :], (n_s, 16, 13))
            xf_var = np.stack([
                P_log[f_sl].T, P_z[f_sl].T, P_yoy_diff[f_sl].T,
                P_log[f_sl].T - p_sdow_p, p_sdow_h,
                fam_promo_sum[f_sl].T, st_promo_sum[f_sl].T,
                nat_hol[f_sl].T, loc_hol[f_sl].T, payday[f_sl].T, postpay[f_sl].T,
                sierra_sch_mat[f_sl].T, sch_prog_mat[f_sl].T,
                yoy364_c, yoy364_ok, yoy_d3_c, dom1_c, dom1_ok,
            ], axis=2)
            xf = np.concatenate([xf_var, p_sdow, dc_f], axis=2).astype(np.float32)  # 35 dims

            y_t = mat_log_0[f_sl].T
            m_t = is_open[f_sl].T
            if is_train and all_dates[oi] < pd.Timestamp("2017-04-20"):
                m_t = m_t.copy()
                m_t[grid0["store_nbr"].to_numpy() == 52, :] = 0.0
            w_val = float(0.5 ** (float(max_o - oi) / 240.0))
            if target_doy is not None:
                c_sim = max(0.0, float(np.cos(2 * np.pi * (all_dates[oi + 8].dayofyear - target_doy) / 365.25)))
                w_val *= (1.0 + 2.0 * c_sim * c_sim)
                dt_mid = all_dates[oi + 8]
                if (dt_mid.month == 12 and dt_mid.day >= 18) or (dt_mid.month == 1 and dt_mid.day <= 5):
                    w_val *= 0.4
            xc_l.append(xc); xf_l.append(xf); y_l.append(y_t); m_l.append(m_t)
            b_l.append(b); c_l.append(static_cats); w_l.append(np.full(n_s, w_val, dtype=np.float32))
        return tuple(torch.from_numpy(np.concatenate(x, axis=0)) for x in [xc_l, xf_l, y_l, m_l, b_l, c_l, w_l])

    v6_f1_keys = pd.read_pickle("work_v6/oof/keys_f1.pkl")
    v6_f1_pred = np.load("work_v6/oof_ensemble_v6.npy")[:len(v6_f1_keys)]
    y_f1_true = np.log1p(v6_f1_keys["sales"].to_numpy(dtype=np.float64))

    for fname, vs, ve in [("F1_Aug17", "2017-07-31", "2017-08-15"), ("FS_Aug16", "2016-08-16", "2016-08-31")]:
        t_f = time.time()
        val_origin = d_to_i[pd.Timestamp(vs)] - 1
        start_origin = d_to_i[pd.Timestamp("2014-05-01")]
        tr_origins = list(range(start_origin, val_origin - 15, 4))  # stride-4 for fast Gate D
        tdoy = (pd.Timestamp(vs) + pd.Timedelta(days=8)).dayofyear
        xc_tr, xf_tr, y_tr, m_tr, b_tr, c_tr, w_tr = build_samples(tr_origins, tdoy, True)
        xc_va, xf_va, y_va, m_va, b_va, c_va, _ = build_samples([val_origin], tdoy, False)

        torch.manual_seed(42)
        model = BoundedTabResNetMH(ctx_dim=xc_tr.shape[1], fut_dim=xf_tr.shape[2], hid=128)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=3e-4)
        epochs = 14
        bs = 4096
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
        swa = []
        N = len(xc_tr)
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(N)
            for i in range(0, N, bs):
                idx = perm[i:i + bs]
                opt.zero_grad(set_to_none=True)
                out = model(xc_tr[idx], xf_tr[idx], b_tr[idx], c_tr[idx])
                bm, bw = m_tr[idx], w_tr[idx].unsqueeze(1)
                loss = (((out - y_tr[idx]) ** 2) * bm * bw).sum() / (bm * bw).sum().clamp_min(1.0)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            model.eval()
            with torch.no_grad():
                vp = model(xc_va, xf_va, b_va, c_va).numpy()
            if ep >= epochs - 3:
                swa.append(vp)
        vp_swa = np.mean(swa, axis=0)
        yv = y_va.numpy(); mv = m_va.numpy() > 0.5
        sc_nn = float(np.sqrt(np.mean((vp_swa[mv] - yv[mv]) ** 2)))
        print(f"  BoundedTabResNetMH {fname}: SWA-4 RMSLE = {sc_nn:.5f} ({time.time()-t_f:.0f}s)", flush=True)
        if fname == "F1_Aug17":
            dates_f1 = pd.date_range(vs, ve)
            rows = [(dt, int(grid0.loc[s_i, "store_nbr"]), str(grid0.loc[s_i, "family"]), float(vp_swa[s_i, h_i]))
                    for s_i in range(n_s) for h_i, dt in enumerate(dates_f1)]
            m_df = v6_f1_keys.merge(pd.DataFrame(rows, columns=["date", "store_nbr", "family", "nn_pred"]), on=["date", "store_nbr", "family"], how="left")
            nn_arr = m_df["nn_pred"].to_numpy(dtype=np.float64)
            sch_m = (m_df["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()
            print(f"    SCHOOL F1={np.sqrt(np.mean((nn_arr[sch_m]-y_f1_true[sch_m])**2)):.5f} (V6={np.sqrt(np.mean((v6_f1_pred[sch_m]-y_f1_true[sch_m])**2)):.5f})")
            for w_nn in [0.05, 0.10, 0.15]:
                bl = (1.0 - w_nn) * v6_f1_pred + w_nn * nn_arr
                print(f"    Blend {(1-w_nn)*100:4.0f}% V6 + {w_nn*100:4.0f}% NN -> F1={np.sqrt(np.mean((bl - y_f1_true)**2)):.6f} ({np.sqrt(np.mean((bl - y_f1_true)**2)) - np.sqrt(np.mean((v6_f1_pred - y_f1_true)**2)):+.6f})")


if __name__ == "__main__":
    main()
