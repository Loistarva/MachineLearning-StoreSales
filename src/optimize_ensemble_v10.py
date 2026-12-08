"""
Step 4: Optimize V10 Meta-Ensemble & Strictly-LOFO Calibration
==============================================================
Compares strictly on 5-Fold LOFO CV (with causal zero_90d_excl_school):
  - M1_Global_L2: Global simplex weights with L2 shrinkage
  - M2_HorizonSmooth_L2: 4 Horizon Buckets (D1-2, D3-7, D8-14, D15-16) shrunk toward global
  - M3_Regime2xHorizon_L2: Dense Staples (15) vs Sparse/Intermittent (18) x 4 Horizon Buckets
  - M4_Blend_M2_M3: 0.5 * M2 + 0.5 * M3
  - Pruned Pool Refit: drops weak pillars (max_weight < 0.015) and re-evaluates M1..M4
  - Post-Calibration Gate: strictly LOFO linear (a*p+b) calibration (only accepted if BOTH 5F & F1 improve)

Saves work_v6/ensemble_config_v10.json & work_v6/oof_ensemble_v10.npy.
"""

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.cv_utils_v6 import FOLDS, OOF_DIR, WORK_DIR, ensure_canonical_fold_keys, is_pillar_cached
from src.validation import compute_rmsle

CANDIDATE_V6_V8 = [
    "P01_LGB_Glob_h16_14",
    "P02_LGB_3WPool_ExactH_14",
    "P04_LGB_Fam_h16_14",
    "P05_LGB_Fam_4BW_14",
    "P09_XGB_GPU_3WPool_14",
    "P11b_CB_GPU_h16_14",
    "P14b_LGB_Glob_Rec_14",
    "P14c_LGB_Fam_Rec_14",
    "P15_XGB_GPU_h16_14",
    "P19_XGB_GPU_Glob_Rec_14",
    "P23_XGB_GPU_Lossguide_3WPool_14",
]

CANDIDATE_V10 = [
    "P25_XGB_GPU_4BW_Seas_14",
    "P28_XGB_GPU_RidgeResid_4BW_14",
    "P30_LGB_LinearTree_4BW_Seas_14",
    "P31_LGB_Fam_Rec_Seas_14",
    "P32_XGB_GPU_Rec_Seas_14",
    "P33_LGB_LinearTree_Rec_Seas_14",
    "P29_LGB_Fam_RidgeResid_4BW_14",
    "P34_LGB_Fam_LinearTree_4BW_Seas_14",
    "P26_LGB_4BW_Seas_14",
    "P27_CB_GPU_3WPool_Seas_14",
]

HORIZON_GROUPS = [
    ("D1-2", [1, 2]),
    ("D3-7", [3, 4, 5, 6, 7]),
    ("D8-14", [8, 9, 10, 11, 12, 13, 14]),
    ("D15-16", [15, 16]),
]


def _solve_simplex_l2(X: np.ndarray, y: np.ndarray, prior: np.ndarray, lam: float) -> np.ndarray:
    K = X.shape[0]
    res = minimize(
        lambda w: float(np.mean((w @ X - y) ** 2)) + float(lam) * float(np.sum((w - prior) ** 2)),
        prior.copy(),
        bounds=[(0.0, 1.0)] * K,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
        options={"maxiter": 300, "ftol": 1e-10},
    )
    w = np.clip(res.x, 0.0, None)
    return w / np.sum(w)


def compute_dense_staple_families(raw_train: pd.DataFrame) -> List[str]:
    """Strictly causal volume/density split using train.csv [2016-05-01 .. 2017-04-30]."""
    tr_hist = raw_train[(raw_train["date"] >= "2016-05-01") & (raw_train["date"] < "2017-05-01")]
    fam_stats = tr_hist.groupby("family")["sales"].agg(mean_s="mean", zero_r=lambda s: (s == 0).mean())
    return sorted(fam_stats[(fam_stats["mean_s"] > 80.0) & (fam_stats["zero_r"] < 0.05)].index.tolist())


def _eval_fold_metrics(oof_arr: np.ndarray, y_sales: np.ndarray, fold_ids: np.ndarray) -> Dict:
    folds = [compute_rmsle(y_sales[fold_ids == fi], np.expm1(oof_arr[fold_ids == fi])) for fi in range(1, 6)]
    return {
        "folds": folds,
        "fold1": folds[0],
        "mean_3f": float(np.mean(folds[:3])),
        "mean_5f": float(np.mean(folds)),
        "std_5f": float(np.std(folds)),
    }


def run_m1_global(M: np.ndarray, y_all: np.ndarray, fold_ids: np.ndarray, z90: np.ndarray, lam_glob: float) -> np.ndarray:
    K = M.shape[0]
    u = np.ones(K) / K
    oof = np.zeros_like(y_all)
    for fi in range(1, 6):
        tr, va = fold_ids != fi, fold_ids == fi
        w = _solve_simplex_l2(M[:, tr], y_all[tr], u, lam_glob)
        oof[va] = np.clip(w @ M[:, va], 0.0, None)
    oof[z90] = 0.0
    return oof


def run_m2_horizon(M: np.ndarray, y_all: np.ndarray, fold_ids: np.ndarray, h_all: np.ndarray, z90: np.ndarray, lam_glob: float, lam_g: float) -> np.ndarray:
    K = M.shape[0]
    u = np.ones(K) / K
    oof = np.zeros_like(y_all)
    for fi in range(1, 6):
        tr, va = fold_ids != fi, fold_ids == fi
        Xtr, ytr = M[:, tr], y_all[tr]
        htr, hva = h_all[tr], h_all[va]
        wg = _solve_simplex_l2(Xtr, ytr, u, lam_glob)
        p_va = np.zeros(va.sum(), dtype=np.float64)
        for _, ds in HORIZON_GROUPS:
            mt, mv = np.isin(htr, ds), np.isin(hva, ds)
            wb = _solve_simplex_l2(Xtr[:, mt], ytr[mt], wg, lam_g)
            p_va[mv] = np.clip(wb @ M[:, va][:, mv], 0.0, None)
        oof[va] = p_va
    oof[z90] = 0.0
    return oof


def run_m3_regime_horizon(M: np.ndarray, y_all: np.ndarray, fold_ids: np.ndarray, h_all: np.ndarray, is_dense: np.ndarray, z90: np.ndarray, lam_glob: float, lam_reg: float, lam_g: float) -> np.ndarray:
    K = M.shape[0]
    u = np.ones(K) / K
    oof = np.zeros_like(y_all)
    for fi in range(1, 6):
        tr, va = fold_ids != fi, fold_ids == fi
        Xtr, ytr = M[:, tr], y_all[tr]
        htr, hva = h_all[tr], h_all[va]
        dtr, dva = is_dense[tr], is_dense[va]
        w_all = _solve_simplex_l2(Xtr, ytr, u, lam_glob)
        p_va = np.zeros(va.sum(), dtype=np.float64)
        for rflag in (True, False):
            mr_tr, mr_va = (dtr == rflag), (dva == rflag)
            w_reg = _solve_simplex_l2(Xtr[:, mr_tr], ytr[mr_tr], w_all, lam_reg)
            for _, ds in HORIZON_GROUPS:
                mt, mv = mr_tr & np.isin(htr, ds), mr_va & np.isin(hva, ds)
                wb = _solve_simplex_l2(Xtr[:, mt], ytr[mt], w_reg, lam_g)
                p_va[mv] = np.clip(wb @ M[:, va][:, mv], 0.0, None)
        oof[va] = p_va
    oof[z90] = 0.0
    return oof


def fit_full_weights(
    method: str,
    pillars: List[str],
    M: np.ndarray,
    y_all: np.ndarray,
    h_all: np.ndarray,
    is_dense: np.ndarray,
    params: Dict,
) -> Dict:
    K = len(pillars)
    u = np.ones(K) / K
    w_all = _solve_simplex_l2(M, y_all, u, params["lam_glob"])
    cfg = {"global_weights": {p: float(w) for p, w in zip(pillars, w_all)}}

    if method == "M1_Global_L2":
        cfg["weights_by_horizon"] = {b: dict(cfg["global_weights"]) for b, _ in HORIZON_GROUPS}
        cfg["max_weight_per_pillar"] = dict(cfg["global_weights"])
    elif method in ("M2_HorizonSmooth_L2", "M4_Blend_M2_M3"):
        wb_dict = {}
        max_w = np.zeros(K)
        for bname, ds in HORIZON_GROUPS:
            mb = np.isin(h_all, ds)
            wb = _solve_simplex_l2(M[:, mb], y_all[mb], w_all, params["lam_g"])
            wb_dict[bname] = {p: float(w) for p, w in zip(pillars, wb)}
            max_w = np.maximum(max_w, wb)
        cfg["weights_by_horizon"] = wb_dict

        if method == "M4_Blend_M2_M3":
            reg_dict = {}
            for rname, rflag in [("dense", True), ("sparse", False)]:
                mr = is_dense == rflag
                w_reg = _solve_simplex_l2(M[:, mr], y_all[mr], w_all, params["lam_reg"])
                reg_dict[rname] = {}
                for bname, ds in HORIZON_GROUPS:
                    mb = mr & np.isin(h_all, ds)
                    wb = _solve_simplex_l2(M[:, mb], y_all[mb], w_reg, params["lam_g"])
                    reg_dict[rname][bname] = {p: float(w) for p, w in zip(pillars, wb)}
                    max_w = np.maximum(max_w, wb)
            cfg["weights_by_regime_horizon"] = reg_dict
        cfg["max_weight_per_pillar"] = {p: float(w) for p, w in zip(pillars, max_w)}
    else:  # M3_Regime2xHorizon_L2
        reg_dict = {}
        max_w = np.zeros(K)
        for rname, rflag in [("dense", True), ("sparse", False)]:
            mr = is_dense == rflag
            w_reg = _solve_simplex_l2(M[:, mr], y_all[mr], w_all, params["lam_reg"])
            reg_dict[rname] = {}
            for bname, ds in HORIZON_GROUPS:
                mb = mr & np.isin(h_all, ds)
                wb = _solve_simplex_l2(M[:, mb], y_all[mb], w_reg, params["lam_g"])
                reg_dict[rname][bname] = {p: float(w) for p, w in zip(pillars, wb)}
                max_w = np.maximum(max_w, wb)
        cfg["weights_by_regime_horizon"] = reg_dict
        cfg["max_weight_per_pillar"] = {p: float(w) for p, w in zip(pillars, max_w)}
    return cfg


def main():
    keys_list = ensure_canonical_fold_keys("data")
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    dense_fams = compute_dense_staple_families(raw_train)
    dense_set = set(dense_fams)

    oof_df = pd.concat(
        [k.assign(fold=i + 1, h=(k["date"] - k["date"].min()).dt.days + 1) for i, k in enumerate(keys_list)],
        ignore_index=True,
    )
    y_all = np.log1p(oof_df["sales"].to_numpy(dtype=np.float64))
    y_sales = oof_df["sales"].to_numpy(dtype=np.float64)
    fold_ids = oof_df["fold"].to_numpy()
    h_all = oof_df["h"].to_numpy()
    is_dense = oof_df["family"].astype(str).isin(dense_set).to_numpy()

    # Causal zero_90d_excl_school mask
    z90 = np.zeros(len(oof_df), dtype=bool)
    for fi, kdf in enumerate(keys_list, 1):
        vs = kdf["date"].min()
        tr_sub = raw_train[(raw_train["date"] < vs) & (raw_train["date"] >= vs - pd.Timedelta(days=90))]
        ssum = tr_sub.groupby(["store_nbr", "family"])["sales"].sum()
        z_keys = set(ssum[ssum <= 1e-6].index)
        fm = fold_ids == fi
        sub = oof_df.loc[fm]
        z90[fm] = np.array(
            [((int(st), str(f)) in z_keys) and (str(f) != "SCHOOL AND OFFICE SUPPLIES")
             for st, f in zip(sub["store_nbr"], sub["family"])]
        )

    # 1. Load & filter all cached pillars with 5F < 0.382
    all_cands = [p for p in (CANDIDATE_V6_V8 + CANDIDATE_V10) if is_pillar_cached(p)]
    pool_pillars = []
    pillar_arrays = {}
    print("=== INDIVIDUAL PILLARS (5F < 0.382 Filter) ===")
    rows = []
    for p in all_cands:
        arr = np.concatenate([np.load(OOF_DIR / f"{p}_f{fi}.npy").astype(np.float64) for fi in range(1, 6)])
        m = _eval_fold_metrics(arr, y_sales, fold_ids)
        rows.append((p, m["fold1"], m["mean_3f"], m["mean_5f"], m["std_5f"]))
        if m["mean_5f"] < 0.382:
            pool_pillars.append(p)
            pillar_arrays[p] = arr
    rows.sort(key=lambda r: r[3])
    for p, f1, m3, m5, s5 in rows:
        tag = "[KEEP]" if m5 < 0.382 else "[DROP >=0.382]"
        vtag = " [V10]" if p in CANDIDATE_V10 else ""
        print(f"  {p:34s} | F1={f1:.5f} | 3F={m3:.5f} | 5F={m5:.5f} +/- {s5:.5f} {tag}{vtag}")

    v6_oof = np.load(WORK_DIR / "oof_ensemble_v6.npy").astype(np.float64)
    v6_m = _eval_fold_metrics(v6_oof, y_sales, fold_ids)
    print(f"\nBaseline V6 stored OOF: 5F={v6_m['mean_5f']:.6f} | 3F={v6_m['mean_3f']:.6f} | F1={v6_m['fold1']:.6f}")

    def evaluate_pool(p_list: List[str], tag: str) -> Tuple[Dict, Dict]:
        print(f"\n=== LOFO OPTIMIZATION ON {tag} ({len(p_list)} pillars) ===")
        M = np.vstack([pillar_arrays[p] for p in p_list])
        candidates = []

        for lg_ in [2e-4, 5e-4, 1e-3]:
            o1 = run_m1_global(M, y_all, fold_ids, z90, lg_)
            candidates.append((f"M1_Global_L2(lg={lg_})", "M1_Global_L2", {"lam_glob": lg_}, o1, _eval_fold_metrics(o1, y_sales, fold_ids)))

        for lg_, l_g in [(5e-4, 5e-4), (5e-4, 1e-3), (1e-3, 2e-3)]:
            o2 = run_m2_horizon(M, y_all, fold_ids, h_all, z90, lg_, l_g)
            candidates.append((f"M2_Horizon(lg={lg_},l_g={l_g})", "M2_HorizonSmooth_L2", {"lam_glob": lg_, "lam_g": l_g}, o2, _eval_fold_metrics(o2, y_sales, fold_ids)))

        for lr_, l_g in [(2e-3, 1e-3), (3e-3, 2e-3), (5e-3, 3e-3)]:
            o3 = run_m3_regime_horizon(M, y_all, fold_ids, h_all, is_dense, z90, 5e-4, lr_, l_g)
            candidates.append((f"M3_Regime2xH(lr={lr_},lg={l_g})", "M3_Regime2xHorizon_L2", {"lam_glob": 5e-4, "lam_reg": lr_, "lam_g": l_g}, o3, _eval_fold_metrics(o3, y_sales, fold_ids)))
            o4 = 0.5 * o2 + 0.5 * o3
            candidates.append((f"M4_50M2_50M3(lr={lr_},lg={l_g})", "M4_Blend_M2_M3", {"lam_glob": 5e-4, "lam_reg": lr_, "lam_g": l_g}, o4, _eval_fold_metrics(o4, y_sales, fold_ids)))

        for nm, meth, prm, oof_c, met in candidates:
            print(
                f"  {nm:34s} | 5F={met['mean_5f']:.6f} ({met['mean_5f']-v6_m['mean_5f']:+.6f}) | "
                f"3F={met['mean_3f']:.6f} ({met['mean_3f']-v6_m['mean_3f']:+.6f}) | "
                f"F1={met['fold1']:.6f} ({met['fold1']-v6_m['fold1']:+.6f})"
            )

        # Pick best strictly beating V6 on F1 and minimizing (0.6*mean_5f + 0.4*fold1)
        valid = [c for c in candidates if c[4]["fold1"] <= v6_m["fold1"] + 5e-5]
        if not valid:
            valid = candidates
        best = min(valid, key=lambda c: 0.6 * c[4]["mean_5f"] + 0.4 * c[4]["fold1"])
        full_w = fit_full_weights(best[1], p_list, M, y_all, h_all, is_dense, best[2])
        return best, full_w

    best_full, fw_full = evaluate_pool(pool_pillars, "FULL FILTERED POOL")

    # Prune weak pillars (max_weight < 0.015) and re-evaluate cleanly!
    pruned_pillars = [p for p in pool_pillars if fw_full["max_weight_per_pillar"][p] >= 0.015]
    if 4 <= len(pruned_pillars) < len(pool_pillars):
        best_pruned, fw_pruned = evaluate_pool(pruned_pillars, "PRUNED POOL (max_w >= 0.015)")
        if (best_pruned[4]["mean_5f"] <= best_full[4]["mean_5f"] + 3e-5) and (best_pruned[4]["fold1"] <= best_full[4]["fold1"] + 3e-5):
            win_pillars, best, full_w = pruned_pillars, best_pruned, fw_pruned
        else:
            win_pillars, best, full_w = pool_pillars, best_full, fw_full
    else:
        win_pillars, best, full_w = pool_pillars, best_full, fw_full

    win_name, win_method, win_params, win_oof, win_met = best
    print(f"\n==> SELECTED PRE-CAL WINNER: {win_name} ({len(win_pillars)} active pillars)")
    print(f"    5F={win_met['mean_5f']:.6f} | 3F={win_met['mean_3f']:.6f} | F1={win_met['fold1']:.6f} | folds={[round(x,5) for x in win_met['folds']]}")

    # Strictly LOFO Post-Calibration Gate
    oof_cal_g = np.zeros_like(win_oof)
    ab_glob = []
    for fi in range(1, 6):
        tr = (fold_ids != fi) & (~z90) & (win_oof > 1e-4)
        va = fold_ids == fi
        res = minimize(lambda ab: float(np.mean((np.clip(ab[0] * win_oof[tr] + ab[1], 0.0, None) - y_all[tr]) ** 2)), [1.0, 0.0])
        ab_glob.append(res.x)
        oof_cal_g[va] = np.where((~z90[va]) & (win_oof[va] > 1e-4), np.clip(res.x[0] * win_oof[va] + res.x[1], 0.0, None), 0.0)
    m_cg = _eval_fold_metrics(oof_cal_g, y_sales, fold_ids)

    oof_cal_r = np.zeros_like(win_oof)
    for fi in range(1, 6):
        va = fold_ids == fi
        for rflag in (True, False):
            tr = (fold_ids != fi) & (~z90) & (win_oof > 1e-4) & (is_dense == rflag)
            res = minimize(lambda ab: float(np.mean((np.clip(ab[0] * win_oof[tr] + ab[1], 0.0, None) - y_all[tr]) ** 2)), [1.0, 0.0])
            mv = va & (~z90) & (win_oof > 1e-4) & (is_dense == rflag)
            oof_cal_r[mv] = np.clip(res.x[0] * win_oof[mv] + res.x[1], 0.0, None)
    m_cr = _eval_fold_metrics(oof_cal_r, y_sales, fold_ids)

    print("\n=== POST-CALIBRATION GATE (Strictly LOFO) ===")
    print(f"  None (raw blend + z90)   : 5F={win_met['mean_5f']:.6f} | 3F={win_met['mean_3f']:.6f} | F1={win_met['fold1']:.6f}")
    print(f"  Global Linear Cal (a*p+b): 5F={m_cg['mean_5f']:.6f} ({m_cg['mean_5f']-win_met['mean_5f']:+.6f}) | 3F={m_cg['mean_3f']:.6f} | F1={m_cg['fold1']:.6f} ({m_cg['fold1']-win_met['fold1']:+.6f})")
    print(f"  Regime Linear Cal (a*p+b): 5F={m_cr['mean_5f']:.6f} ({m_cr['mean_5f']-win_met['mean_5f']:+.6f}) | 3F={m_cr['mean_3f']:.6f} | F1={m_cr['fold1']:.6f} ({m_cr['fold1']-win_met['fold1']:+.6f})")

    cal_cfg = {"mode": "none"}
    final_oof, final_met = win_oof, win_met
    # Adopt calibration ONLY if BOTH 5F AND F1 strictly improve
    if (m_cr["mean_5f"] < final_met["mean_5f"] - 1e-5) and (m_cr["fold1"] < final_met["fold1"] - 1e-5):
        ab_full = {}
        for rname, rflag in [("dense", True), ("sparse", False)]:
            tr = (~z90) & (win_oof > 1e-4) & (is_dense == rflag)
            res = minimize(lambda ab: float(np.mean((np.clip(ab[0] * win_oof[tr] + ab[1], 0.0, None) - y_all[tr]) ** 2)), [1.0, 0.0])
            ab_full[rname] = [float(res.x[0]), float(res.x[1])]
        cal_cfg = {"mode": "regime_linear", "params": ab_full}
        final_oof, final_met = oof_cal_r, m_cr
    elif (m_cg["mean_5f"] < final_met["mean_5f"] - 1e-5) and (m_cg["fold1"] < final_met["fold1"] - 1e-5):
        tr = (~z90) & (win_oof > 1e-4)
        res = minimize(lambda ab: float(np.mean((np.clip(ab[0] * win_oof[tr] + ab[1], 0.0, None) - y_all[tr]) ** 2)), [1.0, 0.0])
        cal_cfg = {"mode": "global_linear", "params": [float(res.x[0]), float(res.x[1])]}
        final_oof, final_met = oof_cal_g, m_cg

    print(f"\n=== FINAL V10 ENSEMBLE LOCKED (cal={cal_cfg['mode']}) ===")
    print(f"  Final 5F = {final_met['mean_5f']:.6f} (vs V6 {v6_m['mean_5f']:.6f}: {final_met['mean_5f']-v6_m['mean_5f']:+.6f})")
    print(f"  Final 3F = {final_met['mean_3f']:.6f} (vs V6 {v6_m['mean_3f']:.6f}: {final_met['mean_3f']-v6_m['mean_3f']:+.6f})")
    print(f"  Final F1 = {final_met['fold1']:.6f} (vs V6 {v6_m['fold1']:.6f}: {final_met['fold1']-v6_m['fold1']:+.6f})")
    print("  Active Pillars & Global / Max Weights:")
    for p in win_pillars:
        print(f"    {p:34s} | glob={full_w['global_weights'][p]:.4f} | max={full_w['max_weight_per_pillar'][p]:.4f}")

    # Acceptance assertion
    assert final_met["mean_5f"] < v6_m["mean_5f"] and final_met["fold1"] < v6_m["fold1"], (
        f"V10 did not strictly beat V6 on BOTH 5F ({final_met['mean_5f']:.6f} vs {v6_m['mean_5f']:.6f}) and F1 ({final_met['fold1']:.6f} vs {v6_m['fold1']:.6f})!"
    )

    out_cfg = {
        "winner_label": win_name,
        "method": win_method,
        "params": win_params,
        "active_pillars": win_pillars,
        "dense_staple_families": dense_fams,
        "lofo_folds": final_met["folds"],
        "lofo_mean_3f": final_met["mean_3f"],
        "lofo_mean_5f": final_met["mean_5f"],
        "lofo_std_5f": final_met["std_5f"],
        "zero_rule": "zero_90d_excl_school",
        "calibration": cal_cfg,
        "global_weights": full_w["global_weights"],
        "max_weight_per_active_pillar": full_w["max_weight_per_pillar"],
        "weights_by_horizon": full_w.get("weights_by_horizon", {}),
        "weights_by_regime_horizon": full_w.get("weights_by_regime_horizon", {}),
    }
    with open(WORK_DIR / "ensemble_config_v10.json", "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, indent=2)
    np.save(WORK_DIR / "oof_ensemble_v10.npy", final_oof.astype(np.float32))
    print(f"[SAVED] work_v6/ensemble_config_v10.json & work_v6/oof_ensemble_v10.npy", flush=True)


if __name__ == "__main__":
    main()
