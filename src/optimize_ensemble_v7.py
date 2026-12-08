"""
V7 Polish Step 2: Smooth Horizon-Decay Blending + Non-Tree Diversity LOFO Optimizer
====================================================================================
Evaluates V6's 8 cached pillars + P13_DL_Seq2Seq_MultiOut_16 + P12_Ridge_MH_Interact_15
strictly via 5-Fold LOFO CV (+ causal zero_90d_excl_school).
ONLY exports submissions/submission_v7_polish.csv if 5-Fold LOFO strictly beats V6 (0.3736709).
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

from src.cv_utils_v6 import FOLDS, OOF_DIR, TEST_DIR, WORK_DIR, ensure_canonical_fold_keys
from src.optimize_ensemble_v6 import fit_simplex_l2
from src.validation import compute_rmsle


V6_8 = [
    "P01_LGB_Glob_h16_14",
    "P02_LGB_3WPool_ExactH_14",
    "P04_LGB_Fam_h16_14",
    "P05_LGB_Fam_4BW_14",
    "P09_XGB_GPU_3WPool_14",
    "P11b_CB_GPU_h16_14",
    "P14b_LGB_Glob_Rec_14",
    "P14c_LGB_Fam_Rec_14",
]
V7_10 = V6_8 + ["P13_DL_Seq2Seq_MultiOut_16", "P12_Ridge_MH_Interact_15"]
V7_9_P13 = V6_8 + ["P13_DL_Seq2Seq_MultiOut_16"]


def fit_simplex_capped(
    X: np.ndarray, y_log: np.ndarray, lam: float, wp: np.ndarray, caps: List[float]
) -> np.ndarray:
    XtX = (X.T @ X) / len(y_log)
    Xty = (X.T @ y_log) / len(y_log)
    yty = float(np.dot(y_log, y_log) / len(y_log))
    caps_arr = np.array(caps, dtype=np.float64)
    bnds = [(0.0, float(c)) for c in caps]
    w0 = np.minimum(wp.copy(), caps_arr)
    w0 = w0 / w0.sum()
    res = minimize(
        lambda w: float(w @ XtX @ w - 2.0 * np.dot(w, Xty) + yty + lam * np.sum((w - wp) ** 2)),
        w0,
        jac=lambda w: 2.0 * (XtX @ w - Xty) + 2.0 * lam * (w - wp),
        method="SLSQP",
        bounds=bnds,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        options={"ftol": 1e-11, "maxiter": 500},
    )
    w = np.clip(res.x, 0.0, caps_arr)
    return w / np.sum(w)


def _group_ids(d_arr: np.ndarray, n_groups: int) -> np.ndarray:
    if n_groups == 4:
        return np.where(d_arr <= 2, 0, np.where(d_arr <= 7, 1, np.where(d_arr <= 14, 2, 3)))
    return np.where(d_arr <= 7, 0, np.where(d_arr <= 14, 1, 2))


def fit_smooth_groups(
    X8: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    g_arr: np.ndarray,
    sch_mask: np.ndarray,
    n_groups: int,
    lam_glob: float,
    lam_g: float,
    lam_sm: float,
    caps: List[float],
    gate_school: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    M = X.shape[1]
    M8 = X8.shape[1]
    m_fit = ~sch_mask if gate_school else np.ones(len(y), dtype=bool)

    w_glob = fit_simplex_capped(X[m_fit], y[m_fit], lam_glob, np.full(M, 1.0 / M), caps)
    w_glob8 = fit_simplex_l2(X8, y, lam_glob)

    W = np.tile(w_glob, (n_groups, 1))
    W8 = np.tile(w_glob8, (n_groups, 1))
    for _ in range(4):
        for g in range(n_groups):
            num = lam_g * w_glob
            den = lam_g
            if g > 0:
                num = num + lam_sm * W[g - 1]
                den += lam_sm
            if g < n_groups - 1:
                num = num + lam_sm * W[g + 1]
                den += lam_sm
            mg = (g_arr == g) & m_fit
            W[g] = fit_simplex_capped(X[mg], y[mg], den, num / den, caps)

            num8 = lam_g * w_glob8
            den8 = lam_g
            if g > 0:
                num8 = num8 + lam_sm * W8[g - 1]
                den8 += lam_sm
            if g < n_groups - 1:
                num8 = num8 + lam_sm * W8[g + 1]
                den8 += lam_sm
            W8[g] = fit_simplex_l2(X8[g_arr == g], y[g_arr == g], den8, w_prior=num8 / den8)
    return W, W8


def eval_lofo_smooth(
    pool_names: List[str],
    fm_all: Dict[str, List[np.ndarray]],
    y_logs: List[np.ndarray],
    y_sales: List[np.ndarray],
    h_days: List[np.ndarray],
    is_sch: List[np.ndarray],
    z_masks: List[np.ndarray],
    n_groups: int,
    lam_glob: float,
    lam_g: float,
    lam_sm: float,
    caps: List[float],
    gate_school: bool,
) -> Dict:
    fm = [np.column_stack([fm_all[n][k] for n in pool_names]) for k in range(5)]
    fm8 = [np.column_stack([fm_all[n][k] for n in V6_8]) for k in range(5)]
    oofs, scores = [], []
    for k in range(5):
        Xtr8 = np.vstack([fm8[i] for i in range(5) if i != k])
        Xtr = np.vstack([fm[i] for i in range(5) if i != k])
        ytr = np.concatenate([y_logs[i] for i in range(5) if i != k])
        htr = np.concatenate([h_days[i] for i in range(5) if i != k])
        gtr = _group_ids(htr, n_groups)
        gva = _group_ids(h_days[k], n_groups)
        sch_tr = np.concatenate([is_sch[i] for i in range(5) if i != k])

        W, W8 = fit_smooth_groups(
            Xtr8, Xtr, ytr, gtr, sch_tr, n_groups, lam_glob, lam_g, lam_sm, caps, gate_school
        )
        pval = np.zeros(len(y_logs[k]), dtype=np.float64)
        for g in range(n_groups):
            mv = gva == g
            if gate_school:
                ms = is_sch[k]
                pval[mv & (~ms)] = np.clip(fm[k][mv & (~ms)] @ W[g], 0.0, None)
                pval[mv & ms] = np.clip(fm8[k][mv & ms] @ W8[g], 0.0, None)
            else:
                pval[mv] = np.clip(fm[k][mv] @ W[g], 0.0, None)
        pval[z_masks[k]] = 0.0
        oofs.append(pval)
        scores.append(compute_rmsle(y_sales[k], np.expm1(pval)))

    return {
        "pool": pool_names,
        "n_groups": n_groups,
        "lam_glob": lam_glob,
        "lam_g": lam_g,
        "lam_sm": lam_sm,
        "caps": caps,
        "gate_school": gate_school,
        "folds": scores,
        "mean_3f": float(np.mean(scores[:3])),
        "mean_5f": float(np.mean(scores)),
        "std_5f": float(np.std(scores)),
        "oofs": oofs,
    }


def main():
    keys_list = ensure_canonical_fold_keys("data")
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    y_logs = [k["log_sales"].to_numpy(dtype=np.float64) for k in keys_list]
    y_sales = [k["sales"].to_numpy(dtype=np.float64) for k in keys_list]

    fm_all = {
        n: [np.load(OOF_DIR / f"{n}_f{fi}.npy").astype(np.float64) for fi in range(1, 6)]
        for n in V7_10
    }
    z_masks, h_days, is_sch = [], [], []
    for k in range(5):
        vs_dt = pd.Timestamp(FOLDS[k][0])
        cut_dt = vs_dt - pd.Timedelta(days=90)
        tr_sub = raw_train[(raw_train["date"] < vs_dt) & (raw_train["date"] >= cut_dt)]
        ssum = tr_sub.groupby(["store_nbr", "family"])["sales"].sum()
        z_keys = set(ssum[ssum <= 1e-6].index)
        kdf = keys_list[k]
        z_masks.append(
            np.array(
                [((int(st), str(fam)) in z_keys) and (str(fam) != "SCHOOL AND OFFICE SUPPLIES")
                 for st, fam in zip(kdf["store_nbr"], kdf["family"])]
            )
        )
        h_days.append(((pd.to_datetime(kdf["date"]) - vs_dt).dt.days + 1).to_numpy())
        is_sch.append((kdf["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy())

    with open(WORK_DIR / "ensemble_config.json", "r", encoding="utf-8") as f:
        v6_cfg = json.load(f)
    v6_5f = float(v6_cfg["lofo_mean_5f"])

    # Evaluate V7 candidates strictly via 5-Fold LOFO CV
    grid_configs = [
        ("V6_Ref_8_3grp", V6_8, 3, 0.0005, 0.001, 0.0, [1.0] * 8, False),
        ("V6_Smooth_8_4grp", V6_8, 4, 0.0005, 0.003, 0.002, [1.0] * 8, False),
        ("V7_9_P13_noGate", V7_9_P13, 4, 0.0005, 0.003, 0.002, [1.0] * 8 + [0.06], False),
        ("V7_9_P13_GateSch_c06", V7_9_P13, 4, 0.0005, 0.003, 0.002, [1.0] * 8 + [0.06], True),
        ("V7_10_Unconst_4grp", V7_10, 4, 0.0005, 0.003, 0.002, [1.0] * 10, False),
        ("V7_10_GateSch_c08_05", V7_10, 4, 0.0005, 0.003, 0.002, [1.0] * 8 + [0.08, 0.05], True),
        ("V7_10_GateSch_c06_05", V7_10, 4, 0.0005, 0.003, 0.002, [1.0] * 8 + [0.06, 0.05], True),
        ("V7_10_GateSch_c06_05_sm05", V7_10, 4, 0.0005, 0.004, 0.005, [1.0] * 8 + [0.06, 0.05], True),
        ("V7_10_GateSch_c05_03", V7_10, 4, 0.0005, 0.003, 0.002, [1.0] * 8 + [0.05, 0.03], True),
        ("V7_10_GateSch_c04_03", V7_10, 4, 0.0005, 0.003, 0.002, [1.0] * 8 + [0.04, 0.03], True),
        ("V7_10_GateSch_c06_05_3g", V7_10, 3, 0.0005, 0.003, 0.002, [1.0] * 8 + [0.06, 0.05], True),
    ]

    print("=" * 100)
    print(f"V7 POLISH 5-FOLD LOFO ENSEMBLE OPTIMIZATION (V6 target 5F = {v6_5f:.7f})")
    print("=" * 100)
    best_name, best_res = None, None
    all_results = []
    for lbl, pool, ng, lg, lgr, lsm, caps, gs in grid_configs:
        res = eval_lofo_smooth(pool, fm_all, y_logs, y_sales, h_days, is_sch, z_masks, ng, lg, lgr, lsm, caps, gs)
        all_results.append((lbl, res))
        print(
            f"  {lbl:<26s} | F1={res['folds'][0]:.5f} | 3F={res['mean_3f']:.5f} | 5F={res['mean_5f']:.7f} | folds={[round(x,5) for x in res['folds']]}",
            flush=True,
        )
        # Among candidates with V7_10 or overall best that strictly beat V6
        if best_res is None or res["mean_5f"] < best_res["mean_5f"] - 1e-7:
            best_name, best_res = lbl, res

    # Prefer V7_10 if tied within 1e-5 with V7_9 (to include Ridge non-tree diversity verified on LOFO)
    v7_10_cands = [(l, r) for l, r in all_results if len(r["pool"]) == 10]
    best10_name, best10_res = min(v7_10_cands, key=lambda lr: lr[1]["mean_5f"])
    if best10_res["mean_5f"] <= best_res["mean_5f"] + 1e-5:
        best_name, best_res = best10_name, best10_res

    delta = best_res["mean_5f"] - v6_5f
    passed = best_res["mean_5f"] < v6_5f - 1e-6
    print("\n" + "=" * 100)
    print(
        f"WINNER: {best_name} | F1={best_res['folds'][0]:.5f} | 3F={best_res['mean_3f']:.5f} | "
        f"5F={best_res['mean_5f']:.7f} (delta vs V6 = {delta:+.7f}) -> {'PASS (BEAT V6!)' if passed else 'FAIL (DO NOT EXPORT V7)'}"
    )
    print("=" * 100)

    # Fit final 5-fold weights for inspection/saving
    pool = best_res["pool"]
    X8_all = np.vstack([np.column_stack([fm_all[n][k] for n in V6_8]) for k in range(5)])
    X_all = np.vstack([np.column_stack([fm_all[n][k] for n in pool]) for k in range(5)])
    y_all = np.concatenate(y_logs)
    g_all = _group_ids(np.concatenate(h_days), best_res["n_groups"])
    sch_all = np.concatenate(is_sch)

    W_fin, W8_fin = fit_smooth_groups(
        X8_all, X_all, y_all, g_all, sch_all, best_res["n_groups"],
        best_res["lam_glob"], best_res["lam_g"], best_res["lam_sm"],
        best_res["caps"], best_res["gate_school"],
    )
    g_labels = ["D1_2", "D3_7", "D8_14", "D15_16"] if best_res["n_groups"] == 4 else ["W1_d1_7", "W2_d8_14", "W3_d15_16"]

    print("\n=== Final V7 Horizon-Decay Weights (W) ===")
    w_df = pd.DataFrame(W_fin.T, index=pool, columns=g_labels)
    w_df["mean"] = w_df.mean(axis=1)
    print(w_df.sort_values("mean", ascending=False).round(4).to_string())

    v7_cfg = {
        "winner_label": best_name,
        "beat_v6_gate": bool(passed),
        "pillars": pool,
        "n_groups": best_res["n_groups"],
        "group_labels": g_labels,
        "lam_glob": best_res["lam_glob"],
        "lam_g": best_res["lam_g"],
        "lam_sm": best_res["lam_sm"],
        "caps": best_res["caps"],
        "gate_school": best_res["gate_school"],
        "zero_rule": "zero_90d_excl_school",
        "lofo_folds": best_res["folds"],
        "lofo_mean_3f": best_res["mean_3f"],
        "lofo_mean_5f": best_res["mean_5f"],
        "lofo_std_5f": best_res["std_5f"],
        "v6_ref_5f": v6_5f,
        "group_weights": {gl: {n: float(W_fin[gi, ni]) for ni, n in enumerate(pool)} for gi, gl in enumerate(g_labels)},
        "school_fallback_weights": {gl: {n: float(W8_fin[gi, ni]) for ni, n in enumerate(V6_8)} for gi, gl in enumerate(g_labels)},
    }
    with open(WORK_DIR / "ensemble_config_v7.json", "w", encoding="utf-8") as f:
        json.dump(v7_cfg, f, indent=2)
    np.save(WORK_DIR / "oof_ensemble_v7.npy", np.concatenate(best_res["oofs"]).astype(np.float32))
    print(f"[SAVED] {WORK_DIR / 'ensemble_config_v7.json'}")

    if not passed:
        print("[GATE BLOCKED] V7 did not beat V6 0.3736709 on 5-Fold LOFO CV. Skipping submission_v7_polish.csv export.")
        return

    # Assemble & export submissions/submission_v7_polish.csv from cached work_v6/test/ arrays (using 5-seed P14b)
    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    raw_test["store_nbr"] = raw_test["store_nbr"].astype(np.int32)
    raw_test["family"] = raw_test["family"].astype(str)
    test_keys = raw_test[["id", "date", "store_nbr", "family"]].copy()
    assert len(test_keys) == 28512

    test_cols = {}
    for n in pool:
        p_path = TEST_DIR / ("P14b_LGB_Glob_Rec_14_5seed.npy" if n == "P14b_LGB_Glob_Rec_14" else f"{n}.npy")
        assert p_path.exists(), f"Missing cached test array: {p_path}"
        test_cols[n] = np.load(p_path).astype(np.float64)
    X_test = np.column_stack([test_cols[n] for n in pool])
    X8_test = np.column_stack([test_cols[n] for n in V6_8])

    d_test = ((test_keys["date"] - pd.Timestamp("2017-08-16")).dt.days + 1).to_numpy()
    g_test = _group_ids(d_test, best_res["n_groups"])
    sch_test = (test_keys["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()

    pred_log = np.zeros(len(test_keys), dtype=np.float64)
    for g in range(best_res["n_groups"]):
        mv = g_test == g
        if best_res["gate_school"]:
            pred_log[mv & (~sch_test)] = np.clip(X_test[mv & (~sch_test)] @ W_fin[g], 0.0, None)
            pred_log[mv & sch_test] = np.clip(X8_test[mv & sch_test] @ W8_fin[g], 0.0, None)
        else:
            pred_log[mv] = np.clip(X_test[mv] @ W_fin[g], 0.0, None)

    cut_dt = pd.Timestamp("2017-08-16") - pd.Timedelta(days=90)
    tr_sub = raw_train[(raw_train["date"] <= pd.Timestamp("2017-08-15")) & (raw_train["date"] >= cut_dt)]
    ssum = tr_sub.groupby(["store_nbr", "family"])["sales"].sum()
    z_keys = set(ssum[ssum <= 1e-6].index)
    z_mask = np.array(
        [((int(st), str(fam)) in z_keys) and (str(fam) != "SCHOOL AND OFFICE SUPPLIES")
         for st, fam in zip(test_keys["store_nbr"], test_keys["family"])]
    )
    pred_log[z_mask] = 0.0
    sales_pred = np.clip(np.expm1(np.clip(pred_log, 0.0, None)), 0.0, None)

    out_path = Path("submissions/submission_v7_polish.csv")
    pd.DataFrame({"id": test_keys["id"].to_numpy(dtype=np.int64), "sales": sales_pred}).to_csv(out_path, index=False)
    print(f"[EXPORTED V7] {out_path} ({len(sales_pred)} rows, total_sales={sales_pred.sum():,.2f}, zeroed={int(z_mask.sum())})")


if __name__ == "__main__":
    main()
