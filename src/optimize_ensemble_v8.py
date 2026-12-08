"""
V8 GPU Edition Step 2: 5-Fold LOFO Ensemble Optimizer over Elite 16-Pillar Pool
===============================================================================
Evaluates all 8 V6 pillars + P15 + 5 new V8 GPU pillars (P19..P23) + Non-Tree (P13, P12)
strictly via 5-Fold LOFO CV (+ causal zero_90d_excl_school).
Locks work_v6/ensemble_config_v8.json & work_v6/oof_ensemble_v8.npy.
"""

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.cv_utils_v6 import FOLDS, OOF_DIR, WORK_DIR, ensure_canonical_fold_keys
from src.optimize_ensemble_v6 import fit_simplex_l2
from src.optimize_ensemble_v7 import _group_ids, eval_lofo_smooth, fit_smooth_groups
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

V8_GPU_5 = [
    "P19_XGB_GPU_Glob_Rec_14",
    "P20_XGB_GPU_Fam_Rec_14",
    "P21_CB_GPU_Glob_Rec_14",
    "P22_XGB_GPU_Fam_h16_14",
    "P23_XGB_GPU_Lossguide_3WPool_14",
]

V8_14_TREES = V6_8 + ["P15_XGB_GPU_h16_14"] + V8_GPU_5
V8_16_ALL = V8_14_TREES + ["P13_DL_Seq2Seq_MultiOut_16", "P12_Ridge_MH_Interact_15"]
V8_SEL_P19 = V6_8 + ["P19_XGB_GPU_Glob_Rec_14"]
V8_11_P19 = V8_SEL_P19 + ["P13_DL_Seq2Seq_MultiOut_16", "P12_Ridge_MH_Interact_15"]
V8_SEL_19_23 = V6_8 + ["P19_XGB_GPU_Glob_Rec_14", "P23_XGB_GPU_Lossguide_3WPool_14"]
V8_12_19_23 = V8_SEL_19_23 + ["P13_DL_Seq2Seq_MultiOut_16", "P12_Ridge_MH_Interact_15"]


def eval_pool_lofo(
    pool_names: List[str],
    tree_fallback_names: List[str],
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
    fm_fb = [np.column_stack([fm_all[n][k] for n in tree_fallback_names]) for k in range(5)]
    oofs, scores = [], []
    for k in range(5):
        Xtr_fb = np.vstack([fm_fb[i] for i in range(5) if i != k])
        Xtr = np.vstack([fm[i] for i in range(5) if i != k])
        ytr = np.concatenate([y_logs[i] for i in range(5) if i != k])
        htr = np.concatenate([h_days[i] for i in range(5) if i != k])
        gtr = _group_ids(htr, n_groups)
        gva = _group_ids(h_days[k], n_groups)
        sch_tr = np.concatenate([is_sch[i] for i in range(5) if i != k])

        W, W_fb = fit_smooth_groups(
            Xtr_fb, Xtr, ytr, gtr, sch_tr, n_groups, lam_glob, lam_g, lam_sm, caps, gate_school
        )
        pval = np.zeros(len(y_logs[k]), dtype=np.float64)
        for g in range(n_groups):
            mv = gva == g
            if gate_school:
                ms = is_sch[k]
                pval[mv & (~ms)] = np.clip(fm[k][mv & (~ms)] @ W[g], 0.0, None)
                pval[mv & ms] = np.clip(fm_fb[k][mv & ms] @ W_fb[g], 0.0, None)
            else:
                pval[mv] = np.clip(fm[k][mv] @ W[g], 0.0, None)
        pval[z_masks[k]] = 0.0
        oofs.append(pval)
        scores.append(compute_rmsle(y_sales[k], np.expm1(pval)))

    return {
        "pool": pool_names,
        "tree_fallback": tree_fallback_names,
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

    fm_all = {}
    for n in V8_16_ALL:
        fm_all[n] = [np.load(OOF_DIR / f"{n}_f{fi}.npy").astype(np.float64) for fi in range(1, 6)]

    print("=" * 100)
    print("V8 ELITE 16-PILLAR INDIVIDUAL 5-FOLD CV & RESIDUAL CORRELATION vs P14b")
    print("=" * 100)
    y_all = np.concatenate(y_logs)
    ref_err = np.concatenate(fm_all["P14b_LGB_Glob_Rec_14"]) - y_all
    rows = []
    for n in V8_16_ALL:
        sc = [compute_rmsle(y_sales[k], np.expm1(fm_all[n][k])) for k in range(5)]
        err = np.concatenate(fm_all[n]) - y_all
        corr = float(np.corrcoef(err, ref_err)[0, 1])
        rows.append((n, sc[0], np.mean(sc[:3]), np.mean(sc), np.std(sc), corr))
    rows.sort(key=lambda r: r[3])
    for n, f1, m3, m5, s5, corr in rows:
        tag = " [NEW GPU]" if n in V8_GPU_5 else ""
        print(f"  {n:<31s} | F1={f1:.5f} | 3F={m3:.5f} | 5F={m5:.5f} +/- {s5:.5f} | err_corr={corr:.4f}{tag}")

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

    with open(WORK_DIR / "ensemble_config_v7.json", "r", encoding="utf-8") as f:
        v7_cfg = json.load(f)
    v7_5f = float(v7_cfg["lofo_mean_5f"])

    # Grid search strictly on 5-Fold LOFO CV
    cands = []
    # 1. Global Simplex reference on 14 trees and 16 all
    for lbl, pool, fb in [("V8_14T_Global", V8_14_TREES, V8_14_TREES), ("V8_16_Global_c06_05", V8_16_ALL, V8_14_TREES)]:
        caps = [1.0] * len(pool) if len(pool) == 14 else [1.0] * 14 + [0.06, 0.05]
        cands.append((lbl, pool, fb, 1, 0.0005, 10.0, 0.0, caps, len(pool) == 16))

    # 2. 14-pillar 2014+ trees only (3-group & 4-group)
    for ng, lg, lsm in [(3, 0.001, 0.0), (3, 0.003, 0.002), (4, 0.003, 0.002), (4, 0.006, 0.005)]:
        cands.append((f"V8_14T_{ng}g_lg{lg}_sm{lsm}", V8_14_TREES, V8_14_TREES, ng, 0.0005, lg, lsm, [1.0] * 14, False))

    # 3. Full 16 pillars (14 trees + P13 + P12) with & without School-gate and caps
    for ng, lg, lsm, c13, c12, gs in [
        (4, 0.003, 0.002, 0.08, 0.05, True),
        (4, 0.003, 0.002, 0.06, 0.05, True),
        (4, 0.003, 0.002, 1.00, 1.00, False),
        (3, 0.003, 0.002, 0.08, 0.05, True),
    ]:
        tag = "GS" if gs else "NoGS"
        cands.append((f"V8_16_{ng}g_{tag}_c{int(c13*100)}_{int(c12*100)}_lg{lg}", V8_16_ALL, V8_14_TREES, ng, 0.0005, lg, lsm, [1.0] * 14 + [c13, c12], gs))

    # 4. Selective Elite GPU Pools (dropping noisy Fold-1 GPU models while keeping top GPU pillars P19 / P23)
    for pool_lbl, pool, fb in [("V8_11_P19", V8_11_P19, V8_SEL_P19), ("V8_12_19_23", V8_12_19_23, V8_SEL_19_23)]:
        n_t = len(fb)
        for ng, lg, lsm, c13, c12 in [
            (4, 0.003, 0.002, 0.08, 0.05),
            (4, 0.003, 0.002, 0.06, 0.05),
            (4, 0.001, 0.001, 0.08, 0.05),
            (4, 0.006, 0.004, 0.08, 0.05),
        ]:
            cands.append((f"{pool_lbl}_{ng}g_c{int(c13*100)}_{int(c12*100)}_lg{lg}", pool, fb, ng, 0.0005, lg, lsm, [1.0] * n_t + [c13, c12], True))

    print("\n" + "=" * 100)
    print(f"V8 5-FOLD LOFO ENSEMBLE SEARCH (V7 ref 5F = {v7_5f:.7f} | V6 ref = 0.3736709)")
    print("=" * 100)
    best_lbl, best_res = None, None
    for lbl, pool, fb, ng, lglob, lg, lsm, caps, gs in cands:
        if ng == 1:
            # Global simplex check
            fm = [np.column_stack([fm_all[n][k] for n in pool]) for k in range(5)]
            g_arr = np.ones(len(y_logs[0]), dtype=np.int32)
            # reuse eval_pool_lofo with 3 groups high penalty? Better use n_groups=1 cleanly via eval_pool_lofo? _group_ids gives 0 if ng==3, so handle ng==1 directly:
            scores, oofs = [], []
            for k in range(5):
                Xtr = np.vstack([fm[i] for i in range(5) if i != k])
                ytr = np.concatenate([y_logs[i] for i in range(5) if i != k])
                sch_tr = np.concatenate([is_sch[i] for i in range(5) if i != k])
                from src.optimize_ensemble_v7 import fit_simplex_capped
                mfit = (~sch_tr) if gs else np.ones(len(ytr), dtype=bool)
                wg = fit_simplex_capped(Xtr[mfit], ytr[mfit], lglob, np.full(len(pool), 1.0 / len(pool)), caps)
                wfb = fit_simplex_l2(np.vstack([np.column_stack([fm_all[n][i] for n in fb]) for i in range(5) if i != k]), ytr, lglob)
                pval = np.zeros(len(y_logs[k]))
                if gs:
                    ms = is_sch[k]
                    pval[~ms] = np.clip(fm[k][~ms] @ wg, 0.0, None)
                    fbk = np.column_stack([fm_all[n][k] for n in fb])
                    pval[ms] = np.clip(fbk[ms] @ wfb, 0.0, None)
                else:
                    pval = np.clip(fm[k] @ wg, 0.0, None)
                pval[z_masks[k]] = 0.0
                oofs.append(pval)
                scores.append(compute_rmsle(y_sales[k], np.expm1(pval)))
            res = {
                "pool": pool, "tree_fallback": fb, "n_groups": 1, "lam_glob": lglob, "lam_g": lg,
                "lam_sm": lsm, "caps": caps, "gate_school": gs, "folds": scores,
                "mean_3f": float(np.mean(scores[:3])), "mean_5f": float(np.mean(scores)),
                "std_5f": float(np.std(scores)), "oofs": oofs,
            }
        else:
            res = eval_pool_lofo(pool, fb, fm_all, y_logs, y_sales, h_days, is_sch, z_masks, ng, lglob, lg, lsm, caps, gs)
        print(
            f"  {lbl:<32s} | F1={res['folds'][0]:.5f} | 3F={res['mean_3f']:.5f} | 5F={res['mean_5f']:.7f} | folds={[round(x,5) for x in res['folds']]}",
            flush=True,
        )
        if best_res is None or res["mean_5f"] < best_res["mean_5f"] - 1e-7:
            best_lbl, best_res = lbl, res

    delta_v7 = best_res["mean_5f"] - v7_5f
    beat_v7 = best_res["mean_5f"] < v7_5f - 1e-6
    print("\n" + "=" * 100)
    print(
        f"V8 LOFO WINNER: {best_lbl} | F1={best_res['folds'][0]:.5f} | 3F={best_res['mean_3f']:.5f} | "
        f"5F={best_res['mean_5f']:.7f} (delta vs V7 = {delta_v7:+.7f}) -> {'BEAT V7!' if beat_v7 else 'DID NOT BEAT V7'}"
    )
    print("=" * 100)

    # Fit final 5-fold weights and prune inactive pillars (< 0.005 max weight)
    pool = best_res["pool"]
    fb_pool = best_res["tree_fallback"]
    ng = best_res["n_groups"]
    X_all = np.vstack([np.column_stack([fm_all[n][k] for n in pool]) for k in range(5)])
    X_fb = np.vstack([np.column_stack([fm_all[n][k] for n in fb_pool]) for k in range(5)])
    y_all = np.concatenate(y_logs)
    sch_all = np.concatenate(is_sch)

    if ng == 1:
        g_labels = ["GLOBAL"]
        from src.optimize_ensemble_v7 import fit_simplex_capped
        mfit = (~sch_all) if best_res["gate_school"] else np.ones(len(y_all), dtype=bool)
        W_fin = fit_simplex_capped(X_all[mfit], y_all[mfit], best_res["lam_glob"], np.full(len(pool), 1.0 / len(pool)), best_res["caps"])[None, :]
        W_fb = fit_simplex_l2(X_fb, y_all, best_res["lam_glob"])[None, :]
    else:
        g_labels = ["D1_2", "D3_7", "D8_14", "D15_16"] if ng == 4 else ["W1_d1_7", "W2_d8_14", "W3_d15_16"]
        g_all = _group_ids(np.concatenate(h_days), ng)
        W_fin, W_fb = fit_smooth_groups(
            X_fb, X_all, y_all, g_all, sch_all, ng,
            best_res["lam_glob"], best_res["lam_g"], best_res["lam_sm"],
            best_res["caps"], best_res["gate_school"],
        )

    # Compute max weight per pillar and prune < 0.005, then renormalize cleanly
    max_w = {n: float(np.max(W_fin[:, i])) for i, n in enumerate(pool)}
    for i, n in enumerate(fb_pool):
        max_w[n] = max(max_w.get(n, 0.0), float(np.max(W_fb[:, i])))

    active_pillars = [n for n in pool if max_w[n] >= 0.005]
    active_fb = [n for n in fb_pool if n in active_pillars]

    def _norm_row(names_full, w_row, keep_names):
        d = {n: float(w_row[i]) for i, n in enumerate(names_full) if n in keep_names}
        s = sum(d.values())
        return {n: (v / s if s > 0 else 1.0 / len(keep_names)) for n, v in d.items()}

    gw_dict = {gl: _norm_row(pool, W_fin[gi], active_pillars) for gi, gl in enumerate(g_labels)}
    fb_dict = {gl: _norm_row(fb_pool, W_fb[gi], active_fb) for gi, gl in enumerate(g_labels)}

    w_df = pd.DataFrame({gl: [gw_dict[gl][p] for p in active_pillars] for gl in g_labels}, index=active_pillars)
    w_df["mean"] = w_df.mean(axis=1)
    print(f"\n=== Final V8 Active Pillars ({len(active_pillars)} / {len(pool)}) ===")
    print(w_df.sort_values("mean", ascending=False).round(4).to_string())

    v8_cfg = {
        "winner_label": best_lbl,
        "beat_v7_gate": bool(beat_v7),
        "pillars": pool,
        "active_pillars": active_pillars,
        "active_tree_fallback": active_fb,
        "max_weight_per_active_pillar": {n: max_w[n] for n in active_pillars},
        "n_groups": ng,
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
        "v7_ref_5f": v7_5f,
        "group_weights": gw_dict,
        "school_fallback_weights": fb_dict,
    }
    with open(WORK_DIR / "ensemble_config_v8.json", "w", encoding="utf-8") as f:
        json.dump(v8_cfg, f, indent=2)
    np.save(WORK_DIR / "oof_ensemble_v8.npy", np.concatenate(best_res["oofs"]).astype(np.float32))
    print(f"\n[SAVED] {WORK_DIR / 'ensemble_config_v8.json'}")


if __name__ == "__main__":
    main()
