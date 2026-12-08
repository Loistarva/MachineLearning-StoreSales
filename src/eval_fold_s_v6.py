"""
Step 4C: Seasonal August Validation Check — Fold S (2016-08-16 to 2016-08-31)
============================================================================
Tests 4 core V6 archetypes (P01_h16, P02_3WPool, P04_Fam_h16, P14b_Glob_Rec) + blend
on the exact same late-August seasonal dates 1 year prior (2016-08-16..2016-08-31),
evaluating strictly open stores (excluding Store 18, Store 25 closures, Store 52 pre-open).
"""

import gc
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.cv_utils_v6 import G_CORE_V4, WORK_DIR, patch_boundary_promo_leads
from src.features_v4 import (
    build_base_panel_v4,
    build_clean_train_mask,
    extract_eval_exact_horizon,
    extract_horizon_features_v4,
)
from src.train_cv_lgb_pillars_v6 import fit_predict_lgb_fam_hurdle, fit_predict_lgb_global_hurdle
from src.train_cv_v6_boost_trees import fit_lgb_global_rec_models, run_honest_recursive_rollout
from src.validation import compute_rmsle


def main():
    vs, ve = "2016-08-16", "2016-08-31"
    vs_dt, ve_dt = pd.Timestamp(vs), pd.Timestamp(ve)
    panel = build_base_panel_v4("data", promo_mode="raw")
    cc = panel["cat_cols"]

    # Ground truth on Fold S (strictly open stores during 2016-08-16..31)
    df_g = panel["df_grid"]
    eval_base = df_g[(df_g["date"] >= vs_dt) & (df_g["date"] <= ve_dt)].copy()
    # Open store mask: is_store_open_day == 1 (excludes Store 18 closed 2016-08-15..12-02, Store 25 closed 2016-08-22..10-26, Store 52 pre-open)
    eval_keys = eval_base[["date", "store_nbr", "family", "city", "sales", "is_store_open_day"]].copy()
    eval_keys["store_nbr"] = eval_keys["store_nbr"].astype(int)
    eval_keys["family"] = eval_keys["family"].astype(str)
    eval_keys["city"] = eval_keys["city"].astype(str)
    eval_keys = eval_keys.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
    open_mask = eval_keys["is_store_open_day"].to_numpy() == 1
    y_open = eval_keys.loc[open_mask, "sales"].to_numpy(dtype=np.float64)

    def _align(va_df: pd.DataFrame, preds: np.ndarray) -> np.ndarray:
        tmp = pd.DataFrame({
            "date": pd.to_datetime(va_df["date"]).to_numpy(),
            "store_nbr": va_df["store_nbr"].astype(int).to_numpy(),
            "family": va_df["family"].astype(str).to_numpy(),
            "pred": np.clip(preds.astype(np.float64), 0.0, None),
        })
        m = eval_keys[["date", "store_nbr", "family"]].merge(tmp, on=["date", "store_nbr", "family"], how="left")
        assert m["pred"].isna().sum() == 0
        return m["pred"].to_numpy(dtype=np.float64)

    preds = {}

    # 1. P01_h16 & P04_Fam_h16
    tr_h16, _, _, _ = extract_horizon_features_v4(panel, horizon=16, start_date="2014-05-01", end_date=ve, val_end_date=ve)
    cm16 = build_clean_train_mask(tr_h16)
    tr_f = tr_h16.iloc[(tr_h16["date"] < vs_dt).to_numpy() & cm16]
    va_f = patch_boundary_promo_leads(tr_h16[(tr_h16["date"] >= vs_dt) & (tr_h16["date"] <= ve_dt)], panel, ve)
    preds["P01_h16"] = _align(va_f, fit_predict_lgb_global_hurdle(tr_f, va_f, G_CORE_V4, cc, 180.0, [42, 1042], 600, 1200, 0.04, 0.03))
    preds["P04_Fam_h16"] = _align(va_f, fit_predict_lgb_fam_hurdle(tr_f, va_f, G_CORE_V4, cc, 200.0, [303], 360, 620))
    del tr_h16, tr_f, va_f
    gc.collect()

    # 2. P02_3WPool
    fc_h = list(G_CORE_V4) + ["horizon"]
    keep_cols = list(dict.fromkeys(fc_h + ["date", "sales", "log_sales"]))
    va_ex, _ = extract_eval_exact_horizon(panel, vs, ve, val_end_date=ve)
    va_ex["d_off"] = (va_ex["date"] - vs_dt).dt.days + 1
    va_p_parts, pr_p_parts = [], []
    for train_hs, eval_ds, use_stride2 in [([1, 3, 5, 7], list(range(1, 8)), True), ([8, 10, 12, 14], list(range(8, 15)), True), ([15, 16], [15, 16], False)]:
        parts = []
        for hv in train_hs:
            th, _, _, _ = extract_horizon_features_v4(panel, horizon=hv, start_date="2014-05-01", end_date="2016-08-15", val_end_date="2016-08-15")
            cm = build_clean_train_mask(th)
            if use_stride2:
                d_ord = (th["date"] - pd.Timestamp("2013-01-01")).dt.days.to_numpy()
                cm &= ((d_ord + hv) % 2 == 0)
            parts.append(th.iloc[cm][keep_cols])
            del th
        tr_p = pd.concat(parts, ignore_index=True)
        del parts
        vs_sub = va_ex[va_ex["d_off"].isin(eval_ds)]
        pr_p_parts.append(fit_predict_lgb_global_hurdle(tr_p, vs_sub, fc_h, cc, 170.0, [101], 340, 680, 0.06, 0.045))
        va_p_parts.append(vs_sub[["date", "store_nbr", "family"]])
        del tr_p
        gc.collect()
    preds["P02_3WPool"] = _align(pd.concat(va_p_parts, ignore_index=True), np.concatenate(pr_p_parts))

    # 3. P14b_Glob_Rec
    tr_h1, _, _, _ = extract_horizon_features_v4(panel, horizon=1, start_date="2014-05-01", end_date="2016-08-15", val_end_date="2016-08-15")
    cm1 = build_clean_train_mask(tr_h1)
    pred_fn = fit_lgb_global_rec_models(tr_h1.iloc[cm1], G_CORE_V4, cc, 200.0, [909, 1909])
    p_rec, va_rec_k = run_honest_recursive_rollout(panel, vs, ve, G_CORE_V4, pred_fn)
    preds["P14b_Glob_Rec"] = _align(va_rec_k, p_rec)
    del tr_h1, pred_fn
    gc.collect()

    preds["Core_Blend_4"] = 0.25 * (preds["P01_h16"] + preds["P02_3WPool"] + preds["P04_Fam_h16"] + preds["P14b_Glob_Rec"])

    ek_open = eval_keys.loc[open_mask].reset_index(drop=True)
    m_sch = (ek_open["family"] == "SCHOOL AND OFFICE SUPPLIES").to_numpy()
    m_amb = ((ek_open["city"] == "Ambato") & (ek_open["date"] == pd.Timestamp("2016-08-24"))).to_numpy()
    m_pay = (ek_open["date"] == pd.Timestamp("2016-08-31")).to_numpy()

    out = {"window": f"{vs}..{ve}", "n_open_rows": int(open_mask.sum()), "n_closed_excluded": int((~open_mask).sum()), "models": {}}
    print("\n" + "=" * 95)
    print(f"SEASONAL VALIDATION FOLD S ({vs}..{ve}, open_rows={open_mask.sum()}, excluded={int((~open_mask).sum())})")
    print("=" * 95)
    for name, arr in preds.items():
        po = np.expm1(arr[open_mask])
        r_all = compute_rmsle(y_open, po)
        r_sch = compute_rmsle(y_open[m_sch], po[m_sch])
        r_amb = compute_rmsle(y_open[m_amb], po[m_amb])
        r_pay = compute_rmsle(y_open[m_pay], po[m_pay])
        out["models"][name] = {"overall": r_all, "school": r_sch, "ambato_aug24": r_amb, "payday_aug31": r_pay}
        print(f"  {name:<16s} | Overall={r_all:.5f} | School={r_sch:.5f} | AmbatoAug24={r_amb:.5f} | PaydayAug31={r_pay:.5f}")

    with open(WORK_DIR / "fold_s_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[SAVED] {WORK_DIR / 'fold_s_results.json'}")


if __name__ == "__main__":
    main()
