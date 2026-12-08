"""
Step 6A: Forensic Submission Sanity Audit (V6 vs V5 vs V3)
=============================================================
Validates schema, row count, ID alignment, NaNs/Infs, 2017-08-16 broadcast fix,
2017-08-17/29 promo dropout fixes, 2017-08-30/31 real Aki mega-promo preservation,
payday/closures/Store 52/SCHOOL trajectory, and saves structured audit summary.
"""

import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from src.cv_utils_v6 import WORK_DIR


def main():
    target_path = sys.argv[1] if len(sys.argv) > 1 else "submissions/submission.csv"
    is_custom = len(sys.argv) > 1
    tl = target_path.lower()
    lbl = "V12" if "v12" in tl else ("V11" if "v11" in tl else ("V10" if "v10" in tl else ("V9" if "v9" in tl else ("V8" if "v8" in tl else ("V7" if "v7" in tl else "V6")))))

    sample = pd.read_csv("data/sample_submission.csv")
    v6 = pd.read_csv(target_path)
    v6_gm = pd.read_csv("submissions/submission_v6_grandmaster.csv")
    v5 = pd.read_csv("submissions/submission_v5_hurdle.csv")
    v3 = pd.read_csv("submissions/submission_v3_hurdle.csv")

    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"])
    raw_train = pd.read_csv("data/train.csv", parse_dates=["date"])
    raw_stores = pd.read_csv("data/stores.csv")

    # 1. Strict schema & integrity assertions
    assert list(v6.columns) == ["id", "sales"], f"Bad columns: {list(v6.columns)}"
    assert v6.shape == (28512, 2), f"Bad shape: {v6.shape}"
    assert (v6["id"].to_numpy() == sample["id"].to_numpy()).all(), "ID mismatch vs sample_submission!"
    assert np.isfinite(v6["sales"].to_numpy()).all(), f"NaN or Inf found in {lbl}!"
    assert (v6["sales"].to_numpy() >= 0.0).all(), f"Negative predictions found in {lbl}!"
    if not is_custom:
        v6_fin = pd.read_csv("submissions/submission_final.csv")
        assert np.allclose(v6["sales"], v6_fin["sales"]) and np.allclose(v6["sales"], v6_gm["sales"]), "Exported files differ!"
        print("[OK] Schema, exact ID match (28,512 rows), finite >= 0, identical 3 export files PASSED!")
    else:
        print(f"[OK] {target_path}: Schema, exact ID match (28,512 rows), finite >= 0 PASSED!")
        c_v6 = float(np.corrcoef(np.log1p(v6["sales"]), np.log1p(v6_gm["sales"]))[0, 1])
        mad_v6 = float(np.mean(np.abs(np.log1p(v6["sales"]) - np.log1p(v6_gm["sales"]))))
        print(f"  vs V6 Grandmaster: log1p corr={c_v6:.6f} | mean|diff log1p|={mad_v6:.5f} | sum_v7={v6['sales'].sum():,.2f} vs sum_v6={v6_gm['sales'].sum():,.2f}")

    # Merge test metadata
    df = raw_test.merge(raw_stores, on="store_nbr", how="left")
    df = df.merge(v6.rename(columns={"sales": "v6"}), on="id", how="left")
    df = df.merge(v5.rename(columns={"sales": "v5"}), on="id", how="left")
    df = df.merge(v3.rename(columns={"sales": "v3"}), on="id", how="left")
    df = df.sort_values("id").reset_index(drop=True)

    # 2. Global distribution comparison
    print("\n=== Global Distribution: V6 vs V5 vs V3 ===")
    stats = {}
    for col in ["v6", "v5", "v3"]:
        s = df[col].to_numpy(dtype=np.float64)
        stats[col] = {
            "sum": float(s.sum()), "mean": float(s.mean()), "median": float(np.median(s)),
            "p95": float(np.percentile(s, 95)), "p99": float(np.percentile(s, 99)),
            "max": float(s.max()), "zeros": int((s <= 1e-6).sum()),
        }
        print(
            f"  {col.upper()}: sum={s.sum():,.1f} | mean={s.mean():.2f} | med={np.median(s):.2f} | "
            f"p95={np.percentile(s,95):.1f} | p99={np.percentile(s,99):.1f} | max={s.max():.1f} | zeros={stats[col]['zeros']}"
        )

    l6, l5, l3 = np.log1p(df["v6"]), np.log1p(df["v5"]), np.log1p(df["v3"])
    print(f"  log1p corr: corr(V6,V5)={np.corrcoef(l6,l5)[0,1]:.5f} | corr(V6,V3)={np.corrcoef(l6,l3)[0,1]:.5f}")

    df["abs_log_diff_v6_v5"] = np.abs(l6 - l5)
    print("\n=== Top 10 Largest |log1p(V6) - log1p(V5)| Rows ===")
    top10 = df.sort_values("abs_log_diff_v6_v5", ascending=False).head(10)
    print(top10[["date", "store_nbr", "family", "onpromotion", "v3", "v5", "v6", "abs_log_diff_v6_v5"]].to_string(index=False))

    # 3. 2017-08-16 Broadcast Fix Check
    print("\n=== 2017-08-16 Broadcast Dump Rescue Check ===")
    aug16 = df[df["date"] == "2017-08-16"]
    aug23 = df[df["date"] == "2017-08-23"]
    tr_aug9 = raw_train[raw_train["date"] == "2017-08-09"]

    s32_prod_16 = aug16[(aug16["store_nbr"] == 32) & (aug16["family"] == "PRODUCE")][["v3", "v5", "v6"]].iloc[0]
    s32_prod_23 = aug23[(aug23["store_nbr"] == 32) & (aug23["family"] == "PRODUCE")]["v6"].iloc[0]
    s32_prod_09 = tr_aug9[(tr_aug9["store_nbr"] == 32) & (tr_aug9["family"] == "PRODUCE")]["sales"].iloc[0]
    print(
        f"  Store 32 PRODUCE (Wed): Aug9_act={s32_prod_09:.1f} | Aug16_V3={s32_prod_16['v3']:.1f} | "
        f"Aug16_V5={s32_prod_16['v5']:.1f} | Aug16_V6={s32_prod_16['v6']:.1f} | Aug23_V6={s32_prod_23:.1f}"
    )

    tr_1y = raw_train[(raw_train["date"] >= "2016-08-16") & (raw_train["family"] == "LAWN AND GARDEN")].groupby("store_nbr")["sales"].sum()
    zero_lg_stores = tr_1y[tr_1y <= 1e-6].index.tolist()
    lg_aug16 = aug16[(aug16["family"] == "LAWN AND GARDEN") & (aug16["store_nbr"].isin(zero_lg_stores))]
    print(
        f"  14 Zero-History LAWN AND GARDEN Stores on Aug 16 sum: "
        f"V3={lg_aug16['v3'].sum():.1f} | V5={lg_aug16['v5'].sum():.1f} | V6={lg_aug16['v6'].sum():.1f}"
    )

    coast_states = ["Guayas", "Manabi", "El Oro", "Los Rios", "Esmeraldas", "Santa Elena", "Santo Domingo de los Tsachilas"]
    csch_16 = aug16[(aug16["family"] == "SCHOOL AND OFFICE SUPPLIES") & (aug16["state"].isin(coast_states))]
    csch_09 = tr_aug9.merge(raw_stores, on="store_nbr")
    csch_09 = csch_09[(csch_09["family"] == "SCHOOL AND OFFICE SUPPLIES") & (csch_09["state"].isin(coast_states))]
    print(
        f"  Coastal SCHOOL on Aug 16 sum: Aug9_act={csch_09['sales'].sum():.1f} | "
        f"V3={csch_16['v3'].sum():.1f} | V5={csch_16['v5'].sum():.1f} | V6={csch_16['v6'].sum():.1f}"
    )

    ling_16 = aug16[aug16["family"] == "LINGERIE"]
    ling_09 = tr_aug9[tr_aug9["family"] == "LINGERIE"]
    print(
        f"  LINGERIE on Aug 16 sum: Aug9_act={ling_09['sales'].sum():.1f} | "
        f"V3={ling_16['v3'].sum():.1f} | V5={ling_16['v5'].sum():.1f} | V6={ling_16['v6'].sum():.1f}"
    )

    # 4. Dropout Fix Check (2017-08-17 Stores 7,8,24,42 & 2017-08-29 Store 8)
    print("\n=== Promo Dropout Repair Check (test_fix) ===")
    tr_st = raw_train.groupby(["date", "store_nbr"], as_index=False)["sales"].sum()
    te_st = df.groupby(["date", "store_nbr"], as_index=False)[["v5", "v6"]].sum()
    for st, dt_str in [(7, "2017-08-17"), (8, "2017-08-17"), (24, "2017-08-17"), (42, "2017-08-17"), (8, "2017-08-29")]:
        dt = pd.Timestamp(dt_str)
        prev_dt = dt - pd.Timedelta(days=7)
        next_dt = dt + pd.Timedelta(days=7)
        val_cur = te_st[(te_st["store_nbr"] == st) & (te_st["date"] == dt)]["v6"].iloc[0]
        v5_cur = te_st[(te_st["store_nbr"] == st) & (te_st["date"] == dt)]["v5"].iloc[0]
        if prev_dt <= pd.Timestamp("2017-08-15"):
            ref_prev = tr_st[(tr_st["store_nbr"] == st) & (tr_st["date"] == prev_dt)]["sales"].iloc[0]
        else:
            ref_prev = te_st[(te_st["store_nbr"] == st) & (te_st["date"] == prev_dt)]["v6"].iloc[0]
        ref_next = te_st[(te_st["store_nbr"] == st) & (te_st["date"] == next_dt)]["v6"].iloc[0] if next_dt <= pd.Timestamp("2017-08-31") else ref_prev
        ref_avg = 0.5 * (ref_prev + ref_next)
        print(f"  Store {st:2d} {dt_str}: V6={val_cur:,.0f} (V5={v5_cur:,.0f}) | +/-7d_ref={ref_avg:,.0f} | ratio={val_cur/ref_avg:.3f}")

    # 5. Real Aki Mega-Promo Preservation Check
    print("\n=== Real Aki Mega-Promo Preservation Check ===")
    for st, dt_str in [(10, "2017-08-30"), (16, "2017-08-30"), (36, "2017-08-30"), (33, "2017-08-31")]:
        dt = pd.Timestamp(dt_str)
        prev_dt = dt - pd.Timedelta(days=7)
        val_cur = te_st[(te_st["store_nbr"] == st) & (te_st["date"] == dt)]["v6"].iloc[0]
        v5_cur = te_st[(te_st["store_nbr"] == st) & (te_st["date"] == dt)]["v5"].iloc[0]
        ref_prev = te_st[(te_st["store_nbr"] == st) & (te_st["date"] == prev_dt)]["v6"].iloc[0]
        print(f"  Store {st:2d} {dt_str}: V6={val_cur:,.0f} (V5={v5_cur:,.0f}) | -7d_V6={ref_prev:,.0f} | lift={val_cur/ref_prev:.3f}x")

    # 6. Daily totals & key store/family trajectories
    print("\n=== Daily Totals: Train Aug 1-15 vs Test Aug 16-31 ===")
    tr_daily = raw_train[(raw_train["date"] >= "2017-08-01") & (raw_train["date"] <= "2017-08-15")].groupby("date")["sales"].sum()
    te_daily = df.groupby("date")[["v3", "v5", "v6"]].sum()
    print(f"  Train Aug 1-15 mean daily total: {tr_daily.mean():,.0f}")
    print(f"  Test  Aug 16-31 mean daily total: V6={te_daily['v6'].mean():,.0f} (V5={te_daily['v5'].mean():,.0f}, V3={te_daily['v3'].mean():,.0f})")
    print(te_daily.round(0).to_string())

    print("\n=== Store 18, Store 25, Store 52 Total Sales (Jul 31-Aug 15 Actual vs Aug 16-31 Pred) ===")
    for st in [18, 25, 52]:
        act_p = raw_train[(raw_train["date"] >= "2017-07-31") & (raw_train["date"] <= "2017-08-15") & (raw_train["store_nbr"] == st)]["sales"].sum()
        v6_p = df[df["store_nbr"] == st]["v6"].sum()
        v5_p = df[df["store_nbr"] == st]["v5"].sum()
        print(f"  Store {st:2d}: Jul31-Aug15_act={act_p:,.0f} | Aug16-31_V6={v6_p:,.0f} (V5={v5_p:,.0f}) | V6/act={v6_p/act_p:.3f}")

    print("\n=== SCHOOL AND OFFICE SUPPLIES Daily Sum (Aug 1-15 Actual -> Aug 16-31 V6) ===")
    sch_tr = raw_train[(raw_train["date"] >= "2017-08-01") & (raw_train["family"] == "SCHOOL AND OFFICE SUPPLIES")].groupby("date")["sales"].sum()
    sch_te = df[df["family"] == "SCHOOL AND OFFICE SUPPLIES"].groupby("date")[["v5", "v6"]].sum()
    print("  Aug 1-15 mean:", f"{sch_tr.mean():,.1f}/day | Aug 15 actual={sch_tr.iloc[-1]:,.1f}")
    print(sch_te.round(1).to_string())

    audit_summary = {
        "schema_ok": True,
        "global_stats": stats,
        "corr_v6_v5_log": float(np.corrcoef(l6, l5)[0, 1]),
        "corr_v6_v3_log": float(np.corrcoef(l6, l3)[0, 1]),
        "aug16_total_v6": float(te_daily.loc[pd.Timestamp("2017-08-16"), "v6"]),
        "aug16_total_v5": float(te_daily.loc[pd.Timestamp("2017-08-16"), "v5"]),
        "aug16_total_v3": float(te_daily.loc[pd.Timestamp("2017-08-16"), "v3"]),
        "aug31_payday_v6": float(te_daily.loc[pd.Timestamp("2017-08-31"), "v6"]),
    }
    out_json = WORK_DIR / (
        "audit_summary_v12.json" if lbl == "V12" else ("audit_summary_v11.json" if lbl == "V11" else ("audit_summary_v10.json" if lbl == "V10" else ("audit_summary_v9.json" if lbl == "V9" else ("audit_summary_v8.json" if lbl == "V8" else ("audit_summary_v7.json" if lbl == "V7" else "audit_summary_v6.json")))))
    )
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"\n[SAVED] {out_json}")


if __name__ == "__main__":
    main()
