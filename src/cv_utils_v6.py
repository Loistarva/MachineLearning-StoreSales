"""
Shared 5-Fold Rolling-Origin CV Utilities, Canonical Key Alignment & OOF Caching (V6)
"""

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.validation import compute_rmsle

WORK_DIR = Path("work_v6")
OOF_DIR = WORK_DIR / "oof"
TEST_DIR = WORK_DIR / "test"
OOF_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)

FOLDS: List[Tuple[str, str]] = [
    ("2017-07-31", "2017-08-15"),
    ("2017-07-15", "2017-07-30"),
    ("2017-06-29", "2017-07-14"),
    ("2017-06-13", "2017-06-28"),
    ("2017-05-28", "2017-06-12"),
]

# Winning pruned feature set from 5-Fold Ablation (A1 gate)
G_CORE_V4: List[str] = [
    "store_nbr", "family", "onpromotion", "city", "state", "type", "cluster",
    "year", "month", "day", "dayofweek", "dayofyear", "is_weekend", "is_month_start", "is_month_end",
    "fourier_sin_7_1", "fourier_cos_7_1", "fourier_sin_7_2", "fourier_cos_7_2", "fourier_sin_7_3", "fourier_cos_7_3",
    "fourier_sin_30_1", "fourier_cos_30_1", "fourier_sin_30_2", "fourier_cos_30_2",
    "fourier_sin_365_1", "fourier_cos_365_1", "fourier_sin_365_2", "fourier_cos_365_2",
    "fourier_sin_365_3", "fourier_cos_365_3", "fourier_sin_365_4", "fourier_cos_365_4",
    "fourier_sin_365_5", "fourier_cos_365_5",
    "is_payday", "days_to_next_payday", "days_since_last_payday",
    "is_payday_minus_1", "is_payday_plus_1", "is_payday_plus_2", "is_payday_window",
    "earthquake_decay", "is_earthquake_window",
    "oil_price", "oil_rolling_mean_7", "oil_rolling_mean_30", "oil_rolling_std_30", "oil_diff_30", "oil_lag_16",
    "is_true_nat_holiday", "is_regional_holiday", "is_local_holiday", "is_work_day", "is_additional_holiday",
    "is_true_holiday", "days_to_next_nat_holiday", "days_since_last_nat_holiday", "is_nat_holiday_eve",
    "is_sierra_school",
    "log1p_promo", "has_promo", "promo_lag_1", "promo_lag_7", "promo_lag_14", "promo_lag_16",
    "promo_lead_1", "promo_lead_2",
    "promo_rolling_mean_7", "promo_rolling_mean_14", "promo_rolling_mean_28", "promo_ratio",
    "promo_dow_mean_4", "promo_dow_ratio", "promo_family_sum", "promo_store_sum", "promo_family_share",
    "yoy_lag_364", "yoy_lag_357", "yoy_lag_371", "yoy_window_15", "yoy_dow_mean_3",
    "lag_h_0", "lag_h_1", "lag_h_2", "lag_h_7", "lag_h_14",
    "same_dow_lag_1", "same_dow_lag_2", "same_dow_lag_3", "same_dow_lag_4",
    "orig_ewm_03", "orig_ewm_015", "orig_ewm_005",
    "orig_rmean_7", "orig_rmean_14", "orig_rmean_28", "orig_rmean_56", "orig_rmean_112",
    "orig_rmedian_14", "orig_rmedian_28", "orig_rstd_7", "orig_rstd_28", "orig_rmin_28", "orig_rmax_28",
    "orig_zero_ratio_7", "orig_zero_ratio_28", "orig_zero_ratio_56", "orig_days_since_pos",
    "orig_dow_mean_4", "orig_dow_mean_8", "orig_dow_median_4", "orig_dow_std_4", "orig_dow_ewm_4",
    "yoy_growth_28", "yoy_adjusted_anchor",
    "fam_orig_ewm", "fam_orig_dow", "st_orig_ewm", "st_orig_dow", "tr_orig_ewm", "tr_orig_dow",
    "sf_orig_dow", "trend_ewm_ratio", "trend_7_28", "trend_28_112", "dow_vs_mean28",
    "series_vs_fam_dow", "series_vs_sf_dow",
]


def exp_decay(dates: pd.Series, halflife_days: float) -> np.ndarray:
    d_ago = (dates.max() - dates).dt.days.to_numpy(dtype=np.float32)
    return np.exp(-np.log(2.0) * d_ago / float(halflife_days))


def ensure_canonical_fold_keys(data_dir: str = "data") -> List[pd.DataFrame]:
    """Builds and caches canonical sorted validation keys for Folds 1..5."""
    all_exist = all((OOF_DIR / f"keys_f{fi}.pkl").exists() for fi in range(1, 6))
    if all_exist:
        return [pd.read_pickle(OOF_DIR / f"keys_f{fi}.pkl") for fi in range(1, 6)]

    raw_train = pd.read_csv(Path(data_dir) / "train.csv", parse_dates=["date"])
    keys_list = []
    for fi, (vs, ve) in enumerate(FOLDS, 1):
        sub = raw_train[(raw_train["date"] >= vs) & (raw_train["date"] <= ve)][
            ["date", "store_nbr", "family", "sales"]
        ].copy()
        sub["store_nbr"] = sub["store_nbr"].astype(np.int32)
        sub["family"] = sub["family"].astype(str)
        sub["sales"] = sub["sales"].astype(np.float32)
        sub["log_sales"] = np.log1p(sub["sales"]).astype(np.float32)
        sub = sub.sort_values(["date", "store_nbr", "family"]).reset_index(drop=True)
        assert len(sub) == 28512, f"Fold {fi} expected 28512 rows, got {len(sub)}"
        sub.to_pickle(OOF_DIR / f"keys_f{fi}.pkl")
        keys_list.append(sub)
    return keys_list


def is_pillar_cached(pillar_name: str) -> bool:
    return all((OOF_DIR / f"{pillar_name}_f{fi}.npy").exists() for fi in range(1, 6))


def align_and_save_oof(
    pillar_name: str,
    fold_idx: int,
    va_df: pd.DataFrame,
    preds_log: np.ndarray,
    keys_df: pd.DataFrame,
) -> float:
    """Aligns predictions to canonical fold keys, asserts integrity, saves .npy, returns RMSLE."""
    tmp = pd.DataFrame({
        "date": pd.to_datetime(va_df["date"]).to_numpy(),
        "store_nbr": va_df["store_nbr"].astype(np.int32).to_numpy(),
        "family": va_df["family"].astype(str).to_numpy(),
        "pred": np.clip(preds_log.astype(np.float64), 0.0, None),
    })
    merged = keys_df[["date", "store_nbr", "family", "sales"]].merge(
        tmp, on=["date", "store_nbr", "family"], how="left"
    )
    assert merged["pred"].isna().sum() == 0, f"NaNs in alignment for {pillar_name} fold {fold_idx}!"
    arr = merged["pred"].to_numpy(dtype=np.float32)
    assert len(arr) == 28512 and np.isfinite(arr).all()
    np.save(OOF_DIR / f"{pillar_name}_f{fold_idx}.npy", arr)
    return compute_rmsle(merged["sales"].to_numpy(), np.expm1(arr.astype(np.float64)))


def log_pillar_summary(pillar_name: str, keys_list: List[pd.DataFrame], elapsed_s: float) -> Dict:
    scores = []
    for fi, kdf in enumerate(keys_list, 1):
        arr = np.load(OOF_DIR / f"{pillar_name}_f{fi}.npy").astype(np.float64)
        scores.append(compute_rmsle(kdf["sales"].to_numpy(), np.expm1(arr)))
    f1 = scores[0]
    m3 = float(np.mean(scores[:3]))
    m5 = float(np.mean(scores))
    s5 = float(np.std(scores))
    print(
        f"[PILLAR {pillar_name:<26s}] F1={f1:.5f} | 3F={m3:.5f} | 5F={m5:.5f} +/- {s5:.5f} | folds={[round(x,5) for x in scores]} ({elapsed_s:.1f}s)",
        flush=True,
    )
    summary_path = WORK_DIR / "pillar_cv_summary.json"
    summary = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    summary[pillar_name] = {
        "fold1": f1, "mean_3f": m3, "mean_5f": m5, "std_5f": s5,
        "folds": scores, "time_s": round(elapsed_s, 1),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary[pillar_name]


def patch_boundary_promo_leads(va_df: pd.DataFrame, panel: Dict, val_end: str) -> pd.DataFrame:
    """Patches promo_lead_1 / promo_lead_2 / promo_lead_sum_3 on last 2 days of val window."""
    ve_dt = pd.Timestamp(val_end)
    ve_m1 = ve_dt - pd.Timedelta(days=1)
    m1 = va_df["date"] == ve_dt
    m2 = va_df["date"] == ve_m1
    if not (m1.any() or m2.any()):
        return va_df
    va = va_df.copy()
    p_mat = panel["promo_mat"]
    all_d = p_mat.index
    key_df = pd.MultiIndex.from_product(
        [panel["unique_stores"], panel["unique_families"]], names=["store_nbr", "family"]
    ).to_frame(index=False)

    if m1.any():
        idx_l6 = all_d.get_loc(ve_dt) - 6
        idx_l5 = all_d.get_loc(ve_dt) - 5
        l6_df = key_df.assign(
            l1=p_mat.iloc[idx_l6].to_numpy(dtype=np.float32),
            l2=p_mat.iloc[idx_l5].to_numpy(dtype=np.float32),
        )
        sub = va.loc[m1, ["store_nbr", "family"]].astype({"store_nbr": int, "family": str}).merge(
            l6_df, on=["store_nbr", "family"], how="left"
        )
        va.loc[m1, "promo_lead_1"] = sub["l1"].to_numpy(dtype=np.float32)
        va.loc[m1, "promo_lead_2"] = sub["l2"].to_numpy(dtype=np.float32)
    if m2.any():
        idx_l5 = all_d.get_loc(ve_m1) - 5
        l5_df = key_df.assign(l2=p_mat.iloc[idx_l5].to_numpy(dtype=np.float32))
        sub = va.loc[m2, ["store_nbr", "family"]].astype({"store_nbr": int, "family": str}).merge(
            l5_df, on=["store_nbr", "family"], how="left"
        )
        va.loc[m2, "promo_lead_2"] = sub["l2"].to_numpy(dtype=np.float32)
    if "promo_lead_sum_3" in va.columns:
        va["promo_lead_sum_3"] = np.log1p(va["onpromotion"] + va["promo_lead_1"] + va["promo_lead_2"]).astype(np.float32)
    return va
