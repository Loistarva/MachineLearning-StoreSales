"""
V7 Polish Step 1: Full-Data Non-Tree Diversity (P12, P13) + +2 Extra Seeds for P14b
====================================================================================
Uses promo_mode='test_fix' up to 2017-08-15 cleanly and reuses all cached V6 artifacts:
  1. P12_Ridge_MH_Interact_15     (CPU, ~50s)
  2. P14b_LGB_Glob_Rec_14 +2 seeds  (seeds 1024, 2025 -> 5-seed bag, ~3.5m)
  3. P13_DL_Seq2Seq_MultiOut_16   (PyTorch 16-thread CPU/GPU if available, ~10m)
"""

import gc
import shutil
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(16)

from src.cv_utils_v6 import G_CORE_V4, TEST_DIR
from src.features_v4 import build_base_panel_v4, build_clean_train_mask, extract_horizon_features_v4
from src.train_cv_stat_dl_pillars_v6 import (
    Seq2SeqTCNDLinear,
    compute_dlinear_skip_batch,
    fit_predict_ridge_family,
    prepare_sequence_tensors,
)
from src.train_cv_v6_boost_trees import fit_lgb_global_rec_models, run_honest_recursive_rollout
from src.train_full_v6_grandmaster import align_and_save_test


def train_predict_seq2seq_full(seq_data: dict, seeds: list, batch_size: int = 4096, n_epochs: int = 10) -> tuple:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [P13 Seq2Seq] Training on device={device} (threads={torch.get_num_threads()}, batch_size={batch_size}, seeds={seeds})...", flush=True)

    all_dates = seq_data["all_dates"]
    vs_dt = pd.Timestamp("2017-08-16")
    vs_idx = int(np.searchsorted(all_dates.to_numpy(), np.datetime64(vs_dt)))
    orig_val_idx = vs_idx - 1

    start_train_idx = int(np.searchsorted(all_dates.to_numpy(), np.datetime64(pd.Timestamp("2015-06-01"))))
    valid_origs = np.arange(start_train_idx, vs_idx - 16, 2, dtype=np.int64)
    n_series = seq_data["n_series"]

    og, sg = np.meshgrid(valid_origs, np.arange(n_series, dtype=np.int64), indexing="ij")
    og_flat = og.reshape(-1)
    sg_flat = sg.reshape(-1)
    is_open_orig = seq_data["mat_is_open"][og_flat, sg_flat] > 0.5
    og_flat = og_flat[is_open_orig]
    sg_flat = sg_flat[is_open_orig]

    days_ago = (orig_val_idx - og_flat).astype(np.float32)
    w_samples = np.exp(-np.log(2.0) * days_ago / 120.0)
    w_samples = (w_samples / np.mean(w_samples)).astype(np.float32)

    off56 = torch.arange(-55, 1, dtype=torch.long)
    off16 = torch.arange(1, 17, dtype=torch.long)

    past_t = seq_data["past"]
    fut_t = seq_data["fut"]
    cat_t = seq_data["series_cats"]
    y_mat = torch.from_numpy(seq_data["mat_log_raw"])
    open_mat = torch.from_numpy(seq_data["mat_is_open"])

    skips_tr = compute_dlinear_skip_batch(seq_data["mat_log_clean"], og_flat, sg_flat)
    val_origs = np.full(n_series, orig_val_idx, dtype=np.int64)
    val_sers = np.arange(n_series, dtype=np.int64)
    skips_va = compute_dlinear_skip_batch(seq_data["mat_log_clean"], val_origs, val_sers).to(device)

    va_cat = cat_t[val_sers].to(device)
    va_past = past_t[torch.from_numpy(val_origs)[:, None] + off56[None, :], torch.from_numpy(val_sers)[:, None]].to(device)
    va_fut = fut_t[torch.from_numpy(val_origs)[:, None] + off16[None, :], torch.from_numpy(val_sers)[:, None]].to(device)

    N = len(og_flat)
    seed_preds = []
    for sd in seeds:
        ts = time.time()
        torch.manual_seed(sd)
        np.random.seed(sd)
        mdl = Seq2SeqTCNDLinear(seq_data["cat_dims"], c_past=6, c_fut=10, hidden=128).to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_epochs)

        for ep in range(n_epochs):
            mdl.train()
            perm = np.random.permutation(N)
            for start in range(0, N, batch_size):
                idx = perm[start:start + batch_size]
                ob = torch.from_numpy(og_flat[idx])
                sb = torch.from_numpy(sg_flat[idx])
                xb_cat = cat_t[sb].to(device)
                xb_past = past_t[ob[:, None] + off56[None, :], sb[:, None]].to(device)
                xb_fut = fut_t[ob[:, None] + off16[None, :], sb[:, None]].to(device)
                xb_skip = skips_tr[idx].to(device)
                yb = y_mat[ob[:, None] + off16[None, :], sb[:, None]].to(device)
                mb = open_mat[ob[:, None] + off16[None, :], sb[:, None]].to(device)
                wb = torch.from_numpy(w_samples[idx]).to(device)[:, None] * mb

                opt.zero_grad()
                pred = mdl(xb_cat, xb_past, xb_fut, xb_skip)
                loss = torch.sum(wb * (pred - yb) ** 2) / (torch.sum(wb) + 1e-6)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
            sched.step()

        mdl.eval()
        with torch.no_grad():
            p_va = mdl(va_cat, va_past, va_fut, skips_va).cpu().numpy().astype(np.float64)
        seed_preds.append(np.clip(p_va, 0.0, None))
        print(f"    Seed {sd} done in {time.time() - ts:.1f}s (mean_log={p_va.mean():.4f})", flush=True)

    pred_mat = np.mean(seed_preds, axis=0)
    val_dates = pd.date_range("2017-08-16", "2017-08-31")
    te_keys = pd.DataFrame({
        "date": np.tile(val_dates.to_numpy(), n_series),
        "store_nbr": np.repeat(seq_data["series_stores"], 16),
        "family": np.repeat(seq_data["series_fams"], 16),
    })
    return te_keys, pred_mat.reshape(-1)


def main():
    t_start = time.time()
    raw_test = pd.read_csv("data/test.csv", parse_dates=["date"]).sort_values("id").reset_index(drop=True)
    raw_test["store_nbr"] = raw_test["store_nbr"].astype(np.int32)
    raw_test["family"] = raw_test["family"].astype(str)
    test_keys = raw_test[["id", "date", "store_nbr", "family"]].copy()
    assert len(test_keys) == 28512

    need_p12 = not (TEST_DIR / "P12_Ridge_MH_Interact_15.npy").exists()
    need_p14b_5s = not (TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy").exists()
    need_p13 = not (TEST_DIR / "P13_DL_Seq2Seq_MultiOut_16.npy").exists()

    if not (need_p12 or need_p14b_5s or need_p13):
        print("[SKIP] All V7 Polish test arrays already cached.")
        return

    panel_tf = build_base_panel_v4("data", promo_mode="test_fix")
    cc = panel_tf["cat_cols"]

    # 1. P12_Ridge_MH_Interact_15 (~50s)
    if need_p12:
        t0 = time.time()
        print("\n>>> [V7-1] Running full-data P12_Ridge_MH_Interact_15 (test_fix)...", flush=True)
        te_parts, pr_parts = [], []
        for h_val, d_list in [(7, list(range(1, 8))), (14, list(range(8, 15))), (16, [15, 16])]:
            tr_15, te_15, _, _ = extract_horizon_features_v4(
                panel_tf, horizon=h_val, start_date="2015-01-01", end_date="2017-08-31",
                val_end_date="2017-08-31", drop_store52_dummy=False,
            )
            tr_15 = tr_15.iloc[build_clean_train_mask(tr_15)]
            dts = [pd.Timestamp("2017-08-16") + pd.Timedelta(days=d - 1) for d in d_list]
            te_sub = te_15[te_15["date"].isin(dts)]
            p = fit_predict_ridge_family(tr_15, te_sub)
            te_parts.append(te_sub[["date", "store_nbr", "family"]])
            pr_parts.append(p)
            del tr_15, te_15
            gc.collect()
        align_and_save_test("P12_Ridge_MH_Interact_15", pd.concat(te_parts, ignore_index=True), np.concatenate(pr_parts), test_keys)
        print(f"  P12 done in {time.time() - t0:.1f}s", flush=True)

    # 2. P14b_LGB_Glob_Rec_14 +2 Extra Seeds [1024, 2025] -> 5-seed bag (~3.5m)
    if need_p14b_5s:
        t0 = time.time()
        print("\n>>> [V7-2] Running P14b_LGB_Glob_Rec_14 +2 extra seeds [1024, 2025]...", flush=True)
        v6_bak = TEST_DIR / "P14b_LGB_Glob_Rec_14_3seed_v6.npy"
        p14b_main = TEST_DIR / "P14b_LGB_Glob_Rec_14.npy"
        if not v6_bak.exists():
            assert p14b_main.exists(), "Missing V6 P14b_LGB_Glob_Rec_14.npy!"
            shutil.copy2(p14b_main, v6_bak)
        p_3s = np.load(v6_bak).astype(np.float64)

        tr_h1, _, _, _ = extract_horizon_features_v4(
            panel_tf, horizon=1, start_date="2014-05-01", end_date="2017-08-15", val_end_date="2017-08-15"
        )
        tr_h1 = tr_h1.iloc[build_clean_train_mask(tr_h1)]
        pred_fn = fit_lgb_global_rec_models(tr_h1, G_CORE_V4, cc, 200.0, [1024, 2025])
        p_rec2, te_keys = run_honest_recursive_rollout(panel_tf, "2017-08-16", "2017-08-31", G_CORE_V4, pred_fn)
        del tr_h1, pred_fn
        gc.collect()

        p_2s = align_and_save_test("P14b_LGB_Glob_Rec_14_extra2s", te_keys, p_rec2, test_keys).astype(np.float64)
        p_5s = ((3.0 * p_3s + 2.0 * p_2s) / 5.0).astype(np.float32)
        np.save(TEST_DIR / "P14b_LGB_Glob_Rec_14_5seed.npy", p_5s)
        np.save(p14b_main, p_5s)
        corr = float(np.corrcoef(p_3s, p_5s.astype(np.float64))[0, 1])
        mad = float(np.mean(np.abs(p_3s - p_5s.astype(np.float64))))
        print(
            f"[5-SEED BAG] P14b 3-seed vs 5-seed: corr={corr:.6f} | mean|diff|={mad:.5f} | "
            f"sum_sales={np.expm1(p_5s.astype(np.float64)).sum():,.0f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    # 3. P13_DL_Seq2Seq_MultiOut_16 (~10m)
    if need_p13:
        t0 = time.time()
        print("\n>>> [V7-3] Running full-data P13_DL_Seq2Seq_MultiOut_16 (test_fix)...", flush=True)
        seq_data = prepare_sequence_tensors(panel_tf)
        te_keys, p_vec = train_predict_seq2seq_full(seq_data, seeds=[42, 2026], batch_size=4096, n_epochs=10)
        align_and_save_test("P13_DL_Seq2Seq_MultiOut_16", te_keys, p_vec, test_keys)
        del seq_data
        gc.collect()
        print(f"  P13 done in {time.time() - t0:.1f}s", flush=True)

    print(f"\n[DONE V7 STEP 1] Total elapsed: {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
