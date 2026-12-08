# V6 Grandmaster Pipeline Experiment Report — Kaggle Store Sales

## 1. Executive Summary

The **V6 Grandmaster Pipeline** achieves the strongest cross-validation and test-integrity results in this repository for **Kaggle: Store Sales - Time Series Forecasting (Corporación Favorita, Ecuador)**, minimizing RMSLE over the 16-day forecast horizon (`2017-08-16` to `2017-08-31`, `28,512` rows).

### Version-over-Version Progression

| Version | Key Architecture & Fixes | Fold 1 (Aug `07-31..08-15`) | 3-Fold Mean | 5-Fold LOFO Mean (+/- Std) | Kaggle LB (Previous Runs) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **V2 Ensemble** | Single `h=16` LGB + XGB + CatBoost + Ridge | — | `0.38276` | — | `0.40266` |
| **V3 Hurdle** | Two-stage Hurdle GBDT, `h=16` | — | `0.37805` | — | `0.39725` |
| **V5 Hurdle** | 4-bucket Multi-Horizon Hurdle (`h=2,4,8,16`) | `0.38040` | `0.37684` | — | *(not submitted)* |
| **V6 Grandmaster** | **8 `2014-05-01+` Diverse Pillars (LGB Global/Fam Recursive + XGB/LGB 3WPool + CB GPU `h=16` + LGB Fam `4BW`/`h=16`), Complete Closure Masking, `M2_Horizon_uniform` LOFO Blend, `test_fix` Promo Repair (`2017-08-16` Broadcast Rescue)** | **`0.37662`** | **`0.37407`** | **`0.37367 +/- 0.00615`** | **Ready for Submission** |

**Key Gains of V6 vs V5**:
- **5-Fold LOFO RMSLE**: **`0.37367 +/- 0.00615`** across `142,560` out-of-fold validation rows (`[0.37662, 0.38222, 0.36337, 0.37357, 0.37258]`).
- **3-Fold Rolling-Origin RMSLE**: **`0.37407`** vs V5 `0.37684` (**`-0.00277`**) and vs V3 `0.37805` (**`-0.00398`**).
- **August Fold 1 RMSLE**: **`0.37662`** vs V5 `0.38040` (**`-0.00378`**), directly translating to stronger peak-August (`2017-08-16..31`) performance.
- **Test Integrity Breakthrough**: Algorithmic detection & repair of the catastrophic **`2017-08-16` test promotion broadcast anomaly** (`30,539 -> 16,225` promos) plus 5 isolated store-day logging dropouts, while preserving all 4 real end-of-month Akí mega-promo events (`2017-08-30`/`31`).

---

## 2. Data Forensics & Root Causes of Prior CV-to-LB Gaps

Deep auditing of `train.csv`, `test.csv`, `holidays_events.csv`, and prior submissions uncovered **four structural failure modes** behind V2/V3's `+0.019` CV-to-LB gap:

### 2.1 `2017-08-16` Test Promotion Broadcast Dump (Critical Test Anomaly)
On **Test Day 1 (`2017-08-16`) ONLY**, `test.csv` exhibits an ERP/catalog promotion broadcast dump across all 54 stores (`total onpromotion = 30,539`, nearly 2x normal Wednesdays `16,117` on Aug 9 and `16,500` on Aug 23):
- `LAWN AND GARDEN`: `onpromotion = 16` in all 54 stores, including **14 stores with zero sales in 365+ days**.
- `SCHOOL AND OFFICE SUPPLIES`: `onpromotion = 14` in all 54 stores (`sum = 734` vs `127` on Aug 9 and `157` on Aug 23), including Coastal Type D/E stores with near-zero August school demand (`V5` hallucinated **`1,443.4`** units on Coastal schools on Aug 16 vs Aug 9 actual **`21.0`**).
- `PRODUCE`: Type C Akí stores (which normally have `1–3` produce promos on Wednesdays) received `212.1` (`Store 32 PRODUCE` jumped to `235.7–240.0` in V5/V3 vs Aug 9 actual `116.0`).

**Algorithmic Detector & Controlled Simulation Proof (`A6_Sim`)**:
- Detector flags days `(date >= 2016-01-01)` where `>= 16` families simultaneously have `>= 50` stores with `onpromotion > 0`. Across all `1,704` days (`2013–2017`), this triggers **exclusively on `2017-08-16`**.
- Each cell on a flagged broadcast day is capped at `min(p_raw, round(0.5 * p(t-7) + 0.5 * p(t+7)))`, restoring `2017-08-16` total promos from `30,539 -> 16,225`.
- **Simulation on ground-truth `2017-08-02`** (`src/exp_ablation_v6.py`, Fold 1 raw LGB Hurdle):
  - Clean `2017-08-02` promotions: **`0.37714`**
  - Injected with `2017-08-16` promo broadcast (unrepaired): **`0.79594` (`+0.41880` catastrophic collapse!)**
  - Repaired via `full_fix` / broadcast cap: **`0.39789` (`-0.39805` RMSLE rescued)**

### 2.2 Isolated Store-Day Promo Dropouts (`test_fix` Policy)
Audit of open-store `onpromotion <= 3` days surrounded by `>= 20` promos in 2016–2017 found **124 isolated single-day logging dropouts** whose real store sales showed **zero drop**: `median sales ratio = 1.0153` (`mean = 1.0606`) vs `+/-7d` same-DOW actuals.
- In GBDT training (`A2`), repairing train dropouts slightly hurt CV (`0.38064` vs `0.38028` raw) because the trees naturally learn invariance to noisy train promo zeros when trained on raw promos.
- In Test (`2017-08-17` Stores `7, 8, 24, 42` and `2017-08-29` Store `8`), **`promo_mode="test_fix"`** keeps 100% raw train promos (`<= 2017-08-15`) matching CV while algorithmically repairing the 5 test dropouts (`0.6 * p(t-7) + 0.4 * p(t-14)`) and the `2017-08-16` broadcast dump.

### 2.3 Preservation of Real End-of-Month Akí Mega-Promos (`2017-08-30` / `08-31`)
`2017-08-30` (Stores `10, 16, 36` with `1,238–1,749` promos) and `2017-08-31` (Store `33` with `1,639` promos) are recurring monthly Akí store-wide promo events verified in training data (not broadcast anomalies). The detector leaves them 100% untouched.

### 2.4 Store Temporary Closures Overlapping Test YoY (`sales_clean`)
**Store 18** (`2016-08-15..2016-12-02`) and **Store 25** (`2016-08-22..2016-10-26`) had multi-month zero-sales renovation closures directly overlapping Test YoY dates (`2017-08-16..31`). Masking ALL full-store zero-sale closure days (plus pre-openings, Jan 1, Dec 25) as `NaN` in `sales_clean` before rolling/EWMA/DOW/YoY calculations eliminated artificial YoY/trend collapse.

---

## 3. Feature & Paradigm Ablation Study (`src/exp_ablation_v6.py`, `src/exp_verify_rec_and_drop.py`)

All ablations were evaluated cleanly on the canonical **5-Fold Rolling-Origin CV** (`142,560` rows across `2017-05-28..2017-08-15`). Strict mutation zero-leakage tests (`train.csv` sales and `transactions.csv` >= `val_start` overwritten with `999999`) passed bit-for-bit (`max_diff = 0.00e+00`) across all 182 features in `src/features_v4.py` and across both recursive engines (`A4_Rec16_Clean` and `P14c_LGB_Fam_Rec_14`).

| Exp ID | Description | Fold 1 (Aug) | 3-Fold Mean | 5-Fold Mean (+/- Std) | Decision |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `A0` | V5 Baseline (`features_v2`, `h=16`, 500/900r) | `0.38426` | `0.38116` | `0.38067 +/- 0.00661` | Baseline |
| `A0_fast` | Fast V5 Baseline (`features_v2`, `h=16`, 240/440r) | `0.38541` | `0.38168` | `0.38132 +/- 0.00636` | Fast ref |
| **`A1`** | **`features_v4` (`G_CORE_V4`, Closure NaN + Clean Holidays + Boundary-Safe Promo Leads, Raw Promo, 240/440r)** | **`0.38155`** | **`0.38026`** | **`0.38028 +/- 0.00663`** | **KEEP (`-0.00386` on F1!)** |
| `A2` | `A1` + `dropout_fix` in GBDT training | `0.38274` | `0.38066` | `0.38064 +/- 0.00609` | PRUNE (raw train better) |
| `A3a` | `A1` + Deseasonalized extras (`anchor_deseas`, etc.) | `0.38311` | `0.38093` | `0.38068 +/- 0.00635` | PRUNE from GBDT core |
| `A3b` | `A1` + Extra zero/quantile hurdle features | `0.38633` | `0.38209` | `0.38120 +/- 0.00652` | PRUNE from GBDT core |
| `A3c` | `A1` + Extra promo diff/share features | `0.38323` | `0.38142` | `0.38097 +/- 0.00580` | PRUNE from GBDT core |
| `A3d` | `A1` + Cross-series Cluster/Type/State-YoY | `0.38195` | `0.38054` | `0.38037 +/- 0.00631` | PRUNE (used in CatBoost/Hybrid) |
| `A3e` | `A1` + Extra Costa school / long weekend flags | `0.38498` | `0.38119` | `0.38101 +/- 0.00639` | PRUNE from GBDT core |
| `A5` | Clean-Launch filtering (pre-Books / pre-Liquor-Sun) | `0.38235` | `0.38093` | `0.38080 +/- 0.00691` | PRUNE |
| `A4_4B` | 4-Bucket Horizons (`h=2,4,8,16`) | `0.38527` | `0.38042` | `0.37908 +/- 0.00698` | Used for diversity |
| `A4_7B` | 7-Bucket Week-Aligned (`h=1,2,4,7,10,14,16`) | `0.38631` | `0.38011` | `0.37866 +/- 0.00722` | Superseded by `3WPool` |
| **`A4_3WPool`** | **3-Week Pooled Exact-Horizon (`[1,3,5,7]`, `[8,10,12,14]`, `[15,16]`)** | **`0.38447`** | **`0.37914`** | **`0.37797 +/- 0.00692`** | **KEEP (`-0.00231` vs `A1`!)** |
| **`A4_Rec16_Clean`** | **Verified Zero-Leakage 1-Step Recursive (`h=1` stepped 16d)** | `0.38805` | `0.38054` | **`0.37900 +/- 0.00758`** | **KEEP (`2014-05-01+` -> #1 pillar!)** |

---

## 4. Complete 20-Pillar 5-Fold CV Results (`work_v6/pillar_cv_summary.json`)

Training 16 core V6 pillars (`P01..P14`) plus 4 `2014-05-01+` upgrades (`P14b, P14c, P15, P11b`) yielded 20 complete 5-Fold pillars (per user directive, unfinished `P11c/P16/P17` and `P18` were skipped cleanly):

| Rank (5F) | Pillar ID | Paradigm / Model | Train Start | Fold 1 (Aug) | Fold 2 | Fold 3 | Fold 4 | Fold 5 | 3-Fold Mean | 5-Fold Mean | Std | Corr Err vs #1 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`P14b_LGB_Glob_Rec_14`** | LGB Global 1-Step Recursive (`h=1`, 2s, `hl=200d`) | `2014-05` | `0.38313` | `0.38439` | **`0.36604`** | **`0.37593`** | **`0.37496`** | **`0.37785`** | **`0.37689`** | `0.00659` | `1.0000` |
| **2** | **`P02_LGB_3WPool_ExactH_14`** | LGB Stride-2 3-Week Pooled Exact-H (`hl=170d`) | `2014-05` | `0.38130` | `0.38572` | `0.36785` | `0.37748` | `0.37641` | `0.37829` | **`0.37775`** | `0.00594` | `0.9831` |
| **3** | **`P09_XGB_GPU_3WPool_14`** | XGBoost CUDA Stride-2 3WPool Exact-H (`hl=160d`) | `2014-05` | `0.38210` | **`0.38523`** | `0.36802` | `0.37764` | `0.37638` | `0.37845` | **`0.37788`** | `0.00585` | `0.9820` |
| 4 | `P14_LGB_Recursive_16` | LGB Global 1-Step Recursive (`hl=150d`) | `2015-01` | `0.38633` | `0.38565` | `0.36691` | `0.37641` | `0.37568` | `0.37963` | `0.37819` | `0.00719` | `0.9949` |
| 5 | `P03_LGB_4BW_Aligned_15` | LGB Week-Aligned 4-Bucket (`h=2,7,14,16`) | `2015-01` | `0.38555` | `0.38611` | `0.36779` | `0.37745` | `0.37613` | `0.37982` | `0.37861` | `0.00677` | `0.9826` |
| **6** | **`P01_LGB_Glob_h16_14`** | LGB Global Single-Horizon (`h=16`, 2s, `hl=180d`) | `2014-05` | **`0.37883`** | `0.38826` | `0.36821` | `0.37842` | `0.38042` | `0.37843` | `0.37883` | `0.00639` | `0.9761` |
| **7** | **`P05_LGB_Fam_4BW_14`** | 33 Per-Family LGB 4-Bucket (`hl=180d`) | `2014-05` | `0.38209` | `0.38665` | `0.36900` | `0.37870` | `0.37887` | `0.37924` | `0.37906` | **`0.00580`** | `0.9673` |
| 8 | `P15_XGB_GPU_h16_14` | XGBoost CUDA Single-Horizon (`h=16`, 2s, `hl=190d`) | `2014-05` | `0.38004` | `0.38882` | `0.36938` | `0.37847` | `0.38103` | `0.37941` | `0.37955` | `0.00621` | `0.9750` |
| **9** | **`P04_LGB_Fam_h16_14`** | 33 Per-Family LGB (`h=16`, `hl=200d`) | `2014-05` | `0.38133` | `0.38801` | `0.36898` | `0.38013` | `0.38001` | `0.37944` | `0.37969` | `0.00611` | `0.9622` |
| **10** | **`P14c_LGB_Fam_Rec_14`** | 33 Per-Family LGB Recursive (`h=1`, `hl=200d`) | `2014-05` | `0.38561` | `0.38625` | `0.36870` | `0.37785` | `0.38078` | `0.38019` | `0.37984` | `0.00638` | `0.9714` |
| 11 | `P08a_LGB_DirectMSE_15` | Non-Hurdle Direct MSE (`h=2,7,14,16`) | `2015-01` | `0.38776` | `0.38761` | `0.36879` | `0.37934` | `0.37861` | `0.38139` | `0.38042` | `0.00700` | `0.9795` |
| 12 | `P07_LGB_Hybrid_Resid_15` | Causal Deseas Anchor + Residual LGB | `2015-01` | `0.39083` | `0.38583` | `0.36950` | `0.38056` | `0.37741` | `0.38205` | `0.38083` | `0.00728` | `0.9752` |
| 13 | `P11_CB_GPU_MH_Hurdle_15` | CatBoost GPU (`store_family`+`fam_dow`, `h=7,14,16`) | `2015-01` | `0.38754` | `0.38754` | `0.36986` | `0.38009` | `0.37930` | `0.38165` | `0.38087` | `0.00653` | `0.9728` |
| 14 | `P10_XGB_GPU_Lossguide_15` | XGBoost CUDA Lossguide Hurdle (`h=7,14,16`) | `2015-01` | `0.39224` | `0.38733` | `0.36933` | `0.37824` | `0.37768` | `0.38296` | `0.38096` | `0.00802` | `0.9795` |
| **15** | **`P11b_CB_GPU_h16_14`** | **CatBoost GPU Depth=8 (`h=16`, `hl=190d`, 2s)** | `2014-05` | `0.38457` | `0.38803` | `0.37017` | `0.38161` | `0.38231` | `0.38092` | `0.38134` | `0.00602` | `0.9660` |
| 16 | `P10b_XGB_GPU_Direct_15` | XGBoost CUDA Lossguide Direct MSE | `2015-01` | `0.39579` | `0.38835` | `0.36876` | `0.37801` | `0.37863` | `0.38430` | `0.38191` | `0.00931` | `0.9769` |
| 17 | `P06_LGB_Fam_ShortHL_16` | 33 Per-Family Short-Halflife (`hl=65d`) | `2016-01` | `0.38946` | `0.38975` | `0.37290` | `0.38445` | `0.38188` | `0.38404` | `0.38369` | `0.00617` | `0.9628` |
| 18 | `P13_DL_Seq2Seq_MultiOut_16` | PyTorch 16d Dilated TCN + DLinear Skip | `2015-06` | `0.40707` | `0.39079` | `0.37353` | `0.38245` | `0.38872` | `0.39046` | `0.38851` | `0.01106` | `0.9523` |
| 19 | `P12_Ridge_MH_Interact_15` | 33 Per-Family Interaction Ridge | `2015-01` | `0.40614` | `0.39881` | `0.37870` | `0.38622` | `0.39915` | `0.39455` | `0.39380` | `0.00991` | `0.9383` |
| 20 | `P08b_LGB_Tweedie_15` | Direct Tweedie (`p=1.35`) | `2015-01` | `0.40447` | `0.40332` | `0.38500` | `0.39658` | `0.40121` | `0.39760` | `0.39812` | `0.00709` | `0.9527` |

**Why `2014-05-01+` Dominates August**: Moving Recursive (`P14 -> P14b`) and CatBoost GPU (`P11 -> P11b`) from `2015-01-01+` to `2014-05-01+` gave them all 3 historical August back-to-school cycles (`SCHOOL AND OFFICE SUPPLIES`), slashing Fold 1 RMSLE (`P14: 0.38633 -> P14b: 0.38313`, `P11: 0.38754 -> P11b: 0.38457`) and establishing `P14b` as the #1 single pillar (`5F = 0.37689`).

---

## 5. Step 4: Leave-One-Fold-Out (LOFO) Ensemble & Post-Processing Results

### 5.1 Subset & Meta-Learner Comparison (Strictly 5-Fold LOFO)

| Subset Pool | Best LOFO Method | Fold 1 (Aug) | 3-Fold LOFO | 5-Fold LOFO | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `ALL_PILLARS` (20) | `M2_Horizon_uniform` (`lam_glob=0, lam_g=0.005`) | `0.37852` | `0.37460` | `0.37399` | `P13` hurts Aug Fold 1 (`Sch=0.764`) |
| `NO_P13_AUG_SAFE` (19) | `M2_Horizon_uniform` (`lam_glob=0, lam_g=0.005`) | `0.37749` | `0.37441` | `0.37392` | `M6_Residual_LGB`: `5F=0.37411` (pruned) |
| **`2014_PLUS_ONLY` (9 -> 8 active)** | **`M2_Horizon_uniform` (`lam_glob=0.0005, lam_g=0.001`)** | **`0.37677`** | **`0.37415`** | **`0.37376`** | **Dominates BOTH 5F & F1 cleanly!** |

### 5.2 Causal Post-Processing & Power-Mix Ablation (on `2014_PLUS_ONLY` LOFO OOF)
- **Log-vs-Sales Power Mix**: `beta = 0.0` (pure log-space geometric blend) `5F = 0.37376` vs `beta >= 0.2` (`0.37377–0.37378`) -> **kept `beta = 0.0`**.
- **Zero-Series Structural Rule**:
  - `none`: `F1=0.37677 | 3F=0.37415 | 5F=0.37376`
  - `zero_365d_excl_school`: `F1=0.37665 | 3F=0.37408 | 5F=0.37368`
  - `zero_180d_excl_school`: `F1=0.37664 | 3F=0.37408 | 5F=0.37368`
  - **`zero_90d_excl_school`**: **`F1=0.37662 | 3F=0.37407 | 5F=0.37367 +/- 0.00615`** -> **KEEP!**
- **Small-Value Clip (`eps`)**: `eps = 0.005..0.020` gave `0.00000` delta -> skipped (`clip_eps = 0.0`).
- **LOFO Multiplicative Calibration (`alpha`)**: `mean alpha = 0.99829` degraded 5F (`0.37367 -> 0.37381`) -> skipped (`alpha_cal = 1.0`).

### 5.3 Final Horizon-Grouped Ensemble Weights (`M2_Horizon_uniform`)

| Active Pillar (`2014-05-01+`) | Library / Paradigm | Global | W1 (`d=1..7`) | W2 (`d=8..14`) | W3 (`d=15..16`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`P14b_LGB_Glob_Rec_14`** | LightGBM Global 1-Step Recursive (`h=1`) | `0.2417` | `0.1967` | **`0.3086`** | `0.1967` |
| **`P14c_LGB_Fam_Rec_14`** | 33 Per-Family LGB 1-Step Recursive (`h=1`) | `0.1607` | **`0.2652`** | `0.1067` | `0.0716` |
| **`P11b_CB_GPU_h16_14`** | CatBoost GPU Depth=8 Symmetric Oblivious (`h=16`) | `0.1429` | `0.0415` | `0.2066` | **`0.3033`** |
| **`P04_LGB_Fam_h16_14`** | 33 Per-Family LGB Direct (`h=16`) | `0.1365` | `0.2258` | `0.0505` | `0.1029` |
| **`P02_LGB_3WPool_ExactH_14`** | LightGBM Stride-2 3-Week Pooled Exact-H | `0.1098` | `0.0529` | `0.1221` | `0.1571` |
| **`P09_XGB_GPU_3WPool_14`** | XGBoost CUDA Stride-2 3-Week Pooled Exact-H | `0.1034` | `0.1161` | `0.0934` | `0.0375` |
| **`P05_LGB_Fam_4BW_14`** | 33 Per-Family LGB 4-Bucket (`h=2,7,14,16`) | `0.0930` | `0.0476` | `0.1120` | `0.1310` |
| **`P01_LGB_Glob_h16_14`** | LightGBM Global Direct (`h=16`) | `0.0121` | `0.0542` | `0.0000` | `0.0000` |

### 5.4 Final 5-Fold LOFO Horizon & Family Error Profile
- **Horizon (`h=1..16`)**: `0.35634 (d1) -> 0.36452 (d7) -> 0.37287 (d8) -> 0.38020 (d14) -> 0.38632 (d16)`.
- **Top MSE-Share Families**: `LINGERIE` (`0.6128`, `8.15%` share), `GROCERY II` (`0.5669`, `6.97%`), `CELEBRATION` (`0.5335`, `6.18%`), `HARDWARE` (`0.5241`, `5.96%`), `SCHOOL AND OFFICE SUPPLIES` (`0.5031`, `5.49%`).

---

## 6. Step 5 & 6: Full-Data Retraining & Forensic Test Sanity Audit

All 8 active pillars were retrained on **100% of clean data up to `2017-08-15`** (`src/train_full_v6_grandmaster.py`) using `promo_mode="test_fix"` (`repaired 5 store-day dropouts, 1 broadcast days`), multi-seed bagged (`2–3` seeds per pillar), combined via `M2_Horizon_uniform`, and post-processed (`zero_90d_excl_school` zeroed `1,280` cells across `80` inactive series).

### Verification Summary (`src/audit_submission_v6.py`)

1. **Schema & Integrity**: Exact `(28512, 2)`, columns `["id", "sales"]`, exact ID equality with `data/sample_submission.csv`, 0 NaNs/Infs, all `sales >= 0`. Identical byte-for-byte export (`766,554` bytes) across `submission.csv`, `submission_final.csv`, and `submission_v6_grandmaster.csv`.
2. **Global Distribution (V6 vs V5 vs V3)**:
   - `V6`: sum `12,740,831.5`, mean `446.86`, median `28.31`, p95 `2,589.3`, p99 `6,325.6`, max `14,317.8`, zeros `1,280`, `corr_log1p(V6, V5) = 0.99789`.
   - `V5`: sum `12,748,253.3`, zeros `0`.
3. **`2017-08-16` Broadcast Dump Rescue**:
   - **Coastal `SCHOOL AND OFFICE SUPPLIES` on Aug 16**: Aug 9 actual = `21.0` | V3 = `1,193.7` | V5 = `1,443.4` -> **V6 = `21.3`**.
   - **14 Zero-History `LAWN AND GARDEN` Stores on Aug 16**: V5 = `102.6` -> **V6 = `0.0`**.
   - **`LINGERIE` on Aug 16**: Aug 9 actual = `360.0` | V3 = `683.4` | V5 = `655.7` -> **V6 = `366.5`**.
   - **Store 32 `PRODUCE` on Aug 16**: Aug 9 actual = `116.0` | V3 = `240.0` | V5 = `235.7` -> **V6 = `153.3`** (vs Aug 23 V6 `137.2`).
   - **`SCHOOL AND OFFICE SUPPLIES` Total on Aug 16**: Aug 15 actual = `2,530.0` | V5 = `5,108.0` -> **V6 = `2,529.0`**.
   - **Test Day 1 (`2017-08-16`) Total Sales**: V5 = `847,416` -> **V6 = `811,959`** (eliminating ~35.5k phantom broadcast sales).
4. **Dropout Fix Verification (`2017-08-17` & `2017-08-29`)**:
   - `Store 7/8/24/42` on `2017-08-17`: ratios vs `+/-7d` same-DOW reference = `1.065`, `1.029`, `1.064`, `0.999`.
   - `Store 8` on `2017-08-29`: `16,795` vs `+/-7d` ref `17,223` (`ratio = 0.975`). Smooth, zero artificial dropout dip.
5. **Real Akí Mega-Promo Preservation (`2017-08-30` / `08-31`)**:
   - `2017-08-30` Stores `10, 16, 36`: `1.233x`, `1.223x`, `1.154x` lift vs `-7d`.
   - `2017-08-31` Store `33`: `11,186` vs `-7d` `7,545` (**`1.483x` lift preserved**).
6. **Closures, Payday & Store 52**:
   - Store 18 (`157,318` vs Jul 31–Aug 15 actual `162,414`, `0.969x`) & Store 25 (`136,269` vs `154,922`, `0.880x`) both recovered cleanly over V5 (`151,327` and `129,303`) thanks to `sales_clean` 2016 closure masking.
   - Store 52 (`350,083` vs `365,488`, `0.958x`) and Aug 31 payday (`713,621`, `+11.0%` vs prior Thursday `642,764`) both behave cleanly and consistently.

---

## 7. Key Artifacts & Reproducible Scripts

- Feature Engineering Engine: `src/features_v4.py`
- 5-Fold CV Pillars: `src/train_cv_lgb_pillars_v6.py`, `src/train_cv_gpu_pillars_v6.py`, `src/train_cv_stat_dl_pillars_v6.py`, `src/train_cv_v6_boost_trees.py`
- LOFO Ensemble Optimizer: `src/optimize_ensemble_v6.py` -> `work_v6/ensemble_config.json`
- Full-Data Multi-Seed Retrainer: `src/train_full_v6_grandmaster.py` -> `work_v6/test/*.npy`
- Forensic Audit Script: `src/audit_submission_v6.py` -> `work_v6/audit_summary_v6.json`
- **Final Verified Submissions**: `submissions/submission.csv`, `submissions/submission_final.csv`, `submissions/submission_v6_grandmaster.csv`

---

## 8. V7 Polish Addendum (Non-Tree Diversity + 5-Seed Recursive Bag + Smooth 4-Group Blending)

Building 100% on the cached V6 artifacts, **V7 Polish** added three targeted improvements (`src/train_v7_polish_pillars.py`, `src/optimize_ensemble_v7.py`):

### 8.1 Full-Data Model Additions (`promo_mode="test_fix"`, `<= 2017-08-15`)
1. **5-Seed Variance Reduction for `P14b_LGB_Glob_Rec_14`** (the #1 pillar): Added 2 extra seeds (`1024, 2025`, `204.3s`) averaged 3:2 with V6's 3-seed cache (`909, 1909, 2909`) into `P14b_LGB_Glob_Rec_14_5seed.npy` (`corr_log1p = 0.999992`, `sum_sales = 12,748,389`).
2. **Non-Tree Architecture 1 — `P12_Ridge_MH_Interact_15`**: Full-data Per-Family Interaction Ridge across `(h=7, 14, 16)` (`87.2s`, `sum_sales = 12,545,400`).
3. **Non-Tree Architecture 2 — `P13_DL_Seq2Seq_MultiOut_16`**: Full-data PyTorch 16-Day Dilated 1D-TCN + DLinear Skip (`1,704.0s` on 16 CPU threads since installed PyTorch `2.15.0+cpu` is CPU-only, `batch_size=4096`, `seeds=[42, 2026]`, `sum_sales = 12,619,133`).

### 8.2 V7 5-Fold LOFO Ensemble Results (`work_v6/ensemble_config_v7.json`)

| Candidate | Fold 1 (Aug) | 3-Fold LOFO | 5-Fold LOFO | Fold `[1..5]` |
| :--- | :---: | :---: | :---: | :--- |
| `V6_Ref_8_3grp` (Baseline V6) | **`0.37662`** | `0.37407` | `0.3736709` | `[0.37662, 0.38222, 0.36337, 0.37357, 0.37258]` |
| `V6_Smooth_8_4grp` (`D1-2/3-7/8-14/15-16`) | `0.37657` | `0.37404` | `0.3736566` | `[0.37657, 0.38218, 0.36337, 0.37360, 0.37256]` |
| `V7_9_P13_GateSch_c06` | `0.37677` | `0.37398` | `0.3735821` | `[0.37677, 0.38203, 0.36315, 0.37356, 0.37240]` |
| `V7_10_Unconst_4grp` (no cap, no school gate) | `0.37789` | `0.37435` | `0.3738041` | `[0.37789, 0.38206, 0.36309, 0.37350, 0.37248]` |
| **`V7_10_GateSch_c08_05`** (Smooth 4-Group `lam_g=0.003, lam_sm=0.002`, caps `P13<=0.08, P12<=0.05`, causal School-gate + `zero_90d_excl_school`) | `0.37678` | **`0.37395`** | **`0.3735570`** | **`[0.37678, 0.38204, 0.36305, 0.37352, 0.37241]`** |

- **Gate Verdict**: **PASS** (`-0.0001140` on 5-Fold LOFO and `-0.00012` on 3-Fold LOFO vs V6; improves Folds 2, 3, 4, and 5 simultaneously while School-gating prevents August `SCHOOL` degradation).
- **Non-Tree Contributions (on non-School series)**: `P13_DL_Seq2Seq_MultiOut_16` receives `0.0591 (D1-2)`, `0.0800 (D3-7)`, `0.0800 (D8-14)`, `0.0640 (D15-16)` (`mean = 0.0708`); `P12_Ridge_MH_Interact_15` receives `0.0393 (D3-7)` (`mean = 0.0098`). On `SCHOOL AND OFFICE SUPPLIES`, predictions use the clean 8-pillar `2014-05+` tree weights (`school_fallback_weights`).

### 8.3 V7 Forensic Audit (`submissions/submission_v7_polish.csv`, `work_v6/audit_summary_v7.json`)
- **Schema & Integrity**: `(28,512, 2)`, exact ID match, 0 NaNs/Infs, all `>= 0`. Total sales = `12,712,668.02` (`1,280` zeros; `corr_log1p(V7, V6) = 0.999990`, `corr_log1p(V7, V5) = 0.99790`).
- **Anomaly & Event Checks**:
  - `2017-08-16` Coastal `SCHOOL` = `21.1` (vs V5 `1,443.4`), 14 Zero-History `LAWN AND GARDEN` = `0.0`, `LINGERIE` = `374.7`, `Store 32 PRODUCE` = `156.3` (Aug 23 = `137.6`).
  - Dropout repairs (`2017-08-17` Stores 7/8/24/42 & `2017-08-29` Store 8): ratios `0.975 – 1.065`.
  - Real Akí mega-promos (`2017-08-30` Stores 10/16/36 & `2017-08-31` Store 33): lifts `1.164x – 1.489x` preserved.
  - Store 18 (`156,135`, `0.961x`), Store 25 (`136,450`, `0.881x`), Store 52 (`350,989`, `0.960x`), and `SCHOOL` Aug 16 (`2,513.0` vs Aug 15 actual `2,530.0`) all verified cleanly.

---

## 9. V8 GPU Edition (RTX 4060 CUDA + CatBoost GPU Pillars)

Trained **5 new `2014-05-01+` GPU pillars** natively on the NVIDIA GeForce RTX 4060 Laptop GPU (`8 GB` VRAM, CUDA 13.5, `xgboost 3.4.1` CUDA + `catboost 1.2.10` GPU; PyTorch remains `2.15.0+cpu` and was reused cleanly from V7 cache) in `src/train_cv_v8_gpu_pillars.py` (`7,297.5s` total across all 5 folds).

### 9.1 5 New RTX 4060 GPU Pillars — 5-Fold CV Summary (`work_v6/pillar_cv_summary.json`)

| Pillar ID | GPU Architecture | Fold 1 (Aug) | Fold 2 | Fold 3 | Fold 4 | Fold 5 | 3-Fold Mean | 5-Fold Mean | Std |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P19_XGB_GPU_Glob_Rec_14`** | XGBoost CUDA Global 1-Step Recursive (`h=1`, 2s, `hl=200d`) | `0.38364` | **`0.38428`** | **`0.36568`** | **`0.37484`** | **`0.37469`** | **`0.37787`** | **`0.37663`** | `0.00685` |
| **`P23_XGB_GPU_Lossguide_3WPool_14`** | XGBoost CUDA `lossguide` Stride-2 3WPool (`hl=170d`) | **`0.38301`** | `0.38493` | `0.36756` | `0.37808` | `0.37624` | `0.37850` | **`0.37797`** | `0.00609` |
| `P22_XGB_GPU_Fam_h16_14` | 33 Per-Family XGBoost CUDA `h=16` (`2s`, `hl=200d`) | `0.38498` | `0.38930` | `0.36854` | `0.38051` | `0.38046` | `0.38094` | `0.38076` | `0.00693` |
| `P21_CB_GPU_Glob_Rec_14` | CatBoost GPU Global 1-Step Recursive (`hl=200d`, mutation test `0.00e+00`) | `0.39269` | `0.38737` | `0.36853` | `0.37953` | `0.37681` | `0.38286` | `0.38099` | `0.00840` |
| `P20_XGB_GPU_Fam_Rec_14` | 33 Per-Family XGBoost CUDA Recursive (`hl=200d`) | `0.39056` | `0.38573` | `0.36819` | `0.37809` | `0.38402` | `0.38149` | `0.38132` | `0.00768` |

- **`P19_XGB_GPU_Glob_Rec_14` established a new all-time single-pillar record (`5F = 0.37663`)**, beating `P14b_LGB_Glob_Rec_14` (`0.37689`) by `-0.00026`.

### 9.2 V8 5-Fold LOFO Ensemble Results (`src/optimize_ensemble_v8.py`, `work_v6/ensemble_config_v8.json`)

| Candidate Pool & Method | Fold 1 (Aug) | 3-Fold LOFO | 5-Fold LOFO | Fold `[1..5]` |
| :--- | :---: | :---: | :---: | :--- |
| `V6_Ref_8_3grp` | **`0.37662`** | `0.37407` | `0.3736709` | `[0.37662, 0.38222, 0.36337, 0.37357, 0.37258]` |
| `V7_10_GateSch_c08_05` | `0.37678` | `0.37395` | `0.3735570` | `[0.37678, 0.38204, 0.36305, 0.37352, 0.37241]` |
| `V8_16_4g_GS_c8_5_lg0.003` (all 16 incl. noisy Fold-1 `P20/P21/P22`) | `0.37777` | `0.37424` | `0.3737081` | `[0.37777, 0.38209, 0.36287, 0.37341, 0.37241]` |
| `V8_12_19_23_4g_c8_5_lg0.001` (`V7 + P19 + P23`) | `0.37696` | `0.37394` | `0.3735173` | `[0.37696, 0.38192, 0.36294, 0.37344, 0.37234]` |
| **`V8_11_P19_4g_c8_5_lg0.001`** (**`V7 + P19_XGB_GPU_Glob_Rec_14`**, Smooth 4-Group `lam_g=0.001, lam_sm=0.002`, `P13<=0.08, P12<=0.05`, causal `Gate_School` + `zero_90d_excl_school`) | `0.37689` | **`0.37393`** | **`0.3734979`** | **`[0.37689, 0.38196, 0.36295, 0.37332, 0.37236]`** |

- **New All-Time LOFO Record**: **`5F = 0.3734979`** (`-0.0000591` vs V7, `-0.0001730` vs V6, `-0.00291` on 3-Fold vs V5 `0.37684`). Improves Folds 2, 3, 4, and 5 simultaneously!
- **Top Active Weights (`mean` across `D1_2, D3_7, D8_14, D15_16`)**: `P19_XGB_GPU_Glob_Rec_14` (`0.2191`, `#1` weight overall, `0.2854` on `D1_2`), `P04_LGB_Fam_h16_14` (`0.1326`), `P11b_CB_GPU_h16_14` (`0.1273`, `0.2649` on `D15_16`), `P09_XGB_GPU_3WPool_14` (`0.1212`), `P14c_LGB_Fam_Rec_14` (`0.1163`), `P14b_LGB_Glob_Rec_14` (`0.0826`), `P05_LGB_Fam_4BW_14` (`0.0655`), `P13_DL_Seq2Seq_MultiOut_16` (`0.0654`), `P02_LGB_3WPool_ExactH_14` (`0.0343`), `P01_LGB_Glob_h16_14` (`0.0232`), `P12_Ridge_MH_Interact_15` (`0.0125`).

### 9.3 Full-Data GPU Retraining & Final Submission Verification (`submissions/submission_v8_gpu.csv`)
- `src/train_full_v8_gpu.py` reused the 10 already-cached active pillars and trained **`P19_XGB_GPU_Glob_Rec_14` (3 seeds `[1901, 2901, 3901]`)** on 100% clean data `<= 2017-08-15` (`promo_mode="test_fix"`) in **`211.6s`** on the RTX 4060 GPU (`sum_sales = 12,903,541`), exporting `submissions/submission_v8_gpu.csv` (`28,512` rows, `total_sales = 12,742,665.05`, `1,280` zeros) in `259.2s`.
- **Forensic Audit (`work_v6/audit_summary_v8.json`)**: All integrity assertions **PASSED**; `log1p corr(V8, V6) = 0.999988`, `log1p corr(V8, V5) = 0.99789`; `2017-08-16` broadcast rescue (`Coastal SCHOOL = 21.2`, `14 Zero-History LAWN = 0.0`, `LINGERIE = 377.7`, `Store 32 PRODUCE = 154.3`, `SCHOOL` Aug 16 `= 2,531.5`), dropout repairs (`0.977–1.065`), and Akí mega-promos (`1.157x–1.482x`) all verified cleanly.
- Synced identical verified binary (`SHA256: 52ED533E...`) to `submissions/submission.csv`, `submissions/submission_final.csv`, and `submissions/submission_v8_gpu.csv`.

---

## 10. V9 Sniper Edition (Strict V6-Anchored Dual-Gate Upgrade)

Executed `src/run_v9_sniper.py` (`374.6s` total = ~6.2 min) to strictly improve **BOTH** 5-Fold LOFO (`< 0.3736709`) **AND** August Fold 1 (`< 0.3766202`) around the V6 8-pillar anchor without introducing noisy short-window or high-August-error models:

1. **Post-Earthquake Recent Recursive Candidate (`P24_Rec_Recent_2016Plus`)**: Trained LGB + XGBoost CUDA `h=1` Recursive strictly on `2016-06-01..2017-08-15` (`hl=90d`) in `309.4s` -> `F1 = 0.39164`, `3F = 0.38225`, `5F = 0.38023 +/- 0.00845` (`[0.39164, 0.38740, 0.36770, 0.37735, 0.37705]`). Because `2016-06-01+` lacks prior August cycles, adding `P24` degraded Fold 1 (`0.37674–0.37694`) and failed the Dual-Gate cleanly.
2. **Dual-Gate Winner — `V9_P19_4g_lv6_0.002` (`V6_8 + P19_XGB_GPU_Glob_Rec_14`, 4 horizon groups `D1_2/D3_7/D8_14/D15_16`, `lam_v6=0.002`, `lam_g=0.001`, `lam_sm=0.001` + `zero_90d_excl_school`)**:
   - **5-Fold LOFO**: **`0.3736103`** (vs V6 `0.3736709`, `-0.0000606`)
   - **Fold 1 (Aug)**: **`0.376614`** (vs V6 `0.376620`, `-0.000006`) — **strictly beats V6 across ALL 5 Folds (`[0.37661, 0.38213, 0.36328, 0.37348, 0.37254]`)**!
   - **3-Fold LOFO**: **`0.37401`** (vs V6 `0.37407`).
   - `P19_XGB_GPU_Glob_Rec_14` adds precision diversity (`0.0401` on `D1_2`, `0.0425` on `D3_7`, `0.0812` on `D8_14`, `mean = 0.0409`) while anchoring `95.9%` around V6's August-proven core (`P14b=0.2164`, `P14c=0.1543`, `P04=0.1451`, `P11b=0.1432`, `P09=0.0974`, `P02=0.0962`, `P05=0.0949`, `P01=0.0116`).
3. **Export & Audit (`submissions/submission_v9_sniper.csv`, `work_v6/audit_summary_v9.json`)**:
   - Reused all 9 already-cached full-data `.npy` files (`Missing=[]`); exported `28,512` rows (`total_sales = 12,741,222.08`, `1,280` zeros; `log1p corr(V9, V6) = 0.999997`, `mean|diff log1p| = 0.00350`).
   - All integrity, `2017-08-16` broadcast rescue (`Coastal SCHOOL = 21.2`, `14 Zero-History LAWN = 0.0`, `LINGERIE = 375.0`, `Store 32 PRODUCE = 154.1`, `SCHOOL` Aug 16 `= 2,520.1`), dropout (`0.975–1.062`), and Akí mega-promo (`1.152x–1.483x`) audits **PASSED**.

---

## 11. V10 Breakthrough Edition (Seasonal Weighting + Piecewise-Linear Trees + Ridge-Residual + 2-Regime Meta-Ensemble)

To break out of the V6–V9 leaderboard plateau (`0.36792 – 0.36812`), **V10** replaced minor post-hoc weight re-tuning with four genuine modeling and structural upgrades (`src/features_v5_surgical.py`, `src/train_cv_v10_breakthrough.py`, `src/train_cv_v10_phase2.py`, `src/optimize_ensemble_v10.py`, `src/train_full_v10_breakthrough.py`).

### 11.1 Stage-0 Verification Gates (`src/probe_v10_gate.py`, `src/probe_v10_gate_d.py`)
Evaluated strictly across 3 temporal folds (`F1_Aug17`: `2017-07-31..08-15`, `F2_Jul17`: `2017-07-15..07-30`, `FS_Aug16`: `2016-08-16..08-31` open stores):
- **Gate A — Feature Set & Seasonal-Similarity Weighting — PASS**:
  - Pure `G_CORE_V4` + `seasonal_exp_decay(halflife=240, alpha=2.0, xmas_down=0.4)` achieved `F1=0.37868 | F2=0.38791 | FS16=0.38544 | Mean=0.38401`, improving ALL 3 folds over `ExpDecay(190)` (`Mean=0.38518`, `-0.00117`) and outperforming bloated `V4+14Surg` (`0.38448`) and `V4+11Surg` (`0.38483`).
- **Gate B — Stage-1 Smooth Ridge + Stage-2 XGB CUDA Hurdle-Residual — PASS**:
  - `60% G1 + 40% RidgeHurdle` reached `Mean=0.38344` (`F1=0.37848`, `F2=0.38624`, `-0.00167` on `F2`) and eliminated the pure-tree extrapolation ceiling on August `SCHOOL AND OFFICE SUPPLIES` (`2,824/d -> 5,524/d`; Store 45 `234.7 -> 718.7/d`).
- **Gate C — LightGBM Piecewise-Linear Trees (`linear_tree=True`) — PASS**:
  - Standalone `LinearTree` reached `F1=0.37833` (beating every single V6 pillar on Fold 1); `70% G1 + 30% LinearTree` improved to `Mean=0.38328` (`F1=0.37765`, `-0.00103`).
- **Gate D — CPU PyTorch `BoundedTabResNetMH` — REJECTED**:
  - Scored `F1=0.40999` (`SCHOOL F1=0.95344`) and hurt the V6 blend (`+0.00058`); cleanly excluded.
- **100x Future-Sales Mutation Zero-Leakage Check (`>= 2017-07-31`)**: `max_feat_diff = 0.00e+00`, `max_ridge_glob_diff = 0.00e+00`, `max_ridge_fam_diff = 0.00e+00`.

### 11.2 Nine New V10 5-Fold CV Pillars (`work_v6/pillar_cv_summary.json`)

| Pillar ID | V10 Architecture | Fold 1 (Aug) | Fold 2 | Fold 3 | Fold 4 | Fold 5 | 3-Fold Mean | 5-Fold Mean | Std |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P25_XGB_GPU_4BW_Seas_14`** | XGBoost CUDA `4BW_EXACT` + Seasonal (`alpha=2.0`) | **`0.37986`** | `0.38240` | `0.36802` | `0.37632` | `0.37672` | **`0.37676`** | **`0.37666`** | `0.00486` |
| **`P32_XGB_GPU_Rec_Seas_14`** | XGBoost CUDA Global 1-Step Recursive + Seasonal | `0.38297` | `0.38228` | `0.36664` | **`0.37573`** | **`0.37575`** | `0.37730` | `0.37667` | `0.00589` |
| **`P30_LGB_LinearTree_4BW_Seas_14`** | LightGBM Piecewise-Linear Trees `4BW_EXACT` + Seasonal | `0.38035` | **`0.38134`** | `0.36913` | `0.37669` | `0.37586` | `0.37694` | `0.37667` | **`0.00431`** |
| **`P33_LGB_LinearTree_Rec_Seas_14`** | LightGBM Piecewise-Linear Trees Global Recursive + Seasonal | `0.38546` | `0.38183` | **`0.36623`** | `0.37600` | `0.37618` | `0.37784` | `0.37714` | `0.00652` |
| `P28_XGB_GPU_RidgeResid_4BW_14` | Stage-1 Smooth Ridge + Stage-2 XGB CUDA Hurdle-Residual (`4BW_EXACT`) | `0.38477` | `0.38355` | `0.36984` | `0.37954` | `0.37683` | `0.37938` | `0.37891` | `0.00535` |
| `P31_LGB_Fam_Rec_Seas_14` | 33 Per-Family LightGBM Recursive + Seasonal | `0.38625` | `0.38515` | `0.37038` | `0.37852` | `0.38218` | `0.38059` | `0.38049` | `0.00572` |
| `P34_LGB_Fam_LinearTree_4BW_Seas_14` | 33 Per-Family LightGBM `linear_tree=True` `4BW_EXACT` + Seasonal | `0.38254` | `0.38631` | `0.37142` | `0.38164` | `0.38280` | `0.38009` | `0.38094` | `0.00502` |
| `P27_CB_GPU_3WPool_Seas_14` | CatBoost GPU `3WPool` (`depth=7`) + Seasonal | `0.38984` | `0.38584` | `0.37039` | `0.38053` | `0.37937` | `0.38202` | `0.38119` | `0.00658` |
| `P29_LGB_Fam_RidgeResid_4BW_14` | Per-Family Ridge-Residual `4BW_EXACT` *(excluded by `< 0.382` filter)* | `0.38685` | `0.38690` | `0.37398` | `0.38530` | `0.38313` | `0.38258` | `0.38323` | `0.00483` |

### 11.3 V10 2-Regime × Horizon Meta-Ensemble (`src/optimize_ensemble_v10.py`, `work_v6/ensemble_config_v10.json`)
- **Strict LOFO Optimization (`M4_50M2_50M3`, `lam_glob=0.0005, lam_reg=0.002, lam_g=0.001`, 18 active pillars, `zero_90d_excl_school`, `calibration=none`)**:
  - Splits families causally into **15 Dense Staples** (`BEVERAGES, BREAD/BAKERY, CLEANING, DAIRY, DELI, EGGS, FROZEN FOODS, GROCERY I, HOME CARE, LIQUOR,WINE,BEER, MEATS, PERSONAL CARE, POULTRY, PREPARED FOODS, PRODUCE`, favoring Per-Family + Recursive models) vs **18 Sparse/Intermittent Families** (favoring Global Piecewise-Linear Trees `P30` up to `0.3314` on `D15-16`, `P33` up to `0.2609` on `D1-2`, `P25`, and `P28` Ridge-Residual).
  - **5-Fold LOFO Mean**: **`0.373373`** (`std = 0.005804`) vs V6 `0.373671` (**`-0.000297`**) | V7 `0.373557` | V8 `0.373498` | V9 `0.373610`.
  - **3-Fold LOFO Mean**: **`0.373516`** vs V6 `0.374069` (**`-0.000553`**) — **best 3-Fold and 5-Fold LOFO across the entire project**.
  - **Fold 1 (August)**: **`0.376284`** vs V6 `0.376620` (**`-0.000337`**).
  - **Folds `[1..5]`**: **`[0.37628, 0.38098, 0.36328, 0.37347, 0.37285]`** (Fold 2 improved `-0.00124` over V6 `0.38222`).
  - **New V10 Pillars Receive `62.1%` Global Weight Share**: `P33 (12.09%)`, `P32 (11.01%)`, `P25 (10.68%)`, `P30 (8.44%)`, `P31 (8.30%)`, `P34 (6.34%)`, `P28 (5.24%)`, `P27 (D15-16 Sparse 2.71%)`.

### 11.4 Full-Data Retraining, Physics Diff & Forensic Audit (`work_v6/audit_summary_v10.json`)
- `src/train_full_v10_breakthrough.py` reused 8 cached full-data pillars and retrained the remaining 10 active pillars (2 seeds each, `promo_mode="test_fix"`, `<= 2017-08-15`) in `100.5 min`.
- **V10 vs V6 Physics Diff Audit**:
  - `log1p corr(V10, V6) = 0.999972` (`mean|diff log1p| = 0.01140`), `total_sales = 12,720,315.48` (`-0.16%` vs V6 `12,740,831.52`), `zeros = 1,280`.
  - `SCHOOL AND OFFICE SUPPLIES` daily average lifted cleanly from V6's tree ceiling (`2,639.2/d`) to **`2,801.7/d`** (Quito Store 45 `360.2 -> 404.3/d`, Store 46 `319.7 -> 347.8/d`, Store 50 `305.6 -> 326.2/d`, Aug 27 weekend `3,746.2`, Aug 31 `2,466.8`) while cleanly avoiding Aug 16 broadcast distortion (`Coastal SCHOOL = 20.9`, `SCHOOL` Aug 16 = `2,578.4`).
- **Forensic Audit (`src/audit_submission_v6.py submissions/submission_v10_breakthrough.csv`)**:
  - Exact `(28512, 2)`, exact ID match, 0 NaNs/Infs, all `>= 0`, `log1p corr(V10, V5) = 0.99786`, `log1p corr(V10, V3) = 0.99809`.
  - `2017-08-16` broadcast rescue (`14 Zero-History LAWN = 0.0`, `LINGERIE = 374.8`, `Store 32 PRODUCE = 158.1`, Day-1 total = `812,372`), dropout fixes (`2017-08-17` & `08-29`: ratios `0.975 – 1.056`), Akí mega-promos (`2017-08-30` & `08-31`: lifts `1.179x – 1.513x`), and Store `18/25/52` recovery all **PASSED**.
- **Verified Identical Sync (`SHA256: 6F217B00D68E78A4ACD33C524E260A11C4BE410FDE3AA39129CC095508E8EE72`, `766,632` bytes)** across `submissions/submission_v10_breakthrough.csv`, `submissions/submission.csv`, and `submissions/submission_final.csv` (with `submission_v6_grandmaster.csv`..`v9` preserved untouched).

---

## 12. V11 Grandmaster Leap (Store Closure Interpolation + Cross-Series Spatial-Temporal Multi-Output Ridge + Dedicated Sparse18 + LOFO Shift Calibration)

Building on V10 (`0.36769` LB | `5F LOFO = 0.373373`), **V11 Grandmaster Leap** (`src/features_v11_closure.py`, `src/train_v11_grandmaster_leap.py`) introduced 4 verified new signals while reusing all 18 cached V10 pillars:

### 12.1 New V11 Signals & Zero-Leakage Audits
1. **Complete Store Closure & Partial-Outage Causal Interpolation (`src/features_v11_closure.py`)**:
   - Masks `7,552` full zero-sales closure/pre-opening/holiday store-days plus `6` severe partial-outage store-days (`0 < st_sales < 0.15 * causal store_median` evaluated strictly `< 2017-05-01`), sets `sample_weight = 0`, dampens the April–May 2016 earthquake hoarding surge (`0.35x`), and causally interpolates rolling/EWM/DOW/lag matrices across closures while keeping true intermittency counters (`zero_ratio_*`, `days_since_pos`) strictly on closure-masked `mat_sales_clean`.
   - Recovers Store 18 & Store 25 Aug–Oct 2016 renovation YoY via causal 2-year blend (`0` NaNs on `2017-08-16..2017-08-31`).
   - **100x Future-Sales Mutation Zero-Leakage Test**: `max_feat_diff = 0.00e+00`.
2. **`P35_CrossSeries_MultiOut_Ridge` (Spatial-Temporal `1,782 × 16` Multi-Output Ridge)**:
   - Predicts all `54 stores × 16 days` per family simultaneously using 21-day closure-interpolated lags, City/Cluster/Type peer spatial lags, Top-16 causal SVD macro factors of all `1,782` series, 7 store-specific causal same-DOW EWM anchors, future 16-day promotions (`promo_mode="test_fix"` on Test), paydays, National + Local/Regional holidays, and Sierra/Costa `school × promo`.
   - **100x Future-Sales Mutation Test (Fold 1)**: `max_diff = 0.00e+00`.
   - **5-Fold CV**: `5F = 0.39480 +/- 0.00621` (`[0.39470, 0.39614, 0.38826, 0.38927, 0.40564]`), receiving **`eff_w = 0.0540` (`max_w = 0.0649`)** in V11 LOFO (#8 overall).
3. **Closure-Cleaned 33-Family Recursive Upgrades (`P37` & `P38`) & Dedicated Sparse18 (`P36a` & `P36b`)**:
   - `P38_V11Clean_LGB_LinTree_Rec_Seas_14`: `5F = 0.37788 +/- 0.00683` (`F2 = 0.38165`, `eff_w = 0.0286`, `max_w = 0.0717`).
   - `P37_V11Clean_XGB_GPU_Rec_Seas_14`: `5F = 0.37824 +/- 0.00699` (`eff_w = 0.0069`, `max_w = 0.0448`).
   - `P36b_Sparse18_LGB_LinTree_4BW_14` (trained exclusively on the 18 Sparse/Intermittent families with surgical `nonzero_rate_14d/28d/56d`, `log1p_days_since_pos`, `croston_log_ewm`, `store_promo_spillover`, `store_promo_vs_dow_ratio`, isolated strictly to the `sparse` regime): `Sp18 5F = 0.46666`, earning `max_w = 0.0420` in Sparse18 (`P36a_Sparse18_XGB_4BW_14` pruned by `max_w < 0.012`).

### 12.2 V11 5-Fold LOFO Meta-Ensemble & Calibration Results (`work_v6/ensemble_config_v11.json`)
- **Uncalibrated Winner (`M4_50M3(lr=0.003,lg=0.0005)`, 21 active pillars)**:
  - `5F LOFO = 0.373368` (`-0.000006` vs V10) | `3F LOFO = 0.373409` (`-0.000107` vs V10) | `Fold 1 = 0.376237` (`-0.000046` vs V10).
- **Strictly LOFO Calibration Gate — Winner `global_shift_shrink(shrink=0.65, b=-0.007886)`**:
  - **5-Fold LOFO Mean**: **`0.373279`** (`std = 0.005891`, **`-0.000094`** vs V10 `0.373373`, **`-0.000392`** vs V6 `0.373671`).
  - **3-Fold LOFO Mean**: **`0.373366`** (**`-0.000150`** vs V10 `0.373516`).
  - **Fold 1 (August)**: **`0.375873`** (breaks `< 0.37600`, **`-0.000411`** vs V10 `0.376284`, **`-0.000747`** vs V6 `0.376620`).
  - **Folds `[1..5]`**: **`[0.37587, 0.38117, 0.36305, 0.37313, 0.37317]`**.

### 12.3 Full-Data Retraining, Forensic Audit & Verified Sync (`submissions/submission_v11_leap.csv`)
- `src/train_v11_grandmaster_leap.py` reused 18 cached V10 `.npy` test arrays + cached `P35` and trained `P37`, `P38`, `P36b` (2 seeds each, `promo_mode="test_fix"`), exporting `28,512` rows (`total_sales = 12,587,334.37`, `mean = 441.47`, `zeros = 1,297`).
- **Physics Diff & Forensic Audit (`work_v6/audit_summary_v11.json`)**:
  - `log1p corr(V11, V10) = 0.999993` (`mean|diff| = 0.00965`), `log1p corr(V11, V6) = 0.999964` (`mean|diff| = 0.01605`), `log1p corr(V11, V5) = 0.99785`, `log1p corr(V11, V3) = 0.99808`.
  - `2017-08-16` broadcast rescue (`Coastal SCHOOL = 20.7`, `14 Zero-History LAWN = 0.0`, `LINGERIE = 371.7`, `Store 32 PRODUCE = 157.2`, Day-1 total = `806,099`), dropout repairs (`0.977 – 1.055`), Akí mega-promos (`1.186x – 1.505x`), Store `18/25/52` (`153,048` / `134,389` / `349,575`), and `SCHOOL` Aug 16–31 (`2,780.5/d`, Aug 27 `3,742.4`) all **PASSED**.
- **Verified Identical Sync (`SHA256: D1F920569A4C5B22D8093F58FFE6286AB36F01101FDCE8A45F42B7C6CA7F67B9`, `766,562` bytes)** across `submissions/submission_v11_leap.csv`, `submissions/submission.csv`, and `submissions/submission_final.csv` (keeping `submission_v6_grandmaster.csv`..`v10_breakthrough.csv` intact).

---

## 13. V12 Zenith Edition (2-Stage OOF Foot-Traffic Spatial Ridge + Exact-16H Direct/Hurdle + Direct LinearTree/CatBoost + Seasonal Seq2Seq)

Building on **V11 Leap** (`5F LOFO = 0.373279` | `3F LOFO = 0.373366` | `F1 = 0.375873`), **V12 Zenith** (`src/train_v12_zenith.py`) targeted orthogonal loss, horizon-resolution, foot-traffic, and deep-learning diversity across six new pillars (`P39`–`P44`) while keeping every cached V10/V11 pillar cleanly on disk.

### 13.1 New V12 Pillars & Zero-Leakage Audits (`work_v6/pillar_cv_summary.json`)

| Pillar ID | V12 Architecture | Fold 1 (Aug) | Fold 2 | Fold 3 | Fold 4 | Fold 5 | 3-Fold Mean | 5-Fold Mean | Std |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P39_FootTraffic_PromoShift_Spatial_Ridge`** | 2-Stage 5-Block OOF Store Foot-Traffic (`transactions.csv`) + Origin-to-Target Promo Shift + Spatial-Temporal `1,782 × 16` Multi-Output Ridge | `0.39181` | `0.39454` | `0.38899` | `0.39187` | `0.40401` | `0.39178` | `0.39424` | **`0.00519`** |
| **`P40_XGB_GPU_Exact16H_Hurdle_Seas`** | XGBoost CUDA Dedicated Exact-16 Horizons (`h=1..16`, `G_CORE_V4`, 2-Stage Hurdle, `2x` same-origin-DOW seasonal weight) | **`0.38196`** | `0.38489` | `0.36784` | **`0.37675`** | `0.37815` | **`0.37823`** | **`0.37792`** | `0.00579` |
| **`P41_XGB_GPU_Exact16H_Direct_Seas`** | XGBoost CUDA Dedicated Exact-16 Horizons (`h=1..16`, Direct `log1p(sales)` RMSE) | `0.38339` | `0.38677` | `0.37015` | `0.37824` | `0.38038` | `0.38010` | `0.37979` | `0.00561` |
| **`P42_LGB_LinTree_Direct_4BW_Seas`** | LightGBM Piecewise-Linear Trees (`linear_tree=True`, `4BW_EXACT`, Direct `log1p(sales)` RMSE + Seasonal) | `0.38455` | **`0.38282`** | **`0.36779`** | `0.37806` | **`0.37757`** | `0.37838` | `0.37816` | `0.00584` |
| **`P43_CB_GPU_Direct_3WPool_Seas`** | CatBoost GPU (`3WPool`, Direct `log1p(sales)` RMSE + Seasonal) | `0.39085` | `0.38659` | `0.37123` | `0.38081` | `0.38239` | `0.38289` | `0.38237` | `0.00658` |
| **`P44_DL_Seq2Seq_Seas_V12`** | Closure-Clean Seasonally Weighted PyTorch TCN + DLinear 16-Day Seq2Seq (raw 5F=`0.38989`; after Causal `SCHOOL` Gate to `P30`) | `0.39377` | *(raw `0.39135`)* | *(raw `0.37674`)* | *(raw `0.38246`)* | *(raw `0.39100`)* | — | **`0.38631`** | — |

- **Zero-Leakage & Causal Gates**:
  - `P39_FootTraffic_PromoShift_Spatial_Ridge` passed the **100x future `sales + transactions` mutation test** (`max_diff = 0.00e+00`) using strictly 5-block non-overlapping (`+/-16` day buffer) out-of-fold foot-traffic predictions, beating V11's `P35` by `-0.00289` on Fold 1 (`0.39181` vs `0.39470`) and `-0.00056` on 5F (`0.39424` vs `0.39480`).
  - `P44_DL_Seq2Seq_Seas_V12` triggered the causal `SCHOOL` gate (`F1 SCHOOL RMSLE = 0.83598 > 0.55` threshold -> routed `SCHOOL AND OFFICE SUPPLIES` to `P30_LGB_LinearTree_4BW_Seas_14`), lowering gated `P44` 5F from `0.38989` to `0.38631` (`Dn = 0.24493`, `Sp = 0.47293`).

### 13.2 V12 5-Fold LOFO Meta-Ensemble & Calibration Gate (`work_v6/ensemble_config_v12.json`)

- **Every single V12 pillar (`P39`–`P44`) retained non-zero active weight** among the **27 active pillars**:
  - Top active effective weights: `P04_LGB_Fam_h16_14 (0.1038)`, `P30_LGB_LinearTree_4BW_Seas_14 (0.0956)`, `P11b_CB_GPU_h16_14 (0.0889)`, `P33_LGB_LinearTree_Rec_Seas_14 (0.0802)`, `P31 (0.0671)`, `P34 (0.0663)`, **`P39 (0.0656 | max_w=0.0798, #7 overall)`**, `P14c (0.0647)`, `P32 (0.0461)`, **`P44 (0.0429 | max_w=0.0621, #10 overall)`**, `P25 (0.0419)`, `P19 (0.0410)`, `P05 (0.0346)`, `P38 (0.0271)`, **`P40 (0.0255)`**, `P09 (0.0218)`, `P01 (0.0201)`, **`P42 (0.0189)`**, `P28 (0.0181)`, **`P41 (0.0077)`**, `P36b (0.0039)`, `P23 (0.0038)`, `P37 (0.0034)`, `P14b (0.0032)`, **`P43 (0.0031)`**, `P15 (0.0025)`, `P35 (0.0023)`.
- **Uncalibrated Winner (`M4_35M3(lr=0.003,lg=0.0005)`, `zero_90d_excl_school`)**:
  - `5F LOFO = 0.373260` (already beats calibrated V11 `0.373279`) | `3F LOFO = 0.373218` | `Fold 1 = 0.375899`.
- **Strictly LOFO Calibration Gate — Winner `global_shift_shrink(shrink=0.6, b=-0.006262)`**:
  - **5-Fold LOFO Mean**: **`0.373203`** (`std = 0.005803`, **`-0.000077`** vs V11 `0.373279`, **`-0.000170`** vs V10 `0.373373`, **`-0.000468`** vs V6 `0.373671`).
  - **3-Fold LOFO Mean**: **`0.373194`** (**`-0.000172`** vs V11 `0.373366`, **`-0.000322`** vs V10 `0.373516`).
  - **Fold 1 (August)**: **`0.375653`** (**`-0.000220`** vs V11 `0.375873`, **`-0.000631`** vs V10 `0.376284`, **`-0.000967`** vs V6 `0.376620`).
  - **Folds `[1..5]`**: **`[0.375653, 0.380888, 0.363041, 0.373302, 0.373131]`** — new all-time project best across 5-Fold LOFO, 3-Fold LOFO, and Fold 1.

### 13.3 Full-Data Retraining, Physics Diff & Forensic Audit (`work_v6/audit_summary_v12.json`)

- `src/train_v12_zenith.py --stage full` reused 22 cached `.npy` test arrays (`P39` already cached from Stage 1) and trained `P40`, `P41`, `P42`, `P43`, and `P44` (2 seeds each, `<= 2017-08-15`, `promo_mode="test_fix"`), exporting `submissions/submission_v12_zenith.csv` (`28,512` rows, `total_sales = 12,596,966.26`, `mean = 441.81`, `zeros = 1,284`).
- **Physics Diff & Forensic Audit (`src/audit_submission_v6.py submissions/submission_v12_zenith.csv`)**:
  - `log1p corr(V12, V11) = 0.999995` (`mean|diff| = 0.00515`), `log1p corr(V12, V10) = 0.999987` (`mean|diff| = 0.01089`), `log1p corr(V12, V6) = 0.999957` (`mean|diff| = 0.01689`), `log1p corr(V12, V5) = 0.99785`, `log1p corr(V12, V3) = 0.99808`.
  - `2017-08-16` broadcast rescue (`Coastal SCHOOL = 20.9`, `14 Zero-History LAWN = 0.0`, `LINGERIE = 370.0`, `Store 32 PRODUCE = 157.8`, Day-1 total = `806,968`), promo dropout repairs (`0.981 – 1.056`), real Akí mega-promos (`1.190x – 1.504x`), Store `18/25/52` (`152,488` / `134,048` / `352,204`), and `SCHOOL` Aug 16–31 (`2,765.9/d`, Aug 16 `2,560.2`, Aug 27 `3,714.9`) all **PASSED**.
- **Verified Identical Sync (`SHA256: 6D5717ACAA55EE4F4583715B1FB38DA6FB6BBE8A905EDBA97AF4423CD8DF71C3`, `766,700` bytes)** across `submissions/submission_v12_zenith.csv`, `submissions/submission.csv`, and `submissions/submission_final.csv` (keeping `submission_v6_grandmaster.csv`..`v11_leap.csv` intact).

