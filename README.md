# Kaggle Store Sales — Time Series Forecasting (V1–V12)

End-to-end competitive ML pipeline for **Kaggle: Store Sales - Time Series Forecasting** (Corporación Favorita, Ecuador), evolving across **12 versions (V1–V12)** from a single-horizon LightGBM baseline (`0.40266` Public LB) to **`0.36731` Public LB (V11 Grandmaster Leap)** and **`0.373203` 5-Fold LOFO RMSLE (V12 Zenith)**.

![V1 to V12 Progression](reports/figures_v7/v1_v12_progression_chart.png)

## Highlights & Key Results

| Version | Core Architecture & Breakthroughs | 3-Fold LOFO | 5-Fold LOFO | Fold 1 (Aug) | Kaggle Public LB |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **V1 Baseline** | LightGBM Global (`h=16`, `lag >= 16`) | — | — | — | Baseline |
| **V2 Ensemble** | Horizon-aware `features_v2.py` + 6-pillar Direct Ensemble | `0.38276` | — | `0.39134` | `0.40266` |
| **V3 Hurdle** | Two-Stage Hurdle (`p_pos * mu_pos`) + Per-Family LGB + Ridge/NN/XGB | `0.37805` | — | `0.38279` | `0.39725` |
| **V4** | `features_v3` + 2-Segment `SCHOOL` weighting *(overfit regression)* | `0.37674` | — | `0.38064` | — |
| **V5** | `CleanTrain` + `GlitchFix` + `2014-05-01+` history | `0.37684` | — | `0.38040` | — |
| **V6 Grandmaster** | `G_CORE_V4` + 1-Step Recursive + `3WPool` + **`2017-08-16` Broadcast Rescue (`test_fix`)** | `0.37407` | `0.37367` | `0.37662` | **`0.36792`** |
| **V7 Polish** | V6 + `P13` PyTorch Seq2Seq + `P12` Ridge + 5-seed `P14b` *(Fold 1 drop)* | `0.37395` | `0.37356` | `0.37678` | `0.36812` |
| **V8 GPU** | RTX 4060 CUDA pillars (`P19_XGB_GPU_Glob_Rec_14`: `5F=0.37663`) | `0.37393` | `0.37350` | `0.37689` | `0.36796` |
| **V9 Sniper** | Strict Dual-Gate around V6 + `P19` (pruned `P13/P12/P24`) | `0.37401` | `0.37361` | `0.37661` | `0.36794` |
| **V10 Breakthrough** | `seasonal_exp_decay(alpha=2.0)` + `linear_tree=True` + Ridge-Residual + 2-Regime Meta | `0.37352` | `0.37337` | `0.37628` | **`0.36769`** |
| **V11 Leap ★** | Causal Store Closure Interp + `P35` Spatial Ridge (`1,782x16`) + `Sparse18` + LOFO Shift | `0.37337` | `0.37328` | `0.37587` | **`0.36731` ★** |
| **V12 Zenith** | 2-Stage OOF Foot-Traffic Ridge (`P39`) + `Exact16H` Direct/Hurdle + `P44 Seq2Seq V12` | **`0.37319`** | **`0.37320`** | **`0.37565`** | `0.36733` |

## Repository Structure

```text
├── src/
│   ├── features*.py                  # Zero-leakage vectorized feature engines (v1 -> v11 closure)
│   ├── train_cv_*.py                 # Canonical 5-Fold Rolling-Origin CV pillars
│   ├── optimize_ensemble_v*.py       # Strictly-LOFO convex simplex & 2-regime meta-optimizers
│   ├── train_full_v*.py              # Full-data multi-seed retraining & export scripts
│   ├── train_v11_grandmaster_leap.py # V11 Leap end-to-end pipeline (Best LB: 0.36731)
│   ├── train_v12_zenith.py           # V12 Zenith end-to-end pipeline (Best CV: 0.373203)
│   ├── audit_submission_v6.py        # Forensic & physics sanity audit suite
│   └── xai_v7_advanced.py            # TreeSHAP, Counterfactual What-If & Saliency XAI
├── work_v6/
│   ├── pillar_cv_summary.json        # Complete 5-Fold CV metrics & runtimes for all pillars
│   ├── ensemble_config*.json         # LOFO ensemble weights & calibration configs (V6–V12)
│   └── audit_summary_v*.json         # Forensic audit summaries (V6–V12)
├── reports/
│   ├── v6_experiment_report.md       # Detailed engineering log (Sections 1–13)
│   ├── bao_cao_tong_hop_12_mo_hinh_v1_v12.md # Comprehensive Vietnamese V1–V12 report
│   ├── figures/ & figures_v7/        # SHAP, XAI & progression figures (300 DPI)
└── submissions/                      # Versioned competition submission CSVs
```

## Setup & Reproduction

1. Download the competition dataset from Kaggle (**Store Sales - Time Series Forecasting**) and place `train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, `transactions.csv`, and `sample_submission.csv` under `data/`.
2. Install dependencies: `numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `torch`, `shap`, `matplotlib`.
3. Run the best Public LB pipeline (**V11 Leap**):
   ```bash
   python -u src/train_v11_grandmaster_leap.py
   python -u src/audit_submission_v6.py submissions/submission_v11_leap.csv
   ```
4. Or run the best 5-Fold CV pipeline (**V12 Zenith**):
   ```bash
   python -u src/train_v12_zenith.py --stage all
   python -u src/audit_submission_v6.py submissions/submission_v12_zenith.csv
   ```
