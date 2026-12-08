"""
Store Sales - Time Series Forecasting
Deep Learning Solution (PyTorch MLP with Entity Embeddings)
Sprint 5 Implementation (DL-based Modeling)
"""

import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
import time
from typing import Dict, List, Tuple

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

# Import custom modules
from src.features import build_features
from src.validation import compute_rmsle, evaluate_breakdown
from src.post_processing import apply_zero_rules


# Set seeds for reproducibility
def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class StoreSalesDataset(Dataset):
    """PyTorch Dataset for Store Sales with separate categorical and continuous tensors."""
    def __init__(self, cat_data: np.ndarray, cont_data: np.ndarray, y_data: np.ndarray = None):
        self.cat_data = torch.tensor(cat_data, dtype=torch.long)
        self.cont_data = torch.tensor(cont_data, dtype=torch.float32)
        if y_data is not None:
            self.y_data = torch.tensor(y_data, dtype=torch.float32)
        else:
            self.y_data = None

    def __len__(self):
        return len(self.cat_data)

    def __getitem__(self, idx):
        if self.y_data is not None:
            return self.cat_data[idx], self.cont_data[idx], self.y_data[idx]
        return self.cat_data[idx], self.cont_data[idx]


class StoreSalesNN(nn.Module):
    """
    Deep Neural Network for Retail Time Series Forecasting:
      - Entity Embeddings for 6 Categorical Variables:
        ['store_nbr', 'family', 'city', 'state', 'type', 'cluster']
      - MLP Backbone:
        Linear(in, 256) -> BatchNorm1d -> GELU -> Dropout(0.2)
        -> Linear(256, 128) -> BatchNorm1d -> GELU -> Dropout(0.2)
        -> Linear(128, 1)
    """
    def __init__(self, embedding_specs: List[Tuple[int, int]], num_cont_features: int):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(num_classes, emb_dim) for num_classes, emb_dim in embedding_specs
        ])
        total_emb_dim = sum(emb_dim for _, emb_dim in embedding_specs)
        in_features = total_emb_dim + num_cont_features

        self.mlp = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def forward(self, x_cat: torch.Tensor, x_cont: torch.Tensor) -> torch.Tensor:
        emb_outs = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_emb = torch.cat(emb_outs, dim=1)
        x = torch.cat([x_emb, x_cont], dim=1)
        out = self.mlp(x)
        return out.squeeze(-1)


def train_dl_model(
    data_dir: str = "data",
    start_date: str = "2016-01-01",
    model_dir: str = "model",
    sub_path: str = "submissions/submission_dl.csv",
    batch_size: int = 4096,
    max_epochs: int = 25,
    patience: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> Dict[str, float]:
    """
    Executes Sprint 5 PyTorch Deep Learning training and evaluation pipeline:
      1. Loads engineered features
      2. Prepares categorical integer encodings & embedding sizes
      3. Fits StandardScaler strictly on training fold continuous features
      4. Trains StoreSalesNN with AdamW, ReduceLROnPlateau, and early stopping
      5. Evaluates on 16-day holdout validation (raw and post-processed)
      6. Generates submission_dl.csv and saves model checkpoint dl_model.pt
    """
    print("=" * 80)
    print("SPRINT 5: DEEP LEARNING MODEL (PYTORCH STORE SALES NN)")
    print("=" * 80)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute Device: {device} (PyTorch {torch.__version__})")

    t_start = time.time()

    # Step 1: Feature Engineering
    train_df, test_df, feature_cols, cat_cols = build_features(
        data_dir=data_dir,
        start_date=start_date,
        drop_store52_dummy=True,
    )

    # Preserve original store_nbr and family identifiers for post-processing
    train_df["orig_store_nbr"] = train_df["store_nbr"].astype(int)
    train_df["orig_family"] = train_df["family"].astype(str)
    test_df["orig_store_nbr"] = test_df["store_nbr"].astype(int)
    test_df["orig_family"] = test_df["family"].astype(str)

    # Step 2: Categorical Encodings & Embedding Dimensions
    print("\nEncoding categorical features for PyTorch Entity Embeddings...")
    cat_cols = ["store_nbr", "family", "city", "state", "type", "cluster"]
    cont_cols = [c for c in feature_cols if c not in cat_cols]

    # Map categories to integer indices 0..N-1
    cat_mappings = {}
    embedding_specs = []
    
    # Custom dimension sizing based on cardinality
    dim_rules = {
        "store_nbr": 16,
        "family": 16,
        "city": 8,
        "state": 8,
        "type": 4,
        "cluster": 8,
    }

    for col in cat_cols:
        unique_vals = sorted(train_df[col].astype(str).unique())
        val2idx = {v: i for i, v in enumerate(unique_vals)}
        cat_mappings[col] = val2idx
        
        train_df[col] = train_df[col].astype(str).map(val2idx)
        test_df[col] = test_df[col].astype(str).map(lambda x: val2idx.get(x, 0))
        
        num_classes = len(unique_vals)
        emb_dim = dim_rules.get(col, min(50, (num_classes + 1) // 2))
        embedding_specs.append((num_classes, emb_dim))
        print(f"  * {col:<12}: {num_classes} classes -> Embedding Dim: {emb_dim}")

    total_emb_dim = sum(dim for _, dim in embedding_specs)
    print(f"Total Embedding Vector Output Dimension: {total_emb_dim}")
    print(f"Continuous Features Dimension           : {len(cont_cols)}")

    # Step 3: Leakage-Free Temporal Split
    val_start = "2017-07-31"
    val_end = "2017-08-15"

    train_split = train_df[train_df["date"] < val_start].copy()
    val_split = train_df[(train_df["date"] >= val_start) & (train_df["date"] <= val_end)].copy()

    assert len(val_split) == 54 * 33 * 16, f"Expected 28,512 validation rows, got {len(val_split)}"
    assert train_split["date"].max() < val_split["date"].min(), "Leakage detected!"

    # Step 4: Scale Continuous Features (Fit STRICTLY on Train Fold)
    print("\nStandardScaling continuous features (Strictly fit on training fold)...")
    scaler = StandardScaler()
    
    # Fill any residual NaNs with 0.0 before scaling
    train_cont = train_split[cont_cols].fillna(0.0).values
    val_cont = val_split[cont_cols].fillna(0.0).values
    test_cont = test_df[cont_cols].fillna(0.0).values

    train_cont_scaled = scaler.fit_transform(train_cont)
    val_cont_scaled = scaler.transform(val_cont)
    test_cont_scaled = scaler.transform(test_cont)

    train_cat = train_split[cat_cols].values
    val_cat = val_split[cat_cols].values
    test_cat = test_df[cat_cols].values

    y_train = train_split["log_sales"].values
    y_val_actual = val_split["sales"].values
    y_val_log = np.log1p(y_val_actual)

    # Step 5: PyTorch DataLoaders
    train_dataset = StoreSalesDataset(train_cat, train_cont_scaled, y_train)
    val_dataset = StoreSalesDataset(val_cat, val_cont_scaled, y_val_log)
    test_dataset = StoreSalesDataset(test_cat, test_cont_scaled)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Step 6: Initialize StoreSalesNN Model, Optimizer & Scheduler
    model = StoreSalesNN(embedding_specs, num_cont_features=len(cont_cols)).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    print("\n" + "=" * 80)
    print("TRAINING STORESALESNN BACKBONE (PYTORCH)...")
    print("=" * 80)
    print(model)

    best_val_loss = float("inf")
    patience_counter = 0
    best_model_path = Path(model_dir) / "dl_model.pt"
    Path(model_dir).mkdir(parents=True, exist_ok=True)

    for epoch in range(1, max_epochs + 1):
        epoch_t0 = time.time()
        
        # Training Phase
        model.train()
        train_loss_sum = 0.0
        n_train_batches = 0

        for x_cat_b, x_cont_b, y_b in train_loader:
            x_cat_b = x_cat_b.to(device)
            x_cont_b = x_cont_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            preds = model(x_cat_b, x_cont_b)
            loss = criterion(preds, y_b)
            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()
            n_train_batches += 1

        avg_train_loss = train_loss_sum / n_train_batches

        # Validation Phase
        model.eval()
        val_loss_sum = 0.0
        n_val_batches = 0

        with torch.no_grad():
            for x_cat_b, x_cont_b, y_b in val_loader:
                x_cat_b = x_cat_b.to(device)
                x_cont_b = x_cont_b.to(device)
                y_b = y_b.to(device)

                preds = model(x_cat_b, x_cont_b)
                loss = criterion(preds, y_b)
                val_loss_sum += loss.item()
                n_val_batches += 1

        avg_val_loss = val_loss_sum / n_val_batches
        val_rmse = np.sqrt(avg_val_loss)
        scheduler.step(avg_val_loss)

        current_lr = optimizer.param_groups[0]["lr"]
        epoch_sec = time.time() - epoch_t0

        print(f"Epoch {epoch:02d}/{max_epochs:02d} | Train MSE: {avg_train_loss:.5f} | Val RMSE: {val_rmse:.5f} | LR: {current_lr:.1e} | Time: {epoch_sec:.1f}s", end="")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(" -> BEST MODEL SAVED!")
        else:
            patience_counter += 1
            print(f" -> Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered at Epoch {epoch}!")
                break

    # Step 7: Load Best Checkpoint & Out-of-Fold Evaluation
    print("\nLoading best model checkpoint for evaluation...")
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    model.eval()

    val_preds_list = []
    with torch.no_grad():
        for x_cat_b, x_cont_b, _ in val_loader:
            x_cat_b = x_cat_b.to(device)
            x_cont_b = x_cont_b.to(device)
            preds = model(x_cat_b, x_cont_b)
            val_preds_list.append(preds.cpu().numpy())

    val_preds_log = np.concatenate(val_preds_list)
    val_sales_raw = np.clip(np.expm1(val_preds_log), 0.0, None)
    raw_dl_rmsle = compute_rmsle(y_val_actual, val_sales_raw)

    # Post-processing: Apply Smart Zero Rules
    val_eval_df = pd.DataFrame({
        "store_nbr": val_split["orig_store_nbr"].values,
        "family": val_split["orig_family"].values,
        "sales": val_sales_raw,
    })

    raw_train = pd.read_csv(Path(data_dir) / "train.csv")
    raw_train_pre_val = raw_train[raw_train["date"] < val_start]

    val_post_df = apply_zero_rules(
        df_pred=val_eval_df,
        df_train=raw_train_pre_val,
        sales_col="sales",
        days_threshold=30,
        verbose=True,
    )
    post_dl_rmsle = compute_rmsle(y_val_actual, val_post_df["sales"].values)

    # Special Focus: SCHOOL AND OFFICE SUPPLIES
    school_mask = (val_split["orig_family"] == "SCHOOL AND OFFICE SUPPLIES").values
    school_actual = y_val_actual[school_mask]
    school_pred = val_post_df.loc[school_mask, "sales"].values
    school_rmsle = compute_rmsle(school_actual, school_pred)

    print("\n" + "=" * 80)
    print("DEEP LEARNING MODEL VALIDATION RESULTS")
    print("=" * 80)
    print(f"Deep Learning (StoreSalesNN) Raw RMSLE            : {raw_dl_rmsle:.5f}")
    print(f"Deep Learning (StoreSalesNN) Post-processed RMSLE : {post_dl_rmsle:.5f}")
    print(f"'SCHOOL AND OFFICE SUPPLIES' RMSLE                : {school_rmsle:.5f}")

    # Leaderboard Comparison
    print("\n" + "=" * 80)
    print("MODEL COMPARISON (NON-DL vs DL-BASED MODELS)")
    print("=" * 80)
    comparison = [
        ("4-Week Seasonal Mean (Statistical Baseline)", 0.53113),
        ("Deep Learning StoreSalesNN (PyTorch)", post_dl_rmsle),
        ("CatBoost Native Categorical (Sprint 4)", 0.40821),
        ("Two-Stage Hybrid Model (Sprint 3)", 0.39832),
        ("Direct LightGBM Baseline (Sprint 2)", 0.39759),
        ("Final SLSQP Ensemble Blend (Sprint 4)", 0.39054),
    ]
    print(f"{'Architecture Category & Model':<45} {'Holdout RMSLE':<15} {'Status'}")
    print("-" * 75)
    for name, sc in comparison:
        tag = "<- OPTIMAL WINNER" if sc == 0.39054 else ("<- DL SOLUTION" if "Deep Learning" in name else "")
        print(f"{name:<45} {sc:.5f}         {tag}")

    # Step 8: Generate Test Predictions & Save Submission
    print("\n" + "=" * 80)
    print("GENERATING DEEP LEARNING TEST SET SUBMISSION")
    print("=" * 80)
    test_preds_list = []
    with torch.no_grad():
        for x_cat_b, x_cont_b in test_loader:
            x_cat_b = x_cat_b.to(device)
            x_cont_b = x_cont_b.to(device)
            preds = model(x_cat_b, x_cont_b)
            test_preds_list.append(preds.cpu().numpy())

    test_preds_log = np.concatenate(test_preds_list)
    test_sales_raw = np.clip(np.expm1(test_preds_log), 0.0, None)

    raw_test = pd.read_csv(Path(data_dir) / "test.csv")
    test_eval_df = pd.DataFrame({
        "id": raw_test["id"].values,
        "store_nbr": test_df["orig_store_nbr"].values,
        "family": test_df["orig_family"].values,
        "sales": test_sales_raw,
    })
        "id": test_df["id"].astype(int) if "id" in test_df.columns else raw_test["id"],
        "store_nbr": test_df["store_nbr"],
        "family": test_df["family"],
        "sales": test_sales_raw,
    })

    test_post_df = apply_zero_rules(
        df_pred=test_eval_df,
        df_train=raw_train,
        sales_col="sales",
        days_threshold=30,
        verbose=True,
    )

    sub_df = raw_test[["id"]].merge(test_post_df[["id", "sales"]], on="id", how="left")

    # Strict Grandmaster Assertions
    assert len(sub_df) == 28512, f"Submission row count {len(sub_df)} != 28512"
    assert (sub_df["id"].values == raw_test["id"].values).all(), "Submission IDs mismatch!"
    assert sub_df["sales"].isnull().sum() == 0, "Submission contains NaNs!"
    assert (sub_df["sales"] < 0).sum() == 0, "Submission contains negative values!"

    Path(sub_path).parent.mkdir(parents=True, exist_ok=True)
    sub_df.to_csv(sub_path, index=False)
    print(f"\nDeep Learning submission generated and verified: {sub_path}")
    print(f"  - Rows: {len(sub_df):,}")
    print(f"  - Nulls: {sub_df['sales'].isnull().sum()}")
    print(f"  - Negative values: {(sub_df['sales'] < 0).sum()}")
    print(f"  - Sales range: min={sub_df['sales'].min():.2f}, mean={sub_df['sales'].mean():.2f}, max={sub_df['sales'].max():.2f}")

    elapsed_total = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"SPRINT 5 COMPLETED IN {elapsed_total:.2f} SECONDS | DL HOLDOUT RMSLE: {post_dl_rmsle:.5f}")
    print("=" * 80)

    return {
        "raw_dl_rmsle": raw_dl_rmsle,
        "post_dl_rmsle": post_dl_rmsle,
        "school_rmsle": school_rmsle,
    }


def main():
    parser = argparse.ArgumentParser(description="Train Deep Learning PyTorch StoreSalesNN")
    parser.add_argument("--data_dir", type=str, default="data", help="Data directory")
    parser.add_argument("--start_date", type=str, default="2016-01-01", help="Training start date")
    parser.add_argument("--model_dir", type=str, default="model", help="Model checkpoint directory")
    parser.add_argument("--sub_path", type=str, default="submissions/submission_dl.csv", help="Submission output path")
    parser.add_argument("--batch_size", type=int, default=4096, help="Batch size")
    parser.add_argument("--max_epochs", type=int, default=25, help="Max epochs")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    args = parser.parse_args()

    train_dl_model(
        data_dir=args.data_dir,
        start_date=args.start_date,
        model_dir=args.model_dir,
        sub_path=args.sub_path,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
