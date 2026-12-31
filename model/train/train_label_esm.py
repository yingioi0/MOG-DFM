"""Concentration_scorer training .
ESM-2 concentration regressor.
Usage: python train_label_esm.py [--ensemble 5] [--esm t30] (t30 = esm2_t30_150M)."""
import argparse
import json
import os
import sys
import time

if "HF_HUB_OFFLINE" not in os.environ and "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import EsmTokenizer
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from label_esm import (ESMConcentrationPredictor, gaussian_nll,
                       load_esm_backbone)
from config import ESM_MODEL_NAME as DEFAULT_ESM, set_seed

def safe_pearson(values_a, values_b):
    """Compute Pearson correlation safely."""
    values_a = np.asarray(values_a, float)
    values_b = np.asarray(values_b, float)
    if (
        len(values_a) <= 1
        or values_a.std() < 1e-8
        or values_b.std() < 1e-8
    ):
        return 0.0
    return float(pearsonr(values_a, values_b)[0])

def safe_spearman(values_a, values_b):
    """Compute Spearman correlation safely."""
    values_a = np.asarray(values_a, float)
    values_b = np.asarray(values_b, float)
    if (
        len(values_a) <= 1
        or values_a.std() < 1e-8
        or values_b.std() < 1e-8
    ):
        return 0.0
    return float(spearmanr(values_a, values_b).correlation)

def stratified_split(y_log, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Split data into train, validation, and test sets."""
    edges = np.quantile(y_log, np.linspace(0, 1, 11))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    bins = np.digitize(y_log, edges[1:-1])

    rng = np.random.RandomState(seed)
    train_indices, val_indices, test_indices = [], [], []
    for bin_id in np.unique(bins):
        indices = np.where(bins == bin_id)[0]
        rng.shuffle(indices)
        bin_count = len(indices)
        n_val = max(1, int(bin_count * val_ratio)) if bin_count >= 5 else 0
        n_test = max(1, int(bin_count * test_ratio)) if bin_count >= 5 else 0
        val_indices.extend(indices[:n_val].tolist())
        test_indices.extend(indices[n_val:n_val + n_test].tolist())
        train_indices.extend(indices[n_val + n_test:].tolist())
    return (
        np.array(train_indices),
        np.array(val_indices),
        np.array(test_indices),
    )

def train_one(seed, tokenizer, seqs, y_log, y_mean, y_std,
              tr_idx, va_idx, te_idx,
              max_len=64, batch_size=16, epochs=150,
              lr=1e-3, weight_decay=1e-3, patience=20,
              device="cuda", verbose=True, esm_name=DEFAULT_ESM, esm=None):
    """Train one ensemble member."""
    if esm is not None:
        assert all(not param.requires_grad for param in esm.parameters()), "a shared backbone must be frozen."
    set_seed(seed)

    encoded = tokenizer(
        list(seqs), padding="max_length", truncation=True,
        max_length=max_len, return_tensors="pt",
    )

    def make_dataset(indices):
        """Build the tokenized dataset for one split."""
        y_norm = torch.tensor(
            (y_log[indices] - y_mean) / y_std,
            dtype=torch.float32,
        ).view(-1, 1)
        return TensorDataset(
            encoded["input_ids"][indices],
            encoded["attention_mask"][indices],
            y_norm,
        )

    train_loader = DataLoader(
        make_dataset(tr_idx), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(make_dataset(va_idx), batch_size=batch_size)

    model = ESMConcentrationPredictor(
        esm_name=esm_name, head_type="gaussian", esm=esm
    ).to(device)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=lr, weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        for input_ids, attention_mask, target in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            target = target.to(device)
            mu, logvar = model(input_ids, attention_mask)
            loss = gaussian_nll(mu, logvar, target).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss_sum += loss.item() * input_ids.size(0)
            train_count += input_ids.size(0)
        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        with torch.no_grad():
            for input_ids, attention_mask, target in val_loader:
                input_ids = input_ids.to(device)
                attention_mask = attention_mask.to(device)
                target = target.to(device)
                mu, logvar = model(input_ids, attention_mask)
                val_loss_sum += (
                    gaussian_nll(mu, logvar, target).mean().item()
                    * input_ids.size(0)
                )
                val_count += input_ids.size(0)
        val_loss = val_loss_sum / max(val_count, 1)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {
                name: tensor.cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                if verbose:
                    print(
                        f"""    seed={seed} early stop at E{epoch},
                        best_val={best_val_loss:.5f}"""
                    )
                break

        if verbose and epoch % 20 == 0:
            print(
                f"""    seed={seed} E{epoch:3d}
                tr={train_loss_sum / max(train_count, 1):.5f}
                vl={val_loss:.5f}"""
            )

    model.load_state_dict(best_state)
    return model, {
        "train_idx": tr_idx.tolist(),
        "val_idx": va_idx.tolist(),
        "test_idx": te_idx.tolist(),
    }

@torch.no_grad()
def evaluate_ensemble(models, tokenizer, seqs, y_log, idx,
                      y_mean, y_std, device, max_len=64, batch_size=32):
    """Evaluate the ensemble on one data split."""
    encoded = tokenizer(
        [seqs[index] for index in idx],
        padding="max_length", truncation=True, max_length=max_len,
        return_tensors="pt",
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    member_means, member_variances = [], []
    for member in models:
        member.eval()
        mu, logvar = member(input_ids, attention_mask)
        member_means.append(mu.cpu().numpy().squeeze(-1))
        member_variances.append(logvar.exp().cpu().numpy().squeeze(-1))

    member_means = np.stack(member_means)
    ensemble_mean_norm = member_means.mean(0)
    ensemble_sigma_norm = np.sqrt(
        np.stack(member_variances).mean(0) + member_means.var(0)
    )

    ensemble_mean_log = ensemble_mean_norm * y_std + y_mean
    ensemble_sigma_log = ensemble_sigma_norm * y_std

    ensemble_mean_orig = 10 ** ensemble_mean_log
    observed_orig = 10 ** y_log[idx]

    mse_log = mean_squared_error(y_log[idx], ensemble_mean_log)
    mae_log = mean_absolute_error(y_log[idx], ensemble_mean_log)
    r2_log = r2_score(y_log[idx], ensemble_mean_log)
    pearson_log = safe_pearson(y_log[idx], ensemble_mean_log)
    spearman_log = safe_spearman(y_log[idx], ensemble_mean_log)

    mse_orig = mean_squared_error(observed_orig, ensemble_mean_orig)
    mae_orig = mean_absolute_error(observed_orig, ensemble_mean_orig)
    r2_orig = r2_score(observed_orig, ensemble_mean_orig)
    pearson_orig = safe_pearson(observed_orig, ensemble_mean_orig)
    spearman_orig = safe_spearman(observed_orig, ensemble_mean_orig)

    return (
        {
            "mse": mse_log, "mae": mae_log, "r2": r2_log,
            "pearson": pearson_log, "spearman": spearman_log,
        },
        {
            "mse": mse_orig, "mae": mae_orig, "r2": r2_orig,
            "pearson": pearson_orig, "spearman": spearman_orig,
        },
        ensemble_mean_log, ensemble_sigma_log,
    )

def main():
    """Train the concentration ensemble."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        default=os.path.join(PROJECT_ROOT, "trainning_data", "labeled.csv"),
    )
    parser.add_argument("--esm", default="t12",
                        choices=["t12", "t30", "t33"])
    parser.add_argument("--ensemble", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument(
        "--out",
        default=os.path.join(PROJECT_ROOT, "weights", "label_esm_trained.pt"),
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.esm == "t30":
        esm_name = "facebook/esm2_t30_150M_UR50D"
    elif args.esm == "t33":
        esm_name = "facebook/esm2_t33_650M_UR50D"
    else:
        esm_name = DEFAULT_ESM
    print(f"ESM model: {esm_name}")

    device = torch.device(args.device or
                          ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"device: {device}")

    frame = pd.read_csv(args.csv)
    frame.columns = frame.columns.str.strip()
    seqs = frame["peptide_sequence"].tolist()
    raw_concentrations = frame["conc_um"].astype(float).values
    log_concentrations = np.log10(np.clip(raw_concentrations, 1e-3, None))
    y_mean = float(log_concentrations.mean())
    y_std = float(log_concentrations.std() + 1e-8)

    print(f"data: n={len(seqs)}")
    print(
        f"""concentration in log10 space: mean={y_mean:.3f},
        std={y_std:.3f}, min={log_concentrations.min():.2f},
        max={log_concentrations.max():.2f}"""
    )

    train_idx, val_idx, test_idx = stratified_split(log_concentrations)
    print(
        f"""split: train={len(train_idx)}, val={len(val_idx)},
        test={len(test_idx)}"""
    )

    tokenizer = EsmTokenizer.from_pretrained(esm_name)

    esm_backbone = load_esm_backbone(esm_name).to(device)
    for param in esm_backbone.parameters():
        param.requires_grad = False

    start_time = time.time()
    models = []
    for member_idx in range(args.ensemble):
        print(f"\n[member {member_idx + 1}/{args.ensemble}]")
        member, _ = train_one(
            seed=42 + member_idx,
            tokenizer=tokenizer,
            seqs=seqs, y_log=log_concentrations,
            y_mean=y_mean, y_std=y_std,
            tr_idx=train_idx, va_idx=val_idx, te_idx=test_idx,
            max_len=args.max_len, batch_size=args.batch_size,
            epochs=args.epochs, lr=args.lr, device=device,
            esm_name=esm_name, esm=esm_backbone,
        )
        models.append(member)
    print(f"\ntraining done in {time.time() - start_time:.1f}s")

    print("\n" + "=" * 60)
    print("Validation set")
    print("=" * 60)
    val_metrics_log, val_metrics_orig, _, _ = evaluate_ensemble(
        models, tokenizer, seqs, log_concentrations, val_idx, y_mean, y_std,
        device, max_len=args.max_len,
    )
    print("  [log10 space]")
    for name, value in val_metrics_log.items():
        print(f"    {name:10s} = {value:.4f}")
    print("  [original uM space]")
    for name, value in val_metrics_orig.items():
        print(f"    {name:10s} = {value:.4f}")

    print("\n" + "=" * 60)
    print("Test set")
    print("=" * 60)
    test_metrics_log, test_metrics_orig, test_mean, test_sigma = \
        evaluate_ensemble(
            models, tokenizer, seqs, log_concentrations, test_idx,
            y_mean, y_std, device, max_len=args.max_len,
        )
    print("  [log10 space]")
    for name, value in test_metrics_log.items():
        print(f"    {name:10s} = {value:.4f}")
    print("  [original uM space]")
    for name, value in test_metrics_orig.items():
        print(f"    {name:10s} = {value:.4f}")

    print("\nUncertainty diagnostic (test set):")
    print(f"  mean prediction std (log space): {test_sigma.mean():.4f}")
    median_sigma = np.median(test_sigma)
    low_uncertainty = test_sigma < median_sigma
    high_uncertainty = test_sigma >= median_sigma
    abs_errors = np.abs(test_mean - log_concentrations[test_idx])
    print(
        f"""  low-uncertainty half (n={low_uncertainty.sum()}):
        MAE={abs_errors[low_uncertainty].mean():.4f}"""
    )
    print(
        f"""  high-uncertainty half (n={high_uncertainty.sum()}):
        MAE={abs_errors[high_uncertainty].mean():.4f}"""
    )

    checkpoint = {
        "state_dicts": [member.state_dict() for member in models],
        "y_mean": y_mean,
        "y_std": y_std,
        "esm_name": esm_name,
        "head_type": "gaussian",
        "max_len": args.max_len,
        "splits": {
            "train_idx": train_idx.tolist(),
            "val_idx": val_idx.tolist(),
            "test_idx": test_idx.tolist(),
        },
        "metrics_val_log": val_metrics_log,
        "metrics_val_orig": val_metrics_orig,
        "metrics_test_log": test_metrics_log,
        "metrics_test_orig": test_metrics_orig,
    }
    torch.save(checkpoint, args.out)
    print(f"\nsaved: {args.out}")

    metrics_path = args.out.replace(".pt", "_metrics.json")
    with open(metrics_path, "w") as handle:
        json.dump(
            {
                "val_log": val_metrics_log,
                "val_orig": val_metrics_orig,
                "test_log": test_metrics_log,
                "test_orig": test_metrics_orig,
            },
            handle,
            indent=2,
        )

if __name__ == "__main__":
    main()
