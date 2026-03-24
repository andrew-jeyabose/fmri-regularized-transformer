"""
Stratified Group K-Fold Cross-Validation Training Script.

Trains RegularizedTransformer with 5-fold stratified-group cross-validation,
ensuring that all scans from a single patient remain in the same fold
(no data leakage across folds).

Key design choices:
    - StratifiedGroupKFold: preserves class balance per fold while grouping
      by patient_id.
    - Class-weighted CrossEntropyLoss: compensates for epilepsy/control imbalance.
    - AdamW + ReduceLROnPlateau: standard for transformer fine-tuning.
    - Gradient clipping (0.5): stabilises training on small clinical datasets.
    - Early stopping (patience=15): prevents overfitting.

Usage:
    python training/train.py --config configs/train.yaml

Outputs (saved to output_dir):
    best_model_fold{k}.pt       — best checkpoint per fold (by val loss)
    best_overall_model.pt       — best checkpoint across all folds (by val AUC)
    fold_{k}_curves.png         — loss and accuracy learning curves per fold
    final_metrics.png           — metric distribution boxplot across folds
    fold_results.json           — per-fold and aggregated metrics
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from data import fMRI_Dataset, fMRI_Augmenter, load_dataset
from models import RegularizedTransformer
from training.trainer import train_epoch, evaluate


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_cross_validation(cfg: dict) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(cfg["output_dir"], exist_ok=True)

    # ── Load data ────────────────────────────────────────────────────────────
    matrices, labels, groups, max_length = load_dataset(
        cfg["data_dir"], cfg["participants_file"]
    )

    sgk = StratifiedGroupKFold(
        n_splits=cfg["k_folds"], shuffle=True, random_state=42
    )

    fold_results = []
    best_auc     = 0.0
    best_overall = None

    for fold, (train_idx, val_idx) in enumerate(
        sgk.split(matrices, labels, groups)
    ):
        print(f"\n{'='*50}\nFold {fold+1}/{cfg['k_folds']}\n{'='*50}")

        train_labels = np.array(labels)[train_idx]
        val_labels   = np.array(labels)[val_idx]
        print(f"Train — Control: {sum(train_labels==0)}, Epilepsy: {sum(train_labels==1)}")
        print(f"Val   — Control: {sum(val_labels==0)},   Epilepsy: {sum(val_labels==1)}")

        if sum(val_labels) < 2 or sum(val_labels == 0) < 2:
            print("Skipping fold: insufficient validation samples.")
            continue

        train_ds = fMRI_Dataset(
            [matrices[i] for i in train_idx],
            [labels[i]   for i in train_idx],
            max_length,
            [groups[i]   for i in train_idx],
            augmenter=fMRI_Augmenter(p=cfg["augment_prob"]),
        )
        val_ds = fMRI_Dataset(
            [matrices[i] for i in val_idx],
            [labels[i]   for i in val_idx],
            max_length,
            [groups[i]   for i in val_idx],
        )

        train_loader = DataLoader(
            train_ds, batch_size=cfg["batch_size"],
            shuffle=True, num_workers=cfg["num_workers"], pin_memory=True,
        )
        val_loader = DataLoader(
            val_ds, batch_size=cfg["batch_size"],
            shuffle=False, num_workers=cfg["num_workers"], pin_memory=True,
        )

        # ── Model ────────────────────────────────────────────────────────────
        model = RegularizedTransformer(
            num_nodes=matrices[0].shape[0],
            max_length=max_length,
        ).to(device)

        class_counts = np.bincount(train_labels.astype(int))
        weights = torch.tensor(
            [1.0, class_counts[0] / class_counts[1]], dtype=torch.float32
        ).to(device)
        criterion = nn.CrossEntropyLoss(weight=weights)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )

        # ── Training loop ────────────────────────────────────────────────────
        best_metrics  = None
        patience_cnt  = 0
        history       = {"train_loss": [], "val_loss": [], "val_acc": []}

        for epoch in range(cfg["num_epochs"]):
            tr_loss, tr_acc = train_epoch(
                model, train_loader, optimizer, criterion,
                device, cfg["grad_clip"]
            )
            val_m = evaluate(model, val_loader, criterion, device)
            scheduler.step(val_m["loss"])

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(val_m["loss"])
            history["val_acc"].append(val_m["accuracy"])

            print(f"Epoch {epoch+1:3d}/{cfg['num_epochs']}  "
                  f"Train Loss: {tr_loss:.4f} Acc: {tr_acc:.4f}  |  "
                  f"Val Loss: {val_m['loss']:.4f} Acc: {val_m['accuracy']:.4f}"
                  + (f"  AUC: {val_m['auc']:.4f}" if not np.isnan(val_m["auc"]) else ""),
                  flush=True)

            fold_path = os.path.join(cfg["output_dir"], f"best_model_fold{fold}.pt")
            if best_metrics is None or val_m["loss"] < best_metrics["loss"]:
                best_metrics = val_m
                patience_cnt = 0
                torch.save(model.state_dict(), fold_path)
                if not np.isnan(val_m["auc"]) and val_m["auc"] > best_auc:
                    best_auc     = val_m["auc"]
                    best_overall = os.path.join(cfg["output_dir"], "best_overall_model.pt")
                    torch.save(model.state_dict(), best_overall)
            else:
                patience_cnt += 1
                if patience_cnt >= cfg["early_stopping_patience"]:
                    print(f"Early stopping at epoch {epoch+1}.")
                    break

        # Reload best fold model for final eval
        model.load_state_dict(torch.load(fold_path, map_location=device))
        best_metrics = evaluate(model, val_loader, criterion, device)
        fold_results.append(best_metrics)

        print(f"\nFold {fold+1} best — "
              f"Acc: {best_metrics['accuracy']:.4f}  "
              f"AUC: {best_metrics.get('auc', float('nan')):.4f}")

    # ── Summary ──────────────────────────────────────────────────────────────
    valid = [r for r in fold_results if not np.isnan(r.get("auc", float("nan")))]
    print(f"\n{'='*50}\nCross-Validation Summary ({len(valid)}/{cfg['k_folds']} valid folds)\n{'='*50}")

    if valid:
        for m in ("accuracy", "sensitivity", "specificity", "f1", "auc"):
            vals = [r[m] for r in valid]
            print(f"{m:>12}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    # Save results
    results_path = os.path.join(cfg["output_dir"], "fold_results.json")
    serialisable = [
        {k: (float(v) if isinstance(v, (float, np.floating)) else
             int(v)   if isinstance(v, (int, np.integer))   else
             v)
         for k, v in r.items()
         if k not in ("true_labels", "predictions", "probs")}
        for r in fold_results
    ]
    with open(results_path, "w") as f:
        json.dump({"fold_results": serialisable}, f, indent=2)
    print(f"\nResults saved to {results_path}")
    if best_overall:
        print(f"Best overall model: {best_overall}  (AUC: {best_auc:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train.yaml")
    args = parser.parse_args()
    run_cross_validation(load_config(args.config))
