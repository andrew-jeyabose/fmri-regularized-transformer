"""
Comparative Model Evaluation Script.

Trains all baseline models under the same experimental conditions as
RegularizedTransformer and produces a comparison table and plot.

Models evaluated:
    regularized_transformer, cnn1d, cnn2d, lstm, gru,
    gcn, gat, cnn_lstm, attention_only, mlp

Usage:
    python training/compare.py --config configs/compare.yaml
"""

import argparse
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from data import fMRI_Dataset, fMRI_Augmenter, load_dataset
from models import create_model
from training.trainer import train_epoch, evaluate


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_comparative_study(cfg: dict) -> None:
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(cfg["output_dir"], exist_ok=True)

    matrices, labels, groups, max_length = load_dataset(
        cfg["data_dir"], cfg["participants_file"]
    )

    sgk = StratifiedGroupKFold(
        n_splits=cfg["k_folds"], shuffle=True, random_state=42
    )
    splits = list(sgk.split(matrices, labels, groups))

    all_results = {}

    for model_name in cfg["models"]:
        print(f"\n{'='*60}\nTraining: {model_name.upper()}\n{'='*60}")
        fold_results = []

        for fold, (train_idx, val_idx) in enumerate(splits):
            print(f"\n  Fold {fold+1}/{cfg['k_folds']}")

            train_labels = np.array(labels)[train_idx]
            val_labels   = np.array(labels)[val_idx]
            if sum(val_labels) < 2 or sum(val_labels == 0) < 2:
                print("  Skipping fold: insufficient validation samples.")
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
                shuffle=True,  num_workers=cfg["num_workers"], pin_memory=True,
            )
            val_loader = DataLoader(
                val_ds, batch_size=cfg["batch_size"],
                shuffle=False, num_workers=cfg["num_workers"], pin_memory=True,
            )

            try:
                model = create_model(
                    model_name, matrices[0].shape[0], max_length
                ).to(device)
            except Exception as e:
                print(f"  Could not create model: {e}")
                continue

            class_counts = np.bincount(train_labels.astype(int))
            weights = torch.tensor(
                [1.0, class_counts[0] / class_counts[1]], dtype=torch.float32
            ).to(device)
            criterion = nn.CrossEntropyLoss(weight=weights)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=cfg["learning_rate"],
                weight_decay=cfg["weight_decay"],
            )
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=5
            )

            best_metrics = None
            patience_cnt = 0
            history      = {"train_loss": [], "val_loss": [], "val_acc": []}
            ckpt_path    = os.path.join(
                cfg["output_dir"], f"{model_name}_fold{fold}.pt"
            )

            try:
                for epoch in range(cfg["num_epochs"]):
                    tr_loss, _ = train_epoch(
                        model, train_loader, optimizer, criterion,
                        device, cfg["grad_clip"]
                    )
                    val_m = evaluate(model, val_loader, criterion, device)
                    scheduler.step(val_m["loss"])

                    history["train_loss"].append(tr_loss)
                    history["val_loss"].append(val_m["loss"])
                    history["val_acc"].append(val_m["accuracy"])

                    if best_metrics is None or val_m["loss"] < best_metrics["loss"]:
                        best_metrics = val_m
                        patience_cnt = 0
                        torch.save(model.state_dict(), ckpt_path)
                    else:
                        patience_cnt += 1
                        if patience_cnt >= cfg["early_stopping_patience"]:
                            print(f"  Early stopping at epoch {epoch+1}.")
                            break

                fold_results.append(best_metrics)

            except Exception as e:
                print(f"  Training error: {e}")
                continue

        all_results[model_name] = fold_results

    # ── Print comparison table ────────────────────────────────────────────────
    print(f"\n{'='*80}\nFINAL COMPARISON\n{'='*80}")
    print(f"{'Model':<22} {'Accuracy':<10} {'Sensitivity':<13} "
          f"{'Specificity':<13} {'F1':<8} {'AUC':<8} Folds")
    print("-" * 80)

    comparison = {}
    for name, results in all_results.items():
        valid = [r for r in results if not np.isnan(r.get("auc", float("nan")))]
        if not valid:
            continue
        comparison[name] = {
            m: np.mean([r[m] for r in valid])
            for m in ("accuracy", "sensitivity", "specificity", "f1", "auc")
        }
        comparison[name]["n_folds"] = len(valid)

    for name, m in sorted(comparison.items(), key=lambda x: x[1]["auc"], reverse=True):
        print(f"{name:<22} {m['accuracy']:.4f}     {m['sensitivity']:.4f}       "
              f"{m['specificity']:.4f}       {m['f1']:.4f}  {m['auc']:.4f}  {m['n_folds']}")

    # Save JSON
    out_json = os.path.join(cfg["output_dir"], f"comparison_{timestamp}.json")
    with open(out_json, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\nResults saved to {out_json}")

    # ── Comparison plot ───────────────────────────────────────────────────────
    if comparison:
        models = list(comparison.keys())
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        for ax, metric in zip(axes, ("accuracy", "auc")):
            vals = [comparison[m][metric] for m in models]
            ax.bar(models, vals)
            ax.set_title(f"Model Comparison — {metric.upper()}")
            ax.set_ylabel(metric.capitalize())
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", rotation=45)

        plt.tight_layout()
        fig_path = os.path.join(cfg["output_dir"], f"comparison_{timestamp}.png")
        plt.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Plot saved to {fig_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/compare.yaml")
    args = parser.parse_args()
    run_comparative_study(load_config(args.config))
