"""
Training and evaluation functions.

train_epoch: one full pass over training data with gradient clipping.
evaluate:    full validation pass returning comprehensive classification metrics.
             Returns NaN for metrics requiring both classes if a fold has
             insufficient validation samples (handled gracefully).
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)


def train_epoch(
    model:     nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device:    torch.device,
    grad_clip: float = 0.5,
) -> tuple[float, float]:
    """
    Train model for one epoch.

    Args:
        model     : PyTorch model.
        loader    : Training DataLoader.
        optimizer : Optimizer.
        criterion : Loss function.
        device    : Computation device.
        grad_clip : Max gradient norm for clipping. Default: 0.5.

    Returns:
        (avg_loss, accuracy) over the epoch.
    """
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch in loader:
        x    = batch["data"].to(device)
        mask = batch["mask"].to(device)
        y    = batch["label"].to(device)

        optimizer.zero_grad()
        out  = model(x, mask)
        loss = criterion(out, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct    += out.argmax(dim=1).eq(y).sum().item()
        total      += y.size(0)

    return total_loss / total, correct / total


def evaluate(
    model:     nn.Module,
    loader,
    criterion: nn.Module,
    device:    torch.device,
) -> dict:
    """
    Evaluate model on a validation/test loader.

    Returns a dict with: loss, accuracy, sensitivity, specificity,
    precision, f1, auc, n_healthy, n_patient, true_labels, predictions, probs.
    Metrics other than loss/accuracy are set to NaN if either class has < 2 samples.
    """
    model.eval()
    all_preds, all_true, all_probs = [], [], []
    total_loss = 0.0

    with torch.no_grad():
        for batch in loader:
            x    = batch["data"].to(device)
            mask = batch["mask"].to(device)
            y    = batch["label"].to(device)
            out  = model(x, mask)

            total_loss += criterion(out, y).item() * x.size(0)
            all_preds.extend(out.argmax(dim=1).cpu().numpy())
            all_true.extend(y.cpu().numpy())
            all_probs.extend(torch.exp(out[:, 1]).cpu().numpy())

    n_patient = int(sum(all_true))
    n_healthy = len(all_true) - n_patient

    metrics = {
        "loss":      total_loss / len(loader.dataset),
        "accuracy":  accuracy_score(all_true, all_preds),
        "n_healthy": n_healthy,
        "n_patient": n_patient,
        "true_labels": all_true,
        "predictions": all_preds,
        "probs":       all_probs,
    }

    if n_patient > 1 and n_healthy > 1:
        tn, fp, fn, tp = confusion_matrix(all_true, all_preds).ravel()
        metrics.update({
            "sensitivity": tp / (tp + fn) if (tp + fn) > 0 else float("nan"),
            "specificity": tn / (tn + fp) if (tn + fp) > 0 else float("nan"),
            "precision":   precision_score(all_true, all_preds, zero_division=0),
            "f1":          f1_score(all_true, all_preds, zero_division=0),
            "auc":         roc_auc_score(all_true, all_probs),
        })
    else:
        for m in ("sensitivity", "specificity", "precision", "f1", "auc"):
            metrics[m] = float("nan")

    return metrics
