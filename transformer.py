"""
Regularized Transformer for rs-fMRI Time-Series Classification.

Architecture:
    Input: Parcellated rs-fMRI time-series from Schaefer 200-ROI atlas.
           Shape: (B, num_nodes, T) — nodes × time.

    1. Node embedding:  Linear projection of node features at each time step,
                        with GELU activation and LayerNorm. Maps num_nodes → 64.
    2. Positional encoding: Learned positional embeddings with a trainable
                             scale parameter, allowing the model to modulate
                             positional influence during training.
    3. Transformer encoder: 4-layer encoder with 8-head attention, GELU
                             activations, and high dropout (0.4) for
                             regularization on small clinical datasets.
    4. Masked mean pooling: Aggregates temporal representations while ignoring
                             padded positions using the attention mask.
    5. Classification head: Two-layer MLP with LayerNorm and dropout → 2 classes.

Regularization strategy:
    - Dropout 0.3 in embedding, 0.4 in transformer and classifier
    - LayerNorm after embedding and in classifier
    - Xavier uniform weight initialization (skipping 1D tensors)
    - Gradient clipping at training time (see training/trainer.py)
    - Class-weighted cross-entropy loss for imbalanced clinical data

Reference:
    Jeyabose A. et al. "Interpretable Transformer Models for rs-fMRI Epilepsy
    Classification and Biomarker Discovery." medRxiv, 2025.
    https://www.medrxiv.org/content/10.1101/2025.09.02.25334737v1
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RegularizedTransformer(nn.Module):
    """
    Regularized Transformer encoder for rs-fMRI time-series classification.

    Args:
        num_nodes   (int): Number of brain parcels (ROIs). Default: 200 (Schaefer).
        max_length  (int): Maximum sequence length after padding.
        num_classes (int): Number of output classes. Default: 2 (epilepsy / control).
    """

    def __init__(
        self,
        num_nodes:   int = 200,
        max_length:  int = 200,
        num_classes: int = 2,
    ):
        super().__init__()
        self.num_nodes  = num_nodes
        self.max_length = max_length

        # ── Node embedding ──────────────────────────────────────────────────
        self.node_embed = nn.Sequential(
            nn.Linear(num_nodes, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
        )

        # ── Positional encoding with learned scale ──────────────────────────
        self.pos_embed  = nn.Parameter(torch.randn(1, max_length, 64))
        self.pos_scaler = nn.Parameter(torch.tensor(1.0))

        # ── Transformer encoder ─────────────────────────────────────────────
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=8,
            dim_feedforward=256,
            dropout=0.4,
            activation="gelu",
            layer_norm_eps=1e-6,
            batch_first=False,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4,
            norm=nn.LayerNorm(64),
        )

        # ── Classification head ─────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.LayerNorm(32),
            nn.Linear(32, num_classes),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform init for weight matrices; zero init for biases."""
        for name, param in self.named_parameters():
            if param.dim() > 1:
                if "weight" in name and "norm" not in name:
                    nn.init.xavier_uniform_(param)
                elif "bias" in name:
                    nn.init.constant_(param, 0.0)
            else:
                if "bias" in name:
                    nn.init.constant_(param, 0.0)
                elif "pos_scaler" in name:
                    nn.init.constant_(param, 1.0)

    def forward(
        self,
        x:    torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x    (Tensor): fMRI time series. Shape: (B, num_nodes, T).
            mask (Tensor): Attention mask (1=valid, 0=padded). Shape: (B, T).

        Returns:
            log_probs (Tensor): Log-softmax class probabilities. Shape: (B, num_classes).
        """
        # (B, nodes, T) → (B, T, nodes) → node embedding → (B, T, 64)
        x = x.permute(0, 2, 1)
        x = self.node_embed(x)

        # Add scaled positional encoding
        x = x + self.pos_scaler * self.pos_embed[:, :x.size(1)]

        # Transformer expects (T, B, d_model)
        x = x.permute(1, 0, 2)

        # Padding mask: True = ignore position
        padding_mask = (mask == 0).bool()
        x = self.transformer(x, src_key_padding_mask=padding_mask)

        # Masked mean pooling over valid time steps
        valid = (~padding_mask).T.unsqueeze(-1).float()  # (T, B, 1)
        x = (x * valid).sum(dim=0) / (mask.sum(dim=1, keepdim=True) + 1e-6)

        return F.log_softmax(self.classifier(x), dim=1)
