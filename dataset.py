"""
Dataset and Augmentation for rs-fMRI Classification.

Data format expected:
    participants.csv  — columns: subject, group (Patient/Control), patient_id
    <data_dir>/<subject>_timeseries.npy  — shape: (nodes, T) or (T, nodes)
                                           (automatically transposed if needed)

fMRI_Augmenter:
    Applied only during training. Three stochastic augmentations:
    1. Time warping: Interpolate signal at a random temporal scale (0.8–1.2×),
       then resample back to original length. Simulates variability in
       haemodynamic response timing across subjects.
    2. Adaptive noise: Low-magnitude Gaussian noise (σ ∈ [0.005, 0.02]).
       Simulates scanner noise without distorting functional signal.
    3. Structured masking: Random binary mask (10–30% dropout rate).
       Simulates missing or corrupted frames.

fMRI_Dataset:
    Handles variable-length time series via smart padding to max_length:
    - Zero padding, edge padding, or mean-value padding (sampled randomly
      per sample to prevent the model from learning a single padding artefact).
    - Returns an attention mask (1=valid, 0=padded) alongside data.

Data privacy note:
    No patient data is included in this repository. participants.csv and
    .npy time-series files remain on secure institutional storage under
    IRB approval.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class fMRI_Augmenter:
    """
    Stochastic data augmentation for rs-fMRI time-series matrices.

    Args:
        p (float): Probability of applying each augmentation. Default: 0.5.
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def __call__(self, matrix: np.ndarray) -> np.ndarray:
        if np.random.rand() < self.p:
            matrix = self._time_warp(matrix, np.random.uniform(0.8, 1.2))
        if np.random.rand() < self.p:
            matrix = matrix + np.random.normal(0, np.random.uniform(0.005, 0.02),
                                                matrix.shape)
        if np.random.rand() < self.p:
            mask = np.random.binomial(1, 1 - np.random.uniform(0.1, 0.3),
                                      size=matrix.shape)
            matrix = matrix * mask
        return matrix

    @staticmethod
    def _time_warp(matrix: np.ndarray, factor: float) -> np.ndarray:
        """Interpolate to a warped length, then resample back to original."""
        n_nodes, T = matrix.shape
        T_warped   = int(T * factor)
        warped     = np.zeros((n_nodes, T_warped))

        for i in range(n_nodes):
            warped[i] = np.interp(
                np.linspace(0, T - 1, T_warped), np.arange(T), matrix[i]
            )

        if factor > 1:  # Downsample: pick T evenly-spaced indices
            idx = np.sort(np.random.choice(T_warped, T, replace=False))
            return warped[:, idx]
        else:           # Upsample: interpolate back to T
            return np.array([
                np.interp(np.arange(T),
                          np.linspace(0, T - 1, T_warped),
                          warped[i])
                for i in range(n_nodes)
            ])


class fMRI_Dataset(Dataset):
    """
    Dataset yielding padded fMRI time-series tensors with attention masks.

    Args:
        matrices   (list[np.ndarray]): List of (num_nodes, T) arrays.
        labels     (list[int]):         Binary labels (0=control, 1=epilepsy).
        max_length (int):               Pad/truncate all sequences to this length.
        groups     (list, optional):    Subject IDs for stratified splitting.
        augmenter  (fMRI_Augmenter, optional): Applied per sample during training.
    """

    def __init__(
        self,
        matrices:   list,
        labels:     list,
        max_length: int,
        groups:     list = None,
        augmenter:  fMRI_Augmenter = None,
    ):
        self.matrices   = matrices
        self.labels     = labels
        self.max_length = max_length
        self.groups     = groups
        self.augmenter  = augmenter

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        matrix = self.matrices[idx].copy()

        if self.augmenter is not None:
            matrix = self.augmenter(matrix)

        # Pad or truncate to max_length
        T = matrix.shape[1]
        if T < self.max_length:
            pad = self.max_length - T
            mode = np.random.choice(["zero", "edge", "mean"])
            if mode == "zero":
                matrix = np.pad(matrix, ((0, 0), (0, pad)))
            elif mode == "edge":
                matrix = np.pad(matrix, ((0, 0), (0, pad)), mode="edge")
            else:
                matrix = np.pad(matrix, ((0, 0), (0, pad)),
                                mode="constant", constant_values=matrix.mean())
        else:
            matrix = matrix[:, :self.max_length]

        # Build attention mask
        mask = np.zeros(self.max_length)
        mask[:min(T, self.max_length)] = 1.0

        return {
            "data":  torch.FloatTensor(matrix),
            "mask":  torch.FloatTensor(mask),
            "label": torch.tensor(self.labels[idx], dtype=torch.long),
            "group": self.groups[idx] if self.groups is not None else -1,
        }
