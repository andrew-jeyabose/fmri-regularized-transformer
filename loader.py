"""
Data loading utilities.

Loads parcellated rs-fMRI time-series and participant metadata.
Expects:
    participants.csv  — columns: subject, group (Patient/Control), patient_id
    <data_dir>/<subject>_timeseries.npy  — shape (nodes, T) or (T, nodes)
"""

import os
import numpy as np
import pandas as pd


def load_dataset(data_dir: str, participants_file: str) -> tuple:
    """
    Load fMRI time-series matrices and labels from disk.

    Automatically transposes matrices to (nodes, T) if loaded as (T, nodes).

    Args:
        data_dir          (str): Directory containing <subject>_timeseries.npy files.
        participants_file (str): Path to participants CSV.

    Returns:
        matrices   (list[np.ndarray]): Per-subject time-series (nodes, T).
        labels     (list[int]):         Binary labels (0=control, 1=epilepsy).
        groups     (list):              Subject/patient IDs for stratified splitting.
        max_length (int):               Maximum T across all subjects.
    """
    participants = pd.read_csv(participants_file)
    matrices, labels, groups = [], [], []
    max_length = 0

    for _, row in participants.iterrows():
        subj_id = row["subject"]
        label   = 1 if row["group"] == "Patient" else 0
        path    = os.path.join(data_dir, f"{subj_id}_timeseries.npy")

        if not os.path.exists(path):
            print(f"Warning: missing file {path}, skipping.")
            continue

        matrix = np.load(path)
        if matrix.shape[0] < matrix.shape[1]:   # (T, nodes) → (nodes, T)
            matrix = matrix.T

        matrices.append(matrix)
        labels.append(label)
        groups.append(row.get("patient_id", subj_id))
        max_length = max(max_length, matrix.shape[1])

    print(f"Loaded {len(matrices)} subjects | "
          f"Epilepsy: {sum(labels)} | Control: {len(labels) - sum(labels)} | "
          f"Max T: {max_length}")

    return matrices, labels, groups, max_length
