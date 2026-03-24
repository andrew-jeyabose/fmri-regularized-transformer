"""
Connectivity Analysis and Biomarker Extraction.

ConnectivityAnalyzer:
    Computes functional connectivity matrices (Pearson correlation) from
    rs-fMRI time series, identifies discriminative connections between
    epilepsy and control groups via two-sample t-tests with Bonferroni
    correction, and generates biomarker visualisations.

Biomarkers extracted:
    - Top hyperconnected connections (strongest positive correlations in epilepsy)
    - Top hypoconnected connections (strongest negative correlations)
    - Hub regions (nodes with highest total connection strength)
    - Network-level within-network connectivity
    - Brain connectivity plots via Nilearn (falls back to matrix plot if unavailable)

Atlas:
    Schaefer 2018 200-ROI 7-network parcellation (loaded via Nilearn).
    Falls back to approximate coordinates if Nilearn is unavailable.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import ttest_ind

try:
    from nilearn import datasets, image, plotting
    from nilearn.plotting import find_parcellation_cut_coords
    NILEARN_AVAILABLE = True
except ImportError:
    NILEARN_AVAILABLE = False


def load_schaefer_atlas() -> tuple:
    """
    Load Schaefer 200-ROI atlas coordinates and network labels.

    Returns:
        coords          (np.ndarray): MNI coordinates. Shape (200, 3).
        network_labels  (list[str]):  Yeo 7-network label per ROI.
        region_labels   (list[str]):  Full region name per ROI.
    """
    if NILEARN_AVAILABLE:
        try:
            atlas  = datasets.fetch_atlas_schaefer_2018(n_rois=200, yeo_networks=7)
            img    = image.load_img(atlas.maps)
            coords = find_parcellation_cut_coords(img)
            labels = [
                (l.decode("utf-8") if isinstance(l, bytes) else l)
                for l in atlas.labels
            ][:200]
            while len(labels) < 200:
                labels.append(f"Region_{len(labels)}")

            network_labels = []
            for lbl in labels:
                parts = lbl.split("_")
                network_labels.append(parts[2] if len(parts) >= 3 else "Unknown")

            return coords, network_labels, labels
        except Exception as e:
            print(f"Could not load Schaefer atlas from Nilearn: {e}")

    # Fallback: approximate coordinates and Yeo 7 network sizes
    print("Using approximate Schaefer atlas coordinates.")
    np.random.seed(42)
    coords = [[
        np.random.uniform(-70, 70),
        np.random.uniform(-100, 70),
        np.random.uniform(-50, 80),
    ] for _ in range(200)]

    networks     = ["Visual", "Somatomotor", "DorsAttn", "SalVentAttn",
                    "Limbic", "Cont", "Default"]
    network_sizes = [28, 30, 24, 22, 14, 28, 54]
    network_labels, region_labels = [], []
    for net, size in zip(networks, network_sizes):
        for _ in range(size):
            network_labels.append(net)
            region_labels.append(f"Region_{len(region_labels)+1}_{net}")

    return np.array(coords), network_labels, region_labels


class ConnectivityAnalyzer:
    """
    Functional connectivity analysis for rs-fMRI time-series data.

    Args:
        coords         (np.ndarray): MNI coordinates (200, 3).
        network_labels (list[str]):  Network label per ROI.
        region_labels  (list[str]):  Region name per ROI.
    """

    def __init__(
        self,
        coords:         np.ndarray,
        network_labels: list,
        region_labels:  list,
    ):
        self.coords         = coords
        self.network_labels = list(network_labels)
        self.region_labels  = list(region_labels)

    def compute_connectivity_matrices(
        self, time_series_list: list
    ) -> np.ndarray:
        """Pearson correlation matrices for a list of (nodes, T) arrays."""
        matrices = []
        for ts in time_series_list:
            cm = np.corrcoef(ts)
            cm = np.nan_to_num(cm, nan=0.0, posinf=1.0, neginf=-1.0)
            matrices.append(cm)
        return np.array(matrices)

    def find_discriminative_connections(
        self,
        epilepsy_matrices: np.ndarray,
        control_matrices:  np.ndarray,
        p_threshold:       float = 0.05,
    ) -> tuple:
        """
        Two-sample t-test per connection with Bonferroni correction.

        Returns:
            significant_mask (np.ndarray bool): Significant connections.
            p_values         (np.ndarray):      Uncorrected p-values.
            t_stats          (np.ndarray):      T-statistics.
        """
        n = epilepsy_matrices.shape[1]
        p_values = np.ones((n, n))
        t_stats  = np.zeros((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                t, p = ttest_ind(epilepsy_matrices[:, i, j],
                                 control_matrices[:,  i, j])
                p_values[i, j] = p_values[j, i] = p
                t_stats[i, j]  = t_stats[j, i]  = t

        n_comp = (n * (n - 1)) // 2
        return p_values < (p_threshold / n_comp), p_values, t_stats

    def compute_network_connectivity(
        self, connectivity_matrix: np.ndarray
    ) -> np.ndarray:
        """Mean within- and between-network connectivity."""
        unique_networks = list(set(self.network_labels))
        n = len(unique_networks)
        matrix = np.zeros((n, n))

        for i, net1 in enumerate(unique_networks):
            for j, net2 in enumerate(unique_networks):
                nodes1 = [k for k, nl in enumerate(self.network_labels) if nl == net1]
                nodes2 = [k for k, nl in enumerate(self.network_labels) if nl == net2]
                if nodes1 and nodes2:
                    try:
                        sub = connectivity_matrix[np.ix_(nodes1, nodes2)]
                        matrix[i, j] = sub.mean()
                    except IndexError:
                        pass
        return matrix

    def plot_connectivity_matrix(
        self,
        conn_matrix: np.ndarray,
        title:       str = "Connectivity Matrix",
        save_path:   str = None,
    ) -> None:
        plt.figure(figsize=(10, 8))
        sns.heatmap(conn_matrix, cmap="RdBu_r", center=0,
                    square=True, cbar_kws={"label": "Correlation"})
        plt.title(title)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

    def plot_top_connections_brain(
        self,
        conn_matrix:  np.ndarray,
        title:        str = "Top Brain Connections",
        n_connections: int = 10,
        save_path:    str = None,
    ) -> None:
        """Plot top N connections on brain surface (Nilearn) or as matrix."""
        if not NILEARN_AVAILABLE:
            self.plot_connectivity_matrix(conn_matrix, title, save_path)
            return

        n = conn_matrix.shape[0]
        tri_i, tri_j = np.triu_indices(n, k=1)
        tri_vals     = conn_matrix[tri_i, tri_j]

        top_pos = np.argsort(tri_vals)[-(n_connections // 2):]
        top_neg = np.argsort(tri_vals)[:n_connections // 2]
        top_idx = np.concatenate([top_neg, top_pos])

        sparse = np.zeros_like(conn_matrix)
        for idx in top_idx:
            i, j = tri_i[idx], tri_j[idx]
            sparse[i, j] = sparse[j, i] = conn_matrix[i, j]

        fig = plt.figure(figsize=(20, 5))
        for k, view in enumerate(["lateral", "medial", "dorsal", "ventral"]):
            plt.subplot(1, 4, k + 1)
            plotting.plot_connectome(
                sparse, self.coords,
                display_mode=view,
                title=f"{title} — {view.capitalize()}",
                node_size=25,
                edge_vmax=np.max(np.abs(tri_vals)),
                edge_vmin=-np.max(np.abs(tri_vals)),
                edge_threshold=0,
                colorbar=(k == 3),
                node_color="orange",
                edge_cmap="RdBu_r",
            )
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
