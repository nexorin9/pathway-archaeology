"""
Clustering module for clinical pathway deviation analysis.
Supports DBSCAN (density-based) and KMeans clustering with evaluation metrics.
"""
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Optional
from dataclasses import dataclass


@dataclass
class ClusterResult:
    """Container for clustering results."""
    labels: np.ndarray
    algorithm: str
    n_clusters: int
    n_outliers: int
    silhouette_score: Optional[float]
    davies_bouldin_score: Optional[float]
    feature_matrix: np.ndarray
    eps: Optional[float] = None
    optimal_k: Optional[int] = None


class DBSCANClusterer:
    """
    DBSCAN clustering with automatic eps tuning via k-distance graph.
    Eps is auto-tuned when fit_predict is called.
    """

    def __init__(self, min_samples: int = 5):
        self.min_samples = min_samples
        self.eps: float = 0.5
        self.labels_: Optional[np.ndarray] = None
        self.core_sample_indices_: Optional[np.ndarray] = None

    def _compute_k_distance(self, X: np.ndarray) -> np.ndarray:
        """Compute k-distance for each point (distance to k-th nearest neighbor)."""
        nn = NearestNeighbors(n_neighbors=self.min_samples)
        nn.fit(X)
        distances, _ = nn.kneighbors(X)
        return np.sort(distances[:, self.min_samples - 1])

    def _find_eps_elbow(self, k_distances: np.ndarray) -> float:
        """Find eps using the elbow method on k-distance graph."""
        n = len(k_distances)
        if n < 10:
            return 0.5

        # Use percentile-based elbow detection
        # Find the "knee" point where gradient changes most
        diffs = np.diff(k_distances)
        # Weight by absolute distance to find significant changes
        weighted_diffs = diffs * k_distances[1:]
        elbow_idx = int(np.argmax(weighted_diffs) * 0.7)  # conservative estimate
        elbow_idx = max(1, min(elbow_idx, n - 2))
        eps = float(k_distances[elbow_idx])
        return max(0.1, min(eps, 10.0))

    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        """
        Auto-tune eps via k-distance graph and fit DBSCAN.
        Returns ClusterResult with labels and metrics.
        """
        # Auto-tune eps from k-distance graph
        k_distances = self._compute_k_distance(X)
        self.eps = self._find_eps_elbow(k_distances)

        # Fit DBSCAN
        dbscan = DBSCAN(eps=self.eps, min_samples=self.min_samples)
        self.labels_ = dbscan.fit_predict(X)
        self.core_sample_indices_ = dbscan.core_sample_indices_

        # Compute metrics
        labels = self.labels_
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_outliers = int(np.sum(labels == -1))

        if n_clusters > 1 and n_outliers < len(labels):
            mask = labels != -1
            if np.sum(mask) > n_clusters:
                sil_score = float(silhouette_score(X[mask], labels[mask]))
                db_score = float(davies_bouldin_score(X[mask], labels[mask]))
            else:
                sil_score = None
                db_score = None
        else:
            sil_score = None
            db_score = None

        return ClusterResult(
            labels=self.labels_,
            algorithm="DBSCAN",
            n_clusters=n_clusters,
            n_outliers=n_outliers,
            silhouette_score=sil_score,
            davies_bouldin_score=db_score,
            feature_matrix=X,
            eps=self.eps,
        )

    def get_eps(self) -> float:
        """Return the auto-tuned eps value."""
        return self.eps

    def get_k_distance_plot_data(self, X: np.ndarray) -> np.ndarray:
        """Return k-distance values for plotting."""
        return self._compute_k_distance(X)


class KMeansClusterer:
    """
    KMeans clustering with elbow method to find optimal k.
    Optimal k is auto-determined when fit_predict is called.
    """

    def __init__(self, max_k: int = 10):
        self.max_k = max_k
        self.optimal_k: int = 5
        self.inertias_: list[float] = []
        self.labels_: Optional[np.ndarray] = None
        self.silhouette_scores_: list[float] = []

    def _compute_elbow(self, X: np.ndarray) -> int:
        """Find optimal k using elbow method (within-cluster sum of squares)."""
        self.inertias_ = []
        self.silhouette_scores_ = []
        k_range = range(2, min(self.max_k + 1, len(X)))

        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(X)
            self.inertias_.append(float(kmeans.inertia_))
            if k < len(X):
                self.silhouette_scores_.append(float(silhouette_score(X, kmeans.labels_)))

        # Find elbow using second derivative (curvature)
        if len(self.inertias_) < 3:
            return 2

        # Normalize inertias for comparable curvature
        inertias_norm = np.array(self.inertias_)
        inertias_norm = (inertias_norm - inertias_norm.min()) / (inertias_norm.max() - inertias_norm.min() + 1e-10)
        k_vals = np.array(list(k_range))

        # Compute second derivative
        diffs1 = np.diff(inertias_norm)
        diffs2 = np.diff(diffs1)
        # Elbow at maximum curvature (most negative second derivative)
        elbow_idx = int(np.argmin(diffs2))
        optimal_k = int(list(k_range)[elbow_idx])
        return max(2, optimal_k)

    def fit_predict(self, X: np.ndarray) -> ClusterResult:
        """
        Auto-find optimal k using elbow method and fit KMeans.
        Returns ClusterResult with labels and metrics.
        """
        self.optimal_k = self._compute_elbow(X)

        # Fit final KMeans with optimal k
        kmeans = KMeans(n_clusters=self.optimal_k, random_state=42, n_init=10)
        self.labels_ = kmeans.fit_predict(X)

        # Compute metrics
        n_clusters = self.optimal_k
        n_outliers = 0  # KMeans doesn't produce outliers

        if n_clusters > 1 and len(X) > n_clusters:
            sil_score = float(silhouette_score(X, self.labels_))
            db_score = float(davies_bouldin_score(X, self.labels_))
        else:
            sil_score = None
            db_score = None

        return ClusterResult(
            labels=self.labels_,
            algorithm="KMeans",
            n_clusters=n_clusters,
            n_outliers=n_outliers,
            silhouette_score=sil_score,
            davies_bouldin_score=db_score,
            feature_matrix=X,
            optimal_k=self.optimal_k,
        )

    def get_optimal_k(self) -> int:
        """Return the optimal k found by elbow method."""
        return self.optimal_k

    def get_inertias(self) -> list[float]:
        """Return inertia values for elbow plot."""
        return self.inertias_


class ClusterEvaluator:
    """
    Evaluate clustering results using multiple metrics.
    """

    def __init__(self):
        self.metrics: Optional[dict] = None

    def evaluate(self, result: ClusterResult) -> dict:
        """
        Compute evaluation metrics for clustering result.
        """
        labels = result.labels
        X = result.feature_matrix

        metrics = {
            "algorithm": result.algorithm,
            "n_clusters": result.n_clusters,
            "n_outliers": result.n_outliers,
            "outlier_ratio": float(np.sum(labels == -1) / len(labels)) if len(labels) > 0 else 0.0,
            "silhouette_score": result.silhouette_score,
            "davies_bouldin_score": result.davies_bouldin_score,
            "cluster_sizes": {},
        }

        # Cluster size distribution
        unique_labels = set(labels)
        for label in unique_labels:
            size = int(np.sum(labels == label))
            metrics["cluster_sizes"][int(label)] = size

        # Store for later reference
        self.metrics = metrics
        return metrics

    def print_evaluation(self, result: ClusterResult) -> str:
        """Generate a human-readable evaluation report."""
        metrics = self.evaluate(result)

        lines = [
            f"=== Cluster Evaluation ({metrics['algorithm']}) ===",
            f"Number of clusters: {metrics['n_clusters']}",
            f"Number of outliers: {metrics['n_outliers']} ({metrics['outlier_ratio']:.1%})",
        ]

        if result.eps is not None:
            lines.append(f"DBSCAN eps (auto-tuned): {result.eps:.4f}")
        if result.optimal_k is not None:
            lines.append(f"KMeans optimal k (elbow): {result.optimal_k}")

        lines.append(
            f"Silhouette Score: {metrics['silhouette_score']:.4f}"
            if metrics['silhouette_score'] is not None
            else "Silhouette Score: N/A"
        )
        lines.append(
            f"Davies-Bouldin Score: {metrics['davies_bouldin_score']:.4f}"
            if metrics['davies_bouldin_score'] is not None
            else "Davies-Bouldin Score: N/A"
        )
        lines.append("Cluster Sizes:")

        for label, size in sorted(metrics['cluster_sizes'].items()):
            label_str = "Outliers" if label == -1 else f"Cluster {label}"
            lines.append(f"  {label_str}: {size}")

        return "\n".join(lines)


@dataclass
class ClusterSummaryData:
    """Summary statistics for a single cluster."""
    cluster_id: int
    size: int
    deviation_type_dist: dict
    severity_dist: dict
    pathway_dist: dict
    dominant_deviation_type: str
    dominant_severity: str
    sample_indices: list


class ClusterSummaryGenerator:
    """
    Generate summary statistics for each cluster.
    """

    def __init__(self):
        self.summaries: list[ClusterSummaryData] = []
        self.df: Optional[pd.DataFrame] = None

    def generate(self, df: pd.DataFrame, result: ClusterResult) -> list[ClusterSummaryData]:
        """
        Generate summary for each cluster from the deviation dataframe.
        """
        self.df = df.copy()
        self.summaries = []

        unique_labels = set(result.labels)

        for label in unique_labels:
            if label == -1:
                continue  # Skip outlier summary here

            mask = result.labels == label
            cluster_df = self.df[mask]

            if len(cluster_df) == 0:
                continue

            # Deviation type distribution
            dev_type_counts = cluster_df["deviation_type"].value_counts()
            dev_type_dist = {str(k): int(v) for k, v in dev_type_counts.to_dict().items()}
            dominant_dev_type = str(dev_type_counts.idxmax()) if len(dev_type_counts) > 0 else ""

            # Severity distribution
            sev_counts = cluster_df["severity"].value_counts()
            sev_dist = {str(k): int(v) for k, v in sev_counts.to_dict().items()}
            dominant_sev = str(sev_counts.idxmax()) if len(sev_counts) > 0 else ""

            # Pathway distribution
            pathway_counts = cluster_df["pathway_name"].value_counts()
            pathway_dist = {str(k): int(v) for k, v in pathway_counts.to_dict().items()}

            # Sample indices (first 5)
            sample_indices = list(cluster_df.index[:5].tolist())

            summary = ClusterSummaryData(
                cluster_id=int(label),
                size=int(len(cluster_df)),
                deviation_type_dist=dev_type_dist,
                severity_dist=sev_dist,
                pathway_dist=pathway_dist,
                dominant_deviation_type=dominant_dev_type,
                dominant_severity=dominant_sev,
                sample_indices=sample_indices,
            )
            self.summaries.append(summary)

        return self.summaries

    def get_cluster_summary(self, cluster_id: int) -> Optional[ClusterSummaryData]:
        """Get summary for a specific cluster."""
        for s in self.summaries:
            if s.cluster_id == cluster_id:
                return s
        return None

    def print_summaries(self) -> str:
        """Generate a human-readable summary report."""
        lines = ["=== Cluster Summaries ==="]

        for summary in self.summaries:
            lines.append(f"\nCluster {summary.cluster_id} (size={summary.size}):")
            lines.append(f"  Dominant deviation type: {summary.dominant_deviation_type}")
            lines.append(f"  Dominant severity: {summary.dominant_severity}")
            lines.append(f"  Deviation Types: {summary.deviation_type_dist}")
            lines.append(f"  Severity Distribution: {summary.severity_dist}")
            lines.append(f"  Pathways: {summary.pathway_dist}")
            lines.append(f"  Sample Indices: {summary.sample_indices}")

        return "\n".join(lines)


class ClusterVisualizer:
    """
    Visualize clusters using PCA and t-SNE dimensionality reduction.
    """

    def __init__(self, figsize: tuple[int, int] = (10, 8)):
        self.figsize = figsize

    def _reduce_dimensions(self, X: np.ndarray, method: str = "pca") -> np.ndarray:
        """Reduce feature matrix to 2D for visualization."""
        if X.shape[1] > 2:
            if method == "pca":
                reducer = PCA(n_components=2, random_state=42)
            elif method == "tsne":
                perplexity = min(30, max(5, len(X) - 1))
                reducer = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            else:
                raise ValueError(f"Unknown reduction method: {method}")
            return reducer.fit_transform(X)
        return X[:, :2]

    def plot_clusters(
        self,
        X: np.ndarray,
        labels: np.ndarray,
        title: str,
        output_path: Optional[str] = None,
        method: str = "pca",
    ) -> plt.Figure:
        """Plot clusters in 2D space."""
        X_2d = self._reduce_dimensions(X, method)

        unique_labels = sorted(set(labels))
        n_colors = len(unique_labels)
        cmap = plt.cm.tab10 if n_colors <= 10 else plt.cm.tab20
        colors = cmap(np.linspace(0, 1, n_colors))
        color_map = {label: colors[i] for i, label in enumerate(unique_labels)}

        fig, ax = plt.subplots(figsize=self.figsize)

        for label in unique_labels:
            mask = labels == label
            color = color_map[label]
            if label == -1:
                marker = "x"
                label_str = "Outlier"
                alpha = 0.5
                s = 30
            else:
                marker = "o"
                label_str = f"Cluster {label}"
                alpha = 0.7
                s = 50

            ax.scatter(
                X_2d[mask, 0],
                X_2d[mask, 1],
                c=[color],
                marker=marker,
                label=label_str,
                alpha=alpha,
                s=s,
            )

        ax.set_title(title)
        ax.set_xlabel(f"{method.upper()} Component 1")
        ax.set_ylabel(f"{method.upper()} Component 2")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_elbow(
        self,
        inertias: list[float],
        output_path: Optional[str] = None,
        k_start: int = 2,
    ) -> plt.Figure:
        """Plot elbow curve for KMeans."""
        fig, ax = plt.subplots(figsize=self.figsize)
        k_range = range(k_start, k_start + len(inertias))
        ax.plot(list(k_range), inertias, "bo-", linewidth=2, markersize=8)
        ax.set_xlabel("Number of Clusters (k)")
        ax.set_ylabel("Inertia (Within-Cluster Sum of Squares)")
        ax.set_title("Elbow Method for Optimal k")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")

        return fig

    def plot_k_distance(
        self,
        k_distances: np.ndarray,
        output_path: Optional[str] = None,
        elbow_eps: Optional[float] = None,
    ) -> plt.Figure:
        """Plot k-distance graph for DBSCAN eps selection."""
        fig, ax = plt.subplots(figsize=self.figsize)
        ax.plot(range(len(k_distances)), sorted(k_distances), "b-", linewidth=2)
        ax.set_xlabel("Points (sorted by distance)")
        ax.set_ylabel("k-Distance")
        ax.set_title("K-Distance Graph for DBSCAN eps Selection")
        ax.grid(True, alpha=0.3)

        if elbow_eps is not None:
            # Find the index where k-distance crosses elbow_eps
            sorted_dists = sorted(k_distances)
            for idx, d in enumerate(sorted_dists):
                if d >= elbow_eps:
                    ax.axvline(x=idx, color="r", linestyle="--", label=f"eps={elbow_eps:.3f}")
                    break
            ax.legend()

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches="tight")

        return fig


def cluster_deviations(
    features: np.ndarray,
    algorithm: str = "dbscan",
    min_samples: int = 5,
    max_k: int = 10,
    output_dir: Optional[str] = None,
) -> ClusterResult:
    """
    Convenience function to cluster deviation features.

    Args:
        features: Feature matrix from encoder
        algorithm: 'dbscan' or 'kmeans'
        min_samples: Min samples for DBSCAN
        max_k: Max k for KMeans elbow method
        output_dir: Optional directory to save visualization plots

    Returns:
        ClusterResult with labels and metrics
    """
    import os

    if algorithm.lower() == "dbscan":
        clusterer = DBSCANClusterer(min_samples=min_samples)
        result = clusterer.fit_predict(features)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

            visualizer = ClusterVisualizer()

            # Plot k-distance graph with elbow
            k_dist = clusterer.get_k_distance_plot_data(features)
            visualizer.plot_k_distance(
                k_dist,
                os.path.join(output_dir, "k_distance.png"),
                elbow_eps=clusterer.get_eps(),
            )

            # Plot PCA visualization
            visualizer.plot_clusters(
                features,
                result.labels,
                f"DBSCAN Clustering (eps={clusterer.get_eps():.3f})",
                os.path.join(output_dir, "clusters_pca.png"),
                method="pca",
            )

            # Plot t-SNE visualization
            visualizer.plot_clusters(
                features,
                result.labels,
                f"DBSCAN Clustering (t-SNE)",
                os.path.join(output_dir, "clusters_tsne.png"),
                method="tsne",
            )

    elif algorithm.lower() == "kmeans":
        clusterer = KMeansClusterer(max_k=max_k)
        result = clusterer.fit_predict(features)

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

            visualizer = ClusterVisualizer()

            # Plot elbow curve
            visualizer.plot_elbow(
                clusterer.get_inertias(),
                os.path.join(output_dir, "elbow.png"),
            )

            # Plot PCA visualization
            visualizer.plot_clusters(
                features,
                result.labels,
                f"KMeans Clustering (k={clusterer.get_optimal_k()})",
                os.path.join(output_dir, "clusters_pca.png"),
                method="pca",
            )

            # Plot t-SNE visualization
            visualizer.plot_clusters(
                features,
                result.labels,
                f"KMeans Clustering (t-SNE)",
                os.path.join(output_dir, "clusters_tsne.png"),
                method="tsne",
            )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. Use 'dbscan' or 'kmeans'.")

    return result
