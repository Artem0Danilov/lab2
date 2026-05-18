import numpy as np
from numpy.random import RandomState
from sklearn.datasets import make_circles, make_moons, load_iris
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
    rand_score,
)
from sklearn.metrics.cluster import (
    contingency_matrix,
)
from src.dbscan import DBSCANClustering

# Tests for DBSCAN: expected to find density-based clusters; more than one cluster.
# DBSCAN often produces noise-label -1; tests account for this when counting clusters.

def test_dbscan_not_constant():
    """DBSCAN should not return a single constant label for all samples."""
    X, _ = make_moons(n_samples=300, noise=0.05, random_state=42)
    model = DBSCANClustering(eps=0.3, min_samples=7)
    labels = model.predict(X)
    assert labels.shape[0] == X.shape[0]
    assert len(set(labels)) > 1

def test_dbscan_more_than_one_cluster():
    """Ensure DBSCAN discovers more than one cluster (if data allows)."""
    X, _ = make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=42)
    model = DBSCANClustering(eps=0.3, min_samples=7)
    labels = model.predict(X)
    # Filter out noise labels (-1) for size checks
    non_noise = labels[labels >= 0]
    unique = set(non_noise)
    assert len(unique) > 1

def test_dbscan_cluster_balance():
    """Prevent degenerate DBSCAN result where one cluster contains nearly all points."""
    X, _ = make_moons(n_samples=300, noise=0.05, random_state=42)
    model = DBSCANClustering(eps=0.3, min_samples=7)
    labels = model.predict(X)
    # Filter out noise labels (-1) for size checks
    non_noise = labels[labels >= 0]
    assert non_noise.size != 0, "DBSCAN produced only noise labels"
    counts = np.bincount(non_noise)
    assert counts.min() > 0.05 * counts.max(), f"Unbalanced clusters: {counts}"

def test_dbscan_quality_synthetic():
    """Evaluate DBSCAN quality on synthetic shapes with silhouette and DB index."""
    X, _ = make_circles(n_samples=300, noise=0.05, factor=0.5, random_state=22)
    model = DBSCANClustering(eps=0.3, min_samples=7)
    labels = model.predict(X)
    non_noise_labels = labels[labels >= 0]
    # For silhouette and DB index we need at least 2 clusters (non-noise)
    assert len(set(non_noise_labels)) > 1, "DBSCAN produced <2 clusters on synthetic data"
    sil = silhouette_score(X[labels >= 0], non_noise_labels)
    db = davies_bouldin_score(X[labels >= 0], non_noise_labels)
    assert sil > 0.2, f"Low silhouette: {sil}"
    assert db < 2.5, f"High Davies-Bouldin: {db}"

def test_dbscan_quality_iris():
    """Evaluate DBSCAN clusters vs iris ground-truth using Rand indices and contingency matrix."""
    data = load_iris()
    X = data.data
    y_true = data.target

    idx = np.arange(X.shape[0])
    rng = RandomState(seed=42)
    rng.shuffle(idx)
    X, y_true = X[idx], y_true[idx]

    model = DBSCANClustering(eps=0.3, min_samples=5)
    labels = model.predict(X)
    # Compare only non-noise points for indices
    non_noise_idx = labels >= 0
    assert non_noise_idx.sum() > 1, "Too few non-noise points to evaluate on iris"

    cm = contingency_matrix(y_true[non_noise_idx], labels[non_noise_idx])
    ri = rand_score(y_true[non_noise_idx], labels[non_noise_idx])
    ari = adjusted_rand_score(y_true[non_noise_idx], labels[non_noise_idx])
    assert cm.shape[0] >= 2
    assert ri >= 0.3, f"Low Rand index: {ri}"
    assert ari >= 0.1, f"Low Adjusted Rand index: {ari}"
