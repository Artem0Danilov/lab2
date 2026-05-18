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
from src.kmeans import KMeansClustering

# The tests below check several aspects of a k-means implementation.
# They are intentionally strict enough to require students to write a
# reasonable implementation (not just a trivial stub). Tests use
# synthetic datasets (make_circles, make_moons) and the classic iris set.

def test_kmeans_not_constant():
    """Ensure labels are not constant (not all points in one cluster)."""
    X, _ = make_circles(n_samples=200, noise=0.05, factor=0.5, random_state=42)
    model = KMeansClustering(n_clusters=2, random_state = 42)
    labels = model.predict(X)
    assert labels.shape[0] == X.shape[0]
    # There must be at least 2 distinct labels
    assert len(set(labels)) > 1

def test_kmeans_cluster_count():
    """Ensure number of unique clusters equals requested n_clusters."""
    X, _ = make_moons(n_samples=200, noise=0.05, random_state = 42)
    model = KMeansClustering(n_clusters=2, random_state = 42)
    labels = model.predict(X)
    assert len(set(labels)) == 2

def test_kmeans_cluster_balance():
    """Prevent degenerate clustering where one cluster contains almost all points."""
    X, _ = make_moons(n_samples=300, noise=0.05, random_state = 42)
    model = KMeansClustering(n_clusters=3, random_state = 42)
    labels = model.predict(X)
    # Count cluster sizes and ensure no cluster is tiny compared to the largest.
    counts = np.bincount(labels)
    # If labels may contain negative (shouldn't for kmeans), convert to positives
    assert counts.size > 0, "no clusters found"
    assert counts.min() > 0.05 * counts.max(), f"Unbalanced clusters: {counts}"

def test_kmeans_quality_synthetic():
    """Evaluate clustering quality on synthetic shapes via silhouette and DB index."""
    X, _ = make_circles(n_samples=300, noise=0.05, factor=0.5, random_state = 42)
    model = KMeansClustering(n_clusters=2, random_state = 42)
    labels = model.predict(X)
    # silhouette_score requires at least 2 clusters and not all identical labels
    assert len(set(labels)) > 1, "kmeans produced a single cluster on synthetic data"
    sil = silhouette_score(X, labels)
    db = davies_bouldin_score(X, labels)
    assert sil > 0.2, f"Low silhouette: {sil}"
    assert db < 2.5, f"High Davies-Bouldin: {db}"

def test_kmeans_quality_iris():
    """Compare clustering with iris ground-truth using Rand indices and contingency matrix."""
    data = load_iris()
    X = data.data
    y_true = data.target

    idx = np.arange(X.shape[0])
    rng = RandomState(seed=42)
    rng.shuffle(idx)
    X, y_true = X[idx], y_true[idx]

    model = KMeansClustering(n_clusters=3, random_state = 42)
    labels = model.predict(X)
    # Validate shapes
    assert labels.shape[0] == X.shape[0]

    # Contingency matrix should have sensible shape; Rand indices give a score 0..1
    cm = contingency_matrix(y_true, labels)
    ri = rand_score(y_true, labels)
    ari = adjusted_rand_score(y_true, labels)
    assert cm.shape[0] >= 2
    assert ri >= 0.3, f"Low Rand index: {ri}"
    assert ari >= 0.1, f"Low Adjusted Rand index: {ari}"
