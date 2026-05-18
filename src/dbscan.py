import numpy as np

class DBSCANClustering:
    """
    DBSCANClustering: skeleton for DBSCAN algorithm implementation.

    This class is a template students must fill in. Current behavior is a
    *placeholder* and intentionally simplistic so tests fail until the
    student implements the algorithm.

    **Expected behavior (not implemented in this template):**
    - Initialization stores parameters (eps, min_samples).
    - `predict(X)` runs DBSCAN and returns integer labels for each sample.
    - Noise points may be labeled with -1 (common convention).
    - Labels for core clusters should be integers (0..k-1 or any consistent numbering).
    - Algorithm should discover clusters of arbitrary shape (unlike k-means).

    **Notes for students (implementation hints):**
    - Typical steps: for each point find neighbors within eps, expand clusters
      from core points with >= min_samples neighbors.
    - Use efficient neighbor search (KDTree / BallTree) or pairwise distances.
    - Respect the convention: return -1 for noise or outliers.
    - Ensure deterministic behavior when applicable.
    """

    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        """Store DBSCAN parameters.

        Parameters
        ----------
        eps : float
            Radius of neighborhood for density estimation.
        min_samples : int
            Minimum number of points required to form a dense region.
        """
        self.eps = eps
        self.min_samples = min_samples
        # You may add other internal fields for visited flags, labels, etc.

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Placeholder clustering: returns zero labels for all samples.

        Parameters
        ----------
        X : np.ndarray
            Input data of shape (n_samples, n_features).

        Returns
        -------
        labels : np.ndarray
            Integer numpy array of shape (n_samples,), currently all zeros.
            Convention for noise (-1) is not used in this stub; students may
            choose to use -1 for noise in their implementation.
        """
        if X is None or X.shape[0] == 0:
            return np.zeros(0, dtype=int)
        # Placeholder: assign all samples to cluster 0 (no noise)
        return np.zeros(X.shape[0], dtype=int)
