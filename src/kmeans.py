import numpy as np

class KMeansClustering:
    """
    KMeansClustering: skeleton for k-means algorithm implementation.

    This class is a template students must fill in. Current behavior is a
    *placeholder* and intentionally simplistic so tests fail until the
    student implements the algorithm.

    **Expected behavior (not implemented in this template):**
    - Initialization stores parameters (n_clusters, max_iter, random_state).
    - `predict(X)` runs the k-means algorithm and returns integer labels
      in range [0, n_clusters-1] for each input sample.
    - Labels must be reproducible with the same random_state.
    - Returned array length must equal number of input samples.

    **Notes for students (implementation hints):**
    - Typical steps: initialize centers (random or k-means++)
    - Loop:
        - assign each point to nearest center,
        - recompute centers as cluster means,
        - check convergence or reach max_iter.
    - Use numpy vectorized operations for speed.
    - Handle empty clusters (reinitialize center or skip).
    - Ensure deterministic behavior given `random_state`.
    """

    def __init__(self, n_clusters: int = 2, max_iter: int = 100, random_state: int = 42):
        """Initialize and store parameters for the algorithm.

        Parameters
        ----------
        n_clusters : int
            Number of clusters to find.
        max_iter : int
            Maximum number of iterations allowed.
        random_state : int
            Seed for RNG to ensure reproducibility.
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        # You can add fields for centers, inertia, etc. when implementing
        # the algorithm.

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
            Students must replace this stub with a real clustering result.
        """
        # Guard: if input is empty, return empty array of ints
        if X is None or X.shape[0] == 0:
            return np.zeros(0, dtype=int)
        # Placeholder: assign all samples to cluster 0
        return np.zeros(X.shape[0], dtype=int)
