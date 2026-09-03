"""
Local reduction stage: collapsing the weighted candidate set into exactly
k final centers.

By this point, the candidate set produced by the oversampling stage is
small enough (typically a few thousand points at most, regardless of how
large the original dataset was) to fit comfortably in the memory of a single
machine. This module implements a weighted variant of the k-means++
sampling scheme, run entirely locally (no Spark operations), to reduce the
weighted candidate set down to exactly k centers. These become the initial
centers for the distributed Lloyd's iteration implemented in `lloyd.py`.
"""

from __future__ import annotations

import numpy as np


def weighted_kmeans_pp_local(
    candidate_array: np.ndarray,
    weights: np.ndarray,
    k: int,
    seed: int = 42,
) -> np.ndarray:
    """
    Reduce a weighted set of candidate points to exactly k centers.
    
    Args:
        candidate_array: Array of candidate points, shape
            (n_candidates, n_features).
        weights: Array of shape (n_candidates,), the weight of each
            candidate as produced by `weighting.compute_weights`.
        k: The desired number of output centers.
        seed: Random seed for reproducibility.

    Returns:
        An array of shape (k, n_features): the final set of initial centers
        to be handed off to Lloyd's iteration.
    """
    rng = np.random.default_rng(seed)
    n_candidates = len(candidate_array)

    first_index = rng.choice(n_candidates, p=weights / weights.sum())
    selected_centers = [candidate_array[first_index]]

    # running minimum squared distance of each candidate to the closest center chosen so far
    min_sq_dists = np.sum((candidate_array - candidate_array[first_index]) ** 2, axis=1)

    for _ in range(1, k):
        selection_probabilities = min_sq_dists * weights
        selection_probabilities = selection_probabilities / selection_probabilities.sum()

        next_index = rng.choice(n_candidates, p=selection_probabilities)
        next_center = candidate_array[next_index]
        selected_centers.append(next_center)

        # update the running minimum ONLY against the newly added center (vectorized)
        new_dists = np.sum((candidate_array - next_center) ** 2, axis=1)
        min_sq_dists = np.minimum(min_sq_dists, new_dists)

    return np.stack(selected_centers)
