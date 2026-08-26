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

    This mirrors the sequential k-means++ sampling scheme, with one
    difference: the probability of selecting a given candidate as the next
    center is proportional to both its squared distance to the closest
    already-selected center *and* its weight (how many original data points
    it represents). A heavily-weighted candidate behaves as if it were
    repeated `weight` times in an unweighted k-means++ run.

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

    for _ in range(1, k):
        squared_dists_to_nearest = np.array([
            min(np.sum((point - center) ** 2) for center in selected_centers)
            for point in candidate_array
        ])
        selection_probabilities = squared_dists_to_nearest * weights
        selection_probabilities = selection_probabilities / selection_probabilities.sum()

        next_index = rng.choice(n_candidates, p=selection_probabilities)
        selected_centers.append(candidate_array[next_index])

    return np.stack(selected_centers)
