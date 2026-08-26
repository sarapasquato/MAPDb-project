"""
Validation utilities and the top-level entry point most callers should use.

This module provides:
  * `compute_inertia`, to measure the quality of a given set of centers
    (the same quantity that k-means minimizes, useful for comparing against
    reference implementations such as scikit-learn).
  * `kmeans_parallel_best_of_n`, which runs the full pipeline
    (oversampling -> weighting -> local reduction -> Lloyd's iteration)
    multiple times with different seeds and keeps the best result. Since any
    single run of a k-means-family algorithm can land in a poor local
    optimum, running several independent attempts and keeping the one with
    lowest cost is standard practice (it mirrors what scikit-learn's
    `n_init` parameter does internally).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .oversampling import kmeans_parallel_oversample
from .weighting import compute_weights
from .reduction import weighted_kmeans_pp_local
from .lloyd import run_lloyd
from .distances import squared_dist_to_closest_center


def compute_inertia(rdd, centers: np.ndarray) -> float:
    """
    Compute the total clustering cost (inertia) of a set of centers.

    This is the sum, over all points in the dataset, of the squared distance
    to the closest center - the same objective that k-means minimizes.

    Args:
        rdd: An RDD of numpy arrays representing the dataset.
        centers: The centers to evaluate, shape (k, n_features).

    Returns:
        The total inertia as a single float.
    """
    spark_context = rdd.context
    centers_broadcast = spark_context.broadcast(centers)

    inertia = rdd.map(
        lambda point: squared_dist_to_closest_center(point, centers_broadcast.value)
    ).sum()

    centers_broadcast.destroy()
    return inertia


def kmeans_parallel_best_of_n(
    rdd,
    k: int,
    n_tries: int = 10,
    l_factor: Optional[float] = None,
    n_rounds: int = 5,
    base_seed: int = 0,
) -> Tuple[np.ndarray, float, List[float]]:
    """
    Run the full k-means|| + Lloyd's iteration pipeline multiple times and
    return the best result found.

    This is the recommended entry point for most use cases: rather than
    relying on a single, possibly unlucky, initialization, it repeats the
    entire pipeline `n_tries` times with different seeds and keeps the run
    with the lowest final inertia.

    Args:
        rdd: An RDD of numpy arrays representing the dataset.
        k: The desired number of clusters.
        n_tries: Number of independent attempts to run.
        l_factor: Oversampling factor passed through to
            `kmeans_parallel_oversample`. Defaults to `2 * k` when None.
        n_rounds: Number of oversampling rounds passed through to
            `kmeans_parallel_oversample`.
        base_seed: Seed offset; attempt i uses seed `base_seed + i`.

    Returns:
        A tuple `(best_centers, best_inertia, all_inertias)`:
          * best_centers: the centers from the best-performing attempt,
            shape (k, n_features).
          * best_inertia: the inertia achieved by `best_centers`.
          * all_inertias: the list of inertia values from every attempt, in
            order, useful for inspecting run-to-run variability.
    """
    best_inertia = float("inf")
    best_centers: Optional[np.ndarray] = None
    all_inertias: List[float] = []

    for trial in range(n_tries):
        trial_seed = base_seed + trial

        candidate_centers = kmeans_parallel_oversample(
            rdd, k=k, l_factor=l_factor, n_rounds=n_rounds, seed=trial_seed
        )
        weights = compute_weights(rdd, candidate_centers)

        candidate_array = np.stack(candidate_centers)
        initial_centers = weighted_kmeans_pp_local(
            candidate_array, weights, k=k, seed=trial_seed
        )

        final_centers = run_lloyd(rdd, initial_centers)
        inertia = compute_inertia(rdd, final_centers)
        all_inertias.append(inertia)

        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = final_centers

    return best_centers, best_inertia, all_inertias
