"""
Distributed oversampling stage of the k-means|| initialization algorithm.

The core idea of k-means|| is to build a candidate center set C by repeatedly
sampling a *batch* of points in each round (instead of one point at a time,
as in the sequential k-means++ algorithm), where each point is chosen
independently with a probability proportional to how far it is from the
centers already in C. After a small number of rounds, C typically contains
more points than the target number of clusters k, and is reduced to exactly
k centers in a later stage (see `reduction.py`).

This module implements only the oversampling part: growing C from a single
random point to an oversampled candidate set.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional

import numpy as np

from .distances import squared_dist_to_closest_center, compute_phi


def _deterministic_unit_random(round_seed: int, point: np.ndarray) -> float:
    """
    Return a reproducible pseudo-random number in [0, 1) for a given point.

    Each point must be sampled independently, and the decision must be
    reproducible across re-executions of the same task (Spark can retry
    failed tasks) and across different worker processes. Python's builtin
    `hash()` is unsuitable for this because it is randomized per-process by
    default; `hashlib.md5` is used instead because it produces the same
    digest regardless of which process or machine evaluates it.

    Args:
        round_seed: Seed identifying the current oversampling round.
        point: The data point being evaluated.

    Returns:
        A float in [0, 1), deterministic given (round_seed, point).
    """
    key = str(round_seed).encode() + point.tobytes()
    digest = hashlib.md5(key).hexdigest()
    local_seed = int(digest, 16) % (2**32)
    return np.random.default_rng(local_seed).random()


def kmeans_parallel_oversample(
    rdd,
    k: int,
    l_factor: Optional[float] = None,
    n_rounds: int = 5,
    seed: int = 42,
) -> List[np.ndarray]:
    """
    Build an oversampled candidate center set C using the k-means|| strategy.

    Starting from a single point sampled uniformly at random, this function
    repeats `n_rounds` rounds of independent, distance-weighted sampling:
    in each round, every point in the dataset is included in the batch with
    probability proportional to `l_factor` times its squared distance to the
    closest center currently in C, divided by the total current cost phi.
    Points selected in a round are appended to C, and the process repeats.

    Args:
        rdd: An RDD of numpy arrays representing the dataset (one array per
            data point).
        k: The target number of final clusters. Used only to derive a
            default oversampling factor when `l_factor` is not given.
        l_factor: The oversampling factor (expected number of points added
            per round). If None, defaults to `2 * k`, a common practical
            choice.
        n_rounds: Number of oversampling rounds to run.
        seed: Random seed controlling both the initial point selection and
            the per-round sampling decisions, for reproducibility.

    Returns:
        A list of numpy arrays: the oversampled candidate center set C.
        Its size is not fixed in advance; it typically ends up larger than
        `k` (often by an order of magnitude), which is expected and handled
        by the subsequent weighting and reduction stages.
    """
    spark_context = rdd.context

    if l_factor is None:
        l_factor = 2 * k

    # Round 0: a single point sampled uniformly at random seeds the process.
    first_center = rdd.takeSample(withReplacement=False, num=1, seed=seed)[0]
    candidate_centers: List[np.ndarray] = [first_center]

    for round_index in range(n_rounds):
        centers_array = np.stack(candidate_centers)
        centers_broadcast = spark_context.broadcast(centers_array)

        current_cost = compute_phi(rdd, centers_broadcast)
        if current_cost == 0:
            # Every point already coincides with an existing center: nothing
            # further to gain from additional rounds.
            centers_broadcast.destroy()
            break

        round_seed = seed + round_index

        def _sample_point(
            point,
            current_cost=current_cost,
            l_factor=l_factor,
            round_seed=round_seed,
        ):
            squared_dist = squared_dist_to_closest_center(point, centers_broadcast.value)
            probability = min(1.0, l_factor * squared_dist / current_cost)
            return _deterministic_unit_random(round_seed, point) < probability

        newly_sampled_points = rdd.filter(_sample_point).collect()
        candidate_centers.extend(newly_sampled_points)
        centers_broadcast.destroy()

    return candidate_centers
