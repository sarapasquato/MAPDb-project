"""
Distance and cost utilities shared by every stage of the k-means|| pipeline.

These functions are pure numpy code with no direct Spark dependency: they take
a single point (or a broadcasted array of centers) and return a scalar. This
makes them safe to call from inside RDD closures (map/filter/reduce), since
Spark will serialize them together with whatever driver-side objects they
close over (e.g. a broadcast variable).
"""

from __future__ import annotations

import numpy as np


def squared_dist_to_closest_center(point: np.ndarray, centers: np.ndarray) -> float:
    """
    Compute the squared Euclidean distance from `point` to its closest center.

    Args:
        point: A single data point, shape (n_features,).
        centers: Array of current centers, shape (n_centers, n_features).

    Returns:
        The squared distance to the nearest center in `centers`.

    Notes:
        The subtraction `centers - point` relies on numpy broadcasting to
        compute all pairwise differences in one vectorized operation, which
        is considerably faster than looping over `centers` in pure Python.
    """
    diffs = centers - point
    squared_dists = np.sum(diffs ** 2, axis=1)
    return float(np.min(squared_dists))


def closest_center_index(point: np.ndarray, centers: np.ndarray) -> int:
    """
    Return the index of the center in `centers` closest to `point`.

    This is used whenever we need to know *which* center a point belongs to
    (e.g. when computing per-center weights, or when assigning points to
    clusters during Lloyd's iteration), as opposed to just the distance value.

    Args:
        point: A single data point, shape (n_features,).
        centers: Array of current centers, shape (n_centers, n_features).

    Returns:
        The integer index (0-based) of the closest center.
    """
    diffs = centers - point
    squared_dists = np.sum(diffs ** 2, axis=1)
    return int(np.argmin(squared_dists))


def compute_phi(rdd, centers_broadcast) -> float:
    """
    Compute phi_X(C): the total clustering cost of the current center set.

    This is the sum, over every point in the dataset, of the squared distance
    to the closest center. It is the same quantity that k-means (and its
    initialization variants) tries to minimize, and it is recomputed once per
    oversampling round to (a) decide whether to stop early and (b) derive the
    per-point sampling probabilities for the next round.

    Args:
        rdd: An RDD of numpy arrays representing the dataset.
        centers_broadcast: A Spark broadcast variable wrapping the current
            array of centers, shape (n_centers, n_features).

    Returns:
        The total cost phi_X(C) as a single float.

    Notes:
        This is a straightforward map-then-sum (map-reduce) pattern: each
        partition computes the squared distance for its local points, and
        Spark aggregates the partial sums into a single value.
    """
    return rdd.map(
        lambda p: squared_dist_to_closest_center(p, centers_broadcast.value)
    ).sum()
