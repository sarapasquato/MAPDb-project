"""
Weighting stage: turning the oversampled candidate set into a weighted
summary of the full dataset.

After oversampling, the candidate set C typically contains more points than
the target number of clusters k. Before C can be reduced to exactly k
centers, each candidate point is assigned a weight equal to the number of
original data points for which it is the closest candidate. This weighted
set is a compact ("coreset-like") summary of the full dataset: reducing it
to k clusters approximates reducing the entire original dataset to k
clusters, at a fraction of the cost, because C is orders of magnitude
smaller than the original data.
"""

from __future__ import annotations

from typing import List

import numpy as np

from .distances import closest_center_index


def compute_weights(rdd, candidate_centers: List[np.ndarray]) -> np.ndarray:
    """
    Compute the weight of each candidate center in the oversampled set.

    For each candidate point c in `candidate_centers`, its weight w_c is the
    number of points in the original dataset whose closest candidate is c.
    This is a standard map-reduce pattern: each point is mapped to the index
    of its closest candidate, and counts are aggregated by key.

    Args:
        rdd: An RDD of numpy arrays representing the full dataset.
        candidate_centers: The oversampled candidate set, as produced by
            `oversampling.kmeans_parallel_oversample`.

    Returns:
        A numpy array of shape (len(candidate_centers),), where entry i is
        the weight of `candidate_centers[i]`.

    Notes:
        As a sanity check, the sum of the returned weights should equal the
        total number of points in the dataset, since every point contributes
        to the weight of exactly one candidate (its closest one).
    """
    spark_context = rdd.context
    candidate_array = np.stack(candidate_centers)
    candidate_broadcast = spark_context.broadcast(candidate_array)

    def _closest_candidate_index(point, candidate_broadcast=candidate_broadcast):
        return closest_center_index(point, candidate_broadcast.value)

    counts_by_index = (
        rdd.map(_closest_candidate_index)
        .map(lambda idx: (idx, 1))
        .reduceByKey(lambda a, b: a + b)
        .collectAsMap()
    )
    candidate_broadcast.destroy()

    weights = np.zeros(len(candidate_centers))
    for index, count in counts_by_index.items():
        weights[index] = count
    return weights
