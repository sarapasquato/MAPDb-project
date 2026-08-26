"""
Distributed Lloyd's iteration: the refinement phase that follows
initialization.

Regardless of how the initial centers were chosen (randomly, via k-means++,
or via k-means||), the final clustering quality is typically improved by
running Lloyd's iteration: repeatedly assigning every point to its closest
center and then recomputing each center as the mean of the points assigned
to it, until the centers stop moving (or a maximum number of iterations is
reached). Both steps parallelize naturally as a map-reduce computation.
"""

from __future__ import annotations

import numpy as np

from .distances import closest_center_index


def assign_and_update(rdd, centers: np.ndarray) -> np.ndarray:
    """
    Perform a single Lloyd's iteration: assignment followed by update.

    Every point is mapped to a pair (closest_center_index, (point, 1)); pairs
    sharing the same index are then combined by summing both the points and
    the counts, and each center is updated to the mean of its assigned
    points.

    Args:
        rdd: An RDD of numpy arrays representing the dataset.
        centers: The current centers, shape (k, n_features).

    Returns:
        The updated centers, shape (k, n_features). If a center receives no
        points in this iteration, it is left unchanged.
    """
    spark_context = rdd.context
    centers_broadcast = spark_context.broadcast(centers)

    def _closest_index(point):
        return closest_center_index(point, centers_broadcast.value)

    assigned = rdd.map(lambda point: (_closest_index(point), (point, 1)))
    aggregated = assigned.reduceByKey(
        lambda a, b: (a[0] + b[0], a[1] + b[1])
    ).collectAsMap()

    centers_broadcast.destroy()

    updated_centers = centers.copy()
    for index, (point_sum, count) in aggregated.items():
        if count > 0:
            updated_centers[index] = point_sum / count

    return updated_centers


def run_lloyd(
    rdd,
    initial_centers: np.ndarray,
    max_iter: int = 50,
    tol: float = 1e-4,
    verbose: bool = False,
) -> np.ndarray:
    """
    Run Lloyd's iteration until convergence or a maximum number of steps.

    Args:
        rdd: An RDD of numpy arrays representing the dataset.
        initial_centers: The starting centers, shape (k, n_features).
        max_iter: Maximum number of iterations to run.
        tol: Convergence threshold on the total displacement of the centers
            (Euclidean norm of the difference between consecutive center
            sets). Iteration stops early once the shift drops below this
            value.
        verbose: If True, prints a message when convergence is reached.

    Returns:
        The final centers, shape (k, n_features).
    """
    centers = initial_centers
    for iteration in range(max_iter):
        updated_centers = assign_and_update(rdd, centers)
        shift = np.linalg.norm(updated_centers - centers)
        centers = updated_centers
        if shift < tol:
            if verbose:
                print(f"Lloyd's iteration converged after {iteration} steps.")
            break
    return centers
