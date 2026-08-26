"""
kmeans_parallel
================

A from-scratch, Spark-based implementation of k-means|| (scalable k-means++
initialization) followed by distributed Lloyd's iteration.

The package is organized by algorithmic stage, mirroring the structure of
the initialization algorithm itself:

  1. `oversampling`  - build an oversampled candidate center set (steps 1-6)
  2. `weighting`      - weight each candidate by how many points it represents (step 7)
  3. `reduction`       - reduce the weighted candidates to exactly k centers, locally (step 8)
  4. `lloyd`           - refine the result with distributed Lloyd's iteration
  5. `validation`       - inertia computation and a best-of-N runner for robust results
  6. `distances`         - shared low-level distance utilities used by every stage

Design goal: every public function in this package takes a Spark RDD (or a
plain numpy array, for the purely local reduction step) as input and has no
hidden global state, so the same code can be called unchanged whether the
RDD lives on a local `local[*]` Spark session, a Dockerized standalone
cluster, or a multi-machine cluster. Only the way the SparkSession/RDD is
created changes across those environments - never the algorithm code itself.

Typical usage:

    from kmeans_parallel import kmeans_parallel_best_of_n, compute_inertia

    best_centers, best_inertia, all_inertias = kmeans_parallel_best_of_n(
        data_rdd, k=8, n_tries=10, n_rounds=5
    )
"""

from .distances import (
    squared_dist_to_closest_center,
    closest_center_index,
    compute_phi,
)
from .oversampling import kmeans_parallel_oversample
from .weighting import compute_weights
from .reduction import weighted_kmeans_pp_local
from .lloyd import assign_and_update, run_lloyd
from .validation import compute_inertia, kmeans_parallel_best_of_n

__all__ = [
    "squared_dist_to_closest_center",
    "closest_center_index",
    "compute_phi",
    "kmeans_parallel_oversample",
    "compute_weights",
    "weighted_kmeans_pp_local",
    "assign_and_update",
    "run_lloyd",
    "compute_inertia",
    "kmeans_parallel_best_of_n",
]

__version__ = "0.1.0"
