"""
kmeans_dask_package
===================

A from-scratch, Dask-based implementation of k-means|| (scalable k-means++
initialization).

This package is organized by algorithmic stage:
  1. `distances`    - utilities to compute partial costs (Phi)
  2. `oversampling` - parallel extraction of candidate centers
  3. `weighting`    - calculation of local weights for each candidate
  4. `reduction`    - sequential reduction to k centers via weighted k-means++
"""

from .distances import initial_cost, new_cost
from .oversampling import select_candidates
from .weighting import assign_weights
from .reduction import weighted_kmeans_pp_master
from .lloyd import run_lloyd
from .pipeline import fit_kmeans_best_of_n

__all__ = [
    "initial_cost",
    "new_cost",
    "select_candidates",
    "assign_weights",
    "weighted_kmeans_pp_master",
    "run_lloyd",
    "fit_kmeans_best_of_n"
]