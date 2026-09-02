"""
lloyd.py
========
Distributed Lloyd's iteration sull'intero dataset, via Dask.

Parte dai centri prodotti da reduction.py (calcolati localmente sui
candidati oversamplati) e li raffina sul dataset completo: ogni round,
ogni worker assegna i propri punti al centro più vicino e calcola somma
parziale + conteggio per cluster; il master aggrega solo questi pochi
numeri e ricalcola i centri come media pesata. Stesso schema map -> 
aggrega-sul-master già usato in distances.py e weighting.py.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def _assign_partial_sums(df_partition, col_data, centers_list):
    X = df_partition[col_data].values.astype(float)
    centers = np.asarray(centers_list, dtype=float)
    k = len(centers)

    dists = np.array([np.sum((X - c) ** 2, axis=1) for c in centers])
    assignments = np.argmin(dists, axis=0)

    rows = []
    for j in range(k):
        mask = assignments == j
        n_points = int(mask.sum())
        coord_sum = X[mask].sum(axis=0) if n_points > 0 else np.zeros(X.shape[1])
        rows.append([j, n_points] + coord_sum.tolist())

    columns = ["cluster_id", "_cluster_size"] + col_data
    return pd.DataFrame(rows, columns=columns)


def run_lloyd(df_dask, col_data, initial_centers, max_iter=10, tol=1e-4):
    centers = np.asarray(initial_centers, dtype=float)

    for iteration in range(max_iter):
        meta = pd.DataFrame({
            "cluster_id": pd.Series(dtype="int64"),
            "_cluster_size": pd.Series(dtype="int64"),
            **{c: pd.Series(dtype="float64") for c in col_data},
        })

        partial = df_dask.map_partitions(
            _assign_partial_sums,
            col_data=col_data,
            centers_list=centers.tolist(),
            meta=meta,
        ).compute()

        aggregated = partial.groupby("cluster_id").sum()

        new_centers = np.zeros_like(centers)
        for j in range(len(centers)):
            if j in aggregated.index and aggregated.loc[j, "_cluster_size"] > 0:
                new_centers[j] = aggregated.loc[j, col_data].values / aggregated.loc[j, "_cluster_size"]
            else:
                new_centers[j] = centers[j]

        shift = np.sum((new_centers - centers) ** 2)
        centers = new_centers
        #print(f"  [Lloyd] Round {iteration + 1}: shift = {shift:.6f}")

        if shift < tol:
            #print(f"  [Lloyd] Convergenza raggiunta al round {iteration + 1}")
            break

    return centers