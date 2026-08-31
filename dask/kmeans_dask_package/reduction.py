"""
reduction.py
============
Local reduction stage: collapsing the weighted candidate set into esattamente
k centri finali. Nessuna dipendenza da sklearn o da Dask: solo numpy, così
questo modulo può essere importato ovunque (anche dallo scheduler) senza
tirarsi dietro librerie pesanti.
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
    Seeding pesato: sceglie k centri iniziali tra i candidati, con probabilità
    proporzionale a (distanza^2 dal centro più vicino già scelto) * peso.
    Un candidato con peso alto si comporta come se fosse ripetuto `peso` volte.
    """
    rng = np.random.default_rng(seed)
    n_candidates = len(candidate_array)

    first_index = rng.choice(n_candidates, p=weights / weights.sum())
    selected_centers = [candidate_array[first_index]]

    for _ in range(1, k):
        squared_dists = np.array([
            min(np.sum((point - c) ** 2) for c in selected_centers)
            for point in candidate_array
        ])
        probs = squared_dists * weights
        probs = probs / probs.sum()

        next_index = rng.choice(n_candidates, p=probs)
        selected_centers.append(candidate_array[next_index])

    return np.stack(selected_centers)


def weighted_lloyd_local(
    candidate_array: np.ndarray,
    weights: np.ndarray,
    initial_centers: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> tuple[np.ndarray, float]:
    """
    Raffinamento locale (Lloyd pesato) sui candidati, a partire dai centri
    prodotti da weighted_kmeans_pp_local. Sostituisce quello che prima
    faceva sklearn dentro KMeans.fit().

    Returns:
        (centri_finali, inertia_pesata_finale)
    """
    centers = initial_centers.copy()
    k = len(centers)

    for _ in range(max_iter):
        # assegna ogni candidato al centro più vicino
        dists = np.array([
            np.sum((candidate_array - c) ** 2, axis=1) for c in centers
        ])  # shape (k, n_candidates)
        assignments = np.argmin(dists, axis=0)

        new_centers = np.zeros_like(centers)
        for j in range(k):
            mask = assignments == j
            if mask.sum() == 0:
                new_centers[j] = centers[j]  # cluster vuoto: teniamo il vecchio centro
                continue
            w = weights[mask]
            new_centers[j] = np.average(candidate_array[mask], axis=0, weights=w)

        shift = np.sum((new_centers - centers) ** 2)
        centers = new_centers
        if shift < tol:
            break

    # inertia pesata finale
    dists = np.array([np.sum((candidate_array - c) ** 2, axis=1) for c in centers])
    min_dists = np.min(dists, axis=0)
    inertia = float(np.sum(min_dists * weights))

    return centers, inertia


def weighted_kmeans_pp_master(
    candidate_array: np.ndarray,
    weights: np.ndarray,
    k: int,
    n_init: int = 10,
    seed: int = 42,
) -> np.ndarray:
    """
    Equivalente diretto di:
        KMeans(n_clusters=k, init='k-means++', n_init=10).fit(C, sample_weight=w)

    Prova n_init inizializzazioni diverse (seeding + refinement), tiene il
    risultato con inertia pesata minore.
    """
    rng = np.random.default_rng(seed)
    best_centers, best_inertia = None, np.inf

    for i in range(n_init):
        run_seed = int(rng.integers(0, 1_000_000))
        init_centers = weighted_kmeans_pp_local(candidate_array, weights, k, seed=run_seed)
        final_centers, inertia = weighted_lloyd_local(candidate_array, weights, init_centers)

        if inertia < best_inertia:
            best_centers, best_inertia = final_centers, inertia

    return best_centers