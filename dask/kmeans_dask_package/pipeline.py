import numpy as np
import pandas as pd

from .distances import initial_cost, new_cost
from .oversampling import select_candidates
from .weighting import assign_weights
from .reduction import weighted_kmeans_pp_master
from .lloyd import run_lloyd

def fit_kmeans_dask_single(df_dask, col_data, k_final, l_factor=5, oversample_rounds=5, max_lloyd=10, seed=42):
    """
    Esegue l'intera pipeline K-Means|| (Fasi 1-6) in modo del tutto silenzioso.
    """
    # Fasi 1 & 2: Seme casuale iniziale e costo
    first_center = df_dask.sample(frac=0.01, random_state=seed).head(1)[col_data].values[0].tolist()
    C = [first_center]
    
    phi_corrent = df_dask.map_partitions(
        initial_cost, col_data=col_data, single_center=C[0], meta=pd.Series(dtype='float64')
    ).sum().compute()
    
    # Fase 3: Oversampling
    for _ in range(oversample_rounds):
        winners = df_dask.map_partitions(
            select_candidates, centers_list=C, col_data=col_data, phi_cost=phi_corrent, l_factor=l_factor, meta=df_dask._meta
        ).compute()
        
        new_cands = winners[col_data].values.tolist()
        C.extend(new_cands)
        
        phi_corrent = df_dask.map_partitions(
            new_cost, centers_list=C, col_data=col_data, meta=pd.Series(dtype='float64')
        ).sum().compute()
        
    # Fase 4: Pesi
    partial_weights = df_dask.map_partitions(
        assign_weights, col_data=col_data, centers_list=C, meta=pd.Series(dtype='int64')
    )
    global_weights = partial_weights.compute().groupby(level=0).sum()
    weights_array = [int(global_weights.get(i, 0)) for i in range(len(C))]
    
    # Fase 5: Riduzione K-Means++
    cand_arr = np.asarray(C, dtype=float)
    w_arr = np.asarray(weights_array, dtype=float)
    def_centers = weighted_kmeans_pp_master(cand_arr, w_arr, k_final, seed=seed)
    
    # Fase 6: Lloyd (raffinamento)
    final_centers = run_lloyd(df_dask, col_data, def_centers, max_iter=max_lloyd)
    
    # Calcolo dell'inerzia finale per questo tentativo
    final_inertia = df_dask.map_partitions(
        new_cost, centers_list=final_centers.tolist(), col_data=col_data, meta=pd.Series(dtype='float64')
    ).sum().compute()
    
    return final_centers, final_inertia


def fit_kmeans_best_of_n(df_dask, col_data, k_final, n_init=10, l_factor=5, oversample_rounds=5, max_lloyd=10):
    """
    Esegue l'algoritmo n_init volte cambiando seed e ritorna i centri con l'inerzia minore.
    Stesso comportamento di Scikit-Learn.
    """
    best_inertia = np.inf
    best_centers = None
    
    for i in range(n_init):
        # Cambiamo il seed ad ogni ciclo per esplorare combinazioni diverse
        seed = 42 + i 
        centers, inertia = fit_kmeans_dask_single(
            df_dask, col_data, k_final, l_factor, oversample_rounds, max_lloyd, seed=seed
        )
        
        if inertia < best_inertia:
            best_inertia = inertia
            best_centers = centers
            
    return best_centers, best_inertia