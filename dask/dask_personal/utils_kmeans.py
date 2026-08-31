import numpy as np
import pandas as pd 


#Fase 1: calcolo del costo iniziale dato il primo centro casuale
def initial_cost(df_slice, col_data, single_center):
    # Trasforma la fetta del dataset in una matrice Numpy
    X = df_slice[col_data].values
    center_arr = np.array(single_center)
    
    # Calcola la distanza al quadrato tra ogni punto e il centro
    square_distances= np.sum((X - center_arr)**2, axis=1)
    
    # Restituisce la somma (il costo parziale di questo Worker)
    return square_distances.sum()


# FASE 3: FUNZIONE LOCALE: Calcolo probabilità ed estrazione
def select_candidates(df_slice, centers_list, col_data, phi_cost, l_factor):
    X = df_slice[col_data].values
        
        # Calcoliamo la distanza minima di ogni punto dai centri usando un ciclo sicuro 
        # (per non far esplodere la RAM della tua Macchina Virtuale)
    dist_sq = np.full(X.shape[0], np.inf) #inizializziamo mandado ad infinito, cosi il primo confronto lo vincerà sicuramente, cosi da ottenere poi il minimo
    for c in centers_list:
        d = np.sum((X - np.array(c))**2, axis=1)
        dist_sq = np.minimum(dist_sq, d)
            
    # Calcola la probabilità (p_x) usando l'equazione esatta del prof
    p_x = (l_factor * dist_sq) / phi_cost
    p_x = np.minimum(1, p_x)
        
    # I Worker lanciano un dado virtuale da 0 a 1 per ogni riga
    dadi = np.random.uniform(0, 1, len(df_slice))
        
    # Promuove a nuovi centri solo chi ha "vinto" (dado minore della probabilità)
    return df_slice[dadi < p_x]


#CALCOLO del nuovo costo globale 
def new_cost(df_slice, col_data, centers_list):
        X = df_slice[col_data].values
        dist_sq = np.full(X.shape[0], np.inf)
        for c in centers_list:
            d = np.sum((X - np.array(c))**2, axis=1)
            dist_sq = np.minimum(dist_sq, d)
        return dist_sq.sum()


#Assegnazione dei pesi
def assign_weights(df_slice, col_data, centers_list):
    X = df_slice[col_data].values
    
    # Calcoliamo la distanza di ogni punto da tutti i centri in C
    dist_sq = np.full((X.shape[0], len(centers_list)), 0.0)
    for i, c in enumerate(centers_list):
        dist_sq[:, i] = np.sum((X - np.array(c))**2, axis=1)
        
    # Troviamo l'indice del centro più vicino per ogni riga
    index_nearest_center = np.argmin(dist_sq, axis=1)
    
    # Contiamo quanti punti appartengono a ciascun centro in questo Worker, mi trovero un array con a sinistra l'indice del centro e a destra quante volte è stato preso 
    return pd.Series(index_nearest_center).value_counts()
