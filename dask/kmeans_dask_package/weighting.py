import numpy as np
import pandas as pd 

def assign_weights(df_slice, col_data, centers_list):
    """
    Assigns each point in the partition to its nearest candidate center
    and computes the local weights (counts).
    
    Args:
        df_slice (pd.DataFrame): The Dask partition data.
        col_data (list): List of column names.
        centers_list (list): The final list of oversampled candidate centers.
        
    Returns:
        pd.Series: A series containing the count of points assigned to each center ID.
    """
    X = df_slice[col_data].values
    dist_sq = np.full((X.shape[0], len(centers_list)), 0.0)
    for i, c in enumerate(centers_list):
        dist_sq[:, i] = np.sum((X - np.array(c))**2, axis=1)
        
    index_nearest_center = np.argmin(dist_sq, axis=1)
    return pd.Series(index_nearest_center).value_counts()