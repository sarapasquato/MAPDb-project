import numpy as np

def initial_cost(df_slice, col_data, single_center):
    """
    Computes the initial cost (Phi) for a partition given the first random center.
    
    Args:
        df_slice (pd.DataFrame): The Dask partition data.
        col_data (list): List of column names representing the features.
        single_center (list): The coordinates of the initially chosen center.
        
    Returns:
        float: The sum of squared distances for this partition.
    """
    X = df_slice[col_data].values
    center_arr = np.array(single_center)
    square_distances= np.sum((X - center_arr)**2, axis=1)
    return square_distances.sum()

def new_cost(df_slice, col_data, centers_list):
    """
    Computes the updated global cost given a list of multiple candidate centers.
    
    Args:
        df_slice (pd.DataFrame): The Dask partition data.
        col_data (list): List of column names representing the features.
        centers_list (list): Current list of candidate centers.
        
    Returns:
        float: The sum of squared distances to the nearest center for this partition.
    """
    X = df_slice[col_data].values
    dist_sq = np.full(X.shape[0], np.inf)
    for c in centers_list:
        d = np.sum((X - np.array(c))**2, axis=1)
        dist_sq = np.minimum(dist_sq, d)
    return dist_sq.sum()