import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    # Your code here
    standardized_data = np.full(data.shape, np.nan)
    normalized_data = np.full(data.shape, np.nan)
    n_rows, n_cols = data.shape
    for j in range(0, n_cols):
        col = data[:,j]
        mean, std = np.mean(col), np.std(col)
        mi, ma = np.min(col), np.max(col)
        standardized_data[:,j] = (col - mean) / float(std)
        normalized_data[:,j] = (col - mi) / float(ma - mi)
    return np.round(standardized_data, 4), np.round(normalized_data, 4)