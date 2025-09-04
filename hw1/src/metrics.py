import numpy as np


def mean_squared_error(y_true, y_pred):
    return np.mean((y_true - y_pred) ** 2)





def r2_score(y_true, y_pred):
   
    # Residual sum of squares
    ss_res = np.sum((y_true - y_pred) ** 2)
    # Total sum of squares
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    # R² = 1 − SS_res / SS_tot
    return 1 - ss_res / ss_tot

