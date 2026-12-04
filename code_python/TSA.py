# %% 1
import numpy as np

# %% 2

def TAS(x1, y1, x2, y2, R) :
    C_1 = (y2 - y1) / (np.exp(R * x2) - np.exp(R * x1))
    C_2 = (y1 * np.exp(R * x2) - y2 * np.exp(R * x1)) / (np.exp(R * x2) - np.exp(R * x1))
    return C_1, C_2
