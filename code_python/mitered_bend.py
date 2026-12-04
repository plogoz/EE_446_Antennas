# %% 1
import numpy as np

# %% 2

def bend(W, h) :
    D = np.sqrt(2) * W
    X = D * (0.52 + 0.65 * np.exp(-1.35 * ( W / h)))
    A = X * np.sqrt(2) - W
    return D, X, A

# %% 3

print(bend(1.053e-3, 8e-4))
