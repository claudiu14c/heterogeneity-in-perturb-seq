from scipy.spatial.distance import cdist
import numpy as np

def energy_distance(X, Y, n_samples=500, random_state=42):

    rng = np.random.default_rng(random_state)

    n_x = min(n_samples, len(X))
    n_y = min(n_samples, len(Y))

    X = X[rng.choice(len(X), n_x, replace=False)]
    Y = Y[rng.choice(len(Y), n_y, replace=False)]
    d_xy = cdist(X, Y, metric='euclidean').mean()
    d_xx = cdist(X, X, metric='euclidean').mean()
    d_yy = cdist(Y, Y, metric='euclidean').mean()

    return 2 * d_xy - d_xx - d_yy