import numpy as np


def fundamental_matrix(Q):
    I = np.identity(Q.shape[0])
    return np.linalg.inv(I - Q)


def objective_function(F, costs):
    ones = np.ones_like(F[0])
    return ones @ F @ costs


def get_objective_delta(sigma, tau, rho):
    delta = (sigma * tau) / rho
    return delta[0] if isinstance(delta, np.ndarray) else delta


def perform_rewiring(M_coo, i, j, k):
    M_coo = M_coo.tolil()
    M_coo[i, k] = M_coo[i, j]
    M_coo[i, j] = 0
    M_coo = M_coo.tocoo()
    return M_coo
