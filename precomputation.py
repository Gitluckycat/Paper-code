from collections import OrderedDict
from multiprocessing import Pool, cpu_count

import numpy as np


def _power_iteration_vector_left(M, start_vector, n_iterations):
    vectors = [start_vector]
    for _ in range(n_iterations):
        vectors.append(vectors[-1] @ M)
    return sum(vectors)


def _power_iteration_vector_right(M, start_vector, n_iterations):
    vectors = [start_vector]
    for _ in range(n_iterations):
        vectors.append(M @ vectors[-1])
    return sum(vectors)


def compute_columns(M, n_iterations):
    """
    Compute Fe_i for i in V
    Complexity: O(n^2)
    :param M:
    :param n_iterations:
    :return:
    """
    cols = OrderedDict()
    for i in range(M.shape[0]):
        unitvector = np.zeros((M.shape[0], 1))
        unitvector[i] = 1
        cols[i] = _power_iteration_vector_right(M, unitvector, n_iterations)
    return cols


def compute_scaled_column(M, n_iterations, i, j):
    """
    Compute Fu for a given edge (i,j)
    Complexity: O(n)
    :param M:
    :param n_iterations:
    :return:
    """
    vector = np.zeros((M.shape[0], 1))
    vector[i] = M[i, j]
    Fu = _power_iteration_vector_right(M, vector, n_iterations)
    return Fu


def compute_column_sums(M, n_iterations):
    """
    Compute 1^tF
    Complexity: O(n)
    :param M:
    :param n_iterations:
    :return:
    """
    ones = np.ones((1, M.shape[0]))
    vector = _power_iteration_vector_left(M, ones, n_iterations)
    return vector


def compute_cost_scaled_row_sums(M, n_iterations, costs):
    """
    Compute Fc
    Complexity: O(n)
    :param M:
    :param n_iterations:
    :param costs:
    :return:
    """
    costs_reshaped = costs.reshape(M.shape[0], 1)
    vector = _power_iteration_vector_right(M, costs_reshaped, n_iterations)
    return vector


def compute_p_scaled_column_sums(M, column_sums):
    """
    Compute 1^tFu from 1^tF for (i,j) in E
    Assumes M supports index lookup of values (e.g., is M_csr)
    Complexity: O(n)
    :param M:
    :param column_sums:
    :return:
    """
    rows, cols = M.nonzero()
    p_scaled_column_sums = OrderedDict()
    for i, j in zip(rows, cols):
        p_scaled_column_sums[(i, j)] = (column_sums[:, i] * M[i, j])[0]
    return p_scaled_column_sums


def compute_p_scaled_columns(M, columns):
    """
    Compute Fu from Fe_i for (i,j) in E
    Assumes M supports index lookup of values (e.g., is M_csr)
    Complexity: O(n) when given columns, O(n^2) with Fe_i computation first
    :param M:
    :return:
    """
    rows, cols = M.nonzero()
    scaled_columns = OrderedDict()
    for row, col in zip(rows, cols):
        scaled_columns[(row, col)] = M[row, col] * columns[row]
    return scaled_columns


def compute_cost_scaled_row_sum_deltas(M, cost_scaled_row_sums):
    """
    Compute v^TFc from Fc for j != k in V
    Complexity: O(n^2)
    :param M:
    :param cost_scaled_row_sums:
    :return:
    """
    cost_scaled_row_sum_deltas = OrderedDict()
    for j in range(M.shape[0]):
        for k in range(M.shape[0]):
            if j != k:
                cost_scaled_row_sum_deltas[(j, k)] = (
                    cost_scaled_row_sums[j] - cost_scaled_row_sums[k]
                )[0]
    return cost_scaled_row_sum_deltas


def compute_k_restricted_cost_scaled_row_sum_deltas(
    M, cost_scaled_row_sums, k_candidates
):
    """
    Compute v^TFc from Fc for j in V, k in k_candidates
    Complexity: O(n^1)
    :param M:
    :param cost_scaled_row_sums:
    :param k_candidates:
    :return:
    """
    n_processes = cpu_count() - 2
    with Pool(
        n_processes,
        initializer=init_worker,
        initargs=(k_candidates, cost_scaled_row_sums),
    ) as p:
        chunksize = int(np.ceil(M.shape[0] / n_processes))
        results = p.map(task, range(M.shape[0]), chunksize=chunksize)
    cost_scaled_row_sum_deltas = {
        (j, k): delta
        for (j, k, delta) in [item for sublist in results for item in sublist]
    }
    return cost_scaled_row_sum_deltas


def init_worker(shared_k_candidates, shared_cost_scaled_row_sums):
    global k_candidates
    global cost_scaled_row_sums
    k_candidates = shared_k_candidates
    cost_scaled_row_sums = shared_cost_scaled_row_sums


def task(j):
    global k_candidates
    global cost_scaled_row_sums
    cost_scaled_row_sum_delta_list = list()
    for k in k_candidates:
        if j != k:
            cost_scaled_row_sum_delta_list.append(
                (j, k, compute_cost_scaled_row_sum_delta(cost_scaled_row_sums, j, k))
            )
    return cost_scaled_row_sum_delta_list


def compute_cost_scaled_row_sum_delta(cost_scaled_row_sums, j, k):
    return (cost_scaled_row_sums[j] - cost_scaled_row_sums[k])[0]
