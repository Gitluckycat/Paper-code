from collections import Counter
from datetime import datetime
from multiprocessing import Pool, cpu_count

import numpy as np
import torch
import pickle
import os
from objective import perform_rewiring
from precomputation import (
    compute_column_sums,
    compute_cost_scaled_row_sums,
    compute_k_restricted_cost_scaled_row_sum_deltas,
    compute_p_scaled_column_sums,
    compute_scaled_column,
)
from sortedcontainers import SortedList
from tqdm import tqdm
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures

# 初始化工作函数，用于多进程共享变量
def init_worker(
    shared_M_coo,
    shared_p_scaled_column_sums,
    shared_k_candidates,
    shared_cost_scaled_row_sum_deltas,
):
    global M_coo
    global p_scaled_column_sums
    global k_candidates
    global cost_scaled_row_sum_deltas
    M_coo = shared_M_coo
    p_scaled_column_sums = shared_p_scaled_column_sums
    k_candidates = shared_k_candidates
    cost_scaled_row_sum_deltas = shared_cost_scaled_row_sum_deltas

# 每个任务的重连逻辑
def task(i):
    global M_coo
    global p_scaled_column_sums
    global k_candidates
    global cost_scaled_row_sum_deltas
    out_edges = M_coo.getrow(i).nonzero()[-1]  # l.12
    these_candidates = list()
    for j in out_edges:
        sigma = p_scaled_column_sums[(i, j)]  # l.15
        maxdelta_heuristic, maxi, maxj, maxk = 0, i, j, None  # l.10
        for k in k_candidates:
            if k not in out_edges and k != i:
                tau = cost_scaled_row_sum_deltas[(j, k)]  # l.15
                delta_heuristic = sigma * tau  # l.15
                if delta_heuristic > maxdelta_heuristic:  # l.16
                    maxdelta_heuristic, maxi, maxj, maxk = (
                        delta_heuristic,
                        i,
                        j,
                        k,
                    )  # l.17
        these_candidates.append((maxdelta_heuristic, maxi, maxj, maxk))
    return these_candidates

# 快速贪心重连算法的主函数
def parallel_fast_greedy_REM(M_coo, costs, budget, n_iterations=150):
    max_out_degree = max(Counter(M_coo.nonzero()[0]).values())

    n_processes = cpu_count() - 2

    start_time = datetime.now()
    selection = [[-1, -1, -1, 0, (start_time - start_time).total_seconds()]]
    print(f"Finding {budget} rewirings...")
    for b in tqdm(range(budget)):

        print("Power iteration precomputations...")
        M_csr = M_coo.tocsr()  # faster matrix-vector products
        column_sums = compute_column_sums(M_csr, n_iterations)  # 1^tF
        p_scaled_column_sums = compute_p_scaled_column_sums(M_csr, column_sums)  # 1^tFu
        cost_scaled_row_sums = compute_cost_scaled_row_sums(
            M_csr, n_iterations, costs
        )  # Fc

        k_candidates = np.argpartition(
            cost_scaled_row_sums, max_out_degree + 2, axis=0
        )[: max_out_degree + 2].reshape(max_out_degree + 2)

        cost_scaled_row_sum_deltas = compute_k_restricted_cost_scaled_row_sum_deltas(
            M_csr, cost_scaled_row_sums, k_candidates
        )  # v^tFc restricted to targets in k_candidates

        # Identify best greedy rewiring heuristically
        print("Computing (sigma*tau) heuristics, parallelized...")
        with Pool(
            cpu_count() - 2,
            initializer=init_worker,
            initargs=(
                M_coo,
                p_scaled_column_sums,
                k_candidates,
                cost_scaled_row_sum_deltas,
            ),
        ) as p:
            chunksize = int(np.ceil(M_coo.shape[0] / n_processes))
            results = p.map(task, range(M_coo.shape[0]), chunksize=chunksize)

        print("Creating truncated sorted list of heuristics...")
        # Evaluate O(1) delta heuristics for true rho only to retain O(n) complexity
        n_to_check = 100
        maxdelta_heuristics = SortedList(key=lambda tup: -tup[0])
        for item in [item for sublist in results for item in sublist]:
            maxdelta_heuristics.add(item)
            if len(maxdelta_heuristics) > n_to_check:
                maxdelta_heuristics.pop()
        assert len(maxdelta_heuristics) <= n_to_check, AssertionError(
            f"List maxdelta heuristics longer than {n_to_check}"
        )
        print("Searching max delta")
        maxdelta, maxi, maxj, maxk = find_maxdelta_ijk(
            maxdelta_heuristics, M_csr, n_iterations
        )

        # perform rewiring
        print(f"Performing rewiring {b + 1}: ({maxi}, {maxj}, {maxk}, {maxdelta})...")
        M_coo = perform_rewiring(M_coo, maxi, maxj, maxk)  # l.19
        selection.append(
            (
                maxi,
                maxj,
                maxk,
                maxdelta,
                (datetime.now() - start_time).total_seconds(),
            )
        )
    return M_coo, selection

# 寻找最大delta并进行重连
def find_maxdelta_ijk(maxdelta_heuristics, M_csr, n_iterations):
    maxdelta, maxi, maxj, maxk = 0, None, None, None
    for delta_heuristic, i, j, k in maxdelta_heuristics:
        Fu = compute_scaled_column(M_csr, n_iterations, i, j)
        rho = (1 + Fu[j] - Fu[k])[0]
        delta = delta_heuristic / rho
        if delta > maxdelta:
            maxdelta, maxi, maxj, maxk = delta, i, j, k
    return maxdelta, maxi, maxj, maxk

if __name__ == "__main__":
    _dataset = "cora"  # Change this to "citeseer" or "pubmed" as needed
    if _dataset in ["cora", "citeseer", "pubmed"]:
        dataset = Planetoid(root='', name=_dataset, transform=NormalizeFeatures())
        data = dataset[0]
        nodenum = data.num_nodes
        trainmask = data.train_mask
        valmask = data.val_mask
        testmask = data.test_mask
        features = data.x
        nodelabel = data.y
        edge_index = data.edge_index

    # 创建稀疏张量表示邻接矩阵
    sparse_tensor = torch.sparse_coo_tensor(
        indices=edge_index,
        values=torch.ones(edge_index.size(1)),
        size=(nodenum, nodenum)
    )
    adj_normal = sparse_tensor.coalesce()

    # 从文件中加载已识别的有害节点
    save_model_dir_context = "identity_node"
    with open(os.path.join(save_model_dir_context, "identified_nodes_final.pkl"), "rb") as f:
        identified_nodes = pickle.load(f)

    # 创建成本向量，其中有害节点的成本为1，其他节点为0
    costs = np.zeros(nodenum)
    for node in identified_nodes:
        costs[node] = 1

    # 调用快速贪心重连算法来减少有害节点的暴露
    M_coo, selection = parallel_fast_greedy_REM(adj_normal, costs, budget=1)
