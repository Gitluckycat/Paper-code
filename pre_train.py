import torch
import os
import numpy as np
import gc
import warnings
import matplotlib.pyplot as plt
import random
from gcn import GCN, moco, MLP, ProjectionHead
from Discriminator import Discriminator
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
import torch.nn as nn
import scipy
from readout import AvgReadout

warnings.filterwarnings("ignore")
INF = float("inf")

_dataset = "citeseer"
_nodenum = {"cora": 1433, "citeseer": 3327, "pubmed": 500, "ogb": 128, "chameleon": 2325, "film": 932, "squirrel": 2089}

train_config = {
    "gpu_id": 0,
    "mask_rate": 0,
    "negative_sample": 0.3,
    "dataset": _dataset,
    "epochs": 1000,
    "pretrain_hop_num": 1,
    "lr": 0.0001,
    "weight_decay": 0.0001,
    "model": "GCN",
    "save_model_dir_mlp": "C:/Users/lenovo/PycharmProjects/pythonProject/ourdumps/" + _dataset + "/GCN_mask",
    "save_model_dir_gcn": "C:/Users/lenovo/PycharmProjects/pythonProject/ourdumps/" + _dataset + "/GCN_context",
    "save_model_dir_dis": "C:/Users/lenovo/PycharmProjects/pythonProject/ourdumps/" + _dataset + "/GCN_dis",
    "seed": 0,
    "dropout": 0.5,
    "node_feature_dim": _nodenum[_dataset],
    "hidden_dim": 128,
    "gcn_hidden_dim": 128,
    "mlp_layer": 2,
}

# Katz index calculation for node pairs
def compute_katz_index(adj_matrix, u, v, beta, max_iterations=5):
    katz_index = 0
    A = adj_matrix.to_dense()  # Convert sparse matrix to dense matrix
    for l in range(1, max_iterations + 1):
        katz_index += (beta ** l) * A.pow(l)[u, v]
    return katz_index

# Structural entropy calculation for node pairs
def compute_structural_entropy(adj_matrix, u, v):
    adj_matrix_dense = adj_matrix.to_dense()
    neighbors_u = adj_matrix_dense[u].nonzero().view(-1)
    neighbors_v = adj_matrix_dense[v].nonzero().view(-1)
    path_set = list(set(neighbors_u.tolist()) & set(neighbors_v.tolist()))  # Convert to list
    path_set = torch.tensor(path_set, dtype=torch.long).to(adj_matrix.device)  # Convert to tensor with dtype=torch.long
    path_degrees = adj_matrix_dense[path_set].sum(dim=1)
    path_probabilities = path_degrees / path_degrees.sum()
    entropy = -(path_probabilities * path_probabilities.log()).sum()
    return entropy

def compute_weights(adj_matrix, beta, lambda_1, lambda_2, max_iterations=10):
    num_nodes = adj_matrix.size(0)
    weights = torch.zeros(num_nodes, num_nodes).to(adj_matrix.device)
    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):  # Avoid redundant calculation of symmetric pairs
            H1 = compute_katz_index(adj_matrix, u, v, beta, max_iterations)
            H2 = compute_structural_entropy(adj_matrix, u, v)
            weight_uv = lambda_1 * H1 + lambda_2 * H2
            weights[u, v] = weight_uv
            weights[v, u] = weight_uv  # Symmetric matrix
    return weights

# Set device for training
def set_device(gpu_id):
    device = torch.device(f"cuda:{gpu_id}" if gpu_id != -1 else "cpu")
    if gpu_id != -1:
        torch.cuda.set_device(device)
    return device

# Set random seed for reproducibility
def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)

# Load dataset
def load_data(dataset_name, device):
    dataset = Planetoid(root='', name=dataset_name, transform=NormalizeFeatures())
    data = dataset[0]
    nodenum = data.num_nodes
    features = data.x.to(device)
    edge_index = data.edge_index
    sparse_tensor = torch.sparse_coo_tensor(
        indices=edge_index,
        values=torch.ones(edge_index.size(1)),
        size=(nodenum, nodenum)
    ).coalesce().to(device)
    return dataset, features, sparse_tensor, nodenum, edge_index

# Plot training loss
def plot_loss(plt_x, plt_y, filename):
    plt.figure()
    plt.plot(plt_x, plt_y)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig(filename)
    plt.close()

# Pre-training function with contrastive learning
def pre_train():
    set_seed(train_config["seed"])

    # Set device
    device = set_device(train_config["gpu_id"])

    # Create models
    mlp = MLP(train_config).to(device)
    gcn = GCN(train_config).to(device)
    dis = Discriminator(train_config).to(device)
    projection_head = ProjectionHead(train_config["gcn_hidden_dim"], train_config["gcn_hidden_dim"]).to(device)

    # Load data
    dataset, features, adj_normal, nodenum, edge_index = load_data(_dataset, device)

    # Compute Katz index and structural entropy
    beta = 0.1  # Decay factor for Katz index
    lambda_1 = 0.5  # Weight for Katz index
    lambda_2 = 0.5  # Weight for structural entropy
    weights = compute_weights(adj_normal, beta, lambda_1, lambda_2)  # Combined weight matrix

    # Optimizer setup
    optimizer = torch.optim.AdamW([{
        "params": mlp.parameters(), "lr": train_config["lr"], "weight_decay": train_config["weight_decay"]
    }, {
        "params": gcn.parameters(), "lr": train_config["lr"], "weight_decay": train_config["weight_decay"]
    }, {
        "params": dis.parameters(), "lr": train_config["lr"], "weight_decay": train_config["weight_decay"], "amsgrad": True
    }, {
        "params": projection_head.parameters(), "lr": train_config["lr"], "weight_decay": train_config["weight_decay"]
    }])

    # Loss functions
    b_xent = nn.BCEWithLogitsLoss()
    xent = nn.CrossEntropyLoss()

    # Best result initialization
    best_total_loss = INF
    best_epoch = -1

    plt_x, plt_y = [], []

    for epoch in range(train_config['epochs']):
        optimizer.zero_grad()
        dis.train()
        mlp.train()
        gcn.train()
        projection_head.train()

        # DGI loss calculation
        shuf_fts = features[np.random.permutation(nodenum), :].to(device)
        lbl = torch.cat((torch.ones(nodenum), torch.zeros(nodenum))).to(device)

        indices = adj_normal.coalesce().indices()
        values = adj_normal.coalesce().values()

        # DGI loss with projection head
        logit = dgi(gcn, dis, features, shuf_fts, indices, values, None, None, None, projection_head)

        # Check if logits contain NaN or INF
        if torch.any(torch.isnan(logit)) or torch.any(torch.isinf(logit)):
            print(f"NaN or INF detected in logits at epoch {epoch}")
            break

        loss_1 = b_xent(logit, lbl)
        loss_1.requires_grad_(True)

        # Check loss_1 for NaN or INF
        if torch.any(torch.isnan(loss_1)) or torch.any(torch.isinf(loss_1)):
            print(f"NaN or INF detected in loss_1 at epoch {epoch}")
            break

        # Contrastive loss with Katz and entropy weights
        pre_mlp = mlp(features)
        pre_gcn = gcn(features, indices, values)

        loss_2 = moco(pre_mlp, pre_gcn, weights)
        loss_2.requires_grad_(True)

        # Check loss_2 for NaN or INF
        if torch.any(torch.isnan(loss_2)) or torch.any(torch.isinf(loss_2)):
            print(f"NaN or INF detected in loss_2 at epoch {epoch}")
            break

        # Total loss
        weight_dgi = 1.0
        weight_contrastive = 0.5
        total_loss = weight_dgi * loss_1 + weight_contrastive * loss_2

        # Check total_loss for NaN or INF
        if torch.any(torch.isnan(total_loss)) or torch.any(torch.isinf(total_loss)):
            print(f"NaN or INF detected in total_loss at epoch {epoch}")
            break

        # Plot loss
        plt_x.append(epoch)
        plt_y.append(total_loss.item())
        plot_loss(plt_x, plt_y, 'epoch_loss.png')

        # Save best model
        if total_loss < best_total_loss:
            best_total_loss = total_loss
            best_epoch = epoch
            torch.save({
                'epoch': epoch,
                'mlp_state_dict': mlp.state_dict(),
                'gcn_state_dict': gcn.state_dict(),
                'dis_state_dict': dis.state_dict(),
                'projection_head_state_dict': projection_head.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'total_loss': total_loss,
            }, os.path.join(train_config["save_model_dir_mlp"], 'best_model.pt'))
            print(f"Best model updated at epoch {epoch} with total loss: {total_loss:.4f}")

        # Backpropagation and optimization
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        gc.collect()

    print(f"Training completed. Best model was found at epoch {best_epoch} with total loss: {best_total_loss:.4f}")


# DGI function (Deep Graph Infomax)
def dgi(gcn, dis, x1, x2, indices, values, msk, samp_bias1, samp_bias2, projection_head):
    read = AvgReadout()
    h_1 = gcn(x1, indices, values)
    h_2 = gcn(x2, indices, values)

    h_1_proj = projection_head(h_1)
    h_2_proj = projection_head(h_2)

    c = read(h_1_proj, msk)
    c = torch.sigmoid(c)

    ret = dis(c, h_1_proj, h_2_proj, samp_bias1, samp_bias2)
    return ret


# Main entry point
if __name__ == "__main__":
    pre_train()
