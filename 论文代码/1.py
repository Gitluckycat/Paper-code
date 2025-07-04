import torch
import os
import numpy as np
import gc
import random
from gcn import GCN, moco, MLP, ProjectionHead
from Discriminator import Discriminator
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
import torch.nn as nn
from readout import AvgReadout

INF = float("inf")

_dataset = "citeseer"
_nodenum = {"cora": 1433, "citeseer": 3703, "pubmed": 500, "ogb": 128, "chameleon": 2325, "film": 932, "squirrel": 2089}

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
def compute_katz_index(adj_matrix, u, v, beta, max_iterations=10):
    katz_index = 0
    A = adj_matrix.to_dense()  # Convert sparse matrix to dense matrix

    # Initialize A^1 = A
    A_l = A
    for l in range(1, max_iterations + 1):
        katz_index += (beta ** l) * A_l[u, v]  # Add the contribution of A^l
        # Update A_l for the next iteration (A^(l+1) = A^l @ A)
        A_l = torch.matmul(A_l, A)

    return katz_index

# Structural entropy calculation for node pairs
def compute_structural_entropy(adj_matrix, u, v, epsilon=1e-10):
    adj_matrix_dense = adj_matrix.to_dense() if adj_matrix.is_sparse else adj_matrix
    neighbors_u = adj_matrix_dense[u].nonzero().view(-1)
    neighbors_v = adj_matrix_dense[v].nonzero().view(-1)
    path_set = list(set(neighbors_u.tolist()) & set(neighbors_v.tolist()))
    path_set = torch.tensor(path_set, dtype=torch.long).to(adj_matrix.device)

    if len(path_set) == 0:
        return 0

    path_degrees = adj_matrix_dense[path_set].sum(dim=1)
    path_probabilities = path_degrees / path_degrees.sum()
    path_probabilities = torch.clamp(path_probabilities, min=epsilon)
    entropy = -(path_probabilities * path_probabilities.log()).sum()

    return entropy

# Weight calculation function with Katz and Structural Entropy
def compute_weights(adj_matrix, beta, lambda_1, lambda_2, max_iterations=10):
    num_nodes = adj_matrix.size(0)
    weights = torch.zeros(num_nodes, num_nodes).to(adj_matrix.device)

    for u in range(num_nodes):
        for v in range(u + 1, num_nodes):  # Avoid redundant calculation of symmetric pairs
            if adj_matrix[u, v] == 1:  # Only compute for connected node pairs
                # Compute Katz index
                H1 = compute_katz_index(adj_matrix, u, v, beta, max_iterations)

                # Compute Structural entropy
                H2 = compute_structural_entropy(adj_matrix, u, v)

                weight_uv = lambda_1 * H1 + lambda_2 * H2
                weights[u, v] = weight_uv
                weights[v, u] = weight_uv  # Symmetric matrix

    return weights

def set_device(gpu_id):
    device = torch.device(f"cuda:{gpu_id}" if gpu_id != -1 else "cpu")
    if gpu_id != -1:
        torch.cuda.set_device(device)
    return device

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)

def load_data(dataset_name, device):
    dataset = Planetoid(root='', name=dataset_name, transform=NormalizeFeatures())
    data = dataset[0]
    nodenum = data.num_nodes
    edge_index = data.edge_index
    sparse_tensor = torch.sparse_coo_tensor(
        indices=edge_index,
        values=torch.ones(edge_index.size(1)),
        size=(nodenum, nodenum)
    ).coalesce().to(device)
    return dataset, data.x.to(device), sparse_tensor, nodenum, edge_index

# Check loss values for NaN or Inf
def check_loss(loss_1, loss_2, total_loss):
    if torch.isnan(loss_1).any() or torch.isinf(loss_1).any():
        print("Loss 1 has NaN or inf")
    if torch.isnan(loss_2).any() or torch.isinf(loss_2).any():
        print("Loss 2 has NaN or inf")
    if torch.isnan(total_loss).any() or torch.isinf(total_loss).any():
        print("Total loss has NaN or inf")

# Weight initialization function
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)

# Gradient clipping function to avoid exploding gradients
def clip_gradients(model, max_norm=1.0):
    for param in model.parameters():
        if param.grad is not None:
            param.grad.data = torch.clamp(param.grad.data, -max_norm, max_norm)

def pre_train():
    set_seed(train_config["seed"])

    # Set device
    device = set_device(train_config["gpu_id"])

    # Create models
    mlp = MLP(train_config).to(device)
    gcn = GCN(train_config).to(device)
    dis = Discriminator(train_config).to(device)
    projection_head = ProjectionHead(train_config["gcn_hidden_dim"], train_config["gcn_hidden_dim"]).to(device)

    # Initialize weights
    gcn.apply(init_weights)
    mlp.apply(init_weights)
    dis.apply(init_weights)
    projection_head.apply(init_weights)

    # Load data
    dataset, features, adj_normal, nodenum, edge_index = load_data(_dataset, device)

    # Compute Katz index and structural entropy
    beta = 0.1
    lambda_1 = 0.5
    lambda_2 = 0.5
    weights = compute_weights(adj_normal, beta, lambda_1, lambda_2)

    # Optimizer setup
    optimizer = torch.optim.AdamW([{
        "params": mlp.parameters(), "lr": train_config["lr"], "weight_decay": train_config["weight_decay"]
    }, {
        "params": gcn.parameters(), "lr": train_config["lr"], "weight_decay": train_config["weight_decay"]
    }, {
        "params": dis.parameters(), "lr": train_config["lr"], "weight_decay": train_config["weight_decay"],
        "amsgrad": True
    }, {
        "params": projection_head.parameters(), "lr": train_config["lr"], "weight_decay": train_config["weight_decay"]
    }])

    # Loss functions
    b_xent = nn.BCEWithLogitsLoss()
    xent = nn.CrossEntropyLoss()

    # Best result initialization
    best_total_loss = INF
    best_epoch = -1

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

        loss_1 = b_xent(logit, lbl)
        loss_1.requires_grad_(True)

        # Contrastive loss with Katz and entropy weights
        pre_mlp = mlp(features)
        pre_gcn = gcn(features, indices, values)

        loss_2 = moco(pre_mlp, pre_gcn, weights)
        loss_2.requires_grad_(True)

        # Total loss
        weight_dgi = 1.0
        weight_contrastive = 0.5
        total_loss = weight_dgi * loss_1 + weight_contrastive * loss_2

        # Check for NaN or inf in loss
        check_loss(loss_1, loss_2, total_loss)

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
        clip_gradients(gcn)  # Gradient clipping to avoid exploding gradients
        clip_gradients(mlp)
        clip_gradients(dis)
        clip_gradients(projection_head)
        optimizer.step()

        # Print training status
        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss 1: {loss_1.item():.4f}, Loss 2: {loss_2.item():.4f}, Total Loss: {total_loss.item():.4f}")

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
