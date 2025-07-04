import torch
import os
import numpy as np
import gc
import warnings
import random
from gcn import GCN, MLP, ProjectionHead
from Discriminator import Discriminator
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.transforms import NormalizeFeatures
from prompt_layer import graph_prompt_structure
from utils import correctness_GPU, mask_select_emb
import torch.nn as nn
from readout import AvgReadout
import pickle

warnings.filterwarnings("ignore")
INF = float("inf")

# Dataset and training configuration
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
    "save_model_dir_context": "../ourdumps/" + _dataset + "/GCN_context_finetune",
    "save_model_dir_prototype": "../ourdumps/" + _dataset + "/GCN_prototype_finetune",
    "seed": 0,
    "dropout": 0.5,
    "node_feature_dim": _nodenum[_dataset],
    "hidden_dim": 128,
    "gcn_hidden_dim": 128,
    "context_token_dim": 32,
    "mlp_layer": 2,
    "shots": 5,  # 每个类别节点数量
    "num_2": 100,  # 控制上下文提示中每个类别的伪标签数量
    "normal_ratio": 2  # 控制正常节点和异常节点伪标签的数量比例
}

def train(X_feature, pre_train_model_mask, pre_train_model_context, model, optimizer, device, config, label_num,
          trainmask, node_label):
    model.train()
    embedding_mask, embedding_context, pro_pred_mask, pro_pred_context, weight = model.forward(pre_train_model_mask,
                                                                                               pre_train_model_context,
                                                                                               X_feature, config)

    embedding_mask = embedding_mask.to(device)
    embedding_mask = mask_select_emb(embedding_mask, trainmask, device)
    embedding_context = embedding_context.to(device)
    embedding_context = mask_select_emb(embedding_context, trainmask, device)

    label_num = torch.tensor(label_num).to(device)

    sim = torch.mm(embedding_mask, pro_pred_context.t())
    pred = F.softmax(sim, dim=1)
    criterion = torch.nn.CrossEntropyLoss(reduction='mean')
    reg_loss = criterion(pred, node_label.squeeze().type(torch.LongTensor).to(device))

    reg_loss.requires_grad_(True)
    _pred = torch.argmax(pred, dim=1, keepdim=True)
    accuracy = correctness_GPU(_pred, node_label)

    reg_loss.backward(retain_graph=True)
    optimizer.step()
    optimizer.zero_grad()
    gc.collect()
    print("train loss", reg_loss.item())
    return reg_loss, accuracy

def generate_pseudo_labels(features, gcn, dis, labeled_nodes, max_pseudo_labels=100, confidence_threshold=0.9):
    with torch.no_grad():
        # 使用 GCN 对所有节点生成嵌入
        h_1 = gcn(features)

        # 使用判别器生成 logits
        logits = dis(h_1, h_1, h_1, None, None)

        # 计算概率
        probabilities = torch.softmax(logits, dim=-1)

        # 获取最大置信度以及预测标签
        confidence, predicted_labels = torch.max(probabilities, dim=-1)

        # 获取所有未标定节点（未标记节点的索引）
        all_nodes = torch.arange(features.size(0))
        unlabeled_nodes = torch.tensor([n for n in all_nodes if n not in labeled_nodes], dtype=torch.long)

        # 选择置信度超过阈值的未标记节点
        high_confidence_nodes = unlabeled_nodes[confidence[unlabeled_nodes] > confidence_threshold]

        # 按类别分配节点（异常节点与正常节点）
        normal_nodes = high_confidence_nodes[predicted_labels[high_confidence_nodes] == 0]  # 假设 0 代表正常节点
        anomaly_nodes = high_confidence_nodes[predicted_labels[high_confidence_nodes] == 1]  # 假设 1 代表异常节点

        # 控制每个类别的伪标签数量
        normal_nodes = normal_nodes[:min(len(normal_nodes), train_config["num_2"] * train_config["normal_ratio"])]
        anomaly_nodes = anomaly_nodes[:min(len(anomaly_nodes), train_config["num_2"])]

        # 合并正常节点和异常节点
        pseudo_nodes = torch.cat((normal_nodes, anomaly_nodes), dim=0)

        # 生成伪标签
        pseudo_labels = predicted_labels[pseudo_nodes]

    return pseudo_nodes, pseudo_labels


def dgi_with_pseudo_labels(gcn, dis, x, indices, values, pseudo_labels, projection_head):
    read = AvgReadout()

    # 使用 GCN 得到节点表示
    h_1 = gcn(x, indices, values)

    # 使用投影头将节点表示映射到相同空间
    h_1_proj = projection_head(h_1)

    # 根据伪标签对节点嵌入进行调整
    for label in torch.unique(pseudo_labels):
        label_mask = (pseudo_labels == label)
        class_specific_mean = h_1_proj[label_mask].mean(dim=0)
        h_1_proj[label_mask] = h_1_proj[label_mask] + class_specific_mean

    # 对节点嵌入进行汇聚，得到图级别表示
    c = read(h_1_proj, None)
    c = torch.sigmoid(c)

    # 使用判别器计算图表示和节点表示的相似性
    ret = dis(c, h_1_proj, h_1_proj, None, None)

    return ret

def fine_tune():
    # 设置随机种子以确保可复现性
    torch.manual_seed(train_config["seed"])
    np.random.seed(train_config["seed"])
    torch.cuda.manual_seed(train_config["seed"])
    random.seed(train_config["seed"])

    # 创建保存模型的目录
    save_model_dir_context = train_config["save_model_dir_context"]
    save_model_dir_prototype = train_config["save_model_dir_prototype"]
    os.makedirs(save_model_dir_context, exist_ok=True)
    os.makedirs(save_model_dir_prototype, exist_ok=True)

    # 设置设备
    device = torch.device("cuda:%d" % train_config["gpu_id"] if train_config["gpu_id"] != -1 else "cpu")
    if train_config["gpu_id"] != -1:
        torch.cuda.set_device(device)

    # 加载预训练模型
    gcn = GCN(train_config)
    gcn.load_state_dict(torch.load(os.path.join("../ourdumps/", _dataset, "GCN_context", "best.pt")))  # 保持原始路径
    gcn = gcn.to(device)

    mlp = MLP(train_config)
    mlp.load_state_dict(torch.load(os.path.join("../ourdumps/", _dataset, "GCN_mask", "best.pt")))  # 保持原始路径
    mlp = mlp.to(device)

    dis = Discriminator(train_config)
    dis.load_state_dict(torch.load(os.path.join("../ourdumps/", _dataset, "GCN_dis", "best_dis_1.pkl")))  # 保持原始路径
    dis = dis.to(device)

    # 加载预训练好的投影头
    projection_head = ProjectionHead(train_config["gcn_hidden_dim"], train_config["gcn_hidden_dim"])
    projection_head.load_state_dict(torch.load(os.path.join("../ourdumps/", _dataset, "projection_head", "best.pt")))  # 保持原始路径
    projection_head = projection_head.to(device)

    # 冻结 GCN, MLP, 判别器 和 投影头的参数
    for param in gcn.parameters():
        param.requires_grad = False
    for param in mlp.parameters():
        param.requires_grad = False
    for param in dis.parameters():
        param.requires_grad = False
    for param in projection_head.parameters():
        param.requires_grad = False

    # 加载数据集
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

    nodelabelnum = nodelabel.max() + 1

    if _dataset in ["cora", "citeseer", "pubmed"]:
        trainset = np.where(trainmask)[0]
        valset = np.where(valmask)[0]
        valset = torch.tensor(valset, dtype=int)

        newtrainset = []
        random.shuffle(trainset)
        count = train_config["shots"]
        for i in range(nodelabelnum):
            _temp = 0
            for j in trainset:
                if nodelabel[j] == i:
                    newtrainset.append(j)
                    _temp = _temp + 1
                    if _temp == count:
                        break
        trainset = torch.tensor(newtrainset, dtype=int)
        trainmask = torch.zeros(nodenum, dtype=torch.bool)
        trainmask[trainset] = True

    features = features.to(device)
    nodelabel = nodelabel.to(device)
    sparse_tensor = torch.sparse_coo_tensor(
        indices=edge_index,
        values=torch.ones(edge_index.size(1)),
        size=(nodenum, nodenum)
    )
    adj_normal = sparse_tensor.coalesce()
    adj_normal = adj_normal.to(device)

    # 初始化原型提示
    prototype_ind = []
    for i in range(nodelabel.max() + 1):
        prototype_ind.append([])

    # 选择每个类别中指定数量的训练节点
    for i in trainmask.nonzero().squeeze():
        if len(prototype_ind[nodelabel[i]]) < train_config["shots"]:
            prototype_ind[int(nodelabel[i])].append(int(i))

    prototype = []
    for i in range(nodelabel.max() + 1):
        if len(prototype_ind[i]) > 0:
            _p = torch.mean(features[prototype_ind[i],], dim=0)
            prototype.append(_p.tolist())
    prototype = torch.FloatTensor(prototype).to(device)

    model = graph_prompt_structure(features, adj_normal, prototype, nodenum, nodelabel.max() + 1, device, trainmask)
    model = model.to(device)

    # --------------------
    # 原型提示的微调过程
    # --------------------
    optimizer_prototype = torch.optim.AdamW([{"params": model.weight, "lr": train_config["lr"], "weight_decay": train_config["weight_decay"]}])
    best_reg_losses_prototype = INF
    best_reg_epochs_prototype = -1

    nodelabel = nodelabel.to(device)

    trainmask, valmask, testmask = trainmask.to(device), valmask.to(device), testmask.to(device)
    trainlabel = torch.masked_select(nodelabel, torch.tensor(trainmask, dtype=bool)).unsqueeze(1)
    vallabel = torch.masked_select(nodelabel, torch.tensor(valmask, dtype=bool)).unsqueeze(1)
    testlabel = torch.masked_select(nodelabel, torch.tensor(testmask, dtype=bool)).unsqueeze(1)

    for epoch in range(train_config["epochs"]):
        mean_reg_loss, accfold = train(features, mlp, gcn, model, optimizer_prototype,
                                       device, train_config, nodelabelnum, trainmask, trainlabel)
        torch.save(model.state_dict(), os.path.join(save_model_dir_context, 'epoch%d_prototype.pt' % (epoch)))

    # --------------------
    # 上下文提示的微调过程
    # --------------------
    optimizer_contextual = torch.optim.AdamW([{"params": model.context_tokens, "lr": train_config["lr"], "weight_decay": train_config["weight_decay"]}])
    best_reg_losses_contextual = INF
    best_reg_epochs_contextual = -1

    # 控制生成的伪标签数量，确保异常节点和正常节点的数量
    pseudo_nodes, pseudo_labels = generate_pseudo_labels(features, gcn, dis, trainset, max_pseudo_labels=train_config["num_2"])

    for epoch in range(train_config['epochs']):
        optimizer_contextual.zero_grad()
        model.train()

        # 使用上下文提示后的特征矩阵 X_feature_contextual 进行微调
        logits = dgi_with_pseudo_labels(
            gcn,
            dis,
            features,
            features,
            adj_normal.indices(),
            adj_normal.values(),
            pseudo_labels,
            projection_head
        )
        lbl = pseudo_labels[trainmask]
        b_xent = nn.BCEWithLogitsLoss()
        loss_contextual = b_xent(logits[trainmask], lbl)
        loss_contextual.requires_grad_(True)

        if loss_contextual <= best_reg_losses_contextual:
            best_reg_losses_contextual = loss_contextual
            best_reg_epochs_contextual = epoch
            torch.save(model.state_dict(), os.path.join(save_model_dir_context, 'contextual_epoch%d.pt' % (epoch)))

        loss_contextual.backward()
        optimizer_contextual.step()

    # -------------------- 保存最终识别的节点 --------------------
    model.eval()
    with torch.no_grad():
        h_1 = gcn(features, adj_normal.indices(), adj_normal.values())
        logits = dis(h_1, h_1, h_1, None, None)
        identified_nodes = torch.argmax(logits, dim=1).cpu().numpy()
        with open(os.path.join(save_model_dir_context, "identified_nodes_final.pkl"), "wb") as f:
            pickle.dump(identified_nodes, f)

    print("Fine-tuning completed. Identified nodes saved.")

fine_tune()
