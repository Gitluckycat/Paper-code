import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from readout import AvgReadout


def pre_train(pretrain_mask, pretrain_context, X, adj, config, label_num, features):
    indices = adj.coalesce().indices()
    values = adj.coalesce().values()

    pretrain_mask.eval()
    pretrain_context.eval()

    pred_mask = pretrain_mask(features)
    pred_context = pretrain_context(X, indices, values)

    pro_pred_mask = pred_mask[-label_num:, ]
    pro_pred_context = pred_context[-label_num:, ]

    return pred_mask, pred_context, pro_pred_mask, pro_pred_context


class graph_prompt_structure(nn.Module):
    def __init__(self, feature, adj, prototype, num_nodes, label_num, device, trainset, projection_head_path):
        super(graph_prompt_structure, self).__init__()

        # 基础模型属性初始化
        self.device = device
        self.feature = feature
        self.adj = adj
        self.prototype = prototype
        self.num_nodes = num_nodes
        self.trainset = trainset
        self.label_num = label_num  # 使用传递的 label_num 而不是固定为 2

        # 原型提示权重
        self.weight = None

        # 上下文提示 tokens，用于存储 reset_parameters_2 创建的上下文信息
        self.context_tokens = None

        # 获取稀疏图的索引和值
        self.values = adj.coalesce().values()
        self.indices = adj.coalesce().indices()

        # 初始化原型和上下文提示的邻接矩阵索引
        self.new_indices = self.indices.tolist()
        self.new_indices_2 = self.indices.tolist()

        # 加载预训练好的投影头参数
        self.projection_head = torch.load(projection_head_path)
        self.projection_head = self.projection_head.to(self.device)  # 确保模型在正确的设备上

    def reset_parameters(self, pre_train_model, prototype_ind, rate):
        # 原型提示的参数初始化（和之前一样）
        pred = pre_train_model(self.feature.to(self.device), self.indices, self.values)
        prototype = []
        for i in range(self.label_num):
            _p = torch.mean(pred[prototype_ind[i]], dim=0)
            prototype.append(_p.tolist())
        prototype = torch.FloatTensor(prototype).to(self.device)
        _weight = torch.mm(pred, prototype.T)

        random_indices = random.sample(range(_weight.size(0)), int(_weight.size(0) * rate))
        combined_set = set(random_indices).union(self.trainset.tolist())
        unique_list = list(combined_set)
        self.weight = torch.nn.Parameter(_weight[unique_list])

        repeated_list = [i for _ in range(self.label_num) for i in unique_list]
        label_list = []
        for i in range(self.label_num):
            temp = [i + self.num_nodes for _ in unique_list]
            label_list += temp

        self.new_indices[0] = self.new_indices[0] + repeated_list
        self.new_indices[1] = self.new_indices[1] + label_list
        self.new_indices = torch.tensor(self.new_indices).to(self.device)

        X_feature = torch.zeros((self.num_nodes + self.label_num, self.feature.shape[1]))
        X_feature[:self.num_nodes] = self.feature
        X_feature[self.num_nodes:] = self.prototype

        return X_feature.to(self.device)

    def reset_parameters_2(self, pre_train_model, prototype_ind, eta_neighbors=5):
        # Step 1: 使用预训练模型计算节点表示
        pred = pre_train_model(self.feature.to(self.device), self.indices, self.values)

        # Step 2: 增强标注节点的上下文表示
        context_tokens = []
        readout = AvgReadout()  # 使用 AvgReadout 类进行池化
        for i in range(self.label_num):
            labeled_nodes = prototype_ind[i]  # 获取类 i 的标注节点
            neighbor_nodes = []
            for node in labeled_nodes:
                # 获取每个标注节点的 eta 个邻居节点
                neighbors = self.indices[1][self.indices[0] == node][:eta_neighbors]
                neighbor_nodes.extend(neighbors.tolist())

            # 将标注节点与其邻居节点结合
            combined_nodes = list(set(labeled_nodes + neighbor_nodes))

            # 构造 Hc，并通过 AvgReadout 对节点进行聚合
            Hc = pred[combined_nodes]
            msk = torch.ones(len(combined_nodes))  # 创建掩码，用于标识哪些节点被选中
            class_summary = readout(Hc, msk)  # 使用 AvgReadout 类对选中节点进行汇聚
            context_tokens.append(class_summary)

        # Step 3: 创建可学习的上下文提示
        context_tokens = torch.stack(context_tokens)  # 形状为 [label_num, embedding_dim]
        context_tokens = nn.Parameter(context_tokens.to(self.device))  # 将其设置为可学习参数

        # 保存上下文提示到模型的属性中
        self.context_tokens = context_tokens

        # Step 4: 更新特征矩阵以包括上下文提示
        X_feature = torch.zeros((self.num_nodes + self.label_num, self.feature.shape[1]))
        X_feature[:self.num_nodes] = self.feature
        X_feature[self.num_nodes:] = context_tokens

        return X_feature.to(self.device)

    def forward(self, X, indices, values, pre_train_mask, pre_train_context, config, prompt_type="prototype"):
        if prompt_type == "prototype":
            # 原型提示的前向传播逻辑
            new_values = self.values
            for i in range(self.label_num):
                new_values = torch.cat((new_values, F.softmax(self.weight)[:, i]), dim=0)

            # 构建包含原始图与原型提示的邻接关系的稀疏矩阵
            sparse_tensor = torch.sparse_coo_tensor(
                indices=self.new_indices,
                values=new_values,
                size=(self.num_nodes + self.label_num, self.num_nodes + self.label_num)
            )
            sparse_tensor = sparse_tensor.coalesce()

            # 使用 GCN 进行图的前向传播，以生成节点表示
            pred_mask, pred_context, pro_pred_mask, pro_pred_context = pre_train(pre_train_mask, pre_train_context, X,
                                                                                 sparse_tensor, config, self.label_num,
                                                                                 self.feature.to(self.device))

            # 返回全部节点表示和标注节点的原型增强表示
            return pred_mask, pred_context, pro_pred_mask, pro_pred_context, self.weight

        elif prompt_type == "contextual":
            # 使用 reset_parameters_2 中生成的上下文提示
            context_tokens = self.context_tokens  # 直接引用模型中的上下文提示

            # Step 1: 使用 GCN 生成初始的所有节点表示
            node_representation = pre_train_context(X, indices, values)

            # Step 2: 将上下文提示加入标注节点特征的表示
            # 直接使用已经生成的上下文提示，不再重新计算增强
            enhanced_features = torch.cat([node_representation, context_tokens], dim=1)

            # 使用投影头对特征进行映射
            enhanced_features = self.projection_head(enhanced_features)  # [num_nodes, gcn_hidden_dim]

            # 返回所有节点的表示和增强后的标注节点特征
            return node_representation, enhanced_features



