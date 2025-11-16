"""
Baseline推荐模型实现
基于比赛.tex中的历史推荐算法
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class MatrixFactorization(nn.Module):
    """
    矩阵分解 (MF) - 2006年Netflix Prize
    基本的协同过滤模型
    """
    def __init__(self, num_users, num_items, embed_dim=64):
        super(MatrixFactorization, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        
        # 用户和物品嵌入
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_embedding = nn.Embedding(num_items, embed_dim)
        
        # 偏置项
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.global_bias = nn.Parameter(torch.zeros(1))
        
        # 初始化
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)
    
    def forward(self, user_ids, item_ids):
        """
        前向传播
        r_ui = p_u^T * q_i + b_u + b_i + mu
        """
        user_emb = self.user_embedding(user_ids)  # [batch_size, embed_dim]
        item_emb = self.item_embedding(item_ids)  # [batch_size, embed_dim]
        
        # 内积
        prediction = torch.sum(user_emb * item_emb, dim=1, keepdim=True)  # [batch_size, 1]
        
        # 加上偏置
        prediction += self.user_bias(user_ids) + self.item_bias(item_ids) + self.global_bias
        
        # 使用tanh限制范围（与MG-GAT保持一致）
        r_mid, r_scale = 2.5, 2.5
        prediction = r_mid + r_scale * torch.tanh(prediction / 5.0)
        
        return prediction


class NeuralCollaborativeFiltering(nn.Module):
    """
    神经协同过滤 (NCF) - He et al. 2017
    结合GMF和MLP的深度学习推荐模型
    """
    def __init__(self, num_users, num_items, embed_dim=64, hidden_layers=[128, 64, 32]):
        super(NeuralCollaborativeFiltering, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        
        # GMF部分：广义矩阵分解
        self.gmf_user_embedding = nn.Embedding(num_users, embed_dim)
        self.gmf_item_embedding = nn.Embedding(num_items, embed_dim)
        
        # MLP部分
        self.mlp_user_embedding = nn.Embedding(num_users, embed_dim)
        self.mlp_item_embedding = nn.Embedding(num_items, embed_dim)
        
        # MLP层
        mlp_layers = []
        input_dim = embed_dim * 2
        for hidden_dim in hidden_layers:
            mlp_layers.append(nn.Linear(input_dim, hidden_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(0.2))
            input_dim = hidden_dim
        self.mlp = nn.Sequential(*mlp_layers)
        
        # 最终预测层
        self.output_layer = nn.Linear(embed_dim + hidden_layers[-1], 1)
        
        # 初始化
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.gmf_user_embedding.weight, std=0.01)
        nn.init.normal_(self.gmf_item_embedding.weight, std=0.01)
        nn.init.normal_(self.mlp_user_embedding.weight, std=0.01)
        nn.init.normal_(self.mlp_item_embedding.weight, std=0.01)
        
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        
        nn.init.xavier_uniform_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
    
    def forward(self, user_ids, item_ids):
        """
        前向传播：GMF + MLP
        """
        # GMF部分：元素级乘积
        gmf_user_emb = self.gmf_user_embedding(user_ids)
        gmf_item_emb = self.gmf_item_embedding(item_ids)
        gmf_output = gmf_user_emb * gmf_item_emb  # [batch_size, embed_dim]
        
        # MLP部分：拼接后通过神经网络
        mlp_user_emb = self.mlp_user_embedding(user_ids)
        mlp_item_emb = self.mlp_item_embedding(item_ids)
        mlp_input = torch.cat([mlp_user_emb, mlp_item_emb], dim=1)  # [batch_size, embed_dim*2]
        mlp_output = self.mlp(mlp_input)  # [batch_size, hidden_layers[-1]]
        
        # 拼接GMF和MLP输出
        concat_output = torch.cat([gmf_output, mlp_output], dim=1)
        
        # 最终预测
        prediction = self.output_layer(concat_output)
        
        # 使用tanh限制范围（与MG-GAT保持一致）
        r_mid, r_scale = 2.5, 2.5
        prediction = r_mid + r_scale * torch.tanh(prediction / 5.0)
        
        return prediction


class LightGCN(nn.Module):
    """
    LightGCN - He et al. 2020
    简化的图卷积推荐模型
    """
    def __init__(self, num_users, num_items, embed_dim=64, n_layers=3):
        super(LightGCN, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        
        # 用户和物品嵌入
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_embedding = nn.Embedding(num_items, embed_dim)
        
        # 初始化
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
    
    def forward(self, user_ids, item_ids, user_item_graph):
        """
        前向传播
        
        Args:
            user_ids: 用户ID [batch_size]
            item_ids: 物品ID [batch_size]
            user_item_graph: 用户-物品二部图 [num_users+num_items, num_users+num_items]
        """
        # 初始嵌入
        all_embeddings = torch.cat([
            self.user_embedding.weight,  # [num_users, embed_dim]
            self.item_embedding.weight   # [num_items, embed_dim]
        ], dim=0)  # [num_users+num_items, embed_dim]
        
        embeddings_list = [all_embeddings]
        
        # 图卷积传播
        for layer in range(self.n_layers):
            all_embeddings = torch.sparse.mm(user_item_graph, all_embeddings)
            embeddings_list.append(all_embeddings)
        
        # 所有层的平均
        final_embeddings = torch.stack(embeddings_list, dim=0).mean(dim=0)
        
        # 分离用户和物品嵌入
        user_all_embeddings = final_embeddings[:self.num_users]
        item_all_embeddings = final_embeddings[self.num_users:]
        
        # 获取批次嵌入
        user_emb = user_all_embeddings[user_ids]
        item_emb = item_all_embeddings[item_ids]
        
        # 内积预测
        prediction = torch.sum(user_emb * item_emb, dim=1, keepdim=True)
        
        # 使用tanh限制范围（与MG-GAT保持一致）
        r_mid, r_scale = 2.5, 2.5
        prediction = r_mid + r_scale * torch.tanh(prediction / 5.0)
        
        return prediction


class DeepFM(nn.Module):
    """
    DeepFM - Guo et al. 2017
    结合FM和DNN的推荐模型
    """
    def __init__(self, num_users, num_items, user_features_dim, item_features_dim,
                 embed_dim=64, hidden_layers=[128, 64]):
        super(DeepFM, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        
        # 用户和物品ID嵌入（用于FM部分）
        self.user_id_embedding = nn.Embedding(num_users, embed_dim)
        self.item_id_embedding = nn.Embedding(num_items, embed_dim)
        
        # 特征嵌入（FM部分）
        self.user_feature_embedding = nn.Linear(user_features_dim, embed_dim)
        self.item_feature_embedding = nn.Linear(item_features_dim, embed_dim)
        
        # FM的一阶权重
        self.fm_linear_user_id = nn.Embedding(num_users, 1)
        self.fm_linear_item_id = nn.Embedding(num_items, 1)
        self.fm_linear_user_feat = nn.Linear(user_features_dim, 1)
        self.fm_linear_item_feat = nn.Linear(item_features_dim, 1)
        
        # DNN部分
        dnn_layers = []
        input_dim = embed_dim * 4  # user_id + item_id + user_feat + item_feat
        for hidden_dim in hidden_layers:
            dnn_layers.append(nn.Linear(input_dim, hidden_dim))
            dnn_layers.append(nn.BatchNorm1d(hidden_dim))
            dnn_layers.append(nn.ReLU())
            dnn_layers.append(nn.Dropout(0.2))
            input_dim = hidden_dim
        dnn_layers.append(nn.Linear(input_dim, 1))
        self.dnn = nn.Sequential(*dnn_layers)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.user_id_embedding.weight, std=0.01)
        nn.init.normal_(self.item_id_embedding.weight, std=0.01)
        nn.init.zeros_(self.fm_linear_user_id.weight)
        nn.init.zeros_(self.fm_linear_item_id.weight)
    
    def forward(self, user_ids, item_ids, user_features, item_features):
        """
        前向传播：FM + DNN
        """
        # === FM部分 ===
        # 一阶项
        fm_first_order = (
            self.fm_linear_user_id(user_ids) +
            self.fm_linear_item_id(item_ids) +
            self.fm_linear_user_feat(user_features) +
            self.fm_linear_item_feat(item_features)
        )
        
        # 二阶项（特征交互）
        user_id_emb = self.user_id_embedding(user_ids)
        item_id_emb = self.item_id_embedding(item_ids)
        user_feat_emb = self.user_feature_embedding(user_features)
        item_feat_emb = self.item_feature_embedding(item_features)
        
        # 计算所有特征对的交互：sum(v_i * v_j)
        embeddings = torch.stack([user_id_emb, item_id_emb, user_feat_emb, item_feat_emb], dim=1)  # [batch, 4, embed_dim]
        
        # FM二阶：0.5 * (sum^2 - sum_square)
        sum_of_embeddings = torch.sum(embeddings, dim=1)  # [batch, embed_dim]
        sum_of_square = torch.sum(embeddings ** 2, dim=1)  # [batch, embed_dim]
        fm_second_order = 0.5 * torch.sum(sum_of_embeddings ** 2 - sum_of_square, dim=1, keepdim=True)
        
        # FM输出
        fm_output = fm_first_order + fm_second_order
        
        # === DNN部分 ===
        dnn_input = torch.cat([user_id_emb, item_id_emb, user_feat_emb, item_feat_emb], dim=1)
        dnn_output = self.dnn(dnn_input)
        
        # 组合FM和DNN
        prediction = fm_output + dnn_output
        
        # 使用tanh限制范围（与MG-GAT保持一致）
        r_mid, r_scale = 2.5, 2.5
        prediction = r_mid + r_scale * torch.tanh(prediction / 5.0)
        
        return prediction


class WideAndDeep(nn.Module):
    """
    Wide&Deep - Cheng et al. 2016 (Google)
    结合线性模型(Wide)和深度模型(Deep)
    """
    def __init__(self, num_users, num_items, user_features_dim, item_features_dim,
                 embed_dim=64, hidden_layers=[128, 64]):
        super(WideAndDeep, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        
        # Wide部分：线性模型（使用嵌入压缩的ID特征）
        self.wide = nn.Linear(user_features_dim + item_features_dim + 2, 1)  # +2 for compressed ID features
        
        # Deep部分：嵌入层
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_embedding = nn.Embedding(num_items, embed_dim)
        self.user_feat_transform = nn.Linear(user_features_dim, embed_dim)
        self.item_feat_transform = nn.Linear(item_features_dim, embed_dim)
        
        # Deep部分：DNN
        deep_layers = []
        input_dim = embed_dim * 4
        for hidden_dim in hidden_layers:
            deep_layers.append(nn.Linear(input_dim, hidden_dim))
            deep_layers.append(nn.ReLU())
            deep_layers.append(nn.Dropout(0.2))
            input_dim = hidden_dim
        deep_layers.append(nn.Linear(input_dim, 1))
        self.deep = nn.Sequential(*deep_layers)
        
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
    
    def forward(self, user_ids, item_ids, user_features, item_features):
        """
        前向传播：Wide + Deep
        """
        batch_size = user_ids.size(0)
        
        # Wide部分：使用嵌入替代one-hot（避免内存问题）
        # 创建ID特征嵌入
        user_id_feat = self.user_embedding(user_ids).mean(dim=1, keepdim=True)  # [batch, 1]
        item_id_feat = self.item_embedding(item_ids).mean(dim=1, keepdim=True)  # [batch, 1]
        wide_input = torch.cat([user_id_feat, item_id_feat, user_features, item_features], dim=1)
        wide_output = self.wide(wide_input)
        
        # Deep部分
        user_emb = self.user_embedding(user_ids)
        item_emb = self.item_embedding(item_ids)
        user_feat_emb = self.user_feat_transform(user_features)
        item_feat_emb = self.item_feat_transform(item_features)
        
        deep_input = torch.cat([user_emb, item_emb, user_feat_emb, item_feat_emb], dim=1)
        deep_output = self.deep(deep_input)
        
        # 组合Wide和Deep
        prediction = wide_output + deep_output

        r_mid, r_scale = 2.5, 2.5
        prediction = r_mid + r_scale * torch.tanh(prediction / 5.0)
        
        return prediction


class SimpleGCN(nn.Module):
    """
    简化的图卷积网络推荐模型
    基于NGCF但简化了架构
    """
    def __init__(self, num_users, num_items, embed_dim=64, n_layers=2):
        super(SimpleGCN, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        self.n_layers = n_layers
        
        # 初始嵌入
        self.user_embedding = nn.Embedding(num_users, embed_dim)
        self.item_embedding = nn.Embedding(num_items, embed_dim)
        
        # GCN层
        self.gcn_layers = nn.ModuleList([
            nn.Linear(embed_dim, embed_dim) for _ in range(n_layers)
        ])
        
        # 初始化
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        
        for layer in self.gcn_layers:
            nn.init.xavier_uniform_(layer.weight)
    
    def forward(self, user_ids, item_ids, interaction_matrix):
        """
        前向传播
        
        Args:
            interaction_matrix: 用户-物品交互矩阵（归一化的）[num_users, num_items]
        """
        # 初始嵌入
        user_emb = self.user_embedding.weight  # [num_users, embed_dim]
        item_emb = self.item_embedding.weight  # [num_items, embed_dim]
        
        embeddings_list = [user_emb]
        
        # 图卷积传播
        for layer_idx, gcn_layer in enumerate(self.gcn_layers):
            # 聚合邻居：用户从物品聚合
            if interaction_matrix is not None:
                # user_emb = interaction_matrix @ item_emb
                user_emb_new = torch.mm(interaction_matrix, item_emb)
                user_emb_new = gcn_layer(user_emb_new)
                user_emb_new = F.relu(user_emb_new)
                user_emb = user_emb_new
                embeddings_list.append(user_emb)
        
        # 多层聚合
        final_user_emb = torch.stack(embeddings_list, dim=0).mean(dim=0)
        
        # 获取批次嵌入
        batch_user_emb = final_user_emb[user_ids]
        batch_item_emb = self.item_embedding(item_ids)
        
        # 内积预测
        prediction = torch.sum(batch_user_emb * batch_item_emb, dim=1, keepdim=True)
        
        # 使用tanh限制范围（与MG-GAT保持一致）
        r_mid, r_scale = 2.5, 2.5
        prediction = r_mid + r_scale * torch.tanh(prediction / 5.0)
        
        return prediction


class FactorizationMachine(nn.Module):
    """
    因子分解机 (FM) - Rendle 2010
    自动学习特征交互（简化版，使用嵌入替代one-hot）
    """
    def __init__(self, num_users, num_items, user_features_dim, item_features_dim, embed_dim=64):
        super(FactorizationMachine, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.embed_dim = embed_dim
        
        # ID嵌入（替代one-hot）
        self.user_id_embedding = nn.Embedding(num_users, embed_dim)
        self.item_id_embedding = nn.Embedding(num_items, embed_dim)
        
        # 特征嵌入
        self.user_feat_embedding = nn.Linear(user_features_dim, embed_dim)
        self.item_feat_embedding = nn.Linear(item_features_dim, embed_dim)
        
        # 一阶权重
        self.user_id_linear = nn.Embedding(num_users, 1)
        self.item_id_linear = nn.Embedding(num_items, 1)
        self.user_feat_linear = nn.Linear(user_features_dim, 1)
        self.item_feat_linear = nn.Linear(item_features_dim, 1)
        
        self.global_bias = nn.Parameter(torch.zeros(1))
        
        # 初始化
        nn.init.normal_(self.user_id_embedding.weight, std=0.01)
        nn.init.normal_(self.item_id_embedding.weight, std=0.01)
        nn.init.zeros_(self.user_id_linear.weight)
        nn.init.zeros_(self.item_id_linear.weight)
    
    def forward(self, user_ids, item_ids, user_features, item_features):
        # FM forward: y = w0 + sum(wi*xi) + interaction_term
        
        # 一阶项
        linear_part = (
            self.user_id_linear(user_ids) +
            self.item_id_linear(item_ids) +
            self.user_feat_linear(user_features) +
            self.item_feat_linear(item_features) +
            self.global_bias
        )
        
        # 二阶项
        user_id_emb = self.user_id_embedding(user_ids)
        item_id_emb = self.item_id_embedding(item_ids)
        user_feat_emb = self.user_feat_embedding(user_features)
        item_feat_emb = self.item_feat_embedding(item_features)
        
        # Stack embeddings
        embeddings = torch.stack([user_id_emb, item_id_emb, user_feat_emb, item_feat_emb], dim=1)
        
        # FM interaction: 0.5 * (sum^2 - sum_square)
        sum_of_embeddings = torch.sum(embeddings, dim=1)
        sum_of_square = torch.sum(embeddings ** 2, dim=1)
        interaction_part = 0.5 * torch.sum(sum_of_embeddings ** 2 - sum_of_square, dim=1, keepdim=True)
        
        prediction = linear_part + interaction_part
        
        # Tanh normalization
        r_mid, r_scale = 2.5, 2.5
        prediction = r_mid + r_scale * torch.tanh(prediction / 5.0)
        
        return prediction

