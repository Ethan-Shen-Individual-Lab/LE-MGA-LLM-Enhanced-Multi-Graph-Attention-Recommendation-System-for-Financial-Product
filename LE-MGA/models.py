import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from layers import (
    DenseLayer, GraphAttentionLayer, MultiGraphAttentionLayer
)
from metrics import rmse, mae, spearman, fcp, bpr


class MGGATModel(nn.Module):
    """
    MG-GAT模型：按照tex描述的Multi-Graph Graph Attention Network
    严格按照算法1实现，去除LLM增强部分
    """
    def __init__(self, num_users, num_items, user_features_dim, item_features_dim,
                 hidden_dim=64, kf=64, dropout=0.2, device='cpu', save_intermediate=False):
        """
        Args:
            num_users: 用户数量
            num_items: 产品数量
            user_features_dim: 用户特征维度
            item_features_dim: 产品特征维度
            hidden_dim: 隐藏层维度（h=64，tex中描述）
            kf: 最终嵌入维度
            dropout: Dropout率
            device: 设备
            save_intermediate: 是否保存中间结果（用于可解释性）
        """
        super(MGGATModel, self).__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.user_features_dim = user_features_dim
        self.item_features_dim = item_features_dim
        self.hidden_dim = hidden_dim
        self.kf = kf
        self.dropout = dropout
        self.device = device
        
        # 中间结果保存（用于可解释性分析）
        self.save_intermediate = save_intermediate
        self.intermediate_results = {}
        
        # 第一层：线性变换层（tex中H^(1) = W^(1) * S）
        # 用户侧
        self.W_u_1 = nn.Linear(user_features_dim, hidden_dim)  # W_u^(1): d_u -> h
        
        # 产品侧
        self.W_b_1 = nn.Linear(item_features_dim, hidden_dim)  # W_b^(1): d_b -> h
        
        # 注意力参数（tex中a_u = [a_self, a_nb]）
        # 用户侧：a_self和a_nb分别定义
        self.a_u_self = nn.Parameter(torch.empty(size=(hidden_dim, 1)))
        self.a_u_nb = nn.Parameter(torch.empty(size=(hidden_dim, 1)))
        nn.init.xavier_uniform_(self.a_u_self.data, gain=1.414)
        nn.init.xavier_uniform_(self.a_u_nb.data, gain=1.414)
        
        # 产品侧：a_self和a_nb分别定义
        self.a_b_self = nn.Parameter(torch.empty(size=(hidden_dim, 1)))
        self.a_b_nb = nn.Parameter(torch.empty(size=(hidden_dim, 1)))
        nn.init.xavier_uniform_(self.a_b_self.data, gain=1.414)
        nn.init.xavier_uniform_(self.a_b_nb.data, gain=1.414)
        
        # 注意：a_u和a_b不再使用拼接版本，直接使用a_u_self和a_u_nb
        
        # 第二层：邻居聚合中的W^(2)（tex中H^(2) = sum(alpha * W^(2) * s_j)）
        # 用户侧：W^(2)用于变换原始特征s_j，维度是h x d
        self.W_u_2_for_attention = nn.Linear(user_features_dim, hidden_dim)  # W_u^(2): d_u -> h
        
        # 第二层：非线性变换层（tex中H^(3) = actv1(W^(2) * H^(2) + W_s^(2) * S + b^(1))）
        # 用户侧：W^(2)用于变换H^(2)，维度是h x h
        self.W_u_2 = nn.Linear(hidden_dim, hidden_dim)  # W_u^(2): h -> h
        self.W_us_2 = nn.Linear(user_features_dim, hidden_dim)  # W_us^(2): d_u -> h
        self.b_u_1 = nn.Parameter(torch.zeros(hidden_dim))
        
        # 产品侧：W^(2)用于变换原始特征s_j，维度是h x d（已在item_multi_gat中使用W_b_2_for_attention）
        # 产品侧：W^(2)用于变换H^(2)，维度是h x h
        self.W_b_2 = nn.Linear(hidden_dim, hidden_dim)  # W_b^(2): h -> h
        self.W_bs_2 = nn.Linear(item_features_dim, hidden_dim)  # W_bs^(2): d_b -> h
        self.b_b_1 = nn.Parameter(torch.zeros(hidden_dim))
        
        # 第三层：最终嵌入层（tex中U = actv2(W^(3) * H^(3) + H^(4))）
        # 修改：移除ID硬编码，改为纯特征驱动，使模型支持新用户
        # 用户侧
        self.W_u_3 = nn.Linear(hidden_dim, kf)  # W_u^(3): h -> kf
        self.W_u_4 = nn.Linear(user_features_dim, kf)  # 用特征生成H_u^(4)
        
        # 产品侧
        self.W_b_3 = nn.Linear(hidden_dim, kf)  # W_b^(3): h -> kf
        self.W_b_4 = nn.Linear(item_features_dim, kf)  # 用特征生成H_b^(4)
        
        # 激活函数（tex中提到actv1和actv2）
        # 根据tex描述，使用softsign和hard_sigmoid
        self.actv1 = nn.Softsign()  # 第一层激活
        self.actv2 = nn.Hardsigmoid()  # 第二层激活
        
        # LeakyReLU用于注意力计算
        self.leakyrelu = nn.LeakyReLU(0.2)
        
        # 偏置项（tex中b_u^(x), b_b^(x), b^(x)）
        # 修改：移除ID相关的偏置，改为全局偏置
        self.b_x = nn.Parameter(torch.zeros(1))
        
        # 产品多图注意力层（4类图）
        self.item_multi_gat = MultiGraphAttentionLayer(
            hidden_dim, hidden_dim, n_heads=1, n_graphs=4, dropout=dropout
        )
        
        # W_b^(2)用于产品多图注意力（tex中H^(2) = sum(alpha * W^(2) * s)）
        self.W_b_2_for_attention = nn.Linear(item_features_dim, hidden_dim)
        
        # 初始化权重
        self._init_weights()
        self.to(device)
        
    def _init_weights(self):
        """初始化模型权重"""
        nn.init.xavier_uniform_(self.W_u_1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_b_1.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_u_2_for_attention.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_u_2.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_b_2.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_u_3.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_b_3.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_u_4.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_b_4.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_us_2.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_bs_2.weight, gain=1.414)
        nn.init.xavier_uniform_(self.W_b_2_for_attention.weight, gain=1.414)
        
    def forward(self, batch_user_features, batch_item_features, 
                all_user_features, all_item_features,
                user_adj, item_adjs):
        """
        前向传播 - 修改为纯特征驱动，支持新用户
        
        Args:
            batch_user_features: 批次用户特征 [batch_size, user_features_dim]
            batch_item_features: 批次产品特征 [batch_size, item_features_dim]
            all_user_features: 全局用户特征（用于图注意力）[num_users, user_features_dim]
            all_item_features: 全局产品特征（用于图注意力）[num_items, item_features_dim]
            user_adj: 用户图邻接矩阵 [num_users, num_users]
            item_adjs: 产品多图邻接矩阵字典，包含4类图
            {
                'risk_return_graph': [num_items, num_items],
                'type_graph': [num_items, num_items],
                'cooccurrence_graph': [num_items, num_items],
                'competition_graph': [num_items, num_items]
            }
            
        Returns:
            预测评分 [batch_size, 1]
        """
        # 确保特征在正确设备上
        batch_user_features = batch_user_features.to(self.device)
        batch_item_features = batch_item_features.to(self.device)
        all_user_features = all_user_features.to(self.device)
        all_item_features = all_item_features.to(self.device)
        user_adj = user_adj.to(self.device)
        
        # ========== 用户嵌入更新（使用全局特征进行图注意力）==========
        # Step 1: H_u^(1) = W_u^(1) * S_u (tex中H^(1) = W^(1) * S)
        H_u_1 = self.W_u_1(all_user_features)  # [num_users, hidden_dim]
        
        # 💾 保存中间结果
        if self.save_intermediate:
            self.intermediate_results['user_H1'] = H_u_1.detach().cpu().numpy()
        
        # Step 2-3: 计算注意力权重并聚合邻居（GPU优化版：矩阵运算）
        # 按照tex描述：e = LeakyReLU(a_self^T * H_i^(0) + a_nb^T * H_j^(0))
        # H^(2) = sum(alpha * W^(2) * s_j)  # 注意：使用原始特征s_j，不是H^(1)
        num_users = H_u_1.size(0)
        
        # 将邻接矩阵转换为密集矩阵（如果是稀疏的）
        if isinstance(user_adj, torch.sparse.FloatTensor):
            user_adj_dense = user_adj.to_dense()
        elif isinstance(user_adj, np.ndarray):
            user_adj_dense = torch.FloatTensor(user_adj).to(self.device)
        else:
            user_adj_dense = user_adj
        
        # 添加自环（确保每个节点至少有自己作为邻居）
        user_adj_with_self = user_adj_dense.clone()
        user_adj_with_self.fill_diagonal_(1.0)
        
        # 🚀 GPU优化：批量计算所有节点的注意力权重（矩阵运算，无循环）
        # 计算注意力分数: e_ij = LeakyReLU(a_self^T * H_i + a_nb^T * H_j)
        
        # 计算 a_self^T * H_i for all i: [num_users, 1]
        e_self = torch.matmul(H_u_1, self.a_u_self)  # [num_users, 1]
        
        # 计算 a_nb^T * H_j for all j: [num_users, 1]
        e_nb = torch.matmul(H_u_1, self.a_u_nb)  # [num_users, 1]
        
        # 广播计算所有节点对的注意力分数: [num_users, num_users]
        e = self.leakyrelu(e_self + e_nb.T)  # [num_users, num_users]
        
        # 掩码：只保留有边的邻居（包括自环）
        mask = (user_adj_with_self > 0).float()
        e_masked = torch.where(mask.bool(), e, torch.tensor(-9e15, device=self.device))
        
        # Softmax归一化（按行）: [num_users, num_users]
        alpha = F.softmax(e_masked, dim=1)  # 每行和为1
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)
        
        # 💾 保存注意力权重（用于可解释性）
        if self.save_intermediate:
            self.intermediate_results['user_attention_matrix'] = alpha.detach().cpu().numpy()
            # 保存每个用户的top-10邻居（节省空间）
            top_k = min(10, num_users)
            topk_values, topk_indices = torch.topk(alpha, k=top_k, dim=1)
            self.intermediate_results['user_top_neighbors'] = {
                'indices': topk_indices.cpu().numpy(),  # [num_users, 10]
                'weights': topk_values.cpu().numpy()    # [num_users, 10]
            }
        
        # Step 3: H_u^(2) = sum(alpha * W^(2) * s_j)  # 批量计算
        # W^(2) * S: [num_users, hidden_dim]
        W2_S = self.W_u_2_for_attention(all_user_features)  # [num_users, hidden_dim]
        
        # 矩阵乘法聚合邻居: [num_users, num_users] @ [num_users, hidden_dim] = [num_users, hidden_dim]
        H_u_2 = torch.matmul(alpha, W2_S)  # 批量聚合所有节点的邻居信息
        
        # Step 4: H_u^(3) = actv1(W_u^(2) * H_u^(2) + W_us^(2) * S_u + b_u^(1))
        H_u_3 = self.actv1(
            self.W_u_2(H_u_2) + self.W_us_2(all_user_features) + self.b_u_1
        )  # [num_users, hidden_dim]
        
        # 💾 保存中间结果
        if self.save_intermediate:
            self.intermediate_results['user_H2'] = H_u_2.detach().cpu().numpy()
            self.intermediate_results['user_H3'] = H_u_3.detach().cpu().numpy()
        
        # Step 5: 计算批次用户嵌入（纯基于特征）
        # 对于批次用户，单独计算其嵌入（不依赖全局图聚合）
        batch_H_u_1 = self.W_u_1(batch_user_features)  # [batch_size, hidden_dim]
        batch_H_u_3 = self.actv1(self.W_us_2(batch_user_features) + self.b_u_1)  # [batch_size, hidden_dim]
        batch_H_u_4 = self.W_u_4(batch_user_features)  # [batch_size, kf]
        U_batch = self.actv2(self.W_u_3(batch_H_u_3) + batch_H_u_4)  # [batch_size, kf]
        
        # 💾 保存批次用户的中间表示（用于新用户推荐解释）
        if self.save_intermediate:
            self.intermediate_results['batch_user_H1'] = batch_H_u_1.detach().cpu().numpy()
            self.intermediate_results['batch_user_H3'] = batch_H_u_3.detach().cpu().numpy()
            self.intermediate_results['batch_user_embedding'] = U_batch.detach().cpu().numpy()
        
        # ========== 产品嵌入更新（使用全局特征进行图注意力）==========
        # Step 1: H_b^(1) = W_b^(1) * S_b
        H_b_1 = self.W_b_1(all_item_features)  # [num_items, hidden_dim]
        
        # Step 2-3: 使用多图注意力层处理4类产品图
        # 将4类图转换为列表
        item_adj_list = [
            item_adjs['risk_return_graph'],
            item_adjs['type_graph'],
            item_adjs['cooccurrence_graph'],
            item_adjs['competition_graph']
        ]
        
        # 多图注意力聚合（tex中H^(2) = sum(alpha * W^(2) * s)）
        # 注意：MultiGraphAttentionLayer需要H_0, adjs, S, W_2
        H_b_2 = self.item_multi_gat(H_b_1, item_adj_list, all_item_features, self.W_b_2_for_attention)  # [num_items, hidden_dim]
        
        # Step 4: H_b^(3) = actv1(W_b^(2) * H_b^(2) + W_bs^(2) * S_b + b_b^(1))
        H_b_3 = self.actv1(
            self.W_b_2(H_b_2) + self.W_bs_2(all_item_features) + self.b_b_1
        )  # [num_items, hidden_dim]
        
        # Step 5: 计算批次产品嵌入（纯基于特征）
        # 对于批次产品，单独计算其嵌入（不依赖全局图聚合）
        batch_H_b_1 = self.W_b_1(batch_item_features)  # [batch_size, hidden_dim]
        batch_H_b_3 = self.actv1(self.W_bs_2(batch_item_features) + self.b_b_1)  # [batch_size, hidden_dim]
        batch_H_b_4 = self.W_b_4(batch_item_features)  # [batch_size, kf]
        B_batch = self.actv2(self.W_b_3(batch_H_b_3) + batch_H_b_4)  # [batch_size, kf]
        
        # 💾 保存批次产品的中间表示
        if self.save_intermediate:
            self.intermediate_results['batch_item_H1'] = batch_H_b_1.detach().cpu().numpy()
            self.intermediate_results['batch_item_H3'] = batch_H_b_3.detach().cpu().numpy()
            self.intermediate_results['batch_item_embedding'] = B_batch.detach().cpu().numpy()
        
        # ========== 评分预测 ==========
        # 计算评分：X_ij = U_i^T * B_j + b（移除ID相关偏置）
        ratings = torch.sum(U_batch * B_batch, dim=1)  # [batch_size]
        ratings = ratings + self.b_x
        
        # 归一化到评分范围[0, 5] - 修复sigmoid饱和问题
        # 🔧 使用tanh替代sigmoid，避免饱和
        r_min, r_max = 0.0, 5.0
        r_mid = (r_min + r_max) / 2.0  # 2.5
        r_scale = (r_max - r_min) / 2.0  # 2.5
        ratings = r_mid + r_scale * torch.tanh(ratings / 5.0)  # tanh压缩到[-1,1]，缩放到[0,5]
        
        # 💾 保存最终预测分数
        if self.save_intermediate:
            self.intermediate_results['predictions'] = ratings.detach().cpu().numpy()
            self.intermediate_results['user_item_similarity'] = (U_batch * B_batch).sum(dim=1).detach().cpu().numpy()
        
        return ratings.unsqueeze(1)  # [batch_size, 1]
    
    def get_intermediate_results(self):
        """
        获取保存的中间结果（用于LLM可解释性分析）
        
        Returns:
            dict: 包含所有中间计算结果的字典
        """
        return self.intermediate_results
    
    def clear_intermediate_results(self):
        """清空中间结果（释放内存）"""
        self.intermediate_results = {}
    
    def get_feature_relevance(self):
        """
        计算特征重要性（Feature Relevance）- 按照tex描述
        FR_k = |(a_self)_k * (W^(1))_{:,k}| + |(a_nb)_k * (W^(1))_{:,k}|
        """
        # 计算FR
        W_u_1_T = self.W_u_1.weight.T  # [user_features_dim, hidden_dim]
        FR_self = torch.abs(self.a_u_self.T @ W_u_1_T.T)  # [1, user_features_dim]
        FR_nb = torch.abs(self.a_u_nb.T @ W_u_1_T.T)  # [1, user_features_dim]
        FR = (FR_self + FR_nb).squeeze(0)  # [user_features_dim]
        
        return FR


class MGGATLoss(nn.Module):
    """
    MG-GAT损失函数 - 按照tex描述
    L = (1/|Omega|) * sum((X - X_hat)^2) + alpha * Reg(Theta)
    """
    def __init__(self, alpha=0.01, beta=0.5):
        """
        Args:
            alpha: L2正则化系数
            beta: 图拉普拉斯正则化系数
        """
        super(MGGATLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        
    def forward(self, predictions, targets, model, user_adj, item_adjs):
        """
        计算损失
        
        Args:
            predictions: 预测评分 [batch_size]
            targets: 真实评分 [batch_size]
            model: MG-GAT模型
            user_adj: 用户图邻接矩阵
            item_adjs: 产品多图邻接矩阵字典
            
        Returns:
            总损失
        """
        # 评分预测损失（MSE）
        mse_loss = F.mse_loss(predictions.squeeze(), targets)
        
        # L2正则化
        l2_loss = 0
        for param in model.parameters():
            l2_loss += torch.norm(param, p=2) ** 2
        
        # 图拉普拉斯正则化（移除，因为不再使用ID嵌入）
        # 修改：纯特征驱动模型不需要图拉普拉斯正则化
        graph_loss = 0
        
        # 总损失
        total_loss = mse_loss + self.alpha * l2_loss + self.beta * graph_loss
        
        return total_loss


class MGGATTrainer:
    """
    MG-GAT模型训练器 - 去除LLM相关代码
    """
    def __init__(self, model, loss_fn, optimizer, device='cpu'):
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device
        
        self.model.to(device)
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.metrics_history = []
        
        # Checkpoint相关
        self.best_val_loss = float('inf')
        self.best_epoch = -1
        
    def train_epoch(self, train_loader, user_features, item_features, user_adj, item_adjs):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        n_batches = 0
        
        # 🚀 优化：只移动一次数据到GPU（避免每个batch重复移动）
        user_features = user_features.to(self.device)
        item_features = item_features.to(self.device)
        user_adj = user_adj.to(self.device)
        item_adjs_device = {k: v.to(self.device) for k, v in item_adjs.items()}
        
        from tqdm import tqdm
        pbar = tqdm(train_loader, desc="  训练批次", leave=False, dynamic_ncols=True, 
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        
        for batch_idx, batch_data in enumerate(pbar):
            user_ids = batch_data['user_ids'].to(self.device)
            item_ids = batch_data['item_ids'].to(self.device)
            ratings = batch_data['ratings'].to(self.device).float()
            
            # 获取批次特征（数据已在GPU上）
            batch_user_features = user_features[user_ids]  # [batch_size, user_features_dim]
            batch_item_features = item_features[item_ids]  # [batch_size, item_features_dim]
            
            # 前向传播（新接口：接受特征而不是ID）
            predictions = self.model(
                batch_user_features, batch_item_features,
                user_features, item_features,
                user_adj, item_adjs_device
            )
            
            # 计算损失
            loss = self.loss_fn(predictions, ratings, self.model, user_adj, item_adjs_device)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / n_batches if n_batches > 0 else 0
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def evaluate(self, eval_loader, user_features, item_features, user_adj, item_adjs):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        n_batches = 0
        
        all_predictions = []
        all_targets = []
        all_user_ids = []
        
        # 🚀 优化：只移动一次数据到GPU
        user_features = user_features.to(self.device)
        item_features = item_features.to(self.device)
        user_adj = user_adj.to(self.device)
        item_adjs_device = {k: v.to(self.device) for k, v in item_adjs.items()}
        
        from tqdm import tqdm
        pbar = tqdm(eval_loader, desc="  验证批次", leave=False, dynamic_ncols=True,
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]')
        
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(pbar):
                user_ids = batch_data['user_ids'].to(self.device)
                item_ids = batch_data['item_ids'].to(self.device)
                ratings = batch_data['ratings'].to(self.device).float()
                
                # 获取批次特征（数据已在GPU上）
                batch_user_features = user_features[user_ids]  # [batch_size, user_features_dim]
                batch_item_features = item_features[item_ids]  # [batch_size, item_features_dim]
                
                # 前向传播（新接口：接受特征而不是ID）
                predictions = self.model(
                    batch_user_features, batch_item_features,
                    user_features, item_features,
                    user_adj, item_adjs_device
                )
                
                # 计算损失
                loss = self.loss_fn(predictions, ratings, self.model, user_adj, item_adjs_device)
                
                total_loss += loss.item()
                n_batches += 1
                
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
                
                # 收集预测和目标
                all_predictions.extend(predictions.squeeze().cpu().numpy())
                all_targets.extend(ratings.cpu().numpy())
                all_user_ids.extend(user_ids.cpu().numpy())
        
        # 计算平均损失
        avg_loss = total_loss / n_batches if n_batches > 0 else 0
        self.val_losses.append(avg_loss)
        
        # 计算指标（移除慢速的FCP和BPR，它们有O(n^2)复杂度）
        predictions = np.array(all_predictions)
        targets = np.array(all_targets)
        user_ids = np.array(all_user_ids)
        
        # 诊断信息：检查预测值分布
        pred_std = np.std(predictions)
        pred_mean = np.mean(predictions)
        
        metrics = {
            'RMSE': rmse(targets, predictions),
            'MAE': mae(targets, predictions),
            'Spearman': spearman(targets, predictions),
            'pred_std': pred_std,  # 预测值标准差（用于诊断）
            'pred_mean': pred_mean,  # 预测值均值
        }
        
        self.metrics_history.append(metrics)
        
        return avg_loss, metrics
    
    def train(self, train_loader, val_loader, epochs, user_features, item_features,
              user_adj, item_adjs, early_stopping=None, save_path=None, 
              checkpoint_dir='checkpoints', checkpoint_interval=5, resume_from=None):
        """训练模型"""
        import os
        
        start_epoch = 0
        if resume_from is not None:
            start_epoch = self.load_checkpoint(resume_from) + 1
            print(f"从epoch {start_epoch}恢复训练")
        
        patience_counter = 0
        
        from tqdm import tqdm
        
        for epoch in range(start_epoch, epochs):
            # 打印当前epoch信息（避免tqdm冲突）
            print(f'\n{"="*70}')
            print(f'Epoch {epoch+1}/{epochs}')
            print(f'{"="*70}')
            
            # 训练
            train_loss = self.train_epoch(
                train_loader, user_features, item_features, user_adj, item_adjs
            )
            
            # 验证
            val_loss, metrics = self.evaluate(
                val_loader, user_features, item_features, user_adj, item_adjs
            )
            
            # 打印详细训练信息
            print(f'\n训练损失: {train_loss:.4f}')
            print(f'验证损失: {val_loss:.4f}')
            print(f'验证指标: RMSE={metrics["RMSE"]:.4f}, MAE={metrics["MAE"]:.4f}, '
                  f'Spearman={metrics["Spearman"]:.4f}')
            print(f'预测分布: mean={metrics["pred_mean"]:.4f}, std={metrics["pred_std"]:.4f}')
            
            # 显示最佳结果
            if hasattr(self, 'best_val_loss') and self.best_val_loss < float('inf'):
                print(f'最佳验证损失: {self.best_val_loss:.4f} (Epoch {self.best_epoch+1})')
            
            # 显示进度百分比
            progress = (epoch + 1) / epochs * 100
            print(f'总体进度: {progress:.1f}% ({epoch+1}/{epochs} epochs completed)')
            print(f'{"="*70}')
            
            # 保存定期checkpoint
            if checkpoint_dir is not None and (epoch + 1) % checkpoint_interval == 0:
                os.makedirs(checkpoint_dir, exist_ok=True)
                checkpoint_path = os.path.join(checkpoint_dir, f'checkpoint_epoch_{epoch+1}.pth')
                self.save_checkpoint(epoch, val_loss, checkpoint_path)
            
            # 早停检查和保存最佳模型
            if early_stopping is not None:
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch
                    patience_counter = 0
                    
                    # 保存最佳模型（只保存一次到checkpoint目录）
                    if checkpoint_dir is not None:
                        os.makedirs(checkpoint_dir, exist_ok=True)
                        best_checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth')
                        self.save_checkpoint(epoch, val_loss, best_checkpoint_path)
                        print(f"  ✓ 保存最佳模型 (Epoch {epoch+1}, Val Loss: {val_loss:.4f})")
                else:
                    patience_counter += 1
                    
                if patience_counter >= early_stopping['patience']:
                    print(f'\n早停触发：在epoch {epoch+1}停止训练（最佳epoch: {self.best_epoch+1}, 最佳val_loss: {self.best_val_loss:.4f}）')
                    break
        
        # 训练结束后，复制最佳模型到最终路径（供Web应用使用）
        if save_path is not None:
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
            best_checkpoint_path = os.path.join(checkpoint_dir, 'best_model.pth') if checkpoint_dir else None
            
            if best_checkpoint_path and os.path.exists(best_checkpoint_path):
                # 复制最佳模型到最终路径
                import shutil
                shutil.copy(best_checkpoint_path, save_path)
                print(f'\n✓ 最终模型已保存到: {save_path}')
                print(f'  (来自最佳checkpoint: Epoch {self.best_epoch+1}, Val Loss: {self.best_val_loss:.4f})')
            else:
                # 兜底：保存当前模型
                self.save_checkpoint(epoch, val_loss, save_path)
                print(f'\n✓ 最终模型已保存到: {save_path}')
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'metrics': self.metrics_history
        }
    
    def save_checkpoint(self, epoch, val_loss, save_path):
        """保存模型checkpoint（简化版，不重复保存）"""
        import os
        import torch
        
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'metrics_history': self.metrics_history,
            'model_config': {
                'num_users': self.model.num_users,
                'num_items': self.model.num_items,
                'user_features_dim': self.model.user_features_dim,
                'item_features_dim': self.model.item_features_dim,
                'hidden_dim': self.model.hidden_dim,
                'kf': self.model.kf,
                'dropout': self.model.dropout
            }
        }
        
        torch.save(checkpoint, save_path)
    
    def load_checkpoint(self, checkpoint_path):
        """加载模型checkpoint"""
        import torch
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.metrics_history = checkpoint.get('metrics_history', [])
        
        self.best_val_loss = checkpoint.get('val_loss', float('inf'))
        self.best_epoch = checkpoint.get('epoch', -1)
        
        print(f"从 {checkpoint_path} 加载checkpoint，epoch: {self.best_epoch}")
        
        return self.best_epoch
