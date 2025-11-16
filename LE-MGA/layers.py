import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scipy.sparse as sp


class DenseLayer(nn.Module):
    """全连接层"""
    def __init__(self, dim_in, dim_out, activation=None, dropout=0.0):
        super(DenseLayer, self).__init__()
        self.linear = nn.Linear(dim_in, dim_out)
        self.activation = activation
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        # 确保输入与linear层在同一设备上
        device = self.linear.weight.device
        if x.device != device:
            x = x.to(device)
            
        x = self.linear(x)
        if self.activation is not None:
            x = self.activation(x)
        x = self.dropout(x)
        return x


class GraphAttentionLayer(nn.Module):
    """
    图注意力层 - 按照tex描述实现
    e = LeakyReLU(a_self^T * H_i^(0) + a_nb^T * H_j^(0))
    alpha = softmax(e)
    h^(1) = sum(alpha * W^(2) * s_j)  # 注意：这里使用原始特征s_j，不是H^(1)
    """
    def __init__(self, hidden_dim, dropout=0.2, alpha=0.2):
        """
        Args:
            hidden_dim: 隐藏层维度（h=64）
            dropout: Dropout率
            alpha: LeakyReLU的负斜率
        """
        super(GraphAttentionLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.alpha = alpha
        
        # 注意力参数（tex中a = [a_self, a_nb]）
        self.a_self = nn.Parameter(torch.empty(size=(hidden_dim, 1)))
        self.a_nb = nn.Parameter(torch.empty(size=(hidden_dim, 1)))
        nn.init.xavier_uniform_(self.a_self.data, gain=1.414)
        nn.init.xavier_uniform_(self.a_nb.data, gain=1.414)
        
        # LeakyReLU激活函数
        self.leakyrelu = nn.LeakyReLU(self.alpha)
        self.dropout_layer = nn.Dropout(dropout)
        
    def forward(self, H_0, S, adj, W_2):
        """
        前向传播 - 按照tex描述（内存优化版本：使用稀疏计算避免创建完整[N,N]矩阵）
        
        Args:
            H_0: 第一层输出 [N, hidden_dim] = W^(1) * S
            S: 原始特征 [N, feature_dim]
            adj: 邻接矩阵 [N, N]（密集矩阵）
            W_2: 变换矩阵 [hidden_dim, feature_dim]
            
        Returns:
            输出特征矩阵 [N, hidden_dim]
        """
        device = H_0.device
        if adj.device != device:
            adj = adj.to(device)
        
        N = H_0.size(0)
        
        # 确保adj是密集矩阵（预处理时已转换）
        if isinstance(adj, torch.sparse.FloatTensor):
            adj = adj.to_dense()
        
        # 添加自环（确保每个节点至少有一个邻居）
        adj_with_self = adj.clone()
        adj_with_self.fill_diagonal_(1.0)
        
        # 转换为稀疏矩阵以节省内存（只存储非零值）
        # 获取非零位置
        nonzero_mask = adj_with_self > 0
        row_indices, col_indices = torch.nonzero(nonzero_mask, as_tuple=True)
        
        # 计算注意力分数（只对非零边计算，节省内存）
        # e_ij = LeakyReLU(a_self^T * H_i + a_nb^T * H_j)
        e_self_all = torch.matmul(H_0, self.a_self).squeeze(1)  # [N]
        e_nb_all = torch.matmul(H_0, self.a_nb).squeeze(1)  # [N]
        
        # 只对非零边计算注意力分数
        e_self_selected = e_self_all[row_indices]  # [num_edges]
        e_nb_selected = e_nb_all[col_indices]  # [num_edges]
        e_selected = self.leakyrelu(e_self_selected + e_nb_selected)  # [num_edges]
        
        # 构建稀疏注意力矩阵
        # 使用exp(e_ij)然后归一化（避免存储完整的[N,N]矩阵）
        exp_e = torch.exp(e_selected)  # [num_edges]
        
        # 计算每个节点的归一化因子（按行求和）
        # 使用scatter_add来累加每个节点的exp值
        row_exp_sum = torch.zeros(N, device=device)
        row_exp_sum.scatter_add_(0, row_indices, exp_e)
        row_exp_sum = row_exp_sum.clamp(min=1e-8)  # 避免除零
        
        # 计算归一化的注意力权重
        alpha_selected = exp_e / row_exp_sum[row_indices]  # [num_edges]
        alpha_selected = self.dropout_layer(alpha_selected)
        
        # 计算 W^(2) * S: [N, hidden_dim]
        W2_S = torch.matmul(S, W_2.weight.T)  # [N, hidden_dim]
        
        # 使用稀疏聚合：h_i = sum_j(alpha_ij * W2_S_j)
        # 使用scatter_add来累加
        output = torch.zeros_like(W2_S)  # [N, hidden_dim]
        alpha_W2_S = alpha_selected.unsqueeze(1) * W2_S[col_indices]  # [num_edges, hidden_dim]
        output.scatter_add_(0, row_indices.unsqueeze(1).expand(-1, W2_S.size(1)), alpha_W2_S)
        
        return output


class MultiHeadGraphAttentionLayer(nn.Module):
    """
    多头图注意力层
    """
    def __init__(self, in_features, out_features, n_heads, dropout=0.6, alpha=0.2, concat=True):
        super(MultiHeadGraphAttentionLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_heads = n_heads
        self.concat = concat
        
        # 创建多个注意力头
        self.attentions = [
            GraphAttentionLayer(in_features, out_features, dropout=dropout, alpha=alpha, concat=concat)
            for _ in range(n_heads)
        ]
        
        # 如果不拼接，则添加一个额外的线性层
        if not concat:
            self.W_out = nn.Linear(out_features, out_features)
            
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, adj):
        """前向传播"""
        # 计算每个头的输出
        head_outputs = [att(x, adj) for att in self.attentions]
        
        if self.concat:
            # 拼接所有头的输出
            output = torch.cat(head_outputs, dim=1)
        else:
            # 平均所有头的输出
            output = torch.mean(torch.stack(head_outputs), dim=0)
            # 确保W_out在正确的设备上
            if hasattr(self, 'W_out'):
                device = output.device
                if self.W_out.weight.device != device:
                    self.W_out = self.W_out.to(device)
                output = self.W_out(output)
            
        return self.dropout(output)


class MultiGraphAttentionLayer(nn.Module):
    """
    多图注意力层 - 按照tex描述：处理4类产品图
    对每个图分别计算注意力，然后加权聚合
    """
    def __init__(self, hidden_dim, out_features, n_heads, n_graphs, dropout=0.2, alpha=0.2):
        """
        Args:
            hidden_dim: 隐藏层维度（h=64）
            out_features: 输出维度
            n_heads: 注意力头数（tex中使用单头，这里保留接口）
            n_graphs: 图的数量（4类产品图）
            dropout: Dropout率
            alpha: LeakyReLU的负斜率
        """
        super(MultiGraphAttentionLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.out_features = out_features
        self.n_graphs = n_graphs
        
        # 为每个图创建注意力层（tex中使用单层注意力）
        self.graph_attentions = nn.ModuleList([
            GraphAttentionLayer(hidden_dim, dropout, alpha)
            for _ in range(n_graphs)
        ])
        
        # 可学习的图权重（tex中提到图权重）
        self.graph_weights = nn.Parameter(torch.ones(n_graphs) / n_graphs)
        
        # 输出变换
        self.output_transform = nn.Linear(hidden_dim, out_features)
        
    def forward(self, H_0, adjs, S, W_2):
        """
        前向传播 - 按照tex描述
        
        Args:
            H_0: 第一层输出 [N, hidden_dim] = W^(1) * S
            adjs: 多个邻接矩阵的列表 [n_graphs个图]
            S: 原始特征 [N, feature_dim]
            W_2: 变换矩阵 [hidden_dim, feature_dim]
            
        Returns:
            输出特征矩阵 [N, out_features]
        """
        if len(adjs) != self.n_graphs:
            raise ValueError(f"期望 {self.n_graphs} 个邻接矩阵，但得到 {len(adjs)} 个")
        
        device = H_0.device
        
        # 确保graph_weights在正确的设备上
        if self.graph_weights.device != device:
            self.graph_weights = self.graph_weights.to(device)
        
        # 计算每个图的注意力输出
        graph_outputs = []
        for i, (attention, adj) in enumerate(zip(self.graph_attentions, adjs)):
            # 确保邻接矩阵在正确的设备上
            if isinstance(adj, torch.Tensor):
                if adj.device != device:
                    adj = adj.to(device)
            else:
                # 如果是稀疏矩阵，转换为tensor
                import scipy.sparse as sp
                if sp.issparse(adj):
                    adj = torch.FloatTensor(adj.toarray()).to(device)
                else:
                    adj = torch.FloatTensor(adj).to(device)
            
            # 计算注意力输出
            output = attention(H_0, S, adj, W_2)  # [N, hidden_dim]
            
            # 应用可学习的图权重
            weighted_output = self.graph_weights[i] * output
            graph_outputs.append(weighted_output)
        
        # 加权聚合所有图的输出
        combined_output = torch.sum(torch.stack(graph_outputs), dim=0)  # [N, hidden_dim]
        
        # 应用输出变换
        if self.output_transform.weight.device != device:
            self.output_transform = self.output_transform.to(device)
        final_output = self.output_transform(combined_output)  # [N, out_features]
        
        return final_output


# 去除对话反馈编码器和动态图更新器（tex中去除LLM增强部分）


def sparse_to_tensor(sparse_matrix):
    """将稀疏矩阵转换为PyTorch稀疏张量"""
    if not sp.issparse(sparse_matrix):
        return torch.FloatTensor(sparse_matrix)
    
    sparse_matrix = sparse_matrix.tocoo()
    indices = torch.LongTensor(np.vstack((sparse_matrix.row, sparse_matrix.col)))
    values = torch.FloatTensor(sparse_matrix.data)
    shape = torch.Size(sparse_matrix.shape)
    
    return torch.sparse.FloatTensor(indices, values, shape)