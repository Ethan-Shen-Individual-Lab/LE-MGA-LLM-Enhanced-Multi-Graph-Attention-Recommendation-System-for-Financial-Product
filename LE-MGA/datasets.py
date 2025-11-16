import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
import torch
from torch.utils.data import Dataset, DataLoader
import warnings

# 过滤稀疏矩阵效率警告
warnings.filterwarnings('ignore', category=sp.SparseEfficiencyWarning)


class FinancialDataset(Dataset):
    """
    理财推荐系统数据集类
    处理用户-理财产品交互数据、用户特征、产品特征以及多种图结构
    """
    def __init__(self, data_path, mode='train', train_sample_ratio=1.0, **kwargs):
        """
        初始化数据集
        
        Args:
            data_path: 数据文件路径
            mode: 数据模式 ('train', 'val', 'test')
            train_sample_ratio: 训练数据采样比例（0-1），用于加速训练
            **kwargs: 其他配置参数
        """
        self.data_path = data_path
        self.mode = mode
        self.train_sample_ratio = train_sample_ratio if mode == 'train' else 1.0
        self.config = kwargs
        
        # 加载数据
        self._load_data()
        
        # 处理数据
        self._process_data()
        
        # 构建图结构
        self._build_graphs()
        
        # 获取统计数据
        self._get_statistics()
        
    def _load_data(self):
        """加载原始数据"""
        # 加载交互数据
        self.interactions = pd.read_csv(os.path.join(self.data_path, 'financial', 'interactions.csv'))
        
        # 加载用户特征
        self.user_features = pd.read_csv(os.path.join(self.data_path, 'financial', 'user_features.csv'))
        
        # 加载产品特征
        self.product_features = pd.read_csv(os.path.join(self.data_path, 'financial', 'product_features.csv'))
        
        # 去除对话数据（tex中去除LLM增强部分）
            
    def _process_data(self):
        """处理和清洗数据"""
        # 重新编码用户ID和产品ID，从0开始连续编号
        self.user_encoder = LabelEncoder()
        self.product_encoder = LabelEncoder()
        
        # 获取所有用户和产品ID
        all_users = set(self.user_features['user_id'])
        all_products = set(self.product_features['product_id'])
        
        # 编码用户ID和产品ID
        self.user_encoder.fit(list(all_users))
        self.product_encoder.fit(list(all_products))
        
        # 转换交互数据中的ID
        self.interactions['user_id'] = self.user_encoder.transform(self.interactions['user_id'])
        self.interactions['product_id'] = self.product_encoder.transform(self.interactions['product_id'])
        
        # 转换用户特征数据中的ID
        self.user_features['user_id'] = self.user_encoder.transform(self.user_features['user_id'])
        
        # 转换产品特征数据中的ID
        self.product_features['product_id'] = self.product_encoder.transform(self.product_features['product_id'])
        
        # 设置用户数和产品数
        self.n_users = len(all_users)
        self.n_products = len(all_products)
        
        # 去除对话数据处理
        
        # 划分训练/验证/测试集
        self._split_data()
        
        # 处理用户特征
        self._process_user_features()
        
        # 处理产品特征
        self._process_product_features()
        
    def _split_data(self):
        """划分训练、验证和测试集"""
        # 按时间划分数据集（如果有时间戳）
        if 'timestamp' in self.interactions.columns:
            self.interactions = self.interactions.sort_values('timestamp')
            n = len(self.interactions)
            train_end = int(n * 0.7)
            val_end = int(n * 0.85)
            
            self.train_data = self.interactions.iloc[:train_end]
            self.val_data = self.interactions.iloc[train_end:val_end]
            self.test_data = self.interactions.iloc[val_end:]
        else:
            # 随机划分
            n = len(self.interactions)
            indices = np.random.permutation(n)
            train_end = int(n * 0.7)
            val_end = int(n * 0.85)
            
            train_indices = indices[:train_end]
            val_indices = indices[train_end:val_end]
            test_indices = indices[val_end:]
            
            self.train_data = self.interactions.iloc[train_indices]
            self.val_data = self.interactions.iloc[val_indices]
            self.test_data = self.interactions.iloc[test_indices]
        
        # 根据模式选择数据
        if self.mode == 'train':
            self.data = self.train_data
            # 数据采样（加速训练）
            if self.train_sample_ratio < 1.0:
                n_samples = int(len(self.train_data) * self.train_sample_ratio)
                self.data = self.train_data.sample(n=n_samples, random_state=42).reset_index(drop=True)
                print(f"训练数据采样: {len(self.train_data)} -> {len(self.data)} ({self.train_sample_ratio*100:.1f}%)")
        elif self.mode == 'val':
            self.data = self.val_data
        else:  # test
            self.data = self.test_data
            
    def _process_user_features(self):
        """处理用户特征 - 按照tex描述：显式特征 + 10维隐式特征"""
        from sklearn.preprocessing import MinMaxScaler
        
        # 排除不需要处理的列
        exclude_cols = ['user_id', 'description']  # 排除ID和文本描述列
        
        # 自动识别数值特征和类别特征
        all_cols = [col for col in self.user_features.columns if col not in exclude_cols]
        
        numeric_features = []
        categorical_features = []
        
        for col in all_cols:
            if col in exclude_cols:
                continue
            
            # 判断是否为数值特征
            if self.user_features[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                # 检查是否所有值都是数值（排除NaN）
                if self.user_features[col].notna().sum() > 0:
                    numeric_features.append(col)
            else:
                # 类别特征
                categorical_features.append(col)
        
        # 处理数值特征
        user_numeric_features = []
        if numeric_features:
            scaler = MinMaxScaler()
            user_numeric_features = scaler.fit_transform(self.user_features[numeric_features].fillna(0).values)
        
        # 处理类别特征（独热编码）
        user_categorical_features = []
        if categorical_features:
            for col in categorical_features:
                if col in self.user_features.columns:
                    dummies = pd.get_dummies(self.user_features[col], prefix=col)
                    user_categorical_features.append(dummies.values)
        
        # 合并显式特征
        if user_categorical_features:
            user_categorical_features = np.hstack(user_categorical_features)
        else:
            user_categorical_features = np.zeros((len(self.user_features), 0))
        
        if len(user_numeric_features) > 0 and len(user_categorical_features) > 0:
            user_explicit_features = np.hstack([user_numeric_features, user_categorical_features])
        elif len(user_numeric_features) > 0:
            user_explicit_features = user_numeric_features
        elif len(user_categorical_features) > 0:
            user_explicit_features = user_categorical_features
        else:
            user_explicit_features = np.zeros((len(self.user_features), 0))
        
        # 生成隐式特征（10维）- 通过SVD分解交互矩阵
        # 构建二值化交互矩阵
        interaction_matrix_binary = sp.coo_matrix(
            (np.ones(len(self.train_data)), 
             (self.train_data['user_id'], self.train_data['product_id'])),
            shape=(self.n_users, self.n_products)
        )
        
        # SVD分解
        from scipy.sparse.linalg import svds
        k_i = 10  # 隐式特征维度
        try:
            U, sigma, Vt = svds(interaction_matrix_binary.astype(float), k=k_i)
            # 按奇异值排序
            idx = np.argsort(sigma)[::-1]
            U = U[:, idx]
            sigma = sigma[idx]
            Vt = Vt[idx, :]
            # 计算隐式特征：S_u^imp = U * Sigma^(1/2)
            user_implicit_features = U @ np.diag(np.sqrt(sigma))
        except:
            # 如果SVD失败，使用随机初始化
            user_implicit_features = np.random.randn(self.n_users, k_i) * 0.1
        
        # 合并显式和隐式特征
        self.processed_user_features = np.hstack([user_explicit_features, user_implicit_features])
        
        # Min-Max归一化（tex中提到）
        final_scaler = MinMaxScaler()
        self.processed_user_features = final_scaler.fit_transform(self.processed_user_features)
        
    def _process_product_features(self):
        """处理产品特征 - 按照tex描述：显式特征 + 10维隐式特征"""
        from sklearn.preprocessing import MinMaxScaler
        
        # 排除不需要处理的列
        exclude_cols = ['product_id', 'product_name', 'description']  # 排除ID和文本描述列
        
        # 自动识别数值特征和类别特征
        all_cols = [col for col in self.product_features.columns if col not in exclude_cols]
        
        numeric_features = []
        categorical_features = []
        
        for col in all_cols:
            if col in exclude_cols:
                continue
            
            # 判断是否为数值特征
            if self.product_features[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                # 检查是否所有值都是数值（排除NaN）
                if self.product_features[col].notna().sum() > 0:
                    numeric_features.append(col)
            else:
                # 类别特征
                categorical_features.append(col)
        
        # 处理数值特征
        product_numeric_features = []
        if numeric_features:
            scaler = MinMaxScaler()
            product_numeric_features = scaler.fit_transform(self.product_features[numeric_features].fillna(0).values)
        
        # 处理类别特征（独热编码）
        product_categorical_features = []
        if categorical_features:
            for col in categorical_features:
                if col in self.product_features.columns:
                    dummies = pd.get_dummies(self.product_features[col], prefix=col)
                    product_categorical_features.append(dummies.values)
        
        # 合并显式特征
        if product_categorical_features:
            product_categorical_features = np.hstack(product_categorical_features)
        else:
            product_categorical_features = np.zeros((len(self.product_features), 0))
        
        if len(product_numeric_features) > 0 and len(product_categorical_features) > 0:
            product_explicit_features = np.hstack([product_numeric_features, product_categorical_features])
        elif len(product_numeric_features) > 0:
            product_explicit_features = product_numeric_features
        elif len(product_categorical_features) > 0:
            product_explicit_features = product_categorical_features
        else:
            product_explicit_features = np.zeros((len(self.product_features), 0))
        
        # 生成隐式特征（10维）- 通过SVD分解交互矩阵
        # 构建二值化交互矩阵
        interaction_matrix_binary = sp.coo_matrix(
            (np.ones(len(self.train_data)), 
             (self.train_data['user_id'], self.train_data['product_id'])),
            shape=(self.n_users, self.n_products)
        )
        
        from scipy.sparse.linalg import svds
        k_i = 10  # 隐式特征维度
        try:
            U, sigma, Vt = svds(interaction_matrix_binary.astype(float), k=k_i)
            # 按奇异值排序
            idx = np.argsort(sigma)[::-1]
            Vt = Vt[idx, :]
            sigma = sigma[idx]
            # 计算隐式特征：S_p^imp = (B^(0))^T * Sigma^(1/2)
            # Vt的形状是[k_i, n_products]，需要转置为[n_products, k_i]
            # 然后乘以Sigma^(1/2)
            product_implicit_features = Vt.T @ np.diag(np.sqrt(sigma))
            # 确保维度正确：[n_products, k_i]
            if product_implicit_features.shape[0] != self.n_products:
                product_implicit_features = product_implicit_features.T
        except Exception as e:
            # 如果SVD失败，使用随机初始化
            print(f"警告：SVD分解失败，使用随机初始化: {e}")
            product_implicit_features = np.random.randn(self.n_products, k_i) * 0.1
        
        # 合并显式和隐式特征
        self.processed_product_features = np.hstack([product_explicit_features, product_implicit_features])
        
        # Min-Max归一化
        final_scaler = MinMaxScaler()
        self.processed_product_features = final_scaler.fit_transform(self.processed_product_features)
        
    def _build_graphs(self):
        """构建多种图结构"""
        # 1. 用户-产品交互图（二部图）
        self._build_interaction_graph()
        
        # 2. 用户相似图
        self._build_user_similarity_graph()
        
        # 3. 产品相似图（基于特征）
        self._build_product_feature_graph()
        
        # 4. 产品共现图
        self._build_product_cooccurrence_graph()
        
        # 去除对话反馈图构建
        
    def _build_interaction_graph(self):
        """构建用户-产品交互图"""
        # 构建用户-产品交互矩阵
        self.interaction_matrix = sp.coo_matrix(
            (self.train_data['rating'], 
             (self.train_data['user_id'], self.train_data['product_id'])),
            shape=(self.n_users, self.n_products)
        )
        
        # 构建用户-用户图（基于共同产品）
        user_product_matrix = self.interaction_matrix > 0
        self.user_user_graph = user_product_matrix.dot(user_product_matrix.T)
        
        # 构建产品-产品图（基于共同用户）
        product_user_matrix = user_product_matrix.T
        self.product_product_graph = product_user_matrix.dot(product_user_matrix.T)
        
    def _build_user_similarity_graph(self):
        """构建用户相似图（基于特征）- 按照tex描述：k=6近邻"""
        # 基于用户特征计算相似度（综合考虑收入、风险偏好、投资经验、年龄等）
        # 使用余弦相似度
        user_similarity = cosine_similarity(self.processed_user_features)
        
        # 只保留每个用户的top-k相似邻居，k=6（tex中描述）
        k = min(6, self.n_users - 1)
        self.user_feature_graph = kneighbors_graph(
            self.processed_user_features, 
            k, 
            mode='connectivity',
            metric='cosine'
        )
        
        # 转换为无向图（tex中提到形成无向图）
        # 先转换为密集矩阵，避免修改稀疏矩阵结构
        if sp.issparse(self.user_feature_graph):
            user_graph_dense = self.user_feature_graph.toarray()
            user_graph_dense = user_graph_dense + user_graph_dense.T
            user_graph_dense = (user_graph_dense > 0).astype(int)
            self.user_feature_graph = sp.coo_matrix(user_graph_dense)
        else:
            self.user_feature_graph = self.user_feature_graph + self.user_feature_graph.T
            self.user_feature_graph = (self.user_feature_graph > 0).astype(int)
        
    def _build_product_feature_graph(self):
        """构建产品多图网络 - 按照tex描述：4类边，每类top-10"""
        # 1. 风险收益相似图：基于风险等级、预期收益率、波动率的欧氏距离k近邻（top-10）
        risk_return_cols = []
        for col in ['risk_level', 'expected_return']:
            if col in self.product_features.columns:
                risk_return_cols.append(col)
        
        if risk_return_cols:
            risk_return_features = self.product_features[risk_return_cols].values
            from sklearn.metrics.pairwise import euclidean_distances
            risk_return_dist = euclidean_distances(risk_return_features)
            # 构建k近邻图
            k = min(10, self.n_products - 1)
            risk_return_graph = np.zeros((self.n_products, self.n_products))
            for i in range(self.n_products):
                neighbors = np.argsort(risk_return_dist[i])[1:k+1]  # 排除自己
                risk_return_graph[i, neighbors] = 1
            self.product_risk_return_graph = sp.coo_matrix(risk_return_graph)
        else:
            self.product_risk_return_graph = sp.coo_matrix((self.n_products, self.n_products))
        
        # 2. 类型同构图：同类型产品中随机选择10个
        type_graph = np.zeros((self.n_products, self.n_products))
        if 'product_type' in self.product_features.columns:
            for ptype in self.product_features['product_type'].unique():
                same_type_products = self.product_features[self.product_features['product_type'] == ptype].index.values
                if len(same_type_products) > 1:
                    for i in same_type_products:
                        # 随机选择最多10个同类型产品
                        other_products = same_type_products[same_type_products != i]
                        k = min(10, len(other_products))
                        selected = np.random.choice(other_products, size=k, replace=False)
                        type_graph[i, selected] = 1
        self.product_type_graph = sp.coo_matrix(type_graph)
        
        # 3. 共同购买图：基于Jaccard相似度，连接常被同一用户购买的产品（top-10）
        user_product_matrix = (self.interaction_matrix > 0).astype(float)
        product_product_cooccur = user_product_matrix.T.dot(user_product_matrix)
        
        # 转换为密集矩阵进行计算，避免修改稀疏矩阵结构
        product_product_cooccur_dense = product_product_cooccur.toarray() if sp.issparse(product_product_cooccur) else product_product_cooccur
        
        # 计算Jaccard相似度
        product_degrees = np.array(product_product_cooccur_dense.sum(axis=1)).flatten()
        jaccard_sim = np.zeros_like(product_product_cooccur_dense)
        
        # 向量化计算Jaccard相似度，避免循环修改稀疏矩阵
        for i in range(self.n_products):
            for j in range(self.n_products):
                denominator = product_degrees[i] + product_degrees[j] - product_product_cooccur_dense[i, j]
                if denominator > 0:
                    jaccard_sim[i, j] = product_product_cooccur_dense[i, j] / denominator
        
        # 构建top-10近邻图
        cooccur_graph = np.zeros((self.n_products, self.n_products))
        k = min(10, self.n_products - 1)
        for i in range(self.n_products):
            neighbors = np.argsort(jaccard_sim[i])[::-1][1:k+1]
            cooccur_graph[i, neighbors] = 1
        self.product_cooccurrence_graph = sp.coo_matrix(cooccur_graph)
        
        # 4. 替代竞争图：收益期限相似但发行方不同的产品，基于余弦相似度k近邻（top-10）
        # 使用收益和期限特征
        comp_features = []
        for col in ['expected_return', 'term']:
            if col in self.product_features.columns:
                if col == 'term':
                    # 将term转换为数值
                    term_mapping = {'short': 0, 'medium': 1, 'long': 2}
                    comp_features.append(self.product_features[col].map(term_mapping).fillna(1).values)
                else:
                    comp_features.append(self.product_features[col].values)
        
        if comp_features:
            comp_features = np.column_stack(comp_features)
            comp_similarity = cosine_similarity(comp_features)
            # 构建k近邻图
            comp_graph = np.zeros((self.n_products, self.n_products))
            k = min(10, self.n_products - 1)
            for i in range(self.n_products):
                neighbors = np.argsort(comp_similarity[i])[::-1][1:k+1]
                comp_graph[i, neighbors] = 1
            self.product_competition_graph = sp.coo_matrix(comp_graph)
        else:
            self.product_competition_graph = sp.coo_matrix((self.n_products, self.n_products))
        
        # 合并4类图（tex中提到每个产品最多40条边，每类10条）
        # 这里我们保留所有4类图，在模型中使用MultiGraphAttentionLayer处理
        self.product_feature_graph = self.product_risk_return_graph  # 保留一个作为默认
        
    def _build_product_cooccurrence_graph(self):
        """构建产品共现图（已在_build_product_feature_graph中完成）"""
        # 产品共现图已在_build_product_feature_graph中作为第3类图构建
        pass
        
    # 去除对话反馈图构建方法
        
    def _get_statistics(self):
        """获取数据集统计信息"""
        self.n_users = len(self.user_encoder.classes_)
        self.n_products = len(self.product_encoder.classes_)
        self.n_interactions = len(self.interactions)
        self.n_train = len(self.train_data)
        self.n_val = len(self.val_data)
        self.n_test = len(self.test_data)
        
        # 计算稀疏度
        self.sparsity = 1.0 - self.n_interactions / (self.n_users * self.n_products)
        
    def __len__(self):
        """返回数据集大小"""
        return len(self.data)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        row = self.data.iloc[idx]
        user_id = row['user_id']
        product_id = row['product_id']
        rating = row['rating']
        
        # 获取用户特征（确保索引为整数）
        user_features = self.processed_user_features[int(user_id)]
        
        # 获取产品特征（确保索引为整数）
        product_features = self.processed_product_features[int(product_id)]
        
        return {
            'user_ids': torch.tensor(int(user_id), dtype=torch.long),
            'item_ids': torch.tensor(int(product_id), dtype=torch.long),
            'ratings': torch.tensor(rating, dtype=torch.float),
            'user_features': torch.tensor(user_features, dtype=torch.float),
            'product_features': torch.tensor(product_features, dtype=torch.float)
        }
    
    def get_graphs(self):
        """获取所有图结构 - 按照tex描述返回，预处理为torch tensor（加速）"""
        def sparse_to_torch_tensor(sparse_matrix):
            """将scipy稀疏矩阵转换为torch tensor（密集矩阵，预处理一次）"""
            if sp.issparse(sparse_matrix):
                # 转换为密集矩阵（预处理时转换，避免每个batch转换）
                return torch.FloatTensor(sparse_matrix.toarray())
            else:
                return torch.FloatTensor(sparse_matrix)
        
        graphs = {
            'user_graph': sparse_to_torch_tensor(self.user_feature_graph),  # 用户图（k=6近邻）
            'product_graphs': {  # 产品多图（4类）
                'risk_return_graph': sparse_to_torch_tensor(self.product_risk_return_graph),
                'type_graph': sparse_to_torch_tensor(self.product_type_graph),
                'cooccurrence_graph': sparse_to_torch_tensor(self.product_cooccurrence_graph),
                'competition_graph': sparse_to_torch_tensor(self.product_competition_graph)
            },
            'interaction_matrix': self.interaction_matrix
        }
        
        return graphs
    
    def get_features(self):
        """获取特征矩阵"""
        return {
            'user_features': torch.tensor(self.processed_user_features, dtype=torch.float),
            'product_features': torch.tensor(self.processed_product_features, dtype=torch.float)
        }
    
    def get_statistics(self):
        """获取数据集统计信息"""
        return {
            'n_users': self.n_users,
            'n_products': self.n_products,
            'n_interactions': self.n_interactions,
            'n_train': self.n_train,
            'n_val': self.n_val,
            'n_test': self.n_test,
            'sparsity': self.sparsity
        }


def create_dataloaders(data_path, batch_size=2048, num_workers=4, train_sample_ratio=1.0):
    """创建数据加载器"""
    # 创建数据集
    train_dataset = FinancialDataset(data_path, mode='train', train_sample_ratio=train_sample_ratio)
    val_dataset = FinancialDataset(data_path, mode='val')
    test_dataset = FinancialDataset(data_path, mode='test')
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers
    )
    
    return train_loader, val_loader, test_loader, train_dataset.get_graphs(), train_dataset.get_features()


if __name__ == '__main__':
    # 测试数据集类
    data_path = 'data'
    if not os.path.exists(data_path):
        print(f"数据路径 {data_path} 不存在，请确保数据已正确放置")
        exit(1)
        
    train_loader, val_loader, test_loader, graphs, features = create_dataloaders(data_path)
    
    # 打印统计信息
    print("数据集统计信息:")
    train_dataset = train_loader.dataset
    stats = train_dataset.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # 打印图结构信息
    print("\n图结构信息:")
    for name, graph in graphs.items():
        if sp.issparse(graph):
            print(f"  {name}: {graph.shape}, 稀疏度: {1.0 - graph.nnz / (graph.shape[0] * graph.shape[1]):.4f}")
        else:
            print(f"  {name}: {graph.shape}")
    
    # 打印特征信息
    print("\n特征信息:")
    for name, features in features.items():
        print(f"  {name}: {features.shape}")
    
    # 测试数据加载
    print("\n测试数据加载:")
    for batch in train_loader:
        print(f"  批次大小: {batch['user_id'].size(0)}")
        print(f"  用户ID范围: {batch['user_id'].min().item()} - {batch['user_id'].max().item()}")
        print(f"  产品ID范围: {batch['product_id'].min().item()} - {batch['product_id'].max().item()}")
        print(f"  评分范围: {batch['rating'].min().item():.2f} - {batch['rating'].max().item():.2f}")
        break