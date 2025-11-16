import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr
import random


def bootstrap_metric(metric_func, y_true, y_pred, n_bootstrap=1000, alpha=0.05, random_state=None):
    """
    Bootstrap抽样计算指标的置信区间
    
    Args:
        metric_func: 指标计算函数
        y_true: 真实标签
        y_pred: 预测值
        n_bootstrap: Bootstrap抽样次数
        alpha: 显著性水平
        random_state: 随机种子
        
    Returns:
        (均值, 标准差, 下限, 上限)
    """
    if random_state is not None:
        random.seed(random_state)
        np.random.seed(random_state)
    
    n = len(y_true)
    bootstrap_scores = []
    
    for _ in range(n_bootstrap):
        # 有放回抽样
        indices = np.random.choice(n, n, replace=True)
        if len(set(indices)) < 2:  # 确保至少有两个不同的样本
            continue
            
        # 计算指标
        try:
            score = metric_func(y_true[indices], y_pred[indices])
            bootstrap_scores.append(score)
        except:
            continue
    
    if not bootstrap_scores:
        return 0, 0, 0, 0
    
    # 计算统计量
    mean_score = np.mean(bootstrap_scores)
    std_score = np.std(bootstrap_scores)
    
    # 计算置信区间
    lower = np.percentile(bootstrap_scores, 100 * alpha / 2)
    upper = np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))
    
    return mean_score, std_score, lower, upper


def rmse(y_true, y_pred):
    """
    计算均方根误差(RMSE)
    
    Args:
        y_true: 真实标签
        y_pred: 预测值
        
    Returns:
        RMSE值
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae(y_true, y_pred):
    """
    计算平均绝对误差(MAE)
    
    Args:
        y_true: 真实标签
        y_pred: 预测值
        
    Returns:
        MAE值
    """
    return mean_absolute_error(y_true, y_pred)


def spearman(y_true, y_pred):
    """
    计算Spearman相关系数
    
    Args:
        y_true: 真实标签
        y_pred: 预测值
        
    Returns:
        Spearman相关系数
    """
    # 检查数据方差
    if np.std(y_pred) < 1e-6:
        # 预测值几乎相同，无法计算排序相关性
        return 0.0
    
    if np.std(y_true) < 1e-6:
        # 真实值几乎相同（不太可能）
        return 0.0
    
    try:
        # 忽略scipy的警告
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            corr, _ = spearmanr(y_true, y_pred)
        return corr if not np.isnan(corr) else 0.0
    except:
        return 0.0


def fcp(y_true, y_pred):
    """
    计算分数排序准确率(Fraction of Concordant Pairs, FCP)
    衡量预测值与真实值排序的一致性
    
    Args:
        y_true: 真实标签
        y_pred: 预测值
        
    Returns:
        FCP值
    """
    # 将预测值和真实值配对
    pairs = list(zip(y_true, y_pred))
    
    # 计算一致对的比例
    concordant = 0
    discordant = 0
    
    for i in range(len(pairs)):
        for j in range(i+1, len(pairs)):
            # 比较真实值
            true_diff = pairs[i][0] - pairs[j][0]
            if true_diff == 0:
                continue
                
            # 比较预测值
            pred_diff = pairs[i][1] - pairs[j][1]
            
            # 检查排序是否一致
            if (true_diff > 0 and pred_diff > 0) or (true_diff < 0 and pred_diff < 0):
                concordant += 1
            else:
                discordant += 1
    
    # 计算FCP
    if concordant + discordant == 0:
        return 0.0
    
    return concordant / (concordant + discordant)


def bpr(y_true, y_pred, user_ids=None):
    """
    计算贝叶斯个性化排序(Bayesian Personalized Ranking, BPR)
    衡量排序质量
    
    Args:
        y_true: 真实标签
        y_pred: 预测值
        user_ids: 用户ID列表（可选，用于分组计算）
        
    Returns:
        BPR值
    """
    # 将预测值归一化到[0,1]范围
    if np.max(y_pred) > np.min(y_pred):
        y_pred_norm = (y_pred - np.min(y_pred)) / (np.max(y_pred) - np.min(y_pred))
    else:
        y_pred_norm = np.ones_like(y_pred) * 0.5
    
    # 如果提供了用户ID，按用户分组计算
    if user_ids is not None:
        user_ids = np.array(user_ids)
        unique_users = np.unique(user_ids)
        
        total_pairs = 0
        correct_pairs = 0
        
        for user in unique_users:
            # 获取该用户的样本
            mask = (user_ids == user)
            user_true = y_true[mask]
            user_pred = y_pred_norm[mask]
            
            # 计算该用户的BPR
            user_correct, user_total = _calculate_user_bpr(user_true, user_pred)
            correct_pairs += user_correct
            total_pairs += user_total
        
        # 计算总体BPR
        if total_pairs == 0:
            return 0.0
        
        return correct_pairs / total_pairs
    else:
        # 不分组，直接计算
        correct_pairs, total_pairs = _calculate_user_bpr(y_true, y_pred_norm)
        
        if total_pairs == 0:
            return 0.0
        
        return correct_pairs / total_pairs


def _calculate_user_bpr(y_true, y_pred):
    """
    计算单个用户的BPR
    
    Args:
        y_true: 真实标签
        y_pred: 预测值
        
    Returns:
        (正确对数, 总对数)
    """
    correct_pairs = 0
    total_pairs = 0
    
    for i in range(len(y_true)):
        for j in range(len(y_true)):
            if i == j:
                continue
                
            # 真实评分比较
            if y_true[i] > y_true[j]:
                total_pairs += 1
                
                # 预测评分比较
                if y_pred[i] > y_pred[j]:
                    correct_pairs += 1
    
    return correct_pairs, total_pairs


def precision_at_k(y_true, y_pred, k=10):
    """
    计算Precision@K
    
    Args:
        y_true: 真实标签（二进制，1表示相关）
        y_pred: 预测分数
        k: 推荐列表长度
        
    Returns:
        Precision@K值
    """
    # 获取top-k推荐
    top_k_indices = np.argsort(y_pred)[::-1][:k]
    
    # 计算precision
    relevant_items = sum(y_true[i] for i in top_k_indices)
    precision = relevant_items / k
    
    return precision


def recall_at_k(y_true, y_pred, k=10):
    """
    计算Recall@K
    
    Args:
        y_true: 真实标签（二进制，1表示相关）
        y_pred: 预测分数
        k: 推荐列表长度
        
    Returns:
        Recall@K值
    """
    # 获取top-k推荐
    top_k_indices = np.argsort(y_pred)[::-1][:k]
    
    # 计算recall
    relevant_items = sum(y_true[i] for i in top_k_indices)
    total_relevant = sum(y_true)
    
    if total_relevant == 0:
        return 0.0
    
    recall = relevant_items / total_relevant
    
    return recall


def ndcg_at_k(y_true, y_pred, k=10):
    """
    计算NDCG@K (Normalized Discounted Cumulative Gain)
    
    Args:
        y_true: 真实评分
        y_pred: 预测分数
        k: 推荐列表长度
        
    Returns:
        NDCG@K值
    """
    # 获取top-k推荐
    top_k_indices = np.argsort(y_pred)[::-1][:k]
    
    # 计算DCG
    dcg = 0.0
    for i, idx in enumerate(top_k_indices):
        dcg += (2 ** y_true[idx] - 1) / np.log2(i + 2)
    
    # 计算IDCG (Ideal DCG)
    ideal_indices = np.argsort(y_true)[::-1][:k]
    idcg = 0.0
    for i, idx in enumerate(ideal_indices):
        idcg += (2 ** y_true[idx] - 1) / np.log2(i + 2)
    
    # 计算NDCG
    if idcg == 0:
        return 0.0
    
    ndcg = dcg / idcg
    
    return ndcg


def hit_rate_at_k(y_true, y_pred, k=10):
    """
    计算Hit Rate@K
    
    Args:
        y_true: 真实标签（二进制，1表示相关）
        y_pred: 预测分数
        k: 推荐列表长度
        
    Returns:
        Hit Rate@K值
    """
    # 获取top-k推荐
    top_k_indices = np.argsort(y_pred)[::-1][:k]
    
    # 检查是否有相关项
    hit = any(y_true[i] for i in top_k_indices)
    
    return 1.0 if hit else 0.0


def coverage(all_items, recommended_items):
    """
    计算覆盖率(Coverage)
    
    Args:
        all_items: 所有物品的集合
        recommended_items: 推荐物品的集合
        
    Returns:
        覆盖率
    """
    if len(all_items) == 0:
        return 0.0
    
    return len(recommended_items) / len(all_items)


def diversity(item_features, recommended_items):
    """
    计算多样性(Diversity)
    
    Args:
        item_features: 物品特征矩阵 [num_items, feature_dim]
        recommended_items: 推荐物品列表
        
    Returns:
        多样性
    """
    if len(recommended_items) <= 1:
        return 0.0
    
    # 计算推荐物品之间的平均距离
    total_distance = 0.0
    pair_count = 0
    
    for i in range(len(recommended_items)):
        for j in range(i+1, len(recommended_items)):
            # 计算物品特征之间的距离
            item_i = item_features[recommended_items[i]]
            item_j = item_features[recommended_items[j]]
            
            # 使用余弦相似度
            similarity = np.dot(item_i, item_j) / (np.linalg.norm(item_i) * np.linalg.norm(item_j) + 1e-8)
            distance = 1 - similarity
            
            total_distance += distance
            pair_count += 1
    
    # 计算平均距离
    if pair_count == 0:
        return 0.0
    
    return total_distance / pair_count


def novelty(item_popularity, recommended_items):
    """
    计算新颖性(Novelty)
    
    Args:
        item_popularity: 物品流行度字典 {item_id: popularity}
        recommended_items: 推荐物品列表
        
    Returns:
        新颖性
    """
    if not recommended_items:
        return 0.0
    
    # 计算平均负对数流行度
    total_novelty = 0.0
    
    for item in recommended_items:
        popularity = item_popularity.get(item, 1e-8)  # 避免除零
        novelty = -np.log2(popularity)
        total_novelty += novelty
    
    return total_novelty / len(recommended_items)


def calculate_all_metrics(y_true, y_pred, user_ids=None, item_features=None, 
                         all_items=None, item_popularity=None, k=10):
    """
    计算所有推荐系统评估指标
    
    Args:
        y_true: 真实标签
        y_pred: 预测值
        user_ids: 用户ID列表（可选）
        item_features: 物品特征矩阵（可选，用于计算多样性）
        all_items: 所有物品的集合（可选，用于计算覆盖率）
        item_popularity: 物品流行度字典（可选，用于计算新颖性）
        k: 推荐列表长度
        
    Returns:
        包含所有指标的字典
    """
    metrics = {}
    
    # 基本回归指标
    metrics['RMSE'] = rmse(y_true, y_pred)
    metrics['MAE'] = mae(y_true, y_pred)
    metrics['Spearman'] = spearman(y_true, y_pred)
    metrics['FCP'] = fcp(y_true, y_pred)
    metrics['BPR'] = bpr(y_true, y_pred, user_ids)
    
    # 排序指标（假设y_true是二进制的，1表示相关）
    if np.max(y_true) > 1:  # 如果不是二进制的，转换为二进制
        threshold = np.mean(y_true)
        y_true_binary = (y_true > threshold).astype(int)
    else:
        y_true_binary = y_true
    
    metrics['Precision@K'] = precision_at_k(y_true_binary, y_pred, k)
    metrics['Recall@K'] = recall_at_k(y_true_binary, y_pred, k)
    metrics['NDCG@K'] = ndcg_at_k(y_true, y_pred, k)
    metrics['Hit Rate@K'] = hit_rate_at_k(y_true_binary, y_pred, k)
    
    # 多样性和新颖性指标
    if item_features is not None:
        # 获取top-k推荐
        top_k_indices = np.argsort(y_pred)[::-1][:k]
        metrics['Diversity'] = diversity(item_features, top_k_indices)
    
    if all_items is not None:
        # 获取所有推荐物品
        recommended_items = set(np.argsort(y_pred)[::-1])
        metrics['Coverage'] = coverage(all_items, recommended_items)
    
    if item_popularity is not None:
        # 获取top-k推荐
        top_k_indices = np.argsort(y_pred)[::-1][:k]
        metrics['Novelty'] = novelty(item_popularity, top_k_indices)
    
    return metrics


def bootstrap_all_metrics(y_true, y_pred, user_ids=None, item_features=None, 
                         all_items=None, item_popularity=None, k=10, n_bootstrap=1000, alpha=0.05):
    """
    使用Bootstrap计算所有指标的置信区间
    
    Args:
        y_true: 真实标签
        y_pred: 预测值
        user_ids: 用户ID列表（可选）
        item_features: 物品特征矩阵（可选，用于计算多样性）
        all_items: 所有物品的集合（可选，用于计算覆盖率）
        item_popularity: 物品流行度字典（可选，用于计算新颖性）
        k: 推荐列表长度
        n_bootstrap: Bootstrap抽样次数
        alpha: 显著性水平
        
    Returns:
        包含所有指标及其置信区间的字典
    """
    # 定义指标函数
    def rmse_func(y_true, y_pred):
        return rmse(y_true, y_pred)
    
    def mae_func(y_true, y_pred):
        return mae(y_true, y_pred)
    
    def spearman_func(y_true, y_pred):
        return spearman(y_true, y_pred)
    
    def fcp_func(y_true, y_pred):
        return fcp(y_true, y_pred)
    
    def bpr_func(y_true, y_pred):
        return bpr(y_true, y_pred)
    
    # 计算基本指标的置信区间
    metrics = {}
    
    # RMSE
    mean, std, lower, upper = bootstrap_metric(rmse_func, y_true, y_pred, n_bootstrap, alpha)
    metrics['RMSE'] = {'mean': mean, 'std': std, 'lower': lower, 'upper': upper}
    
    # MAE
    mean, std, lower, upper = bootstrap_metric(mae_func, y_true, y_pred, n_bootstrap, alpha)
    metrics['MAE'] = {'mean': mean, 'std': std, 'lower': lower, 'upper': upper}
    
    # Spearman
    mean, std, lower, upper = bootstrap_metric(spearman_func, y_true, y_pred, n_bootstrap, alpha)
    metrics['Spearman'] = {'mean': mean, 'std': std, 'lower': lower, 'upper': upper}
    
    # FCP
    mean, std, lower, upper = bootstrap_metric(fcp_func, y_true, y_pred, n_bootstrap, alpha)
    metrics['FCP'] = {'mean': mean, 'std': std, 'lower': lower, 'upper': upper}
    
    # BPR
    mean, std, lower, upper = bootstrap_metric(bpr_func, y_true, y_pred, n_bootstrap, alpha)
    metrics['BPR'] = {'mean': mean, 'std': std, 'lower': lower, 'upper': upper}
    
    return metrics