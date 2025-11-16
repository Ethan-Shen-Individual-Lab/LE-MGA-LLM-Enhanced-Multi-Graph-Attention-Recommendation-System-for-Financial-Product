"""
Baseline模型对比实验
对比MF, NCF, DeepFM, Wide&Deep, LightGCN与MG-GAT模型
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from datetime import datetime
from tqdm import tqdm

from baseline_models import (
    MatrixFactorization, NeuralCollaborativeFiltering,
    DeepFM, WideAndDeep, LightGCN, FactorizationMachine
)
from models import MGGATModel
from datasets import create_dataloaders
from metrics import rmse, mae, spearman


def build_user_item_graph(train_loader, num_users, num_items, device):
    """构建用户-物品二部图（用于LightGCN）"""
    # 收集所有交互
    user_item_pairs = []
    for batch in train_loader:
        user_ids = batch['user_ids'].numpy()
        item_ids = batch['item_ids'].numpy()
        for u, i in zip(user_ids, item_ids):
            user_item_pairs.append((u, i))
    
    # 构建邻接矩阵
    total_nodes = num_users + num_items
    indices = []
    values = []
    
    for u, i in user_item_pairs:
        # 用户 -> 物品
        indices.append([u, num_users + i])
        values.append(1.0)
        # 物品 -> 用户（无向图）
        indices.append([num_users + i, u])
        values.append(1.0)
    
    indices = torch.LongTensor(indices).t()
    values = torch.FloatTensor(values)
    
    # 创建稀疏矩阵
    adj_matrix = torch.sparse.FloatTensor(
        indices, values, torch.Size([total_nodes, total_nodes])
    )
    
    # 归一化：D^{-1/2} A D^{-1/2}
    rowsum = torch.sparse.sum(adj_matrix, dim=1).to_dense()
    d_inv_sqrt = torch.pow(rowsum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = torch.sparse.FloatTensor(
        torch.stack([torch.arange(total_nodes), torch.arange(total_nodes)]),
        d_inv_sqrt,
        torch.Size([total_nodes, total_nodes])
    )
    
    norm_adj = torch.sparse.mm(torch.sparse.mm(d_mat_inv_sqrt, adj_matrix), d_mat_inv_sqrt)
    
    return norm_adj.to(device)


def train_baseline_model(model_name, model, train_loader, val_loader, test_loader,
                        features=None, graphs=None, epochs=20, lr=0.001, device='cpu'):
    """
    训练单个baseline模型
    
    Args:
        model_name: 模型名称
        model: 模型实例
        train_loader, val_loader, test_loader: 数据加载器
        features: 特征字典（用于需要特征的模型）
        graphs: 图结构（用于图模型）
        epochs: 训练轮数
        lr: 学习率
        device: 设备
    """
    print(f"\n{'='*70}")
    print(f"训练 {model_name} 模型")
    print(f"{'='*70}")
    
    model.to(device)
    
    # 将特征移动到GPU（只移动一次）
    if features is not None:
        features = {
            'user_features': features['user_features'].to(device),
            'product_features': features['product_features'].to(device)
        }
    
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    criterion = nn.MSELoss()
    
    best_val_rmse = float('inf')
    best_metrics = None
    
    for epoch in range(epochs):
        # 训练
        model.train()
        train_loss = 0
        n_batches = 0
        
        for batch_data in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=False):
            user_ids = batch_data['user_ids'].to(device)
            item_ids = batch_data['item_ids'].to(device)
            ratings = batch_data['ratings'].to(device).float()
            
            # 前向传播
            if model_name in ['DeepFM', 'Wide&Deep', 'FM']:
                # 需要特征
                user_features = features['user_features'][user_ids].to(device)
                item_features = features['product_features'][item_ids].to(device)
                predictions = model(user_ids, item_ids, user_features, item_features)
            elif model_name == 'LightGCN':
                # 需要图结构
                predictions = model(user_ids, item_ids, graphs['user_item_graph'])
            else:
                # 只需要ID
                predictions = model(user_ids, item_ids)
            
            # 计算损失
            loss = criterion(predictions.squeeze(), ratings)
            
            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            n_batches += 1
        
        avg_train_loss = train_loss / n_batches if n_batches > 0 else 0
        
        # 验证（每3个epoch验证一次，加速训练）
        if (epoch + 1) % 3 == 0 or epoch == epochs - 1:
            val_predictions, val_targets = evaluate_model(
                model, val_loader, model_name, features, graphs, device
            )
            
            val_rmse = rmse(val_targets, val_predictions)
            val_mae = mae(val_targets, val_predictions)
            val_spearman = spearman(val_targets, val_predictions)
            val_pred_std = np.std(val_predictions)
            
            print(f"Epoch {epoch+1}/{epochs}: Train Loss={avg_train_loss:.4f}, "
                  f"Val RMSE={val_rmse:.4f}, MAE={val_mae:.4f}, Spearman={val_spearman:.4f}, "
                  f"pred_std={val_pred_std:.4f}")
            
            # 保存最佳结果
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                # 测试集评估
                test_predictions, test_targets = evaluate_model(
                    model, test_loader, model_name, features, graphs, device
                )
                best_metrics = {
                    'RMSE': rmse(test_targets, test_predictions),
                    'MAE': mae(test_targets, test_predictions),
                    'Spearman': spearman(test_targets, test_predictions),
                    'pred_mean': np.mean(test_predictions),
                    'pred_std': np.std(test_predictions)
                }
        else:
            print(f"Epoch {epoch+1}/{epochs}: Train Loss={avg_train_loss:.4f}")
    
    print(f"\n{model_name} 最佳测试结果:")
    for metric, value in best_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    return best_metrics


def evaluate_model(model, data_loader, model_name, features, graphs, device):
    """评估模型"""
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch_data in data_loader:
            user_ids = batch_data['user_ids'].to(device)
            item_ids = batch_data['item_ids'].to(device)
            ratings = batch_data['ratings'].to(device).float()
            
            # 前向传播
            if model_name in ['DeepFM', 'Wide&Deep', 'FM']:
                user_features = features['user_features'][user_ids].to(device)
                item_features = features['product_features'][item_ids].to(device)
                predictions = model(user_ids, item_ids, user_features, item_features)
            elif model_name == 'LightGCN':
                predictions = model(user_ids, item_ids, graphs['user_item_graph'])
            else:
                predictions = model(user_ids, item_ids)
            
            all_predictions.extend(predictions.squeeze().cpu().numpy())
            all_targets.extend(ratings.cpu().numpy())
    
    return np.array(all_predictions), np.array(all_targets)


def main():
    parser = argparse.ArgumentParser(description='Baseline模型对比实验')
    
    # 数据参数
    parser.add_argument('--data_path', type=str, default='data',
                        help='数据文件路径')
    
    # 模型参数
    parser.add_argument('--embed_dim', type=int, default=64,
                        help='嵌入维度')
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='隐藏层维度')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=2048,
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=20,
                        help='训练轮数（baseline用较少epoch）')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='学习率')
    parser.add_argument('--train_sample_ratio', type=float, default=0.5,
                        help='训练数据采样比例')
    
    # 设备参数
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='设备')
    
    # 选择要运行的模型
    parser.add_argument('--models', type=str, nargs='+',
                        default=['MF', 'NCF', 'FM', 'DeepFM', 'Wide&Deep'],
                        help='要运行的模型列表')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(42)
    np.random.seed(42)
    
    # 加载数据
    print("加载数据...")
    train_loader, val_loader, test_loader, graphs, features = create_dataloaders(
        args.data_path,
        batch_size=args.batch_size,
        num_workers=0,
        train_sample_ratio=args.train_sample_ratio
    )
    
    # 获取数据统计
    train_dataset = train_loader.dataset
    stats = train_dataset.get_statistics()
    num_users = stats['n_users']
    num_items = stats['n_products']
    user_features_dim = features['user_features'].shape[1]
    item_features_dim = features['product_features'].shape[1]
    
    print(f"用户数: {num_users}, 产品数: {num_items}")
    print(f"用户特征维度: {user_features_dim}, 产品特征维度: {item_features_dim}")
    print(f"训练样本: {stats['n_train']}, 验证样本: {stats['n_val']}, 测试样本: {stats['n_test']}")
    
    # 构建用户-物品图（用于LightGCN）
    if 'LightGCN' in args.models:
        print("\n构建用户-物品图...")
        user_item_graph = build_user_item_graph(train_loader, num_users, num_items, args.device)
        graphs['user_item_graph'] = user_item_graph
    
    # 存储所有模型的结果
    results = {}
    
    # === 1. Matrix Factorization ===
    if 'MF' in args.models:
        model = MatrixFactorization(
            num_users=num_users,
            num_items=num_items,
            embed_dim=args.embed_dim
        )
        results['MF'] = train_baseline_model(
            'MF', model, train_loader, val_loader, test_loader,
            features=None, graphs=None,
            epochs=args.epochs, lr=args.learning_rate, device=args.device
        )
    
    # === 2. Neural Collaborative Filtering ===
    if 'NCF' in args.models:
        model = NeuralCollaborativeFiltering(
            num_users=num_users,
            num_items=num_items,
            embed_dim=args.embed_dim,
            hidden_layers=[128, 64, 32]
        )
        results['NCF'] = train_baseline_model(
            'NCF', model, train_loader, val_loader, test_loader,
            features=None, graphs=None,
            epochs=args.epochs, lr=args.learning_rate, device=args.device
        )
    
    # === 3. Factorization Machine ===
    if 'FM' in args.models:
        model = FactorizationMachine(
            num_users=num_users,
            num_items=num_items,
            user_features_dim=user_features_dim,
            item_features_dim=item_features_dim,
            embed_dim=args.embed_dim
        )
        results['FM'] = train_baseline_model(
            'FM', model, train_loader, val_loader, test_loader,
            features=features, graphs=None,
            epochs=args.epochs, lr=args.learning_rate, device=args.device
        )
    
    # === 4. DeepFM ===
    if 'DeepFM' in args.models:
        model = DeepFM(
            num_users=num_users,
            num_items=num_items,
            user_features_dim=user_features_dim,
            item_features_dim=item_features_dim,
            embed_dim=args.embed_dim,
            hidden_layers=[128, 64]
        )
        results['DeepFM'] = train_baseline_model(
            'DeepFM', model, train_loader, val_loader, test_loader,
            features=features, graphs=None,
            epochs=args.epochs, lr=args.learning_rate, device=args.device
        )
    
    # === 5. Wide&Deep ===
    if 'Wide&Deep' in args.models:
        model = WideAndDeep(
            num_users=num_users,
            num_items=num_items,
            user_features_dim=user_features_dim,
            item_features_dim=item_features_dim,
            embed_dim=args.embed_dim,
            hidden_layers=[128, 64]
        )
        results['Wide&Deep'] = train_baseline_model(
            'Wide&Deep', model, train_loader, val_loader, test_loader,
            features=features, graphs=None,
            epochs=args.epochs, lr=args.learning_rate, device=args.device
        )
    
    # === 6. LightGCN ===
    if 'LightGCN' in args.models:
        model = LightGCN(
            num_users=num_users,
            num_items=num_items,
            embed_dim=args.embed_dim,
            n_layers=3
        )
        results['LightGCN'] = train_baseline_model(
            'LightGCN', model, train_loader, val_loader, test_loader,
            features=None, graphs=graphs,
            epochs=args.epochs, lr=args.learning_rate, device=args.device
        )
    
    # === 打印对比结果 ===
    print("\n" + "="*90)
    print("实验结果对比")
    print("="*90)
    
    # 创建DataFrame
    df_results = pd.DataFrame(results).T
    df_results = df_results.round(4)
    
    # 按RMSE排序
    df_results = df_results.sort_values('RMSE')
    
    print("\n测试集评估指标:")
    print(df_results.to_string())
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = 'baseline_results'
    os.makedirs(results_dir, exist_ok=True)
    
    df_results.to_csv(f'{results_dir}/baseline_comparison_{timestamp}.csv')
    print(f"\n结果已保存到: {results_dir}/baseline_comparison_{timestamp}.csv")
    
    # 输出最佳模型
    best_model = df_results.index[0]
    best_rmse = df_results.loc[best_model, 'RMSE']
    print(f"\n🏆 最佳模型: {best_model}")
    print(f"   RMSE: {best_rmse:.4f}")
    print(f"   MAE: {df_results.loc[best_model, 'MAE']:.4f}")
    print(f"   Spearman: {df_results.loc[best_model, 'Spearman']:.4f}")
    
    # 计算改进幅度（vs MF）
    if 'MF' in results and len(results) > 1:
        print(f"\n📊 相对于MF的改进:")
        mf_rmse = df_results.loc['MF', 'RMSE']
        for model_name in df_results.index:
            if model_name != 'MF':
                improvement = (mf_rmse - df_results.loc[model_name, 'RMSE']) / mf_rmse * 100
                print(f"   {model_name}: {improvement:+.2f}%")
    
    print("\n" + "="*90)
    
    return results


if __name__ == "__main__":
    main()

