import os
import json
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from datetime import datetime

from models import MGGATModel, MGGATLoss, MGGATTrainer
from datasets import FinancialDataset, create_dataloaders
from torch.utils.data import DataLoader


def main():
    """主函数"""
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='LE-MGA理财推荐系统')
    
    # 数据参数
    parser.add_argument('--data_path', type=str, default='data',
                        help='数据文件路径（data目录）')
    
    # 模型参数 - 按照tex描述
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='隐藏层维度（h=64，tex中描述）')
    parser.add_argument('--kf', type=int, default=64,
                        help='最终嵌入维度（kf=64）')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout比例')
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=512,
                        help='批次大小（保守设置，避免显存溢出，约使用12G显存）')
    parser.add_argument('--epochs', type=int, default=30,
                        help='训练轮数（已降低以加速训练）')
    parser.add_argument('--train_sample_ratio', type=float, default=0.5,
                        help='训练数据采样比例（0-1），用于加速训练，默认0.5即使用50%数据')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='权重衰减')
    parser.add_argument('--alpha', type=float, default=0.01,
                        help='L2正则化系数（tex中alpha）')
    parser.add_argument('--beta', type=float, default=0.5,
                        help='图拉普拉斯正则化系数（tex中beta）')
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                        help='早停耐心值')
    
    # 保存参数 - 修改为新路径，避免覆盖旧模型
    parser.add_argument('--model_save_path', type=str, default='best_model/mggat_model.pth',
                        help='模型保存路径（最终最优模型）')
    parser.add_argument('--save_dir', type=str, default='best_model/results',
                        help='结果保存目录')
    parser.add_argument('--checkpoint_interval', type=int, default=5,
                        help='Checkpoint保存间隔（epoch数）')
    parser.add_argument('--checkpoint_dir', type=str, default='best_model/checkpoints',
                        help='Checkpoint保存目录')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='从哪个checkpoint恢复训练')
    
    # 设备参数
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='设备')
    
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
    
    # 获取特征和图结构
    user_features = features['user_features']
    item_features = features['product_features']
    user_adj = graphs['user_graph']
    item_adjs = graphs['product_graphs']
    
    # 图结构已在预处理时转换为torch tensor，无需再次转换
    
    # 获取数据统计信息
    train_dataset = train_loader.dataset
    stats = train_dataset.get_statistics()
    num_users = stats['n_users']
    num_items = stats['n_products']
    user_features_dim = user_features.shape[1]
    item_features_dim = item_features.shape[1]
    
    print(f"用户数: {num_users}, 产品数: {num_items}")
    print(f"用户特征维度: {user_features_dim}, 产品特征维度: {item_features_dim}")
    
    # 构建模型 - 按照tex描述
    print("构建模型...")
    model = MGGATModel(
        num_users=num_users,
        num_items=num_items,
        user_features_dim=user_features_dim,
        item_features_dim=item_features_dim,
        hidden_dim=args.hidden_dim,
        kf=args.kf,
        dropout=args.dropout,
        device=args.device
    )
    
    # 创建损失函数
    loss_fn = MGGATLoss(alpha=args.alpha, beta=args.beta)
    
    # 创建优化器
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
    # 创建训练器
    trainer = MGGATTrainer(model, loss_fn, optimizer, device=args.device)
    
    # 早停配置
    early_stopping = None
    if args.early_stopping_patience > 0:
        early_stopping = {'patience': args.early_stopping_patience}
    
    # 确保保存目录存在
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.model_save_path) if os.path.dirname(args.model_save_path) else '.', exist_ok=True)
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 训练模型
    print("开始训练模型...")
    history = trainer.train(
        train_loader, val_loader, args.epochs, user_features, item_features,
        user_adj, item_adjs,
        early_stopping=early_stopping,
        save_path=args.model_save_path,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_interval=args.checkpoint_interval,
        resume_from=args.resume_from if hasattr(args, 'resume_from') else None
    )
    
    # 评估模型
    print("\n评估模型...")
    test_loss, test_metrics = trainer.evaluate(
        test_loader, user_features, item_features, user_adj, item_adjs
    )
    
    print("\n测试集评估结果:")
    for metric, value in test_metrics.items():
        if isinstance(value, (int, float)):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")
    
    # 确保最终最优模型已保存（用于LLM调用）
    final_model_path = args.model_save_path
    if os.path.exists(final_model_path):
        print(f"\n✓ 最终最优模型已保存到: {final_model_path}")
        print("  模型配置已包含在checkpoint中，可以直接用于LLM调用")
    else:
        # 如果不存在，从checkpoint目录加载最佳模型并保存
        best_checkpoint = os.path.join(args.checkpoint_dir, 'best_model.pth')
        if os.path.exists(best_checkpoint):
            trainer.load_checkpoint(best_checkpoint)
            trainer.save_checkpoint(trainer.best_epoch, trainer.best_val_loss, final_model_path, is_best=False)
            print(f"\n✓ 最终最优模型已保存到: {final_model_path}")
    
    # 保存结果
    save_results(history, test_metrics, args)
    
    print("\n训练和评估完成！")
    print(f"模型文件位置: {final_model_path}")
    print("可以使用以下代码加载模型:")
    print(f"  checkpoint = torch.load('{final_model_path}')")
    print(f"  model.load_state_dict(checkpoint['model_state_dict'])")


def set_seed(seed):
    """设置随机种子"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    # Python random module is also seeded for reproducibility
    import random
    random.seed(seed)
    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_results(history, test_metrics, args):
    """保存结果 - 去除LLM相关代码"""
    print("保存结果...")
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 生成时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 保存训练曲线
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history['train_losses'], label='Train Loss')
    plt.plot(history['val_losses'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    if len(history['metrics']) > 0:
        metrics_names = list(history['metrics'][0].keys())
        for metric_name in metrics_names:
            metric_values = [m[metric_name] for m in history['metrics']]
            plt.plot(metric_values, label=metric_name)
        plt.xlabel('Epoch')
        plt.ylabel('Metric Value')
        plt.title('Validation Metrics')
        plt.legend()
    
    plt.tight_layout()
    plt.savefig(f"{args.save_dir}/training_curves_{timestamp}.png")
    plt.close()
    
    # 保存评估指标（转换numpy类型为Python原生类型）
    def convert_to_serializable(obj):
        """转换numpy类型为JSON可序列化类型"""
        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    all_metrics = {
        'test_metrics': convert_to_serializable(test_metrics),
        'timestamp': timestamp
    }
    
    with open(f"{args.save_dir}/metrics_{timestamp}.json", 'w') as f:
        json.dump(all_metrics, f, indent=4)
    
    print(f"结果已保存到 {args.save_dir}")


if __name__ == "__main__":
    main()