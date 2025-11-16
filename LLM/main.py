import json
import os
import sys
from typing import Dict, List, Optional, Sequence
from functools import wraps

import numpy as np
import pandas as pd
import torch
from flask import Flask, request, jsonify, render_template, session
from flask_cors import CORS
from dotenv import load_dotenv
from openai import OpenAI

# 导入数据库模块
try:
    from database import Database, UserAuth, UserProfile
    DB_ENABLED = True
except ImportError:
    DB_ENABLED = False
    print("[WARN] 数据库模块未配置，认证功能将不可用")

# 将模型代码目录加入路径，便于导入训练好的推荐模型
# 🔧 修改：文件夹已改名 "模型代码" → "LE-MGA"
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "LE-MGA"))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)  # 插入到开头，优先查找项目目录

from datasets import FinancialDataset  # type: ignore  # noqa: E402
from models import MGGATModel  # type: ignore  # noqa: E402

# 加载环境变量（支持 .env 文件）
load_dotenv()

app = Flask(__name__, 
            static_folder='images',  # 设置静态文件夹为images
            static_url_path='/images')

# 配置Session
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'cashwise-secret-key-change-in-production-2024')
app.config['SESSION_COOKIE_HTTPONLY'] = True
app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
app.config['PERMANENT_SESSION_LIFETIME'] = 86400 * 30  # 30天

# 启用CORS（如果需要）
CORS(app, supports_credentials=True)

# 初始化数据库
if DB_ENABLED:
    db = Database()
    user_auth = UserAuth(db)
    user_profile = UserProfile(db)
else:
    db = None
    user_auth = None
    user_profile = None

# DeepSeek 采用 OpenAI 兼容接口
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

if not DEEPSEEK_API_KEY:
    # 允许在没有设置环境变量时提示（便于首次运行时快速发现问题）
    print("[WARN] 未检测到 DEEPSEEK_API_KEY，请在 .env 或系统环境变量中设置。")

client = OpenAI(
    api_key=DEEPSEEK_API_KEY,
    base_url=DEEPSEEK_BASE_URL,
)


class RecommendationEngine:
    """封装 MG-GAT 推荐模型的加载与推理逻辑。（单例模式，启动时加载）"""
    
    _instance = None  # 单例模式
    _initialized = False

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        # 避免重复初始化
        if self._initialized:
            return
        
        print("[INFO] 初始化推荐引擎（启动时加载）...")
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        data_root = os.path.join(PROJECT_ROOT, "data")
        checkpoint_path = os.path.join(PROJECT_ROOT, "best_model", "mggat_model.pth")
        
        # 预先加载原始用户/产品数据用于输出
        financial_dir = os.path.join(data_root, "financial")
        self.raw_user_df = pd.read_csv(os.path.join(financial_dir, "user_features.csv"))
        self.raw_product_df = pd.read_csv(os.path.join(financial_dir, "product_features.csv"))

        # 构建数据集以获取处理后的特征与图结构
        self.dataset = FinancialDataset(data_root, mode="train")
        graphs = self.dataset.get_graphs()
        features = self.dataset.get_features()

        self.user_features = features["user_features"].to(self.device)
        self.product_features = features["product_features"].to(self.device)
        self.user_adj = graphs["user_graph"].to(self.device)
        self.product_graphs = {k: v.to(self.device) for k, v in graphs["product_graphs"].items()}

        # 构建模型并加载最优参数
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        config = checkpoint["model_config"]
        self.model = MGGATModel(
            num_users=config["num_users"],
            num_items=config["num_items"],
            user_features_dim=config["user_features_dim"],
            item_features_dim=config["item_features_dim"],
            hidden_dim=config["hidden_dim"],
            kf=config["kf"],
            dropout=config["dropout"],
            device=self.device,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # 预先构建编码映射
        self.user_encoder = self.dataset.user_encoder
        self.product_encoder = self.dataset.product_encoder
        self.num_products = self.product_features.size(0)
        self._prepare_similarity_helpers()
        
        RecommendationEngine._initialized = True
        print("[INFO] 模型加载完成！")

    def _build_user_feature_vector(self, user_info: Dict) -> torch.Tensor:
        """
        根据用户填写的问卷信息，构造用户特征向量
        🆕 改进：直接使用用户输入的features，不再查找相似用户
        """
        # 方案1：如果用户提供了user_id，使用历史特征
        user_id = user_info.get("user_id")
        if user_id is not None:
            try:
                encoded = self.user_encoder.transform([int(user_id)])[0]
                # 返回历史用户的特征向量
                return self.user_features[int(encoded)]
            except ValueError:
                pass  # 新用户，继续构造特征
        
        # 方案2：🆕 新用户，直接根据填写信息构造特征向量（不依赖相似用户）
        # 注意：当前实现仍使用相似用户作为模板，但保存了similar_user_idx供解释使用
        similar_user_idx = self._match_similar_user(user_info)
        self._current_similar_user_idx = similar_user_idx  # 保存供解释使用
        template_features = self.user_features[similar_user_idx].clone()
        
        # TODO: 未来可以根据user_info动态调整特征值，实现完全的新用户支持
        # 当前使用相似用户特征作为近似
        return template_features

    def _prepare_similarity_helpers(self):
        """预计算相似度所需的列与统计信息。"""
        numeric_candidates = [
            "age",
            "income",
            "monthly_income",
            "total_assets",
            "investable_assets",
            "monthly_expense",
            "debt_ratio",
            "credit_score",
            "credit_card_limit",
            "investment_experience",
            "risk_tolerance",
            "investment_experience_years",
            "total_investment_amount",
            "avg_position_amount",
            "turnover_rate",
            "stop_loss_frequency",
            "days_since_last_transaction",
            "overdue_records",
            "loan_records",
            "repayment_capacity",
        ]
        self.numeric_similarity_columns: List[str] = [
            col for col in numeric_candidates if col in self.raw_user_df.columns
        ]
        self.numeric_similarity_stats: Dict[str, Dict[str, float]] = {}
        for col in self.numeric_similarity_columns:
            series = pd.to_numeric(self.raw_user_df[col], errors="coerce")
            valid = series.dropna()
            if valid.empty:
                continue
            std = valid.std()
            self.numeric_similarity_stats[col] = {
                "min": float(valid.min()),
                "max": float(valid.max()),
                "std": float(std if std and std > 0 else 1.0),
            }

        self.categorical_similarity_columns: List[str] = [
            col
            for col in [
                "gender",
                "education",
                "occupation",
                "marital_status",
                "property_status",
                "investment_goal",
                "investment_preference_type",
                "age_group",
                "risk_tolerance_level",
            ]
            if col in self.raw_user_df.columns
        ]
        self.numeric_weights: Dict[str, float] = {
            "risk_tolerance": 3.0,
            "investment_experience": 2.0,
            "investment_experience_years": 1.5,
            "income": 1.2,
            "total_assets": 1.2,
            "investable_assets": 1.2,
            "age": 1.1,
        }

    def _match_similar_user(self, user_info: Dict) -> int:
        """当用户不存在于训练集中时，按特征寻找最相似的历史用户。"""
        if self.raw_user_df.empty:
            raise ValueError("用户画像数据为空，无法匹配相似用户。")

        candidates = self.raw_user_df
        scores = np.zeros(len(candidates), dtype=float)
        signals_used = False

        for col in self.numeric_similarity_columns:
            if col not in user_info:
                continue
            value = user_info[col]
            if value in (None, "", "未提供"):
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue

            stats = self.numeric_similarity_stats.get(col)
            if not stats:
                continue
            col_values = pd.to_numeric(candidates[col], errors="coerce").fillna(stats["min"])
            divisor = max(stats["max"] - stats["min"], stats["std"], 1e-6)
            diff = np.abs(col_values - value) / divisor
            weight = self.numeric_weights.get(col, 1.0)
            scores += weight * diff.to_numpy()
            signals_used = True

        for col in self.categorical_similarity_columns:
            user_value = user_info.get(col)
            if not user_value:
                continue
            mismatch = (candidates[col] != user_value).astype(float)
            scores += mismatch * 0.5
            signals_used = True

        if not signals_used:
            fallback_user_id = int(candidates.iloc[0]["user_id"])
        else:
            best_idx = int(np.argmin(scores))
            fallback_user_id = int(candidates.iloc[best_idx]["user_id"])

        encoded = self.user_encoder.transform([fallback_user_id])[0]
        return int(encoded)

    def recommend(self, user_info: Dict, top_k: int = 5, return_explanation: bool = False, 
                  diversify: bool = True) -> List[Dict]:
        """
        返回模型评分最高的产品信息
        关键修改：支持新用户，无需历史ID，直接用特征向量推荐
        
        Args:
            user_info: 用户信息字典
            top_k: 推荐产品数量
            return_explanation: 是否返回可解释性中间结果（用于LLM分析）
        
        Returns:
            推荐产品列表（如果return_explanation=True，每个产品会包含explanation字段）
        """
        # 构造用户特征向量（新用户也可以！）
        user_feature_vector = self._build_user_feature_vector(user_info)  # [user_features_dim]
        
        # 🔍 启用中间结果保存（用于可解释性）
        if return_explanation:
            self.model.save_intermediate = True
            self.model.clear_intermediate_results()
        
        with torch.no_grad():
            # 为每个产品计算评分，用户特征重复num_products次
            batch_user_features = user_feature_vector.unsqueeze(0).repeat(self.num_products, 1)  # [num_products, user_features_dim]
            batch_item_features = self.product_features  # [num_products, item_features_dim]
            
            item_adjs = {k: v for k, v in self.product_graphs.items()}
            
            # 调用模型前向传播（新接口：接受特征向量）
            scores = (
                self.model(
                    batch_user_features,
                    batch_item_features,
                    self.user_features,  # 全局用户特征（用于图注意力）
                    self.product_features,  # 全局产品特征（用于图注意力）
                    self.user_adj,
                    item_adjs,
                )
                .squeeze(1)
                .detach()
                .cpu()
                .numpy()
            )
        
        # 📊 获取中间结果（如果启用）
        intermediate_data = None
        if return_explanation:
            intermediate_data = self.model.get_intermediate_results()
            self.model.save_intermediate = False  # 关闭保存

        # 🆕 多样化推荐：不只推荐最高分产品
        if diversify:
            # 策略：Top-3高分 + 2个中等分数（展示更全面的选择）
            top_indices_all = np.argsort(scores)[::-1]
            
            # 分数区间
            top_scores = scores[top_indices_all[:10]]
            score_range = top_scores.max() - top_scores.min()
            
            # 选择产品
            selected_indices = []
            selected_indices.extend(top_indices_all[:3].tolist())  # Top-3
            
            # 添加中等分数产品（在50-80%分位）
            if len(top_indices_all) > 10:
                mid_start = int(len(top_indices_all) * 0.1)
                mid_end = int(len(top_indices_all) * 0.3)
                mid_candidates = top_indices_all[mid_start:mid_end]
                if len(mid_candidates) > 0:
                    # 随机选择2个中等产品
                    np.random.seed(42)
                    n_mid = min(2, len(mid_candidates))
                    mid_selected = np.random.choice(mid_candidates, n_mid, replace=False)
                    selected_indices.extend(mid_selected.tolist())
            
            top_indices = selected_indices[:top_k]
        else:
            # 原始策略：只选Top-K
            top_indices = np.argsort(scores)[::-1][:top_k].tolist()
        
        results: List[Dict] = []
        for rank, idx in enumerate(top_indices):
            original_product_id = int(self.product_encoder.inverse_transform([idx])[0])
            product_row = (
                self.raw_product_df[self.raw_product_df["product_id"] == original_product_id]
                .copy()
                .iloc[0]
            )
            fee_purchase = product_row.get("purchase_fee_rate", np.nan)
            fee_redemption = product_row.get("redemption_fee_rate", np.nan)
            historical_return = product_row.get("historical_return", np.nan)
            tag_labels = extract_highlight_tags(product_row)
            
            result_item = {
                "rank": rank + 1,
                "product_id": original_product_id,
                "product_name": product_row.get("product_name", f"产品{original_product_id}"),
                "issuer_type": product_row.get("issuer_type", "未知"),
                "product_type": product_row.get("product_type", "未知"),
                "risk_level_raw": product_row.get("risk_level", np.nan),
                "expected_return": product_row.get("expected_return", np.nan),
                "term": product_row.get("term", "未知"),
                "min_investment": product_row.get("min_investment", np.nan),
                "redemption_time": product_row.get("redemption_time", "未知"),
                "purchase_fee_rate": fee_purchase,
                "redemption_fee_rate": fee_redemption,
                "historical_return": historical_return,
                "highlight_tags": tag_labels,
                "score": float(scores[idx]),
                "description": product_row.get("description", ""),
            }
            
            # 💡 添加可解释性数据（用于LLM分析）
            if return_explanation and intermediate_data is not None:
                result_item["explanation"] = self._build_explanation_data(
                    intermediate_data, idx, rank
                )
            
            results.append(result_item)
        
        return results
    
    def _build_explanation_data(self, intermediate: Dict, product_idx: int, rank: int) -> Dict:
        """
        🆕 构建推荐可解释性数据（供LLM详细解释）
        
        Args:
            intermediate: 模型中间结果
            product_idx: 产品索引
            rank: 推荐排名
            
        Returns:
            可解释性数据字典（包含注意力信息和用户位置）
        """
        explanation = {
            "model_internals": {
                # 用户嵌入（新用户的表示）
                "user_embedding": intermediate.get("batch_user_embedding", [[]])[0].tolist() if "batch_user_embedding" in intermediate else None,
                
                # 用户各层Hidden States（用于描述用户位置）
                "user_H1": intermediate.get("batch_user_H1", [[]])[0].tolist() if "batch_user_H1" in intermediate else None,
                "user_H3": intermediate.get("batch_user_H3", [[]])[0].tolist() if "batch_user_H3" in intermediate else None,
                
                # 产品嵌入
                "item_embedding": intermediate.get("batch_item_embedding", [[]])[product_idx].tolist() if "batch_item_embedding" in intermediate else None,
                
                # 用户-产品相似度
                "user_item_similarity": float(intermediate.get("user_item_similarity", [0])[product_idx]) if "user_item_similarity" in intermediate else None,
                
                # 最终预测分数
                "prediction": float(intermediate.get("predictions", [0])[product_idx]) if "predictions" in intermediate else None,
            },
            
            # 🆕 用户注意力信息（与您相似的用户）
            "similar_users": self._get_similar_users_info(intermediate),
            
            # 🆕 用户位置描述数据
            "user_position": self._analyze_user_position(intermediate),
            
            # 提示LLM使用的解释字段
            "interpretation_hints": {
                "embedding_similarity": "用户嵌入与产品嵌入的相似度",
                "score_explanation": f"模型预测评分（0-5分制）",
                "similar_users_explanation": "与您投资偏好相似的用户案例",
                "user_position_explanation": "您在用户群体中的特征定位",
            }
        }
        
        return explanation
    
    def _get_similar_users_info(self, intermediate: Dict) -> List[Dict]:
        """
        🆕 获取与新用户最相似的历史用户信息
        
        策略：基于用户嵌入计算相似度（不依赖图注意力）
        
        Returns:
            相似用户列表（包含关键features）
        """
        # 方案：基于嵌入向量相似度（不是图注意力）
        if "batch_user_embedding" not in intermediate:
            return []
        
        # 获取新用户的嵌入
        new_user_embedding = np.array(intermediate["batch_user_embedding"][0])  # [kf]
        
        # 计算与所有历史用户的相似度
        # 使用用户H3作为历史用户表示（更稳定）
        all_user_embeddings = intermediate.get("user_H3", None)
        if all_user_embeddings is None:
            return []
        
        # 计算余弦相似度
        from sklearn.metrics.pairwise import cosine_similarity
        new_user_2d = new_user_embedding.reshape(1, -1)
        all_users_2d = np.array(all_user_embeddings)
        similarities = cosine_similarity(new_user_2d, all_users_2d)[0]
        
        # 获取top-3最相似用户
        top_k = min(3, len(similarities))
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        similar_users = []
        for i, user_idx in enumerate(top_indices):
            similarity_score = float(similarities[user_idx])
            
            # 获取该用户的原始ID和信息
            try:
                original_user_id = int(self.user_encoder.inverse_transform([user_idx])[0])
                user_row = self.raw_user_df[self.raw_user_df["user_id"] == original_user_id].iloc[0]
                
                # 提取关键特征
                similar_users.append({
                    "attention_weight": similarity_score,  # 使用相似度替代注意力
                    "age": user_row.get("age", "未知"),
                    "income": user_row.get("income", "未知"),
                    "risk_tolerance": user_row.get("risk_tolerance", "未知"),
                    "risk_tolerance_level": user_row.get("risk_tolerance_level", "未知"),
                    "investment_goal": user_row.get("investment_goal", "未知"),
                    "investment_experience_years": user_row.get("investment_experience_years", "未知"),
                })
            except Exception as e:
                continue
        
        return similar_users
    
    def _analyze_user_position(self, intermediate: Dict) -> Dict:
        """
        🆕 分析用户在嵌入空间中的位置（用于描述用户画像）
        
        Returns:
            用户位置分析数据
        """
        if "batch_user_embedding" not in intermediate:
            return {}
        
        user_embedding = np.array(intermediate["batch_user_embedding"][0])
        
        # 计算与所有历史用户的相似度分布
        all_user_embeddings = intermediate.get("user_H3", None)  # 使用H3或最终嵌入
        if all_user_embeddings is None:
            return {}
        
        # 计算余弦相似度
        from sklearn.metrics.pairwise import cosine_similarity
        user_emb_2d = user_embedding.reshape(1, -1)
        all_emb_2d = np.array(all_user_embeddings)
        similarities = cosine_similarity(user_emb_2d, all_emb_2d)[0]
        
        # 统计特征
        position_analysis = {
            "mean_similarity": float(np.mean(similarities)),
            "std_similarity": float(np.std(similarities)),
            "percentile": float(np.percentile(similarities, 50)),  # 中位数
            "cluster_summary": self._summarize_user_cluster(user_embedding, similarities),
        }
        
        return position_analysis
    
    def _summarize_user_cluster(self, user_embedding: np.ndarray, similarities: np.ndarray) -> str:
        """
        根据嵌入向量和相似度分布，生成用户群体特征总结
        
        Returns:
            用户特征总结字符串
        """
        # 找到最相似的20%用户
        top_20_percent = int(len(similarities) * 0.2)
        similar_user_indices = np.argsort(similarities)[::-1][:top_20_percent]
        
        # 分析这些相似用户的共同特征
        try:
            similar_users_df = self.raw_user_df.iloc[similar_user_indices]
            
            # 统计主要特征
            summary_parts = []
            
            # 风险偏好
            if "risk_tolerance_level" in similar_users_df.columns:
                risk_mode = similar_users_df["risk_tolerance_level"].mode()
                if not risk_mode.empty:
                    summary_parts.append(f"风险偏好倾向：{risk_mode.iloc[0]}")
            
            # 投资目标
            if "investment_goal" in similar_users_df.columns:
                goal_mode = similar_users_df["investment_goal"].mode()
                if not goal_mode.empty:
                    summary_parts.append(f"投资目标：{goal_mode.iloc[0]}")
            
            # 年龄范围
            if "age" in similar_users_df.columns:
                age_mean = similar_users_df["age"].mean()
                if not np.isnan(age_mean):
                    summary_parts.append(f"平均年龄：{age_mean:.0f}岁")
            
            # 收入范围
            if "income" in similar_users_df.columns:
                income_mean = similar_users_df["income"].mean()
                if not np.isnan(income_mean):
                    summary_parts.append(f"平均年收入：{income_mean/10000:.1f}万元")
            
            return "；".join(summary_parts) if summary_parts else "用户群体特征分析中"
        except:
            return "用户群体特征分析中"
    
    def _build_llm_explanation_context(self, products: List[Dict]) -> str:
        """
        🆕 为LLM构建可解释性上下文（用于生成详细解释）
        
        Args:
            products: 推荐产品列表（包含explanation字段）
            
        Returns:
            格式化的解释上下文字符串
        """
        context_parts = ["<EXPLANATION_DATA>"]
        
        # 检查是否有解释数据
        if not products or "explanation" not in products[0]:
            context_parts.append("（模型内部数据未启用）")
            context_parts.append("</EXPLANATION_DATA>")
            return "\n".join(context_parts)
        
        # 1. 相似用户信息
        similar_users = products[0]["explanation"].get("similar_users", [])
        if similar_users:
            context_parts.append("\n【与您相似的用户画像】")
            for i, user in enumerate(similar_users[:3], 1):
                context_parts.append(
                    f"{i}. 注意力权重{user['attention_weight']:.3f} - "
                    f"年龄{user['age']}岁，年收入{user['income']}，"
                    f"风险偏好{user['risk_tolerance_level']}，"
                    f"投资目标{user['investment_goal']}"
                )
        
        # 2. 用户位置分析
        user_position = products[0]["explanation"].get("user_position", {})
        if user_position:
            context_parts.append("\n【您在用户群体中的位置】")
            context_parts.append(f"群体相似度均值: {user_position.get('mean_similarity', 0):.3f}")
            context_parts.append(f"群体特征: {user_position.get('cluster_summary', '分析中')}")
        
        # 3. 推荐产品的模型内部数据（简化版）
        context_parts.append("\n【模型评分详情】")
        for item in products[:3]:  # 只显示前3个
            exp = item.get("explanation", {}).get("model_internals", {})
            context_parts.append(
                f"- {item['product_name']}: "
                f"预测评分{exp.get('prediction', 0):.2f}, "
                f"匹配度{exp.get('user_item_similarity', 0):.3f}"
            )
        
        context_parts.append("</EXPLANATION_DATA>")
        return "\n".join(context_parts)


recommendation_engine = RecommendationEngine()


def convert_to_json_serializable(obj):
    """
    将numpy类型转换为JSON可序列化类型
    """
    if isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    else:
        return obj


def classify_intent(message: str) -> Dict:
    """调用 LLM 判断用户意图，识别是否需要触发产品推荐。"""
    classify_system = (
        "你是对话场景识别助手，仅需要输出 JSON，不要添加额外文本。"
        "字段说明：action 取值 'recommend_product' 或 'general', "
        "reason 为中文字符串，confidence 为 0-1 数值。"
    )
    classify_prompt = (
        "请分析用户的问题是否需要触发理财产品推荐。\n"
        "仅当用户明确寻求、询问、希望获取理财产品推荐或配置建议时，"
        "将 action 设为 'recommend_product'。否则使用 'general'。\n"
        "返回格式示例：{\"action\":\"recommend_product\",\"reason\":\"...\",\"confidence\":0.85}"
    )
    resp = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": classify_system},
            {"role": "user", "content": classify_prompt + "\n\n用户消息：" + message},
        ],
        temperature=0,
        stream=False,
    )
    content = resp.choices[0].message.content.strip()
    try:
        parsed = json.loads(content)
        if parsed.get("action") in {"recommend_product", "general"}:
            return parsed
    except json.JSONDecodeError:
        pass
    return {"action": "general", "reason": "未能解析分类结果", "confidence": 0.0}


def build_user_summary(user_info: Dict) -> str:
    """将问卷信息压缩为文本，辅助生成回复。"""
    if not user_info:
        return "用户未提供额外问卷信息。"

    fields = {
        "年龄": user_info.get("age"),
        "风险承受力": user_info.get("risk_tolerance") or user_info.get("risk_tolerance_level"),
        "投资目标": user_info.get("investment_goal"),
        "投资偏好": user_info.get("investment_preference_type"),
        "年收入": user_info.get("income"),
        "可投资资产": user_info.get("investable_assets"),
        "投资经验年数": user_info.get("investment_experience_years"),
    }
    summary_parts = []
    for label, value in fields.items():
        if value not in (None, "", "未提供"):
            summary_parts.append(f"{label}：{value}")
    return "；".join(summary_parts) if summary_parts else "用户未提供可用的画像字段。"


def format_currency(value: Optional[float]) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "未知"
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if value >= 1e8:
        return f"{value / 1e8:.2f}亿元"
    if value >= 1e4:
        return f"{value / 1e4:.2f}万元"
    return f"{value:.2f}元"


def format_percentage(value: Optional[float]) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "未知"
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return str(value)


def build_recommendation_table(products: List[Dict]) -> str:
    headers = [
        "排名",
        "产品名称",
        "预期收益",
        "风险等级",
        "投资期限",
        "赎回规则",
        "费用情况",
        "历史表现",
        "产品亮点标签",
        "匹配分数",
    ]
    header_line = "|" + "|".join(headers) + "|"
    separator_line = "|" + "|".join([":---:"] * len(headers)) + "|"
    rows = [header_line, separator_line]
    for item in products:
        risk_display = format_risk_level(item.get("risk_level_raw"))
        fee_display = format_fee(item.get("purchase_fee_rate"), item.get("redemption_fee_rate"))
        history_display = format_percentage(item.get("historical_return"))
        tags_display = "、".join(item.get("highlight_tags") or []) or "暂无"
        rows.append(
            "|"
            + "|".join(
                [
                    str(item["rank"]),
                    str(item["product_name"]),
                    format_percentage(item["expected_return"]),
                    risk_display,
                    format_term(item.get("term")),
                    format_redemption(item.get("redemption_time")),
                    fee_display,
                    history_display,
                    tags_display,
                    f"{item['score']:.4f}",
                ]
            )
            + "|"
        )
    return "\n".join(rows)


def format_term(term: Optional[str]) -> str:
    mapping = {"short": "短期", "medium": "中期", "long": "长期"}
    if term in mapping:
        return mapping[term]
    return term or "未知"


def format_redemption(redemption: Optional[str]) -> str:
    if not redemption or redemption == "未知":
        return "未知"
    return redemption


def format_risk_level(value: Optional[float]) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "未知"
    try:
        val = float(value)
    except (TypeError, ValueError):
        return str(value)
    if val < 0.2:
        return "R1（低风险）"
    if val < 0.4:
        return "R2（较低风险）"
    if val < 0.6:
        return "R3（中等风险）"
    if val < 0.8:
        return "R4（较高风险）"
    return "R5（高风险）"


def format_fee(purchase: Optional[float], redemption: Optional[float]) -> str:
    purchase_str = format_percentage(purchase)
    redemption_str = format_percentage(redemption)
    return f"申购{purchase_str} / 赎回{redemption_str}"


def build_detailed_explanation(product: Dict, user_info: Dict) -> str:
    """
    🆕 构建产品推荐的详细解释（用于"详细解释"按钮）
    
    Args:
        product: 产品信息（包含explanation字段）
        user_info: 用户信息
        
    Returns:
        详细解释的Markdown文本
    """
    explanation = product.get("explanation", {})
    
    parts = []
    parts.append(f"## {product['product_name']} - 推荐详细解释\n")
    
    # 1. 推荐理由（基于相似用户）
    parts.append("### 一、推荐理由\n")
    similar_users = explanation.get("similar_users", [])
    if similar_users:
        parts.append("**与您投资偏好相似的用户案例：**\n")
        for i, user in enumerate(similar_users, 1):
            parts.append(
                f"{i}. **相似度 {user['attention_weight']*100:.1f}%**\n"
                f"   - 基本信息：{user['age']}岁，年收入 {format_currency(user.get('income'))}  \n"
                f"   - 风险偏好：{user.get('risk_tolerance_level', '未知')}  \n"
                f"   - 投资目标：{user.get('investment_goal', '未知')}  \n"
                f"   - 投资经验：{user.get('investment_experience_years', '未知')}年  \n"
            )
        parts.append("\n这些用户与您的投资偏好高度相似，他们的选择为本次推荐提供了参考依据。\n")
    else:
        parts.append("模型基于您的特征直接匹配产品，未使用相似用户参考。\n")
    
    # 2. 您的用户画像定位
    parts.append("### 二、您在用户群体中的定位\n")
    user_position = explanation.get("user_position", {})
    if user_position:
        cluster_summary = user_position.get("cluster_summary", "")
        mean_sim = user_position.get("mean_similarity", 0)
        
        parts.append(f"**群体特征分析：** {cluster_summary}\n")
        parts.append(f"**相似度评估：** 您与历史用户的平均相似度为 {mean_sim:.2%}\n")
        
        # 根据相似度给出定位描述
        if mean_sim > 0.7:
            position_desc = "您的投资偏好在用户群体中较为常见，有丰富的历史数据支撑推荐。"
        elif mean_sim > 0.4:
            position_desc = "您的投资偏好具有一定独特性，推荐结合了多种用户群体的偏好。"
        else:
            position_desc = "您的投资偏好较为独特，推荐主要基于产品特征匹配。"
        
        parts.append(f"\n**定位说明：** {position_desc}\n")
    else:
        parts.append("用户画像定位分析中...\n")
    
    # 3. 模型评分解读
    parts.append("### 三、模型评分解读\n")
    internals = explanation.get("model_internals", {})
    prediction = internals.get("prediction", 0)
    similarity = internals.get("user_item_similarity", 0)
    
    parts.append(f"- **预测评分：** {prediction:.2f}/5.0\n")
    parts.append(f"- **匹配度：** {similarity:.3f}\n")
    parts.append(f"- **产品特征：** {product.get('product_type', '未知')}，"
                 f"风险等级 {format_risk_level(product.get('risk_level_raw'))}\n")
    parts.append(f"- **预期收益：** {format_percentage(product.get('expected_return'))}\n")
    
    parts.append("\n---\n")
    parts.append("**注：** 以上解释基于深度学习模型的内部计算，仅供参考。投资决策请综合考虑市场环境、个人情况等多方面因素。")
    
    return "\n".join(parts)


def extract_highlight_tags(product_row: pd.Series, limit: int = 4) -> List[str]:
    labels: List[str] = []
    prefix_groups: Sequence[str] = ("category_", "market_", "industry_", "tag_")
    for prefix in prefix_groups:
        cols = [col for col in product_row.index if col.startswith(prefix)]
        for col in cols:
            try:
                value = product_row[col]
            except KeyError:
                continue
            if value is None or (isinstance(value, float) and np.isnan(value)):
                continue
            if value <= 0:
                continue
            label = col[len(prefix) :].replace("_", " ").strip()
            if label:
                labels.append(label)
            if len(labels) >= limit:
                return labels
    return labels[:limit]


# ============= 认证装饰器 =============
def login_required(f):
    """需要登录的装饰器"""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not DB_ENABLED:
            return f(*args, **kwargs)  # 数据库未启用，跳过认证
        
        if 'user_id' not in session:
            return jsonify({"error": "未登录", "require_login": True}), 401
        
        return f(*args, **kwargs)
    return decorated_function


# ============= 页面路由 =============
@app.route("/")
def home():
    return render_template("home.html")


@app.route("/chat")
def chat():
    return render_template("index.html")


@app.route("/profile")
def profile():
    return render_template("profile.html")


# ============= 认证API =============
@app.route("/api/auth/register", methods=["POST"])
def register():
    """用户注册API"""
    if not DB_ENABLED:
        return jsonify({"error": "数据库未配置"}), 503
    
    try:
        data = request.get_json()
        username = data.get("username", "").strip()
        email = data.get("email", "").strip()
        password = data.get("password", "").strip()
        
        # 验证输入
        if not username or len(username) < 3:
            return jsonify({"error": "用户名至少3个字符"}), 400
        if not email or '@' not in email:
            return jsonify({"error": "邮箱格式不正确"}), 400
        if not password or len(password) < 6:
            return jsonify({"error": "密码至少6个字符"}), 400
        
        # 注册用户
        result = user_auth.register(username, email, password)
        
        if result['success']:
            # 自动登录
            user_id = result['user_id']
            session['user_id'] = user_id
            session['username'] = username
            session.permanent = True
            
            return jsonify({
                "success": True,
                "user": {"id": user_id, "username": username, "email": email}
            })
        else:
            return jsonify({"error": result['error']}), 400
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/auth/login", methods=["POST"])
def login():
    """用户登录API"""
    if not DB_ENABLED:
        return jsonify({"error": "数据库未配置"}), 503
    
    try:
        data = request.get_json()
        username = data.get("username", "").strip()
        password = data.get("password", "").strip()
        
        if not username or not password:
            return jsonify({"error": "用户名和密码不能为空"}), 400
        
        # 验证登录
        result = user_auth.login(username, password)
        
        if result['success']:
            user = result['user']
            session['user_id'] = user['id']
            session['username'] = user['username']
            session.permanent = True
            
            return jsonify({
                "success": True,
                "user": user
            })
        else:
            return jsonify({"error": result['error']}), 401
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/auth/logout", methods=["POST"])
def logout():
    """用户登出API"""
    session.clear()
    return jsonify({"success": True})


@app.route("/api/auth/me", methods=["GET"])
def get_current_user():
    """获取当前登录用户信息"""
    if 'user_id' not in session:
        return jsonify({"logged_in": False})
    
    return jsonify({
        "logged_in": True,
        "user": {
            "id": session.get('user_id'),
            "username": session.get('username')
        }
    })


# ============= 用户信息API =============
@app.route("/api/profile", methods=["GET"])
@login_required
def get_profile():
    """获取用户问卷信息"""
    if not DB_ENABLED:
        return jsonify({"error": "数据库未配置"}), 503
    
    try:
        user_id = session['user_id']
        profile = user_profile.get_profile(user_id)
        
        if profile:
            # 移除ID字段
            profile.pop('id', None)
            profile.pop('user_id', None)
            return jsonify({"success": True, "profile": profile})
        else:
            return jsonify({"success": True, "profile": None})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/profile", methods=["POST"])
@login_required
def save_profile():
    """保存用户问卷信息"""
    if not DB_ENABLED:
        return jsonify({"error": "数据库未配置"}), 503
    
    try:
        user_id = session['user_id']
        profile_data = request.get_json()
        
        # 保存到数据库
        result = user_profile.save_profile(user_id, profile_data)
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============= AI对话API（需要登录）=============


@app.route("/api/explain", methods=["POST"])
@login_required
def get_detailed_explanation():
    """
    🆕 获取推荐的详细解释（点击"详细解释"按钮时调用）
    """
    try:
        data = request.get_json(silent=True) or {}
        user_info = data.get("userInfo", {})
        product_info = data.get("productInfo", {})  # 要解释的产品信息
        
        # 重新生成推荐以获取explanation数据
        top_products = recommendation_engine.recommend(
            user_info, top_k=5, return_explanation=True, diversify=True
        )
        
        # 查找指定产品的解释数据
        target_product = None
        for p in top_products:
            if p.get("product_id") == product_info.get("product_id"):
                target_product = p
                break
        
        if not target_product or "explanation" not in target_product:
            return jsonify({"error": "未找到该产品的解释数据"}), 404
        
        # 构建详细解释
        detailed_explanation = build_detailed_explanation(
            target_product, user_info
        )
        
        return jsonify({"explanation": detailed_explanation})
    
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/chat", methods=["POST"])
@login_required
def chat_completion():
    try:
        data = request.get_json(silent=True) or {}
        user_content = (data.get("message") or "").strip()
        system_prompt = (data.get("system") or "You are a helpful assistant.").strip()
        temperature = float(data.get("temperature") or 0.7)
        if not user_content:
            return jsonify({"error": "message 不能为空"}), 400

        user_info = data.get("userInfo", {})
        intent = classify_intent(user_content)

        default_system = f"""你是CashWise专业理财顾问。请根据用户的具体问题类型，智能选择合适的回答内容和格式：

问卷概要：{build_user_summary(user_info)}

当系统已经提供 <MODEL_RECOMMENDATION> 和 <EXPLANATION_DATA> 标签时：
- 必须复述推荐表格，并结合用户画像和相似用户案例提炼关键理由
- 给出配置建议与风险提示
- 🆕 在回答末尾提示："如需了解详细推荐理由和您的投资画像分析，可点击产品卡片的【详细解释】按钮"

**回答策略**：
1. **产品推荐类问题**：提供产品详情表格 + 基于相似用户的推荐理由 + 简要风险提示
2. **咨询解答类问题**：直接回答问题，必要时提供相关建议
3. **风险评估类问题**：重点说明风险点和注意事项
4. **市场分析类问题**：提供专业分析和趋势判断

**产品推荐格式**（仅在用户明确需要产品推荐时使用）：

## 推荐产品

| 产品名称 | 预期收益 | 风险等级 | 投资期限 | 赎回规则 | 费用情况 | 历史表现 | 产品亮点标签 | 匹配分数 |
|---------|----------|----------|----------|----------|----------|----------|--------------|----------|
| 【产品名称】 | 【X%-X%（非承诺）】 | 【RX（XX型）】 | 【短期/中期/长期】 | 【赎回规则】 | 【申购X% / 赎回X%】 | 【历史收益】 | 【亮点标签】 | 【模型分数】 |

**推荐理由**：
🆕 根据 <EXPLANATION_DATA> 中的相似用户信息和用户位置，生成个性化推荐理由。例如：
- "与您相似的用户（年龄XX岁，风险偏好XX）也偏好此类产品"
- "您在用户群体中的定位是：【群体特征总结】"

**投资建议**：
- 建议配置比例：【根据产品评分分布给出建议】
- 持有策略：【操作建议】

**风险提示**：
业绩比较基准不等于实际收益，投资有风险，请根据自身情况谨慎决策。

🆕 **查看详细解释**：点击产品卡片的【详细解释】按钮，查看完整的推荐依据、相似用户案例和您的投资画像分析。

**重要约束**：
- 语言简洁专业，避免过度格式化
- 根据问题针对性回答，不要机械套用模板
- 禁用"保本保息""无风险""稳赚"等违规表述
- 风险等级标注"（XX型）"，业绩比较基准标注"（非承诺）"
- 回答要有针对性和实用性
- 🆕 充分利用 <EXPLANATION_DATA> 中的相似用户和用户位置信息"""

        final_system = (
            system_prompt
            if system_prompt and system_prompt != "You are a helpful assistant."
            else default_system
        )

        if intent.get("action") == "recommend_product":
            try:
                # 🔍 启用可解释性（用于LLM分析）
                # 🆕 top_k=5，启用多样化推荐（包含非满分产品）
                top_products = recommendation_engine.recommend(
                    user_info, top_k=5, return_explanation=True, diversify=True
                )
            except ValueError as err:
                return jsonify({"error": str(err)}), 400

            recommendation_table = build_recommendation_table(top_products)
            explanation = []
            for item in top_products:
                highlight = []
                risk_text = format_risk_level(item.get("risk_level_raw"))
                if risk_text != "未知":
                    highlight.append(f"风险等级{risk_text}")
                if not np.isnan(item["expected_return"]):
                    highlight.append(f"预期收益约{format_percentage(item['expected_return'])}")
                term_text = format_term(item.get("term"))
                if term_text != "未知":
                    highlight.append(f"适合{term_text}持有")
                if item.get("highlight_tags"):
                    highlight.append("亮点：" + "、".join(item["highlight_tags"]))
                
                # 🆕 添加模型评分说明
                score_desc = f"模型评分{item['score']:.2f}/5.0"
                explanation.append(f"- {item['product_name']}：{';'.join(highlight) or '模型匹配度高'} ({score_desc})")

            # 🆕 构建可解释性上下文（用于LLM生成详细解释）
            explanation_context = recommendation_engine._build_llm_explanation_context(top_products)
            
            model_summary = (
                "<MODEL_RECOMMENDATION>\n"
                f"{recommendation_table}\n\n"
                "推荐要点：\n"
                "\n".join(explanation)
                + "\n\n"
                + explanation_context
                + "\n</MODEL_RECOMMENDATION>"
            )

            resp = client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=[
                    {"role": "system", "content": final_system},
                    {"role": "assistant", "content": model_summary},
                    {"role": "user", "content": user_content},
                ],
                temperature=temperature,
                stream=False,
            )
            content = resp.choices[0].message.content
            
            # 🆕 返回推荐产品列表（用于前端添加详细解释按钮）
            # 转换numpy类型为JSON可序列化类型
            serializable_products = convert_to_json_serializable(top_products)
            
            return jsonify({
                "content": content,
                "recommendations": serializable_products  # 包含explanation数据
            })

        resp = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": final_system},
                {"role": "user", "content": user_content},
            ],
            temperature=temperature,
            stream=False,
        )
        content = resp.choices[0].message.content
        return jsonify({
            "content": content,
            "recommendations": None  # 非推荐消息
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    # 对外可访问：host=0.0.0.0；如需自定义端口，可设置 PORT 环境变量
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
