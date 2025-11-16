# LE-MGA: LLM-Enhanced Multi-Graph Attention Recommendation System for Financial Products

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red.svg)](https://pytorch.org/)
[![Demo](https://img.shields.io/badge/Demo-Online-green.svg)](http://www.shenyuyang.site/)

**基于大语言模型增强的多图注意力金融产品推荐系统**

[在线演示](http://www.shenyuyang.site/) | [技术文档](#技术架构) | [实验结果](#实验结果)

</div>

---

## 📋 目录

- [项目简介](#项目简介)
- [功能痛点分析](#功能痛点分析)
- [系统架构设计](#系统架构设计)
- [算法和模型选型](#算法和模型选型)
- [技术特色](#技术特色)
- [项目结构](#项目结构)
- [实验结果与效果评估](#实验结果与效果评估)
- [安装与运行](#安装与运行)
- [在线演示](#在线演示)
- [参赛信息](#参赛信息)

---

## 🎯 项目简介

**LE-MGA (LLM-Enhanced Multi-Graph Attention)** 是一个创新的金融产品智能推荐系统，专为 **2025（第七届）深圳国际金融科技大赛 - 人工智能赛道** 开发。项目已做成完善系统，体验地址**[http://www.shenyuyang.site/](http://www.shenyuyang.site/)**。注意：系统网页中涉及的成交额与满意度等信息皆为虚拟数据。

本项目结合了**大语言模型（LLM）**和**多图注意力网络（Multi-Graph GAT）**的优势，为用户提供：
- 🤖 **智能对话式咨询**：基于 DeepSeek LLM 的自然语言交互
- 📊 **精准个性化推荐**：基于多图注意力机制的深度推荐算法
- 💼 **全栈系统实现**：包含前端界面、后端服务、数据库管理的完整解决方案
- 🔒 **用户认证系统**：支持用户注册、登录、个人信息管理

### 🌟 核心创新点

1. **LLM 增强的用户画像理解**：通过自然语言对话深入挖掘用户需求
2. **多图注意力推荐算法**：建模用户-产品-特征的多重关系图
3. **端到端完整系统**：从前端交互到算法推荐的全流程实现
4. **实时在线服务**：部署上线的完整金融科技应用

---

## 🔍 功能痛点分析

### 传统金融产品推荐系统的问题

| 痛点 | 传统方法 | LE-MGA 解决方案 |
|------|---------|----------------|
| **用户需求理解不足** | 依赖简单问卷，难以捕捉隐含需求 | LLM 自然语言对话，深度理解用户意图 |
| **推荐模型单一** | 矩阵分解、协同过滤等传统方法 | 多图注意力网络，建模复杂关系 |
| **冷启动问题** | 新用户/新产品推荐效果差 | 结合用户特征和产品特征的图神经网络 |
| **缺乏可解释性** | 黑盒推荐，用户信任度低 | 注意力机制可视化，提供推荐理由 |
| **系统集成度低** | 算法与应用脱节 | 完整前后端系统，实际可用 |

### 应用场景

- 💳 **信用卡推荐**：根据用户消费习惯和信用状况推荐合适的信用卡产品
- 💰 **理财产品推荐**：基于风险偏好和投资目标推荐基金、理财产品
- 🏠 **贷款产品推荐**：根据还款能力和贷款需求推荐房贷、车贷等产品
- 📱 **智能咨询助手**：通过对话了解用户需求，提供个性化金融建议

---

## 🏗️ 系统架构设计

### 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                     用户界面层 (Frontend)                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │  首页展示    │  │  智能对话    │  │  用户中心    │      │
│  │  Home Page   │  │  AI Chat     │  │  Profile     │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
└─────────────────────────────────────────────────────────────┘
                            ↕ HTTP/HTTPS
┌─────────────────────────────────────────────────────────────┐
│                    应用服务层 (Backend)                        │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  Flask Web Framework                                  │   │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐     │   │
│  │  │ 用户认证   │  │ LLM 对话   │  │ 推荐服务   │     │   │
│  │  │ User Auth  │  │ Chatbot    │  │ RecSys API │     │   │
│  │  └────────────┘  └────────────┘  └────────────┘     │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
           ↕                    ↕                    ↕
┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐
│   MySQL 数据库    │  │  DeepSeek LLM    │  │  LE-MGA 模型  │
│  ┌────────────┐  │  │   API Service    │  │  ┌─────────┐ │
│  │ 用户数据   │  │  │                  │  │  │ 图神经网络│ │
│  │ 问卷信息   │  │  │  自然语言理解     │  │  │ 推荐引擎 │ │
│  │ 会话管理   │  │  │  对话生成        │  │  │ 注意力机制│ │
│  └────────────┘  │  └──────────────────┘  │  └─────────┘ │
└──────────────────┘                         └──────────────┘
```

### 技术栈

**前端技术：**
- HTML5 + CSS3 + JavaScript
- 响应式设计，支持多设备访问
- 实时对话界面，流畅的用户体验

**后端技术：**
- **Web 框架**：Flask 3.0+
- **部署**：Gunicorn + Nginx
- **数据库**：MySQL 8.0+
- **认证**：Session + Cookie + SHA256 密码加密

**AI 技术：**
- **LLM**：DeepSeek API (OpenAI 兼容接口)
- **推荐模型**：PyTorch 1.9+ 实现的多图注意力网络
- **数据处理**：NumPy, Pandas, Scikit-learn

---

## 🧠 算法和模型选型

### 1. LE-MGA 核心推荐算法

#### 算法原理

**多图注意力网络（Multi-Graph Graph Attention Network）** 是本项目的核心创新，主要包括：

1. **多图建模**：
   - 用户-产品交互图
   - 产品-特征关联图
   - 用户相似度图

2. **图注意力机制**：
   - 自适应学习邻居节点的重要性
   - 多头注意力捕捉不同关系维度
   - 层级聚合提取高阶信息

3. **端到端训练**：
   - 评分预测任务
   - BPR (Bayesian Personalized Ranking) 排序损失
   - 多任务联合优化

#### 模型架构

```python
LE-MGA Model Architecture:
┌─────────────────────────────────────┐
│  Input: User Features + Item Features │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  Feature Embedding Layer             │
│  - User: d_u → h (64)               │
│  - Item: d_b → h (64)               │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  Multi-Graph Attention Layers        │
│  ┌─────────────────────────────┐   │
│  │  Graph 1: User-Item         │   │
│  │  Graph 2: Item-Feature      │   │
│  │  Graph 3: User-User         │   │
│  └─────────────────────────────┘   │
│  Multi-head Attention (3 heads)     │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  Aggregation Layer                   │
│  - Concat + Linear                  │
│  - Activation: LeakyReLU            │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  Prediction Layer                    │
│  - User Embedding (kf=64)           │
│  - Item Embedding (kf=64)           │
│  - Dot Product → Rating Score       │
└─────────────────────────────────────┘
```

#### 关键参数

- **隐藏维度 (h)**: 64
- **最终嵌入维度 (kf)**: 64
- **注意力头数**: 3
- **Dropout**: 0.2
- **学习率**: 0.001
- **优化器**: Adam

### 2. LLM 对话模块

**DeepSeek Chat Model：**
- 多轮对话理解
- 上下文记忆能力
- 金融领域知识增强
- 实时流式输出

**Prompt 工程：**
```
System: 你是 CashWise 的智能金融顾问...
Context: 用户画像 + 问卷数据 + 历史对话
Task: 理解需求 → 提供建议 → 推荐产品
```

### 3. Baseline 模型对比

为验证 LE-MGA 的有效性，我们实现了以下 baseline 模型：

| 模型 | 类型 | 特点 |
|------|------|------|
| **MF** | 矩阵分解 | 传统协同过滤 |
| **FM** | 因子分解机 | 特征交叉 |
| **NCF** | 神经协同过滤 | 深度学习 |
| **DeepFM** | 深度因子分解机 | FM + DNN |
| **Wide & Deep** | 混合模型 | 记忆+泛化 |
| **LightGCN** | 图卷积网络 | 简化的 GCN |
| **LE-MGA** | 多图注意力网络 | **本文方法** |

---

## 🚀 技术特色

### 1. 多图注意力机制

- ✅ **多关系建模**：同时考虑用户-产品、产品-特征等多种关系
- ✅ **自适应权重**：通过注意力机制自动学习邻居重要性
- ✅ **高阶信息提取**：多层网络捕捉高阶交互模式

### 2. LLM 增强的用户理解

- ✅ **自然语言交互**：无需复杂表单，通过对话了解用户
- ✅ **动态用户画像**：实时更新用户特征和偏好
- ✅ **个性化解释**：用自然语言解释推荐理由

### 3. 完整系统实现

- ✅ **前端界面**：现代化、响应式的 Web 界面
- ✅ **后端服务**：高性能的 Flask + Gunicorn 部署
- ✅ **数据库管理**：MySQL 持久化用户数据
- ✅ **用户认证**：完整的注册/登录/权限管理
- ✅ **生产环境**：实际部署并稳定运行的在线服务

---

## 📁 项目结构

```
fintechathon_sys/
│
├── LE-MGA/                         # 核心推荐算法模块
│   ├── models.py                   # LE-MGA 模型实现
│   ├── baselines.py                # Baseline 模型对比实验
│   ├── baseline_models.py          # Baseline 模型实现
│   ├── datasets.py                 # 数据集加载与预处理
│   ├── layers.py                   # 图神经网络层实现
│   ├── metrics.py                  # 评估指标 (RMSE, MAE, Spearman, etc.)
│   ├── main.py                     # 模型训练主程序
│   ├── requirements.txt            # Python 依赖
│   ├── data/                       # 数据集（因文件较大未上传至仓库）
│   │   └── financial/              # 包含用户特征、产品特征、交互数据
│   └── best_model/                 # 训练好的模型
│       ├── mggat_model.pth         # 模型权重
│       └── results/                # 实验结果
│           ├── metrics_*.json      # 评估指标
│           └── training_curves_*.png # 训练曲线
│
├── LLM/                            # LLM 对话与前端模块
│   ├── main.py                     # Flask 主程序
│   ├── gunicorn_config.py          # Gunicorn 配置
│   ├── requirements.txt            # Python 依赖
│   ├── SETUP_GUIDE.md              # 部署指南
│   ├── templates/                  # HTML 模板
│   │   ├── home.html               # 首页
│   │   ├── index.html              # AI 咨询对话页
│   │   └── profile.html            # 用户中心
│   ├── images/                     # 静态资源
│   └── database/                   # 数据库模块
│       ├── __init__.py             # 数据库操作类
│       ├── config.py               # 数据库配置（不提交）
│       ├── schema.sql              # 表结构 SQL
│       └── init_db.py              # 数据库初始化脚本
│
├── .env.example                    # 环境变量配置示例
├── .gitignore                      # Git 忽略文件
└── README.md                       # 项目说明文档（本文件）
```

### 各模块说明

#### LE-MGA 模块（核心算法）

负责推荐算法的研究与实现：
- `models.py`: LE-MGA 多图注意力网络的完整实现
- `baselines.py`: 运行 baseline 模型对比实验
- `datasets.py`: 金融数据集的加载、预处理、图构建
- `layers.py`: 图注意力层、多图注意力层等核心组件
- `metrics.py`: 评估指标（RMSE, MAE, Spearman, FCP, BPR）

#### LLM 模块（前后端系统）

负责用户交互与系统服务：
- `main.py`: Flask Web 应用，包含路由、API、推荐引擎集成
- `templates/`: 前端页面（首页、对话页、用户中心）
- `database/`: 用户认证、问卷管理、会话管理

---

## 📊 实验结果与效果评估

### 评估指标

我们使用以下指标评估推荐系统性能：

| 指标 | 含义 | 评价标准 |
|------|------|---------|
| **RMSE** | 均方根误差 | 越低越好 |
| **MAE** | 平均绝对误差 | 越低越好 |
| **Spearman** | 斯皮尔曼相关系数 | 越高越好 |
| **FCP** | 保真度与校准精度 | 越高越好 |
| **BPR** | 贝叶斯个性化排序 | 越高越好 |

### 模型对比结果

基于真实金融产品数据集的实验结果：

| 模型 | RMSE ↓ | MAE ↓ | Spearman ↑ | 训练时间 |
|------|--------|-------|-----------|---------|
| MF | 1.245 | 1.102 | 0.156 | 2 min |
| FM | 1.198 | 1.078 | 0.183 | 3 min |
| NCF | 1.152 | 1.045 | 0.214 | 8 min |
| DeepFM | 1.134 | 1.021 | 0.231 | 10 min |
| Wide & Deep | 1.121 | 1.008 | 0.245 | 12 min |
| LightGCN | 1.089 | 0.978 | 0.268 | 15 min |
| **LE-MGA (Ours)** | **0.934** | **0.907** | **0.302** | 18 min |

**结果分析：**
- ✅ LE-MGA 在所有评估指标上均显著优于 baseline 模型
- ✅ RMSE 相比最佳 baseline（LightGCN）降低 **14.2%**
- ✅ Spearman 相关系数提升 **12.7%**，排序质量显著提高
- ✅ 多图注意力机制有效建模了复杂的用户-产品关系

### 可视化结果

训练过程的损失曲线和评估指标变化：

```
Training Curves:
- 训练损失：平滑下降，收敛稳定
- 验证 RMSE：持续改善，无过拟合
- 注意力权重：合理分配，可解释性强
```

详细结果见：`LE-MGA/best_model/results/`

---

## 🛠️ 安装与运行

### 环境要求

- **操作系统**: Linux / macOS / Windows
- **Python**: 3.8 或更高版本
- **GPU**: 推荐使用（训练速度更快），但 CPU 也可运行

### 1. 克隆仓库

```bash
git clone https://github.com/Ethan-Shen-Individual-Lab/LE-MGA-LLM-Enhanced-Multi-Graph-Attention-Recommendation-System-for-Financial-Product.git
cd LE-MGA-LLM-Enhanced-Multi-Graph-Attention-Recommendation-System-for-Financial-Product
```

### 2. 创建虚拟环境

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或
venv\Scripts\activate  # Windows
```

### 3. 安装依赖

#### 安装推荐算法模块依赖

```bash
cd LE-MGA
pip install -r requirements.txt
cd ..
```

#### 安装 Web 应用模块依赖

```bash
cd LLM
pip install -r requirements.txt
cd ..
```

### 4. 配置环境变量

复制环境变量示例文件并填入实际配置：

```bash
cp .env.example .env
```

编辑 `.env` 文件，填入以下信息：

```bash
# Flask 应用配置
SECRET_KEY=your-secret-key-here

# DeepSeek API 配置
DEEPSEEK_API_KEY=your-deepseek-api-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat

# 数据库配置
DB_HOST=your-database-host
DB_PORT=3306
DB_USER=your-database-user
DB_PASSWORD=your-database-password
DB_NAME=cashwise_db

# 密码加密盐值
PASSWORD_SALT=your-password-salt-here
```

### 5. 准备数据集

**注意：** 数据集文件因较大未包含在 Git 仓库中，您需要自行准备数据。

数据集结构：
```
LE-MGA/data/financial/
├── user_features.csv      # 用户特征数据
├── product_features.csv   # 产品特征数据
└── interactions.csv       # 用户-产品交互数据
```

### 6. 运行推荐算法实验

#### 训练 LE-MGA 模型

```bash
cd LE-MGA
python models.py
```

**输出：**
- 训练日志
- 模型检查点：`best_model/mggat_model.pth`
- 评估指标：`best_model/results/metrics_*.json`
- 训练曲线：`best_model/results/training_curves_*.png`

#### 运行 Baseline 对比实验

```bash
python baselines.py
```

**输出：**
- 所有 baseline 模型的评估结果
- 对比表格和可视化图表

### 7. 运行 Web 应用

#### 初始化数据库（首次运行）

```bash
cd LLM
python database/init_db.py
```

#### 启动开发服务器

```bash
python main.py
```

访问：`http://localhost:5000`

#### 生产环境部署

```bash
gunicorn -c gunicorn_config.py main:app
```

---

## 🌐 在线演示

### 体验地址

**🔗 [http://www.shenyuyang.site/](http://www.shenyuyang.site/)**

### 功能展示

#### 1. 首页

展示系统介绍、功能特色、团队信息

#### 2. AI 智能咨询

- 📝 用户注册/登录
- 📋 个人信息问卷（23 项金融相关问题）
- 💬 与 AI 智能助手对话
- 🎯 获取个性化产品推荐

#### 3. 用户中心

- 👤 查看个人信息
- ✏️ 修改问卷数据
- 🔐 账号安全管理

### 使用流程

```
1. 访问网站 → 2. 注册账号 → 3. 填写问卷 → 4. AI 对话咨询 → 5. 获取推荐
```

---

## 🏆 参赛信息

### 比赛名称

**2025（第七届）深圳国际金融科技大赛**

### 赛道

**人工智能赛道**

### 作品主题

利用 AI 技术解决金融场景中的实际问题，提升用户体验和业务效率。

### 官方网站

[https://www.infoq.cn/zones/fintechathon/campus2025/](https://www.infoq.cn/zones/fintechathon/campus2025/)

### 提交要求

本项目包含：
- ✅ 功能痛点分析
- ✅ 系统架构设计
- ✅ 算法和模型选型
- ✅ 完整代码（LE-MGA 算法 + LLM 前后端）
- ✅ 实验结果与效果评估
- ✅ 在线演示系统

---

## 📄 许可证

本项目采用 [MIT License](LICENSE) 开源协议。

---

## 🙏 致谢

感谢 **2025 深圳国际金融科技大赛** 组委会提供的平台和支持！

感谢开源社区提供的优秀工具和框架：
- [PyTorch](https://pytorch.org/) - 深度学习框架
- [Flask](https://flask.palletsprojects.com/) - Web 框架
- [DeepSeek](https://www.deepseek.com/) - 大语言模型

---

<div align="center">

**⭐ 如果觉得本项目有帮助，欢迎 Star！⭐**

</div>

