# CashWise 用户认证系统 - 配置完成

## ✅ 已完成功能

### 1. 用户认证系统
- ✓ 用户注册（用户名+邮箱+密码）
- ✓ 用户登录（session管理）
- ✓ 密码加密存储
- ✓ 登出功能

### 2. 用户问卷管理
- ✓ 问卷数据持久化到数据库
- ✓ 已填写用户自动加载历史数据
- ✓ 支持修改问卷信息
- ✓ 问卷数据与用户账号关联

### 3. 访问控制
- ✓ 进入AI咨询页面需要登录
- ✓ 已登录用户显示用户信息栏
- ✓ 未登录自动弹出登录窗口

### 4. 用户信息页面
- ✓ 独立的个人信息页面 `/profile`
- ✓ 展示用户基本信息和问卷数据
- ✓ 支持修改和登出

---

## 📁 文件结构

```
LLM/
├── database/               # 数据库模块
│   ├── __init__.py        # 数据库操作类
│   ├── config.py          # 数据库配置（敏感）
│   ├── schema.sql         # 表结构SQL
│   └── init_db.py         # 初始化脚本
├── templates/             # 前端模板
│   ├── home.html          # 首页
│   ├── index.html         # AI咨询页（含登录功能）
│   └── profile.html       # 个人信息页
├── images/                # 静态资源
├── main.py                # Flask主程序
├── gunicorn_config.py     # Gunicorn配置
└── requirements.txt       # 依赖列表
```

---

## 🗄️ 数据库配置

**数据库信息：**
- 配置方式：通过环境变量配置（参见 `.env` 文件）
- 数据库名：`cashwise_db`
- 配置项：`DB_HOST`, `DB_PORT`, `DB_USER`, `DB_PASSWORD`, `DB_NAME`

**表结构：**
1. `users` - 用户认证表
2. `user_profiles` - 用户问卷信息表（23个字段）
3. `user_sessions` - 会话管理表

---

## 🚀 使用流程

### 用户首次使用
1. 访问 `http://www.shenyuyang.site/chat`
2. 弹出登录窗口 → 点击"注册"
3. 填写注册信息（用户名、邮箱、密码）
4. 自动登录 → 显示问卷表单
5. 填写23项问卷信息
6. 提交后自动保存到数据库
7. 进入AI对话界面

### 老用户再次访问
1. 访问 `http://www.shenyuyang.site/chat`
2. 弹出登录窗口 → 输入用户名密码
3. 自动加载历史问卷数据
4. **直接跳过问卷，进入对话界面**

### 修改个人信息
1. 点击右上角用户名 → "修改信息"
2. 或访问 `http://www.shenyuyang.site/profile`
3. 修改后提交，自动更新数据库

---

## 🔐 安全配置

**数据库访问：**
- 外网访问已开启
- 安全组限制：仅允许授权服务器 IP

**Session安全：**
- HttpOnly Cookie
- 30天过期时间
- 密码SHA256加密

---

## 🛠️ 管理命令

**重启服务：**
```bash
sudo systemctl restart flask-app
```

**查看日志：**
```bash
sudo journalctl -u flask-app -f
```

**数据库操作：**
```bash
cd /home/ubuntu/fintechathon_sys/LLM
source ../venv/bin/activate
python database/init_db.py  # 重新初始化表结构
```

**查询用户数据：**
```python
from database import Database, UserProfile
db = Database()
user = db.fetchone('SELECT * FROM users WHERE username = %s', ('用户名',))
```

---

## 📊 内存使用

**4GB配置下：**
- 启动时：~850MB
- 稳定运行：~1.5GB
- 峰值：~2.0GB
- 可用：~1.2GB ✓ 安全

---

## 🎯 访问地址

- 首页：`http://www.shenyuyang.site/`
- AI咨询：`http://www.shenyuyang.site/chat`
- 个人信息：`http://www.shenyuyang.site/profile`

