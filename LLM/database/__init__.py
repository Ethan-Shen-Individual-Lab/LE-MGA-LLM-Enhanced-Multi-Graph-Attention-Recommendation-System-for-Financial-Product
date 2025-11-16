"""
数据库操作模块
"""
import pymysql
from typing import Dict, Optional, List
from datetime import datetime
import hashlib
import secrets

try:
    from database.config import DB_CONFIG
except ImportError:
    # 如果没有配置文件，使用环境变量
    import os
    DB_CONFIG = {
        'host': os.getenv('DB_HOST', 'gz-cdb-kkts43m5.sql.tencentcdb.com'),
        'port': int(os.getenv('DB_PORT', 29040)),
        'user': os.getenv('DB_USER', 'root'),
        'password': os.getenv('DB_PASSWORD', ''),
        'database': os.getenv('DB_NAME', 'cashwise_db'),
        'charset': 'utf8mb4',
        'autocommit': True
    }


class Database:
    """数据库连接管理类"""
    
    def __init__(self):
        self.config = DB_CONFIG
        self.connection = None
    
    def connect(self):
        """建立数据库连接"""
        if not self.connection or not self.connection.open:
            self.connection = pymysql.connect(**self.config)
        return self.connection
    
    def close(self):
        """关闭数据库连接"""
        if self.connection and self.connection.open:
            self.connection.close()
    
    def execute(self, query, params=None):
        """执行SQL查询（非查询语句）"""
        conn = self.connect()
        with conn.cursor() as cursor:
            cursor.execute(query, params or ())
            conn.commit()
            return cursor.lastrowid
    
    def fetchone(self, query, params=None):
        """查询单条记录"""
        conn = self.connect()
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute(query, params or ())
            return cursor.fetchone()
    
    def fetchall(self, query, params=None):
        """查询多条记录"""
        conn = self.connect()
        with conn.cursor(pymysql.cursors.DictCursor) as cursor:
            cursor.execute(query, params or ())
            return cursor.fetchall()


class UserAuth:
    """用户认证类"""
    
    def __init__(self, db: Database):
        self.db = db
    
    @staticmethod
    def hash_password(password: str) -> str:
        """密码哈希（使用SHA256 + salt）"""
        import os
        salt = os.getenv("PASSWORD_SALT", "cashwise_secret_salt_2024")
        return hashlib.sha256((password + salt).encode()).hexdigest()
    
    def register(self, username: str, email: str, password: str) -> Dict:
        """用户注册"""
        # 检查用户名是否已存在
        existing = self.db.fetchone(
            "SELECT id FROM users WHERE username = %s OR email = %s",
            (username, email)
        )
        if existing:
            return {"success": False, "error": "用户名或邮箱已存在"}
        
        # 创建用户
        password_hash = self.hash_password(password)
        try:
            user_id = self.db.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (%s, %s, %s)",
                (username, email, password_hash)
            )
            return {"success": True, "user_id": user_id}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def login(self, username: str, password: str) -> Dict:
        """用户登录"""
        password_hash = self.hash_password(password)
        user = self.db.fetchone(
            "SELECT id, username, email, is_active FROM users WHERE username = %s AND password_hash = %s",
            (username, password_hash)
        )
        
        if not user:
            return {"success": False, "error": "用户名或密码错误"}
        
        if not user['is_active']:
            return {"success": False, "error": "账号已被禁用"}
        
        # 更新最后登录时间
        self.db.execute(
            "UPDATE users SET last_login = NOW() WHERE id = %s",
            (user['id'],)
        )
        
        return {
            "success": True,
            "user": {
                "id": user['id'],
                "username": user['username'],
                "email": user['email']
            }
        }
    
    def create_session(self, user_id: int) -> str:
        """创建会话token"""
        token = secrets.token_urlsafe(32)
        self.db.execute(
            "INSERT INTO user_sessions (user_id, session_token, expires_at) "
            "VALUES (%s, %s, DATE_ADD(NOW(), INTERVAL 30 DAY))",
            (user_id, token)
        )
        return token
    
    def validate_session(self, token: str) -> Optional[Dict]:
        """验证会话token"""
        session = self.db.fetchone(
            "SELECT s.user_id, u.username, u.email FROM user_sessions s "
            "JOIN users u ON s.user_id = u.id "
            "WHERE s.session_token = %s AND s.expires_at > NOW()",
            (token,)
        )
        return session if session else None
    
    def logout(self, token: str):
        """登出（删除session）"""
        self.db.execute(
            "DELETE FROM user_sessions WHERE session_token = %s",
            (token,)
        )


class UserProfile:
    """用户问卷信息管理类"""
    
    def __init__(self, db: Database):
        self.db = db
    
    def save_profile(self, user_id: int, profile_data: Dict) -> Dict:
        """保存或更新用户问卷信息"""
        # 检查是否已有记录
        existing = self.db.fetchone(
            "SELECT id FROM user_profiles WHERE user_id = %s",
            (user_id,)
        )
        
        # 构建SQL
        if existing:
            # 更新现有记录
            fields = []
            values = []
            for key, value in profile_data.items():
                if key not in ['user_id']:  # 排除user_id
                    fields.append(f"{key} = %s")
                    values.append(value)
            
            if fields:
                values.append(user_id)
                query = f"UPDATE user_profiles SET {', '.join(fields)} WHERE user_id = %s"
                self.db.execute(query, tuple(values))
            
            return {"success": True, "action": "updated"}
        else:
            # 插入新记录
            profile_data['user_id'] = user_id
            fields = list(profile_data.keys())
            placeholders = ', '.join(['%s'] * len(fields))
            query = f"INSERT INTO user_profiles ({', '.join(fields)}) VALUES ({placeholders})"
            self.db.execute(query, tuple(profile_data.values()))
            
            return {"success": True, "action": "created"}
    
    def get_profile(self, user_id: int) -> Optional[Dict]:
        """获取用户问卷信息"""
        return self.db.fetchone(
            "SELECT * FROM user_profiles WHERE user_id = %s",
            (user_id,)
        )
    
    def has_profile(self, user_id: int) -> bool:
        """检查用户是否已填写问卷"""
        result = self.db.fetchone(
            "SELECT COUNT(*) as count FROM user_profiles WHERE user_id = %s",
            (user_id,)
        )
        return result and result['count'] > 0
