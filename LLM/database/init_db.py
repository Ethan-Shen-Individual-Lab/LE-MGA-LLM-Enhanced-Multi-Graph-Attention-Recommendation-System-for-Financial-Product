#!/usr/bin/env python3
"""
数据库初始化脚本
"""
import pymysql
import sys
import os

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database.config import DB_CONFIG

def init_database():
    """初始化数据库和表结构"""
    
    # 第一步：连接MySQL创建数据库（如果不存在）
    print("=" * 60)
    print("开始初始化数据库...")
    print("=" * 60)
    
    conn_config = DB_CONFIG.copy()
    db_name = conn_config.pop('database')
    
    try:
        # 连接MySQL（不指定database）
        conn = pymysql.connect(**conn_config)
        cursor = conn.cursor()
        
        # 创建数据库
        print(f"\n1. 创建数据库: {db_name}")
        cursor.execute(f"CREATE DATABASE IF NOT EXISTS {db_name} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
        print(f"   ✓ 数据库 '{db_name}' 已就绪")
        
        cursor.close()
        conn.close()
        
        # 第二步：连接到指定数据库，创建表
        print(f"\n2. 连接到数据库: {db_name}")
        conn = pymysql.connect(**DB_CONFIG)
        cursor = conn.cursor()
        print(f"   ✓ 连接成功")
        
        # 读取SQL文件
        print("\n3. 创建数据表...")
        schema_path = os.path.join(os.path.dirname(__file__), 'schema.sql')
        with open(schema_path, 'r', encoding='utf-8') as f:
            sql_script = f.read()
        
        # 分割并执行SQL语句
        statements = sql_script.split(';')
        for i, statement in enumerate(statements):
            statement = statement.strip()
            if statement and not statement.startswith('--'):
                try:
                    cursor.execute(statement)
                    if 'CREATE TABLE' in statement:
                        table_name = statement.split('IF NOT EXISTS')[1].split('(')[0].strip()
                        print(f"   ✓ 表 '{table_name}' 创建成功")
                except Exception as e:
                    print(f"   ⚠ 执行语句失败: {e}")
        
        conn.commit()
        
        # 验证表结构
        print("\n4. 验证表结构...")
        cursor.execute("SHOW TABLES")
        tables = cursor.fetchall()
        print(f"   当前数据库中的表: {[t[0] for t in tables]}")
        
        cursor.close()
        conn.close()
        
        print("\n" + "=" * 60)
        print("✅ 数据库初始化完成！")
        print("=" * 60)
        print("\n已创建以下表:")
        print("  - users: 用户认证表")
        print("  - user_profiles: 用户问卷信息表")
        print("  - user_sessions: 用户会话表")
        print("\n可以开始使用系统了！")
        
    except pymysql.Error as e:
        print(f"\n❌ 数据库错误: {e}")
        print("\n请检查:")
        print("  1. 数据库连接信息是否正确")
        print("  2. 数据库服务是否运行")
        print("  3. 用户是否有足够权限")
        return False
    
    except Exception as e:
        print(f"\n❌ 初始化失败: {e}")
        return False
    
    return True


if __name__ == "__main__":
    init_database()

