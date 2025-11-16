-- CashWise 用户认证和信息管理数据库表结构

-- 1. 用户认证表
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(50) UNIQUE NOT NULL COMMENT '用户名（唯一）',
    email VARCHAR(100) UNIQUE NOT NULL COMMENT '邮箱（唯一）',
    password_hash VARCHAR(255) NOT NULL COMMENT '密码哈希值（bcrypt）',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '注册时间',
    last_login TIMESTAMP NULL COMMENT '最后登录时间',
    is_active BOOLEAN DEFAULT TRUE COMMENT '账号是否激活',
    INDEX idx_username (username),
    INDEX idx_email (email)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='用户认证表';

-- 2. 用户问卷信息表（23项核心信息）
CREATE TABLE IF NOT EXISTS user_profiles (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT UNIQUE NOT NULL COMMENT '用户ID（关联users表）',
    
    -- 基础个人信息
    gender VARCHAR(10) COMMENT '性别: M/F',
    age INT COMMENT '年龄',
    education VARCHAR(50) COMMENT '教育程度: high_school/bachelor/graduate/doctor',
    occupation VARCHAR(50) COMMENT '职业: student/scientist/executive/self_employed',
    marital_status VARCHAR(20) COMMENT '婚姻状况: single/married/widowed/divorced',
    zip_code INT COMMENT '邮编',
    city_level INT COMMENT '城市等级: 1-5',
    work_years DECIMAL(5,2) COMMENT '工作年限',
    
    -- 财务信息
    income DECIMAL(15,2) COMMENT '年收入',
    monthly_income DECIMAL(15,2) COMMENT '月收入',
    total_assets DECIMAL(15,2) COMMENT '总资产',
    investable_assets DECIMAL(15,2) COMMENT '可投资资产',
    monthly_expense DECIMAL(15,2) COMMENT '月支出',
    debt_ratio DECIMAL(5,4) COMMENT '负债率 0-1',
    credit_score INT COMMENT '信用分 300-850',
    credit_card_limit DECIMAL(15,2) COMMENT '信用卡额度',
    property_status VARCHAR(30) COMMENT '房产状况: no_property/one_property/multiple_properties',
    
    -- 投资偏好信息
    investment_experience DECIMAL(3,2) COMMENT '投资经验 0-1',
    risk_tolerance DECIMAL(3,2) COMMENT '风险承受能力 0-1',
    investment_goal VARCHAR(30) COMMENT '投资目标: growth/income/balanced/speculative',
    investment_experience_years DECIMAL(5,2) COMMENT '投资经验年数',
    investment_preference_type VARCHAR(30) COMMENT '投资偏好类型: conservative/balanced/speculative',
    
    -- 历史数据
    total_investment_amount DECIMAL(15,2) COMMENT '历史总投资金额',
    avg_position_amount DECIMAL(15,2) COMMENT '平均持仓金额',
    turnover_rate DECIMAL(5,4) COMMENT '换手率',
    stop_loss_frequency INT COMMENT '止损频率',
    days_since_last_transaction INT COMMENT '距离上次交易天数',
    overdue_records INT COMMENT '逾期记录数',
    loan_records INT COMMENT '贷款记录数',
    repayment_capacity DECIMAL(3,2) COMMENT '还款能力 0-1',
    
    -- 派生字段
    age_group VARCHAR(10) COMMENT '年龄组: 18-25/26-35/36-45/46-55/56-65/66+',
    risk_tolerance_level VARCHAR(5) COMMENT '风险等级: C1/C2/C3/C4/C5',
    
    -- 时间戳
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP COMMENT '创建时间',
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP COMMENT '更新时间',
    
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_user_id (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='用户问卷信息表';

-- 3. 用户会话表（可选，用于remember me功能）
CREATE TABLE IF NOT EXISTS user_sessions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    session_token VARCHAR(255) UNIQUE NOT NULL COMMENT 'Session令牌',
    expires_at TIMESTAMP NOT NULL COMMENT '过期时间',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
    INDEX idx_session_token (session_token),
    INDEX idx_user_id (user_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COMMENT='用户会话表';

