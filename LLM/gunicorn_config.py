# Gunicorn 配置文件 - 优化内存使用
import multiprocessing
import os

# 服务器绑定
bind = "127.0.0.1:5000"

# Worker 配置 - 使用单worker降低内存
workers = 1
worker_class = "sync"
threads = 2  # 使用线程处理并发，而不是多进程

# 预加载应用 - 4GB内存下启用，提升性能
preload_app = True

# 超时设置
timeout = 120
graceful_timeout = 30
keepalive = 5

# 日志
accesslog = "-"
errorlog = "-"
loglevel = "info"

# 进程命名
proc_name = "cashwise_flask"

# 内存优化 - 定期重启worker释放内存
max_requests = 100  # 处理100个请求后重启worker
max_requests_jitter = 20  # 添加随机性避免同时重启

# 性能优化
worker_connections = 100

def on_starting(server):
    """服务器启动时执行"""
    print("=== CashWise Flask App Starting ===")
    print(f"Workers: {workers}, Threads: {threads}")
    print(f"Preload: {preload_app}")
    print("Memory optimization enabled")

def post_fork(server, worker):
    """Worker fork后执行 - 可以在这里做worker级别的初始化"""
    print(f"Worker {worker.pid} spawned")

def pre_request(worker, req):
    """请求前执行 - 可以用于监控"""
    worker.log.debug(f"{req.method} {req.path}")

def post_request(worker, req, environ, resp):
    """请求后执行"""
    pass

