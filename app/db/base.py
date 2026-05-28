"""
数据库基础配置
"""
from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

from app.core.config import settings

# 连接池与引擎参数（MySQL 下扩大池子并避免连接被服务端回收导致失效）
_engine_kwargs = {
    "echo": settings.DEBUG,
}
if "sqlite" in (settings.DATABASE_URL or ""):
    _engine_kwargs["connect_args"] = {"check_same_thread": False}
else:
    # MySQL/其他：扩大连接池，避免 recommend 等接口并发检索时耗尽连接
    # 并行检索时每个 worker 线程可能占用 1 个连接，max_retrieval_workers 默认较大，需预留足够连接数
    # 将单进程 SQLAlchemy 连接池上限调到 100（pool_size + max_overflow）
    _engine_kwargs["pool_size"] = 50
    _engine_kwargs["max_overflow"] = 50
    _engine_kwargs["pool_timeout"] = 60
    _engine_kwargs["pool_pre_ping"] = True  # 使用前探测，减少因空闲断开导致的错误
    _engine_kwargs["pool_recycle"] = 1800   # 30 分钟内回收连接，避免 MySQL wait_timeout 导致断连

# 创建数据库引擎
engine = create_engine(settings.DATABASE_URL, **_engine_kwargs)

# 创建会话工厂
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# 声明基类
Base = declarative_base()


def get_db():
    """
    数据库会话依赖注入
    使用方式：在路由函数中添加 db: Session = Depends(get_db)
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

