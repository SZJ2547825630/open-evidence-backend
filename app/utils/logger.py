"""
日志配置工具

使用方式：
    方式：使用便捷函数
        from app.utils.logger import get_logger

        logger = get_logger(__name__)
"""
import logging
import sys
from pathlib import Path
from logging.handlers import TimedRotatingFileHandler
from datetime import datetime
from app.core.config import settings

# 确保 logs 目录存在
LOG_DIR = Path(__file__).parent.parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

# 日志格式
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

# 配置标志，防止重复配置
_logging_configured = False


def setup_logging():
    """
    配置日志系统
    应该在应用启动时调用一次（例如在 main.py 中）
    """
    global _logging_configured

    if _logging_configured:
        return

    # 创建日志文件名（基于日期）
    LOG_FILE = LOG_DIR / f"app_{datetime.now().strftime('%Y-%m-%d')}.log"

    # 配置根日志记录器
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, settings.LOG_LEVEL))

    # 清除已有的处理器（避免重复添加）
    root_logger.handlers.clear()

    # 控制台处理器（输出到终端）
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, settings.LOG_LEVEL))
    console_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))

    # 文件处理器（按日期轮转，每天创建一个新文件）
    file_handler = TimedRotatingFileHandler(
        filename=str(LOG_FILE),
        when="midnight",  # 每天午夜轮转
        interval=1,  # 间隔1天
        backupCount=30,  # 保留30天的日志文件
        encoding="utf-8",
    )
    file_handler.setLevel(getattr(logging, settings.LOG_LEVEL))
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    file_handler.suffix = "%Y-%m-%d"  # 日志文件后缀格式

    # 添加处理器
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    _logging_configured = True


def get_logger(name: str) -> logging.Logger:
    """
    获取日志记录器

    Args:
        name: 模块名，通常传入 __name__

    Returns:
        Logger 实例

    Example:
        logger = get_logger(__name__)
        logger.info("这是一条日志")
    """
    if not _logging_configured:
        setup_logging()
    return logging.getLogger(name)


# 自动配置日志（当模块被导入时）
setup_logging()
