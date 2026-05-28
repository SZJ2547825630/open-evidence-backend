# """
# 日志配置模块
# 提供统一的日志配置和管理功能
# """
#
# import os
# import logging
# import logging.handlers
# from typing import Optional, Union
# from datetime import datetime
#
#
# class LoggerConfig:
#     """日志配置类"""
#
#     def __init__(
#         self,
#         name: str = "openai_llm",
#         level: Union[str, int] = logging.INFO,
#         log_file: Optional[str] = None,
#         max_file_size: int = 10 * 1024 * 1024,  # 10MB
#         backup_count: int = 5,
#         format_string: Optional[str] = None
#     ):
#         """
#         初始化日志配置
#
#         Args:
#             name: 日志器名称
#             level: 日志级别
#             log_file: 日志文件路径，如果为None则不输出到文件
#             max_file_size: 单个日志文件最大大小（字节）
#             backup_count: 保留的日志文件数量
#             format_string: 自定义格式字符串
#         """
#         self.name = name
#         self.level = level if isinstance(level, int) else getattr(logging, level.upper())
#         self.log_file = log_file
#         self.max_file_size = max_file_size
#         self.backup_count = backup_count
#
#         # 默认格式字符串
#         if format_string is None:
#             self.format_string = (
#                 '%(asctime)s - %(name)s - %(levelname)s - '
#                 '[%(filename)s:%(lineno)d] - %(message)s'
#             )
#         else:
#             self.format_string = format_string
#
#         self._logger = None
#
#     def get_logger(self) -> logging.Logger:
#         """获取配置好的日志器"""
#         if self._logger is None:
#             self._setup_logger()
#         return self._logger  # type: ignore
#
#     def _setup_logger(self):
#         """设置日志器"""
#         # 创建日志器
#         logger = logging.getLogger(self.name)
#         logger.setLevel(self.level)
#
#         # 清除已有的处理器
#         logger.handlers.clear()
#
#         # 创建格式器
#         formatter = logging.Formatter(self.format_string)
#
#         # 控制台处理器
#         console_handler = logging.StreamHandler()
#         console_handler.setLevel(self.level)
#         console_handler.setFormatter(formatter)
#         logger.addHandler(console_handler)
#
#         # 文件处理器（如果指定了日志文件）
#         if self.log_file:
#             # 确保日志目录存在
#             log_dir = os.path.dirname(self.log_file)
#             if log_dir and not os.path.exists(log_dir):
#                 os.makedirs(log_dir)
#
#             # 使用轮转文件处理器
#             file_handler = logging.handlers.RotatingFileHandler(
#                 self.log_file,
#                 maxBytes=self.max_file_size,
#                 backupCount=self.backup_count,
#                 encoding='utf-8'
#             )
#             file_handler.setLevel(self.level)
#             file_handler.setFormatter(formatter)
#             logger.addHandler(file_handler)
#
#         # 防止日志向上传播
#         logger.propagate = False
#
#         self._logger = logger
#
#
# # 全局日志配置实例
# _default_config = LoggerConfig()
#
#
# def get_logger(name: Optional[str] = None) -> logging.Logger:
#     """
#     获取日志器
#
#     Args:
#         name: 日志器名称，如果为None则使用默认名称
#
#     Returns:
#         配置好的日志器
#     """
#     if name is None:
#         return _default_config.get_logger()
#     else:
#         # 为指定的名称创建新的配置实例
#         config = LoggerConfig(name=name)
#         return config.get_logger()
#
#
# def setup_logging(
#     level: Union[str, int] = logging.INFO,
#     log_file: Optional[str] = None,
#     name: str = "openai_llm",
#     **kwargs
# ) -> logging.Logger:
#     """
#     设置日志配置
#
#     Args:
#         level: 日志级别
#         log_file: 日志文件路径
#         name: 日志器名称
#         **kwargs: 其他配置参数
#
#     Returns:
#         配置好的日志器
#     """
#     global _default_config
#
#     _default_config = LoggerConfig(
#         name=name,
#         level=level,
#         log_file=log_file,
#         **kwargs
#     )
#
#     return _default_config.get_logger()
#
#
# def setup_file_logging(
#     log_dir: str = "logs",
#     log_name: Optional[str] = None,
#     level: Union[str, int] = logging.INFO,
#     **kwargs
# ) -> logging.Logger:
#     """
#     设置文件日志
#
#     Args:
#         log_dir: 日志目录
#         log_name: 日志文件名，如果为None则使用时间戳
#         level: 日志级别
#         **kwargs: 其他配置参数
#
#     Returns:
#         配置好的日志器
#     """
#     if log_name is None:
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         log_name = f"openai_llm_{timestamp}.log"
#
#     log_file = os.path.join(log_dir, log_name)
#
#     return setup_logging(
#         level=level,
#         log_file=log_file,
#         **kwargs
#     )
#
#
# def setup_console_logging(
#     level: Union[str, int] = logging.INFO,
#     **kwargs
# ) -> logging.Logger:
#     """
#     设置控制台日志
#
#     Args:
#         level: 日志级别
#         **kwargs: 其他配置参数
#
#     Returns:
#         配置好的日志器
#     """
#     return setup_logging(
#         level=level,
#         log_file=None,
#         **kwargs
#     )
#
#
# def set_log_level(level: Union[str, int]):
#     """
#     设置日志级别
#
#     Args:
#         level: 日志级别
#     """
#     level_value = level if isinstance(level, int) else getattr(logging, level.upper())
#     _default_config.level = level_value
#     _default_config.get_logger().setLevel(level_value)
#
#
# def disable_logging():
#     """禁用日志"""
#     logging.getLogger().setLevel(logging.CRITICAL + 1)
#
#
# def enable_logging():
#     """启用日志"""
#     logging.getLogger().setLevel(logging.DEBUG)
#
#
# # 便捷函数
# def debug(message: str, *args, **kwargs):
#     """记录调试信息"""
#     get_logger().debug(message, *args, **kwargs)
#
#
# def info(message: str, *args, **kwargs):
#     """记录信息"""
#     get_logger().info(message, *args, **kwargs)
#
#
# def warning(message: str, *args, **kwargs):
#     """记录警告"""
#     get_logger().warning(message, *args, **kwargs)
#
#
# def error(message: str, *args, **kwargs):
#     """记录错误"""
#     get_logger().error(message, *args, **kwargs)
#
#
# def critical(message: str, *args, **kwargs):
#     """记录严重错误"""
#     get_logger().critical(message, *args, **kwargs)
#
#
# # 环境变量配置
# def setup_from_env():
#     """
#     从环境变量设置日志配置
#
#     环境变量:
#     - LOG_LEVEL: 日志级别 (DEBUG, INFO, WARNING, ERROR, CRITICAL)
#     - LOG_FILE: 日志文件路径
#     - LOG_DIR: 日志目录
#     - LOG_NAME: 日志文件名
#     """
#     level = os.getenv("LOG_LEVEL", "INFO")
#     log_file = os.getenv("LOG_FILE")
#     log_dir = os.getenv("LOG_DIR", "logs")
#     log_name = os.getenv("LOG_NAME")
#
#     if log_file:
#         setup_logging(level=level, log_file=log_file)
#     elif log_name:
#         setup_file_logging(log_dir=log_dir, log_name=log_name, level=level)
#     else:
#         setup_console_logging(level=level)
#
#
# # 默认设置
# if __name__ == "__main__":
#     # 测试日志配置
#     logger = setup_console_logging(level=logging.DEBUG)
#
#     logger.debug("这是调试信息")
#     logger.info("这是普通信息")
#     logger.warning("这是警告信息")
#     logger.error("这是错误信息")
#     logger.critical("这是严重错误信息")
#
#     print("日志配置测试完成！")
