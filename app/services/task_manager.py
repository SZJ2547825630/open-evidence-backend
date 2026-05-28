"""
异步任务管理服务
用于管理长时间运行的索引任务
"""
import uuid
import threading
from datetime import datetime
from typing import Dict, Optional, Callable, Any
from enum import Enum
from concurrent.futures import ThreadPoolExecutor, Future
import logging

logger = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    """任务状态枚举"""
    PENDING = "pending"  # 等待中
    RUNNING = "running"  # 运行中
    COMPLETED = "completed"  # 已完成
    FAILED = "failed"  # 失败


class IndexTask:
    """索引任务类"""
    
    def __init__(
        self,
        task_id: str,
        task_type: str,  # "literature" 或 "evidence-chunks"
        params: Dict[str, Any]
    ):
        self.task_id = task_id
        self.task_type = task_type
        self.params = params
        self.status = TaskStatus.PENDING
        self.created_at = datetime.now()
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.result: Optional[Dict[str, Any]] = None
        self.error: Optional[str] = None
        self.progress: Optional[str] = None  # 进度信息（可选）
        self._lock = threading.Lock()
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "task_id": self.task_id,
            "task_type": self.task_type,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "result": self.result,
            "error": self.error,
            "progress": self.progress
        }
    
    def update_status(self, status: TaskStatus, error: Optional[str] = None, result: Optional[Dict[str, Any]] = None):
        """更新任务状态"""
        with self._lock:
            self.status = status
            if status == TaskStatus.RUNNING and not self.started_at:
                self.started_at = datetime.now()
            elif status in [TaskStatus.COMPLETED, TaskStatus.FAILED]:
                self.completed_at = datetime.now()
            if error:
                self.error = error
            if result:
                self.result = result


class TaskManager:
    """任务管理器（单例模式）"""
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls, max_workers: int = 2):
        """创建单例实例（支持参数）"""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super(TaskManager, cls).__new__(cls)
                    cls._instance._initialized = False
                    cls._instance._max_workers = max_workers
        return cls._instance
    
    def __init__(self, max_workers: int = 2):
        """初始化任务管理器
        
        Args:
            max_workers: 线程池最大工作线程数（默认2，避免资源竞争）
        """
        if self._initialized:
            return
        
        # 使用 __new__ 中保存的 max_workers
        max_workers = getattr(self, '_max_workers', max_workers)
        
        self.tasks: Dict[str, IndexTask] = {}
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="index_task")
        self._tasks_lock = threading.Lock()
        self._initialized = True
        self.max_workers = max_workers
        logger.info(f"任务管理器初始化完成，最大工作线程数: {max_workers}")
    
    def submit_task(
        self,
        task_type: str,
        params: Dict[str, Any],
        task_func: Callable[[Dict[str, Any]], Dict[str, Any]],
        allow_duplicate: bool = False
    ) -> str:
        """提交任务
        
        Args:
            task_type: 任务类型（"literature" 或 "evidence-chunks"）
            params: 任务参数
            task_func: 任务执行函数，接收params，返回结果字典
            allow_duplicate: 是否允许重复任务（默认False，同一类型只能有一个pending/running任务）
            
        Returns:
            任务ID
            
        Raises:
            ValueError: 如果已有相同类型的任务在运行且 allow_duplicate=False
        """
        # 检查是否已有相同类型的任务在运行
        if not allow_duplicate:
            with self._tasks_lock:
                for existing_task in self.tasks.values():
                    if (existing_task.task_type == task_type and 
                        existing_task.status in [TaskStatus.PENDING, TaskStatus.RUNNING]):
                        raise ValueError(
                            f"已有 {task_type} 类型的任务在运行中（任务ID: {existing_task.task_id}, 状态: {existing_task.status.value}）。"
                            f"请等待当前任务完成或取消后再提交新任务。"
                        )
        
        task_id = str(uuid.uuid4())
        task = IndexTask(task_id, task_type, params)
        
        with self._tasks_lock:
            self.tasks[task_id] = task
        
        # 提交到线程池执行
        future = self.executor.submit(self._execute_task, task, task_func)
        
        logger.info(f"提交任务: {task_id}, 类型: {task_type}")
        return task_id
    
    def get_running_task(self, task_type: str) -> Optional[IndexTask]:
        """获取指定类型的正在运行的任务（pending 或 running）
        
        Args:
            task_type: 任务类型
            
        Returns:
            正在运行的任务，如果没有则返回 None
        """
        with self._tasks_lock:
            for task in self.tasks.values():
                if (task.task_type == task_type and 
                    task.status in [TaskStatus.PENDING, TaskStatus.RUNNING]):
                    return task
        return None
    
    def _execute_task(
        self,
        task: IndexTask,
        task_func: Callable[[Dict[str, Any]], Dict[str, Any]]
    ):
        """执行任务（在线程池中运行）"""
        try:
            task.update_status(TaskStatus.RUNNING)
            logger.info(f"开始执行任务: {task.task_id}")
            
            # 执行任务函数
            result = task_func(task.params)
            
            # 任务成功完成
            task.update_status(TaskStatus.COMPLETED, result=result)
            logger.info(f"任务完成: {task.task_id}, 结果: {result}")
            
        except Exception as e:
            # 任务失败
            error_msg = str(e)
            task.update_status(TaskStatus.FAILED, error=error_msg)
            logger.error(f"任务失败: {task.task_id}, 错误: {error_msg}", exc_info=True)
    
    def get_task(self, task_id: str) -> Optional[IndexTask]:
        """获取任务信息"""
        with self._tasks_lock:
            return self.tasks.get(task_id)
    
    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        """获取任务状态（字典格式）"""
        task = self.get_task(task_id)
        if task:
            return task.to_dict()
        return None
    
    def list_tasks(
        self,
        task_type: Optional[str] = None,
        status: Optional[TaskStatus] = None,
        limit: int = 100
    ) -> list[Dict[str, Any]]:
        """列出任务
        
        Args:
            task_type: 任务类型过滤（可选）
            status: 状态过滤（可选）
            limit: 返回数量限制
            
        Returns:
            任务列表
        """
        with self._tasks_lock:
            tasks = list(self.tasks.values())
        
        # 过滤
        if task_type:
            tasks = [t for t in tasks if t.task_type == task_type]
        if status:
            tasks = [t for t in tasks if t.status == status]
        
        # 按创建时间倒序排序
        tasks.sort(key=lambda t: t.created_at, reverse=True)
        
        # 限制数量
        tasks = tasks[:limit]
        
        return [task.to_dict() for task in tasks]
    
    def cleanup_old_tasks(self, days: int = 7):
        """清理旧任务（保留最近N天的任务）"""
        from datetime import timedelta
        cutoff_date = datetime.now() - timedelta(days=days)
        
        with self._tasks_lock:
            to_remove = [
                task_id for task_id, task in self.tasks.items()
                if task.completed_at and task.completed_at < cutoff_date
            ]
            for task_id in to_remove:
                del self.tasks[task_id]
        
        if to_remove:
            logger.info(f"清理了 {len(to_remove)} 个旧任务")
    
    def shutdown(self, wait: bool = True):
        """关闭任务管理器"""
        logger.info("关闭任务管理器...")
        self.executor.shutdown(wait=wait)
        logger.info("任务管理器已关闭")


# 全局任务管理器实例
_task_manager: Optional[TaskManager] = None


def get_task_manager(max_workers: int = 2) -> TaskManager:
    """获取任务管理器实例（单例）
    
    Args:
        max_workers: 线程池最大工作线程数（仅在首次调用时生效）
    """
    global _task_manager
    
    if _task_manager is None:
        # 首次调用，创建实例（max_workers 会传递给 __new__ 和 __init__）
        _task_manager = TaskManager(max_workers=max_workers)
    
    return _task_manager

