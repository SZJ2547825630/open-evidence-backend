import logging
import threading
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


class SharedExecutor:
    """
    全局共享线程池 + 信号量，防止多层嵌套线程池导致线程数不可控。

    - 单例，所有调用复用同一 executor
    - 提交前需获取信号量，保证总并发有硬上限
    - 当 max_workers 变化时重建 executor 和信号量
    """

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        self._executor = None
        self._semaphore = None
        self._max_workers = None
        self._lock = threading.Lock()

    def _ensure_executor(self, max_workers: int):
        with self._lock:
            if self._executor is None or self._max_workers != max_workers:
                if self._executor is not None:
                    logger.info(f"关闭旧的全局线程池（max_workers={self._max_workers}）")
                    self._executor.shutdown(wait=False)
                self._max_workers = max_workers
                self._executor = ThreadPoolExecutor(max_workers=max_workers)
                self._semaphore = threading.Semaphore(max_workers)
                logger.info(f"创建全局检索线程池（max_workers={max_workers}）")

    def submit(self, func, *args, max_workers: int = 8, **kwargs):
        """
        提交任务到全局线程池（不在 submit 阶段阻塞）。

        关键点：
        - 不在 submit() 中 acquire()，避免在 executor 的 worker 线程里再次 submit 子任务时发生阻塞/死锁式等待
        - 在真正执行任务时 acquire()，确保“正在执行”的任务并发数有硬上限
        """
        self._ensure_executor(max_workers)

        def _run_with_semaphore():
            self._semaphore.acquire()
            try:
                return func(*args, **kwargs)
            finally:
                self._semaphore.release()

        return self._executor.submit(_run_with_semaphore)

    def shutdown(self, wait: bool = True):
        """关闭线程池"""
        with self._lock:
            if self._executor is not None:
                logger.info("关闭全局检索线程池")
                self._executor.shutdown(wait=wait)
                self._executor = None
                self._semaphore = None
                self._max_workers = None


# 单例实例
shared_executor = SharedExecutor()

