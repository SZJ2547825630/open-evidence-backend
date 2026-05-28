"""
FastAPI 应用主模块
"""

# HuggingFace tokenizers (Rust) may emit warnings / risk deadlocks when a process is forked
# after tokenizer parallelism has already been used. Setting this early avoids the warning
# and is safer in multiprocess deployments (gunicorn/uvicorn workers, etc.).
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
