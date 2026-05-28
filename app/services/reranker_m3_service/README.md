# BGE Reranker M3 GPU 服务部署（独立服务）

本文档用于在**新 GPU 服务器**上从零部署 `BGE Reranker M3` 独立后端服务。

## 1. 创建 Conda 环境

```bash
conda create -n rerank-m3 python=3.10 -y
conda activate rerank-m3
```

## 2. 安装依赖

在本项目根目录执行：

```bash
pip install -r app/services/reranker_m3_service/requirements.txt
```

> 如果 GPU 服务器需要特定 CUDA 版本，请按你环境的 CUDA 版本安装对应的 PyTorch。

## 3. 配置环境变量（GPU 服务器）

建议使用 `export` 或 `.env` 方式设置：

```bash
export USE_DEVICE=cuda
export RERANKER_MODEL_NAME_OR_PATH=BAAI/bge-reranker-v2-m3
export RERANK_GPU_BATCH_SIZE=512
export RERANK_USE_FP16=True
```

可选：

```bash
export RERANK_TOP_K=80
```

### micro‑batching（推荐开启）

```bash
export RERANK_MB_ENABLED=True
export RERANK_MB_MAX_BATCH_PAIRS=256
export RERANK_MB_MAX_WAIT_MS=25
export RERANK_MB_MAX_CONCURRENCY=1
```

## 4. 启动服务

```bash
uvicorn app.services.reranker_m3_service.app:app --host 0.0.0.0 --port 9001
```

健康检查：

```bash
curl http://<GPU-SERVER-IP>:9001/healthz
```

## 5. 端口暴露与防火墙

请确保服务器防火墙放行端口（示例 9001）：

- **UFW**：
  ```bash
  sudo ufw allow 9001/tcp
  sudo ufw reload
  ```
- **firewalld**：
  ```bash
  sudo firewall-cmd --add-port=9001/tcp --permanent
  sudo firewall-cmd --reload
  ```

## 6. 主系统接入（HTTP 模式）

在主系统的 `.env`：

```env
RERANKER_TYPE=bge_m3
RERANKER_MODE=http
RERANKER_HTTP_BASE_URL=http://<GPU-SERVER-IP>:9001
RERANKER_HTTP_TIMEOUT_S=30
```

## 7. 请求示例（可选）

```bash
curl -X POST http://<GPU-SERVER-IP>:9001/v1/rerank/bge-m3/compute_scores \
  -H "Content-Type: application/json" \
  -d '{
    "pairs": [["q1", "p1"], ["q1", "p2"]],
    "normalize": true,
    "top_k": 80
  }'
```

