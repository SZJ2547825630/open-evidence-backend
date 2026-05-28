# BGE Reranker M3 镜像打包（华为云函数计算）

本文件描述如何把 `app/services/reranker_m3_service` 打包成 Docker 镜像，用于华为云「Serverless 函数计算」部署。

## 1. 目录结构（独立项目）

```
app/services/reranker_m3_service/
  - app.py
  - bge_reranker_m3.py
  - long_passage.py
  - base.py
  - prompt_config.py
  - reranker_prompts.json
  - requirements.txt
  - Dockerfile
```

## 2. 构建镜像

在仓库根目录执行：

```bash
docker build -t reranker-m3:latest ./app/services/reranker_m3_service
```

## 3. 运行测试（本地验证）

```bash
docker run --rm -p 9001:9001 \
  -e USE_DEVICE=cuda \
  -e RERANKER_MODEL_NAME_OR_PATH=BAAI/bge-reranker-v2-m3 \
  -e RERANK_GPU_BATCH_SIZE=256 \
  -e RERANK_MB_ENABLED=True \
  -e RERANK_MB_MAX_BATCH_PAIRS=256 \
  -e RERANK_MB_MAX_WAIT_MS=25 \
  -e RERANK_MB_MAX_CONCURRENCY=1 \
  reranker-m3:latest
```

健康检查：

```bash
curl http://127.0.0.1:9001/healthz
```

## 4. 推送到镜像仓库（示例）

以 SWR 为例（请替换为你的仓库地址）：

```bash
docker tag reranker-m3:latest swr.<region>.myhuaweicloud.com/<namespace>/reranker-m3:latest
docker push swr.<region>.myhuaweicloud.com/<namespace>/reranker-m3:latest
```

## 5. 华为云函数计算（容器镜像）

创建函数时选择「容器镜像」，填写上一步的镜像地址，并设置环境变量：

```
USE_DEVICE=cuda
RERANKER_MODEL_NAME_OR_PATH=BAAI/bge-reranker-v2-m3
RERANK_GPU_BATCH_SIZE=256
RERANK_MB_ENABLED=True
RERANK_MB_MAX_BATCH_PAIRS=256
RERANK_MB_MAX_WAIT_MS=25
RERANK_MB_MAX_CONCURRENCY=1
```

> 若需要 FP16，可设置 `RERANK_USE_FP16=True`。

## 6. 端口说明

服务默认监听 `9001`，函数计算侧请确保对外访问路径映射到该端口。

