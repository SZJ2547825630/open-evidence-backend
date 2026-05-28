# OpenEvidence Backend

一个基于 FastAPI 构建的标准 Python 后端项目。

> **⚠️ 重要提示**：本项目已统一使用 **Poetry** 进行依赖管理。`requirements.txt` 已废弃，请使用 `poetry install` 安装依赖。

## 📁 项目结构

```
OpenEvidenceBackend/
├── app/                          # 主应用目录
│   ├── __init__.py
│   ├── main.py                  # FastAPI 应用入口
│   │
│   ├── api/v1/                  # API v1 路由
│   │   ├── api.py               # v1 路由汇总
│   │   └── endpoints/           # 端点
│   │       ├── auth.py         # 认证（登录、JWT、当前用户）
│   │       ├── users.py        # 用户 CRUD
│   │       ├── evidence.py     # 证据检索与推荐
│   │       ├── clinical.py     # 临床推荐
│   │       ├── pubmed.py       # PubMed 检索
│   │       ├── vector_store.py # 向量库管理
│   │       └── public.py       # 公开推荐
│   │
│   ├── core/                    # 核心配置与安全
│   │   ├── config.py           # 环境变量与 Pydantic 配置
│   │   └── security.py         # 密码、JWT
│   │
│   ├── db/                      # 数据库连接与会话
│   ├── models/                  # SQLAlchemy ORM（用户、RAG 数据等）
│   ├── schemas/                 # Pydantic 请求/响应模型（user, evidence_recommend, rag_data 等）
│   │
│   ├── services/               # 业务逻辑层
│   │   ├── user_service.py
│   │   ├── evidence_recommend.py / clinical_recommend.py / public_recommend.py
│   │   ├── evidence_bias_assessment.py / rct_bias_assessment.py
│   │   ├── RAG_services/       # RAG 检索与重排序
│   │   │   ├── evidence_retriever_service.py
│   │   │   ├── RAG_Model/      # 向量检索、reranker、多路召回策略等
│   │   │   ├── pdf_process/   # PDF 解析与抽取
│   │   │   └── reranker_m3_service/  # 独立 BGE-M3 rerank 服务（可选）
│   │   └── ...
│   │
│   └── utils/                  # 工具（日志、文件处理、PDF 等）
│
├── tests/                       # 测试
│   ├── test_main.py
│   ├── test_recommend.py / test_reranking_layerwise.py / test_retrieval/ 等
│   └── ...
│
├── scripts/                     # 脚本
│   ├── init_db.py               # 数据库初始化
│   ├── evaluate_retrieval_recall.py  # 检索召回率评估
│   └── ...
│
├── docs/                        # 项目文档（如 RERANKER_API_MODE_HUGGINGFACE_ANALYSIS.md）
├── env.example                  # 环境变量示例
├── pyproject.toml               # Poetry 依赖与配置
├── poetry.lock                  # 依赖锁定
├── run.py                       # 应用启动脚本
├── update.sh                    # 部署环境：拉代码、杀端口进程、重启 uvicorn
├── run_evaluation.sh             # 检索召回率评估（nohup 后台）
├── README.md                    # 本文件
└── POETRY.md                    # Poetry 使用说明
```

## 📋 目录说明

### `app/` - 主应用目录

这是整个应用的核心目录，包含所有业务代码。

#### `app/main.py`
- **作用**: FastAPI应用的入口文件
- **功能**:
  - 创建FastAPI应用实例
  - 配置CORS中间件
  - 注册API路由
  - 定义根路径和健康检查端点

#### `app/api/` - API路由模块

负责处理所有HTTP请求的路由定义。

- **`app/api/v1/api.py`**: 汇总所有 v1 路由
- **`app/api/v1/endpoints/auth.py`**: 登录、JWT、当前用户
- **`app/api/v1/endpoints/users.py`**: 用户 CRUD
- **`app/api/v1/endpoints/evidence.py`**: 证据检索与推荐（文献级检索、多路召回、rerank 等）
- **`app/api/v1/endpoints/clinical.py`**: 临床推荐
- **`app/api/v1/endpoints/pubmed.py`**: PubMed 检索
- **`app/api/v1/endpoints/vector_store.py`**: 向量库管理
- **`app/api/v1/endpoints/public.py`**: 公开推荐

#### `app/core/` - 核心配置模块

包含应用的核心配置和安全相关功能。

- **`app/core/config.py`**:
  - 从环境变量读取配置
  - 使用Pydantic进行配置验证
  - 包含数据库、JWT、CORS等配置项
- **`app/core/security.py`**:
  - 密码加密和验证（bcrypt）
  - JWT token生成和解析
  - 安全相关的工具函数

#### `app/db/` - 数据库模块

数据库连接和会话管理。

- **`app/db/base.py`**:
  - SQLAlchemy引擎和会话工厂配置
  - 数据库依赖注入函数 `get_db()`
  - ORM基类定义

#### `app/models/` - 数据模型

使用SQLAlchemy定义的ORM模型，对应数据库表结构。

- **`app/models/user.py`**: 用户表的ORM模型定义

#### `app/schemas/` - 数据验证模型

使用Pydantic定义的请求/响应数据模型，用于API数据验证。

- **`app/schemas/user.py`**:
  - `UserCreate`: 创建用户的请求模型
  - `UserUpdate`: 更新用户的请求模型
  - `User`: 用户响应模型
  - `Token`: JWT token响应模型

#### `app/services/` - 业务逻辑层

- **`app/services/user_service.py`**: 用户 CRUD 与认证
- **`app/services/RAG_services/`**: 证据检索与 RAG 流水线
  - **evidence_retriever_service.py**: 检索器初始化与入口
  - **RAG_Model/**: 向量检索、SPLADE/稠密编码、reranker（本地/HTTP/API）、多路召回策略（direct / multi_path 等）
  - **pdf_process/**: PDF 解析与文档抽取
  - **reranker_m3_service/**: 独立 BGE-M3 rerank HTTP 服务（可选部署）
- **evidence_recommend.py / clinical_recommend.py / public_recommend.py**: 推荐与合成逻辑
- **evidence_bias_assessment.py / rct_bias_assessment.py**: 证据偏倚评估

#### `app/utils/` - 工具函数

通用工具函数模块。

- **`app/utils/logger.py`**: 日志配置和初始化

### `tests/` - 测试目录

包含单元测试和集成测试。

- **`tests/test_main.py`**: 主应用的测试示例

### `scripts/` - 脚本工具目录

- **`scripts/init_db.py`**: 数据库初始化，创建表
- **`scripts/evaluate_retrieval_recall.py`**: 检索召回率评估（按问题-DOI JSON 调用检索接口并计算 Top-K 召回率）

## 🚀 快速开始

### 1. 环境要求

- Python 3.10+（项目已配置为 Python 3.10）
- **Poetry**（必需）- 本项目已统一使用 Poetry 进行依赖管理

### 2. 安装依赖

#### ⚠️ 重要：统一使用 Poetry 进行依赖管理

**本项目已统一使用 Poetry 进行依赖管理，不再使用 `requirements.txt`。**

`requirements.txt` 文件已标记为废弃，仅作为参考。所有依赖管理请使用 Poetry。

#### 安装 Poetry

```bash
# 使用 pip 安装 Poetry
pip install poetry

# 或者使用官方安装脚本（推荐）
curl -sSL https://install.python-poetry.org | python3 -

# 验证安装
poetry --version
```

#### 安装项目依赖

**⚠️ 重要：首次安装或更新依赖前，请先确保 packaging 版本正确**

由于 `poetry.lock` 可能锁定旧版本的 packaging，需要先升级 packaging 才能正常运行 Poetry：

```bash
# 步骤 1：确保 packaging 版本正确（Poetry 需要 >= 24.2）
# 如果使用 conda 环境
conda activate open_evidence
pip install "packaging>=24.2,<25.0"
```

```bash
# 步骤 3：安装所有依赖（包括开发依赖）
poetry install

# 只安装生产依赖
poetry install --only=main

# 只安装开发依赖
poetry install --only=dev
```

**如果遇到 packaging 被降级的问题**：

如果 `poetry install` 将 packaging 从 24.2 降级到 23.2，请按以下步骤操作：

```bash
# 1. 先升级 packaging
pip install "packaging>=24.2,<25.0" --force-reinstall

# 2. 重新生成 lock 文件
poetry lock

# 3. 再次安装依赖
poetry install
```

#### 版本升级说明（2025-01-14）

项目已升级到以下版本以解决兼容性问题：

- **FastAPI**: `0.104.1` → `>=0.115.0`（解决与 Pydantic 2.12+ 的兼容性问题）
- **LangChain**: `0.1.x` → `1.1.3`（支持更新的 packaging 版本）
- **LangChain-OpenAI**: `0.1.x` → `0.3.34`
- **LangChain-Community**: `0.0.38` → `0.3.31`
- **NumPy**: `<2.0.0` → `>=1.24.0`（支持 NumPy 2.x）

**注意**：
- `langchain-text-splitters`: 已添加 `^1.1.0`（LangChain 1.x 中文本分割器是独立包，需要单独安装）
- `langchain-huggingface`: 已暂时移除（与 LangChain 1.x 不兼容）
- 如需使用 HuggingFace 嵌入模型，请使用 `langchain_community.embeddings.HuggingFaceEmbeddings`（已在代码中实现兼容导入）

#### 常见问题解决

**问题 1：`No module named 'packaging.licenses'` 或 packaging 被降级**

**原因**：Poetry 需要 packaging >= 24.2，但 `poetry.lock` 可能锁定了旧版本。

**解决方案**：

```bash
# 方法 1：升级 packaging 并重新生成 lock 文件（推荐）
# 1. 升级 packaging
pip install "packaging>=24.2,<25.0" --force-reinstall

# 2. 重新生成 lock 文件
poetry lock

# 3. 安装依赖
poetry install

# 方法 2：如果使用 conda 环境
conda activate open_evidence
pip install "packaging>=24.2,<25.0" --force-reinstall
poetry lock
poetry install
```

**预防措施**：在运行 `poetry install` 之前，先运行 `poetry lock` 确保 lock 文件使用正确的 packaging 版本。

**问题 2：依赖版本冲突**

```bash
# 更新所有依赖到最新兼容版本
poetry update

# 更新特定包
poetry update fastapi langchain

# 查看依赖树
poetry show --tree
```

**问题 3：Poetry 无法运行**

```bash
# 更新 Poetry 到最新版本
pip install --upgrade poetry

# 检查 Poetry 使用的 Python 环境
poetry env info
```

### 3. 配置环境变量

```bash
# 复制环境变量示例文件
cp env.example .env

# 编辑 .env 文件，配置你的数据库和其他设置
# 注意：生产环境务必修改 SECRET_KEY
```

### 4. 初始化数据库

```bash
# 使用提供的初始化脚本
python scripts/init_db.py
```

### 5. 运行应用

#### 使用 Poetry（推荐）

```bash
# 方式1：使用启动脚本
poetry run python run.py

# 方式2：使用uvicorn命令
poetry run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

# 方式3：激活虚拟环境后直接运行
poetry env activate
python run.py

# 注意：Poetry 2.0+ 中，如果 poetry shell 不可用，可以使用：
# poetry env activate（推荐）
# 或者安装 shell 插件：poetry self add poetry-plugin-shell
```
### 6. 已部署服务的更新与重启（`update.sh`）

在服务器上更新代码并重启 uvicorn 可使用自动化脚本 **`update.sh`**（推荐），无需逐条执行 `git pull`、`lsof`、`kill`、`nohup`。

**基本用法：**

```bash
chmod +x update.sh
./update.sh
```

脚本会依次：进入项目目录 → 激活 conda 环境 `open_evidence` → `git pull origin psy` → 结束占用目标端口的进程 → 后台启动 `poetry run uvicorn app.main:app --host 0.0.0.0 --port 19091`，日志写入 `uvicorn.log`。

**可配置环境变量：**

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `PROJECT_DIR` | `/home/medicine/open-evidence-backend` | 项目根目录 |
| `CONDA_ENV` | `open_evidence` | conda 环境名 |
| `GIT_BRANCH` | `psy` | 拉取分支 |
| `PORT` | `19091` | 服务端口（A40 可设为 `8081`，华为云为 `19091`） |
| `LOG_FILE` | `uvicorn.log` | 日志文件名 |

**示例：**

```bash
# 华为云默认（端口 19091）
./update.sh

# A40 服务器：端口 8081，指定 GPU
PORT=8081 CUDA_VISIBLE_DEVICES=7 ./update.sh
# 注意：若需 CUDA_VISIBLE_DEVICES，需在脚本内 nohup 前加上该变量，或先 export 再执行 ./update.sh

# 指定分支与日志
GIT_BRANCH=main LOG_FILE=uvicorn-0205.log ./update.sh
```

若需 `sudo git pull`，请先为当前用户配置仓库写权限，或使用 `sudo -E ./update.sh`（需确保 sudo 下 conda/poetry 可用）。

### 7. 访问 API 文档

启动服务后，访问以下地址查看API文档：

- Swagger UI: http://localhost:8000/api/v1/docs
- ReDoc: http://localhost:8000/api/v1/redoc
- OpenAPI JSON: http://localhost:8000/api/v1/openapi.json

### 8. 检索召回率评估（`run_evaluation.sh`）

使用 **`run_evaluation.sh`** 可对检索接口做召回率评估：按「问题-DOI」JSON 逐条调用检索 API，计算 Top-K 召回率。脚本内部通过 **nohup** 调用 `scripts/evaluate_retrieval_recall.py`，适合长时间后台跑评估。

**使用前请修改脚本内变量：**

- **`PROJECT_ROOT`**：项目根目录（如 `/home/medicine/open-evidence-backend`）
- **`JSON_FILE`**：问题-DOI 标注文件路径（如 `tests/test_retrieval/中国高血压临床实践指南_问题_DOI.json`）
- **`--base-url`**：后端服务地址（如 `http://120.46.150.36:19091` 或 `http://10.148.168.232:8081`）
- **`--output-dir`**：评估结果输出目录（默认 `./evaluation_results`）

**常用参数（在脚本内 nohup 的 `python scripts/evaluate_retrieval_recall.py` 中）：**

| 参数 | 说明 |
|------|------|
| `--json-file` | 问题-DOI JSON 路径 |
| `--base-url` | 后端 API 根地址 |
| `--analysis-types` | 分析类型，如 `PICO "PI-Co" PCC` |
| `--search-types` | 检索类型，如 `research summary` |
| `--retrieval-strategy` | 检索策略：`multi_path` / `direct` 等 |
| `--endpoint` | 评估用端点，如 `complete_evaluate` |
| `--doc-result-filter-threshold` | 文档级分数阈值（如 0.55） |
| `--chunk-result-filter-threshold` | 区块级分数阈值（如 0.55） |
| `--evaluate_guideline` | 是否评估 guideline，`True`/`False` |

**运行方式：**

```bash
# 1. 按需编辑 run_evaluation.sh 中的 PROJECT_ROOT、JSON_FILE、--base-url 等
# 2. 赋予执行权限并运行（后台执行，输出到 evaluation_results/nohup_direct_rerank_evaluate.out）
chmod +x run_evaluation.sh
./run_evaluation.sh

# 查看进程
ps -p <PID>

# 查看日志
tail -f evaluation_results/nohup_direct_rerank_evaluate.out
tail -f evaluation.log

# 停止评估
kill <PID>
```

评估结果与日志会写入 `--output-dir` 和项目根目录下的 `evaluation.log`。

## ⚙️ 配置说明

### 环境变量配置

在 `.env` 文件中配置以下变量：

#### 基础配置
- `PROJECT_NAME`: 项目名称
- `VERSION`: 版本号
- `API_V1_STR`: API版本前缀（默认：`/api/v1`）

#### 服务器配置
- `HOST`: 服务器监听地址（默认：`0.0.0.0`）
- `PORT`: 服务器端口（默认：`8000`）
- `DEBUG`: 调试模式（默认：`False`）

#### CORS配置
- `BACKEND_CORS_ORIGINS`: 允许的跨域来源，多个用逗号分隔
  - 示例：`http://localhost:3000,http://localhost:8080`

#### 数据库配置
- `DATABASE_URL`: 数据库连接字符串
  - SQLite: `sqlite:///./app.db`
  - MySQL: `mysql+pymysql://user:password@localhost:3306/dbname`
  - PostgreSQL: `postgresql://user:password@localhost:5432/dbname`

#### JWT配置
- `SECRET_KEY`: JWT签名密钥（**生产环境务必修改**）
- `ALGORITHM`: JWT算法（默认：`HS256`）
- `ACCESS_TOKEN_EXPIRE_MINUTES`: Token过期时间（分钟）

#### 日志配置
- `LOG_LEVEL`: 日志级别（`DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`）

## 📝 使用示例

### 创建用户

```bash
curl -X POST "http://localhost:8000/api/v1/users/" \
  -H "Content-Type: application/json" \
  -d '{
    "email": "user@example.com",
    "username": "testuser",
    "password": "password123"
  }'
```

### 用户登录

```bash
curl -X POST "http://localhost:8000/api/v1/auth/login" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "username=testuser&password=password123"
```

### 获取当前用户信息

```bash
curl -X GET "http://localhost:8000/api/v1/auth/me" \
  -H "Authorization: Bearer YOUR_ACCESS_TOKEN"
```

### 获取用户列表

```bash
curl -X GET "http://localhost:8000/api/v1/users/" \
  -H "Authorization: Bearer YOUR_ACCESS_TOKEN"
```

## 🧪 运行测试

#### 使用 Poetry

```bash
# 运行所有测试
poetry run pytest

# 运行特定测试文件
poetry run pytest tests/test_main.py

# 显示详细输出
poetry run pytest -v

# 显示覆盖率
poetry run pytest --cov=app
```

## 📦 依赖说明

主要依赖包及其作用：

- **fastapi**: Web框架
- **uvicorn**: ASGI服务器
- **sqlalchemy**: ORM框架
- **pydantic**: 数据验证
- **python-jose**: JWT处理
- **passlib**: 密码加密
- **pytest**: 测试框架

### 依赖管理

**⚠️ 重要：本项目已统一使用 Poetry 进行依赖管理，`requirements.txt` 已废弃。**

所有依赖定义在 `pyproject.toml` 中，请使用 Poetry 命令管理依赖。

#### Poetry 常用命令

```bash
# 添加新依赖
poetry add package-name

# 添加特定版本的依赖
poetry add "package-name>=1.0.0,<2.0.0"

# 添加开发依赖
poetry add --group dev package-name

# 更新所有依赖到最新兼容版本
poetry update

# 更新特定包
poetry update fastapi langchain

# 查看已安装的包
poetry show

# 查看依赖树
poetry show --tree

# 查看特定包的详细信息
poetry show package-name

# 导出 requirements.txt（用于 Docker 等场景）
poetry export -f requirements.txt --output requirements.txt --without-hashes

# 移除依赖
poetry remove package-name

# 锁定依赖版本（自动执行）
poetry lock

# 检查依赖冲突
poetry check
```

#### 依赖版本说明

完整依赖列表和版本约束请查看 `pyproject.toml`。

主要依赖版本：
- **FastAPI**: `^0.115.0`（支持 Pydantic 2.12+）
- **Pydantic**: `^2.5.0`
- **LangChain**: `^1.0.0`
- **NumPy**: `>=1.24.0`（支持 2.x）
- **SQLAlchemy**: `^2.0.23`

#### 从 requirements.txt 迁移

如果你之前使用 `pip install -r requirements.txt`，请切换到 Poetry：

```bash
# 1. 安装 Poetry（如果尚未安装）
pip install poetry

# 2. 安装项目依赖
poetry install

# 3. 使用 Poetry 运行命令
poetry run python run.py
```

**注意**：`requirements.txt` 文件已标记为废弃，仅作为参考。所有依赖管理应通过 Poetry 进行。

## 🔒 安全注意事项

1. **生产环境配置**:
   - 务必修改 `SECRET_KEY` 为强随机字符串
   - 设置 `DEBUG=False`
   - 使用强密码的数据库连接

2. **密码安全**:
   - 使用bcrypt进行密码加密
   - 不要在日志中记录密码

3. **JWT安全**:
   - 设置合理的token过期时间
   - 使用HTTPS传输token

## 🔄 版本升级历史

### 2025-01-14：主要依赖版本升级

为了解决 FastAPI 与 Pydantic 2.12+ 的兼容性问题，项目进行了大规模依赖升级。

#### 升级内容

| 包名 | 旧版本 | 新版本 | 说明 |
|------|--------|--------|------|
| FastAPI | 0.104.1 | >=0.115.0 | 解决 `AttributeError: 'FieldInfo' object has no attribute 'in_'` |
| Uvicorn | 0.24.0 | >=0.32.0 | 配合 FastAPI 升级 |
| LangChain | 0.1.x | 1.1.3 | 支持更新的 packaging 版本 |
| LangChain-OpenAI | 0.1.x | 0.3.34 | 兼容 LangChain 1.x |
| LangChain-Community | 0.0.38 | 0.3.31 | 兼容 LangChain 1.x |
| LangChain-Text-Splitters | - | ^1.1.0 | LangChain 1.x 中文本分割器是独立包 |
| Sentence-Transformers | - | ^5.2.0 | HuggingFaceEmbeddings 依赖（用于 BGE-M3 等嵌入模型） |
| Packaging | 23.2 | >=24.2,<26.0 | 明确指定版本，避免被降级 |
| NumPy | <2.0.0 | >=1.24.0 | 支持 NumPy 2.x |

#### 已移除的依赖

- `langchain-huggingface`: 暂时移除（与 LangChain 1.x 不兼容，使用 `langchain_community.embeddings.HuggingFaceEmbeddings` 替代）

#### 升级后需要执行的命令

```bash
# 1. 确保 Poetry 和 packaging 版本正确
pip install --upgrade poetry
pip install "packaging>=24.2,<26.0"

# 2. 更新依赖
poetry update

# 3. 如果遇到依赖冲突，可以尝试清理后重新安装
poetry lock
poetry install
```

#### 代码兼容性

LangChain 1.x 与 0.1.x 存在 API 差异，项目代码已更新以兼容 LangChain 1.x：

- **文本分割器**：从 `langchain.text_splitter` 改为 `langchain_text_splitters`（独立包）
- **向量存储和嵌入**：使用 `langchain_community.vectorstores` 和 `langchain_openai`
- **HuggingFace 嵌入**：使用 `langchain_community.embeddings.HuggingFaceEmbeddings`（替代 `langchain-huggingface`）
- 部分导入路径可能发生变化，请参考 [LangChain 迁移指南](https://python.langchain.com/docs/migration/)

**注意**：项目代码已实现向后兼容的导入方式，支持 LangChain 0.1.x 和 1.x 版本。

## 🛠️ 开发建议

1. **添加新模型**:
   - 在 `app/models/` 中定义ORM模型
   - 在 `app/schemas/` 中定义对应的Pydantic模型
   - 在 `app/services/` 中实现业务逻辑
   - 在 `app/api/v1/endpoints/` 中创建API端点

2. **代码规范**:

   - **Black** - 代码格式化工具
     - **作用**：自动格式化 Python 代码，统一代码风格（缩进、换行、引号等）
     - **特点**：不可配置（"不妥协的代码格式化器"），确保团队代码风格一致
     - **使用**：
       ```bash
       poetry run black app/  # 格式化代码
       poetry run black --check app/  # 只检查不修改
       ```

   - **Flake8** - 代码风格和错误检查工具
     - **作用**：检查代码是否符合 PEP 8 规范，发现潜在的代码错误和风格问题
     - **检查内容**：
       - 代码风格（行长度、空格使用等）
       - 语法错误和未使用的变量
       - 代码复杂度
       - 导入顺序
     - **使用**：
       ```bash
       poetry run flake8 app/  # 检查代码
       poetry run flake8 app/ --max-line-length=88  # 自定义行长度
       ```

   - **MyPy** - 静态类型检查工具
     - **作用**：检查 Python 代码的类型注解是否正确，发现类型相关的错误
     - **功能**：
       - 验证函数参数和返回值的类型
       - 检查变量类型使用是否正确
       - 在运行前发现类型不匹配的问题
     - **使用**：
       ```bash
       poetry run mypy app/  # 类型检查
       poetry run mypy app/ --ignore-missing-imports  # 忽略缺失的导入
       ```

   **三者配合使用**：
   - `black` 负责格式化（自动修复）
   - `flake8` 负责风格检查（发现问题）
   - `mypy` 负责类型检查（提高代码质量）

3. **测试**:
   - 为新功能编写测试
   - 保持测试覆盖率

## 📚 相关资源

- [FastAPI官方文档](https://fastapi.tiangolo.com/)
- [SQLAlchemy文档](https://docs.sqlalchemy.org/)
- [Pydantic文档](https://docs.pydantic.dev/)
- [Poetry官方文档](https://python-poetry.org/docs/)
- 详细 Poetry 使用指南请查看 [POETRY.md](POETRY.md)
