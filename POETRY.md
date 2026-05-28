# Poetry 使用指南

本项目使用 Poetry 进行依赖管理。Poetry 是一个现代化的 Python 依赖管理和打包工具。

## 为什么使用 Poetry？

1. **依赖解析**：自动解决依赖冲突
2. **锁定文件**：`poetry.lock` 确保所有环境使用相同版本的依赖
3. **虚拟环境管理**：自动创建和管理虚拟环境
4. **项目配置**：所有配置集中在 `pyproject.toml`
5. **更清晰的依赖分组**：区分生产依赖和开发依赖

## 安装 Poetry

### macOS/Linux

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

### Windows

```powershell
(Invoke-WebRequest -Uri https://install.python-poetry.org -UseBasicParsing).Content | python -
```

### 使用 pip 安装

```bash
pip install poetry
```

### 验证安装

```bash
poetry --version
```

## 基本使用

### 1. 安装项目依赖

```bash
# 安装所有依赖（包括开发依赖）
poetry install

# 只安装生产依赖
poetry install --only=main

# 只安装开发依赖
poetry install --only=dev
```

### 2. 配置虚拟环境

```bash
# 在项目目录创建虚拟环境（推荐）
poetry config virtualenvs.in-project true

# 查看配置
poetry config --list
```

### 3. 激活虚拟环境

```bash
# 方式1：激活虚拟环境（Poetry 2.0+ 推荐）
poetry env activate

# 方式2：使用 shell 命令（需要安装插件）
# 如果 poetry shell 不可用，先安装插件：
poetry self add poetry-plugin-shell
# 然后使用：
poetry shell

# 方式3：直接运行命令（无需激活，推荐）
poetry run python run.py
poetry run pytest
```

> **注意**：Poetry 2.0.0 及以后版本，`shell` 命令不再默认安装。推荐使用 `poetry env activate` 或直接使用 `poetry run` 命令。

### 4. 添加依赖

```bash
# 添加生产依赖
poetry add fastapi

# 添加开发依赖
poetry add --group dev pytest

# 添加特定版本
poetry add "fastapi>=0.100.0,<0.105.0"
```

### 5. 更新依赖

```bash
# 更新所有依赖到最新兼容版本
poetry update

# 更新特定包
poetry update fastapi

# 查看可更新的包
poetry show --outdated
```

### 6. 移除依赖

```bash
poetry remove package-name
```

### 7. 查看依赖

```bash
# 查看所有已安装的包
poetry show

# 查看特定包的信息
poetry show fastapi

# 查看依赖树
poetry show --tree
```


## 项目结构

- `pyproject.toml`：项目配置和依赖定义
- `poetry.lock`：依赖锁定文件（自动生成，应提交到版本控制）

## 常见问题

### Q: 如何切换 Python 版本？

```bash
# 设置项目使用的 Python 版本
poetry env use python3.10

# 查看当前环境信息
poetry env info
```

### Q: 如何删除虚拟环境？

```bash
# 删除当前项目的虚拟环境
poetry env remove python3.10

# 或删除所有 Poetry 管理的虚拟环境
poetry env remove --all
```

### Q: 如何在不激活虚拟环境的情况下运行命令？

```bash
# 使用 poetry run
poetry run python run.py
poetry run pytest
poetry run black app/
```

### Q: 如何查看虚拟环境路径？

```bash
poetry env info --path
```

## 更多资源

- [Poetry 官方文档](https://python-poetry.org/docs/)
- [Poetry GitHub](https://github.com/python-poetry/poetry)

