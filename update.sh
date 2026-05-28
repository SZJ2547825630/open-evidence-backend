#!/usr/bin/env bash
#
# 自动化更新并重启 open-evidence-backend 服务
# 流程：进入项目目录 -> 激活 conda -> git pull -> 结束占用端口的进程 -> 后台启动 uvicorn
#
# 用法：
#   ./update.sh              # 使用默认项目目录与分支
#   PROJECT_DIR=/path/to/repo ./update.sh
#   GIT_BRANCH=main ./update.sh
#

set -e

# 可配置变量（可通过环境变量覆盖）
PROJECT_DIR="${PROJECT_DIR:-/home/medicine/open-evidence-backend}"
CONDA_ENV="${CONDA_ENV:-open_evidence}"
GIT_BRANCH="${GIT_BRANCH:-psy}"
PORT="${PORT:-19091}"
LOG_FILE="${LOG_FILE:-uvicorn.log}"

# 若在仓库内执行，可自动使用脚本所在目录为项目目录
if [[ -z "${PROJECT_DIR}" ]] || [[ ! -d "${PROJECT_DIR}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  if [[ -f "${SCRIPT_DIR}/pyproject.toml" ]] && [[ -d "${SCRIPT_DIR}/app" ]]; then
    PROJECT_DIR="${SCRIPT_DIR}"
  fi
fi

if [[ ! -d "${PROJECT_DIR}" ]]; then
  echo "错误: 项目目录不存在: ${PROJECT_DIR}"
  echo "请设置环境变量 PROJECT_DIR 或在该仓库目录下执行 ./update.sh"
  exit 1
fi

cd "${PROJECT_DIR}"
echo "项目目录: ${PROJECT_DIR}"

# 激活 conda（若已激活则跳过）
if [[ -z "${CONDA_DEFAULT_ENV}" ]] || [[ "${CONDA_DEFAULT_ENV}" != "${CONDA_ENV}" ]]; then
  if [[ -n "${CONDA_EXE}" ]]; then
    source "$(dirname "${CONDA_EXE}")/../etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV}"
  else
    echo "警告: 未检测到 conda，将使用当前 shell 环境执行后续命令"
  fi
fi
echo "Conda 环境: ${CONDA_DEFAULT_ENV:-$CONDA_ENV}"

# 拉取代码
echo "执行: git pull origin ${GIT_BRANCH}"
git pull origin "${GIT_BRANCH}"

# 结束占用端口的进程
PIDS=$(lsof -ti :"${PORT}" 2>/dev/null || true)
if [[ -n "${PIDS}" ]]; then
  echo "结束占用端口 ${PORT} 的进程: ${PIDS}"
  echo "${PIDS}" | xargs kill -9 2>/dev/null || true
  sleep 1
else
  echo "端口 ${PORT} 未被占用，无需结束进程"
fi

# 后台启动 uvicorn（每次覆盖日志，如需按日期可设置 LOG_FILE="uvicorn-$(date +%Y%m%d).log"）
echo "启动服务: nohup poetry run uvicorn app.main:app --host 0.0.0.0 --port ${PORT} > ${LOG_FILE} 2>&1 &"
nohup poetry run uvicorn app.main:app --host 0.0.0.0 --port "${PORT}" > "${LOG_FILE}" 2>&1 &
NEW_PID=$!
echo "服务已在后台启动，PID: ${NEW_PID}，日志: ${PROJECT_DIR}/${LOG_FILE}"
echo "检查端口: lsof -i :${PORT}"
