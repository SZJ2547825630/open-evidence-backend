#!/usr/bin/env bash
# 依次校验与 run_recommend_guideline_batches.sh 相同两份问题对应的跑批结果。
# 等价于: python tests/check_recommend_result.py --guideline-batches
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"
"$PY" tests/check_recommend_result.py --guideline-batches --delete-errors "$@"
