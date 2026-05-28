#!/usr/bin/env bash
# 依次对 guideline_questions_only 与 guideline_sub_questions_only 运行推荐接口测试；
# 结果与进度分别写入 tests/data/test_recommend_runs/<文件名不含扩展名>/ 下。
# 跑完后校验: ./tests/check_recommend_guideline_batches.sh 或 python tests/check_recommend_result.py --guideline-batches
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python3}"
"$PY" tests/test_recommend.py --question-file tests/data/guideline_questions_only.json "$@"
"$PY" tests/test_recommend.py --question-file tests/data/guideline_sub_questions_only.json "$@"
