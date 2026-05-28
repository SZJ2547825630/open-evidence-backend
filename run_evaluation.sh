#!/bin/bash
# 检索召回率评估脚本 - nohup 运行命令

# 设置项目根目录（根据实际情况修改）
PROJECT_ROOT="/Users/pppsy/code/python/open-evidence-backend"
cd "$PROJECT_ROOT" || exit 1

# 激活虚拟环境（如果有的话，根据实际情况修改或删除）
# source venv/bin/activate
# 或者
# source .venv/bin/activate

# 设置 JSON 文件路径
JSON_FILE="/Users/pppsy/code/python/open-evidence-backend/tests/test_retrieval/中国高血压临床实践指南_问题_DOI.json"

# 设置输出目录（可选，默认为当前目录）
OUTPUT_DIR="./evaluation_results"

# 创建输出目录
mkdir -p "$OUTPUT_DIR"
# --base-url "http://120.46.150.36:19091" \
#--base-url "http://10.148.168.232:8081" \
# 运行评估脚本（使用 nohup 后台运行）
nohup python scripts/evaluate_retrieval_recall.py \
    --json-file "$JSON_FILE" \
    --base-url "http://120.46.150.36:19091" \
    --analysis-types PICO "PI-Co" PCC \
    --search-types research summary \
    --output-dir "$OUTPUT_DIR" \
    --evaluate_guideline True \
    --retrieval-strategy direct \
    --endpoint complete_evaluate \
    --doc-result-filter-threshold 0.55 \
    --chunk-result-filter-threshold 0.55 \
    > "$OUTPUT_DIR/nohup_direct_rerank_evaluate_true.out" 2>&1 &

#nohup python scripts/evaluate_retrieval_recall.py \
#    --json-file "$JSON_FILE" \
#    --base-url "http://10.148.168.232:8081" \
#    --analysis-types PICO "PI-Co" PCC \
#    --search-types research summary \
#    --output-dir "$OUTPUT_DIR" \
#    --evaluate_guideline False \
#    --retrieval-strategy direct \
#    --endpoint complete_evaluate \
#    --doc-result-filter-threshold 0.55 \
#    --chunk-result-filter-threshold 0.55 \
#    > "$OUTPUT_DIR/nohup_direct_rerank_evaluate.out" 2>&1 &
#  --retrieval-strategy direct \
# --endpoint complete_evaluate \
#    --doc-result-filter-threshold 0.5 \
#    --sparse-retrieval-method splade \
#    --chunk-result-filter-threshold 0.65 \
# 获取进程 ID
PID=$!
echo "评估脚本已在后台运行，进程 ID: $PID"
echo "输出日志文件: $OUTPUT_DIR/nohup.out"
echo "评估日志文件: evaluation.log"
echo ""
echo "查看运行状态: ps -p $PID"
echo "查看输出日志: tail -f $OUTPUT_DIR/nohup.out"
echo "停止进程: kill $PID"

