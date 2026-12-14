#!/bin/bash
# 每周五 15:10 执行产品树涨跌追踪（日志持久化至 ~/buwen-data/logs/us/）
set -u
RC=0
LOG_DIR="$HOME/buwen-data/logs/us"
mkdir -p "$LOG_DIR"
BATCH_LOG="$LOG_DIR/us_friday_batch.log"
TREE_LOG="$LOG_DIR/tree_tracker.log"

PYTHON_BIN="$HOME/buwen-data/venv/prod/bin/python"
[ -x "$PYTHON_BIN" ] || PYTHON_BIN="/opt/homebrew/bin/python3.13"

echo "=== [$(date '+%F %T')] us_friday_batch start ===" >> "$BATCH_LOG"

cd /Users/huaichuaibeimeng/claude-projects/sim-portfolio
"$PYTHON_BIN" /Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts/tree_tracker.py >> "$TREE_LOG" 2>&1
rc=$?
echo "[$(date '+%F %T')] tree-tracker rc=$rc" >> "$BATCH_LOG"
[ $rc -ne 0 ] && RC=$rc

exit $RC
