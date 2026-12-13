#!/bin/bash
# 每交易日 16:00 兜底执行 S4.5 日终核验与 eod_done 标记（若 15:01 已完成则幂等复核）
DOW=$(date +%u); [ "$DOW" -gt 5 ] && exit 0
cd /Users/huaichuaibeimeng/claude-projects/sim-portfolio || exit 1
M="data/eod_done/$(date +%Y%m%d)"
if [ ! -f "$M" ]; then
  /opt/homebrew/bin/python3.13 scripts/s45_eod_closeout.py >> /tmp/s45_eod_closeout.log 2>&1
fi
