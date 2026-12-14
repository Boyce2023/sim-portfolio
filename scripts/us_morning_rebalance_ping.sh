#!/bin/bash
# 每交易日 09:30 投递美股慢账盘后复核指令 (2026-10-29 收口至 Antigravity 原生唤醒链路 + 慢账规则对齐)
# 用法: bash us_morning_rebalance_ping.sh [--dry-run]

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY_RUN=1
else
  DOW=$(date +%u)
  [ "$DOW" -gt 5 ] && exit 0
  # 周一早上对应上周五美股收盘; 先机械更新活表与跳涨底稿, 失败不阻塞复核投递
  LOG=/tmp/us_track_daily.log
  /Users/huaichuaibeimeng/.local/bin/uv run --quiet --with yfinance --with openpyxl --with pandas python "$HOME/claude-projects/sim-portfolio/scripts/us_track_daily.py" >> "$LOG" 2>&1
  rc=$?; [ $rc -ne 0 ] && echo "$(date) us_track_daily FAILED rc=$rc" >> "$LOG"
  /Users/huaichuaibeimeng/.local/bin/uv run --quiet --with yfinance --with openpyxl --with pandas python "$HOME/claude-projects/sim-portfolio/scripts/us_jump_judge_prep.py" >> "$LOG" 2>&1
  rc=$?; [ $rc -ne 0 ] && echo "$(date) us_jump_judge_prep FAILED rc=$rc" >> "$LOG"
fi

/opt/homebrew/bin/python3 - "$DRY_RUN" <<'PY'
import datetime
import json
import os
import subprocess
import sys

dry_run = sys.argv[1] == "1"
now = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
inbox_dir = os.path.expanduser("~/.claude/session-inbox")
reg_us = os.path.expanduser("~/.claude/session-registry/us.json")
agy_bin = "/Users/huaichuaibeimeng/.gemini/bin/agy"

us_msg = (
    "【每日必备·美股慢账复核与调仓裁决】按最近一个已收盘美股交易日执行（遵守第11条前台彻底静默）："
    "①股票级收盘完备性硬校验：跑 `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/price_gap_guard.py`（退出码 0=全持仓收盘完备放行，宏观期货日历差异仅软提示；1=持仓个股缺口则中止；2=守卫异常）。"
    "②反处置效应论点盲审与 T19 SLA：跑 `/opt/homebrew/bin/python3.13 sim-portfolio/scripts/us_thesis_review.py`（隐藏成本价，核验慢账三问与 48h T19 SLA；跌破-12%仅触发论点复核，绝不自动止损）。"
    "③V4/过时队列与新叙事接棒：核查 `sim-portfolio/data/us_v4_live/weekly_v4_portfolio_peer_brief.md`、`sim-portfolio/data/us_stale_model_priority_latest.json`、`news-dashboard/output/_narrative_labels.json` 近 3 日「需要判断」条目及 `pick`/`research` 发来的三行决策卡，写入 `sim-portfolio/data/t19_verdicts.jsonl` 明确二元裁决，禁写「继续观察」。"
    "④保存与静默记录：将当日裁决写入 `research-notes/us-database/YYYY-MM-DD_调仓裁决.md` 并走 `fs-reply.sh` 记账（严守 T0：未经 Buwen 本轮明示「执行/go」绝不下单）。"
    "⑤隔夜美股同步 research 与 pick：仅在上一夜为美股交易日时，将隔夜指数/美债/板块轮动与重大催化精炼错峰同步 research 与 pick（标明无需回复）。"
    "幂等保护：若今日已对同一美股收盘日完成复核并保存则忽略本条。"
)

rec = {
    "ts": now,
    "from": "us-morning-rebalance-cron",
    "kind": "task",
    "instruction": us_msg,
}

conv_id = None
if os.path.exists(reg_us):
    try:
        with open(reg_us, encoding="utf-8") as f:
            conv_id = json.load(f).get("conversation_id")
    except Exception:
        conv_id = None

if dry_run:
    print(f"[dry-run] target_conv_id={conv_id} agy_exists={os.path.exists(agy_bin)}")
    print(json.dumps(rec, ensure_ascii=False, indent=2))
    sys.exit(0)

delivered = False
if conv_id and os.path.exists(agy_bin):
    try:
        _sr = os.path.expanduser("~/.claude/session-remote")
        if _sr not in sys.path: sys.path.insert(0, _sr)
        import agy_agentapi_helper as _ah
        delivered, _ = _ah.send_message(conv_id, us_msg, title="美股早盘复核", retries=2, timeout=30)
    except Exception:
        delivered = False

os.makedirs(os.path.join(inbox_dir, "_consumed"), exist_ok=True)
if delivered:
    rec["delivered_via"] = "agy_agentapi"
    with open(os.path.join(inbox_dir, "_consumed", "us.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"morning rebalance ping delivered directly to {conv_id}")
else:
    with open(os.path.join(inbox_dir, "us.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print("morning rebalance ping queued to us.jsonl fallback for inbox-watchdog")
PY
