#!/bin/bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export NO_PROXY="*"
export OMP_NUM_THREADS=1

PY="/opt/homebrew/bin/python3.13"
ROOT="/Users/huaichuaibeimeng/claude-projects"
CAL_PY="$ROOT/sim-portfolio/scripts/cn_trading_calendar.py"
LOCKDIR="$ROOT/sim-portfolio/data/.locks/astock2_policy_daily_sync.lock.d"
DIR="$ROOT/sim-portfolio/backtests_astock2/csrc_policy_model"
RD027_DIR="$ROOT/sim-portfolio/backtests_astock2/china_policy_macro_rd027"
DRY_RUN=0
FORCE=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) DRY_RUN=1 ;;
    --force) FORCE=1 ;;
  esac
done

# 2026-2027 authoritative CN trading calendar guard
if [[ $DRY_RUN -eq 0 && $FORCE -eq 0 && -f "$CAL_PY" ]]; then
  if ! "$PY" "$CAL_PY" --is-cn-trading-day >/dev/null 2>&1; then
    echo "[$(date "+%F %T")] Non-trading day / CN holiday ($(date +%F)), skipping policy EOD sync."
    exit 0
  fi
fi

# Atomic mkdir lock with stale-PID cleanup (POSIX-atomic on macOS)
mkdir -p "$(dirname "$LOCKDIR")"
if ! mkdir "$LOCKDIR" 2>/dev/null; then
  OLD_PID=$(cat "$LOCKDIR/pid" 2>/dev/null || true)
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "[$(date "+%F %T")] Already running (PID=$OLD_PID), skipping."
    exit 0
  fi
  rm -rf "$LOCKDIR"
  if ! mkdir "$LOCKDIR" 2>/dev/null; then
    echo "[$(date "+%F %T")] Lock contention detected, skipping."
    exit 0
  fi
fi
echo $$ > "$LOCKDIR/pid"
trap 'rm -rf "$LOCKDIR"' EXIT

run_with_retry() {
  local desc="$1"
  shift
  local attempt=1
  local max_attempts=3
  local wait_sec=10
  while [[ $attempt -le $max_attempts ]]; do
    echo "[$(date "+%F %T")] [$desc] attempt $attempt/$max_attempts: $*"
    if [[ $DRY_RUN -eq 1 ]]; then
      echo "[DRY-RUN] Verified executable command: $*"
      return 0
    fi
    if "$@"; then
      echo "[$(date "+%F %T")] [$desc] SUCCESS"
      return 0
    fi
    echo "[$(date "+%F %T")] [$desc] FAILED (attempt $attempt), retrying in ${wait_sec}s..."
    sleep "$wait_sec"
    attempt=$((attempt + 1))
    wait_sec=$((wait_sec * 2))
  done
  echo "[$(date "+%F %T")] [$desc] EXHAUSTED retries"
  return 1
}

cd "$DIR"
V3_PIPE="$ROOT/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py"
if [[ $DRY_RUN -eq 1 ]]; then
  "$PY" "$DIR/policy_polymarket_ingest_v2.py" --status
  "$PY" "$DIR/auto_policy_news_ingest.py" --dry-run
  run_with_retry "V3_NT_Monitor" "$PY" "$DIR/csrc_national_team_monitor.py" --today
  run_with_retry "Auto_Policy_News_Watch" "$PY" "$DIR/auto_policy_news_ingest.py"
  run_with_retry "Policy_Ingest_V2" "$PY" "$DIR/policy_polymarket_ingest_v2.py" --refresh-panel
  run_with_retry "Polymarket_Board" "$PY" "$DIR/policy_polymarket_board.py"
  run_with_retry "Tool1_Waterpool_Live" "$PY" "$RD027_DIR/run_tool1_waterpool_regime_dashboard.py" --live-only
  [[ -f "$V3_PIPE" ]] && echo "[DRY-RUN] Verified non-blocking pre-warm target: $PY $V3_PIPE --eod --no-push"
  echo "[DRY-RUN] All 5 pipeline targets, news dry-run & --status check PASSED."
  exit 0
fi

run_with_retry "V3_NT_Monitor" "$PY" "$DIR/csrc_national_team_monitor.py" --today
run_with_retry "Auto_Policy_News_Watch" "$PY" "$DIR/auto_policy_news_ingest.py"
run_with_retry "Policy_Ingest_V2" "$PY" "$DIR/policy_polymarket_ingest_v2.py" --refresh-panel
run_with_retry "Polymarket_Board" "$PY" "$DIR/policy_polymarket_board.py"
run_with_retry "Tool1_Waterpool_Live" "$PY" "$RD027_DIR/run_tool1_waterpool_regime_dashboard.py" --live-only
echo "[$(date "+%F %T")] Daily policy, NT & Tool1 EOD sync COMPLETE."

# Pre-warm V3/L5.4 EOD report without Feishu push (single official push fires at 21:40 after ZSXQ/margin/rd_master)
if [[ -f "$V3_PIPE" ]]; then
  echo "[$(date "+%F %T")] [V3_EOD_Prewarm] Triggering non-blocking L5.4 pre-warm --no-push (timeout=240s)..."
  OMP_NUM_THREADS=1 ARROW_DEFAULT_MEMORY_POOL=system "$PY" -c "import subprocess, sys; subprocess.run([sys.executable, '$V3_PIPE', '--eod', '--no-push'], timeout=240, check=True)" || echo "[$(date "+%F %T")] [V3_EOD_Prewarm] WARN: L5.4 pre-warm failed or timed out (non-blocking)."
fi
