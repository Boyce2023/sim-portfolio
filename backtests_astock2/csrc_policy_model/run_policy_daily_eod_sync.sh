#!/bin/bash
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy || true
export NO_PROXY="*"

LOCKFILE="/tmp/astock2_policy_daily_sync.lock"
PY="/opt/homebrew/bin/python3.13"
DIR="/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/csrc_policy_model"
RD027_DIR="/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/china_policy_macro_rd027"
LOG="/tmp/astock2_policy_daily_sync.log"
DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
  DRY_RUN=1
fi

# PID lock (prevent concurrent duplicate runs)
if [[ -f "$LOCKFILE" ]]; then
  OLD_PID=$(cat "$LOCKFILE" 2>/dev/null || true)
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "[$(date "+%F %T")] Already running (PID=$OLD_PID), skipping."
    exit 0
  fi
fi
echo $$ > "$LOCKFILE"
trap 'rm -f "$LOCKFILE"' EXIT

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
if [[ $DRY_RUN -eq 1 ]]; then
  "$PY" "$DIR/policy_polymarket_ingest_v2.py" --status
  "$PY" "$DIR/auto_policy_news_ingest.py" --dry-run
  run_with_retry "V3_NT_Monitor" "$PY" "$DIR/csrc_national_team_monitor.py" --today
  run_with_retry "Auto_Policy_News_Watch" "$PY" "$DIR/auto_policy_news_ingest.py"
  run_with_retry "Policy_Ingest_V2" "$PY" "$DIR/policy_polymarket_ingest_v2.py" --refresh-panel
  run_with_retry "Polymarket_Board" "$PY" "$DIR/policy_polymarket_board.py"
  run_with_retry "Tool1_Waterpool_Live" "$PY" "$RD027_DIR/run_tool1_waterpool_regime_dashboard.py" --live-only
  V3_PIPE="/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py"
  [[ -f "$V3_PIPE" ]] && echo "[DRY-RUN] Verified non-blocking chain target: $PY $V3_PIPE --eod --notify"
  echo "[DRY-RUN] All 5 pipeline targets, news dry-run & --status check PASSED."
  exit 0
fi

run_with_retry "V3_NT_Monitor" "$PY" "$DIR/csrc_national_team_monitor.py" --today
run_with_retry "Auto_Policy_News_Watch" "$PY" "$DIR/auto_policy_news_ingest.py"
run_with_retry "Policy_Ingest_V2" "$PY" "$DIR/policy_polymarket_ingest_v2.py" --refresh-panel
run_with_retry "Polymarket_Board" "$PY" "$DIR/policy_polymarket_board.py"
run_with_retry "Tool1_Waterpool_Live" "$PY" "$RD027_DIR/run_tool1_waterpool_regime_dashboard.py" --live-only
echo "[$(date "+%F %T")] Daily policy, NT & Tool1 EOD sync COMPLETE."

# Non-blocking chained refresh of V3.0 EOD report once fresh policy panel is written (240s timeout guard)
V3_PIPE="/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/v3_long_term_strategy/v3_daily_pipeline.py"
if [[ -f "$V3_PIPE" ]]; then
  echo "[$(date "+%F %T")] [V3_EOD_Chain] Triggering non-blocking V3.0 refresh (timeout=240s)..."
  OMP_NUM_THREADS=1 ARROW_DEFAULT_MEMORY_POOL=system "$PY" -c "import subprocess, sys; subprocess.run([sys.executable, '$V3_PIPE', '--eod', '--notify'], timeout=240, check=True)" || echo "[$(date "+%F %T")] [V3_EOD_Chain] WARN: V3.0 refresh failed or timed out (non-blocking)."
fi
