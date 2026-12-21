#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/Users/huaichuaibeimeng/.local/bin:/usr/local/bin:/usr/bin:/bin"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

ROOT="/Users/huaichuaibeimeng/claude-projects"
DIR="${ROOT}/sim-portfolio/backtests_astock2/l3_track_analyst_prod"
PY="/opt/homebrew/bin/python3.13"
CAL_PY="${ROOT}/sim-portfolio/scripts/cn_trading_calendar.py"

SLOT="${1:-auto}"
EXTRA_ARGS=("${@:2}")
HHMM=$(date +%H%M)

if [[ -f "${CAL_PY}" ]]; then
  if ! "${PY}" "${CAL_PY}" --is-cn-trading-day >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] Non-trading day / CN holiday, skip L3 track analyst."
    exit 0
  fi
fi

if [[ "${SLOT}" == "auto" ]]; then
  if (( 10#$HHMM < 920 )); then
    SLOT="morning"
  elif (( 10#$HHMM < 1200 )); then
    SLOT="auction"
  else
    SLOT="eod"
  fi
fi

if [[ "${SLOT}" == "eod" ]]; then
  ML_REFRESH="${ROOT}/sim-portfolio/backtests_astock/v3_long_term_strategy/refresh_mainline_wave_elo_daily.py"
  if [[ -f "${ML_REFRESH}" ]]; then
    "${PY}" "${ML_REFRESH}" || echo "[$(date '+%F %T')] [WARN] mainline/wave_elo refresh failed (non-blocking)"
  fi
fi

if [[ "${SLOT}" == "auction" && "${HHMM}" == "0925" ]]; then
  SEC=$((10#$(date +%S)))
  if (( SEC < 12 )); then
    sleep $((12 - SEC))
  fi
fi

exec "${PY}" "${DIR}/run_daily_l3_track_analyst.py" --slot "${SLOT}" --notify "${EXTRA_ARGS[@]}"
