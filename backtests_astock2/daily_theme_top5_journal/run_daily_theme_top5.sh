#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/Users/huaichuaibeimeng/.local/bin:/usr/local/bin:/usr/bin:/bin"
export OMP_NUM_THREADS=1

ROOT="/Users/huaichuaibeimeng/claude-projects"
DIR="${ROOT}/sim-portfolio/backtests_astock2/daily_theme_top5_journal"
PY="/opt/homebrew/bin/python3.13"
CAL_PY="${ROOT}/sim-portfolio/scripts/cn_trading_calendar.py"
TODAY=$(date +%Y%m%d)
HHMM=$(date +%H%M)
FORCE="${FORCE_RUN:-0}"
SLOT_ARG="${1:-auto}"
if [[ "${2:-}" == "--force" || "${SLOT_ARG}" == "--force" ]]; then
  FORCE=1
  [[ "${SLOT_ARG}" == "--force" ]] && SLOT_ARG="auto"
fi

if [[ "${FORCE}" != "1" && -f "${CAL_PY}" ]]; then
  if ! "${PY}" "${CAL_PY}" --is-cn-trading-day >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] Non-trading day / CN holiday (${TODAY}), skipping daily_theme_top5."
    exit 0
  fi
fi

if [[ "${SLOT_ARG}" == "auto" ]]; then
  if (( 10#$HHMM < 1200 )); then
    SLOT="0925"
    if (( 10#$HHMM == 925 )); then
      sleep 10
    fi
  else
    SLOT="1502"
  fi
else
  SLOT="${SLOT_ARG}"
fi

OUT_JSON="${DIR}/scan_${SLOT}_${TODAY}.json"
echo "[$(date '+%F %T')] running slot=${SLOT} date=${TODAY}"
"${PY}" "${DIR}/daily_theme_top5_scanner.py" --slot "${SLOT}" --date "${TODAY}" --json-out "${OUT_JSON}"

if [[ "${SLOT}" == "1502" ]]; then
  echo "[$(date '+%F %T')] building news_catalyst JSON date=${TODAY}"
  "${PY}" "${DIR}/build_news_catalyst_json.py" --date "${TODAY}" || echo "[$(date '+%F %T')] WARN: build_news_catalyst_json.py failed (exit=$?)"
fi
