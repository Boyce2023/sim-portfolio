#!/bin/zsh
set -euo pipefail
export PATH="/opt/homebrew/bin:/Users/huaichuaibeimeng/.local/bin:/usr/local/bin:/usr/bin:/bin"
export OMP_NUM_THREADS=1

DIR="/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/daily_theme_top5_journal"
PY="/opt/homebrew/bin/python3.13"
TODAY=$(date +%Y%m%d)
HHMM=$(date +%H%M)

if [[ "${1:-auto}" == "auto" ]]; then
  if (( 10#$HHMM < 1200 )); then
    SLOT="0925"
    sleep 15
  else
    SLOT="1502"
  fi
else
  SLOT="$1"
fi

OUT_JSON="${DIR}/scan_${SLOT}_${TODAY}.json"
echo "[$(date '+%F %T')] running slot=${SLOT} date=${TODAY}"
"${PY}" "${DIR}/daily_theme_top5_scanner.py" --slot "${SLOT}" --date "${TODAY}" --json-out "${OUT_JSON}"

if [[ "${SLOT}" == "1502" ]]; then
  echo "[$(date '+%F %T')] building news_catalyst JSON date=${TODAY}"
  "${PY}" "${DIR}/build_news_catalyst_json.py" --date "${TODAY}" || echo "[$(date '+%F %T')] WARN: build_news_catalyst_json.py failed (exit=$?)"
fi
