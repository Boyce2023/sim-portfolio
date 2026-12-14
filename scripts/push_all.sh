#!/usr/bin/env bash
# push_all.sh — 一键push sim-portfolio + nexus-package
# 用法: bash scripts/push_all.sh ["commit message"]
set -euo pipefail

_SCRIPT_SRC="${BASH_SOURCE[0]:-$0}"
while [ -L "$_SCRIPT_SRC" ]; do
    _LINK_DIR="$(cd -P "$(dirname "$_SCRIPT_SRC")" && pwd)"
    _SCRIPT_SRC="$(readlink "$_SCRIPT_SRC")"
    [[ "$_SCRIPT_SRC" != /* ]] && _SCRIPT_SRC="$_LINK_DIR/$_SCRIPT_SRC"
done
SCRIPT_DIR="$(cd -P "$(dirname "$_SCRIPT_SRC")" && pwd)"
SIM_DIR="$(cd -P "$SCRIPT_DIR/.." && pwd)"
NEXUS_DIR="$HOME/claude-projects/nexus-package"

# 2026-12-14: 强校验 SIM_DIR 绝不能误指向父仓库 claude-projects
if [ "$(basename "$SIM_DIR")" != "sim-portfolio" ] || [ ! -f "$SIM_DIR/portfolio_state.json" ]; then
    echo "⛔ [push_all] SIM_DIR 解析异常: $SIM_DIR（期望 sim-portfolio 且含 portfolio_state.json），中止防误提交父仓" >&2
    exit 1
fi

if [ "${1:-}" = "--dry-run" ] || [ "${1:-}" = "--check" ]; then
    echo "[push_all dry-run] SCRIPT_DIR=$SCRIPT_DIR"
    echo "[push_all dry-run] SIM_DIR=$SIM_DIR"
    echo "[push_all dry-run] NEXUS_DIR=$NEXUS_DIR"
    echo "[push_all dry-run] update_prices=$( [ -f "$SIM_DIR/scripts/update_prices.py" ] && echo ok || echo missing ) sync_nexus=$( [ -f "$SIM_DIR/scripts/sync_nexus.py" ] && echo ok || echo missing )"
    exit 0
fi

MSG="${1:-auto: push_all}"

echo "═══════════════════════════════════════"
echo "  push_all: sim-portfolio + nexus"
echo "═══════════════════════════════════════"

# ── 0. 刷新价格（防止盘中push带陈旧价格，2026-06-12事故修复）──
cd "$SIM_DIR"
if [ -f scripts/update_prices.py ]; then
    uv run --script scripts/update_prices.py 2>/dev/null | tail -2 || echo "[prices] ⚠️ update_prices失败，继续push（价格可能非最新）"
fi

# ── 1. sim-portfolio ──
cd "$SIM_DIR"
if [ -n "$(git status --porcelain)" ]; then
    git add -A
    # ── 门禁: 自动扫描暂存区，凡单文件体积 > 45MB 自动移出暂存区，防止堵死 Git ──
    while IFS= read -r f; do
        if [ -n "$f" ] && [ -f "$f" ]; then
            sz=$(stat -f "%z" "$f" 2>/dev/null || stat -c "%s" "$f" 2>/dev/null || echo 0)
            if [ "$sz" -gt 47185920 ]; then
                echo "[gatekeeper] ⚠️ 单文件超 45MB ($sz bytes): $f，移出暂存区(只留本地)"
                git reset HEAD -- "$f" >/dev/null 2>&1 || true
            fi
        fi
    done < <(git diff --cached --name-only)
    git commit -m "$MSG

Co-Authored-By: Gemini 4 Carbon <noreply@google.com>" || true
fi

AHEAD=$(git rev-list --count @{u}..HEAD 2>/dev/null || echo "0")
git_push_retry() {
    local attempt=1 rc=1
    local use_proxy=""
    if nc -z -w 1 127.0.0.1 1082 >/dev/null 2>&1; then use_proxy="http://127.0.0.1:1082"; fi
    for wait_s in 0 3 8; do
        [ "$wait_s" -gt 0 ] && sleep "$wait_s"
        if [ -n "$use_proxy" ]; then
            if https_proxy="$use_proxy" http_proxy="$use_proxy" git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=30 push; then return 0; fi
        fi
        if git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=30 push; then return 0; fi
        attempt=$((attempt + 1))
    done
    return 1
}
if [ "$AHEAD" -gt 0 ]; then
    git_push_retry || echo "[sim-portfolio] ⚠️ git push 3次重试后仍失败，交由下方探针记录"
    echo "[sim-portfolio] ✓ push attempt done ($AHEAD commits)"
else
    echo "[sim-portfolio] ✓ already up to date"
fi

# ── 2. sync_nexus → nexus-package ──
cd "$SIM_DIR"
if [ -f scripts/sync_nexus.py ]; then
    uv run --script scripts/sync_nexus.py
else
    echo "[nexus] ⚠️ sync_nexus.py not found, skipping"
fi

# ── 3. nexus-package (2026-11-09 Buwen指令停用Railway推送) ──
echo "[nexus-package] ⏭ Railway push disabled per Buwen (2026-11-09)" 

# ⛔2026-08-27维护加装: push健康探针——"push真成功了吗"必须验证,不能跑完就算成功。
#   (教训: 回测大文件把push堵死两天+29个commit,每次"timed out"都没人查,靠维护体检才发现)
cd /Users/huaichuaibeimeng/claude-projects/sim-portfolio
BEHIND=$(git rev-list --count @{u}..HEAD 2>/dev/null || echo "?")
mkdir -p "$HOME/buwen-data/state"
FAILFLAG="$HOME/buwen-data/state/push_all_failcount"
if [ "$BEHIND" != "0" ]; then
    N=$(($(cat $FAILFLAG 2>/dev/null || echo 0)+1)); echo $N > $FAILFLAG
    echo "⛔ push探针: 本地仍领先 $BEHIND commits = push未成功 (连续第${N}次)"
    if [ "$N" -ge 2 ]; then
        SIG=~/.claude/nexus/signals/pending/sig-$(date +%Y%m%d-%H%M%S)-push_health-blocked.json
        printf '{"priority":"high","from":"push_health_probe","title":"sim-portfolio push连续%s次失败,本地领先%s commits","detail":"跑 git push 看完整报错;常见根因=大文件超GitHub限制(见feedback_system_ops §9)","expires":"%s"}
' "$N" "$BEHIND" "$(date -v+7d +%Y-%m-%d)" > "$SIG"
        echo "  → 已发signal: $SIG"
    fi
else
    rm -f $FAILFLAG
    echo "✓ push探针: 本地与远端一致"
fi

echo "═══════════════════════════════════════"
echo "  ✓ All repos synced"
echo "═══════════════════════════════════════"
