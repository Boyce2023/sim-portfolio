#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""
Portfolio I/O 模块 — portfolio_state.json 的唯一写入入口

任何对 portfolio_state.json 的修改都必须通过 save_portfolio()。
save_portfolio() 自动执行:
  1. 写入 portfolio_state.json
  2. 刷新 session_view_*.json
  3. sync_nexus.py → Railway
  4. git add + commit + push

其他脚本 import 这个模块:
  from portfolio_io import load_portfolio, save_portfolio
"""

from contextlib import contextmanager
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PORTFOLIO_PATH = REPO / "portfolio_state.json"
US_THESIS_PATH = REPO / "config" / "us_thesis_invalidation.json"
THEME_MAP_PATH = REPO / "config" / "unified_theme_map.json"
T19_VERDICTS_PATH = REPO / "data" / "t19_verdicts.jsonl"
US_CATALYST_PATH = REPO / "data" / "us_catalyst_calendar_latest.json"
_LOCK_PATH = REPO / ".portfolio.lock"
_GIT_LOCK_PATH = REPO / ".git_sync.lock"
_LOCK_FH = None
_LOCK_DEPTH = 0
_LOCK_CTX_DEPTH = 0
_LOCK_BARE_WRITE = False


def _resolve_prod_python() -> str:
    """Prefer isolated prod venv / homebrew Python 3.13 instead of slow `uv run`."""
    for cand in (
        Path.home() / "buwen-data" / "venv" / "prod" / "bin" / "python",
        Path("/opt/homebrew/bin/python3.13"),
    ):
        if cand.exists() and os.access(cand, os.X_OK):
            return str(cand)
    return sys.executable


def _acquire_lock(timeout: int = 90):
    """获取 portfolio_state.json 排他写锁（仅写路径使用，支持同进程可重入）。"""
    global _LOCK_FH, _LOCK_DEPTH
    if _LOCK_FH is not None:
        _LOCK_DEPTH += 1
        return
    fh = open(_LOCK_PATH, "a+")
    deadline = time.time() + timeout
    while True:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            _LOCK_FH = fh
            _LOCK_DEPTH = 1
            return
        except (OSError, BlockingIOError):
            if time.time() > deadline:
                fh.close()
                raise TimeoutError(
                    f"[portfolio_io] ⛔ {timeout}s内未取得portfolio锁 — "
                    "另一session可能正在交易或持锁进程挂死, 请稍后重试或检查 .portfolio.lock 持有者")
            time.sleep(0.2)


def _release_lock() -> None:
    """释放当前进程持有的排他写锁（按重入深度配对释放）。"""
    global _LOCK_FH, _LOCK_DEPTH, _LOCK_BARE_WRITE
    if _LOCK_FH is None:
        _LOCK_DEPTH = 0
        _LOCK_BARE_WRITE = False
        return
    _LOCK_DEPTH = max(0, _LOCK_DEPTH - 1)
    if _LOCK_DEPTH == 0:
        fh = _LOCK_FH
        _LOCK_FH = None
        _LOCK_BARE_WRITE = False
        try:
            fcntl.flock(fh, fcntl.LOCK_UN)
        finally:
            fh.close()


def release_portfolio_lock() -> None:
    """显式释放当前进程持有的排他写锁（供裸调用 load_portfolio_for_write() 的调用方在异常/早退路径调用）。"""
    global _LOCK_BARE_WRITE
    if _LOCK_BARE_WRITE and _LOCK_CTX_DEPTH == 0:
        _LOCK_BARE_WRITE = False
    _release_lock()


@contextmanager
def portfolio_lock(timeout: int = 90):
    """排他写锁上下文管理器：确保 portfolio_state.json 读-改-写串行化并在退出时释放锁。"""
    global _LOCK_CTX_DEPTH
    _acquire_lock(timeout=timeout)
    _LOCK_CTX_DEPTH += 1
    try:
        yield
    finally:
        _LOCK_CTX_DEPTH = max(0, _LOCK_CTX_DEPTH - 1)
        _release_lock()


@contextmanager
def _git_sync_lock(timeout: int = 60):
    """独立 Git 同步锁，防止与后台脚本并发操作 .git/index.lock 碰撞。"""
    fh = open(_GIT_LOCK_PATH, "a+")
    deadline = time.time() + timeout
    locked = False
    try:
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except (OSError, BlockingIOError):
                if time.time() > deadline:
                    raise TimeoutError(f"[portfolio_io] {timeout}s内未取得 git 同步锁")
                time.sleep(0.2)
        yield
    finally:
        if locked:
            try:
                fcntl.flock(fh, fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def atomic_write_json(path: Path, data: dict, *, allow_nan: bool = True) -> None:
    """同目录 mkstemp + fsync + os.replace 原子写 JSON，防半截文件与固定 .tmp 竞态。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=p.parent, prefix=f".{p.stem}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=allow_nan)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, p)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def load_portfolio_readonly(path: Path | None = None, timeout: int = 30) -> dict:
    """只读读取 portfolio_state.json：仅短时共享锁(LOCK_SH)不占排他写锁，读完即释。"""
    target = Path(path) if path is not None else PORTFOLIO_PATH
    if _LOCK_FH is not None:
        # 当前进程已持 LOCK_EX，直接读取避免同进程双 FD flock 自死锁
        with open(target, encoding="utf-8") as f:
            return json.load(f)
    fh = open(_LOCK_PATH, "a+")
    deadline = time.time() + timeout
    locked = False
    try:
        while True:
            try:
                fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
                locked = True
                break
            except (OSError, BlockingIOError):
                if time.time() > deadline:
                    raise TimeoutError(f"[portfolio_io] ⛔ {timeout}s内未取得只读共享锁")
                time.sleep(0.1)
        with open(target, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        print(f"[portfolio_io] ⛔ portfolio_state.json is corrupted: {e}")
        raise
    finally:
        if locked:
            try:
                fcntl.flock(fh, fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def load_portfolio_for_write(timeout: int = 90) -> dict:
    """写路径读取 portfolio_state.json：显式获取排他锁(LOCK_EX)；读盘异常立即释锁防泄露。"""
    global _LOCK_BARE_WRITE
    _acquire_lock(timeout=timeout)
    outside_ctx = (_LOCK_CTX_DEPTH == 0)
    try:
        with open(PORTFOLIO_PATH, encoding="utf-8") as f:
            data = json.load(f)
        if outside_ctx:
            _LOCK_BARE_WRITE = True
        return data
    except json.JSONDecodeError as e:
        _release_lock()
        print(f"[portfolio_io] ⛔ portfolio_state.json is corrupted: {e}")
        raise
    except Exception:
        _release_lock()
        raise


def load_portfolio(*, for_write: bool = False, timeout: int = 90) -> dict:
    """默认只读(LOCK_SH，无排他锁阻塞)；写前读-改-写显式传 for_write=True 或用 portfolio_lock()。"""
    if for_write:
        return load_portfolio_for_write(timeout=timeout)
    return load_portfolio_readonly(timeout=timeout)


def _normalize_numeric_fields(state: dict) -> None:
    """⛔根因修复(06-17): position数值字段强制float,防字符串污染SSOT。
    历史事故: 中国船舶stop_loss被写成'31.5'(字符串)→risk_monitor第500行 str>int 崩,
    daily_run fail gracefully吞了几天没发现。在此拦截=字符串再也进不了SSOT,顺带清洗存量脏数据。"""
    NUM_FIELDS = ("avg_cost", "stop_loss", "target_1", "target_2", "shares",
                  "current_price", "market_value", "cost_basis", "unrealized_pnl",
                  "unrealized_pnl_pct", "portfolio_pct", "prev_close", "change_pct")
    fixed = []
    for acc in state.get("accounts", {}).values():
        for p in acc.get("positions", []):
            for fld in NUM_FIELDS:
                v = p.get(fld)
                if isinstance(v, str) and v.strip() not in ("", "None"):
                    try:
                        p[fld] = float(v)
                        fixed.append(f"{p.get('ticker')}.{fld}")
                    except ValueError:
                        pass
    if fixed:
        print(f"[portfolio_io] 🔧 normalized字符串数值→float: {fixed}")


def save_portfolio(
    state: dict,
    reason: str = "portfolio update",
    auto_sync: bool = True,
    *,
    sync_nexus: bool = True,
    sync_nexus_async: bool = True,
):
    """
    写入 portfolio_state.json 并自动触发全链路同步。

    Args:
        state: 完整的 portfolio state dict
        reason: 变更原因(用于git commit message)
        auto_sync: 是否自动sync+push (默认True, 测试时可关闭)
        sync_nexus: 是否触发 sync_nexus.py 本地快照/基准补齐 (默认True)
        sync_nexus_async: 是否异步非阻塞拉起 sync_nexus.py，避免每笔交易卡死 60s (默认True)
    """
    # 0. 仅围绕写盘获取排他锁 + 强制数值字段类型，写完即释放（包含裸 load_portfolio_for_write 持有的锁）
    global _LOCK_BARE_WRITE
    with portfolio_lock():
        _normalize_numeric_fields(state)
        atomic_write_json(PORTFOLIO_PATH, state, allow_nan=False)
    if _LOCK_CTX_DEPTH == 0 and _LOCK_BARE_WRITE:
        _LOCK_BARE_WRITE = False
        _release_lock()
    print(f"[portfolio_io] ✓ portfolio_state.json saved (atomic)")

    # 1.5 Non-blocking US tri-table consistency audit (P1-09)
    try:
        chk = check_us_tri_table_consistency(state)
        if not chk["ok"]:
            print(f"[portfolio_io] ⚠️ US三表一致性告警: {chk['issues']}")
    except Exception as e:
        print(f"[portfolio_io] ⚠️ US三表一致性检查异常: {e}")

    if not auto_sync:
        return

    # 2. Refresh session views
    try:
        _refresh_session_views(state)
    except Exception as e:
        print(f"[portfolio_io] ⚠️ session_view refresh failed: {e}")

    # 3. Git add + commit + push (run BEFORE async sync_nexus & under dedicated git lock to prevent .git/index.lock race)
    try:
        with _git_sync_lock():
            files_to_add = [
                "portfolio_state.json",
                "session_view_cn.json",
                "session_view_us.json",
                "session_view_all.json",
            ]
            subprocess.run(["git", "add"] + files_to_add, cwd=str(REPO), capture_output=True)

            commit_msg = f"auto: {reason}\n\nCo-Authored-By: Gemini 4 Carbon <noreply@google.com>"
            result = subprocess.run(
                ["git", "commit", "-m", commit_msg],
                cwd=str(REPO), capture_output=True, text=True
            )
            if result.returncode == 0:
                pushed = False
                for attempt in range(3):
                    pr = subprocess.run(["git", "push"], cwd=str(REPO),
                                        capture_output=True, text=True, timeout=120)
                    if pr.returncode == 0:
                        pushed = True
                        break
                    time.sleep(3)
                if pushed:
                    print(f"[portfolio_io] ✓ git commit+push done")
                else:
                    err = (pr.stderr or "")[:120]
                    print(f"[portfolio_io] ⛔ git push 3次全败: {err}")
                    try:
                        behind = subprocess.run(["git", "rev-list", "--count", "origin/main..HEAD"],
                                                cwd=str(REPO), capture_output=True, text=True, timeout=10).stdout.strip()
                        subprocess.run(["bash", os.path.expanduser("~/.claude/session-remote/fs-reply.sh"),
                                        f"[sim-portfolio] ⛔git push连续失败({err[:80]}), 本地积压{behind}个commit未上远端, 需人工看一眼"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       start_new_session=True, timeout=30)
                    except Exception:
                        pass
            else:
                if "nothing to commit" in result.stdout:
                    print(f"[portfolio_io] (no changes to commit)")
                else:
                    print(f"[portfolio_io] ⚠️ git commit failed: {result.stderr[:100]}")
    except Exception as e:
        print(f"[portfolio_io] ⚠️ git push failed: {e}")

    # 4. Sync snapshot/benchmark AFTER LOCK_EX released & git done (pass --no-git-push to avoid git races)
    if sync_nexus and os.environ.get("PORTFOLIO_SKIP_NEXUS_SYNC", "0") != "1":
        try:
            sync_script = REPO / "scripts" / "sync_nexus.py"
            if sync_script.exists():
                py_bin = _resolve_prod_python()
                run_async = sync_nexus_async and os.environ.get("PORTFOLIO_SYNC_NEXUS_SYNC", "0") != "1"
                cmd = [py_bin, str(sync_script), "--no-git-push"]
                if run_async:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(REPO),
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    print(f"[portfolio_io] ✓ sync_nexus dispatched async (pid={proc.pid})")
                else:
                    result = subprocess.run(
                        cmd,
                        capture_output=True, text=True, timeout=25, cwd=str(REPO)
                    )
                    for line in result.stdout.strip().split("\n"):
                        if line.strip():
                            print(f"[portfolio_io] {line}")
        except Exception as e:
            print(f"[portfolio_io] ⚠️ nexus sync failed: {e}")


def revert_trades(trade_ids: list[str], reason: str = ""):
    """
    撤回交易 — 原子操作，自动触发全链路同步。
    """
    with portfolio_lock():
        state = load_portfolio_readonly()
        trade_log = state.get("trade_log", [])
        reverted = []

        for tid in trade_ids:
            trade = next((t for t in trade_log if t.get("id") == tid), None)
            if not trade:
                print(f"[revert] ⚠️ {tid} not found, skipping")
                continue

            account_key = "a_share" if trade.get("account", "") in ("cn", "a_share") else "us"
            account = state["accounts"][account_key]
            ticker = trade["ticker"]
            shares = trade["shares"]
            action = trade["action"]

            if action == "buy":
                pos = next((pp for pp in account["positions"] if pp["ticker"] == ticker), None)
                if pos:
                    cost = shares * pos["avg_cost"]
                    if pos["shares"] == shares:
                        account["positions"].remove(pos)
                    else:
                        pos["shares"] -= shares
                    account["cash"] += cost
                    print(f"[revert] ✓ {tid}: 删除 BUY {ticker} {shares}股, 返还 ¥{cost:,.0f}")
                    reverted.append(tid)
                else:
                    print(f"[revert] ⚠️ {tid}: position {ticker} not found")
            elif action == "sell":
                cost = shares * trade.get("price", 0)
                account["cash"] -= cost
                pos = next((pp for pp in account["positions"] if pp["ticker"] == ticker), None)
                if pos:
                    pos["shares"] += shares
                else:
                    account["positions"].append({
                        "ticker": ticker,
                        "name": trade.get("name", ticker),
                        "shares": shares,
                        "avg_cost": trade.get("price", 0),
                        "current_price": trade.get("price", 0),
                    })
                print(f"[revert] ✓ {tid}: 恢复 SELL {ticker} {shares}股")
                reverted.append(tid)

            state["trade_log"] = [t for t in state["trade_log"] if t.get("id") != tid]

        state["pending_orders"] = []

        reason_text = reason or f"撤回 {', '.join(reverted)}"
        save_portfolio(state, reason=reason_text, auto_sync=False)
    # 锁释放后再执行衍生视图、git push 与异步 sync_nexus
    save_portfolio(state, reason=reason_text, auto_sync=True)
    return reverted


def _refresh_session_views(state: dict):
    """Rebuild session_view JSON files."""
    try:
        from session_view import build_view, build_all_view
        for mkt in ("cn", "us"):
            v = build_view(state, mkt)
            atomic_write_json(REPO / f"session_view_{mkt}.json", v)
        av = build_all_view(state)
        atomic_write_json(REPO / "session_view_all.json", av)
        print(f"[portfolio_io] ✓ session_views refreshed")
    except ImportError:
        pass
    except Exception as e:
        print(f"[portfolio_io] ⚠️ session_view: {e}")


def check_us_tri_table_consistency(state: dict | None = None) -> dict:
    """P1-09: Verify US holdings consistency across portfolio_state, us_thesis_invalidation,
    unified_theme_map, t19_verdicts.jsonl (ts schema), and us_catalyst_calendar_latest.json.
    """
    if state is None:
        state = load_portfolio_readonly()
    us_positions = state.get("accounts", {}).get("us", {}).get("positions", [])
    held = {
        str(p.get("ticker", "")).strip().upper()
        for p in us_positions
        if float(p.get("shares") or 0) != 0 and p.get("ticker")
    }
    legacy_stops = [
        str(p.get("ticker")) for p in us_positions
        if "stop_loss" in p or "stop_loss_note" in p
    ]
    issues: list[str] = []

    thesis_keys: set[str] = set()
    if US_THESIS_PATH.exists():
        th = json.loads(US_THESIS_PATH.read_text(encoding="utf-8"))
        thesis_keys = {str(k).strip().upper() for k in th.get("positions", {}).keys()}
    else:
        issues.append("missing_us_thesis_invalidation_json")

    missing_in_thesis = sorted(held - thesis_keys)
    extra_in_thesis = sorted(thesis_keys - held)
    if missing_in_thesis:
        issues.append(f"missing_in_thesis:{','.join(missing_in_thesis)}")
    if extra_in_thesis:
        issues.append(f"extra_in_thesis:{','.join(extra_in_thesis)}")

    missing_in_theme: list[str] = []
    if THEME_MAP_PATH.exists():
        tm = json.loads(THEME_MAP_PATH.read_text(encoding="utf-8"))
        tm_keys = {str(k).strip().upper() for k in tm.keys() if not str(k).startswith("_")}
        missing_in_theme = sorted(held - tm_keys)
        if missing_in_theme:
            issues.append(f"missing_in_theme_map:{','.join(missing_in_theme)}")
    else:
        issues.append("missing_unified_theme_map_json")

    bad_t19_lines: list[int] = []
    t19_count = 0
    if T19_VERDICTS_PATH.exists():
        for i, line in enumerate(T19_VERDICTS_PATH.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            t19_count += 1
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict) or not str(rec.get("ts") or "").strip():
                    bad_t19_lines.append(i)
            except Exception:
                bad_t19_lines.append(i)
    if bad_t19_lines:
        issues.append(f"t19_missing_ts_lines:{bad_t19_lines[:10]}")

    if legacy_stops:
        issues.append(f"legacy_stop_loss_keys:{','.join(legacy_stops)}")

    catalyst_ok = False
    if US_CATALYST_PATH.exists():
        try:
            cal = json.loads(US_CATALYST_PATH.read_text(encoding="utf-8"))
            catalyst_ok = isinstance(cal.get("events"), list)
        except Exception:
            catalyst_ok = False
    if not catalyst_ok:
        issues.append("missing_or_invalid_us_catalyst_calendar_latest_json")

    return {
        "ok": len(issues) == 0,
        "us_holdings_count": len(held),
        "held_tickers": sorted(held),
        "missing_in_thesis": missing_in_thesis,
        "extra_in_thesis": extra_in_thesis,
        "missing_in_theme_map": missing_in_theme,
        "t19_verdicts_count": t19_count,
        "bad_t19_lines": bad_t19_lines,
        "legacy_stop_loss_tickers": legacy_stops,
        "catalyst_calendar_ok": catalyst_ok,
        "issues": issues,
    }


if __name__ == "__main__":
    import argparse, sys
    ap = argparse.ArgumentParser(description="portfolio_io US tri-table consistency & calendar helper")
    ap.add_argument("--check-consistency", action="store_true", help="Run US tri-table consistency gate")
    args = ap.parse_args()
    if args.check_consistency:
        res = check_us_tri_table_consistency()
        print(json.dumps(res, ensure_ascii=False, indent=2))
        sys.exit(0 if res["ok"] else 1)
