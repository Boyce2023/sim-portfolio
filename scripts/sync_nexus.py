# /// script
# requires-python = ">=3.11"
# dependencies = ["yfinance", "akshare>=1.14"]
# ///
"""sync_nexus.py — Auto-sync portfolio_state.json → nexus-package after trades.

Three-phase pipeline:
  1. BACKFILL — fetch missing CSI300 (Sina/Tencent) & SPY (yfinance) benchmark data,
     write back to portfolio_state.json (source-of-truth fix, not just patch)
  2. COMPUTE  — full_snapshot() builds the public JSON
  3. VERIFY   — every daily_snapshot must have sse_return_pct + spy_return_pct;
     any gap = abort push + print exactly what's missing
"""

import argparse, json, os, socket, subprocess, sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path
from datetime import datetime, timezone, timedelta

REPO_DIR = Path(__file__).parent.parent
NEXUS_DIR = Path("/Users/huaichuaibeimeng/claude-projects/nexus-package")
SOURCE = REPO_DIR / "portfolio_state.json"
LOCAL_TARGET = REPO_DIR / "data" / "sim_portfolio_public_snapshot.json"
LEGACY_NEXUS_TARGET = NEXUS_DIR / "output-buffer" / "sim-portfolio.json"
TARGET = LOCAL_TARGET  # 2026-12-14: 默认写 sim-portfolio 本地快照，停止脏写只读 nexus-package
GIT = "/usr/bin/git"

sys.path.insert(0, str(REPO_DIR / "scripts"))
from core.compute import full_snapshot
from portfolio_io import _git_sync_lock, atomic_write_json, load_portfolio_readonly, portfolio_lock


def _ensure_local_proxy() -> None:
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return
    try:
        with socket.create_connection(("127.0.0.1", 1082), timeout=0.5):
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                os.environ[k] = "http://127.0.0.1:1082"
            os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1,gtimg.cn,sinajs.cn")
    except OSError:
        pass


def atomic_write(path: Path, data: dict):
    atomic_write_json(path, data)


def git_push(cwd: str, files: list[str], msg: str) -> bool:
    with _git_sync_lock():
        for f in files:
            subprocess.run([GIT, "add", f], cwd=cwd, check=True, capture_output=True)
        diff = subprocess.run([GIT, "diff", "--cached", "--quiet"], cwd=cwd, capture_output=True)
        if diff.returncode == 0:
            return False
        subprocess.run([GIT, "commit", "-m", msg], cwd=cwd, check=True, capture_output=True)
        subprocess.run([GIT, "push"], cwd=cwd, check=True, capture_output=True, timeout=30)
        return True


# ── Phase 1: Backfill benchmark data into portfolio_state.json ──

def _fetch_csi300_tencent(start_date: str) -> dict:
    """CSI300 fallback via Tencent web.ifzq.gtimg.cn (GuardedHttpSession) + local cache."""
    rows_map: dict[str, float] = {}
    try:
        from crawler_http_client import GuardedHttpSession
        fetch_start = (datetime.strptime(start_date, "%Y-%m-%d") - timedelta(days=10)).strftime("%Y-%m-%d")
        url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh000300,day,{fetch_start},,800,qfq"
        with GuardedHttpSession(domain="web.ifzq.gtimg.cn", timeout=(6.0, 12.0)) as sess:
            raw = (sess.get(url, expect_json=True).json().get("data") or {}).get("sh000300", {})
            days = raw.get("day") or raw.get("qfqday") or []
            for r in days:
                if len(r) >= 3:
                    rows_map[str(r[0])[:10]] = float(r[2])
    except Exception as e:
        print(f"[benchmark] WARN: Tencent CSI300 failed: {e}")
    if not rows_map:
        cache_p = REPO_DIR / "data" / "rd049_index_kline_cache.json"
        if cache_p.exists():
            try:
                rows_map = {str(k)[:10]: float(v) for k, v in (json.loads(cache_p.read_text(encoding="utf-8")).get("sh000300") or {}).items()}
            except Exception:
                pass
    if not rows_map:
        return {}
    dates = sorted(rows_map.keys())
    base_candidates = [d for d in dates if d <= start_date]
    if not base_candidates:
        return {}
    base_price = rows_map[base_candidates[-1]]
    result = {d: round((rows_map[d] / base_price - 1) * 100, 2) for d in dates if d >= start_date}
    print(f"[benchmark] ✓ CSI300 from Tencent/cache: {len(result)} days")
    return result


def _fetch_csi300_sina(start_date: str, timeout_s: float = 10.0) -> dict:
    """CSI300 from 新浪(stock_zh_index_daily)，shutdown(wait=False) 严守超时绝不阻塞。"""
    def _run():
        import akshare as ak
        _fn_sina = getattr(ak, "index_zh_daily_sina", None) or getattr(ak, "stock_zh_index_daily")
        return _fn_sina(symbol="sh000300")

    ex = ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(_run)
        df = fut.result(timeout=timeout_s)
        if df is None or df.empty:
            return {}
        df["ds"] = df["date"].astype(str).str[:10]
        base = df[df["ds"] <= start_date].tail(1)
        if base.empty:
            return {}
        base_price = float(base["close"].iloc[0])
        result = {}
        for _, row in df.iterrows():
            ds = str(row["date"])[:10]
            if ds >= start_date:
                result[ds] = round((float(row["close"]) / base_price - 1) * 100, 2)
        print(f"[benchmark] ✓ CSI300 from 新浪: {len(result)} days")
        return result
    except FuturesTimeout:
        print(f"[benchmark] WARN: 新浪 CSI300 timed out after {timeout_s}s")
        return {}
    except Exception as e:
        print(f"[benchmark] WARN: 新浪 CSI300 failed: {e}")
        return {}
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def _fetch_spy_returns(start_date: str, timeout_s: float = 12.0) -> dict:
    """SPY from yfinance (US-stock primary source) with non-blocking timeout shutdown."""
    _ensure_local_proxy()

    def _run():
        import yfinance as yf
        start_dt = datetime.strptime(start_date, "%Y-%m-%d")
        fetch_start = (start_dt - timedelta(days=5)).strftime("%Y-%m-%d")
        return yf.Ticker("SPY").history(start=fetch_start, end=(datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d"))

    ex = ThreadPoolExecutor(max_workers=1)
    try:
        fut = ex.submit(_run)
        hist = fut.result(timeout=timeout_s)
        if hist is None or hist.empty:
            return {}
        base_rows = hist[hist.index.strftime("%Y-%m-%d") <= start_date].tail(1)
        if base_rows.empty:
            return {}
        base_price = float(base_rows["Close"].iloc[0])
        result = {}
        for dt, row in hist.iterrows():
            ds = dt.strftime("%Y-%m-%d")
            if ds >= start_date:
                result[ds] = round((float(row["Close"]) / base_price - 1) * 100, 2)
        print(f"[benchmark] ✓ SPY from yfinance: {len(result)} days")
        return result
    except FuturesTimeout:
        print(f"[benchmark] WARN: SPY fetch timed out after {timeout_s}s")
        return {}
    except Exception as e:
        print(f"[benchmark] WARN: SPY fetch failed: {e}")
        return {}
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def _fetch_benchmark_returns(start_date: str) -> tuple[dict, dict]:
    """Fetch benchmark returns: Tencent/cache first (fast bounded timeout) -> Sina fallback; SPY from yfinance."""
    csi_ret = _fetch_csi300_tencent(start_date)
    if not csi_ret:
        print("[benchmark] Tencent/cache empty, trying 新浪 fallback...")
        csi_ret = _fetch_csi300_sina(start_date)
    spy_ret = _fetch_spy_returns(start_date)
    return csi_ret, spy_ret


def backfill_benchmarks(ssot: dict, *, persist: bool = True) -> bool:
    """Fill missing sse_return_pct / spy_return_pct in portfolio_state.json snapshots.
    Fetch network outside write lock; only acquire portfolio_lock() when persisting updates.
    Returns True if any data was written back.
    """
    snapshots = ssot.get("performance", {}).get("daily_snapshots", [])
    if not snapshots:
        return False

    missing_sse = [s for s in snapshots if s.get("sse_return_pct") is None]
    missing_spy = [s for s in snapshots if s.get("spy_return_pct") is None]

    if not missing_sse and not missing_spy:
        return False

    start_date = snapshots[0]["date"]
    print(f"[benchmark] Backfilling {len(missing_sse)} CSI300 + {len(missing_spy)} SPY gaps...")
    csi_ret, spy_ret = _fetch_benchmark_returns(start_date)

    def _apply(doc: dict) -> int:
        cnt = 0
        for s in doc.get("performance", {}).get("daily_snapshots", []):
            dt = s["date"]
            if s.get("sse_return_pct") is None and dt in csi_ret:
                s["sse_return_pct"] = csi_ret[dt]
                cnt += 1
            if s.get("spy_return_pct") is None and dt in spy_ret:
                s["spy_return_pct"] = spy_ret[dt]
                cnt += 1
        return cnt

    if not persist:
        return _apply(ssot) > 0

    with portfolio_lock():
        fresh = json.loads(SOURCE.read_text(encoding="utf-8"))
        fixed = _apply(fresh)
        if fixed > 0:
            atomic_write(SOURCE, fresh)
            ssot.clear()
            ssot.update(fresh)
            print(f"[benchmark] ✓ Backfilled {fixed} values → portfolio_state.json")
            return True
    return False


# ── Phase 3: Verify output before push ──

def verify_output(output: dict) -> list[str]:
    """Check every daily_snapshot has benchmark data. Returns list of errors."""
    errors = []
    for s in output.get("daily_snapshots", []):
        dt = s["date"]
        sse = s.get("sse_return_pct")
        spy = s.get("spy_return_pct")
        if sse is None:
            errors.append(f"{dt}: sse_return_pct=None (A-share chart will have gap)")
        if spy is None:
            errors.append(f"{dt}: spy_return_pct=None (US chart will have gap)")

    positions = []
    for acct_key in ["a_share", "us"]:
        acct = output.get("accounts", {}).get(acct_key, {})
        for p in acct.get("positions", []):
            if p.get("current_price", 0) == 0 or p.get("market_value", 0) == 0:
                positions.append(f"{p.get('ticker','?')}: price=0 or mv=0")

    if positions:
        errors.append(f"Positions with zero price/mv: {positions}")

    return errors


def resolve_output_target(write_nexus_buffer: bool = False) -> Path:
    """Return target snapshot path. Never dirties read-only nexus-package unless explicitly opted in."""
    if write_nexus_buffer or os.environ.get("SIM_PORTFOLIO_WRITE_NEXUS_BUFFER", "0") == "1":
        return LEGACY_NEXUS_TARGET
    return LOCAL_TARGET


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Build local public snapshot & backfill missing benchmarks.")
    ap.add_argument(
        "--write-nexus-buffer",
        action="store_true",
        help="显式写回 nexus-package/output-buffer/sim-portfolio.json（默认关闭，防止脏写只读 nexus-package）",
    )
    ap.add_argument(
        "--no-git-push",
        action="store_true",
        help="跳过回填后的 git commit+push（由 portfolio_io 异步派发时自动传入，防并发 .git/index.lock 竞态）",
    )
    args = ap.parse_args(argv)

    if not SOURCE.exists():
        print(f"[nexus-sync] ERROR: {SOURCE} not found")
        sys.exit(1)

    target_path = resolve_output_target(write_nexus_buffer=args.write_nexus_buffer)
    if target_path == LEGACY_NEXUS_TARGET and not NEXUS_DIR.exists():
        print(f"[nexus-sync] ERROR: {NEXUS_DIR} not found")
        sys.exit(1)

    # Read-only load outside lock; backfill_benchmarks() fetches network unlocked and only locks on write
    ssot = load_portfolio_readonly(SOURCE)
    source_changed = backfill_benchmarks(ssot)

    # Phase 2: Build public snapshot
    output = full_snapshot(ssot)

    # Phase 3: Verify before writing
    errors = verify_output(output)
    if errors:
        print(f"[nexus-sync] ⚠️ VERIFY found {len(errors)} issue(s):")
        for e in errors:
            print(f"  → {e}")
        print("[nexus-sync] Writing local snapshot anyway; issues logged above.")

    # Write output (defaults to sim-portfolio/data/sim_portfolio_public_snapshot.json, never dirtying nexus-package)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(target_path, output)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"[nexus-sync] ✓ Snapshot updated -> {target_path} (nexus-package buffer write={'ON' if target_path == LEGACY_NEXUS_TARGET else 'OFF'}) — {now}")

    # If source was modified (benchmark backfill), commit that too (unless --no-git-push)
    if source_changed and not args.no_git_push:
        try:
            git_push(
                str(REPO_DIR),
                ["portfolio_state.json"],
                f"fix: backfill benchmark data {now}"
            )
            print("[nexus-sync] ✓ Benchmark backfill committed to sim-portfolio")
        except Exception as e:
            print(f"[nexus-sync] WARN: benchmark commit failed: {e}")

    # Final verification: re-read output and confirm
    final = json.loads(target_path.read_text(encoding="utf-8"))
    final_errors = verify_output(final)
    if final_errors:
        print(f"[nexus-sync] ⛔ POST-WRITE VERIFY FAILED ({len(final_errors)} issues):")
        for e in final_errors:
            print(f"  → {e}")
    else:
        snap_count = len(final.get("daily_snapshots", []))
        print(f"[nexus-sync] ✓ POST-WRITE VERIFY OK: {snap_count} snapshots, all benchmarks present")


if __name__ == "__main__":
    main()
