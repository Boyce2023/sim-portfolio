#!/usr/bin/env python3
"""Master Daily US Data & Radar Sync Engine (us seat — 100% isolated from A-share).
Modeled on astock3's 8-point zero-lag architecture:
1. Exclusive lockfile preventing overlapping runs.
2. Incremental US price DB + 13 benchmarks pull (yfinance US only, zero A-share).
3. Two hard zero-lag gates: max_date == latest closed US trading day + coverage >= 95%.
4. Daily live radar refresh: 4-Active, B4_6, R1 MainWave, V2 Grand/PureStock (zero rule edits).
5. Atomic single health SSOT (sim-portfolio/data/us_data_health_status.json) + alert only on error.
"""
from __future__ import annotations

import argparse, fcntl, json, os, socket, subprocess, sys, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq, yfinance as yf

def _ensure_local_proxy() -> None:
    """Auto-detect local 127.0.0.1:1082 proxy under launchd where shell proxy env vars are absent."""
    if os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy"):
        return
    try:
        with socket.create_connection(("127.0.0.1", 1082), timeout=0.5):
            for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                os.environ[k] = "http://127.0.0.1:1082"
            os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
    except OSError:
        pass

_ensure_local_proxy()

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SCRIPTS = ROOT / "sim-portfolio/scripts"
DATA_US = ROOT / "sim-portfolio/data/us_price_db"
ALL_DAILY = DATA_US / "all_daily.parquet"
BENCH_DIR = DATA_US / "benchmarks"
HEALTH_JSON = ROOT / "sim-portfolio/data/us_data_health_status.json"
ALERT_JSON = ROOT / "sim-portfolio/data/URGENT_US_DATA_ALERT.json"
LOCK_FILE = Path("/tmp/us_daily_data_sync.lock")
TZ_BJ = timezone(timedelta(hours=8))


def _parse_trailing_json(txt: str) -> dict:
    txt = txt.strip()
    idx = txt.rfind("\n{")
    raw = txt[idx + 1:] if idx != -1 else (txt[txt.find("{"):] if "{" in txt else txt)
    return json.loads(raw)


def _atomic_json(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _expected_latest_us_close() -> str:
    now_ny = datetime.now(timezone(timedelta(hours=-5)))
    today_ny = pd.Timestamp(now_ny.date())
    try:
        hist = yf.Ticker("SPY").history(period="7d")["Close"].dropna()
        if not hist.empty:
            idx = pd.to_datetime(hist.index).tz_localize(None)
            if idx[-1].normalize() == today_ny and (9 <= now_ny.hour < 16):
                idx = idx[:-1]
            return str(idx[-1].date())
    except Exception:
        pass
    # Fallback to freshly refreshed local SPY benchmark parquet
    spy_b = pd.read_parquet(BENCH_DIR / "SPY.parquet")
    idx = pd.to_datetime(spy_b.index).tz_localize(None)
    if idx[-1].normalize() == today_ny and (9 <= now_ny.hour < 16):
        idx = idx[:-1]
    return str(idx[-1].date())


def _run_cmd(cmd: list[str], timeout_s: int) -> tuple[int, str, str]:
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout_s)
    return p.returncode, p.stdout, p.stderr


def _verify_price_gates(expected_date: str) -> tuple[dict, list[str]]:
    errs = []
    pf = pq.ParquetFile(ALL_DAILY)
    df = pd.read_parquet(ALL_DAILY, columns=["date", "ticker", "close"])
    df["date"] = pd.to_datetime(df["date"])
    max_dt = str(df["date"].max().date())
    recent = sorted(df["date"].unique())[-2:]
    d_cur = df[df["date"] == recent[-1]]
    d_prv = df[df["date"] == recent[-2]] if len(recent) >= 2 else d_cur
    n_cur = int(d_cur["ticker"].nunique())
    n_valid = int(d_cur["close"].notna().sum())
    n_prv = max(int(d_prv["ticker"].nunique()), 1)
    cov_pct = round(n_valid / n_prv * 100.0, 2)

    if max_dt < expected_date:
        errs.append(f"all_daily max_date={max_dt} lags expected={expected_date}")
    if cov_pct < 95.0:
        errs.append(f"all_daily coverage={cov_pct}% ({n_valid}/{n_prv}) < 95% gate")
    if n_valid < n_cur:
        errs.append(f"all_daily has {n_cur - n_valid} NaN close rows on {max_dt}")

    bench_info = {}
    for b in ("SPY", "QQQ", "GSPC"):
        bp = BENCH_DIR / f"{b}.parquet"
        bdf = pd.read_parquet(bp)
        b_max = str(pd.to_datetime(bdf.index).max().date())
        b_px = round(float(bdf["close"].iloc[-1]), 2)
        bench_info[b] = {"max_date": b_max, "close": b_px, "rows": int(len(bdf))}
        if b_max < expected_date:
            errs.append(f"benchmark {b} max_date={b_max} lags expected={expected_date}")

    return {
        "all_daily_rows": int(pf.metadata.num_rows),
        "all_daily_max_date": max_dt,
        "target_day_tickers": n_cur,
        "target_day_valid_close": n_valid,
        "prior_day_tickers": n_prv,
        "coverage_pct": cov_pct,
        "benchmarks": bench_info,
    }, errs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pull", action="store_true", help="Skip yfinance price pull; verify gates & run radars only")
    ap.add_argument("--skip-fund-radar", action="store_true", help="Skip 4-Active/B4_6 live radar refresh")
    ap.add_argument("--skip-pv-radar", action="store_true", help="Skip R1/V2 live radar refresh")
    ap.add_argument("--json", action="store_true", help="Print JSON summary only")
    args = ap.parse_args()

    lf = open(LOCK_FILE, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(json.dumps({"status": "SKIPPED_LOCKED", "lock": str(LOCK_FILE)}))
        return 0

    t0 = time.time()
    errors: list[str] = []
    warnings: list[str] = []
    expected_date = _expected_latest_us_close()

    # Step 1: Incremental US price DB + 13 benchmarks
    if not args.skip_pull:
        rc1, out1, err1 = _run_cmd([sys.executable, str(SCRIPTS / "us_price_db_pull.py"), "--incremental", "--merge"], timeout_s=600)
        if rc1 != 0:
            errors.append(f"us_price_db_pull rc={rc1}: {(err1 or out1)[-240:]}")
        rc2, out2, err2 = _run_cmd([sys.executable, str(SCRIPTS / "us_price_db_benchmarks.py")], timeout_s=180)
        if rc2 != 0:
            errors.append(f"us_price_db_benchmarks rc={rc2}: {(err2 or out2)[-240:]}")

    # Step 2: Zero-lag hard gates (max_date + >=95% coverage)
    price_health, gate_errs = _verify_price_gates(expected_date)
    errors.extend(gate_errs)

    # Step 3: Fundamental live radars (4-Active + B4_6) — non-blocking warning if transient timeout
    fund_radar_res = None
    if not args.skip_fund_radar and not gate_errs:
        try:
            rc3, out3, err3 = _run_cmd([sys.executable, str(SCRIPTS / "us_ops/refresh_fundamental_radars.py"), "--date", expected_date], timeout_s=420)
            if rc3 == 0:
                fund_radar_res = _parse_trailing_json(out3)
            else:
                warnings.append(f"fund_radars rc={rc3}: {(err3 or out3)[-240:]}")
        except Exception as e:
            warnings.append(f"fund_radars exc: {e}")

    # Step 4: Pure PV dual-radar (R1 + V2)
    pv_radar_res = None
    if not args.skip_pv_radar and not gate_errs:
        try:
            rc4, out4, err4 = _run_cmd([sys.executable, str(SCRIPTS / "us_ops/refresh_pv_radars.py"), "--date", expected_date], timeout_s=420)
            if rc4 == 0:
                pv_radar_res = _parse_trailing_json(out4)
            else:
                warnings.append(f"pv_radars rc={rc4}: {(err4 or out4)[-240:]}")
        except Exception as e:
            warnings.append(f"pv_radars exc: {e}")

    # Step 4.5: Daily 8s price-only V4 core board refresh (eliminates 1-4d weekday lag for pick/us)
    v4_daily_res = None
    if not errors and (SCRIPTS / "us_ops/us_v4_weekly_refresh.py").exists():
        try:
            rc45, out45, err45 = _run_cmd([sys.executable, str(SCRIPTS / "us_ops/us_v4_weekly_refresh.py")], timeout_s=120)
            if rc45 == 0:
                v4_daily_res = _parse_trailing_json(out45)
            else:
                warnings.append(f"v4_daily_refresh rc={rc45}: {(err45 or out45)[-200:]}")
        except Exception as e:
            warnings.append(f"v4_daily_refresh exc: {e}")

    # Step 4.6: Pure-local PIT earnings-triggered stale-model priority snapshot (owned by research)
    stale_prio_res = None
    stale_script = ROOT / "research/scripts/us_earnings_stale_priority.py"
    if not errors and stale_script.exists():
        try:
            rc46, out46, err46 = _run_cmd([sys.executable, str(stale_script)], timeout_s=60)
            if rc46 == 0:
                stale_prio_res = _parse_trailing_json(out46)
            else:
                warnings.append(f"stale_model_priority rc={rc46}: {(err46 or out46)[-200:]}")
        except Exception as e:
            warnings.append(f"stale_model_priority exc: {e}")

    # Step 5: Audit permanent fundamentals snapshot (fast read-only check; picks up fresh V4 as_of_date)
    fund_db = None
    try:
        rc5, out5, _ = _run_cmd([sys.executable, str(SCRIPTS / "us_ops/us_fundamentals_sync.py")], timeout_s=60)
        if rc5 == 0:
            fund_db = _parse_trailing_json(out5)
    except Exception as e:
        warnings.append(f"fund_db_check exc: {e}")

    status = "GREEN_ZERO_LAG" if (not errors and not warnings) else ("GREEN_WITH_WARNINGS" if not errors else "RED_LAGGED_OR_ERROR")
    health = {
        "status": status,
        "expected_us_close_date": expected_date,
        "checked_at": datetime.now(TZ_BJ).isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 1),
        "errors": errors,
        "warnings": warnings,
        "price_db": price_health,
        "fundamental_radars": fund_radar_res,
        "pv_radars": pv_radar_res,
        "v4_daily_refresh": v4_daily_res,
        "stale_model_priority": stale_prio_res,
        "fundamentals_permanent": fund_db,
    }
    _atomic_json(health, HEALTH_JSON)
    if errors:
        _atomic_json(health, ALERT_JSON)
    elif ALERT_JSON.exists():
        ALERT_JSON.unlink(missing_ok=True)

    print(json.dumps(health, ensure_ascii=False, indent=2))
    fcntl.flock(lf, fcntl.LOCK_UN)
    lf.close()
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
