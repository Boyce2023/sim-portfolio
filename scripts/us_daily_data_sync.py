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

import argparse, fcntl, json, os, socket, subprocess, sys, tempfile, time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd, polars as pl, pyarrow.parquet as pq, yfinance as yf
from us_schema_guards import validate_all_daily_slice, validate_us_positions_list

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
DELISTED_REGISTRY = ROOT / "sim-portfolio/data/us_delisted_or_halted_registry.json"
PORTFOLIO_JSON = ROOT / "sim-portfolio/portfolio_state.json"
LOCK_FILE = Path("/tmp/us_daily_data_sync.lock")
FS_REPLY = Path.home() / ".claude/session-remote/fs-reply.sh"
TZ_BJ = timezone(timedelta(hours=8))
TZ_NY = ZoneInfo("America/New_York")


def _parse_trailing_json(txt: str) -> dict:
    txt = txt.strip()
    idx = txt.rfind("\n{")
    raw = txt[idx + 1:] if idx != -1 else (txt[txt.find("{"):] if "{" in txt else txt)
    return json.loads(raw)


def _atomic_json(obj: dict, path: Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=p.parent, prefix=f".{p.stem}_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, p)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def _load_prior_health(expected_date: str, health_path: Path | None = None) -> dict:
    """读取同一 expected_us_close_date 的既有健康摘要，避免 --skip-*-radar 将已有结果覆写为 null。"""
    hp = HEALTH_JSON if health_path is None else Path(health_path)
    if not hp.exists():
        return {}
    try:
        prev = json.loads(hp.read_text(encoding="utf-8"))
        if isinstance(prev, dict) and prev.get("expected_us_close_date") == expected_date:
            return prev
    except Exception:
        pass
    return {}


def _load_delisted_tickers(registry_path: Path | None = None) -> set[str]:
    rp = DELISTED_REGISTRY if registry_path is None else Path(registry_path)
    if not rp.exists():
        return set()
    try:
        reg = json.loads(rp.read_text(encoding="utf-8"))
        return {str(k).strip().upper() for k in (reg.get("tickers") or {}).keys() if str(k).strip()}
    except Exception:
        return set()


def _load_held_us_tickers(portfolio_path: Path | None = None) -> set[str]:
    pp = PORTFOLIO_JSON if portfolio_path is None else Path(portfolio_path)
    if not pp.exists():
        return set()
    try:
        pf = json.loads(pp.read_text(encoding="utf-8"))
        pos = validate_us_positions_list(pf.get("accounts", {}).get("us", {}).get("positions", []))
        return {
            str(p.get("ticker") or "").strip().upper()
            for p in pos
            if p.get("ticker") and float(p.get("shares") or 0) != 0
        }
    except Exception:
        return set()


def _expected_latest_us_close(now_ny: datetime | None = None) -> str:
    """使用 America/New_York（自动处理 EST/EDT 夏令时）判定最近一个已收盘美股交易日。"""
    if now_ny is None:
        now_ny = datetime.now(TZ_NY)
    elif now_ny.tzinfo is None:
        now_ny = now_ny.replace(tzinfo=TZ_NY)
    else:
        now_ny = now_ny.astimezone(TZ_NY)
    today_ny = pd.Timestamp(now_ny.date())
    in_session = (now_ny.weekday() < 5) and ((9, 30) <= (now_ny.hour, now_ny.minute) < (16, 0))
    try:
        hist = yf.Ticker("SPY").history(period="7d")["Close"].dropna()
        if not hist.empty:
            idx = pd.to_datetime(hist.index).tz_localize(None)
            if idx[-1].normalize() == today_ny and in_session:
                idx = idx[:-1]
            return str(idx[-1].date())
    except Exception:
        pass
    # Fallback to freshly refreshed local SPY benchmark parquet
    spy_b = pd.read_parquet(BENCH_DIR / "SPY.parquet")
    idx = pd.to_datetime(spy_b.index).tz_localize(None)
    if idx[-1].normalize() == today_ny and in_session:
        idx = idx[:-1]
    return str(idx[-1].date())


def _run_cmd(cmd: list[str], timeout_s: int) -> tuple[int, str, str]:
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout_s)
    return p.returncode, p.stdout, p.stderr


def _verify_price_gates(
    expected_date: str,
    *,
    all_daily_path: Path | None = None,
    bench_dir: Path | None = None,
    delisted_path: Path | None = None,
    portfolio_path: Path | None = None,
) -> tuple[dict, list[str]]:
    adp = ALL_DAILY if all_daily_path is None else Path(all_daily_path)
    bdir = BENCH_DIR if bench_dir is None else Path(bench_dir)
    errs = []
    pf = pq.ParquetFile(adp)
    lf_raw = pl.scan_parquet(adp).select(["date", "ticker", "close"])
    dt_type = lf_raw.collect_schema()["date"]
    if isinstance(dt_type, pl.Datetime):
        d_expr = pl.col("date").dt.replace_time_zone(None) if dt_type.time_zone is not None else pl.col("date")
        d_expr = d_expr.dt.cast_time_unit("ns")
    elif dt_type == pl.Date:
        d_expr = pl.col("date").cast(pl.Datetime("ns"))
    else:
        d_expr = pl.col("date").cast(pl.String).str.to_datetime(strict=False).dt.cast_time_unit("ns")
    lf = lf_raw.with_columns(d_expr.alias("date"))
    recent_dates = lf.select(pl.col("date").unique().sort().tail(2)).collect()["date"].to_list()
    if not recent_dates:
        raise ValueError(f"all_daily parquet has no valid dates: {adp}")
    recent_df = lf.filter(pl.col("date").is_in(recent_dates)).with_columns(
        pl.col("ticker").cast(pl.String).str.to_uppercase()
    ).collect()
    recent_df = validate_all_daily_slice(recent_df, full=False)
    cur_dt = recent_dates[-1]
    prv_dt = recent_dates[-2] if len(recent_dates) >= 2 else cur_dt
    max_dt = cur_dt.strftime("%Y-%m-%d")
    d_cur = recent_df.filter(pl.col("date") == cur_dt)
    d_prv = recent_df.filter(pl.col("date") == prv_dt)

    delisted = _load_delisted_tickers(delisted_path)
    prv_tickers = set(d_prv["ticker"].unique().to_list())
    prv_active = prv_tickers - delisted
    delisted_excluded = len(prv_tickers - prv_active)

    n_cur = int(d_cur["ticker"].n_unique())
    d_cur_valid = d_cur.filter(pl.col("close").is_not_null() & pl.col("close").is_not_nan())
    n_valid = int(d_cur_valid["ticker"].n_unique())
    n_prv = max(len(prv_active) if prv_active else int(d_prv["ticker"].n_unique()), 1)
    cov_pct = round(n_valid / n_prv * 100.0, 2)

    if max_dt < expected_date:
        errs.append(f"all_daily max_date={max_dt} lags expected={expected_date}")
    if cov_pct < 95.0:
        errs.append(f"all_daily coverage={cov_pct}% ({n_valid}/{n_prv}) < 95% gate")
    if n_valid < n_cur:
        errs.append(f"all_daily has {n_cur - n_valid} NaN close rows on {max_dt}")

    # 现持仓 100% 强覆盖门禁（剔除已登记退市股）
    held_tickers = _load_held_us_tickers(portfolio_path) - delisted
    cur_valid_tickers = set(d_cur_valid["ticker"].unique().to_list())
    held_missing = sorted(held_tickers - cur_valid_tickers)
    if held_missing:
        errs.append(f"held US positions missing/NaN in all_daily on {max_dt}: {','.join(held_missing)}")

    bench_info = {}
    for b in ("SPY", "QQQ", "GSPC"):
        bp = bdir / f"{b}.parquet"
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
        "prior_day_tickers": int(d_prv["ticker"].n_unique()),
        "prior_active_tickers": n_prv,
        "delisted_excluded_count": delisted_excluded,
        "coverage_pct": cov_pct,
        "held_tickers_checked": sorted(held_tickers),
        "held_tickers_missing": held_missing,
        "benchmarks": bench_info,
    }, errs


def _notify_guard_failure(expected_date: str, errors: list[str]) -> None:
    if not FS_REPLY.exists():
        return
    msg = (
        f"⛔ [美股07:50数据兜底告警] {expected_date} 同步仍失败({len(errors)}项): "
        + " | ".join(str(e)[:120] for e in errors[:3])
    )
    try:
        subprocess.run(["bash", str(FS_REPLY), "--push", msg], capture_output=True, text=True, timeout=20)
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-pull", action="store_true", help="Skip yfinance price pull; verify gates & run radars only")
    ap.add_argument("--skip-fund-radar", action="store_true", help="Skip 4-Active/B4_6 live radar refresh")
    ap.add_argument("--skip-pv-radar", action="store_true", help="Skip R1/V2 live radar refresh")
    ap.add_argument("--guard-if-needed", action="store_true", help="Exit 0 immediately if expected_us_close_date is already GREEN_ZERO_LAG; otherwise run recovery sync and alert on failure")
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
    try:
        expected_date = _expected_latest_us_close()
        prior_health = _load_prior_health(expected_date)
        if (
            args.guard_if_needed
            and prior_health.get("status") == "GREEN_ZERO_LAG"
            and prior_health.get("expected_us_close_date") == expected_date
            and not prior_health.get("errors")
        ):
            print(json.dumps({
                "status": "GUARD_OK_ALREADY_GREEN",
                "expected_us_close_date": expected_date,
                "checked_at": datetime.now(TZ_BJ).isoformat(timespec="seconds"),
                "prior_checked_at": prior_health.get("checked_at"),
            }, ensure_ascii=False, indent=2))
            return 0

        # Step 1: Incremental US price DB + 13 benchmarks
        if not args.skip_pull:
            rc1, out1, err1 = _run_cmd([sys.executable, str(SCRIPTS / "us_price_db_pull.py"), "--incremental", "--merge"], timeout_s=600)
            if rc1 != 0:
                errors.append(f"us_price_db_pull rc={rc1}: {(err1 or out1)[-240:]}")
            rc2, out2, err2 = _run_cmd([sys.executable, str(SCRIPTS / "us_price_db_benchmarks.py")], timeout_s=180)
            if rc2 != 0:
                errors.append(f"us_price_db_benchmarks rc={rc2}: {(err2 or out2)[-240:]}")
            rc2b, out2b, err2b = _run_cmd([sys.executable, str(SCRIPTS / "us_price_db_refresh_aux.py"), "--only", "sectors"], timeout_s=180)
            if rc2b != 0:
                warnings.append(f"us_price_db_refresh_aux(sectors) rc={rc2b}: {(err2b or out2b)[-240:]}")

        # Step 2: Zero-lag hard gates (max_date + >=95% coverage + held 100% coverage)
        price_health, gate_errs = _verify_price_gates(expected_date)
        errors.extend(gate_errs)

        # Step 3: Fundamental live radars (4-Active + B4_6) — preserve prior same-day summary when skipped
        fund_radar_res = prior_health.get("fundamental_radars") if args.skip_fund_radar else None
        if not args.skip_fund_radar and not gate_errs:
            try:
                rc3, out3, err3 = _run_cmd([sys.executable, str(SCRIPTS / "us_ops/refresh_fundamental_radars.py"), "--date", expected_date], timeout_s=420)
                if rc3 == 0:
                    fund_radar_res = _parse_trailing_json(out3)
                else:
                    warnings.append(f"fund_radars rc={rc3}: {(err3 or out3)[-240:]}")
            except Exception as e:
                warnings.append(f"fund_radars exc: {e}")

        # Step 4: Pure PV dual-radar (R1 + V2) — preserve prior same-day summary when skipped
        pv_radar_res = prior_health.get("pv_radars") if args.skip_pv_radar else None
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
            if args.guard_if_needed:
                _notify_guard_failure(expected_date, errors)
        elif ALERT_JSON.exists():
            ALERT_JSON.unlink(missing_ok=True)

        print(json.dumps(health, ensure_ascii=False, indent=2))
        return 0 if not errors else 1
    finally:
        try:
            fcntl.flock(lf, fcntl.LOCK_UN)
        finally:
            lf.close()


if __name__ == "__main__":
    sys.exit(main())
