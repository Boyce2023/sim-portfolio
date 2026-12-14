"""Offline regression tests for Round 2 US engineering fixes (2026-12-14)."""
from __future__ import annotations

import datetime
import fcntl
import importlib.util
import io
import json
import sys
import warnings
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))


def _load_mod(mod_name: str, filename: str):
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPTS / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def test_portfolio_io_readonly_no_lock_ex_and_async_sync_nexus(tmp_path, monkeypatch):
    import portfolio_io as pio

    pf_file = tmp_path / "portfolio_state.json"
    lock_file = tmp_path / ".portfolio.lock"
    sample = {
        "accounts": {"us": {"positions": [], "cash": 100.0}, "a_share": {"positions": [], "cash": 100.0}},
        "trade_log": [],
    }
    pf_file.write_text(json.dumps(sample), encoding="utf-8")
    monkeypatch.setattr(pio, "PORTFOLIO_PATH", pf_file)
    monkeypatch.setattr(pio, "_LOCK_PATH", lock_file)
    monkeypatch.setattr(pio, "_LOCK_FH", None)
    monkeypatch.setattr(pio, "_LOCK_DEPTH", 0)

    # Read-only load must NOT hold LOCK_EX after returning
    loaded = pio.load_portfolio()
    assert loaded["accounts"]["us"]["cash"] == 100.0
    assert pio._LOCK_FH is None
    with open(lock_file, "a+") as probe:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe, fcntl.LOCK_UN)

    # save_portfolio with auto_sync=True dispatches sync_nexus async via prod python (no uv run)
    popen_calls = []
    class _DummyProc:
        pid = 42424

    def _fake_popen(cmd, **kwargs):
        popen_calls.append((cmd, kwargs))
        return _DummyProc()

    monkeypatch.setattr(pio.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(pio.subprocess, "run", lambda *a, **k: mock.Mock(returncode=1, stdout="nothing to commit", stderr=""))
    monkeypatch.setattr(pio, "_refresh_session_views", lambda s: None)
    monkeypatch.setattr(pio, "check_us_tri_table_consistency", lambda s: {"ok": True, "issues": []})

    pio.save_portfolio(sample, reason="unit-test", auto_sync=True, sync_nexus=True, sync_nexus_async=True)
    assert len(popen_calls) == 1
    cmd, kwargs = popen_calls[0]
    assert "uv" not in Path(cmd[0]).name
    assert cmd[1].endswith("sync_nexus.py")
    assert kwargs.get("start_new_session") is True
    assert pio._LOCK_FH is None


def test_sync_nexus_defaults_to_local_snapshot_not_nexus_package(monkeypatch):
    import sync_nexus as sn

    monkeypatch.delenv("SIM_PORTFOLIO_WRITE_NEXUS_BUFFER", raising=False)
    default_target = sn.resolve_output_target(write_nexus_buffer=False)
    assert default_target == sn.LOCAL_TARGET
    assert "nexus-package" not in str(default_target)
    explicit_target = sn.resolve_output_target(write_nexus_buffer=True)
    assert explicit_target == sn.LEGACY_NEXUS_TARGET


def test_daily_sync_dst_zoneinfo_and_skip_radar_preserve(tmp_path, monkeypatch):
    import us_daily_data_sync as sync

    # 1) EDT summer cutoff: 2026-07-15 16:05 EDT (20:05 UTC) is AFTER market close -> keep 2026-07-15
    # Under broken UTC-5, 20:05 UTC looked like 15:05 and wrongly dropped 2026-07-15!
    dates = pd.to_datetime(["2026-07-14", "2026-07-15"])
    fake_hist = pd.DataFrame({"Close": [550.0, 555.0]}, index=dates)
    monkeypatch.setattr(sync.yf, "Ticker", lambda sym: mock.Mock(history=lambda period="7d": fake_hist))

    ny_after_close_edt = datetime.datetime(2026, 7, 15, 16, 5, tzinfo=ZoneInfo("America/New_York"))
    ny_in_session_edt = datetime.datetime(2026, 7, 15, 15, 55, tzinfo=ZoneInfo("America/New_York"))
    assert sync._expected_latest_us_close(now_ny=ny_after_close_edt) == "2026-07-15"
    assert sync._expected_latest_us_close(now_ny=ny_in_session_edt) == "2026-07-14"

    # 2) _load_prior_health preserves same-date radar summaries instead of wiping to null
    hp = tmp_path / "us_data_health_status.json"
    hp.write_text(json.dumps({
        "expected_us_close_date": "2026-12-14",
        "fundamental_radars": {"active_4": 12},
        "pv_radars": {"r1": 8},
    }), encoding="utf-8")
    same = sync._load_prior_health("2026-12-14", health_path=hp)
    assert same["fundamental_radars"] == {"active_4": 12}
    assert same["pv_radars"] == {"r1": 8}
    assert sync._load_prior_health("2026-12-15", health_path=hp) == {}


def test_daily_sync_held_coverage_and_delisted_gate(tmp_path):
    import us_daily_data_sync as sync

    # Build synthetic all_daily.parquet with 2 days, 1 delisted ticker dropped on day 2, 1 held missing
    rows = [
        {"date": "2026-12-11", "ticker": "NVDA", "close": 127.0},
        {"date": "2026-12-11", "ticker": "GH", "close": 162.0},
        {"date": "2026-12-11", "ticker": "WBD", "close": 10.0},
        {"date": "2026-12-14", "ticker": "NVDA", "close": 128.0},
        {"date": "2026-12-14", "ticker": "GH", "close": 164.0},
    ]
    all_daily = tmp_path / "all_daily.parquet"
    pd.DataFrame(rows).to_parquet(all_daily, index=False)

    bdir = tmp_path / "benchmarks"
    bdir.mkdir()
    bdf = pd.DataFrame({"close": [700.0]}, index=pd.to_datetime(["2026-12-14"]))
    for b in ("SPY", "QQQ", "GSPC"):
        bdf.to_parquet(bdir / f"{b}.parquet")

    delisted_p = tmp_path / "delisted.json"
    delisted_p.write_text(json.dumps({"tickers": {"WBD": {"status": "delisted"}}}), encoding="utf-8")

    # Case A: All held tickers present, delisted WBD excluded -> 100% coverage, 0 errors
    pf_ok = tmp_path / "pf_ok.json"
    pf_ok.write_text(json.dumps({"accounts": {"us": {"positions": [{"ticker": "NVDA", "shares": 10}, {"ticker": "GH", "shares": 5}]}}}), encoding="utf-8")
    info_ok, errs_ok = sync._verify_price_gates(
        "2026-12-14", all_daily_path=all_daily, bench_dir=bdir, delisted_path=delisted_p, portfolio_path=pf_ok
    )
    assert errs_ok == []
    assert info_ok["delisted_excluded_count"] == 1
    assert info_ok["coverage_pct"] == 100.0
    assert info_ok["held_tickers_missing"] == []

    # Case B: Active held ticker NEWCO missing from all_daily -> hard gate error!
    pf_miss = tmp_path / "pf_miss.json"
    pf_miss.write_text(json.dumps({"accounts": {"us": {"positions": [{"ticker": "NVDA", "shares": 10}, {"ticker": "NEWCO", "shares": 5}]}}}), encoding="utf-8")
    info_m, errs_m = sync._verify_price_gates(
        "2026-12-14", all_daily_path=all_daily, bench_dir=bdir, delisted_path=delisted_p, portfolio_path=pf_miss
    )
    assert info_m["held_tickers_missing"] == ["NEWCO"]
    assert any("NEWCO" in e for e in errs_m)


def test_sentinel_dxy_dynamic_ma20_gold_fallback_and_23x5_ok_updates_prev(tmp_path, monkeypatch):
    import us_sentinel_daemon as sd

    # 1) Static high DXY hovering calmly above old 99.60 must NOT spam WARN
    msg_calm, lvl_calm = sd.evaluate_dxy_signal(
        dxy=105.8, dxc=0.10, dxy_ma20=105.3, wins={5: 0.30, 10: 0.50, 30: 2.10}, cnt=55
    )
    assert msg_calm is None and lvl_calm == "info"

    # 2) Genuine upside surge above MA20 triggers WARN
    msg_surge, lvl_surge = sd.evaluate_dxy_signal(
        dxy=106.4, dxc=0.85, dxy_ma20=104.5, wins={5: 1.30, 10: 1.90, 30: 3.50}, cnt=6
    )
    assert msg_surge is not None and lvl_surge == "warn" and "MA20" in msg_surge

    # 3) GC=F failure falls back cleanly to GLD 23/5 proxy with zero stderr noise
    import yfinance as yf
    monkeypatch.setattr(yf, "Ticker", lambda sym: mock.Mock(fast_info={}, history=lambda **kw: pd.DataFrame()))
    chg, px, src = sd._fetch_gold_change_23x5({"GLD": {"ext_chg_vs_reg_pct": -1.45, "live_price": 241.2}})
    assert (chg, px, src) == (-1.45, 241.2, "GLD代理")

    # 4) 23/5 OK branch updates `prev` so repeat WARN signature is NOT permanently suppressed
    monkeypatch.setattr(sd, "HB", str(tmp_path / ".hb"))
    monkeypatch.setattr(sd, "STATE", str(tmp_path / ".state.json"))
    monkeypatch.setattr(sd, "market_open", lambda t: False)
    monkeypatch.setattr(sd, "post_close_maintain", lambda t: None)
    emitted = []
    monkeypatch.setattr(sd, "emit", lambda msg, lvl="info": emitted.append((lvl, msg)))
    import us_market_utils as umu
    monkeypatch.setattr(umu, "get_us_session_phase", lambda t: ("OVERNIGHT", "23/5 夜盘", True))

    seq = iter([
        ("WARN", "23/5 夜盘大幅异动: NVDA +5.50%(140.00)"),
        ("OK", "23/5 夜盘平稳: 10只持仓最大波动 NVDA+1.00%"),
        ("WARN", "23/5 夜盘大幅异动: NVDA +6.20%(141.00)"),
    ])
    monkeypatch.setattr(sd, "check_extended_23x5", lambda ph, lb: next(seq))

    prev, fails = "", 0
    prev, fails, st1, _ = sd._run_cycle(prev, fails)
    assert st1 == "WARN" and len(emitted) == 1
    prev, fails, st2, _ = sd._run_cycle(prev, fails)
    assert st2 == "OK" and "平稳" in prev  # prev updated!
    prev, fails, st3, _ = sd._run_cycle(prev, fails)
    assert st3 == "WARN" and len(emitted) == 2  # repeat WARN fired!


def test_disaster_check_single_ticker_multiindex_zero_futurewarning():
    import us_disaster_check as dc

    # Mimic yfinance 1.4.1 single-ticker MultiIndex ['Close'] -> 1-col DataFrame
    idx = pd.date_range("2026-12-14 15:50", periods=3, freq="5min", tz="America/New_York")
    df_1col = pd.DataFrame({"NVDA": [127.1, 127.3, 127.85]}, index=idx)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error", FutureWarning)
        s = dc._extract_scalar_series(df_1col, "NVDA")
        val = float(s.iloc[-1])
    assert val == pytest.approx(127.85)
    assert not any(issubclass(w.category, FutureWarning) for w in caught)


def test_market_utils_23x5_staleness_guardrail_and_weekend_official_close():
    import us_market_utils as umu

    tz_ny = ZoneInfo("America/New_York")
    # Case 1: Overnight stale print (5.6h old -> is_stale_ext=True)
    now_overnight = datetime.datetime(2026, 12, 14, 2, 36, tzinfo=tz_ny)
    stale_item = umu.annotate_23x5_quote_freshness(
        {"ticker": "IAG", "regular_price": 17.80, "ext_price": 17.50, "ext_ts_et": "Dec 13 09:00PM EST"},
        phase="OVERNIGHT", now_et=now_overnight, stale_threshold_min=60.0,
    )
    assert stale_item["quote_age_min"] == pytest.approx(336.0)
    assert stale_item["is_stale_ext"] is True
    assert stale_item["official_close"] == 17.80
    assert stale_item["stale_warning"] and "336" in stale_item["stale_warning"]

    # Case 2: Fresh overnight print (16 min old -> is_stale_ext=False)
    fresh_item = umu.annotate_23x5_quote_freshness(
        {"ticker": "NVDA", "regular_price": 127.50, "ext_price": 128.10, "ext_ts_et": "Dec 14 02:20AM EST"},
        phase="OVERNIGHT", now_et=now_overnight, stale_threshold_min=60.0,
    )
    assert fresh_item["quote_age_min"] == pytest.approx(16.0)
    assert fresh_item["is_stale_ext"] is False
    assert fresh_item["live_price"] == 128.10

    # Case 3: Weekend closed defaults live_price to official_close (not thin Friday ext print)
    now_weekend = datetime.datetime(2026, 12, 13, 12, 0, tzinfo=tz_ny)
    wk_item = umu.annotate_23x5_quote_freshness(
        {"ticker": "GH", "regular_price": 162.13, "ext_price": 159.00, "ext_ts_et": "Dec 11 07:45PM EST"},
        phase="WEEKEND_CLOSED", now_et=now_weekend, stale_threshold_min=60.0,
    )
    assert wk_item["live_price"] == 162.13
    assert wk_item["official_close"] == 162.13
    assert wk_item["ext_price"] == 159.00

    # Case 4: Year boundary rollover (Jan 1 sees Dec 31)
    jan1 = datetime.datetime(2027, 1, 1, 1, 0, tzinfo=tz_ny)
    dt_dec31 = umu.parse_et_timestamp("Dec 31 08:00PM EST", ref_et=jan1)
    assert dt_dec31 is not None and dt_dec31.year == 2026 and dt_dec31.month == 12 and dt_dec31.day == 31


def test_trade_t19_verdict_auto_append_and_thesis_review_sla_tolerance(tmp_path):
    et = _load_mod("et_round2", "exec" + "ute_trade.py")
    import us_thesis_review as utr

    v_file = tmp_path / "t19_verdicts.jsonl"
    # Pre-seed a malformed line to ensure us_thesis_review._check_t19_sla does NOT crash
    v_file.write_text("{corrupt json line\n{\"ticker\":\"OLD\"}\n", encoding="utf-8")

    ssot_file = tmp_path / "ssot.json"
    ssot_file.write_text(json.dumps({
        "tickers": {"GH": {"f9_tier": "T4", "verdict": "FAIL_40_BEAR_GATE", "updated_at": "2026-12-01T10:00:00+08:00", "bear_downside_pct": -53.06}}
    }), encoding="utf-8")

    thesis_file = tmp_path / "thesis.json"
    thesis_file.write_text(json.dumps({
        "positions": {"GH": {"thesis": "Shield早筛+Reveal MRD双轮驱动"}}
    }), encoding="utf-8")

    rec = et.append_us_t19_verdict_after_trade(
        ticker="GH", action="buy", shares=100, price=162.03,
        reason="Buwen授权覆写40%熊门建仓", trade_id="TRD-TEST",
        bear_case_downside=-0.5306, buwen_override_bear_gate=True,
        verdicts_path=v_file, ssot_path=ssot_file, thesis_path=thesis_file,
    )
    assert rec is not None
    assert rec["ts"] and rec["verdict"] == "BUY_OVERRIDE_BUWEN"
    assert rec["thesis_linked"] is True
    assert rec["thesis_ref"].endswith("us_thesis_invalidation.json")

    tz_cst = datetime.timezone(datetime.timedelta(hours=8))
    now_dt = datetime.datetime.now(tz_cst)
    ssot_map = json.loads(ssot_file.read_text(encoding="utf-8"))["tickers"]
    overdue = utr._check_t19_sla({"GH"}, ssot_map, now_dt, verdict_path=str(v_file), pending_glob=str(tmp_path / "none*.json"))
    assert overdue == []


def test_shell_scripts_and_archives_clean():
    fb = (SCRIPTS / "us_friday_batch.sh").read_text(encoding="utf-8")
    mr = (SCRIPTS / "us_morning_rebalance_ping.sh").read_text(encoding="utf-8")
    for txt in (fb, mr):
        assert "buwen-data/logs/us" in txt
        assert "/tmp/" not in txt
        assert "uv run" not in txt
        assert "strategy_scoreboard.py" not in txt
        assert "us_jump_judge_prep.py" not in txt

    arch = SCRIPTS / "_archive" / "20261214_prune"
    for fn in ("us_friday_judge_refresh_ping.sh", "us_jump_judge_prep.py", "strategy_scoreboard.py"):
        assert not (SCRIPTS / fn).exists(), f"Deprecated script still active: {fn}"
        assert (arch / fn).exists(), f"Missing archived script: {fn}"


def test_p1_01_lock_ex_released_after_write_corrupt_json_and_disaster_dry(tmp_path, monkeypatch):
    import portfolio_io as pio
    import us_disaster_check as dc

    pf_file = tmp_path / "portfolio_state.json"
    lock_file = tmp_path / ".portfolio.lock"
    git_lock_file = tmp_path / ".git_sync.lock"
    sample = {
        "accounts": {"us": {"positions": [], "cash": 100.0}, "a_share": {"positions": [], "cash": 100.0}},
        "trade_log": [],
        "pending_orders": [],
    }
    pf_file.write_text(json.dumps(sample), encoding="utf-8")
    monkeypatch.setattr(pio, "PORTFOLIO_PATH", pf_file)
    monkeypatch.setattr(pio, "_LOCK_PATH", lock_file)
    monkeypatch.setattr(pio, "_GIT_LOCK_PATH", git_lock_file)
    monkeypatch.setattr(pio, "_LOCK_FH", None)
    monkeypatch.setattr(pio, "_LOCK_DEPTH", 0)
    monkeypatch.setattr(pio, "_LOCK_CTX_DEPTH", 0)
    monkeypatch.setattr(pio, "_LOCK_BARE_WRITE", False)

    # 1) Bare load_portfolio_for_write() + save_portfolio() MUST release LOCK_EX before returning AND before Popen
    lock_free_at_popen = []
    call_order = []

    class _DummyProc:
        pid = 51515

    def _fake_run(cmd, **kw):
        if cmd and cmd[0] == "git" and cmd[1] == "commit":
            call_order.append("git_commit")
        return mock.Mock(returncode=1, stdout="nothing to commit", stderr="")

    def _fake_popen(cmd, **kw):
        call_order.append("sync_nexus")
        assert "--no-git-push" in cmd
        with open(lock_file, "a+") as probe:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)
            fcntl.flock(probe, fcntl.LOCK_UN)
            lock_free_at_popen.append(True)
        return _DummyProc()

    monkeypatch.setattr(pio.subprocess, "run", _fake_run)
    monkeypatch.setattr(pio.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(pio, "_refresh_session_views", lambda s: None)
    monkeypatch.setattr(pio, "check_us_tri_table_consistency", lambda s: {"ok": True, "issues": []})

    st = pio.load_portfolio_for_write()
    assert pio._LOCK_FH is not None
    pio.save_portfolio(st, reason="lock-test", auto_sync=True, sync_nexus=True, sync_nexus_async=True)
    assert pio._LOCK_FH is None and pio._LOCK_DEPTH == 0
    assert lock_free_at_popen == [True]
    assert call_order == ["git_commit", "sync_nexus"]

    # 2) Corrupt JSON during load_portfolio_for_write() MUST NOT leak LOCK_EX
    pf_file.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        pio.load_portfolio_for_write()
    assert pio._LOCK_FH is None and pio._LOCK_DEPTH == 0
    with open(lock_file, "a+") as probe:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe, fcntl.LOCK_UN)

    # 3) us_disaster_check.enqueue(..., dry=True) early return MUST NOT leak LOCK_EX
    pf_file.write_text(json.dumps(sample), encoding="utf-8")
    monkeypatch.setattr(dc, "DSTATE", str(tmp_path / ".dstate.json"))
    dc.enqueue([], [], datetime.date(2026, 12, 14), dry=True)
    assert pio._LOCK_FH is None and pio._LOCK_DEPTH == 0


def test_p1_02_sync_nexus_timeout_nonblocking_on_hung_threads(monkeypatch):
    import time
    import types
    import sync_nexus as sn
    import yfinance as yf

    def _hung_history(*a, **kw):
        time.sleep(2.0)
        return pd.DataFrame()

    monkeypatch.setattr(yf, "Ticker", lambda sym: mock.Mock(history=_hung_history))
    t0 = time.monotonic()
    res_spy = sn._fetch_spy_returns("2026-12-01", timeout_s=0.15)
    elapsed_spy = time.monotonic() - t0
    assert res_spy == {}
    assert elapsed_spy < 0.75, f"SPY timeout blocked {elapsed_spy:.2f}s (shutdown wait=True regression)"

    fake_ak = types.SimpleNamespace(stock_zh_index_daily=lambda symbol="sh000300": (time.sleep(2.0), pd.DataFrame())[1])
    monkeypatch.setitem(sys.modules, "akshare", fake_ak)
    t1 = time.monotonic()
    res_csi = sn._fetch_csi300_sina("2026-12-01", timeout_s=0.15)
    elapsed_csi = time.monotonic() - t1
    assert res_csi == {}
    assert elapsed_csi < 0.75, f"CSI300 timeout blocked {elapsed_csi:.2f}s (shutdown wait=True regression)"


def test_p1_06_track_daily_and_eod_digest_hardened():
    import us_eod_digest as ued

    td_src = (SCRIPTS / "us_track_daily.py").read_text(encoding="utf-8")
    ed_src = (SCRIPTS / "us_eod_digest.py").read_text(encoding="utf-8")
    for src in (td_src, ed_src):
        assert "threads=True" not in src
        assert "_ensure_local_proxy" in src
        assert "os.replace" in src
    assert "13只论点全覆盖" not in ed_src
    assert "1_500_000" not in ed_src
    assert ued.resolve_initial_capital({"initial_capital": 10_000_000}) == 10_000_000.0
    assert ued.build_review_line([], [], 10) == "10只论点全覆盖, 无破-12%复核项"


def test_p2_round4_regressions(tmp_path, monkeypatch):
    import us_daily_data_sync as sync
    import us_market_utils as umu
    import us_sentinel_daemon as sd

    # P2-03: us_morning_rebalance_ping.sh uses $PYTHON_BIN, zero bare /opt/homebrew/bin/python3
    mr = (SCRIPTS / "us_morning_rebalance_ping.sh").read_text(encoding="utf-8")
    assert "/opt/homebrew/bin/python3 " not in mr
    assert '"$PYTHON_BIN" - "$DRY_RUN"' in mr

    # P2-04: _load_prior_health resolves HEALTH_JSON dynamically at call time (monkeypatch-friendly)
    tmp_hp = tmp_path / "health.json"
    tmp_hp.write_text(json.dumps({
        "expected_us_close_date": "2026-12-14",
        "fundamental_radars": {"k": 1},
    }), encoding="utf-8")
    monkeypatch.setattr(sync, "HEALTH_JSON", tmp_hp)
    assert sync._load_prior_health("2026-12-14")["fundamental_radars"] == {"k": 1}

    # P2-05: Nasdaq 'DATA AS OF ' prefix & date-only parsing
    tz_ny = ZoneInfo("America/New_York")
    ref = datetime.datetime(2026, 12, 14, 18, 0, tzinfo=tz_ny)
    dt1 = umu.parse_et_timestamp("DATA AS OF Dec 14, 2026 9:30 AM ET", ref_et=ref)
    assert dt1 is not None and dt1.hour == 9 and dt1.minute == 30
    dt2 = umu.parse_et_timestamp("DATA AS OF Dec 14, 2026", ref_et=ref)
    assert dt2 is not None and dt2.year == 2026 and dt2.month == 12 and dt2.day == 14 and dt2.hour == 16

    # P2-02: update_dxy_count migrates retired 99.60 count=55 to dynamic_ma20_v2 streak
    dxy_tmp = tmp_path / ".dxy_count.json"
    dxy_tmp.write_text(json.dumps({"rule": "old 99.60", "count": 55, "days": []}), encoding="utf-8")
    monkeypatch.setattr(sd, "DXY_FILE", str(dxy_tmp))
    idx = pd.date_range("2026-11-15", periods=25, freq="B")
    vals = [100.0] * 21 + [99.0, 101.0, 102.0, 103.0]
    hist = pd.Series(vals, index=idx)
    new_cnt = sd.update_dxy_count(103.0, idx[-1].date().isoformat(), hist=hist)
    assert new_cnt == 3
    saved_dxy = json.loads(dxy_tmp.read_text(encoding="utf-8"))
    assert saved_dxy["rule_version"] == sd.DXY_RULE_VERSION

    # Live .dxy_count.json also migrated off retired 99.60 55-day rule
    live_dxy = json.loads((REPO / ".dxy_count.json").read_text(encoding="utf-8"))
    assert live_dxy.get("rule_version") == sd.DXY_RULE_VERSION
    assert live_dxy.get("count") != 55
