#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Regression test suite for astock2 joint engineering hardening (2026-12-15)."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
V3_DIR = SIM / "backtests_astock/v3_long_term_strategy"
A2_DIR = SIM / "backtests_astock2"
SCRIPTS_DIR = SIM / "scripts"
for _p in (V3_DIR, SCRIPTS_DIR, A2_DIR, A2_DIR / "csrc_policy_model"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _atomic_io as aio
import cn_trading_calendar as cal
import l53_track_guard as l53
import l54_polpure_filler as l54
import live_auction_scan as las
import refresh_mainline_wave_elo_daily as rmwe
import v3_daily_pipeline as v3p
import v3_zsxq_shadow as zsxq

TZ_CST = ZoneInfo("Asia/Shanghai")


def test_2027_holiday_gates_all_modules(tmp_path: Path, monkeypatch):
    assert not cal.is_cn_trading_day("2027-01-01")
    assert not cal.is_cn_trading_day("2027-02-08")
    assert cal.is_cn_trading_day("2027-01-04")

    # v3_daily_pipeline._estimate_review_date skips 2027-01-01 New Year holiday
    assert v3p._estimate_review_date("2026-12-31", "2026-12-31", 0, 1) == "2027-01-04"

    # v3_daily_pipeline.run_eod skips 2027-01-01 cleanly when not forced / not dry-run
    class _FakeDT(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2027, 1, 1, 21, 40, 0, tzinfo=tz or TZ_CST)

    monkeypatch.setattr(v3p, "datetime", _FakeDT)
    args = SimpleNamespace(as_of=None, dry_run=False, force=False, state=str(tmp_path / "st.json"))
    res = v3p.run_eod(args)
    assert res["status"] == "HOLIDAY_SKIP"
    assert res["today_cst"] == "2027-01-01"

    # live_auction_scan.scan_daily skips 2027-01-01 cleanly
    rep_p = tmp_path / "rep.json"
    rep_p.write_text(json.dumps({"as_of_date": "2026-12-31", "pending_buys": [{"code": "300394", "close_raw": 100.0}]}))
    with mock.patch.object(las.datetime, "datetime", _FakeDT):
        s_args = SimpleNamespace(dry_run=False, force=False, notify=False, wait_sec=0)
        msg, detail = las.scan_daily(str(rep_p), s_args)
    assert msg is None and detail.get("holiday_skip") is True

    # live_auction_scan.fetch_fresh_quotes rejects stale quote_date on holiday even when |pclose-c_prev|<2.5%
    stale_q = {"300394": {"code": "300394", "open": 100.0, "prev_close": 100.0, "volume": 1000.0, "quote_date": "20261231", "source": "tencent_qt"}}
    _, ok_stale = las.fetch_fresh_quotes(["300394"], {"300394": 100.0}, dry_run=False, preloaded_quotes=stale_q, today_ymd="20270101")
    assert ok_stale is False
    fresh_q = {"300394": {"code": "300394", "open": 100.0, "prev_close": 100.0, "volume": 1000.0, "quote_date": "20270104", "source": "tencent_qt"}}
    _, ok_fresh = las.fetch_fresh_quotes(["300394"], {"300394": 100.0}, dry_run=False, preloaded_quotes=fresh_q, today_ymd="20270104")
    assert ok_fresh is True

    # auto_policy_news_ingest classifies 2027-01-01 as WEEKEND_HOLIDAY
    import auto_policy_news_ingest as apni
    assert apni._infer_release_slot("2027-01-01 10:15:00") == "WEEKEND_HOLIDAY"
    assert apni._infer_release_slot("2027-01-04 10:15:00") == "INTRADAY"

    # v3_zsxq_shadow skips 2027-01-01 when stepping back from 2027-01-04 morning
    prev_dt = zsxq._prev_close_cutoff(None, datetime(2027, 1, 4, 8, 40, tzinfo=TZ_CST))
    assert prev_dt.strftime("%Y-%m-%d") == "2026-12-31"


def test_shell_wrappers_holiday_and_no_push():
    pol_sh = (A2_DIR / "csrc_policy_model/run_policy_daily_eod_sync.sh").read_text(encoding="utf-8")
    assert "--eod', '--no-push'" in pol_sh or "--eod --no-push" in pol_sh
    assert "--eod', '--notify'" not in pol_sh
    assert "/tmp/astock2_policy_daily_sync.log" not in pol_sh
    assert "cn_trading_calendar.py" in pol_sh and "--is-cn-trading-day" in pol_sh

    top5_sh = (A2_DIR / "daily_theme_top5_journal/run_daily_theme_top5.sh").read_text(encoding="utf-8")
    assert "cn_trading_calendar.py" in top5_sh and "--is-cn-trading-day" in top5_sh


def test_v3_daily_pipeline_flock_contention(tmp_path: Path):
    lp = tmp_path / "v3.lock"
    with aio.process_flock(lp, blocking=False):
        with pytest.raises(BlockingIOError):
            with aio.process_flock(lp, blocking=False):
                pass
        # Cross-process contention check
        code = (
            f"import sys; sys.path.insert(0, {str(V3_DIR)!r}); "
            f"import _atomic_io as a; "
            f"a.process_flock({str(lp)!r}, blocking=False).__enter__()"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        assert r.returncode != 0 and "BlockingIOError" in r.stderr
    # After release, re-acquire succeeds
    with aio.process_flock(lp, blocking=False):
        assert lp.exists()


def test_atomic_io_roundtrip_and_9_scripts_clean(tmp_path: Path):
    txt_p = tmp_path / "a.txt"
    aio.atomic_write_text(txt_p, "hello-l54")
    assert txt_p.read_text(encoding="utf-8") == "hello-l54"
    js_p = tmp_path / "b.json"
    aio.atomic_write_json(js_p, {"v": "L5.4", "ok": True})
    assert json.loads(js_p.read_text(encoding="utf-8"))["v"] == "L5.4"
    pq_p = tmp_path / "c.parquet"
    df_in = pd.DataFrame({"code6": ["300394"], "val": [128.07]})
    aio.atomic_write_parquet(df_in, pq_p)
    assert pd.read_parquet(pq_p).equals(df_in)
    pkl_p = tmp_path / "d.pkl"
    aio.atomic_write_pickle(df_in, pkl_p)
    assert pd.read_pickle(pkl_p).equals(df_in)
    assert not list(tmp_path.glob("*.tmp"))

    nine_scripts = [
        V3_DIR / "live_auction_scan.py",
        V3_DIR / "v3_zsxq_shadow.py",
        A2_DIR / "csrc_policy_model/policy_polymarket_ingest_v2.py",
        A2_DIR / "csrc_policy_model/auto_policy_news_ingest.py",
        A2_DIR / "csrc_policy_model/policy_polymarket_board.py",
        A2_DIR / "china_policy_macro_rd027/run_tool1_waterpool_regime_dashboard.py",
        A2_DIR / "daily_theme_top5_journal/daily_theme_top5_scanner.py",
        A2_DIR / "ths_watchlist_sync.py",
        A2_DIR / "live_daily_question_builder.py",
    ]
    for sp in nine_scripts:
        src = sp.read_text(encoding="utf-8")
        assert "_atomic_io" in src, f"Missing _atomic_io in {sp}"


def test_build_mainline_master_anchored_to_a_daily_not_today():
    src = (A2_DIR / "all_a_mainline_master_20261214/build_all_a_mainline_master.py").read_text(encoding="utf-8")
    assert "live_as_of = dt.date.today().isoformat()" not in src
    assert "_resolve_default_live_as_of" in src


def test_live_20261214_fresh_and_synthetic_20261215_zero_red_fault(tmp_path: Path, monkeypatch):
    # 1. Verify live production parquets already advanced cleanly to 2026-12-14
    chk = rmwe.run_daily_refresh(check_only=True)
    assert chk["status"] == "OK"
    assert chk["live_asof"] == "2026-12-14"
    assert chk["elo_max"] == "2026-12-14"
    assert chk["ign_max"] == "2026-12-14"

    # 2. Build isolated synthetic 2026-12-15 sandbox without touching production data
    d_dir = tmp_path / "data"
    r_dir = tmp_path / "rd064"
    (d_dir / "cn_hk_price_db").mkdir(parents=True)
    (d_dir / "feature_store").mkdir(parents=True)
    (d_dir / "mainline_master").mkdir(parents=True)
    r_dir.mkdir(parents=True)

    # Clone a_daily (keep >= 2026-11-01 + append synthetic 2026-12-15 from 2026-12-14)
    ad_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount"]
    ad_recent = pd.read_parquet(
        SIM / "data/cn_hk_price_db/a_daily.parquet",
        columns=ad_cols,
        filters=[("date", ">=", pd.Timestamp("2026-11-01"))],
    )
    ad_14 = ad_recent[ad_recent["date"] == pd.Timestamp("2026-12-14")].copy()
    ad_15 = ad_14.copy()
    ad_15["date"] = pd.Timestamp("2026-12-15")
    aio.atomic_write_parquet(pd.concat([ad_recent, ad_15], ignore_index=True), d_dir / "cn_hk_price_db/a_daily.parquet")
    os.symlink(SIM / "data/cn_hk_price_db/a_delisted_daily.parquet", d_dir / "cn_hk_price_db/a_delisted_daily.parquet")

    # Clone stock_flow_chip_pit (recent + synthetic 2026-12-15)
    sf_recent = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        filters=[("date", ">=", "2026-11-01")],
    )
    sf_15 = sf_recent[sf_recent["date"] == "2026-12-14"].copy()
    sf_15["date"] = "2026-12-15"
    aio.atomic_write_parquet(pd.concat([sf_recent, sf_15], ignore_index=True), d_dir / "feature_store/stock_flow_chip_pit.parquet")

    os.symlink(SIM / "data/mainline_master/all_a_mainline_pit_5y.parquet", d_dir / "mainline_master/all_a_mainline_pit_5y.parquet")
    shutil.copy2(SIM / "data/mainline_master/all_a_mainline_live_master.parquet", d_dir / "mainline_master/all_a_mainline_live_master.parquet")
    shutil.copy2(SIM / "data/mainline_master/stock_wave_elo_pit_5y.parquet", d_dir / "mainline_master/stock_wave_elo_pit_5y.parquet")
    for fn in ("daily_l2_ignition_5y_pit.parquet", "track_discrete_waves_5y_pit.parquet", "stock_wave_realized_panel.parquet", "stock_wave_elo_pit_5y.parquet"):
        shutil.copy2(rmwe.RD064_DIR_DEFAULT / fn, r_dir / fn)

    res1 = rmwe.run_daily_refresh(as_of="2026-12-15", data_dir=d_dir, rd064_dir=r_dir)
    assert res1["status"] == "UPDATED"
    assert res1["live"]["new_live_asof"] == "2026-12-15"
    assert res1["wave_elo"]["elo_max_date"] == "2026-12-15"
    assert res1["wave_elo"]["ign_max_date"] == "2026-12-15"

    # Idempotency check on second run
    res2 = rmwe.run_daily_refresh(as_of="2026-12-15", data_dir=d_dir, rd064_dir=r_dir)
    assert res2["status"] == "FRESH_SKIP"

    # Verify l53_track_guard + l54_polpure_filler see zero RED_SCAN_FAULT on 2026-12-15
    monkeypatch.setattr(l53, "ELO_PQ", d_dir / "mainline_master/stock_wave_elo_pit_5y.parquet")
    monkeypatch.setattr(l53, "ML_LIVE_PQ", d_dir / "mainline_master/all_a_mainline_live_master.parquet")
    monkeypatch.setattr(l54, "ML_LIVE_PQ", d_dir / "mainline_master/all_a_mainline_live_master.parquet")
    monkeypatch.setattr(l54, "IGN_PQ", r_dir / "daily_l2_ignition_5y_pit.parquet")
    monkeypatch.setattr(l54, "STOCK_PQ", d_dir / "feature_store/stock_flow_chip_pit.parquet")
    monkeypatch.setattr(l54, "A_DAILY_PQ", d_dir / "cn_hk_price_db/a_daily.parquet")

    ctx53 = l53.build_l53_ctx("2026-12-15")
    ctx54 = l54.build_l54_filler_ctx("2026-12-15")
    codes = sorted(ad_15["ticker"].astype(str).str[:6].unique().tolist())
    cal_ds = sorted(ad_recent["date"].dt.strftime("%Y-%m-%d").unique().tolist()) + ["2026-12-15"]
    T, N = len(cal_ds), len(codes)
    fake_env = {
        "as_of": "2026-12-15", "allow_live_fetch": True, "cal": cal_ds,
        "d2i": {d: i for i, d in enumerate(cal_ds)}, "codes": codes, "c2j": {c: j for j, c in enumerate(codes)},
        "ht": np.ones((T, N), dtype=bool), "is_st": np.zeros((T, N), dtype=bool),
        "amt_yi": np.full((T, N), 3.0, dtype=np.float32),
        "close": np.full((T, N), 10.0, dtype=np.float32), "ac_ff": np.full((T, N), 10.0, dtype=np.float32),
        "ah": np.full((T, N), 10.5, dtype=np.float32), "al": np.full((T, N), 9.5, dtype=np.float32),
        "ret1": np.zeros((T, N), dtype=np.float32),
    }
    m53 = l53.apply_l53_guards([], "2026-12-15", fake_env, T - 1, {"model_id": "L54_POL_HYB_POLPURE_15D"}, ctx53, is_live=True)
    assert m53["critical"] is False
    assert m53["ml_live_stale"] is False
    assert m53["elo_lag_td"] == 0

    f54 = l54.score_l54_filler_date(fake_env, "2026-12-15", l53_ctx=ctx53, l54_ctx=ctx54, is_live=True)
    assert f54["critical"] is False, f"Unexpected L5.4 filler errors: {f54['errors']}"
    assert f54["errors"] == []
    assert f54["meta"]["elo_lag_td"] == 0
    assert f54["meta"]["live_asof"] == "2026-12-15"
