#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
replay_helpers.py — Read-only historical as-of wrappers for fast_1to2, fast_pry, fast_high_dragon,
and market quote injection from stock_flow_chip_pit.parquet (Zero yfinance, Zero production writes).
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import bisect, datetime, glob, json, re, sqlite3, sys
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
SCRIPTS = SIM / "scripts"
AUDIT_DIR = Path(__file__).resolve().parent
TMP_CACHE_DIR = AUDIT_DIR / "_tmp_caches"
TMP_CACHE_DIR.mkdir(parents=True, exist_ok=True)

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import fast_1to2_today as f12
import fast_pry_today as fpry
import fast_high_dragon_today as fhd


def build_q_map_for_date(pq_day: pd.DataFrame, buy_date: str) -> dict[str, dict]:
    """Construct complete 09:25 market quote map from stock_flow_chip_pit on buy_date."""
    q = {}
    for r in pq_day.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        pre = float(r.pre_close or 0.0)
        op = float(r.open or 0.0)
        hi = float(r.high or 0.0)
        lo = float(r.low or 0.0)
        cl = float(r.close or 0.0)
        is20 = c6.startswith(("30", "688", "689"))
        lim = 1.20 if is20 else 1.10
        zt = float(np.floor(pre * lim * 100.0 + 0.5) / 100.0) if pre > 0 else 999.0
        opct = (op / pre - 1.0) if (pre > 0 and op > 0) else -1.0
        cpct = (cl / pre - 1.0) if (pre > 0 and cl > 0) else 0.0
        # 09:25 unbuyable yizi open: open at zt price (no seller at open if open>=zt-0.005)
        is_yz = bool(op > 0 and op >= zt - (0.011 if is20 else 0.005))
        q[c6] = {
            "code": c6, "name": str(r.name or c6),
            "pre": pre, "pre_c": pre, "open": op, "cur": op, "close": cl,
            "hi": hi, "high": hi, "lo": lo, "low": lo,
            "b1": 1.0 if is_yz else 0.0, "s1": 0.0 if is_yz else 1.0,
            "opct": opct, "open_pct": opct, "cpct": opct, "cur_pct": opct,
            "zt": zt, "zt_px": zt, "zt_price": zt,
            "is_yizi": is_yz, "is_zt_open": bool(op > 0 and op >= zt - 0.011),
            "buyable_open": bool((not is_yz) and op > 0 and op < zt - 0.005),
            "q_dt": buy_date,
        }
    return q


def build_1to2_as_of(df_12_full: pd.DataFrame, sig_date: str, next_dt: str, kpl_all: dict) -> dict:
    """Strictly causal fast_1to2_today cache as of sig_date (no writes to sim-portfolio/data)."""
    df = df_12_full[df_12_full["dt_str"] <= sig_date].copy()
    df = f12._recompute_adjf_technicals(df)
    all_dts, zt_cnt_map, dt_cnt_map, seal_rate_map, promo_ma5_map = f12._compute_daily_mkt_maps(df)
    latest_dt = str(df["dt_str"].max())
    assert latest_dt == sig_date
    gap_days = (datetime.date.fromisoformat(next_dt) - datetime.date.fromisoformat(latest_dt)).days
    is_monday = gap_days >= 3

    # Restrict KPL strictly <= latest_dt via temp monkeypatch on jsonl reading? Easier: call pure metadata loop
    # Monkeypatch f12.KPL_* to filtered temp files? Even faster: write filtered kpl_v2 once or slice in-mem
    # Wait: f12.build_8y_purified_theme_metadata_complete reads KPL_MERGED/5Y/V2.
    # Let's cache truncated kpl jsonl in TMP_CACHE_DIR per sig_date ONLY for >=2026-11-11? No, we need 8y history!
    # Look: write ONE kpl_merged_hist (<2026-11-11) + per-day delta? Even cleaner: monkeypatch open? No, read lines <= latest_dt!
    kpl_tmp = TMP_CACHE_DIR / f"kpl_trunc_{sig_date}.jsonl"
    if not kpl_tmp.exists():
        with open(kpl_tmp, "w", encoding="utf-8") as fout:
            for d_k in sorted(kpl_all.keys()):
                if d_k <= latest_dt:
                    fout.write(json.dumps(kpl_all[d_k], ensure_ascii=False) + "\n")

    orig_paths = (f12.KPL_MERGED_PATH, f12.KPL_5Y_PATH, f12.KPL_V2_PATH, f12.CACHE_PATH)
    orig_load, orig_patch, orig_recomp = f12.load_full_prices, f12._patch_today_daily_if_needed, f12._recompute_adjf_technicals
    try:
        f12.KPL_MERGED_PATH = str(kpl_tmp)
        f12.KPL_5Y_PATH = "/nonexistent_kpl5y"
        f12.KPL_V2_PATH = "/nonexistent_kplv2"
        out_p = TMP_CACHE_DIR / f"1to2_cache_{sig_date}.json"
        f12.CACHE_PATH = str(out_p)
        f12.load_full_prices = lambda: (df, all_dts, zt_cnt_map, dt_cnt_map, seal_rate_map, promo_ma5_map)
        f12._patch_today_daily_if_needed = lambda d: (d, False)
        f12._recompute_adjf_technicals = lambda d: d
        cache_obj = f12.build_cache(verbose=False)
        return cache_obj
    finally:
        f12.KPL_MERGED_PATH, f12.KPL_5Y_PATH, f12.KPL_V2_PATH, f12.CACHE_PATH = orig_paths
        f12.load_full_prices, f12._patch_today_daily_if_needed, f12._recompute_adjf_technicals = orig_load, orig_patch, orig_recomp


def build_pry_as_of(sig_date: str, next_dt: str, df_ad_raw: pd.DataFrame) -> dict:
    """Strictly causal fast_pry_today cache as of sig_date."""
    orig_cf = fpry.CACHE_FILE
    orig_ds = fpry.ds.dataset
    orig_url = fpry.urllib.request.urlopen

    class _FakeDataset:
        def __init__(self, path, format="parquet"):
            self.path = path
        def scanner(self, columns=None, filter=None):
            sub = df_ad_raw[df_ad_raw["dt_str"] <= sig_date]
            cut = (pd.Timestamp(sig_date) - pd.Timedelta(days=65)).strftime("%Y-%m-%d")
            sub = sub[sub["dt_str"] >= cut]
            cols = [c for c in columns if c in sub.columns]
            class _Tbl:
                def __init__(self, d): self.d = d
                def to_table(self): return self
                def to_pandas(self): return self.d.copy()
            return _Tbl(sub[cols])

    try:
        fpry.CACHE_FILE = str(TMP_CACHE_DIR / f"pry_cache_{sig_date}.json")
        fpry.ds.dataset = _FakeDataset
        fpry.urllib.request.urlopen = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("offline_replay"))
        cache = fpry.build_premarket_cache(verbose=False)
        cache["buy_date"] = next_dt
        return cache
    finally:
        fpry.CACHE_FILE = orig_cf
        fpry.ds.dataset = orig_ds
        fpry.urllib.request.urlopen = orig_url


def build_high_as_of(sig_date: str, next_dt: str, df_ad_raw: pd.DataFrame, c1_cache_path: str) -> dict:
    """Strictly causal fast_high_dragon_today cache as of sig_date."""
    orig_cf = fhd.CACHE_FILE
    orig_ds = fhd.ds.dataset
    orig_dt = fhd.datetime
    orig_dd = fhd.DATA_DIR
    orig_batch = fhd.fetch_tencent_batch
    orig_em = fhd.query_eastmoney_lhb_seats

    class _FakeDatetime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.datetime.fromisoformat(f"{sig_date} 18:00:00")

    class _FakeDataset:
        def __init__(self, path, format="parquet"):
            self.path = path
        def scanner(self, columns=None, filter=None):
            sub = df_ad_raw[(df_ad_raw["dt_str"] >= "2026-09-01") & (df_ad_raw["dt_str"] <= sig_date)]
            cols = [c for c in columns if c in sub.columns]
            class _Tbl:
                def __init__(self, d): self.d = d
                def to_table(self): return self
                def to_pandas(self): return self.d.copy()
            return _Tbl(sub[cols])

    # Create isolated temp data dir symlink/copy just for 1to2_premarket_cache.json
    tmp_dd = TMP_CACHE_DIR / f"hd_dd_{sig_date}"
    tmp_dd.mkdir(parents=True, exist_ok=True)
    if os.path.exists(c1_cache_path):
        (tmp_dd / "1to2_premarket_cache.json").write_text(Path(c1_cache_path).read_text(encoding="utf-8"), encoding="utf-8")

    import types as _types
    _fake_dt_mod = _types.SimpleNamespace(
        datetime=_FakeDatetime,
        date=datetime.date,
        timedelta=datetime.timedelta,
    )

    try:
        fhd.CACHE_FILE = str(TMP_CACHE_DIR / f"high_cache_{sig_date}.json")
        fhd.DATA_DIR = str(tmp_dd)
        fhd.datetime = _fake_dt_mod
        fhd.ds.dataset = _FakeDataset
        fhd.fetch_tencent_batch = lambda *a, **kw: {}
        fhd.query_eastmoney_lhb_seats = lambda *a, **kw: ({}, {})
        cache = fhd.build_premarket_cache()
        cache["next_trade_date"] = next_dt
        return cache
    finally:
        fhd.CACHE_FILE = orig_cf
        fhd.DATA_DIR = orig_dd
        fhd.datetime = orig_dt
        fhd.ds.dataset = orig_ds
        fhd.fetch_tencent_batch = orig_batch
        fhd.query_eastmoney_lhb_seats = orig_em
