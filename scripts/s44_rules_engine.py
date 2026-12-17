#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""s44_rules_engine.py — S4.5 (compat S4.4) strict-PIT rules, abnormal reset, edge classifier & ranking engine."""
from __future__ import annotations

import datetime
import json
import os
import re
import sqlite3
import sys
import threading
import urllib.request
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

os.environ.setdefault("NO_PROXY", "*")

ROOT_DIR = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT_DIR / "sim-portfolio"
CAND_DIR = Path(__file__).resolve().parent
SFC_PQ = SIM_DIR / "data/feature_store/stock_flow_chip_pit.parquet"
ZDJK_DIR = SIM_DIR / "data/kpl/zdjk"
CNINFO_DB = SIM_DIR / "data/cninfo_notices_5y_pit.db"
SW_PIT_PQ = SIM_DIR / "data/v3_deps/sw_2021_pit_clean.parquet"
THM_MASTER_PQ = SIM_DIR / "data/local_stock_theme_master.parquet"
IDX5_CACHE = SIM_DIR / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
S44_IDX_CACHE = CAND_DIR / "s44_index_klines_cache.json"
SEVERE_HIS = SIM_DIR / "data/kpl/severe_his.json"
TGB_CARD_JSON = SIM_DIR / "data/tgb_mainline_today_card.json"
S45_WIDE_RULES_JSON = SIM_DIR / "data/s45_wide_band_rules.json"
A4_SPACE30_VETO_LE_PCT = 18.0

OFFENSIVE_10 = {
    "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban", "s_duli_kayidong",
    "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11", "s_duli_20cm",
}
S44_PRIO = {
    "s_5ban": 0.1, "s_duli_kayidong": 0.2,
    "s_3to4": 1.0, "s_high": 2.0, "s_2to3": 4.0, "s_4to5": 4.5, "s_1to2": 5.0,
    "s_fangong": 12.0,
    "s_20cm_l4_v11": 13.1, "s_20cm_l2_inst": 13.2, "s_20cm_l1_lowopen": 13.3,
    "s_abn12": 14.0, "s_duli_20cm": 14.2, "s_duli_4b": 14.5, "s_a2_tech_top2_yield": 16.0,
}
P421 = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 2.0, "s_20cm_l1_lowopen": 3.0}
T1_S_TIERS = {"3to4_S(>=102)", "high_S(>=96)"}


def _norm_date(dt: str, name: str = "date") -> str:
    s = str(dt or "").strip()[:10]
    try:
        datetime.date.fromisoformat(s)
    except Exception as exc:
        raise ValueError(f"Invalid {name}: {dt!r}") from exc
    return s


def _assert_pit_order(sig_date: str, buy_date: str | None = None) -> tuple[str, str]:
    sd = _norm_date(sig_date, "sig_date")
    if buy_date is not None:
        bd = _norm_date(buy_date, "buy_date")
        if sd > bd:
            raise AssertionError(f"PIT VIOLATION: sig_date ({sd}) > buy_date ({bd})")
        return sd, bd
    return sd, sd


def _assert_sfc_covers(sig_date: str) -> list[str]:
    if not SFC_PQ.exists():
        raise FileNotFoundError(f"Missing SFC_PQ: {SFC_PQ}")
    dts = sorted({str(x)[:10] for x in pq.read_table(SFC_PQ, columns=["date"]).column("date").to_pylist() if x})
    if not dts:
        raise RuntimeError(f"Empty SFC_PQ: {SFC_PQ}")
    if sig_date > dts[-1]:
        raise AssertionError(f"PIT/FRESHNESS VIOLATION: sig_date {sig_date} > SFC_PQ max date {dts[-1]}")
    return [d for d in dts if d <= sig_date]

_SFC_DTS_CACHE: list[str] | None = None


def get_sfc_calendar(sig_date: str | None = None) -> list[str]:
    global _SFC_DTS_CACHE
    if _SFC_DTS_CACHE is None:
        if not SFC_PQ.exists():
            raise FileNotFoundError(f"Missing SFC_PQ: {SFC_PQ}")
        _SFC_DTS_CACHE = sorted({
            str(x)[:10] for x in pq.read_table(SFC_PQ, columns=["date"]).column("date").to_pylist() if x
        })
        if not _SFC_DTS_CACHE:
            raise RuntimeError(f"Empty SFC_PQ: {SFC_PQ}")
    if sig_date is None:
        return list(_SFC_DTS_CACHE)
    sd = _norm_date(sig_date, "sig_date")
    if sd > _SFC_DTS_CACHE[-1]:
        raise AssertionError(f"PIT/FRESHNESS VIOLATION: sig_date {sd} > SFC_PQ max {_SFC_DTS_CACHE[-1]}")
    return [d for d in _SFC_DTS_CACHE if d <= sd]


def load_zdjk_pit(sig_date: str, buy_date: str) -> dict[str, dict[str, Any]]:
    """Strict-PIT ZDJK loader: file_date <= sig_date AND start_date <= buy_date <= end_date."""
    sd, bd = _assert_pit_order(sig_date, buy_date)
    if not ZDJK_DIR.exists():
        raise FileNotFoundError(f"Missing ZDJK_DIR: {ZDJK_DIR}")
    files = sorted(ZDJK_DIR.glob("*.json"))
    if not files:
        raise RuntimeError(f"No ZDJK JSON files found in {ZDJK_DIR}")

    active: dict[str, dict[str, Any]] = {}
    used_files = 0
    for fp in files:
        stem = fp.stem
        if len(stem) != 8 or not stem.isdigit():
            continue
        fdt = f"{stem[:4]}-{stem[4:6]}-{stem[6:8]}"
        if fdt > sd:
            continue
        used_files += 1
        obj = json.loads(fp.read_text(encoding="utf-8"))
        if str(obj.get("errcode", "")) != "0" or "List" not in obj:
            raise RuntimeError(f"Malformed ZDJK JSON {fp.name}: errcode={obj.get('errcode')}")
        for it in obj["List"]:
            if not isinstance(it, (list, tuple)) or len(it) < 4:
                continue
            c6 = str(it[0]).strip().zfill(6)
            s_dt, e_dt = str(it[2])[:10], str(it[3])[:10]
            if s_dt <= bd <= e_dt:
                active[c6] = {
                    "code6": c6, "name": str(it[1]),
                    "start_date": s_dt, "end_date": e_dt, "file_date": fdt,
                }
    if sd >= "2026-10-19" and used_files == 0:
        raise RuntimeError(f"No ZDJK JSON files <= {sd} found in {ZDJK_DIR}")
    return active


def _cninfo_reg_10d_counts(sig_date: str) -> dict[str, dict[str, int]]:
    if not CNINFO_DB.exists():
        raise FileNotFoundError(f"Missing CNINFO_DB: {CNINFO_DB}")
    d10 = (datetime.date.fromisoformat(sig_date) - datetime.timedelta(days=10)).isoformat()
    hi_ts = f"{sig_date} 23:59:59"
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT sec_code, pub_datetime_cst, title FROM notices "
            "WHERE pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            "AND (title LIKE '%风险%' OR title LIKE '%核查%' OR title LIKE '%函%')",
            (d10, hi_ts),
        ).fetchall()
    finally:
        con.close()
    seen: set[tuple[str, str, str]] = set()
    out: dict[str, dict[str, int]] = defaultdict(lambda: {"reg_risk_10d": 0, "reg_letter_10d": 0, "halt_10d": 0})
    for sc, pub, title in rows:
        if not sc or not pub or not title:
            continue
        c6, p_s, t = str(sc).zfill(6), str(pub)[:19], str(title)
        key = (c6, p_s[:10], t[:40])
        if key in seen:
            continue
        seen.add(key)
        if "风险提示" in t and ("交易" in t or "波动" in t):
            out[c6]["reg_risk_10d"] += 1
        is_let = (
            ("监管工作函" in t) or ("监管函" in t) or ("关注函" in t)
            or ("问询函" in t and any(k in t for k in ("异常", "波动", "交易", "股价")))
        ) and not any(ex in t for ex in ("回复", "回函", "撤销", "取消", "解除", "向特定对象发行", "专项说明", "核查意见"))
        if is_let:
            out[c6]["reg_letter_10d"] += 1
        if "停牌核查" in t:
            out[c6]["halt_10d"] += 1
    return out


def load_reg_pit(sig_date: str) -> dict[str, dict[str, int]]:
    """Strict-PIT <= sig_date reg_letter_10d, reg_risk_10d, halt_10d (SFC_PQ + CNINFO overlay)."""
    sd = _norm_date(sig_date, "sig_date")
    cal = get_sfc_calendar(sd)
    if sd not in cal:
        raise AssertionError(f"sig_date {sd} is not a trading day in SFC_PQ (latest={cal[-1]})")
    df = pq.read_table(
        SFC_PQ,
        columns=["code6", "reg_risk_10d", "reg_letter_10d", "halt_10d"],
        filters=[("date", "==", sd)],
    ).to_pandas()
    if df.empty:
        raise RuntimeError(f"Empty SFC_PQ slice for date == {sd}")
    out: dict[str, dict[str, int]] = {}
    for r in df.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        out[c6] = {
            "reg_risk_10d": int(r.reg_risk_10d or 0),
            "reg_letter_10d": int(r.reg_letter_10d or 0),
            "halt_10d": int(r.halt_10d or 0),
        }
    cn = _cninfo_reg_10d_counts(sd)
    for c6, cnts in cn.items():
        if c6 not in out:
            out[c6] = dict(cnts)
        else:
            for k in ("reg_risk_10d", "reg_letter_10d", "halt_10d"):
                out[c6][k] = max(out[c6][k], cnts[k])
    return out


_direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _fetch_tx_index(sym: str, bars_n: int = 2000) -> dict[str, float]:
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,,,{bars_n},qfq"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with _direct_opener.open(req, timeout=12) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    node = (raw.get("data") or {}).get(sym) or {}
    bars = node.get("day") or node.get("qfqday") or []
    return {str(b[0])[:10]: float(b[2]) for b in bars if len(b) >= 3 and float(b[2]) > 0}


_IDX_MEM_CACHE: dict[str, dict[str, float]] | None = None


def load_four_indices_pit(sig_date: str) -> dict[str, dict[str, float]]:
    """Load 4 benchmark indices (60:sh000002, 00:sz399107, 30:sz399102, 68:sh000688) strictly <= sig_date."""
    global _IDX_MEM_CACHE
    sd = _norm_date(sig_date, "sig_date")
    req_syms = ("sh000002", "sz399107", "sz399102", "sh000688", "sh000300")
    if _IDX_MEM_CACHE is None:
        raw: dict[str, dict[str, float]] = {}
        if S44_IDX_CACHE.exists():
            raw = json.loads(S44_IDX_CACHE.read_text(encoding="utf-8"))
        elif IDX5_CACHE.exists():
            old = json.loads(IDX5_CACHE.read_text(encoding="utf-8"))
            for k in ("sh000002", "sz399107", "sh000300"):
                if k in old:
                    raw[k] = {str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in old[k].items()}
        _IDX_MEM_CACHE = raw

    dirty = False
    for sym in req_syms:
        mp = _IDX_MEM_CACHE.get(sym) or {}
        if sd not in mp:
            fetched = _fetch_tx_index(sym, 2000 if len(mp) < 1000 else 120)
            if fetched:
                mp.update(fetched)
                _IDX_MEM_CACHE[sym] = mp
                dirty = True
    if dirty:
        tmp = S44_IDX_CACHE.with_name(
            f".{S44_IDX_CACHE.name}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:6]}"
        )
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(_IDX_MEM_CACHE, fh, ensure_ascii=False)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, S44_IDX_CACHE)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise

    bench_map = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}
    out: dict[str, dict[str, float]] = {}
    for p2, sym in bench_map.items():
        mp = _IDX_MEM_CACHE.get(sym) or {}
        if sd not in mp:
            raise RuntimeError(f"Benchmark index {sym} missing sig_date {sd}")
        out[p2] = {d: float(v) for d, v in mp.items() if d <= sd}
    return out


def _calc_abn_and_px93_from_arrays(
    c6: str,
    dts: list[str],
    ac: list[float],
    closes: list[float],
    qfs: list[float],
    ld: list[float],
    mi: list[int],
    imap_arr: list[float],
    imap_dict: dict[str, float],
    th_ord: float,
) -> dict[str, Any]:
    n = len(dts)
    if n < 2:
        return {
            "code6": c6, "last_trade_date": dts[-1] if dts else "",
            "close_sig": float(closes[-1]) if closes else 0.0,
            "space_10d100": 100.0, "space_30d200": 200.0, "min_abn_space": 100.0,
            "veto_a3": False, "veto_a4": False,
            "px_93_limit": 99999.0, "px_93_raw": 99999.0, "px_93_driver": "none",
            "px_95_limit": 99999.0, "px_95_raw": 99999.0, "px_95_driver": "none",
            "last_reset_10d": None, "last_reset_30d": None,
            "trig10_on_sig": False, "trig30_on_sig": False,
        }
    chain = [1.0] * n
    for t in range(1, n):
        vc, vp = imap_arr[mi[t]], imap_arr[mi[t] - 1]
        chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]

    f_ord = f10 = f30 = 0
    rst10_dt: str | None = None
    rst30_dt: str | None = None
    sp10, sp30 = 100.0, 200.0
    t10_last = t30_last = False
    for t in range(1, n):
        at = ac[t]
        if ld[t] <= 5.0 or at <= 0.0 or ac[t - 1] <= 0.0:
            f_ord = f10 = f30 = t
            continue
        if mi[t] - mi[t - 1] > 1:
            if t - 1 > f_ord: f_ord = t - 1
            if t - 1 > f10: f10 = t - 1
            if t - 1 > f30: f30 = t - 1
        ct = chain[t]
        is_last = (t == n - 1)

        lo10 = f10 if f10 > t - 10 else t - 10
        trig10_t = False
        if lo10 <= t - 1:
            if is_last or at >= 1.45 * min(ac[lo10:t]):
                v10 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
                if v10 >= 100.0:
                    trig10_t = True
                    sp10 = 100.0 - v10
                elif is_last:
                    ln10 = f10 if f10 > t - 9 else t - 9
                    sp10 = min((ac[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln10, t + 1))
        if trig10_t:
            f10 = t
            rst10_dt = dts[t]
        t10_last = trig10_t

        lo30 = f30 if f30 > t - 30 else t - 30
        trig30_t = False
        if lo30 <= t - 1:
            if is_last or at >= 2.25 * min(ac[lo30:t]):
                v30 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
                if v30 >= 200.0:
                    trig30_t = True
                    sp30 = 200.0 - v30
                elif is_last:
                    ln30 = f30 if f30 > t - 29 else t - 29
                    sp30 = min((ac[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
        if trig30_t:
            f30 = t
            rst30_dt = dts[t]
        t30_last = trig30_t

    def _calc_px_limit_for_specs(specs: tuple[tuple[int, float, int, str], ...]) -> tuple[float, str]:
        best_px, best_drv = 99999.0, "none"
        for win, dev, fl, tag in specs:
            for p in range(max(fl, n - win), n):
                bi = imap_dict.get(dts[p], 0.0)
                bc = ac[p] * qf_sig
                if bi > 0.0 and bc > 0.0:
                    cand = bc * (1.0 + dev + (ir / bi - 1.0))
                    if cand < best_px:
                        best_px, best_drv = cand, tag
        return best_px, best_drv

    bp, drv = 99999.0, "none"
    bp95, drv95 = 99999.0, "none"
    ir = imap_dict.get(dts[-1], 0.0)
    qf_sig = qfs[-1] if qfs[-1] > 0 else 1.0
    if ir > 0.0:
        bp, drv = _calc_px_limit_for_specs(((10, 0.93, f10, "10d93"), (30, 1.93, f30, "30d193")))
        bp95, drv95 = _calc_px_limit_for_specs(((10, 0.95, f10, "10d95"), (30, 1.95, f30, "30d195")))

    return {
        "code6": c6, "last_trade_date": dts[-1], "close_sig": round(float(closes[-1]), 2),
        "space_10d100": round(float(sp10), 2), "space_30d200": round(float(sp30), 2),
        "min_abn_space": round(float(min(sp10, sp30)), 2),
        "veto_a3": bool(sp10 <= 0.0), "veto_a4": bool(sp30 <= A4_SPACE30_VETO_LE_PCT),
        "px_93_limit": round(float(bp), 2), "px_93_raw": float(bp), "px_93_driver": drv,
        "px_95_limit": round(float(bp95), 2), "px_95_raw": float(bp95), "px_95_driver": drv95,
        "last_reset_10d": rst10_dt, "last_reset_30d": rst30_dt,
        "trig10_on_sig": bool(t10_last), "trig30_on_sig": bool(t30_last),
    }


def compute_abn_spaces_batch(codes: list[str] | set[str], sig_date: str) -> dict[str, dict[str, Any]]:
    """Batch compute 4-index causal abnormal spaces + reset px_93_limit strictly <= sig_date."""
    sd = _norm_date(sig_date, "sig_date")
    c_list = sorted({str(c).strip().zfill(6) for c in codes if c})
    if not c_list:
        return {}
    bad = [c for c in c_list if c[:2] not in ("60", "00", "30", "68")]
    if bad:
        raise ValueError(f"Unsupported board codes in compute_abn_spaces_batch: {bad[:5]}")

    cal = get_sfc_calendar(sd)
    d2i = {d: i for i, d in enumerate(cal)}
    bms = load_four_indices_pit(sd)
    imaps = {k: [float(bms[k].get(d, 0.0)) for d in cal] for k in ("60", "00", "30", "68")}

    df = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "adj_close", "close", "qfq_factor", "listed_days"],
        filters=[("date", "<=", sd), ("code6", "in", c_list)],
    ).to_pandas()
    if df.empty:
        raise RuntimeError(f"No SFC_PQ price rows found <= {sd} for {c_list[:5]}")
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort")

    out: dict[str, dict[str, Any]] = {}
    bench_sym = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}
    for c6, grp in df.groupby("code6", sort=False):
        p2 = str(c6)[:2]
        dts = grp["date"].tolist()
        mi = [d2i[d] for d in dts]
        th = 30.0 if p2 in ("30", "68") else 20.0
        rec = _calc_abn_and_px93_from_arrays(
            str(c6), dts,
            grp["adj_close"].astype(float).tolist(),
            grp["close"].astype(float).tolist(),
            grp["qfq_factor"].astype(float).tolist(),
            grp["listed_days"].astype(float).tolist(),
            mi, imaps[p2], bms[p2], th,
        )
        rec["sig_date"] = sd
        rec["bench_index"] = bench_sym[p2]
        out[str(c6)] = rec
    missing = [c for c in c_list if c not in out]
    if missing:
        raise RuntimeError(f"Codes missing from SFC_PQ <= {sd}: {missing[:5]}")
    return out


def compute_abn_spaces_with_reset(code6: str, sig_date: str) -> dict[str, Any]:
    """Compute historical-reset 10d100% / 30d200% spaces, veto_a3/a4, and next-day px_93_limit."""
    c6 = str(code6).strip().zfill(6)
    return compute_abn_spaces_batch([c6], sig_date)[c6]


def compute_mkt_amt_t1(sig_date: str) -> dict[str, Any]:
    """Compute T-1 SH+SZ total turnover (excl. BSE 920/43/83/87 & ETFs) and s_5ban >= 2.2T guardrail."""
    sd = _norm_date(sig_date, "sig_date")
    cal = get_sfc_calendar(sd)
    if sd not in cal:
        raise AssertionError(f"sig_date {sd} not in SFC_PQ calendar (latest={cal[-1]})")
    df = pq.read_table(SFC_PQ, columns=["code6", "mkt", "amt_yi"], filters=[("date", "==", sd)]).to_pandas()
    if df.empty:
        raise RuntimeError(f"Empty SFC_PQ slice for compute_mkt_amt_t1 on {sd}")
    shsz = df[df["mkt"].isin(["SH10", "SZ10", "20cm"])]
    amt_yi = float(pd.to_numeric(shsz["amt_yi"], errors="coerce").fillna(0.0).sum())
    if amt_yi <= 100.0:
        raise RuntimeError(f"Abnormal SH+SZ mkt_amt_yi={amt_yi} on {sd}")
    amt_t = round(amt_yi / 10000.0, 4)
    # Causal 20-day turnover ratio (<= sig_date) for s_duli_4b macro gate
    idx_sd = cal.index(sd)
    win_dts = cal[max(0, idx_sd - 19) : idx_sd + 1]
    ratio_20d = 1.0
    if len(win_dts) >= 5:
        df20 = pq.read_table(SFC_PQ, columns=["date", "mkt", "amt_yi"], filters=[("date", "in", win_dts)]).to_pandas()
        shsz20 = df20[df20["mkt"].isin(["SH10", "SZ10", "20cm"])]
        day_sums = shsz20.groupby("date")["amt_yi"].sum()
        valid_sums = day_sums[day_sums > 100.0]
        if len(valid_sums) >= 5:
            ma20 = float(valid_sums.mean())
            if ma20 > 100.0:
                ratio_20d = round(amt_yi / ma20, 4)
    if amt_t < 1.3:
        tier_lbl, w10, w15 = "<1.3T", 0.0, 0.0
    elif amt_t < 1.7:
        tier_lbl, w10, w15 = "[1.3T,1.7T)", 0.5, 0.5
    elif amt_t < 2.0:
        tier_lbl, w10, w15 = "[1.7T,2.0T)", 1.0, 1.0
    else:
        tier_lbl, w10, w15 = ">=2.0T", 1.0, 1.5
    return {
        "sig_date": sd,
        "mkt_amt_yi": round(amt_yi, 2),
        "mkt_amt_t": amt_t,
        "mkt_amt_ratio_20d": ratio_20d,
        "veto_5ban_amt_lt13t": bool(amt_yi < 13000.0),
        "veto_5ban_amt_ge22t": bool(amt_yi >= 22000.0),
        "veto_5ban_amt_oob": bool(amt_yi < 13000.0 or amt_yi >= 22000.0),
        "veto_kayidong_amt_oob": bool(amt_yi < 13000.0 or amt_yi >= 22000.0),
        "kayidong_amt_ok": bool(13000.0 <= amt_yi < 22000.0),
        "duli20cm_amt_ok": bool(amt_yi >= 17000.0),
        "duli4b_overheat_ge20t": bool(amt_yi >= 20000.0),
        "duli4b_gate_ok": bool(13000.0 <= amt_yi <= 18500.0 and ratio_20d <= 1.15),
        "s5_tier_label": tier_lbl,
        "s5_w_05_10_10": w10,
        "s5_w_05_10_15": w15,
        "n_stocks": int(len(shsz)),
    }


def compute_mkt_ice_3d_max(sig_date: str) -> dict[str, Any]:
    """Compute strictly <= sig_date market ice streak & 3d max; output veto_l4_ice3 = (mkt_ice_3d_max >= 3)."""
    sd = _norm_date(sig_date, "sig_date")
    cal = get_sfc_calendar(sd)
    if sd not in cal:
        raise AssertionError(f"sig_date {sd} not in SFC_PQ calendar (latest={cal[-1]})")
    lo_dt = cal[max(0, len(cal) - 60)]
    cols = ["date", "code6", "is_st", "listed_days", "high", "pre_close", "ret", "is_zt", "is_dt", "streak"]
    df = pq.read_table(SFC_PQ, columns=cols, filters=[("date", ">=", lo_dt), ("date", "<=", sd)]).to_pandas()
    if df.empty:
        raise RuntimeError(f"Empty SFC_PQ slice for compute_mkt_ice_3d_max [{lo_dt}..{sd}]")
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    lim_raw = np.where(df["code6"].str.startswith(("300", "301", "688", "689")), 0.20,
              np.where(df["code6"].str.startswith(("920", "43", "83", "87")), 0.30, 0.10))
    zt_px = np.round(df["pre_close"].astype(float) * (1.0 + lim_raw), 2)
    hit_zt = (~df["is_st"].astype(bool)) & (df["listed_days"] > 5) & (df["high"].astype(float) >= zt_px - 0.011) & (
        (df["high"].astype(float) / df["pre_close"].astype(float).clip(lower=1e-6) - 1.0) >= (lim_raw - 0.006)
    )
    df["is_zb"] = hit_zt & (~df["is_zt"].astype(bool))
    same_prev = df["code6"] == df["code6"].shift(1)
    df["prev_lb"] = np.where(same_prev, df["streak"].shift(1).fillna(0) >= 2, False)
    df["up_flag"] = df["ret"] > 0

    dm = df.groupby("date").agg(
        mkt_n=("code6", "count"), mkt_zt=("is_zt", "sum"), mkt_dt=("is_dt", "sum"),
        mkt_zb=("is_zb", "sum"), mkt_up=("up_flag", "sum"),
    ).sort_index()
    dm["mkt_up_ratio"] = dm["mkt_up"] / dm["mkt_n"].clip(lower=1)
    dm["mkt_prev_lb_prem"] = df[df["prev_lb"]].groupby("date")["ret"].mean()
    ice_flag = (dm["mkt_up_ratio"] < 0.30) | (dm["mkt_dt"] >= dm["mkt_zt"]) | (dm["mkt_prev_lb_prem"].fillna(0.0) < -0.015)

    st_arr, cur = [], 0
    for f in ice_flag.fillna(False).astype(bool):
        cur = cur + 1 if f else 0
        st_arr.append(cur)
    dm["mkt_ice_streak"] = st_arr
    dm["mkt_ice_3d_max"] = pd.Series(st_arr, index=dm.index).rolling(3, min_periods=1).max().astype(int)
    last = dm.loc[sd]
    m3 = int(last["mkt_ice_3d_max"])
    return {
        "sig_date": sd,
        "mkt_ice_3d_max": m3,
        "mkt_ice_streak": int(last["mkt_ice_streak"]),
        "veto_l4_ice3": bool(m3 >= 3),
        "mkt_zt": int(last["mkt_zt"]),
        "mkt_dt": int(last["mkt_dt"]),
        "mkt_up_ratio": round(float(last["mkt_up_ratio"]), 4),
    }


def _load_sw2_pit_map(sig_date: str) -> dict[str, str]:
    if not SW_PIT_PQ.exists():
        raise FileNotFoundError(f"Missing SW_PIT_PQ: {SW_PIT_PQ}")
    sw = pd.read_parquet(SW_PIT_PQ, columns=["code", "sw2", "start_date", "end_date", "is_sw2021"])
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].astype(str).str[:10]
    act = sw[
        (sw["is_sw2021"] == True)  # noqa: E712
        & (sw["sd"] <= sig_date)
        & ((sw["end_date"].isna()) | (sw["ed"] >= sig_date))
        & sw["sw2"].notna()
    ].sort_values(["c6", "sd"])
    mp = act.drop_duplicates("c6", keep="last").set_index("c6")["sw2"].astype(str).to_dict()
    if THM_MASTER_PQ.exists():
        thm = pd.read_parquet(THM_MASTER_PQ, columns=["code6", "sw2"])
        for r in thm.itertuples(index=False):
            c6 = str(r.code6).zfill(6)
            if c6 not in mp and pd.notna(r.sw2) and str(r.sw2).strip():
                mp[c6] = str(r.sw2).strip()
    return mp


def compute_sw2_max_streak(sig_date: str) -> dict[str, Any]:
    """Compute strictly <= sig_date max streak per SW2 industry; veto_l1l4_sw2_siphon = (sw2_max_stk >= 4)."""
    sd = _norm_date(sig_date, "sig_date")
    cal = get_sfc_calendar(sd)
    if sd not in cal:
        raise AssertionError(f"sig_date {sd} not in SFC_PQ calendar (latest={cal[-1]})")
    df = pq.read_table(
        SFC_PQ, columns=["code6", "name", "is_st", "listed_days", "streak"], filters=[("date", "==", sd)]
    ).to_pandas()
    if df.empty:
        raise RuntimeError(f"Empty SFC_PQ slice for compute_sw2_max_streak on {sd}")
    df["c6"] = df["code6"].astype(str).str.zfill(6)
    df = df[(~df["is_st"].astype(bool)) & (df["listed_days"] >= 10)].copy()
    sw_map = _load_sw2_pit_map(sd)
    df["sw2"] = df["c6"].map(sw_map).fillna("")
    sub = df[df["sw2"] != ""].copy()
    sub["streak_i"] = pd.to_numeric(sub["streak"], errors="coerce").fillna(0).astype(int)

    sw2_max: dict[str, int] = {}
    sw2_leaders: dict[str, list[str]] = {}
    for sw2_nm, grp in sub.groupby("sw2", sort=False):
        mx = int(grp["streak_i"].max())
        sw2_max[str(sw2_nm)] = mx
        if mx >= 4:
            lds = grp[grp["streak_i"] == mx]
            sw2_leaders[str(sw2_nm)] = [f"{r.c6}({r.name}:{int(r.streak_i)}B)" for r in lds.itertuples(index=False)]

    blocked_sw2 = {k: v for k, v in sorted(sw2_max.items(), key=lambda kv: (-kv[1], kv[0])) if v >= 4}
    stock_sw2 = dict(zip(sub["c6"], sub["sw2"]))
    stock_sw2_max = {c6: sw2_max.get(sw, 0) for c6, sw in stock_sw2.items()}
    return {
        "sig_date": sd,
        "sw2_max_stk": sw2_max,
        "blocked_sw2_ge4": blocked_sw2,
        "blocked_sw2_leaders": sw2_leaders,
        "stock_sw2": stock_sw2,
        "stock_sw2_max_stk": stock_sw2_max,
    }


_SID_ALIASES = {
    "3to4": "s_3to4", "high": "s_high", "2to3": "s_2to3", "4to5": "s_4to5",
    "1to2": "s_1to2", "fangong": "s_fangong", "5ban": "s_5ban", "duli_5b": "s_5ban",
    "duli_kayidong": "s_duli_kayidong", "kayidong": "s_duli_kayidong", "独立卡异动": "s_duli_kayidong",
    "duli_20cm": "s_duli_20cm", "L4": "s_20cm_l4_v11", "L2": "s_20cm_l2_inst",
    "L1": "s_20cm_l1_lowopen", "abn12": "s_abn12",
}


def load_tgb_mainline_card() -> dict[str, Any]:
    """Read tgb_mainline_today_card.json as non-binding resonance hint."""
    if not TGB_CARD_JSON.exists():
        return {"target_buy_d": "", "news_date": "", "top_themes": [], "by_code": {}}
    raw = json.loads(TGB_CARD_JSON.read_text(encoding="utf-8"))
    by_code = {str(x.get("c6", "")).zfill(6): x for x in raw.get("items", []) if x.get("c6")}
    return {
        "target_buy_d": str(raw.get("target_buy_d", ""))[:10],
        "news_date": str(raw.get("news_date", ""))[:10],
        "news_summary": str(raw.get("news_summary", "")),
        "top_themes": list(raw.get("top_themes", [])),
        "core4_post_status": dict(raw.get("core4_post_status", {})),
        "by_code": by_code,
    }


def _s44_rank_key(item: dict[str, Any]) -> tuple:
    sid = str(item["sid"])
    p_val = S44_PRIO[sid]
    bh = int(item.get("buy_hhmm", 925) or 925)
    tier = str(item.get("tier", sid))
    sc = float(item.get("score", 0.0) or 0.0)
    tie = float(item.get("tie_amt_bps", item.get("amt_yi", 0.0)) or 0.0)
    code6 = str(item["code6"])
    # S6.2 固定顺位: s_5ban > s_duli_kayidong > {s_3to4, s_high, s_2to3}(含Tier-3条件单) > s_4to5 > s_1to2 > s_fangong > 20cm(L4>L2>L1) > s_abn12 > s_duli_4b > s_a2_tech_top2_yield
    if sid in P421:
        return (13.0, 0, P421[sid], -sc, bh, -tie, code6)
    if sid == "s_5ban":
        return (0.1, 0 if bh <= 925 else 1, p_val, -sc, bh, -tie, code6)
    if sid == "s_duli_kayidong":
        return (0.2, 0 if bh <= 925 else 1, p_val, -sc, bh, -tie, code6)
    if sid in ("s_3to4", "s_high", "s_2to3"):
        phase = 0 if (bh <= 925 or tier in T1_S_TIERS) else 1
        return (1.0, phase, p_val, -sc, bh, -tie, code6)
    if sid in ("s_4to5", "s_1to2", "s_fangong"):
        phase = 0 if bh <= 925 else 1
        return (p_val, phase, p_val, -sc, bh, -tie, code6)
    phase = 0 if (bh <= 925 or tier in T1_S_TIERS) else 1
    return (p_val, phase, p_val, -sc, bh, -tie, code6)


def filter_and_rank_s44(candidates: list[dict[str, Any]], sig_date: str, buy_date: str) -> dict[str, Any]:
    """Apply unified S4.5 filters (A1..A4<=18%, VetoL4_Ice>=3, sw2>=4(L1L4), s_5ban<2.2T) & explicit priority rank."""
    sd, bd = _assert_pit_order(sig_date, buy_date)
    zdjk_map = load_zdjk_pit(sd, bd)
    reg_map = load_reg_pit(sd)
    ice_info = compute_mkt_ice_3d_max(sd)
    sw2_info = compute_sw2_max_streak(sd)
    amt_info = compute_mkt_amt_t1(sd)
    tgb = load_tgb_mainline_card()

    norm_cands: list[dict[str, Any]] = []
    for raw in candidates:
        sid_raw = str(raw.get("sid") or raw.get("strategy") or "").strip()
        sid = _SID_ALIASES.get(sid_raw, sid_raw)
        if sid not in S44_PRIO:
            raise ValueError(f"Unknown strategy sid {sid_raw!r}")
        c6 = str(raw.get("code6") or raw.get("code") or "").strip().zfill(6)
        norm_cands.append({**raw, "sid": sid, "code6": c6})

    abn_map = compute_abn_spaces_batch([x["code6"] for x in norm_cands], sd) if norm_cands else {}
    passed, vetoed = [], []
    for item in norm_cands:
        c6, sid = item["code6"], item["sid"]
        abn = abn_map[c6]
        reg = reg_map.get(c6, {"reg_risk_10d": 0, "reg_letter_10d": 0, "halt_10d": 0})
        sw2_nm = sw2_info["stock_sw2"].get(c6, "")
        sw2_mx = sw2_info["stock_sw2_max_stk"].get(c6, 0)

        veto_reasons: list[str] = []
        if c6 in zdjk_map:
            z = zdjk_map[c6]
            veto_reasons.append(f"A1_zdjk({z['start_date']}..{z['end_date']})")
        if reg["reg_letter_10d"] > 0:
            veto_reasons.append(f"A2_reg_letter_10d={reg['reg_letter_10d']}")
        if sid in OFFENSIVE_10:
            if abn["veto_a3"]:
                veto_reasons.append(f"A3_space10={abn['space_10d100']:.2f}%<=0")
            if abn["veto_a4"]:
                veto_reasons.append(f"A4_space30={abn['space_30d200']:.2f}%<=18")
        if sid == "s_20cm_l4_v11" and ice_info["veto_l4_ice3"]:
            veto_reasons.append(f"U2_VetoL4_Ice={ice_info['mkt_ice_3d_max']}>=3")
        if sid in ("s_20cm_l1_lowopen", "s_20cm_l4_v11") and sw2_mx >= 4:
            veto_reasons.append(f"U4b_sw2_max_stk={sw2_mx}>=4({sw2_nm})")
        if sid == "s_5ban":
            if amt_info.get("veto_5ban_amt_lt13t"):
                veto_reasons.append(f"U6_5ban_amt={amt_info['mkt_amt_t']:.2f}T<1.3T")
            elif amt_info["veto_5ban_amt_ge22t"]:
                veto_reasons.append(f"U6_5ban_amt={amt_info['mkt_amt_t']:.2f}T>=2.2T")
        if sid == "s_duli_kayidong" and amt_info.get("veto_kayidong_amt_oob"):
            if amt_info.get("veto_5ban_amt_lt13t") or float(amt_info.get("mkt_amt_t", 0.0)) < 1.3:
                veto_reasons.append(f"U6_kayidong_amt={amt_info['mkt_amt_t']:.2f}T<1.3T")
            else:
                veto_reasons.append(f"U6_kayidong_amt={amt_info['mkt_amt_t']:.2f}T>=2.2T")
        if sid == "s_duli_20cm" and (not amt_info.get("duli20cm_amt_ok", True)):
            veto_reasons.append(f"U7_duli20cm_amt={amt_info['mkt_amt_t']:.2f}T<1.7T")

        tgb_hit = tgb["by_code"].get(c6) if tgb["target_buy_d"] in ("", bd) else None
        enriched = {
            **item,
            "sig_date": sd, "buy_date": bd,
            "sw2": sw2_nm, "sw2_max_stk": sw2_mx,
            "reg_risk_10d": reg["reg_risk_10d"], "reg_letter_10d": reg["reg_letter_10d"],
            "zdjk_active": c6 in zdjk_map,
            "space_10d100": abn["space_10d100"], "space_30d200": abn["space_30d200"],
            "min_abn_space": abn["min_abn_space"], "px_93_limit": abn["px_93_limit"],
            "px_95_limit": abn.get("px_95_limit"),
            "veto_reasons": veto_reasons,
            "tgb_n_kol": int(tgb_hit["n_kol"]) if tgb_hit else 0,
            "tgb_kols": list(tgb_hit["kols"]) if tgb_hit else [],
            "tgb_tags": list(tgb_hit["tags"]) if tgb_hit else [],
            "tgb_risk_alert": str(tgb_hit.get("risk_alert", "")) if tgb_hit else "",
        }
        (vetoed if veto_reasons else passed).append(enriched)

    passed.sort(key=_s44_rank_key)
    return {
        "sig_date": sd, "buy_date": bd,
        "macro_gates": {"ice": ice_info, "amt": amt_info, "blocked_sw2_ge4": sw2_info["blocked_sw2_ge4"], "zdjk_cnt": len(zdjk_map)},
        "passed": passed, "vetoed": vetoed,
        "top_pick": passed[0] if passed else None,
        "tgb_card_meta": {"target_buy_d": tgb["target_buy_d"], "news_date": tgb["news_date"], "top_themes": tgb["top_themes"]},
    }

_NON_THRESHOLD_WIDE_RULES = frozenset({
    "L4_sw2_eq4_pen4",
    "SH_op2_green75", "SH_op2_red_slope", "SH_lock_slope", "SH_pion25", "SH_csi5_m35",
    "FG_dd60_m5", "FG_cy325", "FG_cool7",
    "S12_open_hi85", "S12_to_hi20", "S12_sp40", "S12_tight36",
    "S34_prev_to_8_32", "S34_mkt_zt_30_90",
    "S45_px_d4_25", "S23_sar30",
})


def load_s45_wide_rules(rules_path: Path | None = None) -> dict[str, Any]:
    """Load S5.0 production rules config (wide_k1 pool is empty in S5.0) from sim-portfolio/data/s45_wide_band_rules.json."""
    fp = Path(rules_path) if rules_path is not None else S45_WIDE_RULES_JSON
    if not fp.exists():
        raise FileNotFoundError(f"Missing S5.0 rules config: {fp}")
    return json.loads(fp.read_text(encoding="utf-8"))


def is_wide_k1_enabled(rules_path: Path | None = None) -> bool:
    """S5.0: returns True only if list2_wide_fallback_pool_k1 is non-empty (False in S5.0: all 20 main wide rules retired)."""
    try:
        cfg = load_s45_wide_rules(rules_path=rules_path)
        return len(cfg.get("list2_wide_fallback_pool_k1") or []) > 0
    except Exception as exc:
        print(f"[WARN_S45_WIDE_RULES] is_wide_k1_enabled fallback=False ({type(exc).__name__}: {exc})", file=sys.stderr)
        return False


def _is_veto_waived_by_wide(veto_reason: str, wide_set: set[str]) -> bool:
    if "L4_sw2_eq4_pen4" in wide_set and veto_reason.startswith("U4b_sw2_max_stk=4>="):
        return True
    return False


def classify_candidate_edge(
    score: float | int | None,
    threshold: float | int,
    veto_reasons: list[str] | tuple[str, ...] | None,
    wide_hits: list[str] | tuple[str, ...] | None = None,
    max_k: int = 1,
    allow_wide_override: bool = False,
) -> dict[str, Any]:
    """Compute counterfactual gap = threshold - score, n_veto, and strict narrow/wide/edge classification.
    In S5.0, all 20 main-portfolio wide_k1 rules are retired; wide_hits are cleared unless allow_wide_override=True.
    """
    thr_f = float(threshold)
    raw_vetos = [str(v).strip() for v in (veto_reasons or []) if str(v).strip()]
    n_veto = len(raw_vetos)
    wide_enabled = bool(allow_wide_override or is_wide_k1_enabled())
    wide_list = [str(w).strip() for w in (wide_hits or []) if str(w).strip()] if wide_enabled else []
    wide_set = set(wide_list)
    red_vetos = [v for v in raw_vetos if not _is_veto_waived_by_wide(v, wide_set)]
    max_k_i = int(max_k) if wide_enabled else 0

    if score is None or (isinstance(score, float) and np.isnan(score)):
        return {
            "status": "pending_score",
            "label": f"非卡边(主因总分未知+挂{n_veto}门)",
            "passed_narrow": False,
            "passed_wide_k1": False,
            "is_true_edge": False,
            "score": None,
            "threshold": round(thr_f, 4),
            "gap": None,
            "n_veto": n_veto,
            "n_red_veto": len(red_vetos),
            "veto_reasons": raw_vetos,
            "wide_hits": wide_list,
            "k_wide": len(wide_list),
            "max_k": max_k_i,
        }

    score_f = float(score)
    gap = round(thr_f - score_f, 4)
    if (n_veto == 0) and (score_f >= thr_f) and (len(wide_list) == 0):
        return {
            "status": "passed_narrow",
            "label": "窄口径过线",
            "passed_narrow": True,
            "passed_wide_k1": False,
            "is_true_edge": False,
            "score": round(score_f, 4),
            "threshold": round(thr_f, 4),
            "gap": gap,
            "n_veto": n_veto,
            "n_red_veto": len(red_vetos),
            "veto_reasons": raw_vetos,
            "wide_hits": wide_list,
            "k_wide": len(wide_list),
            "max_k": max_k_i,
        }

    non_thr_score_fail = bool(wide_list) and all(w in _NON_THRESHOLD_WIDE_RULES for w in wide_list) and (score_f < thr_f)
    if (len(wide_list) > 0) and (len(wide_list) <= max_k_i) and (len(red_vetos) == 0) and (not non_thr_score_fail):
        w_tag = wide_list[0] if len(wide_list) == 1 else "|".join(wide_list)
        return {
            "status": "passed_wide_k1",
            "label": f"★宽口径兜底[k={len(wide_list)}: {w_tag}]",
            "passed_narrow": False,
            "passed_wide_k1": True,
            "is_true_edge": False,
            "score": round(score_f, 4),
            "threshold": round(thr_f, 4),
            "gap": gap,
            "n_veto": n_veto,
            "n_red_veto": len(red_vetos),
            "veto_reasons": raw_vetos,
            "wide_hits": wide_list,
            "k_wide": len(wide_list),
            "max_k": max_k_i,
        }

    if (n_veto == 0) and (0.0 < gap <= 2.0) and (len(wide_list) <= max_k_i):
        status, label, is_edge = "near_edge_score", "★真卡边(门全过,差<=2分)", True
    elif (n_veto == 1) and (gap <= 0.0):
        status, label, is_edge = "near_edge_single_veto", "★真卡边(分够,单门拦)", True
    else:
        gap_txt = f"{round(max(0.0, gap), 2):g}"
        status, label, is_edge = "non_edge", f"非卡边(主因总分差{gap_txt}分+挂{n_veto}门)", False

    return {
        "status": status,
        "label": label,
        "passed_narrow": False,
        "passed_wide_k1": False,
        "is_true_edge": is_edge,
        "score": round(score_f, 4),
        "threshold": round(thr_f, 4),
        "gap": gap,
        "n_veto": n_veto,
        "n_red_veto": len(red_vetos),
        "veto_reasons": raw_vetos,
        "wide_hits": wide_list,
        "k_wide": len(wide_list),
        "max_k": max_k_i,
    }
