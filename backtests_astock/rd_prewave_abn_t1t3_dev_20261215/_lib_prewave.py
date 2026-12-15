#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_prewave.py — Strict-PIT causal helpers for PreWave_Abn_T1_T3 (独立卡异动)."""
from __future__ import annotations

import datetime
import json
import os
import sqlite3
import sys
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_prewave_abn_t1t3_dev_20261215"
CACHE_DIR = OUT_DIR / "_cache"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
ABN_PQ = SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215/sfc_abn_spaces_2021_2026.parquet"
BREADTH_PQ = SIM / "data/feature_store/mkt_breadth_daily_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
ZDJK_DIR = SIM / "data/kpl/zdjk"
CNINFO_DB = SIM / "data/cninfo_notices_5y_pit.db"
M5_MAIN_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
BENCH_MAP = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}


def zt_px_half_up(pc: float, mkt: str = "SH10", is_st: bool = False) -> float:
    if not (np.isfinite(pc) and pc > 0.0):
        return np.nan
    lim = Decimal("1.05") if is_st else (Decimal("1.20") if mkt == "20cm" else Decimal("1.10"))
    return float((Decimal(str(round(float(pc), 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def dt_px_half_up(pc: float, mkt: str = "SH10", is_st: bool = False) -> float:
    if not (np.isfinite(pc) and pc > 0.0):
        return np.nan
    lim = Decimal("0.95") if is_st else (Decimal("0.80") if mkt == "20cm" else Decimal("0.90"))
    return float((Decimal(str(round(float(pc), 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load_indices() -> tuple[dict[str, dict[str, float]], dict[str, float], dict[str, float], dict[str, str]]:
    raw = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    bms = {p2: {str(d)[:10]: float(v) for d, v in raw[sym].items()} for p2, sym in BENCH_MAP.items()}
    c3_px = {str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in raw["sh000300"].items()}
    dts = sorted(c3_px.keys())
    d2prev = {dts[i]: dts[i - 1] for i in range(1, len(dts))}
    c3_ret = {dts[i]: (c3_px[dts[i]] / c3_px[dts[i - 1]] - 1.0) for i in range(1, len(dts)) if c3_px[dts[i - 1]] > 0}
    return bms, c3_px, c3_ret, d2prev


def load_zdjk_checker() -> Any:
    rows: list[tuple[str, str, str, str]] = []
    for fp in sorted(ZDJK_DIR.glob("*.json")):
        stem = fp.stem
        if len(stem) != 8 or not stem.isdigit():
            continue
        fdt = f"{stem[:4]}-{stem[4:6]}-{stem[6:8]}"
        obj = json.loads(fp.read_text(encoding="utf-8"))
        for it in obj.get("List", []):
            if isinstance(it, (list, tuple)) and len(it) >= 4:
                rows.append((fdt, str(it[0]).strip().zfill(6), str(it[2])[:10], str(it[3])[:10]))
    by_code: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for fdt, c6, sdt, edt in rows:
        by_code[c6].append((fdt, sdt, edt))

    def _is_active(sig_date: str, buy_date: str, code6: str) -> bool:
        c = str(code6).strip().zfill(6)
        for fdt, sdt, edt in by_code.get(c, ()):
            if fdt <= sig_date and sdt <= buy_date <= edt:
                return True
        return False

    return _is_active


def cninfo_reg_10d_batch(sig_dates: set[str], codes: set[str]) -> dict[tuple[str, str], dict[str, int]]:
    if not sig_dates or not codes or not CNINFO_DB.exists():
        return {}
    min_d = (datetime.date.fromisoformat(min(sig_dates)) - datetime.timedelta(days=11)).isoformat()
    max_ts = f"{max(sig_dates)} 23:59:59"
    c_list = sorted(codes)
    con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
    try:
        ph = ",".join("?" for _ in c_list)
        rows = con.execute(
            f"SELECT sec_code, pub_datetime_cst, title FROM notices "
            f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= ? AND pub_datetime_cst <= ? "
            f"AND (title LIKE '%风险%' OR title LIKE '%核查%' OR title LIKE '%函%')",
            (*c_list, min_d, max_ts),
        ).fetchall()
    finally:
        con.close()

    by_c: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    for sc, pub, title in rows:
        if not sc or not pub or not title:
            continue
        c6, p_dt, t = str(sc).zfill(6), str(pub)[:19], str(title)
        key = (c6, p_dt[:10], t[:40])
        if key in seen:
            continue
        seen.add(key)
        by_c[c6].append((p_dt, t))

    out: dict[tuple[str, str], dict[str, int]] = {}
    for sd in sig_dates:
        d10 = (datetime.date.fromisoformat(sd) - datetime.timedelta(days=10)).isoformat()
        hi_ts = f"{sd} 23:59:59"
        for c6 in c_list:
            rl = rr = hl = 0
            for p_dt, t in by_c.get(c6, ()):
                if not (d10 <= p_dt <= hi_ts):
                    continue
                if "风险提示" in t and ("交易" in t or "波动" in t):
                    rr += 1
                is_let = (
                    ("监管工作函" in t) or ("监管函" in t) or ("关注函" in t)
                    or ("问询函" in t and any(k in t for k in ("异常", "波动", "交易", "股价")))
                ) and not any(ex in t for ex in ("回复", "回函", "撤销", "取消", "解除", "向特定对象发行", "专项说明", "核查意见"))
                if is_let:
                    rl += 1
                if "停牌核查" in t:
                    hl += 1
            if rl or rr or hl:
                out[(sd, c6)] = {"reg_letter_10d": rl, "reg_risk_10d": rr, "halt_10d": hl}
    return out


def compute_abn_full_series(
    dts: list[str], ac: np.ndarray, ld: np.ndarray, mi: np.ndarray, imap_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact causal abnormal series matching s44_rules_engine (sp10, sp30, t10, t30, f10, f30, sp10_f3d)."""
    n = len(dts)
    sp10 = np.full(n, 100.0, dtype=np.float64)
    sp30 = np.full(n, 200.0, dtype=np.float64)
    t10 = np.zeros(n, dtype=bool)
    t30 = np.zeros(n, dtype=bool)
    f10_a = np.zeros(n, dtype=np.int32)
    f30_a = np.zeros(n, dtype=np.int32)
    sp10_f3d = np.full(n, 100.0, dtype=np.float64)
    if n < 2:
        return sp10, sp30, t10, t30, f10_a, f30_a, sp10_f3d
    ac_l, ld_l, mi_l, im_l = ac.tolist(), ld.tolist(), mi.tolist(), imap_arr.tolist()
    chain = [1.0] * n
    for t in range(1, n):
        vc, vp = im_l[mi_l[t]], im_l[mi_l[t] - 1]
        chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]
    f10 = f30 = 0
    for t in range(1, n):
        at = ac_l[t]
        if ld_l[t] <= 5.0 or at <= 0.0 or ac_l[t - 1] <= 0.0:
            f10 = f30 = t
            f10_a[t], f30_a[t] = f10, f30
            continue
        if mi_l[t] - mi_l[t - 1] > 1:
            if t - 1 > f10: f10 = t - 1
            if t - 1 > f30: f30 = t - 1
        ct = chain[t]
        lo10, trig10_t = max(f10, t - 10), False
        if lo10 <= t - 1 and at >= 1.45 * min(ac_l[lo10:t]):
            v10 = max((at / ac_l[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
            if v10 >= 100.0:
                trig10_t, sp10[t] = True, 100.0 - v10
        if not trig10_t:
            ln10 = max(f10, t - 9)
            best_v, best_f3, f3_lo = 1e9, 1e9, max(f10, t - 6)
            for b in range(ln10, t + 1):
                cand = (ac_l[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0
                if cand < best_v: best_v = cand
                if b >= f3_lo and cand < best_f3: best_f3 = cand
            sp10[t] = best_v
            sp10_f3d[t] = best_f3 if best_f3 < 1e8 else best_v
        if trig10_t:
            f10, t10[t], sp10_f3d[t] = t, True, 100.0
        f10_a[t] = f10
        lo30, trig30_t = max(f30, t - 30), False
        if lo30 <= t - 1 and at >= 2.25 * min(ac_l[lo30:t]):
            v30 = max((at / ac_l[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
            if v30 >= 200.0:
                trig30_t, sp30[t] = True, 200.0 - v30
        if not trig30_t:
            ln30 = max(f30, t - 29)
            sp30[t] = min((ac_l[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
        if trig30_t:
            f30, t30[t] = t, True
        f30_a[t] = f30
    return sp10, sp30, t10, t30, f10_a, f30_a, sp10_f3d


def abn_limit_adj(ac: np.ndarray, mi: np.ndarray, imap_arr: np.ndarray, prev_idx: int, f10: int, f30: int, dev10: float = 0.95) -> float:
    """Strictly causal abnormal limit price in adj_close space for day prev_idx+1 using T-1 index."""
    if prev_idx < 0:
        return 99999.0
    ir = float(imap_arr[mi[prev_idx]])
    if ir <= 0.0:
        return 99999.0
    bp = 99999.0
    dev30 = dev10 + 1.0
    for win, dev, fl in ((10, dev10, f10), (30, dev30, f30)):
        for p in range(max(fl, prev_idx + 1 - win), prev_idx + 1):
            bi = float(imap_arr[mi[p]])
            bc = float(ac[p])
            if bi > 0.0 and bc > 0.0:
                cand = bc * (1.0 + dev + (ir / bi - 1.0))
                if cand < bp:
                    bp = cand
    return bp


def classify_prewave_causal(
    s: int, is_zt: np.ndarray, is_st: np.ndarray, stk: np.ndarray, ac: np.ndarray, amt: np.ndarray,
) -> dict[str, Any]:
    """Strictly causal lookback [s-12 .. s-2] before contiguous main-wave start s."""
    lo = max(0, s - 12)
    zt_idx = [b for b in range(lo, s - 1) if bool(is_zt[b]) and (not bool(is_st[b]))]
    if not zt_idx:
        return {"wave_class": "Clean_FlatBase", "pw_sub": "Clean_FlatBase", "pre_stk": 0, "gap_days": -1,
                "wash_ret_net": np.nan, "prewave_gain_net": np.nan, "wash_vol_ratio": np.nan}
    last_zt = zt_idx[-1]
    gap_days = (s - 1) - last_zt
    pre_stk = int(stk[last_zt])
    pre_start = max(0, last_zt - pre_stk + 1)
    if 1 <= gap_days <= 8:
        wcls = "PreWave_1_8d"
        pw_sub = "PW_1B" if pre_stk == 1 else ("PW_2B" if pre_stk == 2 else "PW_3pB")
    else:
        wcls, pw_sub = "Far_Washout_9_11d", "Far_Washout"
    w_amt = amt[last_zt + 1 : s]
    return {
        "wave_class": wcls, "pw_sub": pw_sub, "pre_stk": pre_stk, "gap_days": int(gap_days),
        "wash_ret_net": float(ac[s - 1] / ac[last_zt] - 1.0) if ac[last_zt] > 0 else np.nan,
        "prewave_gain_net": float(ac[s - 1] / ac[pre_start - 1] - 1.0) if (pre_start >= 1 and ac[pre_start - 1] > 0) else np.nan,
        "wash_vol_ratio": float(np.mean(w_amt) / amt[last_zt]) if (len(w_amt) > 0 and amt[last_zt] > 0) else np.nan,
    }
