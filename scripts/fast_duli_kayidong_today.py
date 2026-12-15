#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""fast_duli_kayidong_today.py — Production S6.1 scanner & sell-param helper for s_duli_kayidong (独立卡异动).

Exact backtest parity specification (2026-10+ active window, P0.2):
  1. Macro turnover gate on T (sig_date): SH+SZ (SH10/SZ10/20cm) turnover strictly in [1.3T, 2.2T).
  2. T-day signal pool: 10cm mainboard (60xxxx/00xxxx), non-ST, listed_days > 5, is_zt == True,
     streak in (3, 4, 5) (strictly 3..5 boards, never >= 6 boards).
  3. Causal Pre-Wave Washout (PreWave_1_8d): lookback [max(0, s-12) .. s-2] before main-wave start s,
     latest non-ST ZT has 1 <= (s - 1) - last_zt <= 8 (all pre_stk >= 1).
  4. Causal Abnormal & Regulatory Gate (a14_t_ok):
     0.0 < sp10_t <= 12.0, sp30_t > 18.0, zero active ZDJK, reg_letter_10d == 0, halt_10d == 0.
     (reg_risk_10d and tox_90d are NOT vetoes in a14_t_ok.)
  5. Rank by (-t_amt_yi, code6).
  6. Buy-day T+1 09:25 gate: open > 0, non-ST/delist, non-yizi (open < zt_px - 0.005),
     open_ret < +9.5%, non-locked limit-down (open > dt_px + 0.005).
  7. Exit params (compute_kayidong_sell_params):
     - hold_day == 1: px_95 TP, 09:25 cut below round(pre_close*0.95, 2), 14:55 CLOSE_NOT_ZT if buy_day_sealed else NONE.
     - hold_day == 2: px_95 TP, cut=0.0, 14:55 CLOSE_FORCE.
     - hold_day >= 3: TP=0.0, cut=9999.0, 14:55 CLOSE_FORCE.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
assert "astock_data_layer" not in sys.modules, "FORBIDDEN: astock_data_layer"
sys.dont_write_bytecode = True

ROOT_DIR = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT_DIR / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import independent_regime_guard as irg  # noqa: E402
import s44_rules_engine as eng  # noqa: E402
from cn_trading_calendar import cn_trading_days_between, next_cn_trading_day, prev_cn_trading_day  # noqa: E402
from fast_shadow_4piece_today import fetch_qq  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION after imports"
assert "astock_data_layer" not in sys.modules, "FORBIDDEN astock_data_layer after imports"

DULI_KAYIDONG_ACTIVE_POS_PATH = SIM_DIR / "data/s_duli_kayidong_active_pos.json"
VOL_MIN_YI = 13000.0
VOL_MAX_YI = 22000.0


def _to_qmt_code(code6: str) -> str:
    c6 = str(code6 or "").strip().split(".")[0].zfill(6)
    return f"{c6}.SH" if c6.startswith("6") else f"{c6}.SZ"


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


def compute_abn_full_series(
    dts: list[str], ac: np.ndarray, ld: np.ndarray, mi: np.ndarray, imap_arr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact causal abnormal series matching _lib_prewave / s44_rules_engine."""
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
            if t - 1 > f10:
                f10 = t - 1
            if t - 1 > f30:
                f30 = t - 1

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
                if cand < best_v:
                    best_v = cand
                if b >= f3_lo and cand < best_f3:
                    best_f3 = cand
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


def abn_limit_adj(
    ac: np.ndarray, mi: np.ndarray, imap_arr: np.ndarray,
    prev_idx: int, f10: int, f30: int, dev10: float = 0.95,
) -> tuple[float, str]:
    """Strictly causal abnormal limit price in adj_close space for day prev_idx+1 using T-1 index."""
    if prev_idx < 0:
        return 99999.0, "none"
    ir = float(imap_arr[mi[prev_idx]])
    if ir <= 0.0:
        return 99999.0, "none"
    bp, drv = 99999.0, "none"
    dev30 = dev10 + 1.0
    tag10 = f"10d{int(round(dev10 * 100))}"
    tag30 = f"30d{int(round(dev30 * 100))}"
    for win, dev, fl, tag in ((10, dev10, f10, tag10), (30, dev30, f30, tag30)):
        for p in range(max(fl, prev_idx + 1 - win), prev_idx + 1):
            bi = float(imap_arr[mi[p]])
            bc = float(ac[p])
            if bi > 0.0 and bc > 0.0:
                cand = bc * (1.0 + dev + (ir / bi - 1.0))
                if cand < bp:
                    bp, drv = cand, tag
    return bp, drv


def classify_prewave_causal(
    s: int, is_zt: np.ndarray, is_st: np.ndarray, stk: np.ndarray, ac: np.ndarray, amt: np.ndarray,
) -> dict[str, Any]:
    """Strictly causal lookback [max(0, s-12) .. s-2] before contiguous main-wave start s."""
    lo = max(0, s - 12)
    zt_idx = [b for b in range(lo, s - 1) if bool(is_zt[b]) and (not bool(is_st[b]))]
    if not zt_idx:
        return {
            "wave_class": "Clean_FlatBase", "pw_sub": "Clean_FlatBase", "pre_stk": 0, "gap_days": -1,
            "wash_ret_net": np.nan, "prewave_gain_net": np.nan, "wash_vol_ratio": np.nan,
        }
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
        "wave_class": wcls,
        "pw_sub": pw_sub,
        "pre_stk": pre_stk,
        "gap_days": int(gap_days),
        "wash_ret_net": float(ac[s - 1] / ac[last_zt] - 1.0) if ac[last_zt] > 0 else np.nan,
        "prewave_gain_net": float(ac[s - 1] / ac[pre_start - 1] - 1.0) if (pre_start >= 1 and ac[pre_start - 1] > 0) else np.nan,
        "wash_vol_ratio": float(np.mean(w_amt) / amt[last_zt]) if (len(w_amt) > 0 and amt[last_zt] > 0) else np.nan,
    }


def _resolve_dates(date_arg: str | None, sig_arg: str | None) -> tuple[str, str, bool]:
    cal = eng.get_sfc_calendar()
    latest = cal[-1]
    if sig_arg:
        sd = eng._norm_date(sig_arg, "sig_date")
        if sd not in cal:
            raise AssertionError(f"sig_date {sd} not in SFC_PQ calendar (latest={latest})")
        idx = cal.index(sd)
        if idx + 1 < len(cal):
            return sd, cal[idx + 1], True
        return sd, next_cn_trading_day(sd), False

    bd = eng._norm_date(date_arg, "date") if date_arg else datetime.date.today().isoformat()
    prevs = [d for d in cal if d < bd]
    if not prevs:
        raise AssertionError(f"No trading day < {bd} in SFC_PQ")
    sd = prevs[-1]
    has_buy_eod = bd in cal
    return sd, bd, has_buy_eod


def _load_json_tolerant(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
    if not raw:
        raise ValueError("empty json")
    obj, _ = json.JSONDecoder().raw_decode(raw)
    if not isinstance(obj, dict):
        raise ValueError("non-dict json")
    return obj


def _load_active_pos_codes() -> set[str]:
    out: set[str] = set()
    if not DULI_KAYIDONG_ACTIVE_POS_PATH.exists():
        return out
    try:
        lk = _load_json_tolerant(DULI_KAYIDONG_ACTIVE_POS_PATH)
        for hc in (lk.get("held_codes") or []):
            c_norm = str(hc).strip().split(".")[0]
            if c_norm.isdigit():
                out.add(c_norm.zfill(6))
        for hp in (lk.get("positions") or []):
            if isinstance(hp, dict) and int(hp.get("volume") or 1) > 0:
                c_norm = str(hp.get("code") or hp.get("code6") or "").strip().split(".")[0]
                if c_norm.isdigit():
                    out.add(c_norm.zfill(6))
    except Exception as exc:
        print(f"[WARN_KAYIDONG_LOCK_READ] {DULI_KAYIDONG_ACTIVE_POS_PATH}: {exc}", file=sys.stderr)
    return out


def _compute_px95_asof(code6: str, asof_date: str) -> dict[str, Any]:
    """Compute exact causal px_95_limit as of asof_date using full SFC_PQ history <= asof_date."""
    c6 = str(code6).strip().split(".")[0].zfill(6)
    p2 = c6[:2]
    if p2 not in ("60", "00"):
        raise ValueError(f"Unsupported mainboard code6 for s_duli_kayidong: {c6!r}")
    sd = eng._norm_date(asof_date, "asof_date")
    cal = eng.get_sfc_calendar(sd)
    d2i = {d: i for i, d in enumerate(cal)}
    bms = eng.load_four_indices_pit(sd)
    imap_arr = np.array([float(bms[p2].get(d, 0.0)) for d in cal], dtype=np.float64)

    df = pq.read_table(
        eng.SFC_PQ,
        columns=["date", "code6", "close", "adj_close", "qfq_factor", "listed_days"],
        filters=[("date", "<=", sd), ("code6", "==", c6)],
    ).to_pandas()
    if df.empty:
        return {"px_95_limit": 0.0, "px_95_raw": 0.0, "px_95_driver": "missing_sfc", "asof_close": 0.0}
    df["date"] = df["date"].astype(str).str[:10]
    df = df.drop_duplicates("date", keep="last").sort_values("date", kind="mergesort").reset_index(drop=True)
    dts = df["date"].tolist()
    ac = df["adj_close"].fillna(0.0).to_numpy(np.float64)
    cl = df["close"].fillna(0.0).to_numpy(np.float64)
    qf = df["qfq_factor"].fillna(1.0).to_numpy(np.float64)
    ld = df["listed_days"].fillna(0).to_numpy(np.float64)
    mi = np.array([d2i[d] for d in dts], dtype=np.int32)

    _, _, _, _, f10_a, f30_a, _ = compute_abn_full_series(dts, ac, ld, mi, imap_arr)
    last_i = len(dts) - 1
    lim_adj, drv = abn_limit_adj(ac, mi, imap_arr, last_i, int(f10_a[last_i]), int(f30_a[last_i]), dev10=0.95)
    qf_last = float(qf[last_i]) if qf[last_i] > 0.0 else 1.0
    px_raw = float(lim_adj * qf_last) if lim_adj < 99990.0 else 0.0
    px_lim = round(px_raw, 2) if px_raw > 0.0 else 0.0
    asof_close = float(cl[last_i]) if dts[last_i] == sd else 0.0
    return {
        "px_95_limit": px_lim,
        "px_95_raw": px_raw,
        "px_95_driver": drv,
        "asof_close": asof_close,
        "last_bar_date": dts[last_i],
    }


def compute_kayidong_sell_params(
    code6: str,
    buy_date: str,
    trade_date: str,
    pre_close: float = 0.0,
    buy_day_sealed: bool | None = None,
) -> dict[str, Any]:
    """Compute QMT V25.2 / emitter sell parameters for s_duli_kayidong."""
    c6 = str(code6).strip().split(".")[0].zfill(6)
    b_dt = eng._norm_date(buy_date, "buy_date")
    t_dt = eng._norm_date(trade_date, "trade_date")
    prev_td = prev_cn_trading_day(t_dt)
    if b_dt < t_dt:
        between_tds = [d for d in cn_trading_days_between(b_dt, t_dt) if b_dt < d < t_dt]
        hold_day = len(between_tds) + 1
    else:
        hold_day = 1

    if buy_day_sealed is None:
        bdf = pq.read_table(
            eng.SFC_PQ,
            columns=["date", "code6", "is_zt"],
            filters=[("date", "==", b_dt), ("code6", "==", c6)],
        ).to_pandas()
        if not bdf.empty:
            sealed_flag = bool(bdf.iloc[-1]["is_zt"])
        else:
            print(
                f"[WARN_KAYIDONG_MISSING_BUY_DAY_SFC] buy_day_sealed unavailable in SFC_PQ for {c6} on {b_dt}; defaulting conservatively to True (D1 SELL_1455_MODE=CLOSE_NOT_ZT)",
                file=sys.stderr,
            )
            sealed_flag = True
    else:
        sealed_flag = bool(buy_day_sealed)

    sfc_cal = eng.get_sfc_calendar()
    sfc_max = sfc_cal[-1] if sfc_cal else ""
    if sfc_max and prev_td <= sfc_max:
        px95_info = _compute_px95_asof(c6, prev_td)
    else:
        print(
            f"[WARN_KAYIDONG_STALE_SFC_PX95] {c6} trade_date={t_dt} prev_td={prev_td} > SFC_PQ max={sfc_max or 'EMPTY'}; fallback px95",
            file=sys.stderr,
        )
        if sfc_max:
            px95_info = _compute_px95_asof(c6, sfc_max)
            px95_info["asof_close"] = 0.0
            px95_info["px_95_driver"] = f"{px95_info['px_95_driver']}|stale_sfc_{sfc_max}"
        else:
            px95_info = {"px_95_limit": 0.0, "px_95_raw": 0.0, "px_95_driver": "missing_sfc", "asof_close": 0.0}
    px_95 = float(px95_info["px_95_limit"])
    eff_pre_close = float(pre_close or 0.0)
    if eff_pre_close <= 0.0:
        eff_pre_close = float(px95_info.get("asof_close") or 0.0)
        if eff_pre_close <= 0.0 and hold_day == 1:
            print(
                f"[WARN s_duli_kayidong] pre_close<=0 and SFC_PQ missing {c6} on {prev_td}; SELL_0925_CUT_BELOW=0.0",
                file=sys.stderr,
            )

    if hold_day <= 1:
        sell_tp = px_95
        sell_cut = round(eff_pre_close * 0.95, 2) if eff_pre_close > 0.0 else 0.0
        mode_1455 = "CLOSE_NOT_ZT" if sealed_flag else "NONE"
    elif hold_day == 2:
        sell_tp = px_95
        sell_cut = 0.0
        mode_1455 = "CLOSE_FORCE"
    else:
        sell_tp = 0.0
        sell_cut = 9999.0
        mode_1455 = "CLOSE_FORCE"

    zt_px = zt_px_half_up(eff_pre_close, "SH10", is_st=False) if eff_pre_close > 0.0 else 0.0
    return {
        "code6": c6,
        "qmt_code": _to_qmt_code(c6),
        "buy_date": b_dt,
        "trade_date": t_dt,
        "prev_td": prev_td,
        "hold_day": int(hold_day),
        "buy_day_sealed": bool(sealed_flag),
        "pre_close": round(eff_pre_close, 2) if eff_pre_close > 0.0 else 0.0,
        "px_95_limit": px_95,
        "px_95_raw": float(px95_info["px_95_raw"]),
        "px_95_driver": str(px95_info["px_95_driver"]),
        "SELL_STRATEGY": "s_duli_kayidong",
        "SELL_PRE_CLOSE": round(eff_pre_close, 2) if eff_pre_close > 0.0 else 0.0,
        "SELL_ZT_PX": float(zt_px) if np.isfinite(zt_px) else 0.0,
        "SELL_PRE_LIMIT_TP_PX": float(sell_tp),
        "SELL_0925_CUT_BELOW": float(sell_cut),
        "SELL_1455_MODE": mode_1455,
        "SELL_GUARD_START_HHMM": 0,
        "SELL_1030_VWAP_CUT": False,
        "SELL_1430_ZHA_BAN_RUN": False,
        "SELL_V232_3TO4_ENABLED": False,
        "SELL_V232_20CM_ENABLED": False,
        "SELL_V232_2TO3_ENABLED": False,
        "active_pos_path": str(DULI_KAYIDONG_ACTIVE_POS_PATH),
    }


def _is_live_quote_fresh(q: dict[str, Any], bd: str) -> bool:
    if not q:
        return False
    q_dt = str(q.get("q_dt") or "")
    q_hhmm = str(q.get("q_hhmm") or "")
    return bool(q_dt == bd and len(q_hhmm) == 4 and q_hhmm.isdigit() and q_hhmm >= "0925")


def scan_duli_kayidong(
    buy_date: str | None = None,
    sig_date: str | None = None,
    live: bool = False,
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    exclude_codes: set[str] | None = None,
) -> dict[str, Any]:
    """Scan s_duli_kayidong (独立卡异动, P0.2, [1.3T, 2.2T)) strictly PIT."""
    sd, bd, has_buy_eod = _resolve_dates(buy_date, sig_date)
    cal = eng.get_sfc_calendar(sd)
    d2i = {d: i for i, d in enumerate(cal)}

    mkt_info = eng.compute_mkt_amt_t1(sd)
    mkt_amt_yi = float(mkt_info.get("mkt_amt_yi") or 0.0)
    mkt_amt_t = float(mkt_info.get("mkt_amt_t") or 0.0)
    vol_gate_ok = bool(VOL_MIN_YI <= mkt_amt_yi < VOL_MAX_YI)
    if vol_gate_ok:
        veto_reason = ""
    elif mkt_amt_yi < VOL_MIN_YI:
        veto_reason = f"T-1成交额{mkt_amt_t:.4f}T({mkt_amt_yi:.2f}亿)<1.3T(缩量停做)"
    else:
        veto_reason = f"T-1成交额{mkt_amt_t:.4f}T({mkt_amt_yi:.2f}亿)>=2.2T(过热停做)"

    # Stage 1: fast T-day filter on sig_date
    sig_cols = [
        "code6", "name", "mkt", "is_st", "listed_days", "close", "pre_close",
        "amt_yi", "turn_pct", "real_free_mcap_yi", "is_zt", "is_yizi", "streak",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    sig_df = pq.read_table(eng.SFC_PQ, columns=sig_cols, filters=[("date", "==", sd)]).to_pandas()
    sig_df["code6"] = sig_df["code6"].astype(str).str.zfill(6)
    sig_df["name_s"] = sig_df["name"].astype(str)
    stage1 = sig_df[
        sig_df["mkt"].isin(["SH10", "SZ10"])
        & sig_df["code6"].str[:2].isin(["60", "00"])
        & (~sig_df["is_st"].fillna(False).astype(bool))
        & (~sig_df["name_s"].str.upper().str.contains("ST", na=False))
        & (~sig_df["name_s"].str.contains("退", na=False))
        & (sig_df["listed_days"].fillna(0) > 5)
        & (sig_df["is_zt"].fillna(False).astype(bool))
        & (sig_df["streak"].fillna(0).astype(int).isin([3, 4, 5]))
    ].copy()

    premarket_candidates: list[dict[str, Any]] = []
    if not stage1.empty:
        s1_codes = sorted(stage1["code6"].unique().tolist())
        hist_df = pq.read_table(
            eng.SFC_PQ,
            columns=["date", "code6", "name", "is_st", "listed_days", "close", "adj_close", "qfq_factor", "amt_yi", "is_zt", "streak"],
            filters=[("date", "<=", sd), ("code6", "in", s1_codes)],
        ).to_pandas()
        hist_df["date"] = hist_df["date"].astype(str).str[:10]
        hist_df["code6"] = hist_df["code6"].astype(str).str.zfill(6)
        hist_df = hist_df.drop_duplicates(["code6", "date"], keep="last").sort_values(["code6", "date"], kind="mergesort")

        bms = eng.load_four_indices_pit(sd)
        imaps = {p2: np.array([float(bms[p2].get(d, 0.0)) for d in cal], dtype=np.float64) for p2 in ("60", "00")}
        zdjk_map = eng.load_zdjk_pit(sd, bd)
        reg_map = eng.load_reg_pit(sd)
        sig_row_map = {str(r.code6): r for r in stage1.itertuples(index=False)}

        for c6, grp in hist_df.groupby("code6", sort=False):
            dts = grp["date"].tolist()
            if not dts or dts[-1] != sd:
                continue
            t = len(dts) - 1
            is_st_arr = (
                grp["is_st"].fillna(False).to_numpy(bool)
                | grp["name"].astype(str).str.upper().str.contains("ST", na=False).to_numpy(bool)
                | grp["name"].astype(str).str.contains("退", na=False).to_numpy(bool)
            )
            stk_arr = grp["streak"].fillna(0).to_numpy(np.int32)
            k = int(stk_arr[t])
            s = t - k + 1
            if s < 2 or is_st_arr[s : t + 1].any() or int(stk_arr[s]) != 1:
                continue

            is_zt_arr = grp["is_zt"].fillna(False).to_numpy(bool)
            ac_arr = grp["adj_close"].fillna(0.0).to_numpy(np.float64)
            amt_arr = grp["amt_yi"].fillna(0.0).to_numpy(np.float64)
            pw = classify_prewave_causal(s, is_zt_arr, is_st_arr, stk_arr, ac_arr, amt_arr)
            if pw["wave_class"] != "PreWave_1_8d" or int(pw["pre_stk"]) < 1:
                continue

            ld_arr = grp["listed_days"].fillna(0).to_numpy(np.float64)
            qf_arr = grp["qfq_factor"].fillna(1.0).to_numpy(np.float64)
            mi_arr = np.array([d2i[d] for d in dts], dtype=np.int32)
            imap_c = imaps[str(c6)[:2]]
            sp10, sp30, _, _, f10_a, f30_a, _ = compute_abn_full_series(dts, ac_arr, ld_arr, mi_arr, imap_c)
            sp10_t = float(sp10[t])
            sp30_t = float(sp30[t])
            if not (0.0 < sp10_t <= 12.0 and sp30_t > 18.0):
                continue

            sr = sig_row_map[str(c6)]
            zdjk_hit = bool(sr.zdjk_active) or (str(c6) in zdjk_map)
            reg_c = reg_map.get(str(c6), {})
            reg_let = max(int(sr.reg_letter_10d or 0), int(reg_c.get("reg_letter_10d", 0)))
            halt10 = max(int(sr.halt_10d or 0), int(reg_c.get("halt_10d", 0)))
            reg_risk = max(int(sr.reg_risk_10d or 0), int(reg_c.get("reg_risk_10d", 0)))
            if zdjk_hit or reg_let != 0 or halt10 != 0:
                continue

            lim95_adj, drv95 = abn_limit_adj(ac_arr, mi_arr, imap_c, t, int(f10_a[t]), int(f30_a[t]), dev10=0.95)
            lim93_adj, _ = abn_limit_adj(ac_arr, mi_arr, imap_c, t, int(f10_a[t]), int(f30_a[t]), dev10=0.93)
            qf_t = float(qf_arr[t]) if qf_arr[t] > 0.0 else 1.0
            px_95_raw = float(lim95_adj * qf_t) if lim95_adj < 99990.0 else 0.0
            px_93_raw = float(lim93_adj * qf_t) if lim93_adj < 99990.0 else 0.0

            close_sig = float(sr.close or 0.0)
            t_amt_yi = float(sr.amt_yi or 0.0)
            rfm = float(sr.real_free_mcap_yi or 0.0)
            real_turn = (t_amt_yi / rfm * 100.0) if rfm > 0.0 else float(sr.turn_pct or 0.0)

            premarket_candidates.append({
                "sid": "s_duli_kayidong",
                "code6": str(c6),
                "qmt_code": _to_qmt_code(str(c6)),
                "name": str(sr.name),
                "mkt": str(sr.mkt),
                "sig_date": sd,
                "buy_date": bd,
                "streak": k,
                "wave_class": pw["wave_class"],
                "pw_sub": pw["pw_sub"],
                "pre_stk": int(pw["pre_stk"]),
                "gap_days": int(pw["gap_days"]),
                "sp10_t": round(sp10_t, 4),
                "sp30_t": round(sp30_t, 4),
                "a14_t_ok": True,
                "t_amt_yi": t_amt_yi,
                "real_turn_pct": round(real_turn, 2),
                "reg_risk_10d": reg_risk,
                "reg_letter_10d": reg_let,
                "halt_10d": halt10,
                "zdjk_active": False,
                "tox_90d": bool(sr.tox_90d),
                "close_sig": round(close_sig, 2),
                "px_95_limit": round(px_95_raw, 2) if px_95_raw > 0.0 else 0.0,
                "px_95_raw": px_95_raw,
                "px_95_driver": drv95,
                "px_93_limit": round(px_93_raw, 2) if px_93_raw > 0.0 else 0.0,
                "mkt_amt_t": mkt_amt_t,
                "mkt_amt_yi": mkt_amt_yi,
                "pre_close": round(close_sig, 2),
                "open_px": 0.0,
                "zt_px": zt_px_half_up(close_sig, "SH10", is_st=False),
                "dt_px": dt_px_half_up(close_sig, "SH10", is_st=False),
                "open_ret": None,
                "open_ret_pct": None,
                "is_yizi_open": False,
                "is_locked_dt_open": False,
                "open_pass": None,
                "open_reject_reason": "",
                "quote_source": "premarket",
                "blocked_exclude": False,
            })

    premarket_candidates.sort(key=lambda x: (-float(x["t_amt_yi"]), str(x["code6"])))

    # Stage 2: Buy-day T+1 09:25 open gate
    cands_codes = [x["code6"] for x in premarket_candidates]
    buy_quotes: dict[str, dict[str, Any]] = {}
    if cands_codes and (not premarket):
        if live and (not has_buy_eod):
            syms = [("sh" if c.startswith("6") else "sz") + c for c in cands_codes]
            try:
                qq_map = fetch_qq(syms)
            except Exception as exc:
                print(f"[WARN s_duli_kayidong] fetch_qq failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                qq_map = {}
            for c6 in cands_codes:
                q = qq_map.get(c6)
                if not q:
                    continue
                if not _is_live_quote_fresh(q, bd):
                    continue
                op_px = float(q.get("raw_open") if "raw_open" in q else (q.get("open") or 0.0))
                pc_px = float(q.get("pre") or 0.0)
                nm_live = str(q.get("name") or "")
                is_st_live = ("ST" in nm_live.upper()) or ("退" in nm_live)
                zt_px = zt_px_half_up(pc_px, "SH10", is_st=is_st_live)
                dt_px = dt_px_half_up(pc_px, "SH10", is_st=is_st_live)
                buy_quotes[c6] = {
                    "open": op_px,
                    "pre_close": pc_px,
                    "zt_px": zt_px,
                    "dt_px": dt_px,
                    "open_ret": (op_px / pc_px - 1.0) if (op_px > 0.0 and pc_px > 0.0) else None,
                    "is_yizi": bool(op_px > 0.0 and np.isfinite(zt_px) and op_px >= zt_px - 0.005),
                    "is_locked_dt": bool(op_px > 0.0 and np.isfinite(dt_px) and op_px <= dt_px + 0.005),
                    "is_st": is_st_live,
                    "name": nm_live,
                    "source": "live_tencent",
                }
        elif has_buy_eod:
            bdf = pq.read_table(
                eng.SFC_PQ,
                columns=["code6", "name", "is_st", "open", "pre_close", "open_ret", "is_yizi", "is_dt", "is_zt"],
                filters=[("date", "==", bd), ("code6", "in", cands_codes)],
            ).to_pandas()
            found_b: set[str] = set()
            for br in bdf.itertuples(index=False):
                c6 = str(br.code6).zfill(6)
                found_b.add(c6)
                nm_b = str(br.name or "")
                is_st_b = bool(br.is_st) or ("ST" in nm_b.upper()) or ("退" in nm_b)
                pc_b = float(br.pre_close or 0.0)
                op_b = float(br.open or 0.0)
                zt_b = zt_px_half_up(pc_b, "SH10", is_st=is_st_b)
                dt_b = dt_px_half_up(pc_b, "SH10", is_st=is_st_b)
                op_ret_b = float(br.open_ret) if pd.notna(br.open_ret) else ((op_b / pc_b - 1.0) if (op_b > 0.0 and pc_b > 0.0) else None)
                buy_quotes[c6] = {
                    "open": op_b,
                    "pre_close": pc_b,
                    "zt_px": zt_b,
                    "dt_px": dt_b,
                    "open_ret": op_ret_b,
                    "is_yizi": bool(br.is_yizi) or bool(op_b > 0.0 and np.isfinite(zt_b) and op_b >= zt_b - 0.005),
                    "is_locked_dt": bool(op_b > 0.0 and np.isfinite(dt_b) and op_b <= dt_b + 0.005),
                    "is_st": is_st_b,
                    "name": nm_b,
                    "source": "sfc_replay",
                }
            for c6 in cands_codes:
                if c6 not in found_b:
                    buy_quotes[c6] = {
                        "open": 0.0,
                        "pre_close": 0.0,
                        "zt_px": np.nan,
                        "dt_px": np.nan,
                        "open_ret": None,
                        "is_yizi": False,
                        "is_locked_dt": False,
                        "is_st": False,
                        "source": "sfc_replay_halted",
                    }

        if mock_open:
            sig_close_map = {x["code6"]: float(x["close_sig"]) for x in premarket_candidates}
            for raw_c, op_r in mock_open.items():
                c6_m = str(raw_c).strip().split(".")[0].zfill(6)
                pc_m = sig_close_map.get(c6_m, 10.0)
                op_f = float(op_r)
                op_px = round(pc_m * (1.0 + op_f), 2)
                zt_m = zt_px_half_up(pc_m, "SH10", is_st=False)
                dt_m = dt_px_half_up(pc_m, "SH10", is_st=False)
                buy_quotes[c6_m] = {
                    "open": op_px,
                    "pre_close": pc_m,
                    "zt_px": zt_m,
                    "dt_px": dt_m,
                    "open_ret": op_f,
                    "is_yizi": bool(op_px > 0.0 and np.isfinite(zt_m) and op_px >= zt_m - 0.005),
                    "is_locked_dt": bool(op_px > 0.0 and np.isfinite(dt_m) and op_px <= dt_m + 0.005),
                    "is_st": False,
                    "source": "mock_open",
                }

    excl_set = {str(c).strip().split(".")[0].zfill(6) for c in (exclude_codes or []) if str(c).strip()}
    held_c6 = _load_active_pos_codes()

    for item in premarket_candidates:
        c6 = item["code6"]
        item["blocked_exclude"] = bool((c6 in excl_set) or (c6 in held_c6))
        if premarket or ((not has_buy_eod) and (not live) and (not mock_open)):
            continue
        bq = buy_quotes.get(c6)
        if not bq:
            item["open_pass"] = None
            item["open_reject_reason"] = "等待09:25实时行情"
            item["quote_source"] = "missing_live_quote"
            continue

        op = float(bq.get("open") or 0.0)
        pc = float(bq.get("pre_close") or item["close_sig"])
        zt_px = float(bq.get("zt_px") or item["zt_px"])
        dt_px = float(bq.get("dt_px") or item["dt_px"])
        op_ret = bq.get("open_ret")
        is_st_q = bool(bq.get("is_st", False))
        is_yz_q = bool(bq.get("is_yizi", False))
        is_dt_q = bool(bq.get("is_locked_dt", False))

        item["pre_close"] = round(pc, 2)
        item["open_px"] = round(op, 2)
        item["zt_px"] = round(zt_px, 2) if np.isfinite(zt_px) else item["zt_px"]
        item["dt_px"] = round(dt_px, 2) if np.isfinite(dt_px) else item["dt_px"]
        item["is_yizi_open"] = is_yz_q
        item["is_locked_dt_open"] = is_dt_q
        item["open_ret"] = float(op_ret) if op_ret is not None else None
        item["open_ret_pct"] = round(float(op_ret) * 100.0, 2) if op_ret is not None else None
        item["quote_source"] = str(bq.get("source") or "unknown")

        rej = []
        if op <= 0.0 or op_ret is None:
            rej.append("停牌或开盘价<=0")
        if is_st_q:
            rej.append("买日ST或退市风险")
        if is_yz_q:
            rej.append("一字涨停买不到")
        if op_ret is not None and float(op_ret) >= 0.095:
            rej.append(f"高开{float(op_ret)*100:.2f}%>=+9.5%")
        if is_dt_q:
            rej.append("跌停开盘不可买")
        item["open_pass"] = bool(len(rej) == 0)
        item["open_reject_reason"] = ";".join(rej)

    # Regime guard check (warn loudly on RED_REGIME_SHIFT, never silently drop unless manually paused)
    guard_res = irg.evaluate_independent_regime_guard(asof_date=sd)
    strat_guard = (guard_res.get("strategies") or {}).get("s_duli_kayidong") or {}
    regime_status = str(strat_guard.get("status") or "GREEN")
    regime_warning = str(strat_guard.get("warning") or "")
    manually_paused, pause_reason = irg.is_strategy_manually_paused("s_duli_kayidong")

    if manually_paused:
        veto_reason = (veto_reason + "; " if veto_reason else "") + f"人工暂停({pause_reason})"

    open_passed = [x for x in premarket_candidates if (x["open_pass"] is True) and (not x["blocked_exclude"])]
    triggered_candidates = open_passed if (vol_gate_ok and not manually_paused) else []
    top_pick = triggered_candidates[0] if triggered_candidates else None
    mode = "live" if live else ("premarket" if (premarket or not has_buy_eod) else "replay")

    return {
        "schema": "duli_kayidong_v1",
        "strategy": "s_duli_kayidong",
        "strategy_cn": "独立卡异动",
        "effective_period": "2026年10月起有效(P0.2, [1.3T, 2.2T), 3..5B+PreWave1..8d+sp10(0,12]+09:25非一字<+9.5%)",
        "sig_date": sd,
        "buy_date": bd,
        "mode": mode,
        "vol_gate_ok": vol_gate_ok,
        "mkt_amt_yi": round(mkt_amt_yi, 2),
        "mkt_amt_t": round(mkt_amt_t, 4),
        "veto_reason": veto_reason,
        "manually_paused": manually_paused,
        "pause_reason": pause_reason,
        "regime_status": regime_status,
        "regime_warning": regime_warning,
        "regime_guard": strat_guard,
        "regime_guard_short": irg.format_guard_short_line(guard_res),
        "triggered": bool(top_pick is not None),
        "pick": top_pick,
        "premarket_candidates": premarket_candidates,
        "candidates": premarket_candidates,
        "open_passed": open_passed,
        "triggered_candidates": triggered_candidates,
        "excluded_codes": sorted(excl_set | held_c6),
    }


def format_cli(res: dict[str, Any]) -> str:
    vol_s = "ON" if res["vol_gate_ok"] else f"OFF({res['veto_reason']})"
    pause_s = f" | [人工暂停: {res['pause_reason']}]" if res.get("manually_paused") else ""
    lines = [
        f"=== 独立卡异动 s_duli_kayidong (sig={res['sig_date']} -> buy={res['buy_date']} | mode={res['mode']} | T-1={res['mkt_amt_t']:.4f}T {vol_s}{pause_s}) ===",
        f"  {res.get('regime_guard_short', '')}",
    ]
    if res.get("regime_warning"):
        lines.append(f"  [风控提醒] {res['regime_status']}: {res['regime_warning']}")
    cands = res.get("premarket_candidates") or []
    if not cands:
        lines.append("  T日无满足 3至5连板 + PreWave(1至8日) + 10d余量(0,12]% + A1..A4 候选。")
        return "\n".join(lines)
    for idx, x in enumerate(cands, 1):
        if x.get("blocked_exclude"):
            op_s = "SKIP(排除/同股锁)"
        elif x["open_pass"] is True:
            op_s = f"PASS({x['open_ret_pct']:+.2f}%)"
        elif x["open_pass"] is False:
            op_s = f"SKIP({x.get('open_reject_reason', '')})"
        else:
            op_s = "待09:25竞价"
        lines.append(
            f"  #{idx} {x['code6']} {x['name']:6s} | {x['streak']}B/{x['pw_sub']}(前{x['pre_stk']}B,隔{x['gap_days']}d) | "
            f"10d余={x['sp10_t']:.2f}% 30d余={x['sp30_t']:.1f}% | 额={x['t_amt_yi']:.2f}亿 | "
            f"95%止盈={x['px_95_limit']:.2f}({x['px_95_driver']}) | {op_s}"
        )
    if res.get("pick"):
        p = res["pick"]
        lines.append(f"--> [命中主选] {p['code6']} {p['name']} | 竞价={p['open_px']:.2f}({p['open_ret_pct']:+.2f}%) | 95%止盈={p['px_95_limit']:.2f}")
    elif not res["vol_gate_ok"]:
        lines.append(f"--> [大盘门关闭跳过] {res['veto_reason']}")
    elif res.get("manually_paused"):
        lines.append(f"--> [人工暂停跳过] {res.get('pause_reason')}")
    else:
        lines.append("--> [无买点触发]")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="S6.1 s_duli_kayidong (独立卡异动) scanner")
    ap.add_argument("--date", type=str, default="", help="Target buy_date YYYY-MM-DD (default: today)")
    ap.add_argument("--sig-date", type=str, default="", help="Explicit T-1 sig_date YYYY-MM-DD")
    ap.add_argument("--live", action="store_true", help="Fetch live open quotes via Tencent fetch_qq")
    ap.add_argument("--premarket", action="store_true", help="Premarket mode (skip buy_date open check)")
    ap.add_argument("--mock-open", type=str, default="", help="Mock open_ret e.g. 002086=0.01")
    ap.add_argument("--exclude", type=str, default="", help="Comma-separated code6 exclusions")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    mock_map: dict[str, float] = {}
    if args.mock_open:
        for pair in args.mock_open.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                mock_map[k.strip().zfill(6)] = float(v.strip())
    excl = {c.strip().split(".")[0].zfill(6) for c in args.exclude.split(",") if c.strip()}
    res = scan_duli_kayidong(
        buy_date=args.date or None,
        sig_date=args.sig_date or None,
        live=args.live,
        premarket=args.premarket,
        mock_open=(mock_map or None),
        exclude_codes=(excl or None),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else format_cli(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
