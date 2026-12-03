#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3h_exits.py — 20cm Asymmetric Runner Exit-Tree Simulator + 5m Real Intraday Replay.
Supports:
  - Baseline E11_TP15_EXT8_NBL, E14_TP15_H5
  - 20cm Runner exits lifting TP15 cap: X3_TP30_EXT8_NBL, X16_TP30_T16_60, X4_TP30_T12_65,
    X17_TP28_T15_65, X18_TP25_T15_60, X19_TP35_T18_60
Zero yfinance (D12). Strictly causal conservative (SL checked before TP/trail; ZT uncapped).
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import baostock as bs
import numpy as np
import pandas as pd

SRC_E3_5M = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_500vec_20261203/e3_20cm_500vec/_cache/r10_5m_bars_full.parquet")

EXIT_CONFIGS: dict[str, dict[str, Any]] = {
    "E0_R10_TP20_EXT8": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.20, sl_close=-0.08, sl_intra=None, brk_low=True,
        trail_arm=None, trail_keep=0.65, extend_zt=True,
    ),
    "E11_TP15_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.15, sl_close=-0.08, sl_intra=None, brk_low=False,
        trail_arm=None, trail_keep=0.65, extend_zt=True,
    ),
    "E14_TP15_H5": dict(
        base_h=5, ext_h=5, ext_min_cum=None, zt_cap_h=9,
        tp_intra=0.15, sl_close=-0.08, sl_intra=None, brk_low=True,
        trail_arm=None, trail_keep=0.65, extend_zt=True,
    ),
    "X2_TP25_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
        trail_arm=None, trail_keep=0.65, extend_zt=True,
    ),
    "X3_TP30_EXT8_NBL": dict(
        base_h=5, ext_h=8, ext_min_cum=0.0, zt_cap_h=13,
        tp_intra=0.30, sl_close=-0.08, sl_intra=None, brk_low=False,
        trail_arm=None, trail_keep=0.65, extend_zt=True,
    ),
    "X4_TP30_T12_65": dict(
        base_h=5, ext_h=8, ext_min_cum=0.02, zt_cap_h=13,
        tp_intra=0.30, sl_close=-0.08, sl_intra=None, brk_low=False,
        trail_arm=0.12, trail_keep=0.65, extend_zt=True,
    ),
    "X16_TP30_T16_60": dict(
        base_h=5, ext_h=8, ext_min_cum=0.01, zt_cap_h=13,
        tp_intra=0.30, sl_close=-0.08, sl_intra=None, brk_low=False,
        trail_arm=0.16, trail_keep=0.60, extend_zt=True,
    ),
    "X17_TP28_T15_65": dict(
        base_h=5, ext_h=8, ext_min_cum=0.01, zt_cap_h=13,
        tp_intra=0.28, sl_close=-0.08, sl_intra=None, brk_low=False,
        trail_arm=0.15, trail_keep=0.65, extend_zt=True,
    ),
    "X18_TP25_T15_60": dict(
        base_h=5, ext_h=8, ext_min_cum=0.01, zt_cap_h=13,
        tp_intra=0.25, sl_close=-0.08, sl_intra=None, brk_low=False,
        trail_arm=0.15, trail_keep=0.60, extend_zt=True,
    ),
    "X19_TP35_T18_60": dict(
        base_h=5, ext_h=9, ext_min_cum=0.01, zt_cap_h=14,
        tp_intra=0.35, sl_close=-0.08, sl_intra=None, brk_low=False,
        trail_arm=0.18, trail_keep=0.60, extend_zt=True,
    ),
}


def first_sellable_close(d: dict[str, Any], start_ti: int, j: int, max_scan: int = 10) -> tuple[int, float]:
    T = d["T"]
    ht, ac, is_ldt = d["has_trade"], d["adj_close"], d["is_locked_dt"]
    for tc in range(start_ti, min(T, start_ti + max_scan)):
        if ht[tc, j] and (not is_ldt[tc, j]) and np.isfinite(ac[tc, j]) and ac[tc, j] > 0:
            return tc, float(ac[tc, j])
    return -1, np.nan


def simulate_exit(d: dict[str, Any], buy_ti: int, j: int, rule: str, buy_mode: str = "EOD") -> tuple[float, int, str]:
    cfg = EXIT_CONFIGS[rule]
    T = d["T"]
    ht, ao, ah, al, ac = d["has_trade"], d["adj_open"], d["adj_high"], d["adj_low"], d["adj_close"]
    is_zt, is_ldt = d["is_zt"], d["is_locked_dt"]

    p_in = float(ac[buy_ti, j] if buy_mode == "EOD" else ao[buy_ti, j])
    if not (np.isfinite(p_in) and p_in > 0) or buy_ti + 1 >= T:
        return np.nan, -1, "INVALID"

    entry_low = float(al[buy_ti, j]) if (np.isfinite(al[buy_ti, j]) and al[buy_ti, j] > 0) else p_in * 0.94
    base_h = int(cfg["base_h"])
    ext_h = int(cfg["ext_h"])
    ext_min_cum = cfg["ext_min_cum"]
    tp_intra = cfg["tp_intra"]
    sl_close = float(cfg["sl_close"])
    sl_intra = cfg["sl_intra"]
    brk_low = bool(cfg["brk_low"])
    trail_arm = cfg["trail_arm"]
    trail_keep = float(cfg["trail_keep"])
    zt_cap_ti = min(T - 1, buy_ti + int(cfg["zt_cap_h"]))
    max_scan_ti = min(T - 1, buy_ti + max(ext_h, int(cfg["zt_cap_h"])))

    riding_zt = False
    prev_pk_close = 0.0
    ex_i, ex_px, rsn = -1, np.nan, "MAX_H"

    for tc in range(buy_ti + 1, max_scan_ti + 1):
        if not ht[tc, j]:
            continue
        s_o = (not is_ldt[tc, j]) and np.isfinite(ao[tc, j])
        s_c = (not is_ldt[tc, j]) and np.isfinite(ac[tc, j])
        o_p = float(ao[tc, j]) if np.isfinite(ao[tc, j]) else np.nan
        h_p = float(ah[tc, j]) if np.isfinite(ah[tc, j]) else np.nan
        l_p = float(al[tc, j]) if np.isfinite(al[tc, j]) else np.nan
        c_p = float(ac[tc, j]) if np.isfinite(ac[tc, j]) else np.nan
        age = tc - buy_ti

        if sl_intra is not None:
            sl_px = p_in * (1.0 + float(sl_intra))
            if np.isfinite(o_p) and o_p <= sl_px and s_o:
                ex_i, ex_px, rsn = tc, o_p, "SL_OPEN"
                break
            if np.isfinite(l_p) and l_p <= sl_px and s_c:
                ex_i, ex_px, rsn = tc, sl_px, "SL_INTRA"
                break

        if s_c and c_p <= p_in * (1.0 + sl_close):
            ex_i, ex_px, rsn = tc, c_p, "SL_CLOSE"
            break

        if riding_zt:
            if is_zt[tc, j]:
                if ((not cfg["extend_zt"] and age >= ext_h) or tc >= zt_cap_ti) and s_c:
                    ex_i, ex_px, rsn = tc, c_p, "ZT_CAP"
                    break
                if np.isfinite(c_p):
                    prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)
                continue
            if s_c:
                ex_i, ex_px, rsn = tc, c_p, "ZT_BREAK"
                break
            continue

        if is_zt[tc, j]:
            riding_zt = True
            if ((not cfg["extend_zt"] and age >= ext_h) or tc >= zt_cap_ti) and s_c:
                ex_i, ex_px, rsn = tc, c_p, "ZT_CAP"
                break
            if np.isfinite(c_p):
                prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)
            continue

        if tp_intra is not None and np.isfinite(h_p):
            tp_px = p_in * (1.0 + float(tp_intra))
            if h_p >= tp_px:
                if np.isfinite(o_p) and o_p >= tp_px and s_o:
                    ex_i, ex_px, rsn = tc, o_p, "TP_OPEN"
                    break
                if s_c:
                    ex_i, ex_px, rsn = tc, tp_px, "TP_HIT"
                    break

        if s_c:
            cum = c_p / p_in - 1.0
            if brk_low and c_p < entry_low * 0.99:
                ex_i, ex_px, rsn = tc, c_p, "BRK_LOW"
                break
            if trail_arm is not None and prev_pk_close >= float(trail_arm) and cum < prev_pk_close * trail_keep:
                ex_i, ex_px, rsn = tc, c_p, "TRAIL_CLOSE"
                break
            if age >= base_h:
                if age >= ext_h or ext_min_cum is None or cum < float(ext_min_cum):
                    ex_i, ex_px, rsn = tc, c_p, ("EXT_CLOSE" if age > base_h else f"H{base_h}_CLOSE")
                    break

        if np.isfinite(c_p):
            prev_pk_close = max(prev_pk_close, c_p / p_in - 1.0)

    if ex_i == -1:
        ex_i, ex_px = first_sellable_close(d, min(T - 1, buy_ti + ext_h), j)
        rsn = "DEFER_LDT"
    return ((ex_px / p_in - 1.0) if (ex_i > buy_ti and np.isfinite(ex_px)) else np.nan), ex_i, rsn


def simulate_exit_vec(df: pd.DataFrame, d: dict[str, Any], rule: str, buy_mode: str = "EOD") -> tuple[np.ndarray, np.ndarray, list[str]]:
    gs = np.full(len(df), np.nan, dtype=np.float64)
    exs = np.full(len(df), -1, dtype=np.int32)
    rsns: list[str] = []
    for idx, r in enumerate(df.itertuples(index=False)):
        g, ex_i, rsn = simulate_exit(d, int(r.buy_ti), int(r.j), rule, buy_mode=buy_mode)
        gs[idx] = g
        exs[idx] = ex_i
        rsns.append(rsn)
    return gs, exs, rsns


def _ensure_5m_cache(trades: pd.DataFrame, d: dict[str, Any], cache_path: Path, ex_col: str) -> pd.DataFrame:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if (not cache_path.exists()) and SRC_E3_5M.exists():
        shutil.copy2(SRC_E3_5M, cache_path)
    old = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame(columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
    have_keys = set(zip(old["c6"].astype(str).str.zfill(6), old["date"].astype(str))) if not old.empty else set()

    need_spans = []
    for r in trades.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        bti = int(r.buy_ti)
        eti = min(d["T"] - 1, int(getattr(r, ex_col)) + 2)
        miss = False
        for ti_x in range(bti, eti + 1):
            if d["has_trade"][ti_x, int(r.j)] and (c6, str(d["dates"][ti_x])) not in have_keys:
                miss = True
                break
        if miss:
            need_spans.append((c6, str(d["dates"][bti]), str(d["dates"][eti])))
    need_spans = sorted(set(need_spans))
    if not need_spans:
        return old

    print(f"[5m Replay] Incremental Baostock fetch for {len(need_spans)} trade windows...", flush=True)
    lg = bs.login()
    recs = []
    if lg.error_code == "0":
        for c6, bdt, edt in need_spans:
            pref = "sh." if c6.startswith(("60", "68")) else "sz."
            rs = bs.query_history_k_data_plus(
                pref + c6, "date,time,open,high,low,close",
                start_date=bdt, end_date=edt, frequency="5", adjustflag="3",
            )
            rows = []
            while rs.error_code == "0" and rs.next():
                rows.append(rs.get_row_data())
            if rows:
                bf = pd.DataFrame(rows, columns=rs.fields)
                bf["c6"] = c6
                bf["hhmm_int"] = bf["time"].str[8:12].astype(int)
                for col in ("open", "high", "low", "close"):
                    bf[col] = pd.to_numeric(bf[col], errors="coerce")
                recs.append(bf[["c6", "date", "hhmm_int", "open", "high", "low", "close"]])
        bs.logout()
    if recs:
        add_df = pd.concat(recs, ignore_index=True)
        out = pd.concat([old, add_df], ignore_index=True).drop_duplicates(["c6", "date", "hhmm_int"], keep="last")
        out.to_parquet(cache_path, index=False)
        return out
    return old


def audit_5m_replay_e3h(
    trades: pd.DataFrame, d: dict[str, Any], cache_path: Path, label: str,
    rule: str, ret_col: str = "g_best", ex_col: str = "ex_best",
) -> dict[str, Any]:
    if trades.empty:
        return {"label": label, "rule": rule, "n_trades": 0, "n_checked": 0}
    cfg = EXIT_CONFIGS[rule]
    bars_5m = _ensure_5m_cache(trades, d, cache_path, ex_col=ex_col)
    if bars_5m.empty:
        return {"label": label, "rule": rule, "n_trades": int(len(trades)), "n_checked": 0}
    bars_grp = {k: g.sort_values(["date", "hhmm_int"]) for k, g in bars_5m.groupby(["c6", "date"])}

    entry_bps, ret_diff_pp, net5m_list, net_daily_list = [], [], [], []
    base_h = int(cfg["base_h"])
    ext_h = int(cfg["ext_h"])
    ext_min_cum = cfg["ext_min_cum"]
    tp_intra = cfg["tp_intra"]
    sl_close = float(cfg["sl_close"])
    brk_low = bool(cfg["brk_low"])
    trail_arm = cfg["trail_arm"]
    trail_keep = float(cfg["trail_keep"])
    cap_h_n = max(ext_h, int(cfg["zt_cap_h"]))

    for r in trades.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        bti, jj = int(r.buy_ti), int(r.j)
        b0 = bars_grp.get((c6, str(r.buy_date)))
        if b0 is None or b0.empty:
            continue
        r1455 = b0[b0["hhmm_int"] == 1455]
        r1500 = b0[b0["hhmm_int"] == 1500]
        if r1455.empty or r1500.empty:
            continue
        p1455 = float(r1455["close"].iloc[0])
        p1500 = float(r1500["close"].iloc[0])
        if abs(p1500 / float(d["close_raw"][bti, jj]) - 1.0) > 0.015:
            continue
        entry_bps.append((p1500 / p1455 - 1.0) * 10000.0)

        p_in_adj = p1455 / float(d["qfq"][bti, jj])
        entry_low = float(d["adj_low"][bti, jj])
        riding_zt = False
        prev_pk_close = 0.0
        ex_px_5m = np.nan
        cap_h = min(d["T"] - 1, bti + cap_h_n)
        for tc in range(bti + 1, cap_h + 1):
            if not d["has_trade"][tc, jj]:
                continue
            bc = bars_grp.get((c6, str(d["dates"][tc])))
            if bc is None or bc.empty:
                break
            q_c = float(d["qfq"][tc, jj])
            s_c = (not d["is_locked_dt"][tc, jj])
            age = tc - bti
            c_r = bc[bc["hhmm_int"] == 1500]
            c_adj = float(c_r["close"].iloc[0]) / q_c if not c_r.empty else float(d["adj_close"][tc, jj])
            cum = c_adj / p_in_adj - 1.0

            if s_c and cum <= sl_close:
                ex_px_5m = c_adj
                break
            if riding_zt:
                if d["is_zt"][tc, jj]:
                    if tc >= cap_h and s_c:
                        ex_px_5m = c_adj
                        break
                    prev_pk_close = max(prev_pk_close, cum)
                    continue
                if s_c:
                    ex_px_5m = c_adj
                    break
                continue
            if d["is_zt"][tc, jj]:
                riding_zt = True
                if tc >= cap_h and s_c:
                    ex_px_5m = c_adj
                    break
                prev_pk_close = max(prev_pk_close, cum)
                continue
            if tp_intra is not None:
                tp_px = p_in_adj * (1.0 + float(tp_intra))
                hit_tp = False
                for br in bc.itertuples(index=False):
                    if float(br.high) / q_c >= tp_px:
                        ex_px_5m = max(float(br.open) / q_c, tp_px)
                        hit_tp = True
                        break
                if hit_tp:
                    break
            if s_c:
                if brk_low and c_adj < entry_low * 0.99:
                    ex_px_5m = c_adj
                    break
                if trail_arm is not None and prev_pk_close >= float(trail_arm) and cum < prev_pk_close * trail_keep:
                    ex_px_5m = c_adj
                    break
                if age >= base_h and (age >= ext_h or ext_min_cum is None or cum < float(ext_min_cum)):
                    ex_px_5m = c_adj
                    break
            prev_pk_close = max(prev_pk_close, cum)

        if np.isfinite(ex_px_5m):
            g5 = ex_px_5m / p_in_adj - 1.0
            gd = float(getattr(r, ret_col))
            ret_diff_pp.append((g5 - gd) * 100.0)
            net5m_list.append((1.0 + g5) * 0.995 - 1.0)
            net_daily_list.append((1.0 + gd) * 0.995 - 1.0)

    e_a = np.asarray(entry_bps, float)
    r_a = np.asarray(ret_diff_pp, float)
    return {
        "label": label, "rule": rule, "n_trades": int(len(trades)), "n_checked": int(len(net5m_list)),
        "entry_1455_vs_1500_mean_bps": round(float(e_a.mean()), 2) if len(e_a) else 0.0,
        "entry_1455_vs_1500_med_bps": round(float(np.median(e_a)), 2) if len(e_a) else 0.0,
        "ret_5m_minus_daily_mean_pp": round(float(r_a.mean()), 3) if len(r_a) else 0.0,
        "ret_5m_minus_daily_med_pp": round(float(np.median(r_a)), 3) if len(r_a) else 0.0,
        "matched_daily_mult_50bps": round(float(np.prod(1.0 + np.asarray(net_daily_list))), 4) if net_daily_list else 1.0,
        "matched_5m_mult_50bps": round(float(np.prod(1.0 + np.asarray(net5m_list))), 4) if net5m_list else 1.0,
    }
