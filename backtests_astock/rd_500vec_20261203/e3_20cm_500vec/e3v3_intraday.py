#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
e3v3_intraday.py — Real 5m (Baostock cached) & QMT 1m intraday execution fidelity audit.
Note: Replays exact strategy exit rule (not hardcoding EXT8) across real 5m bars!
Zero yfinance (D12).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import baostock as bs
import numpy as np
import pandas as pd

from e3v3_exits import EXIT_CONFIGS

QMT_1M_PARQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/qmt_1y_1m_bars_202512_202611.parquet")


def _fetch_or_load_5m(trades: pd.DataFrame, d: dict[str, Any], cache_path: Path, ex_col: str) -> pd.DataFrame:
    if cache_path.exists():
        old = pd.read_parquet(cache_path)
        need_keys = {(str(r.code).zfill(6), str(r.buy_date)) for r in trades.itertuples(index=False)}
        have_keys = set(zip(old["c6"].astype(str).str.zfill(6), old["date"].astype(str)))
        if len(need_keys) > 0 and len(need_keys - have_keys) == 0:
            return old
    need = []
    for r in trades.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        bdt = str(r.buy_date)
        edt = str(d["dates"][min(d["T"] - 1, int(getattr(r, ex_col)) + 1)])
        need.append((c6, bdt, edt))
    need = sorted(set(need))
    lg = bs.login()
    recs = []
    if lg.error_code == "0":
        for c6, bdt, edt in need:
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
    out = pd.concat(recs, ignore_index=True) if recs else pd.DataFrame(columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
    if not out.empty:
        out.to_parquet(cache_path, index=False)
    return out


def audit_5m_replay(
    trades: pd.DataFrame, d: dict[str, Any], cache_path: Path, label: str,
    rule: str = "E0_R10_TP20_EXT8", ret_col: str = "g_best", ex_col: str = "ex_best",
) -> dict[str, Any]:
    if trades.empty:
        return {"label": label, "n_trades": 0, "n_checked": 0}
    cfg = EXIT_CONFIGS[rule]
    bars_5m = _fetch_or_load_5m(trades, d, cache_path, ex_col=ex_col)
    if bars_5m.empty:
        return {"label": label, "n_trades": int(len(trades)), "n_checked": 0}
    bars_grp = {k: g.sort_values(["date", "hhmm_int"]) for k, g in bars_5m.groupby(["c6", "date"])}

    entry_bps, ret_diff_pp, net5m_list, net_daily_list = [], [], [], []
    base_h = int(cfg["base_h"])
    ext_h = int(cfg["ext_h"])
    ext_min_cum = cfg["ext_min_cum"]
    tp_intra = cfg["tp_intra"]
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
        entry_open = float(d["adj_open"][bti, jj])
        entry_mid = 0.5 * (entry_open + p_in_adj)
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
            if cfg["sl_intra"] is not None:
                sl_px = p_in_adj * (1.0 + float(cfg["sl_intra"]))
                hit_sl = False
                for br in bc.itertuples(index=False):
                    if float(br.open) / q_c <= sl_px and s_c:
                        ex_px_5m = float(br.open) / q_c; hit_sl = True; break
                    if float(br.low) / q_c <= sl_px and s_c:
                        ex_px_5m = sl_px; hit_sl = True; break
                if hit_sl:
                    break
            if riding_zt:
                if d["is_zt"][tc, jj] and tc < cap_h:
                    continue
                if s_c:
                    c_r = bc[bc["hhmm_int"] == 1500]
                    ex_px_5m = float(c_r["close"].iloc[0]) / q_c if not c_r.empty else float(d["adj_close"][tc, jj])
                    break
                continue
            if d["is_zt"][tc, jj]:
                riding_zt = True
                if tc >= cap_h and s_c:
                    ex_px_5m = float(d["adj_close"][tc, jj]); break
                continue
            if tp_intra is not None:
                tp_px = p_in_adj * (1.0 + float(tp_intra))
                hit_tp = False
                for br in bc.itertuples(index=False):
                    if float(br.high) / q_c >= tp_px:
                        ex_px_5m = max(float(br.open) / q_c, tp_px); hit_tp = True; break
                if hit_tp:
                    break
            if s_c:
                c_r = bc[bc["hhmm_int"] == 1500]
                c_adj = float(c_r["close"].iloc[0]) / q_c if not c_r.empty else float(d["adj_close"][tc, jj])
                cum = c_adj / p_in_adj - 1.0
                if cum <= float(cfg["sl_close"]) or (cfg["brk_low"] and c_adj < entry_low * 0.99):
                    ex_px_5m = c_adj; break
                if cfg["sell_zb"] and d["touched_zt"][tc, jj] and (not d["is_zt"][tc, jj]):
                    ex_px_5m = c_adj; break
                if age == 1 and cfg["t1_cut"] is not None and (c_adj < p_in_adj * float(cfg["t1_cut"]) or (cfg["t1_mid"] and c_adj < entry_mid * 0.99)):
                    ex_px_5m = c_adj; break
                if age == 2 and cfg["t2_cut"] is not None and c_adj < p_in_adj * float(cfg["t2_cut"]):
                    ex_px_5m = c_adj; break
                if cfg["trail"] == "close_65" and prev_pk_close >= 0.12 and cum < prev_pk_close * 0.65:
                    ex_px_5m = c_adj; break
                if cfg["trail"] == "close_dyn" and prev_pk_close >= 0.10 and cum < max(0.03, prev_pk_close * 0.60):
                    ex_px_5m = c_adj; break
                if age >= base_h and (age >= ext_h or ext_min_cum is None or cum < float(ext_min_cum)):
                    ex_px_5m = c_adj; break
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


def audit_qmt_1m_overlap(trades: pd.DataFrame) -> dict[str, Any]:
    if not QMT_1M_PARQ.exists() or trades.empty:
        return {"qmt_1m_overlap_trades": 0}
    q1 = pd.read_parquet(QMT_1M_PARQ, columns=["c6", "dt", "hhmmss", "close"])
    q1["c6"] = q1["c6"].astype(str).str.zfill(6)
    piv = q1[q1["hhmmss"].isin(["145500", "150000"])].pivot_table(index=["dt", "c6"], columns="hhmmss", values="close").reset_index()
    m = trades.merge(piv, left_on=["buy_date", "code"], right_on=["dt", "c6"], how="inner")
    if m.empty or "145500" not in m or "150000" not in m:
        return {"qmt_1m_overlap_trades": int(len(m))}
    bps = (m["150000"] / m["145500"] - 1.0) * 10000.0
    return {"qmt_1m_overlap_trades": int(len(m)), "qmt_1455_vs_1500_mean_bps": round(float(bps.mean()), 2)}
