#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_audit_5m_r2.py — Full Trade-Level 5-Minute 14:55 Execution Fidelity Replay for E2_Human_R2.
Uses local `all_strategies_5m_complete_pit.parquet` first, fetches missing spans via single-process Baostock `adjustflag="3"`,
and checks `qmt_1y_1m_bars_202512_202611.parquet` 1-minute slippage. Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import sys
from pathlib import Path
from typing import Any

import baostock as bs
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

PARQ_5M = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/all_strategies_5m_complete_pit.parquet")
QMT_1M = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/qmt_1y_1m_bars_202512_202611.parquet")


def _bs_code(c6: str) -> str:
    return f"sh.{c6}" if c6.startswith(("6", "9")) else f"sz.{c6}"


def load_or_fetch_5m_r2(trades_df: pd.DataFrame, d: dict[str, Any], cache_path: Path) -> pd.DataFrame:
    codes = sorted(set(trades_df["code"].astype(str).str.zfill(6).tolist()))
    chunks: list[pd.DataFrame] = []
    if cache_path.exists():
        chunks.append(pd.read_parquet(cache_path))
    elif PARQ_5M.exists() and codes:
        loc = pd.read_parquet(
            PARQ_5M,
            filters=[("c6", "in", codes)],
            columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"],
        )
        loc["c6"] = loc["c6"].astype(str).str.zfill(6)
        loc["date"] = loc["date"].astype(str).str[:10]
        chunks.append(loc)

    base = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
    have_pairs = set(zip(base["c6"], base["date"])) if not base.empty else set()
    dates = d["dates"]
    need_spans = []
    for r in trades_df.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        bti, eti = int(r.buy_ti_hub), int(r.ex_ti_hub)
        end_idx = min(max(eti + 2, bti + 12), d["T"] - 1)
        missing_any = any(d["has_trade"][ti, int(r.j_hub)] and (c6, str(dates[ti])) not in have_pairs for ti in range(bti, end_idx + 1))
        if missing_any:
            need_spans.append((c6, str(dates[bti]), str(dates[end_idx])))
    need_spans = sorted(set(need_spans))

    if not need_spans and cache_path.exists():
        return base
    if need_spans:
        print(f"[5m Audit] Fetching {len(need_spans)} missing trade spans from Baostock...")
        lg = bs.login()
        if lg.error_code == "0":
            for c6, s_dt, e_dt in need_spans:
                rs = bs.query_history_k_data_plus(
                    _bs_code(c6), "date,time,open,high,low,close",
                    start_date=s_dt, end_date=e_dt, frequency="5", adjustflag="3",
                )
                rows = []
                while rs.error_code == "0" and rs.next():
                    rows.append(rs.get_row_data())
                if rows:
                    bf = pd.DataFrame(rows, columns=rs.fields)
                    bf["c6"] = c6
                    bf["hhmm_int"] = bf["time"].str.slice(8, 12).astype(int)
                    for col in ("open", "high", "low", "close"):
                        bf[col] = pd.to_numeric(bf[col], errors="coerce")
                    chunks.append(bf[["c6", "date", "hhmm_int", "open", "high", "low", "close"]])
            bs.logout()

    out = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame(columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"])
    out = out.drop_duplicates(subset=["c6", "date", "hhmm_int"]).sort_values(["c6", "date", "hhmm_int"]).reset_index(drop=True)
    out.to_parquet(cache_path, index=False)
    print(f"[5m Audit] Cached {len(out)} 5m bars -> {cache_path.name}")
    return out


def run_5m_1455_audit(
    trades_df: pd.DataFrame, d: dict[str, Any], sh: dict[str, Any], cache_path: Path,
    tp: float = 0.16, hard_stop: float = 0.08, stall_day: int = 7, max_hold: int = 10,
) -> dict[str, Any]:
    if trades_df.empty:
        return {"n_trades": 0, "n_checked": 0}
    bars = load_or_fetch_5m_r2(trades_df, d, cache_path)
    bars_grp = {k: g.sort_values("hhmm_int") for k, g in bars.groupby(["c6", "date"])}

    slip_bps, diff_1455_pp, diff_1500_pp = [], [], []
    net30_daily, net30_5m_1455, net30_5m_1500 = [], [], []
    net50_daily, net50_5m_1455 = [], []
    zt_1455_cnt, tp_tot, tp_hit_5m, unmatched = 0, 0, 0, []

    for r in trades_df.itertuples(index=False):
        c6, b_dt = str(r.code).zfill(6), str(r.entry_date)
        bti, eti, j = int(r.buy_ti_hub), int(r.ex_ti_hub), int(r.j_hub)
        b0 = bars_grp.get((c6, b_dt))
        if b0 is None or b0.empty:
            unmatched.append((c6, b_dt, "no_entry_bars"))
            continue
        r1455 = b0[b0["hhmm_int"] == 1455]
        r1500 = b0[b0["hhmm_int"] == 1500]
        if r1455.empty or r1500.empty:
            unmatched.append((c6, b_dt, "no_1455_1500"))
            continue
        p1455_raw, p1500_raw = float(r1455["close"].iloc[0]), float(r1500["close"].iloc[0])
        if abs(p1500_raw / float(d["close_raw"][bti, j]) - 1.0) > 0.02:
            unmatched.append((c6, b_dt, "raw_px_mismatch"))
            continue

        # Verify qfq sign dynamically
        q_b = float(d["qfq"][bti, j])
        assert abs((float(d["close_raw"][bti, j]) / q_b) / float(d["adj_close"][bti, j]) - 1.0) < 1e-3, "QFQ sign check failed"
        if p1455_raw >= float(d["zt_px"][bti, j]) - 0.005:
            zt_1455_cnt += 1
        slip_bps.append((p1455_raw / p1500_raw - 1.0) * 10000.0)
        p_in_adj = p1455_raw / q_b
        stop_px = p_in_adj * (1.0 - hard_stop)
        max_tr = min(bti + max_hold, d["T"] - 1)

        def _sim_path(eod_hhmm: int) -> tuple[float | None, bool, bool]:
            is_tp_case = str(r.exit_rsn).startswith("TP")
            for tc in range(bti + 1, max_tr + 1):
                if not d["has_trade"][tc, j]:
                    continue
                bc = bars_grp.get((c6, str(d["dates"][tc])))
                if bc is None or bc.empty:
                    return None, is_tp_case, False
                q_c = float(d["qfq"][tc, j])
                if d["is_zt"][tc, j]:
                    continue
                tgt = p_in_adj * (1.0 + tp)
                for br in bc.itertuples(index=False):
                    oa, ha = float(br.open) / q_c, float(br.high) / q_c
                    if oa >= tgt:
                        return oa / p_in_adj - 1.0, is_tp_case, True
                    if ha >= tgt * 1.001:
                        return tp, is_tp_case, True
                c_row = bc[bc["hhmm_int"] == eod_hhmm]
                cv = (float(c_row["close"].iloc[0]) if not c_row.empty else float(bc["close"].iloc[-1])) / q_c
                age = tc - bti
                if (cv < stop_px or (stall_day > 0 and age >= stall_day and cv < p_in_adj * 1.02) or tc >= max_tr) and sh["sellable_close"][tc, j]:
                    return cv / p_in_adj - 1.0, is_tp_case, False
            return float(r.gross_ret_pct) / 100.0, is_tp_case, False

        g1455, was_tp, hit5m = _sim_path(1455)
        g1500, _, _ = _sim_path(1500)
        if g1455 is None or g1500 is None:
            unmatched.append((c6, b_dt, "missing_exit_bars"))
            continue
        if was_tp:
            tp_tot += 1
            tp_hit_5m += int(hit5m)

        gd = float(r.gross_ret_pct) / 100.0
        diff_1455_pp.append((g1455 - gd) * 100.0)
        diff_1500_pp.append((g1500 - gd) * 100.0)
        net30_daily.append((1.0 + gd) * 0.997 - 1.0)
        net30_5m_1455.append((1.0 + g1455) * 0.997 - 1.0)
        net30_5m_1500.append((1.0 + g1500) * 0.997 - 1.0)
        net50_daily.append((1.0 + gd) * 0.995 - 1.0)
        net50_5m_1455.append((1.0 + g1455) * 0.995 - 1.0)

    qmt_res: dict[str, Any] = {"qmt_1m_overlap_trades": 0}
    if QMT_1M.exists():
        q1 = pd.read_parquet(QMT_1M, columns=["c6", "dt", "hhmmss", "close"])
        q1["c6"] = q1["c6"].astype(str).str.zfill(6)
        piv = q1[q1["hhmmss"].isin(["145500", "150000"])].pivot_table(index=["dt", "c6"], columns="hhmmss", values="close").reset_index()
        mq = trades_df.merge(piv, left_on=["entry_date", "code"], right_on=["dt", "c6"], how="inner")
        if not mq.empty and "145500" in mq and "150000" in mq:
            qbps = (mq["145500"] / mq["150000"] - 1.0) * 10000.0
            qmt_res = {"qmt_1m_overlap_trades": int(len(mq)), "qmt_1455_vs_1500_mean_bps": round(float(qbps.mean()), 2)}

    sb = np.asarray(slip_bps, float)
    return {
        "n_trades": int(len(trades_df)),
        "n_checked_5m": int(len(net30_5m_1455)),
        "coverage_pct": round(len(net30_5m_1455) / max(len(trades_df), 1) * 100.0, 2),
        "zt_locked_at_1455_count": int(zt_1455_cnt),
        "tp_daily_count": int(tp_tot),
        "tp_verified_on_5m_count": int(tp_hit_5m),
        "entry_1455_vs_1500_mean_bps": round(float(sb.mean()), 2) if len(sb) else 0.0,
        "entry_1455_vs_1500_med_bps": round(float(np.median(sb)), 2) if len(sb) else 0.0,
        "ret_5m1455_minus_daily_mean_pp": round(float(np.mean(diff_1455_pp)), 3) if diff_1455_pp else 0.0,
        "ret_5m1500_minus_daily_mean_pp": round(float(np.mean(diff_1500_pp)), 3) if diff_1500_pp else 0.0,
        "matched_daily_mult_30bps": round(float(np.prod(1.0 + np.asarray(net30_daily))), 4) if net30_daily else 1.0,
        "matched_5m1455_mult_30bps": round(float(np.prod(1.0 + np.asarray(net30_5m_1455))), 4) if net30_5m_1455 else 1.0,
        "matched_5m1500_mult_30bps": round(float(np.prod(1.0 + np.asarray(net30_5m_1500))), 4) if net30_5m_1500 else 1.0,
        "matched_daily_mult_50bps": round(float(np.prod(1.0 + np.asarray(net50_daily))), 4) if net50_daily else 1.0,
        "matched_5m1455_mult_50bps": round(float(np.prod(1.0 + np.asarray(net50_5m_1455))), 4) if net50_5m_1455 else 1.0,
        "qmt_1m_check": qmt_res,
        "unmatched_examples": unmatched[:5],
    }
