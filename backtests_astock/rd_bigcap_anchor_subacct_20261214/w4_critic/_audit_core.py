#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_audit_core.py — Independent Gate 5 red-team verification primitives (zero production edits)."""
from __future__ import annotations

import json, re, sys
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SFC_PQ = "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
LHB_B = "sim-portfolio/backtest/2026-10-20-lhasa/lhb_buy.parquet"
LHB_S = "sim-portfolio/backtest/2026-10-20-lhasa/lhb_sell.parquet"
S5_CAL = "sim-portfolio/backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration/s5_daily_occupancy_calendar.parquet"
L52_CAND = "sim-portfolio/backtests_astock2/rd061_tgb_theme_cross_audit_20261213/step3_l52_cands_with_tgb.parquet"
L51_TRD = "sim-portfolio/backtests_astock2/rd059_xueqiu_l51_audit_20261211/l51_exact_trades_with_xq.parquet"

BAD_EXP_RE = re.compile(r"(?:连续|三个交易日|3个交易日|三日|异常期间|严重异常|退市|可转债|北交所|10个交易日|十个交易日|30日|三十日|精选层)")
WINDOWS_5P = [
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
    ("E25_26", "2025-01-01", "2026-12-11"),
]


def zt_px_half_up(pre_close: float, mkt: str) -> float:
    lim = Decimal("1.20") if mkt == "20cm" else Decimal("1.10")
    return float((Decimal(str(round(pre_close, 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def dt_px_half_up(pre_close: float, mkt: str) -> float:
    lim = Decimal("0.80") if mkt == "20cm" else Decimal("0.90")
    return float((Decimal(str(round(pre_close, 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load_cal_hs300() -> tuple[list[str], dict[str, float]]:
    s5 = pd.read_parquet(S5_CAL, columns=["date", "hs300_ret"])
    cal = s5["date"].astype(str).tolist()
    return cal, dict(zip(cal, s5["hs300_ret"].fillna(0.0).to_numpy(float)))


def load_overlap_sets() -> dict[str, set[tuple[str, str]]]:
    s5 = pd.read_parquet(S5_CAL, columns=["date", "s5_code6", "sub_core30_code6", "sub_abn12_code6", "sub_duli4b_code6", "sub_duli20cm_code6"])
    out: dict[str, set[tuple[str, str]]] = {}
    for k, col in [("S5.0", "s5_code6"), ("Core30", "sub_core30_code6"), ("s_abn12", "sub_abn12_code6"), ("s_duli_4b", "sub_duli4b_code6"), ("s_duli_20cm", "sub_duli20cm_code6")]:
        ps = set(zip(s5["date"].astype(str), s5[col].astype(str).str.zfill(6)))
        out[k] = {(d, c) for d, c in ps if c not in ("000000", "000nan", "00None") and c.isdigit()}
    l52 = pd.read_parquet(L52_CAND, columns=["buy_date", "code6"])
    out["L5.2_cand"] = set(zip(l52["buy_date"].astype(str).str[:10], l52["code6"].astype(str).str.zfill(6)))
    l51 = pd.read_parquet(L51_TRD, columns=["ent_dt", "c6"])
    out["L5.1_exec"] = set(zip(l51["ent_dt"].astype(str).str[:10], l51["c6"].astype(str).str.zfill(6)))
    return out


def sim_portfolio_mtm(tdf: pd.DataFrame, cal_w: list[str], n_slots: int, bps: float, pick_fifo: bool = True, rand_seed: int | None = None) -> dict[str, Any]:
    if tdf is None or tdf.empty or not cal_w:
        return {"n": 0, "wr%": 0.0, "nav": 1.0, "mdd%": 0.0, "avg%": 0.0, "plr": 0.0}
    sub = tdf.copy()
    if rand_seed is not None:
        rng = np.random.default_rng(rand_seed)
        sub["_r"] = rng.random(len(sub))
        sub = sub.sort_values(["buy_date", "buy_hhmm", "_r"], kind="mergesort")
    else:
        sub = sub.sort_values(["buy_date", "buy_hhmm", "score", "code6"], ascending=[True, True, False, True], kind="mergesort")
    if pick_fifo:
        slots: list[tuple[str, int, str]] = []
        picked = []
        for r in sub.to_dict("records"):
            bd, bh, c6 = str(r["buy_date"])[:10], int(r.get("buy_hhmm", 925)), str(r["code6"]).zfill(6)
            slots = [(ed, eh, sc) for ed, eh, sc in slots if (ed > bd) or (ed == bd and eh >= bh)]
            if len(slots) >= n_slots or any(sc == c6 for _, _, sc in slots):
                continue
            picked.append(r)
            slots.append((str(r["exit_date"])[:10], int(r.get("exit_hhmm", 1500)), c6))
        p_df = pd.DataFrame(picked)
    else:
        p_df = sub
    if p_df.empty:
        return {"n": 0, "wr%": 0.0, "nav": 1.0, "mdd%": 0.0, "avg%": 0.0, "plr": 0.0}
    d2i = {d: i for i, d in enumerate(cal_w)}
    dr = np.zeros(len(cal_w), dtype=np.float64)
    w, f = 1.0 / float(n_slots), bps / 10000.0
    rets = []
    for row in p_df.itertuples(index=False):
        r_adj = (1.0 + float(row.gross_ret)) * (1.0 - f) - 1.0
        rets.append(r_adj)
        segs = json.loads(row.mtm_pairs_json) if isinstance(getattr(row, "mtm_pairs_json", None), str) else None
        if segs:
            pr = float(np.prod([float(m) for _, m in segs]))
            sc = (1.0 + r_adj) / max(pr, 1e-12)
            for idx_s, (ds, m) in enumerate(segs):
                i_d = d2i.get(str(ds)[:10])
                if i_d is not None:
                    dr[i_d] += w * (float(m) * (sc if idx_s == len(segs) - 1 else 1.0) - 1.0)
        else:
            i_d = d2i.get(str(row.buy_date)[:10])
            if i_d is not None:
                dr[i_d] += w * r_adj
    eq = np.cumprod(1.0 + dr)
    pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    ra = np.array(rets, dtype=float)
    ws, ls = ra[ra > 0], ra[ra <= 0]
    plr = float(ws.mean() / abs(ls.mean())) if len(ws) and len(ls) and ls.mean() < 0 else (99.0 if len(ws) else 0.0)
    return {"n": len(ra), "wr%": round(float((ra > 0).mean() * 100), 1), "nav": round(float(eq[-1]), 4),
            "mdd%": round(float(np.min(eq / pk - 1.0) * 100), 2), "avg%": round(float(ra.mean() * 100), 2),
            "plr": round(plr, 2), "picked": p_df}
