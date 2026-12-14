#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_y_common.py — Shared strict-PIT paths, overlap sets, simulator wrappers & D15 evaluator for Round 3 W3."""
from __future__ import annotations

import json, math, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W3R_DIR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2C_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w2c_youzi_washout_rhythm"
W3OPT_DIR = SIM / "backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt"
TRANSIENT_DIR = SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"
RD1_W3 = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration"

for _p in (W2C_DIR, TRANSIENT_DIR, RD1_W3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2c_common as w2c  # noqa: E402
import _w2c_sim as w2s  # noqa: E402
import _w3_sub_and_exits as w3s  # noqa: E402

S5_CAL = RD1_W3 / "s5_daily_occupancy_calendar.parquet"
L52_CAND = SIM / "backtests_astock2/rd061_tgb_theme_cross_audit_20261213/step3_l52_cands_with_tgb.parquet"

WINDOWS_5P = [
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ("P1a_Pre924", "2021-11-01", "2024-09-23"),
    ("P1b_924", "2024-09-24", "2024-10-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_2026", "2026-01-01", "2026-12-11"),
    ("P4_26H2", "2026-07-01", "2026-12-11"),
    ("E25_26", "2025-01-01", "2026-12-11"),
]


def calc_zt_px(pre_close: float, mkt: str) -> float:
    if not (np.isfinite(pre_close) and pre_close > 0.0):
        return np.nan
    lim = Decimal("1.20") if mkt == "20cm" else Decimal("1.10")
    return float((Decimal(str(round(pre_close, 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def calc_dt_px(pre_close: float, mkt: str) -> float:
    if not (np.isfinite(pre_close) and pre_close > 0.0):
        return np.nan
    lim = Decimal("0.80") if mkt == "20cm" else Decimal("0.90")
    return float((Decimal(str(round(pre_close, 4))) * lim).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def load_full_overlaps() -> dict[str, set[tuple[str, str]]]:
    ov = w2c.load_overlap_sets()
    s5c = pd.read_parquet(S5_CAL, columns=["date", "s5_code6", "sub_core30_code6", "sub_abn12_code6", "sub_duli4b_code6", "sub_duli20cm_code6"])
    for k, col in [("S5.0", "s5_code6"), ("Core30", "sub_core30_code6"), ("s_abn12_cal", "sub_abn12_code6"), ("s_duli_4b", "sub_duli4b_code6"), ("s_duli_20cm", "sub_duli20cm_code6")]:
        ps = set(zip(s5c["date"].astype(str), s5c[col].astype(str).str.zfill(6)))
        ov[k] = {(d, c) for d, c in ps if c.isdigit() and c != "000000"}
    l52 = pd.read_parquet(L52_CAND, columns=["buy_date", "code6"])
    ov["L5.2"] = set(zip(l52["buy_date"].astype(str).str[:10], l52["code6"].astype(str).str.zfill(6)))
    c30 = pd.read_parquet(TRANSIENT_DIR / "core30_ma5_trades.parquet", columns=["buy_date", "code6"])
    ov["Core30_full"] = set(zip(c30["buy_date"].astype(str).str[:10], c30["code6"].astype(str).str.zfill(6)))
    d20 = pd.read_parquet(TRANSIENT_DIR / "duli20cm_trades.parquet", columns=["buy_date", "code6"])
    ov["duli20cm_full"] = set(zip(d20["buy_date"].astype(str).str[:10], d20["code6"].astype(str).str.zfill(6)))
    return ov


def sim_trade_y(stk: dict[str, Any], buy_date: str, buy_px: float, exit_mode: str, fee_rt: float = 0.0080) -> dict[str, Any]:
    """Simulate daily T+1 exits: E1_ZT, E_T1C, E_T2C, E_T3C, E_MA5 (close < MA5_adj strictly T+1+)."""
    if exit_mode in ("E1_ZT", "E1b_ZT_T1O", "E4_T3C", "E4_T5C"):
        return w2s.sim_trade_daily(stk, buy_date, buy_px, exit_mode, fee_rt)
    b0 = stk["d2i"].get(buy_date)
    n = len(stk["dates"])
    if b0 is None or b0 + 1 >= n or buy_px <= 0 or not np.isfinite(buy_px):
        return {"ok": False}
    qf0 = float(stk["qfs"][b0]) if float(stk["qfs"][b0]) > 0 else 1.0
    buy_adj = buy_px / qf0
    if exit_mode == "E_T1C":
        ex_k, ex_px, ex_hh, rsn = w2s._defer_close(stk, b0 + 1)
    elif exit_mode == "E_T2C":
        ex_k, ex_px, ex_hh, rsn = w2s._defer_close(stk, b0 + 2)
    elif exit_mode == "E_MA5":
        k = b0 + 1
        while k < n - 1 and (k - b0) < 10:
            if not stk["is_zt"][k] and stk["adj_c"][k] < stk["ma5_adj"][k]:
                break
            k += 1
        ex_k, ex_px, ex_hh, rsn = w2s._defer_close(stk, k)
    else:
        return {"ok": False}
    qfe = float(stk["qfs"][ex_k]) if float(stk["qfs"][ex_k]) > 0 else 1.0
    ex_adj = ex_px / qfe
    gr = ex_adj / buy_adj - 1.0
    nr80 = (ex_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    segs = w2s.c26.build_daily_mtm_segs(stk["dates"], stk["adj_c"], b0, ex_k, buy_adj, ex_adj, fee_rt)
    return {
        "ok": True, "buy_px": float(buy_px), "sell_px": float(ex_px),
        "exit_date": stk["dates"][ex_k], "exit_hhmm": int(ex_hh), "exit_reason": f"{exit_mode}_{rsn}",
        "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs),
    }


def eval_window_y(
    df_trades: pd.DataFrame, cal: list[str], c3_ret: dict[str, float],
    lo: str, hi: str, n_slots: int = 1, run_rand: bool = False,
    sort_cols: list[str] | None = None, asc: list[bool] | None = None,
) -> dict[str, Any]:
    cal_w = [d for d in cal if lo <= d <= hi]
    c300_x = float(np.prod([1.0 + c3_ret.get(d, 0.0) for d in cal_w])) if cal_w else 1.0
    sub = df_trades[(df_trades["buy_date"] >= lo) & (df_trades["buy_date"] <= hi)].copy()
    if sub.empty:
        return {
            "pool_n": 0, "exec_n": 0, "wr%": 0.0, "dew80%": 0.0, "avg120%": 0.0, "plr": 0.0,
            "nav_80x": 1.0, "nav_120x": 1.0, "nav_150x": 1.0, "nav_200x": 1.0,
            "c300_x": round(c300_x, 4), "ex300_120x": round(1.0 / max(c300_x, 1e-9), 4),
            "mdd_80%": 0.0, "mdd_120%": 0.0, "exTop1_120x": 1.0, "exTop3_120x": 1.0,
            "exTop5_120x": 1.0, "exTopStk_120x": 1.0, "exTop3_150x": 1.0,
            "pos_months": "0/0", "rand200_120_p10": 1.0, "rand200_150_p10": 1.0, "rand200_150_win%": 0.0,
        }
    dew80 = float(sub.groupby("buy_date")["net_ret_080"].mean().mean() * 100.0)
    sc = sort_cols or ["buy_date", "buy_hhmm", "score", "code6"]
    as_ = asc or [True, True, False, True]
    picked = w3s.pick_nslot_fifo(sub, n_slots=n_slots, lock_same_stock=True, sort_cols=sc, asc=as_)
    r120 = ((1.0 + picked["gross_ret"].to_numpy(float)) * (1.0 - 0.0120) - 1.0) if not picked.empty else np.zeros(0)
    w, l = r120[r120 > 0], r120[r120 <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() < 0 else (99.0 if len(w) else 0.0)
    n80, m80, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 80.0)
    n120, m120, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 120.0)
    n150, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 150.0)
    n200, _, _ = w3s._daily_mtm_nav_mdd(picked, cal_w, n_slots, 200.0)
    st1 = st3 = st5 = st_stk = st3_150 = 1.0
    if len(picked) > 1:
        idx_d = np.argsort(-r120)
        st1, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_d[0]]), cal_w, n_slots, 120.0)
        st3, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_d[:min(3, len(picked))]]), cal_w, n_slots, 120.0)
        st3_150, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_d[:min(3, len(picked))]]), cal_w, n_slots, 150.0)
        st5, _, _ = w3s._daily_mtm_nav_mdd(picked.drop(picked.index[idx_d[:min(5, len(picked))]]), cal_w, n_slots, 120.0)
        by_s = picked.groupby("code6")["gross_ret"].apply(lambda s: float(np.prod(1.0 + (1.0 + s.to_numpy(float)) * 0.988 - 1.0)))
        st_stk, _, _ = w3s._daily_mtm_nav_mdd(picked[picked["code6"] != str(by_s.idxmax())], cal_w, n_slots, 120.0)
    picked["ym"] = picked["buy_date"].astype(str).str[:7]
    mr = picked.groupby("ym")["gross_ret"].apply(lambda s: float(np.prod(1.0 + ((1.0 + s.to_numpy(float)) * 0.988 - 1.0) / n_slots) - 1.0)) if not picked.empty else pd.Series(dtype=float)
    pos_m = f"{int((mr > 0).sum())}/{len(mr)}"
    r120_p10, r150_p10, r150_w = round(n120, 4), round(n150, 4), (100.0 if n150 > 1.0 else 0.0)
    if run_rand and len(sub) > 0:
        rng = np.random.default_rng(42)
        a120, a150 = [], []
        for _ in range(200):
            sub["_rnd"] = rng.random(len(sub))
            pk = w3s.pick_nslot_fifo(sub, n_slots=n_slots, lock_same_stock=True, sort_cols=["buy_date", "buy_hhmm", "_rnd", "code6"], asc=[True, True, True, True])
            a120.append(w3s._daily_mtm_nav_mdd(pk, cal_w, n_slots, 120.0)[0])
            a150.append(w3s._daily_mtm_nav_mdd(pk, cal_w, n_slots, 150.0)[0])
        r120_p10 = round(float(np.percentile(a120, 10)), 4)
        r150_p10 = round(float(np.percentile(a150, 10)), 4)
        r150_w = round(float((np.array(a150) > 1.0).mean() * 100.0), 1)
    return {
        "pool_n": int(len(sub)), "exec_n": int(len(picked)),
        "wr%": round(float((r120 > 0).mean() * 100.0), 1) if len(r120) else 0.0,
        "dew80%": round(dew80, 2), "avg120%": round(float(r120.mean() * 100.0), 2) if len(r120) else 0.0,
        "plr": round(plr, 2), "nav_80x": round(n80, 4), "nav_120x": round(n120, 4),
        "nav_150x": round(n150, 4), "nav_200x": round(n200, 4),
        "c300_x": round(c300_x, 4), "ex300_120x": round(n120 / max(c300_x, 1e-9), 4),
        "mdd_80%": round(m80, 2), "mdd_120%": round(m120, 2),
        "exTop1_120x": round(st1, 4), "exTop3_120x": round(st3, 4), "exTop5_120x": round(st5, 4),
        "exTopStk_120x": round(st_stk, 4), "exTop3_150x": round(st3_150, 4), "pos_months": pos_m,
        "rand200_120_p10": r120_p10, "rand200_150_p10": r150_p10, "rand200_150_win%": r150_w,
    }


def load_panel_y(pq_path: Path) -> dict[str, dict[str, Any]]:
    df = pd.read_parquet(pq_path).sort_values(["code6", "date"], kind="mergesort")
    has_ma5 = "ma5_adj" in df.columns
    out: dict[str, dict[str, Any]] = {}
    for c6, g in df.groupby("code6", sort=False):
        dts = g["date"].astype(str).tolist()
        d = {
            "dates": dts, "d2i": {dt: i for i, dt in enumerate(dts)}, "mkt": str(g["mkt"].iloc[0]),
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
            "adj_c": g["adj_close"].to_numpy(float), "qfs": g["qfq_factor"].to_numpy(float),
            "zt_px": g["zt_px"].to_numpy(float), "dt_px": g["dt_px"].to_numpy(float),
            "is_zt": g["is_zt_b"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt_b"].fillna(False).to_numpy(bool),
            "open_at_dt": g["open_at_dt"].fillna(False).to_numpy(bool),
            "close_at_dt": g["close_at_dt"].fillna(False).to_numpy(bool),
        }
        if has_ma5:
            d["ma5_adj"] = g["ma5_adj"].to_numpy(float)
        out[str(c6).zfill(6)] = d
    return out
