#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib.py — Shared causal simulator, D15 dual-accounting, index loaders, and zero-lottery audit."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = SIM / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

RD049_CACHE = SIM / "backtests_astock2/rd049_traffic_light_granular_20261126/_cache"
RD049_KLINE_JSON = DATA_DIR / "rd049_index_kline_cache.json"

EPOCHS = [
    ("FULL", "2025-02-13", "2026-12-03"),
    ("DEV_2025", "2025-02-13", "2025-12-31"),
    ("OOS_2026", "2026-01-01", "2026-12-03"),
]

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
    "fund_cnt_qoq",
})


def assert_no_forbidden(df: pd.DataFrame, tag: str) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"[{tag}] FORBIDDEN columns leaked: {bad}"


def load_index_series(code: str, cal_dates: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Load merged offline index close & daily return series for sh000300 / sh000852 / sz399303."""
    pq_path = RD049_CACHE / f"raw_idx_{code}.parquet"
    mp: dict[str, float] = {}
    if pq_path.exists():
        pq_df = pd.read_parquet(pq_path, columns=["trade_date", "close"])
        for d, c in zip(pq_df["trade_date"], pq_df["close"]):
            mp[str(d)[:10]] = float(c)
    if RD049_KLINE_JSON.exists():
        raw = json.loads(RD049_KLINE_JSON.read_text(encoding="utf-8"))
        for d, v in (raw.get(code) or {}).items():
            ds = str(d)[:10]
            if ds <= "2026-12-03":
                c = float(v["close"]) if isinstance(v, dict) else float(v)
                if c > 0:
                    mp[ds] = c
    s = pd.Series([mp.get(d, np.nan) for d in cal_dates], dtype=np.float64).ffill().to_numpy(np.float64)
    ret = np.zeros(len(cal_dates), dtype=np.float64)
    if len(s) > 1:
        ret[1:] = np.where((s[:-1] > 0) & np.isfinite(s[:-1]) & np.isfinite(s[1:]), s[1:] / s[:-1] - 1.0, 0.0)
    return s, ret


def build_daily_index(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    cols = ["dt", "c6", "open", "close", "adjf", "adj_open", "adj_c", "ma5_adj", "is_zt", "is_dt_exact", "is_yizi_dt"]
    sub = df[cols].sort_values(["c6", "dt"], kind="mergesort")
    out: dict[str, dict[str, Any]] = {}
    for c6, g in sub.groupby("c6", sort=False):
        dts = g["dt"].tolist()
        out[c6] = {
            "dates": dts,
            "d2i": {d: i for i, d in enumerate(dts)},
            "open": g["open"].to_numpy(np.float64),
            "close": g["close"].to_numpy(np.float64),
            "adjf": g["adjf"].to_numpy(np.float64),
            "ao": g["adj_open"].to_numpy(np.float64),
            "ac": g["adj_c"].to_numpy(np.float64),
            "ma5": g["ma5_adj"].to_numpy(np.float64),
            "is_zt": g["is_zt"].to_numpy(bool),
            "is_dt_exact": g["is_dt_exact"].to_numpy(bool),
            "is_yizi_dt": g["is_yizi_dt"].to_numpy(bool),
        }
    return out


def _defer_yizi_dt(dc: dict[str, Any], k: int) -> int:
    n = len(dc["dates"])
    k = min(max(0, k), n - 1)
    while k < n - 1 and bool(dc["is_yizi_dt"][k]):
        k += 1
    return k


def _calc_ret_mtm(dc: dict[str, Any], b0: int, buy_adj: float, ex_i: int, ex_raw: float, fee: float) -> tuple[float, list[list]]:
    ex_adj = float(ex_raw) * float(dc["adjf"][ex_i])
    net_ret = (ex_adj / buy_adj) * (1.0 - fee) - 1.0
    pairs: list[list] = []
    prev_adj = buy_adj
    for tk in range(b0, ex_i + 1):
        dt_s = dc["dates"][tk]
        if tk < ex_i:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((ex_adj * (1.0 - fee)) / prev_adj)])
    return float(net_ret), pairs


def _finish_exit(dc: dict[str, Any], k: int, b0: int, buy_adj: float, fee: float) -> tuple[str, int, float, list[list]]:
    n = len(dc["dates"])
    if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
        kd = _defer_yizi_dt(dc, k)
        nr, pairs = _calc_ret_mtm(dc, b0, buy_adj, kd, float(dc["open"][kd]), fee)
        return dc["dates"][kd], 925, nr, pairs
    if bool(dc["is_dt_exact"][k]) and k + 1 < n:
        kd = _defer_yizi_dt(dc, k + 1)
        px = float(dc["open"][kd]) if kd > k else float(dc["close"][kd])
        hh = 925 if kd > k else 1500
        nr, pairs = _calc_ret_mtm(dc, b0, buy_adj, kd, px, fee)
        return dc["dates"][kd], hh, nr, pairs
    nr, pairs = _calc_ret_mtm(dc, b0, buy_adj, k, float(dc["close"][k]), fee)
    return dc["dates"][k], 1500, nr, pairs


def sim_exit(dc: dict[str, Any], bd: str, mode: str = "t1_close", fee: float = 0.0030, max_hold: int = 10) -> dict[str, Any]:
    b0 = dc["d2i"][bd]
    n = len(dc["dates"])
    buy_adj = float(dc["ao"][b0])
    if b0 + 1 >= n:
        ed, eh, nr, pairs = _finish_exit(dc, b0, b0, buy_adj, fee)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
    if mode in ("t1_close", "t2_close", "t3_close", "t5_close"):
        off = {"t1_close": 1, "t2_close": 2, "t3_close": 3, "t5_close": 5}[mode]
        k = min(b0 + off, n - 1)
        ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
    if mode == "zt_chain_t1":
        if bool(dc["is_zt"][b0]):
            k = b0 + 1
            while k < n and (k - b0) <= max_hold:
                if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
                    ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee)
                    return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
                if bool(dc["is_zt"][k]):
                    k += 1
                    continue
                ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee)
                return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
            ed, eh, nr, pairs = _finish_exit(dc, min(n - 1, b0 + max_hold), b0, buy_adj, fee)
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
        ed, eh, nr, pairs = _finish_exit(dc, min(b0 + 1, n - 1), b0, buy_adj, fee)
        return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
    for k in range(b0 + 1, min(n, b0 + max_hold + 1)):
        if bool(dc["is_yizi_dt"][k]) and k + 1 < n:
            ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee)
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
        ac_k = float(dc["ac"][k])
        if bool(dc["is_zt"][k]):
            continue
        ma5_k = float(dc["ma5"][k])
        if np.isfinite(ma5_k) and ac_k < ma5_k:
            ed, eh, nr, pairs = _finish_exit(dc, k, b0, buy_adj, fee)
            return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}
    ed, eh, nr, pairs = _finish_exit(dc, min(n - 1, b0 + max_hold), b0, buy_adj, fee)
    return {"exit_date": ed, "exit_hhmm": eh, "net_ret": nr, "mtm": pairs}


def select_single_slot(df: pd.DataFrame, sort_col: str, tiebreak_col: str, ascending: bool = False) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    srt = df.sort_values(["dt", sort_col, tiebreak_col, "c6"], ascending=[True, ascending, False, True], kind="mergesort")
    taken = []
    cur_ed, cur_eh = "", 0
    for r in srt.to_dict("records"):
        bd = str(r["dt"])[:10]
        if (not cur_ed) or (bd > cur_ed) or (bd == cur_ed and 925 > cur_eh):
            taken.append(r)
            cur_ed = str(r["exit_date"])[:10]
            cur_eh = int(r["exit_hhmm"])
    return pd.DataFrame(taken)


def audit_zero_code6_lottery(df_cand: pd.DataFrame, score_col: str, tiebreak_col: str, max_rate: float = 0.02) -> float:
    if df_cand.empty:
        return 0.0
    top_s = df_cand.groupby("dt")[score_col].transform("max")
    at_top = df_cand[df_cand[score_col] == top_s]
    tie_days = at_top.groupby("dt").apply(
        lambda g: len(g) > 1 and g[tiebreak_col].nunique(dropna=False) < len(g),
        include_groups=False,
    )
    rate = float(tie_days.mean()) if len(tie_days) else 0.0
    assert rate <= max_rate, f"CODE6 LOTTERY VIOLATION: tie_rate={rate:.2%} > {max_rate:.2%}"
    return rate


def _vec_stats(rets: np.ndarray) -> dict[str, Any]:
    n = int(len(rets))
    if n == 0:
        return {"n": 0, "wr_pct": None, "mean_pct": None, "med_pct": None, "plr": None, "ex1_pct": None, "ex3_pct": None}
    wr = float((rets > 0).mean() * 100.0)
    mn = float(rets.mean() * 100.0)
    md = float(np.median(rets) * 100.0)
    w, l = rets[rets > 0], rets[rets <= 0]
    plr = float(w.mean() / abs(l.mean())) if (len(w) and len(l) and l.mean() < 0) else (99.0 if len(w) else 0.0)
    sr = np.sort(rets)
    ex1 = sr[:-1] if n > 2 else sr
    ex3 = sr[:-3] if n > 5 else (sr[:-1] if n > 2 else sr)
    return {
        "n": n, "wr_pct": round(wr, 2), "mean_pct": round(mn, 2), "med_pct": round(md, 2),
        "plr": round(plr, 2),
        "ex1_pct": round(float(ex1.mean() * 100.0), 2) if len(ex1) else None,
        "ex3_pct": round(float(ex3.mean() * 100.0), 2) if len(ex3) else None,
    }


def _nav_stats(ds: np.ndarray, c3: np.ndarray, c1k: np.ndarray | None = None) -> dict[str, Any]:
    if len(ds) == 0:
        return {"nav": 1.0, "csi300_nav": 1.0, "excess_pp": 0.0, "csi1000_nav": 1.0, "excess_1k_pp": 0.0, "mdd_pct": 0.0}
    nav = float(np.prod(1.0 + ds))
    csi_nav = float(np.prod(1.0 + c3))
    c1k_nav = float(np.prod(1.0 + c1k)) if c1k is not None else 1.0
    cv = np.cumprod(1.0 + ds)
    pk = np.maximum.accumulate(np.concatenate([[1.0], cv]))[1:]
    mdd = float(np.max((pk - cv) / np.maximum(pk, 1e-12)) * 100.0)
    return {
        "nav": round(nav, 4),
        "csi300_nav": round(csi_nav, 4),
        "excess_pp": round((nav - csi_nav) * 100.0, 2),
        "csi1000_nav": round(c1k_nav, 4),
        "excess_1k_pp": round((nav - c1k_nav) * 100.0, 2),
        "mdd_pct": round(mdd, 2),
    }


def _build_slot_dr(slot_df: pd.DataFrame, cal_dates: list[str], mtm_col: str, ret_col: str) -> np.ndarray:
    d2i = {d: i for i, d in enumerate(cal_dates)}
    day_mult = np.ones(len(cal_dates), dtype=np.float64)
    if not slot_df.empty:
        for r in slot_df.itertuples(index=False):
            pairs = getattr(r, mtm_col, None)
            if pairs:
                for dt_s, m in pairs:
                    ti = d2i.get(str(dt_s)[:10])
                    if ti is not None:
                        day_mult[ti] *= float(m)
            else:
                ei = d2i.get(str(getattr(r, "exit_date"))[:10])
                if ei is not None:
                    day_mult[ei] *= (1.0 + float(getattr(r, ret_col)))
    return day_mult - 1.0


def batch_simulate(cands: pd.DataFrame, idx_map: dict[str, dict[str, Any]], mode: str = "t1_close", max_hold: int = 10) -> pd.DataFrame:
    if cands.empty:
        return cands.copy()
    recs = []
    for r in cands.to_dict("records"):
        dc = idx_map.get(r["c6"])
        if not dc or r["dt"] not in dc["d2i"]:
            continue
        r30 = sim_exit(dc, r["dt"], mode=mode, fee=0.0030, max_hold=max_hold)
        r80 = sim_exit(dc, r["dt"], mode=mode, fee=0.0080, max_hold=max_hold)
        row = dict(r)
        row["exit_date"] = r30["exit_date"]
        row["exit_hhmm"] = r30["exit_hhmm"]
        row["ret_030"] = r30["net_ret"]
        row["mtm_030"] = r30["mtm"]
        row["ret_080"] = r80["net_ret"]
        row["mtm_080"] = r80["mtm"]
        recs.append(row)
    return pd.DataFrame(recs)


def eval_dual_epochs(
    pool_df: pd.DataFrame,
    slot_df: pd.DataFrame,
    raw_day_mean: pd.Series,
    cal_dates: list[str],
    c300_ret: np.ndarray,
    c1k_ret: np.ndarray | None = None,
    ret_col: str = "ret_030",
    mtm_col: str = "mtm_030",
) -> dict[str, Any]:
    cal_arr = np.array(cal_dates, dtype="<U10")
    d2i = {d: i for i, d in enumerate(cal_dates)}
    dr_slot = _build_slot_dr(slot_df, cal_dates, mtm_col, ret_col)
    ew_by_day = pool_df.groupby("dt", sort=True)[ret_col].mean() if not pool_df.empty else pd.Series(dtype=float)
    dr_ew = np.zeros(len(cal_dates), dtype=np.float64)
    for dt_s, val in ew_by_day.items():
        ti = d2i.get(str(dt_s)[:10])
        if ti is not None:
            dr_ew[ti] = float(val)

    out: dict[str, Any] = {"slot": {}, "daily_ew": {}, "raw_trades": {}}
    for ep_name, lo, hi in EPOCHS:
        mw = (cal_arr >= lo) & (cal_arr <= hi)
        c3_ep = c300_ret[mw]
        c1k_ep = c1k_ret[mw] if c1k_ret is not None else None
        s_sub = slot_df[(slot_df["dt"] >= lo) & (slot_df["dt"] <= hi)] if not slot_df.empty else slot_df
        s_rets = s_sub[ret_col].dropna().to_numpy(float) if not s_sub.empty else np.array([])
        ns_slot = _nav_stats(dr_slot[mw], c3_ep, c1k_ep)
        ts_slot = _vec_stats(s_rets)
        s_dts = s_sub["dt"].tolist() if not s_sub.empty else []
        s_raw_m = float(raw_day_mean.reindex(s_dts).dropna().mean() * 100.0) if s_dts else None
        sel_slot = round(ts_slot["mean_pct"] - s_raw_m, 2) if (ts_slot["mean_pct"] is not None and s_raw_m is not None) else None
        out["slot"][ep_name] = {**ts_slot, **ns_slot, "sel_alpha_pp": sel_slot}

        ew_sub = ew_by_day[(ew_by_day.index >= lo) & (ew_by_day.index <= hi)] if not ew_by_day.empty else ew_by_day
        ew_rets = ew_sub.dropna().to_numpy(float)
        ns_ew = _nav_stats(dr_ew[mw], c3_ep, c1k_ep)
        ts_ew = _vec_stats(ew_rets)
        matched_raw = raw_day_mean.reindex(ew_sub.index).dropna()
        matched_raw_m = float(matched_raw.mean() * 100.0) if len(matched_raw) else None
        sel_ew = round(ts_ew["mean_pct"] - matched_raw_m, 2) if (ts_ew["mean_pct"] is not None and matched_raw_m is not None) else None
        p_sub = pool_df[(pool_df["dt"] >= lo) & (pool_df["dt"] <= hi)] if not pool_df.empty else pool_df
        p_rets = p_sub[ret_col].dropna().to_numpy(float) if not p_sub.empty else np.array([])
        out["daily_ew"][ep_name] = {**ts_ew, **ns_ew, "n_signals": int(len(p_sub)), "sel_alpha_pp": sel_ew}
        out["raw_trades"][ep_name] = _vec_stats(p_rets)
    return out
