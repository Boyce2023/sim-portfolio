"""Block 2 helper library: Strict-PIT Top50/CSI300/CSI1000/ETF event & portfolio engines + trunc."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SF_PQ = ROOT / "sim-portfolio/data/feature_store/stock_flow_chip_pit.parquet"
JOINT_PQ = ROOT / "sim-portfolio/backtests_astock2/seesaw_b_end_joint_20261209/joint_daily_panel.parquet"


def calc_fee(rt_bps: float) -> tuple[float, float]:
    if abs(rt_bps - 30.0) < 1e-6:
        return 0.00125, 0.00175
    return rt_bps / 20000.0 - 0.00025, rt_bps / 20000.0 + 0.00025


def build_top50_trade_cache(
    dates: list[str], cutoff: str, pool_mode: str = "inst",
) -> dict[str, Any]:
    """Load stock_flow_chip_pit <= cutoff and precompute per-day Top50 selection + adjusted prices."""
    cols = [
        "date", "code6", "is_st", "board_type", "open", "close", "adj_close",
        "open_ret", "amt_yi", "is_yizi", "is_dt", "fund_cnt", "top50_pm_cnt",
    ]
    sf = pd.read_parquet(SF_PQ, columns=cols, filters=[("date", "<=", cutoff)])
    sf["adj_open"] = np.where(sf["close"] > 0, sf["open"] * (sf["adj_close"] / sf["close"]), np.nan)
    is10 = sf["board_type"].isin(["SH10", "SZ10"])
    lim = np.where(is10, 0.095, 0.195)
    sf["buyable"] = (~sf["is_yizi"]) & (sf["open"] > 0) & (sf["adj_open"] > 0) & (sf["open_ret"] < lim)
    sf["sellable"] = (~sf["is_dt"]) & (sf["open"] > 0) & (sf["adj_open"] > 0)

    d2i = {d: i for i, d in enumerate(dates)}
    codes = sorted(sf["code6"].unique())
    c2j = {c: j for j, c in enumerate(codes)}
    T, N = len(dates), len(codes)

    ti = sf["date"].map(d2i).to_numpy(np.int32)
    jj = sf["code6"].map(c2j).to_numpy(np.int32)

    ao = np.full((T, N), np.nan, dtype=np.float64)
    ac = np.full((T, N), np.nan, dtype=np.float64)
    buy_ok = np.zeros((T, N), dtype=bool)
    sell_ok = np.zeros((T, N), dtype=bool)

    ao[ti, jj] = sf["adj_open"].to_numpy(np.float64)
    ac[ti, jj] = sf["adj_close"].to_numpy(np.float64)
    buy_ok[ti, jj] = sf["buyable"].to_numpy(bool)
    sell_ok[ti, jj] = sf["sellable"].to_numpy(bool)

    if pool_mode == "inst":
        cand = sf[(~sf["is_st"]) & (sf["fund_cnt"] >= 30) & (sf["top50_pm_cnt"] >= 3)].copy()
    else:
        cand = sf[~sf["is_st"]].copy()
    cand["rk"] = cand.groupby("date")["amt_yi"].rank(ascending=False, method="first")
    top = cand[cand["rk"] <= 50]
    sel_by_ti: dict[int, np.ndarray] = {}
    for dt_s, g in top.groupby("date", sort=False):
        sel_by_ti[d2i[dt_s]] = g["code6"].map(c2j).to_numpy(np.int32)

    return {"T": T, "ao": ao, "ac": ac, "buy_ok": buy_ok, "sell_ok": sell_ok, "sel_by_ti": sel_by_ti}


def sim_top50_event(
    tc: dict[str, Any], sig_ti: int, hold_days: int, end_ti: int, rt_bps: float,
) -> tuple[float, np.ndarray, int] | None:
    """Simulate 1 equal-weighted Top50 basket entered at sig_ti+1 open, held H days, exited at open."""
    ent_ti = sig_ti + 1
    if ent_ti >= end_ti:
        return None
    j_cand = tc["sel_by_ti"].get(sig_ti)
    if j_cand is None or len(j_cand) == 0:
        return None
    buy_m = tc["buy_ok"][ent_ti, j_cand]
    j_buy = j_cand[buy_m]
    if len(j_buy) == 0:
        return None

    c_buy, c_sell = calc_fee(rt_bps)
    p_in = tc["ao"][ent_ti, j_buy]
    last_ac = np.where(np.isfinite(tc["ac"][ent_ti, j_buy]), tc["ac"][ent_ti, j_buy], p_in)
    tgt_ex = ent_ti + hold_days
    k = len(j_buy)
    exited = np.zeros(k, dtype=bool)
    stock_eq = last_ac / (p_in * (1.0 + c_buy))
    daily_eq = [float(np.mean(stock_eq))]
    final_ex_ti = ent_ti

    max_wait = min(end_ti, tgt_ex + 10)
    for d in range(ent_ti + 1, max_wait + 1):
        # Settle stocks that reached tgt_ex and are sellable at d open
        if d >= tgt_ex:
            can_sell = (~exited) & tc["sell_ok"][d, j_buy]
            if can_sell.any():
                p_out = tc["ao"][d, j_buy[can_sell]]
                stock_eq[can_sell] = (p_out * (1.0 - c_sell)) / (p_in[can_sell] * (1.0 + c_buy))
                exited[can_sell] = True
        # Mark-to-market remaining unexited stocks at close
        rem = ~exited
        if rem.any():
            ac_d = tc["ac"][d, j_buy[rem]]
            ok_c = np.isfinite(ac_d) & (ac_d > 0)
            last_ac_rem = last_ac[rem]
            last_ac_rem[ok_c] = ac_d[ok_c]
            last_ac[rem] = last_ac_rem
            stock_eq[rem] = last_ac_rem / (p_in[rem] * (1.0 + c_buy))
        daily_eq.append(float(np.mean(stock_eq)))
        final_ex_ti = d
        if exited.all():
            break

    is_open_eod = bool((not exited.all()) and (max_wait == end_ti) and (end_ti < tgt_ex + 10))
    if not exited.all():
        rem = ~exited
        stock_eq[rem] = (last_ac[rem] * (1.0 - c_sell)) / (p_in[rem] * (1.0 + c_buy))
        daily_eq[-1] = float(np.mean(stock_eq))

    eq_arr = np.array(daily_eq, dtype=np.float64)
    prev = np.concatenate([[1.0], eq_arr[:-1]])
    d_ret = eq_arr / np.maximum(prev, 1e-12) - 1.0
    return float(eq_arr[-1] - 1.0), d_ret, final_ex_ti, is_open_eod


def sim_asset_event(
    open_px: np.ndarray, close_px: np.ndarray, sig_ti: int, hold_days: int, end_ti: int, rt_bps: float,
) -> tuple[float, np.ndarray, int, bool] | None:
    """Simulate 1 index or ETF trade entered at sig_ti+1 open, held H days, exited at open."""
    ent_ti = sig_ti + 1
    if ent_ti >= end_ti:
        return None
    p_in = float(open_px[ent_ti])
    if not np.isfinite(p_in) or p_in <= 0:
        return None
    c_buy, c_sell = calc_fee(rt_bps)
    tgt_ex = ent_ti + hold_days
    lim_d = min(tgt_ex, end_ti)
    eq_list = []
    last_c = p_in
    is_open_eod = False
    for d in range(ent_ti, lim_d + 1):
        if d == tgt_ex and np.isfinite(open_px[d]) and open_px[d] > 0:
            eq_list.append((float(open_px[d]) * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)))
            break
        c_d = float(close_px[d]) if (np.isfinite(close_px[d]) and close_px[d] > 0) else last_c
        last_c = c_d
        if d == end_ti and d < tgt_ex:
            is_open_eod = True
            eq_list.append((c_d * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)))
        elif d == tgt_ex:
            eq_list.append((c_d * (1.0 - c_sell)) / (p_in * (1.0 + c_buy)))
        else:
            eq_list.append(c_d / (p_in * (1.0 + c_buy)))
    eq_arr = np.array(eq_list, dtype=np.float64)
    prev = np.concatenate([[1.0], eq_arr[:-1]])
    d_ret = eq_arr / np.maximum(prev, 1e-12) - 1.0
    return float(eq_arr[-1] - 1.0), d_ret, lim_d, is_open_eod
