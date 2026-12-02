#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_jiushi_lib.py — Causal Data Loader, Pool Builders (P1..P4 + CSI1000/ChiNext 1x..4x),
Hold/Exit Rules, and V22.0 Single-Slot Preemption Simulator.
Zero yfinance (D12). Read-only on all production/upstream files.
"""
from __future__ import annotations

import json
import os
import pickle
import sys
from typing import Optional

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
P3 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
NF = f"{SIM}/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
W2B = f"{SIM}/backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
DMP_PARQ = f"{ROOT}/output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
FUND_PARQ = f"{SIM}/data/a_fundamentals_pit_2015_2026.parquet"
POL_V3_CSV = f"{SIM}/backtests_astock/v3_long_term_strategy/trades_5y_policy_v3.csv"

if P3 not in sys.path:
    sys.path.insert(0, P3)
import _v22_engine as v22  # noqa: E402

FINTECH_SEMI_SW2 = {
    "半导体", "IT服务Ⅱ", "软件开发", "计算机设备",
    "多元金融", "证券Ⅱ", "通信设备", "电子化学品Ⅱ",
}


def load_all_assets() -> dict:
    """Load V22.0 exact assets, NF price/tape mmap arrays, SW2 vocab, names, and index panel."""
    with open(f"{v22.RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
        cb = pickle.load(f)
    reg = pd.read_parquet(f"{v22.RD049}/_cache/rd049_daily_regime_pit.parquet")
    reg_idx = v22.cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
    dirA_raw = pd.read_parquet(f"{v22.P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
    with open(f"{P3}/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
        raw45 = pickle.load(f)["ledgers"]["SJ114_7f_DtDefer"]["raw"]
    c_v22 = v22.apply_v22_modifications(cb, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)
    champ = pd.read_csv(f"{P3}/v22_trades_champion.csv")
    champ["buy_date"] = pd.to_datetime(champ["buy_date"]).dt.strftime("%Y-%m-%d")
    champ["code6"] = champ["code"].astype(str).str.zfill(6)

    with open(f"{W2B}/sw_vocab.json", encoding="utf-8") as f:
        swv = json.load(f)
    sw2_names = swv["sw2"]
    unk2 = int(swv["unk2"])
    ft_semi_ids = {i for i, n in enumerate(sw2_names) if n in FINTECH_SEMI_SW2}

    af = pd.read_parquet(FUND_PARQ, columns=["SECURITY_CODE", "SECURITY_NAME_ABBR"])
    name_map = dict(zip(af["SECURITY_CODE"].astype(str).str.zfill(6), af["SECURITY_NAME_ABBR"].astype(str)))

    dates_nf = np.load(f"{NF}/dates.npy", allow_pickle=True).astype(str)
    codes_nf = np.load(f"{NF}/codes.npy", allow_pickle=True).astype(str)
    nf = {
        "dates": dates_nf,
        "codes": codes_nf,
        "d2i": {d: i for i, d in enumerate(dates_nf)},
        "c2j": {c: j for j, c in enumerate(codes_nf)},
        "ao": np.load(f"{NF}/adj_open.npy", mmap_mode="r"),
        "ah": np.load(f"{NF}/adj_high.npy", mmap_mode="r"),
        "al": np.load(f"{NF}/adj_low.npy", mmap_mode="r"),
        "ac": np.load(f"{NF}/adj_close.npy", mmap_mode="r"),
        "r1": np.load(f"{NF}/r1.npy", mmap_mode="r"),
        "dd60": np.load(f"{NF}/dd60.npy", mmap_mode="r"),
        "fmv": np.load(f"{NF}/float_mv_yi.npy", mmap_mode="r"),
        "amt20": np.load(f"{NF}/amt20_yi.npy", mmap_mode="r"),
        "amtr20": np.load(f"{NF}/amt_ratio20.npy", mmap_mode="r"),
        "amt_yuan": np.load(f"{NF}/amount_yuan.npy", mmap_mode="r"),
        "dl": np.load(f"{NF}/days_listed.npy", mmap_mode="r"),
        "isst": np.load(f"{NF}/is_st.npy", mmap_mode="r"),
        "trad": np.load(f"{NF}/tradable_T.npy", mmap_mode="r"),
        "ht": np.load(f"{NF}/has_trade.npy", mmap_mode="r"),
        "gb": np.load(f"{NF}/gov_block.npy", mmap_mode="r"),
        "sw2": np.load(f"{NF}/sw2.npy", mmap_mode="r"),
        "is_20": np.array([c.startswith(("30", "68")) for c in codes_nf]),
        "is_bj": np.array([c.startswith(("4", "8", "92")) for c in codes_nf]),
    }
    nf["lim_base"] = np.where(nf["is_bj"], 0.30, np.where(nf["is_20"], 0.20, 0.10))

    dmp = pd.read_parquet(DMP_PARQ)
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp.sort_values("date").reset_index(drop=True)
    for idx in ("csi300", "chinext", "csi1000"):
        c = dmp[f"{idx}_close"]
        dmp[f"{idx}_r20_prev"] = c.shift(1) / c.shift(21) - 1.0
        dmp[f"{idx}_r60_prev"] = c.shift(1) / c.shift(61) - 1.0
        dmp[f"{idx}_dd60_prev"] = c.shift(1) / c.rolling(60, min_periods=10).max().shift(1) - 1.0

    # All-A daily up ratio for Trig_Surge (strictly T0 EOD known)
    up_map = {}
    for dt in c_v22["cal_5y"]:
        ti = nf["d2i"].get(dt)
        if ti is None:
            continue
        m = nf["ht"][ti] & np.isfinite(nf["r1"][ti])
        if m.sum() > 100:
            up_map[dt] = float((nf["r1"][ti, m] > 0).mean())
    dmp["up_ratio"] = dmp["date"].map(up_map)

    return {
        "c_v22": c_v22,
        "raw45": raw45,
        "champ": champ,
        "nf": nf,
        "sw2_names": sw2_names,
        "unk2": unk2,
        "ft_semi_ids": ft_semi_ids,
        "name_map": name_map,
        "dmp_idx": dmp.set_index("date"),
    }


def get_triggers(assets: dict) -> dict[str, list[str]]:
    """Build causal T0 trigger date lists within cal_5y[:-1]."""
    cal_5y = assets["c_v22"]["cal_5y"]
    pol_df = pd.read_csv(POL_V3_CSV)
    pol11 = sorted(d for d in pol_df["signal_date"].astype(str).str[:10].tolist() if d in set(cal_5y[:-1]))

    dmp_m = assets["dmp_idx"]
    surge = []
    last_ti = -999
    for ti, dt in enumerate(cal_5y[:-1]):
        if dt not in dmp_m.index:
            continue
        row = dmp_m.loc[dt]
        up = float(row["up_ratio"]) if pd.notna(row["up_ratio"]) else 0.0
        c1 = (row["csi300_cc_ret"] >= 0.020) and (row["chinext_cc_ret"] >= 0.035) and (up >= 0.85)
        c2 = (row["chinext_cc_ret"] >= 0.050) and (
            (row["chinext_dd60_prev"] <= -0.05) or (row["chinext_r20_prev"] < 0) or (row["csi300_r60_prev"] < 0)
        )
        if (c1 or c2) and (ti - last_ti >= 10):
            surge.append(dt)
            last_ti = ti

    # Union with 10d cooldown
    union = []
    last_u = -999
    cand_set = set(pol11) | set(surge)
    for ti, dt in enumerate(cal_5y[:-1]):
        if dt in cand_set and (ti - last_u >= 10):
            union.append(dt)
            last_u = ti

    return {"Trig_Pol11": pol11, "Trig_Surge": surge, "Trig_Union": union}


def _pct_rank(vals: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(len(vals), np.nan, dtype=np.float64)
    ok = mask & np.isfinite(vals)
    cnt = int(ok.sum())
    if cnt == 0:
        return out
    if cnt == 1:
        out[ok] = 1.0
        return out
    out[ok] = pd.Series(vals[ok]).rank(pct=True).to_numpy()
    return out


def pick_pool_stock(assets: dict, t0: str, pool_name: str) -> Optional[dict]:
    """Strictly causal T0 selection + T+1 09:25 buyability filter."""
    nf = assets["nf"]
    i0 = nf["d2i"].get(t0)
    if i0 is None or i0 + 1 >= len(nf["dates"]) or i0 < 1:
        return None
    i1 = i0 + 1

    ao1 = nf["ao"][i1]
    ah1 = nf["ah"][i1]
    al1 = nf["al"][i1]
    ac0 = nf["ac"][i0]
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret1 = ao1 / ac0 - 1.0
    lim_vec = np.where(nf["isst"][i1], 0.05, nf["lim_base"])
    yizi1 = (np.abs(ah1 - al1) <= np.maximum(ah1 * 1e-4, 1e-4)) & (op_ret1 >= lim_vec - 0.0025)

    base_t0 = (
        nf["ht"][i0]
        & (~nf["isst"][i0])
        & (~nf["gb"][i0])
        & (nf["dl"][i0] >= 30)
        & np.isfinite(nf["r1"][i0])
        & np.isfinite(nf["amtr20"][i0])
    )
    buy1 = (
        nf["trad"][i1]
        & nf["ht"][i1]
        & (~nf["isst"][i1])
        & np.isfinite(op_ret1)
        & (~yizi1)
        & (op_ret1 <= 0.08)
        & (op_ret1 >= -0.08)
        & (nf["amt_yuan"][i1] > 0)
        & (ao1 > 0)
    )

    is_midlarge = ((nf["fmv"][i0] >= 50.0) & (nf["fmv"][i0] <= 300.0)) | (nf["amt20"][i0] >= 5.0)

    if pool_name == "P1_20cm_MidLarge":
        m0 = base_t0 & nf["is_20"] & is_midlarge & np.isfinite(nf["dd60"][i0 - 1])
        sc = _pct_rank(nf["r1"][i0], m0) + _pct_rank(nf["amtr20"][i0], m0) + _pct_rank(-nf["dd60"][i0 - 1], m0)
    elif pool_name == "P2_20cm_All":
        m0 = base_t0 & nf["is_20"] & (nf["amt20"][i0] >= 2.0) & np.isfinite(nf["dd60"][i0 - 1])
        sc = _pct_rank(nf["r1"][i0], m0) + _pct_rank(nf["amtr20"][i0], m0) + _pct_rank(-nf["dd60"][i0 - 1], m0)
    elif pool_name == "P3_30cm_BJ":
        m0 = base_t0 & nf["is_bj"] & (nf["amt20"][i0] >= 0.5)
        sc = _pct_rank(nf["r1"][i0], m0) + _pct_rank(nf["amtr20"][i0], m0) + _pct_rank(nf["amt20"][i0], m0)
    elif pool_name == "P4a_20cm_Top3Sec":
        m_p1 = base_t0 & nf["is_20"] & is_midlarge & np.isfinite(nf["dd60"][i0 - 1])
        p1_sw = pd.Series(nf["sw2"][i0, m_p1 & buy1]).value_counts()
        ok_sw_ids = [int(k) for k, v in p1_sw.items() if v >= 2 and int(k) != assets["unk2"]]
        if not ok_sw_ids:
            return None
        ok_sw = nf["ht"][i0] & np.isin(nf["sw2"][i0], ok_sw_ids) & np.isfinite(nf["r1"][i0])
        top3_sw = pd.DataFrame({"sw2": nf["sw2"][i0, ok_sw], "r1": nf["r1"][i0, ok_sw]}).groupby("sw2")["r1"].mean().nlargest(3).index.tolist()
        m0 = m_p1 & np.isin(nf["sw2"][i0], top3_sw)
        sc = _pct_rank(nf["r1"][i0], m0) + _pct_rank(nf["amtr20"][i0], m0) + _pct_rank(-nf["dd60"][i0 - 1], m0)
    elif pool_name == "P4b_20cm_FinTechSemi":
        m_p1 = base_t0 & nf["is_20"] & is_midlarge & np.isfinite(nf["dd60"][i0 - 1])
        m0 = m_p1 & np.isin(nf["sw2"][i0], list(assets["ft_semi_ids"]))
        sc = _pct_rank(nf["r1"][i0], m0) + _pct_rank(nf["amtr20"][i0], m0) + _pct_rank(-nf["dd60"][i0 - 1], m0)
    else:
        raise ValueError(f"Unknown pool_name: {pool_name}")

    cand = np.flatnonzero(m0 & buy1 & np.isfinite(sc))
    if len(cand) == 0:
        return None
    j = int(cand[np.argmax(sc[cand])])
    code6 = str(nf["codes"][j])
    sw_id = int(nf["sw2"][i0, j])
    sw_nm = assets["sw2_names"][sw_id] if 0 <= sw_id < len(assets["sw2_names"]) else "未知"
    return {
        "t0": t0,
        "buy_date": str(nf["dates"][i1]),
        "j_idx": j,
        "code": code6,
        "name": assets["name_map"].get(code6, "?"),
        "sw2": sw_nm,
        "score": round(float(sc[j]) * 100.0, 2),
        "t0_ret_pct": round(float(nf["r1"][i0, j]) * 100.0, 2),
        "open_pct": round(float(op_ret1[j]) * 100.0, 2),
        "fmv_yi": round(float(nf["fmv"][i0, j]), 1) if np.isfinite(nf["fmv"][i0, j]) else None,
        "amt20_yi": round(float(nf["amt20"][i0, j]), 2) if np.isfinite(nf["amt20"][i0, j]) else None,
    }


def _stock_sellable_open(nf: dict, ti: int, j: int) -> bool:
    if not (nf["trad"][ti, j] and nf["ht"][ti, j]):
        return False
    ac_prev = float(nf["ac"][ti - 1, j])
    ao_t = float(nf["ao"][ti, j])
    ah_t = float(nf["ah"][ti, j])
    al_t = float(nf["al"][ti, j])
    if not (np.isfinite(ac_prev) and ac_prev > 0 and np.isfinite(ao_t) and ao_t > 0):
        return False
    lim = 0.05 if nf["isst"][ti, j] else float(nf["lim_base"][j])
    op_ret = ao_t / ac_prev - 1.0
    one_dt = (abs(ah_t - al_t) <= max(ah_t * 1e-4, 1e-4)) and (op_ret <= -lim + 0.0025)
    return (not one_dt) and (op_ret > -lim + 0.0025)


def _stock_sellable_close(nf: dict, ti: int, j: int) -> bool:
    if not (nf["trad"][ti, j] and nf["ht"][ti, j]):
        return False
    ac_prev = float(nf["ac"][ti - 1, j])
    ac_t = float(nf["ac"][ti, j])
    if not (np.isfinite(ac_prev) and ac_prev > 0 and np.isfinite(ac_t) and ac_t > 0):
        return False
    lim = 0.05 if nf["isst"][ti, j] else float(nf["lim_base"][j])
    cl_ret = ac_t / ac_prev - 1.0
    return cl_ret > -lim + 0.0025


def _stock_is_zt(nf: dict, ti: int, j: int) -> bool:
    if not nf["ht"][ti, j]:
        return False
    r = float(nf["r1"][ti, j])
    if not np.isfinite(r):
        return False
    lim = 0.05 if nf["isst"][ti, j] else float(nf["lim_base"][j])
    return r >= (lim - 0.0025)


def _build_stock_mtm(
    nf: dict,
    cal_idx: dict[str, int],
    j: int,
    bi: int,
    ei: int,
    exit_hhmm: int,
    fee_rt: float,
    exit_px_override: Optional[float] = None,
) -> tuple[float, tuple, float]:
    """Compute exact net return, MTM segments, and worst intraday drawdown (%) for stock trade."""
    b_px = float(nf["ao"][bi, j])
    assert b_px > 0 and ei > bi
    prev_px = b_px
    segs = []
    worst_dd = 0.0

    for t in range(bi, ei + 1):
        dt_s = str(nf["dates"][t])
        c_idx = cal_idx.get(dt_s)
        low_t = float(nf["al"][t, j]) if np.isfinite(nf["al"][t, j]) else float(nf["ac"][t, j])
        if t == ei and exit_hhmm <= 925:
            e_px = float(nf["ao"][t, j]) if exit_px_override is None else float(exit_px_override)
            worst_dd = min(worst_dd, (e_px / b_px - 1.0) * 100.0)
            mult = (e_px / prev_px) * (1.0 - fee_rt)
            if c_idx is not None:
                segs.append((int(c_idx), float(mult)))
            net_ret = (e_px / b_px) * (1.0 - fee_rt) - 1.0
            return float(net_ret), tuple(segs), round(float(worst_dd), 2)

        if np.isfinite(low_t) and low_t > 0:
            worst_dd = min(worst_dd, (low_t / b_px - 1.0) * 100.0)

        if t < ei:
            c_t = float(nf["ac"][t, j]) if (nf["ht"][t, j] and np.isfinite(nf["ac"][t, j]) and nf["ac"][t, j] > 0) else prev_px
            mult = c_t / prev_px
            if c_idx is not None:
                segs.append((int(c_idx), float(mult)))
            prev_px = c_t
        else:
            e_px = float(nf["ac"][t, j]) if exit_px_override is None else float(exit_px_override)
            mult = (e_px / prev_px) * (1.0 - fee_rt)
            if c_idx is not None:
                segs.append((int(c_idx), float(mult)))
            net_ret = (e_px / b_px) * (1.0 - fee_rt) - 1.0
            return float(net_ret), tuple(segs), round(float(worst_dd), 2)
    raise RuntimeError("Unreachable")


def resolve_stock_exit(assets: dict, pick: dict, hold_mode: str, fee_rt: float = 0.0030) -> Optional[dict]:
    """Compute natural (non-preempted) exit & MTM for a picked stock under hold_mode."""
    nf = assets["nf"]
    cal_5y = assets["c_v22"]["cal_5y"]
    cal_idx = {d: i for i, d in enumerate(cal_5y)}
    bi = nf["d2i"][pick["buy_date"]]
    j = pick["j_idx"]
    last_nf_i = nf["d2i"].get(cal_5y[-1], len(nf["dates"]) - 1)

    ei, exit_hhmm = None, 1500
    if hold_mode == "Hold_1d_Open":
        t = bi + 1
        while t <= last_nf_i and not _stock_sellable_open(nf, t, j):
            t += 1
        ei, exit_hhmm = min(t, last_nf_i), 925
    elif hold_mode == "Hold_1d_Close":
        t = bi + 1
        if t <= last_nf_i and _stock_sellable_close(nf, t, j):
            ei, exit_hhmm = t, 1500
        else:
            t += 1
            while t <= last_nf_i and not _stock_sellable_open(nf, t, j):
                t += 1
            ei, exit_hhmm = min(t, last_nf_i), 925
    elif hold_mode == "Hold_2d_Open":
        t = min(bi + 2, last_nf_i)
        while t <= last_nf_i and not _stock_sellable_open(nf, t, j):
            t += 1
        ei, exit_hhmm = min(t, last_nf_i), 925
    elif hold_mode in ("Hold_3d_Close", "Hold_5d_Close"):
        span = 2 if hold_mode == "Hold_3d_Close" else 4
        t = min(bi + span, last_nf_i)
        if _stock_sellable_close(nf, t, j):
            ei, exit_hhmm = t, 1500
        else:
            t += 1
            while t <= last_nf_i and not _stock_sellable_open(nf, t, j):
                t += 1
            ei, exit_hhmm = min(t, last_nf_i), 925
    elif hold_mode in ("Hold_Break3", "Hold_Break5"):
        max_span = 2 if hold_mode == "Hold_Break3" else 4
        max_t = min(bi + max_span, last_nf_i)
        t = bi + 1
        while t <= last_nf_i:
            if t >= max_t or (not _stock_is_zt(nf, t, j)):
                if _stock_sellable_close(nf, t, j):
                    ei, exit_hhmm = t, 1500
                    break
            t += 1
        if ei is None:
            ei, exit_hhmm = last_nf_i, 1500
    else:
        raise ValueError(f"Unknown hold_mode: {hold_mode}")

    if ei <= bi or str(nf["dates"][ei]) > cal_5y[-1]:
        return None

    net_ret, segs, worst_dd = _build_stock_mtm(nf, cal_idx, j, bi, ei, exit_hhmm, fee_rt)
    return {
        **pick,
        "buy_hhmm": 925,
        "exit_date": str(nf["dates"][ei]),
        "exit_hhmm": int(exit_hhmm),
        "net_ret": float(net_ret),
        "mtm_use": segs,
        "worst_dd_pct": worst_dd,
        "hold_days": int(ei - bi),
        "strategy": "jiushi",
        "tier": "jiushi",
        "is_untrig": False,
        "buy_price_val": float(nf["ao"][bi, j]),
        "is_adj_px": True,
    }


def eval_index_matching_window(
    assets: dict,
    buy_date: str,
    exit_date: str,
    exit_hhmm: int,
    idx_prefix: str = "csi1000",
    leverage: float = 4.0,
    fee_rt: float = 0.0005,
    annual_interest: float = 0.0,
    exit_px_override: Optional[float] = None,
) -> dict:
    """
    Compute exact matching-window leveraged return, daily MTM segments, and worst single-trade
    intraday drawdown / IM margin-call check for CSI1000 or ChiNext.
    """
    cal_5y = assets["c_v22"]["cal_5y"]
    cal_idx = {d: i for i, d in enumerate(cal_5y)}
    dmp = assets["dmp_idx"]
    bi = cal_idx[buy_date]
    ei = cal_idx[exit_date]
    assert ei > bi

    p0 = float(dmp.loc[buy_date, f"{idx_prefix}_open"])
    cal_days_tot = max(1, (pd.Timestamp(exit_date) - pd.Timestamp(buy_date)).days)
    int_tot = max(0.0, leverage - 1.0) * annual_interest * (cal_days_tot / 365.0)

    if exit_px_override is not None:
        pe = float(exit_px_override)
    elif exit_hhmm <= 925:
        pe = float(dmp.loc[exit_date, f"{idx_prefix}_open"])
    else:
        pe = float(dmp.loc[exit_date, f"{idx_prefix}_close"])

    net_1x_gross = pe / p0
    net_ret_L = leverage * (net_1x_gross * (1.0 - fee_rt) - 1.0) - int_tot

    segs = []
    e_prev = 1.0
    worst_dd_1x = 0.0
    worst_dd_L = 0.0
    min_eq_pct = 100.0
    for ti in range(bi, ei + 1):
        dt_t = cal_5y[ti]
        cd_t = max(1, (pd.Timestamp(dt_t) - pd.Timestamp(buy_date)).days)
        int_t = max(0.0, leverage - 1.0) * annual_interest * (cd_t / 365.0)

        if ti == ei and exit_hhmm <= 925:
            low_t = pe
        else:
            low_t = float(dmp.loc[dt_t, f"{idx_prefix}_low"])
        dd1 = (low_t / p0 - 1.0) * 100.0
        ddL = (leverage * ((low_t / p0) * (1.0 - fee_rt) - 1.0) - int_t) * 100.0
        worst_dd_1x = min(worst_dd_1x, dd1)
        worst_dd_L = min(worst_dd_L, ddL)
        min_eq_pct = min(min_eq_pct, 100.0 + ddL)

        if ti < ei:
            c_t = float(dmp.loc[dt_t, f"{idx_prefix}_close"])
            e_cur = max(1e-6, 1.0 + leverage * (c_t / p0 - 1.0) - int_t)
        else:
            e_cur = max(1e-6, 1.0 + net_ret_L)
        segs.append((int(ti), float(e_cur / e_prev)))
        e_prev = e_cur

    # IM Futures 12% maintenance margin check on 4x leverage: equity <= 48% of initial
    # (more precisely: equity / (notional_t) <= 0.12 -> (1 + L*(px/p0 - 1)) / (L * px/p0) <= 0.12)
    min_im_ratio_pct = 100.0
    if leverage > 1.0:
        r_low_min = worst_dd_1x / 100.0
        notional_low = leverage * (1.0 + r_low_min)
        eq_low = 1.0 + leverage * r_low_min - leverage * fee_rt - int_tot
        min_im_ratio_pct = (eq_low / max(1e-6, notional_low)) * 100.0

    return {
        "raw_1x_ret_pct": round((pe / p0 - 1.0) * 100.0, 2),
        "net_ret": float(net_ret_L),
        "mtm_use": tuple(segs),
        "worst_dd_1x_pct": round(worst_dd_1x, 2),
        "worst_dd_L_pct": round(worst_dd_L, 2),
        "min_eq_pct": round(min_eq_pct, 2),
        "min_margin_ratio_pct": round(min_im_ratio_pct, 2),
        "p0": p0,
        "pe": pe,
    }


def build_index_jiushi_pool(
    assets: dict,
    t0_list: list[str],
    hold_mode: str,
    idx_prefix: str = "csi1000",
    leverage: float = 4.0,
    fee_rt: float = 0.0005,
    annual_interest: float = 0.0,
) -> pd.DataFrame:
    """Build synthetic Jiushi trades for CSI1000 / ChiNext at T+1 open with given leverage."""
    cal_5y = assets["c_v22"]["cal_5y"]
    cal_idx = {d: i for i, d in enumerate(cal_5y)}
    dmp = assets["dmp_idx"]
    rows = []
    for t0 in t0_list:
        i0 = cal_idx.get(t0)
        if i0 is None or i0 + 1 >= len(cal_5y):
            continue
        bi = i0 + 1
        bd = cal_5y[bi]
        if hold_mode == "Hold_1d_Open":
            ei, eh = min(bi + 1, len(cal_5y) - 1), 925
        elif hold_mode == "Hold_1d_Close":
            ei, eh = min(bi + 1, len(cal_5y) - 1), 1500
        elif hold_mode == "Hold_2d_Open":
            ei, eh = min(bi + 2, len(cal_5y) - 1), 925
        elif hold_mode == "Hold_3d_Close":
            ei, eh = min(bi + 2, len(cal_5y) - 1), 1500
        elif hold_mode in ("Hold_5d_Close", "Hold_Break5"):
            ei, eh = min(bi + 4, len(cal_5y) - 1), 1500
        else:
            raise ValueError(f"Unsupported index hold_mode: {hold_mode}")
        if ei <= bi:
            continue
        ed = cal_5y[ei]
        ev = eval_index_matching_window(assets, bd, ed, eh, idx_prefix, leverage, fee_rt, annual_interest)
        rows.append({
            "t0": t0,
            "buy_date": bd,
            "buy_hhmm": 925,
            "exit_date": ed,
            "exit_hhmm": eh,
            "j_idx": -1,
            "code": f"{idx_prefix.upper()}_{leverage}X",
            "name": f"{idx_prefix}_{leverage}x",
            "sw2": "指数",
            "score": 100.0,
            "t0_ret_pct": round(float(dmp.loc[t0, f"{idx_prefix}_cc_ret"]) * 100.0, 2),
            "open_pct": 0.0,
            "fmv_yi": None,
            "amt20_yi": None,
            "net_ret": ev["net_ret"],
            "mtm_use": ev["mtm_use"],
            "worst_dd_pct": ev["worst_dd_L_pct"],
            "hold_days": int(ei - bi),
            "strategy": "jiushi",
            "tier": "jiushi",
            "is_untrig": False,
            "buy_price_val": ev["p0"],
            "is_adj_px": True,
            "idx_prefix": idx_prefix,
            "leverage": leverage,
            "idx_fee_rt": fee_rt,
            "idx_annual_int": annual_interest,
        })
    return pd.DataFrame(rows)


def run_v22_merged_jiushi(
    assets: dict,
    jiushi_df: pd.DataFrame,
    merge_mode: str = "Preempt_V22",  # EmptyFill_Last | Preempt_V22
    v22_fee_mode: str = "030",
    stock_fee_rt: float = 0.0030,
    preempt_friction_bps: float = 0.0,
    preempt_on_untrig_s_only: bool = True,
    bypass_ut_on_entry: bool = False,
) -> dict:
    """
    Run exact V22.0 single-slot engine merged with Jiushi as 8th strategy.
    merge_mode='EmptyFill_Last': enters only when 7 strategies empty; holds without preemption.
    merge_mode='Preempt_V22': enters when 7 strategies empty; yields immediately from T+2 if V22 fires.
    """
    c_v22 = assets["c_v22"]
    cal_5y = c_v22["cal_5y"]
    idx_5y = {d: i for i, d in enumerate(cal_5y)}
    nf = assets["nf"]

    pool6, ut_df = v22.eng.build_bundle_pools(c_v22, v22.CFG_V21, fee_mode=v22_fee_mode)
    ep45 = v22.prepare_4to5_pool(assets["raw45"], "Pos5", v22_fee_mode, cal_5y, "4to5_SJ114_7f_DtDefer")

    base_df = pd.concat([pool6, ut_df], ignore_index=True) if not ut_df.empty else pool6.copy()
    base_df["prio"] = base_df["tier"].map(v22.eng.m1.S2C_MAP).fillna(999).astype(float)
    base_df = base_df[base_df["prio"] < 999].copy()
    is_s_cond = base_df["tier"].isin(["3to4_S(>=102)", "high_S(>=96)"])
    base_df["phase"] = np.where((base_df["buy_hhmm"] == 925) | is_s_cond, 0, 1)

    srt_b = base_df.sort_values(
        ["buy_date", "phase", "prio", "score", "buy_hhmm", "code"],
        ascending=[True, True, True, False, True, True],
        kind="mergesort",
    )
    by_dt_b = {dt: list(grp.itertuples(index=False)) for dt, grp in srt_b.groupby("buy_date", sort=False)}
    by_dt_e = (
        {
            dt: list(grp.itertuples(index=False))
            for dt, grp in ep45.sort_values(
                ["buy_date", "prio", "score", "buy_hhmm", "code"],
                ascending=[True, True, False, True, True],
                kind="mergesort",
            ).groupby("buy_date", sort=False)
        }
        if not ep45.empty
        else {}
    )
    by_dt_j = (
        {dt: grp.to_dict("records") for dt, grp in jiushi_df.groupby("buy_date", sort=False)}
        if not jiushi_df.empty
        else {}
    )

    taken: list[dict] = []
    waits: list[str] = []
    swaps: list[dict] = []
    cur_hold: Optional[dict] = None
    cur_ed, cur_eh = "", 0

    for ti, dt in enumerate(cal_5y):
        grp_b = by_dt_b.get(dt, [])
        grp_e = by_dt_e.get(dt, [])
        grp_j = by_dt_j.get(dt, [])

        # Step 1: Preemption check if currently holding a Jiushi trade past T+1
        if (
            merge_mode == "Preempt_V22"
            and cur_hold is not None
            and cur_hold.get("strategy") == "jiushi"
            and dt > cur_hold["buy_date"]
            and (cur_ed > dt or (cur_ed == dt and cur_eh > 925))
        ):
            # Match exact Step 2 priority choice if slot were freed on `dt`
            preempt_cand = None
            if grp_b:
                r0 = grp_b[0]
                if (not bool(r0.is_untrig)) or (not preempt_on_untrig_s_only) or (str(r0.tier) in {"3to4_S(>=102)", "high_S(>=96)"}):
                    if str(r0.code).zfill(6) != str(cur_hold["code"]).zfill(6):
                        preempt_cand = r0
            elif grp_e:
                r0 = grp_e[0]
                if str(r0.code).zfill(6) != str(cur_hold["code"]).zfill(6):
                    preempt_cand = r0

            if preempt_cand is not None:
                j_idx = int(cur_hold.get("j_idx", -1))
                is_index = j_idx < 0
                nf_ti = nf["d2i"].get(dt) if not is_index else None
                can_sell = True if is_index else (nf_ti is not None and _stock_sellable_open(nf, nf_ti, j_idx))

                if can_sell:
                    cr_bh = int(preempt_cand.buy_hhmm)
                    is_0925_known = (cr_bh == 925) or (str(preempt_cand.tier) in {"3to4_S(>=102)", "high_S(>=96)"})
                    fr_mult = 1.0 - preempt_friction_bps / 10000.0
                    orig_exit_dt = cur_hold["exit_date"]
                    orig_ret_pct = round(float(cur_hold["net_ret"]) * 100.0, 2)

                    if is_index:
                        dmp = assets["dmp_idx"]
                        px_open = float(dmp.loc[dt, f"{cur_hold['idx_prefix']}_open"])
                        px_close = float(dmp.loc[dt, f"{cur_hold['idx_prefix']}_close"])
                        px_exit = (px_open if is_0925_known else min(px_open, px_close)) * fr_mult
                        ev_p = eval_index_matching_window(
                            assets,
                            cur_hold["buy_date"],
                            dt,
                            925 if is_0925_known else cr_bh,
                            cur_hold["idx_prefix"],
                            float(cur_hold["leverage"]),
                            float(cur_hold["idx_fee_rt"]),
                            float(cur_hold["idx_annual_int"]),
                            exit_px_override=px_exit,
                        )
                        cur_hold["net_ret"] = ev_p["net_ret"]
                        cur_hold["mtm_use"] = ev_p["mtm_use"]
                        cur_hold["worst_dd_pct"] = ev_p["worst_dd_L_pct"]
                    else:
                        bi_nf = nf["d2i"][cur_hold["buy_date"]]
                        px_open = float(nf["ao"][nf_ti, j_idx])
                        px_close = float(nf["ac"][nf_ti, j_idx]) if (nf["ht"][nf_ti, j_idx] and np.isfinite(nf["ac"][nf_ti, j_idx])) else px_open
                        px_exit = (px_open if is_0925_known else min(px_open, px_close)) * fr_mult
                        eh_ex = 925 if is_0925_known else cr_bh
                        nr_new, segs_new, wdd_new = _build_stock_mtm(
                            nf, idx_5y, j_idx, bi_nf, nf_ti, eh_ex, stock_fee_rt, exit_px_override=px_exit
                        )
                        cur_hold["net_ret"] = nr_new
                        cur_hold["mtm_use"] = segs_new
                        cur_hold["worst_dd_pct"] = wdd_new

                    ex_hhmm_rec = 925 if is_0925_known else cr_bh
                    cur_hold["exit_date"] = dt
                    cur_hold["exit_hhmm"] = ex_hhmm_rec
                    cur_hold["preempted_by"] = f"{preempt_cand.strategy}:{preempt_cand.code}"
                    # Free slot for same-09:25 auction swap or intraday swap
                    cur_ed = dt
                    cur_eh = 924 if is_0925_known else (cr_bh - 1)
                    swaps.append({
                        "swap_date": dt,
                        "sold_code": cur_hold["code"],
                        "sold_name": cur_hold["name"],
                        "sold_buy_date": cur_hold["buy_date"],
                        "sold_orig_exit": orig_exit_dt,
                        "sold_orig_ret_pct": orig_ret_pct,
                        "sold_preempt_ret_pct": round(float(cur_hold["net_ret"]) * 100.0, 2),
                        "preempt_by_strat": str(preempt_cand.strategy),
                        "preempt_by_code": str(preempt_cand.code).zfill(6),
                        "preempt_by_name": str(preempt_cand.name),
                        "preempt_is_untrig": bool(preempt_cand.is_untrig),
                        "exit_hhmm": ex_hhmm_rec,
                    })
                    cur_hold = None

        # Step 2: Normal V22.0 Priority 1..7 Entry (pool6 + ut_df -> ep45)
        picked_v22 = False
        deferred_ut = None
        for r in grp_b:
            if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                if bypass_ut_on_entry and bool(r.is_untrig) and grp_j:
                    deferred_ut = r
                    break
                if bool(r.is_untrig):
                    waits.append(r.buy_date)
                    cur_hold = None
                else:
                    rec = r._asdict()
                    taken.append(rec)
                    cur_hold = rec
                cur_ed, cur_eh = str(r.exit_date), int(r.exit_hhmm)
                picked_v22 = True
                break
        if picked_v22:
            continue

        picked_ep = False
        if deferred_ut is None:
            for r in grp_e:
                if (not cur_ed) or (r.buy_date > cur_ed) or (r.buy_date == cur_ed and int(r.buy_hhmm) > cur_eh):
                    rec = r._asdict()
                    taken.append(rec)
                    cur_hold = rec
                    cur_ed, cur_eh = str(r.exit_date), int(r.exit_hhmm)
                    picked_ep = True
                    break
        if picked_ep:
            continue

        # Step 3: Priority 8 Jiushi Entry (only when V22 is empty!)
        entered_j = False
        for jr in grp_j:
            if (not cur_ed) or (jr["buy_date"] > cur_ed) or (jr["buy_date"] == cur_ed and int(jr["buy_hhmm"]) > cur_eh):
                rec = dict(jr)
                taken.append(rec)
                cur_hold = rec
                cur_ed, cur_eh = str(rec["exit_date"]), int(rec["exit_hhmm"])
                entered_j = True
                break

        if (not entered_j) and (deferred_ut is not None):
            waits.append(deferred_ut.buy_date)
            cur_hold = None
            cur_ed, cur_eh = str(deferred_ut.exit_date), int(deferred_ut.exit_hhmm)

    tr_df = pd.DataFrame(taken)
    if not tr_df.empty:
        assert (tr_df["exit_date"] > tr_df["buy_date"]).all(), "T+0 violation"
        for i in range(1, len(tr_df)):
            p, c = tr_df.iloc[i - 1], tr_df.iloc[i]
            # If p was preempted at 09:25 (same-auction swap into c at 09:25), p has preempted_by set
            if pd.notna(p.get("preempted_by", np.nan)) and p["exit_date"] == c["buy_date"]:
                assert int(c["buy_hhmm"]) >= int(p["exit_hhmm"]), f"Preempt overlap at {i}"
            else:
                assert (c["buy_date"], int(c["buy_hhmm"])) > (p["exit_date"], int(p["exit_hhmm"])), f"Overlap at {i}"

    T = len(cal_5y)
    day_mult = np.ones(T, dtype=float)
    if not tr_df.empty:
        for r in tr_df.itertuples(index=False):
            segs = getattr(r, "mtm_use", None)
            if segs:
                for t_idx, mult in segs:
                    if 0 <= int(t_idx) < T:
                        day_mult[int(t_idx)] *= float(mult)
            else:
                bi, ei = idx_5y.get(r.buy_date), idx_5y.get(r.exit_date)
                if bi is not None and ei is not None and ei > bi:
                    span = ei - bi + 1
                    day_mult[bi : ei + 1] *= (1.0 + float(r.net_ret)) ** (1.0 / span)

    dr_5y = day_mult - 1.0
    nav_5y_tr = float(np.prod(1.0 + tr_df["net_ret"].to_numpy(float))) if not tr_df.empty else 1.0
    mtm_diff_5y = abs(float(np.prod(day_mult)) - nav_5y_tr)
    wf_off = idx_5y[v22.eng.WF_START]
    tr_wf = tr_df[tr_df["buy_date"] >= v22.eng.WF_START] if not tr_df.empty else tr_df
    dr_wf = dr_5y[wf_off:]
    nav_wf_tr = float(np.prod(1.0 + tr_wf["net_ret"].to_numpy(float))) if not tr_wf.empty else 1.0
    mtm_diff_wf = abs(float(np.prod(1.0 + dr_wf)) - nav_wf_tr)
    assert mtm_diff_5y / max(1.0, nav_5y_tr) < 1e-9, f"MTM 5Y diff={mtm_diff_5y}"
    assert mtm_diff_wf / max(1.0, nav_wf_tr) < 1e-9, f"MTM WF diff={mtm_diff_wf}"

    return {
        "trades_df": tr_df,
        "waits": waits,
        "swaps": swaps,
        "dr_5y": dr_5y,
        "dr_wf": dr_wf,
        "mtm_diff_5y": float(mtm_diff_5y),
        "mtm_diff_wf": float(mtm_diff_wf),
    }
