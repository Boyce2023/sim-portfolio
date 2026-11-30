#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_anatomy_60m_mainlines.py
Forensic 60-Month (2021-12 .. 2026-11) Anatomy of S2 Sub-Sector Rotation Mainlines:
- Zero akshare, Zero yfinance.
- Peak RSS < 2.0 GB (OMP_NUM_THREADS=1, chunked W2B_MMAP scans).
- Strict PIT zero-lookahead evaluation (`amt20 >= 2 Yi`, `buyable_T1`, net of 30bps RT cost).
- Decomposes:
  1) All 60 months Top-3 SW2 & SW3 + T-15..T0 pre-launch DNA
  2) 10 Landmark Type A multi-month unipolar episodes (2022/05, 2023/02, 2023/05, 2024/03, 2024/09,
     2025/02, 2025/06, 2025/12, 2026/01, 2026/04)
  3) Type A (20-45d+ holdable) vs Type B1 (1-month fast-rotation trap) zero-lookahead discriminators (IS vs OOS)
  4) Type B2 Tech Crash -> Pharma vs Consumer Defensive Switch (+ July audit 2022..2026)
  5) Postmortem of old IB3 PV/Lithium lag trap in 2022-2024
  6) Strict Yearly Oracle Ceilings (2016..2026, monthly & semi-monthly, amt20>=2Yi + buyable_T1)
  7) 10-Domain Candidate Factor Blueprint (absorbing research 80+60+60 factor libraries)
Outputs: `s2_60m_mainline_dna.json`
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
W2B_RAW = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
W3_CACHE = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave3_interactions_and_scorecards/_cache"
RES_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/research_track"
OUT_DIR = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COST_RT = 0.0030  # 30 bps round-trip friction
AMT20_MIN = 2e8   # 2.0 Yi RMB strict liquidity floor

PHARMA_SW2 = {"化学制药", "生物制品", "中药Ⅱ", "医疗器械", "医疗服务", "医药商业"}
CONSUMER_SW2 = {"白酒Ⅱ", "非白酒", "饮料乳品", "食品加工", "休闲食品", "调味发酵品Ⅱ", "白色家电", "小家电", "黑色家电", "厨卫电器", "化妆品", "饰品"}
HIGH_DIV_SW2 = {"电力", "国有大型银行Ⅱ", "股份制银行Ⅱ", "煤炭开采", "铁路公路", "出版"}


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _sf(v, nd=4):
    if v is None or not np.isfinite(v):
        return None
    return round(float(v), nd)


def _load_realizable_stock_core():
    """
    Loads compact W2B_MMAP arrays for 2015-01-05 .. 2026-11-26 (<= 850 MB total).
    Computes strictly realizable exit_m (adj_close bfilled for suspended exits, matching step0_p2).
    """
    dates_all = np.array([str(x) for x in np.load(W2B_RAW / "dates.npy")], dtype="<U10")
    i15 = int(np.searchsorted(dates_all, "2015-01-05"))
    dates = dates_all[i15:]
    T, N = len(dates), int(np.load(W2B_RAW / "tickers.npy").shape[0])

    tickers = np.load(W2B_RAW / "tickers.npy")
    codes = np.load(W2B_RAW / "codes.npy")
    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        vocab = json.load(f)
    with open(W3_CACHE / "stock_names_map.json", encoding="utf-8") as f:
        names_map = json.load(f)

    ht = np.array(np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")[i15:], dtype=bool)
    ac = np.array(np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")[i15:], dtype=np.float32)
    ao = np.array(np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")[i15:], dtype=np.float32)
    buy = np.array(np.load(W2B_RAW / "buyable_T1.npy", mmap_mode="r")[i15:], dtype=bool)
    trad = np.array(np.load(W2B_RAW / "tradable_T.npy", mmap_mode="r")[i15:], dtype=bool)
    amt20 = np.array(np.load(W2B_RAW / "amt20.npy", mmap_mode="r")[i15:], dtype=np.float32)
    fmv = np.array(np.load(W2B_RAW / "float_mv_yi.npy", mmap_mode="r")[i15:], dtype=np.float32)
    sw2 = np.array(np.load(W2B_RAW / "sw_l2.npy", mmap_mode="r")[i15:], dtype=np.int16)
    sw3 = np.array(np.load(W2B_RAW / "sw_l3.npy", mmap_mode="r")[i15:], dtype=np.int16)
    tk_src = np.load(W2B_RAW / "source_db.npy")

    # Exit matrix (bfill across suspended days; delisted stops at last trade)
    exit_m = pd.DataFrame(np.where(ht, ac, np.nan)).bfill().to_numpy(dtype=np.float32)
    for j in range(N):
        nz = np.flatnonzero(ht[:, j])
        lv = nz[-1] if len(nz) > 0 else -1
        if lv < 0:
            exit_m[:, j] = np.nan
        elif lv < T - 1:
            exit_m[lv + 1 :, j] = exit_m[lv, j] if tk_src[j] == 1 else np.nan
    del ht, ac
    gc.collect()

    return {
        "dates": dates, "T": T, "N": N, "tickers": tickers, "codes": codes,
        "vocab": vocab, "names_map": names_map,
        "ao": ao, "exit_m": exit_m, "buy": buy, "trad": trad,
        "amt20": amt20, "fmv": fmv, "sw2": sw2, "sw3": sw3,
    }


def _period_stock_returns(core: dict, t0: int, t_exit: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Strictly realizable return from `t0+1` open (`ao[t0+1]`) to `t_exit` close (`exit_m[t_exit]`),
    net of COST_RT, enforcing `buy[t0] & trad[t0] & amt20[t0] >= 2 Yi`.
    """
    t1 = t0 + 1
    if t1 >= core["T"] or t_exit >= core["T"] or t_exit < t1:
        n = core["N"]
        return np.zeros(n, dtype=bool), np.full(n, np.nan, dtype=np.float32)
    op1 = core["ao"][t1]
    ex = core["exit_m"][t_exit]
    elig = (
        core["buy"][t0]
        & core["trad"][t0]
        & (core["amt20"][t0] >= AMT20_MIN)
        & np.isfinite(op1) & (op1 > 0)
        & np.isfinite(ex) & (ex > 0)
    )
    ret = np.full(core["N"], np.nan, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        ret[elig] = (ex[elig] / op1[elig] - 1.0 - COST_RT).astype(np.float32)
    return elig, ret


def _summarize_window_industries(
    core: dict,
    t0: int,
    t_exit: int,
    sw_mat: np.ndarray,
    vocab_names: list[str],
    unk_id: int,
    min_stocks: int = 2,
) -> list[dict]:
    """Rank active industries in window [t0+1 .. t_exit] under strict amt20>=2Yi & buyable_T1."""
    elig, ret = _period_stock_returns(core, t0, t_exit)
    sw_row = sw_mat[t0]
    ok = elig & (sw_row != unk_id) & np.isfinite(ret)
    cols = np.flatnonzero(ok)
    if len(cols) == 0:
        return []

    g = sw_row[cols]
    ord_i = np.argsort(g, kind="mergesort")
    cols_s = cols[ord_i]
    gs = g[ord_i]
    brk = np.flatnonzero(gs[1:] != gs[:-1]) + 1
    starts = np.concatenate(([0], brk))
    ends = np.concatenate((brk, [len(cols_s)]))

    amt20_row = core["amt20"][t0]
    fmv_row = core["fmv"][t0]
    rows = []
    for st, en in zip(starts, ends):
        cnt = en - st
        if cnt < min_stocks:
            continue
        gid = int(gs[st])
        c_idx = cols_s[st:en]
        r_vec = ret[c_idx]
        a_vec = amt20_row[c_idx]
        # Sort stocks within industry by return desc
        s_ord = np.argsort(-r_vec, kind="mergesort")
        top_c = c_idx[s_ord]
        top_r = r_vec[s_ord]
        # Active army: top 5 by amt20
        k5 = min(5, cnt)
        a_ord = c_idx[np.argpartition(-a_vec, k5 - 1)[:k5]]
        t5_ret = float(np.mean(ret[a_ord]))

        best1 = int(top_c[0])
        c6 = str(core["codes"][best1])
        rows.append({
            "ind_id": gid,
            "ind_name": vocab_names[gid],
            "n_elig": int(cnt),
            "ew_ret_pct": round(float(np.mean(r_vec)) * 100.0, 2),
            "med_ret_pct": round(float(np.median(r_vec)) * 100.0, 2),
            "active_army_ret_pct": round(t5_ret * 100.0, 2),
            "top1_stock": {
                "ticker": str(core["tickers"][best1]),
                "c6": c6,
                "name": core["names_map"].get(c6, ""),
                "ret_pct": round(float(top_r[0]) * 100.0, 2),
                "amt20_yi": round(float(amt20_row[best1] / 1e8), 2),
                "fmv_yi": round(float(fmv_row[best1]), 1),
            },
            "top3_mean_pct": round(float(np.mean(top_r[: min(3, cnt)])) * 100.0, 2),
            "top3_tickers": [
                f"{core['codes'][int(j)]} {core['names_map'].get(str(core['codes'][int(j)]), '')}({ret[int(j)]*100:+.1f}%)"
                for j in top_c[: min(3, cnt)]
            ],
        })
    rows.sort(key=lambda x: x["ew_ret_pct"], reverse=True)
    return rows


def _extract_prelaunch_dna(
    pit_df: pd.DataFrame,
    pit_lookup: dict[tuple[str, str, str], int],
    date_list: list[str],
    d2i_pit: dict[str, int],
    layer: str,
    ind_name: str,
    t0_date: str,
) -> dict:
    """Extract strictly causal [T0-15 .. T0] PIT fingerprint for (layer, ind_name) at t0_date."""
    idx_t0 = d2i_pit.get(t0_date)
    if idx_t0 is None:
        return {}
    lo = max(0, idx_t0 - 15)
    win_dates = date_list[lo : idx_t0 + 1]
    row_idxs = [pit_lookup.get((d, layer, ind_name)) for d in win_dates]
    row_idxs = [i for i in row_idxs if i is not None]
    r0 = pit_lookup.get((t0_date, layer, ind_name))
    if r0 is None or not row_idxs:
        return {}

    sub = pit_df.iloc[row_idxs]
    cur = pit_df.iloc[r0]
    first = sub.iloc[0]

    def _mx(col):
        v = pd.to_numeric(sub[col], errors="coerce").dropna()
        return _sf(v.max()) if len(v) > 0 else None

    def _mn(col):
        v = pd.to_numeric(sub[col], errors="coerce").dropna()
        return _sf(v.mean()) if len(v) > 0 else None

    return {
        "t0_date": t0_date,
        "desoe_strength_20d_t0": _sf(cur["desoe_strength_20d"]),
        "desoe_strength_rank_t0": _sf(cur["desoe_strength_rank"]),
        "ex3_ret5_t0_pct": _sf(cur["ex_top3_ew_ret_5d"] * 100.0, 2) if pd.notna(cur["ex_top3_ew_ret_5d"]) else None,
        "ex3_ret20_t0_pct": _sf(cur["ex_top3_ew_ret_20d"] * 100.0, 2) if pd.notna(cur["ex_top3_ew_ret_20d"]) else None,
        "ex3_ret60_t0_pct": _sf(cur["ex_top3_ew_ret_60d"] * 100.0, 2) if pd.notna(cur["ex_top3_ew_ret_60d"]) else None,
        "pct_above_ma20_t0": _sf(cur["pct_above_ma20"], 3),
        "pct_above_ma20_delta15": _sf(float(cur["pct_above_ma20"]) - float(first["pct_above_ma20"]), 3)
            if (pd.notna(cur["pct_above_ma20"]) and pd.notna(first["pct_above_ma20"])) else None,
        "ind_amt_share_pct": _sf(cur["ind_amt_share"] * 100.0, 3) if pd.notna(cur["ind_amt_share"]) else None,
        "ind_amt_share_surge_5v60": _sf(cur["ind_amt_share_surge_5v60"], 3),
        "ind_amt_surge_20v60": _sf(cur["ind_amt_surge_20v60"], 3),
        "ex3_minus_cap_20d_pct": _sf(cur["ex3_minus_cap_20d"] * 100.0, 2) if pd.notna(cur["ex3_minus_cap_20d"]) else None,
        "inst_lead_3layer_t0": _sf(cur["inst_ind_lead_z_3layer"], 3),
        "inst_lead_3layer_max15": _mx("inst_ind_lead_z_3layer"),
        "inst_minus_retail_3layer_t0": _sf(cur["inst_lead_minus_retail_lag_3layer"], 3),
        "inst_minus_retail_3layer_max15": _mx("inst_lead_minus_retail_lag_3layer"),
        "early_inst_golden_any15": int((pd.to_numeric(sub["early_inst_golden_flag"], errors="coerce").fillna(0) >= 1.0).any()),
        "flash_x_ir_max15": _mx("flash_x_ir_resonance"),
        "mainline_20d_z120_t0": _sf(cur["mainline_20d_z120"], 3),
        "retail_lag_pct_rank_t0": _sf(cur["retail_lag_pct_rank"], 3),
        "broker_first_cov_share_t0": _sf(cur["broker_first_cov_share"], 4),
        "ind_rep_z_20v120_t0": _sf(cur["ind_rep_z_20v120"], 3),
        "ind_rep_broker_cnt_20d_t0": _sf(cur["ind_rep_broker_cnt_20d"], 1),
        "ind_rep_share_30d_pct250_t0": _sf(cur["ind_rep_share_30d_pct250"], 3),
        "ind_rep_crowding_p95_t0": _sf(cur["ind_rep_crowding_p95_flag"], 1),
        "ind_rep_escape_alarm_t0": _sf(cur["ind_rep_crowding_escape_alarm"], 1),
        "reg_text_regime_t0": str(cur["reg_text_regime"]) if pd.notna(cur["reg_text_regime"]) else None,
        "reg_heat_hhi_20d_t0": _sf(cur["reg_heat_hhi_20d"], 4),
        "reg_top3_20v120_jaccard_5d_t0": _sf(cur["reg_top3_20v120_jaccard_5d"], 3),
        "reg_leader_turnover_20d_t0": _sf(cur["reg_leader_turnover_20d"], 3),
    }


def analyze_60_months(core: dict, pit: pd.DataFrame, pit_lookup: dict, d2i_pit: dict, pit_dates: list[str]) -> tuple[list[dict], dict]:
    """Forensic anatomy of all 60 months (2021-12 .. 2026-11) + yearly Oracle ceilings (2016..2026)."""
    dates = core["dates"]
    yms = np.array([str(d)[:7] for d in dates])
    sw2_names = core["vocab"]["sw2"]
    sw3_names = core["vocab"]["sw3"]
    unk2, unk3 = core["vocab"]["unk2"], core["vocab"]["unk3"]

    # Build monthly and semi-monthly windows for 2016-01 .. 2026-11
    all_yms = sorted(set(yms[dates >= "2016-01-04"]))
    monthly_60 = []
    yearly_stats: dict[str, dict] = {}

    for mode_name, use_half in [("monthly", False), ("semi_monthly", True)]:
        yr_acc: dict[str, dict[str, list[float]]] = {}
        for ym in all_yms:
            yr = ym[:4]
            idx_m = np.flatnonzero(yms == ym)
            if len(idx_m) < 4:
                continue
            segs = [(idx_m[0], idx_m[-1])] if not use_half else [
                (idx_m[0], idx_m[len(idx_m) // 2 - 1]),
                (idx_m[len(idx_m) // 2], idx_m[-1]),
            ]
            for seg_i, (s0, s1) in enumerate(segs):
                t0 = int(s0) - 1
                if t0 < 0 or s1 <= t0:
                    continue
                elig, ret = _period_stock_returns(core, t0, int(s1))
                fin_all = ret[elig & np.isfinite(ret)]
                if len(fin_all) < 20:
                    continue
                mkt_ew = float(np.mean(fin_all))

                sw2_list = _summarize_window_industries(core, t0, int(s1), core["sw2"], sw2_names, unk2, min_stocks=3)
                sw3_list = _summarize_window_industries(core, t0, int(s1), core["sw3"], sw3_names, unk3, min_stocks=2)
                if not sw2_list or not sw3_list:
                    continue

                b = yr_acc.setdefault(yr, {
                    "mkt_ew": [], "sw2_best_ew": [], "sw2_top3_ew": [],
                    "sw2_top1_in_best1": [], "sw2_top3_in_best1": [], "sw2_army_in_best1": [],
                    "sw2_top3_in_best3": [],
                    "sw3_best_ew": [], "sw3_top3_ew": [],
                    "sw3_top1_in_best1": [], "sw3_top3_in_best1": [], "sw3_army_in_best1": [],
                    "sw3_top3_in_best3": [],
                })
                b["mkt_ew"].append(mkt_ew)
                b["sw2_best_ew"].append(sw2_list[0]["ew_ret_pct"] / 100.0)
                b["sw2_top3_ew"].append(float(np.mean([x["ew_ret_pct"] for x in sw2_list[:3]])) / 100.0)
                b["sw2_top1_in_best1"].append(sw2_list[0]["top1_stock"]["ret_pct"] / 100.0)
                b["sw2_top3_in_best1"].append(sw2_list[0]["top3_mean_pct"] / 100.0)
                b["sw2_army_in_best1"].append(sw2_list[0]["active_army_ret_pct"] / 100.0)
                b["sw2_top3_in_best3"].append(float(np.mean([x["top3_mean_pct"] for x in sw2_list[:3]])) / 100.0)

                b["sw3_best_ew"].append(sw3_list[0]["ew_ret_pct"] / 100.0)
                b["sw3_top3_ew"].append(float(np.mean([x["ew_ret_pct"] for x in sw3_list[:3]])) / 100.0)
                b["sw3_top1_in_best1"].append(sw3_list[0]["top1_stock"]["ret_pct"] / 100.0)
                b["sw3_top3_in_best1"].append(sw3_list[0]["top3_mean_pct"] / 100.0)
                b["sw3_army_in_best1"].append(sw3_list[0]["active_army_ret_pct"] / 100.0)
                b["sw3_top3_in_best3"].append(float(np.mean([x["top3_mean_pct"] for x in sw3_list[:3]])) / 100.0)

                # Record full 60-month anatomy for 2021-12 .. 2026-11 (monthly mode)
                if not use_half and ym >= "2021-12":
                    t0_dt = str(dates[t0])
                    # Bucket returns for Pharma vs Consumer vs Tech
                    ph_rets = [x["ew_ret_pct"] for x in sw2_list if x["ind_name"] in PHARMA_SW2]
                    con_rets = [x["ew_ret_pct"] for x in sw2_list if x["ind_name"] in CONSUMER_SW2]
                    tmt_rets = [x["ew_ret_pct"] for x in sw2_list if x["ind_name"] in {"半导体", "元件", "消费电子", "光学光电子", "电子化学品Ⅱ", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "游戏Ⅱ", "数字媒体"}]

                    # Market regime row at t0_dt
                    reg_sub = pit[pit["trade_date"] == t0_dt]
                    r_first = reg_sub.iloc[0] if not reg_sub.empty else None
                    text_reg = str(r_first["reg_text_regime"]) if (r_first is not None and pd.notna(r_first["reg_text_regime"])) else None

                    top3_sw2_out = []
                    for item in sw2_list[:3]:
                        item_c = dict(item)
                        item_c["pre_t15_t0_dna"] = _extract_prelaunch_dna(
                            pit, pit_lookup, pit_dates, d2i_pit, "SW2", item["ind_name"], t0_dt
                        )
                        top3_sw2_out.append(item_c)

                    top3_sw3_out = []
                    for item in sw3_list[:3]:
                        item_c = dict(item)
                        item_c["pre_t15_t0_dna"] = _extract_prelaunch_dna(
                            pit, pit_lookup, pit_dates, d2i_pit, "SW3", item["ind_name"], t0_dt
                        )
                        top3_sw3_out.append(item_c)

                    tmt_m = round(float(np.mean(tmt_rets)), 2) if tmt_rets else None
                    ph_m = round(float(np.mean(ph_rets)), 2) if ph_rets else None
                    con_m = round(float(np.mean(con_rets)), 2) if con_rets else None

                    # Objective month morphology tag
                    if tmt_m is not None and tmt_m <= -4.0 and ((ph_m is not None and ph_m > tmt_m + 3.0) or (con_m is not None and con_m > tmt_m + 3.0)):
                        morph = "TYPE_B2_TECH_CRASH_DEFENSE"
                    elif text_reg == "UNIPOLAR_MAINLINE" or (sw2_list[0]["ew_ret_pct"] - mkt_ew * 100.0 >= 12.0):
                        morph = "TYPE_A_UNIPOLAR_CANDIDATE"
                    else:
                        morph = "TYPE_B1_FAST_ROTATION_OR_MIXED"

                    monthly_60.append({
                        "ym": ym,
                        "t0_signal_date": t0_dt,
                        "entry_date": str(dates[int(s0)]),
                        "exit_date": str(dates[int(s1)]),
                        "n_days": int(s1 - s0 + 1),
                        "mkt_ew_ret_pct": round(mkt_ew * 100.0, 2),
                        "tmt_ew_ret_pct": tmt_m,
                        "pharma_ew_ret_pct": ph_m,
                        "consumer_ew_ret_pct": con_m,
                        "reg_text_regime_t0": text_reg,
                        "reg_heat_hhi_20d_t0": _sf(r_first["reg_heat_hhi_20d"], 4) if r_first is not None else None,
                        "reg_leader_turnover_20d_t0": _sf(r_first["reg_leader_turnover_20d"], 3) if r_first is not None else None,
                        "reg_top3_20v120_jaccard_5d_t0": _sf(r_first["reg_top3_20v120_jaccard_5d"], 3) if r_first is not None else None,
                        "reg_top1_20v120_streak_t0": _sf(r_first["reg_top1_20v120_streak"], 1) if r_first is not None else None,
                        "mkt_tmt_ex3_ret10d_t0": _sf(r_first["mkt_tmt_ex3_ret10d"] * 100.0, 2) if (r_first is not None and pd.notna(r_first["mkt_tmt_ex3_ret10d"])) else None,
                        "mkt_tmt_ex3_ret60d_t0": _sf(r_first["mkt_tmt_ex3_ret60d"] * 100.0, 2) if (r_first is not None and pd.notna(r_first["mkt_tmt_ex3_ret60d"])) else None,
                        "month_morphology": morph,
                        "top3_sw2": top3_sw2_out,
                        "top3_sw3": top3_sw3_out,
                    })

        # Compound yearly oracle ceilings
        yearly_stats[mode_name] = {}
        for yr, metrics in sorted(yr_acc.items()):
            yearly_stats[mode_name][yr] = {
                "n_periods": len(metrics["mkt_ew"]),
                **{
                    f"{k}_comp_pct": round((float(np.prod(1.0 + np.clip(np.array(vals), -0.95, 50.0))) - 1.0) * 100.0, 1)
                    for k, vals in metrics.items()
                },
            }

    return monthly_60, yearly_stats


def analyze_10_landmarks(core: dict, pit: pd.DataFrame, pit_lookup: dict, d2i_pit: dict, pit_dates: list[str]) -> list[dict]:
    """Deep forensic anatomy of the 10 named Type A multi-month unipolar episodes (SW2 + SW3)."""
    landmarks = [
        ("2022_05_AutoBattery", "2022-04-26", "2022-05-12", ["电池", "乘用车", "汽车零部件", "电机Ⅱ"]),
        ("2023_02_AI_Media_CPO", "2023-01-30", "2023-02-15", ["游戏Ⅱ", "数字媒体", "通信设备", "计算机设备"]),
        ("2023_05_Motor_Robot_CPO", "2023-05-15", "2023-06-05", ["电机Ⅱ", "自动化设备", "通信设备"]),
        ("2024_03_PreciousMetal_Export", "2024-02-28", "2024-03-18", ["贵金属", "工业金属", "工程机械"]),
        ("2024_09_924_FinTech_Semi", "2024-09-23", "2024-09-27", ["证券Ⅱ", "多元金融", "IT服务Ⅱ", "半导体", "软件开发"]),
        ("2025_02_DeepSeek_Robot", "2025-01-24", "2025-02-10", ["软件开发", "IT服务Ⅱ", "自动化设备", "计算机设备"]),
        ("2025_06_Compute_PCB_CPO", "2025-05-28", "2025-06-15", ["元件", "通信设备", "电子化学品Ⅱ"]),
        ("2025_12_CommercialSpace", "2025-11-24", "2025-12-10", ["航天装备Ⅱ", "军工电子Ⅱ", "航海装备Ⅱ"]),
        ("2026_01_PreciousMetal_OilServ", "2026-01-05", "2026-01-20", ["贵金属", "油服工程", "油气开采Ⅱ", "工业金属"]),
        ("2026_04_Components_EChem_MLCC", "2026-04-01", "2026-04-30", ["元件", "电子化学品Ⅱ", "半导体", "光学光电子"]),
    ]

    dates = core["dates"]
    sw2_names = core["vocab"]["sw2"]
    sw2_to_id = {s: i for i, s in enumerate(sw2_names)}
    sw3_names = core["vocab"]["sw3"]
    unk3 = core["vocab"]["unk3"]
    results = []

    for ep_id, w_start, w_end, target_sw2s in landmarks:
        sub_p = pit[
            (pit["layer"] == "SW2")
            & (pit["trade_date"] >= w_start)
            & (pit["trade_date"] <= w_end)
            & (pit["ind_name"].isin(target_sw2s))
        ].copy()
        if sub_p.empty:
            continue
        sub_p["ign_sc"] = (
            sub_p["early_inst_golden_flag"].fillna(0.0) * 2.0
            + sub_p["inst_ind_lead_z_3layer"].fillna(0.0)
            + sub_p["desoe_strength_5d"].fillna(0.0) * 2.0
            - (sub_p["ex_top3_ew_ret_20d"].fillna(0.0) > 0.16).astype(float) * 3.0
            - (sub_p["retail_lag_pct_rank"].fillna(0.0) > 0.80).astype(float) * 2.0
        )
        best_row = sub_p.sort_values(["ign_sc", "trade_date"], ascending=[False, True]).iloc[0]
        t0_dt = str(best_row["trade_date"])
        t0_idx = int(np.searchsorted(dates, t0_dt))
        t20_idx = min(core["T"] - 1, t0_idx + 20)
        t40_idx = min(core["T"] - 1, t0_idx + 40)

        elig20, ret20 = _period_stock_returns(core, t0_idx, t20_idx)
        elig40, ret40 = _period_stock_returns(core, t0_idx, t40_idx)

        sw2_perf = []
        for s2 in target_sw2s:
            gid = sw2_to_id.get(s2)
            if gid is None:
                continue
            m20 = elig20 & (core["sw2"][t0_idx] == gid) & np.isfinite(ret20)
            m40 = elig40 & (core["sw2"][t0_idx] == gid) & np.isfinite(ret40)
            c20 = np.flatnonzero(m20)
            c40 = np.flatnonzero(m40)
            top3_20 = []
            if len(c20) > 0:
                ord_c = c20[np.argsort(-ret20[c20], kind="mergesort")[:3]]
                for j in ord_c:
                    c6 = str(core["codes"][int(j)])
                    r40_v = float(ret40[int(j)] * 100.0) if np.isfinite(ret40[int(j)]) else None
                    top3_20.append({
                        "c6": c6, "name": core["names_map"].get(c6, ""),
                        "amt20_yi": round(float(core["amt20"][t0_idx, int(j)] / 1e8), 2),
                        "ret20_pct": round(float(ret20[int(j)] * 100.0), 1),
                        "ret40_pct": round(r40_v, 1) if r40_v is not None else None,
                    })
            dna = _extract_prelaunch_dna(pit, pit_lookup, pit_dates, d2i_pit, "SW2", s2, t0_dt)
            sw2_perf.append({
                "sw2": s2,
                "n_elig": int(len(c20)),
                "ew_20d_pct": round(float(np.mean(ret20[c20])) * 100.0, 2) if len(c20) > 0 else None,
                "ew_40d_pct": round(float(np.mean(ret40[c40])) * 100.0, 2) if len(c40) > 0 else None,
                "top3_stocks": top3_20,
                "dna_t15_t0": dna,
            })

        # Also extract Top-5 leading SW3 subsectors over [t0 .. t0+40]
        sw3_40 = _summarize_window_industries(core, t0_idx, t40_idx, core["sw3"], sw3_names, unk3, min_stocks=2)[:5]

        results.append({
            "episode_id": ep_id,
            "scan_window": [w_start, w_end],
            "ignition_t0_date": t0_dt,
            "entry_t1_date": str(dates[min(core["T"] - 1, t0_idx + 1)]),
            "lead_sw2_at_t0": str(best_row["ind_name"]),
            "reg_text_regime_t0": str(best_row["reg_text_regime"]) if pd.notna(best_row["reg_text_regime"]) else None,
            "sw2_breakdown": sw2_perf,
            "top5_sw3_40d": sw3_40,
        })
    return results


def analyze_type_a_vs_type_b1_and_tech_defense(core: dict, pit: pd.DataFrame) -> tuple[dict, dict]:
    """
    Systematic weekly (5-trading-day step) IS (2021-12..2024-12) vs OOS (2025-01..2026-11)
    empirical evaluation of:
    1) Zero-lookahead discriminators separating 20-40d holdable mainlines vs 1-month false rotation traps
    2) Tech crash defensive switch (Pharma vs Consumer vs Stay Tech) + July 2022..2026 audit
    """
    dates = core["dates"]
    d2i_core = {str(d): i for i, d in enumerate(dates)}
    sw2_names = core["vocab"]["sw2"]
    sw2_to_id = {s: i for i, s in enumerate(sw2_names)}
    sw3_names = core["vocab"]["sw3"]
    sw3_to_id = {s: i for i, s in enumerate(sw3_names)}

    # Precompute SW2 & SW3 realizable 20d/35d forward returns every 5 trading days from 2021-12-01
    i21_12 = int(np.searchsorted(dates, "2021-12-01"))
    step_t0s = list(range(i21_12, core["T"] - 21, 5))

    pit_sw2 = pit[pit["layer"] == "SW2"].copy()
    pit_sw3 = pit[pit["layer"] == "SW3"].copy()
    pit_sw2_by_dt = {dt: grp for dt, grp in pit_sw2.groupby("trade_date", sort=False)}
    pit_sw3_by_dt = {dt: grp for dt, grp in pit_sw3.groupby("trade_date", sort=False)}

    records = []
    for t0 in step_t0s:
        dt0 = str(dates[t0])
        g2 = pit_sw2_by_dt.get(dt0)
        if g2 is None or g2.empty:
            continue
        t20 = t0 + 20
        t35 = min(core["T"] - 1, t0 + 35)
        e20, r20 = _period_stock_returns(core, t0, t20)
        e35, r35 = _period_stock_returns(core, t0, t35)
        mkt20 = float(np.nanmean(r20[e20])) if np.any(e20) else 0.0
        mkt35 = float(np.nanmean(r35[e35])) if np.any(e35) else 0.0

        # Active liquid SW2 returns
        sw2_r20 = {}
        sw2_r35 = {}
        for s2 in g2["ind_name"]:
            gid = sw2_to_id.get(s2)
            if gid is None:
                continue
            m20 = e20 & (core["sw2"][t0] == gid) & np.isfinite(r20)
            m35 = e35 & (core["sw2"][t0] == gid) & np.isfinite(r35)
            if np.sum(m20) >= 2:
                sw2_r20[s2] = float(np.mean(r20[m20]))
                sw2_r35[s2] = float(np.mean(r35[m35])) if np.sum(m35) >= 2 else np.nan

        g2 = g2[g2["ind_name"].isin(sw2_r20.keys())].copy()
        if g2.empty:
            continue
        g2["fwd_20d"] = g2["ind_name"].map(sw2_r20)
        g2["fwd_35d"] = g2["ind_name"].map(sw2_r35)
        g2["ex_20d"] = g2["fwd_20d"] - mkt20
        g2["ex_35d"] = g2["fwd_35d"] - mkt35
        g2["split"] = "IS" if dt0 <= "2024-12-31" else "OOS"
        records.append(g2)

    all_sw2 = pd.concat(records, ignore_index=True)

    def _eval_bucket(df_b: pd.DataFrame, label: str) -> dict:
        out = {"label": label}
        for sp_name, sub in [("ALL", df_b), ("IS_21_24", df_b[df_b["split"] == "IS"]), ("OOS_25_26", df_b[df_b["split"] == "OOS"])]:
            f20 = sub["fwd_20d"].dropna()
            ex20 = sub["ex_20d"].dropna()
            f35 = sub["fwd_35d"].dropna()
            ex35 = sub["ex_35d"].dropna()
            out[sp_name] = {
                "n": int(len(f20)),
                "fwd20_mean_pct": _sf(f20.mean() * 100.0, 2) if len(f20) else None,
                "fwd20_wr_pct": _sf((f20 > 0).mean() * 100.0, 1) if len(f20) else None,
                "ex20_mean_pct": _sf(ex20.mean() * 100.0, 2) if len(ex20) else None,
                "ex20_wr_pct": _sf((ex20 > 0).mean() * 100.0, 1) if len(ex20) else None,
                "fwd35_mean_pct": _sf(f35.mean() * 100.0, 2) if len(f35) else None,
                "ex35_mean_pct": _sf(ex35.mean() * 100.0, 2) if len(ex35) else None,
                "type_a_cont_rate_pct": _sf(((f20 > 0.03) & (f35 > f20)).mean() * 100.0, 1) if len(f20) else None,
            }
        return out

    # Candidate ranks & structural mainline pullback vs chasing exhaustion
    all_sw2["rk_d5"] = all_sw2.groupby("trade_date")["desoe_strength_5d"].rank(ascending=False, method="first")
    all_sw2["rk_d20"] = all_sw2.groupby("trade_date")["desoe_strength_20d"].rank(ascending=False, method="first")
    all_sw2["pct_fl120"] = all_sw2.groupby("trade_date")["flash_share_120d"].rank(pct=True)
    all_sw2["pct_ovn"] = all_sw2.groupby("trade_date")["overnight_share"].rank(pct=True)
    all_sw2["pct_amt5v60"] = all_sw2.groupby("trade_date")["ind_amt_share_surge_5v60"].rank(pct=True)
    all_sw2["pct_ret20"] = all_sw2.groupby("trade_date")["ex_top3_ew_ret_20d"].rank(pct=True)

    # Cross-sectional Spearman Rank IC across IS vs OOS on SW2
    ic_cols = [
        "ind_total_mv_yi", "flash_share_120d", "flash_share_60d", "overnight_share",
        "broker_first_cov_share", "ind_rep_first_cov_share_20d",
        "inst_lead_minus_retail_lag_3layer", "inst_ind_lead_z_3layer", "retail_lag_z",
        "pct_above_ma20_chg5d", "pct_above_ma20", "pct_above_ma60",
        "ex_top3_ew_ret_5d", "ex_top3_ew_ret_20d", "desoe_strength_20d",
        "ind_amt_share_surge_5v60", "ind_amt_share_z60", "mainline_20d_z120",
    ]
    ic_summary = []
    for col in ic_cols:
        if col not in all_sw2.columns:
            continue
        is_s = all_sw2[all_sw2["split"] == "IS"].groupby("trade_date").apply(
            lambda g: g[col].corr(g["ex_20d"], method="spearman") if g[col].nunique() > 3 else np.nan,
            include_groups=False,
        )
        oos_s = all_sw2[all_sw2["split"] == "OOS"].groupby("trade_date").apply(
            lambda g: g[col].corr(g["ex_20d"], method="spearman") if g[col].nunique() > 3 else np.nan,
            include_groups=False,
        )
        ic_summary.append({
            "feature": col,
            "ex20_ic_is": _sf(is_s.mean(), 4),
            "ex20_ic_oos": _sf(oos_s.mean(), 4),
        })

    top_mom = all_sw2[all_sw2["rk_d20"] <= 5].copy()
    slices = [
        ("BASE_All_SW2", all_sw2),
        ("MainlineDNA_Pullback_Flash120ge70_Ret20le45_Amt5v60le50", all_sw2[
            (all_sw2["pct_fl120"] >= 0.70) & (all_sw2["pct_ret20"] <= 0.45) & (all_sw2["pct_amt5v60"] <= 0.50)
        ]),
        ("MainlineDNA_FirstCov_InstLead_CoolAmt", all_sw2[
            (all_sw2["pct_fl120"] >= 0.70)
            & (all_sw2["broker_first_cov_share"] > 0)
            & (all_sw2["inst_lead_minus_retail_lag_3layer"] > 0)
            & (all_sw2["pct_amt5v60"] <= 0.60)
        ]),
        ("StealthInstLead_RetCool_Early5dUp", all_sw2[
            (all_sw2["inst_ind_lead_z_3layer"] >= 1.0)
            & (all_sw2["retail_lag_pct_rank"] <= 0.45)
            & (all_sw2["ex_top3_ew_ret_5d"] > 0.01)
            & (all_sw2["ex_top3_ew_ret_20d"] < 0.12)
            & (all_sw2["ind_amt_share_surge_5v60"] >= 1.10)
        ]),
        ("BASE_Top5_DeSOE20d_NaiveMom", top_mom),
        ("Regime_UNIPOLAR_x_Top5_DeSOE20", top_mom[top_mom["reg_text_regime"] == "UNIPOLAR_MAINLINE"]),
        ("Regime_FASTROT_x_Top5_DeSOE20", top_mom[top_mom["reg_text_regime"] == "FAST_ROTATION"]),
        ("Regime_COLD_x_Top5_DeSOE20", top_mom[top_mom["reg_text_regime"] == "COLD_DISPERSED"]),
        ("TRAP_Chasing_TopRet20_TopAmtSurge5v60", all_sw2[
            (all_sw2["pct_ret20"] >= 0.80) & (all_sw2["pct_amt5v60"] >= 0.80)
        ]),
        ("TRAP_FastRot_x_Overheated_MA20gt80_or_RetLag", all_sw2[
            (all_sw2["reg_text_regime"] == "FAST_ROTATION")
            & ((all_sw2["pct_above_ma20"] >= 0.80) | (all_sw2["retail_lag_z"] >= 1.5))
            & (all_sw2["rk_d5"] <= 10)
        ]),
        ("ALARM_IndRep_P95_x_Ret60ge25_x_Retail70", all_sw2[
            (all_sw2["ind_rep_crowding_escape_alarm"] == 1.0)
        ]),
        ("ALARM_RetailLag_Blowoff_z_ge_2", all_sw2[
            (all_sw2["retail_lag_z"] >= 2.0) & (all_sw2["ex_top3_ew_ret_20d"] >= 0.10)
        ]),
    ]

    # Also test SW3 (fine-grained ~358 subsectors) under identical Type A vs Type B1 gates!
    rec3 = []
    for t0 in step_t0s:
        dt0 = str(dates[t0])
        g3 = pit_sw3_by_dt.get(dt0)
        if g3 is None or g3.empty:
            continue
        t20 = t0 + 20
        t35 = min(core["T"] - 1, t0 + 35)
        e20, r20 = _period_stock_returns(core, t0, t20)
        e35, r35 = _period_stock_returns(core, t0, t35)
        mkt20 = float(np.nanmean(r20[e20])) if np.any(e20) else 0.0
        mkt35 = float(np.nanmean(r35[e35])) if np.any(e35) else 0.0
        sw3_r20, sw3_r35 = {}, {}
        for s3 in g3["ind_name"]:
            gid = sw3_to_id.get(s3)
            if gid is None:
                continue
            m20 = e20 & (core["sw3"][t0] == gid) & np.isfinite(r20)
            m35 = e35 & (core["sw3"][t0] == gid) & np.isfinite(r35)
            if np.sum(m20) >= 2:
                sw3_r20[s3] = float(np.mean(r20[m20]))
                sw3_r35[s3] = float(np.mean(r35[m35])) if np.sum(m35) >= 2 else np.nan
        g3 = g3[g3["ind_name"].isin(sw3_r20.keys())].copy()
        if g3.empty:
            continue
        g3["fwd_20d"] = g3["ind_name"].map(sw3_r20)
        g3["fwd_35d"] = g3["ind_name"].map(sw3_r35)
        g3["ex_20d"] = g3["fwd_20d"] - mkt20
        g3["ex_35d"] = g3["fwd_35d"] - mkt35
        g3["split"] = "IS" if dt0 <= "2024-12-31" else "OOS"
        rec3.append(g3)
    all_sw3 = pd.concat(rec3, ignore_index=True)
    all_sw3["rk_d20"] = all_sw3.groupby("trade_date")["desoe_strength_20d"].rank(ascending=False, method="first")
    all_sw3["pct_fl120"] = all_sw3.groupby("trade_date")["flash_share_120d"].rank(pct=True)
    all_sw3["pct_amt5v60"] = all_sw3.groupby("trade_date")["ind_amt_share_surge_5v60"].rank(pct=True)
    all_sw3["pct_ret20"] = all_sw3.groupby("trade_date")["ex_top3_ew_ret_20d"].rank(pct=True)
    top3_m = all_sw3[all_sw3["rk_d20"] <= 10].copy()

    sw3_slices = [
        ("SW3_BASE_All", all_sw3),
        ("SW3_MainlineDNA_Pullback", all_sw3[
            (all_sw3["pct_fl120"] >= 0.70) & (all_sw3["pct_ret20"] <= 0.45) & (all_sw3["pct_amt5v60"] <= 0.50)
        ]),
        ("SW3_MainlineDNA_FirstCov_InstLead_CoolAmt", all_sw3[
            (all_sw3["pct_fl120"] >= 0.70) & (all_sw3["broker_first_cov_share"] > 0)
            & (all_sw3["inst_lead_minus_retail_lag_3layer"] > 0) & (all_sw3["pct_amt5v60"] <= 0.60)
        ]),
        ("SW3_TRAP_Chasing_TopRet20_TopAmtSurge", all_sw3[
            (all_sw3["pct_ret20"] >= 0.80) & (all_sw3["pct_amt5v60"] >= 0.80)
        ]),
        ("SW3_Top10_DeSOE20d_UNIPOLAR", top3_m[top3_m["reg_text_regime"] == "UNIPOLAR_MAINLINE"]),
        ("SW3_Top10_DeSOE20d_FASTROT", top3_m[top3_m["reg_text_regime"] == "FAST_ROTATION"]),
        ("SW3_ALARM_IndRep_P95_Escape", all_sw3[all_sw3["ind_rep_crowding_escape_alarm"] == 1.0]),
    ]

    disc_res = {
        "sw2_rank_ic_is_vs_oos": ic_summary,
        "sw2_slices": [_eval_bucket(df_s, lbl) for lbl, df_s in slices],
        "sw3_slices": [_eval_bucket(df_s, lbl) for lbl, df_s in sw3_slices],
    }

    # Check also 10-day Tech Crash -> Pharma vs Consumer Defensive Switch (IS vs OOS + all Julys)
    tmt_rows = []
    for t0 in step_t0s:
        dt0 = str(dates[t0])
        g2 = pit_sw2_by_dt.get(dt0)
        if g2 is None or g2.empty:
            continue
        r0 = g2.iloc[0]
        t10 = t0 + 10
        t20 = t0 + 20
        e10, ret10 = _period_stock_returns(core, t0, t10)
        e20, ret20 = _period_stock_returns(core, t0, t20)

        def _grp_ret(e_m, r_m, sw2_set):
            vals = []
            for s2 in sw2_set:
                gid = sw2_to_id.get(s2)
                if gid is None:
                    continue
                m = e_m & (core["sw2"][t0] == gid) & np.isfinite(r_m)
                if np.sum(m) >= 2:
                    vals.append(float(np.mean(r_m[m])))
            return float(np.mean(vals)) if vals else np.nan

        tmt_set = {"半导体", "元件", "消费电子", "光学光电子", "电子化学品Ⅱ", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "游戏Ⅱ", "数字媒体"}
        tmt_rows.append({
            "date": dt0,
            "ym": dt0[:7],
            "split": "IS" if dt0 <= "2024-12-31" else "OOS",
            "tmt_pre60": float(r0["mkt_tmt_ex3_ret60d"]) if pd.notna(r0["mkt_tmt_ex3_ret60d"]) else np.nan,
            "tmt_pre20": float(r0["mkt_tmt_ex3_ret20d"]) if pd.notna(r0["mkt_tmt_ex3_ret20d"]) else np.nan,
            "tmt_pre10": float(r0["mkt_tmt_ex3_ret10d"]) if pd.notna(r0["mkt_tmt_ex3_ret10d"]) else np.nan,
            "tmt_pma20": float(r0["mkt_tmt_pct_ma20"]) if pd.notna(r0["mkt_tmt_pct_ma20"]) else np.nan,
            "pharma_10d": _grp_ret(e10, ret10, PHARMA_SW2),
            "consumer_10d": _grp_ret(e10, ret10, CONSUMER_SW2),
            "highdiv_10d": _grp_ret(e10, ret10, HIGH_DIV_SW2),
            "tmt_10d": _grp_ret(e10, ret10, tmt_set),
            "pharma_20d": _grp_ret(e20, ret20, PHARMA_SW2),
            "consumer_20d": _grp_ret(e20, ret20, CONSUMER_SW2),
            "tmt_20d": _grp_ret(e20, ret20, tmt_set),
        })
    tmt_df = pd.DataFrame(tmt_rows)

    def _sum_def(df_d: pd.DataFrame, lbl: str) -> dict:
        out = {"label": lbl, "n_all": int(len(df_d))}
        for sp, sub in [("ALL", df_d), ("IS", df_d[df_d["split"] == "IS"]), ("OOS", df_d[df_d["split"] == "OOS"])]:
            if len(sub) == 0:
                out[sp] = {"n": 0}
                continue
            out[sp] = {
                "n": int(len(sub)),
                "pharma_10d_pct": _sf(sub["pharma_10d"].mean() * 100.0, 2),
                "consumer_10d_pct": _sf(sub["consumer_10d"].mean() * 100.0, 2),
                "highdiv_10d_pct": _sf(sub["highdiv_10d"].mean() * 100.0, 2),
                "tmt_10d_pct": _sf(sub["tmt_10d"].mean() * 100.0, 2),
                "pharma_beat_tmt_10d_wr": _sf((sub["pharma_10d"] > sub["tmt_10d"]).mean() * 100.0, 1),
                "pharma_beat_cons_10d_wr": _sf((sub["pharma_10d"] > sub["consumer_10d"]).mean() * 100.0, 1),
                "pharma_20d_pct": _sf(sub["pharma_20d"].mean() * 100.0, 2),
                "consumer_20d_pct": _sf(sub["consumer_20d"].mean() * 100.0, 2),
                "tmt_20d_pct": _sf(sub["tmt_20d"].mean() * 100.0, 2),
            }
        return out

    early_crash = tmt_df[(tmt_df["tmt_pre60"] > 0.03) & (tmt_df["tmt_pre10"] < -0.035) & (tmt_df["tmt_pma20"] < 0.50)]
    deep_crash = tmt_df[tmt_df["tmt_pre20"] <= -0.08]
    july_df = tmt_df[tmt_df["ym"].str.endswith("-07")]

    def_res = {
        "early_tech_breakdown": _sum_def(early_crash, "Early_Tech_Break (pre60>3% & pre10<-3.5% & pma20<0.50)"),
        "late_tech_capitulation": _sum_def(deep_crash, "Late_Tech_Capitulation (pre20 <= -8%)"),
        "july_aggregate": _sum_def(july_df, "All_Julys_2022_2026"),
        "july_by_year": [
            {
                "ym": str(yr_m),
                "pharma_10d_pct": _sf(g["pharma_10d"].mean() * 100.0, 2),
                "consumer_10d_pct": _sf(g["consumer_10d"].mean() * 100.0, 2),
                "highdiv_10d_pct": _sf(g["highdiv_10d"].mean() * 100.0, 2),
                "tmt_10d_pct": _sf(g["tmt_10d"].mean() * 100.0, 2),
            }
            for yr_m, g in july_df.groupby("ym")
        ],
    }
    return disc_res, def_res


def analyze_ib3_pv_lithium_postmortem(core: dict, pit: pd.DataFrame) -> dict:
    """
    Forensic proof of WHY old IB3 got trapped in PV (`光伏设备`) & Lithium (`能源金属`, `电池`)
    during 2022-2024: compares lagged 3-stmt YoY (`YSTZ`/`SJLTZ`) cross-sectional ranks vs
    real-time De-SOE + 3-layer PIT signals + forward 20d returns!
    """
    fn = pd.read_parquet(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "REPORTDATE", "YSTZ", "SJLTZ"],
    )
    fn["c6"] = fn["SECURITY_CODE"].astype(str).str.zfill(6)
    fn["ntc"] = pd.to_datetime(fn["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fn = fn[fn["ntc"] <= "2024-12-31"].sort_values(["c6", "ntc", "REPORTDATE"]).reset_index(drop=True)
    fn_map = {}
    for c6, grp in fn.groupby("c6", sort=False):
        fn_map[c6] = (
            grp["ntc"].to_numpy(dtype=str),
            pd.to_numeric(grp["YSTZ"], errors="coerce").to_numpy(dtype=np.float32),
            pd.to_numeric(grp["SJLTZ"], errors="coerce").to_numpy(dtype=np.float32),
        )
    del fn
    gc.collect()

    dates = core["dates"]
    i15 = int(np.searchsorted(np.array([str(x) for x in np.load(W2B_RAW / "dates.npy")], dtype="<U10"), "2015-01-05"))
    pe_mm = np.load(W2B_RAW / "peTTM_pit.npy", mmap_mode="r")
    sw2_names = core["vocab"]["sw2"]
    sw2_to_id = {s: i for i, s in enumerate(sw2_names)}
    trap_sw2s = ["光伏设备", "能源金属", "电池"]
    winner_sw2s = ["乘用车", "通信设备", "游戏Ⅱ", "贵金属", "半导体"]

    # Check quarter-end / mid-quarter snapshots from 2022-03 to 2024-09
    check_dates = [
        "2022-05-05", "2022-08-31", "2022-11-30",
        "2023-02-28", "2023-05-31", "2023-08-31", "2023-11-30",
        "2024-03-29", "2024-06-28", "2024-09-24",
    ]

    snapshots = []
    pit_sw2 = pit[pit["layer"] == "SW2"]
    for raw_dt in check_dates:
        t0 = int(np.searchsorted(dates, raw_dt))
        if t0 >= core["T"] - 21:
            continue
        dt0 = str(dates[t0])
        pe_row = np.array(pe_mm[i15 + t0], dtype=np.float32)
        # Query PIT YSTZ & SJLTZ at dt0 for tradable stocks
        n = core["N"]
        rev_y = np.full(n, np.nan, dtype=np.float32)
        np_y = np.full(n, np.nan, dtype=np.float32)
        for j, c6 in enumerate(core["codes"]):
            tup = fn_map.get(str(c6))
            if tup is not None:
                ntc, rv, npy = tup
                pos = int(np.searchsorted(ntc, dt0, side="right")) - 1
                if pos >= 0:
                    rev_y[j] = rv[pos]
                    np_y[j] = npy[pos]

        # Cross-sectional rank of lagged YSTZ + SJLTZ across active amt20>=2Yi stocks
        elig20, r20 = _period_stock_returns(core, t0, t0 + 20)
        act = core["trad"][t0] & (core["amt20"][t0] >= AMT20_MIN) & np.isfinite(rev_y) & np.isfinite(np_y)
        from scipy.stats import rankdata
        rk_lag = np.full(n, np.nan, dtype=np.float32)
        if np.sum(act) >= 50:
            rk_lag[act] = 0.5 * (
                rankdata(rev_y[act], method="average") / np.sum(act)
                + rankdata(np_y[act], method="average") / np.sum(act)
            )

        g2 = pit_sw2[pit_sw2["trade_date"] == dt0].set_index("ind_name")
        row_info = {"date": dt0, "pv_lithium": {}, "true_leaders": {}}
        for grp_key, s_list in [("pv_lithium", trap_sw2s), ("true_leaders", winner_sw2s)]:
            for s2 in s_list:
                gid = sw2_to_id.get(s2)
                if gid is None or s2 not in g2.index:
                    continue
                m_sw = act & (core["sw2"][t0] == gid)
                m_fwd = elig20 & (core["sw2"][t0] == gid) & np.isfinite(r20)
                pe_pos = pe_row[m_sw]
                pe_pos = pe_pos[np.isfinite(pe_pos) & (pe_pos > 0) & (pe_pos < 500)]
                pr = g2.loc[s2]
                row_info[grp_key][s2] = {
                    "lagged_yoy_rank_pct": _sf(np.nanmean(rk_lag[m_sw]) * 100.0, 1) if np.any(m_sw) else None,
                    "med_rev_yoy_pct": _sf(np.nanmedian(rev_y[m_sw]), 1) if np.any(m_sw) else None,
                    "med_np_yoy_pct": _sf(np.nanmedian(np_y[m_sw]), 1) if np.any(m_sw) else None,
                    "med_pe_ttm": _sf(np.median(pe_pos), 1) if len(pe_pos) > 0 else None,
                    "desoe_strength_rank": _sf(pr["desoe_strength_rank"] * 100.0, 1) if pd.notna(pr["desoe_strength_rank"]) else None,
                    "pct_above_ma20": _sf(pr["pct_above_ma20"] * 100.0, 1) if pd.notna(pr["pct_above_ma20"]) else None,
                    "inst_lead_3layer": _sf(pr["inst_ind_lead_z_3layer"], 2),
                    "inst_minus_retail_3layer": _sf(pr["inst_lead_minus_retail_lag_3layer"], 2),
                    "fwd_20d_pct": _sf(np.mean(r20[m_fwd]) * 100.0, 2) if np.any(m_fwd) else None,
                }
        snapshots.append(row_info)

    # Aggregate 2022-2024 averages across all snapshots AND excluding 2 macro bazookas (2022-05-05, 2024-09-24)
    def _agg_grp(gk: str, reg_only: bool = False) -> dict:
        snaps_use = [s for s in snapshots if not reg_only or s["date"] not in ("2022-05-05", "2024-09-24")]
        vals = [v for snap in snaps_use for v in snap[gk].values()]
        if not vals:
            return {}
        keys = ["lagged_yoy_rank_pct", "med_rev_yoy_pct", "med_np_yoy_pct", "med_pe_ttm", "desoe_strength_rank", "pct_above_ma20", "inst_lead_3layer", "inst_minus_retail_3layer", "fwd_20d_pct"]
        return {k: _sf(np.nanmean([x[k] for x in vals if x[k] is not None]), 2) for k in keys}

    return {
        "summary_2022_2024_all_10": {
            "pv_lithium_old_kings": _agg_grp("pv_lithium", False),
            "true_2022_2024_mainlines": _agg_grp("true_leaders", False),
        },
        "summary_regular_8_snapshots_ex_bazookas": {
            "pv_lithium_old_kings": _agg_grp("pv_lithium", True),
            "true_2022_2024_mainlines": _agg_grp("true_leaders", True),
        },
        "snapshots": snapshots,
    }


def evaluate_causal_baseline_vs_oracle(core: dict, pit: pd.DataFrame) -> dict:
    """
    Compares 3 strictly causal zero-lookahead S2 semi-monthly baselines on 2021-12..2026-11:
      B1: Naive Momentum+Surge chasing (reproduces IB3/chasing failure)
      B2: Structural Mainline Pullback (flash120 + overnight + first_cov, penalizes chasing)
      B3: Structural Mainline Pullback + Market Breadth Risk-Off (cash when pct_above_ma20 < 0.30)
    """
    dates = core["dates"]
    yms = np.array([str(d)[:7] for d in dates])
    sw3_names = core["vocab"]["sw3"]
    sw3_to_id = {s: i for i, s in enumerate(sw3_names)}
    pit_sw3 = pit[pit["layer"] == "SW3"]
    pit_sw3_by_dt = {dt: grp for dt, grp in pit_sw3.groupby("trade_date", sort=False)}

    all_yms = sorted(set(yms[dates >= "2021-12-01"]))

    def _run_variant(mode: str, breadth_gate: float | None) -> dict:
        yr_rets: dict[str, list[float]] = {}
        all_trades = []
        skipped = 0
        for ym in all_yms:
            yr = ym[:4]
            idx_m = np.flatnonzero(yms == ym)
            if len(idx_m) < 4:
                continue
            segs = [(idx_m[0], idx_m[len(idx_m) // 2 - 1]), (idx_m[len(idx_m) // 2], idx_m[-1])]
            for s0, s1 in segs:
                t0 = int(s0) - 1
                if t0 < 0 or s1 <= t0:
                    continue
                dt0 = str(dates[t0])
                g3 = pit_sw3_by_dt.get(dt0)
                if g3 is None or g3.empty:
                    continue

                if breadth_gate is not None and float(g3["pct_above_ma20"].mean()) < breadth_gate:
                    skipped += 1
                    yr_rets.setdefault(yr, []).append(0.0)
                    continue

                cand = g3[
                    (g3["n_stocks_amt20_ge2y"] >= 2)
                    & (g3["ind_rep_crowding_escape_alarm"].fillna(0.0) == 0.0)
                ].copy()
                if cand.empty:
                    continue

                if mode == "naive_chasing":
                    cand["sc"] = (
                        0.60 * cand["desoe_strength_rank"].fillna(0.5)
                        + 0.40 * cand["ind_amt_share_surge_5v60"].rank(pct=True).fillna(0.5)
                    )
                else:
                    cand["sc"] = (
                        0.30 * cand["flash_share_120d"].rank(pct=True).fillna(0.5)
                        + 0.20 * cand["overnight_share"].rank(pct=True).fillna(0.5)
                        + 0.20 * cand["broker_first_cov_share"].rank(pct=True).fillna(0.5)
                        + 0.15 * (1.0 - cand["ind_amt_share_surge_5v60"].rank(pct=True).fillna(0.5))
                        + 0.15 * (1.0 - cand["desoe_strength_rank"].fillna(0.5))
                    )
                top_sw3s = cand.sort_values("sc", ascending=False).head(3)["ind_name"].tolist()
                elig, ret = _period_stock_returns(core, t0, int(s1))

                picked_rets = []
                for s3 in top_sw3s:
                    gid = sw3_to_id.get(s3)
                    if gid is None:
                        continue
                    m = elig & (core["sw3"][t0] == gid) & np.isfinite(ret)
                    c_idx = np.flatnonzero(m)
                    if len(c_idx) == 0:
                        continue
                    best_j = int(c_idx[np.argmax(core["amt20"][t0, c_idx])])
                    picked_rets.append(float(ret[best_j]))
                if picked_rets:
                    r_p = float(np.mean(picked_rets))
                    yr_rets.setdefault(yr, []).append(r_p)
                    all_trades.append(r_p)

        arr = np.array(all_trades)
        return {
            "n_trades": int(len(arr)),
            "skipped_cash_periods": int(skipped),
            "period_wr_pct": _sf(np.mean(arr > 0) * 100.0, 1) if len(arr) else None,
            "period_mean_pct": _sf(np.mean(arr) * 100.0, 2) if len(arr) else None,
            "yearly_comp_pct": {
                yr: round((float(np.prod(1.0 + np.array(v))) - 1.0) * 100.0, 1)
                for yr, v in sorted(yr_rets.items())
            },
        }

    return {
        "B1_Naive_MomSurge_Chasing": _run_variant("naive_chasing", None),
        "B2_Structural_Pullback_AntiChase": _run_variant("structural_pullback", None),
        "B3_Structural_Pullback_BreadthGate30": _run_variant("structural_pullback", 0.30),
    }


def build_10_domain_blueprint() -> dict:
    """Synthesizes 60m DNA + s2_rotation_hypotheses_80 + concept_product_60 + industry_report_60 into 10 W2 domains."""
    with open(RES_DIR / "wave2_pm_and_s2s3/s2_rotation_hypotheses_80.json", encoding="utf-8") as f:
        s2_80 = json.load(f)
    with open(RES_DIR / "wave5_concept_product_indrep/concept_product_factors_60.json", encoding="utf-8") as f:
        cp_60 = json.load(f)
    with open(RES_DIR / "wave5_concept_product_indrep/industry_report_factors_60.json", encoding="utf-8") as f:
        ir_60 = json.load(f)

    def _pick(src, doms, limit=6):
        return [f["factor_id"] + ":" + f["name"] for f in src["factors"] if f["domain"] in doms][:limit]

    domains = [
        {
            "domain_id": "S2_D01",
            "name": "Regime_Unipolar_vs_FastRot_StateMachine",
            "cn_name": "市场轮动政体识别（单极主线 vs 1个月快轮 vs 缩量冰点）",
            "planned_w2_factors": 110,
            "core_signal_anchors": _pick(s2_80, {"S2_D1_regime_unipolar_vs_fastrot"}, 8),
            "w1a_dna_rationale": "reg_text_regime=='UNIPOLAR_MAINLINE' + Jaccard>=0.50 + leader_turnover<0.55 distinguishes 20-45d holdable waves from Type B1 churn traps.",
        },
        {
            "domain_id": "S2_D02",
            "name": "DeSOE_Subsector_Strength_SW2_SW3",
            "cn_name": "去央国企垄断细分行业强度（剔除Top3市值、中位数、Top5中军与MA20广度）",
            "planned_w2_factors": 130,
            "core_signal_anchors": ["desoe_strength_5d/20d", "ex_top3_ew_ret_5d/20d", "med_ret_20d", "top5_amt_ret_20d", "ex3_minus_cap_20d", "pct_above_ma20_chg5d"],
            "w1a_dna_rationale": "Strips mega-cap SOE drag and exposes early SW3/SW2 active-army diffusion before headline indices reflect it.",
        },
        {
            "domain_id": "S2_D03",
            "name": "Industry_Turnover_Share_And_Surge",
            "cn_name": "细分行业资金吸金与成交占比跃迁（全市场占比 + 5d/20d/60d去漂移突增）",
            "planned_w2_factors": 110,
            "core_signal_anchors": ["ind_amt_share", "ind_amt_share_surge_5v60", "ind_amt_surge_20v60", "ind_amt_share_z60", "n_stocks_amt20_ge2y"],
            "w1a_dna_rationale": "Money flows into emerging subsectors 5-15d before lagged EPS/revenue reports update.",
        },
        {
            "domain_id": "S2_D04",
            "name": "ThreeLayer_Inst_Lead_vs_Retail_Lag",
            "cn_name": "三层机构先导 vs 散户滞后剪刀差（电报+互动易+研报首覆 vs 雪球/股吧/社区）",
            "planned_w2_factors": 130,
            "core_signal_anchors": _pick(s2_80, {"S2_D2_inst_lead_retail_lag_heat"}, 8) + ["inst_lead_minus_retail_lag_3layer"],
            "w1a_dna_rationale": "early_inst_golden_flag + 3layer spread captures institutional ignition 1-3 weeks ahead of retail chasing; retail_lag_z>=2.0 triggers profit-taking.",
        },
        {
            "domain_id": "S2_D05",
            "name": "Industry_Report_DeDrifted_And_P95_Exit",
            "cn_name": "行业研报去漂移催化与95th拥挤逃顶警报（剔除头豹，严守D8零目标价）",
            "planned_w2_factors": 120,
            "core_signal_anchors": _pick(ir_60, {"IR_D1_ind_share_surge_dedrifted", "IR_D2_dual_resonance_flash_ir", "IR_D3_ind_crowding_95pct_top", "IR_D4_broker_breadth_and_title_catalyst"}, 10),
            "w1a_dna_rationale": "Boutique <=3 broker ignition + TMT first-coverage surge adds alpha; 250d P95 share + ret60>=25% + retail>=70% provides universal exit alarm.",
        },
        {
            "domain_id": "S2_D06",
            "name": "Concept_First_Inclusion_And_Mainop_Purity",
            "cn_name": "KPL概念250d真首纳与主营分产品5-20%第二曲线匹配",
            "planned_w2_factors": 120,
            "core_signal_anchors": _pick(cp_60, {"CP_D1_kpl_first_add_timing", "CP_D2_product_purity_and_gm", "CP_D3_emerging_product_inflection", "CP_D5_concept_collector_antitrap", "CP_D6_cross_source_authenticity_combos"}, 10),
            "w1a_dna_rationale": "KPL first-add at low position/pullback + MAINOP >=30% revenue match or 5-20% new product split beats naive concept chasing (+5.17% vs -3.10% exEW).",
        },
        {
            "domain_id": "S2_D07",
            "name": "Subsector_Wave2_Diffusion_And_ActiveArmy",
            "cn_name": "龙一立柱后的Wave-2扩散补涨与Top5活跃中军卡位",
            "planned_w2_factors": 110,
            "core_signal_anchors": _pick(s2_80, {"S2_D5_subsector_diffusion_catchup"}, 6) + _pick(ir_60, {"IR_D5_ind_to_stock_leader_mapping"}, 4),
            "w1a_dna_rationale": "Within ignited SW3/SW2, targets 50-300Yi active-army mid-caps at 40-80th momentum pct rather than illiquid micro-caps or mega-cap anchors.",
        },
        {
            "domain_id": "S2_D08",
            "name": "Tech_Crash_Defensive_Pharma_Consumer_Switch",
            "cn_name": "科技暴跌期切医药消费防守门控与超跌反切科技",
            "planned_w2_factors": 100,
            "core_signal_anchors": _pick(s2_80, {"S2_D6_tech_crash_defensive_switch"}, 8),
            "w1a_dna_rationale": "Switches to Pharma/Consumer strictly on EARLY tech breakdown (tmt_pre60>3%, tmt_pre10<-3.5%, pma20<0.50); reverses back to Tech once tmt_pre20<=-8%.",
        },
        {
            "domain_id": "S2_D09",
            "name": "Rotation_Microstructure_Entry_And_SectorStop",
            "cn_name": "轮动微观买点（禁追一字板/MA5缩量回踩）与板块破位快砍/宽锁盈",
            "planned_w2_factors": 110,
            "core_signal_anchors": _pick(s2_80, {"S2_D7_rotation_micro_and_exit"}, 8),
            "w1a_dna_rationale": "Prevents top-ticking one-word limits and cuts quickly when sector pct_above_ma20 collapses or Lhasa retail share spikes.",
        },
        {
            "domain_id": "S2_D10",
            "name": "Anti_LagOldKing_Veto_And_Nonlinear_Resonance",
            "cn_name": "滞后财报旧王排雷（防22-24光伏锂矿死胡同）与四柱非线性共振",
            "planned_w2_factors": 120,
            "core_signal_anchors": _pick(s2_80, {"S2_D8_nonlinear_resonances_s2"}, 8) + ["anti_lagged_yoy_declining_ma20_veto", "ind_rep_p95_escape_veto"],
            "w1a_dna_rationale": "Explicitly vetoes sectors with high trailing YoY growth but negative pct_above_ma20_chg / fading inst_lead (curing IB3's 2022-2024 PV/Lithium trap).",
        },
    ]
    return {
        "total_domains": len(domains),
        "total_planned_w2_factors": sum(d["planned_w2_factors"] for d in domains),
        "source_blueprints_absorbed": {
            "s2_rotation_hypotheses_80": s2_80["total_factors"],
            "concept_product_factors_60": cp_60["total_factors"],
            "industry_report_factors_60": ir_60["total_factors"],
        },
        "domains": domains,
    }


def main():
    t0 = time.time()
    print("[S2-W1A Step2] Loading s2_sw2_sw3_daily_pit_2016_2026.parquet & W2B_MMAP core...", flush=True)
    pit_cols = [
        "trade_date", "layer", "ind_name", "parent_sw1", "parent_sw2",
        "n_stocks_all", "n_stocks_amt20_ge2y", "ind_total_mv_yi", "ew_ret_5d", "ew_ret_20d",
        "ex_top3_ew_ret_5d", "ex_top3_ew_ret_20d", "ex_top3_ew_ret_60d", "ex3_minus_cap_20d",
        "ind_amt_share", "ind_amt_share_surge_5v60", "ind_amt_surge_20v60", "ind_amt_share_z60",
        "pct_above_ma20", "pct_above_ma60", "pct_above_ma20_chg5d", "desoe_strength_5d", "desoe_strength_20d", "desoe_strength_rank",
        "cs_rank_amt_share_5v60",
        "flash_share_60d", "flash_share_120d", "overnight_share",
        "inst_ind_lead_z_3layer", "inst_lead_minus_retail_lag_3layer", "early_inst_golden_flag",
        "flash_x_ir_resonance", "mainline_20d_z120", "retail_lag_z", "retail_lag_pct_rank", "broker_first_cov_share",
        "ind_rep_z_20v120", "ind_rep_first_cov_share_20d", "ind_rep_broker_cnt_20d", "ind_rep_share_30d_pct250",
        "ind_rep_crowding_p95_flag", "ind_rep_crowding_escape_alarm",
        "reg_text_regime", "reg_heat_hhi_20d", "reg_top3_20v120_jaccard_5d", "reg_leader_turnover_20d", "reg_top1_20v120_streak",
        "mkt_tmt_ex3_ret10d", "mkt_tmt_ex3_ret20d", "mkt_tmt_ex3_ret60d", "mkt_tmt_pct_ma20",
    ]
    pit = pd.read_parquet(
        OUT_DIR / "s2_sw2_sw3_daily_pit_2016_2026.parquet",
        columns=pit_cols,
        filters=[("trade_date", ">=", "2021-10-01")],
    ).reset_index(drop=True)
    pit_dates = sorted(pit["trade_date"].unique().tolist())
    d2i_pit = {d: i for i, d in enumerate(pit_dates)}
    pit_lookup = {
        (str(d), str(l), str(n)): i
        for i, (d, l, n) in enumerate(zip(pit["trade_date"], pit["layer"], pit["ind_name"]))
    }

    core = _load_realizable_stock_core()
    print(f"[Loaded] pit={pit.shape}, core T={core['T']}x{core['N']} | RSS={rss_mb()} MB", flush=True)

    print("[Part 1] Running 60-Month Anatomy & 10-Year Oracle Ceilings...", flush=True)
    monthly_60, yearly_oracle = analyze_60_months(core, pit, pit_lookup, d2i_pit, pit_dates)

    print("[Part 2] Running 10 Landmark Type A Forensic Dissection...", flush=True)
    landmarks_10 = analyze_10_landmarks(core, pit, pit_lookup, d2i_pit, pit_dates)

    print("[Part 3] Running Type A vs Type B1 Discriminators & Tech-Crash Defensive Switch...", flush=True)
    disc_res, def_res = analyze_type_a_vs_type_b1_and_tech_defense(core, pit)

    print("[Part 4] Running 2022-2024 Old IB3 PV/Lithium Trap Postmortem...", flush=True)
    ib3_pm = analyze_ib3_pv_lithium_postmortem(core, pit)

    print("[Part 5] Evaluating Causal Baseline vs Oracle & Building 10-Domain Blueprint...", flush=True)
    causal_base = evaluate_causal_baseline_vs_oracle(core, pit)
    blueprint_10 = build_10_domain_blueprint()

    # Live 2026-11-26 radar (top 10 SW2 & top 10 SW3 by 3-layer inst lead + De-SOE strength)
    lat_dt = str(core["dates"][-1])
    lat_sw2 = pit[(pit["trade_date"] == lat_dt) & (pit["layer"] == "SW2") & (pit["n_stocks_amt20_ge2y"] >= 2)].copy()
    lat_sw2["radar_sc"] = (
        0.40 * lat_sw2["desoe_strength_rank"].fillna(0.5)
        + 0.35 * (lat_sw2["inst_ind_lead_z_3layer"].fillna(0.0).clip(-3, 3) / 6.0 + 0.5)
        + 0.25 * (lat_sw2["inst_lead_minus_retail_lag_3layer"].fillna(0.0).clip(-3, 3) / 6.0 + 0.5)
    )
    lat_sw2_top10 = lat_sw2.sort_values("radar_sc", ascending=False).head(10)[
        ["ind_name", "parent_sw1", "n_stocks_amt20_ge2y", "ex_top3_ew_ret_20d", "pct_above_ma20", "desoe_strength_rank", "inst_ind_lead_z_3layer", "inst_lead_minus_retail_lag_3layer", "early_inst_golden_flag", "ind_rep_crowding_escape_alarm"]
    ].to_dict(orient="records")

    lat_sw3 = pit[(pit["trade_date"] == lat_dt) & (pit["layer"] == "SW3") & (pit["n_stocks_amt20_ge2y"] >= 2)].copy()
    lat_sw3["radar_sc"] = (
        0.40 * lat_sw3["desoe_strength_rank"].fillna(0.5)
        + 0.35 * (lat_sw3["inst_ind_lead_z_3layer"].fillna(0.0).clip(-3, 3) / 6.0 + 0.5)
        + 0.25 * (lat_sw3["inst_lead_minus_retail_lag_3layer"].fillna(0.0).clip(-3, 3) / 6.0 + 0.5)
    )
    lat_sw3_top10 = lat_sw3.sort_values("radar_sc", ascending=False).head(10)[
        ["ind_name", "parent_sw2", "n_stocks_amt20_ge2y", "ex_top3_ew_ret_20d", "pct_above_ma20", "desoe_strength_rank", "inst_ind_lead_z_3layer", "early_inst_golden_flag"]
    ].to_dict(orient="records")

    payload = {
        "meta": {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S CST"),
            "window_60m": ["2021-12", "2026-11"],
            "n_months": len(monthly_60),
            "oracle_constraints": "amt20 >= 2.0 Yi RMB, buyable_T1==True, tradable_T==True, T+1 adj_open entry, net of 30bps RT cost",
            "peak_rss_mb": rss_mb(),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "yearly_oracle_ceilings": yearly_oracle,
        "causal_baseline_benchmark": causal_base,
        "type_a_10_landmarks": landmarks_10,
        "type_a_vs_type_b1_discriminators": disc_res,
        "tech_crash_defensive_switch": def_res,
        "ib3_2022_2024_pv_lithium_postmortem": ib3_pm,
        "live_radar_20261126": {"date": lat_dt, "top10_sw2": lat_sw2_top10, "top10_sw3": lat_sw3_top10},
        "ten_factor_domains_blueprint": blueprint_10,
        "monthly_60m_table": monthly_60,
    }

    def _sanitize(obj):
        if isinstance(obj, dict):
            return {k: _sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_sanitize(v) for v in obj]
        if isinstance(obj, (np.floating, float)):
            return None if not np.isfinite(obj) else round(float(obj), 4)
        if isinstance(obj, np.integer):
            return int(obj)
        return obj

    out_json = OUT_DIR / "s2_60m_mainline_dna.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(_sanitize(payload), f, ensure_ascii=False, indent=2, allow_nan=False)

    print(
        f"[S2-W1A Step2 DONE] 60m={len(monthly_60)}, landmarks={len(landmarks_10)}, "
        f"RSS={rss_mb()} MB, elapsed={time.time()-t0:.1f}s -> {out_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
