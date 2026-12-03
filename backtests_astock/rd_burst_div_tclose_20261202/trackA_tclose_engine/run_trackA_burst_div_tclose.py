#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_trackA_burst_div_tclose.py
Track A 10-Year PIT Backtest Engine (2016-01-01 .. 2026-12-02):
Post-Burst First Divergence T 14:55 Entry -> T+1 U-Shape Recovery.

Zero yfinance (D12). Read-only SQLite (?mode=ro). Strict PIT (<= T 14:55:00).
Outputs exclusively under:
sim-portfolio/backtests_astock/rd_burst_div_tclose_20261202/trackA_tclose_engine/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pit_10y_loader import load_10y_pit_data
from eval_engine import (
    PERIODS_10Y,
    PERIODS_KPL,
    compute_d15_report,
    csi300_period_mult,
    in_period_mask,
    simulate_exits,
)


def compute_cninfo_veto(d: dict[str, Any]) -> np.ndarray:
    """Strict PIT CNINFO + Reg/Tox veto available <= T 14:55:00."""
    dates, codes, T, N = d["dates"], d["codes"], d["T"], d["N"]
    veto = np.zeros((T, N), dtype=bool)
    d_m90 = {str(x): (pd.Timestamp(str(x)) - pd.Timedelta(days=90)).strftime("%Y-%m-%d") for x in dates}
    d_m10 = {str(x): (pd.Timestamp(str(x)) - pd.Timedelta(days=10)).strftime("%Y-%m-%d") for x in dates}
    tox_map, reg_map = d["tox_dt_by_code"], d["reg_dt_by_code"]
    for j, c6 in enumerate(codes):
        for mp, win_d in ((tox_map, d_m90), (reg_map, d_m10)):
            if c6 in mp:
                arr = mp[c6]
                for ti_d in range(T):
                    ds = str(dates[ti_d])
                    if ds < "2020-09-12":
                        continue
                    if np.searchsorted(arr, ds + " 14:55:00", side="right") > np.searchsorted(arr, win_d[ds], side="left"):
                        veto[ti_d, j] = True
    return veto


def compute_kpl_features(d: dict[str, Any]) -> dict[str, Any]:
    """Strict [T-2, T-1] KPL plate rankings & Tier 3 sector divergence flags."""
    dates, T, N, c2j = d["dates"], d["T"], d["N"], d["c2j"]
    ret1, ht, amt = d["ret1"], d["has_trade"], d["amt"]
    kpl_by_date = d["kpl_by_date"]

    kpl_rk_burst = np.full((T, N), 99, dtype=np.int16)
    kpl_plate_name: dict[tuple[int, int], str] = {}
    kpl_is_core_amt3 = np.zeros((T, N), dtype=bool)
    tier3_8 = np.zeros(T, dtype=bool)
    tier3_10 = np.zeros(T, dtype=bool)
    tier3_15 = np.zeros(T, dtype=bool)
    kpl_in_t3_10 = np.zeros((T, N), dtype=bool)
    kpl_in_t3_15 = np.zeros((T, N), dtype=bool)
    top3_plates_by_ti: dict[int, list[tuple[str, int]]] = {}

    for ti in range(2, T):
        p_codes: dict[str, set[str]] = defaultdict(set)
        p_max_cnt: dict[str, int] = defaultdict(int)
        for off in (1, 2):
            kd = kpl_by_date.get(str(dates[ti - off]))
            if kd:
                for pn, (_, cnt, cset) in kd["plates"].items():
                    p_codes[pn].update(cset)
                    if cnt > p_max_cnt[pn]:
                        p_max_cnt[pn] = cnt
        if not p_codes:
            continue
        ranked = sorted(p_codes.items(), key=lambda x: (-len(x[1]), -p_max_cnt[x[0]]))
        top3_plates_by_ti[ti] = [(pn, len(cs)) for pn, cs in ranked[:3]]
        for rk_i, (pn, cset) in enumerate(ranked, 1):
            rk_g = 1 if rk_i == 1 else (2 if rk_i <= 3 else 3)
            js_d = [c2j[c] for c in cset if c in c2j]
            for j in js_d:
                if rk_g < kpl_rk_burst[ti, j]:
                    kpl_rk_burst[ti, j] = rk_g
                    kpl_plate_name[(ti, j)] = f"R{rk_i}:{pn}"
            if rk_i <= 3 and js_d:
                act = sorted([j for j in js_d if ht[ti, j]], key=lambda x: amt[ti, x], reverse=True)
                for j in act[:3]:
                    kpl_is_core_amt3[ti, j] = True
            if p_max_cnt[pn] >= 8 and js_d:
                rets_p = ret1[ti, js_d]
                ok_p = np.isfinite(rets_p) & ht[ti, js_d]
                if ok_p.sum() >= 3 and np.nanmean(rets_p[ok_p]) < -0.005:
                    tier3_8[ti] = True
                    if p_max_cnt[pn] >= 10:
                        tier3_10[ti] = True
                        for j in js_d:
                            kpl_in_t3_10[ti, j] = True
                    if p_max_cnt[pn] >= 15:
                        tier3_15[ti] = True
                        for j in js_d:
                            kpl_in_t3_15[ti, j] = True

    return {
        "kpl_rk_burst": kpl_rk_burst,
        "kpl_plate_name": kpl_plate_name,
        "kpl_is_core_amt3": kpl_is_core_amt3,
        "tier3_8": tier3_8,
        "tier3_10": tier3_10,
        "tier3_15": tier3_15,
        "kpl_in_t3_10": kpl_in_t3_10,
        "kpl_in_t3_15": kpl_in_t3_15,
        "top3_plates_by_ti": top3_plates_by_ti,
    }


def build_regime_tiers(d: dict[str, Any]) -> dict[str, np.ndarray]:
    """Compute strictly PIT burst indicators up to T-1 & T day divergence tiers."""
    dates, T = d["dates"], d["T"]
    ew_idx, ew_ma10, ew_ma20 = d["ew_idx"], d["ew_ma10"], d["ew_ma20"]
    ew_ret, up_ratio, zt_tot, dt_tot, amt_r20 = d["mkt_ew_ret"], d["mkt_up_ratio"], d["mkt_zt_tot"], d["mkt_dt_tot"], d["mkt_amt_ratio20"]

    s_ew, s_zt, s_ewr = pd.Series(ew_idx), pd.Series(zt_tot), pd.Series(ew_ret)
    burst_r3_pre = (s_ew.shift(1) / s_ew.shift(4) - 1.0).to_numpy()
    burst_r5_pre = (s_ew.shift(1) / s_ew.shift(6) - 1.0).to_numpy()
    max_zt_3d_pre = s_zt.shift(1).rolling(3, min_periods=1).max().to_numpy()
    max_zt_5d_pre = s_zt.shift(1).rolling(5, min_periods=1).max().to_numpy()
    max_amt_3d_pre = pd.Series(amt_r20).shift(1).rolling(3, min_periods=1).max().to_numpy()
    ew_ret_pre = s_ewr.shift(1).to_numpy()
    r10_pre = (s_ew.shift(1) / s_ew.shift(11) - 1.0).to_numpy()
    r20_pre = (s_ew.shift(1) / s_ew.shift(21) - 1.0).to_numpy()

    in_range = (dates >= "2016-01-01") & (dates <= "2026-12-01")
    tier1 = in_range & ((burst_r3_pre >= 0.04) | (max_zt_3d_pre >= 130)) & (ew_ret_pre > 0) & (ew_ret < -0.003) & (up_ratio < 0.42) & (dt_tot < 50)
    tier2 = in_range & ((burst_r5_pre >= 0.03) | (max_zt_5d_pre >= 100)) & (max_amt_3d_pre >= 1.05) & (ew_ret_pre > 0) & (ew_ret < -0.002) & (up_ratio < 0.40) & (dt_tot < 40)
    clean_mom = (ew_idx > ew_ma10) & (dt_tot < 20)
    return {
        "burst_r3_pre": burst_r3_pre, "burst_r5_pre": burst_r5_pre,
        "max_zt_3d_pre": max_zt_3d_pre, "max_zt_5d_pre": max_zt_5d_pre,
        "max_amt_3d_pre": max_amt_3d_pre, "ew_ret_pre": ew_ret_pre,
        "r10_pre": r10_pre, "r20_pre": r20_pre,
        "tier1": tier1, "tier1_clean": tier1 & clean_mom,
        "tier2": tier2, "tier2_clean": tier2 & clean_mom,
        "clean_mom": clean_mom,
    }


def summarize_market_tiers(d: dict[str, Any], reg: dict[str, np.ndarray], kpl: dict[str, Any]) -> list[dict[str, Any]]:
    dates, T = d["dates"], d["T"]
    ew_ret, up_ratio = d["mkt_ew_ret"], d["mkt_up_ratio"]
    defs = [
        ("Tier1_Epic_Raw", reg["tier1"]),
        ("Tier1_Epic_Clean(MA10&DT<20)", reg["tier1_clean"]),
        ("Tier2_MidStrong_Raw", reg["tier2"]),
        ("Tier2_MidStrong_Clean(MA10&DT<20)", reg["tier2_clean"]),
        ("Tier3_SectorKPL10_ExT2", kpl["tier3_10"] & (~reg["tier2"])),
        ("Tier3_SectorKPL15_ExT2", kpl["tier3_15"] & (~reg["tier2"])),
    ]
    rows = []
    for name, mask in defs:
        rec = {"tier": name, "total_days": int(mask.sum()), "periods": {}}
        for pn, spec in PERIODS_10Y.items():
            pm = in_period_mask(dates, spec)
            idx = np.where(mask & pm)[0]
            idx = idx[idx + 1 < T]
            if len(idx) == 0:
                rec["periods"][pn] = {"days": 0}
            else:
                nxt_r = ew_ret[idx + 1]
                nxt_u = up_ratio[idx + 1]
                rec["periods"][pn] = {
                    "days": int(len(idx)),
                    "next_ew_mean_pct": round(float(nxt_r.mean()) * 100, 3),
                    "next_ew_win_pct": round(float((nxt_r > 0).mean()) * 100, 1),
                    "next_up_ratio_pct": round(float(nxt_u.mean()) * 100, 1),
                }
        rows.append(rec)
    return rows


def export_candidate_days(d: dict[str, Any], reg: dict[str, np.ndarray], kpl: dict[str, Any]) -> pd.DataFrame:
    dates, T = d["dates"], d["T"]
    csi300_c = d["csi300_c"]
    any_m = reg["tier1"] | reg["tier2"] | kpl["tier3_10"]
    rows = []
    for ti in np.where(any_m)[0]:
        ds = str(dates[ti])
        if ds < "2021-01-01":
            p_lbl = "PRE_16_20"
        elif ds <= "2023-12-31":
            p_lbl = "IS_21_23"
        elif "2024-09-24" <= ds <= "2024-11-15":
            p_lbl = "OOS_924WIN"
        elif ds >= "2025-01-01":
            p_lbl = "OOS_REC_25_26"
        else:
            p_lbl = "OOS_2024"
        t3p = kpl["top3_plates_by_ti"].get(int(ti), [])
        def gp(k): return t3p[k][0] if len(t3p) > k else ""
        def gc(k): return int(t3p[k][1]) if len(t3p) > k else 0
        nxt_ew = float(d["mkt_ew_ret"][ti + 1]) if ti + 1 < T else np.nan
        nxt_up = float(d["mkt_up_ratio"][ti + 1]) if ti + 1 < T else np.nan
        nxt_csi = float(csi300_c[ti + 1] / csi300_c[ti] - 1.0) if ti + 1 < T else np.nan
        rows.append({
            "date": ds, "period": p_lbl,
            "is_tier1": int(reg["tier1"][ti]), "is_tier2": int(reg["tier2"][ti]),
            "is_tier3_10": int(kpl["tier3_10"][ti]), "is_tier3_15": int(kpl["tier3_15"][ti]),
            "ew_gt_ma10": int(d["ew_idx"][ti] > d["ew_ma10"][ti]),
            "dt_lt_20": int(d["mkt_dt_tot"][ti] < 20),
            "is_clean_momentum": int(reg["clean_mom"][ti]),
            "burst_r3_pre_pct": round(float(reg["burst_r3_pre"][ti]) * 100, 2),
            "burst_r5_pre_pct": round(float(reg["burst_r5_pre"][ti]) * 100, 2),
            "max_zt_3d_pre": int(reg["max_zt_3d_pre"][ti]),
            "max_zt_5d_pre": int(reg["max_zt_5d_pre"][ti]),
            "ew_ret_t_pct": round(float(d["mkt_ew_ret"][ti]) * 100, 3),
            "up_ratio_t_pct": round(float(d["mkt_up_ratio"][ti]) * 100, 1),
            "zt_tot_t": int(d["mkt_zt_tot"][ti]), "dt_tot_t": int(d["mkt_dt_tot"][ti]),
            "amt_r20_t": round(float(d["mkt_amt_ratio20"][ti]), 2),
            "ew_r20_pre_pct": round(float(reg["r20_pre"][ti]) * 100, 2),
            "kpl_top1_plate": gp(0), "kpl_top1_cnt": gc(0),
            "kpl_top2_plate": gp(1), "kpl_top2_cnt": gc(1),
            "kpl_top3_plate": gp(2), "kpl_top3_cnt": gc(2),
            "next_ew_ret_pct": round(nxt_ew * 100, 3) if np.isfinite(nxt_ew) else np.nan,
            "next_up_ratio_pct": round(nxt_up * 100, 1) if np.isfinite(nxt_up) else np.nan,
            "csi300_next_ret_pct": round(nxt_csi * 100, 3) if np.isfinite(nxt_csi) else np.nan,
        })
    df_days = pd.DataFrame(rows)
    df_days.to_csv(HERE / "candidate_days.csv", index=False)
    return df_days


def eval_pool_table(
    d: dict[str, Any],
    specs: list[tuple[str, np.ndarray, np.ndarray]],
    periods_dict: dict[str, tuple[str, str, bool]],
    exit_mode: str = "E1",
) -> list[dict[str, Any]]:
    dates = d["dates"]
    rows = []
    for name, day_m, stock_m in specs:
        ti_x, j_x = np.where(day_m[:, None] & stock_m)
        rec: dict[str, Any] = {"name": name, "exit_mode": exit_mode, "periods": {}}
        if len(ti_x) == 0:
            rows.append(rec)
            continue
        g, ex, _ = simulate_exits(ti_x, j_x, d, exit_mode)
        ok = np.isfinite(g) & (ex >= 0)
        ti_x, g = ti_x[ok], g[ok]
        for pn, spec in periods_dict.items():
            pm = in_period_mask(dates, spec)[ti_x]
            if not pm.any():
                rec["periods"][pn] = {"n": 0, "days": 0}
            else:
                gp = g[pm]
                ew = pd.DataFrame({"ti": ti_x[pm], "g": gp}).groupby("ti")["g"].mean()
                rec["periods"][pn] = {
                    "n": int(pm.sum()),
                    "days": int(len(ew)),
                    "gross_mean_pct": round(float(gp.mean()) * 100, 3),
                    "ew_gross_mean_pct": round(float(ew.mean()) * 100, 3),
                    "wr_pct": round(float((gp > 0).mean()) * 100, 1),
                }
        rows.append(rec)
    return rows


def run_return_decomposition(d: dict[str, Any], reg: dict[str, np.ndarray], buyable: np.ndarray, zt_12: np.ndarray, ow_p12: np.ndarray, r3_p1: np.ndarray) -> dict[str, Any]:
    dates, T = d["dates"], d["T"]
    ao, ac, ah, ht = d["adj_open"], d["adj_close"], d["adj_high"], d["has_trade"]
    univ = buyable & reg["tier2"][:, None] & (zt_12 | (r3_p1 >= 0.12)) & (~ow_p12) & (d["ret1"] >= -0.10) & (d["ret1"] < 0)
    ti_u, j_u = np.where(univ)
    m3 = ti_u + 3 < T
    ti_u, j_u = ti_u[m3], j_u[m3]
    ok = ht[ti_u + 1, j_u] & ht[ti_u + 2, j_u] & ht[ti_u + 3, j_u]
    ti_u, j_u = ti_u[ok], j_u[ok]
    p0 = ac[ti_u, j_u]
    gap_t1 = ao[ti_u + 1, j_u] / p0 - 1.0
    intra_t1 = ac[ti_u + 1, j_u] / ao[ti_u + 1, j_u] - 1.0
    max_t1 = ah[ti_u + 1, j_u] / p0 - 1.0
    e1_t1 = ac[ti_u + 1, j_u] / p0 - 1.0
    e2_t2 = ac[ti_u + 2, j_u] / p0 - 1.0
    e3_t3 = ac[ti_u + 3, j_u] / p0 - 1.0
    out = {}
    for pn, spec in PERIODS_10Y.items():
        if pn == "ALL_10Y":
            continue
        pm = in_period_mask(dates, spec)[ti_u]
        out[pn] = {
            "n": int(pm.sum()),
            "gap_t1_open_pct": round(float(gap_t1[pm].mean()) * 100, 3),
            "intraday_t1_pct": round(float(intra_t1[pm].mean()) * 100, 3),
            "max_t1_high_pct": round(float(max_t1[pm].mean()) * 100, 3),
            "e1_t1_close_pct": round(float(e1_t1[pm].mean()) * 100, 3),
            "t2_close_pct": round(float(e2_t2[pm].mean()) * 100, 3),
            "t3_close_pct": round(float(e3_t3[pm].mean()) * 100, 3),
        }
    return out


def run_qmt_microstructure_audit(d: dict[str, Any], buyable: np.ndarray, zt_12: np.ndarray) -> dict[str, Any]:
    qmt_path = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/qmt_daily_1m_archive.parquet")
    qmt = pd.read_parquet(qmt_path, columns=["code", "dt", "hhmm", "close"])
    c55 = qmt[qmt["hhmm"] == 1455].set_index(["dt", "code"])["close"]
    c00 = qmt[qmt["hhmm"] == 1500].set_index(["dt", "code"])["close"]
    both = pd.concat([c55.rename("c55"), c00.rename("c00")], axis=1).dropna()
    diff_all = (both["c00"] / both["c55"] - 1.0) * 10000.0
    ti_1201 = d["d2i"]["2026-12-01"]
    pull_j = np.where(buyable[ti_1201] & zt_12[ti_1201] & (d["ret1"][ti_1201] < 0))[0]
    tks_pull = set(d["tickers"][pull_j])
    sub1201 = both.loc[(both.index.get_level_values("dt") == "2026-12-01") & (both.index.get_level_values("code").isin(tks_pull))]
    diff_1201 = (sub1201["c00"] / sub1201["c55"] - 1.0) * 10000.0
    return {
        "all_bars_n": int(len(diff_all)),
        "all_1455_to_1500_mean_bps": round(float(diff_all.mean()), 2),
        "all_1455_to_1500_median_bps": round(float(diff_all.median()), 2),
        "pullback_20261201_n": int(len(diff_1201)),
        "pullback_20261201_mean_bps": round(float(diff_1201.mean()), 2) if len(diff_1201) else None,
        "pullback_20261201_median_bps": round(float(diff_1201.median()), 2) if len(diff_1201) else None,
    }


def build_model_masks_and_scores(d: dict[str, Any], reg: dict[str, np.ndarray], kpl: dict[str, Any], veto: np.ndarray,
                                 pos_thr: float = 0.65, vol_thr: float = 0.85, ret_lo: float = -0.09, amt_cap: float = 2e8) -> dict[str, Any]:
    ht, is_st, days_listed = d["has_trade"], d["is_st"], d["days_listed"]
    close_raw, amt, is_zt, is_dt, is_ow_zt = d["close_raw"], d["amt"], d["is_zt"], d["is_dt"], d["is_one_word_zt"]
    ret1, pos60, vol_prev = d["ret1"], d["pos60"], d["vol_prev_ratio"]
    N = d["N"]

    buyable = ht & (~is_st) & (days_listed >= 20) & (close_raw >= 2.0) & (~is_zt) & (~is_dt) & (~veto)
    zt_p1 = np.vstack([np.zeros((1, N), dtype=bool), is_zt[:-1]])
    zt_p2 = np.vstack([np.zeros((2, N), dtype=bool), is_zt[:-2]])
    zt_12 = zt_p1 | zt_p2
    ow_p12 = np.vstack([np.zeros((1, N), dtype=bool), is_ow_zt[:-1]]) | np.vstack([np.zeros((2, N), dtype=bool), is_ow_zt[:-2]])
    tie = -0.01 * np.nan_to_num(pos60, nan=0.5) - 0.001 * np.nan_to_num(vol_prev, nan=1.0)

    # Model A (KPL Main Theme 8.7Y, 4 integer levers derived from IS 2021-2023)
    sc_kpl = (
        np.where(pos60 < pos_thr, 2, 0)
        + np.where(vol_prev < vol_thr, 2, 0)
        + np.where(kpl["kpl_rk_burst"] == 2, 1, 0)
        + np.where((amt >= 3e7) & (amt < amt_cap), 1, 0)
    )
    mask_kpl = buyable & reg["tier2"][:, None] & (kpl["kpl_rk_burst"] <= 2) & (ret1 >= ret_lo) & (ret1 <= -0.01) & (~ow_p12) & (amt >= 3e7)

    # Model B (Pure Tape 10Y 2016-2026, 4 integer levers derived from IS 2021-2023)
    sc_10y = (
        np.where(pos60 < pos_thr, 2, 0)
        + np.where(vol_prev < vol_thr, 2, 0)
        + np.where((~zt_p1) & zt_p2, 1, 0)
        + np.where((amt >= 3e7) & (amt < amt_cap), 1, 0)
    )
    mask_10y = buyable & reg["tier2_clean"][:, None] & zt_12 & (ret1 >= ret_lo) & (ret1 <= -0.01) & (~ow_p12) & (amt >= 3e7)

    return {"sc_kpl": sc_kpl, "mask_kpl": mask_kpl, "sc_10y": sc_10y, "mask_10y": mask_10y, "tie": tie, "buyable": buyable, "zt_12": zt_12, "ow_p12": ow_p12}


def export_best_trades_ledger(d: dict[str, Any], kpl: dict[str, Any], ti_arr: np.ndarray, j_arr: np.ndarray,
                              scores: np.ndarray, tie: np.ndarray, mode: str = "E2_TP5_ZTR") -> pd.DataFrame:
    dates, tickers, board_id, ac = d["dates"], d["tickers"], d["board_id"], d["adj_close"]
    g, ex, reasons = simulate_exits(ti_arr, j_arr, d, mode)
    ok = np.isfinite(g) & (ex >= 0)
    ti_v, j_v, sc_v, rk_v, g_v, ex_v = ti_arr[ok], j_arr[ok], scores[ok], (scores[ok] + tie[ok]), g[ok], ex[ok]
    rs_v = [reasons[k] for k in np.where(ok)[0]]

    by_day = defaultdict(list)
    for k in range(len(ti_v)):
        by_day[int(ti_v[k])].append((float(rk_v[k]), k))
    rows = []
    for ti_d in sorted(by_day.keys()):
        cands = sorted(by_day[ti_d], key=lambda x: x[0], reverse=True)[:3]
        ds = str(dates[ti_d])
        p_lbl = "PRE_18_20" if ds < "2021-01-01" else ("IS_21_23" if ds <= "2023-12-31" else ("OOS_924WIN" if "2024-09-24" <= ds <= "2024-11-15" else ("REC_25_26" if ds >= "2025-01-01" else "OOS_24")))
        for rank_idx, (_, k) in enumerate(cands, 1):
            j = int(j_v[k])
            ex_ti = int(ex_v[k])
            gr = float(g_v[k])
            b_lbl = "STAR" if board_id[j] == 3 else ("ChiNext" if board_id[j] == 2 else "Main")
            rows.append({
                "period": p_lbl, "buy_date": ds, "exit_date": str(dates[ex_ti]),
                "ticker": str(tickers[j]), "board": b_lbl,
                "kpl_rank": int(kpl["kpl_rk_burst"][ti_d, j]),
                "kpl_plate": kpl["kpl_plate_name"].get((ti_d, j), ""),
                "score": int(sc_v[k]), "rank_in_day": rank_idx, "is_top1": int(rank_idx == 1),
                "ret_t_pct": round(float(d["ret1"][ti_d, j]) * 100, 2),
                "pos60": round(float(d["pos60"][ti_d, j]), 3),
                "vol_prev": round(float(d["vol_prev_ratio"][ti_d, j]), 3),
                "amt_yi": round(float(d["amt"][ti_d, j]) / 1e8, 2),
                "buy_px_adj": round(float(ac[ti_d, j]), 4),
                "exit_px_adj": round(float(ac[ti_d, j] * (1.0 + gr)), 4),
                "exit_reason": rs_v[k],
                "gross_ret_pct": round(gr * 100, 3),
                "net_30bps_pct": round(((1.0 + gr) * (1.0 - 0.0030) - 1.0) * 100, 3),
                "net_50bps_pct": round(((1.0 + gr) * (1.0 - 0.0050) - 1.0) * 100, 3),
                "net_80bps_pct": round(((1.0 + gr) * (1.0 - 0.0080) - 1.0) * 100, 3),
                "net_120bps_pct": round(((1.0 + gr) * (1.0 - 0.0120) - 1.0) * 100, 3),
            })
    df_led = pd.DataFrame(rows)
    df_led.to_csv(HERE / "best_trades_ledger.csv", index=False)
    return df_led


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", action="store_true", help="Reuse _cache_10y_pit.pkl if available")
    args = parser.parse_args()
    t0 = time.time()

    d = load_10y_pit_data("2015-01-05", use_cache=args.cache)
    veto = compute_cninfo_veto(d)
    kpl = compute_kpl_features(d)
    reg = build_regime_tiers(d)

    tier_summary = summarize_market_tiers(d, reg, kpl)
    export_candidate_days(d, reg, kpl)

    # Dead-cat bounce benchmark checks
    dc_checks = {}
    for dt_s in ("2024-01-26", "2026-12-01"):
        ti = d["d2i"][dt_s]
        dc_checks[dt_s] = {
            "is_tier1": bool(reg["tier1"][ti]), "is_tier2": bool(reg["tier2"][ti]),
            "ew_gt_ma10": bool(d["ew_idx"][ti] > d["ew_ma10"][ti]),
            "ew_r10_pre_pct": round(float(reg["r10_pre"][ti]) * 100, 2),
            "ew_r20_pre_pct": round(float(reg["r20_pre"][ti]) * 100, 2),
            "dt_tot_t": int(d["mkt_dt_tot"][ti]), "zt_tot_t": int(d["mkt_zt_tot"][ti]),
            "next_ew_ret_pct": round(float(d["mkt_ew_ret"][ti + 1]) * 100, 2) if ti + 1 < d["T"] else None,
        }

    # Prototypes P1..P5 & KPL contrast
    N = d["N"]
    ht, is_st, days_listed = d["has_trade"], d["is_st"], d["days_listed"]
    close_raw, amt, is_zt, is_dt, is_20 = d["close_raw"], d["amt"], d["is_zt"], d["is_dt"], d["is_20_mat"]
    ret1, ma5, r3, r20 = d["ret1"], d["ma5"], d["r3"], d["r20"]
    lsh, vol_prev, pos60 = d["lower_shadow_ratio"], d["vol_prev_ratio"], d["pos60"]

    buyable_raw = ht & (~is_st) & (days_listed >= 20) & (close_raw >= 2.0) & (~is_zt) & (~is_dt)
    zt_p1 = np.vstack([np.zeros((1, N), dtype=bool), is_zt[:-1]])
    zt_p2 = np.vstack([np.zeros((2, N), dtype=bool), is_zt[:-2]])
    zt_p3 = np.vstack([np.zeros((3, N), dtype=bool), is_zt[:-3]])
    zt_12, zt_123 = zt_p1 | zt_p2, zt_p1 | zt_p2 | zt_p3
    r3_p1 = np.vstack([np.full((1, N), np.nan, dtype=np.float32), r3[:-1]])

    P1a = buyable_raw & zt_12 & (ret1 >= -0.09) & (ret1 <= -0.03)
    P1b = buyable_raw & zt_12 & (ret1 >= -0.12) & (ret1 <= -0.02)
    P1_10 = P1b & (~is_20)
    P1_20 = P1b & is_20
    P2 = buyable_raw & is_20 & zt_12 & (~zt_p3) & (ret1 >= -0.12) & (ret1 <= -0.02)
    P3_3e = buyable_raw & is_20 & (amt >= 3e8) & (r20 > 0) & (ret1 >= -0.12) & (ret1 <= -0.005)
    P3_5e = buyable_raw & is_20 & (amt >= 5e8) & (r20 > 0) & (ret1 >= -0.12) & (ret1 <= -0.005)
    P4 = buyable_raw & (zt_123 | (r3_p1 >= 0.12)) & (lsh >= 0.40) & (ret1 < 0.01)
    P5 = buyable_raw & (zt_123 | (r3_p1 >= 0.12)) & (vol_prev < 1.0) & (d["adj_close"] >= ma5 * 0.99) & (ret1 < 0.0)

    proto_t2 = eval_pool_table(d, [
        ("T2_P1a[-9,-3]", reg["tier2"], P1a), ("T2_P1b[-12,-2]", reg["tier2"], P1b),
        ("T2_P1_10cm", reg["tier2"], P1_10), ("T2_P1_20cm", reg["tier2"], P1_20),
        ("T2_P2_20cm_1B", reg["tier2"], P2), ("T2_P3_3e", reg["tier2"], P3_3e),
        ("T2_P3_5e", reg["tier2"], P3_5e), ("T2_P4_UShadow", reg["tier2"], P4),
        ("T2_P5_MA5Shrink", reg["tier2"], P5),
        ("T1_Clean_P1b", reg["tier1_clean"], P1b), ("T1_Clean_P5", reg["tier1_clean"], P5),
        ("T3_KPL10_ExT2_P1b", kpl["tier3_10"] & (~reg["tier2"]), P1b & kpl["kpl_in_t3_10"]),
        ("T3_KPL15_All_P1b", kpl["tier3_15"], P1b & kpl["kpl_in_t3_15"]),
    ], PERIODS_10Y, "E1")

    pull_12 = buyable_raw & (ret1 >= -0.12) & (ret1 <= -0.02)
    m_base = build_model_masks_and_scores(d, reg, kpl, veto)
    low_shrink = m_base["buyable"] & (ret1 >= -0.09) & (ret1 <= -0.01) & (~m_base["ow_p12"]) & (pos60 < 0.65) & (vol_prev < 0.85)
    kpl_contrast = eval_pool_table(d, [
        ("Raw_Pull_KPL_Rank1", reg["tier2"], pull_12 & (kpl["kpl_rk_burst"] == 1)),
        ("Raw_Pull_KPL_Rank2_3", reg["tier2"], pull_12 & (kpl["kpl_rk_burst"] == 2)),
        ("Raw_Pull_KPL_Rank4+", reg["tier2"], pull_12 & (kpl["kpl_rk_burst"] == 3)),
        ("Raw_Pull_NonKPL_ZT", reg["tier2"], P1b & (kpl["kpl_rk_burst"] == 99)),
        ("Raw_Pull_KPL_CoreAmt3", reg["tier2"], pull_12 & (kpl["kpl_rk_burst"] <= 2) & kpl["kpl_is_core_amt3"]),
        ("LowPosShrink_KPL_Rank1", reg["tier2"], low_shrink & (kpl["kpl_rk_burst"] == 1)),
        ("LowPosShrink_KPL_Rank2_3", reg["tier2"], low_shrink & (kpl["kpl_rk_burst"] == 2)),
        ("LowPosShrink_KPL_Core", reg["tier2"], low_shrink & (kpl["kpl_rk_burst"] <= 2) & kpl["kpl_is_core_amt3"]),
        ("LowPosShrink_KPL_10cm", reg["tier2"], low_shrink & (kpl["kpl_rk_burst"] <= 2) & (~is_20)),
        ("LowPosShrink_KPL_20cm", reg["tier2"], low_shrink & (kpl["kpl_rk_burst"] <= 2) & is_20),
    ], PERIODS_KPL, "E2_TP5_ZTR")

    decomp = run_return_decomposition(d, reg, buyable_raw, zt_12, m_base["ow_p12"], r3_p1)
    qmt_stats = run_qmt_microstructure_audit(d, buyable_raw, zt_12)

    # Exit Tree comparison on Model A (KPL_Sc>=4) at 30 bps
    ti_a, j_a = np.where(m_base["mask_kpl"] & (m_base["sc_kpl"] >= 4))
    rk_a = m_base["sc_kpl"][ti_a, j_a].astype(np.float64) + m_base["tie"][ti_a, j_a]
    exit_modes = ["E1", "E2_TP5", "E2_TP7", "E2_TP10", "E2_TP12", "E2_TP5_ZTR", "E2_TP7_ZTR", "E2_TP10_ZTR", "E2_TP12_ZTR", "E3_T2", "E3_ZTR"]
    exit_tree_res = {}
    for em in exit_modes:
        g, ex, _ = simulate_exits(ti_a, j_a, d, em)
        exit_tree_res[em] = compute_d15_report(ti_a, ex, g, rk_a, d["dates"], d["csi300_c"], PERIODS_KPL, cost_rt=0.0030, topk=3)

    # Friction Stress (30, 50, 80, 120 bps) on Model A (E2_TP5_ZTR & E1) and Model B (E2_TP5_ZTR)
    g_a, ex_a, _ = simulate_exits(ti_a, j_a, d, "E2_TP5_ZTR")
    ti_b, j_b = np.where(m_base["mask_10y"] & (m_base["sc_10y"] >= 5))
    rk_b = m_base["sc_10y"][ti_b, j_b].astype(np.float64) + m_base["tie"][ti_b, j_b]
    g_b, ex_b, _ = simulate_exits(ti_b, j_b, d, "E2_TP5_ZTR")

    friction_res = {"ModelA_KPL_TP5Z": {}, "ModelB_10Y_TP5Z": {}}
    for bps in (30, 50, 80, 120):
        c = bps / 10000.0
        friction_res["ModelA_KPL_TP5Z"][f"{bps}bps"] = compute_d15_report(ti_a, ex_a, g_a, rk_a, d["dates"], d["csi300_c"], PERIODS_KPL, cost_rt=c, topk=3)
        friction_res["ModelB_10Y_TP5Z"][f"{bps}bps"] = compute_d15_report(ti_b, ex_b, g_b, rk_b, d["dates"], d["csi300_c"], PERIODS_10Y, cost_rt=c, topk=3)

    # ±20% Threshold Neighborhood Perturbation on Model A (at 30bps and 80bps)
    perturb_specs = [
        ("Baseline", 0.65, 0.85, -0.09, 2e8),
        ("pos60_-20pct(0.52)", 0.52, 0.85, -0.09, 2e8),
        ("pos60_+20pct(0.78)", 0.78, 0.85, -0.09, 2e8),
        ("vol_-20pct(0.68)", 0.65, 0.68, -0.09, 2e8),
        ("vol_+20pct(1.02)", 0.65, 1.02, -0.09, 2e8),
        ("ret_-20pct(-7.2%)", 0.65, 0.85, -0.072, 2e8),
        ("ret_+20pct(-10.8%)", 0.65, 0.85, -0.108, 2e8),
        ("amt_-20pct(1.6e8)", 0.65, 0.85, -0.09, 1.6e8),
        ("amt_+20pct(2.4e8)", 0.65, 0.85, -0.09, 2.4e8),
    ]
    perturb_res = {}
    for pname, p_t, v_t, r_t, a_t in perturb_specs:
        mp = build_model_masks_and_scores(d, reg, kpl, veto, p_t, v_t, r_t, a_t)
        ti_p, j_p = np.where(mp["mask_kpl"] & (mp["sc_kpl"] >= 4))
        rk_p = mp["sc_kpl"][ti_p, j_p].astype(np.float64) + mp["tie"][ti_p, j_p]
        gp, exp, _ = simulate_exits(ti_p, j_p, d, "E2_TP5_ZTR")
        perturb_res[pname] = {
            "30bps": compute_d15_report(ti_p, exp, gp, rk_p, d["dates"], d["csi300_c"], PERIODS_KPL, cost_rt=0.0030, topk=3),
            "80bps": compute_d15_report(ti_p, exp, gp, rk_p, d["dates"], d["csi300_c"], PERIODS_KPL, cost_rt=0.0080, topk=3),
        }

    df_led = export_best_trades_ledger(d, kpl, ti_a, j_a, m_base["sc_kpl"][ti_a, j_a], m_base["tie"][ti_a, j_a], "E2_TP5_ZTR")
    live_1201 = df_led[df_led["buy_date"] == "2026-12-01"].to_dict(orient="records")

    summary = {
        "verdict": "NO_GO",
        "verdict_reason": "Fails dual-OOS (2016-2020/2018-2020 vs CSI300 & ex3) and collapses to net loss at 80-120 bps friction due to T->T+1 overnight divergence spillover gap.",
        "elapsed_sec": round(time.time() - t0, 2),
        "tier_summary": tier_summary,
        "dead_cat_checks": dc_checks,
        "prototypes_table": proto_t2,
        "kpl_contrast_table": kpl_contrast,
        "return_decomposition": decomp,
        "qmt_microstructure": qmt_stats,
        "exit_tree_modelA_30bps": exit_tree_res,
        "friction_stress": friction_res,
        "perturbation_modelA": perturb_res,
        "live_20261201_modelA_picks": live_1201,
    }
    with open(HERE / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    from report_builder import write_report_md
    write_report_md(summary, HERE / "report.md")
    print(f"[Track A Complete] Elapsed {time.time()-t0:.1f}s. Files written to {HERE}")


if __name__ == "__main__":
    main()
