#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r7_deep_scorecard_cal_24_25h1.py — Strictly <= 2025-06-30 ONLY (ZERO VAULT!).
Tests Buwen's Quant-Era Deep-Washout + Human-Consensus Scorecard (`sc_deep_new`)
inside CAL_24_25H1 (split 24H1 / 24H2_ex924 / 25H1) AND IS (2020-2023) for Track A vs Track B.
Also adds custom `X_MONSTER_TRAIL` exit mode to test whether letting monsters fly unlocks +10% mean!
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import bisect
import json
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA = SIM / "data"
OLD500 = SIM / "backtests_astock/rd_500vec_20261203/e2_monster_500vec"
WORK_DIR = SIM / "backtests_astock/rd_human_opt_20261203/e2_human_consensus"
CACHE_DIR = WORK_DIR / "_cache"

sys.path.insert(0, str(OLD500))
from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers, eval_d15_modern, simulate_exits_batch, _defer_close, _try_tp

VAL_PARQ = DATA / "a_valuation_isst_pit_2015_2026.parquet"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"
XQ_GB_DB = DATA / "xueqiu_guba_5y_pit.db"
EARN_PARQ = DATA / "a_earnings_preannounce_pit_2015_2026.parquet"


def attach_extra_traps_and_val(df: pd.DataFrame, hub: dict[str, Any], end_cutoff: str = "2025-06-30") -> pd.DataFrame:
    if "d6_pe_pos_flag" in df.columns:
        return df
    t0 = time.time()
    d = hub["d"]
    cand_codes = set(df["code"].astype(str))
    dates_arr = df["date"].to_numpy(str)
    codes_arr = df["code"].to_numpy(str)
    n_rows = len(df)

    # 1. Strictly PIT peTTM_pit / pbMRQ_pit <= date
    val = pd.read_parquet(VAL_PARQ, columns=["date", "code", "peTTM_pit", "pbMRQ_pit"])
    val["c6"] = val["code"].astype(str).str[:6].str.zfill(6)
    val = val[val["c6"].isin(cand_codes) & (val["date"] >= "2020-07-01") & (val["date"] <= end_cutoff)]
    v_lu = {(str(r.date)[:10], r.c6): (float(r.peTTM_pit) if pd.notna(r.peTTM_pit) else np.nan, float(r.pbMRQ_pit) if pd.notna(r.pbMRQ_pit) else np.nan)
            for r in val.itertuples(index=False)}
    del val
    pe_pos = np.ones(n_rows, np.float32)
    pb_v = np.full(n_rows, 3.0, np.float32)
    for i in range(n_rows):
        tup = v_lu.get((dates_arr[i], codes_arr[i]))
        if tup is not None:
            if np.isfinite(tup[0]): pe_pos[i] = float(tup[0] > 0)
            if np.isfinite(tup[1]): pb_v[i] = float(tup[1])
    df["d6_pe_pos_flag"] = pe_pos
    df["d6_pb_mrq_pit"] = pb_v

    # 2. Earnings pre-announcement negative <= 90d (SECURITY_CODE, NOTICE_DATE, PREDICT_TYPE)
    ep = pd.read_parquet(EARN_PARQ, columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_TYPE"])
    ep["c6"] = ep["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    ep["ndt"] = ep["NOTICE_DATE"].astype(str).str[:10]
    ep = ep[ep["c6"].isin(cand_codes) & (ep["ndt"] <= end_cutoff)]
    ep_neg_m = defaultdict(list)
    for r in ep.itertuples(index=False):
        tp_s = str(r.PREDICT_TYPE or "")
        if any(k in tp_s for k in ("预亏", "首亏", "续亏", "预减", "略减")):
            ep_neg_m[r.c6].append(r.ndt)
    ep_s = {k: np.array(sorted(set(v)), dtype=str) for k, v in ep_neg_m.items()}
    s90 = (pd.to_datetime(df["date"]) - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    df["d7_earn_pre_neg_90d"] = [
        float(bisect.bisect_right(ep_s.get(codes_arr[i], []), dates_arr[i]) > bisect.bisect_left(ep_s.get(codes_arr[i], []), s90[i]))
        for i in range(n_rows)
    ]
    del ep

    # 3. Xueqiu crowd trap (>=80% daily pct rank of 3d posts & turn >= 12%)
    xq_cnt = defaultdict(int)
    con_xg = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
    for sym, dt_s in con_xg.execute("SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2020-07-01' AND created_time_str <= ?", (end_cutoff + " 15:00:00",)):
        c6 = str(sym or "")[-6:].zfill(6)
        if c6 in cand_codes and str(dt_s)[11:19] <= "15:00:00":
            xq_cnt[(c6, str(dt_s)[:10])] += 1
    con_xg.close()
    all_dts = d["dates"]; ti_a = df["ti_hub"].to_numpy(np.int32)
    xq3 = np.zeros(n_rows, np.float32)
    for i in range(n_rows):
        t_i, c6 = int(ti_a[i]), codes_arr[i]
        xq3[i] = sum(xq_cnt.get((c6, str(all_dts[u])), 0) for u in range(max(0, t_i - 2), t_i + 1))
    xq_cs = pd.Series(xq3).groupby(dates_arr).rank(pct=True, method="average").fillna(0.5).to_numpy()
    df["alt_xq_cs_3d"] = xq_cs
    df["alt_xq_crowd_trap"] = ((xq_cs >= 0.80) & (df["turn_pct_t"].to_numpy(float) >= 12.0)).astype(np.float32)
    print(f"[Extra Traps Attached] in {time.time()-t0:.1f}s")
    return df


def sim_monster_trail(sh: dict[str, Any], df_sub: pd.DataFrame, tp_cap: float = 0.28, trail_dd: float = 0.08, stall_day: int = 7, max_hold: int = 14) -> pd.DataFrame:
    """Custom causal monster-ride exit: never cut early at +8%/+15%; ride ZT/strength trailing MA5/peak close!"""
    out = df_sub.copy().reset_index(drop=True)
    T = sh["T"]; ht, ac, ah, al, ma5, is_zt, sc = sh["ht"], sh["ac"], sh["ah"], sh["al"], sh["ma5"], sh["is_zt"], sh["sellable_close"]
    rets, exs, rsns = np.full(len(out), np.nan), np.full(len(out), -1, dtype=np.int32), [""] * len(out)
    for i in range(len(out)):
        sig_ti = int(out["ti_hub"].iat[i]); buy_ti = sig_ti; j = int(out["j_hub"].iat[i])
        if buy_ti + 1 >= T: continue
        p_in = float(ac[buy_ti, j])
        if not (np.isfinite(p_in) and p_in > 0): continue
        lows_3d = al[max(0, sig_ti - 2) : sig_ti + 1, j]
        fin = lows_3d[np.isfinite(lows_3d)]
        stop_px = max(p_in * 0.90, float(np.min(fin)) if len(fin) else p_in * 0.90)
        tgt = p_in * (1.0 + tp_cap)
        max_tr = min(buy_ti + max_hold, T - 1)
        pk_c = p_in; armed_trail = False
        done = False
        for tr in range(buy_ti + 1, max_tr + 1):
            if not ht[tr, j]: continue
            hit, px_h = _try_tp(sh, tr, j, tgt)
            if hit:
                exs[i], rets[i], rsns[i] = tr, float(px_h / p_in - 1.0), f"TP{int(round(tp_cap*100))}"; done = True; break
            cv = float(ac[tr, j]); hv = float(ah[tr, j]) if np.isfinite(ah[tr, j]) else cv
            if is_zt[tr, j] and tr < T - 1:
                pk_c = max(pk_c, cv); armed_trail = True; continue
            d_h = tr - buy_ti
            m5v = float(ma5[tr, j]) if np.isfinite(ma5[tr, j]) else cv
            rsn = ""
            if cv < stop_px:
                rsn = "STOP_3DLOW"
            elif armed_trail and ((cv <= pk_c * (1.0 - trail_dd)) or (cv < m5v and cv > p_in * 1.02)):
                rsn = "MONSTER_TRAIL"
            elif (not armed_trail) and stall_day > 0 and d_h >= stall_day and cv < p_in * 1.02:
                rsn = f"STALL_{stall_day}D"
            elif tr == max_tr:
                rsn = f"MAX_{max_hold}D"
            if rsn:
                if sc[tr, j]:
                    exs[i], rets[i], rsns[i] = tr, float(cv / p_in - 1.0), rsn
                else:
                    ex_i, ex_p = _defer_close(sh, tr + 1, j, T)
                    exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), rsn + "_DEF"
                done = True; break
            if cv / p_in - 1.0 >= 0.08:
                armed_trail = True
            pk_c = max(pk_c, cv)
        if not done:
            ex_i, ex_p = _defer_close(sh, max_tr, j, T)
            exs[i], rets[i], rsns[i] = ex_i, float(ex_p / p_in - 1.0), "END"
    out["MTRAIL_ex"] = exs; out["MTRAIL_ret"] = rets; out["MTRAIL_rsn"] = rsns
    return out


def compute_sc_deep_new(df: pd.DataFrame, perturb: dict[str, float] | None = None, drop_pillar: str | None = None) -> tuple[pd.Series, pd.DataFrame]:
    """
    12-pillar Quant-Era Deep-Washout + Human-Consensus Scorecard (`sc_deep_new`, Base=42, 0..100):
    Strictly designed from IS + CAL_24_25H1 (NO VAULT!).
    Targets deep quant washouts (dd -16%..-38%, broken MA20, long enough washout w_days 7..20,
    alive shrink turnover 3.5..11.5%, low starting altitude, washout SW2 sector, healthy 20cm risk appetite,
    positive earnings / institutional base, no traps/603).
    """
    p = perturb or {}
    m_dd = p.get("dd", 1.0); m_rt = p.get("rturn", 1.0); m_vpk = p.get("vpk", 1.0)
    m_ma = p.get("ma", 1.0); m_zt20 = p.get("zt20", 1.0); m_zb = p.get("zb", 1.0)

    def ga(c: str, default: float = 0.0) -> np.ndarray:
        return pd.to_numeric(df[c], errors="coerce").fillna(default).to_numpy(float) if c in df.columns else np.full(len(df), default, float)

    dd_t = ga("dd_t", -0.15)
    dist_ma20 = ga("dist_ma20", 0.0)
    dist_ma60 = ga("d2_dist_ma60", 0.1)
    w_days = ga("w_days", 10.0)
    rturn = ga("cs_real_turn", 12.0)
    vpk = ga("vpk", 0.4)
    amp_r = ga("d2_amp_ratio", 0.7)
    r1 = ga("r1_t", 0.0)
    pk_ma250 = ga("d1_pk_vs_ma250", 1.0)
    pos180 = ga("pos180", 0.5)
    sw2dd = ga("sw2_dd120", 0.0)
    sw2r20 = ga("v33_sw2_r20", 0.0)
    intr20 = ga("v33_intra_sw2_r20", 0.5)
    ex30 = ga("ex30_t", 0.5)
    min_h10 = ga("min_hr10", 0.3)
    zt20 = ga("d8_mkt_zt20", 6.0)
    hb_rep = ga("cs_3to4_hb_repack_10d", 0.25)
    zb3 = ga("zb3", 0.30)
    zb = ga("zb", 0.30)
    mew5 = ga("mew5", 0.0)
    rd49_x = ga("rd49_x_score", 0.0)
    pe_pos = ga("d6_pe_pos_flag", 1.0)
    fund_pct = ga("d7_fund_pct_float", 0.0)
    ir90 = ga("nc_has_ir_90d", 0.0)
    old_m2y = ga("ng_old_monster_2y", 0.0)
    c603 = ga("ng_code_board_603", 0.0)
    c000 = ga("ng_code_board_000", 0.0)
    lhm = ga("d3_lhasa_proxy", 0.0)
    surf = ga("nc_lhb_day_surf", 0.0)
    epneg = ga("d7_earn_pre_neg_90d", 0.0)
    clx = ga("v33_clx_mine", 0.0)
    xqt = ga("alt_xq_crowd_trap", 0.0)

    # 1. Deep Washout Depth + Broken MA20 (Buwen Core!) [-10 .. +14]
    d1 = (
        np.where((dd_t <= -0.20 * m_dd) & (dd_t >= -0.37 / max(m_dd, 0.5)), 9.0,
                 np.where((dd_t <= -0.15 * m_dd) & (dd_t > -0.20 * m_dd), 5.0,
                          np.where(dd_t > -0.12 * m_dd, -8.0, 0.0)))
        + np.where(dist_ma20 <= -0.05 * m_ma, 5.0, np.where(dist_ma20 <= -0.01, 2.0, np.where(dist_ma20 >= 0.05, -4.0, 0.0)))
    )
    # 2. Washout Patience Window (8..19d enough panic flush, not 2-day bounce) [-5 .. +5]
    d2 = np.where((w_days >= 8.0) & (w_days <= 19.0), 5.0, np.where(w_days <= 4.0, -5.0, 0.0))
    # 3. Alive Contraction (real turn <= 10.5% & vpk <= 0.36, avoid >= 14%) [-12 .. +9]
    d3 = (
        np.where((rturn >= 3.0) & (rturn <= 10.5 * m_rt), 5.0, np.where(rturn < 3.0, 2.0, np.where(rturn >= 14.5 * m_rt, -8.0, 0.0)))
        + np.where(vpk <= 0.28 * m_vpk, 4.0, np.where(vpk <= 0.40 * m_vpk, 2.0, np.where(vpk >= 0.52 * m_vpk, -6.0, 0.0)))
    )
    # 4. Low Starting Altitude & Cooled MA60 [-9 .. +8]
    d4 = (
        np.where(dist_ma60 <= 0.10, 4.0, np.where(dist_ma60 >= 0.35, -5.0, 0.0))
        + np.where(pk_ma250 <= 0.70, 2.0, np.where(pk_ma250 >= 1.50, -4.0, 0.0))
        + np.where(pos180 <= 0.60, 2.0, 0.0)
    )
    # 5. Sector Washout Room (SW2 drawdown & relative lag) [-5 .. +6]
    d5 = np.where(sw2dd <= -0.12, 4.0, np.where(sw2dd > -0.03, -3.0, 0.0)) + np.where(intr20 <= 0.65, 2.0, np.where(intr20 > 0.88, -2.0, 0.0))
    # 6. Regulatory Headroom (30d <= 45%, avoid 10d cliff <=0.06) [-8 .. +4]
    d6 = np.where((min_h10 <= 0.06) | (ex30 >= 0.85), -8.0, np.where(ex30 <= 0.45, 4.0, 0.0))
    # 7. Intraday Wake-up Elasticity & Anti-Tail-Chase [-4 .. +4]
    d7 = np.where((amp_r >= 0.68) & (r1 <= 0.035), 4.0, np.where(amp_r < 0.48, -4.0, 0.0))
    # 8. Market Risk Appetite & High-Board Repack Tailwind [-8 .. +10]
    d8 = (
        np.where(zt20 >= 8.0 * m_zt20, 6.0, np.where(zt20 <= 3.0 * m_zt20, -5.0, 0.0))
        + np.where(hb_rep >= 0.24, 4.0, np.where(hb_rep < 0.12, -3.0, 0.0))
    )
    # 9. Market Micro-Ecology (Low 3d break-board & RD049 X small-cap dip floor) [-8 .. +8]
    d9 = (
        np.where((zb3 <= 0.32 * m_zb) & (zb <= 0.30 * m_zb), 5.0, np.where((zb >= 0.38 * m_zb) | (zb3 >= 0.36 * m_zb), -6.0, 0.0))
        + np.where(rd49_x >= 18.0, 3.0, 0.0)
        + np.where(mew5 <= -0.04, -3.0, 0.0)
    )
    # 10. Fundamental Quality, Mutual Funds & IR Backing [-6 .. +6]
    d10 = np.where(pe_pos < 0.5, -4.0, 1.0) + np.where(fund_pct >= 1.0, 3.0, 0.0) + np.where(ir90 > 0.5, 2.0, 0.0)
    # 11. Stock Name / Board & Old Monster Memory [-7 .. +2]
    d11 = np.where(old_m2y > 0.5, -4.0, 0.0) + np.where(c603 > 0.5, -3.0, np.where(c000 > 0.5, 2.0, 0.0))
    # 12. LHB Purity & Hard Traps [-20 .. +2]
    d12 = (
        np.where(lhm >= 0.25, -8.0, np.where((ga("d3_lhb_days") > 0) & (lhm < 0.10), 2.0, 0.0))
        + np.where(surf > 0.5, -3.0, 0.0)
        + np.where(epneg > 0.5, -6.0, 0.0)
        + np.where(clx > 0.5, -7.0, 0.0)
        + np.where(xqt > 0.5, -7.0, 0.0)
    )

    pillars = [d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12]
    if drop_pillar and drop_pillar.startswith("d") and drop_pillar[1:].isdigit():
        idx = int(drop_pillar[1:]) - 1
        if 0 <= idx < len(pillars): pillars[idx] = np.zeros_like(pillars[idx])
    sc = pd.Series(np.clip(42.0 + sum(pillars), 0.0, 100.0), index=df.index, name="sc_deep_new")
    comp = pd.DataFrame({f"d{k}": v for k, v in enumerate(pillars, 1)}, index=df.index)
    return sc, comp


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(CACHE_DIR / "wide_pool_enriched_20250630.parquet")
    assert df["date"].max() <= "2025-06-30"
    hub = load_price_hub(end_cutoff="2025-06-30")
    d = hub["d"]; sh = build_sell_helpers(d, strict_dt_close=True)
    df = attach_extra_traps_and_val(df, hub, end_cutoff="2025-06-30")
    df.to_parquet(CACHE_DIR / "wide_pool_enriched_20250630.parquet", index=False)

    df["sc_deep_new"], comp = compute_sc_deep_new(df)
    cm = comp.corr(method="spearman").to_numpy(); np.fill_diagonal(cm, 0.0)
    print(f"[Orthogonality] 12 Deep-New Pillars max |Spearman r| = {np.nanmax(np.abs(cm)):.4f}")
    print("Score quantiles (ALL):", np.round(np.quantile(df["sc_deep_new"], [0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 1.0]), 2))

    # Monotonicity in IS & CAL_24_25H1 (excl Oct-echo AND excl 924)
    m_is = (df["date"] <= "2023-12-31").to_numpy()
    m_cal_ex924 = ((df["date"] >= "2024-01-01") & (df["date"] <= "2025-06-30") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-10"))).to_numpy()
    m_cal_nooct = ((df["date"] >= "2024-01-01") & (df["date"] <= "2025-06-30") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-31"))).to_numpy()

    bins = [(-999, 45, "<45"), (45, 55, "45-55"), (55, 65, "55-65"), (65, 75, "65-75"), (75, 85, "75-85"), (85, 999, ">=85")]
    print("\n=== 1. 6-BIN MONOTONICITY (sc_deep_new on TP15D7 & TP22D8, 30bps) ===")
    for snm, mm in [("IS_20_23", m_is), ("CAL_EX924", m_cal_ex924), ("CAL_NOOCT", m_cal_nooct)]:
        sub = df[mm].dropna(subset=["TP15D7_ret", "TP22D8_ret"])
        rho15 = float(spearmanr(sub["sc_deep_new"], sub["TP15D7_ret"]).statistic)
        rho22 = float(spearmanr(sub["sc_deep_new"], sub["TP22D8_ret"]).statistic)
        print(f"  [{snm}] rho(TP15)={rho15:+.4f}, rho(TP22)={rho22:+.4f}")
        for lo, hi, lbl in bins:
            g = sub[(sub["sc_deep_new"] >= lo) & (sub["sc_deep_new"] < hi)]
            if len(g) == 0: continue
            nr15 = (1.0 + g["TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
            nr22 = (1.0 + g["TP22D8_ret"].to_numpy(float)) * 0.997 - 1.0
            print(f"    {lbl:6s} n={len(g):4d} | TP15: m={nr15.mean()*100:+5.2f}% md={np.median(nr15)*100:+5.2f}% wr={(nr15>0).mean()*100:4.1f}% | TP22: m={nr22.mean()*100:+5.2f}% wr={(nr22>0).mean()*100:4.1f}%")

    # Simulate MONSTER_TRAIL + ZTU_15_32 on >= 66 pool
    sub = df[df["sc_deep_new"] >= 66.0].copy().reset_index(drop=True)
    sub = simulate_exits_batch(sh, sub, [("ZTU_15_32", "X_ZT_UNLOCK_RIDE", {"tp_base": 0.15, "tp_zt": 0.32, "stall_day": 8, "max_hold": 13})], is_eod=True)
    sub = sim_monster_trail(sh, sub, tp_cap=0.28, trail_dd=0.08, stall_day=7, max_hold=14)

    periods = {
        "IS_20_23": ("2020-08-24", "2023-12-31", None),
        "CAL_EX924": ("2024-01-01", "2025-06-30", "short"),
        "Y24H1": ("2024-01-01", "2024-06-30", None),
        "Y24H2_EX924": ("2024-07-01", "2024-12-31", "short"),
        "Y25H1": ("2025-01-01", "2025-06-30", None),
    }
    print("\n=== 2. THRESHOLD PLATEAU & EXIT COMPARISON ON sc_deep_new (S1 & EW, IS vs CAL_EX924) ===")
    g16 = (sub["mew5"] > -0.03) & (sub["zb"] < 0.36)
    for gnm, gm in [("G16", g16), ("NO_G16", np.ones(len(sub), bool))]:
        for thr in (68, 71, 74, 77, 80, 83):
            for ex in ("SPL40", "TP15D7", "TP22D8", "ZTU_12_26_D7", "ZTU_15_32", "MTRAIL"):
                ev = eval_d15_modern(sub[gm & (sub["sc_deep_new"] >= thr)], f"{ex}_ret", f"{ex}_ex", "sc_deep_new", d["dates"], d["csi300_c"], periods, costs_bps=(30,))
                is1 = ev["IS_20_23"]["costs"]["30bps"]["s1"]
                ca1 = ev["CAL_EX924"]["costs"]["30bps"]["s1"]
                h1 = ev["Y24H1"]["costs"]["30bps"]["s1"]
                h2 = ev["Y24H2_EX924"]["costs"]["30bps"]["s1"]
                h3 = ev["Y25H1"]["costs"]["30bps"]["s1"]
                ewc = ev["CAL_EX924"]["costs"]["30bps"]
                print(f"  {gnm:6s} >={thr} {ex:12s} | IS:{is1['n']:2d},{is1['wr_pct']:4.1f}%,{is1['mean_pct']:+5.2f}%,{is1['mult']:5.2f}x | CAL:{ca1['n']:2d},wr={ca1['wr_pct']:4.1f}%,m={ca1['mean_pct']:+5.2f}%,md={ca1['med_pct']:+5.2f}%,plr={ca1['plr']:4.2f},{ca1['mult']:4.2f}x(ex3={ca1['ex3_mult']:4.2f}x),mdd={ca1['mdd_pct']:4.1f}% | EW:{ewc['ew_mult']:4.2f}x({ewc['ew_wr_pct']:4.1f}%) | 24H1:{h1['mult']:4.2f}x 24H2:{h2['mult']:4.2f}x 25H1:{h3['mult']:4.2f}x")

    print(f"\n[Done] {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
