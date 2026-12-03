#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r6b_wide_factor_scan_24_25h1.py — Strictly <= 2025-06-30 (ZERO VAULT!).
Enriches `wide_pool_20250630.parquet` with clean PIT features (V3.3, RD035, RD049, Margin,
Fund, KPL, LHB, Name & Cross-Strat Consensus) and scans what drives BOTH:
  - High Win Rate (60%-65%+)
  - High Per-Trade Mean (+5%..+10%)
specifically in 2024-2025H1 Quant New Ecology (across all 3 halves: 24H1, 24H2_nooct, 25H1)!
Also tests custom High-Upside Monster Trailing Exit Trees!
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
sys.path.insert(0, str(WORK_DIR))
from _hub_500vec import load_price_hub
from _exits_500vec import build_sell_helpers, eval_d15_modern, simulate_exits_batch, _defer_close, _try_tp

MARGIN_PARQ = DATA / "a_margin_pit_2015_2026.parquet"
FUND_HOLD_PARQ = DATA / "a_fund_holdings_pit_2015_2026.parquet"
W1B_PARQ = DATA / "v3_deps/w1b_daily_pit_panel_2016_2026.parquet"
PB_PARQ = DATA / "v3_deps/policy_bottom_daily_pit_2016_2026.parquet"
RD035_MKT_PARQ = SIM / "backtests_astock2/rd035_grand_wf_scorecard_20261125/wave1_base/market_daily_all_new_factors_pit.parquet"
KPL_JSONL = DATA / "kpl_plates_2018_2026_merged.jsonl"
CLEAN_LHB_PARQ = DATA / "clean_lhb_5y.parquet"
IR_QA_DB = DATA / "cninfo_ir_qa_5y_pit.db"
CNINFO_DB = DATA / "cninfo_notices_5y_pit.db"


def enrich_wide_pool(df_w: pd.DataFrame, hub: dict, end_cutoff: str = "2025-06-30") -> pd.DataFrame:
    cache_p = CACHE_DIR / f"wide_pool_enriched_{end_cutoff.replace('-', '')}.parquet"
    if cache_p.exists():
        out = pd.read_parquet(cache_p)
        print(f"[WideEnriched Hit] {len(out)} rows")
        return out

    t0 = time.time()
    # Filter to rturn <= 18% and vpk <= 0.60 so enrichment & testing are blazingly fast while covering all valid shrink candidates
    df = df_w[(df_w["cs_real_turn"] <= 18.0) & (df_w["vpk"] <= 0.60)].copy().reset_index(drop=True)
    d, sw2p = hub["d"], hub["sw2_panel"]
    T, N = d["T"], d["N"]
    dates, codes = d["dates"], d["codes"]
    ac_ff, ah, al, ht, vol, amt = d["adj_close_ff"], d["adj_high"], d["adj_low"], d["has_trade"], d["vol"], d["amt"]
    is_zt, zt_str, ma20, ma60, sw2, unk2 = d["is_zt"], d["zt_streak"], d["ma20"], d["ma60"], d["sw2"], int(d["unk2"])
    ti_a = df["ti_hub"].to_numpy(np.int32)
    pk_a = df["pk_ti"].to_numpy(np.int32)
    j_a = df["j_hub"].to_numpy(np.int32)
    dates_arr = df["date"].to_numpy(dtype=str)
    codes_arr = df["code"].to_numpy(dtype=str)
    cand_codes = set(codes_arr)
    n_rows = len(df)

    # 1. Price/Hub/SW2/Wave-1 matrices
    ah_v = np.where(ht & np.isfinite(ah) & (ah > 0), ah, np.nan)
    al_v = np.where(ht & np.isfinite(al) & (al > 0), al, np.nan)
    ma250 = pd.DataFrame(ac_ff).rolling(250, min_periods=40).mean().to_numpy(np.float32)
    lo60 = pd.DataFrame(al_v).rolling(60, min_periods=10).min().to_numpy(np.float32)
    hi60 = pd.DataFrame(ah_v).rolling(60, min_periods=10).max().to_numpy(np.float32)
    r20_m = ac_ff / np.vstack([np.full((20, N), np.nan, np.float32), ac_ff[:-20]]) - 1.0
    amt_ma20 = pd.DataFrame(np.where(ht, amt, np.nan)).rolling(20, min_periods=5).mean().to_numpy(np.float32)
    mkt_amt = np.sum(np.where(ht, amt, 0.0), axis=1)
    mkt_amt_ma20 = pd.Series(mkt_amt).rolling(20, min_periods=5).mean().to_numpy()
    mkt_amt_vs20 = np.where(mkt_amt_ma20 > 0, mkt_amt / mkt_amt_ma20, 1.0)
    mkt_zt10 = np.sum(is_zt & ht & (~d["is_st"]) & (~d["is_20_mat"]), axis=1)
    mkt_zt20 = np.sum(is_zt & ht & (~d["is_st"]) & d["is_20_mat"], axis=1)
    prev_hb4 = np.vstack([np.zeros((1, N), bool), zt_str[:-1] >= 4]) & (~d["is_20_mat"]) & (~d["is_st"])
    hb4_brk = prev_hb4 & (~is_zt) & ht
    hb4_rep = np.zeros(T, np.float32)
    for t_i in range(1, T):
        if hb4_brk[t_i - 1].any():
            hb4_rep[t_i] = float(np.sum(hb4_brk[t_i - 1] & (d["ret1"][t_i] >= 0.05)))
    hb4_rep10 = pd.Series(hb4_rep).rolling(10, min_periods=1).sum().to_numpy() / np.maximum(pd.Series(np.sum(hb4_brk, axis=1)).rolling(10, min_periods=1).sum().to_numpy(), 1.0)

    zt_20d = pd.DataFrame(is_zt.astype(np.float32)).rolling(20, min_periods=1).sum().to_numpy(np.int16)
    big_y = (d["ret1"] >= np.where(d["is_20_mat"], 0.12, 0.08)).astype(np.float32)
    big_y20 = pd.DataFrame(big_y).rolling(20, min_periods=1).sum().to_numpy(np.int16)
    max_str10 = pd.DataFrame(zt_str.astype(np.float32)).rolling(11, min_periods=1).max().to_numpy(np.int16)
    r20_mon = np.zeros((T, N), np.float32); r20_mon[20:] = ac_ff[20:] / np.maximum(ac_ff[:-20], 1e-6) - 1.0
    m_2y = pd.DataFrame(((zt_str >= 4) | (r20_mon >= 0.80)).astype(np.float32)).rolling(500, min_periods=1).max().to_numpy(np.float32)

    df["d1_max_streak_pk"] = max_str10[pk_a, j_a]
    df["d1_zt_cnt_20"] = zt_20d[pk_a, j_a]
    df["d1_big_yang_20"] = big_y20[pk_a, j_a]
    df["d1_pk_vs_ma250"] = np.where(ma250[pk_a, j_a] > 0, ac_ff[pk_a, j_a] / ma250[pk_a, j_a] - 1.0, 0.0)
    df["d1_pk_vs_60d_low"] = np.where(lo60[pk_a, j_a] > 0, ac_ff[pk_a, j_a] / lo60[pk_a, j_a] - 1.0, 0.0)
    df["d2_dist_ma60"] = np.where(ma60[ti_a, j_a] > 0, ac_ff[ti_a, j_a] / ma60[ti_a, j_a] - 1.0, 0.0)
    df["d2_pos60"] = np.where(hi60[ti_a, j_a] > lo60[ti_a, j_a], (ac_ff[ti_a, j_a] - lo60[ti_a, j_a]) / (hi60[ti_a, j_a] - lo60[ti_a, j_a]), 0.5)
    df["d2_amp_ratio"] = 0.0
    df["d2_pull_lsh_mean"] = 0.0
    df["d2_vol_ratio_3d"] = 0.0
    df["d2_pull_up_days"] = 0.0
    df["d2_rebound_from_low"] = 0.0
    df["d5_min_hr30_wave"] = 1.0
    df["v33_sw2_ex5"] = 0.0
    df["v33_sw2_r20"] = 0.0
    df["v33_intra_sw2_r20"] = 0.5
    df["v33_clx_mine"] = ((df["pos180"] >= 0.70) & (amt[ti_a, j_a] / np.maximum(amt_ma20[ti_a, j_a], 1.0) >= 2.2) & ((ah[ti_a, j_a] - np.maximum(d["adj_open"][ti_a, j_a], ac_ff[ti_a, j_a])) / np.maximum(ah[ti_a, j_a] - al[ti_a, j_a], 1e-6) >= 0.35) & (d["ret1"][ti_a, j_a] < 0)).astype(np.float32)
    df["d8_mkt_amt_vs20d"] = mkt_amt_vs20[ti_a]
    df["d8_mkt_zt10"] = mkt_zt10[ti_a]
    df["d8_mkt_zt20"] = mkt_zt20[ti_a]
    df["cs_3to4_hb_repack_10d"] = hb4_rep10[ti_a]
    df["rd49_x_score"] = d["rd49_x_score"][ti_a]
    df["rd49_y_score"] = d["rd49_y_score"][ti_a]
    df["ng_old_monster_2y"] = m_2y[np.maximum(0, pk_a - 20), j_a]
    df["ng_code_board_000"] = np.array([c.startswith("000") for c in codes_arr], dtype=np.float32)
    df["ng_code_board_601"] = np.array([c.startswith("601") for c in codes_arr], dtype=np.float32)
    df["ng_code_board_603"] = np.array([c.startswith(("603", "605")) for c in codes_arr], dtype=np.float32)

    # Row-wise exact pullback stats + SW2 intra rank
    sw2_mcache = {}
    for t_u, s_u in set(zip(ti_a.tolist(), sw2[ti_a, j_a].tolist())):
        if 0 <= s_u < len(d["sw2_names"]) and s_u != unk2:
            ms = np.flatnonzero(ht[t_u] & (~d["is_st"][t_u]) & (sw2[t_u] == s_u) & np.isfinite(r20_m[t_u]))
            if len(ms) >= 3:
                sw2_mcache[(t_u, s_u)] = r20_m[t_u, ms]

    amp_r = np.zeros(n_rows, np.float32); lsh_m = np.zeros(n_rows, np.float32); vr3 = np.zeros(n_rows, np.float32)
    up_d = np.zeros(n_rows, np.float32); reb_l = np.zeros(n_rows, np.float32); sw2ex = np.zeros(n_rows, np.float32)
    sw2r20 = np.zeros(n_rows, np.float32); intr20 = np.full(n_rows, 0.5, np.float32)
    # Also wave-1 peak open_board_count from zt_tape? We'll pull from zt_micro_tape + kpl!
    for i in range(n_rows):
        t, pk, j = int(ti_a[i]), int(pk_a[i]), int(j_a[i])
        sl_h = ah[pk + 1 : t + 1, j]; sl_l = al[pk + 1 : t + 1, j]; sl_c = ac_ff[pk + 1 : t + 1, j]; sl_o = d["adj_open"][pk + 1 : t + 1, j]
        amp_pull = float(np.nanmean((sl_h - sl_l) / np.maximum(sl_c, 1e-6)))
        amp_r[i] = df["amp_t"].iat[i] / max(amp_pull, 1e-6)
        lsh_m[i] = float(np.nanmean((np.minimum(sl_o, sl_c) - sl_l) / np.maximum(sl_h - sl_l, 1e-6)))
        vr3[i] = float(np.mean(vol[max(pk + 1, t - 2) : t + 1, j]) / max(float(np.max(vol[max(0, pk - 5) : pk + 1, j])), 1.0))
        up_d[i] = float(np.mean(d["ret1"][pk + 1 : t + 1, j] > 0))
        mn_l = float(np.nanmin(sl_l)) if np.isfinite(sl_l).any() else float(ac_ff[t, j])
        reb_l[i] = float(ac_ff[t, j] / max(mn_l, 1e-6) - 1.0)
        s_u = int(sw2[t, j])
        if 0 <= s_u < len(d["sw2_names"]) and s_u != unk2:
            sw2ex[i] = float(sw2p["sw2_r5"][t, s_u] - (d["csi300_c"][t] / max(d["csi300_c"][max(0, t - 5)], 1e-6) - 1.0))
            sw2r20[i] = float(sw2p["sw2_r20"][t, s_u])
            arr_s = sw2_mcache.get((t, s_u))
            if arr_s is not None and np.isfinite(r20_m[t, j]):
                intr20[i] = float(np.mean(arr_s <= r20_m[t, j]))
    df["d2_amp_ratio"] = amp_r; df["d2_pull_lsh_mean"] = lsh_m; df["d2_vol_ratio_3d"] = vr3
    df["d2_pull_up_ratio"] = up_d; df["d2_rebound_from_low"] = reb_l
    df["d4_sw2_ex5_t"] = sw2ex; df["v33_sw2_r20"] = sw2r20; df["v33_intra_sw2_r20"] = intr20

    # 2. V3.3 Policy / W1B / RD035
    pb = pd.read_parquet(PB_PARQ, columns=["date", "v3_score_eod", "etf22_amt_spike"]); pb["date"] = pb["date"].astype(str).str[:10]
    w1b = pd.read_parquet(W1B_PARQ, columns=["date", "S1_EOD_ge60_w"]); w1b["date"] = w1b["date"].astype(str).str[:10]
    rdm = pd.read_parquet(RD035_MKT_PARQ, columns=["trade_date", "L1_duanban_damian_t1", "L1_breadth_20d_t1"]).rename(columns={"trade_date": "date"})
    rdm["date"] = rdm["date"].astype(str).str[:10]
    cal = pd.DataFrame({"date": dates}).merge(pb[pb["date"] <= end_cutoff].drop_duplicates("date"), on="date", how="left")
    cal = cal.merge(w1b[w1b["date"] <= end_cutoff].drop_duplicates("date"), on="date", how="left")
    cal = cal.merge(rdm[rdm["date"] <= end_cutoff].drop_duplicates("date"), on="date", how="left").ffill().fillna(0.0).set_index("date")
    df["v33_score_eod"] = [float(cal.at[dt, "v3_score_eod"]) for dt in dates_arr]
    df["v33_etf22_amt_spike"] = [float(cal.at[dt, "etf22_amt_spike"]) for dt in dates_arr]
    df["v33_s1_eod_ge60"] = [float(cal.at[dt, "S1_EOD_ge60_w"]) for dt in dates_arr]
    df["rd35_damian"] = [float(cal.at[dt, "L1_duanban_damian_t1"]) for dt in dates_arr]
    df["rd35_breadth"] = [float(cal.at[dt, "L1_breadth_20d_t1"]) for dt in dates_arr]

    # 3. Margin & Fund Holdings PIT
    mar = pd.read_parquet(MARGIN_PARQ, columns=["pit_avail_date", "code", "rzyezb"]).query("pit_avail_date <= @end_cutoff")
    mar = mar[mar["code"].isin(cand_codes)].sort_values(["code", "pit_avail_date"])
    mar_m = {str(c): (g["pit_avail_date"].to_numpy(str), g["rzyezb"].to_numpy(float)) for c, g in mar.groupby("code", sort=False)}
    rz_zb = np.zeros(n_rows, np.float32)
    for i in range(n_rows):
        tup = mar_m.get(str(codes_arr[i]))
        if tup is not None:
            idx = bisect.bisect_right(tup[0], str(dates_arr[i])) - 1
            if idx >= 0: rz_zb[i] = float(tup[1][idx] or 0.0)
    df["d6_rzyezb_pct"] = rz_zb

    fh = pd.read_parquet(FUND_HOLD_PARQ, columns=["code", "pit_avail_date", "hold_pct_float"]).query("pit_avail_date <= @end_cutoff") if False else pd.read_parquet(FUND_HOLD_PARQ)
    fh_cols = [c for c in fh.columns if "float" in c.lower() and "qoq" not in c.lower()]
    if fh_cols:
        fc = fh_cols[0]
        fh = fh[fh["code"].isin(cand_codes) & (fh["pit_avail_date"] <= end_cutoff)].sort_values(["code", "pit_avail_date"])
        fh_m = {str(c): (g["pit_avail_date"].to_numpy(str), g[fc].fillna(0).to_numpy(float)) for c, g in fh.groupby("code", sort=False)}
        fp = np.zeros(n_rows, np.float32)
        for i in range(n_rows):
            tup = fh_m.get(str(codes_arr[i]))
            if tup is not None:
                idx = bisect.bisect_right(tup[0], str(dates_arr[i])) - 1
                if idx >= 0: fp[i] = float(tup[1][idx])
        df["d7_fund_pct_float"] = fp
    del mar, fh

    # 4. LHB (Lhasa / Day Surfer / Quant sell / Org sell >2kw) strictly < dt
    lhb = pd.read_parquet(CLEAN_LHB_PARQ, columns=["date", "stock_code", "is_three", "OPERATEDEPT_NAME", "NET", "side"])
    lhb["c6"] = lhb["stock_code"].astype(str).str.zfill(6); lhb["dt"] = lhb["date"].astype(str).str[:10]
    lhb = lhb[lhb["c6"].isin(cand_codes) & (lhb["dt"] >= "2020-07-01") & (lhb["dt"] <= end_cutoff)].copy()
    dept = lhb["OPERATEDEPT_NAME"].astype(str); is_b = lhb["side"] == "B"
    lhb["lhs"] = (dept.str.contains(r"(?:拉萨|东方财富证券.*拉萨)", regex=True, na=False) & is_b).astype(float)
    lhb["srf"] = (dept.str.contains(r"(?:杭州上塘路|宜昌沿江大道|佛山绿景路|佛山季华|江阴.*营业部|苏南分公司)", regex=True, na=False) & is_b).astype(float)
    lhb["orgs"] = (dept.str.contains("机构专用", na=False) & (lhb["NET"].fillna(0) < -2000e4)).astype(float)
    la = lhb.groupby(["c6", "dt"], as_index=False).agg(lhs=("lhs", "sum"), srf=("srf", "max"), orgs=("orgs", "max"))
    lm = {str(c): (g["dt"].to_numpy(str), g["lhs"].to_numpy(float), g["srf"].to_numpy(float), g["orgs"].to_numpy(float)) for c, g in la.groupby("c6", sort=False)}
    v_lhs = np.zeros(n_rows, np.float32); v_srf = np.zeros(n_rows, np.float32); v_orgs = np.zeros(n_rows, np.float32); v_lhd = np.zeros(n_rows, np.float32)
    for i in range(n_rows):
        tup = lm.get(str(codes_arr[i]))
        if tup is None: continue
        lo = bisect.bisect_left(tup[0], str(dates[int(pk_a[i])]))
        hi = bisect.bisect_left(tup[0], str(dates_arr[i]))
        if hi > lo:
            v_lhd[i] = float(hi - lo)
            v_lhs[i] = float(np.max(tup[1][lo:hi])) / 5.0
            v_srf[i] = float(np.max(tup[2][lo:hi]))
            v_orgs[i] = float(np.max(tup[3][lo:hi]))
    df["d3_lhb_days"] = v_lhd; df["d3_lhasa_proxy"] = v_lhs; df["nc_lhb_day_surf"] = v_srf; df["cs_3to4_org_sell"] = v_orgs

    # 5. IR survey 90d
    ir_map = defaultdict(list)
    con_ir = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
    for sc, pub in con_ir.execute("SELECT sec_code, pub_datetime_cst FROM ir_qa WHERE pub_datetime_cst <= ?", (end_cutoff + " 15:00:00",)):
        c6 = str(sc or "").zfill(6)
        if c6 in cand_codes and pub: ir_map[c6].append(str(pub)[:19])
    con_ir.close()
    ir_s = {k: np.array(sorted(set(v)), dtype=str) for k, v in ir_map.items()}
    s90 = (pd.to_datetime(df["date"]) - pd.Timedelta(days=90)).dt.strftime("%Y-%m-%d").to_numpy()
    df["nc_has_ir_90d"] = [float(bisect.bisect_right(ir_s.get(str(codes_arr[i]), []), str(dates_arr[i]) + " 14:55:00") > bisect.bisect_left(ir_s.get(str(codes_arr[i]), []), str(s90[i]))) for i in range(n_rows)]

    df.to_parquet(cache_p, index=False)
    print(f"[WideEnriched Built] {len(df)} rows in {time.time()-t0:.1f}s")
    return df


def main() -> None:
    df_w = pd.read_parquet(CACHE_DIR / "wide_pool_20250630.parquet")
    assert df_w["date"].max() <= "2025-06-30"
    hub = load_price_hub(end_cutoff="2025-06-30")
    df = enrich_wide_pool(df_w, hub, end_cutoff="2025-06-30")

    m24h1 = (df["date"] >= "2024-01-01") & (df["date"] <= "2024-06-30")
    m24h2n = (df["date"] >= "2024-07-01") & (df["date"] <= "2024-12-31") & ~((df["date"] >= "2024-09-24") & (df["date"] <= "2024-10-31"))
    m25h1 = (df["date"] >= "2025-01-01") & (df["date"] <= "2025-06-30")
    m_cal = m24h1 | m24h2n | m25h1

    # Focus on Deep Washout (dd -16%..-38% & rturn <= 14% & vpk <= 0.45) across all 3 halves of 2024-2025H1!
    deep = (df["dd_t"] <= -0.16) & (df["dd_t"] >= -0.38) & (df["cs_real_turn"] <= 14.0) & (df["vpk"] <= 0.45)
    print(f"\nDeep Washout Shrink Pool in CAL_noOct: {int((m_cal & deep).sum())} rows (24H1={int((m24h1&deep).sum())}, 24H2n={int((m24h2n&deep).sum())}, 25H1={int((m25h1&deep).sum())})")

    num_cols = [c for c in df.columns if c not in {"ti_hub", "buy_ti_hub", "pk_ti", "j_hub", "date", "code"} and not c.endswith(("_ret", "_ex", "_rsn")) and pd.api.types.is_numeric_dtype(df[c])]
    rows = []
    r_tp = df["TP15D7_ret"].to_numpy(float)
    r_22 = df["TP22D8_ret"].to_numpy(float)
    for c in num_cols:
        v = df[c].to_numpy(float)
        ics = []
        for mm in (m24h1 & deep, m24h2n & deep, m25h1 & deep):
            ok = mm.to_numpy() & np.isfinite(v) & np.isfinite(r_tp)
            ics.append(float(spearmanr(v[ok], r_tp[ok]).statistic) if ok.sum() >= 50 and np.std(v[ok]) > 1e-12 else 0.0)
        ok_c = (m_cal & deep).to_numpy() & np.isfinite(v) & np.isfinite(r_22)
        ic_22 = float(spearmanr(v[ok_c], r_22[ok_c]).statistic) if ok_c.sum() >= 100 and np.std(v[ok_c]) > 1e-12 else 0.0
        rows.append({
            "factor": c, "ic_24h1": round(ics[0], 4), "ic_24h2n": round(ics[1], 4), "ic_25h1": round(ics[2], 4),
            "same3": int(all(x > 0 for x in ics) or all(x < 0 for x in ics)),
            "min3": round(min(abs(x) for x in ics), 4) if (all(x > 0 for x in ics) or all(x < 0 for x in ics)) else 0.0,
            "ic_tp22_cal": round(ic_22, 4),
        })
    rdf = pd.DataFrame(rows).sort_values(["same3", "min3", "ic_tp22_cal"], ascending=[False, False, False])
    print("\n=== ALL FACTORS IN DEEP WASHOUT SHRINK POOL (24H1, 24H2n, 25H1) ===")
    print(rdf.head(45).to_string(index=False))

    # Bucket slices inside Deep Washout Shrink (CAL_noOct & by half-year)
    print("\n=== DEEP WASHOUT BUCKETS & SNIPER FILTERS IN 24-25H1 ===")
    d_sub = df[m_cal & deep].copy()
    cuts = [
        ("ALL_DEEP_SHRINK", np.ones(len(d_sub), dtype=bool)),
        ("dd_t in [-0.36,-0.22]", (d_sub["dd_t"] <= -0.22) & (d_sub["dd_t"] >= -0.36)),
        ("dist_ma20 in [-0.15,-0.01]", (d_sub["dist_ma20"] >= -0.15) & (d_sub["dist_ma20"] <= -0.01)),
        ("dist_ma20 < -0.08", d_sub["dist_ma20"] < -0.08),
        ("w_days in [8,18]", (d_sub["w_days"] >= 8) & (d_sub["w_days"] <= 18)),
        ("rturn in [3.5,9.5] & vpk<=0.32", (d_sub["cs_real_turn"] >= 3.5) & (d_sub["cs_real_turn"] <= 9.5) & (d_sub["vpk"] <= 0.32)),
        ("r1_t <= -0.015 (underwater yin)", d_sub["r1_t"] <= -0.015),
        ("r1_t in [-0.015,+0.025] (stab)", (d_sub["r1_t"] >= -0.015) & (d_sub["r1_t"] <= 0.025)),
        ("lsh_t >= 0.40 (deep shadow)", d_sub["lsh_t"] >= 0.40),
        ("sw2_dd120 <= -0.12", d_sub["sw2_dd120"] <= -0.12),
        ("sw2_dd120 <= -0.20", d_sub["sw2_dd120"] <= -0.20),
        ("ex30_t <= 0.45", d_sub["ex30_t"] <= 0.45),
        ("d2_dist_ma60 <= 0.12", d_sub["d2_dist_ma60"] <= 0.12),
        ("d2_pos60 <= 0.60", d_sub["d2_pos60"] <= 0.60),
        ("d1_pk_vs_ma250 <= 0.65", d_sub["d1_pk_vs_ma250"] <= 0.65),
        ("c300_pos60 <= 0.65", d_sub["c300_pos60"] <= 0.65),
        ("v33_score_eod >= 5", d_sub["v33_score_eod"] >= 5),
        ("v33_s1_ge60 == 1", d_sub["v33_s1_eod_ge60"] >= 1),
        ("zb <= 0.28 & zb3 <= 0.32", (d_sub["zb"] <= 0.28) & (d_sub["zb3"] <= 0.32)),
        ("mew5 in [-0.02, +0.02]", (d_sub["mew5"] >= -0.02) & (d_sub["mew5"] <= 0.02)),
        ("ng_old_monster_2y == 0", d_sub["ng_old_monster_2y"] == 0),
        ("ng_code_board_000 == 1", d_sub["ng_code_board_000"] == 1),
        ("ng_code_board_601 == 1", d_sub["ng_code_board_601"] == 1),
        ("nc_has_ir_90d == 1", d_sub["nc_has_ir_90d"] == 1),
        ("d7_fund_pct_float >= 1.0", d_sub["d7_fund_pct_float"] >= 1.0),
        ("cs_3to4_hb_repack_10d >= 0.25", d_sub["cs_3to4_hb_repack_10d"] >= 0.25),
        ("d8_mkt_zt20 >= 8", d_sub["d8_mkt_zt20"] >= 8),
    ]
    for nm, cm in cuts:
        g = d_sub[cm]
        if len(g) < 20: continue
        parts = []
        for hnm, hm in [("24H1", g["date"] <= "2024-06-30"), ("24H2n", (g["date"] >= "2024-07-01") & (g["date"] <= "2024-12-31")), ("25H1", g["date"] >= "2025-01-01")]:
            gh = g[hm]
            if len(gh) < 5:
                parts.append(f"{hnm}:n={len(gh)}")
            else:
                ew = gh.groupby("date")["TP15D7_ret"].mean()
                parts.append(f"{hnm}:n={len(gh)},tp={ew.mean()*100:+.2f}%({(ew>0).mean()*100:.0f}%)")
        ew_all = g.groupby("date")["TP15D7_ret"].mean()
        ew_22 = g.groupby("date")["TP22D8_ret"].mean()
        print(f"  {nm:32s} | ALL(n={len(g):4d},d={len(ew_all):3d}): tp15={ew_all.mean()*100:+.2f}%({(ew_all>0).mean()*100:.0f}%), tp22={ew_22.mean()*100:+.2f}% | " + " | ".join(parts))


if __name__ == "__main__":
    main()
