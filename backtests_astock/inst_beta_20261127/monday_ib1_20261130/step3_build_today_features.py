#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 3B: Build full feature table for today (2026-11-27 close) by combining:
- today_20261127_close_snapshot.parquet (real 15:00 close)
- trailing historical bars up to 2026-11-26 (a_daily + bj_daily + bj_patch, adj_close = close / qfq_factor)
- strictly PIT <= 2026-11-27 fundamentals (2026Q3), preannouncements, 2026Q3 mutual fund holdings,
  SW2021 L3 industry, LHB 60d inst net buy, IR QA 60d, Flash News 60d (<= 2026-11-11).
Outputs:
- today_20261127_features.parquet
- today_20261127_top_sectors.json
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
OUT_DIR = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def main():
    t0 = time.time()
    snap = pd.read_parquet(OUT_DIR / "today_20261127_close_snapshot.parquet")
    snap["c6"] = snap["c6"].astype(str).str.zfill(6)

    # Load ST universe snapshot + live ST name flag
    with open(DATA_DIR / "st_universe.json", encoding="utf-8") as f:
        st_codes = set(json.load(f).get("codes", []))
    snap["is_st_live"] = ((snap["is_st"] == 1) | snap["c6"].isin(st_codes)).astype(np.int8)

    # Stream trailing bars (2025-07-01 .. 2026-11-26) + earliest list date per stock
    print("[TODAY-FEAT] Loading trailing bars & list dates up to 2026-11-26...", flush=True)
    first_dt_map: dict[str, str] = {}

    bj_patch_path = PATCH_DIR / "bj_daily_patch_20260909_20261126.parquet"
    bjp = pd.read_parquet(bj_patch_path, columns=["date", "ticker", "qfq_factor"])
    bjp_first = bjp.sort_values(["ticker", "date"]).drop_duplicates("ticker", keep="first")
    bj_q0909 = {str(tk): (float(qf) if pd.notna(qf) and qf > 0 else 1.0)
                for tk, qf in zip(bjp_first["ticker"], bjp_first["qfq_factor"])}
    del bjp, bjp_first

    hist_chunks = []
    min_hist = pd.Timestamp("2025-07-01")
    cols = ["date", "ticker", "high", "close", "volume", "amount", "qfq_factor"]
    for fp, is_bj_patch in [
        (DATA_DIR / "cn_hk_price_db/a_daily.parquet", False),
        (DATA_DIR / "cn_hk_price_db/bj_daily.parquet", False),
        (bj_patch_path, True),
    ]:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=300_000, columns=cols):
            b = batch.to_pandas()
            b["date"] = pd.to_datetime(b["date"])
            b["c6"] = b["ticker"].astype(str).str.slice(0, 6)
            mins = b.groupby("c6")["date"].min()
            for c6, d in mins.items():
                ds = d.strftime("%Y-%m-%d")
                if c6 not in first_dt_map or ds < first_dt_map[c6]:
                    first_dt_map[c6] = ds

            sub = b[(b["date"] >= min_hist) & (b["date"] <= pd.Timestamp("2026-11-26"))].copy()
            if sub.empty:
                continue
            qf = sub["qfq_factor"].to_numpy(dtype=np.float64)
            qf = np.where(np.isfinite(qf) & (qf > 0), qf, 1.0)
            ac = sub["close"].to_numpy(dtype=np.float64) / qf
            if is_bj_patch:
                scale = sub["ticker"].map(bj_q0909).fillna(1.0).to_numpy(dtype=np.float64)
                ac = ac * scale
            ratio = np.where(sub["close"].to_numpy(dtype=np.float64) > 0, ac / sub["close"].to_numpy(dtype=np.float64), 1.0)
            sub["adj_close"] = ac.astype(np.float32)
            sub["adj_high"] = (sub["high"].to_numpy(dtype=np.float64) * ratio).astype(np.float32)
            sub["dt"] = sub["date"].dt.strftime("%Y-%m-%d")
            hist_chunks.append(sub[["c6", "dt", "close", "adj_close", "adj_high", "volume", "amount"]])
            del b, sub

    hist = pd.concat(hist_chunks, ignore_index=True)
    del hist_chunks
    gc.collect()
    hist = hist.sort_values(["c6", "dt"]).drop_duplicates(["c6", "dt"], keep="last").reset_index(drop=True)

    # Pre-2026-11-27 rolling stats per stock
    pre_stats = {}
    for c6, g in hist.groupby("c6", sort=False):
        g_trd = g[g["volume"] > 0]
        n_bars = len(g_trd)
        if n_bars == 0:
            continue
        ac = g_trd["adj_close"].to_numpy(dtype=np.float64)
        ah = g_trd["adj_high"].to_numpy(dtype=np.float64)
        amt = g_trd["amount"].to_numpy(dtype=np.float64)
        cl = g_trd["close"].to_numpy(dtype=np.float64)
        last_dt = str(g_trd["dt"].iloc[-1])

        ret_5d_pre = (ac[-1] / ac[-6] - 1.0) if n_bars >= 6 and ac[-6] > 0 else np.nan
        ret_20d_pre = (ac[-1] / ac[-21] - 1.0) if n_bars >= 21 and ac[-21] > 0 else np.nan
        ret_60d_pre = (ac[-1] / ac[-61] - 1.0) if n_bars >= 61 and ac[-61] > 0 else np.nan
        amt20_pre_yi = float(np.mean(amt[-20:]) / 1e8) if n_bars >= 5 else np.nan
        amt5_pre_yi = float(np.mean(amt[-5:]) / 1e8) if n_bars >= 1 else np.nan
        sum_ac9 = float(np.sum(ac[-9:])) if n_bars >= 9 else np.nan
        sum_ac19 = float(np.sum(ac[-19:])) if n_bars >= 19 else np.nan
        sum_ac59 = float(np.sum(ac[-59:])) if n_bars >= 59 else np.nan
        hi250_pre = float(np.max(ah[-250:])) if n_bars >= 60 else np.nan
        pre_stats[c6] = (n_bars, last_dt, ac[-1], cl[-1], ret_5d_pre, ret_20d_pre, ret_60d_pre,
                         amt20_pre_yi, amt5_pre_yi, sum_ac9, sum_ac19, sum_ac59, hi250_pre)

    del hist
    gc.collect()

    # Map pre_stats onto today's snapshot
    n_s = len(snap)
    ret_5d_pre = np.full(n_s, np.nan, dtype=np.float32)
    ret_20d_pre = np.full(n_s, np.nan, dtype=np.float32)
    ret_60d_pre = np.full(n_s, np.nan, dtype=np.float32)
    amt20_pre_yi = np.full(n_s, np.nan, dtype=np.float32)
    vol_spike_t0 = np.full(n_s, np.nan, dtype=np.float32)
    ma10_t0 = np.full(n_s, np.nan, dtype=np.float32)
    ma20_t0 = np.full(n_s, np.nan, dtype=np.float32)
    c_ma20_t0 = np.full(n_s, np.nan, dtype=np.float32)
    c_ma60_t0 = np.full(n_s, np.nan, dtype=np.float32)
    dist_hi250_t0 = np.full(n_s, np.nan, dtype=np.float32)
    list_days_t0 = np.zeros(n_s, dtype=np.int32)
    adj_close_t0 = np.full(n_s, np.nan, dtype=np.float64)

    for i, r in enumerate(snap.itertuples(index=False)):
        c6 = r.c6
        fdt = first_dt_map.get(c6)
        if fdt is not None:
            list_days_t0[i] = int((pd.Timestamp("2026-11-27") - pd.Timestamp(fdt)).days * 0.66)
        st = pre_stats.get(c6)
        if st is None:
            continue
        n_bars, last_dt, ac_prev, cl_prev, r5, r20, r60, a20, a5, s9, s19, s59, hi250 = st
        # More exact list_days if listed after 2025-07-01
        if fdt is not None and fdt >= "2025-07-01":
            list_days_t0[i] = n_bars
        ret_5d_pre[i] = r5
        ret_20d_pre[i] = r20
        ret_60d_pre[i] = r60
        amt20_pre_yi[i] = a20
        if np.isfinite(a20) and a20 > 0 and np.isfinite(r.amount_yi):
            vol_spike_t0[i] = r.amount_yi / a20
        if np.isfinite(r.close) and np.isfinite(r.prev_close) and r.prev_close > 0:
            ac_today = ac_prev * (r.close / r.prev_close)
            adj_close_t0[i] = ac_today
            if np.isfinite(s9):
                ma10_raw = (s9 + ac_today) / 10.0
                # Convert adj ma10 back to unadjusted today scale
                ma10_t0[i] = r.close * (ma10_raw / ac_today) if ac_today > 0 else np.nan
            if np.isfinite(s19):
                m20 = (s19 + ac_today) / 20.0
                c_ma20_t0[i] = ac_today / m20 - 1.0
                ma20_t0[i] = r.close * (m20 / ac_today) if ac_today > 0 else np.nan
            if np.isfinite(s59):
                m60 = (s59 + ac_today) / 60.0
                c_ma60_t0[i] = ac_today / m60 - 1.0
            if np.isfinite(hi250) and hi250 > 0:
                hi_now = max(hi250, ac_prev * (r.high / r.prev_close)) if np.isfinite(r.high) else hi250
                dist_hi250_t0[i] = ac_today / hi_now - 1.0

    snap["ret_t0"] = (snap["pct_chg"] / 100.0).astype(np.float32)
    snap["ret_5d_pre"] = ret_5d_pre
    snap["ret_20d_pre"] = ret_20d_pre
    snap["ret_60d_pre"] = ret_60d_pre
    snap["amt20_pre_yi"] = amt20_pre_yi
    snap["vol_spike_t0"] = vol_spike_t0
    snap["ma10_t0_px"] = ma10_t0
    snap["ma20_t0_px"] = ma20_t0
    snap["c_ma20_t0"] = c_ma20_t0
    snap["c_ma60_t0"] = c_ma60_t0
    snap["dist_hi250_t0"] = dist_hi250_t0
    snap["list_days_t0"] = list_days_t0
    snap["up_sh_t0"] = np.where(
        snap["prev_close"] > 0,
        (snap["high"] - np.maximum(snap["open"], snap["close"])) / snap["prev_close"],
        0.0,
    ).astype(np.float32)

    lim_t0 = np.where(snap["is_bj"] == 1, 0.30, np.where(snap["is_20cm"] == 1, 0.20, 0.10))
    snap["is_zt_t0"] = ((snap["ret_t0"] >= lim_t0 - 0.004) & (snap["close"] >= snap["high"] - 0.01)).astype(np.int8)

    # Attach latest PIT Fundamentals (<= 2026-11-27)
    print("[TODAY-FEAT] Attaching latest PIT fundamentals, holdings, SW3, LHB, IR...", flush=True)
    fin = pd.read_parquet(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "YSTZ", "SJLTZ", "XSMLL", "WEIGHTAVG_ROE", "data_source"],
    )
    fin["c6"] = fin["SECURITY_CODE"].astype(str).str.zfill(6)
    fin["ntc"] = pd.to_datetime(fin["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fin["rpt"] = pd.to_datetime(fin["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    fin["_prio"] = np.where(fin["data_source"] == "RPT_LICO_FN_CPD", 0, 1)
    fin = fin[fin["ntc"] <= "2026-11-27"].sort_values(["c6", "rpt", "_prio", "ntc"]).drop_duplicates(["c6"], keep="last")

    ts = pd.read_parquet(
        DATA_DIR / "a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "TOTAL_SHARES_PIT", "gross_margin", "rev_yoy", "np_yoy", "contract_liab_yoy", "ocf_to_ni"],
    )
    ts["c6"] = ts["code"].astype(str).str.zfill(6)
    ts["ntc"] = ts["NOTICE_DATE"].astype(str).str.slice(0, 10)
    ts["rpt"] = ts["report_date"].astype(str).str.slice(0, 10)
    ts = ts[ts["ntc"] <= "2026-11-27"].sort_values(["c6", "rpt", "ntc"]).drop_duplicates(["c6", "rpt"], keep="last").reset_index(drop=True)
    ts["yr"] = ts["rpt"].str.slice(0, 4).astype(np.int32)
    ts["qm"] = ts["rpt"].str.slice(5, 7).astype(np.int32) // 3
    ded_yoy_map = {}
    np_ttm_map = {}
    latest_ts = {}
    for c6, g in ts.groupby("c6", sort=False):
        hm = {(int(r.yr), int(r.qm)): (r.PARENT_NETPROFIT, r.DEDUCT_PARENT_NETPROFIT) for r in g.itertuples(index=False)}
        last_r = g.iloc[-1]
        yr, qm = int(last_r["yr"]), int(last_r["qm"])
        d_yoy = np.nan
        if pd.notna(last_r["DEDUCT_PARENT_NETPROFIT"]) and (yr - 1, qm) in hm:
            p_ded = hm[(yr - 1, qm)][1]
            if pd.notna(p_ded) and abs(p_ded) >= 1e6 and p_ded > 0:
                d_yoy = float(np.clip((last_r["DEDUCT_PARENT_NETPROFIT"] / p_ded - 1.0) * 100.0, -200.0, 500.0))
        np_ttm = np.nan
        if qm == 4:
            np_ttm = last_r["PARENT_NETPROFIT"]
        elif (yr - 1, 4) in hm and (yr - 1, qm) in hm:
            fy, sq = hm[(yr - 1, 4)][0], hm[(yr - 1, qm)][0]
            if pd.notna(last_r["PARENT_NETPROFIT"]) and pd.notna(fy) and pd.notna(sq):
                np_ttm = last_r["PARENT_NETPROFIT"] + fy - sq
        latest_ts[c6] = (
            str(last_r["rpt"]),
            float(last_r["rev_yoy"] * 100.0) if pd.notna(last_r["rev_yoy"]) else np.nan,
            float(last_r["np_yoy"] * 100.0) if pd.notna(last_r["np_yoy"]) else np.nan,
            d_yoy,
            float(last_r["gross_margin"] * 100.0) if pd.notna(last_r["gross_margin"]) else np.nan,
            float(last_r["contract_liab_yoy"] * 100.0) if pd.notna(last_r["contract_liab_yoy"]) else np.nan,
            float(last_r["ocf_to_ni"]) if pd.notna(last_r["ocf_to_ni"]) else np.nan,
            float(np_ttm / 1e8) if pd.notna(np_ttm) else np.nan,
        )

    fin_map = fin.set_index("c6").to_dict("index")
    snap["rpt_date_latest"] = [latest_ts.get(c, ("",))[0] for c in snap["c6"]]
    snap["rev_yoy"] = [fin_map[c]["YSTZ"] if (c in fin_map and pd.notna(fin_map[c]["YSTZ"])) else latest_ts.get(c, (None, np.nan))[1] for c in snap["c6"]]
    snap["np_yoy"] = [fin_map[c]["SJLTZ"] if (c in fin_map and pd.notna(fin_map[c]["SJLTZ"])) else latest_ts.get(c, (None, np.nan, np.nan))[2] for c in snap["c6"]]
    snap["deduct_np_yoy"] = [latest_ts.get(c, (None, np.nan, np.nan, np.nan))[3] for c in snap["c6"]]
    snap["gross_margin"] = [fin_map[c]["XSMLL"] if (c in fin_map and pd.notna(fin_map[c]["XSMLL"])) else latest_ts.get(c, (None, np.nan, np.nan, np.nan, np.nan))[4] for c in snap["c6"]]
    snap["roe"] = [fin_map[c]["WEIGHTAVG_ROE"] if c in fin_map else np.nan for c in snap["c6"]]
    snap["contract_liab_yoy"] = [latest_ts.get(c, (None, np.nan, np.nan, np.nan, np.nan, np.nan))[5] for c in snap["c6"]]
    snap["ocf_to_ni"] = [latest_ts.get(c, (None,)*7)[6] for c in snap["c6"]]
    snap["np_ttm_yi"] = [latest_ts.get(c, (None,)*8)[7] for c in snap["c6"]]

    # Preannouncements (last 90 calendar days <= 2026-11-27)
    pred = pd.read_parquet(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER"],
    )
    pred["c6"] = pred["SECURITY_CODE"].astype(str).str.zfill(6)
    pred["ntc"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[(pred["ntc"] <= "2026-11-27") & (pred["ntc"] >= "2026-08-27")].copy()
    prio_map = {"归属于上市公司股东的净利润": 0, "净利润": 1, "扣除非经常性损益后的净利润": 2}
    pred["_fp"] = pred["PREDICT_FINANCE"].map(prio_map).fillna(9)
    pred = pred[pred["_fp"] <= 2].sort_values(["c6", "ntc", "_fp"]).drop_duplicates("c6", keep="last")
    pred["amp_mid"] = (pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0
    pred["amp_mid"] = pred["amp_mid"].fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"])
    pos_types = {"预增", "略增", "扭亏", "续盈", "减亏"}
    pre_map = pred.set_index("c6").to_dict("index")
    snap["pos_preann_90d"] = [1 if (c in pre_map and pre_map[c]["PREDICT_TYPE"] in pos_types) else 0 for c in snap["c6"]]
    snap["preann_type"] = [pre_map[c]["PREDICT_TYPE"] if c in pre_map else "" for c in snap["c6"]]
    snap["preann_amp_mid"] = [pre_map[c]["amp_mid"] if c in pre_map else np.nan for c in snap["c6"]]

    # PEG (G3 = deduct_np_yoy or np_yoy; G1 = preann_amp_mid; compute PE directly from live total_mv_yi / PIT np_ttm_yi first)
    pe_use = np.where(snap["np_ttm_yi"].notna() & (snap["np_ttm_yi"] > 0.01), snap["total_mv_yi"] / snap["np_ttm_yi"],
                      np.where(snap["pe_ttm"].notna() & (snap["pe_ttm"] > 0), snap["pe_ttm"], np.nan))
    g_val = np.where(snap["deduct_np_yoy"].notna(), snap["deduct_np_yoy"], snap["np_yoy"])
    g_src = np.where(snap["deduct_np_yoy"].notna(), "G3_deduct", np.where(snap["np_yoy"].notna(), "G3_np", ""))
    # Use G1 preann if pos_preann_90d and preann_amp_mid > 0 and G3 missing or preann newer
    use_g1 = (snap["pos_preann_90d"] == 1) & snap["preann_amp_mid"].notna() & (snap["preann_amp_mid"] >= 5.0) & (~np.isfinite(g_val))
    g_val = np.where(use_g1, snap["preann_amp_mid"], g_val)
    g_src = np.where(use_g1, "G1_preann", g_src)
    snap["pe_use"] = pe_use.astype(np.float32)
    snap["g_pct"] = g_val.astype(np.float32)
    snap["g_src"] = g_src
    snap["peg_t0"] = np.where((pe_use > 0) & np.isfinite(g_val) & (g_val >= 5.0), np.clip(pe_use / np.minimum(g_val, 300.0), 0.02, 20.0), np.nan).astype(np.float32)

    # Mutual Fund Holdings (2026Q3 pit_avail_date == 2026-11-01 <= 2026-11-27)
    fh = pd.read_parquet(DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet")
    fh["c6"] = fh["code"].astype(str).str.zfill(6)
    fh = fh[fh["pit_avail_date"] <= "2026-11-27"].sort_values(["c6", "report_date"]).copy()
    fh["is_full_rpt"] = fh["report_date"].str.slice(5, 7).isin(["06", "12"]).astype(np.int8)
    fh = fh.sort_values(["c6", "is_full_rpt", "report_date"]).reset_index(drop=True)
    fh["fund_cnt_scope_chg"] = fh.groupby(["c6", "is_full_rpt"], sort=False)["fund_cnt"].diff()
    fh["hold_pct_scope_chg"] = fh.groupby(["c6", "is_full_rpt"], sort=False)["hold_pct_float"].diff()
    fh_last = fh.sort_values(["c6", "report_date"]).drop_duplicates("c6", keep="last").set_index("c6").to_dict("index")
    snap["fh_report_date"] = [fh_last[c]["report_date"] if c in fh_last else "" for c in snap["c6"]]
    snap["fund_cnt"] = [fh_last[c]["fund_cnt"] if c in fh_last else 0 for c in snap["c6"]]
    snap["hold_pct_float"] = [fh_last[c]["hold_pct_float"] if c in fh_last else 0.0 for c in snap["c6"]]
    snap["fund_cnt_yoy"] = [fh_last[c]["fund_cnt_yoy"] if c in fh_last else np.nan for c in snap["c6"]]
    snap["hold_pct_yoy"] = [fh_last[c]["hold_pct_float_yoy"] if c in fh_last else np.nan for c in snap["c6"]]
    snap["fund_cnt_scope_chg"] = [fh_last[c]["fund_cnt_scope_chg"] if c in fh_last else np.nan for c in snap["c6"]]
    snap["hold_pct_scope_chg"] = [fh_last[c]["hold_pct_scope_chg"] if c in fh_last else np.nan for c in snap["c6"]]

    # Shenwan L3
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet", columns=["code", "sw1", "sw2", "sw3", "start_date"])
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw = sw[sw["start_date"] <= "2026-11-27"].sort_values(["c6", "start_date"]).drop_duplicates("c6", keep="last").set_index("c6").to_dict("index")
    snap["sw1"] = [sw[c]["sw1"] if c in sw else "" for c in snap["c6"]]
    snap["sw2"] = [sw[c]["sw2"] if c in sw else "" for c in snap["c6"]]
    snap["sw3"] = [sw[c]["sw3"] if c in sw else "" for c in snap["c6"]]

    # Sector aggregations for today 2026-11-27 (tradable non-ST stocks listed >= 60d)
    trd = snap[(snap["is_tradable"] == 1) & (snap["is_st_live"] == 0) & (snap["list_days_t0"] >= 60) & (snap["sw3"] != "")].copy()
    sw3_agg = trd.groupby(["sw1", "sw2", "sw3"], as_index=False).agg(
        n_stk=("c6", "count"),
        ew_pct=("pct_chg", "mean"),
        med_pct=("pct_chg", "median"),
        tot_amt_yi=("amount_yi", "sum"),
        med_spike=("vol_spike_t0", "median"),
        zt_cnt=("is_zt_t0", "sum"),
    )
    # mcap-weighted pct_chg per sw3
    trd["w_ret"] = trd["pct_chg"] * trd["float_mv_yi"].fillna(0)
    sw3_w = trd.groupby("sw3", as_index=False).agg(w_sum=("w_ret", "sum"), mv_sum=("float_mv_yi", "sum"))
    sw3_w["mcap_pct"] = np.where(sw3_w["mv_sum"] > 0, sw3_w["w_sum"] / sw3_w["mv_sum"], np.nan)
    sw3_agg = sw3_agg.merge(sw3_w[["sw3", "mcap_pct"]], on="sw3", how="left")

    sw2_agg = trd.groupby(["sw1", "sw2"], as_index=False).agg(
        n_stk=("c6", "count"),
        ew_pct=("pct_chg", "mean"),
        med_pct=("pct_chg", "median"),
        tot_amt_yi=("amount_yi", "sum"),
        med_spike=("vol_spike_t0", "median"),
        zt_cnt=("is_zt_t0", "sum"),
    )
    sw2_w = trd.groupby("sw2", as_index=False).agg(w_sum=("w_ret", "sum"), mv_sum=("float_mv_yi", "sum"))
    sw2_w["mcap_pct"] = np.where(sw2_w["mv_sum"] > 0, sw2_w["w_sum"] / sw2_w["mv_sum"], np.nan)
    sw2_agg = sw2_agg.merge(sw2_w[["sw2", "mcap_pct"]], on="sw2", how="left")

    # Rank SW3 on today (n_stk >= 5)
    sw3_big = sw3_agg[sw3_agg["n_stk"] >= 5].copy()
    sw3_big["sw3_ret_rank_pct"] = sw3_big["ew_pct"].rank(pct=True, ascending=True).astype(np.float32)
    snap = snap.merge(sw3_big[["sw3", "n_stk", "ew_pct", "med_spike", "sw3_ret_rank_pct"]].rename(
        columns={"n_stk": "sw3_n", "ew_pct": "sw3_ew_pct_t0", "med_spike": "sw3_med_spike_t0"}
    ), on="sw3", how="left")
    snap["in_sw3_rank_pct"] = np.where(
        snap["sw3_n"].fillna(0) >= 5,
        snap.groupby("sw3")["ret_t0"].rank(pct=True, ascending=True),
        np.nan,
    ).astype(np.float32)

    # Top 8 SW2 & SW3 by composite (ew_pct + spike) with n_stk >= 5 & tot_amt_yi >= 50
    top8_sw3 = sw3_big[sw3_big["tot_amt_yi"] >= 30].sort_values(["ew_pct", "mcap_pct"], ascending=False).head(12)
    top8_sw2 = sw2_agg[(sw2_agg["n_stk"] >= 8) & (sw2_agg["tot_amt_yi"] >= 50)].sort_values(["ew_pct", "mcap_pct"], ascending=False).head(12)
    with open(OUT_DIR / "today_20261127_top_sectors.json", "w", encoding="utf-8") as f:
        json.dump({
            "top_sw3": top8_sw3.round(2).to_dict("records"),
            "top_sw2": top8_sw2.round(2).to_dict("records"),
        }, f, indent=2, ensure_ascii=False)

    # LHB 60d inst net buy (ending 2026-11-26)
    lb = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET"])
    ls = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET"])
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb = lhb[lhb["OPERATEDEPT_NAME"].fillna("").str.contains("机构专用", regex=False)].copy()
    lhb["dt"] = lhb["TRADE_DATE"].astype(str).str.slice(0, 10)
    lhb = lhb[(lhb["dt"] >= "2026-08-28") & (lhb["dt"] <= "2026-11-26")].copy()
    lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str.zfill(6)
    lhb = lhb.drop_duplicates(["dt", "c6", "OPERATEDEPT_NAME", "BUY", "SELL"])
    lhb["net_val"] = lhb["NET"].fillna(lhb["BUY"].fillna(0) - lhb["SELL"].fillna(0))
    lhb_sum = lhb.groupby("c6")["net_val"].sum().to_dict()
    snap["lhb_inst_net_60d_yi"] = [float(lhb_sum.get(c, 0.0) / 1e8) for c in snap["c6"]]

    # IR QA 60d count (<= 2026-11-27 15:00)
    conn_ir = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_ir_qa_5y_pit.db'}?mode=ro", uri=True)
    ir_rows = conn_ir.execute(
        "SELECT sec_code, COUNT(*) FROM ir_qa WHERE pub_datetime_cst >= '2026-08-28 00:00:00' AND pub_datetime_cst < '2026-11-27 15:00:00' GROUP BY sec_code"
    ).fetchall()
    conn_ir.close()
    ir_map = {str(c).zfill(6): int(cnt) for c, cnt in ir_rows}
    snap["ir_cnt_60d"] = [ir_map.get(c, 0) for c in snap["c6"]]

    # Flash News mention count (2026-09-10 .. 2026-11-11) using batched C-regex
    import re
    from collections import Counter
    conn_fn = sqlite3.connect(f"file:{DATA_DIR / 'flash_news_5y_pit.db'}?mode=ro", uri=True)
    fn_rows = conn_fn.execute(
        "SELECT title, content FROM flash_news WHERE pub_datetime_cst >= '2026-09-10 00:00:00'"
    ).fetchall()
    conn_fn.close()
    blob = "\n".join(f"{t or ''} {c or ''}" for t, c in fn_rows)
    clean_names = [str(nm).replace("*ST", "").replace("ST", "").replace(" ", "").strip() for nm in snap["name"]]
    uniq_names = sorted({nm for nm in clean_names if len(nm) >= 2}, key=len, reverse=True)
    cnt_nm = Counter()
    for i in range(0, len(uniq_names), 500):
        pat = re.compile("|".join(re.escape(x) for x in uniq_names[i:i + 500]))
        cnt_nm.update(pat.findall(blob))
    snap["flash_news_60d"] = [cnt_nm.get(nm, 0) if len(nm) >= 2 else 0 for nm in clean_names]
    del fn_rows, blob, cnt_nm

    out_p = OUT_DIR / "today_20261127_features.parquet"
    snap.to_parquet(out_p, index=False, compression="snappy")
    print(f"[TODAY-FEAT] Saved {out_p} ({len(snap)} rows) in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    print("\n=== Top 10 SW3 Sectors on 2026-11-27 (n>=5, amt>=30亿) ===")
    print(top8_sw3.head(10)[["sw1", "sw2", "sw3", "n_stk", "ew_pct", "mcap_pct", "tot_amt_yi", "med_spike", "zt_cnt"]].round(2).to_string(index=False))
    print("\n=== Top 10 SW2 Sectors on 2026-11-27 (n>=8, amt>=50亿) ===")
    print(top8_sw2.head(10)[["sw1", "sw2", "n_stk", "ew_pct", "mcap_pct", "tot_amt_yi", "med_spike", "zt_cnt"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
