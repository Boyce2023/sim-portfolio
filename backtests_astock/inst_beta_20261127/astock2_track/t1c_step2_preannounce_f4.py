#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1C Step 2 (Year-by-Year Streaming < 0.7 GB Peak RSS):
Build Family F4 (Earnings Preannouncement Catalyst, Surprise Acceleration & Sector Prosperity Resonance, 28 factors).
Strict PIT NOTICE_DATE < trade_date. Zero yfinance / Zero akshare.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TRACK_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track")
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

import t1c_common as cm

POS_TYPES = {"预增", "略增", "扭亏", "续盈", "减亏"}
STRONG_POS_TYPES = {"预增", "扭亏"}
NEG_TYPES = {"预减", "略减", "首亏", "续亏", "增亏"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    args = ap.parse_args()
    cutoff = args.cutoff
    tag = cm.tag_for_cutoff(cutoff)
    t0 = time.time()

    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    n_cal = len(cal_dates)

    pred = pd.read_parquet(cm.DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet")
    pred["c6"] = pred["SECURITY_CODE"].astype(str).str.zfill(6)
    pred["ntc_str"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred["rpt_str"] = pd.to_datetime(pred["REPORT_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[pred["ntc_str"] < cutoff].copy()
    pred["avail_idx"] = cm.map_notice_date_to_avail_idx(pred["NOTICE_DATE"], cal_dates)
    pred = pred[pred["avail_idx"] < n_cal].copy()

    pred["amp_mid"] = ((pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0).fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"])
    pred["amt_mid"] = ((pred["PREDICT_AMT_LOWER"] + pred["PREDICT_AMT_UPPER"]) / 2.0).fillna(pred["PREDICT_AMT_LOWER"]).fillna(pred["PREDICT_AMT_UPPER"])
    pred["tightness"] = 1.0 / (1.0 + (pred["ADD_AMP_UPPER"] - pred["ADD_AMP_LOWER"]).abs().fillna(50.0) / np.maximum(pred["amp_mid"].abs().fillna(20.0), 20.0))

    np_prio = {"归属于上市公司股东的净利润": 0, "净利润": 1, "扣除非经常性损益后的净利润": 2}
    p_np = pred[pred["PREDICT_FINANCE"].isin(np_prio.keys())].copy()
    p_np["_prio"] = p_np["PREDICT_FINANCE"].map(np_prio).astype(np.int8)
    p_np = p_np.sort_values(["c6", "avail_idx", "_prio", "rpt_str"]).drop_duplicates(["c6", "avail_idx"], keep="first").reset_index(drop=True)

    p_ded = pred[pred["PREDICT_FINANCE"] == "扣除非经常性损益后的净利润"].sort_values(["c6", "avail_idx", "rpt_str"]).drop_duplicates(["c6", "avail_idx"], keep="last")
    p_rev = pred[pred["PREDICT_FINANCE"].isin(["营业收入", "扣除后营业收入", "主营业务收入"])].sort_values(["c6", "avail_idx", "rpt_str"]).drop_duplicates(["c6", "avail_idx"], keep="last")

    fin = pd.read_parquet(cm.DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
                          columns=["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "PARENT_NETPROFIT", "SJLTZ", "BASIC_EPS"])
    fin["c6"] = fin["SECURITY_CODE"].astype(str).str.zfill(6)
    fin["ntc_str"] = pd.to_datetime(fin["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fin["rpt_str"] = pd.to_datetime(fin["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    fin = fin[fin["ntc_str"] < cutoff].sort_values(["c6", "ntc_str", "rpt_str"]).copy()
    fin["avail_idx"] = cm.map_notice_date_to_avail_idx(fin["NOTICE_DATE"], cal_dates)
    fin = fin[fin["avail_idx"] < n_cal].copy()
    fin["qm"] = fin["rpt_str"].str.slice(5, 7).astype(np.int32) // 3
    fin_fy = fin[fin["qm"] == 4][["c6", "avail_idx", "PARENT_NETPROFIT"]].rename(columns={"PARENT_NETPROFIT": "last_fy_np"})
    fin_latest = fin[["c6", "avail_idx", "SJLTZ", "PARENT_NETPROFIT", "BASIC_EPS"]].drop_duplicates(["c6", "avail_idx"], keep="last").sort_values(["avail_idx", "c6"])

    p_np = p_np.sort_values(["avail_idx", "c6"])
    p_np = pd.merge_asof(p_np, fin_latest.rename(columns={"SJLTZ": "act_sjltz", "PARENT_NETPROFIT": "act_np", "BASIC_EPS": "act_eps"}),
                         on="avail_idx", by="c6", direction="backward")
    p_np = pd.merge_asof(p_np, fin_fy.sort_values(["avail_idx", "c6"]), on="avail_idx", by="c6", direction="backward")
    p_qm = p_np["rpt_str"].str.slice(5, 7).astype(np.int32) // 3
    rest_yr = np.where(p_qm == 4, 0.0, p_np["last_fy_np"].fillna(0.0) - p_np["PREYEAR_SAME_PERIOD"].fillna(0.0))
    p_np["implied_np_ttm"] = np.where(
        p_qm == 4, p_np["amt_mid"],
        np.where(p_np["last_fy_np"].notna() & p_np["PREYEAR_SAME_PERIOD"].notna(), p_np["amt_mid"] + rest_yr, p_np["amt_mid"] * (4.0 / np.maximum(p_qm, 1)))
    )
    p_np["is_pos"] = p_np["PREDICT_TYPE"].isin(POS_TYPES).astype(np.float32)
    p_np["is_strong_pos"] = p_np["PREDICT_TYPE"].isin(STRONG_POS_TYPES).astype(np.float32)
    p_np["is_turnaround"] = (p_np["PREDICT_TYPE"] == "扭亏").astype(np.float32)
    p_np["is_neg"] = p_np["PREDICT_TYPE"].isin(NEG_TYPES).astype(np.float32)
    p_np["surprise_vs_sjltz"] = np.clip(p_np["amp_mid"] - p_np["act_sjltz"], -300.0, 500.0)

    pos_ev = {k: np.sort(g.loc[g["is_pos"] > 0, "avail_idx"].to_numpy(dtype=np.int32)) for k, g in p_np.groupby("c6", sort=False) if (g["is_pos"] > 0).any()}
    spos_ev = {k: np.sort(g.loc[g["is_strong_pos"] > 0, "avail_idx"].to_numpy(dtype=np.int32)) for k, g in p_np.groupby("c6", sort=False) if (g["is_strong_pos"] > 0).any()}
    turn_ev = {k: np.sort(g.loc[g["is_turnaround"] > 0, "avail_idx"].to_numpy(dtype=np.int32)) for k, g in p_np.groupby("c6", sort=False) if (g["is_turnaround"] > 0).any()}
    neg_ev = {k: np.sort(g.loc[g["is_neg"] > 0, "avail_idx"].to_numpy(dtype=np.int32)) for k, g in p_np.groupby("c6", sort=False) if (g["is_neg"] > 0).any()}

    p_np_s = p_np[["c6", "avail_idx", "amp_mid", "ADD_AMP_LOWER", "ADD_AMP_UPPER", "tightness", "surprise_vs_sjltz", "implied_np_ttm", "act_np", "act_eps"]].sort_values(["avail_idx", "c6"])
    p_ded_s = p_ded[["c6", "avail_idx", "amp_mid"]].rename(columns={"avail_idx": "ded_idx", "amp_mid": "ded_amp_mid"}).sort_values(["ded_idx", "c6"])
    p_rev_s = p_rev[["c6", "avail_idx", "amp_mid"]].rename(columns={"avail_idx": "rev_idx", "amp_mid": "rev_amp_mid"}).sort_values(["rev_idx", "c6"])
    del pred, fin, fin_fy, fin_latest, p_np, p_ded, p_rev; gc.collect()

    u_path = cm.CACHE_DIR / f"univ_{tag}.parquet"
    u_cols = ["dt", "date_idx", "c6", "close_t1", "oshare_t1", "ret_20d_t1", "sw1_id", "sw2_id"]
    out_p = cm.CACHE_DIR / f"fam_f4_{tag}.parquet"
    writer = None

    for yr in range(2015, int(cutoff[:4]) + 1):
        univ = pd.read_parquet(u_path, columns=u_cols, filters=[("dt", ">=", f"{yr}-01-01"), ("dt", "<=", f"{yr}-12-31")]).reset_index(drop=True)
        if univ.empty: continue
        nu = len(univ)
        uc6 = univ["c6"].to_numpy(); udi = univ["date_idx"].to_numpy(dtype=np.int32)
        ord_i = np.lexsort((udi, uc6)); uc6_s = uc6[ord_i]; udi_s = udi[ord_i]

        def count_win(ev_map, wins):
            res = {w: np.zeros(nu, dtype=np.float32) for w in wins}
            i = 0
            while i < nu:
                c = uc6_s[i]; j = i + 1
                while j < nu and uc6_s[j] == c: j += 1
                evs = ev_map.get(c)
                if evs is not None and len(evs) > 0:
                    ds = udi_s[i:j]
                    hi = np.searchsorted(evs, ds, side="right")
                    for w in wins:
                        lo = np.searchsorted(evs, ds - w + 1, side="left")
                        res[w][ord_i[i:j]] = (hi > lo).astype(np.float32)
                i = j
            return res

        pw = count_win(pos_ev, (5, 10, 20, 60))
        spw = count_win(spos_ev, (10, 20, 60))
        tw = count_win(turn_ev, (20, 60))
        nw = count_win(neg_ev, (20, 60))

        u_key = pd.DataFrame({"_row": np.arange(nu, dtype=np.int32), "date_idx": udi, "c6": uc6}).sort_values(["date_idx", "c6"])
        m_np = pd.merge_asof(u_key, p_np_s, left_on="date_idx", right_on="avail_idx", by="c6", direction="backward").sort_values("_row").reset_index(drop=True)
        m_ded = pd.merge_asof(u_key, p_ded_s, left_on="date_idx", right_on="ded_idx", by="c6", direction="backward").sort_values("_row").reset_index(drop=True)
        m_rev = pd.merge_asof(u_key, p_rev_s, left_on="date_idx", right_on="rev_idx", by="c6", direction="backward").sort_values("_row").reset_index(drop=True)

        age_np = udi - m_np["avail_idx"].to_numpy(dtype=np.float64)
        act90 = np.isfinite(age_np) & (age_np <= 90.0); act60 = np.isfinite(age_np) & (age_np <= 60.0)
        age_ded = udi - m_ded["ded_idx"].to_numpy(dtype=np.float64)
        age_rev = udi - m_rev["rev_idx"].to_numpy(dtype=np.float64)

        df4 = pd.DataFrame({"dt": univ["dt"].to_numpy(), "c6": uc6})
        df4["f4_pre_pos_5d"] = pw[5]; df4["f4_pre_pos_10d"] = pw[10]; df4["f4_pre_pos_20d"] = pw[20]; df4["f4_pre_pos_60d"] = pw[60]
        df4["f4_pre_spos_10d"] = spw[10]; df4["f4_pre_spos_20d"] = spw[20]; df4["f4_pre_spos_60d"] = spw[60]
        df4["f4_pre_turnaround_20d"] = tw[20]; df4["f4_pre_turnaround_60d"] = tw[60]
        df4["f4_pre_neg_20d"] = nw[20]; df4["f4_pre_neg_60d"] = nw[60]
        df4["f4_pre_days_since"] = np.where(act90, age_np, np.nan).astype(np.float32)

        amp_mid = np.where(act90, np.clip(m_np["amp_mid"].to_numpy(dtype=np.float64), -200.0, 500.0), np.nan)
        df4["f4_pre_amp_mid"] = amp_mid.astype(np.float32)
        df4["f4_pre_amp_low"] = np.where(act90, np.clip(m_np["ADD_AMP_LOWER"].to_numpy(dtype=np.float64), -200.0, 500.0), np.nan).astype(np.float32)
        df4["f4_pre_amp_high"] = np.where(act90, np.clip(m_np["ADD_AMP_UPPER"].to_numpy(dtype=np.float64), -200.0, 500.0), np.nan).astype(np.float32)
        df4["f4_pre_surprise_vs_act"] = np.where(act90, m_np["surprise_vs_sjltz"].to_numpy(dtype=np.float32), np.nan).astype(np.float32)
        df4["f4_pre_range_tightness"] = np.where(act90, m_np["tightness"].to_numpy(dtype=np.float32), np.nan).astype(np.float32)
        df4["f4_pre_deduct_amp_mid"] = np.where(np.isfinite(age_ded) & (age_ded <= 90.0), np.clip(m_ded["ded_amp_mid"].to_numpy(dtype=np.float64), -200.0, 500.0), np.nan).astype(np.float32)
        df4["f4_pre_rev_amp_mid"] = np.where(np.isfinite(age_rev) & (age_rev <= 90.0), np.clip(m_rev["rev_amp_mid"].to_numpy(dtype=np.float64), -100.0, 500.0), np.nan).astype(np.float32)

        act_np = m_np["act_np"].to_numpy(dtype=np.float64); act_eps = m_np["act_eps"].to_numpy(dtype=np.float64)
        osh = univ["oshare_t1"].to_numpy(dtype=np.float64)
        sh_est = np.where(np.isfinite(act_np) & np.isfinite(act_eps) & (np.abs(act_eps) >= 0.01) & (act_np * act_eps > 0), act_np / act_eps, osh)
        tot_mv = univ["close_t1"].to_numpy(dtype=np.float64) * np.maximum(sh_est, osh)
        imp_np = np.where(act90, m_np["implied_np_ttm"].to_numpy(dtype=np.float64), np.nan)
        imp_ep = np.where((tot_mv > 0) & np.isfinite(imp_np), np.clip(imp_np / tot_mv, -1.0, 0.5), np.nan)
        imp_pe = np.where(imp_ep > 0.002, np.clip(1.0 / imp_ep, 1.0, 300.0), np.nan)
        df4["f4_pre_implied_ep_a12"] = imp_ep.astype(np.float32)
        df4["f4_pre_implied_pe_a12"] = imp_pe.astype(np.float32)
        df4["f4_pre_implied_peg"] = np.where((imp_pe > 0) & (amp_mid >= 5.0), np.clip(imp_pe / np.clip(amp_mid, 5.0, 250.0), 0.05, 10.0), np.nan).astype(np.float32)

        ts = pd.DataFrame({
            "di": udi, "sw1": univ["sw1_id"].to_numpy(), "sw2": univ["sw2_id"].to_numpy(),
            "p20": df4["f4_pre_pos_20d"], "p60": df4["f4_pre_pos_60d"],
            "n20": df4["f4_pre_neg_20d"], "amp60": np.where(act60, amp_mid, np.nan),
        })
        df4["f4_sw2_pre_pos_rate_20d"] = ts.groupby(["di", "sw2"], sort=False)["p20"].transform("mean").to_numpy(dtype=np.float32)
        df4["f4_sw2_pre_pos_rate_60d"] = ts.groupby(["di", "sw2"], sort=False)["p60"].transform("mean").to_numpy(dtype=np.float32)
        df4["f4_sw1_pre_pos_rate_20d"] = ts.groupby(["di", "sw1"], sort=False)["p20"].transform("mean").to_numpy(dtype=np.float32)
        n20r = ts.groupby(["di", "sw2"], sort=False)["n20"].transform("mean").to_numpy(dtype=np.float32)
        df4["f4_sw2_pre_net_rate_20d"] = (df4["f4_sw2_pre_pos_rate_20d"] - n20r).astype(np.float32)
        df4["f4_sw2_pre_med_amp_60d"] = ts.groupby(["di", "sw2"], sort=False)["amp60"].transform("median").to_numpy(dtype=np.float32)
        df4["f4_pre_resonate_lag"] = (df4["f4_sw2_pre_net_rate_20d"] * (-np.clip(univ["ret_20d_t1"].to_numpy(dtype=np.float32), -0.5, 0.8))).astype(np.float32)

        tbl = pa.Table.from_pandas(df4, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out_p, tbl.schema, compression="snappy")
        writer.write_table(tbl, row_group_size=150_000)
        del univ, u_key, m_np, m_ded, m_rev, ts, df4, tbl
        pa.default_memory_pool().release_unused()
        gc.collect()

    if writer: writer.close()
    cm.check_mem_guard("Step2 saved F4")
    print(f"[1C-Step2] ALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
