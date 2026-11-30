#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1C Step 1 (Subprocess-Isolated 16-Shard + Yearly Streaming < 1.1 GB Peak RSS):
Build Family F1 (Growth & Acceleration), Family F2 (Quality, Margin Inflection & Anti-Trap),
and Family F3 (Dynamic Valuation, Buyer PEG, Non-PE OLS Residual & ERP).
Strict PIT NOTICE_DATE < trade_date. Zero yfinance / Zero akshare.
"""
import argparse
import gc
import json
import multiprocessing as mp
import shutil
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

N_SHARDS = 24


def load_cn10y_daily(cal_dates: np.ndarray, cutoff: str) -> np.ndarray:
    p1 = pd.read_parquet(
        cm.ROOT / "output/china_policy_macro_rd027_20261125/data_pillars/pillar1_market_breadth_daily.parquet",
        columns=["date", "cn10y_eod"],
    )
    p1["dt"] = pd.to_datetime(p1["date"]).dt.strftime("%Y-%m-%d")
    p1 = p1[(p1["dt"] < cutoff) & p1["cn10y_eod"].notna()].sort_values("dt")[["dt", "cn10y_eod"]]

    bzu = pd.read_parquet(
        cm.SIM / "backtests_astock2/china_policy_macro_rd027/raw_cache/bond_zh_us_rate.parquet",
        columns=["日期", "中国国债收益率10年"],
    )
    bzu["dt"] = pd.to_datetime(bzu["日期"]).dt.strftime("%Y-%m-%d")
    bzu = bzu[(bzu["dt"] < cutoff) & bzu["中国国债收益率10年"].notna()].rename(columns={"中国国债收益率10年": "cn10y_eod"})[["dt", "cn10y_eod"]]

    comb = pd.concat([p1, bzu], ignore_index=True).drop_duplicates("dt", keep="first").sort_values("dt")
    comb["dt_ts"] = pd.to_datetime(comb["dt"])
    cal_df = pd.DataFrame({"prev_ts": pd.to_datetime(cal_dates) - pd.Timedelta(days=1)})
    m = pd.merge_asof(cal_df, comb[["dt_ts", "cn10y_eod"]], left_on="prev_ts", right_on="dt_ts", direction="backward")
    return m["cn10y_eod"].ffill().fillna(2.5).to_numpy(dtype=np.float32)


def build_quarterly_pit_panel(cutoff: str, cal_dates: np.ndarray) -> pd.DataFrame:
    fin = pd.read_parquet(cm.DATA_DIR / "a_fundamentals_pit_2015_2026.parquet")
    fin["c6"] = fin["SECURITY_CODE"].astype(str).str.zfill(6)
    fin["ntc_str"] = pd.to_datetime(fin["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fin["rpt_str"] = pd.to_datetime(fin["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    fin = fin[fin["ntc_str"] < cutoff].copy()
    fin["_src_prio"] = np.where(fin["data_source"] == "RPT_LICO_FN_CPD", 0, 1)
    fin = fin.sort_values(["c6", "rpt_str", "_src_prio", "ntc_str"]).drop_duplicates(["c6", "rpt_str"], keep="first")
    fin["yr"] = fin["rpt_str"].str.slice(0, 4).astype(np.int32)
    fin["qm"] = fin["rpt_str"].str.slice(5, 7).astype(np.int32) // 3
    fin = fin.sort_values(["c6", "rpt_str", "ntc_str"]).reset_index(drop=True)

    n = len(fin)
    c6_arr = fin["c6"].to_numpy()
    yr_arr = fin["yr"].to_numpy()
    qm_arr = fin["qm"].to_numpy()

    rev_ytd = fin["TOTAL_OPERATE_INCOME"].to_numpy(dtype=np.float64)
    np_ytd = fin["PARENT_NETPROFIT"].to_numpy(dtype=np.float64)
    eps_ytd = fin["BASIC_EPS"].to_numpy(dtype=np.float64)
    deps_ytd = fin["DEDUCT_BASIC_EPS"].to_numpy(dtype=np.float64)
    bps_arr = fin["BPS"].to_numpy(dtype=np.float64)
    roe_ytd = fin["WEIGHTAVG_ROE"].to_numpy(dtype=np.float64)
    ystz_arr = fin["YSTZ"].to_numpy(dtype=np.float64)
    sjltz_arr = fin["SJLTZ"].to_numpy(dtype=np.float64)
    xsmll_arr = fin["XSMLL"].to_numpy(dtype=np.float64)
    ocfps_ytd = fin["MGJYXJJE"].to_numpy(dtype=np.float64)

    out_cols = {
        "rev_ttm_yi": np.full(n, np.nan, dtype=np.float32), "np_ttm_yi": np.full(n, np.nan, dtype=np.float32),
        "gp_ttm_yi": np.full(n, np.nan, dtype=np.float32), "ocf_ttm_yi": np.full(n, np.nan, dtype=np.float32),
        "book_eq_yi": np.full(n, np.nan, dtype=np.float32), "shares_rpt_yi": np.full(n, np.nan, dtype=np.float32),
        "rev_q_yoy": np.full(n, np.nan, dtype=np.float32), "np_q_yoy": np.full(n, np.nan, dtype=np.float32),
        "rev_ttm_yoy": np.full(n, np.nan, dtype=np.float32), "np_ttm_yoy": np.full(n, np.nan, dtype=np.float32),
        "rev_cagr_2y": np.full(n, np.nan, dtype=np.float32), "np_cagr_2y": np.full(n, np.nan, dtype=np.float32),
        "rev_accel_qoq": np.full(n, np.nan, dtype=np.float32), "np_accel_qoq": np.full(n, np.nan, dtype=np.float32),
        "rev_yoy_chg_ytd": np.full(n, np.nan, dtype=np.float32), "np_yoy_chg_ytd": np.full(n, np.nan, dtype=np.float32),
        "rev_q_vs_ttm_accel": np.full(n, np.nan, dtype=np.float32), "np_q_vs_ttm_accel": np.full(n, np.nan, dtype=np.float32),
        "eps_yoy": np.full(n, np.nan, dtype=np.float32), "deduct_eps_yoy": np.full(n, np.nan, dtype=np.float32),
        "deduct_eps_accel": np.full(n, np.nan, dtype=np.float32),
        "rev_accel_streak": np.zeros(n, dtype=np.float32), "np_accel_streak": np.zeros(n, dtype=np.float32),
        "dbl_inflect_streak": np.zeros(n, dtype=np.float32),
        "roe_ann": np.full(n, np.nan, dtype=np.float32), "roe_yoy_chg": np.full(n, np.nan, dtype=np.float32),
        "roe_qoq_chg": np.full(n, np.nan, dtype=np.float32), "roe_5y_pct": np.full(n, np.nan, dtype=np.float32),
        "gm_q": np.full(n, np.nan, dtype=np.float32), "nm_q": np.full(n, np.nan, dtype=np.float32),
        "nm_ttm": np.full(n, np.nan, dtype=np.float32),
        "gm_q_chg_qoq": np.full(n, np.nan, dtype=np.float32), "gm_q_chg_yoy": np.full(n, np.nan, dtype=np.float32),
        "nm_q_chg_qoq": np.full(n, np.nan, dtype=np.float32), "nm_q_chg_yoy": np.full(n, np.nan, dtype=np.float32),
        "gm_pos_8q": np.full(n, np.nan, dtype=np.float32), "gm_at_8q_hi": np.full(n, np.nan, dtype=np.float32),
        "gm_5y_pct": np.full(n, np.nan, dtype=np.float32), "nm_5y_pct": np.full(n, np.nan, dtype=np.float32),
        "nm_peak_5y": np.full(n, np.nan, dtype=np.float32),
        "ocf_to_eps": np.full(n, np.nan, dtype=np.float32), "ocf_ttm_to_np_ttm": np.full(n, np.nan, dtype=np.float32),
        "ocf_to_rev_ttm": np.full(n, np.nan, dtype=np.float32), "ocf_margin_chg_yoy": np.full(n, np.nan, dtype=np.float32),
        "deduct_ratio": np.full(n, np.nan, dtype=np.float32), "turnaround_flag": np.zeros(n, dtype=np.float32),
        "loss_narrow_flag": np.zeros(n, dtype=np.float32), "loss_narrow_slope": np.full(n, np.nan, dtype=np.float32),
        "consec_loss_q": np.zeros(n, dtype=np.float32), "poor_cash_consec": np.zeros(n, dtype=np.float32),
        "g_q2_np": np.full(n, np.nan, dtype=np.float32),
    }

    order = fin.sort_values(["c6", "ntc_str", "yr", "qm"]).index.to_numpy()
    prev_c6 = ""
    hist_ytd = {}
    q_series = []
    last_valid_sh = np.nan; last_deduct_ratio = np.nan
    last_deduct_yoy = np.nan; last_deduct_yoy_prev = np.nan
    rev_stk = 0; np_stk = 0; dbl_stk = 0; loss_stk = 0; cash_stk = 0
    prev_gm_q = np.nan; prev_nm_q = np.nan; prev_rev_qyoy = np.nan; prev_np_qyoy = np.nan
    prev_ystz = np.nan; prev_sjltz = np.nan; prev_roe_ann = np.nan

    for idx in order:
        c6 = c6_arr[idx]
        if c6 != prev_c6:
            prev_c6 = c6
            hist_ytd.clear(); q_series.clear()
            last_valid_sh = np.nan; last_deduct_ratio = np.nan
            last_deduct_yoy = np.nan; last_deduct_yoy_prev = np.nan
            rev_stk = 0; np_stk = 0; dbl_stk = 0; loss_stk = 0; cash_stk = 0
            prev_gm_q = np.nan; prev_nm_q = np.nan; prev_rev_qyoy = np.nan; prev_np_qyoy = np.nan
            prev_ystz = np.nan; prev_sjltz = np.nan; prev_roe_ann = np.nan

        yr = int(yr_arr[idx]); qm = int(qm_arr[idx])
        r_y = rev_ytd[idx]; p_y = np_ytd[idx]; e_y = eps_ytd[idx]; de_y = deps_ytd[idx]
        b_v = bps_arr[idx]; roe_v = roe_ytd[idx]; gm_y = xsmll_arr[idx]; ocfp_y = ocfps_ytd[idx]
        ys_v = ystz_arr[idx]; sj_v = sjltz_arr[idx]

        gp_y = r_y * (gm_y / 100.0) if np.isfinite(r_y) and np.isfinite(gm_y) else np.nan
        sh_now = np.nan
        if np.isfinite(p_y) and np.isfinite(e_y) and abs(e_y) >= 0.01 and p_y * e_y > 0:
            sh_now = p_y / e_y
            last_valid_sh = sh_now
        elif np.isfinite(last_valid_sh):
            sh_now = last_valid_sh
        if np.isfinite(sh_now):
            out_cols["shares_rpt_yi"][idx] = np.float32(sh_now / 1e8)

        ocf_tot_y = ocfp_y * sh_now if np.isfinite(ocfp_y) and np.isfinite(sh_now) else np.nan
        beq = (b_v * sh_now) if np.isfinite(b_v) and np.isfinite(sh_now) and b_v > 0 else np.nan
        if np.isfinite(beq):
            out_cols["book_eq_yi"][idx] = np.float32(beq / 1e8)

        hist_ytd[(yr, qm)] = (r_y, p_y, gp_y, ocf_tot_y, e_y, de_y, roe_v, ys_v, sj_v)

        if qm == 1:
            qr, qp, qgp, qocf = r_y, p_y, gp_y, ocf_tot_y
        elif (yr, qm - 1) in hist_ytd:
            pr, pp, pgp, pocf = hist_ytd[(yr, qm - 1)][:4]
            qr = r_y - pr if np.isfinite(r_y) and np.isfinite(pr) else np.nan
            qp = p_y - pp if np.isfinite(p_y) and np.isfinite(pp) else np.nan
            qgp = gp_y - pgp if np.isfinite(gp_y) and np.isfinite(pgp) else np.nan
            qocf = ocf_tot_y - pocf if np.isfinite(ocf_tot_y) and np.isfinite(pocf) else np.nan
        else:
            qr, qp, qgp, qocf = np.nan, np.nan, np.nan, np.nan

        if qm == 4:
            r_ttm, p_ttm, gp_ttm, ocf_ttm = r_y, p_y, gp_y, ocf_tot_y
        elif (yr - 1, 4) in hist_ytd and (yr - 1, qm) in hist_ytd:
            fy_r, fy_p, fy_gp, fy_ocf = hist_ytd[(yr - 1, 4)][:4]
            sq_r, sq_p, sq_gp, sq_ocf = hist_ytd[(yr - 1, qm)][:4]
            r_ttm = r_y + fy_r - sq_r if np.isfinite(r_y) and np.isfinite(fy_r) and np.isfinite(sq_r) else np.nan
            p_ttm = p_y + fy_p - sq_p if np.isfinite(p_y) and np.isfinite(fy_p) and np.isfinite(sq_p) else np.nan
            gp_ttm = gp_y + fy_gp - sq_gp if np.isfinite(gp_y) and np.isfinite(fy_gp) and np.isfinite(sq_gp) else np.nan
            ocf_ttm = ocf_tot_y + fy_ocf - sq_ocf if np.isfinite(ocf_tot_y) and np.isfinite(fy_ocf) and np.isfinite(sq_ocf) else np.nan
        else:
            sc = 4.0 / qm
            r_ttm = r_y * sc if np.isfinite(r_y) else np.nan
            p_ttm = p_y * sc if np.isfinite(p_y) else np.nan
            gp_ttm = gp_y * sc if np.isfinite(gp_y) else np.nan
            ocf_ttm = ocf_tot_y * sc if np.isfinite(ocf_tot_y) else np.nan

        if np.isfinite(r_ttm): out_cols["rev_ttm_yi"][idx] = np.float32(r_ttm / 1e8)
        if np.isfinite(p_ttm): out_cols["np_ttm_yi"][idx] = np.float32(p_ttm / 1e8)
        if np.isfinite(gp_ttm): out_cols["gp_ttm_yi"][idx] = np.float32(gp_ttm / 1e8)
        if np.isfinite(ocf_ttm): out_cols["ocf_ttm_yi"][idx] = np.float32(ocf_ttm / 1e8)

        gm_q = (qgp / qr * 100.0) if np.isfinite(qgp) and np.isfinite(qr) and qr > 1e4 else gm_y
        if np.isfinite(gm_q): gm_q = float(np.clip(gm_q, -50.0, 99.0))
        nm_q = (qp / qr * 100.0) if np.isfinite(qp) and np.isfinite(qr) and qr > 1e4 else np.nan
        if np.isfinite(nm_q): nm_q = float(np.clip(nm_q, -200.0, 100.0))
        nm_ttm = (p_ttm / r_ttm * 100.0) if np.isfinite(p_ttm) and np.isfinite(r_ttm) and r_ttm > 1e4 else np.nan
        if np.isfinite(nm_ttm): nm_ttm = float(np.clip(nm_ttm, -200.0, 100.0))

        out_cols["gm_q"][idx] = gm_q; out_cols["nm_q"][idx] = nm_q; out_cols["nm_ttm"][idx] = nm_ttm

        if np.isfinite(de_y) and np.isfinite(e_y) and abs(e_y) >= 0.01:
            last_deduct_ratio = float(np.clip(de_y / e_y, -1.0, 2.0))
        out_cols["deduct_ratio"][idx] = last_deduct_ratio

        if np.isfinite(de_y) and (yr - 1, qm) in hist_ytd:
            prev_de = hist_ytd[(yr - 1, qm)][5]
            if np.isfinite(prev_de) and prev_de > 0.02:
                dy = float(np.clip((de_y / prev_de - 1.0) * 100.0, -200.0, 500.0))
                last_deduct_yoy_prev = last_deduct_yoy; last_deduct_yoy = dy
        out_cols["deduct_eps_yoy"][idx] = last_deduct_yoy
        if np.isfinite(last_deduct_yoy) and np.isfinite(last_deduct_yoy_prev):
            out_cols["deduct_eps_accel"][idx] = last_deduct_yoy - last_deduct_yoy_prev

        if np.isfinite(e_y) and (yr - 1, qm) in hist_ytd:
            prev_e = hist_ytd[(yr - 1, qm)][4]
            if np.isfinite(prev_e) and prev_e > 0.02:
                out_cols["eps_yoy"][idx] = float(np.clip((e_y / prev_e - 1.0) * 100.0, -200.0, 500.0))

        q_map = {(x["yr"], x["qm"]): x for x in q_series}
        prev4 = q_map.get((yr - 1, qm))
        rev_qyoy = np.nan; np_qyoy = np.nan; rev_tyoy = np.nan; np_tyoy = np.nan
        if prev4 is not None:
            if np.isfinite(qr) and np.isfinite(prev4["qr"]) and prev4["qr"] > 1e5:
                rev_qyoy = float(np.clip((qr / prev4["qr"] - 1.0) * 100.0, -95.0, 500.0))
            if np.isfinite(qp) and np.isfinite(prev4["qp"]) and prev4["qp"] > 1e5:
                np_qyoy = float(np.clip((qp / prev4["qp"] - 1.0) * 100.0, -200.0, 600.0))
            if np.isfinite(r_ttm) and np.isfinite(prev4["r_ttm"]) and prev4["r_ttm"] > 1e5:
                rev_tyoy = float(np.clip((r_ttm / prev4["r_ttm"] - 1.0) * 100.0, -95.0, 500.0))
            if np.isfinite(p_ttm) and np.isfinite(prev4["p_ttm"]) and prev4["p_ttm"] > 1e5:
                np_tyoy = float(np.clip((p_ttm / prev4["p_ttm"] - 1.0) * 100.0, -200.0, 600.0))
            if np.isfinite(gm_q) and np.isfinite(prev4["gm_q"]):
                out_cols["gm_q_chg_yoy"][idx] = gm_q - prev4["gm_q"]
            if np.isfinite(nm_q) and np.isfinite(prev4["nm_q"]):
                out_cols["nm_q_chg_yoy"][idx] = nm_q - prev4["nm_q"]

        if np.isnan(rev_qyoy) and np.isfinite(ys_v): rev_qyoy = float(np.clip(ys_v, -95.0, 500.0))
        if np.isnan(np_qyoy) and np.isfinite(sj_v): np_qyoy = float(np.clip(sj_v, -200.0, 600.0))
        if np.isnan(rev_tyoy) and np.isfinite(ys_v): rev_tyoy = float(np.clip(ys_v, -95.0, 500.0))
        if np.isnan(np_tyoy) and np.isfinite(sj_v): np_tyoy = float(np.clip(sj_v, -200.0, 600.0))

        out_cols["rev_q_yoy"][idx] = rev_qyoy; out_cols["np_q_yoy"][idx] = np_qyoy
        out_cols["rev_ttm_yoy"][idx] = rev_tyoy; out_cols["np_ttm_yoy"][idx] = np_tyoy

        prev8 = q_map.get((yr - 2, qm))
        if prev8 is not None:
            if np.isfinite(r_ttm) and np.isfinite(prev8["r_ttm"]) and prev8["r_ttm"] > 1e5 and r_ttm > 0:
                out_cols["rev_cagr_2y"][idx] = (np.sqrt(r_ttm / prev8["r_ttm"]) - 1.0) * 100.0
            if np.isfinite(p_ttm) and np.isfinite(prev8["p_ttm"]) and prev8["p_ttm"] > 1e5 and p_ttm > 0:
                out_cols["np_cagr_2y"][idx] = (np.sqrt(p_ttm / prev8["p_ttm"]) - 1.0) * 100.0

        if np.isfinite(rev_qyoy) and np.isfinite(prev_rev_qyoy):
            out_cols["rev_accel_qoq"][idx] = rev_qyoy - prev_rev_qyoy
            rev_stk = min(rev_stk + 1, 8) if rev_qyoy > prev_rev_qyoy else 0
        else:
            rev_stk = 0
        if np.isfinite(np_qyoy) and np.isfinite(prev_np_qyoy):
            out_cols["np_accel_qoq"][idx] = np_qyoy - prev_np_qyoy
            np_stk = min(np_stk + 1, 8) if np_qyoy > prev_np_qyoy else 0
        else:
            np_stk = 0
        out_cols["rev_accel_streak"][idx] = rev_stk; out_cols["np_accel_streak"][idx] = np_stk

        if np.isfinite(ys_v) and np.isfinite(prev_ystz): out_cols["rev_yoy_chg_ytd"][idx] = ys_v - prev_ystz
        if np.isfinite(sj_v) and np.isfinite(prev_sjltz): out_cols["np_yoy_chg_ytd"][idx] = sj_v - prev_sjltz
        if np.isfinite(rev_qyoy) and np.isfinite(rev_tyoy): out_cols["rev_q_vs_ttm_accel"][idx] = rev_qyoy - rev_tyoy
        if np.isfinite(np_qyoy) and np.isfinite(np_tyoy): out_cols["np_q_vs_ttm_accel"][idx] = np_qyoy - np_tyoy

        dgm_yoy = out_cols["gm_q_chg_yoy"][idx]
        if np.isfinite(out_cols["rev_q_vs_ttm_accel"][idx]) and np.isfinite(dgm_yoy) and out_cols["rev_q_vs_ttm_accel"][idx] > 0 and dgm_yoy > 0:
            dbl_stk = min(dbl_stk + 1, 8)
        else:
            dbl_stk = 0
        out_cols["dbl_inflect_streak"][idx] = dbl_stk

        if len(q_series) >= 1 and np.isfinite(np_qyoy) and np.isfinite(q_series[-1]["np_qyoy"]):
            out_cols["g_q2_np"][idx] = 0.5 * (np_qyoy + q_series[-1]["np_qyoy"])
        else:
            out_cols["g_q2_np"][idx] = np_qyoy

        roe_ann = (p_ttm / beq * 100.0) if np.isfinite(p_ttm) and np.isfinite(beq) and beq > 1e5 else (roe_v * (4.0 / qm) if np.isfinite(roe_v) else np.nan)
        if np.isfinite(roe_ann): roe_ann = float(np.clip(roe_ann, -100.0, 150.0))
        out_cols["roe_ann"][idx] = roe_ann
        if np.isfinite(roe_ann) and np.isfinite(prev_roe_ann): out_cols["roe_qoq_chg"][idx] = roe_ann - prev_roe_ann
        if prev4 is not None and np.isfinite(roe_v) and np.isfinite(prev4["roe_y"]): out_cols["roe_yoy_chg"][idx] = roe_v - prev4["roe_y"]
        if np.isfinite(gm_q) and np.isfinite(prev_gm_q): out_cols["gm_q_chg_qoq"][idx] = gm_q - prev_gm_q
        if np.isfinite(nm_q) and np.isfinite(prev_nm_q): out_cols["nm_q_chg_qoq"][idx] = nm_q - prev_nm_q

        if np.isfinite(ocfp_y) and np.isfinite(e_y) and abs(e_y) >= 0.01:
            out_cols["ocf_to_eps"][idx] = float(np.clip(ocfp_y / e_y, -5.0, 5.0))
        if np.isfinite(ocf_ttm) and np.isfinite(p_ttm) and abs(p_ttm) > 1e5:
            ratio_ocf = float(np.clip(ocf_ttm / p_ttm, -5.0, 5.0))
            out_cols["ocf_ttm_to_np_ttm"][idx] = ratio_ocf
            cash_stk = min(cash_stk + 1, 8) if (p_ttm > 0 and ratio_ocf < 0.4) else 0
        else:
            cash_stk = 0
        out_cols["poor_cash_consec"][idx] = cash_stk

        ocf_m = (ocf_ttm / r_ttm * 100.0) if np.isfinite(ocf_ttm) and np.isfinite(r_ttm) and r_ttm > 1e5 else np.nan
        if np.isfinite(ocf_m): ocf_m = float(np.clip(ocf_m, -100.0, 100.0))
        out_cols["ocf_to_rev_ttm"][idx] = ocf_m
        if prev4 is not None and np.isfinite(ocf_m) and np.isfinite(prev4["ocf_m"]): out_cols["ocf_margin_chg_yoy"][idx] = ocf_m - prev4["ocf_m"]

        if prev4 is not None and np.isfinite(p_ttm) and np.isfinite(prev4["p_ttm"]):
            if p_ttm > 0 and prev4["p_ttm"] <= 0: out_cols["turnaround_flag"][idx] = 1.0
            if np.isfinite(nm_ttm) and np.isfinite(prev4["nm_ttm"]):
                out_cols["loss_narrow_slope"][idx] = nm_ttm - prev4["nm_ttm"]
                if p_ttm < 0 and nm_ttm > prev4["nm_ttm"]: out_cols["loss_narrow_flag"][idx] = 1.0
        loss_stk = min(loss_stk + 1, 12) if (np.isfinite(p_ttm) and p_ttm < 0) else 0
        out_cols["consec_loss_q"][idx] = loss_stk

        gm_hist = [x["gm_q"] for x in q_series[-19:] if np.isfinite(x["gm_q"])] + ([gm_q] if np.isfinite(gm_q) else [])
        if len(gm_hist) >= 4 and np.isfinite(gm_q):
            gm8 = [x["gm_q"] for x in q_series[-7:] if np.isfinite(x["gm_q"])] + [gm_q]
            gmin, gmax = min(gm8), max(gm8)
            out_cols["gm_pos_8q"][idx] = (gm_q - gmin) / max(gmax - gmin, 0.5)
            out_cols["gm_at_8q_hi"][idx] = 1.0 if gm_q >= gmax - 1e-6 else 0.0
            out_cols["gm_5y_pct"][idx] = sum(v <= gm_q for v in gm_hist) / len(gm_hist)

        nm_hist = [x["nm_ttm"] for x in q_series[-19:] if np.isfinite(x["nm_ttm"])] + ([nm_ttm] if np.isfinite(nm_ttm) else [])
        if len(nm_hist) >= 4 and np.isfinite(nm_ttm):
            out_cols["nm_5y_pct"][idx] = sum(v <= nm_ttm for v in nm_hist) / len(nm_hist)
            out_cols["nm_peak_5y"][idx] = max(nm_hist)

        roe_hist = [x["roe_ann"] for x in q_series[-19:] if np.isfinite(x["roe_ann"])] + ([roe_ann] if np.isfinite(roe_ann) else [])
        if len(roe_hist) >= 4 and np.isfinite(roe_ann):
            out_cols["roe_5y_pct"][idx] = sum(v <= roe_ann for v in roe_hist) / len(roe_hist)

        q_series.append({
            "yr": yr, "qm": qm, "qr": qr, "qp": qp, "r_ttm": r_ttm, "p_ttm": p_ttm,
            "gm_q": gm_q, "nm_q": nm_q, "nm_ttm": nm_ttm, "roe_y": roe_v, "roe_ann": roe_ann,
            "ocf_m": ocf_m, "np_qyoy": np_qyoy,
        })
        if len(q_series) > 24: q_series.pop(0)
        prev_gm_q = gm_q; prev_nm_q = nm_q; prev_rev_qyoy = rev_qyoy; prev_np_qyoy = np_qyoy
        prev_ystz = ys_v; prev_sjltz = sj_v; prev_roe_ann = roe_ann

    for k, v in out_cols.items():
        fin[k] = v
    for c in ("WEIGHTAVG_ROE", "YSTZ", "YSHZ", "SJLTZ", "SJLHZ", "XSMLL"):
        fin[c] = fin[c].astype(np.float32)

    fin["avail_idx"] = cm.map_notice_date_to_avail_idx(fin["NOTICE_DATE"], cal_dates)
    fin = fin[fin["avail_idx"] < len(cal_dates)].copy()
    fin = fin.sort_values(["c6", "avail_idx", "rpt_str"]).drop_duplicates(["c6", "avail_idx"], keep="last").reset_index(drop=True)
    keep = ["c6", "avail_idx", "WEIGHTAVG_ROE", "YSTZ", "YSHZ", "SJLTZ", "SJLHZ", "XSMLL"] + list(out_cols.keys())
    return fin[keep]


def _worker_phase_ab(cutoff: str, tag: str, tmp_dir_s: str) -> None:
    tmp_dir = Path(tmp_dir_s)
    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    cn10y_arr = load_cn10y_daily(cal_dates, cutoff)
    np.save(tmp_dir / "cn10y.npy", cn10y_arr)

    fin = build_quarterly_pit_panel(cutoff, cal_dates)
    fin.to_parquet(tmp_dir / "fin_pit.parquet", index=False, compression="snappy")
    del fin; gc.collect()

    pred = pd.read_parquet(
        cm.DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_FINANCE", "ADD_AMP_LOWER", "ADD_AMP_UPPER"],
    )
    pred["c6"] = pred["SECURITY_CODE"].astype(str).str.zfill(6)
    pred["ntc_str"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[pred["ntc_str"] < cutoff].copy()
    prio_map = {"归属于上市公司股东的净利润": 0, "净利润": 1, "扣除非经常性损益后的净利润": 2}
    pred["_fp"] = pred["PREDICT_FINANCE"].map(prio_map).fillna(9).astype(np.int8)
    pred = pred[pred["_fp"] <= 2].sort_values(["c6", "ntc_str", "_fp"]).drop_duplicates(["c6", "ntc_str"], keep="first")
    pred["pre_amp_mid"] = ((pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0).fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"]).astype(np.float32)
    pred["pre_avail_idx"] = cm.map_notice_date_to_avail_idx(pred["NOTICE_DATE"], cal_dates)
    pred = pred[pred["pre_avail_idx"] < len(cal_dates)][["c6", "pre_avail_idx", "pre_amp_mid"]].sort_values(["pre_avail_idx", "c6"])
    pred.to_parquet(tmp_dir / "pred_pit.parquet", index=False, compression="snappy")
    del pred; gc.collect()

    u_cols = ["dt", "date_idx", "c6", "close_t1", "oshare_t1", "mcap_yi_t1", "dist_52w_hi_t1", "dist_2y_hi_t1", "below_ma200_t1", "sw2_id", "us_chain_id"]
    sh_writers: list[pq.ParquetWriter | None] = [None] * N_SHARDS
    pf_u = pq.ParquetFile(cm.CACHE_DIR / f"univ_{tag}.parquet")
    for b in pf_u.iter_batches(batch_size=200_000, columns=u_cols):
        df = b.to_pandas()
        c6_num = pd.to_numeric(df["c6"], errors="coerce").fillna(0).astype(np.int64) % N_SHARDS
        for sid in range(N_SHARDS):
            sub = df[c6_num == sid]
            if sub.empty: continue
            tbl = pa.Table.from_pandas(sub, preserve_index=False)
            if sh_writers[sid] is None:
                sh_writers[sid] = pq.ParquetWriter(tmp_dir / f"sh_{sid}.parquet", tbl.schema, compression="snappy")
            sh_writers[sid].write_table(tbl)
        del df
    for w in sh_writers:
        if w: w.close()
    cm.check_mem_guard("Step1 Phase AB")


def _worker_phase_c_shard(sid: int, tmp_dir_s: str) -> None:
    tmp_dir = Path(tmp_dir_s)
    sp = tmp_dir / f"sh_{sid}.parquet"
    if not sp.exists():
        return
    cn10y_arr = np.load(tmp_dir / "cn10y.npy")
    u = pd.read_parquet(sp).sort_values(["date_idx", "c6"]).reset_index(drop=True)
    sh_c6 = set(u["c6"].unique())

    fin = pd.read_parquet(tmp_dir / "fin_pit.parquet")
    f_sub = fin[fin["c6"].isin(sh_c6)].sort_values(["avail_idx", "c6"])
    del fin
    pred = pd.read_parquet(tmp_dir / "pred_pit.parquet")
    p_sub = pred[pred["c6"].isin(sh_c6)].sort_values(["pre_avail_idx", "c6"])
    del pred

    mf = pd.merge_asof(u, f_sub, left_on="date_idx", right_on="avail_idx", by="c6", direction="backward")
    mp_df = pd.merge_asof(u[["date_idx", "c6"]], p_sub, left_on="date_idx", right_on="pre_avail_idx", by="c6", direction="backward")
    del u, f_sub, p_sub

    di = mf["date_idx"].to_numpy(dtype=np.int32)
    mcap_yi = mf["mcap_yi_t1"].to_numpy(dtype=np.float32)
    sh_rpt_yi = mf["shares_rpt_yi"].to_numpy(dtype=np.float32)
    osh_yi = (mf["oshare_t1"].to_numpy(dtype=np.float64) / 1e8).astype(np.float32)
    tot_mv_yi = np.where(np.isfinite(sh_rpt_yi) & (sh_rpt_yi > 0),
                         mf["close_t1"].to_numpy(dtype=np.float32) * np.maximum(sh_rpt_yi, osh_yi),
                         mcap_yi).astype(np.float32)

    ntc_idx = mf["avail_idx"].to_numpy(dtype=np.float32)
    days_since = np.where(np.isfinite(ntc_idx), di.astype(np.float32) - ntc_idx, np.nan).astype(np.float32)
    pre_idx = mp_df["pre_avail_idx"].to_numpy(dtype=np.float32)
    pre_newer = np.isfinite(pre_idx) & (np.isnan(ntc_idx) | (pre_idx >= ntc_idx)) & ((di.astype(np.float32) - pre_idx) <= 90.0)
    pre_amp = np.where(pre_newer, mp_df["pre_amp_mid"].to_numpy(dtype=np.float32), np.nan)
    del mp_df

    out = pd.DataFrame({"dt": mf["dt"].to_numpy(), "di": di, "c6": mf["c6"].to_numpy(),
                        "sw2": mf["sw2_id"].to_numpy(dtype=np.int16), "mcap_yi": mcap_yi,
                        "d52w": mf["dist_52w_hi_t1"].to_numpy(dtype=np.float32)})

    out["f1_rev_yoy_ytd"] = np.clip(mf["YSTZ"].to_numpy(dtype=np.float32), -95.0, 500.0)
    out["f1_rev_qoq"] = np.clip(mf["YSHZ"].to_numpy(dtype=np.float32), -95.0, 500.0)
    out["f1_np_yoy_ytd"] = np.clip(mf["SJLTZ"].to_numpy(dtype=np.float32), -200.0, 600.0)
    out["f1_np_qoq"] = np.clip(mf["SJLHZ"].to_numpy(dtype=np.float32), -200.0, 600.0)
    out["f1_rev_q_yoy"] = mf["rev_q_yoy"].to_numpy(dtype=np.float32)
    out["f1_np_q_yoy"] = mf["np_q_yoy"].to_numpy(dtype=np.float32)
    out["f1_rev_ttm_yoy"] = mf["rev_ttm_yoy"].to_numpy(dtype=np.float32)
    out["f1_np_ttm_yoy"] = mf["np_ttm_yoy"].to_numpy(dtype=np.float32)
    out["f1_rev_cagr_2y"] = np.clip(mf["rev_cagr_2y"].to_numpy(dtype=np.float32), -90.0, 300.0)
    out["f1_np_cagr_2y"] = np.clip(mf["np_cagr_2y"].to_numpy(dtype=np.float32), -90.0, 400.0)
    out["f1_rev_accel_qoq"] = np.clip(mf["rev_accel_qoq"].to_numpy(dtype=np.float32), -300.0, 300.0)
    out["f1_np_accel_qoq"] = np.clip(mf["np_accel_qoq"].to_numpy(dtype=np.float32), -500.0, 500.0)
    out["f1_rev_yoy_chg_ytd"] = np.clip(mf["rev_yoy_chg_ytd"].to_numpy(dtype=np.float32), -300.0, 300.0)
    out["f1_np_yoy_chg_ytd"] = np.clip(mf["np_yoy_chg_ytd"].to_numpy(dtype=np.float32), -500.0, 500.0)
    out["f1_rev_q_vs_ttm_accel"] = np.clip(mf["rev_q_vs_ttm_accel"].to_numpy(dtype=np.float32), -300.0, 300.0)
    out["f1_np_q_vs_ttm_accel"] = np.clip(mf["np_q_vs_ttm_accel"].to_numpy(dtype=np.float32), -500.0, 500.0)
    out["f1_eps_yoy"] = mf["eps_yoy"].to_numpy(dtype=np.float32)
    out["f1_deduct_eps_yoy"] = mf["deduct_eps_yoy"].to_numpy(dtype=np.float32)
    out["f1_deduct_eps_accel"] = np.clip(mf["deduct_eps_accel"].to_numpy(dtype=np.float32), -400.0, 400.0)
    out["f1_rev_accel_streak"] = mf["rev_accel_streak"].to_numpy(dtype=np.float32)
    out["f1_np_accel_streak"] = mf["np_accel_streak"].to_numpy(dtype=np.float32)
    out["f1_dbl_inflect_streak"] = mf["dbl_inflect_streak"].to_numpy(dtype=np.float32)
    np_ty = out["f1_np_ttm_yoy"].to_numpy(); np_ac = out["f1_np_accel_qoq"].to_numpy(); rv_qy = out["f1_rev_q_yoy"].to_numpy()
    g_t = np.where((np_ty >= 30) & (rv_qy >= 20) & (np.nan_to_num(np_ac) >= 0), 4.0, np.where(np_ty >= 20, 3.0, np.where(np_ty >= 0, 2.0, 1.0)))
    out["f1_g_tier_score"] = np.where(np.isfinite(np_ty), g_t, np.nan).astype(np.float32)
    out["f1_op_lev_spread"] = np.clip(out["f1_np_q_yoy"] - out["f1_rev_q_yoy"], -300.0, 400.0).astype(np.float32)
    out["f1_op_lev_ratio_b10"] = np.clip(out["f1_np_accel_qoq"] / np.maximum(np.abs(out["f1_rev_accel_qoq"]), 5.0), -20.0, 20.0).astype(np.float32)
    out["f1_days_since_notice"] = days_since
    out["f1_fresh_report_10d"] = (days_since <= 10.0).astype(np.float32)
    out["f1_fresh_report_20d"] = (days_since <= 20.0).astype(np.float32)

    out["f2_roe_ytd"] = np.clip(mf["WEIGHTAVG_ROE"].to_numpy(dtype=np.float32), -100.0, 100.0)
    out["f2_roe_ann"] = mf["roe_ann"].to_numpy(dtype=np.float32)
    out["f2_roe_yoy_chg"] = np.clip(mf["roe_yoy_chg"].to_numpy(dtype=np.float32), -50.0, 50.0)
    out["f2_roe_qoq_chg"] = np.clip(mf["roe_qoq_chg"].to_numpy(dtype=np.float32), -50.0, 50.0)
    out["f2_roe_5y_pct"] = mf["roe_5y_pct"].to_numpy(dtype=np.float32)
    out["f2_gm_ytd"] = np.clip(mf["XSMLL"].to_numpy(dtype=np.float32), -50.0, 99.0)
    out["f2_gm_q"] = mf["gm_q"].to_numpy(dtype=np.float32)
    out["f2_nm_q"] = mf["nm_q"].to_numpy(dtype=np.float32)
    out["f2_nm_ttm"] = mf["nm_ttm"].to_numpy(dtype=np.float32)
    out["f2_gm_q_chg_qoq"] = np.clip(mf["gm_q_chg_qoq"].to_numpy(dtype=np.float32), -40.0, 40.0)
    out["f2_gm_q_chg_yoy"] = np.clip(mf["gm_q_chg_yoy"].to_numpy(dtype=np.float32), -40.0, 40.0)
    out["f2_nm_q_chg_qoq"] = np.clip(mf["nm_q_chg_qoq"].to_numpy(dtype=np.float32), -60.0, 60.0)
    out["f2_nm_q_chg_yoy"] = np.clip(mf["nm_q_chg_yoy"].to_numpy(dtype=np.float32), -60.0, 60.0)
    out["f2_gm_ge_2pct_jump"] = (out["f2_gm_q_chg_qoq"] >= 2.0).astype(np.float32)
    out["f2_gm_pos_8q"] = mf["gm_pos_8q"].to_numpy(dtype=np.float32)
    out["f2_gm_at_8q_hi"] = mf["gm_at_8q_hi"].to_numpy(dtype=np.float32)
    out["f2_gm_5y_pct"] = mf["gm_5y_pct"].to_numpy(dtype=np.float32)
    out["f2_nm_5y_pct"] = mf["nm_5y_pct"].to_numpy(dtype=np.float32)
    out["f2_nm_to_5y_peak"] = np.clip(out["f2_nm_ttm"] / np.maximum(mf["nm_peak_5y"].to_numpy(dtype=np.float32), 2.0), -2.0, 2.0).astype(np.float32)
    out["f2_ocf_to_eps"] = mf["ocf_to_eps"].to_numpy(dtype=np.float32)
    out["f2_ocf_ttm_to_np_ttm"] = mf["ocf_ttm_to_np_ttm"].to_numpy(dtype=np.float32)
    out["f2_ocf_to_rev_ttm"] = mf["ocf_to_rev_ttm"].to_numpy(dtype=np.float32)
    out["f2_ocf_margin_chg_yoy"] = np.clip(mf["ocf_margin_chg_yoy"].to_numpy(dtype=np.float32), -50.0, 50.0)
    out["f2_deduct_ratio"] = mf["deduct_ratio"].to_numpy(dtype=np.float32)

    np_ttm_yi = mf["np_ttm_yi"].to_numpy(dtype=np.float32)
    ocf_ttm_yi = mf["ocf_ttm_yi"].to_numpy(dtype=np.float32)
    rev_ttm_yi = mf["rev_ttm_yi"].to_numpy(dtype=np.float32)
    gp_ttm_yi = mf["gp_ttm_yi"].to_numpy(dtype=np.float32)
    beq_yi = mf["book_eq_yi"].to_numpy(dtype=np.float32)
    nm_peak = mf["nm_peak_5y"].to_numpy(dtype=np.float32)

    out["f2_ocf_pos_ni_neg"] = ((ocf_ttm_yi > 0) & (np_ttm_yi < 0)).astype(np.float32)
    out["f2_turnaround_flag"] = mf["turnaround_flag"].to_numpy(dtype=np.float32)
    out["f2_loss_narrow_flag"] = mf["loss_narrow_flag"].to_numpy(dtype=np.float32)
    out["f2_loss_narrow_slope"] = np.clip(mf["loss_narrow_slope"].to_numpy(dtype=np.float32), -60.0, 60.0)
    d2y = mf["dist_2y_hi_t1"].to_numpy(dtype=np.float32)
    rv_acc = out["f1_rev_q_vs_ttm_accel"].to_numpy()
    is_nc = (mf["us_chain_id"].to_numpy() != 6)
    out["f2_pick_b46_bottom_inflect"] = (is_nc & ((out["f2_gm_5y_pct"] <= 0.45) | (d2y <= -0.15)) & (rv_acc >= 4.0) & (out["f2_gm_q_chg_yoy"] > 0)).astype(np.float32)
    out["f2_pick_b46_score"] = (np.where(is_nc, 1.0, 0.0) * (1.0 - np.nan_to_num(out["f2_gm_5y_pct"], nan=0.5)) * np.clip(np.nan_to_num(rv_acc), -20, 40) * np.clip(np.nan_to_num(out["f2_gm_q_chg_yoy"]), -10, 15)).astype(np.float32)
    out["f2_pick_neg_ni_narrow_score"] = np.where(np_ttm_yi < 0, np.nan_to_num(out["f2_loss_narrow_slope"]) * np.clip(np.nan_to_num(out["f2_gm_q"]) / 30.0, 0.0, 2.0), 0.0).astype(np.float32)
    out["f2_trap_cash_diverge_h04"] = (mf["poor_cash_consec"].to_numpy(dtype=np.float32) >= 2.0).astype(np.float32)
    out["f2_consec_loss_q"] = mf["consec_loss_q"].to_numpy(dtype=np.float32)
    out["f2_trap_loss_small_h10"] = ((mf["consec_loss_q"].to_numpy() >= 4.0) & (mcap_yi < 30.0)).astype(np.float32)
    out["f2_trap_gm_collapse_h09"] = ((out["f2_gm_q_chg_qoq"] <= -2.0) & (rv_acc < 0)).astype(np.float32)
    out["f2_trap_low_deduct_purity"] = ((np_ttm_yi > 0) & (out["f2_deduct_ratio"] < 0.5)).astype(np.float32)

    ep_ttm = np.where((tot_mv_yi > 0) & np.isfinite(np_ttm_yi), np.clip(np_ttm_yi / tot_mv_yi, -1.0, 0.5), np.nan).astype(np.float32)
    pe_pos = np.where(ep_ttm > 0.002, np.clip(1.0 / ep_ttm, 1.0, 300.0), np.nan).astype(np.float32)
    bp_pit = np.where((tot_mv_yi > 0) & np.isfinite(beq_yi) & (beq_yi > 0), np.clip(beq_yi / tot_mv_yi, 0.0, 5.0), np.nan).astype(np.float32)
    pb_pit = np.where(bp_pit > 0.01, np.clip(1.0 / bp_pit, 0.1, 100.0), np.nan).astype(np.float32)
    sp_ttm = np.where((tot_mv_yi > 0) & np.isfinite(rev_ttm_yi) & (rev_ttm_yi > 0), np.clip(rev_ttm_yi / tot_mv_yi, 0.0, 20.0), np.nan).astype(np.float32)
    ps_ttm = np.where(sp_ttm > 0.005, np.clip(1.0 / sp_ttm, 0.05, 200.0), np.nan).astype(np.float32)
    gpy = np.where((tot_mv_yi > 0) & np.isfinite(gp_ttm_yi), np.clip(gp_ttm_yi / tot_mv_yi, -0.5, 2.0), np.nan).astype(np.float32)
    ocfp = np.where((tot_mv_yi > 0) & np.isfinite(ocf_ttm_yi), np.clip(ocf_ttm_yi / tot_mv_yi, -1.0, 1.0), np.nan).astype(np.float32)
    ep_flt = np.where((mcap_yi > 0) & np.isfinite(np_ttm_yi), np.clip(np_ttm_yi / mcap_yi, -1.0, 0.8), np.nan).astype(np.float32)

    out["f3_ep_ttm"] = ep_ttm; out["f3_ep_float"] = ep_flt; out["f3_pe_ttm_pos"] = pe_pos
    out["f3_bp_pit"] = bp_pit; out["f3_pb_pit"] = pb_pit
    out["f3_sp_ttm"] = sp_ttm; out["f3_ps_ttm"] = ps_ttm
    out["f3_gp_yield_ttm"] = gpy; out["f3_ocfp_ttm"] = ocfp
    out["f3_cy_peak_pe_a13"] = np.where((ps_ttm > 0) & (nm_peak >= 3.0), np.clip(ps_ttm / (nm_peak / 100.0), 1.0, 200.0), np.nan).astype(np.float32)

    g_ttm = out["f1_np_ttm_yoy"].to_numpy()
    g_q2 = mf["g_q2_np"].to_numpy(dtype=np.float32)
    g_pre = np.where(np.isfinite(pre_amp), pre_amp, g_q2)
    g_rev = out["f1_rev_ttm_yoy"].to_numpy()

    peg_ttm = np.where((pe_pos > 0) & (g_ttm >= 5.0), np.clip(pe_pos / np.clip(g_ttm, 5.0, 250.0), 0.05, 10.0), np.nan).astype(np.float32)
    peg_q2 = np.where((pe_pos > 0) & (g_q2 >= 5.0), np.clip(pe_pos / np.clip(g_q2, 5.0, 250.0), 0.05, 10.0), np.nan).astype(np.float32)
    peg_pre = np.where((pe_pos > 0) & (g_pre >= 5.0), np.clip(pe_pos / np.clip(g_pre, 5.0, 250.0), 0.05, 10.0), np.nan).astype(np.float32)
    peg_rps = np.where((ps_ttm > 0) & (g_rev >= 5.0), np.clip(ps_ttm / np.clip(g_rev, 5.0, 250.0), 0.01, 10.0), np.nan).astype(np.float32)

    out["f3_peg_ttm"] = peg_ttm; out["f3_peg_q2"] = peg_q2; out["f3_peg_pre"] = peg_pre; out["f3_peg_rev_ps"] = peg_rps
    out["f3_inv_peg_ep_x_g"] = np.where(np.isfinite(ep_ttm), np.where(ep_ttm > 0, ep_ttm * np.clip(np.nan_to_num(g_q2), -50.0, 200.0) / 100.0, ep_ttm), np.nan).astype(np.float32)
    out["f3_inv_peg_sp_x_revg"] = np.where(np.isfinite(sp_ttm), sp_ttm * np.clip(np.nan_to_num(g_rev), -50.0, 200.0) / 100.0, np.nan).astype(np.float32)
    out["f3_peg_sweet_score"] = np.where(np.isfinite(peg_q2) & (g_q2 >= 15.0), np.exp(-0.5 * ((peg_q2 - 0.85) / 0.55) ** 2), 0.0).astype(np.float32)
    out["f3_erp_stock_cn10y"] = np.where(np.isfinite(ep_ttm), ep_ttm - (cn10y_arr[di] / 100.0), np.nan).astype(np.float32)
    out["f3_pick_cycle_top_warn"] = ((out["f2_gm_5y_pct"] >= 0.80) & (np.nan_to_num(pe_pos, nan=999.0) <= 20.0) & (mf["below_ma200_t1"].to_numpy() == 1)).astype(np.float32)
    below_ma200_flag = mf["below_ma200_t1"].to_numpy()
    del mf, below_ma200_flag, di, mcap_yi, sh_rpt_yi, osh_yi, tot_mv_yi
    gc.collect()

    out = out.sort_values(["c6", "di"]).reset_index(drop=True)
    g_c6 = out.groupby("c6", sort=False)
    ep_p3 = g_c6["f3_ep_ttm"].rolling(750, min_periods=60).rank(pct=True).to_numpy(dtype=np.float32)
    bp_p3 = g_c6["f3_bp_pit"].rolling(750, min_periods=60).rank(pct=True).to_numpy(dtype=np.float32)
    sp_p3 = g_c6["f3_sp_ttm"].rolling(750, min_periods=60).rank(pct=True).to_numpy(dtype=np.float32)
    gpy_p3 = g_c6["f3_gp_yield_ttm"].rolling(750, min_periods=60).rank(pct=True).to_numpy(dtype=np.float32)
    erp_p3 = g_c6["f3_erp_stock_cn10y"].rolling(750, min_periods=60).rank(pct=True).to_numpy(dtype=np.float32)
    out["f3_ep_pct_3y"] = ep_p3
    out["f3_pe_pct_3y"] = (1.0 - ep_p3).astype(np.float32)
    out["f3_pb_pct_3y"] = (1.0 - bp_p3).astype(np.float32)
    out["f3_ps_pct_3y"] = (1.0 - sp_p3).astype(np.float32)
    out["f3_gp_yield_pct_3y"] = gpy_p3
    out["f3_erp_pct_3y"] = erp_p3
    out["f3_peg_qoq_slope_a11"] = np.clip((out["f3_peg_q2"] - g_c6["f3_peg_q2"].shift(63)).to_numpy(dtype=np.float32), -5.0, 5.0).astype(np.float32)

    out = out.sort_values(["dt", "c6"]).reset_index(drop=True)
    tbl_p = pa.Table.from_pandas(out, preserve_index=False)
    w_p = pq.ParquetWriter(tmp_dir / f"proc_{sid}.parquet", tbl_p.schema, compression="snappy")
    w_p.write_table(tbl_p, row_group_size=50_000)
    w_p.close()
    sp.unlink(missing_ok=True)
    del out, tbl_p, w_p; gc.collect()
    cm.check_mem_guard(f"Step1 Shard {sid+1}/{N_SHARDS}")


def _worker_phase_d_half(yr: int, hi: int, s_d: str, e_d: str, tmp_dir_s: str) -> None:
    tmp_dir = Path(tmp_dir_s)
    flt = [("dt", ">=", s_d), ("dt", "<=", e_d)]
    parts = []
    for sid in range(N_SHARDS):
        pp = tmp_dir / f"proc_{sid}.parquet"
        if pp.exists():
            df_s = pd.read_parquet(pp, filters=flt)
            if not df_s.empty:
                parts.append(df_s)
    if not parts:
        return
    ydf = pd.concat(parts, ignore_index=True).sort_values(["dt", "c6"]).reset_index(drop=True)
    del parts
    pa.default_memory_pool().release_unused()
    gc.collect()

    g_di = ydf.groupby("di", sort=False)
    g_sw = ydf.groupby(["di", "sw2"], sort=False)

    ydf["f1_rev_q_yoy_pct_mkt"] = g_di["f1_rev_q_yoy"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f1_np_q_yoy_pct_mkt"] = g_di["f1_np_q_yoy"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f1_rev_accel_pct_mkt"] = g_di["f1_rev_q_vs_ttm_accel"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f1_np_accel_pct_mkt"] = g_di["f1_np_accel_qoq"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f1_rev_q_yoy_pct_sw2"] = g_sw["f1_rev_q_yoy"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f1_np_q_yoy_pct_sw2"] = g_sw["f1_np_q_yoy"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f1_rev_accel_pct_sw2"] = g_sw["f1_rev_q_vs_ttm_accel"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f1_np_accel_pct_sw2"] = g_sw["f1_np_accel_qoq"].rank(pct=True).to_numpy(dtype=np.float32)

    ydf["_w40"] = (ydf["d52w"] <= -0.40).astype(np.float32)
    ydf["f2_pick_peer_washout_52w"] = ydf.groupby(["di", "sw2"], sort=False)["_w40"].transform("mean").to_numpy(dtype=np.float32)
    ydf["f2_roe_pct_sw2"] = g_sw["f2_roe_ann"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f2_gm_pct_sw2"] = g_sw["f2_gm_q"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f2_ocf_margin_pct_mkt"] = g_di["f2_ocf_to_rev_ttm"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f2_quality_comp_score"] = (
        0.35 * ydf["f2_roe_pct_sw2"].fillna(0.5)
        + 0.30 * ydf["f2_ocf_margin_pct_mkt"].fillna(0.5)
        + 0.20 * ydf["f2_gm_pct_sw2"].fillna(0.5)
        + 0.15 * np.clip(ydf["f2_deduct_ratio"].fillna(0.8), 0.0, 1.2)
        - 0.30 * ydf["f2_trap_cash_diverge_h04"]
        - 0.40 * ydf["f2_trap_loss_small_h10"]
        - 0.25 * ydf["f2_trap_gm_collapse_h09"]
    ).astype(np.float32)

    ydf["f3_rev_vs_ps_scissor_a03"] = (ydf["f1_rev_q_yoy_pct_mkt"] - ydf["f3_ps_pct_3y"]).astype(np.float32)
    ydf["f3_ep_pct_sw2"] = g_sw["f3_ep_ttm"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f3_pb_pct_sw2"] = g_sw["f3_pb_pit"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f3_ps_pct_sw2"] = g_sw["f3_ps_ttm"].rank(pct=True).to_numpy(dtype=np.float32)
    ydf["f3_peg_pct_sw2"] = g_sw["f3_peg_q2"].rank(pct=True).to_numpy(dtype=np.float32)
    pe_med = g_sw["f3_pe_ttm_pos"].transform("median").to_numpy(dtype=np.float32)
    ydf["f3_pe_rel_sw2"] = np.clip(ydf["f3_pe_ttm_pos"] / np.maximum(pe_med, 1.0), 0.05, 10.0).astype(np.float32)
    ydf["_sw2_rk"] = g_sw["mcap_yi"].rank(ascending=False, method="min")
    ydf["_ldr_pe"] = np.where(ydf["_sw2_rk"] <= 3, ydf["f3_pe_ttm_pos"], np.nan)
    ldr_pe = ydf.groupby(["di", "sw2"], sort=False)["_ldr_pe"].transform("mean").to_numpy(dtype=np.float32)
    ydf["f3_pe_disc_to_leader_a05"] = np.clip(1.0 - ydf["f3_pe_ttm_pos"] / np.maximum(ldr_pe, 1.0), -3.0, 0.95).astype(np.float32)

    nu = len(ydf)
    log_ps = np.log(np.where(ydf["f3_ps_ttm"] > 0.01, ydf["f3_ps_ttm"], np.nan)).astype(np.float64)
    mgp = np.where(ydf["f3_gp_yield_ttm"] > 0.005, 1.0 / ydf["f3_gp_yield_ttm"], np.nan)
    log_mgp = np.log(np.clip(mgp, 0.1, 500.0)).astype(np.float64)
    log_pb = np.log(np.where(ydf["f3_pb_pit"] > 0.05, ydf["f3_pb_pit"], np.nan)).astype(np.float64)
    x_rg = np.clip(ydf["f1_rev_ttm_yoy"].to_numpy(dtype=np.float64), -80.0, 300.0)
    x_gm = np.clip(ydf["f2_gm_q"].to_numpy(dtype=np.float64), -50.0, 99.0)
    x_oc = np.clip(ydf["f2_ocf_to_rev_ttm"].to_numpy(dtype=np.float64), -80.0, 80.0)
    x_roe = np.clip(ydf["f2_roe_ann"].to_numpy(dtype=np.float64), -80.0, 120.0)

    res_ps = np.full(nu, np.nan, dtype=np.float32)
    res_mgp = np.full(nu, np.nan, dtype=np.float32)
    res_pb = np.full(nu, np.nan, dtype=np.float32)
    di_yr = ydf["di"].to_numpy()
    _, sp_arr, cnt_arr = np.unique(di_yr, return_index=True, return_counts=True)
    for sp_i, cnt_i in zip(sp_arr, cnt_arr):
        sl = slice(sp_i, sp_i + cnt_i)
        rg_d = x_rg[sl]; gm_d = x_gm[sl]; oc_d = x_oc[sl]; roe_d = x_roe[sl]
        y1 = log_ps[sl]; m1 = np.isfinite(y1) & np.isfinite(rg_d) & np.isfinite(gm_d) & np.isfinite(oc_d)
        if m1.sum() >= 50:
            X1 = np.column_stack([np.ones(m1.sum()), cm.winsorize_cs(rg_d[m1]), cm.winsorize_cs(gm_d[m1]), cm.winsorize_cs(oc_d[m1])])
            b1, *_ = np.linalg.lstsq(X1, y1[m1], rcond=None)
            o1 = np.full(cnt_i, np.nan, dtype=np.float32); o1[m1] = np.clip(y1[m1] - X1 @ b1, -4.0, 4.0).astype(np.float32)
            res_ps[sl] = o1
        y2 = log_mgp[sl]; m2 = np.isfinite(y2) & np.isfinite(rg_d) & np.isfinite(gm_d) & np.isfinite(oc_d)
        if m2.sum() >= 50:
            X2 = np.column_stack([np.ones(m2.sum()), cm.winsorize_cs(rg_d[m2]), cm.winsorize_cs(gm_d[m2]), cm.winsorize_cs(oc_d[m2])])
            b2, *_ = np.linalg.lstsq(X2, y2[m2], rcond=None)
            o2 = np.full(cnt_i, np.nan, dtype=np.float32); o2[m2] = np.clip(y2[m2] - X2 @ b2, -4.0, 4.0).astype(np.float32)
            res_mgp[sl] = o2
        y3 = log_pb[sl]; m3 = np.isfinite(y3) & np.isfinite(roe_d)
        if m3.sum() >= 50:
            X3 = np.column_stack([np.ones(m3.sum()), cm.winsorize_cs(roe_d[m3])])
            b3, *_ = np.linalg.lstsq(X3, y3[m3], rcond=None)
            o3 = np.full(cnt_i, np.nan, dtype=np.float32); o3[m3] = np.clip(y3[m3] - X3 @ b3, -4.0, 4.0).astype(np.float32)
            res_pb[sl] = o3

    ydf["f3_pick_log_ps_resid"] = res_ps
    ydf["f3_pick_log_mgp_resid"] = res_mgp
    ydf["f3_roic_pb_resid_a10"] = res_pb
    ydf["f3_pick_cheap_ps_resid"] = (-res_ps).astype(np.float32)
    ydf["f3_pick_cheap_mgp_resid"] = (-res_mgp).astype(np.float32)
    ydf["f3_cheap_pb_roe_resid"] = (-res_pb).astype(np.float32)

    c_f1 = ["dt", "c6"] + sorted([c for c in ydf.columns if c.startswith("f1_")])
    c_f2 = ["dt", "c6"] + sorted([c for c in ydf.columns if c.startswith("f2_")])
    c_f3 = ["dt", "c6"] + sorted([c for c in ydf.columns if c.startswith("f3_")])

    ydf[c_f1].to_parquet(tmp_dir / f"f1_{yr}_h{hi}.parquet", index=False, compression="snappy")
    ydf[c_f2].to_parquet(tmp_dir / f"f2_{yr}_h{hi}.parquet", index=False, compression="snappy")
    ydf[c_f3].to_parquet(tmp_dir / f"f3_{yr}_h{hi}.parquet", index=False, compression="snappy")
    del ydf
    pa.default_memory_pool().release_unused()
    gc.collect()
    cm.check_mem_guard(f"Step1 {yr} H{hi+1}")


def _worker_phase_d_stitch(cutoff: str, tag: str, tmp_dir_s: str) -> None:
    tmp_dir = Path(tmp_dir_s)
    for prefix in ("f1", "f2", "f3"):
        out_p = cm.CACHE_DIR / f"fam_{prefix}_{tag}.parquet"
        writer = None
        for yr in range(2015, int(cutoff[:4]) + 1):
            for hi in (0, 1):
                yp = tmp_dir / f"{prefix}_{yr}_h{hi}.parquet"
                if not yp.exists(): continue
                pf = pq.ParquetFile(yp)
                for b in pf.iter_batches(batch_size=120_000):
                    tbl = pa.Table.from_batches([b])
                    if writer is None:
                        writer = pq.ParquetWriter(out_p, tbl.schema, compression="snappy", use_dictionary=["dt", "c6"])
                    writer.write_table(tbl)
                del pf
                yp.unlink(missing_ok=True)
                pa.default_memory_pool().release_unused()
        if writer:
            writer.close()
    cm.check_mem_guard("Step1 Phase D stitch")


def run_step(fn, *args):
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=fn, args=args)
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"Subprocess {fn.__name__} failed with exitcode {p.exitcode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    args = ap.parse_args()
    cutoff = args.cutoff
    tag = cm.tag_for_cutoff(cutoff)
    t0 = time.time()

    tmp_dir = cm.CACHE_DIR / f"_tmp_s1_{tag}"
    if tmp_dir.exists(): shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1C-Step1] Phase AB (PIT accounting + {N_SHARDS}-shard split) for {cutoff}...", flush=True)
    run_step(_worker_phase_ab, cutoff, tag, str(tmp_dir))

    print(f"[1C-Step1] Phase C ({N_SHARDS} isolated shard workers)...", flush=True)
    for sid in range(N_SHARDS):
        run_step(_worker_phase_c_shard, sid, str(tmp_dir))

    print(f"[1C-Step1] Phase D (half-year spawn workers + stitch)...", flush=True)
    for yr in range(2015, int(cutoff[:4]) + 1):
        for hi, (sd, ed) in enumerate(((f"{yr}-01-01", f"{yr}-06-30"), (f"{yr}-07-01", f"{yr}-12-31"))):
            if sd <= cutoff:
                run_step(_worker_phase_d_half, yr, hi, sd, min(ed, cutoff), str(tmp_dir))
    run_step(_worker_phase_d_stitch, cutoff, tag, str(tmp_dir))

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[1C-Step1] ALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
