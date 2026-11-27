#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1C Step 4 (Year-by-Year Streaming < 0.6 GB Peak RSS):
Build Family F6 (Mutual Fund Holdings PIT, 16 factors) from a_fund_holdings_pit_2015_2026.parquet.
Zero yfinance / Zero akshare.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    args = ap.parse_args()
    cutoff = args.cutoff
    tag = cm.tag_for_cutoff(cutoff)
    t0 = time.time()

    cal_dates = np.array(json.load(open(cm.CACHE_DIR / f"cal_{tag}.json")), dtype=str)
    n_cal = len(cal_dates)

    read_cols = [
        "code", "report_date", "pit_avail_date", "fund_cnt", "hold_mv",
        "hold_pct_float", "hold_pct_total", "prev_q_fund_cnt", "fund_cnt_qoq",
        "hold_pct_float_qoq", "prev_yoy_fund_cnt", "fund_cnt_yoy",
        "hold_pct_float_yoy", "new_inst_entry", "em_hold_chg_pct",
    ]
    fh = pd.read_parquet(cm.DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", columns=read_cols)
    fh["c6"] = fh["code"].astype(str).str.zfill(6)
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh = fh[fh["pit_avail_date"] < cutoff].copy()
    fh["avail_idx"] = np.searchsorted(cal_dates, fh["pit_avail_date"].to_numpy(dtype=str), side="right").astype(np.int32)
    fh = fh[fh["avail_idx"] < n_cal].sort_values(["c6", "avail_idx", "report_date"]).drop_duplicates(["c6", "avail_idx"], keep="last")
    num_cols = [
        "fund_cnt", "hold_mv", "hold_pct_float", "hold_pct_total",
        "prev_q_fund_cnt", "fund_cnt_qoq", "hold_pct_float_qoq",
        "prev_yoy_fund_cnt", "fund_cnt_yoy", "hold_pct_float_yoy",
        "new_inst_entry", "em_hold_chg_pct",
    ]
    for nc in num_cols:
        fh[nc] = fh[nc].astype(np.float32)
    keep_cols = ["c6", "avail_idx"] + num_cols
    fh_s = fh[keep_cols].sort_values(["avail_idx", "c6"]).reset_index(drop=True)
    del fh; gc.collect()

    u_path = cm.CACHE_DIR / f"univ_{tag}.parquet"
    f1_p = cm.CACHE_DIR / f"fam_f1_{tag}.parquet"
    out_p = cm.CACHE_DIR / f"fam_f6_{tag}.parquet"
    writer = None

    for yr in range(2015, int(cutoff[:4]) + 1):
        for s_d, e_d in ((f"{yr}-01-01", f"{yr}-06-30"), (f"{yr}-07-01", f"{yr}-12-31")):
            if s_d > cutoff:
                continue
            flt = [("dt", ">=", s_d), ("dt", "<=", min(e_d, cutoff))]
            univ = pd.read_parquet(u_path, columns=["dt", "date_idx", "c6", "list_days_t1", "sw2_id"], filters=flt).reset_index(drop=True)
            if univ.empty:
                del univ
                continue
            f1_sub = pd.read_parquet(f1_p, columns=["f1_rev_q_yoy_pct_mkt", "f1_g_tier_score"], filters=flt).reset_index(drop=True)
            nu = len(univ)
            udt = univ["dt"].to_numpy()
            udi = univ["date_idx"].to_numpy(dtype=np.int32)
            uc6 = univ["c6"].to_numpy()
            usw2 = univ["sw2_id"].to_numpy()
            post_first_q = (udt >= "2015-05-04") & (univ["list_days_t1"].to_numpy() >= 90)
            del univ

            u_key = pd.DataFrame({"_row": np.arange(nu, dtype=np.int32), "date_idx": udi, "c6": uc6}).sort_values(["date_idx", "c6"])
            m = pd.merge_asof(u_key, fh_s, left_on="date_idx", right_on="avail_idx", by="c6", direction="backward").sort_values("_row").reset_index(drop=True)
            del u_key

            def get_arr(col: str, fill_zero: bool = True) -> np.ndarray:
                a = m[col].to_numpy(dtype=np.float32)
                return np.where(post_first_q, np.nan_to_num(a, nan=0.0) if fill_zero else a, np.nan).astype(np.float32)

            fc = np.maximum(get_arr("fund_cnt", True), 0.0)
            prev_yoy_fc = np.maximum(get_arr("prev_yoy_fund_cnt", True), 0.0)
            prev_q_fc = np.maximum(get_arr("prev_q_fund_cnt", True), 0.0)
            hp_flt = np.clip(get_arr("hold_pct_float", True), 0.0, 100.0)
            hp_tot = np.clip(get_arr("hold_pct_total", True), 0.0, 100.0)
            hmv = np.maximum(get_arr("hold_mv", True), 0.0)
            hp_yoy = np.clip(get_arr("hold_pct_float_yoy", True), -50.0, 50.0)
            hp_qoq = np.clip(get_arr("hold_pct_float_qoq", True), -50.0, 50.0)
            new_ent = get_arr("new_inst_entry", True)
            em_chg = get_arr("em_hold_chg_pct", False)
            prev_yoy_hp = hp_flt - hp_yoy
            del m

            df6 = pd.DataFrame({"dt": udt, "c6": uc6})
            df6["f6_fund_cnt_log"] = np.log1p(fc).astype(np.float32)
            df6["f6_fund_hold_pct_float"] = hp_flt.astype(np.float32)
            df6["f6_fund_hold_pct_total"] = hp_tot.astype(np.float32)
            df6["f6_fund_hold_mv_log"] = np.log1p(hmv / 1e8).astype(np.float32)
            df6["f6_fund_cnt_yoy_chg"] = (np.log1p(fc) - np.log1p(prev_yoy_fc)).astype(np.float32)
            df6["f6_fund_hold_pct_yoy_chg"] = hp_yoy.astype(np.float32)
            df6["f6_fund_cnt_qoq_chg"] = (np.log1p(fc) - np.log1p(prev_q_fc)).astype(np.float32)
            df6["f6_fund_hold_pct_qoq_chg"] = hp_qoq.astype(np.float32)
            df6["f6_fund_new_inst_entry"] = new_ent.astype(np.float32)
            df6["f6_fund_underwt_to_overwt"] = np.where(post_first_q, ((prev_yoy_hp < 1.0) & (hp_yoy >= 0.5) & (hp_yoy <= 6.0)).astype(np.float32), np.nan).astype(np.float32)

            tmp_f = pd.DataFrame({"di": udi, "sw2": usw2, "fc": fc, "hp": hp_flt})
            df6["f6_fund_cnt_pct_sw2"] = tmp_f.groupby(["di", "sw2"], sort=False)["fc"].rank(pct=True).to_numpy(dtype=np.float32)
            sw2_hp_med = tmp_f.groupby(["di", "sw2"], sort=False)["hp"].transform("median").to_numpy(dtype=np.float32)
            df6["f6_fund_hold_pct_vs_sw2"] = (hp_flt - sw2_hp_med).astype(np.float32)
            del tmp_f

            df6["f6_fund_overcrowded_exit"] = np.where(post_first_q, ((hp_flt >= 15.0) & (hp_yoy < -1.0)).astype(np.float32), np.nan).astype(np.float32)
            df6["f6_fund_accel_x_rev_accel"] = (df6["f6_fund_cnt_yoy_chg"] * f1_sub["f1_rev_q_yoy_pct_mkt"].to_numpy(dtype=np.float32)).astype(np.float32)
            df6["f6_fund_underowned_growth"] = np.where(post_first_q, ((hp_flt < 2.0) & (f1_sub["f1_g_tier_score"].to_numpy(dtype=np.float32) >= 3.0)).astype(np.float32), np.nan).astype(np.float32)
            df6["f6_fund_em_chg_pct"] = np.clip(em_chg, -80.0, 300.0).astype(np.float32)
            del f1_sub

            tbl = pa.Table.from_pandas(df6, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_p, tbl.schema, compression="snappy")
            writer.write_table(tbl, row_group_size=150_000)
            del df6, tbl
            pa.default_memory_pool().release_unused()
            gc.collect()

    if writer: writer.close()
    cm.check_mem_guard("Step4 saved F6")
    print(f"[1C-Step4] ALL DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
