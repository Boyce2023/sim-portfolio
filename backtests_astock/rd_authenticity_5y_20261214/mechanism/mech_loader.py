#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared PIT authenticity loader & D15 single-slot / DEW evaluator for 5-dim mechanism analysis."""
from __future__ import annotations
import os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_DIR = SIM / "backtests_astock/rd_authenticity_5y_20261214"
OUT = RD_DIR / "mechanism"
AUTH_PQ = RD_DIR / "authenticity_pit_5y.parquet"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
for _p in (W2A, W2B):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2a_common as wc  # noqa: E402
import _w2b_lib as w2b  # noqa: E402

KEY_AUTH_COLS = [
    "date", "code6", "sw2_ex_corr_60d", "sw2_ex_corr_120d", "sw2_max_20d_corr_120d",
    "sw2_top15_ex_ret_120d", "sw2_top15_zt_rate_120d", "kpl_ex_corr_20d", "kpl_ex_corr_60d",
    "kpl_ex_corr_120d", "kpl_max_20d_corr_120d", "kpl_top15_ex_ret_120d", "kpl_top15_zt_rate_120d",
    "kpl_market_core_tier", "kpl_on_t1", "kpl_theme_cnt_180d", "kpl_theme_cnt_365d",
    "kpl_is_first_label", "kpl_distinct_plates_180d", "kpl_theme_focus_180d", "kpl_early_pioneer",
    "sw2_purity_in_theme", "mainop_top1_rev_pct", "mainop_match_kpl", "mainop_match_rev_pct",
    "mainop_new_match_kpl", "sw_match_kpl", "mainbiz_match_kpl", "mainbiz_tier",
    "rev_top1_sw2_corr_60d", "rev_own_sw2_rank_60d", "rev_top1_kpl_corr_20d", "rev_top1_kpl_corr_60d",
    "target_kpl_corr_rank_20d", "target_kpl_corr_rank_60d", "target_kpl_corr_rank_120d",
    "target_kpl_corr_pct_20d", "target_kpl_corr_pct_60d", "target_kpl_corr_pct_120d",
    "revealed_regime_shift", "is_orthodox_union", "broker_rpt_cnt_180d", "broker_org_cnt_180d",
    "broker_hit_theme_180d", "fund_cnt_pit", "fund_hold_pct_pit", "inst_survey_org_180d",
    "notice_abn_clarify_90d", "notice_toxic_90d", "ir_pos_supply_180d", "ir_neg_coldwater_180d",
    "ir_neg_coldwater_90d", "ir_net_verify_180d", "tape_corr_60d", "tape_corr_120d",
    "tape_max_20d_corr", "tape_top15_ex_ret", "tape_top15_zt_rate", "tape_main_up_sync_score",
    "hard_falsify_flag", "auth_tape_nonfin_score", "auth_nonfin_tier", "auth_inst_trad_score",
]

def load_enriched_pools_and_ledgers():
    pp = pickle.load(open(OUT / "passing_pools.pkl", "rb"))
    led = pickle.load(open(OUT / "baseline_ledgers_with_exits.pkl", "rb"))
    codes = sorted({str(c).zfill(6) for d in list(pp["pools"].values()) + list(led.values()) for c in d["c6"].unique()})
    pf = pq.ParquetFile(AUTH_PQ)
    avail = [c for c in KEY_AUTH_COLS if c in pf.schema.names]
    adf = pq.read_table(AUTH_PQ, columns=avail, filters=[("code6", "in", codes)]).to_pandas()
    adf["date"] = adf["date"].astype(str).str[:10]
    adf["code6"] = adf["code6"].astype(str).str.zfill(6)
    adf = adf.drop_duplicates(["date", "code6"])

    pools_e, led_e = {}, {}
    for k, df in pp["pools"].items():
        d = df.copy()
        d["dt"] = d["dt"].astype(str).str[:10]
        d["c6"] = d["c6"].astype(str).str.zfill(6)
        pools_e[k] = d.merge(adf, left_on=["dt", "c6"], right_on=["date", "code6"], how="left")
    for k, df in led.items():
        d = df.copy()
        d["dt"] = d["dt"].astype(str).str[:10]
        d["c6"] = d["c6"].astype(str).str.zfill(6)
        led_e[k] = d.merge(adf, left_on=["dt", "c6"], right_on=["date", "code6"], how="left")
    return pools_e, led_e, pp["cal_10cm"], pp["c300_10cm"]

def dew_stats(df: pd.DataFrame, ret_col: str = "net_ret_080") -> dict:
    if df.empty or df[ret_col].notna().sum() == 0:
        return {"n": 0, "days": 0, "dew_pct": np.nan, "avg_pct": np.nan, "wr_pct": np.nan, "nav80x": 1.0}
    sub = df.dropna(subset=[ret_col])
    d_mean = sub.groupby("dt")[ret_col].mean()
    arr = sub[ret_col].to_numpy(float)
    return {
        "n": int(len(arr)), "days": int(len(d_mean)),
        "dew_pct": round(float(d_mean.mean() * 100.0), 2),
        "avg_pct": round(float(arr.mean() * 100.0), 2),
        "wr_pct": round(float((arr > 0).mean() * 100.0), 1),
        "big_win20_n": int((arr >= 0.20).sum()), "big_loss8_pct": round(float((arr <= -0.08).mean() * 100.0), 1),
        "nav80x": round(float(np.prod(1.0 + d_mean.to_numpy(float))), 3),
    }

def eval_slot_fast(sub: pd.DataFrame, strat: str, cal_10cm: list[str], c300_10cm: np.ndarray, pack_20: dict | None = None) -> dict:
    if not strat.startswith("20cm_"):
        ev = wc.eval_single_slot_d15(sub, strat, cal_10cm, c300_10cm)
        pk = ev["_picked"]
        return {
            "21_24": ev["P1_21_24"]["nav80"], "25": ev["P2_2025"]["nav80"], "26": ev["P5_26_ALL"]["nav80"],
            "5Y": ev["P6_5Y"]["nav80"], "n": ev["P6_5Y"]["n"], "wr": ev["P6_5Y"]["wr80"],
            "mdd": ev["P6_5Y"]["mdd80"], "ex300_pp": ev["P6_5Y"]["ex300_pp"], "_picked": pk,
        }
    cands = pd.DataFrame({
        "dt": sub["dt"], "exit_dt": sub["ed_use"].astype(str).str[:10], "hhmm": 925, "c6": sub["c6"],
        "name": sub["name"].astype(str), "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
        "score": sub["_sc_use"].astype(float), "tie_bps": sub["tie_bps"].fillna(0.0).astype(float),
        "buy_ao": sub["adj_open"].astype(float), "leg": strat.replace("20cm_", ""),
    }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    cands = cands.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
    eps = [("Y21_24", "2021-01-04", "2024-12-31"), ("Y2025", "2025-01-01", "2025-12-31"),
           ("OOS_2026", "2026-01-01", "2026-12-03"), ("FULL_5Y", "2021-01-04", "2026-12-03")]
    ev = w2b.calc_slot1_5y_metrics(cands, pack_20["all_dts"], pack_20["adjc"], pack_20["csi300"], pack_20["csi1000"], epochs=eps, keep_picked=True)
    pk = ev["FULL_5Y"]["_picked80"].copy()
    if not pk.empty:
        pk["net_ret_080"] = pk["net_ret"].astype(float)
    return {
        "21_24": ev["Y21_24"]["nav80x"], "25": ev["Y2025"]["nav80x"], "26": ev["OOS_2026"]["nav80x"],
        "5Y": ev["FULL_5Y"]["nav80x"], "n": ev["FULL_5Y"]["n"], "wr": ev["FULL_5Y"]["wr80%"],
        "mdd": ev["FULL_5Y"]["mdd80%"], "ex300_pp": ev["FULL_5Y"]["c300_ex80_pp"], "_picked": pk,
    }
