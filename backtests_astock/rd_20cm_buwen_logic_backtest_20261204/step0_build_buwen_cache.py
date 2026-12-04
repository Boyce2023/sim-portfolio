#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_buwen_cache.py — Build strictly PIT 2021-2026 20cm feature & exit store (zero yfinance, zero static industries)."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _us_tech_lib as utl  # noqa: E402
import _zsxq_pit_lib as zpl  # noqa: E402
import _theme_dyn_lib as tdl  # noqa: E402
import _chip_res_lib as crl  # noqa: E402
import _sim_helper as sh  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
PWL20_PQ = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet"
PB20_IDX_PKL = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204/_cache/daily_idx20_full.pkl"
IDX_CACHE = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"


def build_cache(max_dt: str = "2026-12-03", save_name: str = "pool_buwen_20cm.parquet") -> pd.DataFrame:
    t0 = time.time()
    print(f"[Step0] Loading panel20_enriched <= {max_dt}...", flush=True)
    p20 = pd.read_parquet(PWL20_PQ)
    p20 = p20[p20["dt"] <= max_dt].sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    cal_dates = sorted(p20["dt"].unique().tolist())

    csi300 = {k: float(v) for k, v in json.loads(IDX_CACHE.read_text())["sh000300"].items() if k <= max_dt}
    us_df = utl.build_us_tech_for_ashare(cal_dates)
    plate_dyn = tdl.build_plate_history_stats(p20, cal_dates, csi300, us_df, max_dt)

    print("[Step0] Computing stock wave & mcap features on full 20cm panel...", flush=True)
    p20 = crl.compute_stock_wave_and_mcap_features(p20)

    # Filter to Pool 1 (prev_is_zt) union Pool 2 (elig_a | elig_b)
    m_pool = p20["prev_is_zt"].eq(True) | (
        p20["hygiene_std"].eq(True) & ((p20["prev_streak"] == 1) | (p20["kpl180_hit"].eq(1) & (p20["d10_max_streak"].fillna(0) >= 2)))
    )
    cand = p20.loc[m_pool].copy().reset_index(drop=True)
    del p20
    print(f"[Step0] Filtered candidate rows: {len(cand)} (in {time.time()-t0:.1f}s)", flush=True)

    cand = cand.merge(us_df, on="dt", how="left")
    cand = cand.merge(plate_dyn, on=["dt", "p1"], how="left")
    for c in ["plate_active_days_20d", "theme_us_corr_60d", "theme_csi_corr_20d"]:
        cand[c] = cand[c].fillna(0.0)

    # Compute plate_amt_rank_20cm within same (dt, p1) among candidates
    has_p = cand["p1"] != ""
    cand["plate_amt_rank_20cm"] = 99.0
    cand.loc[has_p, "plate_amt_rank_20cm"] = cand.loc[has_p].groupby(["dt", "p1"])["prev_amt_yi"].rank(ascending=False, method="min")

    # Market volume & 20cm breadth dynamics (strictly <= T-1)
    mkt_u = cand[["dt", "prev_mkt_amt_yi", "prev_mkt20_zt"]].drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
    mkt_u["mkt_amt_ma20"] = mkt_u["prev_mkt_amt_yi"].rolling(20, min_periods=5).mean()
    mkt_u["mkt_amt_ratio_20d"] = (mkt_u["prev_mkt_amt_yi"] / mkt_u["mkt_amt_ma20"]).fillna(1.0)
    mkt_u["mkt20_zt_ma10"] = mkt_u["prev_mkt20_zt"].rolling(10, min_periods=3).mean().fillna(5.0)
    cand = cand.merge(mkt_u[["dt", "mkt_amt_ratio_20d", "mkt20_zt_ma10"]], on="dt", how="left")

    # Attach ZSXQ KPL_THEME ts & 20d rolling msg sum (strictly <= T 09:25)
    ind = pd.read_parquet(tdl.W1_IND_PQ)
    kpl_ts = ind[(ind["layer"] == "KPL_THEME") & (ind["dt"] <= max_dt)].copy().sort_values(["industry", "dt"])
    kpl_ts["kpl_msg_20d_sum"] = kpl_ts.groupby("industry")["ind_msg_cnt"].rolling(20, min_periods=1).sum().reset_index(level=0, drop=True)
    kpl_cols = ["solid_ewma_7d", "ind_msg_cnt", "kpl_msg_20d_sum", "ind_money_confirm_5d", "flaky_ratio_5d", "spiral_break_flag"]
    kpl_m = kpl_ts[["dt", "industry"] + kpl_cols].rename(columns={"industry": "p1", **{c: f"kpl_{c}" if not c.startswith("kpl_") else c for c in kpl_cols}}).drop_duplicates(["dt", "p1"])
    cand = cand.merge(kpl_m, on=["dt", "p1"], how="left")

    print("[Step0] Computing ZSXQ stock 60d/180d & Broker 180d coverage...", flush=True)
    zs_df = zpl.compute_zsxq_stock_coverage_pit(cand[["dt", "c6"]], max_dt=max_dt)
    cand = pd.concat([cand, zs_df], axis=1)
    cand["broker_rep_180d"] = zpl.compute_broker_reports_180d_pit(cand[["dt", "c6"]], max_dt=max_dt)

    print("[Step0] Simulating causal exits (T+1, Sig_T+3=D3, D4, Simple2)...", flush=True)
    with open(PB20_IDX_PKL, "rb") as f:
        daily_idx = pickle.load(f)
    cand = sh.attach_exit_simulations(cand, daily_idx)

    # Compute strictly settled trailing 45d Big-vs-Mid chip resistance on prev_is_zt pool
    zt_m = cand["prev_is_zt"].eq(True)
    cand["big_vs_mid_eff_t1_45d"] = 0.0
    cand["big_vs_mid_eff_d3_45d"] = 0.0
    cand.loc[zt_m, "big_vs_mid_eff_t1_45d"] = crl.compute_settled_big_vs_mid_eff(cand.loc[zt_m], "t1_ret_030", "t1_exit_date", cal_dates, 45)
    cand.loc[zt_m, "big_vs_mid_eff_d3_45d"] = crl.compute_settled_big_vs_mid_eff(cand.loc[zt_m], "d3_ret_030", "d3_exit_date", cal_dates, 45)

    out_p = CACHE_DIR / save_name
    cand.to_parquet(out_p, index=False)
    print(f"[Step0 DONE in {time.time()-t0:.1f}s] Saved {out_p.name}: {len(cand)} rows, {len(cand.columns)} cols", flush=True)
    return cand


if __name__ == "__main__":
    build_cache()
