#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_w2_panel_from_w1.py — Augment w1 lingering_dragon_universe_pit with exits, 5m coverage, SW2 MR & reb-ZT."""
from __future__ import annotations

import os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
W1_PQ = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w1_anatomy/lingering_dragon_universe_pit.parquet"
OUT_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
sys.path.insert(0, str(SIM / "backtests_astock/rd_tgb_top10_w1_20261211/track_cb"))
sys.path.insert(0, str(OUT_DIR))
import _common_26h2 as c26  # noqa: E402
import _cb_common as cbc  # noqa: E402


def main():
    t0 = time.time()
    ctx = c26.load_market_context()
    w1 = pd.read_parquet(W1_PQ)
    print(f"Loaded w1 universe: {w1.shape} in {time.time()-t0:.1f}s")

    # Normalize column names to match eval_lib / 03_mine
    w1 = w1.rename(columns={
        "t0_open": "open", "t0_pre_close": "pre_close", "t0_open_ret": "open_ret",
        "t0_buyable_open": "buyable_open",
        "t1_days_since_zt": "t1_ds_zt", "t1_max_streak_25d": "t1_max_stk_25d",
        "t1_amt_20d_max": "t1_max_amt_20d",
        "t1_wave_miss_streak": "we_miss_streak", "t1_wave_lead_cnt": "we_lead_cnt",
        "t1_wave_elo_score": "we_elo_score", "t1_aw_archetype_tag": "aw_tag",
        "t1_aw_youzi_score": "aw_score", "t1_mkt_amt_yi": "t1_mkt_amt_yi",
        "t1_lhb_zyd_net_w": "t1_zydl_net_w", "t1_lhb_famous_net_w": "t1_fyz_net_w",
        "t1_zsxq_eod_all_z60": "t1_zsxq_z60", "t1_zsxq_eod_indep_cnt": "t1_zsxq_indep_cnt",
        "t1_zsxq_eod_risk_alert_cnt": "t1_zsxq_risk_5d",
        "t0_zsxq_preopen_indep_cnt": "t0_zsxq_preopen_cnt", "t0_zsxq_preopen_z60": "t0_zsxq_preopen_z60",
        "t0_tgb_frag_cnt": "tgb_mention_cnt", "t0_tgb_kol_cnt": "tgb_kol_cnt",
        "t0_tgb_bull_cnt": "tgb_bull_cnt", "t0_tgb_watch_cnt": "tgb_watch_cnt", "t0_tgb_bear_cnt": "tgb_bear_cnt",
        "fwd_t0o_t1o_ret": "g_t1o", "fwd_t0o_t1o_ed": "ed_t1o",
        "fwd_t0o_t1c_ret": "g_t1c", "fwd_t0o_t1c_ed": "ed_t1c",
        "fwd_t0o_t2c_ret": "g_t2c", "fwd_t0o_t2c_ed": "ed_t2c",
        "fwd_t0o_t3c_ret": "g_t3c", "fwd_t0o_t3c_ed": "ed_t3c",
        "fwd_t0o_t5c_ret": "g_t5c", "fwd_t0o_t5c_ed": "ed_t5c",
        "fwd_t0c_t1c_ret": "g_tail",
    })
    w1["is_species1"] = w1["is_species1_yaogu"].fillna(False).astype(bool)
    w1["is_species2"] = w1["is_species2_zhongjun"].fillna(False).astype(bool)
    w1["t1_mkt_t"] = w1["t1_date"].map(ctx["mkt_t_map"])
    w1["t1_real_turn"] = np.where(
        w1["t1_real_free_mcap_yi"].fillna(0.0) > 0.0,
        w1["t1_amt_yi"].astype(float) / w1["t1_real_free_mcap_yi"].astype(float) * 100.0,
        w1["t1_turn_pct"].astype(float),
    )
    w1["a14_pass"] = (
        (~w1["t1_zdjk_active"].fillna(False))
        & (w1["t1_reg_letter_10d"].fillna(0) == 0)
        & (w1["t1_halt_10d"].fillna(0) == 0)
        & (~w1["t1_tox_90d"].fillna(False))
        & (~w1["t1_veto_a3"].fillna(False))
        & (~w1["t1_veto_a4"].fillna(False))
    )
    w1["is_abn12_pool"] = w1["is_sabn12_s4_cand"].fillna(False).astype(bool)
    w1["is_duli4b_pool"] = (w1["mkt"] != "20cm") & (w1["t1_streak"] == 4) & (w1["t1_is_zt"].fillna(False))
    w1["is_core30_pool"] = (
        (w1["t1_amt_yi"] >= 30.0) & (w1["t1_mkt_adv_pct"] < 35.0)
        & (w1["t1_dist_ma20"] > 0.0) & (w1["t1_dist_ma5"] >= -0.005) & (w1["open_ret"] <= -0.005)
    )
    w1["is_f064_pool"] = (w1["mkt"] != "20cm") & (w1["t1_zt_cnt_20d"] >= 1) & (w1["open_ret"].between(-0.035, 0.01))
    mult_up = np.where(w1["mkt"] == "20cm", 1.20, 1.10)
    mult_dn = np.where(w1["mkt"] == "20cm", 0.80, 0.90)
    w1["zt_px"] = np.floor(w1["pre_close"].astype(float) * mult_up * 100.0 + 0.5) / 100.0
    w1["dt_px"] = np.floor(w1["pre_close"].astype(float) * mult_dn * 100.0 + 0.5) / 100.0

    # Load SFC for ucodes only to add t1_consec_yin, t1_amt_vs_ma5, t1_dd_from_peak25, zt93/ma5/trail exits
    ucodes = set(w1["code6"].unique())
    sfc = pq.read_table(
        c26.SFC_PQ,
        columns=["date", "code6", "mkt", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret", "amt_yi", "is_zt", "is_dt", "is_yizi", "listed_days"],
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-09-01")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["code6"].isin(ucodes)].sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    # Vectorized consec_yin, amt_vs_ma5, dd_from_peak25
    n = len(sfc)
    idx = np.arange(n, dtype=np.int32)
    chg = (sfc["code6"] != sfc["code6"].shift(1)).to_numpy()
    is_yin = (sfc["close"] < sfc["open"]).fillna(False).to_numpy(bool)
    non_yin = np.maximum.accumulate(np.where((~is_yin) | chg, idx, -1))
    sfc["consec_yin"] = np.where(is_yin, idx - np.where(chg, idx - 1, non_yin), 0).astype(np.int16)
    g = sfc.groupby("code6", sort=False)
    amt_ma5 = g["amt_yi"].rolling(5, min_periods=1).mean().to_numpy()
    sfc["amt_vs_ma5"] = sfc["amt_yi"] / np.where(amt_ma5 > 0, amt_ma5, np.nan)
    pk25 = g["adj_close"].rolling(25, min_periods=1).max().to_numpy()
    sfc["dd_from_peak25"] = sfc["adj_close"] / np.where(pk25 > 0, pk25, np.nan) - 1.0
    sfc["ma5_adj"] = g["adj_close"].rolling(5, min_periods=5).mean().to_numpy()
    pc = sfc["pre_close"].replace(0.0, np.nan)
    sfc["lower_shadow"] = (np.minimum(sfc["open"], sfc["close"]) - sfc["low"]) / pc
    sfc["upper_shadow"] = (sfc["high"] - np.maximum(sfc["open"], sfc["close"])) / pc

    t1_extra = sfc[["date", "code6", "consec_yin", "amt_vs_ma5", "dd_from_peak25", "lower_shadow", "upper_shadow"]].rename(
        columns={"date": "t1_date", "consec_yin": "t1_consec_yin", "amt_vs_ma5": "t1_amt_vs_ma5",
                 "dd_from_peak25": "t1_dd_from_peak25", "lower_shadow": "t1_lower_shadow", "upper_shadow": "t1_upper_shadow"}
    )
    w1 = w1.merge(t1_extra, on=["t1_date", "code6"], how="left")
    print(f"Merged T-1 extra features in {time.time()-t0:.1f}s")
    return w1, sfc, ctx


if __name__ == "__main__":
    w1, sfc, ctx = main()
    # Add fast zt93, ma5, trail exits & hs300 hold returns + SW2 MR + 5m availability
    sys.path.insert(0, str(OUT_DIR))
    import _w2_exits_helper as eh  # will write next
