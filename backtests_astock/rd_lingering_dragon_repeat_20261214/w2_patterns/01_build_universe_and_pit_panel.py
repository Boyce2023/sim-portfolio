#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01_build_universe_and_pit_panel.py — Build strict-PIT 5Y lingering dragon universe & precomputed exits."""
from __future__ import annotations

import json
import math
import os
import sys
import time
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
OUT_DIR = SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w2_patterns"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SIM / "backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2"))
import _common_26h2 as c26  # noqa: E402


def _compute_abn_series_fast(sfc_sub: pd.DataFrame, cal: list[str], idx_maps: dict, need_pairs: set[tuple[str, str]]) -> dict[tuple[str, str], tuple[float, float]]:
    """Exact causal space_10d100 / space_30d200 computed only at need_pairs (exact match to _common_26h2)."""
    d2i = {d: i for i, d in enumerate(cal)}
    bms = {"60": idx_maps["sh000002"], "00": idx_maps["sz399107"], "30": idx_maps["sz399102"], "68": idx_maps["sh000688"]}
    imaps = {k: [float(bms[k].get(d, 0.0)) for d in cal] for k in bms}
    sp_map: dict[tuple[str, str], tuple[float, float]] = {}
    for c6, grp in sfc_sub.sort_values(["code6", "date"], kind="mergesort").groupby("code6", sort=False):
        c6s = str(c6).zfill(6)
        p2 = c6s[:2]
        if p2 not in imaps:
            continue
        dts = grp["date"].tolist()
        ac = grp["adj_close"].fillna(0.0).to_numpy(float)
        ld = grp["listed_days"].fillna(0.0).to_numpy(float)
        mi = [d2i.get(d, -1) for d in dts]
        imap_arr = imaps[p2]
        n = len(dts)
        chain = [1.0] * n
        for t in range(1, n):
            if mi[t] > 0 and mi[t - 1] >= 0:
                vc, vp = imap_arr[mi[t]], imap_arr[mi[t] - 1]
                chain[t] = chain[t - 1] * (vc / vp) if (vc > 0.0 and vp > 0.0) else chain[t - 1]
            else:
                chain[t] = chain[t - 1]
        f10 = f30 = 0
        for t in range(1, n):
            at = ac[t]
            if ld[t] <= 5.0 or at <= 0.0 or ac[t - 1] <= 0.0:
                f10 = f30 = t
                if (dts[t], c6s) in need_pairs:
                    sp_map[(dts[t], c6s)] = (100.0, 200.0)
                continue
            if mi[t] - mi[t - 1] > 1:
                if t - 1 > f10: f10 = t - 1
                if t - 1 > f30: f30 = t - 1
            ct = chain[t]
            want = (dts[t], c6s) in need_pairs
            lo10 = max(f10, t - 10)
            sp10 = 100.0
            trig10 = False
            if lo10 <= t - 1 and at >= 1.45 * float(np.min(ac[lo10:t])):
                v10 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
                if v10 >= 100.0:
                    trig10 = True
                    sp10 = 100.0 - v10
                elif want:
                    ln10 = max(f10, t - 9)
                    sp10 = min((ac[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln10, t + 1))
            elif want and lo10 <= t - 1:
                ln10 = max(f10, t - 9)
                sp10 = min((ac[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln10, t + 1))
            if trig10:
                f10 = t
            lo30 = max(f30, t - 30)
            sp30 = 200.0
            trig30 = False
            if lo30 <= t - 1 and at >= 2.25 * float(np.min(ac[lo30:t])):
                v30 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
                if v30 >= 200.0:
                    trig30 = True
                    sp30 = 200.0 - v30
                elif want:
                    ln30 = max(f30, t - 29)
                    sp30 = min((ac[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
            elif want and lo30 <= t - 1:
                ln30 = max(f30, t - 29)
                sp30 = min((ac[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
            if trig30:
                f30 = t
            if want:
                sp_map[(dts[t], c6s)] = (round(float(sp10), 2), round(float(sp30), 2))
    return sp_map


def build_sfc_panel(ctx: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load SFC 2021-2026, compute strict causal T-1 indicators, and filter lingering dragon universe."""
    t0 = time.time()
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "intraday_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "dist_ma60", "turn_20d_mean", "amt_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi",
        "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "margin_elig", "rzjme_yi", "reg_risk_10d", "reg_letter_10d",
        "halt_10d", "zdjk_active", "tox_90d", "fund_cnt_strict_pit", "top50_pm_cnt",
    ]
    sfc = pq.read_table(
        c26.SFC_PQ, columns=cols,
        filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-01-04")],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    sfc["real_turn"] = np.where(
        sfc["real_free_mcap_yi"].fillna(0.0) > 0.0,
        sfc["amt_yi"].astype(float) / sfc["real_free_mcap_yi"].astype(float) * 100.0,
        sfc["turn_pct"].astype(float),
    )
    # Market-wide daily stats (for T-1 / T-2 comparison)
    nonst = sfc[~sfc["is_st"].fillna(True)]
    mkt_day = nonst.groupby("date", sort=True).agg(
        mkt_max_streak=("streak", "max"),
        mkt_zt_cnt=("is_zt", "sum"),
        mkt_dt_cnt=("is_dt", "sum"),
    ).reset_index()
    mkt_day = mkt_day.sort_values("date").reset_index(drop=True)
    mkt_max_map = dict(zip(mkt_day["date"], mkt_day["mkt_max_streak"]))
    mkt_zt_map = dict(zip(mkt_day["date"], mkt_day["mkt_zt_cnt"]))
    mkt_dt_map = dict(zip(mkt_day["date"], mkt_day["mkt_dt_cnt"]))

    n = len(sfc)
    idx = np.arange(n, dtype=np.int32)
    chg = (sfc["code6"] != sfc["code6"].shift(1)).to_numpy()
    gs = np.maximum.accumulate(np.where(chg, idx, 0))
    iz = sfc["is_zt"].fillna(False).to_numpy(bool)
    lz = np.maximum.accumulate(np.where(iz, idx, -1))
    sfc["ds_zt"] = np.where(lz >= gs, idx - lz, 999).astype(np.int32)

    # Consecutive yin (close < open) & consecutive down (ret < 0)
    is_yin = (sfc["close"] < sfc["open"]).fillna(False).to_numpy(bool)
    non_yin_idx = np.maximum.accumulate(np.where((~is_yin) | chg, idx, -1))
    sfc["consec_yin"] = np.where(is_yin, idx - np.where(chg, idx - 1, non_yin_idx), 0).astype(np.int16)
    is_dn = (sfc["ret"] < 0).fillna(False).to_numpy(bool)
    non_dn_idx = np.maximum.accumulate(np.where((~is_dn) | chg, idx, -1))
    sfc["consec_down"] = np.where(is_dn, idx - np.where(chg, idx - 1, non_dn_idx), 0).astype(np.int16)

    g = sfc.groupby("code6", sort=False)
    sfc["ma5_adj"] = g["adj_close"].rolling(5, min_periods=5).mean().to_numpy()
    sfc["ma10_adj"] = g["adj_close"].rolling(10, min_periods=10).mean().to_numpy()
    sfc["ma20_adj"] = g["adj_close"].rolling(20, min_periods=20).mean().to_numpy()
    sfc["dist_ma10"] = sfc["adj_close"] / sfc["ma10_adj"] - 1.0
    sfc["amt_5d_mean"] = g["amt_yi"].rolling(5, min_periods=1).mean().to_numpy()
    sfc["amt_vs_ma5"] = sfc["amt_yi"] / sfc["amt_5d_mean"].replace(0.0, np.nan)
    sfc["amt_vs_ma20"] = sfc["amt_yi"] / sfc["amt_20d_mean"].replace(0.0, np.nan)
    sfc["real_turn_5d"] = g["real_turn"].rolling(5, min_periods=1).mean().to_numpy()
    sfc["real_turn_20d"] = g["real_turn"].rolling(20, min_periods=1).mean().to_numpy()
    sfc["real_turn_ratio"] = sfc["real_turn"] / sfc["real_turn_20d"].replace(0.0, np.nan)
    sfc["max_stk_25d"] = g["streak"].rolling(25, min_periods=1).max().to_numpy()
    sfc["max_stk_20d"] = g["streak"].rolling(20, min_periods=1).max().to_numpy()
    sfc["max_amt_20d"] = g["amt_yi"].rolling(20, min_periods=1).max().to_numpy()
    sfc["peak_adj_25d"] = g["adj_close"].rolling(25, min_periods=1).max().to_numpy()
    sfc["dd_from_peak25"] = sfc["adj_close"] / sfc["peak_adj_25d"] - 1.0

    # Candle anatomy & LHB rolling 5d
    pc = sfc["pre_close"].replace(0.0, np.nan)
    sfc["lower_shadow"] = (np.minimum(sfc["open"], sfc["close"]) - sfc["low"]) / pc
    sfc["upper_shadow"] = (sfc["high"] - np.maximum(sfc["open"], sfc["close"])) / pc
    sfc["body_ret"] = sfc["close"] / sfc["open"].replace(0.0, np.nan) - 1.0
    sfc["lhb_lasa_5d_mean"] = g["lhb_lasa_buy_pct"].rolling(5, min_periods=1).mean().to_numpy()
    sfc["_yz0"] = sfc["lhb_youzi_net_yi"].fillna(0.0)
    sfc["_in0"] = sfc["lhb_inst_net_yi"].fillna(0.0)
    sfc["_qt0"] = sfc["lhb_quant_net_yi"].fillna(0.0)
    g = sfc.groupby("code6", sort=False)
    sfc["youzi_net_5d"] = g["_yz0"].rolling(5, min_periods=1).sum().to_numpy()
    sfc["inst_net_5d"] = g["_in0"].rolling(5, min_periods=1).sum().to_numpy()
    sfc["quant_net_5d"] = g["_qt0"].rolling(5, min_periods=1).sum().to_numpy()
    sfc["roll_min_31"] = g["adj_close"].rolling(31, min_periods=1).min().to_numpy()
    sfc.drop(columns=["_yz0", "_in0", "_qt0"], inplace=True)
    g = sfc.groupby("code6", sort=False)

    # Shift strictly T-1 & T-2 columns via dict concat (zero fragmentation)
    shift_cols = [
        "date", "is_st", "open", "high", "low", "close", "pre_close", "adj_close", "ret", "open_ret", "intraday_ret",
        "amt_yi", "turn_pct", "real_free_mcap_yi", "real_turn", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
        "dd_from_20d_high", "dd_from_peak25", "dist_ma5", "dist_ma10", "dist_ma20", "dist_ma60",
        "amt_5d_mean", "amt_20d_mean", "amt_vs_ma5", "amt_vs_ma20", "real_turn_5d", "real_turn_20d", "real_turn_ratio",
        "is_zt", "is_yizi", "is_dt", "streak", "ds_zt", "consec_yin", "consec_down",
        "max_stk_25d", "max_stk_20d", "max_amt_20d", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt", "lower_shadow", "upper_shadow", "body_ret",
        "lhb_listed", "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "lhb_lasa_5d_mean", "youzi_net_5d", "inst_net_5d", "quant_net_5d",
        "margin_elig", "rzjme_yi", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
        "fund_cnt_strict_pit", "top50_pm_cnt",
    ]
    new_cols = {f"t1_{c}": g[c].shift(1) for c in shift_cols}
    for c in ("date", "streak", "is_zt", "is_dt", "ret", "close", "open", "real_turn", "amt_vs_ma5", "ds_zt"):
        new_cols[f"t2_{c}"] = g[c].shift(2)
    sfc = pd.concat([sfc, pd.DataFrame(new_cols, index=sfc.index)], axis=1)

    sfc["t1_mkt_max_streak"] = sfc["t1_date"].map(mkt_max_map)
    sfc["t2_mkt_max_streak"] = sfc["t2_date"].map(mkt_max_map)
    sfc["t1_mkt_zt_cnt"] = sfc["t1_date"].map(mkt_zt_map)
    sfc["t1_mkt_dt_cnt"] = sfc["t1_date"].map(mkt_dt_map)
    sfc["t1_mkt_t"] = sfc["t1_date"].map(ctx["mkt_t_map"])
    sfc["t1_adv_pct"] = sfc["t1_date"].map(ctx["adv_map"])

    # Exact tick ZT/DT prices on T0
    mult_up = np.where(sfc["mkt"] == "20cm", 1.20, 1.10)
    mult_dn = np.where(sfc["mkt"] == "20cm", 0.80, 0.90)
    sfc["zt_px"] = np.floor(sfc["pre_close"].astype(float) * mult_up * 100.0 + 0.5) / 100.0
    sfc["dt_px"] = np.floor(sfc["pre_close"].astype(float) * mult_dn * 100.0 + 0.5) / 100.0
    sfc["buyable_open"] = (
        (sfc["open"] > 0.0) & (sfc["open"] < sfc["zt_px"] - 0.005)
        & (~sfc["is_st"].fillna(True).astype(bool)) & (~sfc["t1_is_st"].fillna(True).astype(bool))
        & (sfc["amt_yi"] > 0.0)
    )
    sfc["touch_zt"] = sfc["high"] >= (sfc["zt_px"] - 0.005)

    # Universe definition: Species 1 (high-board lingering) or Species 2 (big-amt core)
    prev_ok = sfc["t1_date"] == sfc["date"].map(ctx["prev_map"])
    sp1_core = (
        ((sfc["t1_max_stk_25d"] >= 3) | (sfc["t1_zt_cnt_20d"] >= 3) | (sfc["t1_ret_20d"] >= 0.45))
        & (sfc["t1_ds_zt"] >= 1) & (sfc["t1_ds_zt"] <= 25)
    )
    sp1_reb = (
        ((sfc["t1_max_stk_25d"] >= 3) | (sfc["t1_zt_cnt_20d"] >= 3) | (sfc["t1_ret_20d"] >= 0.45))
        & (sfc["t1_ds_zt"] == 0) & (sfc["t1_streak"] < sfc["t1_max_stk_25d"])
    )
    sp2 = (
        ((sfc["t1_max_amt_20d"] >= 20.0) & (sfc["t1_zt_cnt_20d"] >= 1))
        | ((sfc["t1_zt_cnt_60d"] >= 3) & (sfc["t1_amt_5d_mean"] >= 15.0))
    )
    sfc["is_species1"] = sp1_core.fillna(False).astype(bool)
    sfc["is_species1_reb_zt"] = sp1_reb.fillna(False).astype(bool)
    sfc["is_species2"] = sp2.fillna(False).astype(bool)

    univ_mask = (
        (sfc["date"] >= "2021-11-01") & (sfc["date"] <= "2026-12-11")
        & prev_ok & (~sfc["is_st"].fillna(True).astype(bool)) & (~sfc["t1_is_st"].fillna(True).astype(bool))
        & (sfc["listed_days"].fillna(0) >= 20)
        & (sfc["is_species1"] | sfc["is_species1_reb_zt"] | sfc["is_species2"])
    )
    univ = sfc.loc[univ_mask].copy().reset_index(drop=True)

    # Explicit exclusion & overlap tags
    univ["is_shigh_d1"] = (
        (univ["mkt"] != "20cm")
        & (univ["t2_streak"].fillna(0).astype(int) >= 4) & (univ["t2_is_zt"].fillna(False).astype(bool))
        & (univ["t1_ds_zt"] == 1) & (univ["t1_close"] > univ["t1_open"])
    )
    univ["is_shigh_exact_pool"] = (
        univ["is_shigh_d1"]
        & (univ["t2_streak"] == univ["t2_mkt_max_streak"])
        & (univ["t1_real_turn"] <= 35.0)
    )
    univ["is_duli4b_pool"] = (univ["mkt"] != "20cm") & (univ["t1_streak"] == 4) & (univ["t1_is_zt"].fillna(False).astype(bool))
    univ["is_core30_pool"] = (
        (univ["t1_amt_yi"] >= 30.0) & (univ["t1_adv_pct"] < 35.0)
        & (univ["t1_dist_ma20"] > 0.0) & (univ["t1_dist_ma5"] >= -0.005)
        & (univ["open_ret"] <= -0.005)
    )
    univ["is_f064_pool"] = (
        (univ["mkt"] != "20cm") & (univ["t1_zt_cnt_20d"] >= 1)
        & (univ["open_ret"] >= -0.035) & (univ["open_ret"] <= 0.01)
    )

    # Fast causal A1..A4 abnormal space: compute only on surge_codes & need_pairs
    ucodes = set(univ["code6"].unique())
    surge_codes = set(sfc.loc[(sfc["code6"].isin(ucodes)) & (sfc["adj_close"] >= 1.45 * sfc["roll_min_31"]), "code6"].unique())
    need_pairs = set(zip(univ["t1_date"].astype(str), univ["code6"].astype(str)))
    print(f"[01] Computing fast abn space for {len(surge_codes)}/{len(ucodes)} surge codes ({len(need_pairs):,} pairs)...")
    sp_map = _compute_abn_series_fast(
        sfc[sfc["code6"].isin(surge_codes)][["date", "code6", "adj_close", "listed_days"]],
        ctx["cal"], ctx["idx_maps"], need_pairs,
    )
    rst_map = {}
    sp10 = np.full(len(univ), 100.0, dtype=np.float32)
    sp30 = np.full(len(univ), 200.0, dtype=np.float32)
    for i, (d, c) in enumerate(zip(univ["t1_date"], univ["code6"])):
        v = sp_map.get((str(d), str(c)))
        if v is not None:
            sp10[i], sp30[i] = v[0], v[1]
    univ["t1_space_10d"] = sp10
    univ["t1_space_30d"] = sp30
    univ["t1_min_abn_space"] = np.minimum(sp10, sp30)
    univ["a14_pass"] = (
        (~univ["t1_zdjk_active"].fillna(False))
        & (univ["t1_reg_letter_10d"].fillna(0) == 0)
        & (univ["t1_halt_10d"].fillna(0) == 0)
        & (~univ["t1_tox_90d"].fillna(False))
        & (univ["t1_space_10d"] > 0.0)
        & (univ["t1_space_30d"] > 18.0)
    )
    univ["is_abn12_pool"] = (
        (univ["mkt"] != "20cm") & (univ["t1_max_stk_20d"] >= 3)
        & (univ["t1_ds_zt"].isin([1, 2])) & (univ["t1_real_turn"] > 35.0)
        & (univ["t1_min_abn_space"] > 0.0) & (univ["t1_min_abn_space"] <= 12.0)
        & (univ["open_ret"] >= -0.045) & (univ["open_ret"] <= 0.040)
    )
    print(f"[01] Built universe: {len(univ):,} rows, {len(ucodes):,} codes in {time.time()-t0:.1f}s")
    return sfc, univ, rst_map


if __name__ == "__main__":
    ctx = c26.load_market_context()
    sfc, univ, rst_map = build_sfc_panel(ctx)
    univ.to_parquet(CACHE_DIR / "univ_base_pit.parquet", index=False)
    print("Saved univ_base_pit.parquet:", len(univ))

