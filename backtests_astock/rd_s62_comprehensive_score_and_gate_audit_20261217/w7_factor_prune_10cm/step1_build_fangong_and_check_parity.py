#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_fangong_and_check_parity.py — Build s_fangong M4+5F 5Y panel & verify 6-strategy parity."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
CACHE = CUR / "_cache"
CACHE.mkdir(parents=True, exist_ok=True)
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
FG_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/track2_high_fg_tier0"
DECAY_DIR = SIM / "backtests_astock/rd_factor_decay_2026h2_20261214/ten_cm"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"

for _p in (FG_DIR, DECAY_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import part2_fangong_boundary_slope as p2fg  # noqa: E402


def build_fangong_pool() -> dict[str, Any]:
    t0 = time.time()
    mkt, c20, px20 = p2fg.build_fangong_5y_tables()

    # Merge raw 5F columns from pit_features_full.pkl + theme_engine_v1_pit for >2026-11-11
    pf = pickle.load(open(SIM / "backtests_astock/rd_v231_theme_upgrade_20261203/_cache/pit_features_full.pkl", "rb"))["fangong"]
    f5_cols = ["t0_date", "code6", "m1_zt_1d", "m1_big_yizi_1d", "m2_sw2_flash_avail", "m2_sw2_news_minus_px", "m3_best_ml_gap", "m4_t0_yizi_cnt"]
    pf_sub = pf[f5_cols].drop_duplicates(["t0_date", "code6"]).rename(columns={"t0_date": "date"})
    c20 = c20.merge(pf_sub, on=["date", "code6"], how="left")

    # Fill >2026-11-11 T0_TAPE dates using theme_engine_v1_pit
    import theme_engine_v1_pit as te
    dts = [d for d in mkt.index if "2021-11-15" <= d <= "2026-12-03"]
    sm = mkt.loc[dts]
    raw_t = ((sm["cy_ret"] >= 0.035) | (sm["c3_ret"] >= 0.025) | (sm["ck_ret"] >= 0.035)) & (sm["up_ratio"] >= 0.82) & (sm["min_dd60"] <= -0.06)
    trigs, last_i = set(), -999
    for i, d in enumerate(dts):
        if bool(raw_t.iloc[i]) and (i - last_i > 8):
            trigs.add(d)
            last_i = i

    for t0_d in sorted(d for d in trigs if d > "2026-11-11"):
        m_dt = (c20["date"] == t0_d) & (c20["dd60_pre"] <= -0.20) & (c20["ret"] >= 0.05) & (c20["upsh"] < 0.25)
        sub_hi = c20.loc[m_dt]
        if sub_hi.empty:
            continue
        bd_hi = str(sub_hi["buy_date"].iloc[0])[:10]
        b_th = te.evaluate_live_theme_bundle(t0_date=t0_d, buy_date=bd_hi, cands_fangong=[{"code": str(c), "score": 0.0} for c in sub_hi["code6"].tolist()])
        th_map = {str(x["code6"]).zfill(6): x for x in (b_th.get("fangong") or [])}
        for idx in sub_hi.index:
            xr = th_map.get(str(c20.at[idx, "code6"]).zfill(6), {})
            for col in ("m1_zt_1d", "m1_big_yizi_1d", "m2_sw2_flash_avail", "m2_sw2_news_minus_px", "m3_best_ml_gap", "m4_t0_yizi_cnt"):
                if col in xr:
                    c20.at[idx, col] = xr[col]

    # Decompose ALL 16 atomic M4+5F factors cleanly matching fast_fangong_today.py
    b5 = c20["bias5_pre"].to_numpy(float)
    rm1 = c20["r1_m1"].to_numpy(float)
    dd20 = c20["dd20_pre"].to_numpy(float)
    r1 = c20["ret"].to_numpy(float)
    upsh = c20["upsh"].to_numpy(float)
    amtr = c20["amtr20"].to_numpy(float)
    swrk = c20["in_sw2_rk"].to_numpy(float)
    swbr = c20["br"].to_numpy(float)
    gap = c20["gap_t1"].to_numpy(float)
    lfmv = np.log(c20["float_mv_yi"].clip(lower=0.1).to_numpy(float))

    c20["fg_bias_ma5"] = np.where(b5 <= -0.08, 4.0, np.where(b5 <= -0.04, 2.0, np.where(b5 > 0.01, -2.0, 0.0)))
    c20["fg_r1_m1"] = np.where(rm1 <= -0.03, 2.0, np.where(rm1 > 0.03, -2.0, 0.0))
    c20["fg_dd20_pre"] = np.where(dd20 <= -0.25, 2.0, 0.0)
    c20["fg_r1_t0"] = np.clip(np.floor(r1 * 100.0) - 5.0, 0.0, 15.0)
    c20["fg_is_zt_t0"] = np.where(c20["is_zt"].astype(bool), 3.0, 0.0)
    c20["fg_upsh"] = np.where(upsh <= 0.05, 3.0, np.where(upsh <= 0.12, 1.0, np.where(upsh >= 0.18, -3.0, 0.0)))
    c20["fg_amtr20"] = np.where((amtr >= 1.2) & (amtr <= 4.5), 2.0, np.where(amtr < 0.8, -1.0, 0.0))
    c20["fg_sw2_rk"] = np.where(swrk >= 0.90, 3.0, np.where(swrk >= 0.75, 1.0, np.where(swrk < 0.40, -2.0, 0.0)))
    c20["fg_sw2_br"] = np.where(swbr >= 0.45, 2.0, 0.0)
    c20["fg_gap_t1"] = np.where((gap >= -0.025) & (gap <= 0.035), 3.0, np.where(gap >= 0.05, -2.0, 0.0))
    c20["fg_fmv"] = np.where(lfmv <= 4.3, 2.0, np.where(lfmv >= 5.5, -2.0, 0.0))

    zt1_f = c20["m1_zt_1d"].fillna(0).to_numpy(int)
    byz_f = c20["m1_big_yizi_1d"].fillna(0).to_numpy(int)
    fa_f = c20["m2_sw2_flash_avail"].fillna(0).to_numpy(int)
    nmp_f = c20["m2_sw2_news_minus_px"].to_numpy(float)
    gap_f = c20["m3_best_ml_gap"].fillna(0.0).to_numpy(float)
    t0yz_f = c20["m4_t0_yizi_cnt"].fillna(0).to_numpy(int)

    c20["fg_m1_width"] = np.where(zt1_f >= 3, 2.0, np.where(np.isin(zt1_f, [1, 2]), -2.0, 0.0))
    c20["fg_m1_byz"] = np.where(byz_f >= 1, -3.0, 0.0)
    c20["fg_m2_spring"] = np.where((fa_f == 1) & np.isfinite(nmp_f) & (nmp_f >= 0.30), 2.0, 0.0)
    c20["fg_m3_old90"] = np.where(gap_f > 90.0, -2.0, 0.0)
    c20["fg_m4_t0yz"] = np.where(t0yz_f >= 1, -2.0, 0.0)

    atom_cols = [
        "fg_bias_ma5", "fg_r1_m1", "fg_dd20_pre", "fg_r1_t0", "fg_is_zt_t0",
        "fg_upsh", "fg_amtr20", "fg_sw2_rk", "fg_sw2_br", "fg_gap_t1", "fg_fmv",
        "fg_m1_width", "fg_m1_byz", "fg_m2_spring", "fg_m3_old90", "fg_m4_t0yz",
    ]
    c20["tie_amt"] = 0.001 * np.clip(amtr, 0.0, 10.0)
    c20["m4_5f_rebuilt"] = 60.0 + c20[atom_cols].sum(axis=1) + c20["tie_amt"]
    # Keep only T0_TAPE trigger days + valid candidate gate to keep pickle compact
    sub = c20[c20["date"].isin(trigs) & (c20["dd60_pre"] <= -0.20) & (c20["ret"] >= 0.05) & (c20["upsh"] < 0.25) & (c20["gap_t1"] >= -0.03) & (c20["gap_t1"] < 0.06)].copy().reset_index(drop=True)
    # Check parity of m4_5f_rebuilt vs m4_full on sub
    diff_sc = np.abs(sub["m4_5f_rebuilt"] - sub["m4_full"])
    print(f"[fangong] trigs={len(trigs)} ({sorted(trigs)[0]}..{sorted(trigs)[-1]}), cands={len(sub)}, max_sc_diff={diff_sc.max():.6f}", flush=True)
    if diff_sc.max() > 0.01:
        print("  diffs > 0.01:", sub.loc[diff_sc > 0.01, ["date", "code6", "name", "m4_full", "m4_5f_rebuilt", "delta_thm"]].head(10))

    # Build baseline waves and compare with S6.1
    r30, r80, wv = p2fg.build_fangong_baskets(mkt, sub, score_col="m4_5f_rebuilt", cal_hi="2026-12-03")
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    s61_fg = pd.concat([pools["v2_plus_a"], pools["v3_plus_a"]])
    s61_fg = s61_fg[s61_fg["sid"] == "s_fangong"].sort_values("buy_date").reset_index(drop=True)
    print(f"[fangong parity] rebuilt_waves={len(r80)} vs s61={len(s61_fg)}")
    if len(r80) == len(s61_fg):
        m_c6 = (r80["code6"].values == s61_fg["code6"].values)
        m_sc = np.abs(r80["score"].values - s61_fg["score"].values)
        m_ret = np.abs(r80["net_ret"].values - s61_fg["net_ret"].values)
        print(f"  code6 exact={m_c6.sum()}/{len(r80)}, max_score_diff={m_sc.max():.6f}, max_ret_diff={m_ret.max():.6f}")
        for i in range(len(r80)):
            if not m_c6[i] or m_sc[i] > 0.01 or m_ret[i] > 1e-4:
                print(f"  DIFF wave {r80.loc[i, 'buy_date']}: rebuilt={r80.loc[i, 'code6']} ({r80.loc[i, 'score']:.3f}, {r80.loc[i, 'net_ret']*100:.2f}%) vs s61={s61_fg.loc[i, 'code6']} ({s61_fg.loc[i, 'score']:.3f}, {s61_fg.loc[i, 'net_ret']*100:.2f}%)")

    payload = {"mkt": mkt, "sub": sub, "atom_cols": atom_cols, "trigs": sorted(trigs), "base_r80": r80, "base_r30": r30}
    pickle.dump(payload, open(CACHE / "pool_fangong.pkl", "wb"))
    print(f"[DONE in {time.time()-t0:.1f}s]")
    return payload


if __name__ == "__main__":
    build_fangong_pool()
