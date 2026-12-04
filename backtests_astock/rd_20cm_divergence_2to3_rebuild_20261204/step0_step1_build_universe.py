#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_step1_build_universe.py — Step 0 & Step 1: Registered hypothesis + zero-survivorship 20cm base builder."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HYPOTHESIS_REGISTRY = {
    "overall_hypothesis": (
        "20cm首板深水(-10%~-3%)混合了恐慌错杀与无人问津阴跌弃盘(-10%~-6%)；"
        "按机制拆为三支独立低自由度原型：A(首板弱分歧[-6%,+2%)学二进三)、"
        "B(首板强分歧高开[+3%,+12%))、C(二进三高开晋级[+3%,+8%))，"
        "用纯物理筹码/盘口/主线约束与严格T+1因果退出检验能否持续跑赢同源原始池与59-DOF旧20cm。"
    ),
    "archetype_a": "20cm首板弱分歧: 昨20cm非一字首板+今日平低开(-6%~+2%,剔除<-6%弃盘深坑), 昨换手充分且未超前透支+主线活跃时, 隔夜分歧筹码在早盘完成换手承接。",
    "archetype_b": "20cm首板强分歧高开: 昨20cm非一字首板+今日高开(+3%~+12%), 资金主动抢筹消化首板获利盘, 主线强度与低抛压支撑日内晋级或溢价。",
    "archetype_c": "20cm二进三高开晋级: 昨20cm二连板(非一字)+今日强高开(+3%~+8%), 连板稀缺性与主线龙头合力驱动二进三高溢价或封三板骑乘。",
    "invalidation_rule": "实盘连续亏损4笔(k_stop=4), 或近20笔滚动平均单笔净收益<=0%且相对同源原始20cm基础池超额<0pp时, 立即停机退出。",
}

import json
import pickle
import time
import numpy as np
import pandas as pd

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))
import _lib_20cm_data as lib  # noqa: E402


def build_mode(mode: str, max_dt: str) -> dict:
    t0 = time.time()
    print(f"[Step 1] Building {mode} (max_dt={max_dt})...", flush=True)
    df_raw = lib.load_merged_20cm_panel(max_dt=max_dt)
    df, brd, cal_dates, kpl_stat_df = lib.enrich_with_chip_and_breadth(df_raw, max_dt=max_dt)
    del df_raw

    d2i_cal = {d: i for i, d in enumerate(cal_dates)}
    df["d_idx"] = df["dt"].map(d2i_cal).fillna(-99).astype(np.int32)

    # Sort strictly by (c6, dt) and shift ALL T-1 / T-2 features before filtering
    df.sort_values(["c6", "dt"], kind="mergesort", inplace=True)
    df.reset_index(drop=True, inplace=True)
    g = df.groupby("c6", sort=False)

    shift_cols = [
        "dt", "d_idx", "is_st", "listed_days", "open", "high", "low", "close", "pre_c",
        "ret", "open_ret", "high_ret", "low_ret", "amt_yi", "turn_pct", "float_mv_yi",
        "lock_top10_pct", "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "turn_20d_mean", "amt_20d_mean", "is_zt", "is_yizi", "streak",
        "zt_cnt_20d", "zt_cnt_60d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi",
        "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi", "margin_elig", "rz_amt_share",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d", "fund_cnt", "top50_pm_cnt",
    ]
    for col in shift_cols:
        df[f"prev_{col}"] = g[col].shift(1)

    df["sig_dt"] = df["prev_dt"].fillna("")
    df["d1_is_yizi"] = g["is_yizi"].shift(2).fillna(False).astype(bool)
    df["d1_amt_yi"] = g["amt_yi"].shift(2)
    df["d1_turn_pct"] = g["turn_pct"].shift(2)
    df["prev_close_3d"] = g["adj_c"].shift(4)

    # Market-level T-1 breadth
    brd_map = brd.set_index("date").to_dict("index")
    for k_b in ("mkt10_zt", "mkt10_dt", "mkt20_zt", "mkt20_dt", "mkt_p12", "mkt_p23", "mkt10_maxb"):
        df[f"prev_{k_b}"] = df["sig_dt"].map(lambda d: brd_map.get(d, {}).get(k_b, np.nan))
    df["mkt20_yz0925"] = df["dt"].map(lambda d: brd_map.get(d, {}).get("mkt20_yz0925", 0)).astype(int)
    df["is_monday"] = pd.to_datetime(df["dt"]).dt.weekday.eq(0).astype(int)

    # 3-day 30% severe deviation distance using sz399107 (strictly T-1 vs T-4)
    sz_map = lib.load_sz399107_map(max_dt=max_dt)
    df["sz_t1"] = df["sig_dt"].map(sz_map)
    df["sz_t4"] = g["sig_dt"].shift(3).map(sz_map)
    stock_3d = df["prev_close"].astype(float) * df["adjf"].astype(float) / df["prev_close_3d"].astype(float) - 1.0
    # Compute exact adj_c(T-1)/adj_c(T-4)-1
    df["prev_adj_c"] = g["adj_c"].shift(1)
    stock_3d_adj = df["prev_adj_c"] / df["prev_close_3d"] - 1.0
    idx_3d = df["sz_t1"] / df["sz_t4"] - 1.0
    df["prev_dist_3d30"] = 0.30 - (stock_3d_adj - idx_3d)
    df.drop(columns=["sz_t1", "sz_t4", "prev_close_3d", "prev_adj_c"], inplace=True)

    # Build daily_by_code before freeing full 20cm panel
    daily_by_code = lib.build_daily_by_code(df)

    # Filter to >= 2021-01-01 & prev_streak >= 1 (1->2, 2->3, >=3->4)
    cands = df[(df["dt"] >= "2021-01-01") & (df["prev_streak"].fillna(0) >= 1)].copy().reset_index(drop=True)
    del df

    stock_kpl, day_kpl = lib.load_kpl_pit_features(max_dt=max_dt, df20=kpl_stat_df)
    del kpl_stat_df

    # Attach KPL PIT features strictly by (sig_dt, c6)
    k_recs = [stock_kpl.get((sdt, c6), {}) for sdt, c6 in zip(cands["sig_dt"], cands["c6"])]
    d_recs = [day_kpl.get(sdt, {}) for sdt in cands["sig_dt"]]
    cands["kpl_plate"] = [r.get("kpl_plate", "") for r in k_recs]
    cands["kpl_plate_sz"] = [int(r.get("kpl_plate_sz", 0)) for r in k_recs]
    cands["kpl_plate_rk_noev"] = [int(r.get("kpl_plate_rk_noev", 99)) for r in k_recs]
    cands["kpl_plate_elo"] = [float(r.get("kpl_plate_elo", 100.0)) for r in k_recs]
    cands["kpl_own_new_term"] = [int(r.get("kpl_own_new_term", 0)) for r in k_recs]
    cands["kpl_plate_2b_cnt"] = [int(r.get("kpl_plate_2b_cnt", 0)) for r in k_recs]
    cands["kpl_plate_3b_cnt"] = [int(r.get("kpl_plate_3b_cnt", 0)) for r in k_recs]
    cands["kpl_b01_hhi_low_q25"] = [int(r.get("b01_hhi_low_q25", 0)) for r in d_recs]
    cands["kpl_top1_share"] = [
        float(d.get("top1_sz", 0)) / max(float(mz), 1.0) if pd.notna(mz) else 0.0
        for d, mz in zip(d_recs, cands["prev_mkt10_zt"])
    ]

    # Attach Table 2 SW2 mainline strength (strictly sig_dt, zero fwd_*)
    cands = lib.attach_table2_sw2_pit(cands, max_dt=max_dt)

    # Premarket toxic & regulatory overlay (< buy_date 09:25:00)
    pm_tox, pm_reg = lib.load_premarket_tox_reg_overlay(cands, max_dt=max_dt)
    cands["tox_90d_pit"] = cands["prev_tox_90d"].fillna(False).astype(bool) | pm_tox
    cands["reg_10d_pit"] = (cands["prev_reg_letter_10d"].fillna(0).astype(int) > 0) | pm_reg

    # Hygiene Gates (NOT counted in tuned_dof!)
    adj_ok = (cands["d_idx"] - cands["prev_d_idx"].fillna(-99).astype(int) == 1)
    not_st = (~cands["is_st"].astype(bool)) & (~cands["prev_is_st"].fillna(True).astype(bool))
    liq_ok = (cands["prev_amt_yi"].fillna(0.0) >= 1.0) & (cands["prev_close"].fillna(0.0) >= 2.0) & (cands["prev_listed_days"].fillna(0) > 10)
    clean_ok = (~cands["tox_90d_pit"]) & (~cands["reg_10d_pit"])
    buyable_open = (~cands["is_yizi"]) & (~cands["is_yizi_open"]) & (~cands["is_yizi_dt"]) & (cands["open"] > 0) & (cands["pre_c"] > 0) & (cands["open"] > cands["dt_px"] + 0.005)
    cands["hygiene_pass"] = adj_ok & not_st & liq_ok & clean_ok & buyable_open
    cands["non_yizi_prev"] = (~cands["prev_is_yizi"].fillna(True).astype(bool))
    cands["is_20cm_clean"] = cands["hygiene_pass"] & cands["non_yizi_prev"]

    # Simulate exact daily exits for ALL rows passing hygiene_pass
    elig = cands[cands["hygiene_pass"]].copy().reset_index(drop=True)
    print(f"  [{mode}] Raw prev_streak>=1 rows={len(cands)}, hygiene_pass={len(elig)}, non_yizi_prev={int(elig['non_yizi_prev'].sum())}", flush=True)

    o2t0_030 = (elig["adj_c"] / elig["adj_open"]) * 0.9970 - 1.0
    elig["o2t0c_030"] = o2t0_030

    for emode, pfx in [("o2t1c", "o2t1c"), ("simple2", "simp"), ("zt1imm", "zt1imm"), ("o2t2c", "o2t2c")]:
        r30, r80, ed_l, eh_l, rsn_l, m30_l, m80_l = [], [], [], [], [], [], []
        for c6, bd in zip(elig["c6"], elig["dt"]):
            dc = daily_by_code[c6]
            x30 = lib.sim_daily_exit(c6, bd, dc, mode=emode, fee_rt=0.0030)
            x80 = lib.sim_daily_exit(c6, bd, dc, mode=emode, fee_rt=0.0080)
            r30.append(x30["net_ret"])
            r80.append(x80["net_ret"])
            ed_l.append(x30["exit_date"])
            eh_l.append(x30["exit_hhmm"])
            rsn_l.append(x30["exit_reason"])
            m30_l.append(json.dumps(x30["mtm"]))
            m80_l.append(json.dumps(x80["mtm"]))
        elig[f"{pfx}_ret_030"] = r30
        elig[f"{pfx}_ret_080"] = r80
        elig[f"{pfx}_exit_date"] = ed_l
        elig[f"{pfx}_exit_hhmm"] = eh_l
        elig[f"{pfx}_exit_reason"] = rsn_l
        if emode in ("simple2", "o2t1c", "zt1imm"):
            elig[f"{pfx}_mtm_030"] = m30_l
            elig[f"{pfx}_mtm_080"] = m80_l

    # CSI300 daily returns aligned with cal_dates
    c300_map = lib.load_csi300_map(max_dt=max_dt)
    c300_ret = np.zeros(len(cal_dates), dtype=np.float64)
    for i in range(1, len(cal_dates)):
        p_d, c_d = cal_dates[i - 1], cal_dates[i]
        if p_d in c300_map and c_d in c300_map and c300_map[p_d] > 0:
            c300_ret[i] = c300_map[c_d] / c300_map[p_d] - 1.0

    # Print per-year sanity counts
    elig["yr"] = elig["dt"].str[:4]
    print(f"  [{mode}] Clean 1->2 & 2->3 counts by year (non_yizi_prev & hygiene_pass):", flush=True)
    sub_c = elig[elig["non_yizi_prev"]]
    print(sub_c.groupby(["yr", "prev_streak"]).size().unstack(fill_value=0).to_string(), flush=True)

    out_obj = {
        "mode": mode, "max_dt": max_dt, "hypothesis": HYPOTHESIS_REGISTRY,
        "cal_dates": cal_dates, "csi300_ret": c300_ret, "brd": brd,
        "elig": elig, "daily_by_code": daily_by_code,
    }
    out_p = CACHE_DIR / f"universe_{mode}.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(out_obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  [SAVED] {out_p.name} ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return out_obj


if __name__ == "__main__":
    (OUT_DIR / "_cache/hypothesis_registry.json").write_text(json.dumps(HYPOTHESIS_REGISTRY, ensure_ascii=False, indent=2), encoding="utf-8")
    build_mode("full", "2026-12-03")
    build_mode("trunc2024", "2024-12-31")

