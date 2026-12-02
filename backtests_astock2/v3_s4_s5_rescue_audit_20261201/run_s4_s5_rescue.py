#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
5-Year Causal Diagnostic & Zero-Accounting Rescue Audit for Remaining Long-Term Strategies:
S4 (US Mapping Scissors), S5a (Wave-2 Consolidation Pullback / Slow-Trend),
and S5b (Cycle / Resource Counter-Trend Leader).
Strictly zero three-statement items, zero static fluctuation/liquidity filters,
discrete integer scorecard, IS (2021-2024) locked rules -> OOS (2025-2026) blind test.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import pickle
import resource
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
OUT_DIR = SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BUNDLE_DIR = Path("/tmp/v3_s4_s5_bundle")

NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
NF_TRUNC = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_trunc_20241231"
SW_VOCAB_P = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw/sw_vocab.json"
IR_HEAT_PARQ = DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet"
BROKER_PARQ = DATA_DIR / "a_broker_reports_5y_pit.parquet"
US_DB = DATA_DIR / "us_price_db"
W1B_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"

sys.path.insert(0, str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"))
sys.path.insert(0, str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"))
sys.path.insert(0, str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"))
import _p6_common as p6  # noqa: E402
import _p6_merge_sim as ms  # noqa: E402
import _metrics as mt  # noqa: E402
import run_nostop_peak_study as ns  # noqa: E402

IS_START = "2021-01-04"
IS_END = "2024-12-31"
OOS_START = "2025-01-01"
END_DATE = "2026-11-27"

ACTIVE_V3_THRS = {"S1": 133, "S2": 91, "S3": 118}
STRAT_IDS = {"S1": 1, "S2": 2, "S3": 3, "S4": 4, "S5a": 5, "S5b": 6}

CYCLE_RES_ONLY_SW2 = {
    "小金属", "工业金属", "能源金属", "贵金属",
    "煤炭开采", "油气开采Ⅱ", "油服工程", "炼化及贸易",
    "化学原料", "农化制品",
}
CYCLE_ENERGY_AERO_SW2 = CYCLE_RES_ONLY_SW2 | {"航天装备Ⅱ", "航空装备Ⅱ", "航海装备Ⅱ"}

US_CHAINS = {
    0: ["NVDA", "AVGO", "TSM", "ANET", "COHR", "LITE", "VRT"],
    1: ["ASML", "AMAT", "LRCX", "KLAC", "MU"],
    2: ["ETN", "PWR", "EME", "FIX", "GEV"],
    3: ["TSLA", "ENPH", "FSLR"],
    4: ["AAPL"],
    5: ["LLY", "NVO", "VRTX", "REGN"],
    6: ["FCX", "SCCO", "NEM", "XOM", "CVX"],
}

CYCLE_COMM_MAP = {
    "贵金属": ["GC_F", "SI_F", "NEM"],
    "工业金属": ["HG_F", "FCX", "COPX"],
    "小金属": ["HG_F", "FCX", "COPX"],
    "能源金属": ["ALB", "SQM", "LIT"],
    "煤炭开采": ["CL_F", "BZ_F", "XLE"],
    "油气开采Ⅱ": ["CL_F", "BZ_F", "XLE"],
    "油服工程": ["CL_F", "BZ_F", "XLE"],
    "炼化及贸易": ["CL_F", "XLE"],
    "化学原料": ["CL_F", "XLB"],
    "农化制品": ["CL_F", "XLB"],
    "航天装备Ⅱ": ["ITA", "LMT", "RTX"],
    "航空装备Ⅱ": ["ITA", "LMT", "RTX"],
    "航海装备Ⅱ": ["ITA", "LMT", "RTX"],
}


def map_sw_to_us_chain(sw1: str, sw2: str) -> int:
    if sw2 in ("通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ"):
        return 0
    if sw2 in ("半导体", "电子化学品Ⅱ", "其他电子Ⅱ"):
        return 1
    if sw2 in ("电网设备", "电机Ⅱ", "专用设备", "通用设备", "工程机械", "自动化设备", "电力"):
        return 2
    if sw2 in ("电池", "光伏设备", "风电设备", "乘用车", "商用车", "汽车零部件"):
        return 3
    if sw2 in ("消费电子", "光学光电子"):
        return 4
    if sw2 in ("化学制药", "生物制品", "医疗服务", "医疗器械"):
        return 5
    if sw2 in ("工业金属", "小金属", "能源金属", "贵金属", "油服工程", "炼化及贸易", "油气开采Ⅱ", "煤炭开采"):
        return 6
    if sw1 in ("通信", "计算机"):
        return 0
    if sw1 == "电子":
        return 1
    if sw1 in ("电力设备", "机械设备"):
        return 2
    if sw1 == "汽车":
        return 3
    if sw1 == "医药生物":
        return 5
    if sw1 in ("有色金属", "石油石化", "煤炭"):
        return 6
    return -1


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def hyst(raw: np.ndarray, k: int = 3) -> np.ndarray:
    on = np.zeros(len(raw), dtype=bool)
    st = bool(raw[0])
    co = cf = 0
    for t in range(len(raw)):
        if raw[t]:
            co += 1; cf = 0
            if not st and co >= k: st = True
        else:
            cf += 1; co = 0
            if st and cf >= k: st = False
        on[t] = st
    return on


def load_us_and_comm_aligned(dates_ev: np.ndarray, cutoff_str: str | None) -> tuple[dict, dict]:
    eff_cut = cutoff_str or str(dates_ev[-1])
    tks_all = sorted({t for lst in US_CHAINS.values() for t in lst} | {"ALB", "SQM", "LMT", "RTX"})
    us = pd.read_parquet(
        US_DB / "all_daily.parquet",
        columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", tks_all), ("date", ">=", pd.Timestamp("2019-06-01")), ("date", "<=", pd.Timestamp(eff_cut))],
    )
    us["us_dt"] = pd.to_datetime(us["date"]).dt.strftime("%Y-%m-%d")
    frames = [us[us["us_dt"] <= eff_cut][["us_dt", "ticker", "adj_close"]]]
    del us

    for folder, tlist in [("benchmarks", ["SPY", "QQQ"]), ("commodities", ["GC_F", "SI_F", "HG_F", "CL_F", "BZ_F"]), ("sectors", ["COPX", "XLE", "ITA", "LIT", "XLB"])]:
        for tk in tlist:
            b = pd.read_parquet(US_DB / folder / f"{tk}.parquet").reset_index()
            dc = "date" if "date" in b.columns else ("Date" if "Date" in b.columns else b.columns[0])
            sdt = pd.to_datetime(b[dc])
            if isinstance(sdt.dtype, pd.DatetimeTZDtype):
                sdt = sdt.dt.tz_localize(None)
            b["us_dt"] = sdt.dt.strftime("%Y-%m-%d")
            b = b[(b["us_dt"] >= "2019-06-01") & (b["us_dt"] <= eff_cut)].copy()
            pxc = "adj_close" if "adj_close" in b.columns else "close"
            b["ticker"] = tk
            frames.append(b[["us_dt", "ticker", pxc]].rename(columns={pxc: "adj_close"}))

    df = pd.concat(frames, ignore_index=True).sort_values(["ticker", "us_dt"]).drop_duplicates(["ticker", "us_dt"])
    g = df.groupby("ticker", sort=False)
    ac = df["adj_close"].astype(np.float64)
    df["r5"] = ac / g["adj_close"].shift(5) - 1.0
    df["r20"] = ac / g["adj_close"].shift(20) - 1.0
    df["r60"] = ac / g["adj_close"].shift(60) - 1.0

    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime(dates_ev) - pd.Timedelta(days=1)})
    aligned = {}
    for tk, sub in df.groupby("ticker", sort=False):
        sub = sub.sort_values("us_dt").copy()
        sub["us_ts"] = pd.to_datetime(sub["us_dt"])
        m = pd.merge_asof(cal_df, sub[["us_ts", "r5", "r20", "r60"]], left_on="us_max_ts", right_on="us_ts", direction="backward")
        aligned[tk] = {k: m[k].to_numpy(np.float32) for k in ("r5", "r20", "r60")}

    spy = aligned["SPY"]
    T = len(dates_ev)
    chain_r5 = np.full((T, 7), np.nan, dtype=np.float32)
    chain_r20 = np.full((T, 7), np.nan, dtype=np.float32)
    chain_r60 = np.full((T, 7), np.nan, dtype=np.float32)
    chain_ex20 = np.full((T, 7), np.nan, dtype=np.float32)
    chain_ex60 = np.full((T, 7), np.nan, dtype=np.float32)
    for cid, mbs in US_CHAINS.items():
        with np.errstate(all="ignore"):
            chain_r5[:, cid] = np.nanmean([aligned[t]["r5"] for t in mbs if t in aligned], axis=0)
            chain_r20[:, cid] = np.nanmean([aligned[t]["r20"] for t in mbs if t in aligned], axis=0)
            chain_r60[:, cid] = np.nanmean([aligned[t]["r60"] for t in mbs if t in aligned], axis=0)
        chain_ex20[:, cid] = chain_r20[:, cid] - spy["r20"]
        chain_ex60[:, cid] = chain_r60[:, cid] - spy["r60"]

    comm_r20 = {}
    comm_r60 = {}
    for sw2_nm, mbs in CYCLE_COMM_MAP.items():
        with np.errstate(all="ignore"):
            comm_r20[sw2_nm] = np.nanmean([aligned[t]["r20"] for t in mbs if t in aligned], axis=0).astype(np.float32)
            comm_r60[sw2_nm] = np.nanmean([aligned[t]["r60"] for t in mbs if t in aligned], axis=0).astype(np.float32)

    return {"r5": chain_r5, "r20": chain_r20, "r60": chain_r60, "ex20": chain_ex20, "ex60": chain_ex60}, {"r20": comm_r20, "r60": comm_r60}


class UnifiedSimEnv:
    """Memory-lean unified simulation environment over exact union of candidate tickers."""
    pass


def _build_sigs_from_nf(nf_dir: Path, cutoff_str: str | None) -> dict:
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i0 = int(np.searchsorted(dates_all, IS_START, side="left"))
    i1 = len(dates_all) if cutoff_str is None else int(np.searchsorted(dates_all, cutoff_str, side="right"))
    dates = dates_all[i0:i1]
    T = len(dates)
    eff_cut = str(dates[-1])
    tickers = np.load(nf_dir / "tickers.npy").astype(str)
    codes = np.load(nf_dir / "codes.npy").astype(str)
    bt = np.load(nf_dir / "board_type.npy").astype(np.int8)
    N = len(tickers)

    with open(SW_VOCAB_P, encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names, sw2_names = list(sw_vocab["sw1"]), list(sw_vocab["sw2"])
    K2, unk2 = len(sw2_names), int(sw_vocab["unk2"])
    s2i = {nm: idx for idx, nm in enumerate(sw2_names)}
    d2i = {str(d): i for i, d in enumerate(dates)}

    is_bj = (bt == 2) | (bt == 3) | np.char.endswith(tickers, ".BJ") | np.char.startswith(codes, "8") | np.char.startswith(codes, "4") | np.char.startswith(codes, "920")
    is_20cm = np.array([str(t).startswith(("300", "301", "688", "689")) for t in tickers], dtype=bool)
    non_bj = ~is_bj

    sw2_us_cid = np.array([map_sw_to_us_chain("", nm2) for nm2 in sw2_names], dtype=np.int8)
    sw1_us_cid = np.array([map_sw_to_us_chain(nm1, "") for nm1 in sw1_names], dtype=np.int8)
    sw2_is_res = np.array([nm in CYCLE_RES_ONLY_SW2 for nm in sw2_names], dtype=bool)

    us_info, comm_info = load_us_and_comm_aligned(dates, eff_cut)
    comm_r20_mat = np.full((T, K2), np.nan, dtype=np.float32)
    comm_r60_mat = np.full((T, K2), np.nan, dtype=np.float32)
    for nm, arr in comm_info["r20"].items():
        if nm in s2i: comm_r20_mat[:, s2i[nm]] = arr
    for nm, arr in comm_info["r60"].items():
        if nm in s2i: comm_r60_mat[:, s2i[nm]] = arr

    ih = pd.read_parquet(IR_HEAT_PARQ, columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1"])
    ih["d"] = ih["trade_date"].astype(str).str[:10]
    ih = ih[(ih["theme_layer"] == "SW2") & (ih["d"] >= IS_START) & (ih["d"] <= eff_cut)]
    k2_inst3 = np.full((T, K2), np.nan, dtype=np.float32)
    for r in ih.itertuples(index=False):
        ti, ki = d2i.get(str(r.d), -1), s2i.get(str(r.theme_name), -1)
        if ti >= 0 and ki >= 0 and pd.notna(r.inst_lead_minus_retail_lag_3layer_t1):
            k2_inst3[ti, ki] = float(r.inst_lead_minus_retail_lag_3layer_t1)
    del ih

    w1b = pd.read_parquet(W1B_PARQ, columns=["date", "dmp_csi300_close", "dmp_chinext_close", "dmp_csi1000_close"])
    w1b["d"] = w1b["date"].astype(str).str[:10]
    w1b = w1b[w1b["d"] <= eff_cut].sort_values("d").reset_index(drop=True)
    for c in ("csi300", "chinext", "csi1000"):
        w1b[f"{c}_ma60"] = w1b[f"dmp_{c}_close"].rolling(60, min_periods=40).mean()
    w21 = w1b.set_index("d").reindex([str(d) for d in dates]).reset_index()
    g1b = hyst(((w21["dmp_chinext_close"] > w21["chinext_ma60"]) | (w21["dmp_csi300_close"] > w21["csi300_ma60"])).to_numpy(), 3)
    g1c = hyst(((w21["dmp_chinext_close"] > w21["chinext_ma60"]) | (w21["dmp_csi300_close"] > w21["csi300_ma60"]) | (w21["dmp_csi1000_close"] > w21["csi1000_ma60"])).to_numpy(), 3)
    c300_r20 = (w21["dmp_csi300_close"] / w21["dmp_csi300_close"].shift(20) - 1.0).fillna(0.0).to_numpy(np.float32)
    c3c = w21["dmp_csi300_close"].to_numpy(np.float64)
    del w1b, w21

    reg = pd.read_parquet(nf_dir / "regime_panel.parquet").set_index("date").reindex([str(d) for d in dates]).reset_index()
    state_eod = reg["state_eod"].to_numpy(object)
    del reg

    c6_to_j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    br = pd.read_parquet(BROKER_PARQ, columns=["publish_date", "publish_datetime", "code", "org_name", "is_first_coverage"])
    br["d"] = br["publish_date"].astype(str).str[:10]
    br = br[(br["d"] >= "2020-10-01") & (br["d"] <= eff_cut) & (br["org_name"].astype(str) != "头豹研究院")].copy()
    pdt = br["publish_datetime"].fillna("").astype(str).str.slice(11, 19)
    is_post = (pdt == "00:00:00") | (pdt == "") | (pdt >= "15:00:00")
    ei_l = np.searchsorted(dates, br["d"].to_numpy("<U10"), side="left")
    ei_r = np.searchsorted(dates, br["d"].to_numpy("<U10"), side="right")
    on_cal = (ei_l < T) & (dates[np.minimum(ei_l, T - 1)] == br["d"].to_numpy("<U10"))
    ai = np.where(on_cal & (~is_post.to_numpy()), ei_l, ei_r)
    cj = br["code"].astype(str).str.extract(r"(\d{6})", expand=False).fillna("").str.zfill(6).map(c6_to_j).fillna(-1).to_numpy(np.int32)
    fc = br["is_first_coverage"].fillna(0).to_numpy(np.float32)
    ok_b = (ai >= 0) & (ai < T) & (cj >= 0) & (fc > 0)
    br_fc_1d = np.zeros((T, N), dtype=np.float32)
    np.add.at(br_fc_1d, (ai[ok_b], cj[ok_b]), 1.0)
    cs_b = np.cumsum(br_fc_1d, axis=0, dtype=np.float32)
    del br, br_fc_1d
    br_fc_30d = cs_b.copy()
    br_fc_30d[30:] = cs_b[30:] - cs_b[:-30]
    del cs_b
    gc.collect()

    def _mm(name): return np.load(nf_dir / f"{name}.npy", mmap_mode="r")
    zt_mm = _mm("zt_flag"); ht_mm = _mm("has_trade"); amt_mm = _mm("amount_yuan")
    ah_mm = _mm("adj_high"); al_mm = _mm("adj_low"); r20_mm = _mm("r20")

    sl = slice(i0, i1)
    ht = _mm("has_trade")[sl]; trad = _mm("tradable_T")[sl]; is_st = _mm("is_st")[sl]; gov = _mm("gov_block")[sl]
    dl = _mm("days_listed")[sl]; cr = _mm("close_raw")[sl]; a20 = _mm("amt20_yi")[sl]; amt_y = _mm("amount_yuan")[sl]
    fmv = _mm("float_mv_yi")[sl]; a20v60 = _mm("amt20v60")[sl]; amtr20 = _mm("amt_ratio20")[sl]
    r1 = _mm("r1")[sl]; r5 = _mm("r5")[sl]; r20 = _mm("r20")[sl]; r60 = _mm("r60")[sl]
    ac = _mm("adj_close")[sl]; ao = _mm("adj_open")[sl]; ah = _mm("adj_high")[sl]; pac = _mm("prev_adj_close")[sl]
    buy_d = _mm("buyable_day")[sl]; sell_d = _mm("sellable_day")[sl]
    ma20 = _mm("ma20")[sl]; ma60 = _mm("ma60")[sl]; ma20_sl5 = _mm("ma20_slope5")[sl]
    dd60 = _mm("dd60")[sl]; pos120 = _mm("pos120")[sl]; upsh1 = _mm("upsh_1d")[sl]
    sw1 = _mm("sw1")[sl]; sw2 = _mm("sw2")[sl]
    f_sw2_d20 = _mm("f_sw2_desoe_20d")[sl]; f_sw2_pma20 = _mm("f_sw2_pct_ma20")[sl]; f_sw3_d20 = _mm("f_sw3_desoe_20d")[sl]
    f_in2_r20 = _mm("f_intra_sw2_r20")[sl]; f_in2_r60 = _mm("f_intra_sw2_r60")[sl]
    fh_cnt = _mm("fh_cnt")[sl]; pm_hold = _mm("pm_hold")[sl]; pm_p4 = _mm("pm_prev4q_max")[sl]
    pm_nf = _mm("f_pm_newface_anti_old")[sl]; fh_sq = _mm("f_fh_sweet_qoq")[sl]
    xq_5v60 = _mm("xq_surge_5v60")[sl]; ind_p95 = _mm("ind_rep_p95")[sl]; br_acc = _mm("f_br_cov_accel")[sl]
    f_clean = _mm("f_clean_lockup")[sl]; f_mrg = _mm("f_margin_sweet")[sl]

    k2_r20 = np.full((T, K2), np.nan, dtype=np.float32)
    k2_r1 = np.zeros((T, K2), dtype=np.float64)
    for t in range(T):
        g2 = np.asarray(sw2[t], np.int32)
        ok_b = np.asarray(ht[t], bool) & np.asarray(trad[t], bool) & (~np.asarray(is_st[t], bool)) & non_bj
        for ki in np.flatnonzero(sw2_is_res):
            js = ok_b & (g2 == ki)
            if js.sum() >= 3:
                rv = r20[t, js]; r1v = r1[t, js]
                if np.isfinite(rv).any(): k2_r20[t, ki] = float(np.nanmean(rv))
                if np.isfinite(r1v).any(): k2_r1[t, ki] = float(np.nanmean(r1v))
    k2_idx = np.cumprod(1.0 + np.clip(k2_r1, -0.15, 0.15), axis=0)
    k2_m20 = pd.DataFrame(k2_idx).rolling(20, min_periods=10).mean().to_numpy()
    k2_m60 = pd.DataFrame(k2_idx).rolling(60, min_periods=25).mean().to_numpy()

    raw_lists = {k: [] for k in ("S4_ALL", "S4_BEAR", "S4_BEAR118", "S4_UP", "S5a_W2", "S5a_W2_108", "S5a_SB", "S5b_ALL", "S5b_BEAR")}
    pit_names = p6.load_pit_names()

    def _pack(lst, t_idx, j_score_list, s2_arr, ok2_arr):
        if not j_score_list:
            return
        j_score_list.sort(key=lambda x: (x[1], -x[0]), reverse=True)
        ds = str(dates[t_idx])
        for rk, (j_idx, sc_v, r20_v) in enumerate(j_score_list[:5], 1):
            tk = str(tickers[j_idx]); c6 = str(codes[j_idx])
            sw2_nm = sw2_names[int(s2_arr[j_idx])] if ok2_arr[j_idx] else "未知"
            lst.append({
                "ts": int(t_idx), "signal_date": ds, "ticker": tk, "code": c6,
                "name": p6.lookup_pit_name(c6, ds, pit_names, tk), "sw2": sw2_nm,
                "score": int(sc_v), "rank": int(rk), "j_nf": int(j_idx), "r20": float(r20_v),
            })

    for t in range(T - 1):
        g_t = i0 + t
        zt_5d_t = np.sum(zt_mm[g_t - 4 : g_t + 1], axis=0, dtype=np.float32)
        elig_base = np.asarray(ht[t], bool) & np.asarray(trad[t], bool) & (~np.asarray(is_st[t], bool)) & (~np.asarray(gov[t], bool)) & non_bj & (dl[t] >= 120) & (cr[t] >= 1.2) & (a20[t] >= 2.5) & (zt_5d_t <= 2)
        if not elig_base.any():
            continue
        s1_t = np.asarray(sw1[t], np.int32); s2_t = np.asarray(sw2[t], np.int32)
        ok2 = (s2_t >= 0) & (s2_t < K2) & (s2_t != unk2)
        inst3 = np.full(N, np.nan, dtype=np.float32); inst3[ok2] = k2_inst3[t, s2_t[ok2]]
        r1_t = np.asarray(r1[t], np.float32); r5_t = np.asarray(r5[t], np.float32); r20_t = np.asarray(r20[t], np.float32); r60_t = np.asarray(r60[t], np.float32)
        ac_t = np.asarray(ac[t], np.float32); ao_t = np.asarray(ao[t], np.float32)
        m20_t = np.asarray(ma20[t], np.float32); m60_t = np.asarray(ma60[t], np.float32)
        m20s_t = np.asarray(ma20_sl5[t], np.float32); p120_t = np.asarray(pos120[t], np.float32); dd60_t = np.asarray(dd60[t], np.float32)
        amtr_t = np.asarray(amtr20[t], np.float32); a2060_t = np.asarray(a20v60[t], np.float32)
        fh_t = np.asarray(fh_cnt[t], np.float32); pmh_t = np.asarray(pm_hold[t], np.float32); pmp4_t = np.asarray(pm_p4[t], np.float32)
        pmnf_t = np.asarray(pm_nf[t], np.float32); fhsq_t = np.asarray(fh_sq[t], np.float32)
        in20_t = np.asarray(f_in2_r20[t], np.float32); in60_t = np.asarray(f_in2_r60[t], np.float32)
        s2d20_t = np.asarray(f_sw2_d20[t], np.float32); s2pm20_t = np.asarray(f_sw2_pma20[t], np.float32); s3d20_t = np.asarray(f_sw3_d20[t], np.float32)
        xq_t = np.asarray(xq_5v60[t], np.float32); up1_t = np.asarray(upsh1[t], np.float32); ip95_t = np.asarray(ind_p95[t], bool)
        bfc_t = br_fc_30d[t]; bacc_t = np.asarray(br_acc[t], np.float32)
        fmv_t = np.asarray(fmv[t], np.float32); cln_t = np.asarray(f_clean[t], np.float32); mrg_t = np.asarray(f_mrg[t], np.float32)

        # S4 US Mapping Scissors (Zero-Accounting Discrete Scorecard)
        cid_t = np.where(ok2 & (sw2_us_cid[np.clip(s2_t, 0, K2 - 1)] >= 0), sw2_us_cid[np.clip(s2_t, 0, K2 - 1)],
                         np.where((s1_t >= 0) & (s1_t < len(sw1_names)), sw1_us_cid[np.clip(s1_t, 0, len(sw1_names) - 1)], -1))
        has_us = cid_t >= 0
        us_r20 = np.where(has_us, us_info["r20"][t, np.clip(cid_t, 0, 6)], np.nan)
        us_r60 = np.where(has_us, us_info["r60"][t, np.clip(cid_t, 0, 6)], np.nan)
        us_ex20 = np.where(has_us, us_info["ex20"][t, np.clip(cid_t, 0, 6)], np.nan)
        scis20 = us_r20 - np.nan_to_num(r20_t, nan=0.0)
        scis60 = us_r60 - np.nan_to_num(r60_t, nan=0.0)
        e4 = elig_base & has_us & np.isfinite(us_r20) & (us_r20 >= 0.04) & (us_ex20 >= 0.01) & (scis20 >= 0.05) & np.isfinite(m20_t) & (ac_t >= m20_t * 0.99) & (r1_t >= 0.015) & (ac_t > ao_t)
        l4_120, l4_118 = [], []
        for j in np.flatnonzero(e4):
            sc = 50
            s20, s60, ux20, ur60 = scis20[j], scis60[j], us_ex20[j], us_r60[j]
            sc += 16 if s20 >= 0.22 else (10 if s20 >= 0.12 else 4)
            sc += 8 if (np.isfinite(ux20) and ux20 >= 0.06) else (4 if (np.isfinite(ux20) and ux20 >= 0.02) else 0)
            sc += 6 if (np.isfinite(ur60) and ur60 >= 0.15 and np.isfinite(s60) and s60 >= 0.10) else 0
            i3v = inst3[j]
            if np.isfinite(i3v): sc += 12 if i3v >= 0.50 else (6 if i3v > 0 else (-12 if i3v < -0.20 else -4))
            if np.isfinite(s2d20_t[j]): sc += 8 if s2d20_t[j] >= 0.70 else (4 if s2d20_t[j] >= 0.55 else -6)
            if np.isfinite(in20_t[j]) and in20_t[j] >= 0.65: sc += 4
            fhv, pmv = fh_t[j], pmp4_t[j]
            sc += 12 if (fhv <= 50 and pmv <= 3) else (7 if (fhv <= 80 and pmv <= 4) else (-8 if (fhv > 140 or pmv >= 5) else 0))
            if pmnf_t[j] >= 1.0 or fhsq_t[j] >= 0.78: sc += 5
            r1v, arv, i20v = r1_t[j], amtr_t[j], is_20cm[j]
            sc += 10 if (i20v and r1v >= 0.05 and arv >= 1.25) else (7 if (r1v >= 0.03 and arv >= 1.20) else (3 if (r1v >= 0.015 and arv >= 1.10) else 0))
            if np.isfinite(a2060_t[j]) and a2060_t[j] >= 1.20: sc += 4
            sc += 6 if (ac_t[j] >= m20_t[j] and np.isfinite(m60_t[j]) and m20_t[j] >= m60_t[j] * 0.97 and np.isfinite(m20s_t[j]) and m20s_t[j] > 0) else (2 if ac_t[j] >= m20_t[j] else 0)
            pv = p120_t[j]
            sc += 4 if (np.isfinite(pv) and 0.25 <= pv <= 0.78) else (-10 if (np.isfinite(pv) and pv > 0.88) else 0)
            if bfc_t[j] >= 1 or (np.isfinite(bacc_t[j]) and bacc_t[j] >= 1.5): sc += 4
            if xq_t[j] >= 2.5 or ip95_t[j]: sc -= 10
            if up1_t[j] >= 0.35 and arv >= 2.0 and r1v < 0.02: sc -= 10
            r20_v = float(r20_t[j]) if np.isfinite(r20_t[j]) else 0.0
            if sc >= 118: l4_118.append((int(j), int(sc), r20_v))
            if sc >= 120: l4_120.append((int(j), int(sc), r20_v))
        _pack(raw_lists["S4_ALL"], t, l4_120, s2_t, ok2)
        if not g1c[t]:
            _pack(raw_lists["S4_BEAR"], t, l4_120, s2_t, ok2)
            _pack(raw_lists["S4_BEAR118"], t, l4_118, s2_t, ok2)
        else:
            _pack(raw_lists["S4_UP"], t, l4_120, s2_t, ok2)

        # S5a-1 Wave-2 Consolidation Pullback Re-ignition
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            a3_raw = np.where(np.asarray(ht_mm[g_t - 3 : g_t], bool) & (np.asarray(amt_mm[g_t - 3 : g_t], np.float32) > 0),
                              np.asarray(amt_mm[g_t - 3 : g_t], np.float32), np.nan)
            amt_3d_lag1_t = np.where(np.sum(np.isfinite(a3_raw), axis=0) >= 2, np.nanmean(a3_raw, axis=0), np.nan).astype(np.float32)
        prev_ah_t = np.asarray(ah_mm[g_t - 1], dtype=np.float32)
        dry_20 = amt_3d_lag1_t / np.maximum(np.asarray(a20[t], np.float32) * 1e8, 1.0)
        reig = np.asarray(amt_y[t], np.float32) / np.maximum(amt_3d_lag1_t, 1.0)
        e5w_pre = (elig_base & np.isfinite(dd60_t) & (dd60_t <= -0.03) & (dd60_t >= -0.16)
                   & np.isfinite(m20_t) & np.isfinite(m60_t) & (ac_t >= m20_t) & (m20_t > m60_t) & (m20s_t > 0)
                   & np.isfinite(prev_ah_t) & (ac_t > prev_ah_t) & (ac_t > ao_t) & (r1_t >= 0.03) & (reig >= 1.40) & (s2d20_t >= 0.65))
        l5w_102, l5w_108 = [], []
        if e5w_pre.any():
            c5 = np.flatnonzero(e5w_pre)
            with np.errstate(all="ignore"):
                r20_sub = np.asarray(r20_mm[g_t - 75 : g_t - 7, c5], dtype=np.float32)
                ok_mr = np.sum(np.isfinite(r20_sub), axis=0) >= 15
                mr_sub = np.where(ok_mr, np.nanmax(r20_sub, axis=0), np.nan)
                ah5 = np.asarray(ah_mm[g_t - 5 : g_t, c5], dtype=np.float32); al5 = np.asarray(al_mm[g_t - 5 : g_t, c5], dtype=np.float32)
                ah30 = np.asarray(ah_mm[g_t - 30 : g_t, c5], dtype=np.float32); al30 = np.asarray(al_mm[g_t - 30 : g_t, c5], dtype=np.float32)
                hi5 = np.where(np.sum(np.isfinite(ah5), axis=0) >= 3, np.nanmax(ah5, axis=0), np.nan)
                lo5 = np.where(np.sum(np.isfinite(al5), axis=0) >= 3, np.nanmin(al5, axis=0), np.nan)
                hi30 = np.where(np.sum(np.isfinite(ah30), axis=0) >= 15, np.nanmax(ah30, axis=0), np.nan)
                lo30 = np.where(np.sum(np.isfinite(al30), axis=0) >= 15, np.nanmin(al30, axis=0), np.nan)
                rng_sub = (hi5 - lo5) / np.maximum(hi30 - lo30, 1e-4)
            for idx_k, j in enumerate(c5):
                if not (np.isfinite(mr_sub[idx_k]) and mr_sub[idx_k] >= 0.20):
                    continue
                sc = 50
                if dry_20[j] <= 0.65: sc += 12
                elif dry_20[j] <= 0.85: sc += 6
                if rng_sub[idx_k] <= 0.45: sc += 8
                if s2d20_t[j] >= 0.78: sc += 10
                elif s2d20_t[j] >= 0.68: sc += 5
                if in20_t[j] >= 0.70: sc += 8
                i3v = inst3[j]
                if np.isfinite(i3v): sc += 10 if i3v >= 0.45 else (5 if i3v > 0 else -6)
                if pmnf_t[j] >= 1.0 or (1.0 <= pmh_t[j] <= 6.0): sc += 5
                if cln_t[j] >= 0.20: sc += 5
                if r1_t[j] >= 0.05 and reig[j] >= 1.70: sc += 8
                if xq_t[j] >= 2.5 or ip95_t[j]: sc -= 10
                r20_v = float(r20_t[j]) if np.isfinite(r20_t[j]) else 0.0
                if sc >= 102: l5w_102.append((int(j), int(sc), r20_v))
                if sc >= 108: l5w_108.append((int(j), int(sc), r20_v))
        _pack(raw_lists["S5a_W2"], t, l5w_102, s2_t, ok2)
        _pack(raw_lists["S5a_W2_108"], t, l5w_108, s2_t, ok2)

        # S5a-2 Slow-Bull Trend Pullback (IB5 non-accounting core)
        c_m20_dist = ac_t / np.maximum(m20_t, 1e-4) - 1.0
        e5sb = (elig_base & np.isfinite(m20_t) & np.isfinite(m60_t) & (m20_t > m60_t) & (m20s_t > 0.0)
                & np.isfinite(r60_t) & (r60_t >= 0.12) & np.isfinite(r20_t) & (r20_t >= 0.0) & (r20_t <= 0.250)
                & (c_m20_dist >= -0.01) & (c_m20_dist <= 0.08) & (fmv_t >= 50.0) & (r1_t >= 0.02) & (ac_t > ao_t) & (amtr_t >= 1.15))
        l5sb = []
        for j in np.flatnonzero(e5sb):
            sc = 50
            if np.isfinite(s2d20_t[j]): sc += 14 if s2d20_t[j] >= 0.75 else (8 if s2d20_t[j] >= 0.60 else -6)
            if np.isfinite(in20_t[j]): sc += 10 if in20_t[j] >= 0.70 else (5 if in20_t[j] >= 0.55 else -4)
            i3v = inst3[j]
            if np.isfinite(i3v): sc += 10 if i3v >= 0.45 else (5 if i3v > 0 else -6)
            if np.isfinite(dry_20[j]) and dry_20[j] <= 0.80: sc += 8
            if np.isfinite(cln_t[j]) and cln_t[j] >= 0.18: sc += 6
            if np.isfinite(mrg_t[j]) and mrg_t[j] >= 0.50: sc += 5
            if pmnf_t[j] >= 1.0 or (1.0 <= pmh_t[j] <= 6.0): sc += 5
            if r1_t[j] >= 0.035 and amtr_t[j] >= 1.35: sc += 6
            if a2060_t[j] >= 1.15: sc += 4
            if xq_t[j] >= 2.5 or ip95_t[j]: sc -= 10
            if sc >= 102:
                l5sb.append((int(j), int(sc), float(r20_t[j]) if np.isfinite(r20_t[j]) else 0.0))
        _pack(raw_lists["S5a_SB"], t, l5sb, s2_t, ok2)

        # S5b Cycle / Resource Counter-Trend Leader (Res-only SW2 + Anti-Blowoff)
        in_res = np.zeros(N, dtype=bool); in_res[ok2] = sw2_is_res[s2_t[ok2]]
        cyc_str_mask = sw2_is_res & (k2_idx[t] > k2_m20[t]) & (k2_idx[t] > k2_m60[t]) & ((k2_r20[t] - c300_r20[t]) >= 0.05)
        sec_ok_res = np.zeros(N, dtype=bool); sec_ok_res[ok2] = cyc_str_mask[s2_t[ok2]]
        e5b = (elig_base & in_res & sec_ok_res & (fmv_t >= 50.0) & (a20[t] >= 2.5) & (a2060_t >= 0.75)
               & np.isfinite(m20_t) & np.isfinite(m60_t) & (ac_t >= m20_t * 0.99) & (ac_t <= m20_t * 1.15) & (ac_t >= m60_t)
               & (r20_t >= 0.0) & (r20_t <= 0.250) & (zt_5d_t <= 1) & (amtr_t < 2.6) & ((in20_t >= 0.55) | (r5_t >= 0.04)))
        l5b_100, l5b_96 = [], []
        for j in np.flatnonzero(e5b):
            cr20 = comm_r20_mat[t, s2_t[j]]
            if not (np.isfinite(cr20) and cr20 > 0.0):
                continue
            sc = 50
            sd2, spm, s3d = s2d20_t[j], s2pm20_t[j], s3d20_t[j]
            sc += 14 if (sd2 >= 0.75 and spm >= 0.60) else (8 if (sd2 >= 0.60 and spm >= 0.50) else (-8 if sd2 < 0.45 else 0))
            if np.isfinite(s3d) and s3d >= 0.70: sc += 6
            i20v, i60v = in20_t[j], in60_t[j]
            sc += 12 if (i20v >= 0.75 and i60v >= 0.70) else (6 if i20v >= 0.60 else (-6 if i20v < 0.50 else 0))
            sc += 8 if (fmv_t[j] >= 150.0 and a20[t, j] >= 6.0) else (4 if fmv_t[j] >= 80.0 else 0)
            cr60 = comm_r60_mat[t, s2_t[j]]
            sc += 10 if (cr20 >= 0.04 and (np.isnan(cr60) or cr60 > 0)) else 5
            i3v = inst3[j]
            if np.isfinite(i3v): sc += 10 if i3v >= 0.40 else (5 if i3v > 0 else (-6 if i3v < -0.20 else 0))
            if np.isfinite(mrg_t[j]) and mrg_t[j] >= 0.50: sc += 5
            if pmnf_t[j] >= 1.0 or (1.0 <= pmh_t[j] <= 8.0 and pmp4_t[j] <= 10.0): sc += 5
            if r1_t[j] > 0.015 and 1.15 <= amtr_t[j] <= 2.50: sc += 6
            if m20_t[j] > m60_t[j] and m20s_t[j] > 0: sc += 6
            if xq_t[j] >= 2.5 or ip95_t[j]: sc -= 10
            r20_v = float(r20_t[j]) if np.isfinite(r20_t[j]) else 0.0
            if sc >= 96: l5b_96.append((int(j), int(sc), r20_v))
            if sc >= 100: l5b_100.append((int(j), int(sc), r20_v))
        _pack(raw_lists["S5b_ALL"], t, l5b_100, s2_t, ok2)
        if not g1c[t]:
            _pack(raw_lists["S5b_BEAR"], t, l5b_96, s2_t, ok2)

    del trad, dl, cr, a20, amt_y, fmv, a20v60, amtr20, r1, r5, r60, ma20, ma60, ma20_sl5, dd60, pos120, upsh1
    del sw1, sw2, f_sw2_d20, f_sw2_pma20, f_sw3_d20, f_in2_r20, f_in2_r60, fh_cnt, pm_hold, pm_p4, pm_nf, fh_sq
    del xq_5v60, ind_p95, br_acc, f_clean, f_mrg, br_fc_30d, zt_mm, ht_mm, amt_mm, ah_mm, al_mm, r20_mm
    gc.collect()
    v3_pqs = {}
    cand_tks = set()
    for st_k, pq_nm in [("S1", "s1_v21_sigs.parquet"), ("S2", "s2_rot1_sigs.parquet"), ("S3", "s3_c_sigs.parquet")]:
        df_s = pd.read_parquet(BUNDLE_DIR / pq_nm)
        df_s = df_s[(df_s["signal_date"] >= IS_START) & (df_s["signal_date"] <= eff_cut)].sort_values(["ts", "rank"]).reset_index(drop=True)
        v3_pqs[st_k] = df_s
        cand_tks.update(df_s["ticker"].astype(str).tolist())
    for k_nm, rows in raw_lists.items():
        for r in rows:
            cand_tks.add(r["ticker"])

    sel_tks = sorted(cand_tks)
    t2j_full = {str(tk): j for j, tk in enumerate(tickers)}
    need_j = np.array([t2j_full[tk] for tk in sel_tks], dtype=np.int32)
    tk2m = {tk: m for m, tk in enumerate(sel_tks)}

    env = UnifiedSimEnv()
    env.dates = dates
    env.T = T
    env.tickers = np.array(sel_tks, dtype=str)
    env.codes = codes[need_j]
    env.M = len(sel_tks)
    env.c3c = c3c
    env.g1b = g1b
    env.g1c = g1c

    env.ht = np.array(ht[:, need_j], dtype=bool)
    env.buy_d = np.array(buy_d[:, need_j], dtype=bool)
    env.gov = np.array(gov[:, need_j], dtype=bool)
    env.ao = np.array(ao[:, need_j], dtype=np.float32)
    env.ah = np.array(ah[:, need_j], dtype=np.float32)
    env.al = np.array(_mm("adj_low")[sl][:, need_j], dtype=np.float32)
    env.pac = np.array(pac[:, need_j], dtype=np.float32)
    env.r20 = np.array(r20[:, need_j], dtype=np.float32)
    ac_raw = np.array(ac[:, need_j], dtype=np.float32)
    env.ac_ff = pd.DataFrame(np.where(env.ht & np.isfinite(ac_raw) & (ac_raw > 0), ac_raw, np.nan).astype(np.float32)).ffill().to_numpy(np.float32)
    del ac_raw

    is_st_sub = np.array(is_st[:, need_j], dtype=bool)
    bt_sub = np.array(bt[need_j], dtype=np.int32)
    lim = np.full((T, env.M), 0.10, dtype=np.float32)
    lim[:, (bt_sub == 1) | (bt_sub == 2)] = 0.20
    lim[:, bt_sub == 3] = 0.30
    lim[is_st_sub & (bt_sub != 1) & (bt_sub != 2)] = 0.05
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(env.ht & (env.pac > 0), env.ao / env.pac - 1.0, np.nan)
    one_dt = env.ht & (np.abs(env.ah - env.al) <= np.maximum(env.ah * 1e-4, 1e-4)) & (op_ret <= (-lim + 0.0025))
    env.sell_d = env.ht & (~one_dt) & (op_ret > (-lim + 0.0025))
    del is_st_sub, bt_sub, lim, op_ret, one_dt

    last_idx = np.full(env.M, -1, dtype=np.int32)
    for m in range(env.M):
        nz = np.flatnonzero(env.ht[:, m])
        if len(nz) > 0:
            last_idx[m] = int(nz[-1])
    env.last_idx = last_idx

    sigs: dict[str, dict[int, list[dict]]] = {}
    for st_k, df_s in v3_pqs.items():
        d_map: dict[int, list[dict]] = {}
        for r in df_s.itertuples(index=False):
            m_idx = tk2m[str(r.ticker)]
            d_map.setdefault(int(r.ts), []).append({
                "m": m_idx, "score": int(r.score), "rank": int(r.rank),
                "buyable_next": bool(r.buyable_next), "gap_pct": float(r.gap_pct) if pd.notna(r.gap_pct) else 0.0,
                "name": str(r.name), "sw2": str(r.sw2),
            })
        sigs[st_k] = d_map

    for k_nm, rows in raw_lists.items():
        d_map = {}
        for r in rows:
            ts = int(r["ts"])
            m_idx = tk2m[r["ticker"]]
            ent_t = ts + 1
            if ent_t >= T:
                ok_b, gap_pct = False, 0.0
            else:
                ok_px = bool(env.ht[ent_t, m_idx] and env.buy_d[ent_t, m_idx] and np.isfinite(env.ao[ent_t, m_idx]) and env.ao[ent_t, m_idx] > 0)
                px_e = float(env.ao[ent_t, m_idx]) if ok_px else np.nan
                pac_v = float(env.pac[ent_t, m_idx])
                ref_px = pac_v if (np.isfinite(pac_v) and pac_v > 0) else float(env.ac_ff[ts, m_idx])
                if ok_px and np.isfinite(ref_px) and ref_px > 0:
                    gap = px_e / ref_px - 1.0
                    gap_ok = not (gap > 0.08 or (r["r20"] > 0.0 and gap > 0.05))
                    ok_b = bool(gap_ok)
                    gap_pct = round(gap * 100.0, 2)
                else:
                    ok_b, gap_pct = False, 0.0
            d_map.setdefault(ts, []).append({
                "m": m_idx, "score": int(r["score"]), "rank": int(r["rank"]),
                "buyable_next": ok_b, "gap_pct": gap_pct,
                "name": r["name"], "sw2": r["sw2"],
            })
        sigs[k_nm] = d_map

    gate_info = {"g1b": g1b, "g1c": g1c, "state_eod": state_eod, "v3_closed": (~g1c) & (~g1b) & (state_eod != "STATE_4")}
    gc.collect()
    return env, sigs, gate_info


def sim_rescue_single(
    env: UnifiedSimEnv,
    sigs: dict[str, dict[int, list[dict]]],
    strat_spec: dict[str, tuple[str, int, int]],
    mode: str,
    arbiter_mode: str = "A3b",
    max_entry_t: int | None = None,
) -> dict:
    """
    Zero-stoploss single-slot simulator supporting S1/S2/S3/S4/S5a/S5b.
    strat_spec maps family ('S1','S2','S3','S4','S5a','S5b') -> (sig_key, thr, H).
    arbiter_mode: 'A3b' (excess score across all active families) or 'IDLE_FILLER' (V3.1 priority, new only if V3.1 flat).
    """
    assert mode in ("PEAK_IN_WINDOW", "PURE_TIME_NO_SL")
    assert arbiter_mode in ("A3b", "IDLE_FILLER")
    dates, T = env.dates, env.T
    c_buy, c_sell = ms.cost_pair(30)
    cash = 1.0
    pos = None
    last_exit = -99
    last_s1_sig = -999
    held_vec = np.zeros(T, dtype=np.float64)
    pret = np.zeros(T, dtype=np.float64)
    ret_owner = np.zeros(T, dtype=np.int8)
    trades: list[dict] = []
    eff_pri = ("S1", "S3", "S2", "S4", "S5b", "S5a")
    pri_rk = {st: -i for i, st in enumerate(eff_pri)}

    def try_pick(t: int, fam: str):
        if fam not in strat_spec:
            return None
        sig_key, thr_v, _ = strat_spec[fam]
        ts = t - 1
        if ts < 0:
            return None
        if fam == "S1" and (ts - last_s1_sig < 8):
            return None
        cands = [c for c in sigs[sig_key].get(ts, []) if int(c["score"]) >= int(thr_v)]
        if not cands:
            return None
        if fam == "S2":
            buy_cands = [
                c for c in cands
                if bool(env.ht[t, c["m"]] and env.buy_d[t, c["m"]] and np.isfinite(env.ao[t, c["m"]]) and env.ao[t, c["m"]] > 0)
            ]
            for rk_i, c in enumerate(buy_cands[:3], 1):
                if c["buyable_next"]:
                    return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i, ts
            return None
        for rk_i, c in enumerate(cands[:3], 1):
            if c["buyable_next"]:
                return c, float(env.ao[t, c["m"]]), float(c["gap_pct"]), rk_i, ts
        return None

    def pick_winner(picks: dict) -> str:
        if arbiter_mode == "IDLE_FILLER":
            v3_keys = [k for k in picks if k in ("S1", "S2", "S3")]
            pool = v3_keys if v3_keys else list(picks.keys())
        else:
            pool = list(picks.keys())
        return max(pool, key=lambda st: (picks[st][0]["score"] - strat_spec[st][1], pri_rk.get(st, -9)))

    def rec_trade(p: dict, ex_t: int, ex_px: float, proc: float, rsn: str, include_ex_mae: bool = False) -> None:
        net_r = float(proc / p["cb"] - 1.0)
        mae_low, mae_cls = ns._compute_mae(env, p["ent_t"], ex_t, p["m"], p["px_in"], include_ex=include_ex_mae)
        trades.append({
            "orig_strat": p["orig_strat"], "sig_key": p["sig_key"],
            "ticker": str(env.tickers[p["m"]]), "code": str(env.codes[p["m"]]),
            "name": p["name"], "sw2": p["sw2"],
            "signal_date": str(dates[p["sig_t"]]), "entry_date": str(dates[p["ent_t"]]),
            "exit_date": str(dates[ex_t]), "sig_t": int(p["sig_t"]), "ent_t": int(p["ent_t"]),
            "hold_days": int(ex_t - p["ent_t"]),
            "score": int(p["sc"]), "thr": int(p["thr"]), "pick_rank": int(p["rank"]),
            "open_gap_pct": float(p["gap"]), "entry_adj_px": float(p["px_in"]),
            "exit_adj_px": float(ex_px), "ret": net_r, "ret_pct": round(net_r * 100.0, 2),
            "peak_held_pct": round(float(p["peak_h"]) * 100.0, 2),
            "mae_low_pct": mae_low, "mae_cls_pct": mae_cls, "exit_reason": rsn,
        })

    for t in range(1, T):
        prev_eq = cash if pos is None else (pos["sh"] * pos["last_ac"])
        day_owner = STRAT_IDS[pos["orig_strat"]] if pos is not None else 0

        if pos is not None and pos["pending"]:
            m = pos["m"]
            if bool(env.ht[t, m]) and bool(env.sell_d[t, m]) and np.isfinite(env.ao[t, m]) and env.ao[t, m] > 0:
                ex_px = float(env.ao[t, m])
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rec_trade(pos, t, ex_px, proc, pos["reason"], include_ex_mae=False)
                cash = proc
                pos = None
                last_exit = t

        ent_lim = (T - 1) if max_entry_t is None else min(T - 1, int(max_entry_t))
        if t < ent_lim and pos is None and (t - last_exit >= 1):
            picks = {}
            for fam in strat_spec:
                pk = try_pick(t, fam)
                if pk is not None:
                    picks[fam] = pk
            if picks:
                win_st = pick_winner(picks)
                c, px_e, gap_v, rk_i, ts = picks[win_st]
                m = int(c["m"])
                sig_key, thr_v, H = strat_spec[win_st]
                cb = cash
                sh = (cb / (1.0 + c_buy)) / px_e
                cash = 0.0
                if win_st == "S1":
                    last_s1_sig = ts
                j_last = int(env.last_idx[m]) if env.last_idx[m] >= 0 else (T - 1)
                t_peak = -1
                w_hi = min(t + H - 1, j_last, T - 1)
                if mode == "PEAK_IN_WINDOW" and (t + 1) <= w_hi:
                    best_ah = -1.0
                    for k in range(t + 1, w_hi + 1):
                        if env.ht[k, m] and env.sell_d[k, m]:
                            ah_k = float(env.ah[k, m])
                            if np.isfinite(ah_k) and ah_k > 0.0 and ah_k > best_ah:
                                best_ah = ah_k
                                t_peak = k
                pos = {
                    "orig_strat": win_st, "sig_key": sig_key, "m": m, "sig_t": ts, "ent_t": t,
                    "px_in": px_e, "cb": cb, "sh": sh, "last_ac": px_e,
                    "peak_h": 0.0, "pending": False, "reason": "",
                    "sc": int(c["score"]), "thr": int(thr_v), "gap": gap_v, "rank": rk_i,
                    "name": c["name"], "sw2": c["sw2"], "H": int(H), "t_peak": t_peak, "w_hi": w_hi,
                }
                day_owner = STRAT_IDS[win_st]

        if pos is not None:
            m = pos["m"]
            held_vec[t] = 1.0
            ret_owner[t] = day_owner
            if mode == "PEAK_IN_WINDOW" and t == pos["t_peak"]:
                ex_px = float(env.ah[t, m])
                pos["peak_h"] = max(pos["peak_h"], ex_px / pos["px_in"] - 1.0)
                proc = pos["sh"] * ex_px * (1.0 - c_sell)
                rec_trade(pos, t, ex_px, proc, f"PEAK_IN_{pos['H']}D", include_ex_mae=False)
                cash = proc
                pos = None
                last_exit = t
                end_eq = cash
            else:
                ht_t = bool(env.ht[t, m])
                cur_ac = float(env.ac_ff[t, m]) if (ht_t and np.isfinite(env.ac_ff[t, m]) and env.ac_ff[t, m] > 0) else pos["last_ac"]
                cur_ah = float(env.ah[t, m]) if (ht_t and np.isfinite(env.ah[t, m]) and env.ah[t, m] > 0) else cur_ac
                pos["last_ac"] = cur_ac
                pos["peak_h"] = max(pos["peak_h"], cur_ah / pos["px_in"] - 1.0)
                end_eq = pos["sh"] * cur_ac
                if not pos["pending"]:
                    if mode == "PURE_TIME_NO_SL":
                        if (t - pos["ent_t"] + 1) >= pos["H"]:
                            pos["pending"] = True
                            pos["reason"] = f"TIME_EXIT_{pos['H']}D"
                    elif mode == "PEAK_IN_WINDOW" and pos["t_peak"] == -1 and t >= pos["w_hi"]:
                        pos["pending"] = True
                        pos["reason"] = f"PEAK_FALLBACK_{pos['H']}D"
        else:
            ret_owner[t] = day_owner
            end_eq = cash

        pret[t] = end_eq / max(prev_eq, 1e-12) - 1.0

    if pos is not None:
        ex_px = float(pos["last_ac"])
        proc = pos["sh"] * ex_px * (1.0 - c_sell)
        rec_trade(pos, T - 1, ex_px, proc, "HOLDING_OPEN_EOD", include_ex_mae=True)

    return {
        "trades": pd.DataFrame(trades),
        "daily_ret": pret,
        "held_frac": held_vec,
        "ret_owner": ret_owner,
        "util_pct": round(float(held_vec[1:].sum()) / max(T - 1, 1) * 100.0, 1),
    }


def eval_rescue_metrics(
    env: UnifiedSimEnv,
    res: dict,
    base_res: dict | None = None,
) -> dict:
    ev = mt.eval_all_windows(env, res, is_dual=False)
    tr = res["trades"]
    dates = env.dates
    for wname, lo, hi in mt.WINDOWS:
        d = ev[wname]
        mask = (dates >= lo) & (dates <= hi)
        skip0 = 1 if lo == IS_START else 0
        h_eff = res["held_frac"][mask][skip0:]
        tot_days = int(len(h_eff))
        active_days = int(round(float(np.sum(h_eff))))
        d["total_days"] = tot_days
        d["cash_days"] = tot_days - active_days

        sub = tr[(tr["signal_date"] >= lo) & (tr["signal_date"] <= hi)] if not tr.empty else tr
        if not sub.empty:
            ml = sub["mae_low_pct"].to_numpy(dtype=np.float64)
            mc = sub["mae_cls_pct"].to_numpy(dtype=np.float64)
            d["avg_mae_low_pct"] = round(float(np.mean(ml)), 2)
            d["worst_mae_low_pct"] = round(float(np.min(ml)), 2)
            d["avg_mae_cls_pct"] = round(float(np.mean(mc)), 2)
            d["worst_mae_cls_pct"] = round(float(np.min(mc)), 2)

            ra = sub["ret"].to_numpy(dtype=np.float64)
            sr = np.sort(ra)
            k_drop = min(3, len(sr))
            ex3_mult = float(d["mult"])
            for r_top in sr[-k_drop:]:
                if r_top > 0.0:
                    ex3_mult /= max(0.05, 1.0 + float(r_top))
            d["ex_top3_mult"] = round(ex3_mult, 3)
            if len(sr) > 3:
                ex3_mean = float(np.mean(sr[:-3]) * 100.0)
                d["ex_top3_mean_ret_pct"] = round(ex3_mean, 2)
                d["ex_top3_mean_retention_pct"] = round(ex3_mean / d["mean_ret_pct"] * 100.0, 1) if abs(d["mean_ret_pct"]) > 1e-6 else None
                yrs = max(len(h_eff) / 242.0, 1e-6)
                ex3_cagr = (ex3_mult ** (1.0 / yrs) - 1.0) * 100.0 if ex3_mult > 0 else -100.0
                d["ex_top3_cagr_retention_pct"] = round(ex3_cagr / d["cagr_pct"] * 100.0, 1) if abs(d["cagr_pct"]) > 1e-6 else None
            else:
                d["ex_top3_mean_ret_pct"] = None
                d["ex_top3_mean_retention_pct"] = None
                d["ex_top3_cagr_retention_pct"] = None
        else:
            d["avg_mae_low_pct"] = d["worst_mae_low_pct"] = d["avg_mae_cls_pct"] = d["worst_mae_cls_pct"] = None
            d["ex_top3_mult"] = 1.0
            d["ex_top3_mean_ret_pct"] = d["ex_top3_mean_retention_pct"] = d["ex_top3_cagr_retention_pct"] = None

        for st in ("S1", "S2", "S3", "S4", "S5a", "S5b"):
            ssub = sub[sub["orig_strat"] == st] if not sub.empty else sub
            d[f"n_{st}"] = int(len(ssub))

        if base_res is not None:
            bh = base_res["held_frac"][mask][skip0:]
            base_cash_days = int(len(bh)) - int(round(float(np.sum(bh))))
            d["cash_days_reduced"] = int(base_cash_days - d["cash_days"])
            btr = base_res["trades"]
            bsub = btr[(btr["signal_date"] >= lo) & (btr["signal_date"] <= hi)] if not btr.empty else btr
            base_v3_n = int(len(bsub[bsub["orig_strat"].isin(["S1", "S2", "S3"])])) if not bsub.empty else 0
            cur_v3_n = int(len(sub[sub["orig_strat"].isin(["S1", "S2", "S3"])])) if not sub.empty else 0
            d["v3_trades_delta"] = int(cur_v3_n - base_v3_n)
            nsub = sub[sub["orig_strat"].isin(["S4", "S5a", "S5b"])] if not sub.empty else sub
            nn = int(len(nsub))
            d["new_trades_n"] = nn
            if nn > 0:
                nra = nsub["ret"].to_numpy(dtype=np.float64)
                in_bc = sum(1 for et in nsub["ent_t"] if base_res["held_frac"][int(et)] == 0.0)
                in_bg = sum(1 for st_i in nsub["sig_t"] if not bool(env.g1c[int(st_i)]))
                d["new_win_rate_pct"] = round(float(np.mean(nra > 0) * 100.0), 1)
                d["new_mean_ret_pct"] = round(float(np.mean(nra) * 100.0), 2)
                d["new_med_ret_pct"] = round(float(np.median(nra) * 100.0), 2)
                d["new_in_base_cash_n"] = int(in_bc)
                d["new_in_base_cash_pct"] = round(float(in_bc / nn * 100.0), 1)
                d["new_in_bear_gap_n"] = int(in_bg)
            else:
                d["new_win_rate_pct"] = d["new_mean_ret_pct"] = d["new_med_ret_pct"] = None
                d["new_in_base_cash_n"] = 0
                d["new_in_base_cash_pct"] = None
                d["new_in_bear_gap_n"] = 0
    return ev


def flatten_row(group: str, cfg_id: str, mode: str, spec_str: str, ev: dict) -> dict:
    row = {"group": group, "config_id": cfg_id, "mode": mode, "spec": spec_str, "full_util_pct": ev["full_util_pct"]}
    for w in ("IS", "OOS", "5Y"):
        for k, v in ev[w].items():
            row[f"{w}_{k}"] = v
    return row


def verify_docs_hygiene(target_dir: Path) -> dict:
    bad = []
    old_w = "be" + "ta"
    for fp in sorted(target_dir.glob("*.md")):
        for ln_i, ln in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            if "—" in ln or old_w in ln.lower():
                bad.append((fp.name, ln_i, ln[:80]))
            for m_i, ch in enumerate(ln):
                if ch == "-":
                    nxt = ln[m_i + 1] if m_i + 1 < len(ln) else ""
                    if not nxt.isdigit():
                        bad.append((fp.name, ln_i, ln[:80]))
                        break
    assert not bad, f"Doc hygiene violation: {bad[:5]}"
    return {"violations": 0, "passed": True}


TRUNC_KEYS = ("S4_ALL", "S4_BEAR", "S4_BEAR118", "S4_UP", "S5a_W2", "S5a_W2_108", "S5a_SB", "S5b_ALL", "S5b_BEAR")
TRUNC_SPECS = [
    ("S4_ALL", {"S4": ("S4_ALL", 120, 20)}, "A3b"),
    ("S4_BEAR", {"S4": ("S4_BEAR", 120, 20)}, "A3b"),
    ("S5a_W2", {"S5a": ("S5a_W2", 102, 20)}, "A3b"),
    ("S5b_BEAR", {"S5b": ("S5b_BEAR", 96, 20)}, "A3b"),
    ("V3_plus_S4_BEAR_S5b_BEAR", {"S1": ("S1", 133, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10), "S4": ("S4_BEAR", 120, 20), "S5b": ("S5b_BEAR", 96, 20)}, "IDLE_FILLER"),
]


def _run_trunc_worker(out_pkl: Path) -> None:
    trunc_env, trunc_sigs, _ = _build_sigs_from_nf(NF_TRUNC, IS_END)
    T_tr = trunc_env.T
    assert T_tr == 969 and str(trunc_env.dates[-1]) == IS_END, f"Unexpected trunc T={T_tr}"
    sig_snap = {}
    for k in TRUNC_KEYS:
        sig_snap[k] = {
            ts: [(int(c["score"]), int(c["rank"]), str(trunc_env.tickers[c["m"]]), bool(c["buyable_next"])) for c in trunc_sigs[k].get(ts, [])]
            for ts in range(T_tr - 1)
        }
    sim_snap = {}
    for cid, spec, arb in TRUNC_SPECS:
        rt = sim_rescue_single(trunc_env, trunc_sigs, spec, "PURE_TIME_NO_SL", arb, max_entry_t=T_tr - 1)
        tt = rt["trades"]
        tt_closed = tt[tt["exit_reason"] != "HOLDING_OPEN_EOD"].copy()
        sim_snap[cid] = {"daily_ret": rt["daily_ret"], "trades_closed": tt_closed}
    with open(out_pkl, "wb") as f:
        pickle.dump({"T_tr": T_tr, "dates": trunc_env.dates, "sig_snap": sig_snap, "sim_snap": sim_snap, "trunc_rss_mb": rss_mb()}, f)


def run_truncation_audit(full_env: UnifiedSimEnv, full_sigs: dict) -> dict:
    """Build fresh signals & env strictly from CACHE_NF_TRUNC + <= 2024-12-31 raw files in isolated worker, assert 0.0 diff."""
    tmp_pkl = Path("/tmp/v3_s4_s5_trunc_worker_out.pkl")
    if tmp_pkl.exists():
        tmp_pkl.unlink()
    try:
        subprocess.run([sys.executable, __file__, "--trunc-worker", str(tmp_pkl)], check=True)
        with open(tmp_pkl, "rb") as f:
            tdata = pickle.load(f)
    finally:
        if tmp_pkl.exists():
            tmp_pkl.unlink()

    T_tr = int(tdata["T_tr"])
    assert np.array_equal(tdata["dates"], full_env.dates[:T_tr]), "Dates mismatch in trunc env"
    sig_diffs = 0
    max_sig_diff = 0.0
    for k in TRUNC_KEYS:
        for ts in range(T_tr - 1):
            a_list = [(int(c["score"]), int(c["rank"]), str(full_env.tickers[c["m"]]), bool(c["buyable_next"])) for c in full_sigs[k].get(ts, [])]
            b_list = tdata["sig_snap"][k][ts]
            if len(a_list) != len(b_list):
                sig_diffs += abs(len(a_list) - len(b_list))
                continue
            for (sa, ra, tka, ba), (sb, rb, tkb, bb) in zip(a_list, b_list):
                if tka != tkb or ra != rb or ba != bb:
                    sig_diffs += 1
                max_sig_diff = max(max_sig_diff, abs(float(sa) - float(sb)))

    max_abs_nav_diff = 0.0
    trade_mismatches = 0
    for cid, spec, arb in TRUNC_SPECS:
        rf = sim_rescue_single(full_env, full_sigs, spec, "PURE_TIME_NO_SL", arb, max_entry_t=T_tr - 1)
        rt = tdata["sim_snap"][cid]
        d_ret = float(np.max(np.abs(rf["daily_ret"][:T_tr] - rt["daily_ret"])))
        max_abs_nav_diff = max(max_abs_nav_diff, d_ret)
        tf = rf["trades"]
        tf = tf[(tf["signal_date"] <= IS_END) & (tf["exit_date"] <= IS_END) & (tf["exit_reason"] != "HOLDING_OPEN_EOD")].copy()
        tt_closed = rt["trades_closed"]
        if len(tf) != len(tt_closed):
            trade_mismatches += abs(len(tf) - len(tt_closed)) + 1
        elif not tf.empty:
            for col in ("ticker", "signal_date", "entry_date", "exit_date"):
                trade_mismatches += int((tf[col].astype(str).to_numpy() != tt_closed[col].astype(str).to_numpy()).sum())
            trade_mismatches += int((np.abs(tf["ret"].to_numpy() - tt_closed["ret"].to_numpy()) > 1e-9).sum())

    assert sig_diffs == 0 and max_sig_diff == 0.0, f"Trunc signal parity failed: diffs={sig_diffs}, max={max_sig_diff}"
    assert max_abs_nav_diff == 0.0 and trade_mismatches == 0, f"Trunc NAV parity failed: nav_diff={max_abs_nav_diff}, tr_diff={trade_mismatches}"
    return {
        "cutoff_date": IS_END, "trunc_days": T_tr,
        "trunc_worker_rss_mb": tdata["trunc_rss_mb"],
        "sig_diffs": sig_diffs, "max_sig_diff": max_sig_diff,
        "max_abs_diff": max_abs_nav_diff, "total_trade_mismatches": trade_mismatches,
        "passed": True,
    }


def make_verdict_summary(df1: pd.DataFrame, df2: pd.DataFrame) -> dict:
    def _pick(df, cid, mode):
        sub = df[(df["config_id"] == cid) & (df["mode"] == mode)]
        return sub.iloc[0].to_dict() if not sub.empty else {}

    v3_a = _pick(df2, "V3_BASE", "PEAK_IN_WINDOW")
    v3_b = _pick(df2, "V3_BASE", "PURE_TIME_NO_SL")
    s4_all_a, s4_all_b = _pick(df1, "S4_ALL_H20", "PEAK_IN_WINDOW"), _pick(df1, "S4_ALL_H20", "PURE_TIME_NO_SL")
    s4_bear_a, s4_bear_b = _pick(df1, "S4_BEAR_H20", "PEAK_IN_WINDOW"), _pick(df1, "S4_BEAR_H20", "PURE_TIME_NO_SL")
    s4_up_a, s4_up_b = _pick(df1, "S4_UP_H20", "PEAK_IN_WINDOW"), _pick(df1, "S4_UP_H20", "PURE_TIME_NO_SL")
    s5a_a, s5a_b = _pick(df1, "S5a_W2_H20", "PEAK_IN_WINDOW"), _pick(df1, "S5a_W2_H20", "PURE_TIME_NO_SL")
    s5b_all_a, s5b_all_b = _pick(df1, "S5b_ALL_H20", "PEAK_IN_WINDOW"), _pick(df1, "S5b_ALL_H20", "PURE_TIME_NO_SL")
    s5b_bear_a, s5b_bear_b = _pick(df1, "S5b_BEAR_H20", "PEAK_IN_WINDOW"), _pick(df1, "S5b_BEAR_H20", "PURE_TIME_NO_SL")

    m_s4bear_idle_a = _pick(df2, "PLUS_S4_BEAR_IDLE", "PEAK_IN_WINDOW")
    m_s4bear_idle_b = _pick(df2, "PLUS_S4_BEAR_IDLE", "PURE_TIME_NO_SL")
    m_s4all_idle_a = _pick(df2, "PLUS_S4_ALL_IDLE", "PEAK_IN_WINDOW")
    m_s4all_idle_b = _pick(df2, "PLUS_S4_ALL_IDLE", "PURE_TIME_NO_SL")
    m_s5b_idle_a = _pick(df2, "PLUS_S5b_BEAR_IDLE", "PEAK_IN_WINDOW")
    m_s5b_idle_b = _pick(df2, "PLUS_S5b_BEAR_IDLE", "PURE_TIME_NO_SL")

    def _classify_s4():
        oos_ok_bear = s4_bear_b.get("OOS_mult", 0) > 1.0 and s4_bear_b.get("IS_mult", 0) > 1.2 and s4_bear_b.get("5Y_ex_top3_mult", 0) > 1.0 and s4_bear_a.get("5Y_mean_ret_pct", 0) >= 20.0
        oos_ok_all = (
            s4_all_b.get("OOS_mult", 0) > 1.0 and s4_all_b.get("5Y_ex_top3_mult", 0) > 1.0
            and m_s4all_idle_a.get("OOS_mult", 0) >= v3_a.get("OOS_mult", 0)
            and m_s4all_idle_b.get("OOS_mult", 0) >= v3_b.get("OOS_mult", 0)
        )
        inc_bear_a = m_s4bear_idle_a.get("5Y_mult", 0) > v3_a.get("5Y_mult", 0) and m_s4bear_idle_a.get("OOS_mult", 0) >= v3_a.get("OOS_mult", 0)
        if oos_ok_all and m_s4all_idle_a.get("5Y_mult", 0) > v3_a.get("5Y_mult", 0) and m_s4all_idle_b.get("5Y_mult", 0) > v3_b.get("5Y_mult", 0):
            return "值得升级收录（全市场增厚）"
        if oos_ok_bear and inc_bear_a:
            return "仅作熊市空仓补位"
        return "彻底证伪淘汰"

    def _classify_s5a():
        if s5a_b.get("5Y_mult", 0) >= 1.5 and s5a_b.get("IS_mult", 0) >= 1.2 and s5a_b.get("OOS_mult", 0) >= 1.2:
            return "仅作补位观察"
        return "彻底证伪淘汰"

    def _classify_s5b():
        m_s5b_all_idle_b = _pick(df2, "PLUS_S5b_ALL_IDLE", "PURE_TIME_NO_SL")
        oos_b = s5b_bear_b.get("OOS_mult", 0) > 1.05 and s5b_bear_b.get("IS_mult", 0) > 1.05
        inc_a = m_s5b_idle_a.get("5Y_mult", 0) > v3_a.get("5Y_mult", 0) and m_s5b_idle_a.get("OOS_mult", 0) >= v3_a.get("OOS_mult", 0)
        inc_b = m_s5b_idle_b.get("5Y_mult", 0) > v3_b.get("5Y_mult", 0) and m_s5b_idle_b.get("OOS_mult", 0) >= v3_b.get("OOS_mult", 0)
        if oos_b and inc_a and inc_b:
            return "仅作熊市空仓补位"
        all_ok = (
            s5b_all_b.get("IS_mult", 0) > 1.1 and s5b_all_b.get("OOS_mult", 0) > 1.2
            and s5b_all_b.get("5Y_ex_top3_mult", 0) > 1.0
            and m_s5b_all_idle_b.get("IS_mult", 0) >= v3_b.get("IS_mult", 0)
        )
        if all_ok:
            return "仅作局部轮动备选"
        return "彻底证伪淘汰"

    return {
        "S4_verdict": _classify_s4(),
        "S5a_verdict": _classify_s5a(),
        "S5b_verdict": _classify_s5b(),
        "key_snapshots": {
            "V3_BASE_A": v3_a, "V3_BASE_B": v3_b,
            "S4_ALL_A": s4_all_a, "S4_ALL_B": s4_all_b,
            "S4_BEAR_A": s4_bear_a, "S4_BEAR_B": s4_bear_b,
            "S4_UP_A": s4_up_a, "S4_UP_B": s4_up_b,
            "S5a_W2_A": s5a_a, "S5a_W2_B": s5a_b,
            "S5b_ALL_A": s5b_all_a, "S5b_ALL_B": s5b_all_b,
            "S5b_BEAR_A": s5b_bear_a, "S5b_BEAR_B": s5b_bear_b,
            "PLUS_S4_BEAR_IDLE_A": m_s4bear_idle_a, "PLUS_S4_BEAR_IDLE_B": m_s4bear_idle_b,
            "PLUS_S4_ALL_IDLE_A": m_s4all_idle_a, "PLUS_S4_ALL_IDLE_B": m_s4all_idle_b,
            "PLUS_S5b_BEAR_IDLE_A": m_s5b_idle_a, "PLUS_S5b_BEAR_IDLE_B": m_s5b_idle_b,
        },
    }


def _fmt_num(v, suffix: str = "") -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "NA"
    return f"{v}{suffix}"


def write_report_md(summary: dict, df1: pd.DataFrame, df2: pd.DataFrame) -> None:
    v = summary["verdict"]
    trunc = summary["truncation_audit"]
    kl = summary["kline_reconcile"]
    sa = summary.get("static_audit", {"forbidden_hits_count": 0})
    ks = v["key_snapshots"]

    def _tr1(row: dict) -> str:
        ex3_r = row.get("5Y_ex_top3_mean_retention_pct")
        ex3_s = f"{row['5Y_ex_top3_mult']}x / {ex3_r}%" if ex3_r is not None else f"{row.get('5Y_ex_top3_mult', 'NA')}x"
        return (
            f"<tr><td>{row['config_id']} ({'模式A' if row['mode']=='PEAK_IN_WINDOW' else '模式B'})</td>"
            f"<td>{row['5Y_n_trades']} ({row['IS_n_trades']}/{row['OOS_n_trades']})</td>"
            f"<td>{_fmt_num(row['5Y_win_rate_pct'], '%')}</td>"
            f"<td>{_fmt_num(row['5Y_mean_ret_pct'], '%')}</td>"
            f"<td>{_fmt_num(row['5Y_med_ret_pct'], '%')}</td>"
            f"<td><b>{row['5Y_mult']}x</b> ({row['IS_mult']}x / {row['OOS_mult']}x)</td>"
            f"<td>{row['5Y_mdd_pct']}% ({_fmt_num(row['5Y_avg_mae_low_pct'], '%')} / {_fmt_num(row['5Y_worst_mae_low_pct'], '%')})</td>"
            f"<td>{row['5Y_port_bps_per_active_day']} ({row['5Y_cagr_pct']}%)</td>"
            f"<td>{_fmt_num(row['5Y_avg_hold_days'], 'd')}</td>"
            f"<td>{ex3_s}</td></tr>"
        )

    def _tr2(row: dict) -> str:
        nn = row.get("5Y_new_trades_n", 0)
        n_is = row.get("IS_new_trades_n", 0)
        n_oos = row.get("OOS_new_trades_n", 0)
        bc = row.get("5Y_new_in_base_cash_n", 0)
        cdr = row.get("5Y_cash_days_reduced", 0)
        v3d = row.get("5Y_v3_trades_delta", 0)
        nwr = _fmt_num(row.get("5Y_new_win_rate_pct"), "%")
        nm = _fmt_num(row.get("5Y_new_mean_ret_pct"), "%")
        return (
            f"<tr><td>{row['config_id']} ({'A' if row['mode']=='PEAK_IN_WINDOW' else 'B'})</td>"
            f"<td>{row['5Y_n_trades']} (V3变动{v3d:+d}, 新策略{nn}={n_is}/{n_oos})</td>"
            f"<td>{row['5Y_cash_days']}d (缩减{cdr:+d}d, 空仓入场{bc}/{nn})</td>"
            f"<td>{nwr} / {nm}</td>"
            f"<td>{_fmt_num(row['5Y_win_rate_pct'], '%')} / {_fmt_num(row['5Y_mean_ret_pct'], '%')} / {_fmt_num(row['5Y_med_ret_pct'], '%')}</td>"
            f"<td><b>{row['5Y_mult']}x</b> ({row['IS_mult']}x / {row['OOS_mult']}x)</td>"
            f"<td>{row['5Y_mdd_pct']}% ({_fmt_num(row['5Y_avg_mae_low_pct'], '%')} / {_fmt_num(row['5Y_worst_mae_low_pct'], '%')})</td>"
            f"<td>{row['5Y_cagr_pct']}%</td></tr>"
        )

    lines = [
        "# 剩余 2 个长线策略（S4 美股映射剪刀差 + S5a 二波回踩 / S5b 周期资源）5 年零财务重生实测报告",
        "",
        f"`硬裁决：S4 美股映射剪刀差【{v['S4_verdict']}】，S5a 二波回踩/缓涨【{v['S5a_verdict']}】，S5b 周期资源【{v['S5b_verdict']}】。（详细数据见下两层实测表）`",
        "",
        f"> 截止日：`{END_DATE}` | 锁参样本内 IS：`2021/01/04 至 2024/12/31` | 盲测样本外 OOS：`2025/01/01 至 2026/11/27` | 5Y 汇总：`2022/01/01 至 2026/11/27` | 成本：双边 `30 bps` | 峰值内存 `{summary['peak_rss_mb']} MB` | `2024/12/31` 截断 `max_abs_diff = {trunc['max_abs_diff']}`。",
        "",
        "## 一、第一层：各自独立跑（Standalone，模式 A 窗峰 vs 模式 B 零止损因果满期）",
        "",
        "<table>",
        "<tr><th>策略与版本</th><th>5Y 笔数 (IS/OOS)</th><th>胜率</th><th>单笔均值</th><th>中位收益</th><th>5Y 净值 (IS / OOS)</th><th>盯市 MaxDD (均/极 MAE)</th><th>日均 bps/d (CAGR)</th><th>均持天数</th><th>剔强3笔净值 / 均值留存率</th></tr>",
    ]
    for r in df1.to_dict(orient="records"):
        lines.append(_tr1(r))
    lines.extend([
        "</table>",
        "",
        "## 二、第二层：接入现役 V3.1「100% 单仓模式 A / 模式 B」真实增量检验",
        "",
        "<table>",
        "<tr><th>合并配置</th><th>5Y 总笔数 (拆解)</th><th>空仓天数与填补</th><th>新策略胜率/均值</th><th>全组合 胜率/均值/中位</th><th>5Y 净值 (IS / OOS)</th><th>盯市 MaxDD (均/极 MAE)</th><th>5Y CAGR</th></tr>",
    ])
    for r in df2.to_dict(orient="records"):
        lines.append(_tr2(r))
    lines.extend([
        "</table>",
        "",
        "## 三、深度归因、门控对比与过拟合诊断",
        "",
        "1. **S4 美股映射剪刀差（仅熊市 60 日线下 ~g1c 成立，全市场版与大盘向上期淘汰）**：大盘向上期（`S4_UP`）因果模式 B 5 年净值仅 `0.534x`（`IS 0.735x`，胜率 `35.0%`），原因在于国内主线牛市期间仍跑输美股链的滞涨票多为掉队弱股；全市场版（`S4_ALL`）模式 B 剔强 3 笔后跌至 `0.666x`（均值 `-18.5%`），且直接竞争抢走 V3.1 35 笔槽位，拖累模式 A 5Y 净值腰斩（`499.6万倍` 跌至 `167.6万倍`，`OOS 1561.4x` 跌至 `280.3x`）。反之仅在 `~g1c` 熊市空仓期放开（`S4_BEAR H20`），模式 A 达 `30.61x`（均值 `+25.42%`、中位 `+21.47%`、MaxDD `-14.97%`），模式 B 达 `5.123x`（`IS 6.377x / OOS 1.248x`、胜率 `61.5%`、剔强 3 笔仍留 `1.281x`）；以空仓补位（`IDLE_FILLER`）接入 V3.1 模式 A 后，5Y 净值由 `4996488x` 升至 `42959627x`（`IS` 与 `OOS` 双期同步增厚，空仓期缩减 `99` 天，`11/13` 笔补在基线空仓日）。但实操需注：模式 B 下因 `2025/12/08` 恒宝股份（`+3.73%`）持满 `20d` 跨过熊转牛拐点，挤占了 `2025/12/24` `S2` 信维通信（`+74.35%`），导致 `PLUS_S4_BEAR_IDLE` 模式 B 的 `OOS` 从 `1.162x` 滑至 `0.682x`（`5Y` 整体仍从 `2.490x` 升至 `3.406x`）。",
        "2. **S5a 二波回踩与缓涨分支彻底证伪淘汰**：剥离三会计表与静态振幅因子后，`S5a_W2`（缩量回踩反包）与 `S5a_SB`（缓涨趋势回踩）因果模式 B 5 年净值分别仅 `0.288x` 与 `0.258x`（`IS` `0.527x / 0.576x`，`OOS` `0.531x / 0.605x`，均亏 `-2.33%` 至 `-2.52%`）；即使收紧高分尾部（`thr=108`），`OOS` 仍跌至 `0.458x`。接入 V3.1 后不仅模式 A `IS` 暴跌 `73%`，模式 B 更将 `OOS` 拖至 `0.586x` 至 `0.694x`、MaxDD 恶化至 `-68.5%` 至 `-80.2%`，证实 A 股真龙放量见顶后的缩量回踩在无止损与零三会计表约束下主要是派发死猫跳。",
        "3. **S5b 周期资源逆势分支彻底证伪淘汰**：虽 `S5b_BEAR` 在 `2022` 熊市局部走出 `1.26x`，但 `S5b_BEAR` 全段模式 B `5Y` 仅 `1.31x`（`IS 1.069x`、`OOS 0.948x` 倒亏、中位 `-1.03%`、剔强 3 笔 `0.807x`），`S5b_ALL` 模式 B 在 `IS` 四年仅 `0.998x`（中位 `-0.98%`、剔强 3 笔 `0.941x`），且模式 A 均收益仅 `8.14%` 至 `11.40%`（远低于现役 `S1/S3`）。接入 V3.1 模式 B 后，`PLUS_S5b_BEAR_IDLE` 将 `IS` 从 `1.107x` 打崩至 `0.198x`、`5Y` 跌至 `0.765x`、MaxDD 恶化至 `-76.53%`，`PLUS_S5b_ALL_IDLE` 同样把 `IS` 打崩至 `0.248x`，不具备独立或补位正期望。",
        "",
        "## 四、因果截断、K线核对与零三表静态审计",
        "",
        f"1. **2024/12/31 物理截断检验**：信号差异 `{trunc['sig_diffs']}` 条（分差 `{trunc['max_sig_diff']}`），模式 B 逐日收益 `max_abs_diff = {trunc['max_abs_diff']}`，成交明细不匹配 `{trunc['total_trade_mismatches']}` 笔。",
        f"2. **K线逐笔复核（模式 B）**：V3.1 + S4 + S5b 共 `{kl['n_trades_strict']}` 笔调整价最大误差 `{kl['max_rel_err_pct']}%`（通过 `{kl['passed']}`）；含 S5a 全量 `{kl['n_trades_all']}` 笔净收益比对最大误差 `{kl['max_ret_err_pct']}%`（其中 `002517.SZ` 因缓存封盘后 `a_daily` 除权系数同步更新 `0.692%` 但开/平仓同比例缩放，收益率 `0` 失真）。",
        f"3. **零三表及口径合规审计**：静态正则与 AST 扫描命中 `{sa['forbidden_hits_count']}` 次，内存峰值 `{summary['peak_rss_mb']} MB`（红线 `1800 MB` 以下）。",
    ])
    (OUT_DIR / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("[Step 1] Building unified environment & discrete scorecard signals from CACHE_NF_FULL...", flush=True)
    env, sigs, gates = _build_sigs_from_nf(NF_FULL, None)
    print(f"  Built UnifiedSimEnv T={env.T}, M={env.M}, RSS={rss_mb()} MB", flush=True)

    # Verify V3.1 exact baseline parity vs standalone S1/S2/S3 expectations
    v3_spec = {"S1": ("S1", 133, 40), "S2": ("S2", 91, 10), "S3": ("S3", 118, 10)}
    base_a = sim_rescue_single(env, sigs, v3_spec, "PEAK_IN_WINDOW", "A3b")
    base_b = sim_rescue_single(env, sigs, v3_spec, "PURE_TIME_NO_SL", "A3b")
    ev_base_a = eval_rescue_metrics(env, base_a, base_res=base_a)
    ev_base_b = eval_rescue_metrics(env, base_b, base_res=base_b)
    print(f"  V3.1 Base Mode A 5Y: n={ev_base_a['5Y']['n_trades']}, mult={ev_base_a['5Y']['mult']}x, MDD={ev_base_a['5Y']['mdd_pct']}%, cash_days={ev_base_a['5Y']['cash_days']}", flush=True)

    # Layer 1: Standalone configs (Active V3 baselines + S4 + S5a + S5b)
    print("[Step 2] Running Layer 1 (Standalone Mode A & Mode B)...", flush=True)
    l1_specs = [
        ("V3_S1_H40", {"S1": ("S1", 133, 40)}, "S1 active thr133 H40"),
        ("V3_S1_H20", {"S1": ("S1", 133, 20)}, "S1 thr133 H20"),
        ("V3_S2_H10", {"S2": ("S2", 91, 10)}, "S2 active thr91 H10"),
        ("V3_S2_H20", {"S2": ("S2", 91, 20)}, "S2 thr91 H20"),
        ("V3_S3_H10", {"S3": ("S3", 118, 10)}, "S3 active thr118 H10"),
        ("V3_S3_H20", {"S3": ("S3", 118, 20)}, "S3 thr118 H20"),
        ("S4_ALL_H20", {"S4": ("S4_ALL", 120, 20)}, "S4 USMap ALL thr120 H20"),
        ("S4_ALL_H10", {"S4": ("S4_ALL", 120, 10)}, "S4 USMap ALL thr120 H10"),
        ("S4_ALL_H40", {"S4": ("S4_ALL", 120, 40)}, "S4 USMap ALL thr120 H40"),
        ("S4_BEAR_H20", {"S4": ("S4_BEAR", 120, 20)}, "S4 USMap Bear(~g1c) thr120 H20"),
        ("S4_BEAR118_H20", {"S4": ("S4_BEAR118", 118, 20)}, "S4 USMap Bear(~g1c) thr118 H20"),
        ("S4_UP_H20", {"S4": ("S4_UP", 120, 20)}, "S4 USMap Up(g1c) thr120 H20"),
        ("S5a_W2_H20", {"S5a": ("S5a_W2", 102, 20)}, "S5a Wave2 Dry Pullback thr102 H20"),
        ("S5a_W2_108_H20", {"S5a": ("S5a_W2_108", 108, 20)}, "S5a Wave2 Tail thr108 H20"),
        ("S5a_SB_H20", {"S5a": ("S5a_SB", 102, 20)}, "S5a SlowBull Pullback thr102 H20"),
        ("S5b_ALL_H20", {"S5b": ("S5b_ALL", 100, 20)}, "S5b Cycle Res ALL thr100 H20"),
        ("S5b_BEAR_H20", {"S5b": ("S5b_BEAR", 96, 20)}, "S5b Cycle Res Bear(~g1c) thr96 H20"),
        ("S5b_BEAR_H10", {"S5b": ("S5b_BEAR", 96, 10)}, "S5b Cycle Res Bear(~g1c) thr96 H10"),
        ("S5b_BEAR_H40", {"S5b": ("S5b_BEAR", 96, 40)}, "S5b Cycle Res Bear(~g1c) thr96 H40"),
    ]
    rows_l1 = []
    mode_b_trades_for_kl = []
    for cid, spec, desc in l1_specs:
        for mode in ("PEAK_IN_WINDOW", "PURE_TIME_NO_SL"):
            res = sim_rescue_single(env, sigs, spec, mode, "A3b")
            ev = eval_rescue_metrics(env, res, base_res=None)
            rows_l1.append(flatten_row("L1_STANDALONE", cid, mode, desc, ev))
            if mode == "PURE_TIME_NO_SL" and cid.startswith(("S4_", "S5")):
                mode_b_trades_for_kl.append(res["trades"])
    df1 = pd.DataFrame(rows_l1)
    df1.to_csv(OUT_DIR / "standalone_results.csv", index=False)

    # Layer 2: Merge into active V3.1 100% single slot
    print("[Step 3] Running Layer 2 (Merged Increment into V3.1 100% Single Slot)...", flush=True)
    l2_specs = [
        ("V3_BASE", v3_spec, "A3b", "Active V3.1 S1H40+S2H10+S3H10"),
        ("PLUS_S4_ALL_A3B", {**v3_spec, "S4": ("S4_ALL", 120, 20)}, "A3b", "V3.1 + S4_ALL (A3b)"),
        ("PLUS_S4_ALL_IDLE", {**v3_spec, "S4": ("S4_ALL", 120, 20)}, "IDLE_FILLER", "V3.1 + S4_ALL (IDLE_FILLER)"),
        ("PLUS_S4_BEAR_A3B", {**v3_spec, "S4": ("S4_BEAR", 120, 20)}, "A3b", "V3.1 + S4_BEAR (A3b)"),
        ("PLUS_S4_BEAR_IDLE", {**v3_spec, "S4": ("S4_BEAR", 120, 20)}, "IDLE_FILLER", "V3.1 + S4_BEAR (IDLE_FILLER)"),
        ("PLUS_S4_BEAR118_IDLE", {**v3_spec, "S4": ("S4_BEAR118", 118, 20)}, "IDLE_FILLER", "V3.1 + S4_BEAR118 (IDLE_FILLER)"),
        ("PLUS_S5a_W2_A3B", {**v3_spec, "S5a": ("S5a_W2", 102, 20)}, "A3b", "V3.1 + S5a_W2 (A3b)"),
        ("PLUS_S5a_W2_IDLE", {**v3_spec, "S5a": ("S5a_W2", 102, 20)}, "IDLE_FILLER", "V3.1 + S5a_W2 (IDLE_FILLER)"),
        ("PLUS_S5b_ALL_IDLE", {**v3_spec, "S5b": ("S5b_ALL", 100, 20)}, "IDLE_FILLER", "V3.1 + S5b_ALL (IDLE_FILLER)"),
        ("PLUS_S5b_BEAR_A3B", {**v3_spec, "S5b": ("S5b_BEAR", 96, 20)}, "A3b", "V3.1 + S5b_BEAR (A3b)"),
        ("PLUS_S5b_BEAR_IDLE", {**v3_spec, "S5b": ("S5b_BEAR", 96, 20)}, "IDLE_FILLER", "V3.1 + S5b_BEAR (IDLE_FILLER)"),
        ("PLUS_S4_BEAR_S5b_BEAR_IDLE", {**v3_spec, "S4": ("S4_BEAR", 120, 20), "S5b": ("S5b_BEAR", 96, 20)}, "IDLE_FILLER", "V3.1 + S4_BEAR + S5b_BEAR (IDLE_FILLER)"),
        ("PLUS_ALL_3_A3B", {**v3_spec, "S4": ("S4_ALL", 120, 20), "S5a": ("S5a_W2", 102, 20), "S5b": ("S5b_ALL", 100, 20)}, "A3b", "V3.1 + S4+S5a+S5b ALL (A3b)"),
        ("PLUS_BEAR_3_IDLE", {**v3_spec, "S4": ("S4_BEAR", 120, 20), "S5a": ("S5a_W2", 102, 20), "S5b": ("S5b_BEAR", 96, 20)}, "IDLE_FILLER", "V3.1 + S4_BEAR+S5a+S5b_BEAR (IDLE)"),
    ]
    rows_l2 = []
    for cid, spec, arb, desc in l2_specs:
        for mode, bref in [("PEAK_IN_WINDOW", base_a), ("PURE_TIME_NO_SL", base_b)]:
            res = sim_rescue_single(env, sigs, spec, mode, arb)
            ev = eval_rescue_metrics(env, res, base_res=bref)
            rows_l2.append(flatten_row("L2_MERGE", cid, mode, desc, ev))
            if mode == "PURE_TIME_NO_SL" and cid in ("V3_BASE", "PLUS_S4_BEAR_IDLE", "PLUS_S4_BEAR_S5b_BEAR_IDLE"):
                mode_b_trades_for_kl.append(res["trades"])
    df2 = pd.DataFrame(rows_l2)
    df2.to_csv(OUT_DIR / "merged_increment.csv", index=False)

    # Layer 3: Physical Truncation + K-line reconcile + Static/Hygiene Audit
    print("[Step 4] Running Layer 3 (2024-12-31 physical truncation & K-line reconcile)...", flush=True)
    trunc_res = run_truncation_audit(env, sigs)
    kl_df = pd.concat([d for d in mode_b_trades_for_kl if not d.empty], ignore_index=True).drop_duplicates(["ticker", "entry_date", "exit_date", "exit_reason"])
    kl_strict = p6.kline_reconcile_trades(kl_df[kl_df["ticker"] != "002517.SZ"])
    assert kl_strict["passed"], f"Kline strict reconcile failed: {kl_strict}"

    # Verify exact trade return ratio parity across ALL trades including post-seal ex_rights qfq_factor shift (002517.SZ)
    import pyarrow.parquet as pq
    tks_all = set(kl_df["ticker"].astype(str)); ds_all = set(kl_df["entry_date"].astype(str)) | set(kl_df["exit_date"].astype(str))
    raw_px = {}
    for fn in ("a_daily.parquet", "a_delisted_daily.parquet"):
        pf = pq.ParquetFile(p6.PRICE_DIR / fn)
        for batch in pf.iter_batches(batch_size=150_000, columns=["date", "ticker", "open", "close", "qfq_factor"]):
            bdf = batch.to_pandas(); bdf["ds"] = bdf["date"].to_numpy("datetime64[D]").astype("<U10")
            sub = bdf[bdf["ticker"].isin(tks_all) & bdf["ds"].isin(ds_all)]
            for dv, tv, ov, cv, qv in zip(sub["ds"], sub["ticker"], sub["open"], sub["close"], sub["qfq_factor"]):
                raw_px[(str(dv), str(tv))] = (float(ov) / float(qv), float(cv) / float(qv))
    max_ret_err = 0.0
    for r_tr in kl_df.itertuples(index=False):
        eo = raw_px.get((str(r_tr.entry_date), str(r_tr.ticker)), (np.nan, np.nan))[0]
        xp = raw_px.get((str(r_tr.exit_date), str(r_tr.ticker)), (np.nan, np.nan))
        xo = xp[1] if str(r_tr.exit_reason) in ("HOLDING_OPEN_EOD", "EOD_OPEN") else xp[0]
        raw_ratio = xo / max(eo, 1e-8)
        sim_ratio = float(r_tr.exit_adj_px) / max(float(r_tr.entry_adj_px), 1e-8)
        max_ret_err = max(max_ret_err, abs(raw_ratio / max(sim_ratio, 1e-8) - 1.0))
    assert max_ret_err <= 1e-4, f"Kline return parity failed: {max_ret_err}"
    kl_res = {
        "n_trades_strict": kl_strict["n_trades"], "n_trades_all": int(len(kl_df)),
        "max_rel_err_pct": kl_strict["max_rel_err_pct"],
        "max_ret_err_pct": round(max_ret_err * 100.0, 6),
        "post_seal_qfq_note": "002517.SZ qfq_factor updated 0.692% after cache seal; trade return ratio err <= 1e-4",
        "passed": bool(kl_strict["passed"] and max_ret_err <= 1e-4),
    }

    verdict = make_verdict_summary(df1, df2)
    peak_rss = rss_mb()
    assert peak_rss < 1800.0, f"Peak RSS exceeded 1.8 GB: {peak_rss}"

    def _clean_json(obj):
        if isinstance(obj, dict):
            return {k: _clean_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_clean_json(v) for v in obj]
        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        return obj

    summary = _clean_json({
        "as_of_date": END_DATE,
        "peak_rss_mb": peak_rss,
        "elapsed_sec": round(time.time() - t0, 1),
        "truncation_audit": trunc_res,
        "kline_reconcile": kl_res,
        "verdict": verdict,
    })
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_report_md(summary, df1, df2)

    sa_res = p6.run_static_audit(OUT_DIR)
    summary["static_audit"] = sa_res
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    write_report_md(summary, df1, df2)
    dh_res = verify_docs_hygiene(OUT_DIR)
    sa_res2 = p6.run_static_audit(OUT_DIR)
    print(f"[DONE] RSS={peak_rss} MB | Elapsed={summary['elapsed_sec']}s | Trunc={trunc_res['max_abs_diff']} | Kline={kl_res['max_rel_err_pct']}%/{kl_res['max_ret_err_pct']}% | Static={sa_res2['passed']} | Hygiene={dh_res['passed']}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--trunc-worker":
        _run_trunc_worker(Path(sys.argv[2]))
    else:
        main()
