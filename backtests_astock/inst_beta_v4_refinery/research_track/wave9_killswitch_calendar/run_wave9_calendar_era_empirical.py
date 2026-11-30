#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_wave9_calendar_era_empirical.py
Wave 9 Task 9B — Chief Macro-Calendar & Cross-Era Strategy Director Empirical Engine.

Hard Constraints:
- ZERO akshare, ZERO yfinance.
- Any SQLite read uses ?mode=ro (uri=True).
- Peak RSS < 2.0 GB (target < 900 MB via sampled-day projection + chunked mmap reads).
- STRICT PIT ZERO-LOOKAHEAD:
  * Train ONLY: 2016-01-01 .. 2024-12-31, t + H <= 2024-12-31!
  * True single-quarter _q & rolling TTM from a_three_statements_pit_2015_2026.parquet on NOTICE_DATE <= T.
  * Deduplicated a_earnings_preannounce_pit on PREDICT_FINANCE == '归属于上市公司股东的净利润'.
  * Causal sw_2021_pit_clean date-range join.
  * xueqiu strictly created_time_str <= T 15:00.
  * ZERO D8 sell-side target prices or ratings (broker reports used ONLY for is_first_coverage event count).
- Separate non-tuned 2025-2026 OOS structural check via `--phase oos` (no tuning on OOS!).
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"

import argparse
import gc
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
REFINERY = SIM / "backtests_astock/inst_beta_v4_refinery"
OUT_DIR = REFINERY / "research_track/wave9_killswitch_calendar"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REFINERY / "nonlinear_u_shape_mine"))
from u_common import (  # noqa: E402
    AMT20_FLOOR_YUAN,
    PATCH_DIR,
    SW2014_P4,
    SW_P2,
    V3_PM_DIR,
    W2B_RAW,
    load_grid_context,
    sqlite_ro,
)

S1_W1B_PANEL = REFINERY / "s1_policy_bottom/w1b_policy_llm_and_pm_leaders/w1b_daily_pit_panel_2016_2026.parquet"
STATS_PATH = OUT_DIR / "calendar_era_stats.json"
LOG_PATH = OUT_DIR / "log_task9b_calendar_era.log"
TRAIN_TMP = OUT_DIR / "_tmp_train_stats.json"
OOS_TMP = OUT_DIR / "_tmp_oos_stats.json"


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def log(msg: str, log_fh=None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg} (RSS={rss_mb():.1f} MB)"
    print(line, flush=True)
    if log_fh is not None:
        log_fh.write(line + "\n")
        log_fh.flush()


def season_of_md(md: str) -> str:
    if "03-25" <= md <= "04-30":
        return "S1_APR_GUILLOTINE"
    if "07-01" <= md <= "08-31":
        return "S2_MIDSUMMER_EA"
    if "10-10" <= md <= "11-10":
        return "S3_OCT_SWITCH"
    if md >= "11-15" or md <= "03-20":
        return "S4_VACUUM_SPRING"
    return "INTER_SEASON"


ERAS_TRAIN = [
    ("ERA1_2016_2017_CONSUMER_BLUECHIP", "2016-01-04", "2017-12-29"),
    ("ERA1B_2018_BEAR_STRESS", "2018-01-02", "2018-12-28"),
    ("ERA2_2019_2020_PHARMA_CORE", "2019-01-02", "2020-12-31"),
    ("ERA3_2021_NEWENERGY_CYCLICAL", "2021-01-04", "2021-12-31"),
    ("ERA4_2022_COAL_HIGH_DIV", "2022-01-04", "2022-12-30"),
    ("ERA5_2023_DIV_SOE_AI_WAVE1", "2023-01-03", "2023-12-29"),
    ("ERA6_2024_TECH_POLICY_REV", "2024-01-02", "2024-12-31"),
]

TMT_SW1 = {"电子", "通信", "计算机", "传媒"}
PHARMA_SW1 = {"医药生物"}
CONS_SW1 = {"食品饮料", "家用电器", "美容护理", "社会服务", "商贸零售", "轻工制造", "纺织服饰"}
CYC_RES_SW1 = {"煤炭", "石油石化", "有色金属", "钢铁", "基础化工", "建筑材料"}
FIN_DIV_SW1 = {"银行", "非银金融", "公用事业", "交通运输"}


def load_sampled_market_base(ctx: dict, sampled_ev: np.ndarray) -> dict:
    """
    Ultra-low-RSS (<400 MB) chunked loader that extracts market tape, valuation,
    causal flags, and strictly truncated forward returns ONLY at `sampled_ev` rows!
    """
    S = len(sampled_ev)
    N = ctx["N"]
    i16, T_all, T_ev = ctx["i16"], ctx["T_all"], ctx["T_ev"]
    ck = ctx["col_keep"]
    r1 = ctx["t_end"]
    bt = ctx["bt"]
    dates_ev = ctx["dates_ev"]
    samp_all = i16 + sampled_ev

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    cl_mm = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    ao_mm = np.load(W2B_RAW / "adj_open.npy", mmap_mode="r")
    st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")
    a20_mm = np.load(W2B_RAW / "amt20.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    buy_mm = np.load(W2B_RAW / "buyable_T1.npy", mmap_mode="r")
    r20_mm = np.load(W2B_RAW / "ret_20d.npy", mmap_mode="r")
    pe_mm = np.load(W2B_RAW / "peTTM_pit.npy", mmap_mode="r")
    pb_mm = np.load(W2B_RAW / "pbMRQ.npy", mmap_mode="r")
    ps_mm = np.load(W2B_RAW / "psTTM.npy", mmap_mode="r")
    tmv_mm = np.load(W2B_RAW / "total_mv_yi.npy", mmap_mode="r")

    ibse = int(np.searchsorted(dates_ev, "2021-11-15"))
    bse_ok_s = np.ones((S, N), dtype=bool)
    bse_ok_s[sampled_ev < ibse][:, bt == 2] = False

    ht_s = np.empty((S, N), dtype=bool)
    univ_s = np.empty((S, N), dtype=bool)
    trad_s = np.empty((S, N), dtype=bool)
    above_ma20_s = np.empty((S, N), dtype=bool)
    ret_20d_s = np.empty((S, N), dtype=np.float32)
    ret_60d_s = np.full((S, N), np.nan, dtype=np.float32)
    amt_surge_s = np.full((S, N), np.nan, dtype=np.float32)
    pe_s = np.empty((S, N), dtype=np.float32)
    pb_s = np.empty((S, N), dtype=np.float32)
    ps_s = np.empty((S, N), dtype=np.float32)
    tmv_s = np.empty((S, N), dtype=np.float32)
    fwd = {H: np.full((S, N), np.nan, dtype=np.float32) for H in (10, 20, 40, 60)}

    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        cols = ck[c0:c1]

        sub_ht = np.array(ht_mm[:r1, cols], dtype=bool)
        sub_cl = np.array(cl_mm[:r1, cols], dtype=np.float32)
        sub_qf = np.array(qf_mm[:r1, cols], dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore"):
            sub_ac = np.where(sub_ht & np.isfinite(sub_qf) & (sub_qf > 0), sub_cl / sub_qf, np.nan).astype(np.float32)
        for t in range(1, T_all):
            mn = np.isnan(sub_ac[t])
            if mn.any():
                sub_ac[t, mn] = sub_ac[t - 1, mn]

        ht_sub = sub_ht[samp_all]
        st_sub = np.array(st_mm[samp_all][:, cols], dtype=bool)
        dl_sub = np.array(dl_mm[samp_all][:, cols], dtype=np.float32)
        cl_sub = sub_cl[samp_all]
        a20_sub = np.array(a20_mm[samp_all][:, cols], dtype=np.float32)
        buy_sub = np.array(buy_mm[samp_all][:, cols], dtype=bool)

        m_tr = ht_sub & (~st_sub) & (dl_sub >= 60.0) & (cl_sub >= 1.2) & bse_ok_s[:, c0:c1]
        m_liq = m_tr & np.isfinite(a20_sub) & (a20_sub >= AMT20_FLOOR_YUAN)
        ht_s[:, c0:c1] = ht_sub
        trad_s[:, c0:c1] = m_liq
        univ_s[:, c0:c1] = m_liq & buy_sub

        # 60d causal return & MA20
        ac_s = sub_ac[samp_all]
        ac_p60 = sub_ac[samp_all - 60]
        with np.errstate(divide="ignore", invalid="ignore"):
            ret_60d_s[:, c0:c1] = np.where(ht_sub & (ac_p60 > 0), ac_s / ac_p60 - 1.0, np.nan).astype(np.float32)

        for si, ta in enumerate(samp_all):
            w20 = sub_ac[max(0, ta - 19) : ta + 1]
            cnt20 = np.isfinite(w20).sum(axis=0)
            m20 = np.where(cnt20 >= 10, np.nanmean(w20, axis=0), np.nan)
            above_ma20_s[si, c0:c1] = ht_sub[si] & np.isfinite(m20) & (ac_s[si] > m20)

        sub_amt = np.array(amt_mm[:r1, cols], dtype=np.float32)
        for si, ta in enumerate(samp_all):
            w60 = sub_amt[max(0, ta - 59) : ta + 1]
            cnt60 = np.isfinite(w60).sum(axis=0)
            a60 = np.where(cnt60 >= 20, np.nanmean(w60, axis=0), np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                amt_surge_s[si, c0:c1] = np.where(ht_sub[si] & (a60 > 1e5), a20_sub[si] / np.maximum(a60, 1e5), np.nan).astype(np.float32)

        # Forward returns T+1 open -> T+H+1 close strictly <= T_all - 1 (i.e. <= cutoff!)
        sub_ao = np.array(ao_mm[:r1, cols], dtype=np.float32)
        for H in (10, 20, 40, 60):
            valid_s = (samp_all + H + 1) < T_all
            if valid_s.any():
                idx_s = np.flatnonzero(valid_s)
                ta_v = samp_all[idx_s]
                entry = sub_ao[ta_v + 1]
                exit_ = sub_ac[ta_v + H + 1]
                ok = buy_sub[idx_s] & np.isfinite(entry) & (entry > 0) & np.isfinite(exit_) & (exit_ > 0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    fwd[H][idx_s, c0:c1] = np.where(ok, exit_ / entry - 1.0, np.nan).astype(np.float32)

        ret_20d_s[:, c0:c1] = np.array(r20_mm[samp_all][:, cols], dtype=np.float32)
        pe_s[:, c0:c1] = np.array(pe_mm[samp_all][:, cols], dtype=np.float32)
        pb_s[:, c0:c1] = np.array(pb_mm[samp_all][:, cols], dtype=np.float32)
        ps_s[:, c0:c1] = np.array(ps_mm[samp_all][:, cols], dtype=np.float32)
        tmv_s[:, c0:c1] = np.array(tmv_mm[samp_all][:, cols], dtype=np.float32)

        del sub_ht, sub_cl, sub_qf, sub_ac, sub_amt, sub_ao

    del ht_mm, cl_mm, qf_mm, ao_mm, st_mm, dl_mm, a20_mm, amt_mm, buy_mm, r20_mm, pe_mm, pb_mm, ps_mm, tmv_mm, bse_ok_s
    gc.collect()
    return {
        "ht_s": ht_s, "trad_s": trad_s, "univ_s": univ_s, "above_ma20_s": above_ma20_s,
        "ret_20d_s": ret_20d_s, "ret_60d_s": ret_60d_s, "amt_surge_s": amt_surge_s,
        "pe_s": pe_s, "pb_s": pb_s, "ps_s": ps_s, "tmv_s": tmv_s, "fwd": fwd,
    }


def build_sw12_sampled(ctx: dict, sampled_ev: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Causal sw_2021_pit_clean date-range join projected directly onto `sampled_ev`."""
    dates_ev, cutoff, N = ctx["dates_ev"], ctx["cutoff"], ctx["N"]
    S = len(sampled_ev)
    dates_s = dates_ev[sampled_ev]
    c6_j = ctx["c6_to_j"]
    with open(W2B_RAW / "sw_vocab.json", encoding="utf-8") as f:
        vocab_raw = json.load(f)
    l1n, l2n = vocab_raw["sw1"], vocab_raw["sw2"]
    m1 = {k: i for i, k in enumerate(l1n)}
    m2 = {k: i for i, k in enumerate(l2n)}
    unk1, unk2 = vocab_raw["unk1"], vocab_raw["unk2"]

    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw = sw[sw["start_date"].astype(str).str.slice(0, 10) <= cutoff].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1, s2, icl = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1[i]) or not s1[i]:
            ic = icl[i]
            a, b = SW2014_P4.get(ic[:4], (SW_P2.get(ic[:2], "未知"), SW_P2.get(ic[:2], "未知")))
            s1[i], s2[i] = a, b
    sw["sw1"], sw["sw2"] = s1, s2
    sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)

    sw1 = np.full((S, N), unk1, dtype=np.int16)
    sw2 = np.full((S, N), unk2, dtype=np.int16)
    for c6, g in sw.groupby("c6", sort=False):
        j = c6_j.get(c6)
        if j is None:
            continue
        for r in g.itertuples(index=False):
            pos = int(np.searchsorted(dates_s, str(r.start_date)[:10], side="left"))
            if pos < S:
                sw1[pos:, j] = m1.get(r.sw1, unk1)
                sw2[pos:, j] = m2.get(r.sw2, unk2)
    del sw
    gc.collect()
    return sw1, sw2, {"sw1": l1n, "sw2": l2n, "unk1": unk1, "unk2": unk2}


def project_intervals_to_sampled(
    samp_all: np.ndarray, c_arr: np.ndarray, lo_arr: np.ndarray, hi_arr: np.ndarray, vals: np.ndarray, N: int, ht_s: np.ndarray
) -> np.ndarray:
    """Project (lo_all, hi_all, val) directly onto S sampled rows! Uses ~10 MB instead of ~50 MB."""
    S = len(samp_all)
    mat = np.full((S, N), np.nan, dtype=np.float32)
    s_lo = np.searchsorted(samp_all, lo_arr, side="left")
    s_hi = np.searchsorted(samp_all, hi_arr, side="left")
    for k in range(len(c_arr)):
        a, b, v = int(s_lo[k]), int(s_hi[k]), vals[k]
        if a < b and np.isfinite(v):
            mat[a:b, int(c_arr[k])] = v
    return np.where(ht_s, mat, np.nan).astype(np.float32)


def build_three_stmt_sampled(ctx: dict, samp_all: np.ndarray, ht_s: np.ndarray, pe_s: np.ndarray, tmv_s: np.ndarray) -> dict[str, np.ndarray]:
    cutoff, dates_all, T_all, N = ctx["cutoff"], ctx["dates_all"], ctx["T_all"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    cols = [
        "code", "report_date", "NOTICE_DATE", "ORG_TYPE", "TOTAL_PARENT_EQUITY",
        "ACCOUNTS_RECE", "INVENTORY", "contract_liab_eff", "TOTAL_OPERATE_INCOME", "OPERATE_INCOME",
        "OPERATE_COST", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET",
        "rev_yoy", "np_yoy", "contract_liab_qoq",
    ]
    df = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=cols)
    df["ntc"] = df["NOTICE_DATE"].astype(str).str.slice(0, 10)
    df = df[df["ntc"] <= cutoff].copy()
    df["avail_idx"] = np.searchsorted(dates_all, df["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    df["cj"] = df["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    df = df[(df["avail_idx"] < T_all) & (df["cj"] >= 0)].copy()
    df["yr"] = df["report_date"].astype(str).str.slice(0, 4).astype(np.int32)
    df["qm"] = df["report_date"].astype(str).str.slice(5, 7).astype(np.int32) // 3
    df = df.sort_values(["cj", "avail_idx", "report_date"]).drop_duplicates(["cj", "avail_idx"], keep="last").reset_index(drop=True)

    n = len(df)
    metrics = [
        "gm_chg_qoq", "rev_yoy_q", "rev_accel_qoq",
        "dnp_yoy_q", "dnp_accel_qoq", "roe_ttm", "ocf_to_ni_ttm",
        "fcf_ttm_yuan", "capex_to_rev_ttm",
        "cl_qoq", "inv_rev_scissors", "ar_rev_diff", "deduct_ratio",
    ]
    res = {k: np.full(n, np.nan, dtype=np.float32) for k in metrics}

    def _pct(cur, prv, floor=1e5, lo=-0.95, hi=5.0):
        return float(np.clip((cur - prv) / prv, lo, hi)) if (np.isfinite(cur) and np.isfinite(prv) and prv > floor) else np.nan

    def _sgn(cur, prv, floor=1e6, lo=-3.0, hi=6.0):
        return float(np.clip((cur - prv) / abs(prv), lo, hi)) if (np.isfinite(cur) and np.isfinite(prv) and abs(prv) > floor) else np.nan

    rev_ytd = df["OPERATE_INCOME"].where(df["OPERATE_INCOME"] > 0, df["TOTAL_OPERATE_INCOME"]).to_numpy(np.float64)
    cogs_ytd = df["OPERATE_COST"].to_numpy(np.float64)
    np_ytd = df["PARENT_NETPROFIT"].to_numpy(np.float64)
    dnp_ytd = df["DEDUCT_PARENT_NETPROFIT"].to_numpy(np.float64)
    ocf_ytd = df["NETCASH_OPERATE"].to_numpy(np.float64)
    cap_ytd = df["CONSTRUCT_LONG_ASSET"].to_numpy(np.float64)
    cl_bs = df["contract_liab_eff"].to_numpy(np.float64)
    inv_bs = df["INVENTORY"].to_numpy(np.float64)
    ar_bs = df["ACCOUNTS_RECE"].to_numpy(np.float64)
    eq_bs = df["TOTAL_PARENT_EQUITY"].to_numpy(np.float64)
    pre_ry, pre_ny, pre_clq = df["rev_yoy"].to_numpy(np.float64), df["np_yoy"].to_numpy(np.float64), df["contract_liab_qoq"].to_numpy(np.float64)
    c_arr, yrs, qms, orgs = df["cj"].to_numpy(np.int32), df["yr"].to_numpy(), df["qm"].to_numpy(), df["ORG_TYPE"].to_numpy()
    a_arr = df["avail_idx"].to_numpy(np.int32)
    del df
    gc.collect()

    prev_c = -1
    h_ytd, h_q, h_m = {}, {}, {}
    for i in range(n):
        c = int(c_arr[i])
        if c != prev_c:
            prev_c = c; h_ytd.clear(); h_q.clear(); h_m.clear()
        yr, qm = int(yrs[i]), int(qms[i])
        is_gen = (orgs[i] == "通用")
        ytd = (rev_ytd[i], cogs_ytd[i], np_ytd[i], dnp_ytd[i], ocf_ytd[i], cap_ytd[i])
        h_ytd[(yr, qm)] = ytd

        def _fq(k):
            if qm == 1:
                return ytd[k]
            p = h_ytd.get((yr, qm - 1))
            return (ytd[k] - p[k]) if (p is not None and np.isfinite(ytd[k]) and np.isfinite(p[k])) else np.nan

        def _ft(k):
            if qm == 4:
                return ytd[k]
            fy, sq = h_ytd.get((yr - 1, 4)), h_ytd.get((yr - 1, qm))
            if fy is not None and sq is not None and np.isfinite(ytd[k]) and np.isfinite(fy[k]) and np.isfinite(sq[k]):
                return ytd[k] + fy[k] - sq[k]
            return ytd[k] * (4.0 / qm) if np.isfinite(ytd[k]) else np.nan

        rq, cgq, _, dnpq, _, _ = [_fq(k) for k in range(6)]
        rt, _, npt, dnpt, ocft, capt = [_ft(k) for k in range(6)]
        pq = (yr - 1, 4) if qm == 1 else (yr, qm - 1)
        p1 = h_m.get(pq, {})
        hq1, hq4 = h_q.get(pq), h_q.get((yr - 1, qm))

        gm_q = float(np.clip((rq - cgq) / rq, -0.5, 0.99)) if (is_gen and np.isfinite(rq) and rq > 1e5 and np.isfinite(cgq)) else np.nan
        ryq = _pct(rq, hq4[0]) if hq4 is not None else np.nan
        if np.isnan(ryq) and np.isfinite(pre_ry[i]):
            ryq = float(np.clip(pre_ry[i], -0.95, 5.0))
        dnyq = _sgn(dnpq, hq4[1]) if hq4 is not None else np.nan
        if np.isnan(dnyq) and np.isfinite(pre_ny[i]):
            dnyq = float(np.clip(pre_ny[i], -3.0, 6.0))
        h_q[(yr, qm)] = (rq, dnpq, cl_bs[i], inv_bs[i], ar_bs[i], eq_bs[i])

        if is_gen:
            clq = _pct(cl_bs[i], hq1[2], 1e4, -0.95, 8.0) if hq1 else (float(np.clip(pre_clq[i], -0.95, 8.0)) if np.isfinite(pre_clq[i]) else np.nan)
            invy = _pct(inv_bs[i], hq4[3], 1e4, -0.95, 8.0) if hq4 else np.nan
            ary = _pct(ar_bs[i], hq4[4], 1e4, -0.95, 6.0) if hq4 else np.nan
            cap_rt = float(np.clip(capt / rt, 0.0, 2.0)) if (np.isfinite(capt) and np.isfinite(rt) and rt > 1e5) else np.nan
        else:
            clq = invy = ary = cap_rt = np.nan

        ocf_ni = float(np.clip(ocft / npt, -5.0, 10.0)) if (np.isfinite(ocft) and np.isfinite(npt) and npt > 1e5) else np.nan
        fcf_y = (ocft - capt) if (np.isfinite(ocft) and np.isfinite(capt)) else np.nan
        ded_r = float(np.clip(dnpt / npt, -1.0, 2.0)) if (np.isfinite(dnpt) and np.isfinite(npt) and abs(npt) > 1e5) else np.nan
        avg_eq = (0.5 * (eq_bs[i] + hq4[5])) if (hq4 and np.isfinite(eq_bs[i]) and np.isfinite(hq4[5])) else eq_bs[i]
        roe_t = float(np.clip(npt / avg_eq, -1.0, 1.5)) if (np.isfinite(npt) and np.isfinite(avg_eq) and avg_eq > 1e5) else np.nan

        res["gm_chg_qoq"][i] = (gm_q - p1["gm"]) if (np.isfinite(gm_q) and np.isfinite(p1.get("gm", np.nan))) else np.nan
        res["rev_yoy_q"][i] = ryq
        res["rev_accel_qoq"][i] = (ryq - p1["ryq"]) if (np.isfinite(ryq) and np.isfinite(p1.get("ryq", np.nan))) else np.nan
        res["dnp_yoy_q"][i] = dnyq
        res["dnp_accel_qoq"][i] = (dnyq - p1["dnyq"]) if (np.isfinite(dnyq) and np.isfinite(p1.get("dnyq", np.nan))) else np.nan
        res["roe_ttm"][i] = roe_t
        res["ocf_to_ni_ttm"][i] = ocf_ni
        res["fcf_ttm_yuan"][i] = fcf_y
        res["capex_to_rev_ttm"][i] = cap_rt
        res["cl_qoq"][i] = clq
        res["inv_rev_scissors"][i] = (invy - ryq) if (np.isfinite(invy) and np.isfinite(ryq)) else np.nan
        res["ar_rev_diff"][i] = (ary - ryq) if (np.isfinite(ary) and np.isfinite(ryq)) else np.nan
        res["deduct_ratio"][i] = ded_r
        h_m[(yr, qm)] = {"gm": gm_q, "ryq": ryq, "dnyq": dnyq}

    del rev_ytd, cogs_ytd, np_ytd, dnp_ytd, ocf_ytd, cap_ytd, cl_bs, inv_bs, ar_bs, eq_bs
    gc.collect()

    nxt_same = np.where(c_arr[:-1] == c_arr[1:], a_arr[1:], T_all)
    hi_arr = np.minimum(np.concatenate([nxt_same, [T_all]]).astype(np.int32), a_arr + 220)

    mats = {}
    for col in metrics:
        vals = res.pop(col)
        mat_s = project_intervals_to_sampled(samp_all, c_arr, a_arr, hi_arr, vals, N, ht_s)
        del vals
        if col == "fcf_ttm_yuan":
            with np.errstate(divide="ignore", invalid="ignore"):
                mats["fcf_yield"] = np.where(ht_s & (tmv_s > 0) & np.isfinite(mat_s), np.clip(mat_s / (tmv_s * 1e8), -0.5, 0.5), np.nan).astype(np.float32)
            del mat_s
        else:
            mats[col] = mat_s
    with np.errstate(divide="ignore", invalid="ignore"):
        dnp_q = mats["dnp_yoy_q"]
        g_dnp = np.clip(dnp_q * 100.0, 5.0, 200.0)
        mats["peg_g3"] = np.where(ht_s & (pe_s > 0) & (pe_s < 500.0) & np.isfinite(dnp_q) & (dnp_q > 0.05), np.clip(pe_s / g_dnp, 0.0, 20.0), np.nan).astype(np.float32)
    del res, c_arr, a_arr, hi_arr
    pa.default_memory_pool().release_unused()
    gc.collect()
    return mats


def build_preannounce_sampled(ctx: dict, samp_all: np.ndarray, ht_s: np.ndarray, pe_s: np.ndarray) -> dict[str, np.ndarray]:
    cutoff, dates_all, T_all, N = ctx["cutoff"], ctx["dates_all"], ctx["T_all"], ctx["N"]
    S = len(samp_all)
    c6_j = ctx["c6_to_j"]
    pred = pd.read_parquet(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "REPORT_DATE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER"],
    )
    pred = pred[pred["PREDICT_FINANCE"] == "归属于上市公司股东的净利润"].copy()
    pred["ntc"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred["rpt"] = pd.to_datetime(pred["REPORT_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[pred["ntc"] <= cutoff].copy()
    pred["ai"] = np.searchsorted(dates_all, pred["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    pred["cj"] = pred["SECURITY_CODE"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    pred = pred[(pred["ai"] < T_all) & (pred["cj"] >= 0)].copy()
    pred["amp_mid"] = ((pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0).fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"])
    pos_types = {"预增", "略增", "扭亏", "续盈"}
    neg_types = {"预减", "首亏", "增亏", "略减"}
    pred["is_pos"] = pred["PREDICT_TYPE"].isin(pos_types)
    pred["is_neg"] = pred["PREDICT_TYPE"].isin(neg_types)
    pred = pred.sort_values(["cj", "ai", "rpt"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)

    c_arr = pred["cj"].to_numpy(np.int32)
    a_arr = pred["ai"].to_numpy(np.int32)
    nxt_same = np.where(c_arr[:-1] == c_arr[1:], a_arr[1:], T_all)
    nxt_arr = np.concatenate([nxt_same, [T_all]]).astype(np.int32)
    hi45 = np.minimum(nxt_arr, a_arr + 45)
    hi20 = np.minimum(nxt_arr, a_arr + 20)

    amp_s = project_intervals_to_sampled(samp_all, c_arr, a_arr, hi45, np.clip(pred["amp_mid"].to_numpy(np.float32), -150.0, 500.0), N, ht_s)
    pos_s = np.zeros((S, N), dtype=bool)
    neg_s = np.zeros((S, N), dtype=bool)
    s_lo = np.searchsorted(samp_all, a_arr, side="left")
    s_hi = np.searchsorted(samp_all, hi20, side="left")
    ps, ng = pred["is_pos"].to_numpy(bool), pred["is_neg"].to_numpy(bool)
    for k in range(len(c_arr)):
        a, b = int(s_lo[k]), int(s_hi[k])
        if a < b:
            if ps[k]:
                pos_s[a:b, int(c_arr[k])] = True
            if ng[k]:
                neg_s[a:b, int(c_arr[k])] = True

    with np.errstate(divide="ignore", invalid="ignore"):
        peg_g1 = np.where(ht_s & (pe_s > 0) & (pe_s < 500.0) & np.isfinite(amp_s) & (amp_s > 5.0), np.clip(pe_s / np.clip(amp_s, 5.0, 300.0), 0.0, 20.0), np.nan).astype(np.float32)
    del pred
    pa.default_memory_pool().release_unused()
    gc.collect()
    return {"ea_amp_mid": amp_s, "ea_pos_20d": pos_s & ht_s, "ea_neg_20d": neg_s & ht_s, "peg_g1": peg_g1}


def build_fund_pm_sampled(ctx: dict, samp_all: np.ndarray, ht_s: np.ndarray) -> dict[str, np.ndarray]:
    cutoff, dates_all, T_all, N = ctx["cutoff"], ctx["dates_all"], ctx["T_all"], ctx["N"]
    S = len(samp_all)
    c6_j = ctx["c6_to_j"]

    pm = pd.read_parquet(V3_PM_DIR / "top50_pm_quarterly_consensus_2016_2026.parquet")
    pm = pm[pm["pool_type"] == "prev_year_top50_pit"].copy()
    pm["avail"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
    pm = pm[pm["avail"] <= cutoff].copy()
    pm["ai"] = np.searchsorted(dates_all, pm["avail"].to_numpy("<U10"), side="right").astype(np.int32)
    pm["cj"] = pm["stock_code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    pm = pm[(pm["ai"] < T_all) & (pm["cj"] >= 0)].copy()
    q_order = sorted(pm["quarter"].unique())
    q_to_qi = {q: idx for idx, q in enumerate(q_order)}
    pm["qi"] = pm["quarter"].map(q_to_qi).astype(np.int32)
    Q = len(q_order)
    q_hold = np.zeros((Q, N), dtype=np.float32)
    q_ai = np.full(Q, T_all, dtype=np.int32)
    for r in pm.itertuples(index=False):
        qi, j = int(r.qi), int(r.cj)
        q_hold[qi, j] = float(r.n_top_pm_hold)
        q_ai[qi] = min(q_ai[qi], int(r.ai))
    q_hold_p1 = np.vstack([np.zeros((1, N), dtype=np.float32), q_hold[:-1]]) if Q > 0 else q_hold
    valid_q = np.flatnonzero(q_ai < T_all)

    def _bcast(qm: np.ndarray) -> np.ndarray:
        mat = np.full((S, N), np.nan, dtype=np.float32)
        for idx_pos, qi in enumerate(valid_q):
            lo = int(q_ai[qi])
            nxt = int(q_ai[valid_q[idx_pos + 1]]) if idx_pos + 1 < len(valid_q) else T_all
            hi = min(nxt, lo + 140)
            a = int(np.searchsorted(samp_all, lo, side="left"))
            b = int(np.searchsorted(samp_all, hi, side="left"))
            if a < b:
                mat[a:b] = qm[qi][None, :]
        return np.where(ht_s, mat, np.nan).astype(np.float32)

    pm_cnt = _bcast(q_hold)
    pm_chg = _bcast(q_hold - q_hold_p1)
    del pm, q_hold, q_hold_p1

    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "hold_pct_float", "fund_cnt_yoy"],
    )
    fh["pa"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh = fh[fh["pa"] <= cutoff].copy()
    fh["ai"] = np.searchsorted(dates_all, fh["pa"].to_numpy("<U10"), side="right").astype(np.int32)
    fh["cj"] = fh["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    fh = fh[(fh["ai"] < T_all) & (fh["cj"] >= 0)].sort_values(["cj", "ai", "report_date"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)
    c_arr, a_arr = fh["cj"].to_numpy(np.int32), fh["ai"].to_numpy(np.int32)
    nxt_same = np.where(c_arr[:-1] == c_arr[1:], a_arr[1:], T_all)
    hi_arr = np.minimum(np.concatenate([nxt_same, [T_all]]).astype(np.int32), a_arr + 220)

    fh_hp = np.where(np.isnan(project_intervals_to_sampled(samp_all, c_arr, a_arr, hi_arr, fh["hold_pct_float"].to_numpy(np.float32), N, ht_s)) & ht_s, 0.0,
                     project_intervals_to_sampled(samp_all, c_arr, a_arr, hi_arr, fh["hold_pct_float"].to_numpy(np.float32), N, ht_s)).astype(np.float32)
    fh_yoy = project_intervals_to_sampled(samp_all, c_arr, a_arr, hi_arr, fh["fund_cnt_yoy"].to_numpy(np.float32), N, ht_s)
    fh_yoy = np.where(np.isnan(fh_yoy) & ht_s, 0.0, fh_yoy).astype(np.float32)
    del fh
    pa.default_memory_pool().release_unused()
    gc.collect()
    return {"pm_hold_cnt": pm_cnt, "pm_cnt_chg1q": pm_chg, "fh_hp": fh_hp, "fh_cnt_yoy": fh_yoy}


def xueqiu_causal_date(ts_ser: pd.Series, dates_all: np.ndarray) -> np.ndarray:
    s = ts_ser.astype(str)
    d_part = s.str.slice(0, 10).to_numpy("<U10")
    t_part = s.str.slice(11, 16).to_numpy("<U5")
    idx_l = np.searchsorted(dates_all, d_part, side="left")
    idx_r = np.searchsorted(dates_all, d_part, side="right")
    is_td = (idx_l < len(dates_all)) & (dates_all[np.minimum(idx_l, len(dates_all) - 1)] == d_part)
    return np.where(is_td & (t_part <= "15:00"), idx_l, idx_r).astype(np.int32)


def build_catalyst_sampled(
    ctx: dict, sampled_ev: np.ndarray, samp_all: np.ndarray, ht_s: np.ndarray, sw2_s: np.ndarray, sw2_vocab: list[str]
) -> dict[str, np.ndarray]:
    cutoff, dates_all, dates_ev, T_all, N = ctx["cutoff"], ctx["dates_all"], ctx["dates_ev"], ctx["T_all"], ctx["N"]
    S = len(samp_all)
    c6_j = ctx["c6_to_j"]
    d_samp_i = {str(dates_ev[ev_i]): idx for idx, ev_i in enumerate(sampled_ev)}

    cb = pd.read_parquet(
        DATA_DIR / "a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "notice_date_imputed", "code", "revenue_pct", "gross_margin", "mainop_type"],
    )
    cb["pa"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
    cb = cb[cb["pa"] <= cutoff].copy()
    cb["ai"] = np.searchsorted(dates_all, cb["pa"].to_numpy("<U10"), side="right").astype(np.int32)
    cb["cj"] = cb["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    cb = cb[(cb["ai"] < T_all) & (cb["cj"] >= 0)].copy()

    kpl = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"]
    kpl_20d = np.zeros((S, N), dtype=bool)
    for r in kpl.itertuples(index=False):
        a = int(np.searchsorted(samp_all, int(r.ai), side="left"))
        b = int(np.searchsorted(samp_all, int(r.ai) + 20, side="left"))
        if a < b:
            kpl_20d[a:b, int(r.cj)] = True

    mo = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["mainop_type"] == "2") & (cb["notice_date_imputed"] == 0)].copy()
    grp = mo.groupby(["cj", "ai"], as_index=False).agg(avg_gm=("gross_margin", "mean"))
    mo = mo.merge(grp, on=["cj", "ai"], how="left")
    mo["is_2nd"] = (
        mo["revenue_pct"].between(0.10, 0.50)
        & mo["gross_margin"].notna()
        & mo["avg_gm"].notna()
        & ((mo["gross_margin"] - mo["avg_gm"]) >= 0.10)
    )
    mainop_2nd_30d = np.zeros((S, N), dtype=bool)
    for r in mo[mo["is_2nd"]].drop_duplicates(["cj", "ai"]).itertuples(index=False):
        a = int(np.searchsorted(samp_all, int(r.ai), side="left"))
        b = int(np.searchsorted(samp_all, int(r.ai) + 30, side="left"))
        if a < b:
            mainop_2nd_30d[a:b, int(r.cj)] = True
    del cb, kpl, mo, grp
    gc.collect()

    # Stock-level broker first coverage ONLY (ZERO D8 rating or target price! excl. 头豹研究院)
    rep = pd.read_parquet(
        DATA_DIR / "a_broker_reports_5y_pit.parquet",
        columns=["publish_date", "code", "org_name", "is_first_coverage"],
    )
    rep = rep[(rep["org_name"] != "头豹研究院") & (rep["is_first_coverage"] == 1)].copy()
    rep["pd"] = rep["publish_date"].astype(str).str.slice(0, 10)
    rep = rep[rep["pd"] <= cutoff].copy()
    rep["ai"] = np.searchsorted(dates_all, rep["pd"].to_numpy("<U10"), side="right").astype(np.int32)
    rep["cj"] = rep["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    rep = rep[(rep["ai"] < T_all) & (rep["cj"] >= 0)]
    first_cov_20d = np.zeros((S, N), dtype=bool)
    for r in rep.itertuples(index=False):
        a = int(np.searchsorted(samp_all, int(r.ai), side="left"))
        b = int(np.searchsorted(samp_all, int(r.ai) + 20, side="left"))
        if a < b:
            first_cov_20d[a:b, int(r.cj)] = True
    del rep
    gc.collect()

    ht_df = pd.read_parquet(
        DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet",
        columns=["trade_date", "theme_layer", "theme_name", "inst_lead_minus_retail_lag_3layer_t1", "early_inst_golden_flag_t1", "mainline_20d_z120_t1"],
    )
    ht_df = ht_df[(ht_df["theme_layer"] == "SW2") & (ht_df["trade_date"].astype(str) <= cutoff)].copy()
    sw2_m = {name: idx for idx, name in enumerate(sw2_vocab)}
    n_sw2 = len(sw2_vocab)
    sw2_gold = np.zeros((S, n_sw2), dtype=bool)
    for r in ht_df.itertuples(index=False):
        si_row = d_samp_i.get(str(r.trade_date)[:10])
        si_col = sw2_m.get(str(r.theme_name))
        if si_row is not None and si_col is not None:
            ok = (
                pd.notna(r.early_inst_golden_flag_t1) and r.early_inst_golden_flag_t1 == 1
                and pd.notna(r.inst_lead_minus_retail_lag_3layer_t1) and r.inst_lead_minus_retail_lag_3layer_t1 > 0
                and pd.notna(r.mainline_20d_z120_t1) and r.mainline_20d_z120_t1 >= 1.0
            )
            sw2_gold[si_row, si_col] = ok
    del ht_df

    heat_gold_s = np.zeros((S, N), dtype=bool)
    valid_sw2 = (sw2_s >= 0) & (sw2_s < n_sw2)
    s_idx = np.broadcast_to(np.arange(S, dtype=np.int32)[:, None], (S, N))
    sw_clip = np.clip(sw2_s, 0, n_sw2 - 1)
    heat_gold_s[valid_sw2] = sw2_gold[s_idx[valid_sw2], sw_clip[valid_sw2]]
    del s_idx, sw_clip, valid_sw2, sw2_gold
    gc.collect()

    # Xueqiu retail buzz <= T 15:00 (SQLite mode=ro)
    conn = sqlite_ro(DATA_DIR / "xueqiu_guba_5y_pit.db")
    xq = pd.read_sql_query(
        "SELECT symbol, created_time_str FROM xueqiu_posts WHERE created_time_str >= '2016-01-01' AND created_time_str <= ?",
        conn,
        params=(f"{cutoff} 15:00:00",),
    )
    conn.close()
    xq["dt"] = xueqiu_causal_date(xq["created_time_str"], dates_all)
    xq["cj"] = xq["symbol"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    xq = xq[(xq["dt"] >= 0) & (xq["dt"] < T_all) & (xq["cj"] >= 0)]
    xq_cnt = np.zeros((T_all, N), dtype=np.float32)
    np.add.at(xq_cnt, (xq["dt"].to_numpy(np.int32), xq["cj"].to_numpy(np.int32)), 1.0)
    del xq
    xq_buzz_s = np.full((S, N), np.nan, dtype=np.float32)
    for si, ta in enumerate(samp_all):
        m5 = xq_cnt[max(0, ta - 4) : ta + 1].mean(axis=0)
        m60 = xq_cnt[max(0, ta - 59) : ta + 1].mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            xq_buzz_s[si] = np.where(ht_s[si] & (m60 > 0.02), m5 / np.maximum(m60, 0.02), np.nan).astype(np.float32)
    del xq_cnt
    gc.collect()

    w1b = pd.read_parquet(
        S1_W1B_PANEL,
        columns=["date", "llm_is_strong_rescue_10d", "fn_t_policy_pulse_z20"],
    )
    w1b = w1b[w1b["date"].astype(str) <= cutoff].copy()
    pol_active_s = np.zeros(S, dtype=bool)
    for r in w1b.itertuples(index=False):
        si_row = d_samp_i.get(str(r.date)[:10])
        if si_row is not None:
            pol_active_s[si_row] = bool((r.llm_is_strong_rescue_10d or 0) > 0 or (r.fn_t_policy_pulse_z20 or 0) >= 1.5)
    del w1b
    pa.default_memory_pool().release_unused()
    gc.collect()

    return {
        "kpl_20d": kpl_20d & ht_s,
        "mainop_2nd_30d": mainop_2nd_30d & ht_s,
        "first_cov_20d": first_cov_20d & ht_s,
        "heat_inst_gold": heat_gold_s & ht_s,
        "xq_buzz_spike": xq_buzz_s,
        "pol_active_day": pol_active_s,
    }


def eval_mask_exew(mask: np.ndarray, fwd: np.ndarray, ew_bench: np.ndarray, s_indices: np.ndarray, min_per_day: int = 3) -> dict:
    daily_ex, daily_raw = [], []
    n_obs = win_obs = crash15 = crash20 = 0
    for si in s_indices:
        b = ew_bench[si]
        if not np.isfinite(b):
            continue
        m = mask[si] & np.isfinite(fwd[si])
        cnt = int(m.sum())
        if cnt < min_per_day:
            continue
        r = fwd[si, m]
        ex = r - b
        daily_ex.append(float(np.mean(ex)))
        daily_raw.append(float(np.mean(r)))
        n_obs += cnt
        win_obs += int((ex > 0).sum())
        crash15 += int((r <= -0.15).sum())
        crash20 += int((r <= -0.20).sum())
    if not daily_ex:
        return {"n_days": 0, "n_obs": 0, "exEW_pct": None, "raw_pct": None, "win_ex_pct": None, "crash15_pct": None, "crash20_pct": None, "t_stat": None}
    arr = np.array(daily_ex, dtype=np.float64)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else np.nan
    t_stat = float(np.mean(arr) / (std / np.sqrt(len(arr)))) if (np.isfinite(std) and std > 1e-8) else None
    return {
        "n_days": int(len(arr)),
        "n_obs": int(n_obs),
        "exEW_pct": round(float(np.mean(arr) * 100.0), 2),
        "raw_pct": round(float(np.mean(daily_raw) * 100.0), 2),
        "win_ex_pct": round(float(win_obs / n_obs * 100.0), 1),
        "crash15_pct": round(float(crash15 / n_obs * 100.0), 1),
        "crash20_pct": round(float(crash20 / n_obs * 100.0), 1),
        "t_stat": round(t_stat, 2) if t_stat is not None else None,
    }


def eval_q5_q1_spread(mat: np.ndarray, univ_mask: np.ndarray, fwd: np.ndarray, s_indices: np.ndarray, min_n: int = 50) -> dict:
    q5_r, q1_r, sp_r, ic_list = [], [], [], []
    for si in s_indices:
        m = univ_mask[si] & np.isfinite(mat[si]) & np.isfinite(fwd[si])
        if int(m.sum()) < min_n:
            continue
        x = mat[si, m]
        y = fwd[si, m]
        q20, q80 = np.nanpercentile(x, [20.0, 80.0])
        if q80 <= q20:
            continue
        m5, m1 = x >= q80, x <= q20
        r5, r1 = float(np.mean(y[m5])), float(np.mean(y[m1]))
        q5_r.append(r5); q1_r.append(r1); sp_r.append(r5 - r1)
        rx = pd.Series(x).rank().to_numpy()
        ry = pd.Series(y).rank().to_numpy()
        c = np.corrcoef(rx, ry)[0, 1]
        if np.isfinite(c):
            ic_list.append(float(c))
    if not sp_r:
        return {"n_days": 0, "spread_pct": None, "q5_pct": None, "q1_pct": None, "rank_ic": None, "t_stat": None}
    arr = np.array(sp_r, dtype=np.float64)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else np.nan
    t_stat = float(np.mean(arr) / (std / np.sqrt(len(arr)))) if (np.isfinite(std) and std > 1e-8) else None
    return {
        "n_days": int(len(arr)),
        "spread_pct": round(float(np.mean(arr) * 100.0), 2),
        "q5_pct": round(float(np.mean(q5_r) * 100.0), 2),
        "q1_pct": round(float(np.mean(q1_r) * 100.0), 2),
        "rank_ic": round(float(np.mean(ic_list)), 4) if ic_list else None,
        "t_stat": round(t_stat, 2) if t_stat is not None else None,
    }


def compute_cross_era_health_score(
    t_slice: dict[str, np.ndarray],
    sw2_s_t: np.ndarray,
    sw2_ew_ret20_t: np.ndarray,
    sw2_ma20_br_t: np.ndarray,
    season_t: str,
) -> np.ndarray:
    """
    Universal 0-100 Cross-Era Industry Health Gate Scoring Rubric for `astock2`.
    ZERO reliance on sector names ('Tech', 'AI', 'Consumer', 'Coal')!
    """
    N = sw2_s_t.shape[0]
    ocf_ni = t_slice["ocf_to_ni_ttm"]
    fcf_y = t_slice["fcf_yield"]
    ded_r = t_slice["deduct_ratio"]
    ar_diff = t_slice["ar_rev_diff"]

    gm_qoq = t_slice["gm_chg_qoq"]
    inv_sc = t_slice["inv_rev_scissors"]
    cl_qoq = t_slice["cl_qoq"]
    dnp_q = t_slice["dnp_yoy_q"]
    rev_q = t_slice["rev_yoy_q"]
    roe = t_slice["roe_ttm"]

    pe = t_slice["peTTM_pit"]
    pb = t_slice["pbMRQ"]
    ps = t_slice["psTTM"]
    peg = t_slice["peg_g3"]

    pm_cnt = t_slice["pm_hold_cnt"]
    pm_chg = t_slice["pm_cnt_chg1q"]
    fh_yoy = t_slice["fh_cnt_yoy"]
    fh_hp = t_slice["fh_hp"]

    ret60 = t_slice["ret_60d"]
    amt_surge = t_slice["amt_surge"]

    # P1: Cash-Flow & Accounting Truth (0-25)
    p1 = np.zeros(N, dtype=np.float32)
    p1 += np.where(np.isfinite(ocf_ni) & (ocf_ni >= 0.8), 12.0, np.where(np.isfinite(ocf_ni) & (ocf_ni >= 0.4), 6.0, 0.0))
    p1 += np.where(np.isfinite(fcf_y) & (fcf_y >= 0.02), 8.0, np.where(np.isfinite(fcf_y) & (fcf_y > 0.0), 4.0, 0.0))
    p1 += np.where(np.isfinite(ded_r) & (ded_r >= 0.70), 5.0, 0.0)
    p1 -= np.where(np.isfinite(ar_diff) & (ar_diff > 0.20), 8.0, 0.0)
    p1 -= np.where(np.isfinite(ocf_ni) & (ocf_ni < 0.2), 6.0, 0.0)
    p1 = np.clip(p1, 0.0, 25.0)

    # P2: Dual-Track Fundamental Engine (Inflection/Order OR Low-PB/FCF/ROE Value)
    p2_inf = np.zeros(N, dtype=np.float32)
    p2_inf += np.where(np.isfinite(gm_qoq) & (gm_qoq >= 0.01), 9.0, np.where(np.isfinite(gm_qoq) & (gm_qoq > 0.0), 5.0, 0.0))
    p2_inf += np.where(np.isfinite(cl_qoq) & (cl_qoq >= 0.10), 8.0, np.where(np.isfinite(cl_qoq) & (cl_qoq > 0.0), 4.0, 0.0))
    p2_inf += np.where(np.isfinite(inv_sc) & (inv_sc <= -0.05), 5.0, np.where(np.isfinite(inv_sc) & (inv_sc <= 0.05), 2.0, 0.0))
    p2_inf += np.where((np.isfinite(dnp_q) & (dnp_q >= 0.20)) | (np.isfinite(rev_q) & (rev_q >= 0.15)), 3.0, 0.0)

    p2_val = np.zeros(N, dtype=np.float32)
    p2_val += np.where(np.isfinite(pb) & (pb > 0) & (pb <= 2.2), 10.0, np.where(np.isfinite(pb) & (pb <= 3.2), 5.0, 0.0))
    p2_val += np.where(np.isfinite(fcf_y) & (fcf_y >= 0.03), 9.0, np.where(np.isfinite(fcf_y) & (fcf_y >= 0.01), 4.0, 0.0))
    p2_val += np.where(np.isfinite(roe) & (roe >= 0.10), 6.0, np.where(np.isfinite(roe) & (roe >= 0.06), 3.0, 0.0))
    p2 = np.maximum(p2_inf, p2_val)

    # P3: Institutional Resonance (0-20)
    p3 = np.zeros(N, dtype=np.float32)
    p3 += np.where(np.isfinite(pm_cnt) & (pm_cnt >= 2) & (pm_cnt <= 10), 9.0,
                   np.where(np.isfinite(pm_cnt) & (pm_cnt >= 1), 4.0, 0.0))
    p3 += np.where((np.isfinite(pm_chg) & (pm_chg > 0)) | (np.isfinite(fh_yoy) & (fh_yoy >= 1.0)), 6.0, 0.0)
    p3 += np.where(np.isfinite(fh_hp) & (fh_hp >= 0.5) & (fh_hp <= 15.0), 5.0, 0.0)
    p3 -= np.where((np.isfinite(pm_cnt) & (pm_cnt > 18)) | (np.isfinite(fh_hp) & (fh_hp > 25.0)), 6.0, 0.0)
    p3 = np.clip(p3, 0.0, 20.0)

    # P4: Low Prior Crowding & Right-Side Industry Confirmation (0-15)
    p4 = np.zeros(N, dtype=np.float32)
    p4 += np.where(np.isfinite(ret60) & (ret60 >= -0.15) & (ret60 <= 0.20), 7.0,
                   np.where(np.isfinite(ret60) & (ret60 <= 0.35), 3.0, 0.0))
    p4 += np.where(np.isfinite(amt_surge) & (amt_surge >= 1.15), 4.0, 0.0)
    sw_ok = (sw2_s_t >= 0) & (sw2_s_t < len(sw2_ew_ret20_t))
    sw_idx = np.clip(sw2_s_t, 0, len(sw2_ew_ret20_t) - 1)
    ind_r20 = np.where(sw_ok, sw2_ew_ret20_t[sw_idx], np.nan)
    ind_br = np.where(sw_ok, sw2_ma20_br_t[sw_idx], np.nan)
    p4 += np.where((np.isfinite(ind_r20) & (ind_r20 > 0.0)) & (np.isfinite(ind_br) & (ind_br >= 0.45)), 4.0, 0.0)
    p4 = np.clip(p4, 0.0, 15.0)

    # P5: Calendar & Valuation-Anchor Alignment (0-15)
    p5 = np.full(N, 7.0, dtype=np.float32)
    sweet_val = (np.isfinite(peg) & (peg >= 0.3) & (peg <= 1.25)) | (np.isfinite(pe) & (pe > 0) & (pe <= 25.0) & np.isfinite(fcf_y) & (fcf_y > 0.01))
    p5 += np.where(sweet_val, 8.0, 0.0)
    bad_apr = (np.isfinite(ps) & (ps >= 12.0)) | (np.isfinite(pe) & (pe <= 0.0)) | (np.isfinite(dnp_q) & (dnp_q < 0.0)) | (np.isfinite(ocf_ni) & (ocf_ni < 0.3))
    penalty = np.zeros(N, dtype=np.float32)
    if season_t == "S1_APR_GUILLOTINE":
        p5 = np.where(bad_apr, 0.0, p5)
        penalty = np.where(bad_apr, 15.0, 0.0)
    else:
        p5 -= np.where(np.isfinite(peg) & (peg > 2.2), 5.0, 0.0)
    p5 = np.clip(p5, 0.0, 15.0)

    return np.clip(p1 + p2 + p3 + p4 + p5 - penalty, 0.0, 100.0)


def run_phase(cutoff: str, is_oos: bool, log_fh=None) -> dict:
    t0 = time.time()
    tag = "OOS_2025_2026" if is_oos else "TRAIN_2016_2024"
    log(f"Starting Wave 9 Task 9B empirical run [{tag}] cutoff={cutoff}", log_fh)

    ctx = load_grid_context(cutoff=cutoff)
    dates_ev, i16, T_ev, N = ctx["dates_ev"], ctx["i16"], ctx["T_ev"], ctx["N"]
    eval_mask_days = (dates_ev >= "2025-01-01") if is_oos else np.ones(T_ev, dtype=bool)
    sampled_ev = np.flatnonzero(eval_mask_days)[::5]
    samp_all = i16 + sampled_ev
    S = len(sampled_ev)
    dates_s = dates_ev[sampled_ev]
    seasons_s = np.array([season_of_md(str(d)[5:10]) for d in dates_s])

    base = load_sampled_market_base(ctx, sampled_ev)
    ht_s, trad_s, univ_s, above_ma20_s = base["ht_s"], base["trad_s"], base["univ_s"], base["above_ma20_s"]
    ret_20d_s, ret_60d_s, amt_surge_s = base["ret_20d_s"], base["ret_60d_s"], base["amt_surge_s"]
    pe_s, pb_s, ps_s, tmv_s, fwd = base["pe_s"], base["pb_s"], base["ps_s"], base["tmv_s"], base["fwd"]

    sw1_s, sw2_s, vocab = build_sw12_sampled(ctx, sampled_ev)
    sw1_list, sw2_list = vocab["sw1"], vocab["sw2"]
    n_sw2 = len(sw2_list)

    sw2_ew_ret20_s = np.full((S, n_sw2), np.nan, dtype=np.float32)
    sw2_ma20_br_s = np.full((S, n_sw2), np.nan, dtype=np.float32)
    for si in range(S):
        m = trad_s[si] & (sw2_s[si] >= 0) & (sw2_s[si] < n_sw2)
        if not m.any():
            continue
        s_idx = sw2_s[si, m]
        r20 = ret_20d_s[si, m]
        ab = above_ma20_s[si, m].astype(np.float32)
        cnt_all = np.bincount(s_idx, minlength=n_sw2)
        ok_r = np.isfinite(r20)
        cnt_r = np.bincount(s_idx[ok_r], minlength=n_sw2)
        sum_r = np.bincount(s_idx[ok_r], weights=r20[ok_r], minlength=n_sw2)
        sum_ab = np.bincount(s_idx, weights=ab, minlength=n_sw2)
        good = cnt_r >= 3
        sw2_ew_ret20_s[si, good] = (sum_r[good] / cnt_r[good]).astype(np.float32)
        good_b = cnt_all >= 3
        sw2_ma20_br_s[si, good_b] = (sum_ab[good_b] / cnt_all[good_b]).astype(np.float32)
    del above_ma20_s, trad_s
    gc.collect()

    log(f"Sampled base ready S={S}, N={N}. Loading PIT 3-statements, Preannounce, PM, Catalysts...", log_fh)
    ts_mats = build_three_stmt_sampled(ctx, samp_all, ht_s, pe_s, tmv_s)
    del tmv_s
    pre_mats = build_preannounce_sampled(ctx, samp_all, ht_s, pe_s)
    pm_mats = build_fund_pm_sampled(ctx, samp_all, ht_s)
    cat_mats = build_catalyst_sampled(ctx, sampled_ev, samp_all, ht_s, sw2_s, sw2_list)
    log("All sampled PIT layers loaded!", log_fh)

    ew_bench = {}
    for H in (10, 20, 40, 60):
        b = np.full(S, np.nan, dtype=np.float64)
        fmat = fwd[H]
        for si in range(S):
            m = univ_s[si] & np.isfinite(fmat[si])
            if m.sum() >= 50:
                b[si] = float(np.mean(fmat[si, m]))
        ew_bench[H] = b

    # =========================================================================
    # PILLAR 1: 4-SEASON EARNINGS CALENDAR REGIME MATRIX
    # =========================================================================
    log("Running PILLAR 1: 4-Season Factor Matrix...", log_fh)
    factor_defs = [
        ("G1_ps_gt15_or_loss", lambda: univ_s & ((ps_s >= 15.0) | (pe_s <= 0.0) | (ts_mats["dnp_yoy_q"] < -0.20))),
        ("G2_low_ocf_ni_lt03", lambda: univ_s & np.isfinite(ts_mats["ocf_to_ni_ttm"]) & (ts_mats["ocf_to_ni_ttm"] < 0.30)),
        ("G3_pure_story_mom20", lambda: univ_s & (ret_20d_s >= 0.15) & ((pe_s <= 0.0) | (pe_s > 80.0) | (ts_mats["dnp_yoy_q"] < 0.0))),
        ("G4_ret60_ge25_weak_fund", lambda: univ_s & (ret_60d_s >= 0.25) & ((ts_mats["dnp_yoy_q"] < 0.0) | (ts_mats["ocf_to_ni_ttm"] < 0.50))),
        ("F1_dnp_beat_accel", lambda: univ_s & (ts_mats["dnp_yoy_q"] >= 0.30) & (ts_mats["dnp_accel_qoq"] >= 0.10)),
        ("F2_quality_ocf08_roe10", lambda: univ_s & (ts_mats["ocf_to_ni_ttm"] >= 0.80) & (ts_mats["roe_ttm"] >= 0.10)),
        ("F3_peg_g3_sweet_le12", lambda: univ_s & (ts_mats["peg_g3"] > 0.0) & (ts_mats["peg_g3"] <= 1.20)),
        ("F4_peg_g3_exp_gt20", lambda: univ_s & (ts_mats["peg_g3"] > 2.0)),
        ("F5_gm_inflect_neg_inv", lambda: univ_s & (ts_mats["gm_chg_qoq"] >= 0.015) & (ts_mats["inv_rev_scissors"] <= -0.10)),
        ("F6_val_switch_lowpe_seq", lambda: univ_s & (pe_s > 0) & (pe_s <= 28.0) & (ts_mats["gm_chg_qoq"] >= 0.01) & (ts_mats["cl_qoq"] >= 0.10) & (ret_60d_s < 0.15)),
        ("E1_ea_pos_ge50", lambda: univ_s & pre_mats["ea_pos_20d"] & (pre_mats["ea_amp_mid"] >= 50.0)),
        ("E2_ea_pos30_lowpos", lambda: univ_s & pre_mats["ea_pos_20d"] & (pre_mats["ea_amp_mid"] >= 30.0) & (ret_20d_s < 0.15)),
        ("E3_ea_neg_warn", lambda: univ_s & pre_mats["ea_neg_20d"]),
        ("E4_mainop_2nd_lowpos", lambda: univ_s & cat_mats["mainop_2nd_30d"] & (ret_20d_s < 0.15)),
        ("C1_kpl_first_add_20d", lambda: univ_s & cat_mats["kpl_20d"]),
        ("C2_first_coverage_20d", lambda: univ_s & cat_mats["first_cov_20d"]),
        ("C3_heat_inst_gold_2021p", lambda: univ_s & cat_mats["heat_inst_gold"]),
        ("C4_xq_retail_buzz_ge2x", lambda: univ_s & np.isfinite(cat_mats["xq_buzz_spike"]) & (cat_mats["xq_buzz_spike"] >= 2.0)),
        ("C5_theme_mom20_vol", lambda: univ_s & (ret_20d_s >= 0.15) & (amt_surge_s >= 1.25)),
        ("C6_policy_catalyst_lowchase", lambda: univ_s & cat_mats["pol_active_day"][:, None] & (ret_20d_s < 0.10) & (amt_surge_s >= 1.15)),
        ("C7_pm_3_to_8_accel", lambda: univ_s & (pm_mats["pm_hold_cnt"] >= 2) & (pm_mats["pm_hold_cnt"] <= 8) & (pm_mats["pm_cnt_chg1q"] > 0)),
    ]

    season_names = ["S1_APR_GUILLOTINE", "S2_MIDSUMMER_EA", "S3_OCT_SWITCH", "S4_VACUUM_SPRING", "INTER_SEASON"]
    s_day_map = {sn: np.flatnonzero(seasons_s == sn).astype(np.int32) for sn in season_names}
    p1_matrix = {sn: {"n_sampled_days": int(len(s_day_map[sn])), "factors_H20": {}, "q5_q1_H20": {}} for sn in season_names}

    for fn, builder in factor_defs:
        fmask = builder()
        for sn in season_names:
            p1_matrix[sn]["factors_H20"][fn] = eval_mask_exew(fmask, fwd[20], ew_bench[20], s_day_map[sn])
        del fmask

    for qn, qmat in [
        ("psTTM", ps_s), ("peTTM_pit", pe_s), ("pbMRQ", pb_s),
        ("dnp_yoy_q", ts_mats["dnp_yoy_q"]), ("ocf_to_ni_ttm", ts_mats["ocf_to_ni_ttm"]),
        ("fcf_yield", ts_mats["fcf_yield"]), ("gm_chg_qoq", ts_mats["gm_chg_qoq"]),
        ("cl_qoq", ts_mats["cl_qoq"]), ("roe_ttm", ts_mats["roe_ttm"]),
        ("ret_20d", ret_20d_s), ("xq_buzz_spike", cat_mats["xq_buzz_spike"]),
    ]:
        for sn in season_names:
            p1_matrix[sn]["q5_q1_H20"][qn] = eval_q5_q1_spread(qmat, univ_s, fwd[20], s_day_map[sn])

    apr_days = s_day_map["S1_APR_GUILLOTINE"]
    s4_days = s_day_map["S4_VACUUM_SPRING"]
    vac_winner = univ_s & (ret_60d_s >= 0.25)
    hard_anchor = (
        ((ts_mats["dnp_yoy_q"] >= 0.20) | (pre_mats["ea_pos_20d"] & (pre_mats["ea_amp_mid"] >= 30.0)))
        & (ts_mats["ocf_to_ni_ttm"] >= 0.50)
        & (ps_s < 12.0)
    )
    pure_story_trap = (ps_s >= 12.0) | (ts_mats["dnp_yoy_q"] < 0.0) | (ts_mats["ocf_to_ni_ttm"] < 0.30) | pre_mats["ea_neg_20d"]
    april_guillotine_ablation = {
        "apr_all_vacuum_winners_ret60_ge25": eval_mask_exew(vac_winner, fwd[20], ew_bench[20], apr_days),
        "apr_vacuum_winners_WITH_hard_anchor": eval_mask_exew(vac_winner & hard_anchor, fwd[20], ew_bench[20], apr_days),
        "apr_vacuum_winners_PURE_STORY_TRAP": eval_mask_exew(vac_winner & pure_story_trap, fwd[20], ew_bench[20], apr_days),
        "s4_vacuum_winners_PURE_STORY": eval_mask_exew(vac_winner & pure_story_trap, fwd[20], ew_bench[20], s4_days),
    }
    del vac_winner, hard_anchor, pure_story_trap

    tmt_m = np.array([s in TMT_SW1 for s in sw1_list], dtype=bool)
    pha_m = np.array([s in PHARMA_SW1 for s in sw1_list], dtype=bool)
    con_m = np.array([s in CONS_SW1 for s in sw1_list], dtype=bool)
    fin_m = np.array([s in FIN_DIV_SW1 for s in sw1_list], dtype=bool)
    sw1_clip = np.clip(sw1_s, 0, len(sw1_list) - 1)
    is_tmt = (sw1_s >= 0) & tmt_m[sw1_clip]
    is_pharma = (sw1_s >= 0) & pha_m[sw1_clip]
    is_cons = (sw1_s >= 0) & con_m[sw1_clip]
    is_fin = (sw1_s >= 0) & fin_m[sw1_clip]

    tmt_ew_r20 = np.full(S, np.nan, dtype=np.float32)
    for si in range(S):
        m = univ_s[si] & is_tmt[si] & np.isfinite(ret_20d_s[si])
        if m.sum() >= 10:
            tmt_ew_r20[si] = float(np.mean(ret_20d_s[si, m]))

    jul_aug_days = s_day_map["S2_MIDSUMMER_EA"]
    early_brk_days = np.array([si for si in jul_aug_days if np.isfinite(tmt_ew_r20[si]) and -0.08 <= tmt_ew_r20[si] < -0.01], dtype=np.int32)
    deep_brk_days = np.array([si for si in jul_aug_days if np.isfinite(tmt_ew_r20[si]) and tmt_ew_r20[si] < -0.08], dtype=np.int32)
    s2_tech_crash_rotation = {
        "early_break_n_days": int(len(early_brk_days)),
        "early_H10_pharma": eval_mask_exew(univ_s & is_pharma, fwd[10], ew_bench[10], early_brk_days),
        "early_H10_cons": eval_mask_exew(univ_s & is_cons, fwd[10], ew_bench[10], early_brk_days),
        "early_H10_fin_div": eval_mask_exew(univ_s & is_fin, fwd[10], ew_bench[10], early_brk_days),
        "early_H10_tmt": eval_mask_exew(univ_s & is_tmt, fwd[10], ew_bench[10], early_brk_days),
        "deep_oversold_n_days": int(len(deep_brk_days)),
        "deep_H20_pharma": eval_mask_exew(univ_s & is_pharma, fwd[20], ew_bench[20], deep_brk_days),
        "deep_H20_tmt": eval_mask_exew(univ_s & is_tmt, fwd[20], ew_bench[20], deep_brk_days),
    }

    s3_days = s_day_map["S3_OCT_SWITCH"]
    s3_peg_switch = {
        "S3_H40_low_pe_seq_gm_cl_lowpos": eval_mask_exew(
            univ_s & (pe_s > 0) & (pe_s <= 28.0) & (ts_mats["gm_chg_qoq"] >= 0.01) & (ts_mats["cl_qoq"] >= 0.10) & (ret_60d_s < 0.15),
            fwd[40], ew_bench[40], s3_days
        ),
        "S3_H40_peg_g1_sweet_le12_lowpos": eval_mask_exew(
            univ_s & (pre_mats["peg_g1"] > 0) & (pre_mats["peg_g1"] <= 1.20) & (ret_60d_s < 0.15),
            fwd[40], ew_bench[40], s3_days
        ),
        "S3_H40_peg_g3_sweet_le12": eval_mask_exew(
            univ_s & (ts_mats["peg_g3"] > 0) & (ts_mats["peg_g3"] <= 1.20),
            fwd[40], ew_bench[40], s3_days
        ),
        "S3_H40_peg_g3_exp_gt20": eval_mask_exew(
            univ_s & (ts_mats["peg_g3"] > 2.0),
            fwd[40], ew_bench[40], s3_days
        ),
        "S3_H40_crowded_high_ret60_dnp": eval_mask_exew(
            univ_s & (ret_60d_s >= 0.25) & (ts_mats["dnp_yoy_q"] >= 0.50),
            fwd[40], ew_bench[40], s3_days
        ),
    }
    del is_tmt, is_pharma, is_cons, is_fin, sw1_clip
    gc.collect()

    # =========================================================================
    # PILLAR 2: 6 HISTORICAL THEME ERAS + CROSS-ERA HEALTH GATE RUBRIC
    # =========================================================================
    log("Running PILLAR 2: 6 Historical Theme Eras & Cross-Era Health Gate...", log_fh)
    eras_to_run = [("OOS_2025_2026_STRUCTURAL_CHECK", "2025-01-02", cutoff)] if is_oos else ERAS_TRAIN
    era_dissection = {}
    era_health_gate_results = {}

    for era_name, d_start, d_end in eras_to_run:
        e_days = np.flatnonzero((dates_s >= d_start) & (dates_s <= d_end)).astype(np.int32)
        if len(e_days) == 0:
            continue

        sw2_perf = {}
        for si in e_days:
            b60 = ew_bench[60][si]
            if not np.isfinite(b60):
                continue
            m = univ_s[si] & (sw2_s[si] >= 0) & (sw2_s[si] < n_sw2) & np.isfinite(fwd[60][si])
            if not m.any():
                continue
            s_idx = sw2_s[si, m]
            f60 = fwd[60][si, m] - b60
            cnts = np.bincount(s_idx, minlength=n_sw2)
            sums = np.bincount(s_idx, weights=f60, minlength=n_sw2)
            for col_i in np.flatnonzero(cnts >= 3):
                sw2_perf.setdefault(sw2_list[col_i], []).append(float(sums[col_i] / cnts[col_i]))

        top_sw2 = sorted(
            [(k, round(float(np.mean(v) * 100.0), 2), len(v)) for k, v in sw2_perf.items() if len(v) >= max(5, len(e_days) // 4)],
            key=lambda x: x[1],
            reverse=True,
        )[:8]

        win_dna = {k: [] for k in ("peTTM_pit", "pbMRQ", "psTTM", "roe_ttm", "ocf_to_ni_ttm", "fcf_yield", "gm_chg_qoq", "rev_yoy_q", "dnp_yoy_q", "cl_qoq", "capex_to_rev_ttm", "inv_rev_scissors", "pm_hold_cnt", "pm_cnt_chg1q", "fh_cnt_yoy", "ret60_prior", "amt_surge")}
        los_dna = {k: [] for k in win_dna}
        for si in e_days:
            b60 = ew_bench[60][si]
            if not np.isfinite(b60):
                continue
            cand = univ_s[si] & np.isfinite(fwd[60][si]) & (amt_surge_s[si] >= 1.10)
            ex60 = fwd[60][si] - b60
            w_m = cand & (ex60 >= 0.20) & (fwd[60][si] >= 0.20)
            l_m = cand & (ex60 <= -0.10)
            for target_dict, m_sub in ((win_dna, w_m), (los_dna, l_m)):
                if not m_sub.any():
                    continue
                target_dict["peTTM_pit"].extend(pe_s[si, m_sub].tolist())
                target_dict["pbMRQ"].extend(pb_s[si, m_sub].tolist())
                target_dict["psTTM"].extend(ps_s[si, m_sub].tolist())
                target_dict["roe_ttm"].extend(ts_mats["roe_ttm"][si, m_sub].tolist())
                target_dict["ocf_to_ni_ttm"].extend(ts_mats["ocf_to_ni_ttm"][si, m_sub].tolist())
                target_dict["fcf_yield"].extend(ts_mats["fcf_yield"][si, m_sub].tolist())
                target_dict["gm_chg_qoq"].extend(ts_mats["gm_chg_qoq"][si, m_sub].tolist())
                target_dict["rev_yoy_q"].extend(ts_mats["rev_yoy_q"][si, m_sub].tolist())
                target_dict["dnp_yoy_q"].extend(ts_mats["dnp_yoy_q"][si, m_sub].tolist())
                target_dict["cl_qoq"].extend(ts_mats["cl_qoq"][si, m_sub].tolist())
                target_dict["capex_to_rev_ttm"].extend(ts_mats["capex_to_rev_ttm"][si, m_sub].tolist())
                target_dict["inv_rev_scissors"].extend(ts_mats["inv_rev_scissors"][si, m_sub].tolist())
                target_dict["pm_hold_cnt"].extend(pm_mats["pm_hold_cnt"][si, m_sub].tolist())
                target_dict["pm_cnt_chg1q"].extend(pm_mats["pm_cnt_chg1q"][si, m_sub].tolist())
                target_dict["fh_cnt_yoy"].extend(pm_mats["fh_cnt_yoy"][si, m_sub].tolist())
                target_dict["ret60_prior"].extend(ret_60d_s[si, m_sub].tolist())
                target_dict["amt_surge"].extend(amt_surge_s[si, m_sub].tolist())

        def _med(lst):
            arr = np.asarray(lst, dtype=np.float64)
            arr = arr[np.isfinite(arr)]
            return round(float(np.median(arr)), 4) if len(arr) >= 10 else None

        dna_comp = {
            k: {
                "winner_med": _med(win_dna[k]),
                "loser_med": _med(los_dna[k]),
                "n_win": int(np.isfinite(win_dna[k]).sum()),
                "n_los": int(np.isfinite(los_dna[k]).sum()),
            }
            for k in win_dna
        }

        era_factors_60d = {
            "fcf_yield": eval_q5_q1_spread(ts_mats["fcf_yield"], univ_s, fwd[60], e_days),
            "roe_ttm": eval_q5_q1_spread(ts_mats["roe_ttm"], univ_s, fwd[60], e_days),
            "pbMRQ": eval_q5_q1_spread(pb_s, univ_s, fwd[60], e_days),
            "ocf_to_ni_ttm": eval_q5_q1_spread(ts_mats["ocf_to_ni_ttm"], univ_s, fwd[60], e_days),
            "gm_chg_qoq": eval_q5_q1_spread(ts_mats["gm_chg_qoq"], univ_s, fwd[60], e_days),
            "dnp_yoy_q": eval_q5_q1_spread(ts_mats["dnp_yoy_q"], univ_s, fwd[60], e_days),
            "cl_qoq": eval_q5_q1_spread(ts_mats["cl_qoq"], univ_s, fwd[60], e_days),
            "capex_to_rev_ttm": eval_q5_q1_spread(ts_mats["capex_to_rev_ttm"], univ_s, fwd[60], e_days),
            "pm_3_to_8_event": eval_mask_exew(univ_s & (pm_mats["pm_hold_cnt"] >= 2) & (pm_mats["pm_hold_cnt"] <= 8), fwd[60], ew_bench[60], e_days),
            "pm_0_baseline": eval_mask_exew(univ_s & (pm_mats["pm_hold_cnt"] == 0), fwd[60], ew_bench[60], e_days),
            "fh_cnt_yoy": eval_q5_q1_spread(pm_mats["fh_cnt_yoy"], univ_s, fwd[60], e_days),
            "ret_60d_prior": eval_q5_q1_spread(ret_60d_s, univ_s, fwd[60], e_days),
        }

        era_dissection[era_name] = {
            "date_range": [d_start, d_end],
            "n_sampled_days": int(len(e_days)),
            "top_sw2_60d_exEW": top_sw2,
            "winner_vs_loser_preignition_dna": dna_comp,
            "factor_q5_q1_60d": era_factors_60d,
        }

        pass_ex, pass_raw, fail_ex, fail_raw = [], [], [], []
        pass_obs = pass_win = pass_c20 = 0
        fail_obs = fail_win = fail_c20 = 0
        pass_by_style = {"TMT": 0, "PHARMA": 0, "CONS": 0, "CYC_RES": 0, "FIN_DIV": 0, "OTHER": 0}

        for si in e_days:
            b60 = ew_bench[60][si]
            if not np.isfinite(b60):
                continue
            cand = univ_s[si] & np.isfinite(fwd[60][si]) & (amt_surge_s[si] >= 1.10)
            if int(cand.sum()) < 10:
                continue
            t_dict = {
                "ocf_to_ni_ttm": ts_mats["ocf_to_ni_ttm"][si],
                "fcf_yield": ts_mats["fcf_yield"][si],
                "deduct_ratio": ts_mats["deduct_ratio"][si],
                "ar_rev_diff": ts_mats["ar_rev_diff"][si],
                "gm_chg_qoq": ts_mats["gm_chg_qoq"][si],
                "inv_rev_scissors": ts_mats["inv_rev_scissors"][si],
                "cl_qoq": ts_mats["cl_qoq"][si],
                "dnp_yoy_q": ts_mats["dnp_yoy_q"][si],
                "rev_yoy_q": ts_mats["rev_yoy_q"][si],
                "roe_ttm": ts_mats["roe_ttm"][si],
                "peTTM_pit": pe_s[si],
                "pbMRQ": pb_s[si],
                "psTTM": ps_s[si],
                "peg_g3": ts_mats["peg_g3"][si],
                "pm_hold_cnt": pm_mats["pm_hold_cnt"][si],
                "pm_cnt_chg1q": pm_mats["pm_cnt_chg1q"][si],
                "fh_cnt_yoy": pm_mats["fh_cnt_yoy"][si],
                "fh_hp": pm_mats["fh_hp"][si],
                "ret_60d": ret_60d_s[si],
                "amt_surge": amt_surge_s[si],
            }
            sc = compute_cross_era_health_score(t_dict, sw2_s[si], sw2_ew_ret20_s[si], sw2_ma20_br_s[si], str(seasons_s[si]))
            p_m = cand & (sc >= 65.0)
            f_m = cand & (sc < 45.0)
            if p_m.sum() >= 3:
                r = fwd[60][si, p_m]
                ex = r - b60
                pass_ex.append(float(np.mean(ex)))
                pass_raw.append(float(np.mean(r)))
                pass_obs += int(p_m.sum())
                pass_win += int((ex > 0).sum())
                pass_c20 += int((r <= -0.20).sum())
                for j in np.flatnonzero(p_m):
                    s1n = sw1_list[sw1_s[si, j]] if 0 <= sw1_s[si, j] < len(sw1_list) else "OTHER"
                    if s1n in TMT_SW1:
                        pass_by_style["TMT"] += 1
                    elif s1n in PHARMA_SW1:
                        pass_by_style["PHARMA"] += 1
                    elif s1n in CONS_SW1:
                        pass_by_style["CONS"] += 1
                    elif s1n in CYC_RES_SW1:
                        pass_by_style["CYC_RES"] += 1
                    elif s1n in FIN_DIV_SW1:
                        pass_by_style["FIN_DIV"] += 1
                    else:
                        pass_by_style["OTHER"] += 1
            if f_m.sum() >= 3:
                r = fwd[60][si, f_m]
                ex = r - b60
                fail_ex.append(float(np.mean(ex)))
                fail_raw.append(float(np.mean(r)))
                fail_obs += int(f_m.sum())
                fail_win += int((ex > 0).sum())
                fail_c20 += int((r <= -0.20).sum())

        era_health_gate_results[era_name] = {
            "PASS_ge65": {
                "n_days": len(pass_ex),
                "n_obs": pass_obs,
                "exEW_60d_pct": round(float(np.mean(pass_ex) * 100.0), 2) if pass_ex else None,
                "raw_60d_pct": round(float(np.mean(pass_raw) * 100.0), 2) if pass_raw else None,
                "win_ex_pct": round(float(pass_win / pass_obs * 100.0), 1) if pass_obs else None,
                "crash20_pct": round(float(pass_c20 / pass_obs * 100.0), 1) if pass_obs else None,
                "style_mix": pass_by_style,
            },
            "FAIL_lt45": {
                "n_days": len(fail_ex),
                "n_obs": fail_obs,
                "exEW_60d_pct": round(float(np.mean(fail_ex) * 100.0), 2) if fail_ex else None,
                "raw_60d_pct": round(float(np.mean(fail_raw) * 100.0), 2) if fail_raw else None,
                "win_ex_pct": round(float(fail_win / fail_obs * 100.0), 1) if fail_obs else None,
                "crash20_pct": round(float(fail_c20 / fail_obs * 100.0), 1) if fail_obs else None,
            },
            "spread_PASS_minus_FAIL_pp": round(float((np.mean(pass_ex) - np.mean(fail_ex)) * 100.0), 2) if (pass_ex and fail_ex) else None,
        }

    peak = rss_mb()
    assert peak < 2000.0, f"Peak RSS {peak} MB exceeded 2.0 GB limit!"
    elapsed = round(time.time() - t0, 1)
    log(f"Finished [{tag}] in {elapsed}s, peak_rss={peak:.1f} MB (<2000 MB PASS)", log_fh)
    return {
        "meta": {
            "tag": tag,
            "cutoff": cutoff,
            "n_trading_days": int(T_ev),
            "n_sampled_days": int(S),
            "n_stocks": int(N),
            "elapsed_sec": elapsed,
            "peak_rss_mb": peak,
            "zero_lookahead_verified": True,
        },
        "pillar1_four_seasons_H20": p1_matrix,
        "pillar1_april_guillotine_ablation": april_guillotine_ablation,
        "pillar1_s2_tech_crash_pharma_rotation": s2_tech_crash_rotation,
        "pillar1_s3_oct_valuation_switch": s3_peg_switch,
        "pillar2_six_eras_dissection": era_dissection,
        "pillar2_cross_era_health_gate": era_health_gate_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("train", "oos", "merge"), required=True)
    args = ap.parse_args()
    mode = "w" if args.phase == "train" else "a"
    with open(LOG_PATH, mode, encoding="utf-8") as log_fh:
        if args.phase == "train":
            res = run_phase("2024-12-31", is_oos=False, log_fh=log_fh)
            TRAIN_TMP.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        elif args.phase == "oos":
            res = run_phase("2026-11-26", is_oos=True, log_fh=log_fh)
            OOS_TMP.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        elif args.phase == "merge":
            tr = json.loads(TRAIN_TMP.read_text(encoding="utf-8"))
            oo = json.loads(OOS_TMP.read_text(encoding="utf-8"))
            out = {
                "train_2016_2024_strict_pit": tr,
                "oos_2025_2026_non_tuned_structural_check": {
                    "meta": oo["meta"],
                    "pillar1_four_seasons_H20": oo["pillar1_four_seasons_H20"],
                    "pillar1_april_guillotine_ablation": oo["pillar1_april_guillotine_ablation"],
                    "pillar2_cross_era_health_gate": oo["pillar2_cross_era_health_gate"],
                },
                "max_process_peak_rss_mb": max(tr["meta"]["peak_rss_mb"], oo["meta"]["peak_rss_mb"]),
            }
            STATS_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
            TRAIN_TMP.unlink(missing_ok=True)
            OOS_TMP.unlink(missing_ok=True)
            log(f"Merged stats saved to {STATS_PATH} (max process RSS={out['max_process_peak_rss_mb']} MB)", log_fh)


if __name__ == "__main__":
    main()
