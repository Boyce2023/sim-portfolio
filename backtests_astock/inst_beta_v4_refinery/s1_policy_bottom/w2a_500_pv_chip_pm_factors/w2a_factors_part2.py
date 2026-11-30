#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w2a_factors_part2.py
Ultra-low-RSS (<1.3 GB in BOTH slice & cache_selected modes) strictly PIT factor engine for Domains 5-8 (256 factors):
  - Domain 5 (88): 3-Statement Forward Inflections, Earnings Preannouncement, D8 PEG/Valuation & PIT -U
  - Domain 6 (56): Margin Financing Leverage & Anti-Retail Relay Traps
  - Domain 7 (64): SW2/SW3 Sector Elasticity (Top-5 ex-mega-SOE), Oversold & Relative Strength
  - Domain 8 (48): Upside/Downside Beta Scissors (CSI300/ChiNext/STAR50), IVOL & Historical Rebound Elasticity
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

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

pa.set_cpu_count(1)
pa.set_io_thread_count(1)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2a_common import (
    DATA_DIR,
    PATCH_DIR,
    TMP_SLICE_DIR,
    W1_DIR,
    W2A_DIR,
    W2B_RAW,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    rolling_rank_pct,
    sel_rows,
    within_sw_rank_pct,
)

SW2014_P4 = {
    "1104": ("农林牧渔", "养殖业"), "1105": ("农林牧渔", "农业综合Ⅱ"), "1106": ("农林牧渔", "渔业"), "1107": ("农林牧渔", "种植业"),
    "2101": ("石油石化", "油气开采Ⅱ"), "2102": ("煤炭", "煤炭开采"), "2103": ("钢铁", "普钢"), "2104": ("石油石化", "油服工程"),
    "2201": ("石油石化", "炼化及贸易"), "2203": ("基础化工", "化学制品"), "2204": ("基础化工", "化学纤维"), "2205": ("基础化工", "塑料"),
    "2206": ("基础化工", "橡胶"), "2207": ("基础化工", "化学原料"), "2301": ("钢铁", "普钢"), "2302": ("钢铁", "特钢Ⅱ"),
    "2401": ("有色金属", "工业金属"), "2402": ("基础化工", "非金属材料Ⅱ"), "2405": ("有色金属", "小金属"),
    "2501": ("建筑材料", "水泥"), "2502": ("建筑装饰", "专业工程"), "2601": ("机械设备", "通用设备"), "2602": ("机械设备", "专用设备"),
    "2603": ("机械设备", "轨交设备Ⅱ"), "2604": ("电力设备", "电网设备"), "2605": ("机械设备", "工程机械"),
    "2701": ("电子", "半导体"), "2702": ("电子", "元件"), "2705": ("电子", "消费电子"), "2801": ("汽车", "乘用车"),
    "2802": ("汽车", "汽车零部件"), "2803": ("汽车", "汽车服务"), "3101": ("汽车", "商用车"), "3102": ("汽车", "汽车零部件"),
    "3103": ("国防军工", "航空装备Ⅱ"), "3104": ("汽车", "摩托车及其他"), "3201": ("通信", "通信设备"), "3202": ("计算机", "软件开发"),
    "3301": ("家用电器", "白色家电"), "3401": ("食品饮料", "白酒Ⅱ"), "3402": ("食品饮料", "饮料乳品"),
    "3403": ("食品饮料", "食品加工"), "3404": ("食品饮料", "调味发酵品Ⅱ"), "3501": ("纺织服饰", "纺织制造"), "3502": ("纺织服饰", "服装家纺"),
    "3601": ("轻工制造", "造纸"), "3602": ("轻工制造", "包装印刷"), "3603": ("轻工制造", "家居用品"), "3604": ("社会服务", "专业服务"),
    "3701": ("医药生物", "化学制药"), "3703": ("医药生物", "中药Ⅱ"), "3704": ("医药生物", "生物制品"),
    "3705": ("医药生物", "医疗器械"), "3706": ("医药生物", "医疗服务"), "4101": ("公用事业", "电力"),
    "4102": ("环保", "环境治理"), "4104": ("环保", "环保设备Ⅱ"), "4201": ("交通运输", "铁路公路"), "4202": ("交通运输", "航运港口"),
    "4203": ("交通运输", "航空机场"), "4204": ("交通运输", "航运港口"), "4205": ("交通运输", "物流"), "4206": ("交通运输", "铁路公路"),
    "4207": ("交通运输", "航空机场"), "4208": ("交通运输", "物流"), "4302": ("房地产", "房地产开发"),
    "4401": ("银行", "股份制银行Ⅱ"), "4402": ("非银金融", "保险Ⅱ"), "4403": ("非银金融", "证券Ⅱ"), "4404": ("非银金融", "多元金融"),
    "4501": ("商贸零售", "一般零售"), "4505": ("商贸零售", "贸易Ⅱ"), "4601": ("社会服务", "酒店餐饮"),
    "4602": ("社会服务", "旅游及景区"), "4603": ("社会服务", "专业服务"), "4604": ("社会服务", "教育"), "4605": ("社会服务", "专业服务"),
    "4701": ("通信", "通信服务"), "4702": ("传媒", "影视院线"), "4703": ("计算机", "IT服务Ⅱ"), "4704": ("传媒", "广告营销"),
    "4801": ("银行", "股份制银行Ⅱ"), "4903": ("非银金融", "证券Ⅱ"), "6203": ("建筑装饰", "装修装饰Ⅱ"), "6205": ("建筑装饰", "基础建设"),
    "6302": ("电力设备", "电机Ⅱ"), "6303": ("电力设备", "光伏设备"), "6304": ("电力设备", "电池"),
    "6401": ("机械设备", "通用设备"), "6402": ("机械设备", "专用设备"), "6403": ("机械设备", "自动化设备"), "6404": ("机械设备", "工程机械"),
    "7101": ("计算机", "计算机设备"), "7102": ("计算机", "软件开发"), "7201": ("传媒", "出版"), "7202": ("传媒", "游戏Ⅱ"),
    "7203": ("传媒", "影视院线"), "7301": ("通信", "通信服务"), "7302": ("通信", "通信设备"),
}
SW_P2 = {
    "11": "农林牧渔", "22": "基础化工", "23": "钢铁", "24": "有色金属", "27": "电子", "28": "汽车", "33": "家用电器",
    "34": "食品饮料", "35": "纺织服饰", "36": "轻工制造", "37": "医药生物", "41": "公用事业", "42": "交通运输",
    "43": "房地产", "45": "商贸零售", "46": "社会服务", "48": "银行", "49": "非银金融", "51": "综合", "61": "建筑材料",
    "62": "建筑装饰", "63": "电力设备", "64": "机械设备", "65": "国防军工", "71": "计算机", "72": "传媒",
    "73": "通信", "74": "煤炭", "75": "石油石化", "76": "环保", "77": "美容护理",
}


def _build_sw123_pit(ctx: dict, out_idx: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    dates_ev, cutoff, T_ev, N = ctx["dates_ev"], ctx["cutoff"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw = sw[sw["start_date"] <= cutoff].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1, s2, s3, icl = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["sw3"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1[i]) or not s1[i]:
            ic = icl[i]
            a, b = SW2014_P4.get(ic[:4], (SW_P2.get(ic[:2], "未知"), SW_P2.get(ic[:2], "未知")))
            s1[i], s2[i], s3[i] = a, b, b
    sw["sw1"], sw["sw2"], sw["sw3"] = s1, s2, s3
    sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)
    l1n = sorted(set(sw["sw1"].dropna()) | {"未知"})
    l2n = sorted(set(sw["sw2"].dropna()) | {"未知"})
    l3n = sorted(set(sw["sw3"].dropna()) | {"未知"})
    m1 = {k: i for i, k in enumerate(l1n)}
    m2 = {k: i for i, k in enumerate(l2n)}
    m3 = {k: i for i, k in enumerate(l3n)}
    sw1 = np.full((T_ev, N), m1["未知"], dtype=np.int16)
    sw2 = np.full((T_ev, N), m2["未知"], dtype=np.int16)
    sw3 = np.full((T_ev, N), m3["未知"], dtype=np.int16)
    for c6, g in sw.groupby("c6", sort=False):
        j = c6_j.get(c6)
        if j is None: continue
        for r in g.itertuples(index=False):
            pos = int(np.searchsorted(dates_ev, str(r.start_date)[:10], side="left"))
            if pos < T_ev:
                sw1[pos:, j] = m1.get(r.sw1, m1["未知"])
                sw2[pos:, j] = m2.get(r.sw2, m2["未知"])
                sw3[pos:, j] = m3.get(r.sw3, m3["未知"])
    vocab = {"sw1": l1n, "sw2": l2n, "sw3": l3n, "unk1": m1["未知"], "unk2": m2["未知"], "unk3": m3["未知"]}
    del sw
    o1, o2, o3 = sel_rows(sw1, out_idx).copy(), sel_rows(sw2, out_idx).copy(), sel_rows(sw3, out_idx).copy()
    del sw1, sw2, sw3; gc.collect()
    return o1, o2, o3, vocab


def _compute_core_chunked(ctx: dict, out_idx: np.ndarray | None) -> dict:
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    dates_all, bt, ck = ctx["dates_all"], ctx["bt"], ctx["col_keep"]
    ibse = int(np.searchsorted(dates_all, "2021-11-15"))

    ht_e = np.zeros((M, N), dtype=bool)
    trad_e = np.zeros((M, N), dtype=bool)
    dd60_e = np.full((M, N), np.nan, dtype=np.float32)
    dd120_e = np.full((M, N), np.nan, dtype=np.float32)
    amt_spk20_e = np.full((M, N), np.nan, dtype=np.float32)
    amt20_pre_e = np.full((M, N), np.nan, dtype=np.float32)

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    cl_mm = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    amt_mm = np.load(W2B_RAW / "amount.npy", mmap_mode="r")
    st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    dl_mm = np.load(W2B_RAW / "days_listed.npy", mmap_mode="r")

    for c0 in range(0, N, 1000):
        c1 = min(N, c0 + 1000); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        bse_ok = np.ones((T_all, c1 - c0), dtype=bool)
        if ibse > 0: bse_ok[:min(ibse, T_all), bt[c0:c1] == 2] = False
        ht_e[:, c0:c1] = sel_rows(ht_c[i16:], out_idx)
        trad_e[:, c0:c1] = sel_rows((ht_c & (~st_mm[:T_all, cols]) & (dl_mm[:T_all, cols] >= 60) & bse_ok & (cl_mm[:T_all, cols] >= 1.2))[i16:], out_idx)

        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        ac_ec = ac_ff[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            hi60 = pd.DataFrame(ac_ff).rolling(60, min_periods=20).max().to_numpy(np.float32)[i16:]
            hi120 = pd.DataFrame(ac_ff).rolling(120, min_periods=40).max().to_numpy(np.float32)[i16:]
            dd60_e[:, c0:c1] = sel_rows(np.where(hi60 > 0, -(ac_ec / hi60 - 1.0), np.nan), out_idx)
            dd120_e[:, c0:c1] = sel_rows(np.where(hi120 > 0, -(ac_ec / hi120 - 1.0), np.nan), out_idx)
            amt_c = amt_mm[:T_all, cols]
            amt_tr = np.where(ht_c & (amt_c > 0), amt_c, np.nan).astype(np.float32)
            a20p = pd.DataFrame(amt_tr).rolling(20, min_periods=10).mean().shift(1).to_numpy(np.float32)[i16:]
            amt20_pre_e[:, c0:c1] = sel_rows(a20p, out_idx)
            amt_spk20_e[:, c0:c1] = sel_rows(amt_c[i16:] / np.maximum(a20p, 1e4), out_idx)
        del ht_c, bse_ok, ac_ff, ac_ec, hi60, hi120, amt_c, amt_tr, a20p

    del ht_mm, cl_mm, ac_mm, amt_mm, st_mm, dl_mm; gc.collect()
    return {
        "ht_e": ht_e, "trad_e": trad_e, "dd60_e": dd60_e, "dd120_e": dd120_e,
        "amt20_pre_e": amt20_pre_e, "amt_spk20_e": amt_spk20_e,
        "rk_dd60": cs_rank_pct(dd60_e, trad_e), "rk_dd120": cs_rank_pct(dd120_e, trad_e),
        "rk_spk20": cs_rank_pct(amt_spk20_e, trad_e),
    }


def _compute_pit_unprofitable_star(ctx: dict, out_idx: np.ndarray | None) -> np.ndarray:
    cutoff, dates_all, codes = ctx["cutoff"], ctx["dates_all"], ctx["codes"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    c2j, ck = ctx["c6_to_j"], ctx["col_keep"]
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")

    is_kcb = np.array([str(c).startswith(("688", "689")) for c in codes], dtype=bool)
    is_cyb = np.array([str(c).startswith(("300", "301")) for c in codes], dtype=bool)
    i20_all = int(np.searchsorted(dates_all, "2020-08-24"))
    first_tr = np.full(N, T_all, dtype=np.int32)
    for j in range(N):
        if is_kcb[j] or is_cyb[j]:
            nz = np.flatnonzero(ht_mm[:T_all, ck[j]])
            if len(nz) > 0: first_tr[j] = int(nz[0])

    elig_j = np.flatnonzero(is_kcb | (is_cyb & (first_tr >= i20_all) & (first_tr < T_all)))
    elig_codes = {str(codes[j]) for j in elig_j}

    st = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet",
                         columns=["code", "report_date", "NOTICE_DATE", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT"])
    st["c6"] = st["code"].astype(str).str.zfill(6); st = st[st["c6"].isin(elig_codes)].copy()
    st["rd"] = st["report_date"].astype(str).str.slice(0, 10); st["ntc"] = st["NOTICE_DATE"].astype(str).str.slice(0, 10)
    st = st[st["ntc"] <= cutoff].copy()
    st["cj"] = st["c6"].map(c2j).astype(np.int32)
    st["avail_idx"] = np.searchsorted(dates_all, st["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    st["is_fy"] = st["rd"].str.endswith("-12-31")
    st = st.sort_values(["cj", "avail_idx", "rd"]).reset_index(drop=True)

    fn = pd.read_parquet(DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
                         columns=["SECURITY_CODE", "REPORTDATE", "NOTICE_DATE", "PARENT_NETPROFIT", "DEDUCT_BASIC_EPS", "BASIC_EPS"])
    fn["c6"] = fn["SECURITY_CODE"].astype(str).str.zfill(6); fn = fn[fn["c6"].isin(elig_codes)].copy()
    fn["rd"] = fn["REPORTDATE"].astype(str).str.slice(0, 10); fn["ntc"] = fn["NOTICE_DATE"].astype(str).str.slice(0, 10)
    fn = fn[fn["ntc"] <= cutoff].copy()
    fn["cj"] = fn["c6"].map(c2j).astype(np.int32)
    fn["avail_idx"] = np.searchsorted(dates_all, fn["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    fn["is_fy"] = fn["rd"].str.endswith("-12-31")
    fn = fn.sort_values(["cj", "avail_idx", "rd"]).reset_index(drop=True)

    st_g = {int(k): g for k, g in st.groupby("cj", sort=False)}
    fn_g = {int(k): g for k, g in fn.groupby("cj", sort=False)}
    pit_u = np.zeros((T_ev, N), dtype=np.int8)
    for j in elig_j:
        ft = int(first_tr[j])
        if ft >= T_all: continue
        list_yr = int(str(dates_all[ft])[:4])
        start_all = max(ft, i20_all if is_cyb[j] else 0)
        if start_all >= T_all: continue
        recs = []
        g_s = st_g.get(j)
        if g_s is not None:
            for r in g_s.itertuples(index=False):
                recs.append((int(r.avail_idx), str(r.rd), r.PARENT_NETPROFIT, r.DEDUCT_PARENT_NETPROFIT, bool(r.is_fy)))
        if not recs:
            g_f = fn_g.get(j)
            if g_f is not None:
                for r in g_f.itertuples(index=False):
                    d_fb = r.DEDUCT_BASIC_EPS if pd.notna(r.DEDUCT_BASIC_EPS) else r.BASIC_EPS
                    recs.append((int(r.avail_idx), str(r.rd), r.PARENT_NETPROFIT, d_fb, bool(r.is_fy)))
        if not recs: continue
        recs.sort(key=lambda x: (x[0], x[1]))
        cur_u, removed_u = False, False
        pre_fy = [r for r in recs if r[0] <= start_all and r[4]]
        pre_all = [r for r in recs if r[0] <= start_all]
        if pre_fy:
            _, _, p0, d0, _ = pre_fy[-1]
            if (pd.notna(p0) and p0 <= 0) or (pd.notna(d0) and d0 <= 0): cur_u = True
        elif pre_all:
            _, _, p0, d0, _ = pre_all[-1]
            if (pd.notna(p0) and p0 <= 0) or (pd.notna(d0) and d0 <= 0): cur_u = True
        cur_t = start_all
        for av, rd_s, p_v, d_v, is_fy_flag in [r for r in recs if r[0] > start_all]:
            if av >= T_all: break
            if cur_u and av > cur_t:
                lo_e, hi_e = max(0, cur_t - i16), max(0, av - i16)
                if hi_e > lo_e: pit_u[lo_e:hi_e, j] = 1
            cur_t = max(cur_t, av)
            if not removed_u:
                if not cur_u and not pre_fy and not pre_all:
                    if (pd.notna(p_v) and p_v <= 0) or (pd.notna(d_v) and d_v <= 0): cur_u = True
                elif cur_u and is_fy_flag and int(rd_s[:4]) >= list_yr - 1:
                    if pd.notna(p_v) and p_v > 0 and pd.notna(d_v) and d_v > 0: cur_u = False; removed_u = True
        if cur_u and cur_t < T_all:
            pit_u[max(0, cur_t - i16):, j] = 1
    out = sel_rows(pit_u, out_idx).copy()
    del st, fn, st_g, fn_g, pit_u, ht_mm; gc.collect()
    return out


def _build_domain5(ctx: dict, collector: FactorCollector, core: dict, sw2_e: np.ndarray, unk2: int, out_idx: np.ndarray | None) -> None:
    """Domain 5: Streaming 3-statement, Preannouncement, D8 PEG & PIT -U (88 factors)."""
    print("[Part2] Building Domain 5 (ThreeStmt_Preann_Valuation, 88 factors)...", flush=True)
    cutoff, dates_all = ctx["cutoff"], ctx["dates_all"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    c6_j = ctx["c6_to_j"]
    ht_e, trad_e = core["ht_e"], core["trad_e"]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    read_cols = [
        "code", "report_date", "NOTICE_DATE", "ORG_TYPE", "TOTAL_LIABILITIES", "TOTAL_PARENT_EQUITY",
        "MONETARYFUNDS", "ACCOUNTS_RECE", "PREPAYMENT", "INVENTORY", "contract_liab_eff", "FIXED_ASSET",
        "CIP", "GOODWILL", "TOTAL_OPERATE_INCOME", "OPERATE_INCOME", "OPERATE_COST", "RESEARCH_EXPENSE",
        "SALE_EXPENSE", "MANAGE_EXPENSE", "OPERATE_PROFIT", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT",
        "NETCASH_OPERATE", "CONSTRUCT_LONG_ASSET", "rev_yoy", "np_yoy", "contract_liab_yoy", "contract_liab_qoq",
    ]
    df = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=read_cols)
    df["ntc"] = df["NOTICE_DATE"].astype(str).str.slice(0, 10)
    df = df[df["ntc"] <= cutoff].copy()
    df["avail_idx"] = np.searchsorted(dates_all, df["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    df["cj"] = df["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    df = df[(df["avail_idx"] < T_all) & (df["cj"] >= 0)].copy()
    df["yr"] = df["report_date"].astype(str).str.slice(0, 4).astype(np.int32)
    df["qm"] = df["report_date"].astype(str).str.slice(5, 7).astype(np.int32) // 3
    df = df.sort_values(["cj", "avail_idx", "report_date"]).drop_duplicates(["cj", "avail_idx"], keep="last").reset_index(drop=True)

    metrics = [
        "cl_yoy", "cl_qoq", "cl_accel", "cl_to_rev_q", "cl_to_rev_chg_qoq", "cl_to_rev_chg_yoy",
        "prep_inv_to_cogs_q", "prep_inv_chg_qoq", "prep_yoy", "inv_yoy", "prep_inv_scissors",
        "inv_to_rev_chg_yoy", "stocking_quality_x_gm",
        "cip_yoy", "cip_qoq", "cip_to_fa", "cip_fa_turning", "fa_yoy",
        "capex_to_rev_ttm", "capex_to_rev_q", "capex_slope_4q", "capex_yoy", "rd_to_rev_ttm", "rd_to_rev_chg_yoy",
        "gm_q", "gm_chg_qoq", "gm_chg_yoy", "gm_8q_pos", "opm_q", "opm_chg_qoq", "opm_chg_yoy",
        "gm_sga_diff_q", "gm_sga_chg_yoy", "rev_yoy_q", "rev_accel_qoq", "rev_q_vs_ttm",
        "deduct_np_yoy_q", "deduct_np_accel_qoq", "np_to_rev_elast", "dbl_inflect_score", "roe_ttm", "roe_chg_yoy",
        "ocf_to_ni_ttm", "ocf_to_rev_ttm", "ocf_to_rev_chg_yoy", "fcf_to_rev_ttm", "fcf_improve_yoy",
        "ar_health_diff", "deduct_ratio", "neg_goodwill_to_eq",
        "_fcf_ttm_yuan", "_cash_yuan", "_net_cash_yuan", "_dnp_ttm_yi",
    ]
    n = len(df)
    res = {k: np.full(n, np.nan, dtype=np.float32) for k in metrics}
    res["dbl_inflect_score"] = np.zeros(n, dtype=np.float32)

    def _pct(cur, prv, floor=1e5, lo=-0.95, hi=5.0):
        return float(np.clip((cur - prv) / prv, lo, hi)) if (cur is not None and prv is not None and np.isfinite(cur) and np.isfinite(prv) and prv > floor) else np.nan
    def _sgn(cur, prv, floor=1e6, lo=-3.0, hi=6.0):
        return float(np.clip((cur - prv) / abs(prv), lo, hi)) if (cur is not None and prv is not None and np.isfinite(cur) and np.isfinite(prv) and abs(prv) > floor) else np.nan

    rev_ytd = df["OPERATE_INCOME"].where(df["OPERATE_INCOME"] > 0, df["TOTAL_OPERATE_INCOME"]).to_numpy(np.float64)
    cogs_ytd = df["OPERATE_COST"].to_numpy(np.float64); rd_ytd = df["RESEARCH_EXPENSE"].to_numpy(np.float64)
    sale_ytd = df["SALE_EXPENSE"].to_numpy(np.float64); mgmt_ytd = df["MANAGE_EXPENSE"].to_numpy(np.float64)
    op_ytd = df["OPERATE_PROFIT"].to_numpy(np.float64); np_ytd = df["PARENT_NETPROFIT"].to_numpy(np.float64)
    dnp_ytd = df["DEDUCT_PARENT_NETPROFIT"].to_numpy(np.float64); ocf_ytd = df["NETCASH_OPERATE"].to_numpy(np.float64)
    cap_ytd = df["CONSTRUCT_LONG_ASSET"].to_numpy(np.float64)
    cl_bs = df["contract_liab_eff"].to_numpy(np.float64); prep_bs = df["PREPAYMENT"].to_numpy(np.float64)
    inv_bs = df["INVENTORY"].to_numpy(np.float64); fa_bs = df["FIXED_ASSET"].to_numpy(np.float64)
    cip_bs = df["CIP"].to_numpy(np.float64); ar_bs = df["ACCOUNTS_RECE"].to_numpy(np.float64)
    gw_bs = df["GOODWILL"].to_numpy(np.float64); eq_bs = df["TOTAL_PARENT_EQUITY"].to_numpy(np.float64)
    cash_bs = df["MONETARYFUNDS"].to_numpy(np.float64); liab_bs = df["TOTAL_LIABILITIES"].to_numpy(np.float64)
    pre_ry, pre_ny = df["rev_yoy"].to_numpy(np.float64), df["np_yoy"].to_numpy(np.float64)
    pre_cly, pre_clq = df["contract_liab_yoy"].to_numpy(np.float64), df["contract_liab_qoq"].to_numpy(np.float64)
    c_arr, yrs, qms, orgs = df["cj"].to_numpy(np.int32), df["yr"].to_numpy(), df["qm"].to_numpy(), df["ORG_TYPE"].to_numpy()

    prev_c = -1; h_ytd, h_q, h_m = {}, {}, {}; gm_hist, stk = [], 0
    for i in range(n):
        c = int(c_arr[i])
        if c != prev_c: prev_c = c; h_ytd.clear(); h_q.clear(); h_m.clear(); gm_hist.clear(); stk = 0
        yr, qm = int(yrs[i]), int(qms[i]); is_gen = (orgs[i] == "通用")
        ytd = (rev_ytd[i], cogs_ytd[i], rd_ytd[i], sale_ytd[i], mgmt_ytd[i], op_ytd[i], np_ytd[i], dnp_ytd[i], ocf_ytd[i], cap_ytd[i])
        h_ytd[(yr, qm)] = ytd
        def _fq(k):
            if qm == 1: return ytd[k]
            p = h_ytd.get((yr, qm - 1))
            return (ytd[k] - p[k]) if (p is not None and np.isfinite(ytd[k]) and np.isfinite(p[k])) else np.nan
        def _ft(k):
            if qm == 4: return ytd[k]
            fy, sq = h_ytd.get((yr - 1, 4)), h_ytd.get((yr - 1, qm))
            if fy is not None and sq is not None and np.isfinite(ytd[k]) and np.isfinite(fy[k]) and np.isfinite(sq[k]):
                return ytd[k] + fy[k] - sq[k]
            return ytd[k] * (4.0 / qm) if np.isfinite(ytd[k]) else np.nan
        rq, cgq, rdq, slq, mgq, opq, npq, dnpq, ocfq, capq = [_fq(k) for k in range(10)]
        rt, _, rdt, _, _, _, npt, dnpt, ocft, capt = [_ft(k) for k in range(10)]
        pq = (yr - 1, 4) if qm == 1 else (yr, qm - 1)
        p1, p4 = h_m.get(pq, {}), h_m.get((yr - 1, qm), {})
        hq1, hq4 = h_q.get(pq), h_q.get((yr - 1, qm))

        gm_q = float(np.clip((rq - cgq) / rq, -0.5, 0.99)) if (is_gen and np.isfinite(rq) and rq > 1e5 and np.isfinite(cgq)) else np.nan
        opm_q = float(np.clip(opq / rq, -1.5, 1.0)) if (np.isfinite(rq) and rq > 1e5 and np.isfinite(opq)) else np.nan
        ryq = _pct(rq, hq4[0]) if hq4 is not None else np.nan
        if np.isnan(ryq) and np.isfinite(pre_ry[i]): ryq = float(np.clip(pre_ry[i], -0.95, 5.0))
        dnyq = _sgn(dnpq, hq4[2]) if hq4 is not None else np.nan
        if np.isnan(dnyq) and np.isfinite(pre_ny[i]): dnyq = float(np.clip(pre_ny[i], -3.0, 6.0))
        ryt = _pct(rt, p4.get("rt"))
        h_q[(yr, qm)] = (rq, cgq, dnpq, cl_bs[i], prep_bs[i], inv_bs[i], fa_bs[i], cip_bs[i], ar_bs[i], eq_bs[i], rt, capt)

        if is_gen:
            cly = _pct(cl_bs[i], hq4[3], 1e4, -0.95, 8.0) if hq4 else (float(np.clip(pre_cly[i], -0.95, 8.0)) if np.isfinite(pre_cly[i]) else np.nan)
            clq = _pct(cl_bs[i], hq1[3], 1e4, -0.95, 8.0) if hq1 else (float(np.clip(pre_clq[i], -0.95, 8.0)) if np.isfinite(pre_clq[i]) else np.nan)
            cl_r = float(np.clip(cl_bs[i] / rq, 0.0, 5.0)) if (np.isfinite(cl_bs[i]) and np.isfinite(rq) and rq > 1e5) else np.nan
            pi_r = float(np.clip(((prep_bs[i] if np.isfinite(prep_bs[i]) else 0.0) + (inv_bs[i] if np.isfinite(inv_bs[i]) else 0.0)) / cgq, 0.0, 15.0)) if (np.isfinite(cgq) and cgq > 1e5 and (np.isfinite(prep_bs[i]) or np.isfinite(inv_bs[i]))) else np.nan
            prpy = _pct(prep_bs[i], hq4[4], 1e4, -0.95, 8.0) if hq4 else np.nan
            invy = _pct(inv_bs[i], hq4[5], 1e4, -0.95, 8.0) if hq4 else np.nan
            inv_rv = float(np.clip(inv_bs[i] / rt, 0.0, 5.0)) if (np.isfinite(inv_bs[i]) and np.isfinite(rt) and rt > 1e5) else np.nan
            cipy = _pct(cip_bs[i], hq4[7], 1e4, -0.95, 8.0) if hq4 else np.nan
            cipq = _pct(cip_bs[i], hq1[7], 1e4, -0.95, 8.0) if hq1 else np.nan
            fay = _pct(fa_bs[i], hq4[6], 1e5, -0.8, 5.0) if hq4 else np.nan
            cip_fa = float(np.clip(cip_bs[i] / fa_bs[i], 0.0, 5.0)) if (np.isfinite(cip_bs[i]) and np.isfinite(fa_bs[i]) and fa_bs[i] > 1e5) else np.nan
            cap_rt = float(np.clip(capt / rt, 0.0, 2.0)) if (np.isfinite(capt) and np.isfinite(rt) and rt > 1e5) else np.nan
            cap_rq = float(np.clip(capq / rq, 0.0, 2.0)) if (np.isfinite(capq) and np.isfinite(rq) and rq > 1e5) else np.nan
            capy = _pct(capt, hq4[11], 1e4, -0.95, 5.0) if hq4 else np.nan
            rd_rt = float(np.clip(rdt / rt, 0.0, 0.8)) if (np.isfinite(rdt) and np.isfinite(rt) and rt > 1e5) else np.nan
            tot_exp_r = float(np.clip(((slq if np.isfinite(slq) else 0.0) + (mgq if np.isfinite(mgq) else 0.0) + (rdq if np.isfinite(rdq) else 0.0)) / rq, 0.0, 1.5)) if (np.isfinite(rq) and rq > 1e5) else np.nan
            gs_d = (gm_q - tot_exp_r) if (np.isfinite(gm_q) and np.isfinite(tot_exp_r)) else np.nan
            ary = _pct(ar_bs[i], hq4[8], 1e4, -0.95, 6.0) if hq4 else np.nan
        else:
            cly = clq = cl_r = pi_r = prpy = invy = inv_rv = cipy = cipq = fay = cip_fa = cap_rt = cap_rq = capy = rd_rt = gs_d = ary = np.nan

        ocf_ni = float(np.clip(ocft / npt, -5.0, 10.0)) if (np.isfinite(ocft) and np.isfinite(npt) and npt > 1e5) else np.nan
        ocf_rv = float(np.clip(ocft / rt, -1.5, 2.0)) if (np.isfinite(ocft) and np.isfinite(rt) and rt > 1e5) else np.nan
        fcf_y = (ocft - capt) if (np.isfinite(ocft) and np.isfinite(capt)) else np.nan
        fcf_rv = float(np.clip(fcf_y / rt, -2.0, 2.0)) if (np.isfinite(fcf_y) and np.isfinite(rt) and rt > 1e5) else np.nan
        ded_r = float(np.clip(dnpt / npt, -1.0, 2.0)) if (np.isfinite(dnpt) and np.isfinite(npt) and abs(npt) > 1e5) else np.nan
        avg_eq = (0.5 * (eq_bs[i] + hq4[9])) if (hq4 and np.isfinite(eq_bs[i]) and np.isfinite(hq4[9])) else eq_bs[i]
        roe_t = float(np.clip(npt / avg_eq, -1.0, 1.5)) if (np.isfinite(npt) and np.isfinite(avg_eq) and avg_eq > 1e5) else np.nan
        ngw = float(np.clip(-(gw_bs[i] if np.isfinite(gw_bs[i]) else 0.0) / eq_bs[i], -2.0, 0.0)) if (np.isfinite(eq_bs[i]) and eq_bs[i] > 1e5) else np.nan

        gm_qoq = (gm_q - p1["gm"]) if (np.isfinite(gm_q) and np.isfinite(p1.get("gm", np.nan))) else np.nan
        ry_acc = (ryq - p1["ryq"]) if (np.isfinite(ryq) and np.isfinite(p1.get("ryq", np.nan))) else np.nan
        dn_acc = (dnyq - p1["dnyq"]) if (np.isfinite(dnyq) and np.isfinite(p1.get("dnyq", np.nan))) else np.nan
        if np.isfinite(gm_q):
            gm_hist.append(gm_q); gm_w = gm_hist[-8:]
            gm8 = float((gm_q - min(gm_w)) / max(max(gm_w) - min(gm_w), 0.01)) if len(gm_w) >= 4 else np.nan
        else:
            gm8 = np.nan
        if np.isfinite(ry_acc) and np.isfinite(gm_qoq): stk = min(stk + 1, 6) if (ry_acc > 0 and gm_qoq > 0) else 0
        dbl_sc = float((1 if (np.isfinite(ry_acc) and ry_acc > 0) else 0) + (1 if (np.isfinite(gm_qoq) and gm_qoq > 0) else 0) + (1 if (np.isfinite(dn_acc) and dn_acc > 0) else 0) + 0.5 * stk)

        res["cl_yoy"][i] = cly; res["cl_qoq"][i] = clq
        res["cl_accel"][i] = (cly - p1["cly"]) if (np.isfinite(cly) and np.isfinite(p1.get("cly", np.nan))) else np.nan
        res["cl_to_rev_q"][i] = cl_r
        res["cl_to_rev_chg_qoq"][i] = (cl_r - p1["cl_r"]) if (np.isfinite(cl_r) and np.isfinite(p1.get("cl_r", np.nan))) else np.nan
        res["cl_to_rev_chg_yoy"][i] = (cl_r - p4["cl_r"]) if (np.isfinite(cl_r) and np.isfinite(p4.get("cl_r", np.nan))) else np.nan
        res["prep_inv_to_cogs_q"][i] = pi_r
        pi_qoq = (pi_r - p1["pi_r"]) if (np.isfinite(pi_r) and np.isfinite(p1.get("pi_r", np.nan))) else np.nan
        res["prep_inv_chg_qoq"][i] = pi_qoq
        res["prep_yoy"][i] = prpy; res["inv_yoy"][i] = invy
        res["prep_inv_scissors"][i] = (prpy - invy) if (np.isfinite(prpy) and np.isfinite(invy)) else np.nan
        res["inv_to_rev_chg_yoy"][i] = -(inv_rv - p4["inv_rv"]) if (np.isfinite(inv_rv) and np.isfinite(p4.get("inv_rv", np.nan))) else np.nan
        res["stocking_quality_x_gm"][i] = (pi_qoq if (np.isfinite(pi_qoq) and np.isfinite(gm_qoq) and gm_qoq > 0) else (0.0 if np.isfinite(pi_qoq) else np.nan))
        res["cip_yoy"][i] = cipy; res["cip_qoq"][i] = cipq; res["cip_to_fa"][i] = cip_fa; res["fa_yoy"][i] = fay
        if np.isfinite(cip_fa) and np.isfinite(p1.get("cip_fa", np.nan)):
            res["cip_fa_turning"][i] = -(cip_fa - p1["cip_fa"]) if (np.isfinite(fay) and fay > 0.05) else 0.0
        res["capex_to_rev_ttm"][i] = cap_rt; res["capex_to_rev_q"][i] = cap_rq
        res["capex_slope_4q"][i] = (cap_rt - p4["cap_rt"]) if (np.isfinite(cap_rt) and np.isfinite(p4.get("cap_rt", np.nan))) else np.nan
        res["capex_yoy"][i] = capy; res["rd_to_rev_ttm"][i] = rd_rt
        res["rd_to_rev_chg_yoy"][i] = (rd_rt - p4["rd_rt"]) if (np.isfinite(rd_rt) and np.isfinite(p4.get("rd_rt", np.nan))) else np.nan
        res["gm_sga_diff_q"][i] = gs_d
        res["gm_sga_chg_yoy"][i] = (gs_d - p4["gs_d"]) if (np.isfinite(gs_d) and np.isfinite(p4.get("gs_d", np.nan))) else np.nan
        res["gm_q"][i] = gm_q; res["gm_chg_qoq"][i] = gm_qoq
        res["gm_chg_yoy"][i] = (gm_q - p4["gm"]) if (np.isfinite(gm_q) and np.isfinite(p4.get("gm", np.nan))) else np.nan
        res["gm_8q_pos"][i] = gm8; res["opm_q"][i] = opm_q
        res["opm_chg_qoq"][i] = (opm_q - p1["opm"]) if (np.isfinite(opm_q) and np.isfinite(p1.get("opm", np.nan))) else np.nan
        res["opm_chg_yoy"][i] = (opm_q - p4["opm"]) if (np.isfinite(opm_q) and np.isfinite(p4.get("opm", np.nan))) else np.nan
        res["rev_yoy_q"][i] = ryq; res["rev_accel_qoq"][i] = ry_acc
        res["rev_q_vs_ttm"][i] = (ryq - ryt) if (np.isfinite(ryq) and np.isfinite(ryt)) else np.nan
        res["deduct_np_yoy_q"][i] = dnyq; res["deduct_np_accel_qoq"][i] = dn_acc
        res["np_to_rev_elast"][i] = (dnyq - ryq) if (np.isfinite(dnyq) and np.isfinite(ryq)) else np.nan
        res["dbl_inflect_score"][i] = dbl_sc
        res["ocf_to_ni_ttm"][i] = ocf_ni; res["ocf_to_rev_ttm"][i] = ocf_rv
        res["ocf_to_rev_chg_yoy"][i] = (ocf_rv - p4["ocf_rv"]) if (np.isfinite(ocf_rv) and np.isfinite(p4.get("ocf_rv", np.nan))) else np.nan
        res["fcf_to_rev_ttm"][i] = fcf_rv
        res["fcf_improve_yoy"][i] = (fcf_rv - p4["fcf_rv"]) if (np.isfinite(fcf_rv) and np.isfinite(p4.get("fcf_rv", np.nan))) else np.nan
        res["ar_health_diff"][i] = (ryq - ary) if (np.isfinite(ryq) and np.isfinite(ary)) else np.nan
        res["deduct_ratio"][i] = ded_r; res["roe_ttm"][i] = roe_t
        res["roe_chg_yoy"][i] = (roe_t - p4["roe_t"]) if (np.isfinite(roe_t) and np.isfinite(p4.get("roe_t", np.nan))) else np.nan
        res["neg_goodwill_to_eq"][i] = ngw; res["_fcf_ttm_yuan"][i] = fcf_y
        res["_cash_yuan"][i] = cash_bs[i] if np.isfinite(cash_bs[i]) else np.nan
        res["_net_cash_yuan"][i] = (cash_bs[i] - liab_bs[i]) if (np.isfinite(cash_bs[i]) and np.isfinite(liab_bs[i])) else np.nan
        res["_dnp_ttm_yi"][i] = np.float32(dnpt / 1e8) if np.isfinite(dnpt) else np.nan
        h_m[(yr, qm)] = {"rt": rt, "cly": cly, "cl_r": cl_r, "pi_r": pi_r, "inv_rv": inv_rv, "cip_fa": cip_fa,
                         "cap_rt": cap_rt, "rd_rt": rd_rt, "gs_d": gs_d, "gm": gm_q, "opm": opm_q, "ryq": ryq,
                         "dnyq": dnyq, "ocf_rv": ocf_rv, "fcf_rv": fcf_rv, "roe_t": roe_t}

    a_arr = df["avail_idx"].to_numpy(np.int32)
    brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))

    def _fill_daily(col_name: str) -> np.ndarray:
        vals = res[col_name]
        mat = np.full((T_all, N), np.nan, dtype=np.float32)
        for s, e in zip(starts, ends):
            j, ais, vs = int(c_arr[s]), a_arr[s:e], vals[s:e]
            for k in range(len(ais)):
                lo = int(ais[k])
                hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, lo + 220)
                if np.isfinite(vs[k]): mat[lo:hi, j] = vs[k]
        sub = sel_rows(mat[i16:], out_idx).copy()
        del mat
        return sub.astype(np.float32)

    keep_stmt = {}
    for col in metrics:
        if col.startswith("_"): continue
        mat = _fill_daily(col)
        collector.add(f"d5_{col}", "D5_ThreeStmt_Preann_Valuation", _m(mat))
        if col in ("cl_yoy", "gm_chg_qoq", "rev_yoy_q", "deduct_np_yoy_q"):
            keep_stmt[col] = mat
        else:
            del mat

    tmv_e = load_raw_slice(ctx, "total_mv_yi", eval_only=True, out_idx=out_idx)
    fcf_y = _fill_daily("_fcf_ttm_yuan")
    with np.errstate(divide="ignore", invalid="ignore"):
        fcf_yield = np.where((tmv_e > 0) & np.isfinite(fcf_y), np.clip(fcf_y / (tmv_e * 1e8), -0.5, 0.5), np.nan).astype(np.float32)
    collector.add("d5_fcf_yield_mv", "D5_ThreeStmt_Preann_Valuation", _m(fcf_yield)); del fcf_y

    cash_y = _fill_daily("_cash_yuan")
    with np.errstate(divide="ignore", invalid="ignore"):
        collector.add("d5_cash_to_mv", "D5_ThreeStmt_Preann_Valuation", _m(np.where((tmv_e > 0) & np.isfinite(cash_y), np.clip(cash_y / (tmv_e * 1e8), 0.0, 2.0), np.nan)))
    del cash_y

    ncash_y = _fill_daily("_net_cash_yuan")
    with np.errstate(divide="ignore", invalid="ignore"):
        collector.add("d5_net_cash_to_mv", "D5_ThreeStmt_Preann_Valuation", _m(np.where((tmv_e > 0) & np.isfinite(ncash_y), np.clip(ncash_y / (tmv_e * 1e8), -3.0, 1.5), np.nan)))
    del ncash_y

    dnp_ttm_yi = _fill_daily("_dnp_ttm_yi")
    del df, res; gc.collect()

    def _inv(arr, lo, hi, pos=False):
        with np.errstate(divide="ignore", invalid="ignore"):
            v = np.where(np.isfinite(arr) & ((arr > 0) if pos else (arr != 0)), 1.0 / arr, np.nan)
        return np.clip(v, lo, hi).astype(np.float32)

    def _sw2_med_diff(mat):
        out = np.full((M, N), np.nan, dtype=np.float32)
        for t in range(M):
            cols = np.flatnonzero(trad_e[t] & np.isfinite(mat[t]) & (sw2_e[t] != unk2))
            if len(cols) < 4: continue
            s = pd.Series(mat[t, cols]).groupby(sw2_e[t, cols])
            out[t, cols] = np.where(s.transform("count").to_numpy() >= 4, mat[t, cols] - s.transform("median").to_numpy(), np.nan).astype(np.float32)
        return out

    ht_full_e = load_raw_slice(ctx, "has_trade", eval_only=True)
    pe_full = load_raw_slice(ctx, "peTTM", eval_only=True)
    ep_full = _inv(pe_full, -0.5, 0.5, False); del pe_full
    ep_e = sel_rows(ep_full, out_idx).copy()
    collector.add("d5_ep_ttm", "D5_ThreeStmt_Preann_Valuation", _m(ep_e))
    ep_pct3 = sel_rows((1.0 - rolling_rank_pct(np.where(ht_full_e, ep_full, np.nan), 720, min_p=80)).astype(np.float32), out_idx)
    collector.add("d5_ep_ttm_pct_3y", "D5_ThreeStmt_Preann_Valuation", _m(ep_pct3)); del ep_full, ep_pct3
    collector.add("d5_ep_vs_sw2_med", "D5_ThreeStmt_Preann_Valuation", _m(_sw2_med_diff(ep_e)))

    pe_p = load_raw_slice(ctx, "peTTM_pit", eval_only=True, out_idx=out_idx)
    collector.add("d5_ep_pit", "D5_ThreeStmt_Preann_Valuation", _m(_inv(pe_p, -0.5, 0.5, False))); del pe_p

    pb_full = load_raw_slice(ctx, "pbMRQ", eval_only=True)
    bp_full = _inv(pb_full, -0.5, 2.0, False); del pb_full
    bp_e = sel_rows(bp_full, out_idx).copy()
    collector.add("d5_bp_mrq", "D5_ThreeStmt_Preann_Valuation", _m(bp_e))
    bp_pct3 = sel_rows((1.0 - rolling_rank_pct(np.where(ht_full_e, bp_full, np.nan), 720, min_p=80)).astype(np.float32), out_idx)
    collector.add("d5_bp_mrq_pct_3y", "D5_ThreeStmt_Preann_Valuation", _m(bp_pct3)); del bp_full, bp_e, bp_pct3, ht_full_e

    pcf = load_raw_slice(ctx, "pcfNcfTTM", eval_only=True, out_idx=out_idx)
    collector.add("d5_cfp_ttm", "D5_ThreeStmt_Preann_Valuation", _m(_inv(pcf, -1.0, 1.0, False))); del pcf

    ps = load_raw_slice(ctx, "psTTM", eval_only=True, out_idx=out_idx)
    sp_e = _inv(ps, 0.0, 5.0, True)
    rev_yoy_pct = keep_stmt["rev_yoy_q"] * 100.0
    collector.add("d5_sp_ttm", "D5_ThreeStmt_Preann_Valuation", _m(sp_e))
    pg3_rev = np.where((sp_e > 0) & np.isfinite(rev_yoy_pct), np.clip((np.clip(rev_yoy_pct, 1.0, 300.0) * sp_e) / 100.0, 0.0, 20.0), np.nan).astype(np.float32)
    collector.add("d5_peg_g3_rev_inv", "D5_ThreeStmt_Preann_Valuation", _m(pg3_rev)); del pg3_rev, sp_e
    rev_ps_scis = (cs_rank_pct(rev_yoy_pct, trad_e) - cs_rank_pct(np.where(ps > 0, ps, np.nan), trad_e)).astype(np.float32)
    collector.add("d5_rev_vs_ps_scissors", "D5_ThreeStmt_Preann_Valuation", _m(rev_ps_scis)); del ps; gc.collect()

    pred = pd.read_parquet(DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet")
    pred["c6"] = pred["SECURITY_CODE"].astype(str).str.zfill(6)
    pred["ntc"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred["rpt"] = pd.to_datetime(pred["REPORT_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[pred["ntc"] <= cutoff].copy()
    pred["ai"] = np.searchsorted(dates_all, pred["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
    pred["cj"] = pred["c6"].map(c6_j).fillna(-1).astype(np.int32)
    pred = pred[(pred["ai"] < T_all) & (pred["cj"] >= 0)].copy()
    pred["amp_mid"] = ((pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0).fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"])
    pred["amt_mid"] = ((pred["PREDICT_AMT_LOWER"] + pred["PREDICT_AMT_UPPER"]) / 2.0).fillna(pred["PREDICT_AMT_LOWER"]).fillna(pred["PREDICT_AMT_UPPER"])
    pred["tight"] = 1.0 / (1.0 + (pred["ADD_AMP_UPPER"] - pred["ADD_AMP_LOWER"]).abs().fillna(50.0) / np.maximum(pred["amp_mid"].abs().fillna(20.0), 20.0))
    prio = {"归属于上市公司股东的净利润": 0, "净利润": 1, "扣除非经常性损益后的净利润": 2}
    p_np = pred[pred["PREDICT_FINANCE"].isin(prio.keys())].copy()
    p_np["_pr"] = p_np["PREDICT_FINANCE"].map(prio).astype(np.int8)
    p_np = p_np.sort_values(["cj", "ai", "_pr", "rpt"]).drop_duplicates(["cj", "ai"], keep="first").reset_index(drop=True)

    ts = pd.read_parquet(DATA_DIR / "a_three_statements_pit_2015_2026.parquet", columns=["code", "report_date", "NOTICE_DATE", "PARENT_NETPROFIT"])
    ts = ts[ts["NOTICE_DATE"] <= cutoff].copy()
    ts["ai"] = np.searchsorted(dates_all, ts["NOTICE_DATE"].to_numpy("<U10"), side="right").astype(np.int32)
    ts["cj"] = ts["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    ts = ts[(ts["ai"] < T_all) & (ts["cj"] >= 0) & ts["report_date"].str.endswith("12-31")].sort_values(["ai", "cj", "report_date"]).drop_duplicates(["cj", "ai"], keep="last")
    p_np = pd.merge_asof(p_np.sort_values(["ai", "cj"]), ts[["cj", "ai", "PARENT_NETPROFIT"]].rename(columns={"PARENT_NETPROFIT": "last_fy_np"}).sort_values(["ai", "cj"]), on="ai", by="cj", direction="backward")
    qm = p_np["rpt"].str.slice(5, 7).astype(np.int32) // 3
    rest = np.where(qm == 4, 0.0, p_np["last_fy_np"].fillna(0.0) - p_np["PREYEAR_SAME_PERIOD"].fillna(0.0))
    p_np["imp_np"] = np.where(qm == 4, p_np["amt_mid"], np.where(p_np["last_fy_np"].notna() & p_np["PREYEAR_SAME_PERIOD"].notna(), p_np["amt_mid"] + rest, p_np["amt_mid"] * (4.0 / np.maximum(qm, 1))))
    p_np = p_np.sort_values(["cj", "ai", "rpt"]).reset_index(drop=True)
    p_np["rev_slope"] = np.clip(p_np["amp_mid"] - p_np.groupby("cj")["amp_mid"].shift(1), -300.0, 300.0)
    POS, SPOS, NEG = {"预增", "略增", "扭亏", "续盈", "减亏"}, {"预增", "扭亏"}, {"预减", "略减", "首亏", "续亏", "增亏"}
    p_np["is_pos"] = p_np["PREDICT_TYPE"].isin(POS).astype(np.float32)
    p_np["is_spos"] = p_np["PREDICT_TYPE"].isin(SPOS).astype(np.float32)
    p_np["is_neg"] = p_np["PREDICT_TYPE"].isin(NEG).astype(np.float32)
    p_np["net_sc"] = np.where(p_np["is_spos"] > 0, 1.0, np.where(p_np["is_pos"] > 0, 0.5, np.where(p_np["is_neg"] > 0, -1.0, 0.0))).astype(np.float32)

    def _fill_ev(sub, col, win, default=0.0, clp=None):
        m = np.full((T_all, N), default, dtype=np.float32)
        for cj, g in sub.groupby("cj", sort=False):
            ais = g["ai"].to_numpy(np.int32)
            vs = g[col].to_numpy(np.float32) if col else np.ones(len(ais), dtype=np.float32)
            if clp is not None: vs = np.clip(vs, clp[0], clp[1])
            for k in range(len(ais)):
                hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, int(ais[k]) + win)
                if np.isfinite(vs[k]): m[int(ais[k]):hi, int(cj)] = vs[k]
        sub_o = sel_rows(m[i16:], out_idx).copy()
        del m
        return sub_o

    pos60 = _fill_ev(p_np[p_np["is_pos"] > 0], None, 60, 0.0)
    collector.add("d5_pre_pos_60d", "D5_ThreeStmt_Preann_Valuation", _m(pos60))
    collector.add("d5_pre_turnaround_60d", "D5_ThreeStmt_Preann_Valuation", _m(((pos60 > 0.5) & np.isfinite(dnp_ttm_yi) & (dnp_ttm_yi <= 0.0)).astype(np.float32)))
    del pos60
    collector.add("d5_pre_strong_pos_60d", "D5_ThreeStmt_Preann_Valuation", _m(_fill_ev(p_np[p_np["is_spos"] > 0], None, 60, 0.0)))
    collector.add("d5_pre_neg_60d_neg", "D5_ThreeStmt_Preann_Valuation", _m(-_fill_ev(p_np[p_np["is_neg"] > 0], None, 60, 0.0)))
    collector.add("d5_pre_net_score_60d", "D5_ThreeStmt_Preann_Valuation", _m(_fill_ev(p_np, "net_sc", 60, 0.0)))
    amp90 = _fill_ev(p_np, "amp_mid", 90, np.nan, (-150, 500))
    collector.add("d5_pre_amp_mid_90d", "D5_ThreeStmt_Preann_Valuation", _m(amp90))
    collector.add("d5_pre_surprise_vs_ttm", "D5_ThreeStmt_Preann_Valuation", _m(np.clip(amp90 - keep_stmt["deduct_np_yoy_q"] * 100.0, -300.0, 500.0)))
    collector.add("d5_pre_amp_lower_90d", "D5_ThreeStmt_Preann_Valuation", _m(_fill_ev(p_np, "ADD_AMP_LOWER", 90, np.nan, (-150, 500))))
    collector.add("d5_pre_tightness_90d", "D5_ThreeStmt_Preann_Valuation", _m(_fill_ev(p_np, "tight", 90, np.nan)))
    collector.add("d5_pre_up_revision_slope", "D5_ThreeStmt_Preann_Valuation", _m(_fill_ev(p_np, "rev_slope", 90, np.nan)))

    fresh = np.zeros((T_all, N), dtype=np.float32)
    for cj, g in p_np.groupby("cj", sort=False):
        ais, ns = g["ai"].to_numpy(np.int32), g["net_sc"].to_numpy(np.float32)
        for k in range(len(ais)):
            lo = int(ais[k]); hi = min(int(ais[k + 1]) if k + 1 < len(ais) else T_all, lo + 90)
            fresh[lo:hi, int(cj)] = np.exp(-np.arange(hi - lo, dtype=np.float32) / 20.0) * np.sign(ns[k])
    collector.add("d5_pre_freshness_decay", "D5_ThreeStmt_Preann_Valuation", _m(sel_rows(fresh[i16:], out_idx))); del fresh

    imp_np_e = _fill_ev(p_np, "imp_np", 90, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        imp_ep = np.where((tmv_e > 0) & np.isfinite(imp_np_e), np.clip(imp_np_e / (tmv_e * 1e8), -0.5, 0.5), np.nan).astype(np.float32)
    del imp_np_e, pred, p_np, ts, tmv_e; gc.collect()
    collector.add("d5_pre_implied_ep", "D5_ThreeStmt_Preann_Valuation", _m(imp_ep))
    collector.add("d5_pre_implied_peg_inv", "D5_ThreeStmt_Preann_Valuation", _m(np.where((imp_ep > 0) & np.isfinite(amp90), np.clip(np.clip(amp90, 1.0, 300.0) * imp_ep / 100.0, 0.0, 20.0), np.nan)))
    collector.add("d5_pre_implied_ep_vs_act", "D5_ThreeStmt_Preann_Valuation", _m(imp_ep - ep_e))
    del imp_ep

    dnp_yoy_pct = keep_stmt["deduct_np_yoy_q"] * 100.0
    g3c = np.clip(dnp_yoy_pct, 1.0, 300.0)
    g1c = np.where(np.isfinite(amp90) & (amp90 >= 5.0), np.clip(amp90, 5.0, 300.0), g3c)
    pg3 = np.where((ep_e > 0) & np.isfinite(dnp_yoy_pct), np.clip((g3c * ep_e) / 100.0, 0.0, 20.0), np.nan).astype(np.float32)
    pg1 = np.where((ep_e > 0) & np.isfinite(g1c), np.clip((g1c * ep_e) / 100.0, 0.0, 20.0), np.nan).astype(np.float32)
    collector.add("d5_peg_g3_inv", "D5_ThreeStmt_Preann_Valuation", _m(pg3))
    collector.add("d5_peg_g1_inv", "D5_ThreeStmt_Preann_Valuation", _m(pg1))
    collector.add("d5_peg_g3_vs_sw2_med", "D5_ThreeStmt_Preann_Valuation", _m(_sw2_med_diff(pg3)))
    del ep_e, amp90, dnp_yoy_pct, g3c, g1c, pg3

    pit_u_star = _compute_pit_unprofitable_star(ctx, out_idx)
    not_u = (1.0 - pit_u_star.astype(np.float32))
    prof_clean = ((pit_u_star == 0) & np.isfinite(dnp_ttm_yi) & (dnp_ttm_yi > 0.0)).astype(np.float32)
    collector.add("d5_not_pit_u_star", "D5_ThreeStmt_Preann_Valuation", _m(not_u), granularity="binary")
    collector.add("d5_profitable_clean_flag", "D5_ThreeStmt_Preann_Valuation", _m(prof_clean), granularity="binary")
    collector.add("d5_ix_clean_profit_x_dd120", "D5_ThreeStmt_Preann_Valuation", _m(prof_clean * core["dd120_e"]))
    collector.add("d5_ix_peg_g1_x_dd120", "D5_ThreeStmt_Preann_Valuation", _m(cs_rank_pct(pg1, trad_e) * core["rk_dd120"]))
    collector.add("d5_ix_cl_yoy_x_dd60", "D5_ThreeStmt_Preann_Valuation", _m(cs_rank_pct(keep_stmt["cl_yoy"], trad_e) * core["rk_dd60"]))
    collector.add("d5_ix_gm_inflect_x_dd120", "D5_ThreeStmt_Preann_Valuation", _m(cs_rank_pct(keep_stmt["gm_chg_qoq"], trad_e) * core["rk_dd120"]))
    collector.add("d5_ix_rev_ps_scis_x_dd120", "D5_ThreeStmt_Preann_Valuation", _m(cs_rank_pct(rev_ps_scis, trad_e) * core["rk_dd120"]))
    collector.add("d5_ix_fcf_yield_x_dd120", "D5_ThreeStmt_Preann_Valuation", _m(cs_rank_pct(fcf_yield, trad_e) * core["rk_dd120"]))
    del pit_u_star, not_u, prof_clean, dnp_ttm_yi, pg1, keep_stmt, rev_ps_scis, fcf_yield
    gc.collect()
    check_mem("Part2_Domain5")


def _load_margin_cols(ctx: dict, cols: list[str]) -> dict[str, np.ndarray]:
    cutoff, dates_all, codes = ctx["cutoff"], ctx["dates_all"], ctx["codes"]
    T_all, N = ctx["T_all"], ctx["N"]
    c_ord = np.argsort(codes); c_sorted = codes[c_ord]
    mats = {c: np.full((T_all, N), np.nan, dtype=np.float32) for c in cols}
    for b in pq.ParquetFile(DATA_DIR / "a_margin_pit_2015_2026.parquet").iter_batches(batch_size=250_000, columns=["pit_avail_date", "code"] + cols):
        df = b.to_pandas(); df = df[df["pit_avail_date"] <= cutoff]
        if df.empty: continue
        da, ca = df["pit_avail_date"].to_numpy("<U10"), df["code"].to_numpy("<U6")
        ri, cp = np.searchsorted(dates_all, da), np.searchsorted(c_sorted, ca)
        ok = (ri < T_all) & (cp < N) & (dates_all[np.minimum(ri, T_all - 1)] == da) & (c_sorted[np.minimum(cp, N - 1)] == ca)
        if ok.any():
            r_i, c_i = ri[ok].astype(np.int32), c_ord[cp[ok]].astype(np.int32)
            for c in cols: mats[c][r_i, c_i] = df[c].to_numpy(np.float32)[ok]
        del df, da, ca; pa.default_memory_pool().release_unused()
    gc.collect()
    return mats


def _build_domain6(ctx: dict, collector: FactorCollector, core: dict, sw2_e: np.ndarray, unk2: int, out_idx: np.ndarray | None) -> None:
    """Domain 6: Margin Financing & Anti-Retail Relay (56 factors)."""
    print("[Part2] Building Domain 6 (Margin_Leverage_AntiRetail, 56 factors)...", flush=True)
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    dates_all, tickers, bt, ck = ctx["dates_all"], ctx["tickers"], ctx["bt"], ctx["col_keep"]
    ht_e, trad_e = core["ht_e"], core["trad_e"]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    m1 = _load_margin_cols(ctx, ["rzye", "rqye", "rzyezb"])
    rzye_ff = pd.DataFrame(m1.pop("rzye")).ffill(limit=3).to_numpy(np.float32)
    rqye_ff = pd.DataFrame(m1.pop("rqye")).ffill(limit=3).to_numpy(np.float32)
    zb_e = sel_rows(pd.DataFrame(m1.pop("rzyezb")).ffill(limit=3).to_numpy(np.float32)[i16:], out_idx).copy()
    del m1; gc.collect()

    rzye_e = sel_rows(rzye_ff[i16:], out_idx).copy()
    rqye_e = sel_rows(rqye_ff[i16:], out_idx).copy(); del rqye_ff
    is_marg_elig = np.isfinite(rzye_e).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        rz_rq = np.where(np.isfinite(rzye_e), np.log1p(np.maximum(rzye_e, 0.0) / np.maximum(rqye_e, 1e5)), np.nan).astype(np.float32)
        neg_rq = np.where(rzye_e > 1e6, -np.clip(np.nan_to_num(rqye_e, nan=0.0) / rzye_e, 0.0, 0.5), np.nan).astype(np.float32)
    del rqye_e
    rz_overheat = np.where(np.isfinite(zb_e), -np.maximum(zb_e - 8.0, 0.0), np.nan).astype(np.float32)

    collector.add("d6_rzye_ratio_fmv", "D6_Margin_Leverage_AntiRetail", _m(zb_e))
    collector.add("d6_rzye_log", "D6_Margin_Leverage_AntiRetail", _m(np.log1p(np.maximum(rzye_e, 0.0) / 1e8)))
    collector.add("d6_is_margin_elig", "D6_Margin_Leverage_AntiRetail", _m(is_marg_elig), granularity="binary")
    collector.add("d6_rz_rq_ratio", "D6_Margin_Leverage_AntiRetail", _m(rz_rq)); del rz_rq
    collector.add("d6_neg_rqye_rzye", "D6_Margin_Leverage_AntiRetail", _m(neg_rq)); del neg_rq
    collector.add("d6_rz_overheat_crowd_neg", "D6_Margin_Leverage_AntiRetail", _m(rz_overheat))
    collector.add("d6_ix_rzye_fmv_x_noncrowd", "D6_Margin_Leverage_AntiRetail", _m(cs_rank_pct(zb_e, trad_e) * cs_rank_pct(rz_overheat, trad_e)))
    del rz_overheat

    chg5 = None
    for w in (5, 10, 20, 60, 120):
        prv = lag_mat(rzye_ff, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            chg = sel_rows(np.where((prv > 1e6) & np.isfinite(rzye_ff), np.clip(rzye_ff / prv - 1.0, -0.8, 3.0), np.nan)[i16:], out_idx).astype(np.float32)
        del prv
        collector.add(f"d6_rzye_chg_{w}d", "D6_Margin_Leverage_AntiRetail", _m(chg))
        if w == 5: chg5 = chg
        elif w == 20:
            collector.add("d6_rzye_chg20_sw2_pct", "D6_Margin_Leverage_AntiRetail", _m(within_sw_rank_pct(chg, sw2_e, trad_e, unk2, 4)))
            del chg
        else:
            del chg

    collector.add("d6_rzye_250d_pct", "D6_Margin_Leverage_AntiRetail", _m(sel_rows(rolling_rank_pct(rzye_ff, 250, min_p=60)[i16:], out_idx)))
    r120m = np.empty((M, N), dtype=np.float32)
    for c0 in range(0, N, 1000):
        c1 = min(N, c0 + 1000)
        r120m[:, c0:c1] = sel_rows(pd.DataFrame(rzye_ff[:, c0:c1]).rolling(120, min_periods=40).max().to_numpy(np.float32)[i16:], out_idx)
    with np.errstate(divide="ignore", invalid="ignore"):
        rzye_hi_ratio = np.where(r120m > 1e6, rzye_e / r120m, np.nan).astype(np.float32)
    delev_done = np.where(np.isfinite(rzye_hi_ratio) & np.isfinite(chg5), np.where(chg5 > -0.015, 1.0 - rzye_hi_ratio, 0.0), np.nan).astype(np.float32)
    collector.add("d6_rzye_to_hi120", "D6_Margin_Leverage_AntiRetail", _m(rzye_hi_ratio))
    collector.add("d6_rzye_delev_done", "D6_Margin_Leverage_AntiRetail", _m(delev_done))
    collector.add("d6_ix_delev_x_dd120", "D6_Margin_Leverage_AntiRetail", _m(cs_rank_pct(delev_done, trad_e) * core["rk_dd120"]))
    del r120m, rzye_hi_ratio, delev_done, chg5, rzye_ff

    amt_all = load_raw_slice(ctx, "amount")
    amt_lag1 = lag_mat(amt_all, 1); del amt_all
    amt_5_s = np.empty((M, N), dtype=np.float32)
    amt_20_s = np.empty((M, N), dtype=np.float32)
    for c0 in range(0, N, 1000):
        c1 = min(N, c0 + 1000)
        df_al = pd.DataFrame(amt_lag1[:, c0:c1])
        amt_5_s[:, c0:c1] = sel_rows(df_al.rolling(5, min_periods=3).sum().to_numpy(np.float32)[i16:], out_idx)
        amt_20_s[:, c0:c1] = sel_rows(df_al.rolling(20, min_periods=10).sum().to_numpy(np.float32)[i16:], out_idx)
    collector.add("d6_rzye_to_amt20", "D6_Margin_Leverage_AntiRetail", _m(np.where(amt_20_s > 1e5, np.clip(rzye_e / np.maximum(amt_20_s, 1e6), 0.0, 20.0), np.nan)))
    del rzye_e; gc.collect()

    m2 = _load_margin_cols(ctx, ["rzjme", "rzmre"])
    rzjme, rzmre = m2.pop("rzjme"), m2.pop("rzmre"); del m2
    fmv_lag1_e = sel_rows(lag_mat(load_raw_slice(ctx, "float_mv_yi"), 1)[i16:], out_idx) * 1e8
    r1_e = load_raw_slice(ctx, "ret_1d", eval_only=True, out_idx=out_idx)
    rk_r1 = cs_rank_pct(r1_e, trad_e)

    rz5 = rz20 = None
    for w, clp in [(1, 0.05), (5, 0.10), (10, 0.15), (20, 0.25), (60, 0.40)]:
        if w == 1:
            s_j = sel_rows(rzjme[i16:], out_idx)
        else:
            s_j = np.empty((M, N), dtype=np.float32)
            for c0 in range(0, N, 1000):
                c1 = min(N, c0 + 1000)
                s_j[:, c0:c1] = sel_rows(pd.DataFrame(rzjme[:, c0:c1]).rolling(w, min_periods=max(2, w // 2)).sum().to_numpy(np.float32)[i16:], out_idx)
        mat_w = np.where(fmv_lag1_e > 1e6, np.clip(s_j / fmv_lag1_e, -clp, clp), np.nan).astype(np.float32)
        collector.add(f"d6_rzjme_{w}d_fmv", "D6_Margin_Leverage_AntiRetail", _m(mat_w))
        if w == 5:
            rz5 = mat_w
            with np.errstate(divide="ignore", invalid="ignore"):
                collector.add("d6_rzjme_5d_amt5", "D6_Margin_Leverage_AntiRetail", _m(np.where(amt_5_s > 1e6, np.clip(s_j / amt_5_s, -0.3, 0.3), np.nan)))
            collector.add("d6_ix_rzjme5_x_t0_ret", "D6_Margin_Leverage_AntiRetail", _m(cs_rank_pct(mat_w, trad_e) * rk_r1))
            collector.add("d6_rzjme_5d_sw2_pct", "D6_Margin_Leverage_AntiRetail", _m(within_sw_rank_pct(mat_w, sw2_e, trad_e, unk2, 4)))
        elif w == 20:
            rz20 = mat_w
            with np.errstate(divide="ignore", invalid="ignore"):
                collector.add("d6_rzjme_20d_amt20", "D6_Margin_Leverage_AntiRetail", _m(np.where(amt_20_s > 1e6, np.clip(s_j / amt_20_s, -0.2, 0.2), np.nan)))
            collector.add("d6_ix_rzjme20_x_dd60", "D6_Margin_Leverage_AntiRetail", _m(cs_rank_pct(mat_w, trad_e) * core["rk_dd60"]))
        else:
            del mat_w
        del s_j
    collector.add("d6_rz_accel_5_20", "D6_Margin_Leverage_AntiRetail", _m(rz5 - rz20 / 4.0))
    del rz5, rz20, fmv_lag1_e, amt_5_s, amt_20_s

    consec_b = np.empty((M, N), dtype=np.float32)
    for c0 in range(0, N, 1000):
        c1 = min(N, c0 + 1000)
        consec_b[:, c0:c1] = sel_rows(pd.DataFrame((rzjme[:, c0:c1] > 0).astype(np.float32)).rolling(10, min_periods=5).sum().to_numpy(np.float32)[i16:], out_idx)
    collector.add("d6_rz_consec_buy_10d", "D6_Margin_Leverage_AntiRetail", _m(np.where(np.isfinite(zb_e), consec_b, np.nan)))
    del rzjme, zb_e, consec_b; gc.collect()

    with np.errstate(divide="ignore", invalid="ignore"):
        rzm_sh1 = np.where((amt_lag1 > 1e5) & np.isfinite(rzmre), np.clip(rzmre / amt_lag1, 0.0, 0.8), np.nan).astype(np.float32)
    del rzmre, amt_lag1
    rzm_sh5 = np.empty((M, N), dtype=np.float32)
    rzm_sh20 = np.empty((M, N), dtype=np.float32)
    for c0 in range(0, N, 1000):
        c1 = min(N, c0 + 1000)
        df_s = pd.DataFrame(rzm_sh1[:, c0:c1])
        rzm_sh5[:, c0:c1] = sel_rows(df_s.rolling(5, min_periods=3).mean().to_numpy(np.float32)[i16:], out_idx)
        rzm_sh20[:, c0:c1] = sel_rows(df_s.rolling(20, min_periods=10).mean().to_numpy(np.float32)[i16:], out_idx)
    collector.add("d6_rzmre_share_1d", "D6_Margin_Leverage_AntiRetail", _m(sel_rows(rzm_sh1[i16:], out_idx)))
    collector.add("d6_rzmre_share_5d", "D6_Margin_Leverage_AntiRetail", _m(rzm_sh5))
    collector.add("d6_rzmre_share_20d", "D6_Margin_Leverage_AntiRetail", _m(rzm_sh20))
    collector.add("d6_rzmre_share_5_vs_20", "D6_Margin_Leverage_AntiRetail", _m(rzm_sh5 - rzm_sh20))
    collector.add("d6_ix_rzmre5_x_dd60", "D6_Margin_Leverage_AntiRetail", _m(cs_rank_pct(rzm_sh5, trad_e) * core["rk_dd60"]))
    collector.add("d6_ix_margin_elig_x_dd120", "D6_Margin_Leverage_AntiRetail", _m(is_marg_elig * core["dd120_e"]))
    del rzm_sh1, rzm_sh5, rzm_sh20, r1_e, rk_r1; gc.collect()

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r"); cl_mm = np.load(W2B_RAW / "close_raw.npy", mmap_mode="r")
    hi_mm = np.load(W2B_RAW / "high_raw.npy", mmap_mode="r"); qf_mm = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r"); st_mm = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    turn_mm = np.load(W2B_RAW / "turn.npy", mmap_mode="r")

    keys_ar = ["cs_zt", "ms20", "ms40", "ms60", "ms10", "zt20", "zt60", "r20", "r60", "brk10", "tu5"]
    buf_ar = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_ar}
    i20 = int(np.searchsorted(dates_all, "2020-08-24")); ist = int(np.searchsorted(dates_all, "2026-07-06"))
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        ht_c = ht_mm[:T_all, cols]
        ac_ff = pd.DataFrame(np.where(ht_c, ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        lim = np.full((T_all, c1 - c0), 0.10, dtype=np.float32)
        tks_c, bt_c = tickers[c0:c1], bt[c0:c1]
        lim[:, np.array([t.startswith(("688", "689")) for t in tks_c])] = 0.20
        if i20 < T_all: lim[i20:, np.array([t.startswith(("300", "301")) for t in tks_c])] = 0.20
        lim[:, bt_c == 2] = 0.30
        if ist > 0: es = min(ist, T_all); lim[:es] = np.where((bt_c[None, :] == 0) & st_mm[:es, cols], 0.05, lim[:es])
        zt_px = np.round(lag_mat(ac_ff, 1) * qf_mm[:T_all, cols] * (1.0 + lim), 2)
        izt = ht_c & np.isfinite(zt_px) & (cl_mm[:T_all, cols] >= zt_px - 0.01)
        tzt = ht_c & np.isfinite(zt_px) & (hi_mm[:T_all, cols] >= zt_px - 0.01)
        cs_m = np.zeros((T_all, c1 - c0), dtype=np.float32); cur = np.zeros(c1 - c0, dtype=np.float32)
        for t in range(T_all): cur = np.where(izt[t], cur + 1.0, 0.0); cs_m[t] = cur
        df_cs, df_zt = pd.DataFrame(cs_m), pd.DataFrame(izt.astype(np.float32))
        buf_ar["cs_zt"][:, c0:c1] = sel_rows(cs_m[i16:], out_idx)
        buf_ar["ms20"][:, c0:c1] = sel_rows(df_cs.rolling(20, min_periods=5).max().to_numpy(np.float32)[i16:], out_idx)
        buf_ar["ms40"][:, c0:c1] = sel_rows(df_cs.rolling(40, min_periods=10).max().to_numpy(np.float32)[i16:], out_idx)
        buf_ar["ms60"][:, c0:c1] = sel_rows(df_cs.rolling(60, min_periods=15).max().to_numpy(np.float32)[i16:], out_idx)
        buf_ar["ms10"][:, c0:c1] = sel_rows(df_cs.rolling(10, min_periods=3).max().to_numpy(np.float32)[i16:], out_idx)
        buf_ar["zt20"][:, c0:c1] = sel_rows(df_zt.rolling(20, min_periods=5).sum().to_numpy(np.float32)[i16:], out_idx)
        buf_ar["zt60"][:, c0:c1] = sel_rows(df_zt.rolling(60, min_periods=10).sum().to_numpy(np.float32)[i16:], out_idx)
        with np.errstate(divide="ignore", invalid="ignore"):
            p20, p60 = lag_mat(ac_ff, 20)[i16:], lag_mat(ac_ff, 60)[i16:]
            buf_ar["r20"][:, c0:c1] = sel_rows(np.where(p20 > 0, ac_ff[i16:] / p20 - 1.0, np.nan), out_idx)
            buf_ar["r60"][:, c0:c1] = sel_rows(np.where(p60 > 0, ac_ff[i16:] / p60 - 1.0, np.nan), out_idx)
        buf_ar["brk10"][:, c0:c1] = sel_rows(pd.DataFrame((tzt & (~izt)).astype(np.float32)).rolling(10, min_periods=2).sum().to_numpy(np.float32)[i16:], out_idx)
        tu_tr = np.where(ht_c & np.isfinite(turn_mm[:T_all, cols]), turn_mm[:T_all, cols], np.nan).astype(np.float32)
        buf_ar["tu5"][:, c0:c1] = sel_rows(pd.DataFrame(tu_tr).rolling(5, min_periods=2).mean().to_numpy(np.float32)[i16:], out_idx)
        del ht_c, ac_ff, lim, zt_px, izt, tzt, cs_m, df_cs, df_zt, tu_tr

    del ht_mm, cl_mm, hi_mm, qf_mm, ac_mm, st_mm, turn_mm
    fmv_e = load_raw_slice(ctx, "float_mv_yi", eval_only=True, out_idx=out_idx)
    ar3 = (buf_ar["ms20"] < 3.0).astype(np.float32); ar2 = (buf_ar.pop("ms10") < 2.0).astype(np.float32); ar4 = (buf_ar["ms60"] < 4.0).astype(np.float32)
    nzt60 = buf_ar["r60"] / (1.0 + buf_ar["zt60"])
    for nm, mat, gran in [
        ("d6_consec_zt_t0", buf_ar["cs_zt"], "discrete"), ("d6_neg_consec_zt_t0", -buf_ar.pop("cs_zt"), "discrete"),
        ("d6_neg_max_streak_20d", -buf_ar.pop("ms20"), "discrete"), ("d6_neg_max_streak_40d", -buf_ar["ms40"], "discrete"),
        ("d6_neg_max_streak_60d", -buf_ar.pop("ms60"), "discrete"), ("d6_anti_relay_lt3_20d", ar3, "binary"),
        ("d6_anti_relay_lt2_10d", ar2, "binary"), ("d6_anti_relay_lt4_60d", ar4, "binary"),
        ("d6_nonzt_cumret_20d", buf_ar.pop("r20") / (1.0 + buf_ar["zt20"]), "continuous"), ("d6_nonzt_cumret_60d", nzt60, "continuous"),
        ("d6_neg_zt_cnt_20d", -buf_ar["zt20"], "discrete"), ("d6_neg_zt_cnt_60d", -buf_ar.pop("zt60"), "discrete"),
        ("d6_neg_zt_x_small_mv", -buf_ar.pop("zt20") * (fmv_e < 40.0).astype(np.float32), "continuous"),
        ("d6_neg_streak_x_small_mv", -buf_ar.pop("ms40") * (fmv_e < 50.0).astype(np.float32), "continuous"),
        ("d6_neg_retail_overchurn_5d", -np.maximum(buf_ar.pop("tu5") - 0.12, 0.0), "continuous"),
        ("d6_neg_broken_zt_trap_10d", -buf_ar.pop("brk10"), "discrete"),
        ("d6_inst_clean_climb_60d", nzt60 * is_marg_elig, "continuous"),
        ("d6_anti_relay_x_dd120", ar3 * core["dd120_e"], "continuous"),
        ("d6_anti_relay_x_t0_spk", ar3 * core["rk_spk20"], "continuous"),
        ("d6_margin_elig_x_anti_relay", is_marg_elig * ar3, "binary"),
    ]:
        collector.add(nm, "D6_Margin_Leverage_AntiRetail", _m(mat), granularity=gran)
    del buf_ar, fmv_e, ar3, ar2, ar4, nzt60, is_marg_elig; gc.collect()
    check_mem("Part2_Domain6")


def _build_domain7(ctx: dict, collector: FactorCollector, core: dict, sw1_e: np.ndarray, sw2_e: np.ndarray, sw3_e: np.ndarray, vocab: dict, out_idx: np.ndarray | None) -> None:
    """Domain 7: SW2/SW3 Sector Elasticity & Relative Strength (64 factors)."""
    print("[Part2] Building Domain 7 (Sector_Elasticity_RS, 64 factors)...", flush=True)
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    dates_ev, tickers, ck = ctx["dates_ev"], ctx["tickers"], ctx["col_keep"]
    ht_e, trad_e = core["ht_e"], core["trad_e"]
    unk2, unk3 = vocab["unk2"], vocab["unk3"]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    r1_e = load_raw_slice(ctx, "ret_1d", eval_only=True, out_idx=out_idx)
    amt_e = load_raw_slice(ctx, "amount", eval_only=True, out_idx=out_idx)
    tmv_e = load_raw_slice(ctx, "total_mv_yi", eval_only=True, out_idx=out_idx)
    pb_m = load_raw_slice(ctx, "pbMRQ", eval_only=True, out_idx=out_idx)

    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    ac_mm = np.load(W2B_RAW / "adj_close.npy", mmap_mode="r")
    r5_e = np.full((M, N), np.nan, dtype=np.float32); r20_e = np.full((M, N), np.nan, dtype=np.float32)
    r60_e = np.full((M, N), np.nan, dtype=np.float32); sr180_20 = np.full((M, N), np.nan, dtype=np.float32)
    for c0 in range(0, N, 800):
        c1 = min(N, c0 + 800); cols = ck[c0:c1]
        ac_ff = pd.DataFrame(np.where(ht_mm[:T_all, cols], ac_mm[:T_all, cols], np.nan)).ffill().to_numpy(np.float32)
        ac_ec = ac_ff[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            p5, p20, p60, p180 = lag_mat(ac_ff, 5)[i16:], lag_mat(ac_ff, 20)[i16:], lag_mat(ac_ff, 60)[i16:], lag_mat(ac_ff, 180)[i16:]
            r5_e[:, c0:c1] = sel_rows(np.where(p5 > 0, ac_ec / p5 - 1.0, np.nan), out_idx)
            r20_e[:, c0:c1] = sel_rows(np.where(p20 > 0, ac_ec / p20 - 1.0, np.nan), out_idx)
            r60_e[:, c0:c1] = sel_rows(np.where(p60 > 0, ac_ec / p60 - 1.0, np.nan), out_idx)
            sr180_20[:, c0:c1] = sel_rows(np.where((p180 > 0) & (p20 > 0), p20 / p180 - 1.0, np.nan), out_idx)
        del ac_ff, ac_ec
    del ht_mm, ac_mm

    is_non_mega = ~((tmv_e >= 800.0) & np.isfinite(pb_m) & (pb_m < 1.5))
    del tmv_e, pb_m; gc.collect()

    def _run_sector(sw_mat: np.ndarray, unk_id: int, min_p: int, pfx: str) -> tuple[np.ndarray, np.ndarray]:
        t5m = np.full((M, N), np.nan, dtype=np.float32); t5md = np.full((M, N), np.nan, dtype=np.float32)
        t3m = np.full((M, N), np.nan, dtype=np.float32); exm = np.full((M, N), np.nan, dtype=np.float32)
        ewr = np.full((M, N), np.nan, dtype=np.float32); upb = np.full((M, N), np.nan, dtype=np.float32)
        aspk = np.full((M, N), np.nan, dtype=np.float32); sh_t0 = np.full((M, N), np.nan, dtype=np.float32)
        sh_20 = np.full((M, N), np.nan, dtype=np.float32)
        for t in range(M):
            cols = np.flatnonzero(trad_e[t] & (sw_mat[t] != unk_id) & np.isfinite(r1_e[t]))
            if len(cols) < min_p: continue
            df_t = pd.DataFrame({"g": sw_mat[t, cols], "r1": r1_e[t, cols], "amt": amt_e[t, cols], "a20": core["amt20_pre_e"][t, cols], "nm": is_non_mega[t, cols]})
            mx = int(sw_mat[t].max()) + 1
            a_t5m, a_t5md, a_t3m, a_exm, a_ew, a_up, a_spk, a_sa, a_s20 = [np.full(mx, np.nan, dtype=np.float32) for _ in range(9)]
            for gid, grp in df_t.groupby("g", sort=False):
                if len(grp) < min_p: continue
                gi = int(gid); rv = np.sort(grp["r1"].to_numpy(np.float64))[::-1]
                k5, k3 = min(5, len(rv)), min(3, len(rv))
                a_t5m[gi], a_t5md[gi], a_t3m[gi] = float(np.mean(rv[:k5])), float(np.median(rv[:k5])), float(np.mean(rv[:k3]))
                nm_r = grp.loc[grp["nm"], "r1"]
                a_exm[gi] = float(nm_r.mean()) if len(nm_r) >= 2 else float(np.mean(rv))
                a_ew[gi], a_up[gi] = float(np.mean(rv)), float(np.mean(rv > 0))
                sa, sa20 = float(grp["amt"].sum()), float(grp["a20"].sum())
                a_sa[gi], a_s20[gi], a_spk[gi] = sa, sa20, sa / max(sa20, 1e6)
            gt = sw_mat[t]
            t5m[t], t5md[t], t3m[t], exm[t], ewr[t], upb[t], aspk[t] = a_t5m[gt], a_t5md[gt], a_t3m[gt], a_exm[gt], a_ew[gt], a_up[gt], a_spk[gt]
            sh_t0[t] = amt_e[t] / np.maximum(a_sa[gt], 1e6)
            sh_20[t] = core["amt20_pre_e"][t] / np.maximum(a_s20[gt], 1e6)

        t5rk = cs_rank_pct(t5m, trad_e)
        for nm, mat in [
            (f"d7_{pfx}_t0_top5_mean", t5m), (f"d7_{pfx}_t0_top5_med", t5md), (f"d7_{pfx}_t0_top3_mean", t3m),
            (f"d7_{pfx}_t0_ex_mega_mean", exm), (f"d7_{pfx}_t0_ew_ret", ewr), (f"d7_{pfx}_t0_top5_rk", t5rk),
            (f"d7_{pfx}_t0_up_breadth", upb), (f"d7_{pfx}_t0_amt_spike", aspk),
        ]:
            collector.add(nm, "D7_Sector_Elasticity_RS", _m(mat))
        collector.add(f"d7_stk_ex_{pfx}_t0", "D7_Sector_Elasticity_RS", _m(r1_e - ewr))
        rk_in = within_sw_rank_pct(r1_e, sw_mat, trad_e, unk_id, min_p)
        collector.add(f"d7_stk_rk_in_{pfx}_t0", "D7_Sector_Elasticity_RS", _m(rk_in))
        collector.add(f"d7_stk_t0_ldr_in_hot_{pfx}", "D7_Sector_Elasticity_RS", _m(t5rk * rk_in))
        collector.add(f"d7_stk_amt_sh_leap_{pfx}", "D7_Sector_Elasticity_RS", _m(sh_t0 / np.maximum(sh_20, 1e-6) - 1.0))
        if pfx == "sw2":
            collector.add("d7_stk_ex_sw2_180_20", "D7_Sector_Elasticity_RS", _m(within_sw_rank_pct(sr180_20, sw_mat, trad_e, unk_id, min_p)))
            collector.add("d7_stk_amt_sh_sw2_t0", "D7_Sector_Elasticity_RS", _m(sh_t0))
        del t5md, t3m, exm, ewr, upb, sh_t0, sh_20, rk_in; gc.collect()

        # Pass 2 for lag/drawdown sector aggregates (6 arrays only)
        sr5 = np.full((M, N), np.nan, dtype=np.float32); sr20 = np.full((M, N), np.nan, dtype=np.float32)
        sr60 = np.full((M, N), np.nan, dtype=np.float32); sdd60 = np.full((M, N), np.nan, dtype=np.float32)
        sdd120 = np.full((M, N), np.nan, dtype=np.float32)
        for t in range(M):
            cols = np.flatnonzero(trad_e[t] & (sw_mat[t] != unk_id) & np.isfinite(r1_e[t]))
            if len(cols) < min_p: continue
            df_t = pd.DataFrame({"g": sw_mat[t, cols], "r5": r5_e[t, cols], "r20": r20_e[t, cols], "r60": r60_e[t, cols],
                                 "dd60": core["dd60_e"][t, cols], "dd120": core["dd120_e"][t, cols]})
            mx = int(sw_mat[t].max()) + 1
            a_r5, a_r20, a_r60, a_d60, a_d120 = [np.full(mx, np.nan, dtype=np.float32) for _ in range(5)]
            for gid, grp in df_t.groupby("g", sort=False):
                if len(grp) < min_p: continue
                gi = int(gid)
                a_r5[gi], a_r20[gi], a_r60[gi] = float(grp["r5"].mean()), float(grp["r20"].mean()), float(grp["r60"].mean())
                a_d60[gi], a_d120[gi] = float(grp["dd60"].mean()), float(grp["dd120"].mean())
            gt = sw_mat[t]
            sr5[t], sr20[t], sr60[t], sdd60[t], sdd120[t] = a_r5[gt], a_r20[gt], a_r60[gt], a_d60[gt], a_d120[gt]

        ov5, ov20, ov60 = -sr5, -sr20, -sr60
        for nm, mat in [(f"d7_{pfx}_ov_ret_5d", ov5), (f"d7_{pfx}_ov_ret_20d", ov20), (f"d7_{pfx}_ov_ret_60d", ov60),
                        (f"d7_{pfx}_dd_60d", sdd60), (f"d7_{pfx}_dd_120d", sdd120)]:
            collector.add(nm, "D7_Sector_Elasticity_RS", _m(mat))
        collector.add(f"d7_{pfx}_ov60_x_t0_top5", "D7_Sector_Elasticity_RS", _m(cs_rank_pct(ov60, trad_e) * t5rk))
        collector.add(f"d7_{pfx}_ov20_x_amt_spk", "D7_Sector_Elasticity_RS", _m(cs_rank_pct(ov20, trad_e) * cs_rank_pct(aspk, trad_e)))
        collector.add(f"d7_stk_ex_{pfx}_5d", "D7_Sector_Elasticity_RS", _m(r5_e + ov5))
        collector.add(f"d7_stk_ex_{pfx}_20d", "D7_Sector_Elasticity_RS", _m(r20_e + ov20))
        if pfx == "sw2":
            collector.add("d7_stk_ov_vs_sw2_lag", "D7_Sector_Elasticity_RS", _m((-r20_e) - ov20))
        del sr5, sr20, sr60, sdd60, sdd120, ov5, ov20, ov60, aspk; gc.collect()
        return t5m, t5rk

    sw2_t5m, sw2_t5rk = _run_sector(sw2_e, unk2, 4, "sw2")
    _run_sector(sw3_e, unk3, 3, "sw3")
    del r5_e, r20_e, r60_e, sr180_20, is_non_mega, amt_e
    core.pop("amt20_pre_e", None); core.pop("dd60_e", None)
    gc.collect()

    sw1_names, sw2_names, sw3_names = vocab["sw1"], vocab["sw2"], vocab["sw3"]
    def _mask_ids(nl, sm, tgts):
        return np.array([nm in tgts for nm in nl], dtype=bool)[np.clip(sm, 0, len(nl) - 1)].astype(np.float32)

    is_brk = _mask_ids(sw2_names, sw2_e, {"证券Ⅱ", "多元金融"})
    is_fin3 = _mask_ids(sw3_names, sw3_e, {"金融信息服务", "证券Ⅲ", "其他多元金融"})
    is_bf = np.maximum(is_brk, is_fin3)
    is_tg = _mask_ids(sw2_names, sw2_e, {"半导体", "元件", "消费电子", "光学光电子", "电子化学品Ⅱ", "其他电子Ⅱ", "通信设备", "通信服务", "计算机设备", "软件开发", "IT服务Ⅱ", "军工电子Ⅱ", "电池", "光伏设备", "自动化设备", "医疗器械", "生物制品", "化学制药"})
    is_semi = _mask_ids(sw2_names, sw2_e, {"半导体", "通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ"})
    is_hc = _mask_ids(sw1_names, sw1_e, {"有色金属", "基础化工", "石油石化", "煤炭", "钢铁", "建筑材料"})
    is_bi = _mask_ids(sw2_names, sw2_e, {"国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ", "保险Ⅱ"})
    is_pc = _mask_ids(sw1_names, sw1_e, {"医药生物", "食品饮料", "家用电器", "社会服务", "美容护理"})
    is_ne = _mask_ids(sw2_names, sw2_e, {"电池", "光伏设备", "电网设备", "风电设备", "乘用车", "汽车零部件"})
    is_df = _mask_ids(sw1_names, sw1_e, {"国防军工"})

    is_kcb = np.array([t.startswith(("688", "689")) for t in tickers], dtype=bool)
    is_cyb = np.array([t.startswith(("300", "301")) for t in tickers], dtype=bool)
    is_20_full = np.broadcast_to(is_kcb[None, :], (T_ev, N)).copy()
    i20_ev = int(np.searchsorted(dates_ev, "2020-08-24"))
    if i20_ev < T_ev: is_20_full[i20_ev:, is_cyb] = True
    is_20 = sel_rows(is_20_full, out_idx).copy(); del is_20_full

    for nm, mat, gran in [
        ("d7_is_broker_sw2", is_brk, "binary"), ("d7_is_fintech_sw3", is_fin3, "binary"),
        ("d7_is_broker_or_fintech", is_bf, "binary"), ("d7_is_tech_growth_sw2", is_tg, "binary"),
        ("d7_is_semi_compute_sw2", is_semi, "binary"), ("d7_is_hard_cyclical_sw1", is_hc, "binary"),
        ("d7_is_bank_ins_sw2", is_bi, "binary"), ("d7_is_pharma_cons_sw1", is_pc, "binary"),
        ("d7_is_new_energy_sw2", is_ne, "binary"), ("d7_is_defense_sw1", is_df, "binary"),
        ("d7_ix_brkfin_x_t0_ret", is_bf * r1_e, "continuous"), ("d7_ix_brkfin_x_t0_spk", is_bf * core["rk_spk20"], "continuous"),
        ("d7_ix_techgro_x_dd120", is_tg * core["dd120_e"], "continuous"), ("d7_ix_techgro_x_20cm", is_tg * is_20.astype(np.float32), "binary"),
        ("d7_ix_semi_x_dd120", is_semi * core["dd120_e"], "continuous"), ("d7_ix_semi_x_t0_spk", is_semi * core["rk_spk20"], "continuous"),
        ("d7_ix_hardcyc_x_sw2_top5", is_hc * sw2_t5m, "continuous"), ("d7_ix_nonbank_x_t0_ret", (1.0 - is_bi) * r1_e, "continuous"),
        ("d7_ix_hot_sw2_x_stk_dd60", sw2_t5rk * core["rk_dd60"], "continuous"),
    ]:
        collector.add(nm, "D7_Sector_Elasticity_RS", _m(mat), granularity=gran)
    del is_brk, is_fin3, is_bf, is_tg, is_semi, is_hc, is_bi, is_pc, is_ne, is_df, is_20, sw2_t5m, sw2_t5rk, r1_e
    gc.collect()
    check_mem("Part2_Domain7")


def _build_domain8(ctx: dict, collector: FactorCollector, core: dict, out_idx: np.ndarray | None) -> None:
    """Domain 8: Chunked Beta Scissors, IVOL & Historical Rebound Elasticity (48 factors, 3 clean sub-passes)."""
    print("[Part2] Building Domain 8 (Vol_BetaAsym_Rebound, 48 factors)...", flush=True)
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    M = len(out_idx) if out_idx is not None else T_ev
    dates_all, ck = ctx["dates_all"], ctx["col_keep"]
    ht_e, trad_e = core["ht_e"], core["trad_e"]

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    pb_idx = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet",
                             columns=["date", "csi300_cc_ret", "chinext_cc_ret", "star50_cc_ret", "ew_cc_ret"])
    pb_idx = pb_idx[pb_idx["date"] <= ctx["cutoff"]].copy()
    idx_df = pd.DataFrame({"date": dates_all}).merge(pb_idx, on="date", how="left")

    import math
    ht_mm = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    r1_mm = np.load(W2B_RAW / "ret_1d.npy", mmap_mode="r")
    ew_fb = np.zeros(T_all, dtype=np.float64)
    ck_arr = np.asarray(ck, dtype=np.int32)
    for t0_r in range(0, T_all, 500):
        t1_r = min(T_all, t0_r + 500)
        r_b = r1_mm[t0_r:t1_r, ck_arr]
        h_b = ht_mm[t0_r:t1_r, ck_arr] & np.isfinite(r_b)
        for ti in range(t1_r - t0_r):
            ok_t = h_b[ti]
            if ok_t.any():
                ew_fb[t0_r + ti] = math.fsum(r_b[ti, ok_t].tolist()) / float(ok_t.sum())
        del r_b, h_b
    ew_fb = ew_fb.astype(np.float32)

    r_c300 = idx_df["csi300_cc_ret"].fillna(pd.Series(ew_fb)).to_numpy(np.float32)
    r_chx = idx_df["chinext_cc_ret"].fillna(pd.Series(ew_fb)).to_numpy(np.float32)
    r_star = idx_df["star50_cc_ret"].to_numpy(np.float32)
    r_ew = idx_df["ew_cc_ret"].fillna(pd.Series(ew_fb)).to_numpy(np.float32)

    def _cbeta(ok_r, r1_0, r_idx1d: np.ndarray, mode: str, w: int, min_obs: int):
        ri = r_idx1d[:, None]
        if mode == "up": mc = ok_r & np.isfinite(ri) & (ri > 0.0)
        elif mode == "dn": mc = ok_r & np.isfinite(ri) & (ri < 0.0)
        else: mc = ok_r & np.isfinite(ri)
        cnt = pd.DataFrame(mc.astype(np.float32)).rolling(w, min_periods=min_obs).sum().to_numpy(np.float32)
        rm = np.where(mc, ri, 0.0).astype(np.float32)
        sy = pd.DataFrame(np.where(mc, r1_0, 0.0)).rolling(w, min_periods=min_obs).sum().to_numpy(np.float32)
        sx = pd.DataFrame(rm).rolling(w, min_periods=min_obs).sum().to_numpy(np.float32)
        sxx = pd.DataFrame(rm * rm).rolling(w, min_periods=min_obs).sum().to_numpy(np.float32)
        sxy = pd.DataFrame(rm * r1_0).rolling(w, min_periods=min_obs).sum().to_numpy(np.float32)
        mx, my = sx / np.maximum(cnt, 1.0), sy / np.maximum(cnt, 1.0)
        vx = sxx / np.maximum(cnt, 1.0) - mx * mx
        cxy = sxy / np.maximum(cnt, 1.0) - mx * my
        return sel_rows(np.where((cnt >= min_obs) & (vx > 1e-7), cxy / np.maximum(vx, 1e-7), np.nan)[i16:].astype(np.float32), out_idx)

    # Pass 8A1: CSI300 + STAR50 Betas (12 keys max)
    keys_8a1 = ["bu_c300_60", "bd_c300_60", "bt_c300_60", "bu_c300_120", "bd_c300_120", "bt_c300_120",
                "bu_c300_250", "bd_c300_250", "bu_star50_60", "bd_star50_60", "bu_star50_120", "bd_star50_120"]
    buf_a1 = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_8a1}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        r_c = r1_mm[:T_all, cols]; ok_r = ht_mm[:T_all, cols] & np.isfinite(r_c)
        r1_0 = np.where(ok_r, r_c, 0.0).astype(np.float32)
        for tag, r_idx, wins_b in [("c300", r_c300, (60, 120, 250)), ("star50", r_star, (60, 120))]:
            for w in wins_b:
                buf_a1[f"bu_{tag}_{w}"][:, c0:c1] = _cbeta(ok_r, r1_0, r_idx, "up", w, 8)
                buf_a1[f"bd_{tag}_{w}"][:, c0:c1] = _cbeta(ok_r, r1_0, r_idx, "dn", w, 8)
                if tag == "c300" and w in (60, 120):
                    buf_a1[f"bt_{tag}_{w}"][:, c0:c1] = _cbeta(ok_r, r1_0, r_idx, "all", w, 15)
        del r_c, ok_r, r1_0

    btc_cache = {}
    for tag, wins_b in [("c300", (60, 120, 250)), ("star50", (60, 120))]:
        for w in wins_b:
            bu, bd = buf_a1.pop(f"bu_{tag}_{w}"), buf_a1.pop(f"bd_{tag}_{w}")
            collector.add(f"d8_beta_up_{tag}_{w}d", "D8_Vol_BetaAsym_Rebound", _m(bu))
            collector.add(f"d8_beta_dn_{tag}_{w}d", "D8_Vol_BetaAsym_Rebound", _m(bd))
            collector.add(f"d8_beta_scissors_{tag}_{w}d", "D8_Vol_BetaAsym_Rebound", _m(bu - bd))
            del bu, bd
            if tag == "c300" and w in (60, 120):
                btot = buf_a1.pop(f"bt_{tag}_{w}")
                collector.add(f"d8_beta_tot_{tag}_{w}d", "D8_Vol_BetaAsym_Rebound", _m(btot))
                btc_cache[w] = btot
    del buf_a1; gc.collect()

    # Pass 8A2: ChiNext Betas (8 keys max)
    keys_8a2 = ["bu_chx_60", "bd_chx_60", "bt_chx_60", "bu_chx_120", "bd_chx_120", "bt_chx_120", "bu_chx_250", "bd_chx_250"]
    buf_a2 = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_8a2}
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        r_c = r1_mm[:T_all, cols]; ok_r = ht_mm[:T_all, cols] & np.isfinite(r_c)
        r1_0 = np.where(ok_r, r_c, 0.0).astype(np.float32)
        for w in (60, 120, 250):
            buf_a2[f"bu_chx_{w}"][:, c0:c1] = _cbeta(ok_r, r1_0, r_chx, "up", w, 8)
            buf_a2[f"bd_chx_{w}"][:, c0:c1] = _cbeta(ok_r, r1_0, r_chx, "dn", w, 8)
            if w in (60, 120):
                buf_a2[f"bt_chx_{w}"][:, c0:c1] = _cbeta(ok_r, r1_0, r_chx, "all", w, 15)
        del r_c, ok_r, r1_0

    for w in (60, 120, 250):
        bu, bd = buf_a2.pop(f"bu_chx_{w}"), buf_a2.pop(f"bd_chx_{w}")
        collector.add(f"d8_beta_up_chx_{w}d", "D8_Vol_BetaAsym_Rebound", _m(bu))
        collector.add(f"d8_beta_dn_chx_{w}d", "D8_Vol_BetaAsym_Rebound", _m(bd))
        collector.add(f"d8_beta_scissors_chx_{w}d", "D8_Vol_BetaAsym_Rebound", _m(bu - bd))
        del bu, bd
        if w in (60, 120):
            btot = buf_a2.pop(f"bt_chx_{w}")
            collector.add(f"d8_beta_tot_chx_{w}d", "D8_Vol_BetaAsym_Rebound", _m(btot))
            collector.add(f"d8_beta_chx_minus_c300_{w}d", "D8_Vol_BetaAsym_Rebound", _m(btot - btc_cache.pop(w)))
            del btot
    del buf_a2, btc_cache; gc.collect()

    # Pass 8B: IVOL, RVOL, Downside Resilience & Historical Rebound (15 keys max)
    keys_8b = ["iv_20", "id_20", "iv_60", "id_60", "iv_120", "id_120",
               "rv20", "rv120", "upsemi60", "resil60", "resil120", "reb250", "reb500", "rebb250", "rebh250"]
    buf_8b = {k: np.full((M, N), np.nan, dtype=np.float32) for k in keys_8b}
    reb_mkt = ((r_ew >= 0.015) | (r_c300 >= 0.015) | (r_chx >= 0.020))[:, None]
    mkt_reb_denom = np.maximum(r_ew, 0.015).astype(np.float32)[:, None]

    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600); cols = ck[c0:c1]
        r_c = r1_mm[:T_all, cols]; ok_r = ht_mm[:T_all, cols] & np.isfinite(r_c)
        r1_0 = np.where(ok_r, r_c, 0.0).astype(np.float32)
        rm0 = np.broadcast_to(r_c300[:, None], (T_all, c1 - c0)).astype(np.float32)
        for w in (20, 60, 120):
            cnt = pd.DataFrame(ok_r.astype(np.float32)).rolling(w, min_periods=max(10, w // 2)).sum().to_numpy(np.float32)
            sx = pd.DataFrame(np.where(ok_r, rm0, 0.0)).rolling(w, min_periods=10).sum().to_numpy(np.float32)
            sy = pd.DataFrame(r1_0).rolling(w, min_periods=10).sum().to_numpy(np.float32)
            sxx = pd.DataFrame(np.where(ok_r, rm0 * rm0, 0.0)).rolling(w, min_periods=10).sum().to_numpy(np.float32)
            syy = pd.DataFrame(r1_0 * r1_0).rolling(w, min_periods=10).sum().to_numpy(np.float32)
            sxy = pd.DataFrame(np.where(ok_r, rm0 * r1_0, 0.0)).rolling(w, min_periods=10).sum().to_numpy(np.float32)
            mx, my = sx / np.maximum(cnt, 1.0), sy / np.maximum(cnt, 1.0)
            vx, vy = np.maximum(sxx / np.maximum(cnt, 1.0) - mx * mx, 1e-9), np.maximum(syy / np.maximum(cnt, 1.0) - my * my, 1e-9)
            cxy = sxy / np.maximum(cnt, 1.0) - mx * my
            r2_m = np.clip((cxy ** 2) / (vx * vy), 0.0, 1.0)
            buf_8b[f"iv_{w}"][:, c0:c1] = sel_rows(np.sqrt(np.maximum(vy * (1.0 - r2_m), 0.0) * 242.0)[i16:], out_idx)
            buf_8b[f"id_{w}"][:, c0:c1] = sel_rows(np.where(cnt[i16:] >= 10, 1.0 - r2_m[i16:], np.nan), out_idx)

        r_clean = np.where(ok_r, r_c, np.nan).astype(np.float32)
        buf_8b["rv20"][:, c0:c1] = sel_rows((pd.DataFrame(r_clean).rolling(20, min_periods=10).std(ddof=1).to_numpy(np.float32) * np.sqrt(242.0))[i16:], out_idx)
        buf_8b["rv120"][:, c0:c1] = sel_rows((pd.DataFrame(r_clean).rolling(120, min_periods=40).std(ddof=1).to_numpy(np.float32) * np.sqrt(242.0))[i16:], out_idx)
        usq = pd.DataFrame(np.where(ok_r & (r_c > 0), r_c * r_c, 0.0).astype(np.float32)).rolling(60, min_periods=10).sum().to_numpy(np.float32)[i16:]
        dsq = pd.DataFrame(np.where(ok_r & (r_c < 0), r_c * r_c, 0.0).astype(np.float32)).rolling(60, min_periods=10).sum().to_numpy(np.float32)[i16:]
        buf_8b["upsemi60"][:, c0:c1] = sel_rows(np.log((usq + 1e-6) / (dsq + 1e-6)), out_idx)

        ex1 = np.where(ok_r, r_c - r_c300[:, None], 0.0).astype(np.float32)
        hdn = ok_r & (r_c300[:, None] < -0.01)
        for w in (60, 120):
            chd = pd.DataFrame(hdn.astype(np.float32)).rolling(w, min_periods=2).sum().to_numpy(np.float32)[i16:]
            shd = pd.DataFrame(np.where(hdn, ex1, 0.0)).rolling(w, min_periods=2).sum().to_numpy(np.float32)[i16:]
            buf_8b[f"resil{w}"][:, c0:c1] = sel_rows(np.where(chd >= 2, shd / np.maximum(chd, 1.0), np.nan), out_idx)

        m_reb = ok_r & reb_mkt
        rc250 = pd.DataFrame(m_reb.astype(np.float32)).rolling(250, min_periods=3).sum().shift(1).to_numpy(np.float32)[i16:]
        rr250 = pd.DataFrame(np.where(m_reb, r1_0, 0.0)).rolling(250, min_periods=3).sum().shift(1).to_numpy(np.float32)[i16:] / np.maximum(rc250, 1.0)
        rc500 = pd.DataFrame(m_reb.astype(np.float32)).rolling(500, min_periods=5).sum().shift(1).to_numpy(np.float32)[i16:]
        rr500 = pd.DataFrame(np.where(m_reb, r1_0, 0.0)).rolling(500, min_periods=5).sum().shift(1).to_numpy(np.float32)[i16:] / np.maximum(rc500, 1.0)
        rb250 = pd.DataFrame(np.where(m_reb, r1_0 / mkt_reb_denom, 0.0)).rolling(250, min_periods=3).sum().shift(1).to_numpy(np.float32)[i16:] / np.maximum(rc250, 1.0)
        rh250 = pd.DataFrame((m_reb & (r1_0 > r_ew[:, None])).astype(np.float32)).rolling(250, min_periods=3).sum().shift(1).to_numpy(np.float32)[i16:] / np.maximum(rc250, 1.0)
        buf_8b["reb250"][:, c0:c1] = sel_rows(np.where(rc250 >= 3, rr250, np.nan), out_idx)
        buf_8b["reb500"][:, c0:c1] = sel_rows(np.where(rc500 >= 5, rr500, np.nan), out_idx)
        buf_8b["rebb250"][:, c0:c1] = sel_rows(np.where(rc250 >= 3, rb250, np.nan), out_idx)
        buf_8b["rebh250"][:, c0:c1] = sel_rows(np.where(rc250 >= 3, rh250, np.nan), out_idx)
        del r_c, ok_r, r1_0, rm0, r_clean, ex1, hdn, m_reb

    del ht_mm, r1_mm; gc.collect()
    for w in (20, 60, 120):
        iv = buf_8b.pop(f"iv_{w}")
        collector.add(f"d8_ivol_c300_{w}d", "D8_Vol_BetaAsym_Rebound", _m(iv))
        collector.add(f"d8_idio_share_{w}d", "D8_Vol_BetaAsym_Rebound", _m(buf_8b.pop(f"id_{w}")))
        if w == 60: collector.add("d8_neg_ivol_c300_60d", "D8_Vol_BetaAsym_Rebound", _m(-iv))
        del iv

    rv20, rv120 = buf_8b.pop("rv20"), buf_8b.pop("rv120")
    collector.add("d8_rvol_20d", "D8_Vol_BetaAsym_Rebound", _m(rv20))
    collector.add("d8_vol_comp_20_120", "D8_Vol_BetaAsym_Rebound", _m(rv20 / np.maximum(rv120, 1e-4)))
    collector.add("d8_upside_semi_60d", "D8_Vol_BetaAsym_Rebound", _m(buf_8b.pop("upsemi60")))
    res60 = buf_8b.pop("resil60")
    collector.add("d8_downside_resil_60d", "D8_Vol_BetaAsym_Rebound", _m(res60))
    collector.add("d8_downside_resil_120d", "D8_Vol_BetaAsym_Rebound", _m(buf_8b.pop("resil120")))

    reb250 = buf_8b.pop("reb250")
    collector.add("d8_hist_rebound_ret_250d", "D8_Vol_BetaAsym_Rebound", _m(reb250))
    collector.add("d8_hist_rebound_ret_500d", "D8_Vol_BetaAsym_Rebound", _m(buf_8b.pop("reb500")))
    collector.add("d8_hist_rebound_beta_250d", "D8_Vol_BetaAsym_Rebound", _m(buf_8b.pop("rebb250")))
    collector.add("d8_hist_rebound_hit_250d", "D8_Vol_BetaAsym_Rebound", _m(buf_8b.pop("rebh250")))
    rk_reb = cs_rank_pct(reb250, trad_e)
    collector.add("d8_hist_rebound_x_resil", "D8_Vol_BetaAsym_Rebound", _m(rk_reb * cs_rank_pct(res60, trad_e)))
    collector.add("d8_hist_rebound_x_dd120", "D8_Vol_BetaAsym_Rebound", _m(rk_reb * core["rk_dd120"]))
    del rv20, rv120, res60, reb250, rk_reb, buf_8b; gc.collect()
    check_mem("Part2_Domain8")


def generate_part2(ctx: dict, collector: FactorCollector, out_idx: np.ndarray | None = None, stage: str = "all") -> None:
    t0 = time.time()
    sw1_e, sw2_e, sw3_e, vocab = _build_sw123_pit(ctx, out_idx)
    core = _compute_core_chunked(ctx, out_idx)
    if stage in ("all", "1"):
        if stage == "1": del sw1_e, sw3_e; core.pop("amt20_pre_e", None); core.pop("dd60_e", None); core.pop("amt_spk20_e", None); gc.collect()
        _build_domain5(ctx, collector, core, sw2_e, vocab["unk2"], out_idx)
    if stage in ("all", "2"):
        if stage == "2": del sw1_e, sw3_e; core.pop("amt20_pre_e", None); core.pop("dd60_e", None); core.pop("amt_spk20_e", None); gc.collect()
        _build_domain6(ctx, collector, core, sw2_e, vocab["unk2"], out_idx)
    if stage in ("all", "3"):
        _build_domain7(ctx, collector, core, sw1_e, sw2_e, sw3_e, vocab, out_idx)
        del sw1_e, sw2_e, sw3_e; gc.collect()
        _build_domain8(ctx, collector, core, out_idx)
    print(f"[Part2 DONE stage={stage}] Built {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=["slice", "cache_selected"])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--stage", default="all", choices=["all", "1", "2", "3"])
    ap.add_argument("--t-start", type=int, default=-1)
    ap.add_argument("--t-end", type=int, default=-1)
    args = ap.parse_args()

    cutoff = args.cutoff.strip() or None
    ctx = load_grid_context(cutoff=cutoff)

    if args.mode == "slice":
        base = np.load(W2A_DIR / "w2a_eval_base.npz")
        u_dates = [str(d) for d in base["union_dates"]]
        if cutoff is not None:
            u_dates = [d for d in u_dates if d <= cutoff]
        ev_idxs = np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
        out_dir = Path(args.out_dir) if args.out_dir else TMP_SLICE_DIR
    else:
        if args.t_start >= 0:
            t0_i = max(0, args.t_start)
            t1_i = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
            ev_idxs = np.arange(t0_i, t1_i, dtype=np.int32)
        else:
            ev_idxs = None
        out_dir = Path(args.out_dir)

    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    collector = FactorCollector(mode=args.mode, out_dir=out_dir, eval_ev_indices=ev_idxs, keep_names=keep_names)
    generate_part2(ctx, collector, out_idx=ev_idxs, stage=args.stage)
    if args.mode == "slice" and cutoff is None and args.stage == "all":
        with open(W2A_DIR / "_part2_manifest.json", "w", encoding="utf-8") as f:
            json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
