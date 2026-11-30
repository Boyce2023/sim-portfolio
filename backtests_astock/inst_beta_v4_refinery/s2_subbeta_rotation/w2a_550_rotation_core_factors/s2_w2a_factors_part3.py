#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s2_w2a_factors_part3.py
Staged ultra-low-RSS (<1.4 GB) strictly PIT factor engine for InstBeta V4 S2_SubBetaRotation W2A Domains 6, 7 & 8 (184 factors):
  - Domain 6 (60): Margin Financing Lock-up & Micro-Tape Structure (non-yizi first board, >=3 peer linkage, anti >=150y ZT Xueqiu euphoria; SQLite ?mode=ro, strictly created_time_str/pub_time <= T 15:00)
  - Domain 7 (64, 2021_plus_only): Strict PIT KPL Concept First-Add + MAINOP Product Core Match (>=30% / 5-20% split inflection) + KPL->IR positive sequence (zero future cols!)
  - Domain 8 (60, 10y_full): US Chain 20d/60d Leading Scissors (zero stale HK!) & Market/TMT Early Breakdown -> Pharma vs Consumer Defensive Rotation Switch
Supports `--mode slice`, `--mode cache_selected`, `--cutoff 2024-12-31`, `--stage (all|store|d6|d7|d8)`.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s2_w2a_common import (
    DATA_DIR,
    MACRO_DIR,
    RD029_CACHE,
    RESEARCH_DIR,
    TMP_SLICE_DIR,
    US_DB,
    W2A_DIR,
    W2B_RAW,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    map_pub_dt_to_idx,
    rolling_max,
    rolling_mean,
    rolling_rank_pct,
    rolling_sum,
    sel_rows,
    sqlite_ro,
    stream_pit_parquet,
    within_sw_rank_pct,
)

KPL_EXCLUDE_RE = re.compile(
    r"昨日|连板|涨停|跌停|新股|次新|ST板块|首板|反包|公告|回购|预增|高送转|分红|除权|复牌|退市|B股|沪股通|深股通|融资融券|微盘|其他|超跌|业绩增长|中报增长|一季报增长|三季报增长"
)

CONCEPT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "芯片": ("芯片", "半导体", "集成电路", "晶圆", "封装", "光刻", "存储", "MCU", "FPGA"),
    "半导体": ("半导体", "芯片", "集成电路", "硅片", "光刻", "刻蚀", "电子特气"),
    "人工智能": ("人工智能", "AI", "算力", "大模型", "服务器", "软件", "智能", "算法"),
    "算力": ("算力", "服务器", "光模块", "光通信", "液冷", "交换机", "数据中心", "IDC"),
    "光模块": ("光模块", "光通信", "光器件", "CPO", "硅光", "光芯片"),
    "机器人": ("机器人", "减速器", "伺服", "电机", "丝杠", "传感器", "自动化", "工控"),
    "人形机器人": ("机器人", "减速器", "电机", "丝杠", "传感器", "执行器", "自动化"),
    "锂电池": ("锂电", "电池", "正极", "负极", "隔膜", "电解液", "锂", "储能"),
    "固态电池": ("电池", "电解质", "锂电", "正极", "负极", "储能"),
    "光伏": ("光伏", "组件", "硅料", "硅片", "电池片", "逆变器", "胶膜", "太阳能"),
    "储能": ("储能", "逆变器", "PCS", "电池", "电网", "变流器"),
    "汽车零部件": ("汽车", "零部件", "汽配", "压铸", "底盘", "座椅", "热管理", "轮毂", "变速"),
    "新能源汽车": ("新能源", "汽车", "电驱", "电池", "充电", "热管理", "零部件"),
    "无人驾驶": ("智能驾驶", "自动驾驶", "雷达", "域控", "车联网", "汽车电子", "传感器"),
    "医药": ("医药", "制药", "药", "制剂", "原料药", "生物", "医疗", "器械", "CXO"),
    "创新药": ("创新药", "生物药", "单抗", "制剂", "制药", "医药", "研发"),
    "医疗器械": ("医疗器械", "器械", "影像", "诊断", "IVD", "耗材", "手术"),
    "军工": ("军工", "航空", "航天", "雷达", "导弹", "舰船", "防务", "兵器"),
    "商业航天": ("航天", "卫星", "火箭", "雷达", "通信", "军工"),
    "低空经济": ("航空", "无人机", "通航", "飞控", "雷达", "碳纤维"),
    "消费电子": ("消费电子", "声学", "光学", "模组", "精密结构", "PCB", "电路板", "触控"),
    "PCB": ("PCB", "印制电路板", "覆铜板", "电路板", "载板"),
    "液冷": ("液冷", "散热", "温控", "热管理", "服务器", "冷板"),
    "化工": ("化工", "化学", "树脂", "材料", "聚氨酯", "制冷剂", "助剂", "新材料"),
    "稀土": ("稀土", "永磁", "磁材", "钕铁硼", "小金属"),
    "黄金": ("黄金", "矿产金", "金矿", "贵金属"),
    "铜": ("铜", "铜矿", "电解铜", "有色"),
    "数据要素": ("数据", "政务", "信息化", "大数据", "软件", "云"),
    "信创": ("信创", "操作系统", "数据库", "网络安全", "国产", "软件"),
    "华为": ("鸿蒙", "算力", "通信", "服务器", "消费电子", "软件", "ICT"),
    "游戏": ("游戏", "手游", "页游", "互动娱乐", "传媒"),
    "电网": ("电网", "特高压", "变压器", "开关", "电力设备", "继电保护"),
}


def _match_concept_to_products(pname: str, prods: list[tuple[str, float]]) -> float:
    if not pname or not prods:
        return 0.0
    stem = re.sub(r"(概念|板块|产业链|指数|主题|题材)$", "", pname.strip())
    kws = set()
    if len(stem) >= 2:
        kws.add(stem)
        for i in range(len(stem) - 1):
            bg = stem[i : i + 2]
            if not any(ch in bg for ch in ("的", "与", "和", "及", "概念", "产业")):
                kws.add(bg)
    for key, syns in CONCEPT_SYNONYMS.items():
        if key in pname or pname in key or (len(stem) >= 2 and stem in key):
            kws.update(syns)
    tot = 0.0
    for prod_nm, pct in prods:
        if any(k in prod_nm for k in kws):
            tot += pct
    return float(min(1.0, tot))


def _load_margin_cols(ctx: dict, cols: list[str]) -> dict[str, np.ndarray]:
    cutoff, dates_all, codes = ctx["cutoff"], ctx["dates_all"], ctx["codes"]
    T_all, N = ctx["T_all"], ctx["N"]
    c_ord = np.argsort(codes)
    c_sorted = codes[c_ord]
    mats = {c: np.full((T_all, N), np.nan, dtype=np.float32) for c in cols}
    for b in pq.ParquetFile(DATA_DIR / "a_margin_pit_2015_2026.parquet").iter_batches(batch_size=250_000, columns=["pit_avail_date", "code"] + cols):
        df = b.to_pandas()
        df = df[df["pit_avail_date"] <= cutoff]
        if df.empty:
            continue
        da, ca = df["pit_avail_date"].to_numpy("<U10"), df["code"].to_numpy("<U6")
        ri, cp = np.searchsorted(dates_all, da), np.searchsorted(c_sorted, ca)
        ok = (ri < T_all) & (cp < N) & (dates_all[np.minimum(ri, T_all - 1)] == da) & (c_sorted[np.minimum(cp, N - 1)] == ca)
        if ok.any():
            r_i, c_i = ri[ok].astype(np.int32), c_ord[cp[ok]].astype(np.int32)
            for c in cols:
                mats[c][r_i, c_i] = df[c].to_numpy(np.float32)[ok]
        del df, da, ca
        pa.default_memory_pool().release_unused()
    gc.collect()
    return mats


def _stage_store(ctx: dict, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Compute core OHLCV, ZT counts, SW2 ZT linkage, and amt shares into deps_dir, sliced by out_idx."""
    i16, T_ev, N = ctx["i16"], ctx["T_ev"], ctx["N"]
    r1 = ctx["t_end"]
    ck = ctx["col_keep"]

    fl = compute_trad_and_flags(ctx, need_zt=True)
    trad_full = fl["trad_e"]
    ht_full = fl["ht_e"]
    ht_all = fl["ht_all"]
    ac_ff = fl["ac_ff"]
    is_zt_full = fl["is_zt_e"].astype(np.float32)
    is_yz_full = fl["is_yz_e"].astype(np.float32)

    ds.put("trad_e", sel_rows(trad_full, out_idx).copy())
    ds.put("ht_e", sel_rows(ht_full, out_idx).copy())
    ds.put("dl_e", sel_rows(fl["dl_e"], out_idx).copy())
    ds.put("is_zt_e", sel_rows(is_zt_full, out_idx).copy())
    ds.put("is_yz_e", sel_rows(is_yz_full, out_idx).copy())
    del fl
    gc.collect()

    ac_full = ac_ff[i16:]
    ds.put("ac_e", sel_rows(ac_full, out_idx).copy())
    ds.put("ma10_e", sel_rows(rolling_mean(ac_ff, 10, min_p=5)[i16:], out_idx).copy())
    for w in (5, 20, 60):
        lg = lag_mat(ac_ff, w)[i16:]
        with np.errstate(divide="ignore", invalid="ignore"):
            rw = np.where((lg > 0) & ht_full, ac_full / lg - 1.0, np.nan).astype(np.float32)
        ds.put(f"r{w}_e", sel_rows(rw, out_idx).copy())
        del lg, rw
    ds.put("r1_e", load_raw_slice(ctx, "ret_1d", eval_only=True, out_idx=out_idx))
    del ac_full
    gc.collect()

    # Touched ZT (high >= zt_px - 0.01) for broken ZT trap (computed only on out_idx!)
    mm_hi = np.load(W2B_RAW / "high_raw.npy", mmap_mode="r")
    mm_qf = np.load(W2B_RAW / "qfq_factor.npy", mmap_mode="r")
    mm_st = np.load(W2B_RAW / "is_st.npy", mmap_mode="r")
    tickers, bt, dates_all = ctx["tickers"], ctx["bt"], ctx["dates_all"]
    i20 = int(np.searchsorted(dates_all, "2020-08-24"))
    ist = int(np.searchsorted(dates_all, "2026-07-06"))
    ht_sl = ds["ht_e"]
    M = len(ht_sl)
    rows_ev = np.arange(T_ev, dtype=np.int32) if out_idx is None else out_idx
    rows_raw = i16 + rows_ev
    tzt_sl = np.zeros((M, N), dtype=np.float32)
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        cols = ck[c0:c1]
        lim = np.full((M, c1 - c0), 0.10, dtype=np.float32)
        tks_c, bt_c = tickers[c0:c1], bt[c0:c1]
        lim[:, np.array([t.startswith(("688", "689")) for t in tks_c])] = 0.20
        if i20 < r1:
            m20 = rows_raw >= i20
            if m20.any():
                lim[np.ix_(m20, np.array([t.startswith(("300", "301")) for t in tks_c]))] = 0.20
        lim[:, bt_c == 2] = 0.30
        if ist > i16:
            mst = rows_raw < ist
            if mst.any():
                st_sub = np.array(mm_st[np.ix_(rows_raw[mst], cols)], dtype=bool)
                lim[mst] = np.where((bt_c[None, :] == 0) & st_sub, 0.05, lim[mst])
        prev_c = lag_mat(ac_ff[:, c0:c1], 1)[rows_raw]
        qf_sub = np.array(mm_qf[np.ix_(rows_raw, cols)], dtype=np.float32)
        hi_sub = np.array(mm_hi[np.ix_(rows_raw, cols)], dtype=np.float32)
        zt_px = np.round(prev_c * qf_sub * (1.0 + lim), 2)
        tzt_sl[:, c0:c1] = (ht_sl[:, c0:c1] & np.isfinite(zt_px) & (hi_sub >= zt_px - 0.01)).astype(np.float32)
    ds.put("tzt_e", tzt_sl)
    del mm_hi, mm_qf, mm_st, tzt_sl, ac_ff, ht_sl
    gc.collect()

    # SW1/SW2 + D6 temporal ZT counts + D8 daily SW1 turnover shares
    sw1_full, sw2_full, _, vocab = build_sw123_pit(ctx)
    ds.put("sw1_e", sel_rows(sw1_full, out_idx).copy())
    ds.put("sw2_e", sel_rows(sw2_full, out_idx).copy())
    ds.put_meta("vocab", vocab)
    sw1_n = vocab["sw1"]
    unk2 = vocab["unk2"]
    n_sw2 = len(vocab["sw2"])

    # Precompute D6 temporal ZT rolling sums on daily rows then slice
    zt_5_full = rolling_sum(is_zt_full, 5, min_p=1)
    ds.put("zt_5_e", sel_rows(zt_5_full, out_idx).copy())
    ds.put("prev_zt_5_e", sel_rows(lag_mat(zt_5_full, 1), out_idx).copy())
    del zt_5_full
    ds.put("zt_20_e", sel_rows(rolling_sum(is_zt_full, 20, min_p=1), out_idx).copy())
    ds.put("zt_250_e", sel_rows(rolling_sum(is_zt_full, 250, min_p=20), out_idx).copy())
    ds.put("yz_10_e", sel_rows(rolling_sum(is_yz_full, 10, min_p=1), out_idx).copy())
    del is_yz_full

    sw2_zt_cnt = np.zeros((T_ev, N), dtype=np.float32)
    for t in range(T_ev):
        ok = trad_full[t] & (sw2_full[t] != unk2) & (sw2_full[t] >= 0)
        if not ok.any():
            continue
        g = sw2_full[t, ok].astype(np.int32)
        sc = np.bincount(g, weights=is_zt_full[t, ok].astype(np.float64), minlength=n_sw2)
        sw2_zt_cnt[t] = np.where(sw2_full[t] != unk2, sc[np.clip(sw2_full[t], 0, n_sw2 - 1)], 0.0)
    ds.put("sw2_zt_cnt_e", sel_rows(sw2_zt_cnt, out_idx).copy())
    ds.put("sw2_zt_5d_sum_e", sel_rows(rolling_sum(sw2_zt_cnt, 5, min_p=1), out_idx).copy())
    del is_zt_full, sw2_zt_cnt, sw2_full
    gc.collect()

    # Amount metrics + D8 daily sector turnover share vectors (1D T_ev vectors -> tiny!)
    amt = load_raw_slice(ctx, "amount")
    amt_tr = np.where(ht_all & (amt > 0), amt, np.nan).astype(np.float32)
    amt_full = amt[i16:].astype(np.float32)
    del amt, ht_all

    s1_c = np.clip(sw1_full, 0, len(sw1_n) - 1)
    is_ph_f = np.array([nm == "医药生物" for nm in sw1_n], dtype=bool)[s1_c]
    is_co_f = np.array([nm in {"食品饮料", "家用电器", "商贸零售", "社会服务"} for nm in sw1_n], dtype=bool)[s1_c]
    is_tm_f = np.array([nm in {"电子", "计算机", "通信", "传媒"} for nm in sw1_n], dtype=bool)[s1_c]
    del sw1_full, s1_c

    amt_i64 = np.where(trad_full & np.isfinite(amt_full) & (amt_full > 0), np.round(amt_full), 0.0).astype(np.int64)
    tot_amt_d = np.maximum(np.sum(amt_i64, axis=1, dtype=np.int64).astype(np.float64), 1.0)
    ph_amt_sh = (np.sum(np.where(is_ph_f, amt_i64, 0), axis=1, dtype=np.int64).astype(np.float64) / tot_amt_d).astype(np.float64)
    cons_amt_sh = (np.sum(np.where(is_co_f, amt_i64, 0), axis=1, dtype=np.int64).astype(np.float64) / tot_amt_d).astype(np.float64)
    tmt_amt_sh = (np.sum(np.where(is_tm_f, amt_i64, 0), axis=1, dtype=np.int64).astype(np.float64) / tot_amt_d).astype(np.float64)
    del amt_i64, trad_full, is_co_f, is_tm_f, tot_amt_d
    np.savez(ds._root / "_d8_shares.npz", ph_amt_sh=ph_amt_sh, cons_amt_sh=cons_amt_sh, tmt_amt_sh=tmt_amt_sh, is_ph_f=is_ph_f[0])
    del ph_amt_sh, cons_amt_sh, tmt_amt_sh, is_ph_f

    amt5 = rolling_mean(amt_tr, 5, min_p=3)[i16:]
    amt20_pre = lag_mat(rolling_mean(amt_tr, 20, min_p=10), 1)[i16:]
    del amt_tr
    ds.put("spk1_e", sel_rows(np.where(ht_full, amt_full / np.maximum(amt20_pre, 1e5), np.nan).astype(np.float32), out_idx).copy())
    ds.put("spk5_e", sel_rows(np.where(ht_full, amt5 / np.maximum(amt20_pre, 1e5), np.nan).astype(np.float32), out_idx).copy())
    del amt_full, amt5, amt20_pre, ht_full

    ds.put("fmv_e", load_raw_slice(ctx, "float_mv_yi", eval_only=True, out_idx=out_idx))
    ds.put("tmv_e", load_raw_slice(ctx, "total_mv_yi", eval_only=True, out_idx=out_idx))
    gc.collect()
    check_mem("Part3_Store")


def _build_domain6(ctx: dict, collector: FactorCollector, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Domain 6: Margin Financing Lock-up & Micro-Tape Structure (60 factors)."""
    print("[S2-P3] Building Domain 6 (Margin_Lock_Micro_Tape, 60 factors)...", flush=True)
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    i16, i21_ev, T_ev, N = ctx["i16"], ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]
    sw2_e = ds["sw2_e"]
    unk2 = ds.get("vocab")["unk2"]
    M = len(ht_e)
    cut_21 = (out_idx < i21_ev) if out_idx is not None else np.arange(T_ev) < i21_ev

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    def _emit6(nm: str, mat: np.ndarray, gran: str = "continuous", era_scope: str = "10y_full") -> None:
        collector.add(nm, "D6_Margin_Lock_Micro_Tape", _m(mat), granularity=gran, era_scope=era_scope)

    # --- Part A: Margin Financing (32 factors, 10y_full) ---
    m_rz = _load_margin_cols(ctx, ["rzye"])
    rzye_ff = pd.DataFrame(m_rz.pop("rzye")).ffill(limit=3).to_numpy(np.float32)
    del m_rz; gc.collect()
    rzye_e = sel_rows(rzye_ff[i16:], out_idx).copy()
    is_marg_elig = np.isfinite(rzye_e).astype(np.float32)

    _emit6("d6_rzye_log", np.log1p(np.maximum(rzye_e, 0.0) / 1e8))
    _emit6("d6_is_margin_elig", is_marg_elig, "binary")

    chg5 = chg20 = None
    for w in (5, 10, 20, 60):
        prv = lag_mat(rzye_ff, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            chg = sel_rows(np.where((prv > 1e6) & np.isfinite(rzye_ff), np.clip(rzye_ff / prv - 1.0, -0.8, 3.0), np.nan)[i16:], out_idx).astype(np.float32)
        del prv
        _emit6(f"d6_rzye_chg_{w}d", chg)
        if w == 5:
            chg5 = chg
        elif w == 20:
            chg20 = chg
            _emit6("d6_rzye_chg20_sw2_rk", within_sw_rank_pct(chg, sw2_e, trad_e, unk2, 4))
        else:
            del chg
    _emit6("d6_rzye_slope_accel", chg5 - chg20 / 4.0)
    del chg5
    _emit6("d6_rzye_250d_pct", sel_rows(rolling_rank_pct(rzye_ff, 250, min_p=60)[i16:], out_idx).copy())
    del rzye_ff; gc.collect()

    m_rq = _load_margin_cols(ctx, ["rqye", "rzyezb"])
    rqye_e = sel_rows(pd.DataFrame(m_rq.pop("rqye")).ffill(limit=3).to_numpy(np.float32)[i16:], out_idx).copy()
    zb_e = sel_rows(pd.DataFrame(m_rq.pop("rzyezb")).ffill(limit=3).to_numpy(np.float32)[i16:], out_idx).copy()
    del m_rq; gc.collect()

    _emit6("d6_rzyezb_fmv", zb_e)
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit6("d6_rz_rq_ratio", np.where(np.isfinite(rzye_e), np.log1p(np.maximum(rzye_e, 0.0) / np.maximum(rqye_e, 1e5)), np.nan).astype(np.float32))
        _emit6("d6_neg_rqye_rzye", np.where(rzye_e > 1e6, -np.clip(np.nan_to_num(rqye_e, nan=0.0) / rzye_e, 0.0, 0.5), np.nan).astype(np.float32))
    del rqye_e
    _emit6("d6_rz_overheat_crowd_neg", np.where(np.isfinite(zb_e), -np.maximum(zb_e - 8.0, 0.0), np.nan).astype(np.float32))

    amt_all = load_raw_slice(ctx, "amount")
    amt_lag1 = lag_mat(amt_all, 1)
    del amt_all
    amt5_s = sel_rows(rolling_sum(amt_lag1, 5, min_p=3)[i16:], out_idx).copy()
    amt20_s = sel_rows(rolling_sum(amt_lag1, 20, min_p=10)[i16:], out_idx).copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        _emit6("d6_rzye_to_amt20", np.where(amt20_s > 1e5, np.clip(rzye_e / np.maximum(amt20_s, 1e6), 0.0, 20.0), np.nan))
    del rzye_e; gc.collect()

    m2 = _load_margin_cols(ctx, ["rzjme", "rzmre"])
    rzjme, rzmre = m2.pop("rzjme"), m2.pop("rzmre"); del m2
    fmv_lag1_e = sel_rows(lag_mat(load_raw_slice(ctx, "float_mv_yi"), 1)[i16:], out_idx).astype(np.float32) * 1e8

    rz5 = rz20 = None
    for w, clp in [(1, 0.05), (5, 0.10), (10, 0.15), (20, 0.25)]:
        s_j = sel_rows(rzjme[i16:] if w == 1 else rolling_sum(rzjme, w, min_p=max(2, w // 2))[i16:], out_idx).copy()
        mat_w = np.where(fmv_lag1_e > 1e6, np.clip(s_j / fmv_lag1_e, -clp, clp), np.nan).astype(np.float32)
        _emit6(f"d6_rzjme_{w}d_fmv", mat_w)
        if w == 5:
            rz5 = mat_w
            with np.errstate(divide="ignore", invalid="ignore"):
                _emit6("d6_rzjme_5d_amt5", np.where(amt5_s > 1e6, np.clip(s_j / amt5_s, -0.3, 0.3), np.nan))
            _emit6("d6_rzjme_5d_sw2_rk", within_sw_rank_pct(mat_w, sw2_e, trad_e, unk2, 4))
        elif w == 20:
            rz20 = mat_w
            with np.errstate(divide="ignore", invalid="ignore"):
                _emit6("d6_rzjme_20d_amt20", np.where(amt20_s > 1e6, np.clip(s_j / amt20_s, -0.2, 0.2), np.nan))
        else:
            del mat_w
        del s_j
    _emit6("d6_rz_accel_5_20", rz5 - rz20 / 4.0)
    consec_b = sel_rows(rolling_sum((rzjme > 0).astype(np.float32), 10, min_p=5)[i16:], out_idx).copy()
    _emit6("d6_rz_consec_buy_10d", np.where(np.isfinite(zb_e), consec_b, np.nan))
    del rzjme, zb_e, consec_b, fmv_lag1_e, amt5_s, amt20_s, rz20; gc.collect()

    with np.errstate(divide="ignore", invalid="ignore"):
        rzm_sh1 = np.where((amt_lag1 > 1e5) & np.isfinite(rzmre), np.clip(rzmre / amt_lag1, 0.0, 0.8), np.nan).astype(np.float32)
    del rzmre, amt_lag1
    rzm_sh5 = sel_rows(rolling_mean(rzm_sh1, 5, min_p=3)[i16:], out_idx).copy()
    rzm_sh20 = sel_rows(rolling_mean(rzm_sh1, 20, min_p=10)[i16:], out_idx).copy()
    _emit6("d6_rzmre_share_1d", sel_rows(rzm_sh1[i16:], out_idx).copy())
    _emit6("d6_rzmre_share_5d", rzm_sh5)
    _emit6("d6_rzmre_share_20d", rzm_sh20)
    _emit6("d6_rzmre_share_5_vs_20", rzm_sh5 - rzm_sh20)
    _emit6("d6_rzmre_5d_sw2_rk", within_sw_rank_pct(rzm_sh5, sw2_e, trad_e, unk2, 4))
    del rzm_sh1, rzm_sh20; gc.collect()

    r20_e = ds["r20_e"]
    rk_r20 = cs_rank_pct(r20_e, trad_e)
    rk_in_sw2 = within_sw_rank_pct(r20_e, sw2_e, trad_e, unk2, 4)
    rk_rzm5 = cs_rank_pct(rzm_sh5, trad_e)
    _emit6("d6_ix_rzmre5_x_rk_sw2", rk_rzm5 * rk_in_sw2)
    _emit6("d6_ix_rzjme5_x_r20", cs_rank_pct(rz5, trad_e) * rk_r20)
    _emit6("d6_ix_rzye_chg20_x_r20", cs_rank_pct(chg20, trad_e) * rk_r20)
    _emit6("d6_ix_margin_x_gentle_vol", rk_rzm5 * cs_rank_pct(ds["spk5_e"], trad_e))
    _emit6("d6_ix_margin_elig_x_r20", is_marg_elig * rk_r20)
    del rzm_sh5, rz5, chg20, rk_in_sw2, rk_rzm5, is_marg_elig, rk_r20
    ds._lru.clear(); gc.collect()

    # --- Part B: 10y Price-Based ZT & Sector Linkage (12 factors, 10y_full) ---
    is_zt = ds["is_zt_e"]
    is_yz = ds["is_yz_e"]
    zt_5 = ds["zt_5_e"]
    prev_zt_5 = ds["prev_zt_5_e"]
    sw2_zt_cnt = ds["sw2_zt_cnt_e"]
    sw2_zt_ge3 = (sw2_zt_cnt >= 3.0).astype(np.float32)
    non_yizi_fb = ((is_zt > 0) & (is_yz == 0) & (np.nan_to_num(prev_zt_5, 0.0) == 0.0)).astype(np.float32)
    post_zt_pull = ((np.nan_to_num(prev_zt_5, 0.0) >= 1.0) & (is_zt == 0) & (ds["spk5_e"] < 1.05) & (ds["r1_e"] <= 0.02) & (ds["ac_e"] >= ds["ma10_e"] * 0.98)).astype(np.float32)

    _emit6("d6_sw2_zt_cnt_t0", sw2_zt_cnt, "discrete")
    _emit6("d6_sw2_zt_ge3_confirm", sw2_zt_ge3, "binary")
    _emit6("d6_non_yizi_first_zt_10y", non_yizi_fb, "binary")
    _emit6("d6_non_yizi_zt_x_peer3", non_yizi_fb * sw2_zt_ge3, "binary")
    _emit6("d6_zt_20d_cnt", ds["zt_20_e"], "discrete")
    _emit6("d6_anti_consec_yizi_10d", -np.maximum(ds["yz_10_e"] - 1.0, 0.0), "discrete")
    _emit6("d6_anti_consec_zt_gt3", -(zt_5 > 3.0).astype(np.float32), "binary")
    _emit6("d6_post_zt_gentle_pullback", post_zt_pull, "binary")
    _emit6("d6_zt_break_open_trap", -((ds["tzt_e"] > 0) & (is_zt == 0)).astype(np.float32), "binary")
    _emit6("d6_sw2_zt_5d_sum", ds["sw2_zt_5d_sum_e"])
    r5_e = ds["r5_e"]
    _emit6("d6_sw2_zt_ge3_x_rk_sw2", sw2_zt_ge3 * within_sw_rank_pct(r5_e, sw2_e, trad_e, unk2, 4))
    _emit6("d6_zt_gene_250d_x_r5", np.log1p(ds["zt_250_e"]) * cs_rank_pct(r5_e, trad_e))
    del zt_5, prev_zt_5, sw2_zt_cnt, sw2_zt_ge3, non_yizi_fb, post_zt_pull, r5_e, is_zt
    ds._lru.clear(); gc.collect()

    # --- Part C: 2021+ ZT Micro-Tape + Xueqiu/Guba Anti-Poison (16 factors, 2021_plus_only -> Guard=NaN) ---
    if collector.keep_names is not None and not any(
        f.startswith(("d6_micro_", "d6_xq_", "d6_gb_", "d6_anti_mv")) for f in collector.keep_names
    ):
        del is_yz, r20_e
        ds._lru.clear(); gc.collect()
        check_mem("Part3_Domain6")
        return

    def _m21(x):
        out = np.where(ht_e, x, np.nan).astype(np.float32)
        out[cut_21] = np.nan
        return out

    def _emit6_21(nm: str, mat: np.ndarray, gran: str = "continuous") -> None:
        collector.add(nm, "D6_Margin_Lock_Micro_Tape", _m21(mat), granularity=gran, era_scope="2021_plus_only")

    conn_z = sqlite_ro(DATA_DIR / "zt_micro_tape_5y_pit.db")
    zdf = pd.read_sql_query(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, board_count, open_board_count, plate_name "
        "FROM zt_micro_tape WHERE trade_date <= ?",
        conn_z, params=(cutoff,),
    )
    conn_z.close()

    zt_hit = np.zeros((T_ev, N), dtype=np.int8)
    zt_bc = np.zeros((T_ev, N), dtype=np.int16)
    zt_ob = np.zeros((T_ev, N), dtype=np.int16)
    zt_fst_late = np.zeros((T_ev, N), dtype=np.int8)
    zt_fst_early = np.zeros((T_ev, N), dtype=np.int8)
    zt_fst_le14 = np.zeros((T_ev, N), dtype=np.int8)
    zt_seal_log = np.zeros((T_ev, N), dtype=np.float32)
    zt_peer = np.zeros((T_ev, N), dtype=np.float32)

    d_ev_i = ctx["d_ev_to_i"]
    plate_cnts = zdf.groupby(["trade_date", "plate_name"]).size().to_dict()
    for r in zdf.itertuples(index=False):
        ei = d_ev_i.get(str(r.trade_date)[:10])
        cj = c6_j.get(str(r.sec_code).zfill(6))
        if ei is None or cj is None:
            continue
        zt_hit[ei, cj] = 1
        zt_bc[ei, cj] = int(r.board_count) if pd.notna(r.board_count) else 1
        zt_ob[ei, cj] = int(r.open_board_count) if pd.notna(r.open_board_count) else 0
        fst = str(r.first_seal_time or "15:00:00")
        if fst >= "14:30:00": zt_fst_late[ei, cj] = 1
        if fst <= "10:30:00": zt_fst_early[ei, cj] = 1
        if fst <= "14:00:00": zt_fst_le14[ei, cj] = 1
        zt_seal_log[ei, cj] = float(np.log1p(max(0.0, float(r.seal_amount or 0.0)) / 1e7))
        zt_peer[ei, cj] = float(plate_cnts.get((r.trade_date, r.plate_name), 1))
    del zdf, plate_cnts

    zt_peer_ge3_5d = sel_rows(rolling_max((zt_peer >= 3.0).astype(np.float32), 5, min_p=1), out_idx).copy()
    zt_hit_sl = sel_rows(zt_hit, out_idx).copy(); del zt_hit
    zt_bc_sl = sel_rows(zt_bc, out_idx).copy(); del zt_bc
    zt_ob_sl = sel_rows(zt_ob, out_idx).copy(); del zt_ob
    zt_fst_late_sl = sel_rows(zt_fst_late, out_idx).copy(); del zt_fst_late
    zt_fst_early_sl = sel_rows(zt_fst_early, out_idx).copy(); del zt_fst_early
    zt_fst_le14_sl = sel_rows(zt_fst_le14, out_idx).copy(); del zt_fst_le14
    zt_seal_log_sl = sel_rows(zt_seal_log, out_idx).copy(); del zt_seal_log
    zt_peer_sl = sel_rows(zt_peer, out_idx).copy(); del zt_peer
    gc.collect()

    # Xueqiu & Guba strictly by created_time_str/pub_time <= cutoff & 15:00 cutoff (NEVER d1_date!)
    conn_x = sqlite_ro(DATA_DIR / "xueqiu_guba_5y_pit.db")
    xq_cnt = np.zeros((T_ev, N), dtype=np.float32)
    cur_x = conn_x.execute(
        "SELECT symbol, created_time_str FROM xueqiu_posts "
        "WHERE created_time_str >= '2020-07-01' AND substr(created_time_str,1,10) <= ?",
        (cutoff,),
    )
    xb = cur_x.fetchmany(15000)
    while xb:
        eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in xb], dtype=object), dates_ev, "15:00:00")
        for i, (sym, _) in enumerate(xb):
            ei = int(eod[i])
            if ei >= T_ev: continue
            cj = c6_j.get(str(sym or "").strip().zfill(6))
            if cj is not None:
                xq_cnt[ei, cj] += 1.0
        xb = cur_x.fetchmany(15000)
    xq_5d_sl = sel_rows(rolling_sum(xq_cnt, 5, min_p=1), out_idx).copy()
    xq_cnt_sl = sel_rows(xq_cnt, out_idx).copy()
    del xq_cnt; gc.collect()

    gb_cnt = np.zeros((T_ev, N), dtype=np.float32)
    gb_panic = np.zeros((T_ev, N), dtype=np.float32)
    rx_panic = re.compile(r"(割肉|崩盘|跌停|暴雷|退市|套牢|清仓|绝望|腰斩)")
    cur_g = conn_x.execute(
        "SELECT sec_code, pub_time, title FROM guba_posts "
        "WHERE pub_time >= '2020-07-01' AND substr(pub_time,1,10) <= ?",
        (cutoff,),
    )
    gb = cur_g.fetchmany(50000)
    while gb:
        eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in gb], dtype=object), dates_ev, "15:00:00")
        for i, (c6, _, ti) in enumerate(gb):
            ei = int(eod[i])
            if ei >= T_ev: continue
            cj = c6_j.get(str(c6 or "").strip().zfill(6))
            if cj is not None:
                gb_cnt[ei, cj] += 1.0
                if rx_panic.search(str(ti or "")):
                    gb_panic[ei, cj] += 1.0
        gb = cur_g.fetchmany(50000)
    conn_x.close()

    gb_5d_sl = sel_rows(rolling_sum(gb_cnt, 5, min_p=1), out_idx).copy()
    gb_cnt_sl = sel_rows(gb_cnt, out_idx).copy(); del gb_cnt
    gb_panic_sl = sel_rows(gb_panic, out_idx).copy(); del gb_panic
    gc.collect()

    fmv_e = ds["fmv_e"]
    tmv_e = ds["tmv_e"]
    xq_rk = cs_rank_pct(xq_5d_sl, trad_e)
    gb_rk = cs_rank_pct(gb_5d_sl, trad_e)
    gb_panic_rat = np.where(gb_cnt_sl > 0, gb_panic_sl / np.maximum(gb_cnt_sl, 1.0), 0.0).astype(np.float32)
    is_fb_clean = ((zt_hit_sl > 0) & (zt_bc_sl == 1.0) & (is_yz == 0)).astype(np.float32)

    _emit6_21("d6_micro_zt_board1", is_fb_clean, "binary")
    _emit6_21("d6_micro_zt_div_reseal", ((zt_hit_sl > 0) & (zt_bc_sl == 1.0) & (zt_ob_sl == 1.0) & (zt_fst_le14_sl > 0) & (is_yz == 0)).astype(np.float32), "binary")
    _emit6_21("d6_micro_zt_clean_early", ((zt_hit_sl > 0) & (zt_bc_sl == 1.0) & (zt_ob_sl == 0.0) & (zt_fst_early_sl > 0) & (is_yz == 0)).astype(np.float32), "binary")
    _emit6_21("d6_micro_plate_peer_cnt", zt_peer_sl, "discrete")
    _emit6_21("d6_micro_zt_peer_ge3_confirm", is_fb_clean * (zt_peer_sl >= 3.0).astype(np.float32), "binary")
    _emit6_21("d6_micro_anti_late_seal_1430", -((zt_hit_sl > 0) & (zt_fst_late_sl > 0)).astype(np.float32), "binary")
    _emit6_21("d6_micro_anti_lone_wolf", -((zt_hit_sl > 0) & (zt_peer_sl <= 2.0)).astype(np.float32), "binary")
    _emit6_21("d6_micro_anti_rotten_high", -((zt_hit_sl > 0) & (r20_e >= 0.35) & (ds["spk1_e"] >= 2.5) & (zt_ob_sl == 1.0)).astype(np.float32), "binary")
    _emit6_21("d6_micro_seal_amt_log", zt_seal_log_sl)
    _emit6_21("d6_xq_5d_cs_pct", xq_rk)
    _emit6_21("d6_gb_5d_cs_pct", gb_rk)
    _emit6_21("d6_gb_panic_ratio", gb_panic_rat)
    _emit6_21("d6_anti_mv150_zt_xq_poison", -(((fmv_e >= 150.0) | (tmv_e >= 150.0)) & (zt_hit_sl > 0) & (xq_cnt_sl >= 1.0)).astype(np.float32), "binary")
    _emit6_21("d6_anti_mv100_zt_xq5d_poison", -((tmv_e >= 100.0) & (zt_hit_sl > 0) & (xq_5d_sl >= 1.0)).astype(np.float32), "binary")
    _emit6_21("d6_micro_clean_zt_peer3_noxq", (is_fb_clean * (zt_peer_sl >= 3.0).astype(np.float32) * (xq_cnt_sl == 0.0).astype(np.float32)), "binary")
    _emit6_21("d6_micro_zt_peer3_5d_noncrowd", zt_peer_ge3_5d * (1.0 - np.nan_to_num(gb_rk, 0.5)))

    del zt_hit_sl, zt_bc_sl, zt_ob_sl, zt_fst_late_sl, zt_fst_early_sl, zt_fst_le14_sl, zt_seal_log_sl, zt_peer_sl
    del xq_cnt_sl, xq_5d_sl, xq_rk, gb_cnt_sl, gb_panic_sl, gb_5d_sl, gb_rk, gb_panic_rat, is_fb_clean, fmv_e, tmv_e, is_yz, r20_e, zt_peer_ge3_5d
    ds._lru.clear(); gc.collect()
    check_mem("Part3_Domain6")


def _build_domain7(ctx: dict, collector: FactorCollector, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Domain 7: Strict PIT Concept First-Add + MAINOP Product Match + KPL->IR Sequence (64 factors, 2021_plus_only)."""
    print("[S2-P3] Building Domain 7 (Concept_FirstAdd_Mainop_PIT, 64 factors, 2021+)...", flush=True)
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    i16, i21_ev, T_ev, N = ctx["i16"], ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]
    dl_e = ds["dl_e"]
    sw2_e = ds["sw2_e"]
    unk2 = ds.get("vocab")["unk2"]
    cut_21 = (out_idx < i21_ev) if out_idx is not None else np.arange(T_ev) < i21_ev

    def _m21(x):
        out = np.where(ht_e, x, np.nan).astype(np.float32)
        out[cut_21] = np.nan
        return out

    def _emit7(nm: str, mat: np.ndarray, gran: str = "continuous") -> None:
        collector.add(nm, "D7_Concept_FirstAdd_Mainop_PIT", _m21(mat), granularity=gran, era_scope="2021_plus_only")

    with DiskArrayStore(base_dir=W2A_DIR, max_ram_items=2) as d7:
        # 1) Read ONLY causal columns from a_concept_business_pit.parquet
        cb = pd.read_parquet(
            DATA_DIR / "a_concept_business_pit.parquet",
            columns=["record_type", "pit_avail_date", "report_date", "notice_date_imputed", "code", "item_name", "revenue_pct", "gross_margin", "revenue_amt", "mainop_type"],
        )
        cb["pdate"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
        cb = cb[cb["pdate"] <= cutoff].copy()
        cb["cj"] = cb["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        cb = cb[cb["cj"] >= 0].copy()

        # --- A. MAINOP_PRODUCT_PIT ---
        mp = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["mainop_type"].astype(str) == "2") & (cb["notice_date_imputed"].fillna(0).astype(int) == 0)].copy()
        mp["ei"] = np.searchsorted(dates_ev, mp["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
        mp = mp[mp["ei"] < T_ev].copy()
        mp["item_s"] = mp["item_name"].astype(str).str.strip()
        mp = mp[~mp["item_s"].str.contains(r"^(?:其他|其它|合计|小计|分部间抵销|补充|抵销)", regex=True)].copy()
        mp["rev_pct"] = pd.to_numeric(mp["revenue_pct"], errors="coerce")
        mp["gm"] = pd.to_numeric(mp["gross_margin"], errors="coerce")
        mp["rev_amt"] = pd.to_numeric(mp["revenue_amt"], errors="coerce")
        mp = mp.sort_values(["cj", "ei", "report_date", "item_s"]).reset_index(drop=True)

        mp_top1 = np.full((T_ev, N), np.nan, dtype=np.float32)
        mp_top2 = np.full((T_ev, N), np.nan, dtype=np.float32)
        mp_hhi = np.full((T_ev, N), np.nan, dtype=np.float32)
        mp_gm = np.full((T_ev, N), np.nan, dtype=np.float32)
        mp_new_max_pct = np.zeros((T_ev, N), dtype=np.float32)
        prod_timeline: dict[int, list[tuple[int, list[tuple[str, float]]]]] = defaultdict(list)

        for cj, grp in mp.groupby("cj", sort=False):
            seen_prods: set[str] = set()
            n_filings = 0
            for (ei, _rpt), fg in grp.groupby(["ei", "report_date"], sort=True):
                ei_i = int(ei)
                pcts = fg["rev_pct"].dropna().to_numpy(np.float64)
                if len(pcts) > 0:
                    pcts_norm = np.clip(pcts / 100.0, 0.0, 1.0) if np.nanmax(pcts) > 1.5 else np.clip(pcts, 0.0, 1.0)
                    sp = np.sort(pcts_norm)[::-1]
                    mp_top1[ei_i, cj] = np.float32(sp[0])
                    mp_top2[ei_i, cj] = np.float32(sp[:2].sum())
                    mp_hhi[ei_i, cj] = np.float32(np.sum(sp ** 2))
                gms = fg["gm"].to_numpy(np.float64)
                amts = fg["rev_amt"].to_numpy(np.float64)
                ok_g = np.isfinite(gms) & np.isfinite(amts) & (amts > 0)
                if ok_g.any():
                    mp_gm[ei_i, cj] = np.float32(np.sum(gms[ok_g] * amts[ok_g]) / np.sum(amts[ok_g]))
                elif np.isfinite(gms).any():
                    mp_gm[ei_i, cj] = np.float32(np.nanmean(gms))

                prods_here = []
                new_max = 0.0
                for row in fg.itertuples(index=False):
                    p_nm = row.item_s
                    rp_v = float(row.rev_pct) if pd.notna(row.rev_pct) else 0.0
                    rp_n = float(np.clip(rp_v / 100.0 if rp_v > 1.5 else rp_v, 0.0, 1.0))
                    prods_here.append((p_nm, rp_n))
                    if n_filings >= 2 and p_nm not in seen_prods:
                        new_max = max(new_max, rp_n)
                    seen_prods.add(p_nm)
                if new_max > 0:
                    mp_new_max_pct[ei_i, cj] = np.float32(new_max)
                prod_timeline[int(cj)].append((ei_i, prods_here))
                n_filings += 1
        del mp; gc.collect()

        for nm_m, m in [("mp_top1", mp_top1), ("mp_top2", mp_top2), ("mp_hhi", mp_hhi)]:
            for c0 in range(0, N, 400):
                c1 = min(N, c0 + 400)
                m[:, c0:c1] = pd.DataFrame(m[:, c0:c1]).ffill(limit=260).to_numpy(np.float32)
            d7.put(nm_m, sel_rows(m, out_idx).copy())
        del mp_top1, mp_top2, mp_hhi

        for c0 in range(0, N, 400):
            c1 = min(N, c0 + 400)
            mp_gm[:, c0:c1] = pd.DataFrame(mp_gm[:, c0:c1]).ffill(limit=260).to_numpy(np.float32)
        d7.put("mp_gm", sel_rows(mp_gm, out_idx).copy())
        d7.put("mp_gm_yoy", sel_rows((mp_gm - lag_mat(mp_gm, 250)).astype(np.float32), out_idx).copy())
        del mp_gm

        mp_new_pct_120 = sel_rows(rolling_max(mp_new_max_pct, 120, min_p=1), out_idx).copy()
        del mp_new_max_pct
        d7.put("mp_new_pct_120", mp_new_pct_120)
        del mp_new_pct_120
        gc.collect()

        # --- B. KPL_CONCEPT_FIRST_ADD_PIT + Core Product Match + Causal Fade Recidivist ---
        kpl = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].copy()
        kpl["pname"] = kpl["item_name"].astype(str).str.strip()
        kpl = kpl[(kpl["pname"].str.len() >= 2) & (~kpl["pname"].str.contains(KPL_EXCLUDE_RE, regex=True))].copy()
        plate_birth = kpl.groupby("pname")["pdate"].min().to_dict()
        kpl["ei"] = np.searchsorted(dates_ev, kpl["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
        kpl["birth_ei"] = np.searchsorted(dates_ev, np.array([plate_birth[p] for p in kpl["pname"]], dtype="<U10"), side="right").astype(np.int32)
        kpl = kpl[kpl["ei"] < T_ev].sort_values(["cj", "ei"]).reset_index(drop=True)

        # Forward-filled daily ac_full ONLY briefly for strictly causal 5d fade lookup
        ht_ev_full = load_raw_slice(ctx, "has_trade", eval_only=True)
        ac_raw = load_raw_slice(ctx, "adj_close", eval_only=True)
        ac_ev_full = np.where(ht_ev_full, ac_raw, np.nan).astype(np.float32)
        del ht_ev_full, ac_raw
        for c0 in range(0, N, 500):
            c1 = min(N, c0 + 500)
            ac_ev_full[:, c0:c1] = pd.DataFrame(ac_ev_full[:, c0:c1]).ffill().to_numpy(np.float32)

        k_ei = kpl["ei"].to_numpy(np.int32)
        k_cj = kpl["cj"].to_numpy(np.int32)
        k_pn = kpl["pname"].tolist()
        k_bei = kpl["birth_ei"].to_numpy(np.int32)
        k_match_pct = np.zeros(len(kpl), dtype=np.float32)
        k_fade_flag = np.zeros(len(kpl), dtype=np.float32)
        last_cj = -1
        prior_events: list[tuple[int, float]] = []

        for idx_k in range(len(kpl)):
            cj_i = int(k_cj[idx_k])
            ei_i = int(k_ei[idx_k])
            if cj_i != last_cj:
                last_cj = cj_i
                prior_events.clear()
            tl = prod_timeline.get(cj_i)
            if tl:
                prods_c = None
                for pei, pr_list in tl:
                    if pei <= ei_i:
                        prods_c = pr_list
                    else:
                        break
                if prods_c:
                    k_match_pct[idx_k] = _match_concept_to_products(k_pn[idx_k], prods_c)
            done_rets = [r5 for ep, r5 in prior_events if ep + 5 <= ei_i and np.isfinite(r5)]
            if len(done_rets) >= 2 and np.mean([1.0 if r < -0.01 else 0.0 for r in done_rets]) >= 0.70:
                k_fade_flag[idx_k] = 1.0
            if ei_i + 5 < T_ev and np.isfinite(ac_ev_full[ei_i, cj_i]) and ac_ev_full[ei_i, cj_i] > 0 and np.isfinite(ac_ev_full[ei_i + 5, cj_i]):
                r5_ev = float(ac_ev_full[ei_i + 5, cj_i] / ac_ev_full[ei_i, cj_i] - 1.0)
            else:
                r5_ev = np.nan
            prior_events.append((ei_i, r5_ev))
        del ac_ev_full, prod_timeline, kpl
        gc.collect()

        kpl_day_cnt = np.zeros((T_ev, N), dtype=np.float32)
        np.add.at(kpl_day_cnt, (k_ei, k_cj), 1.0)
        d7.put("cum_concepts", sel_rows(np.cumsum(kpl_day_cnt, axis=0), out_idx).copy())
        d7.put("adds_180", sel_rows(rolling_sum(kpl_day_cnt, 180, min_p=1), out_idx).copy())
        d7.put("kpl_5", sel_rows(rolling_sum(kpl_day_cnt, 5, min_p=1), out_idx).copy())
        d7.put("kpl_15", sel_rows(rolling_sum(kpl_day_cnt, 15, min_p=1), out_idx).copy())
        d7.put("kpl_30", sel_rows(rolling_sum(kpl_day_cnt, 30, min_p=1), out_idx).copy())
        d7.put("prior_kpl_60", sel_rows(lag_mat(rolling_sum(kpl_day_cnt, 60, min_p=1), 1), out_idx).copy())

        kpl_fresh = np.zeros((T_ev, N), dtype=np.float32)
        cur_f = np.zeros(N, dtype=np.float32)
        dec10 = np.float32(0.5 ** (1.0 / 10.0))
        for t in range(T_ev):
            cur_f = cur_f * dec10 + (kpl_day_cnt[t] > 0).astype(np.float32)
            kpl_fresh[t] = np.minimum(cur_f, 2.0)
        d7.put("kpl_fresh", sel_rows(kpl_fresh, out_idx).copy())
        del kpl_fresh, kpl_day_cnt

        kpl_day_match = np.zeros((T_ev, N), dtype=np.float32)
        np.add.at(kpl_day_match, (k_ei, k_cj), k_match_pct)
        d7.put("kpl_match_15", sel_rows(rolling_max(kpl_day_match, 15, min_p=1), out_idx).copy())
        del kpl_day_match

        kpl_day_em = np.zeros((T_ev, N), dtype=np.float32)
        is_em = (k_ei - k_bei) <= 120
        if is_em.any():
            np.add.at(kpl_day_em, (k_ei[is_em], k_cj[is_em]), 1.0)
        d7.put("kpl_em_30", sel_rows(rolling_sum(kpl_day_em, 30, min_p=1), out_idx).copy())
        del kpl_day_em

        kpl_day_fade = np.zeros((T_ev, N), dtype=np.float32)
        has_fd = k_fade_flag > 0.5
        if has_fd.any():
            np.add.at(kpl_day_fade, (k_ei[has_fd], k_cj[has_fd]), 1.0)
        d7.put("kpl_fade_15", sel_rows((rolling_sum(kpl_day_fade, 15, min_p=1) > 0).astype(np.float32), out_idx).copy())
        del kpl_day_fade
        gc.collect()

        # --- C. IR_REPORT_CONCEPT_MENTION_PIT ---
        ir_df = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"].copy()
        del cb
        ir_df["pbirth"] = ir_df["item_name"].map(plate_birth)
        ir_df = ir_df[ir_df["pbirth"].notna() & (ir_df["pdate"] >= ir_df["pbirth"])].copy()
        ir_ei = np.searchsorted(dates_ev, ir_df["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
        ir_cj = ir_df["cj"].to_numpy(np.int32)
        ir_is_qa = (ir_df["mainop_type"].astype(str) == "cninfo_ir_qa").to_numpy(bool)
        ir_is_br = (ir_df["mainop_type"].astype(str) == "broker_report").to_numpy(bool)
        del ir_df, plate_birth

        ir_qa_day = np.zeros((T_ev, N), dtype=np.float32)
        ir_br_day = np.zeros((T_ev, N), dtype=np.float32)
        ok_ir = ir_ei < T_ev
        if (ok_ir & ir_is_qa).any():
            np.add.at(ir_qa_day, (ir_ei[ok_ir & ir_is_qa], ir_cj[ok_ir & ir_is_qa]), 1.0)
        if (ok_ir & ir_is_br).any():
            np.add.at(ir_br_day, (ir_ei[ok_ir & ir_is_br], ir_cj[ok_ir & ir_is_br]), 1.0)
        del ir_ei, ir_cj, ir_is_qa, ir_is_br
        d7.put("ir_qa_30", sel_rows(rolling_sum(ir_qa_day, 30, min_p=1), out_idx).copy())
        d7.put("ir_br_30", sel_rows(rolling_sum(ir_br_day, 30, min_p=1), out_idx).copy())
        ir_tot_day = ir_qa_day + ir_br_day
        del ir_qa_day, ir_br_day
        d7.put("ir_tot_15", sel_rows(rolling_sum(ir_tot_day, 15, min_p=1), out_idx).copy())
        d7.put("ir_tot_30", sel_rows(rolling_sum(ir_tot_day, 30, min_p=1), out_idx).copy())
        d7.put("prior_ir_60", sel_rows(lag_mat(rolling_sum(ir_tot_day, 60, min_p=1), 1), out_idx).copy())
        del ir_tot_day
        gc.collect()

        # --- E. CNINFO IR Q&A Hard-Verify vs Evasion (SQLite ?mode=ro) ---
        rules = json.load(open(RESEARCH_DIR / "chain_product_concept_rules.json", encoding="utf-8"))
        hv = rules["ir_hard_verify_keywords"]
        ev_rules = rules["ir_evasion_penalty_keywords"]
        neg_rx = re.compile(hv["negation_guard_window"]["negation_regex"])
        lb_c = int(hv["negation_guard_window"]["lookback_chars"])
        la_c = int(hv["negation_guard_window"]["lookahead_chars"])
        hard_groups = [(float(g["weight"]), re.compile(g["regex"])) for g in hv["groups"]]
        evasion_groups = [(float(g["penalty"]), re.compile(g["regex"])) for g in ev_rules["groups"]]

        ir_hard_day = np.zeros((T_ev, N), dtype=np.float32)
        ir_evas_day = np.zeros((T_ev, N), dtype=np.float32)
        ir_cnt_day = np.zeros((T_ev, N), dtype=np.float32)
        conn_ir = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
        cur_ir = conn_ir.execute(
            "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa "
            "WHERE substr(pub_datetime_cst,1,10) <= ? AND fetch_status='DONE'",
            (cutoff,),
        )
        ib = cur_ir.fetchmany(2500)
        while ib:
            eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in ib], dtype=object), dates_ev, "15:00:00")
            for i, (c6, _, ti, ftxt) in enumerate(ib):
                ei = int(eod[i])
                if ei >= T_ev: continue
                cj = c6_j.get(str(c6).zfill(6))
                if cj is None: continue
                txt = f"{ti or ''}\n{ftxt or ''}"
                ir_cnt_day[ei, cj] += 1.0
                h_sc = 0.0; n_sc = 0.0
                for wt, rx in hard_groups:
                    for m in rx.finditer(txt):
                        if neg_rx.search(txt[max(0, m.start() - lb_c) : min(len(txt), m.end() + la_c)]):
                            n_sc += 3.0
                        else:
                            h_sc += wt
                for pen, rx in evasion_groups:
                    n_sc += len(rx.findall(txt)) * abs(pen)
                ir_hard_day[ei, cj] += h_sc
                ir_evas_day[ei, cj] += n_sc
            ib = cur_ir.fetchmany(2500)
        conn_ir.close()

        ir_hard_30 = sel_rows(rolling_sum(ir_hard_day, 30, min_p=1), out_idx).copy(); del ir_hard_day
        ir_evas_30 = sel_rows(rolling_sum(ir_evas_day, 30, min_p=1), out_idx).copy(); del ir_evas_day
        d7.put("ir_hard_30", ir_hard_30)
        d7.put("ir_evas_30", ir_evas_30)
        d7.put("ir_net_auth_30", (ir_hard_30 - ir_evas_30).astype(np.float32))
        del ir_hard_30, ir_evas_30
        d7.put("ir_cnt_30", sel_rows(rolling_sum(ir_cnt_day, 30, min_p=1), out_idx).copy()); del ir_cnt_day
        gc.collect()

        # --- F. Industry Report & Broker First Coverage ---
        br = pd.read_parquet(
            DATA_DIR / "a_broker_reports_5y_pit.parquet",
            columns=["publish_date", "publish_datetime", "code", "org_name", "is_first_coverage"],
        )
        br["pdate"] = br["publish_date"].astype(str).str.slice(0, 10)
        br = br[(br["pdate"] <= cutoff) & (br["org_name"].fillna("").astype(str).str.strip() != "头豹研究院")].copy()
        br["cj"] = br["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
        br = br[br["cj"] >= 0].copy()
        pdt_comb = np.where(br["publish_datetime"].notna(), br["publish_datetime"].astype(str), br["pdate"].astype(str) + " 18:00:00")
        br["ei"] = map_pub_dt_to_idx(pdt_comb, dates_ev, "15:00:00")
        br = br[br["ei"] < T_ev].reset_index(drop=True)

        br_day = np.zeros((T_ev, N), dtype=np.float32)
        br_fc_day = np.zeros((T_ev, N), dtype=np.float32)
        b_ei = br["ei"].to_numpy(np.int32); b_cj = br["cj"].to_numpy(np.int32)
        np.add.at(br_day, (b_ei, b_cj), 1.0)
        fc_m = br["is_first_coverage"].fillna(False).to_numpy(bool)
        if fc_m.any():
            np.add.at(br_fc_day, (b_ei[fc_m], b_cj[fc_m]), 1.0)
        del br, pdt_comb, b_ei, b_cj, fc_m
        br_30 = sel_rows(rolling_sum(br_day, 30, min_p=1), out_idx).copy()
        br_180_30 = sel_rows(lag_mat(rolling_sum(br_day, 150, min_p=1), 30), out_idx).copy()
        del br_day
        d7.put("br_30", br_30)
        d7.put("br_inflect", ((np.nan_to_num(br_180_30, 0.0) <= 1.0) & (br_30 >= 3.0)).astype(np.float32))
        del br_30, br_180_30
        d7.put("br_fc_30", sel_rows(rolling_sum(br_fc_day, 30, min_p=1), out_idx).copy()); del br_fc_day
        gc.collect()

        # --- Emit 64 Domain 7 factors cleanly from d7 & ds ---
        r20_e = ds["r20_e"]
        spk5_e = ds["spk5_e"]
        tmv_e = ds["tmv_e"]
        is_mat_180 = (dl_e >= 180.0).astype(np.float32)
        is_low_20 = (r20_e < 0.05).astype(np.float32)
        is_pull_5 = (ds["r5_e"] <= 0.0).astype(np.float32)
        is_small_mid = (tmv_e < 150.0).astype(np.float32)
        is_small_50 = (ds["fmv_e"] < 50.0).astype(np.float32)
        is_large_150 = (tmv_e >= 150.0).astype(np.float32)

        mp_top1 = d7["mp_top1"]
        mp_gm_yoy = d7["mp_gm_yoy"]
        mp_new_pct_120 = d7["mp_new_pct_120"]
        mp_new_any_120 = (mp_new_pct_120 > 0).astype(np.float32)
        mp_sweet_5_20 = ((mp_new_pct_120 >= 0.05) & (mp_new_pct_120 <= 0.20)).astype(np.float32)

        _emit7("d7_mainop_top1_pct", mp_top1)
        _emit7("d7_mainop_top2_pct", d7["mp_top2"])
        _emit7("d7_mainop_hhi", d7["mp_hhi"])
        _emit7("d7_mainop_sweet_focus_30_50", ((mp_top1 >= 0.30) & (mp_top1 <= 0.50)).astype(np.float32), "binary")
        _emit7("d7_mainop_wtd_gm", d7["mp_gm"])
        _emit7("d7_mainop_gm_yoy", mp_gm_yoy)
        _emit7("d7_mainop_gentle_gm_exp", ((mp_top1 >= 0.30) & (mp_gm_yoy > 0.0) & (mp_gm_yoy <= 0.025)).astype(np.float32), "binary")
        _emit7("d7_mainop_anti_peak_large", -(is_large_150 * (mp_gm_yoy >= 0.02).astype(np.float32)), "binary")
        _emit7("d7_mainop_new_prod_any_120d", mp_new_any_120, "binary")
        _emit7("d7_mainop_new_prod_pct_120d", mp_new_pct_120)
        _emit7("d7_mainop_new_sweet_5_20", mp_sweet_5_20, "binary")
        _emit7("d7_mainop_new_sweet_x_lowpos", mp_sweet_5_20 * (r20_e < 0.10).astype(np.float32), "binary")
        _emit7("d7_mainop_new_sweet_x_small50", mp_sweet_5_20 * is_small_50, "binary")
        _emit7("d7_mainop_new_anti_lt5_ppt", -((mp_new_any_120 > 0) & (mp_new_pct_120 < 0.05)).astype(np.float32), "binary")
        _emit7("d7_mainop_small_x_gm_exp", is_small_50 * (mp_top1 >= 0.30).astype(np.float32) * (mp_gm_yoy >= 0.02).astype(np.float32), "binary")
        _emit7("d7_mainop_new_sweet_x_gm_yoy", mp_sweet_5_20 * np.clip(np.nan_to_num(mp_gm_yoy, 0.0), -0.2, 0.2))
        del mp_gm_yoy, mp_new_pct_120, is_small_50

        kpl_5 = d7["kpl_5"]
        kpl_15 = d7["kpl_15"]
        kpl_match_15 = d7["kpl_match_15"]
        kpl_em_30 = d7["kpl_em_30"]
        kpl_fresh = d7["kpl_fresh"]
        cum_concepts = d7["cum_concepts"]
        adds_180 = d7["adds_180"]
        has_kpl15 = (kpl_15 >= 1.0).astype(np.float32)
        core_m30 = (kpl_match_15 >= 0.30).astype(np.float32)
        any_m5 = (kpl_match_15 >= 0.05).astype(np.float32)

        _emit7("d7_kpl_add_5d", kpl_5, "discrete")
        _emit7("d7_kpl_add_15d", kpl_15, "discrete")
        _emit7("d7_kpl_fresh_decay10", kpl_fresh)
        _emit7("d7_kpl_em_add_30d", kpl_em_30, "discrete")
        _emit7("d7_kpl_match_rev_pct_15d", kpl_match_15)
        _emit7("d7_kpl_low_pos_core_match", is_mat_180 * is_low_20 * has_kpl15 * core_m30, "binary")
        _emit7("d7_kpl_pullback_mature", is_mat_180 * is_pull_5 * has_kpl15, "binary")
        _emit7("d7_kpl_pullback_core_match", is_mat_180 * is_pull_5 * has_kpl15 * any_m5, "binary")
        _emit7("d7_kpl_low_pos_x_top1_ge30", is_mat_180 * is_low_20 * has_kpl15 * (mp_top1 >= 0.30).astype(np.float32), "binary")
        _emit7("d7_kpl_clean_focus_1_3", is_mat_180 * is_low_20 * has_kpl15 * ((cum_concepts >= 1.0) & (cum_concepts <= 4.0)).astype(np.float32), "binary")
        _emit7("d7_kpl_low_pos_x_spk", is_mat_180 * is_low_20 * kpl_fresh * cs_rank_pct(spk5_e, trad_e))
        _emit7("d7_kpl_anti_chase_nomatch", -(has_kpl15 * (r20_e >= 0.25).astype(np.float32) * (kpl_match_15 < 0.05).astype(np.float32)), "binary")
        _emit7("d7_kpl_anti_subnew_veto", -(has_kpl15 * (dl_e < 180.0).astype(np.float32)), "binary")
        _emit7("d7_kpl_anti_collector_180d_ge3", -(adds_180 >= 3.0).astype(np.float32), "binary")
        _emit7("d7_kpl_anti_collector_gt18", -(cum_concepts > 18.0).astype(np.float32), "binary")
        kpl_fade_15 = d7["kpl_fade_15"]
        _emit7("d7_kpl_anti_fade_recidivist", -(kpl_fade_15 > 0).astype(np.float32), "binary")
        _emit7("d7_kpl_causal_cum_concepts", cum_concepts, "discrete")
        _emit7("d7_kpl_causal_adds_180d", adds_180, "discrete")
        _emit7("d7_kpl_focus_le12_bonus", ((cum_concepts >= 1.0) & (cum_concepts <= 12.0)).astype(np.float32), "binary")
        _emit7("d7_kpl_large_150_low_pos", has_kpl15 * is_large_150 * is_low_20, "binary")
        _emit7("d7_kpl_em_x_core_match", (kpl_em_30 > 0).astype(np.float32) * core_m30 * is_low_20, "binary")
        _emit7("d7_kpl_sw2_hot_x_low_match", is_mat_180 * is_low_20 * any_m5 * within_sw_rank_pct(spk5_e, sw2_e, trad_e, unk2, 4))
        del kpl_15, kpl_match_15, kpl_em_30, kpl_fresh, cum_concepts, is_mat_180, is_pull_5, is_large_150, any_m5, r20_e
        d7._lru.clear(); gc.collect()

        ir_br_30 = d7["ir_br_30"]
        ir_net_auth_30 = d7["ir_net_auth_30"]
        seq_kpl_then_ir = ((np.nan_to_num(d7["prior_kpl_60"], 0.0) >= 1.0) & (d7["ir_tot_15"] >= 1.0)).astype(np.float32)
        seq_ir_then_kpl = ((np.nan_to_num(d7["prior_ir_60"], 0.0) >= 1.0) & (kpl_5 >= 1.0)).astype(np.float32)
        del kpl_5

        _emit7("d7_ir_concept_qa_30d", d7["ir_qa_30"], "discrete")
        _emit7("d7_ir_concept_br_30d", ir_br_30, "discrete")
        _emit7("d7_ir_concept_small_mid", (d7["ir_tot_30"] > 0).astype(np.float32) * is_small_mid, "binary")
        _emit7("d7_ir_concept_br_small_mid", (ir_br_30 > 0).astype(np.float32) * is_small_mid, "binary")
        _emit7("d7_seq_kpl_then_ir_confirm", seq_kpl_then_ir, "binary")
        _emit7("d7_seq_ir_then_kpl_trap", -seq_ir_then_kpl, "binary")
        _emit7("d7_seq_kpl_then_hard_verify", ((d7["kpl_30"] >= 1.0) & (ir_net_auth_30 > 0.0)).astype(np.float32), "binary")
        _emit7("d7_seq_kpl_then_ir_x_core", seq_kpl_then_ir * (mp_top1 >= 0.30).astype(np.float32), "binary")
        _emit7("d7_seq_kpl_then_ir_x_lowpos", seq_kpl_then_ir * is_low_20, "binary")
        _emit7("d7_ir_hard_verify_30d", d7["ir_hard_30"])
        _emit7("d7_ir_evasion_pen_30d", -d7["ir_evas_30"])
        _emit7("d7_ir_net_auth_score_30d", ir_net_auth_30)
        _emit7("d7_ir_qa_cnt_30d", d7["ir_cnt_30"], "discrete")
        _emit7("d7_ir_net_auth_x_small_mid", ir_net_auth_30 * is_small_mid)
        _emit7("d7_ir_net_auth_x_mainop_top1", np.clip(ir_net_auth_30, -5.0, 20.0) * np.nan_to_num(mp_top1, 0.0))
        _emit7("d7_ir_net_auth_x_sweet_5_20", np.clip(ir_net_auth_30, 0.0, 20.0) * mp_sweet_5_20)
        rk_auth = cs_rank_pct(ir_net_auth_30, trad_e)
        _emit7("d7_ir_net_auth_x_spk", rk_auth * cs_rank_pct(spk5_e, trad_e))

        br_30 = d7["br_30"]
        br_inflect = d7["br_inflect"]
        _emit7("d7_br_cov_30d", br_30, "discrete")
        _emit7("d7_br_first_cov_30d", d7["br_fc_30"], "discrete")
        _emit7("d7_br_cold_start_inflect", br_inflect, "binary")
        _emit7("d7_br_inflect_x_small_mid", br_inflect * is_small_mid, "binary")
        _emit7("d7_br_fc_x_small_mid", (d7["br_fc_30"] > 0).astype(np.float32) * is_small_mid, "binary")
        _emit7("d7_br_inflect_x_new_prod", br_inflect * mp_new_any_120, "binary")
        _emit7("d7_br_inflect_x_ir_auth", br_inflect * (ir_net_auth_30 > 0).astype(np.float32), "binary")
        _emit7("d7_s2_authenticity_composite", (
            0.30 * cs_rank_pct(mp_top1, trad_e)
            + 0.25 * rk_auth
            + 0.20 * cs_rank_pct(br_30, trad_e)
            + 0.25 * np.where(has_kpl15 > 0, 0.5 + 0.5 * core_m30 - 0.5 * (adds_180 >= 3).astype(np.float32), 0.2)
        ).astype(np.float32))
        _emit7("d7_s2_auth_x_anti_fade", rk_auth * (1.0 - kpl_fade_15) * (1.0 - seq_ir_then_kpl))

        del mp_top1, mp_new_any_120, mp_sweet_5_20, ir_br_30, ir_net_auth_30, rk_auth, br_30, br_inflect
        del seq_kpl_then_ir, seq_ir_then_kpl, kpl_fade_15, has_kpl15, core_m30, adds_180, is_low_20, is_small_mid, spk5_e, tmv_e
    ds._lru.clear(); gc.collect()
    check_mem("Part3_Domain7")


def _build_us_chain_baskets(dates_ev: np.ndarray, cutoff: str) -> dict[str, dict[str, np.ndarray]]:
    """Load strictly `us_date < A_date` US industry baskets & Cloud4 CapEx (ZERO stale HK data!)."""
    us_baskets: dict[str, list[str]] = {
        "US_AI_SEMI": ["NVDA", "AVGO", "TSM", "ASML", "AMD", "MU", "AMAT", "KLAC", "LRCX", "MRVL", "ANET", "COHR", "LITE"],
        "US_CLOUD_SW": ["AAPL", "MSFT", "GOOGL", "META", "AMZN", "ORCL", "CRM", "PLTR", "CRWD", "PANW"],
        "US_DC_POWER": ["VRT", "ETN", "PWR", "GE", "CEG", "VST"],
        "US_ENERGY": ["XOM", "CVX", "COP", "SLB", "OXY", "EOG"],
        "US_MAT": ["FCX", "NEM", "AA", "ALB", "SQM"],
        "US_PHARMA": ["LLY", "NVO", "AMGN", "GILD", "REGN", "TMO", "DHR", "ISRG", "ABBV"],
        "US_FIN": ["JPM", "GS", "MS", "BLK", "SCHW", "BAC"],
        "US_IND_DEF": ["LMT", "RTX", "NOC", "BA", "CAT", "DE"],
        "US_EV": ["TSLA", "ALB", "SQM"],
        "US_BENCH_SPY": ["SPY"],
    }
    us_baskets["US_BROAD"] = sorted({t for k, lst in us_baskets.items() if k != "US_BENCH_SPY" for t in lst})

    all_tks = sorted({t for lst in us_baskets.values() for t in lst} - {"SPY"})
    us_df = pd.read_parquet(
        US_DB / "all_daily.parquet",
        columns=["date", "ticker", "adj_close"],
        filters=[("ticker", "in", all_tks), ("date", ">=", pd.Timestamp("2014-01-01")), ("date", "<", pd.Timestamp(cutoff))],
    )
    us_df["ds"] = pd.to_datetime(us_df["date"]).dt.strftime("%Y-%m-%d")
    frames = [us_df[["ds", "ticker", "adj_close"]]]
    del us_df

    spy_df = pd.read_parquet(US_DB / "benchmarks/SPY.parquet").reset_index()
    dc = "date" if "date" in spy_df.columns else ("Date" if "Date" in spy_df.columns else spy_df.columns[0])
    sdt = pd.to_datetime(spy_df[dc])
    if isinstance(sdt.dtype, pd.DatetimeTZDtype):
        sdt = sdt.dt.tz_localize(None)
    spy_df["ds"] = sdt.dt.strftime("%Y-%m-%d")
    spy_df = spy_df[(spy_df["ds"] >= "2014-01-01") & (spy_df["ds"] < cutoff)].copy()
    pxc = "adj_close" if "adj_close" in spy_df.columns else "close"
    spy_df["ticker"] = "SPY"
    frames.append(spy_df[["ds", "ticker", pxc]].rename(columns={pxc: "adj_close"}))

    df = pd.concat(frames, ignore_index=True).sort_values(["ticker", "ds"]).drop_duplicates(["ticker", "ds"], keep="last").reset_index(drop=True)
    ext_dates = np.sort(df["ds"].unique()).astype("<U10")
    K_ext = len(ext_dates)
    all_list = sorted(us_baskets["US_BROAD"] + ["SPY"])
    d2i = {str(d): i for i, d in enumerate(ext_dates)}
    t2j = {t: j for j, t in enumerate(all_list)}

    px = np.full((K_ext, len(all_list)), np.nan, dtype=np.float64)
    px[df["ds"].map(d2i).to_numpy(np.int32), df["ticker"].map(t2j).to_numpy(np.int32)] = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(np.float64)
    del df, frames
    px_ff = pd.DataFrame(px).ffill(limit=5).to_numpy(np.float64)

    def _lag_e(a, k):
        o = np.full_like(a, np.nan)
        if k < a.shape[0]: o[k:] = a[:-k]
        return o

    ret_k = {w: np.where((_lag_e(px_ff, w) > 0) & np.isfinite(px), px_ff / np.maximum(_lag_e(px_ff, w), 1e-6) - 1.0, np.nan) for w in (5, 20, 60)}
    ma200 = pd.DataFrame(px_ff).rolling(200, min_periods=100).mean().to_numpy(np.float64)
    hi252 = pd.DataFrame(px_ff).rolling(252, min_periods=60).max().to_numpy(np.float64)
    abv200 = (px_ff > ma200).astype(np.float64)
    dist52 = np.where(hi252 > 0, px_ff / np.maximum(hi252, 1e-6), np.nan)

    T_ev = len(dates_ev)
    ext_idx_lt = np.searchsorted(ext_dates, dates_ev, side="left") - 1
    ev_ts = pd.to_datetime(dates_ev).to_numpy("datetime64[D]").astype(np.int64)
    ext_ts = pd.to_datetime(ext_dates).to_numpy("datetime64[D]").astype(np.int64) if K_ext > 0 else np.array([], dtype=np.int64)
    valid_lt = np.zeros(T_ev, dtype=bool)
    if K_ext > 0:
        safe_idx = np.clip(ext_idx_lt, 0, K_ext - 1)
        valid_lt = (ext_idx_lt >= 0) & ((ev_ts - ext_ts[safe_idx]) <= 7)

    out: dict[str, dict[str, np.ndarray]] = {}
    for bn, tlist in us_baskets.items():
        cols_j = np.array([t2j[t] for t in tlist if t in t2j], dtype=np.int32)
        bd = {}
        for w in (5, 20, 60):
            with np.errstate(all="ignore"):
                bs = np.nanmean(ret_k[w][:, cols_j], axis=1)
            bd[f"r{w}"] = np.where(valid_lt, bs[np.clip(ext_idx_lt, 0, max(K_ext - 1, 0))], np.nan).astype(np.float32)
        with np.errstate(all="ignore"):
            bd["abv200"] = np.where(valid_lt, np.nanmean(abv200[:, cols_j], axis=1)[np.clip(ext_idx_lt, 0, max(K_ext - 1, 0))], np.nan).astype(np.float32)
            bd["dist52"] = np.where(valid_lt, np.nanmean(dist52[:, cols_j], axis=1)[np.clip(ext_idx_lt, 0, max(K_ext - 1, 0))], np.nan).astype(np.float32)
        bd["r20_pct252"] = pd.Series(bd["r20"]).rolling(252, min_periods=60).rank(pct=True).to_numpy(np.float32)
        out[bn] = bd

    u30 = pd.read_parquet(
        MACRO_DIR.parent / "us_deep_sector_growth_30y_20261126/data/us_30y_master_pit_clean.parquet",
        columns=["ticker", "end_dt", "filed_dt", "capex_ttm"],
    )
    u30["fdt"] = pd.to_datetime(u30["filed_dt"]).dt.strftime("%Y-%m-%d")
    u30 = u30[(u30["fdt"] >= "2013-01-01") & (u30["fdt"] < cutoff) & u30["ticker"].isin(["MSFT", "META", "AMZN", "GOOG"])].sort_values(["ticker", "fdt", "end_dt"]).copy()
    cal_df = pd.DataFrame({"us_max_ts": pd.to_datetime(dates_ev) - pd.Timedelta(days=1)})
    capex_sum = np.zeros(T_ev, dtype=np.float64)
    for tk in ("MSFT", "META", "AMZN", "GOOG"):
        sub = u30[u30["ticker"] == tk].drop_duplicates("fdt", keep="last").sort_values("fdt").copy()
        sub["fdt_ts"] = pd.to_datetime(sub["fdt"])
        m = pd.merge_asof(cal_df, sub[["fdt_ts", "capex_ttm"]], left_on="us_max_ts", right_on="fdt_ts", direction="backward")
        capex_sum += m["capex_ttm"].ffill().fillna(0.0).to_numpy(np.float64)
    s_c = pd.Series(capex_sum)
    c4_yoy = (s_c / s_c.shift(243).replace(0, np.nan) - 1.0).to_numpy(np.float32)
    c4_acc = (pd.Series(c4_yoy) - pd.Series(c4_yoy).shift(63)).to_numpy(np.float32)
    out["_cloud4"] = {"capex_yoy": c4_yoy, "capex_acc": c4_acc}
    return out


def _build_domain8(ctx: dict, collector: FactorCollector, ds: DiskArrayStore, out_idx: np.ndarray | None) -> None:
    """Domain 8: US Chain Cross-Market Scissors (Zero Stale HK!) & Tech-Crash Pharma/Cons Defensive Switch (60 factors, 10y_full)."""
    print("[S2-P3] Building Domain 8 (CrossMarket_US_Defensive_Switch, 60 factors)...", flush=True)
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    trad_e = ds["trad_e"]
    ht_e = ds["ht_e"]
    sw1_e = ds["sw1_e"]
    sw2_e = ds["sw2_e"]
    vocab = ds.get("vocab")
    sw1_n, sw2_n = vocab["sw1"], vocab["sw2"]
    unk2 = vocab["unk2"]
    n_sw2 = len(sw2_n)
    M = len(ht_e)

    def _m(x):
        return np.where(ht_e, x, np.nan).astype(np.float32)

    def _emit8(nm: str, mat: np.ndarray, gran: str = "continuous") -> None:
        collector.add(nm, "D8_CrossMarket_US_Defensive_Switch", _m(mat), granularity=gran)

    # --- Part A: US Chain Mapping & 20d/60d Leading Scissors (34 factors) ---
    us_d = _build_us_chain_baskets(dates_ev, cutoff)
    cloud4 = us_d.pop("_cloud4")
    us_names = [k for k in us_d.keys() if k != "US_BENCH_SPY"]
    us_to_k = {b: i for i, b in enumerate(us_names)}
    sw1_us = {
        "电子": "US_AI_SEMI", "通信": "US_AI_SEMI", "计算机": "US_CLOUD_SW", "传媒": "US_CLOUD_SW",
        "电力设备": "US_DC_POWER", "机械设备": "US_IND_DEF", "国防军工": "US_IND_DEF",
        "汽车": "US_EV", "医药生物": "US_PHARMA", "石油石化": "US_ENERGY", "煤炭": "US_ENERGY",
        "有色金属": "US_MAT", "基础化工": "US_MAT", "银行": "US_FIN", "非银金融": "US_FIN",
    }
    sw2_us = {
        "消费电子": "US_CLOUD_SW", "游戏Ⅱ": "US_CLOUD_SW", "广告营销": "US_CLOUD_SW",
        "计算机设备": "US_AI_SEMI", "能源金属": "US_EV", "电池": "US_EV",
        "通用设备": "US_DC_POWER", "专用设备": "US_AI_SEMI",
    }
    u_sw1_idx = np.array([us_to_k[sw1_us.get(nm, "US_BROAD")] for nm in sw1_n], dtype=np.int16)
    u_sw2_idx = np.array([us_to_k[sw2_us[nm]] if nm in sw2_us else -1 for nm in sw2_n], dtype=np.int16)
    s1_c = np.clip(sw1_e, 0, len(sw1_n) - 1)
    s2_c = np.clip(sw2_e, 0, len(sw2_n) - 1)
    u_pick = np.where(u_sw2_idx[s2_c] >= 0, u_sw2_idx[s2_c], u_sw1_idx[s1_c]).astype(np.int16)
    rows_m = np.arange(M, dtype=np.int32)[:, None]

    # Slice 1D US vectors AFTER all rolling/shift computations
    def _sl1(v: np.ndarray) -> np.ndarray:
        return v if out_idx is None else v[out_idx]

    spy_r20 = _sl1(us_d["US_BENCH_SPY"]["r20"])[:, None]
    spy_r60 = _sl1(us_d["US_BENCH_SPY"]["r60"])[:, None]

    def _get_us(met: str) -> np.ndarray:
        tbl = np.column_stack([_sl1(us_d[bn][met]) for bn in us_names]).astype(np.float32)
        return tbl[rows_m, u_pick]

    us_r5 = _get_us("r5"); us_r20 = _get_us("r20"); us_r60 = _get_us("r60")
    us_ex20 = (us_r20 - spy_r20).astype(np.float32)
    us_ex60 = (us_r60 - spy_r60).astype(np.float32)
    us_abv200 = _get_us("abv200"); us_dist52 = _get_us("dist52"); us_pct252 = _get_us("r20_pct252")

    r20_e = ds["r20_e"]; r60_e = ds["r60_e"]
    sw2_r20 = np.full((M, N), np.nan, dtype=np.float32)
    sw2_r60 = np.full((M, N), np.nan, dtype=np.float32)
    for t in range(M):
        ok = trad_e[t] & (sw2_e[t] != unk2) & (sw2_e[t] >= 0) & np.isfinite(r20_e[t])
        if not ok.any(): continue
        g = sw2_e[t, ok].astype(np.int32)
        cnt = np.bincount(g, minlength=n_sw2)
        sr20 = np.bincount(g, weights=r20_e[t, ok].astype(np.float64), minlength=n_sw2)
        sr60 = np.bincount(g, weights=np.nan_to_num(r60_e[t, ok], 0.0).astype(np.float64), minlength=n_sw2)
        vg = cnt >= 3
        a20 = np.where(vg, sr20 / np.maximum(cnt, 1), np.nan).astype(np.float32)
        a60 = np.where(vg, sr60 / np.maximum(cnt, 1), np.nan).astype(np.float32)
        sw2_r20[t] = np.where(sw2_e[t] != unk2, a20[s2_c[t]], np.nan)
        sw2_r60[t] = np.where(sw2_e[t] != unk2, a60[s2_c[t]], np.nan)

    is_ai_dc = np.array([nm in {"半导体", "通信设备", "元件", "计算机设备", "软件开发", "IT服务Ⅱ", "其他电源设备Ⅱ", "通用设备", "电网设备"} for nm in sw2_n], dtype=bool)[s2_c].astype(np.float32)
    is_semi = np.array([nm in {"半导体", "通信设备", "元件", "电子化学品Ⅱ"} for nm in sw2_n], dtype=bool)[s2_c].astype(np.float32)
    is_res = np.array([nm in {"有色金属", "基础化工", "石油石化", "煤炭"} for nm in sw1_n], dtype=bool)[s1_c].astype(np.float32)
    is_pharma = np.array([nm == "医药生物" for nm in sw1_n], dtype=bool)[s1_c].astype(np.float32)
    is_baijiu = np.array([nm == "白酒Ⅱ" for nm in sw2_n], dtype=bool)[s2_c].astype(np.float32)
    is_cons = np.array([nm in {"食品饮料", "家用电器", "商贸零售", "社会服务"} for nm in sw1_n], dtype=bool)[s1_c].astype(np.float32)
    is_tmt = np.array([nm in {"电子", "计算机", "通信", "传媒"} for nm in sw1_n], dtype=bool)[s1_c].astype(np.float32)
    is_div_def = np.array([nm in {"银行", "公用事业", "煤炭", "交通运输"} for nm in sw1_n], dtype=bool)[s1_c].astype(np.float32)

    scis_sw2_20 = np.clip(us_r20 - sw2_r20, -0.6, 0.8).astype(np.float32)
    scis_sw2_60 = np.clip(us_r60 - sw2_r60, -0.8, 1.2).astype(np.float32)
    scis_stk_20 = np.clip(us_r20 - r20_e, -0.6, 0.8).astype(np.float32)
    scis_stk_60 = np.clip(us_r60 - r60_e, -0.8, 1.2).astype(np.float32)
    rk_spk5 = cs_rank_pct(ds["spk5_e"], trad_e)
    rk_r5 = cs_rank_pct(ds["r5_e"], trad_e)
    rk_in_sw2_20 = within_sw_rank_pct(r20_e, sw2_e, trad_e, unk2, 4)

    _emit8("d8_us_basket_r5", us_r5)
    _emit8("d8_us_basket_r20", us_r20)
    _emit8("d8_us_basket_r60", us_r60)
    _emit8("d8_us_basket_ex_spy20", us_ex20)
    _emit8("d8_us_basket_ex_spy60", us_ex60)
    _emit8("d8_us_basket_abv200", us_abv200)
    _emit8("d8_us_basket_dist52w", us_dist52)
    _emit8("d8_us_basket_r20_pct252", us_pct252)
    _emit8("d8_us_minus_sw2_20d", scis_sw2_20)
    _emit8("d8_us_minus_sw2_60d", scis_sw2_60)
    _emit8("d8_us_minus_stk_20d", scis_stk_20)
    _emit8("d8_us_minus_stk_60d", scis_stk_60)
    _emit8("d8_us_ex_minus_sw2_20d", us_ex20 - sw2_r20)
    _emit8("d8_us_ex_minus_stk_20d", us_ex20 - r20_e)
    _emit8("d8_us_brk_x_a_lag20", (us_abv200 * us_pct252 * np.clip(scis_stk_20, 0.0, 0.8)).astype(np.float32))
    _emit8("d8_us_scis20_x_spk5", cs_rank_pct(scis_sw2_20, trad_e) * rk_spk5)
    _emit8("d8_us_scis60_x_r5", cs_rank_pct(scis_sw2_60, trad_e) * rk_r5)
    _emit8("d8_us_scis20_x_sw2_ldr", cs_rank_pct(scis_sw2_20, trad_e) * rk_in_sw2_20)
    _emit8("d8_us_ex20_x_a_ignit5", cs_rank_pct(us_ex20, trad_e) * rk_r5)
    _emit8("d8_us_dist52_x_scis20", us_dist52 * scis_sw2_20)

    c4_yoy_sl = _sl1(cloud4["capex_yoy"])[:, None]
    c4_acc_sl = _sl1(cloud4["capex_acc"])[:, None]
    _emit8("d8_cloud4_capex_yoy_x_aidc", c4_yoy_sl * is_ai_dc)
    _emit8("d8_cloud4_capex_acc_x_aidc", c4_acc_sl * is_ai_dc)
    _emit8("d8_cloud4_capex_x_semi", c4_yoy_sl * is_semi)
    _emit8("d8_cloud4_capex_x_scis", c4_yoy_sl * is_ai_dc * np.clip(scis_stk_20, -0.3, 0.6))
    _emit8("d8_us_ai_semi_ex20_x_semi", (_sl1(us_d["US_AI_SEMI"]["r20"])[:, None] - spy_r20) * is_semi)
    _emit8("d8_us_ai_semi_60_x_aidc", _sl1(us_d["US_AI_SEMI"]["r60"])[:, None] * is_ai_dc)
    _emit8("d8_us_dcpow_ex20_x_aidc", (_sl1(us_d["US_DC_POWER"]["r20"])[:, None] - spy_r20) * is_ai_dc)
    _emit8("d8_us_pharma_ex20_x_pharma", (_sl1(us_d["US_PHARMA"]["r20"])[:, None] - spy_r20) * is_pharma)
    _emit8("d8_us_pharma_60_x_pharma", _sl1(us_d["US_PHARMA"]["r60"])[:, None] * is_pharma)
    _emit8("d8_us_mat_ex20_x_res", (_sl1(us_d["US_MAT"]["r20"])[:, None] - spy_r20) * is_res)
    _emit8("d8_us_energy_ex20_x_res", (_sl1(us_d["US_ENERGY"]["r20"])[:, None] - spy_r20) * is_res)
    _emit8("d8_us_ev_ex20_x_ev", (_sl1(us_d["US_EV"]["r20"])[:, None] - spy_r20) * np.array([nm in {"电池", "能源金属", "乘用车", "汽车零部件"} for nm in sw2_n], dtype=bool)[s2_c].astype(np.float32))
    _emit8("d8_us_mat_scis60_x_res", (_sl1(us_d["US_MAT"]["r60"])[:, None] - sw2_r60) * is_res)
    _emit8("d8_us_tech_scis_combo", (0.5 * cs_rank_pct(scis_sw2_20, trad_e) + 0.5 * cs_rank_pct(us_ex60, trad_e)) * is_tmt)

    del us_d, cloud4, us_r5, us_r20, us_r60, us_ex20, us_ex60, us_abv200, us_dist52, us_pct252
    del scis_sw2_20, scis_sw2_60, scis_stk_20, scis_stk_60, sw2_r20, sw2_r60, spy_r20, spy_r60, r20_e, r60_e
    ds._lru.clear(); gc.collect()

    # --- Part B: Market / TMT Early Breakdown -> Pharma vs Consumer Defensive Switch (26 factors -> total 60) ---
    dmp = pd.read_parquet(
        RD029_CACHE / "daily_market_panel_2000_20261125.parquet",
        columns=["date", "tmt_info_close", "pharma_close", "baijiu_close", "cons_opt_close", "csi_div_close", "chinext_close"],
    )
    dmp = dmp[dmp["date"] <= cutoff].copy()
    bd = pd.read_parquet(RD029_CACHE / "breadth_daily_2005_20261125.parquet", columns=["date", "pct_above_ma20"])
    bd["ds"] = pd.to_datetime(bd["date"]).dt.strftime("%Y-%m-%d")
    bd = bd[bd["ds"] <= cutoff].drop(columns=["date"])
    mp_df = pd.read_parquet(RD029_CACHE / "macro_pain_daily_2005_20261125.parquet", columns=["date", "cn_cpi_yoy", "cn_ppi_minus_cpi"])
    mp_df["ds"] = pd.to_datetime(mp_df["date"]).dt.strftime("%Y-%m-%d")
    mp_df = mp_df[mp_df["ds"] <= cutoff].drop(columns=["date"])

    ev_df = pd.DataFrame({"ds": dates_ev}).merge(dmp.rename(columns={"date": "ds"}), on="ds", how="left").merge(bd, on="ds", how="left").merge(mp_df, on="ds", how="left").ffill(limit=3)
    tmt_c = pd.Series(ev_df["tmt_info_close"].to_numpy(np.float64))
    ph_c = pd.Series(ev_df["pharma_close"].to_numpy(np.float64))
    bj_c = pd.Series(ev_df["baijiu_close"].to_numpy(np.float64))
    co_c = pd.Series(ev_df["cons_opt_close"].to_numpy(np.float64))
    dv_c = pd.Series(ev_df["csi_div_close"].to_numpy(np.float64))
    ce_c = pd.Series(ev_df["chinext_close"].to_numpy(np.float64))

    tmt_p60 = (tmt_c / tmt_c.shift(60) - 1.0).fillna(0.0).to_numpy(np.float32)
    tmt_p20 = (tmt_c / tmt_c.shift(20) - 1.0).fillna(0.0).to_numpy(np.float32)
    tmt_p10 = (tmt_c / tmt_c.shift(10) - 1.0).fillna(0.0).to_numpy(np.float32)
    tmt_p5 = (tmt_c / tmt_c.shift(5) - 1.0).fillna(0.0).to_numpy(np.float32)
    tmt_abv20 = (tmt_c.to_numpy(np.float64) >= tmt_c.rolling(20, min_periods=5).mean().to_numpy(np.float64)).astype(np.float32)

    ph_p5 = (ph_c / ph_c.shift(5) - 1.0).fillna(0.0).to_numpy(np.float32)
    ph_p10 = (ph_c / ph_c.shift(10) - 1.0).fillna(0.0).to_numpy(np.float32)
    ph_p20 = (ph_c / ph_c.shift(20) - 1.0).fillna(0.0).to_numpy(np.float32)
    bj_p5 = (bj_c / bj_c.shift(5) - 1.0).fillna(0.0).to_numpy(np.float32)
    bj_p10 = (bj_c / bj_c.shift(10) - 1.0).fillna(0.0).to_numpy(np.float32)
    co_p10 = (co_c / co_c.shift(10) - 1.0).fillna(0.0).to_numpy(np.float32)
    dv_p10 = (dv_c / dv_c.shift(10) - 1.0).fillna(0.0).to_numpy(np.float32)
    ce_p20 = (ce_c / ce_c.shift(20) - 1.0).fillna(0.0).to_numpy(np.float32)
    pct_ma20 = ev_df["pct_above_ma20"].fillna(0.5).to_numpy(np.float32)
    cpi_yoy = ev_df["cn_cpi_yoy"].fillna(1.5).to_numpy(np.float32)
    del dmp, bd, mp_df, ev_df

    sh_npz = np.load(ds._root / "_d8_shares.npz")
    ph_amt_sh = sh_npz["ph_amt_sh"]
    cons_amt_sh = sh_npz["cons_amt_sh"]
    tmt_amt_sh = sh_npz["tmt_amt_sh"]
    is_ph_f0 = sh_npz["is_ph_f"]
    del sh_npz

    ph_sh_d5 = ph_amt_sh - pd.Series(ph_amt_sh).shift(5).fillna(ph_amt_sh[0]).to_numpy(np.float32)
    co_sh_d5 = cons_amt_sh - pd.Series(cons_amt_sh).shift(5).fillna(cons_amt_sh[0]).to_numpy(np.float32)
    tmt_sh_pct250 = pd.Series(tmt_amt_sh).rolling(250, min_periods=40).rank(pct=True).fillna(0.5).to_numpy(np.float32)

    fh = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", ["hold_mv"], max_stale=220)
    hmv = np.nan_to_num(fh.pop("hold_mv"), nan=0.0)
    del fh
    ph_fmv_sh = (np.sum(np.where(is_ph_f0[None, :], hmv, 0.0), axis=1) / np.maximum(np.sum(hmv, axis=1), 1.0)).astype(np.float32)
    del hmv, is_ph_f0
    ph_underwt_5y = (1.0 - pd.Series(ph_fmv_sh).rolling(1200, min_periods=60).rank(pct=True).fillna(0.5)).to_numpy(np.float32)

    # Slice 1D macro vectors AFTER all rolling/shift ops
    tmt_early_brk = _sl1(((tmt_p60 > 0.05) & (tmt_p10 < -0.04) & (tmt_abv20 < 0.5) & (tmt_p20 > -0.08)).astype(np.float32))
    tmt_soft_brk = _sl1((np.clip(tmt_p60, 0.0, 0.4) * np.clip(-tmt_p10, 0.0, 0.2) * (tmt_p20 > -0.08).astype(np.float32)).astype(np.float32))
    tmt_deep_ov = _sl1((tmt_p20 <= -0.08).astype(np.float32))
    ph_vs_bj_5 = _sl1(ph_p5 - bj_p5)[:, None]
    ph_vs_bj_10 = _sl1(ph_p10 - bj_p10)[:, None]
    ph_vs_co_10 = _sl1(ph_p10 - co_p10)[:, None]
    ph_vs_tmt_5 = _sl1(ph_p5 - tmt_p5)[:, None]
    ph_vs_tmt_20 = _sl1(ph_p20 - tmt_p20)[:, None]
    ph_vs_cons_flow = _sl1(ph_sh_d5 - co_sh_d5)[:, None]
    low_cpi = _sl1((cpi_yoy < 1.2).astype(np.float32))[:, None]
    panic_floor = _sl1(((pct_ma20 < 0.25) & ((dv_p10 - ph_p10) > 0.03)).astype(np.float32))[:, None]
    rotate_back_tech = _sl1(((tmt_p20 <= -0.08) & ((ph_p20 - tmt_p20) >= 0.04)).astype(np.float32))[:, None]
    ph_underwt_sl = _sl1(ph_underwt_5y)[:, None]
    tmt_sh_sl = _sl1(tmt_sh_pct250)[:, None]
    pct_ma20_sl = _sl1(pct_ma20)[:, None]
    ce_ov_sl = _sl1((ce_p20 < -0.08).astype(np.float32))[:, None]
    co_tmt_10 = _sl1((co_p10 - tmt_p10) * 0.5)[:, None]

    rd_d = stream_pit_parquet(ctx, DATA_DIR / "a_three_statements_pit_2015_2026.parquet", "code", "NOTICE_DATE", ["rd_to_rev", "gross_margin"], max_stale=240, out_idx=out_idx)
    rk_rd = cs_rank_pct(rd_d.pop("rd_to_rev"), trad_e)
    rk_gm = cs_rank_pct(rd_d.pop("gross_margin"), trad_e)
    del rd_d; gc.collect()

    sw1_rs5 = is_pharma * ph_vs_tmt_5 + is_cons * co_tmt_10
    def_bias = (is_pharma - 0.8 * is_baijiu - 0.5 * is_cons - 0.5 * is_tmt).astype(np.float32)

    _emit8("d8_def_tmt_early_break_pharma", tmt_early_brk[:, None] * def_bias)
    _emit8("d8_def_tmt_soft_break_pharma", tmt_soft_brk[:, None] * (is_pharma - 0.5 * is_baijiu - 0.5 * is_tmt))
    _emit8("d8_def_pharma_vs_bj_5d_spread", ph_vs_bj_5 * (is_pharma - is_baijiu))
    _emit8("d8_def_pharma_vs_bj_10d_spread", ph_vs_bj_10 * (is_pharma - is_baijiu))
    _emit8("d8_def_pharma_vs_cons_10d_spread", ph_vs_co_10 * (is_pharma - is_cons))
    _emit8("d8_def_pharma_vs_tmt_5d_spread", ph_vs_tmt_5 * (is_pharma - is_tmt))
    _emit8("d8_def_pharma_vs_cons_amt_shift", ph_vs_cons_flow * (is_pharma - is_cons))
    _emit8("d8_def_pharma_underwt_5y_x_ph", ph_underwt_sl * is_pharma)
    _emit8("d8_def_pharma_underwt_x_early_brk", ph_underwt_sl * tmt_early_brk[:, None] * is_pharma)
    _emit8("d8_def_low_cpi_x_pharma_vs_bj", low_cpi * (is_pharma - is_baijiu))
    _emit8("d8_def_low_cpi_x_pharma_rs", low_cpi * ph_vs_bj_10 * is_pharma)
    _emit8("d8_def_tmt_crowd_to_pharma_rd", tmt_sh_sl * tmt_soft_brk[:, None] * is_pharma * rk_rd)
    _emit8("d8_def_pharma_rd_gm_x_brk", is_pharma * (0.5 * rk_rd + 0.5 * rk_gm) * (0.5 + 2.0 * tmt_soft_brk[:, None]))
    _emit8("d8_def_panic_floor_div_shield", panic_floor * is_div_def)
    _emit8("d8_def_late_tmt_neg8_anti_pharma", -tmt_deep_ov[:, None] * is_pharma)
    _emit8("d8_def_rotate_back_tech_core", rotate_back_tech * is_tmt * (0.5 + 0.5 * rk_rd))
    _emit8("d8_def_tmt_oversold_rebound_x_tmt", ce_ov_sl * is_tmt * rk_spk5)
    _emit8("d8_def_tmt_reset_turn_x_tmt", (1.0 - tmt_sh_sl) * is_tmt * rk_r5)
    _emit8("d8_def_pharma_vs_tmt_20_clip", np.clip(ph_vs_tmt_20, -0.15, 0.15) * (is_pharma - is_tmt))
    _emit8("d8_def_stk_rs5_in_def_regime", sw1_rs5 + rk_r5 * 0.1)
    _emit8("d8_def_breadth_low_x_div_ph", (1.0 - pct_ma20_sl) * (0.5 * is_pharma + 0.5 * is_div_def))
    _emit8("d8_def_breadth_high_x_tmt", pct_ma20_sl * is_tmt * rk_spk5)
    _emit8("d8_def_tmt_break_veto_tmt", -tmt_early_brk[:, None] * is_tmt)
    _emit8("d8_def_early_brk_x_ph_spk5", tmt_early_brk[:, None] * is_pharma * rk_spk5)
    _emit8("d8_def_soft_brk_x_ph_r5", tmt_soft_brk[:, None] * is_pharma * rk_r5)
    _emit8("d8_def_macro_regime_combo", (
        0.35 * tmt_soft_brk[:, None] * is_pharma
        + 0.35 * rotate_back_tech * is_tmt
        + 0.30 * panic_floor * is_div_def
    ).astype(np.float32))

    del is_ai_dc, is_semi, is_res, is_pharma, is_baijiu, is_cons, is_tmt, is_div_def
    del rk_spk5, rk_r5, rk_in_sw2_20, rk_rd, rk_gm, sw1_rs5, def_bias
    ds._lru.clear(); gc.collect()
    check_mem("Part3_Domain8")


def _build_out_idx(args, ctx: dict) -> np.ndarray | None:
    if args.mode == "slice":
        base = np.load(W2A_DIR / "s2_w2a_eval_base.npz")
        u_dates = np.array([str(d) for d in base["union_dates"]], dtype="<U10")
        if args.cutoff:
            u_dates = u_dates[u_dates <= args.cutoff]
        return np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
    if args.t_start >= 0:
        t0_i = max(0, args.t_start)
        t1_i = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        return np.arange(t0_i, t1_i, dtype=np.int32)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--stage", choices=("all", "store", "d6", "d7", "d8"), default="all")
    ap.add_argument("--deps-dir", default="")
    ap.add_argument("--t-start", type=int, default=-1)
    ap.add_argument("--t-end", type=int, default=-1)
    args = ap.parse_args()

    t0 = time.time()
    cutoff = args.cutoff.strip() or None

    if args.stage == "all":
        deps_dir = Path(args.deps_dir) if args.deps_dir else Path(tempfile.mkdtemp(prefix="_tmp_p3_deps_", dir=str(W2A_DIR)))
        deps_dir.mkdir(parents=True, exist_ok=True)
        try:
            base_cmd = [
                sys.executable, str(Path(__file__).resolve()),
                "--mode", args.mode, "--out-dir", args.out_dir, "--deps-dir", str(deps_dir),
                "--t-start", str(args.t_start), "--t-end", str(args.t_end),
            ]
            if cutoff:
                base_cmd.extend(["--cutoff", cutoff])
            if args.keep_json:
                base_cmd.extend(["--keep-json", args.keep_json])

            keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
            need_d6 = (keep_names is None) or any(f.startswith("d6_") for f in keep_names)
            need_d7 = (keep_names is None) or any(f.startswith("d7_") for f in keep_names)
            need_d8 = (keep_names is None) or any(f.startswith("d8_") for f in keep_names)

            subprocess.run([*base_cmd, "--stage", "store"], check=True)
            merged: list[dict] = []
            for st_nm, need_flag in [("d6", need_d6), ("d7", need_d7), ("d8", need_d8)]:
                if need_flag:
                    subprocess.run([*base_cmd, "--stage", st_nm], check=True)
                    rp = deps_dir / f"_reg_{st_nm}.json"
                    if rp.exists():
                        merged.extend(json.load(open(rp, encoding="utf-8")))

            if args.mode == "slice" and cutoff is None:
                with open(W2A_DIR / "_part3_manifest.json", "w", encoding="utf-8") as f:
                    json.dump(merged, f, ensure_ascii=False, indent=2)
            print(f"[S2-Part3 DONE] {len(merged)} factors ({args.mode}, cutoff={cutoff or 'full'}) in {time.time()-t0:.1f}s", flush=True)
        finally:
            if not args.deps_dir:
                shutil.rmtree(deps_dir, ignore_errors=True)
        return

    assert args.deps_dir, "--deps-dir required for sub-stage"
    ctx = load_grid_context(cutoff=cutoff)
    out_idx = _build_out_idx(args, ctx)
    keep_names = set(json.load(open(args.keep_json, encoding="utf-8"))) if args.keep_json else None
    collector = FactorCollector(
        mode=args.mode,
        out_dir=Path(args.out_dir),
        eval_ev_indices=out_idx if args.mode == "slice" else None,
        keep_names=keep_names,
        cutoff_tag=ctx["cutoff"],
    )

    with DiskArrayStore(dir_path=Path(args.deps_dir), max_ram_items=2) as ds:
        if args.stage == "store":
            _stage_store(ctx, ds, out_idx)
        elif args.stage in ("d6", "d7", "d8"):
            if args.stage == "d6":
                _build_domain6(ctx, collector, ds, out_idx)
            elif args.stage == "d7":
                _build_domain7(ctx, collector, ds, out_idx)
            else:
                _build_domain8(ctx, collector, ds, out_idx)
            with open(Path(args.deps_dir) / f"_reg_{args.stage}.json", "w", encoding="utf-8") as f:
                json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
