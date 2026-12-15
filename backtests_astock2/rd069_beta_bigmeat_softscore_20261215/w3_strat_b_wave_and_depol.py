#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w3_strat_b_wave_and_depol.py — RD069 W3: 主线主升二波 / 政策主线托底 / 急跌恐慌反抽."""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
os.environ["PYARROW_IGNORE_TIMEZONE"] = "1"

import argparse
import bisect
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP
import gc
import json
import re
import resource
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

pa.set_memory_pool(pa.system_memory_pool())
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
FS_DIR = DATA_DIR / "feature_store"
RD064_DIR = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214"
OUT_DIR = SIM / "backtests_astock2/rd069_beta_bigmeat_softscore_20261215"
V3_PROD_DIR = SIM / "backtests_astock/v3_long_term_strategy"
POLICY_DIR = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1"

if str(V3_PROD_DIR) not in sys.path:
    sys.path.insert(0, str(V3_PROD_DIR))
from l41_theme_taxonomy import POLICY_DOMAINS, POL_SW2_MAP, TOP_AUTH, parse_policy_domains  # noqa: E402

TABLE2_FORBIDDEN_7 = {
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
}
FIN_FORBIDDEN_SUBS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq", "peg", "fwd_")
CUTOFF_924_LO, CUTOFF_924_HI = "2024-09-24", "2024-10-10"
HORIZONS = (5, 7, 10, 15)

RE_TRUE_MINE = re.compile(r"立案调查|收到立案|立案告知书|退市风险|重大违法|违法违规|行政处罚|造假|虚增|公开谴责|通报批评|责令改正")
RE_EXC_MINE = re.compile(r"回复|回函|向特定对象发行|特定对象发行|发行股票|可转换|不减持|澄清|取消|撤销|解除|不予")

L2_TO_POLICY_DOM: dict[str, tuple[str, ...]] = {
    "ML_SEMI_EQUIP_MAT_PACK": ("SEMI", "BROAD_TECH"),
    "ML_MEMORY_DOMESTIC_IC": ("SEMI", "BROAD_TECH"),
    "ML_DOMESTIC_AI_HUAWEI": ("AI_OPTICAL", "BROAD_TECH"),
    "ML_OVERSEAS_AI_COMPUTE": ("AI_OPTICAL", "BROAD_TECH"),
    "ML_DEEPSEEK_AI_APP": ("AI_OPTICAL", "BROAD_TECH"),
    "ML_QUANTUM_CYBERSEC": ("AI_OPTICAL", "BROAD_TECH"),
    "ML_CONSUMER_ELEC_AI_EDGE": ("AI_OPTICAL", "BROAD_TECH"),
    "ML_HUMANOID_ROBOT": ("ROBOT_IND", "BROAD_TECH"),
    "ML_CNC_MACHINERY": ("ROBOT_IND", "BROAD_TECH"),
    "ML_COMMERCIAL_SPACE": ("AERO_LOWALT", "BROAD_TECH"),
    "ML_LOW_ALTITUDE_EVTOL": ("AERO_LOWALT", "BROAD_TECH"),
    "ML_DEFENSE_MILITARY": ("AERO_LOWALT",),
    "ML_SOLID_LITHIUM_BATTERY": ("NEV_BATTERY",),
    "ML_AUTO_EV_AD": ("NEV_BATTERY", "CONS_SERVICE_RE"),
    "ML_SOLAR_WIND": ("NEV_BATTERY",),
    "ML_STORAGE_GRID_EXPORT": ("NEV_BATTERY",),
    "ML_NUCLEAR_FUSION": ("NEV_BATTERY", "BROAD_TECH"),
    "ML_INNOVATIVE_PHARMA_CXO": ("PHARMA_BIO",),
    "ML_MEDTECH_AI_BCI": ("PHARMA_BIO", "BROAD_TECH"),
    "ML_CONSUMER_NEW_RETAIL": ("CONS_SERVICE_RE",),
    "ML_TRAVEL_DUTYFREE_RETAIL": ("CONS_SERVICE_RE",),
    "ML_APPLIANCE_HOME_TEXTILE": ("CONS_SERVICE_RE",),
    "ML_REAL_ESTATE_INFRA_DEBT": ("CONS_SERVICE_RE", "SOE_INFRA_RES"),
    "ML_SOE_MA_ENV_HYDROGEN": ("MA_RESTRUCT", "SOE_INFRA_RES"),
    "ML_COAL_OIL_GAS": ("SOE_INFRA_RES",),
    "ML_COPPER_ALUMINUM": ("SOE_INFRA_RES",),
    "ML_GOLD_PRECIOUS": ("SOE_INFRA_RES",),
    "ML_RAREEARTH_MINOR_METAL": ("SOE_INFRA_RES",),
    "ML_CHEMICAL_MATERIALS": ("SOE_INFRA_RES",),
    "ML_SHIPPING_LOGISTICS_EXPORT": ("SOE_INFRA_RES",),
}


def rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / (1024.0 * 1024.0)


def _is_bj(val: Any) -> bool:
    s = str(val).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def _round2(x: np.ndarray) -> np.ndarray:
    return np.floor(x.astype(np.float64) * 100.0 + 0.5 + 1e-9) / 100.0


def pwl(x: np.ndarray | float, xp: list[float], fp: list[float]) -> np.ndarray | float:
    return np.interp(x, xp, fp)


def calc_fee_rates(rt_bps: float = 80.0) -> tuple[float, float]:
    c_buy = 0.00125 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 - 0.00025)
    c_sell = 0.00175 if abs(rt_bps - 30.0) < 1e-6 else (rt_bps / 20000.0 + 0.00025)
    return float(c_buy), float(c_sell)


def build_lean_px(cutoff: str) -> dict[str, Any]:
    """Build lean strictly-PIT price & limit matrix via zero-pandas ParquetFile streaming (<650MB RAM)."""
    t0_d = np.datetime64("2020-12-15")
    t1_d = np.datetime64(cutoff)
    t_start_d = np.datetime64("2021-01-04")
    p_files = [DATA_DIR / "cn_hk_price_db" / fn for fn in ("a_daily.parquet", "a_delisted_daily.parquet") if (DATA_DIR / "cn_hk_price_db" / fn).exists()]

    all_ds_set: set[np.datetime64] = set()
    all_c6_set: set[str] = set()
    for p in p_files:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=80_000, columns=["date", "ticker"], use_threads=False):
            d_np = batch.column(0).to_numpy(zero_copy_only=False).astype("datetime64[D]")
            m = (d_np >= t0_d) & (d_np <= t1_d)
            if not m.any():
                continue
            d_m = d_np[m]
            all_ds_set.update(np.unique(d_m).tolist())
            tk_enc = batch.column(1).filter(pa.array(m)).dictionary_encode()
            for tk_v in tk_enc.dictionary.to_pylist():
                s = str(tk_v).strip().upper()
                if s.endswith(".BJ"):
                    continue
                c6 = s[:6].zfill(6)
                if not c6.startswith(("4", "8", "92")):
                    all_c6_set.add(c6)
        del pf

    all_ds_dt = np.array(sorted(all_ds_set), dtype="datetime64[D]")
    cal_dt = all_ds_dt[all_ds_dt >= t_start_d]
    pre_dt = all_ds_dt[all_ds_dt < t_start_d]
    pre_last_dt = pre_dt[-1] if len(pre_dt) else None
    cal = cal_dt.astype(str).astype("<U10")
    codes = np.array(sorted(all_c6_set), dtype="<U6")
    T, N = len(cal), len(codes)
    d2i = {str(d): i for i, d in enumerate(cal)}
    c2j = {str(c): j for j, c in enumerate(codes)}
    board_id = np.array([3 if c.startswith(("688", "689")) else (2 if c.startswith(("300", "301")) else 1) for c in codes], dtype=np.int8)

    ao = np.full((T, N), np.nan, dtype=np.float32)
    ah = np.full((T, N), np.nan, dtype=np.float32)
    al = np.full((T, N), np.nan, dtype=np.float32)
    ac_ff = np.full((T, N), np.nan, dtype=np.float32)
    pac = np.full((T, N), np.nan, dtype=np.float32)
    amt_yi = np.zeros((T, N), dtype=np.float32)
    cl_raw = np.full((T, N), np.nan, dtype=np.float32)
    qf_raw = np.full((T, N), np.nan, dtype=np.float32)
    eq_hl = np.zeros((T, N), dtype=bool)
    ht = np.zeros((T, N), dtype=bool)
    is_st = np.zeros((T, N), dtype=bool)
    is_zt = np.zeros((T, N), dtype=bool)
    is_yizi = np.zeros((T, N), dtype=bool)
    is_dt = np.zeros((T, N), dtype=bool)
    buyable_open = np.zeros((T, N), dtype=bool)
    sellable_close = np.zeros((T, N), dtype=bool)

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "qfq_factor"]
    for p in p_files:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=80_000, columns=cols, use_threads=False):
            d_np = batch.column(0).to_numpy(zero_copy_only=False).astype("datetime64[D]")
            m = (d_np >= t0_d) & (d_np <= t1_d)
            if not m.any():
                continue
            d_m = d_np[m]
            pa_m = pa.array(m)
            tk_enc = batch.column(1).filter(pa_m).dictionary_encode()
            tk_dict_j = np.array([c2j.get(str(tk)[:6].zfill(6), -1) if not str(tk).upper().endswith(".BJ") else -1 for tk in tk_enc.dictionary.to_pylist()], dtype=np.int32)
            jj_m = tk_dict_j[tk_enc.indices.to_numpy(zero_copy_only=False)]
            op_v = batch.column(2).to_numpy(zero_copy_only=False)[m].astype(np.float32)
            hi_v = batch.column(3).to_numpy(zero_copy_only=False)[m].astype(np.float32)
            lo_v = batch.column(4).to_numpy(zero_copy_only=False)[m].astype(np.float32)
            cl_v = batch.column(5).to_numpy(zero_copy_only=False)[m].astype(np.float32)
            ac_v = batch.column(6).to_numpy(zero_copy_only=False)[m].astype(np.float32)
            vl_v = batch.column(7).to_numpy(zero_copy_only=False)[m].astype(np.float32)
            am_v = batch.column(8).to_numpy(zero_copy_only=False)[m].astype(np.float32)
            qf_v = batch.column(9).to_numpy(zero_copy_only=False)[m].astype(np.float32)

            if pre_last_dt is not None:
                m0 = (d_m == pre_last_dt) & (jj_m >= 0) & np.isfinite(cl_v) & (cl_v > 0)
                if m0.any():
                    pac0 = np.where(np.isfinite(ac_v[m0]) & (ac_v[m0] > 0), ac_v[m0], cl_v[m0]).astype(np.float32)
                    pac[0, jj_m[m0]] = pac0

            ok_p = (d_m >= t_start_d) & (jj_m >= 0) & np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(op_v) & (op_v > 0) & np.isfinite(vl_v) & (vl_v > 0)
            if ok_p.any():
                d_p = d_m[ok_p]
                ti_p = np.searchsorted(cal_dt, d_p).astype(np.int32)
                valid_t = (ti_p < T) & (cal_dt[np.minimum(ti_p, T - 1)] == d_p)
                if valid_t.any():
                    ti_p = ti_p[valid_t]
                    jj_p = jj_m[ok_p][valid_t]
                    c_u = cl_v[ok_p][valid_t]
                    a_u = ac_v[ok_p][valid_t]
                    ac_u = np.where(np.isfinite(a_u) & (a_u > 0), a_u, c_u).astype(np.float32)
                    qr = (ac_u / c_u).astype(np.float32)
                    ht[ti_p, jj_p] = True
                    ao[ti_p, jj_p] = (op_v[ok_p][valid_t] * qr).astype(np.float32)
                    h_u = hi_v[ok_p][valid_t]
                    l_u = lo_v[ok_p][valid_t]
                    ah[ti_p, jj_p] = (h_u * qr).astype(np.float32)
                    al[ti_p, jj_p] = (l_u * qr).astype(np.float32)
                    ac_ff[ti_p, jj_p] = ac_u
                    cl_raw[ti_p, jj_p] = c_u
                    q_u = qf_v[ok_p][valid_t]
                    qf_raw[ti_p, jj_p] = np.where(np.isfinite(q_u) & (q_u > 0), q_u, 1.0 / np.maximum(qr, 1e-6)).astype(np.float32)
                    eq_hl[ti_p, jj_p] = np.abs(h_u - l_u) <= np.maximum(h_u * 1e-4, 1e-4)
                    amt_yi[ti_p, jj_p] = np.nan_to_num(am_v[ok_p][valid_t], 0.0).astype(np.float32) / 1e8
        del pf

    pf_st = pq.ParquetFile(FS_DIR / "stock_flow_chip_pit.parquet")
    for batch in pf_st.iter_batches(batch_size=100_000, columns=["date", "code6", "is_st"], use_threads=False):
        st_b = batch.column(2).to_numpy(zero_copy_only=False).astype(bool)
        if not st_b.any():
            continue
        d_s = batch.column(0).to_numpy(zero_copy_only=False)[st_b]
        c_s = batch.column(1).to_numpy(zero_copy_only=False)[st_b]
        for dv, cv in zip(d_s, c_s):
            ds_v = str(dv)[:10]
            if ds_v <= cutoff:
                ti_v = d2i.get(ds_v, -1)
                jj_v = c2j.get(str(cv).zfill(6), -1)
                if ti_v >= 0 and jj_v >= 0:
                    is_st[ti_v, jj_v] = True
    del pf_st

    for t in range(1, T):
        m_na = np.isnan(ac_ff[t]) & np.isfinite(ac_ff[t - 1])
        if m_na.any():
            ac_ff[t, m_na] = ac_ff[t - 1, m_na]
        pac[t] = np.where(np.isfinite(ac_ff[t - 1]), ac_ff[t - 1], pac[t])

    is20_all = board_id >= 2
    ew_r1 = np.zeros(T, dtype=np.float64)
    mkt_up = np.full(T, 0.5, dtype=np.float64)
    mkt_amt = np.zeros(T, dtype=np.float64)
    for t in range(T):
        ht_t = ht[t]
        st_t = is_st[t]
        ds_t = str(cal[t])
        lim_t = np.where(st_t, np.where(is20_all, 0.20, 0.05 if ds_t < "2026-07-06" else 0.10), np.where(is20_all, 0.20, 0.10))
        ref_pc = pac[t] * qf_raw[t]
        zt_px = _round2(ref_pc * (1.0 + lim_t))
        dt_px = _round2(ref_pc * (1.0 - lim_t))
        op_r = np.where(ht_t & (pac[t] > 0), ao[t] / pac[t] - 1.0, np.nan)
        zt_c = ht_t & np.isfinite(zt_px) & (cl_raw[t] >= zt_px - 0.005)
        dt_c = ht_t & np.isfinite(dt_px) & (cl_raw[t] <= dt_px + 0.005)
        yz_c = eq_hl[t] & zt_c
        zto_c = ht_t & np.isfinite(zt_px) & (op_r >= lim_t - 0.0025)

        is_zt[t] = zt_c
        is_dt[t] = dt_c
        is_yizi[t] = yz_c
        buyable_open[t] = ht_t & (~st_t) & (~yz_c) & (~zto_c) & np.isfinite(ao[t]) & (ao[t] > 0)
        sellable_close[t] = ht_t & (~dt_c) & np.isfinite(ac_ff[t]) & (ac_ff[t] > 0)

        r1_t = np.where(ht_t & (pac[t] > 0) & np.isfinite(ac_ff[t]), ac_ff[t] / pac[t] - 1.0, np.nan)
        vm = (~st_t) & np.isfinite(r1_t) & (r1_t > -0.25) & (r1_t < 0.25)
        n_vm = int(vm.sum())
        if n_vm > 0:
            ew_r1[t] = float(np.mean(r1_t[vm]))
            mkt_up[t] = float(np.mean(r1_t[vm] > 0))
        mkt_amt[t] = float(np.sum(amt_yi[t, ht_t & (~st_t)], dtype=np.float64))

    del cl_raw, qf_raw, eq_hl
    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_pk20 = pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy(np.float64)
    ew_dd20 = (ew_idx / np.maximum(ew_pk20, 1e-9) - 1.0).astype(np.float64)
    ew_r3 = pd.Series(ew_idx).pct_change(3).fillna(0.0).to_numpy(np.float64)
    ew_r5 = pd.Series(ew_idx).pct_change(5).fillna(0.0).to_numpy(np.float64)

    j_c3 = json.loads((SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json").read_text(encoding="utf-8")).get("sh000300", {})
    c3_s = pd.Series({str(k)[:10]: float(v) for k, v in j_c3.items() if str(k)[:10] <= cutoff})
    c300_c = c3_s.reindex(cal).ffill().bfill().to_numpy(np.float64)
    c3_dd60 = (c300_c / pd.Series(c300_c).rolling(60, min_periods=1).max().to_numpy(np.float64) - 1.0)
    c3_dd120 = (c300_c / pd.Series(c300_c).rolling(120, min_periods=1).max().to_numpy(np.float64) - 1.0)

    gc.collect()
    return {
        "dates": cal, "T": T, "N": N, "d2i": d2i, "c2j": c2j, "codes": codes, "board_id": board_id,
        "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff, "pac": pac, "amt_yi": amt_yi,
        "ht": ht, "is_st": is_st, "is_zt": is_zt, "is_yizi": is_yizi, "is_dt": is_dt,
        "buyable_open": buyable_open, "sellable_close": sellable_close,
        "c300_c": c300_c, "c3_dd60": c3_dd60, "c3_dd120": c3_dd120,
        "ew_idx": ew_idx, "ew_r1": ew_r1, "ew_r3": ew_r3, "ew_r5": ew_r5, "ew_dd20": ew_dd20,
        "mkt_up": mkt_up, "mkt_amt": mkt_amt,
    }


def _roll_sum_1d(arr: np.ndarray, w: int) -> np.ndarray:
    return pd.Series(arr).rolling(w, min_periods=1).sum().to_numpy(np.float32)


def load_strict_policy_ctx(cal: np.ndarray, cutoff: str) -> dict[str, Any]:
    """Load strictly PIT policy events <= cutoff (master_events_v2 + live_events_store)."""
    cal_l = [str(d) for d in cal if str(d) <= cutoff]
    T = len(cal_l)
    rescue_1d = np.zeros(T, dtype=np.float32)
    liq_1d = np.zeros(T, dtype=np.float32)
    crack_1d = np.zeros(T, dtype=np.float32)
    top_auth_1d = np.zeros(T, dtype=np.float32)
    dom_1d = {d: np.zeros(T, dtype=np.float32) for d in POLICY_DOMAINS}

    me = pd.read_parquet(POLICY_DIR / "master_events_v2_latest.parquet")
    causal_cols = [c for c in me.columns if not any(k in c for k in ("ret_", "fwd", "subseq", "min_policy", "has_policy_within", "pos_cluster", "entry_"))]
    me = me[causal_cols].copy()
    live_p = POLICY_DIR / "live_events_store.json"
    if live_p.exists():
        raw_st = json.loads(live_p.read_text(encoding="utf-8"))
        evs = raw_st.get("events", []) if isinstance(raw_st, dict) else raw_st
        seen_ids = set(me["master_id"].astype(str)) if "master_id" in me.columns else set()
        extra = [x for x in evs if str(x.get("master_id", "")) not in seen_ids]
        if extra:
            df_ex = pd.DataFrame(extra)
            for col in me.columns:
                if col not in df_ex.columns:
                    df_ex[col] = np.nan if me[col].dtype.kind in "fc" else (0 if me[col].dtype.kind in "iu" else "")
            me = pd.concat([me, df_ex[me.columns]], ignore_index=True)

    me["ev_d"] = me["event_date"].astype(str).str[:10]
    me_win = me[(me["ev_d"] >= "2021-01-01") & (me["ev_d"] <= cutoff)].copy()
    for r in me_win.itertuples(index=False):
        ed = str(r.ev_d)
        slot = str(getattr(r, "release_slot", "AMC"))
        td = str(getattr(r, "tradable_date", ""))[:10]
        if slot in ("BMO", "INTRADAY"):
            pub_d = ed
        elif td and td != "PENDING_NEXT_OPEN" and td <= cutoff:
            pub_d = td
        else:
            nxt_i = bisect.bisect_right(cal_l, ed)
            if nxt_i >= T:
                continue
            pub_d = cal_l[nxt_i]
        if pub_d < cal_l[0] or pub_d > cutoff:
            continue
        ti = bisect.bisect_left(cal_l, pub_d)
        if not (0 <= ti < T):
            continue
        auth_wt = 1.5 if str(getattr(r, "authority_level", "")) in TOP_AUTH else 1.0
        jm_wt = 1.3 if bool(getattr(r, "is_joint_ministry", False)) else 1.0
        wt = auth_wt * jm_wt
        r_sig = float(getattr(r, "market_rescue_signal", 0) or 0)
        l_sig = float(getattr(r, "liquidity_long_term_capital", 0) or 0)
        t_sig = float(getattr(r, "tech_innovation_support", 0) or 0)
        m_sig = float(getattr(r, "ma_restructuring_support", 0) or 0)
        b_sig = float(getattr(r, "brokerage_investment_bank", 0) or 0)
        c_sig = float(getattr(r, "speculation_fraud_crackdown", 0) or 0)
        rescue_1d[ti] += max(0.0, r_sig) * wt
        liq_1d[ti] += max(0.0, l_sig) * wt
        crack_1d[ti] += max(0.0, c_sig) * wt
        if auth_wt > 1.2 and (r_sig > 0 or l_sig > 0 or t_sig > 0):
            top_auth_1d[ti] += wt
        doms = parse_policy_domains(getattr(r, "named_sectors_joined", ""), getattr(r, "title_or_occasion", ""), t_sig, m_sig, b_sig)
        pos_mag = max(0.0, r_sig) * 0.6 + max(0.0, l_sig) * 0.4 + max(0.0, t_sig) * 0.8 + max(0.0, m_sig) * 0.7 + max(0.0, b_sig) * 0.8
        if pos_mag <= 0.0 and c_sig == 0:
            pos_mag = 0.8
        elif r_sig < 0 and c_sig >= 1:
            pos_mag = 0.0
        for d in doms:
            if d in dom_1d and pos_mag > 0:
                dom_1d[d][ti] += float(wt * min(pos_mag, 2.5))

    return {
        "rescue_5d": _roll_sum_1d(rescue_1d, 5),
        "rescue_10d": _roll_sum_1d(rescue_1d, 10),
        "rescue_20d": _roll_sum_1d(rescue_1d, 20),
        "liq_5d": _roll_sum_1d(liq_1d, 5),
        "crack_5d": _roll_sum_1d(crack_1d, 5),
        "top_auth_5d": _roll_sum_1d(top_auth_1d, 5),
        "dom_15d": {d: _roll_sum_1d(v, 15) for d, v in dom_1d.items()},
    }


def load_true_reg_mines(cutoff: str, cal: np.ndarray) -> dict[str, np.ndarray]:
    """Strictly PIT true regulatory hard mines <= cutoff 23:59:59 (excludes normal private placement / inquiry letters)."""
    cut_ts = f"{cutoff} 23:59:59"
    recs: list[pd.DataFrame] = []
    cn_db = DATA_DIR / "cninfo_notices_5y_pit.db"
    if cn_db.exists():
        con = sqlite3.connect(f"file:{cn_db}?mode=ro", uri=True)
        q = (
            "SELECT sec_code, pub_datetime_cst, title FROM notices WHERE pub_datetime_cst <= ? "
            "AND (title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' "
            "OR title LIKE '%行政处罚%' OR title LIKE '%造假%' OR title LIKE '%虚增%' "
            "OR title LIKE '%公开谴责%' OR title LIKE '%通报批评%' OR title LIKE '%责令改正%')"
        )
        recs.append(pd.read_sql_query(q, con, params=(cut_ts,)))
        con.close()
    for p_pq in (DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet", DATA_DIR / "pit_reg_tox_notices_2016_2020.parquet"):
        if p_pq.exists():
            sub = pd.read_parquet(p_pq, columns=["sec_code", "pub_datetime_cst", "title"])
            sub = sub[sub["pub_datetime_cst"].astype(str) <= cut_ts]
            recs.append(sub)
    if not recs:
        return {}
    df = pd.concat(recs, ignore_index=True)
    ttl = df["title"].astype(str)
    m = ttl.str.contains(RE_TRUE_MINE, regex=True) & (~ttl.str.contains(RE_EXC_MINE, regex=True))
    df = df[m].copy()
    df["code6"] = df["sec_code"].astype(str).str[:6].str.zfill(6)
    df["pub_dt"] = df["pub_datetime_cst"].astype(str).str[:10]
    df = df[(df["pub_dt"] >= "2020-09-01") & (df["pub_dt"] <= cutoff) & (~df["code6"].map(_is_bj))].drop_duplicates(["code6", "pub_dt"])
    out: dict[str, np.ndarray] = {}
    for c6, g in df.groupby("code6", sort=False):
        ix = np.searchsorted(cal, g["pub_dt"].to_numpy(), side="left")
        out[str(c6)] = np.sort(ix.astype(np.int32))
    return out


def _compute_awh_live_tail(df: pd.DataFrame, px: dict[str, Any], max_awh_date: str) -> pd.DataFrame:
    """Compute exact anti_whitehorse_youzi_score on trailing dates > max_awh_date (e.g. 2026-12-14)."""
    max_ti = int(np.searchsorted(px["dates"], max_awh_date, side="right")) - 1
    m_tail = (df["sig_ti"].to_numpy(np.int32) > max_ti)
    if not m_tail.any():
        return df
    last_ff = (
        df.loc[~m_tail]
        .groupby("j", sort=False)["fund_full_cnt"]
        .last()
        .to_dict()
    )
    tail_idx = np.flatnonzero(m_tail)
    ti_a = df.loc[m_tail, "sig_ti"].to_numpy(np.int32)
    jj_a = df.loc[m_tail, "j"].to_numpy(np.int32)
    ffc = np.array([float(last_ff.get(int(jv), 0.0) or 0.0) for jv in jj_a], dtype=np.float64)
    ffc = np.where(ffc > 0, ffc, df.loc[m_tail, "fund_cnt"].fillna(0.0).to_numpy(np.float64))

    ah, al, ac_ff = px["ah"], px["al"], px["ac_ff"]
    pos60 = np.full(len(tail_idx), 0.5, dtype=np.float64)
    dd120 = np.full(len(tail_idx), -0.15, dtype=np.float64)
    for k, (ti_v, j_v) in enumerate(zip(ti_a, jj_a)):
        if j_v < 0:
            continue
        t60 = max(0, int(ti_v) - 59)
        t120 = max(0, int(ti_v) - 119)
        cur_c = float(ac_ff[ti_v, j_v])
        if not np.isfinite(cur_c) or cur_c <= 0:
            continue
        hi60 = float(np.nanmax(ah[t60 : ti_v + 1, j_v]))
        lo60 = float(np.nanmin(al[t60 : ti_v + 1, j_v]))
        hi120 = float(np.nanmax(ah[t120 : ti_v + 1, j_v]))
        if np.isfinite(hi60) and np.isfinite(lo60) and hi60 > lo60:
            pos60[k] = np.clip((cur_c - lo60) / (hi60 - lo60), 0.0, 1.0)
        if np.isfinite(hi120) and hi120 > 0:
            dd120[k] = cur_c / hi120 - 1.0

    mv = df.loc[m_tail, "float_mv_yi"].fillna(50.0).to_numpy(np.float64)
    am = df.loc[m_tail, "amt_yi"].fillna(2.0).to_numpy(np.float64)
    lp = np.clip(df.loc[m_tail, "lock_top10_pct"].fillna(0.0).to_numpy(np.float64), 0.0, 92.0)
    rt = df.loc[m_tail, "turn_20d_mean"].fillna(df.loc[m_tail, "turn_pct"]).fillna(5.0).to_numpy(np.float64) / np.maximum(0.08, 1.0 - lp / 100.0)
    zt = df.loc[m_tail, "zt_cnt_60d"].fillna(0.0).to_numpy(np.float64)
    la = df.loc[m_tail, "lhb_lasa_buy_pct"].fillna(0.0).to_numpy(np.float64)

    s_fund = np.where(ffc < 10.0, 5.0 + 0.7 * ffc,
             np.where(ffc < 50.0, 12.0 + 18.0 * (ffc - 10.0) / 40.0,
             np.where(ffc <= 200.0, 30.0,
             np.where(ffc <= 300.0, 30.0 - 18.0 * (ffc - 200.0) / 100.0,
             np.maximum(0.0, 12.0 - 12.0 * np.minimum(1.0, (ffc - 300.0) / 200.0))))))
    s_mv = np.where(mv < 40.0, 8.0 * np.clip(mv / 40.0, 0.0, 1.0),
           np.where(mv < 60.0, 8.0 + 12.0 * (mv - 40.0) / 20.0,
           np.where(mv <= 160.0, 20.0,
           np.where(mv <= 300.0, 20.0 - 16.0 * (mv - 160.0) / 140.0,
           np.maximum(0.0, 4.0 - 4.0 * np.minimum(1.0, (mv - 300.0) / 300.0))))))
    s_liq = 5.0 * np.clip((am - 2.0) / 6.0, 0.0, 1.0)
    s_rt = np.where(rt < 1.5, 6.0,
           np.where(rt < 4.0, 6.0 + 14.0 * (rt - 1.5) / 2.5,
           np.where(rt <= 8.5, 20.0,
           np.where(rt <= 16.0, 20.0 - 16.0 * (rt - 8.5) / 7.5,
           np.maximum(0.0, 4.0 - 4.0 * np.minimum(1.0, (rt - 16.0) / 10.0))))))
    s_zt = np.where(zt == 0, 3.0, np.where(zt <= 2, 5.0, np.where(zt == 3, 2.5, 0.0)))
    s_dd = 12.0 * np.clip((-dd120 - 0.05) / 0.35, 0.0, 1.0)
    s_p60 = 4.0 * np.clip((0.90 - pos60) / 0.55, 0.0, 1.0)
    s_la = 4.0 * (1.0 - np.clip((la - 5.0) / 20.0, 0.0, 1.0))
    awh_sc = np.clip(s_fund + s_mv + s_liq + s_rt + s_zt + s_dd + s_p60 + s_la, 0.0, 100.0).astype(np.float32)

    df.loc[m_tail, "fund_full_cnt"] = ffc.astype(np.float32)
    df.loc[m_tail, "real_turn_20d"] = rt.astype(np.float32)
    df.loc[m_tail, "dd120"] = dd120.astype(np.float32)
    df.loc[m_tail, "pos60"] = pos60.astype(np.float32)
    df.loc[m_tail, "anti_whitehorse_youzi_score"] = awh_sc
    return df


def build_l2_daily_table(cutoff: str, pol_ctx: dict[str, Any], cal: np.ndarray) -> pd.DataFrame:
    """Load daily_l2_ignition_5y_pit <= cutoff and compute causal 20d persistence + policy alignment."""
    ign = pd.read_parquet(
        RD064_DIR / "daily_l2_ignition_5y_pit.parquet",
        columns=[
            "trade_date", "l1_id", "l2_id", "l2_name", "member_cnt",
            "daily_l2_r1", "daily_l2_ex1", "daily_l2_ex5", "daily_l2_ex10",
            "daily_l2_amt_yi", "daily_l2_amt_surge", "daily_l2_breadth_up",
            "daily_l2_zt_cnt", "daily_l2_r1_rank", "daily_l2_r5_rank", "daily_l2_ex5_rank",
            "is_in_active_wave",
        ],
        filters=[("trade_date", "<=", cutoff)],
    )
    ign["trade_date"] = ign["trade_date"].astype(str).str[:10]
    ign = ign[ign["trade_date"] <= cutoff].sort_values(["l2_id", "trade_date"], kind="mergesort").reset_index(drop=True)
    g = ign.groupby("l2_id", sort=False)
    ign["l2_ex20"] = g["daily_l2_ex1"].transform(lambda s: (1.0 + pd.to_numeric(s, errors="coerce").fillna(0.0)).rolling(20, min_periods=1).apply(np.prod, raw=True) - 1.0).astype(np.float32)
    ign["l2_active_days20"] = g["is_in_active_wave"].transform(lambda s: pd.Series(s.fillna(False).to_numpy(np.int32), index=s.index).rolling(20, min_periods=1).sum()).astype(np.int16)
    ign["l2_top12_days20"] = g["daily_l2_ex5_rank"].transform(lambda s: pd.Series((pd.to_numeric(s, errors="coerce").fillna(999) <= 12).to_numpy(np.int32), index=s.index).rolling(20, min_periods=1).sum()).astype(np.int16)
    ign["l2_zt_sum20"] = g["daily_l2_zt_cnt"].transform(lambda s: pd.to_numeric(s, errors="coerce").fillna(0.0).rolling(20, min_periods=1).sum()).astype(np.float32)
    ign["l2_surge_days20"] = g["daily_l2_amt_surge"].transform(lambda s: pd.Series((pd.to_numeric(s, errors="coerce").fillna(1.0) >= 1.15).to_numpy(np.int32), index=s.index).rolling(20, min_periods=1).sum()).astype(np.int16)

    d2i = {str(d): i for i, d in enumerate(cal)}
    ti_arr = ign["trade_date"].map(d2i).fillna(-1).to_numpy(np.int32)
    dom_score = np.zeros(len(ign), dtype=np.float32)
    dom15 = pol_ctx["dom_15d"]
    l1_arr = ign["l1_id"].astype(str).to_numpy()
    for l1_k, doms in L2_TO_POLICY_DOM.items():
        m_l1 = (l1_arr == l1_k) & (ti_arr >= 0)
        if not m_l1.any():
            continue
        ix = ti_arr[m_l1]
        vals = np.maximum.reduce([dom15[dm][ix] for dm in doms])
        dom_score[m_l1] = vals
    ign["l2_pol_dom15"] = dom_score
    return ign


def _scatter_by_key(df_keys: np.ndarray, b_ti: np.ndarray, b_j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b_keys = b_ti.astype(np.int64) * 10000 + b_j.astype(np.int64)
    n_df = len(df_keys)
    pos = np.searchsorted(df_keys, b_keys)
    pos_c = np.minimum(pos, max(n_df - 1, 0))
    ok = (n_df > 0) & (b_ti >= 0) & (b_j >= 0) & (pos < n_df) & (df_keys[pos_c] == b_keys)
    return ok, pos_c[ok]


def build_pit_panel(px: dict[str, Any], cutoff: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Assemble strictly-PIT candidate panel (<= cutoff) + market context + L2 table under <1.5GB RAM."""
    cal, codes, d2i, c2j = px["dates"], px["codes"], px["d2i"], px["c2j"]
    T = int(px["T"])
    pol_ctx = load_strict_policy_ctx(cal, cutoff)

    sf_num_cols = [
        "ret", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "dd_from_20d_high",
        "dist_ma5", "dist_ma20", "dist_ma60", "amt_yi", "amt_20d_mean",
        "turn_pct", "turn_20d_mean", "lock_top10_pct", "float_mv_yi",
        "streak", "zt_cnt_20d", "zt_cnt_60d",
        "lhb_inst_net_yi", "lhb_youzi_net_yi", "lhb_lasa_buy_pct",
        "rzjme_yi", "halt_10d", "fund_cnt",
    ]
    sf_bool_cols = ["is_zt", "zdjk_active"]
    sf_cols = ["date", "code6", "name", "mkt", "is_st", "listed_days", "is_yizi", *sf_num_cols, *sf_bool_cols]
    for c in sf_cols:
        assert c not in TABLE2_FORBIDDEN_7 and not any(sub in c.lower() for sub in FIN_FORBIDDEN_SUBS), f"FORBIDDEN_COL:{c}"

    name_map: dict[str, str] = {}
    col_chunks: dict[str, list[np.ndarray]] = {c: [] for c in ("sig_ti", "j", "is_20cm", *sf_num_cols, *sf_bool_cols)}
    pf_sf = pq.ParquetFile(FS_DIR / "stock_flow_chip_pit.parquet")
    mkt_keep = pa.array(["SH10", "SZ10", "20cm"])
    for batch in pf_sf.iter_batches(batch_size=80_000, columns=sf_cols, use_threads=False):
        m_pa = pc.and_(
            pc.and_(pc.less_equal(batch.column("date"), cutoff), pc.greater_equal(batch.column("amt_yi"), 2.0)),
            pc.and_(
                pc.and_(pc.equal(batch.column("is_st"), False), pc.greater_equal(batch.column("listed_days"), 20)),
                pc.and_(pc.equal(batch.column("is_yizi"), False), pc.is_in(batch.column("mkt"), value_set=mkt_keep)),
            ),
        )
        bf = batch.filter(m_pa)
        if bf.num_rows == 0:
            continue
        d_enc = bf.column("date").dictionary_encode()
        d_map = np.array([d2i.get(str(s)[:10], -1) for s in d_enc.dictionary.to_pylist()], dtype=np.int32)
        b_ti = d_map[d_enc.indices.to_numpy(zero_copy_only=False)]
        c_enc = bf.column("code6").dictionary_encode()
        c_dict_l = [str(s).zfill(6) for s in c_enc.dictionary.to_pylist()]
        c_map = np.array([-1 if _is_bj(s) else c2j.get(s, -1) for s in c_dict_l], dtype=np.int32)
        c_idx = c_enc.indices.to_numpy(zero_copy_only=False)
        b_j = c_map[c_idx]
        ok = (b_ti >= 0) & (b_j >= 0)
        if not ok.any():
            continue
        ok_pa = pa.array(ok)
        n_enc = bf.column("name").filter(ok_pa).dictionary_encode()
        n_dict = n_enc.dictionary.to_pylist()
        n_idx = n_enc.indices.to_numpy(zero_copy_only=False)
        for ci_v, ni_v in zip(c_idx[ok], n_idx):
            c6_s = c_dict_l[int(ci_v)]
            if c6_s not in name_map:
                name_map[c6_s] = str(n_dict[int(ni_v)])
        col_chunks["sig_ti"].append(b_ti[ok])
        col_chunks["j"].append(b_j[ok])
        mk_enc = bf.column("mkt").filter(ok_pa).dictionary_encode()
        mk_20 = np.array([str(s) == "20cm" for s in mk_enc.dictionary.to_pylist()], dtype=np.int8)
        col_chunks["is_20cm"].append(mk_20[mk_enc.indices.to_numpy(zero_copy_only=False)])
        for c in sf_num_cols:
            col_chunks[c].append(bf.column(c).filter(ok_pa).to_numpy(zero_copy_only=False).astype(np.float32))
        for c in sf_bool_cols:
            col_chunks[c].append(bf.column(c).filter(ok_pa).to_numpy(zero_copy_only=False).astype(bool))
    del pf_sf
    px["names"] = name_map

    # Concatenate & deduplicate/sort via lightweight int64 keys (skip reindex copy if already sorted & unique!)
    ti_raw = np.concatenate(col_chunks.pop("sig_ti"))
    jj_raw = np.concatenate(col_chunks.pop("j"))
    keys_raw = ti_raw.astype(np.int64) * 10000 + jj_raw.astype(np.int64)
    is_su = bool(len(keys_raw) <= 1 or np.all(keys_raw[1:] > keys_raw[:-1]))
    if is_su:
        col_dict: dict[str, Any] = {"sig_ti": ti_raw, "ent_ti": (ti_raw + 1).astype(np.int32), "j": jj_raw}
        del keys_raw
        for c in list(col_chunks.keys()):
            col_dict[c] = np.concatenate(col_chunks.pop(c))
    else:
        order = np.argsort(keys_raw, kind="mergesort")
        ks = keys_raw[order]
        keep_m = np.empty(len(ks), dtype=bool)
        keep_m[:-1] = ks[:-1] != ks[1:]
        keep_m[-1] = True
        keep_idx = order[keep_m]
        del keys_raw, order, ks, keep_m
        col_dict = {
            "sig_ti": ti_raw[keep_idx],
            "ent_ti": (ti_raw[keep_idx] + 1).astype(np.int32),
            "j": jj_raw[keep_idx],
        }
        del ti_raw, jj_raw
        for c in list(col_chunks.keys()):
            arr = np.concatenate(col_chunks.pop(c))
            col_dict[c] = arr[keep_idx]
            del arr
        del keep_idx
    del col_chunks
    df = pd.DataFrame(col_dict, copy=False)
    del col_dict
    df["date"] = pd.Categorical.from_codes(df["sig_ti"].to_numpy(np.int32), categories=cal)
    df["code6"] = pd.Categorical.from_codes(df["j"].to_numpy(np.int32), categories=codes)
    gc.collect()

    et_a = df["ent_ti"].to_numpy(np.int32)
    ti_a = df["sig_ti"].to_numpy(np.int32)
    jj_a = df["j"].to_numpy(np.int32)
    df_keys = ti_a.astype(np.int64) * 10000 + jj_a.astype(np.int64)
    n_df = len(df)

    in_b = et_a < T
    et_safe = np.minimum(et_a, T - 1)
    buy_ok = np.where(in_b, px["buyable_open"][et_safe, jj_a], True)
    ao_v = np.where(in_b, px["ao"][et_safe, jj_a], np.nan).astype(np.float64)
    pac_v = np.where(in_b, px["pac"][et_safe, jj_a], np.nan).astype(np.float64)
    gap_pct = np.where(in_b & (pac_v > 0) & np.isfinite(ao_v), (ao_v / pac_v - 1.0) * 100.0, 0.0)
    df["buyable_t1o"] = buy_ok
    df["t1_open_gap_pct"] = gap_pct.astype(np.float32)

    # Chunked causal 180d high breakout ratio (~3MB peak instead of 174MB full matrix!)
    brk180 = np.full(n_df, np.nan, dtype=np.float32)
    ah_m, ac_m = px["ah"], px["ac_ff"]
    n_stk = px["N"]
    for j0 in range(0, n_stk, 512):
        j1 = min(j0 + 512, n_stk)
        mj = (jj_a >= j0) & (jj_a < j1)
        if not mj.any():
            continue
        hi_blk = pd.DataFrame(ah_m[:, j0:j1]).rolling(180, min_periods=20).max().to_numpy(np.float32)
        loc_j = jj_a[mj] - j0
        loc_t = ti_a[mj]
        brk180[mj] = (ac_m[loc_t, jj_a[mj]] / np.maximum(hi_blk[loc_t, loc_j], 1e-6)).astype(np.float32)
        del hi_blk
    df["brk_180d"] = brk180
    del brk180

    # Physical baseline #3: True regulatory hard mines (excluding normal private placement / inquiry letters)
    mine_map = load_true_reg_mines(cutoff, cal)
    mine_90d = np.zeros(n_df, dtype=bool)
    c6_to_ev = {c2j[c6]: ev for c6, ev in mine_map.items() if c6 in c2j}
    by_j: dict[int, list[int]] = defaultdict(list)
    for ri, jv in enumerate(jj_a):
        if int(jv) in c6_to_ev:
            by_j[int(jv)].append(ri)
    for jv, r_list in by_j.items():
        ev = c6_to_ev[jv]
        t_q = ti_a[r_list]
        hi = np.searchsorted(ev, t_q, side="right")
        lo = np.searchsorted(ev, t_q - 62, side="left")
        mine_90d[r_list] = (hi > lo)
    df["true_reg_mine"] = mine_90d | (df["halt_10d"].fillna(0).to_numpy() > 0) | (df["zdjk_active"].fillna(False).to_numpy(bool))
    del mine_map, c6_to_ev, by_j

    # Zero-copy integer-index searchsorted asof lookup for Wave Elo (eliminates 516MB merge_asof!)
    cal_i = pd.to_datetime(cal).to_numpy("datetime64[D]").astype(np.int32)
    td_i_arr = cal_i[ti_a]
    df_jk = jj_a.astype(np.int64) * 100000 + td_i_arr.astype(np.int64)

    elo = pd.read_parquet(
        RD064_DIR / "stock_wave_elo_pit_5y.parquet",
        columns=["as_of_date", "snapshot_type", "code6", "l1_id", "l2_id", "l2_name", "core_tier", "wave_elo_score", "lead_cnt", "miss_streak", "defected_flag", "wave_elo_pct_in_l2"],
        filters=[("as_of_date", "<=", cutoff), ("stock_ml_rank", "==", 1)],
    )
    elo["as_i"] = pd.to_datetime(elo["as_of_date"].astype(str).str[:10]).to_numpy("datetime64[D]").astype(np.int32)
    elo["j"] = elo["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    elo = elo[elo["j"] >= 0].sort_values(["j", "as_i", "snapshot_type"], kind="mergesort").drop_duplicates(["j", "as_i"], keep="last").reset_index(drop=True)
    e_j = elo["j"].to_numpy(np.int32)
    e_k = e_j.astype(np.int64) * 100000 + elo["as_i"].to_numpy(np.int64)
    pos_e = np.searchsorted(e_k, df_jk, side="right") - 1
    ok_e = (pos_e >= 0) & (e_j[np.maximum(pos_e, 0)] == jj_a)
    for c in ("l1_id", "l2_id", "l2_name", "core_tier"):
        vals = elo[c].to_numpy()[np.maximum(pos_e, 0)]
        vals = np.where(ok_e, vals, None)
        df[c] = pd.Categorical(vals)
    for c in ("wave_elo_score", "lead_cnt", "miss_streak", "wave_elo_pct_in_l2"):
        vals = elo[c].to_numpy(dtype=np.float32)[np.maximum(pos_e, 0)]
        df[c] = np.where(ok_e, vals, np.nan).astype(np.float32)
    df["defected_flag"] = np.where(ok_e, elo["defected_flag"].to_numpy()[np.maximum(pos_e, 0)], False)
    del elo, e_j, e_k, pos_e, ok_e

    # Zero-copy integer-index searchsorted asof lookup for SW2 PIT mapping
    sw = pd.read_parquet(DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet", columns=["code", "sw1", "sw2", "start_date"])
    sw = sw[sw["sw2"].notna()].copy()
    sw["j"] = sw["code"].astype(str).str[:6].str.zfill(6).map(c2j).fillna(-1).astype(np.int32)
    sw["sw_i"] = pd.to_datetime(sw["start_date"].astype(str).str[:10]).to_numpy("datetime64[D]").astype(np.int32)
    sw = sw[sw["j"] >= 0].sort_values(["j", "sw_i"], kind="mergesort").drop_duplicates(["j", "sw_i"], keep="last").reset_index(drop=True)
    s_j = sw["j"].to_numpy(np.int32)
    s_k = s_j.astype(np.int64) * 100000 + sw["sw_i"].to_numpy(np.int64)
    pos_s = np.searchsorted(s_k, df_jk, side="right") - 1
    ok_s = (pos_s >= 0) & (s_j[np.maximum(pos_s, 0)] == jj_a)
    for c in ("sw1", "sw2"):
        vals = sw[c].to_numpy()[np.maximum(pos_s, 0)]
        df[c] = pd.Categorical(np.where(ok_s, vals, None))
    del sw, s_j, s_k, pos_s, ok_s, df_jk, td_i_arr, cal_i
    gc.collect()

    # Zero-Python-string Arrow-filtered scatter for Anti-whitehorse score
    awh_fin = np.full(n_df, np.nan, dtype=np.float32)
    awh_cols_f = ("fund_full_cnt", "real_turn_20d", "dd120", "pos60", "lhb_lasa_5d", "anti_whitehorse_youzi_score")
    awh_arrs = {c: np.full(n_df, np.nan, dtype=np.float32) for c in awh_cols_f}
    max_awh_date = "2021-01-04"
    pf_awh = pq.ParquetFile(RD064_DIR / "anti_whitehorse_score_pit_5y.parquet")
    for batch in pf_awh.iter_batches(batch_size=80_000, columns=["date", "code6", "amt_yi", "is_financial", *awh_cols_f], use_threads=False):
        m_pa = pc.and_(pc.less_equal(batch.column("date"), cutoff), pc.greater_equal(batch.column("amt_yi"), 1.8))
        bf = batch.filter(m_pa)
        if bf.num_rows == 0:
            continue
        d_enc = bf.column("date").dictionary_encode()
        d_list = [str(s)[:10] for s in d_enc.dictionary.to_pylist()]
        if d_list:
            mx = max(d_list)
            if mx > max_awh_date:
                max_awh_date = mx
        d_map = np.array([d2i.get(s, -1) for s in d_list], dtype=np.int32)
        b_ti = d_map[d_enc.indices.to_numpy(zero_copy_only=False)]
        c_enc = bf.column("code6").dictionary_encode()
        c_map = np.array([c2j.get(str(s).zfill(6), -1) for s in c_enc.dictionary.to_pylist()], dtype=np.int32)
        b_j = c_map[c_enc.indices.to_numpy(zero_copy_only=False)]
        ok, pos = _scatter_by_key(df_keys, b_ti, b_j)
        if ok.any():
            awh_fin[pos] = bf.column("is_financial").to_numpy(zero_copy_only=False).astype(np.float32)[ok]
            for c in awh_cols_f:
                awh_arrs[c][pos] = bf.column(c).to_numpy(zero_copy_only=False).astype(np.float32)[ok]
    del pf_awh
    df["is_financial"] = np.where(np.isfinite(awh_fin), awh_fin > 0.5, df["sw1"].astype(str).isin(["银行", "非银金融"])).astype(bool)
    del awh_fin
    for c in awh_cols_f:
        df[c] = awh_arrs[c]
    del awh_arrs
    df = _compute_awh_live_tail(df, px, max_awh_date)
    gc.collect()

    # Tiny lookup matrix for SW2 Reflexivity (strictly non-fwd columns!)
    mr = pd.read_parquet(
        FS_DIR / "mainline_reflexivity_pit.parquet",
        columns=["trade_date", "theme_layer", "theme_id", "score_t4_no_beacon", "ex_5d_prior", "F_zt_breadth_2d"],
        filters=[("trade_date", "<=", cutoff), ("theme_layer", "==", "SW2")],
    )
    mr["ti"] = mr["trade_date"].astype(str).str[:10].map(d2i).fillna(-1).to_numpy(np.int32)
    mr = mr[mr["ti"] >= 0].copy()
    mr["sw2"] = mr["theme_id"].astype(str)
    mr = mr.drop_duplicates(["ti", "sw2"], keep="last")
    sw2_u = sorted(mr["sw2"].unique().tolist())
    sw2_m = {s: i for i, s in enumerate(sw2_u)}
    mr_ti = mr["ti"].to_numpy(np.int32)
    mr_si = mr["sw2"].map(sw2_m).to_numpy(np.int32)
    df_sw2_i = df["sw2"].astype(str).map(sw2_m).fillna(-1).to_numpy(np.int32)
    ok_sw2 = df_sw2_i >= 0
    for c in ("score_t4_no_beacon", "ex_5d_prior", "F_zt_breadth_2d"):
        mat = np.full((T, max(len(sw2_u), 1)), np.nan, dtype=np.float32)
        mat[mr_ti, mr_si] = mr[c].to_numpy(dtype=np.float32)
        out_v = np.full(n_df, np.nan, dtype=np.float32)
        out_v[ok_sw2] = mat[ti_a[ok_sw2], df_sw2_i[ok_sw2]]
        df[c] = out_v
    del mr, mr_ti, mr_si, df_sw2_i

    # Zero-Python-string Arrow-filtered scatter for ZSXQ attention
    z_z60 = np.full(n_df, np.nan, dtype=np.float32)
    z_cnt = np.full(n_df, np.nan, dtype=np.float32)
    pf_zs = pq.ParquetFile(FS_DIR / "zsxq_stock_pit_features.parquet")
    for batch in pf_zs.iter_batches(batch_size=80_000, columns=["trade_date", "code6", "eod_all_z60", "eod_indep_cnt"], use_threads=False):
        bf = batch.filter(pc.less_equal(batch.column("trade_date"), cutoff))
        if bf.num_rows == 0:
            continue
        d_enc = bf.column("trade_date").dictionary_encode()
        d_map = np.array([d2i.get(str(s)[:10], -1) for s in d_enc.dictionary.to_pylist()], dtype=np.int32)
        b_ti = d_map[d_enc.indices.to_numpy(zero_copy_only=False)]
        c_enc = bf.column("code6").dictionary_encode()
        c_map = np.array([c2j.get(str(s).zfill(6), -1) for s in c_enc.dictionary.to_pylist()], dtype=np.int32)
        b_j = c_map[c_enc.indices.to_numpy(zero_copy_only=False)]
        ok, pos = _scatter_by_key(df_keys, b_ti, b_j)
        if ok.any():
            z_z60[pos] = bf.column("eod_all_z60").to_numpy(zero_copy_only=False).astype(np.float32)[ok]
            z_cnt[pos] = bf.column("eod_indep_cnt").to_numpy(zero_copy_only=False).astype(np.float32)[ok]
    del pf_zs, df_keys
    df["eod_all_z60"] = z_z60
    df["eod_indep_cnt"] = z_cnt
    del z_z60, z_cnt

    # Tiny lookup matrix for L2 daily table (<1MB)
    l2_daily = build_l2_daily_table(cutoff, pol_ctx, cal)
    l2_cols = [
        "member_cnt", "daily_l2_ex1", "daily_l2_ex5", "daily_l2_ex10",
        "daily_l2_amt_surge", "daily_l2_breadth_up", "daily_l2_zt_cnt",
        "daily_l2_r1_rank", "daily_l2_r5_rank", "daily_l2_ex5_rank",
        "is_in_active_wave", "l2_ex20", "l2_active_days20", "l2_top12_days20", "l2_zt_sum20", "l2_surge_days20", "l2_pol_dom15",
    ]
    l2_u = sorted(l2_daily["l2_id"].astype(str).unique().tolist())
    l2_m = {s: i for i, s in enumerate(l2_u)}
    l2_ti = l2_daily["trade_date"].map(d2i).fillna(-1).to_numpy(np.int32)
    l2_ok_t = l2_ti >= 0
    l2_li = l2_daily["l2_id"].astype(str).map(l2_m).fillna(-1).to_numpy(np.int32)
    l2_ok_v = l2_ok_t & (l2_li >= 0)
    df_l2_i = df["l2_id"].astype(str).map(l2_m).fillna(-1).to_numpy(np.int32)
    ok_dl2 = df_l2_i >= 0
    for c in l2_cols:
        dtp = bool if c == "is_in_active_wave" else np.float32
        mat = np.zeros((T, max(len(l2_u), 1)), dtype=dtp) if dtp is bool else np.full((T, max(len(l2_u), 1)), np.nan, dtype=np.float32)
        mat[l2_ti[l2_ok_v], l2_li[l2_ok_v]] = l2_daily[c].to_numpy(dtype=dtp)[l2_ok_v]
        out_v = np.zeros(n_df, dtype=bool) if dtp is bool else np.full(n_df, np.nan, dtype=np.float32)
        out_v[ok_dl2] = mat[ti_a[ok_dl2], df_l2_i[ok_dl2]]
        df[c] = out_v
    del l2_ti, l2_li, df_l2_i

    # Market & Policy schedule per day + relative/intra-track ranks
    pol_mshk = (pol_ctx["rescue_5d"] + 0.5 * pol_ctx["liq_5d"] + 0.8 * pol_ctx["top_auth_5d"]) * np.maximum(0.0, -px["c3_dd60"])
    mkt_ctx = {
        "ew_dd20": px["ew_dd20"], "ew_r1": px["ew_r1"], "ew_r3": px["ew_r3"], "ew_r5": px["ew_r5"],
        "c3_dd60": px["c3_dd60"], "c3_dd120": px["c3_dd120"],
        "mkt_up": px["mkt_up"], "mkt_amt": px["mkt_amt"],
        "pol_res5": pol_ctx["rescue_5d"], "pol_res10": pol_ctx["rescue_10d"], "pol_res20": pol_ctx["rescue_20d"],
        "pol_liq5": pol_ctx["liq_5d"], "pol_top5": pol_ctx["top_auth_5d"], "pol_mshk": pol_mshk,
    }
    for k, arr in mkt_ctx.items():
        df[k] = arr[ti_a].astype(np.float32)

    df["abps"] = (df["amt_yi"].to_numpy(np.float32) / np.maximum(df["mkt_amt"].to_numpy(np.float32), 100.0) * 1e4).astype(np.float32)
    df["ar20"] = (df["amt_yi"].to_numpy(np.float32) / np.maximum(df["amt_20d_mean"].fillna(df["amt_yi"]).to_numpy(np.float32), 0.2)).astype(np.float32)
    df["rk20_l2"] = df.groupby(["sig_ti", "l2_id"], observed=True)["ret_20d"].rank(pct=True).astype(np.float32)
    df["rk1_l2"] = df.groupby(["sig_ti", "l2_id"], observed=True)["ret"].rank(pct=True).astype(np.float32)
    gc.collect()
    return df, l2_daily, mkt_ctx


def build_base_mask(df: pd.DataFrame, require_buyable_t1o: bool = True) -> np.ndarray:
    """<=5 physical tradability baselines: non-ST/non-BJ/listed>=20d/not-suspended, non-yizi & T+1 buyable, true reg mines only, amt>=2.0, excl financials."""
    m = (
        (~df["is_st"].fillna(True).to_numpy(bool))
        & (~df["is_yizi"].fillna(True).to_numpy(bool))
        & (df["amt_yi"].fillna(0.0).to_numpy(np.float64) >= 2.0)
        & (~df["true_reg_mine"].fillna(True).to_numpy(bool))
        & (~df["is_financial"].fillna(False).to_numpy(bool))
    )
    if require_buyable_t1o:
        m &= df["buyable_t1o"].fillna(False).to_numpy(bool)
    return m


def _axis4_capital_attention(df: pd.DataFrame) -> np.ndarray:
    amt = np.maximum(df["amt_yi"].fillna(2.0).to_numpy(np.float64), 0.5)
    lhb_net = (df["lhb_inst_net_yi"].fillna(0.0).to_numpy(np.float64) + df["lhb_youzi_net_yi"].fillna(0.0).to_numpy(np.float64)) / amt
    rz_net = df["rzjme_yi"].fillna(0.0).to_numpy(np.float64) / amt
    z60 = df["eod_all_z60"].fillna(0.0).to_numpy(np.float64)
    lasa = df["lhb_lasa_buy_pct"].fillna(0.0).to_numpy(np.float64)
    return (
        pwl(lhb_net, [-0.10, 0.0, 0.05, 0.15], [-4.0, 0.0, 5.0, 9.0])
        + pwl(rz_net, [-0.05, 0.0, 0.03, 0.08], [-2.0, 0.0, 4.0, 7.0])
        + pwl(z60, [-1.0, 0.0, 1.5, 3.5], [0.0, 1.0, 5.0, 4.0])
        + pwl(lasa, [0.0, 12.0, 25.0, 40.0], [0.0, 0.0, -6.0, -12.0])
    )


def score_mainline_wave_second(
    df: pd.DataFrame, l2_daily: pd.DataFrame, top_k_tracks: int = 4,
    w_scale: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    require_buyable_t1o: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """主线主升二波: Two-stage (Lock top-K active strong L2 tracks -> 4-axis soft score live dragons)."""
    ld = l2_daily[
        (l2_daily["l1_id"] != "ML_BANK_HIGH_DIVIDEND")
        & (l2_daily["member_cnt"] >= 8)
    ].copy()
    ex5 = ld["daily_l2_ex5"].fillna(0.0).to_numpy(np.float64) * 100.0
    ex10 = ld["daily_l2_ex10"].fillna(0.0).to_numpy(np.float64) * 100.0
    ex20 = ld["l2_ex20"].fillna(0.0).to_numpy(np.float64) * 100.0
    act20 = ld["l2_active_days20"].fillna(0.0).to_numpy(np.float64)
    is_act = ld["is_in_active_wave"].fillna(False).to_numpy(bool)
    zt1 = ld["daily_l2_zt_cnt"].fillna(0.0).to_numpy(np.float64)
    zt20 = ld["l2_zt_sum20"].fillna(0.0).to_numpy(np.float64)
    surge = ld["daily_l2_amt_surge"].fillna(1.0).to_numpy(np.float64)

    ld["trk_sc"] = (
        1.2 * np.clip(ex5, -4.0, 12.0)
        + 1.0 * np.clip(ex10, -4.0, 16.0)
        + 0.6 * np.clip(ex20, -5.0, 25.0)
        + 0.5 * np.clip(act20, 0.0, 15.0)
        + np.where(is_act, 3.0, 0.0)
        + 0.5 * np.clip(zt1, 0.0, 8.0)
        + 0.08 * np.clip(zt20, 0.0, 50.0)
        + np.clip((surge - 1.0) * 4.0, -2.0, 6.0)
    )
    ld["trk_ok"] = (ex5 > 0.5) | (ex10 > 1.0) | ((ex20 > 2.0) & is_act)
    ld_ok = ld[ld["trk_ok"]].sort_values(["trade_date", "trk_sc", "l2_id"], ascending=[True, False, True]).copy()
    ld_ok["trk_rk"] = ld_ok.groupby("trade_date", sort=False).cumcount() + 1
    top_trk = ld_ok[ld_ok["trk_rk"] <= int(top_k_tracks)][["trade_date", "l2_id", "trk_rk", "trk_sc"]].rename(columns={"trade_date": "date"})

    m_df = df[["date", "l2_id"]].merge(top_trk, on=["date", "l2_id"], how="left")
    in_top_ml = m_df["trk_rk"].notna().to_numpy()
    trk_rk = m_df["trk_rk"].fillna(99.0).to_numpy(np.float64)

    base_ok = build_base_mask(df, require_buyable_t1o=require_buyable_t1o) & in_top_ml

    # Axis 1: Mainline strength & SW2 reflexivity
    d_ex5 = df["daily_l2_ex5"].fillna(0.0).to_numpy(np.float64) * 100.0
    d_ex10 = df["daily_l2_ex10"].fillna(0.0).to_numpy(np.float64) * 100.0
    t4_nb = df["score_t4_no_beacon"].fillna(30.0).to_numpy(np.float64)
    ax1 = (
        pwl(trk_rk, [1.0, 3.0, 5.0], [12.0, 8.0, 4.0])
        + pwl(d_ex5, [-2.0, 2.0, 6.0, 12.0], [0.0, 5.0, 9.0, 12.0])
        + pwl(d_ex10, [-2.0, 2.0, 8.0, 16.0], [0.0, 3.0, 6.0, 8.0])
        + pwl(t4_nb, [20.0, 40.0, 65.0], [0.0, 3.0, 6.0])
    )

    # Axis 2: Live dragon & Anti-whitehorse elasticity
    elo = df["wave_elo_score"].fillna(1000.0).to_numpy(np.float64)
    lead = df["lead_cnt"].fillna(0.0).to_numpy(np.float64)
    miss = df["miss_streak"].fillna(0.0).to_numpy(np.float64)
    awh = df["anti_whitehorse_youzi_score"].fillna(50.0).to_numpy(np.float64)
    turn = df["turn_pct"].fillna(3.0).to_numpy(np.float64)
    ax2 = (
        pwl(elo, [980.0, 1050.0, 1150.0, 1280.0], [0.0, 6.0, 13.0, 18.0])
        + pwl(lead, [0.0, 1.0, 3.0, 7.0], [0.0, 4.0, 7.0, 10.0])
        + np.where(miss == 0, 5.0, np.where(miss == 1, 0.0, -8.0))
        + pwl(awh, [35.0, 55.0, 75.0, 90.0], [0.0, 6.0, 12.0, 15.0])
        + pwl(turn, [0.5, 2.5, 6.0, 16.0, 28.0], [-4.0, 2.0, 5.0, 4.0, -4.0])
    )

    # Axis 3: Trend health & dual-mode geometry (washout-restart OR mid-wave acceleration, allows ZT)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    dma5 = df["dist_ma5"].fillna(0.0).to_numpy(np.float64)
    r60 = df["ret_60d"].fillna(0.0).to_numpy(np.float64)
    dd20h = df["dd_from_20d_high"].fillna(0.0).to_numpy(np.float64)
    ret1 = df["ret"].fillna(0.0).to_numpy(np.float64)
    ar20 = (df["amt_yi"].fillna(2.0).to_numpy(np.float64) / np.maximum(df["amt_20d_mean"].fillna(2.0).to_numpy(np.float64), 0.2))
    zt60 = df["zt_cnt_60d"].fillna(0.0).to_numpy(np.float64)
    is_zt = df["is_zt"].fillna(False).to_numpy(bool)

    trend_base = pwl(dma20, [-0.10, -0.02, 0.04, 0.16, 0.30], [-6.0, 4.0, 9.0, 9.0, 1.0]) + pwl(r60, [-0.15, 0.0, 0.25, 0.80], [-4.0, 2.0, 6.0, 8.0])
    geom_restart = (
        pwl(zt60, [0.0, 1.0, 3.0, 6.0], [0.0, 4.0, 7.0, 8.0])
        + pwl(-dd20h, [0.0, 0.04, 0.15, 0.28], [1.0, 7.0, 9.0, 2.0])
        + pwl(ret1, [-0.03, 0.005, 0.03, 0.09], [-4.0, 3.0, 7.0, 10.0])
        + pwl(ar20, [0.6, 1.0, 1.5, 2.5], [-2.0, 2.0, 5.0, 7.0])
    )
    geom_accel = (
        pwl(ret1, [-0.02, 0.01, 0.04, 0.10, 0.20], [-4.0, 2.0, 7.0, 11.0, 13.0])
        + np.where(is_zt, 4.0, 0.0)
        + pwl(dma5, [-0.03, 0.01, 0.06, 0.14], [0.0, 5.0, 6.0, -2.0])
        + pwl(ar20, [0.8, 1.2, 2.0, 3.5], [0.0, 4.0, 7.0, 5.0])
    )
    ax3 = 0.45 * trend_base + 0.65 * np.maximum(geom_restart, geom_accel)
    ax4 = _axis4_capital_attention(df)

    w1, w2, w3, w4 = w_scale
    sc = np.where(base_ok, w1 * ax1 + w2 * ax2 + w3 * ax3 + w4 * ax4, -1e9).astype(np.float64)
    return sc, (df["wave_elo_score"].fillna(1000.0).to_numpy(np.float64) * 1e-4 + df["amt_yi"].fillna(0.0).to_numpy(np.float64) * 1e-6)


def score_policy_mainline_support(
    df: pd.DataFrame, l2_daily: pd.DataFrame, top_k_tracks: int = 4,
    ew_dd_min: float = -0.055, ew_r3_min: float = -0.035,
    require_buyable_t1o: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """政策主线托底: Multi-week policy support (no 1-3d crash) -> Lock repeated-inflow policy mainlines -> Live dragons (ZERO pos60 deep-drop / ZERO fund worship)."""
    ld = l2_daily[
        (l2_daily["l1_id"] != "ML_BANK_HIGH_DIVIDEND")
        & (l2_daily["member_cnt"] >= 8)
    ].copy()
    ex10 = ld["daily_l2_ex10"].fillna(0.0).to_numpy(np.float64) * 100.0
    ex20 = ld["l2_ex20"].fillna(0.0).to_numpy(np.float64) * 100.0
    act20 = ld["l2_active_days20"].fillna(0.0).to_numpy(np.float64)
    top12_20 = ld["l2_top12_days20"].fillna(0.0).to_numpy(np.float64)
    srg20 = ld["l2_surge_days20"].fillna(0.0).to_numpy(np.float64)
    zt20 = ld["l2_zt_sum20"].fillna(0.0).to_numpy(np.float64)
    pdom = ld["l2_pol_dom15"].fillna(0.0).to_numpy(np.float64)

    ld["pol_trk_sc"] = (
        0.9 * np.clip(act20, 0.0, 15.0)
        + 0.8 * np.clip(top12_20, 0.0, 12.0)
        + 0.5 * np.clip(srg20, 0.0, 10.0)
        + 0.12 * np.clip(zt20, 0.0, 60.0)
        + 0.7 * np.clip(ex20, -2.0, 20.0)
        + 0.5 * np.clip(ex10, -2.0, 12.0)
        + 1.5 * np.clip(pdom, 0.0, 4.0)
    )
    ld["pol_trk_ok"] = ((ex20 > 0.0) | (ex10 > 0.5)) & (zt20 >= 4.0)
    ld_ok = ld[ld["pol_trk_ok"]].sort_values(["trade_date", "pol_trk_sc", "l2_id"], ascending=[True, False, True]).copy()
    ld_ok["pol_rk"] = ld_ok.groupby("trade_date", sort=False).cumcount() + 1
    top_trk = ld_ok[ld_ok["pol_rk"] <= int(top_k_tracks)][["trade_date", "l2_id", "pol_rk", "pol_trk_sc"]].rename(columns={"trade_date": "date"})

    m_df = df[["date", "l2_id"]].merge(top_trk, on=["date", "l2_id"], how="left")
    in_pol_ml = m_df["pol_rk"].notna().to_numpy()
    pol_rk = m_df["pol_rk"].fillna(99.0).to_numpy(np.float64)

    # Sustained multi-week policy regime WITHOUT sharp crash
    ew_dd20 = df["ew_dd20"].to_numpy(np.float64)
    ew_r3 = df["ew_r3"].to_numpy(np.float64)
    res10 = df["pol_res10"].to_numpy(np.float64)
    res20 = df["pol_res20"].to_numpy(np.float64)
    liq5 = df["pol_liq5"].to_numpy(np.float64)
    top5 = df["pol_top5"].to_numpy(np.float64)
    regime_ok = (ew_dd20 > ew_dd_min) & (ew_r3 > ew_r3_min) & ((res10 >= 2.0) | (liq5 >= 1.5) | (top5 >= 1.5) | (res20 >= 3.5))

    base_ok = build_base_mask(df, require_buyable_t1o=require_buyable_t1o) & in_pol_ml & regime_ok

    # Pick repeated-inflow live dragons inside policy mainlines (ZERO pos60 deep-drop / ZERO fund_cnt worship!)
    awh = df["anti_whitehorse_youzi_score"].fillna(50.0).to_numpy(np.float64)
    elo = df["wave_elo_score"].fillna(1000.0).to_numpy(np.float64)
    lead = df["lead_cnt"].fillna(0.0).to_numpy(np.float64)
    miss = df["miss_streak"].fillna(0.0).to_numpy(np.float64)
    dma20 = df["dist_ma20"].fillna(0.0).to_numpy(np.float64)
    r5 = df["ret_5d"].fillna(0.0).to_numpy(np.float64)
    ret1 = df["ret"].fillna(0.0).to_numpy(np.float64)
    zt60 = df["zt_cnt_60d"].fillna(0.0).to_numpy(np.float64)
    act20_v = df["l2_active_days20"].fillna(0.0).to_numpy(np.float64)
    zt_sum_v = df["l2_zt_sum20"].fillna(0.0).to_numpy(np.float64)

    sc_trk = pwl(pol_rk, [1.0, 3.0, 5.0], [14.0, 9.0, 4.0]) + pwl(act20_v, [0.0, 5.0, 12.0], [0.0, 5.0, 10.0]) + pwl(zt_sum_v, [4.0, 20.0, 60.0], [0.0, 5.0, 9.0])
    sc_drg = (
        pwl(awh, [35.0, 55.0, 75.0, 90.0], [0.0, 9.0, 17.0, 21.0])
        + pwl(elo, [980.0, 1050.0, 1150.0, 1280.0], [0.0, 6.0, 13.0, 18.0])
        + pwl(lead, [0.0, 1.0, 3.0, 7.0], [0.0, 5.0, 9.0, 12.0])
        + np.where(miss == 0, 5.0, np.where(miss == 1, 0.0, -9.0))
    )
    sc_vit = (
        pwl(dma20, [-0.10, -0.03, 0.02, 0.12, 0.25], [-10.0, 0.0, 8.0, 10.0, 3.0])
        + pwl(r5, [-0.08, -0.01, 0.04, 0.14], [-6.0, 2.0, 8.0, 10.0])
        + pwl(zt60, [0.0, 1.0, 3.0, 6.0], [-4.0, 4.0, 8.0, 10.0])
        + pwl(ret1, [-0.03, 0.0, 0.035, 0.09], [-4.0, 2.0, 6.0, 9.0])
    )
    ax4 = _axis4_capital_attention(df)
    sc = np.where(base_ok, sc_trk + sc_drg + sc_vit + ax4, -1e9).astype(np.float64)
    return sc, (awh * 1e-3 + elo * 1e-5)


def score_crash_panic_rebound(
    df: pd.DataFrame, ew_dd_th: float = -0.06, ew_r3_th: float = -0.03,
    c3_dd60_th: float | None = None, allow_zt: bool = True,
    fc_weight: float = 0.0, use_l2_heat: bool = True,
    require_buyable_t1o: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """急跌恐慌反抽: Strictly triggers ONLY in 1-3d sharp panic pit; silent in normal markets."""
    ew_dd20 = df["ew_dd20"].to_numpy(np.float64)
    ew_r3 = df["ew_r3"].to_numpy(np.float64)
    c3_dd60 = df["c3_dd60"].to_numpy(np.float64)
    panic = (ew_dd20 <= ew_dd_th) & ((ew_r3 <= ew_r3_th) | (ew_dd20 <= ew_dd_th - 0.02))
    if c3_dd60_th is not None:
        panic = panic & (c3_dd60 <= c3_dd60_th)

    base_ok = build_base_mask(df, require_buyable_t1o=require_buyable_t1o) & panic
    if not allow_zt:
        base_ok &= (~df["is_zt"].fillna(False).to_numpy(bool))

    ret1 = df["ret"].fillna(0.0).to_numpy(np.float64)
    r20 = df["ret_20d"].fillna(0.0).to_numpy(np.float64)
    pos60 = df["pos60"].fillna(0.5).to_numpy(np.float64)
    awh = df["anti_whitehorse_youzi_score"].fillna(50.0).to_numpy(np.float64)
    elo = df["wave_elo_score"].fillna(1000.0).to_numpy(np.float64)
    fc = df["fund_cnt"].fillna(0.0).to_numpy(np.float64)
    l2_rk1 = df["daily_l2_r1_rank"].fillna(40.0).to_numpy(np.float64)
    t4_nb = df["score_t4_no_beacon"].fillna(30.0).to_numpy(np.float64)
    lasa = df["lhb_lasa_buy_pct"].fillna(0.0).to_numpy(np.float64)

    sc_bounce = (
        pwl(-ew_dd20, [0.04, 0.08, 0.14], [4.0, 12.0, 20.0])
        + pwl(-r20, [0.0, 0.12, 0.25], [0.0, 8.0, 14.0])
        + pwl(pos60, [0.05, 0.35, 0.65], [10.0, 5.0, 0.0])
        + pwl(ret1, [-0.02, 0.02, 0.06, 0.12], [-6.0, 4.0, 11.0, 14.0])
        + pwl(awh, [35.0, 55.0, 75.0], [0.0, 5.0, 10.0])
        + pwl(elo, [980.0, 1060.0, 1180.0], [0.0, 5.0, 10.0])
        + pwl(lasa, [0.0, 12.0, 25.0], [0.0, 0.0, -8.0])
    )
    if fc_weight > 0:
        sc_bounce += fc_weight * pwl(fc, [8.0, 30.0, 90.0], [5.0, 11.0, 17.0])
    if use_l2_heat:
        sc_bounce += pwl(l2_rk1, [1.0, 10.0, 30.0], [12.0, 6.0, 0.0]) + pwl(t4_nb, [20.0, 45.0, 70.0], [0.0, 5.0, 10.0])

    sc = np.where(base_ok & (ret1 >= 0.01), sc_bounce, -1e9).astype(np.float64)
    return sc, (df["amt_yi"].fillna(0.0).to_numpy(np.float64) * 1e-4)


def score_first_wave_proxy(df: pd.DataFrame, require_buyable_t1o: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """首波主线启动(对照): Simple proxy for early-wave / first-ignition board breakouts."""
    base_ok = build_base_mask(df, require_buyable_t1o=require_buyable_t1o)
    ret1 = df["ret"].fillna(0.0).to_numpy(np.float64)
    r20 = df["ret_20d"].fillna(0.0).to_numpy(np.float64)
    l2_rk1 = df["daily_l2_r1_rank"].fillna(40.0).to_numpy(np.float64)
    surge = df["daily_l2_amt_surge"].fillna(1.0).to_numpy(np.float64)
    is_zt = df["is_zt"].fillna(False).to_numpy(bool)
    awh = df["anti_whitehorse_youzi_score"].fillna(50.0).to_numpy(np.float64)
    elig = base_ok & (l2_rk1 <= 6.0) & (surge >= 1.15) & (r20 <= 0.18) & ((is_zt) | (ret1 >= 0.06))
    sc = np.where(
        elig,
        pwl(l2_rk1, [1.0, 3.0, 6.0], [16.0, 11.0, 6.0])
        + pwl(ret1, [0.05, 0.10, 0.20], [6.0, 12.0, 16.0])
        + pwl(awh, [40.0, 65.0, 85.0], [0.0, 8.0, 14.0])
        + pwl(-r20, [-0.15, 0.0, 0.15], [0.0, 6.0, 10.0]),
        -1e9,
    ).astype(np.float64)
    return sc, (df["amt_yi"].fillna(0.0).to_numpy(np.float64) * 1e-4)


def score_legacy_l54_pol(df: pd.DataFrame, require_buyable_t1o: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """旧版L5.4政策底(对照): Faithful proxy of legacy L5.4 POL (c3_dd120 leak + is_zt==0 + pos60 lowest + fund_cnt high)."""
    base_ok = build_base_mask(df, require_buyable_t1o=require_buyable_t1o)
    ew_dd20 = df["ew_dd20"].to_numpy(np.float64)
    c3_dd120 = df["c3_dd120"].to_numpy(np.float64)
    mkt_dd = np.minimum(ew_dd20, c3_dd120 * 0.6)
    res10 = df["pol_res10"].to_numpy(np.float64)
    liq5 = df["pol_liq5"].to_numpy(np.float64)
    mshk = df["pol_mshk"].to_numpy(np.float64)
    pos60 = df["pos60"].fillna(0.5).to_numpy(np.float64)
    ret1 = df["ret"].fillna(0.0).to_numpy(np.float64)
    fc = df["fund_cnt"].fillna(0.0).to_numpy(np.float64)
    is_zt = df["is_zt"].fillna(False).to_numpy(bool)
    elig = base_ok & ((mshk >= 0.25) | (liq5 >= 1.0) | (res10 >= 1.0)) & (mkt_dd <= -0.025) & (pos60 <= 0.58) & (ret1 >= 0.035) & (~is_zt) & (fc >= 8.0)
    sc = np.where(
        elig,
        pwl(mshk, [0.2, 0.5, 1.0, 1.8], [10.0, 22.0, 34.0, 42.0])
        + pwl(liq5, [0.0, 1.0, 2.0], [0.0, 10.0, 16.0])
        + pwl(res10, [0.0, 1.0, 3.0], [0.0, 8.0, 15.0])
        + pwl(-c3_dd120, [0.03, 0.08, 0.16], [5.0, 16.0, 24.0])
        + pwl(pos60, [0.05, 0.30, 0.58], [16.0, 9.0, 0.0])
        + pwl(fc, [8.0, 30.0, 90.0], [5.0, 11.0, 17.0]),
        -1e9,
    ).astype(np.float64)
    return sc, (df["amt_yi"].fillna(0.0).to_numpy(np.float64) * 1e-4)


def trace_fixed_hold(
    px: dict[str, Any], j: int, ent_t: int, i1_cut: int, H: int, cb: float, cs: float,
) -> tuple[int, np.ndarray, float, float, float, float]:
    """Causal T+1 open buy -> fixed H-day close exit (deferred if limit-down/suspended). Returns (ex_t, daily_rets, net_ret, mfe, c300_ret, ewa_ret)."""
    ht, ac_ff, ah, sell_c = px["ht"], px["ac_ff"], px["ah"], px["sellable_close"]
    px_in = float(px["ao"][ent_t, j])
    if not (np.isfinite(px_in) and px_in > 0):
        return ent_t, np.array([0.0]), 0.0, 0.0, 0.0, 0.0
    target_ex = min(ent_t + H - 1, i1_cut)
    last_ac, prev_eq = px_in, 1.0
    max_ah = px_in
    d_list: list[float] = []
    ex_t, ex_px = i1_cut, px_in

    for d in range(ent_t, i1_cut + 1):
        if ht[d, j]:
            if np.isfinite(ah[d, j]) and ah[d, j] > max_ah:
                max_ah = float(ah[d, j])
            if np.isfinite(ac_ff[d, j]) and ac_ff[d, j] > 0:
                last_ac = float(ac_ff[d, j])
        cur_ac = last_ac
        end_eq = cur_ac / (px_in * (1.0 + cb))
        d_list.append(end_eq / prev_eq - 1.0)
        prev_eq = end_eq
        if d == i1_cut or (d >= target_ex and d > ent_t and sell_c[d, j]):
            ex_px = cur_ac
            end_fin = (ex_px * (1.0 - cs)) / (px_in * (1.0 + cb))
            d_list[-1] = (1.0 + d_list[-1]) * (end_fin / prev_eq) - 1.0
            ex_t = d
            break

    net_r = float((ex_px * (1.0 - cs)) / (px_in * (1.0 + cb)) - 1.0)
    mfe = float(max_ah / px_in - 1.0)
    i_prev = max(0, ent_t - 1)
    c3_r = float(px["c300_c"][ex_t] / max(px["c300_c"][i_prev], 1e-9) - 1.0)
    ew_r = float(px["ew_idx"][ex_t] / max(px["ew_idx"][i_prev], 1e-9) - 1.0)
    return ex_t, np.asarray(d_list, dtype=np.float64), net_r, mfe, c3_r, ew_r


def _slice_stats(
    dates: np.ndarray, daily_ret: np.ndarray, c300: np.ndarray, ewa: np.ndarray,
    tr_recs: list[dict[str, Any]], lo: str, hi: str, excl_924: bool = True,
) -> dict[str, Any]:
    m = (dates >= lo) & (dates <= hi)
    if excl_924:
        m &= ~((dates >= CUTOFF_924_LO) & (dates <= CUTOFF_924_HI))
    idx = np.flatnonzero(m)
    if not len(idx):
        return {"mult": 1.0, "mdd_pct": 0.0, "calmar": 0.0, "ex300_pct": 0.0, "ex_ewa_pct": 0.0, "n": 0, "wr_pct": 0.0, "mean_pct": 0.0, "pnl_ratio": 0.0, "mfe_pct": 0.0, "ex3_mult": 1.0, "beat300_pct": 0.0, "tr_ex300_pct": 0.0, "tr_ex_ewa_pct": 0.0}
    dr = daily_ret[idx]
    nav = np.cumprod(1.0 + dr)
    mult = float(nav[-1])
    pk = np.maximum.accumulate(np.concatenate([[1.0], nav]))[1:]
    mdd = float(np.min(nav / pk - 1.0) * 100.0)
    years = max(len(idx) / 242.0, 0.1)
    cagr = (mult ** (1.0 / years) - 1.0) * 100.0 if mult > 0 else -100.0
    calmar = cagr / abs(mdd) if abs(mdd) > 0.1 else (cagr if cagr > 0 else 0.0)
    i0_c = max(0, int(idx[0]) - 1)
    cm = float(c300[idx[-1]] / max(c300[i0_c], 1e-9))
    em = float(ewa[idx[-1]] / max(ewa[i0_c], 1e-9))
    ex300 = ((mult - 1.0) - (cm - 1.0)) * 100.0
    ex_ewa = ((mult - 1.0) - (em - 1.0)) * 100.0

    sub = [r for r in tr_recs if (lo <= r["entry_date"] <= hi) and (not excl_924 or not (CUTOFF_924_LO <= r["entry_date"] <= CUTOFF_924_HI))]
    n = len(sub)
    if n > 0:
        rets = np.array([r["ret"] for r in sub], dtype=np.float64)
        mfes = np.array([r["mfe"] for r in sub], dtype=np.float64)
        c3rs = np.array([r["c3_r"] for r in sub], dtype=np.float64)
        ewrs = np.array([r["ew_r"] for r in sub], dtype=np.float64)
        wr = float((rets > 0).mean() * 100.0)
        pos, neg = rets[rets > 0], rets[rets < 0]
        pnl_r = float(np.mean(pos) / abs(np.mean(neg))) if (len(pos) and len(neg)) else (9.99 if len(pos) else 0.0)
        ex3 = float(np.prod(np.sort(1.0 + rets)[:-3])) if n > 3 else 1.0
        mean_pct = float(np.mean(rets) * 100.0)
        mfe_pct = float(np.mean(mfes) * 100.0)
        beat300 = float(np.mean(rets > c3rs) * 100.0)
        tr_ex300 = float(np.mean(rets - c3rs) * 100.0)
        tr_ex_ewa = float(np.mean(rets - ewrs) * 100.0)
    else:
        wr = pnl_r = mean_pct = mfe_pct = beat300 = tr_ex300 = tr_ex_ewa = 0.0
        ex3 = 1.0
    return {
        "mult": round(mult, 2), "mdd_pct": round(mdd, 2), "calmar": round(calmar, 2),
        "ex300_pct": round(ex300, 1), "ex_ewa_pct": round(ex_ewa, 1),
        "n": n, "wr_pct": round(wr, 1), "mean_pct": round(mean_pct, 2),
        "pnl_ratio": round(pnl_r, 2), "mfe_pct": round(mfe_pct, 2),
        "ex3_mult": round(ex3, 2), "beat300_pct": round(beat300, 1),
        "tr_ex300_pct": round(tr_ex300, 2), "tr_ex_ewa_pct": round(tr_ex_ewa, 2),
    }


def _replay_slots(
    pool_by_ent: dict[int, list[int]], trace_map: dict[tuple[int, int], tuple[int, np.ndarray, float, float, float, float]],
    jj_arr: np.ndarray, dates: np.ndarray, c300: np.ndarray, ewa: np.ndarray,
    i0: int, i1: int, n_slots: int, excl_924: bool = True,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    Tw = len(dates)
    slot_free = [i0] * n_slots
    slot_dr = [np.zeros(Tw, dtype=np.float64) for _ in range(n_slots)]
    recs: list[dict[str, Any]] = []
    for et in range(i0, i1):
        if excl_924 and CUTOFF_924_LO <= str(dates[et]) <= CUTOFF_924_HI:
            continue
        rids = pool_by_ent.get(et)
        if not rids:
            continue
        used_j: set[int] = set()
        r_ptr = 0
        for s_i in range(n_slots):
            if slot_free[s_i] > et:
                continue
            while r_ptr < len(rids) and int(jj_arr[rids[r_ptr]]) in used_j:
                r_ptr += 1
            if r_ptr >= len(rids):
                break
            r0 = rids[r_ptr]
            r_ptr += 1
            jv = int(jj_arr[r0])
            used_j.add(jv)
            ex_t, d_rets, net_r, mfe, c3_r, ew_r = trace_map[(et, jv)]
            dur = min(len(d_rets), i1 - et + 1)
            slot_dr[s_i][et : et + dur] = d_rets[:dur]
            slot_free[s_i] = ex_t + 1
            recs.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1)]), "ret": net_r, "mfe": mfe, "c3_r": c3_r, "ew_r": ew_r})
    daily_ret = np.mean(np.vstack(slot_dr), axis=0)
    return daily_ret, recs


def eval_strategy_horizon(
    df: pd.DataFrame, score_vec: np.ndarray, tie_vec: np.ndarray, px: dict[str, Any],
    H: int, end_date: str, thr: float = 0.0, excl_924: bool = True,
) -> dict[str, Any]:
    """Evaluate one strategy at fixed holding horizon H across EW / 2Slot / 1Slot and all windows."""
    dates, c300, ewa = px["dates"], px["c300_c"], px["ew_idx"]
    i1_cut = int(np.searchsorted(dates, end_date, side="right")) - 1
    Tw = i1_cut + 1
    ent_ti = df["ent_ti"].to_numpy(np.int32)
    jj_arr = df["j"].to_numpy(np.int32)
    c6_arr = px["codes"][jj_arr]
    ds_arr = dates[df["sig_ti"].to_numpy(np.int32)]

    m_ok = np.isfinite(score_vec) & (score_vec > -1e8) & (score_vec >= thr) & (ent_ti < i1_cut)
    if excl_924:
        m_ok &= ~((ds_arr >= CUTOFF_924_LO) & (ds_arr <= CUTOFF_924_HI))
    idxs = np.flatnonzero(m_ok)
    if not len(idxs):
        return {"H": H, "n_days": 0, "empty": True}

    order = np.lexsort((c6_arr[idxs], -tie_vec[idxs], -score_vec[idxs], ent_ti[idxs]))
    idxs_s = idxs[order]
    et_s = ent_ti[idxs_s]
    splits = np.flatnonzero(np.diff(et_s)) + 1
    starts, ends = np.concatenate([[0], splits]), np.concatenate([splits, [len(idxs_s)]])
    pool_by_ent: dict[int, list[int]] = {}
    for s, e in zip(starts, ends):
        pool_by_ent[int(et_s[s])] = idxs_s[s:e].tolist()

    windows = [
        ("DEV25", "2021-01-04", min("2025-12-31", end_date)),
        ("3Y", "2024-01-01", end_date),
        ("OOS26", "2026-01-01", end_date),
        ("26H2_exJul", "2026-08-01", end_date),
        ("FULL", "2021-01-04", end_date),
    ]
    windows = [(wn, lo, hi) for wn, lo, hi in windows if lo <= end_date]

    out: dict[str, Any] = {"H": H, "n_days": len(pool_by_ent), "empty": False}
    for bps in (80.0, 120.0):
        cb, cs = calc_fee_rates(bps)
        bk = f"{int(bps)}"
        tr_cache: dict[tuple[int, int], tuple[int, np.ndarray, float, float, float, float]] = {}
        day_r_ew: list[list[float]] = [[] for _ in range(Tw)]
        ew_recs: list[dict[str, Any]] = []
        for et, rids in sorted(pool_by_ent.items()):
            for rk_i, r0 in enumerate(rids[:2]):
                jv = int(jj_arr[r0])
                k = (et, jv)
                if k not in tr_cache:
                    tr_cache[k] = trace_fixed_hold(px, jv, et, i1_cut, H, cb, cs)
                if rk_i == 0:
                    ex_t, dr_t, net_r, mfe, c3_r, ew_r = tr_cache[k]
                    for si, rv in enumerate(dr_t):
                        if et + si < Tw:
                            day_r_ew[et + si].append(float(rv))
                    ew_recs.append({"entry_date": str(dates[et]), "exit_date": str(dates[min(ex_t, i1_cut)]), "ret": net_r, "mfe": mfe, "c3_r": c3_r, "ew_r": ew_r})

        p_ew = np.array([float(np.mean(x)) if x else 0.0 for x in day_r_ew], dtype=np.float64)
        out[f"EW_{bk}"] = {wn: _slice_stats(dates[:Tw], p_ew, c300[:Tw], ewa[:Tw], ew_recs, lo, hi, excl_924) for wn, lo, hi in windows}

        if bps == 80.0:
            # 2Slot and 1Slot on 80bps & 120bps
            pass
        out[f"2S_{bk}"] = {}
        out[f"1S_{bk}"] = {}
        for wn, lo, hi in windows:
            i0_w = int(np.searchsorted(dates[:Tw], lo, side="left"))
            i1_w = int(np.searchsorted(dates[:Tw], hi, side="right")) - 1
            if i0_w >= i1_w:
                continue
            dr2, rec2 = _replay_slots(pool_by_ent, tr_cache, jj_arr, dates[:Tw], c300[:Tw], ewa[:Tw], i0_w, i1_w, 2, excl_924)
            dr1, rec1 = _replay_slots(pool_by_ent, tr_cache, jj_arr, dates[:Tw], c300[:Tw], ewa[:Tw], i0_w, i1_w, 1, excl_924)
            out[f"2S_{bk}"][wn] = _slice_stats(dates[:Tw], dr2, c300[:Tw], ewa[:Tw], rec2, lo, hi, excl_924)
            out[f"1S_{bk}"][wn] = _slice_stats(dates[:Tw], dr1, c300[:Tw], ewa[:Tw], rec1, lo, hi, excl_924)
    return out


def _fmt_res(r: dict[str, Any], wn: str = "DEV25") -> str:
    if r.get("empty"):
        return "EMPTY"
    e8 = r["EW_80"].get(wn, {})
    s2 = r["2S_80"].get(wn, {})
    s1 = r["1S_80"].get(wn, {})
    return (
        f"N={e8.get('n',0)} WR={e8.get('wr_pct',0):.1f}% Mean={e8.get('mean_pct',0):+.2f}% "
        f"PnL={e8.get('pnl_ratio',0):.2f} MFE={e8.get('mfe_pct',0):+.2f}% "
        f"Ex300={e8.get('tr_ex300_pct',0):+.2f}% ExEW={e8.get('tr_ex_ewa_pct',0):+.2f}% | "
        f"EW={e8.get('mult',1):.2f}x 2S={s2.get('mult',1):.2f}x 1S={s1.get('mult',1):.2f}x"
    )


def run_dev25_calibration(px_dev: dict[str, Any], df_dev: pd.DataFrame, l2_dev: pd.DataFrame) -> dict[str, Any]:
    """Explore & freeze specs strictly on DEV25 (2021-01-04..2025-12-31) without touching 2026 OOS."""
    print("\n=== DEV25 CALIBRATION (STRICTLY <= 2025-12-31) ===", flush=True)
    dev_summary: dict[str, Any] = {"B": [], "C2": [], "C1": []}

    # 1. 主线主升二波: test K = 3, 4, 5 tracks across H = 5, 7, 10, 15
    for k_trk in (3, 4, 5):
        sc, tie = score_mainline_wave_second(df_dev, l2_dev, top_k_tracks=k_trk)
        row = {"k_tracks": k_trk}
        for H in HORIZONS:
            r = eval_strategy_horizon(df_dev, sc, tie, px_dev, H, "2025-12-31")
            row[f"H{H}"] = r
            print(f"[主线主升二波 K={k_trk} H={H}d] {_fmt_res(r, 'DEV25')}", flush=True)
        dev_summary["B"].append(row)

    # 2. 政策主线托底: test K = 3, 4, 5 tracks across H = 5, 7, 10, 15
    for k_trk in (3, 4, 5):
        sc, tie = score_policy_mainline_support(df_dev, l2_dev, top_k_tracks=k_trk)
        row = {"k_tracks": k_trk}
        for H in HORIZONS:
            r = eval_strategy_horizon(df_dev, sc, tie, px_dev, H, "2025-12-31")
            row[f"H{H}"] = r
            print(f"[政策主线托底 K={k_trk} H={H}d] {_fmt_res(r, 'DEV25')}", flush=True)
        dev_summary["C2"].append(row)

    # 3. 急跌恐慌反抽: crash threshold grid + POL ablations (remove is_zt==0, halve/drop fc, add L2 heat)
    c1_variants = [
        ("C1_DD5_OLD_POL_STYLE", -0.05, -0.025, None, False, 1.0, False),
        ("C1_DD5_NOZT_NOFC_L2", -0.05, -0.025, None, True, 0.0, True),
        ("C1_DD6_NOZT_NOFC_L2", -0.06, -0.030, None, True, 0.0, True),
        ("C1_DD6_HALF_FC_L2", -0.06, -0.030, None, True, 0.5, True),
        ("C1_DD6_C3DD6_NOFC_L2", -0.06, -0.030, -0.06, True, 0.0, True),
        ("C1_DD8_NOZT_NOFC_L2", -0.08, -0.030, None, True, 0.0, True),
    ]
    for nm, dd_th, r3_th, c3_th, al_zt, fc_w, use_l2 in c1_variants:
        sc, tie = score_crash_panic_rebound(df_dev, ew_dd_th=dd_th, ew_r3_th=r3_th, c3_dd60_th=c3_th, allow_zt=al_zt, fc_weight=fc_w, use_l2_heat=use_l2)
        row = {"variant": nm}
        for H in (5, 10, 15):
            r = eval_strategy_horizon(df_dev, sc, tie, px_dev, H, "2025-12-31")
            row[f"H{H}"] = r
            print(f"[{nm} H={H}d] {_fmt_res(r, 'DEV25')}", flush=True)
        dev_summary["C1"].append(row)
    return dev_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("dev25", "full"), default="dev25")
    args = ap.parse_args()
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage == "dev25":
        px_dev = build_lean_px("2025-12-31")
        df_dev, l2_dev, _ = build_pit_panel(px_dev, "2025-12-31")
        print(f"DEV25 loaded: rows={len(df_dev):,}, RSS={rss_mb():.1f} MB ({time.time()-t0:.1f}s)", flush=True)
        run_dev25_calibration(px_dev, df_dev, l2_dev)
        print(f"DEV25 calibration done in {time.time()-t0:.1f}s, peak RSS={rss_mb():.1f} MB", flush=True)
        return


if __name__ == "__main__":
    main()
