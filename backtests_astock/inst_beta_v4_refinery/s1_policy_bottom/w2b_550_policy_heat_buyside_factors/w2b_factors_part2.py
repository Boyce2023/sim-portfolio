#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
w2b_factors_part2.py
Strictly PIT factor engine for W2B Domains 3, 4 & 5 (225 factors total):
  - Domain 3 (105 factors, D3_Research_105_Hypotheses): Faithful 1-to-1 implementation of all 105
    buy-side hypotheses in `research_track/s1_policy_factor_hypotheses.json` (`S1_D1_01`..`S1_D10_15`).
  - Domain 4 (60 factors, D4_IR_QA_HardVerify_InstDensity, 2021+): Stock-level CNINFO IR Q&A
    15d/30d/60d surge, `chain_product_concept_rules.json` Hard-Verify vs Evasion scoring with
    negation guard, top-19 broker coverage surge, and CNINFO positive/toxic notices.
  - Domain 5 (60 factors, D5_Xueqiu_Guba_Crowd_Inflection, 2021+): Cross-sectionally de-drifted
    Xueqiu/Guba/Community shares, engagement surges, retail panic vs euphoria polarity,
    retail ice-point x policy volume breakout, and stock-vs-sector crowding spreads.
Supports `--mode slice`, `--mode cache_selected`, and `--cutoff 2024-12-31`.
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 2.0 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2b_common import (
    DATA_DIR,
    PILLAR_DIR,
    RESEARCH_DIR,
    TMP_SLICE_DIR,
    V3_PM_DIR,
    W1B_DIR,
    W1_DIR,
    W2B_DIR,
    DiskArrayStore,
    FactorCollector,
    build_sw123_pit,
    check_mem,
    compute_beta120_eval,
    compute_trad_and_flags,
    cs_rank_pct,
    lag_mat,
    load_grid_context,
    load_raw_slice,
    map_pub_dt_to_idx,
    rolling_max,
    rolling_mean,
    rolling_median,
    rolling_rank_pct,
    rolling_std,
    rolling_sum,
    sqlite_ro,
    stream_pit_parquet,
    within_sw_rank_pct,
)


def _sw_mask(names_list: list[str], sw_mat: np.ndarray, targets: set[str]) -> np.ndarray:
    lut = np.array([nm in targets for nm in names_list], dtype=bool)
    return lut[np.clip(sw_mat, 0, len(names_list) - 1)]


def _ema_mat(mat: np.ndarray, half_life: float) -> np.ndarray:
    decay = np.float32(0.5 ** (1.0 / half_life))
    T, N = mat.shape
    out = np.empty((T, N), dtype=np.float32)
    cur = np.zeros(N, dtype=np.float32)
    for t in range(T):
        cur = cur * decay + mat[t]
        out[t] = cur
    return out


    # Stage 3 split helper: lightweight zt_micro_tape scan (~15 MB) so price hyps can run BEFORE heavy IR Q&A scan
def _scan_zt_tape(ctx: dict) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    cutoff = ctx["cutoff"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]
    d_ev_i = ctx["d_ev_to_i"]
    def _to_sparse(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nz_e, nz_c = np.nonzero(arr)
        return (nz_e.astype(np.int16), nz_c.astype(np.int16), arr[nz_e, nz_c].astype(np.float32))
    conn_z = sqlite_ro(DATA_DIR / "zt_micro_tape_5y_pit.db")
    zdf = pd.read_sql_query(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, open_board_count "
        "FROM zt_micro_tape WHERE trade_date <= ?",
        conn_z,
        params=(cutoff,),
    )
    conn_z.close()
    zt_hit = np.zeros((T_ev, N), dtype=np.float32)
    zt_early_clean = np.zeros((T_ev, N), dtype=np.float32)
    for r in zdf.itertuples(index=False):
        ei = d_ev_i.get(str(r.trade_date)[:10])
        cj = c6_j.get(str(r.sec_code).zfill(6))
        if ei is None or cj is None:
            continue
        zt_hit[ei, cj] = 1.0
        fst = str(r.first_seal_time or "15:00")
        ob = float(r.open_board_count or 0)
        if fst <= "10:00:00" and ob <= 1.0:
            zt_early_clean[ei, cj] = 1.0
    del zdf
    out = {"zt_hit": _to_sparse(zt_hit), "zt_early_clean": _to_sparse(zt_early_clean)}
    del zt_hit, zt_early_clean
    gc.collect()
    return out


def _scan_ir_and_notices(ctx: dict) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Low-RSS (<50 MB!) single-pass streaming scan of `cninfo_ir_qa_5y_pit.db`,
    `cninfo_notices_5y_pit.db`, and `pit_reg_tox_notices_5y_complete.parquet` strictly <= cutoff.
    Accumulates into sparse packed-key dicts `(ei << 16) | cj` instead of 22 dense arrays (saves ~1.2 GB!).
    """
    from collections import defaultdict
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]

    def _dict_to_sparse(d: dict[int, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not d:
            return (np.empty(0, dtype=np.int16), np.empty(0, dtype=np.int16), np.empty(0, dtype=np.float32))
        keys = np.fromiter(d.keys(), dtype=np.int64, count=len(d))
        vals = np.fromiter(d.values(), dtype=np.float32, count=len(d))
        nz = vals != 0.0
        keys, vals = keys[nz], vals[nz]
        return ((keys >> 16).astype(np.int16), (keys & 0xFFFF).astype(np.int16), vals)

    rules = json.load(open(RESEARCH_DIR / "chain_product_concept_rules.json", encoding="utf-8"))
    hv = rules["ir_hard_verify_keywords"]
    ev_rules = rules["ir_evasion_penalty_keywords"]
    neg_rx = re.compile(hv["negation_guard_window"]["negation_regex"])
    lb_c = int(hv["negation_guard_window"]["lookback_chars"])
    la_c = int(hv["negation_guard_window"]["lookahead_chars"])

    hard_groups = [(g["group_id"], float(g["weight"]), re.compile(g["regex"])) for g in hv["groups"]]
    evasion_groups = [(g["group_id"], float(g["penalty"]), re.compile(g["regex"])) for g in ev_rules["groups"]]
    rx_broker = re.compile(rules["broker_first_coverage_rules"]["live_proxy_mapping"]["broker_regex"])
    rx_inst = re.compile(r"(基金|证券|保险|私募|资管|QFII|社保|险资|理财|外资|公募)")
    rx_policy_theme = re.compile(r"(AI|算力|大模型|芯片|半导体|国产替代|自主可控|并购|重组|回购|增持|出海|新质生产力|低空|商业航天|机器人|固态电池)")
    rx_ntc_boost = re.compile(hv["notice_title_boost_regex"])
    rx_ntc_tox = re.compile(hv["toxic_notice_veto_regex"])
    rx_ntc_buyback = re.compile(r"(回购|增持)")
    rx_ntc_ma = re.compile(r"(重组|收购|并购)")

    out_sparse: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    ir_keys = (
        "ir_cnt", "ir_hard_mass", "ir_hard_cert", "ir_hard_cap", "ir_hard_cont", "ir_hard_tot",
        "ir_evas_vague", "ir_evas_trial", "ir_evas_norev", "ir_evas_tot", "ir_neg_trig",
        "ir_brok_cnt", "ir_inst_hits", "ir_pol_hits", "ir_len_sum",
    )
    ir_acc: dict[str, dict[int, float]] = {k: defaultdict(float) for k in ir_keys}
    brok_bm: dict[int, int] = defaultdict(int)

    broker_names = ["中信证券", "中信建投", "中金公司", "华泰证券", "国泰君安", "海通证券", "广发证券", "招商证券", "兴业证券", "申万宏源", "长江证券", "天风证券", "东吴证券", "民生证券", "开源证券", "国盛证券", "国金证券", "浙商证券", "方正证券"]
    brok_id_map = {b: i for i, b in enumerate(broker_names)}

    conn = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    cur = conn.execute(
        "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa "
        "WHERE substr(pub_datetime_cst,1,10) <= ? AND fetch_status='DONE'",
        (cutoff,),
    )
    batch = cur.fetchmany(2500)
    while batch:
        pdts = np.array([r[1] or "" for r in batch], dtype=object)
        eod_arr = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00")
        for i, (c6, _pdt, title, ftxt) in enumerate(batch):
            ei = int(eod_arr[i])
            if ei >= T_ev:
                continue
            cj = c6_j.get(str(c6).zfill(6))
            if cj is None:
                continue
            pk = (ei << 16) | cj
            txt = f"{title or ''}\n{ftxt or ''}"
            ir_acc["ir_cnt"][pk] += 1.0
            ir_acc["ir_len_sum"][pk] += float(min(len(txt), 15000)) / 1000.0

            h_map = {}
            neg_added = 0.0
            for gid, wt, rx in hard_groups:
                sc = 0.0
                for m in rx.finditer(txt):
                    s0 = max(0, m.start() - lb_c)
                    e0 = min(len(txt), m.end() + la_c)
                    if neg_rx.search(txt[s0:e0]):
                        neg_added += 3.0
                    else:
                        sc += wt
                h_map[gid] = sc
            ir_acc["ir_hard_mass"][pk] += h_map["HARD_MASS_DELIVERY"]
            ir_acc["ir_hard_cert"][pk] += h_map["HARD_DESIGN_WIN_CERT"]
            ir_acc["ir_hard_cap"][pk] += h_map["HARD_FULL_CAP_EXPAND"]
            ir_acc["ir_hard_cont"][pk] += h_map["HARD_CONTRACT_ACCEPTANCE"]
            ir_acc["ir_hard_tot"][pk] += sum(h_map.values())
            ir_acc["ir_neg_trig"][pk] += neg_added

            e_map = {}
            for gid, pen, rx in evasion_groups:
                cnt_e = len(rx.findall(txt))
                e_map[gid] = float(cnt_e) * abs(pen)
            ir_acc["ir_evas_vague"][pk] += e_map["SOFT_VAGUE_INTEREST"]
            ir_acc["ir_evas_trial"][pk] += e_map["SOFT_EARLY_TRIAL"]
            ir_acc["ir_evas_norev"][pk] += e_map["SOFT_NO_REV_OR_DENIAL"]
            ir_acc["ir_evas_tot"][pk] += sum(e_map.values()) + neg_added

            b_hits = set(rx_broker.findall(txt))
            if b_hits:
                ir_acc["ir_brok_cnt"][pk] += float(len(b_hits))
                mask_b = 0
                for bnm in b_hits:
                    bid = brok_id_map.get(bnm)
                    if bid is not None:
                        mask_b |= (1 << bid)
                brok_bm[pk] |= mask_b
            ih = len(rx_inst.findall(txt[:2500]))
            if ih:
                ir_acc["ir_inst_hits"][pk] += float(ih)
            ph = len(rx_policy_theme.findall(txt))
            if ph:
                ir_acc["ir_pol_hits"][pk] += float(ph)
        batch = cur.fetchmany(2500)
    conn.close()

    for _k in ir_keys:
        out_sparse[_k] = _dict_to_sparse(ir_acc.pop(_k))
    del ir_acc
    gc.collect()

    # Stage 2: CNINFO Notices + RegTox (sparse packed dicts)
    ntc_keys = ("ntc_tot", "ntc_surv", "ntc_buyback", "ntc_ma", "ntc_boost", "ntc_tox", "reg_tox")
    ntc_acc: dict[str, dict[int, float]] = {k: defaultdict(float) for k in ntc_keys}

    conn_n = sqlite_ro(DATA_DIR / "cninfo_notices_5y_pit.db")
    cur_n = conn_n.execute(
        "SELECT sec_code, ann_type, pub_datetime_cst, title FROM notices WHERE substr(pub_datetime_cst,1,10) <= ?",
        (cutoff,),
    )
    nbatch = cur_n.fetchmany(40000)
    while nbatch:
        pdts = np.array([r[2] or "" for r in nbatch], dtype=object)
        eod_arr = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00")
        for i, (c6, atype, _pdt, title) in enumerate(nbatch):
            ei = int(eod_arr[i])
            if ei >= T_ev:
                continue
            cj = c6_j.get(str(c6).zfill(6))
            if cj is None:
                continue
            pk = (ei << 16) | cj
            ntc_acc["ntc_tot"][pk] += 1.0
            at = str(atype or "")
            ti = str(title or "")
            if at == "调研活动":
                ntc_acc["ntc_surv"][pk] += 1.0
            if rx_ntc_buyback.search(ti) and "减持" not in ti:
                ntc_acc["ntc_buyback"][pk] += 1.0
            if rx_ntc_ma.search(ti):
                ntc_acc["ntc_ma"][pk] += 1.0
            if rx_ntc_boost.search(ti):
                ntc_acc["ntc_boost"][pk] += 1.0
            if rx_ntc_tox.search(ti) or "减持" in at:
                ntc_acc["ntc_tox"][pk] += 1.0
        nbatch = cur_n.fetchmany(40000)
    conn_n.close()

    rtx = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet")
    rtx = rtx[rtx["pub_datetime_cst"].astype(str).str.slice(0, 10) <= cutoff].copy()
    rtx_eod = map_pub_dt_to_idx(rtx["pub_datetime_cst"].to_numpy(object), dates_ev, "15:00:00")
    for i, c6 in enumerate(rtx["sec_code"].astype(str)):
        ei = int(rtx_eod[i])
        cj = c6_j.get(c6.zfill(6))
        if ei < T_ev and cj is not None:
            ntc_acc["reg_tox"][(ei << 16) | cj] += 1.0
    del rtx, rtx_eod
    for _k in ntc_keys:
        out_sparse[_k] = _dict_to_sparse(ntc_acc.pop(_k))
    del ntc_acc
    gc.collect()

    # Stage 4: Distinct top brokers in [t-29..t] and [t-179..t-30]
    by_j: dict[int, list[tuple[int, int]]] = {}
    for pk, mk in brok_bm.items():
        if mk:
            by_j.setdefault(pk & 0xFFFF, []).append((pk >> 16, mk))
    del brok_bm
    d30_e, d30_c, d30_v = [], [], []
    db_e, db_c, db_v = [], [], []
    for jj, evs in by_j.items():
        evs.sort(key=lambda x: x[0])
        for t in range(int(evs[0][0]), T_ev):
            m30 = 0
            mb = 0
            for tt, mk in evs:
                if t - 29 <= tt <= t:
                    m30 |= mk
                elif t - 179 <= tt <= t - 30:
                    mb |= mk
                elif tt > t:
                    break
            if m30:
                d30_e.append(t); d30_c.append(jj); d30_v.append(float(m30.bit_count()))
            if mb:
                db_e.append(t); db_c.append(jj); db_v.append(float(mb.bit_count()))
    del by_j
    out_sparse["dist_brok_30"] = (np.array(d30_e, dtype=np.int16), np.array(d30_c, dtype=np.int16), np.array(d30_v, dtype=np.float32))
    out_sparse["dist_brok_base150"] = (np.array(db_e, dtype=np.int16), np.array(db_c, dtype=np.int16), np.array(db_v, dtype=np.float32))
    gc.collect()
    return out_sparse


def _scan_retail_community(ctx: dict, ds: DiskArrayStore) -> None:
    """
    Streaming scan of `xueqiu_posts`, `guba_posts`, and `community_posts` strictly <= cutoff,
    processing one DB table at a time and parking directly to `DiskArrayStore` (<250 MB RSS).
    """
    cutoff = ctx["cutoff"]
    dates_ev = ctx["dates_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]

    rx_pos = re.compile(r"(抄底|政策底|加仓|主线|龙头|业绩|大增|订单|突破|涨停|反转|起飞|看好|利好)")
    rx_neg = re.compile(r"(割肉|崩盘|跌停|暴雷|退市|套牢|清仓|绝望|垃圾|骗子|完蛋|腰斩|跑路)")

    conn = sqlite_ro(DATA_DIR / "xueqiu_guba_5y_pit.db")
    xq_cnt = np.zeros((T_ev, N), dtype=np.float32)
    xq_eng = np.zeros((T_ev, N), dtype=np.float32)
    xq_pos = np.zeros((T_ev, N), dtype=np.float32)
    xq_neg = np.zeros((T_ev, N), dtype=np.float32)
    cur_x = conn.execute(
        "SELECT symbol, created_time_str, text, reply_count, retweet_count, fav_count FROM xueqiu_posts "
        "WHERE created_time_str >= '2020-07-01' AND substr(created_time_str,1,10) <= ?",
        (cutoff,),
    )
    xb = cur_x.fetchmany(10000)
    while xb:
        pdts = np.array([r[1] or "" for r in xb], dtype=object)
        eod = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00")
        for i, (sym, _pdt, txt, rep, rtw, fav) in enumerate(xb):
            ei = int(eod[i])
            if ei >= T_ev:
                continue
            cj = c6_j.get(str(sym or "").strip().zfill(6))
            if cj is None:
                continue
            xq_cnt[ei, cj] += 1.0
            eng = 1.0 + np.log1p(max(0.0, float(rep or 0) + 2.0 * float(rtw or 0) + float(fav or 0)))
            xq_eng[ei, cj] += float(eng)
            s = str(txt or "")
            if rx_pos.search(s):
                xq_pos[ei, cj] += 1.0
            if rx_neg.search(s):
                xq_neg[ei, cj] += 1.0
        xb = cur_x.fetchmany(10000)
    ds.put("ret_xq_cnt", xq_cnt); ds.put("ret_xq_eng", xq_eng)
    ds.put("ret_xq_pos", xq_pos); ds.put("ret_xq_neg", xq_neg)
    del xq_cnt, xq_eng, xq_pos, xq_neg; gc.collect()

    gb_cnt = np.zeros((T_ev, N), dtype=np.float32)
    gb_read = np.zeros((T_ev, N), dtype=np.float32)
    gb_pos = np.zeros((T_ev, N), dtype=np.float32)
    gb_neg = np.zeros((T_ev, N), dtype=np.float32)
    cur_g = conn.execute(
        "SELECT sec_code, pub_time, title, read_cnt, comment_cnt FROM guba_posts "
        "WHERE pub_time >= '2020-07-01' AND substr(pub_time,1,10) <= ?",
        (cutoff,),
    )
    gb = cur_g.fetchmany(40000)
    while gb:
        pdts = np.array([r[1] or "" for r in gb], dtype=object)
        eod = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00")
        for i, (c6, _pdt, ti, rc, cc) in enumerate(gb):
            ei = int(eod[i])
            if ei >= T_ev:
                continue
            cj = c6_j.get(str(c6 or "").strip().zfill(6))
            if cj is None:
                continue
            gb_cnt[ei, cj] += 1.0
            gb_read[ei, cj] += float(1.0 + np.log1p(max(0.0, float(rc or 0) + 3.0 * float(cc or 0))))
            s = str(ti or "")
            if rx_pos.search(s):
                gb_pos[ei, cj] += 1.0
            if rx_neg.search(s):
                gb_neg[ei, cj] += 1.0
        gb = cur_g.fetchmany(40000)
    conn.close()
    ds.put("ret_gb_cnt", gb_cnt); ds.put("ret_gb_read", gb_read)
    ds.put("ret_gb_pos", gb_pos); ds.put("ret_gb_neg", gb_neg)
    del gb_cnt, gb_read, gb_pos, gb_neg; gc.collect()

    cm_cnt = np.zeros((T_ev, N), dtype=np.float32)
    conn_c = sqlite_ro(DATA_DIR / "astock_community_5y_pit.db")
    cur_c = conn_c.execute(
        "SELECT symbol, pub_datetime_cst FROM community_posts "
        "WHERE pub_datetime_cst >= '2020-07-01' AND substr(pub_datetime_cst,1,10) <= ?",
        (cutoff,),
    )
    cb = cur_c.fetchmany(20000)
    while cb:
        pdts = np.array([r[1] or "" for r in cb], dtype=object)
        eod = map_pub_dt_to_idx(pdts, dates_ev, "15:00:00")
        for i, (sym, _pdt) in enumerate(cb):
            ei = int(eod[i])
            if ei >= T_ev:
                continue
            cj = c6_j.get(str(sym or "").strip().zfill(6))
            if cj is not None:
                cm_cnt[ei, cj] += 1.0
        cb = cur_c.fetchmany(20000)
    conn_c.close()
    ds.put("ret_cm_cnt", cm_cnt)
    del cm_cnt; gc.collect()


def _build_5m_open_features(ctx: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stream strictly causal T-day 09:30..09:45 surge and 09:30..10:00 VWAP acceptance via PyArrow iter_batches (<150 MB RSS)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    cutoff = ctx["cutoff"]
    d_ev_i = ctx["d_ev_to_i"]
    c6_j = ctx["c6_to_j"]
    T_ev, N = ctx["T_ev"], ctx["N"]

    amt15_m = np.zeros((T_ev, N), dtype=np.float32)
    has15 = np.zeros((T_ev, N), dtype=bool)
    amt30_m = np.zeros((T_ev, N), dtype=np.float32)
    pv30_m = np.zeros((T_ev, N), dtype=np.float32)
    c10_m = np.full((T_ev, N), np.nan, dtype=np.float32)

    pf = pq.ParquetFile(DATA_DIR / "all_strategies_5m_complete_pit.parquet")
    for batch in pf.iter_batches(batch_size=120_000, columns=["c6", "date", "hhmm_int", "close", "amount"]):
        df = batch.to_pandas()
        df["ds"] = df["date"].astype(str).str.slice(0, 10)
        df = df[(df["ds"] <= cutoff) & (df["hhmm_int"] <= 1000)]
        if not len(df):
            continue
        di_a = df["ds"].map(d_ev_i).fillna(-1).to_numpy(np.int32)
        cj_a = df["c6"].astype(str).str.zfill(6).map(c6_j).fillna(-1).to_numpy(np.int32)
        ok = (di_a >= 0) & (cj_a >= 0)
        if not ok.any():
            continue
        di_ok = di_a[ok]
        cj_ok = cj_a[ok]
        hh = df["hhmm_int"].to_numpy(np.int32)[ok]
        amt_v = df["amount"].to_numpy(np.float32)[ok]
        cl_v = df["close"].to_numpy(np.float32)[ok]

        m15 = hh <= 945
        if m15.any():
            np.add.at(amt15_m, (di_ok[m15], cj_ok[m15]), amt_v[m15])
            has15[di_ok[m15], cj_ok[m15]] = True
        np.add.at(amt30_m, (di_ok, cj_ok), amt_v)
        np.add.at(pv30_m, (di_ok, cj_ok), (cl_v * np.float32(1e-4)) * amt_v)
        m10 = hh == 1000
        if m10.any():
            c10_m[di_ok[m10], cj_ok[m10]] = cl_v[m10]
    del pf
    pa.default_memory_pool().release_unused()

    amt15_out = np.where(has15, amt15_m, np.nan).astype(np.float32)
    del amt15_m, has15
    vw = (pv30_m * np.float32(1e4)) / np.maximum(amt30_m, np.float32(1.0))
    vwap_acc = np.where((vw > 0) & np.isfinite(c10_m), c10_m / vw - np.float32(1.0), np.nan).astype(np.float32)
    del amt30_m, pv30_m, c10_m, vw

    base15 = lag_mat(rolling_mean(amt15_out, 20, min_p=3), 1)
    surge15 = np.where(np.isfinite(amt15_out) & np.isfinite(base15) & (base15 > 0), amt15_out / base15, np.nan).astype(np.float32)
    avail5m = np.isfinite(amt15_out) | np.isfinite(vwap_acc)
    del amt15_out, base15
    gc.collect()
    return surge15, vwap_acc, avail5m


def generate_domain3_4_5(ctx: dict, collector: FactorCollector) -> None:
    """Build Domain 3 (105 hypotheses), Domain 4 (60 IR Q&A), Domain 5 (60 Xueqiu/Guba Crowd) under <1.6 GB RSS."""
    t0 = time.time()
    cutoff = ctx["cutoff"]
    dates_all, dates_ev = ctx["dates_all"], ctx["dates_ev"]
    i16, T_all, T_ev, N = ctx["i16"], ctx["T_all"], ctx["T_ev"], ctx["N"]
    c6_j = ctx["c6_to_j"]

    ds = DiskArrayStore(base_dir=W2B_DIR, max_ram_items=2)
    try:
        fl = compute_trad_and_flags(ctx, need_zt=False)
        trad_e, listed_e = fl["trad_e"], fl["listed_e"]
        is_20_e = fl["is_20_e"].astype(np.float32)
        ac_ff, ht_all = fl["ac_ff"], fl["ht_all"]
        del fl
        ac_e = ac_ff[i16:]
        ds.put("ac_e", ac_e)

        hi60 = rolling_max(ac_ff, 60, min_p=15)[i16:]
        ds.put("dd60_e", (ac_e / np.maximum(hi60, 1e-6) - 1.0).astype(np.float32))
        del hi60
        hi250 = rolling_max(ac_ff, 250, min_p=30)[i16:]
        ds.put("dd250_e", (ac_e / np.maximum(hi250, 1e-6) - 1.0).astype(np.float32))
        del hi250
        ds.put("ma5_e", rolling_mean(ac_ff, 5, min_p=3)[i16:])
        ds.put("ma10_e", rolling_mean(ac_ff, 10, min_p=5)[i16:])
        ds.put("ma60_e", rolling_mean(ac_ff, 60, min_p=20)[i16:])

        ds.put("prev_c_e", lag_mat(ac_ff, 1)[i16:])
        lag3 = lag_mat(ac_ff, 3)[i16:]
        ds.put("r3_e", np.where(lag3 > 0, ac_e / np.maximum(lag3, 1e-6) - 1.0, np.nan).astype(np.float32))
        del lag3
        lag250 = lag_mat(ac_ff, 250)[i16:]
        lag60 = lag_mat(ac_ff, 60)[i16:]
        ds.put("r190_60", np.where(lag250 > 0, lag60 / np.maximum(lag250, 1e-6) - 1.0, np.nan).astype(np.float32))
        del lag250, lag60
        lag40 = lag_mat(ac_ff, 40)
        r40_tmp = np.where(lag40 > 0, ac_ff / np.maximum(lag40, 1e-6) - 1.0, np.nan).astype(np.float32)
        del lag40
        ds.put("rk_mr40", cs_rank_pct(rolling_max(lag_mat(r40_tmp, 15), 235, min_p=30)[i16:], trad_e))
        del r40_tmp

        diff1 = ac_ff - lag_mat(ac_ff, 1)
        gain14 = rolling_mean(np.maximum(diff1, 0.0), 14, min_p=7)[i16:]
        loss14 = rolling_mean(np.maximum(-diff1, 0.0), 14, min_p=7)[i16:]
        ds.put("rsi14_e", (100.0 - 100.0 / (1.0 + gain14 / np.maximum(loss14, 1e-6))).astype(np.float32))
        del diff1, gain14, loss14, ac_ff, ac_e
        gc.collect()

        amt = load_raw_slice(ctx, "amount")
        amt_e = amt[i16:]
        ds.put("amt_e", amt_e)
        vol = load_raw_slice(ctx, "volume")
        ds.put("vwap120", (rolling_sum(np.where(ht_all, amt, 0.0).astype(np.float32), 120, min_p=20) / np.maximum(rolling_sum(np.where(ht_all, vol, 0.0).astype(np.float32), 120, min_p=20), 1.0))[i16:])
        del vol

        amt_tr = np.where(ht_all & (amt > 0), amt, np.nan).astype(np.float32)
        ds.put("amt20_pre_e", lag_mat(rolling_mean(amt_tr, 20, min_p=10), 1)[i16:])
        ds.put("amt20_e", rolling_mean(amt_tr, 20, min_p=10)[i16:])
        amt_med20_pre = lag_mat(rolling_median(amt_tr, 20, min_p=10), 1)[i16:]
        ds.put("rk_spk", cs_rank_pct(amt_e / np.maximum(amt_med20_pre, 1e5), trad_e))
        ds.put("amt_med20_pre", amt_med20_pre)
        del amt_tr, amt_e, amt_med20_pre

        r1 = load_raw_slice(ctx, "ret_1d")
        r1_e = r1[i16:]
        ds.put("r1_e", r1_e)
        ds.put("rk_r1", cs_rank_pct(r1_e, trad_e))
        dn_amt = np.where(ht_all & (r1 < 0), amt, np.nan).astype(np.float32)
        del ht_all, amt, r1, r1_e
        ds.put("dn10", rolling_mean(dn_amt, 10, min_p=2)[i16:])
        ds.put("dn50_pre", lag_mat(rolling_mean(dn_amt, 50, min_p=5), 11)[i16:])
        del dn_amt
        gc.collect()

        for _fnm in ("adj_open", "adj_high", "adj_low", "ret_5d", "ret_20d", "turn", "float_mv_yi", "total_mv_yi", "peTTM_pit", "pbMRQ", "buyable_T1"):
            ds.put(_fnm, load_raw_slice(ctx, _fnm, eval_only=True))
        sw1_e, sw2_e, sw3_e, vocab = build_sw123_pit(ctx)
        ds.put("rk_in_sw2", within_sw_rank_pct(ds["r1_e"], sw2_e, trad_e, vocab["unk2"], min_peers=3))

        import pyarrow as pa
        import pyarrow.parquet as pq
        need_pw = {
            "date", "ew_cc_ret", "br_margin_chg20d_pct", "dt_cnt", "dt_cnt_5d_max",
            "pct_new_low_250d", "pct_above_ma20", "broken_rate", "mkt_amt_ratio20",
            "zt_cnt", "etf510300_amt_spike", "if0_basis_pct", "t1_flow_yi", "t2_flow_yi",
            "chinext_ret5d", "csi300_ret5d", "large10_minus_micro30_ret_20d",
            "nt_tapering_stop", "etf_max_spike", "if0_spike", "br_erp_csi300_pct_pct5y",
            "csi300_cc_ret", "pos_cluster_causal_10d", "me_t_rescue_weight_5d",
            "me_t_hl_pboc_sfisf_20d", "me_t_hl_fiscal_inject_20d", "llm_hl_MARGIN_BROKERAGE_10d",
            "v3_score_live", "v3_eod_jump_1d", "etf_csi500_flow_yi", "etf_csi1000_flow_yi",
            "etf_csi300_flow_yi", "p2_equity_upgrade_20d", "p2_surprise_pos_20d",
            "wp_ipo_raised_yi", "me_t_hl_ipo_pause_20d", "wp_eq_supply_pct_mcap",
            "me_t_is_rescue_1d", "me_t_is_hard_rescue_1d", "me_t_is_rescue_5d",
            "llm_hl_REDUCTION_RULE_1d", "me_t_is_hard_rescue_5d", "llm_ns_broker_fintech_10d",
            "llm_ns_semi_ai_tech_10d", "llm_ns_soe_div_bank_10d", "llm_ns_ma_restruct_10d",
            "p3_green_active_60d", "p3_red_active_60d", "llm_hl_TECH_BOARD_REFORM_10d",
            "llm_hl_DIVIDEND_BUYBACK_10d", "llm_hl_MA_REFORM_20d", "ew_dd60", "csi300_dd60",
            "llm_hl_FISCAL_CAPITAL_INJECT_10d", "llm_hl_QUANT_SHORT_RULE_20d", "etf22_wflow_5d",
            "br_pit_northbound_net_buy_yi", "fn_data_avail", "fn_ov_policy_pulse_z20",
            "fn_t_nt_entity_z20", "fn_ov_nt_entity_z20", "fn_t_crackdown_z20",
            "notices_sev_abn_5d", "mp_usdcny_chg20d", "bench_dd_60d", "days_since_hard_rescue",
            "llm_hl_TECH_BOARD_REFORM_20d", "up_ratio_ma5", "me_t_nsec_micro_neg_5d",
            "four_gate_cnt", "v3_max_both",
        }
        pb_c = [c for c in pq.ParquetFile(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet").schema_arrow.names if c in need_pw]
        pb = pd.read_parquet(W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=pb_c)
        w1b_c = [c for c in pq.ParquetFile(W1B_DIR / "w1b_daily_pit_panel_2016_2026.parquet").schema_arrow.names if c in need_pw and c not in pb.columns]
        pan = pd.DataFrame({"date": dates_ev}).merge(pb[pb["date"] <= cutoff], on="date", how="left")
        if w1b_c:
            w1b = pd.read_parquet(W1B_DIR / "w1b_daily_pit_panel_2016_2026.parquet", columns=["date"] + w1b_c)
            pan = pan.merge(w1b[w1b["date"] <= cutoff], on="date", how="left")
            del w1b
        del pb
        pa.default_memory_pool().release_unused()

        def col1d(name: str, default: float = 0.0) -> np.ndarray:
            return pan[name].fillna(default).to_numpy(np.float32)[:, None] if name in pan.columns else np.full((T_ev, 1), default, dtype=np.float32)

        r_c3_vec = np.concatenate([np.zeros(i16, dtype=np.float32), col1d("csi300_cc_ret")[:, 0]])
        ds.put("beta120_e", compute_beta120_eval(ctx, r_c3_vec))
        del r_c3_vec
        ds._lru.clear()
        gc.collect()
        check_mem("w2b_part2_after_price")

        sw1_n, sw2_n, sw3_n = vocab["sw1"], vocab["sw2"], vocab["sw3"]
        i21_ev = int(np.searchsorted(dates_ev, "2021-01-25"))
        def _m(arr: np.ndarray) -> np.ndarray:
            return np.where(trad_e, arr, np.nan).astype(np.float32)
        def _add_h(fid: str, name: str, mat: np.ndarray, desc: str, gr: str = "continuous", es: str = "10y_full") -> None:
            res = _m(mat)
            if es == "2021_plus_only":
                res[:i21_ev] = np.nan
            collector.add(f"h_{fid}_{name}", "D3_Research_105_Hypotheses", res, desc, gr, es, hyp_id=fid)

        is_brk_fin = _sw_mask(sw2_n, sw2_e, {"证券Ⅱ", "多元金融"}) | _sw_mask(sw3_n, sw3_e, {"金融信息服务", "证券Ⅲ", "其他多元金融"})
        is_semi_ai = _sw_mask(sw2_n, sw2_e, {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "电子化学品Ⅱ"})
        is_hardtech = _sw_mask(sw2_n, sw2_e, {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ", "军工电子Ⅱ", "航天装备Ⅱ", "自动化设备"})
        is_soe_bank = _sw_mask(sw2_n, sw2_e, {"国有大型银行Ⅱ", "股份制银行Ⅱ", "城商行Ⅱ", "农商行Ⅱ", "保险Ⅱ"}) | _sw_mask(sw1_n, sw1_e, {"公用事业", "煤炭", "石油石化", "交通运输"})
        is_tech_mfg = is_hardtech | _sw_mask(sw2_n, sw2_e, {"电池", "光伏设备", "风电设备", "电网设备", "专用设备", "通用设备", "汽车零部件"})

        surge15_5m, vwap_acc_5m, avail5m = _build_5m_open_features(ctx)
        ds.put("surge15_5m", surge15_5m); ds.put("vwap_acc_5m", vwap_acc_5m)
        del surge15_5m, vwap_acc_5m, avail5m; gc.collect()
        gap_t0 = (ds["adj_open"] / np.maximum(ds["prev_c_e"], 1e-6) - 1.0).astype(np.float32)
        ds.put("gap_t0", gap_t0)
        turn_ma20_pre = lag_mat(rolling_mean(ds["turn"], 20, min_p=5), 1)
        ds.put("turn_ma20_pre", turn_ma20_pre); del turn_ma20_pre
        turn_pre5 = lag_mat(rolling_mean(ds["turn"], 5, min_p=2), 1)
        _add_h("S1_D4_06", "Pre_Event_Turnover_Compression_Pct", rolling_rank_pct(turn_pre5, 250, min_p=40), "Hyp S1_D4_06")
        del turn_pre5; gc.collect()

        pe_pos = np.where(np.isfinite(ds["peTTM_pit"]) & (ds["peTTM_pit"] > 0), ds["peTTM_pit"], np.nan).astype(np.float32)
        _add_h("S1_D8_02", "PE_TTM_PIT_Historical_Discount", np.float32(1.0) - rolling_rank_pct(pe_pos, 750, min_p=60), "Hyp S1_D8_02")
        del pe_pos; ds.pop("peTTM_pit", None); gc.collect()

        _add_h("S1_D3_01", "Prev_Cycle_True_Flagship_Drawdown_60d", (-ds["dd60_e"]) * (cs_rank_pct(ds["amt20_e"], trad_e) >= 0.85).astype(np.float32), "Hyp S1_D3_01")
        r190 = ds["r190_60"]
        r190_mu = np.nanmean(np.where(trad_e, r190, np.float32(np.nan)), axis=1, keepdims=True, dtype=np.float64).astype(np.float32)
        _add_h("S1_D3_03", "Prior_Cycle_Sector_Leader_Relative_Alpha", r190 - r190_mu, "Hyp S1_D3_03")
        del r190, r190_mu; ds.pop("r190_60", None)
        _add_h("S1_D3_05", "Oversold_RSI_14_Cross_Section_Rank", 1.0 - cs_rank_pct(ds["rsi14_e"], trad_e & (ds["amt20_e"] >= 1e8)), "Hyp S1_D3_05")
        ds.pop("rsi14_e", None)
        _add_h("S1_D3_06", "MA60_Negative_Deviation_Mean_Reversion", -(ds["ac_e"] / np.maximum(ds["ma60_e"], 1e-6) - 1.0), "Hyp S1_D3_06")
        ds.pop("ma60_e", None)
        zt_sp = _scan_zt_tape(ctx)
        def _mat_zt(key: str) -> np.ndarray:
            ei, cj, val = zt_sp[key]
            m = np.zeros((T_ev, N), dtype=np.float32)
            m[ei, cj] = val
            return m

        _add_h("S1_D3_07", "Beta_Amplified_Oversold_Score", ds["beta120_e"] * np.maximum(0.0, -ds["ret_20d"]), "Hyp S1_D3_07")
        zt_100_pre = lag_mat(rolling_sum(_mat_zt("zt_hit"), 100, min_p=1), 20); zt_100_pre[:i21_ev] = np.nan
        _add_h("S1_D3_08", "Prior_Wave_ZT_Gene_Count_120d", zt_100_pre, "Hyp S1_D3_08", es="2021_plus_only")
        del zt_100_pre
        _add_h("S1_D3_09", "Intraday_Bottom_Reversal_Shadow_Strength", ((ds["ac_e"] - ds["adj_low"]) / np.maximum(ds["adj_high"] - ds["adj_low"], 1e-4)) * (ds["r1_e"] > -0.02), "Hyp S1_D3_09")
        _add_h("S1_D3_10", "Relative_Resilience_Final_Flush_Day", ds["r1_e"] - col1d("ew_cc_ret"), "Hyp S1_D3_10")

        _add_h("S1_D4_01", "Downside_Volume_Exhaustion_Ratio", ds["dn10"] / np.maximum(ds["dn50_pre"], 1e5), "Hyp S1_D4_01")
        ds.pop("dn10", None); ds.pop("dn50_pre", None)
        _add_h("S1_D4_02", "Overhead_Supply_Trapped_Distance", np.clip(ds["vwap120"] / np.maximum(ds["ac_e"], 1e-6) - 1.0, -0.8, 2.0), "Hyp S1_D4_02")
        _add_h("S1_D4_04", "Market_Margin_Crash_Veto_Gate", np.broadcast_to((col1d("br_margin_chg20d_pct") < -0.08).astype(np.float32), (T_ev, N)), "Hyp S1_D4_04", "regime")
        _add_h("S1_D4_05", "Limit_Down_Flush_Convergence_Ratio", np.broadcast_to((col1d("dt_cnt") / np.maximum(col1d("dt_cnt_5d_max", 1.0), 1.0)) * (col1d("dt_cnt_5d_max") >= 30.0), (T_ev, N)), "Hyp S1_D4_05", "regime")
        _add_h("S1_D4_08", "Low_Price_Distress_Breadth_Clearing", np.broadcast_to(((col1d("pct_new_low_250d") >= 0.15) & (col1d("pct_above_ma20", 1.0) <= 0.20)).astype(np.float32), (T_ev, N)), "Hyp S1_D4_08", "regime")
        _add_h("S1_D4_09", "High_Volume_Capitulation_Flush_Flag", ((ds["turn"] >= 2.0 * np.maximum(ds["turn_ma20_pre"], 1e-4)) & (ds["r1_e"] <= -0.05)).astype(np.float32), "Hyp S1_D4_09", "binary")
        _add_h("S1_D4_10", "Broken_Limit_Up_Failure_Rate_Market", np.broadcast_to(col1d("broken_rate"), (T_ev, N)), "Hyp S1_D4_10", "regime")

        _add_h("S1_D6_01", "Market_Turnover_Explosion_20d_Ratio", np.broadcast_to(col1d("mkt_amt_ratio20", 1.0), (T_ev, N)), "Hyp S1_D6_01", "regime")
        _add_h("S1_D6_02", "Stock_First_Burst_Volume_Ratio", ds["amt_e"] / np.maximum(ds["amt_med20_pre"], 1e5), "Hyp S1_D6_02")
        ds.pop("amt_med20_pre", None)
        _add_h("S1_D6_03", "Opening_15m_Auction_Volume_Surge", ds["surge15_5m"], "Hyp S1_D6_03 (T 09:30-09:45 vs 20d)", es="2021_plus_only")
        ds.pop("surge15_5m", None)
        _add_h("S1_D6_04", "Over_Gapped_Chasing_Killer", (gap_t0 >= 0.035).astype(np.float32), "Hyp S1_D6_04 (T gap >= 3.5%)", "binary")
        _add_h("S1_D6_05", "Sweet_Spot_Auction_Gap_Window", ((gap_t0 >= -0.015) & (gap_t0 <= 0.022)).astype(np.float32), "Hyp S1_D6_05 (T gap sweet spot)", "binary")
        zt_ec_e = _mat_zt("zt_early_clean"); zt_ec_e[:i21_ev] = np.nan
        _add_h("S1_D6_06", "Early_Seal_Strength_ZT_Micro_Tape", zt_ec_e, "Hyp S1_D6_06", "binary", es="2021_plus_only")
        del zt_ec_e, zt_sp
        _add_h("S1_D6_07", "Intraday_5m_VWAP_Acceptance_Trend", ds["vwap_acc_5m"], "Hyp S1_D6_07 (T 09:30-10:00)", es="2021_plus_only")
        ds.pop("vwap_acc_5m", None)
        _add_h("S1_D6_08", "Day1_Close_Strength_In_Range", (ds["ac_e"] - ds["adj_low"]) / np.maximum(ds["adj_high"] - ds["adj_low"], 1e-4), "Hyp S1_D6_08")
        amt_rat_pre = ds["amt_e"] / np.maximum(ds["amt20_pre_e"], 1e5)
        _add_h("S1_D6_09", "Volume_Follow_Through_Day2_Persistence", ((amt_rat_pre >= 1.30) & (lag_mat(amt_rat_pre, 1) >= 1.30)).astype(np.float32), "Hyp S1_D6_09", "binary")
        del amt_rat_pre; ds.pop("amt20_pre_e", None); ds.pop("amt_e", None)
        _add_h("S1_D6_10", "Long_Upper_Shadow_Distribution_Trap", (((ds["adj_high"] - np.maximum(ds["adj_open"], ds["ac_e"])) / np.maximum(ds["prev_c_e"], 1e-6) >= 0.04) & (ds["turn"] >= 2.5 * np.maximum(ds["turn_ma20_pre"], 1e-4))).astype(np.float32), "Hyp S1_D6_10", "binary")
        ds.pop("turn_ma20_pre", None); ds.pop("turn", None); ds.pop("adj_open", None); ds.pop("adj_high", None); ds.pop("adj_low", None); ds.pop("prev_c_e", None)

        _add_h("S1_D7_01", "20cm_Board_Overflow_Elasticity_Indicator", is_20_e * ((col1d("zt_cnt") >= 80.0).astype(np.float32)), "Hyp S1_D7_01")
        _add_h("S1_D7_02", "20cm_Day3_Washout_Dip_Buy_Window", is_20_e * ((ds["r1_e"] <= -0.02) & (ds["r3_e"] >= 0.04) & (col1d("mkt_amt_ratio20", 1.0) >= 1.30)).astype(np.float32), "Hyp S1_D7_02")
        ds.pop("r3_e", None)
        _add_h("S1_D7_03", "10cm_First_Wave_Broker_Lockout_Beta", (np.float32(1.0) - is_20_e) * is_brk_fin * (gap_t0 < 0.025).astype(np.float32), "Hyp S1_D7_03")
        _add_h("S1_D7_04", "ETF_510300_Spike_vs_IF0_Futures_Basis", np.broadcast_to((col1d("etf510300_amt_spike", 1.0) >= 1.8).astype(np.float32) * (-col1d("if0_basis_pct")), (T_ev, N)), "Hyp S1_D7_04", "regime")
        _add_h("S1_D7_05", "Huijin_T1_vs_T2_Broad_Sync_Confirmation", np.broadcast_to(((col1d("t1_flow_yi") >= 50.0) & (col1d("t2_flow_yi") >= 25.0)).astype(np.float32), (T_ev, N)), "Hyp S1_D7_05", "regime")
        _add_h("S1_D7_06", "ChiNext_STAR50_vs_CSI300_RS_Inflection", (col1d("chinext_ret5d") - col1d("csi300_ret5d")) * is_20_e, "Hyp S1_D7_06")
        _add_h("S1_D7_07", "One_Word_Limit_Up_Unbuyable_Filter", (~ds["buyable_T1"]).astype(np.float32), "Hyp S1_D7_07", "binary")
        ds.pop("buyable_T1", None)
        _add_h("S1_D7_08", "Large10_vs_Micro30_Spread_Rotation", col1d("large10_minus_micro30_ret_20d") * cs_rank_pct(ds["float_mv_yi"], trad_e), "Hyp S1_D7_08")
        _add_h("S1_D7_09", "ETF_Tapering_Stop_Exit_Trigger", np.broadcast_to(col1d("nt_tapering_stop"), (T_ev, N)), "Hyp S1_D7_09", "regime")
        _add_h("S1_D7_10", "IF0_Futures_Spike_Hedging_Drag_Penalty", np.broadcast_to(((col1d("etf_max_spike", 1.0) >= 1.8) & (col1d("if0_spike", 1.0) >= 1.5)).astype(np.float32), (T_ev, N)), "Hyp S1_D7_10", "regime")

        _add_h("S1_D8_01", "CSI300_ERP_Historical_Extreme_Floor", np.broadcast_to(col1d("br_erp_csi300_pct_pct5y", 0.5), (T_ev, N)), "Hyp S1_D8_01", "regime")

        ds.put("rk_dd60", cs_rank_pct(-ds["dd60_e"], trad_e))
        ds._lru.clear()
        gc.collect()
        check_mem("w2b_part2_after_price_hyps")

        # Now run heavy IR Q&A + CNINFO Notices scan with all dense price matrices safely parked on disk!
        txt_sp = _scan_ir_and_notices(ctx)
        def _mat_txt(key: str) -> np.ndarray:
            ei, cj, val = txt_sp[key]
            m = np.zeros((T_ev, N), dtype=np.float32)
            m[ei, cj] = val
            return m
        check_mem("w2b_part2_after_ir_scan")

        # Load PIT tables 1 column at a time into DiskArrayStore so D3 stays <1.8 GB peak RSS
        for _fn_c in ("WEIGHTAVG_ROE",):
            fn_d = stream_pit_parquet(ctx, DATA_DIR / "a_fundamentals_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", [_fn_c], max_stale=240)
            ds.put("fn_roe", fn_d.pop(_fn_c)); del fn_d; gc.collect()

        for _st_c in (
            "TOTAL_ASSETS", "TOTAL_LIABILITIES", "TOTAL_PARENT_EQUITY", "MONETARYFUNDS",
            "GOODWILL", "PARENT_NETPROFIT", "gross_margin", "contract_liab_yoy",
            "rd_to_rev", "ocf_to_ni", "rev_yoy",
        ):
            st_d = stream_pit_parquet(ctx, DATA_DIR / "a_three_statements_pit_2015_2026.parquet", "code", "NOTICE_DATE", [_st_c], max_stale=240)
            ds.put(f"st_{_st_c}", st_d.pop(_st_c)); del st_d; gc.collect()

        def _pa_extra(df_in: pd.DataFrame) -> pd.DataFrame:
            df_in = df_in.copy()
            df_in["pa_sign"] = np.where(df_in["PREDICT_TYPE"].isin(["预增", "略增", "扭亏", "续盈"]), 1.0, np.where(df_in["PREDICT_TYPE"].isin(["预减", "首亏", "续亏", "略减"]), -1.0, 0.0))
            return df_in
        pa_d = stream_pit_parquet(ctx, DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet", "SECURITY_CODE", "NOTICE_DATE", ["pa_sign"], max_stale=90, extra_fn=_pa_extra, raw_cols=["PREDICT_TYPE"])
        ds.put("pa_sign", pa_d.pop("pa_sign")); del pa_d; gc.collect()

        for _fh_c in ("fund_cnt", "hold_pct_float", "fund_cnt_qoq", "hold_pct_float_qoq", "new_inst_entry"):
            fh_d = stream_pit_parquet(ctx, DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet", "code", "pit_avail_date", [_fh_c], max_stale=220)
            ds.put(f"fh_{_fh_c}", fh_d.pop(_fh_c)); del fh_d; gc.collect()

        for _mg_c in ("rzye", "rzjme", "rqye"):
            mg_d = stream_pit_parquet(ctx, DATA_DIR / "a_margin_pit_2015_2026.parquet", "code", "pit_avail_date", [_mg_c], max_stale=15)
            ds.put(f"mg_{_mg_c}", mg_d.pop(_mg_c)); del mg_d; gc.collect()

        pm = pd.read_parquet(V3_PM_DIR / "top50_pm_quarterly_consensus_2016_2026.parquet", columns=["pool_type", "pit_avail_date", "stock_code", "n_top_pm_hold"])
        pm = pm[(pm["pool_type"] == "prev_year_top50_pit") & (pm["pit_avail_date"].astype(str).str.slice(0, 10) <= cutoff)].copy()
        pm["c6"] = pm["stock_code"].astype(str).str.zfill(6)
        pm["ntc"] = pm["pit_avail_date"].astype(str).str.slice(0, 10)
        pm["cj"] = pm["c6"].map(c6_j).fillna(-1).astype(np.int32)
        pm = pm[pm["cj"] >= 0].copy()
        pm["ai"] = np.searchsorted(dates_all, pm["ntc"].to_numpy("<U10"), side="right").astype(np.int32)
        pm = pm[pm["ai"] < T_all].sort_values(["cj", "ai", "ntc"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)
        pm_m = np.full((T_all, N), np.nan, dtype=np.float32)
        c_a, a_a, vs_a = pm["cj"].to_numpy(np.int32), pm["ai"].to_numpy(np.int32), pd.to_numeric(pm["n_top_pm_hold"], errors="coerce").to_numpy(np.float32)
        for j, ai, v in zip(c_a.tolist(), a_a.tolist(), vs_a.tolist()):
            if np.isfinite(v):
                pm_m[ai : min(T_all, ai + 140), j] = v
        ds.put("pm_hold", pm_m[i16:].copy())
        del pm, pm_m; gc.collect()

        an_sw2 = np.full((T_ev, N), np.nan, dtype=np.float32)
        conn_an = sqlite_ro(DATA_DIR / "astock_news_5y_pit.db")
        cur_an = conn_an.execute("SELECT avail_trade_date, title, content FROM news_pit WHERE avail_trade_date <= ?", (cutoff,))
        rx_an_pol = re.compile(r"(政策|央行|证监会|降准|降息|平准|算力|半导体|AI|并购|回购|国产替代)")
        sw2_kws = [(idx, re.compile(re.escape(nm.rstrip("ⅡⅢ")) + r"|半导体|算力|券商|新能源|医药")) for idx, nm in enumerate(sw2_n) if nm != "未知"]
        cnt_sw2_an = np.zeros((T_ev, len(sw2_n)), dtype=np.float32)
        d_ev_i = ctx["d_ev_to_i"]
        min_an_dt = "9999-99-99"
        has_an = False
        an_b = cur_an.fetchmany(2500)
        while an_b:
            for d_str, ti_s, ct_s in an_b:
                ds_10 = str(d_str)[:10]
                if ds_10 < min_an_dt:
                    min_an_dt = ds_10
                ei = d_ev_i.get(ds_10)
                if ei is None:
                    continue
                has_an = True
                tx = f"{ti_s or ''} {(ct_s or '')[:300]}"
                if not rx_an_pol.search(tx):
                    continue
                for wid, rxw in sw2_kws:
                    if rxw.search(tx):
                        cnt_sw2_an[ei, wid] += 1.0
            an_b = cur_an.fetchmany(2500)
        conn_an.close()
        if has_an:
            i_an0 = int(np.searchsorted(dates_ev, min_an_dt, side="left"))
            an_roll6 = rolling_sum(cnt_sw2_an, 6, min_p=1)
            sw2_c = np.clip(sw2_e, 0, len(sw2_n) - 1)
            rows_t = np.arange(T_ev)[:, None]
            mapped_an = an_roll6[rows_t, sw2_c]
            an_sw2[i_an0:] = mapped_an[i_an0:]
            del an_roll6, mapped_an, sw2_c
        del cnt_sw2_an
        ds.put("an_sw2", an_sw2); del an_sw2; gc.collect()
        ds._lru.clear()

        # D1 (10 hypotheses)
        cl10_1d = col1d("pos_cluster_causal_10d")
        rwt5_1d = col1d("me_t_rescue_weight_5d")
        _add_h("S1_D1_01", "Causal_Policy_Rescue_Cluster_10d", np.broadcast_to(cl10_1d, (T_ev, N)), "Hyp S1_D1_01", "regime")
        _add_h("S1_D1_02", "Authority_Verb_Weighted_Rescue_Score_5d", np.broadcast_to(rwt5_1d, (T_ev, N)), "Hyp S1_D1_02", "regime")
        _add_h("S1_D1_03", "PBOC_Hard_Liquidity_Tool_Active_20d", np.broadcast_to(((col1d("me_t_hl_pboc_sfisf_20d") + col1d("me_t_hl_fiscal_inject_20d")) >= 1).astype(np.float32), (T_ev, N)), "Hyp S1_D1_03", "regime")
        _add_h("S1_D1_04", "Margin_Brokerage_Easing_Pulse_10d", np.broadcast_to(col1d("llm_hl_MARGIN_BROKERAGE_10d"), (T_ev, N)), "Hyp S1_D1_04", "regime")
        _add_h("S1_D1_05", "National_Team_V3_Live_Score_Regime", np.broadcast_to(((col1d("v3_score_live") >= 60) & (col1d("v3_eod_jump_1d") >= 15)).astype(np.float32), (T_ev, N)), "Hyp S1_D1_05", "regime")
        _add_h("S1_D1_06", "National_Team_SmallCap_Expansion_Signal", np.broadcast_to(pd.Series((col1d("etf_csi500_flow_yi") + col1d("etf_csi1000_flow_yi") - col1d("etf_csi300_flow_yi"))[:, 0]).rolling(5, min_periods=1).sum().to_numpy(np.float32)[:, None], (T_ev, N)), "Hyp S1_D1_06", "regime")
        _add_h("S1_D1_07", "Top_Meeting_Equity_Stance_Upgrade_20d", np.broadcast_to(col1d("p2_equity_upgrade_20d") + col1d("p2_surprise_pos_20d"), (T_ev, N)), "Hyp S1_D1_07", "regime")
        _add_h("S1_D1_08", "IPO_Supply_Valve_Shut_Waterpool", np.broadcast_to((((col1d("wp_ipo_raised_yi", 99.0) <= 40.0) | (col1d("me_t_hl_ipo_pause_20d") >= 1.0)) & (col1d("wp_eq_supply_pct_mcap", 1.0) <= 0.25)).astype(np.float32), (T_ev, N)), "Hyp S1_D1_08", "regime")
        _add_h("S1_D1_09", "Verbal_Only_Slogan_Trap_Flag", np.broadcast_to(((col1d("me_t_is_rescue_1d") >= 1) & (col1d("me_t_is_hard_rescue_1d") == 0) & (col1d("me_t_is_rescue_5d") == 1)).astype(np.float32), (T_ev, N)), "Hyp S1_D1_09", "regime")
        _add_h("S1_D1_10", "Reduction_Crackdown_Only_False_Bottom_Flag", np.broadcast_to(((col1d("llm_hl_REDUCTION_RULE_1d") >= 1) & (col1d("me_t_is_hard_rescue_5d") == 0) & (col1d("v3_score_live") < 50)).astype(np.float32), (T_ev, N)), "Hyp S1_D1_10", "regime")

        # D2 (10 hypotheses)
        ns_match_s2 = (
            ((col1d("llm_ns_broker_fintech_10d") > 0) & is_brk_fin)
            | ((col1d("llm_ns_semi_ai_tech_10d") > 0) & is_semi_ai)
            | ((col1d("llm_ns_soe_div_bank_10d") > 0) & is_soe_bank)
            | ((col1d("llm_ns_ma_restruct_10d") > 0) & is_tech_mfg)
        )
        _add_h("S1_D2_01", "Named_Sector_Direct_SW_Match_Score", ns_match_s2.astype(np.float32), "Hyp S1_D2_01", "binary")
        del ns_match_s2
        _add_h("S1_D2_02", "Pillar3_Ministry_Green_Light_60d", col1d("p3_green_active_60d") * is_tech_mfg, "Hyp S1_D2_02")
        _add_h("S1_D2_03", "Pillar3_Red_Crackdown_Exclusion", ((col1d("p3_red_active_60d") > 0) & (ds["total_mv_yi"] < 30.0)).astype(np.float32), "Hyp S1_D2_03", "binary")
        _add_h("S1_D2_04", "Tech_Board_Reform_Elasticity_Router", col1d("llm_hl_TECH_BOARD_REFORM_10d") * is_semi_ai, "Hyp S1_D2_04")
        _add_h("S1_D2_05", "Broker_Fintech_Lever_Intensity", (col1d("llm_hl_MARGIN_BROKERAGE_10d") + col1d("llm_ns_broker_fintech_10d")) * is_brk_fin, "Hyp S1_D2_05")
        debt_r = np.nan_to_num(ds["st_TOTAL_LIABILITIES"] / np.maximum(ds["st_TOTAL_ASSETS"], 1.0), nan=0.5).astype(np.float32)
        ds.put("debt_r", debt_r); del debt_r
        cash_m = np.nan_to_num(ds["st_MONETARYFUNDS"] / np.maximum(ds["total_mv_yi"] * 1e8, 1e6), nan=0.0).astype(np.float32)
        ds.put("cash_m", cash_m); del cash_m
        _add_h("S1_D2_06", "Dividend_Buyback_Relending_Cashflow_Match", col1d("llm_hl_DIVIDEND_BUYBACK_10d") * cs_rank_pct(ds["cash_m"] - ds["debt_r"], trad_e) * (np.nan_to_num(ds["pbMRQ"], nan=9.9) < 1.5), "Hyp S1_D2_06")
        ds.pop("st_TOTAL_ASSETS", None); ds.pop("st_MONETARYFUNDS", None)
        _add_h("S1_D2_07", "MA_Restructuring_SmallMid_Capacity_Fit", col1d("llm_hl_MA_REFORM_20d") * ((ds["total_mv_yi"] >= 30.0) & (ds["total_mv_yi"] <= 200.0)).astype(np.float32) * is_tech_mfg, "Hyp S1_D2_07")
        _add_h("S1_D2_08", "Crisis_Origin_Style_Gap_Router", (col1d("ew_dd60") - col1d("csi300_dd60")) * (np.float32(1.0) - is_20_e) + (col1d("csi300_dd60") - col1d("ew_dd60")) * is_20_e, "Hyp S1_D2_08")
        _add_h("S1_D2_09", "Fiscal_SASAC_SOE_Valuation_Anchor", col1d("llm_hl_FISCAL_CAPITAL_INJECT_10d") * is_soe_bank, "Hyp S1_D2_09")
        ir_pol_30 = rolling_sum(_mat_txt("ir_pol_hits"), 30, min_p=1)
        ir_pol_30[:i21_ev] = np.nan
        ds.put("ir_pol_30", ir_pol_30)
        _add_h("S1_D2_10", "Policy_Theme_Novelty_First_Mention", col1d("p2_surprise_pos_20d") * np.log1p(ir_pol_30), "Hyp S1_D2_10", es="2021_plus_only")
        del ir_pol_30

        _add_h("S1_D3_02", "Distance_From_250d_High_Quality_Flagship", np.clip(-ds["dd250_e"], 0.15, 0.55) * (np.nan_to_num(ds["fn_roe"], nan=0.0) >= 10.0), "Hyp S1_D3_02")
        ds.pop("dd250_e", None)
        _add_h("S1_D3_04", "Short_Term_Panic_Elasticity_5d_vs_20d", (-ds["ret_5d"] - 0.5 * ds["ret_20d"]) * (np.nan_to_num(ds["pa_sign"], nan=0.0) >= 0.0), "Hyp S1_D3_04")

        rz_hi60 = rolling_max(ds["mg_rzye"], 60, min_p=10)
        rz_chg5 = (ds["mg_rzye"] / np.maximum(lag_mat(ds["mg_rzye"], 5), 1.0) - 1.0).astype(np.float32)
        ds.put("rz_chg5", rz_chg5)
        _add_h("S1_D4_03", "Margin_Deleveraging_Completion_Index", np.where(np.nan_to_num(rz_chg5, nan=-1.0) > -0.015, -(ds["mg_rzye"] / np.maximum(rz_hi60, 1.0) - 1.0), 0.0), "Hyp S1_D4_03")
        del rz_hi60, rz_chg5; ds.pop("mg_rzye", None)
        _add_h("S1_D4_07", "Margin_Short_Squeeze_Potential", (np.nan_to_num(ds["mg_rqye"], nan=0.0) / np.maximum(ds["float_mv_yi"] * 1e8, 1e6)) * (1.0 + col1d("llm_hl_QUANT_SHORT_RULE_20d")), "Hyp S1_D4_07")
        ds.pop("mg_rqye", None)

        _add_h("S1_D5_01", "Public_Fund_Holdings_Pct_Float", np.nan_to_num(ds["fh_hold_pct_float"], nan=0.0), "Hyp S1_D5_01")
        hp_4q_avg = rolling_mean(np.nan_to_num(ds["fh_hold_pct_float"], nan=0.0), 250, min_p=20)
        _add_h("S1_D5_02", "Public_Fund_QoQ_Underweight_Rebound", ((np.nan_to_num(ds["fh_hold_pct_float_qoq"], nan=0.0) < 0.0) & (hp_4q_avg >= 3.0)).astype(np.float32), "Hyp S1_D5_02", "binary")
        del hp_4q_avg; ds.pop("fh_hold_pct_float_qoq", None)
        _add_h("S1_D5_03", "Top50_PM_Roster_Core_Overlap", np.nan_to_num(ds["pm_hold"], nan=0.0), "Hyp S1_D5_03")
        ds.pop("pm_hold", None)
        surv_60 = rolling_sum(_mat_txt("ir_cnt") + _mat_txt("ntc_surv"), 60, min_p=1); surv_60[:i21_ev] = np.nan
        ds.put("surv_60", surv_60)
        _add_h("S1_D5_04", "Institutional_Survey_Intensity_60d", np.log1p(surv_60), "Hyp S1_D5_04", es="2021_plus_only")
        del surv_60
        _add_h("S1_D5_05", "New_Institutional_Entry_Flag", ((np.nan_to_num(ds["fh_new_inst_entry"], nan=0.0) == 1.0) & (np.nan_to_num(ds["fh_fund_cnt_qoq"], nan=0.0) > 0.0)).astype(np.float32), "Hyp S1_D5_05", "binary")
        ds.pop("fh_new_inst_entry", None)
        _add_h("S1_D5_06", "High_Liquidity_Capacity_Institutional_Fit", np.log1p(np.maximum(ds["amt20_e"], 0.0) / 1e8) * (ds["float_mv_yi"] >= 80.0), "Hyp S1_D5_06")
        _add_h("S1_D5_07", "CSI300_CSI500_ETF_Weight_Beneficiary", (cs_rank_pct(ds["float_mv_yi"], trad_e) >= 0.70).astype(np.float32) * col1d("etf22_wflow_5d"), "Hyp S1_D5_07")
        rzjme_3d = rolling_sum(np.nan_to_num(ds["mg_rzjme"], nan=0.0), 3, min_p=1)
        _add_h("S1_D5_08", "Margin_Net_Buy_Inflow_Acceleration", rzjme_3d / np.maximum(ds["amt20_e"], 1e6), "Hyp S1_D5_08")
        del rzjme_3d; ds.pop("mg_rzjme", None); ds.pop("amt20_e", None)
        nb_col = col1d("br_pit_northbound_net_buy_yi", np.nan)
        _add_h("S1_D5_09", "Northbound_Style_Preference_Alignment", np.nan_to_num(nb_col, nan=0.0) * (np.nan_to_num(ds["fn_roe"], nan=0.0) >= 12.0) * (ds["float_mv_yi"] >= 100.0), "Hyp S1_D5_09")
        ds.pop("float_mv_yi", None)
        _add_h("S1_D5_10", "Fund_Concentration_Crowding_Overhang", ((np.nan_to_num(ds["fh_hold_pct_float"], nan=0.0) > 18.0) & (np.nan_to_num(ds["fh_fund_cnt_qoq"], nan=0.0) < -5.0)).astype(np.float32), "Hyp S1_D5_10", "binary")
        ds.pop("fh_fund_cnt_qoq", None)

        _add_h("S1_D8_03", "PB_Below_One_Net_Asset_Buffer", np.maximum(0.0, 1.2 - np.nan_to_num(ds["pbMRQ"], nan=9.9)) * (np.nan_to_num(ds["fn_roe"], nan=0.0) > 5.0), "Hyp S1_D8_03")
        ds.pop("pbMRQ", None)
        _add_h("S1_D8_04", "Net_Cash_to_Market_Cap_Buyback_Capacity", ds["cash_m"] - 0.3 * np.nan_to_num(ds["st_TOTAL_LIABILITIES"] / np.maximum(ds["total_mv_yi"] * 1e8, 1e6), nan=0.0), "Hyp S1_D8_04")
        ds.pop("st_TOTAL_LIABILITIES", None); ds.pop("debt_r", None)
        _add_h("S1_D8_05", "OCF_to_Net_Income_Earnings_Quality", np.clip(np.nan_to_num(ds["st_ocf_to_ni"], nan=0.0), 0.0, 2.5) * (np.nan_to_num(ds["st_PARENT_NETPROFIT"], nan=0.0) > 0.0), "Hyp S1_D8_05")
        ds.pop("st_ocf_to_ni", None); ds.pop("st_PARENT_NETPROFIT", None)
        _add_h("S1_D8_06", "Contract_Liabilities_YoY_Growth_Visibility", within_sw_rank_pct(ds["st_contract_liab_yoy"], sw1_e, trad_e, vocab["unk1"], 3), "Hyp S1_D8_06")
        _add_h("S1_D8_07", "RD_Intensity_Hardtech_Moat", np.nan_to_num(ds["st_rd_to_rev"], nan=0.0) * (np.nan_to_num(ds["st_rev_yoy"], nan=0.0) > 0.0), "Hyp S1_D8_07")
        ds.pop("st_rd_to_rev", None); ds.pop("st_rev_yoy", None)
        _add_h("S1_D8_08", "Positive_Earnings_Preannouncement_Shield", np.nan_to_num(ds["pa_sign"], nan=0.0), "Hyp S1_D8_08", "ternary")
        ds.pop("pa_sign", None)
        _add_h("S1_D8_09", "Goodwill_Impairment_Mine_Exclusion", (np.nan_to_num(ds["st_GOODWILL"] / np.maximum(ds["st_TOTAL_PARENT_EQUITY"], 1.0), nan=0.0) > 0.25).astype(np.float32), "Hyp S1_D8_09", "binary")
        ds.pop("st_GOODWILL", None); ds.pop("st_TOTAL_PARENT_EQUITY", None)
        st_gm = ds["st_gross_margin"]
        gm_med = np.nanmedian(np.where(trad_e, st_gm, np.float32(np.nan)), axis=1, keepdims=True).astype(np.float32)
        _add_h("S1_D8_10", "Gross_Margin_Stability_vs_Industry", st_gm - gm_med, "Hyp S1_D8_10")
        del st_gm, gm_med; ds.pop("st_gross_margin", None)

        fn_av = col1d("fn_data_avail", 0.0) > 0.5
        _add_h("S1_D9_01", "Flash_News_Overnight_Policy_Pulse_Z20", np.where(fn_av, col1d("fn_ov_policy_pulse_z20"), np.nan), "Hyp S1_D9_01", "regime", es="2021_plus_only")
        _add_h("S1_D9_02", "Flash_News_National_Team_Entity_Burst", np.where(fn_av, ((col1d("fn_t_nt_entity_z20") >= 2.0) | (col1d("fn_ov_nt_entity_z20") >= 2.0)).astype(np.float32), np.nan), "Hyp S1_D9_02", "regime", es="2021_plus_only")
        _add_h("S1_D9_03", "Flash_News_Regulatory_Crackdown_Spike", np.where(fn_av, ((col1d("fn_t_crackdown_z20") >= 2.5) | (col1d("notices_sev_abn_5d") >= 5.0)).astype(np.float32), np.nan), "Hyp S1_D9_03", "regime", es="2021_plus_only")
        bb10 = rolling_sum(_mat_txt("ntc_buyback"), 10, min_p=1); bb10[:i21_ev] = np.nan
        _add_h("S1_D9_04", "CNINFO_Buyback_Major_Holder_Increase_Notice", (bb10 >= 1.0).astype(np.float32), "Hyp S1_D9_04", "binary", es="2021_plus_only")
        ma_n20 = rolling_sum(_mat_txt("ntc_ma"), 20, min_p=1); ma_n20[:i21_ev] = np.nan
        _add_h("S1_D9_05", "CNINFO_MA_Restructuring_Notice_Match", ((ma_n20 >= 1.0) & (col1d("llm_hl_MA_REFORM_20d") >= 1.0)).astype(np.float32), "Hyp S1_D9_05", "binary", es="2021_plus_only")
        del ma_n20
        _add_h("S1_D9_06", "CNINFO_IR_QA_Policy_Keyword_Responsiveness", ds["ir_pol_30"], "Hyp S1_D9_06", es="2021_plus_only")
        _add_h("S1_D9_08", "Astock_News_Policy_Co_Mention_Velocity", ds["an_sw2"], "Hyp S1_D9_08", es="2021_plus_only")
        ds.pop("an_sw2", None)
        rtx_180 = rolling_sum(_mat_txt("reg_tox"), 180, min_p=1) + rolling_sum(_mat_txt("ntc_tox"), 30, min_p=1); rtx_180[:i21_ev] = np.nan
        ds.put("rtx_180", rtx_180)
        _add_h("S1_D9_09", "Toxic_Notice_Penalty_Veto", (rtx_180 >= 1.0).astype(np.float32), "Hyp S1_D9_09", "binary", es="2021_plus_only")
        _add_h("S1_D9_10", "Macro_FX_US_Yield_Pressure_Relief", np.broadcast_to(-col1d("mp_usdcny_chg20d"), (T_ev, N)), "Hyp S1_D9_10", "regime")

        # D10 (15 hypotheses)
        gtri_1d = ((col1d("bench_dd_60d") <= -0.08) & (col1d("mkt_amt_ratio20", 1.0) >= 1.20) & (cl10_1d >= 2.0) & (col1d("me_t_is_rescue_5d") >= 1.0)).astype(np.float32)
        _add_h("S1_D10_01", "Golden_Triangle_Distress_Vol_Cluster_Gate", np.broadcast_to(gtri_1d, (T_ev, N)), "Hyp S1_D10_01", "regime")
        _add_h("S1_D10_02", "Super_Policy_Cluster_Plus_Hard_Action_Combo", np.broadcast_to(cl10_1d * col1d("me_t_is_hard_rescue_5d") * (-col1d("bench_dd_60d")), (T_ev, N)), "Hyp S1_D10_02", "regime")
        _add_h("S1_D10_03", "AntiTrap_HighGap_Exhaustion_Kill", ((gap_t0 < 0.035) & ((col1d("mkt_amt_ratio20", 1.0) >= 1.15) | (col1d("me_t_is_hard_rescue_1d") >= 1.0))).astype(np.float32), "Hyp S1_D10_03", "binary")
        _add_h("S1_D10_04", "Prev_Leader_Reentry_Golden_Combo", (0.5 + gtri_1d) * ds["rk_dd60"] * cs_rank_pct(ds["fh_hold_pct_float"], trad_e) * cs_rank_pct(ds["cash_m"], trad_e) * (gap_t0 < 0.035), "Hyp S1_D10_04")
        ds.pop("fh_hold_pct_float", None); ds.pop("cash_m", None)
        _add_h("S1_D10_05", "Broker_Fintech_Day1_10_Burst_Combo", (0.2 + (col1d("llm_hl_MARGIN_BROKERAGE_10d") >= 1.0)) * (col1d("mkt_amt_ratio20", 1.0) >= 1.25) * is_brk_fin * np.maximum(ds["beta120_e"], 0.0) * (gap_t0 < 0.03), "Hyp S1_D10_05")
        ds.pop("beta120_e", None); ds.pop("gap_t0", None); del gap_t0
        dhr = col1d("days_since_hard_rescue", 99.0)
        _add_h("S1_D10_06", "Policy_Named_Tech_Phase2_Handoff_Combo", ((dhr >= 4.0) & (dhr <= 15.0)).astype(np.float32) * (col1d("llm_hl_TECH_BOARD_REFORM_20d") + col1d("p3_green_active_60d")) * is_semi_ai * (col1d("chinext_ret5d") > col1d("csi300_ret5d")), "Hyp S1_D10_06")
        _add_h("S1_D10_07", "Huijin_V3_Plus_FlashNews_Double_Confirm", np.where(fn_av, ((col1d("v3_score_live") >= 65.0) & (col1d("fn_ov_policy_pulse_z20") >= 2.0) & (col1d("bench_dd_60d") <= -0.06)).astype(np.float32), np.nan), "Hyp S1_D10_07", "regime", es="2021_plus_only")
        _add_h("S1_D10_08", "Deleveraged_Clean_Chip_Plus_Buyback_Combo", np.where(listed_e, np.where(np.nan_to_num(ds["rz_chg5"], nan=-1.0) > -0.015, 1.0, 0.2) * (np.nan_to_num(bb10, nan=0.0) + col1d("me_t_hl_pboc_sfisf_20d")) * (1.0 - cs_rank_pct(ds["vwap120"] / np.maximum(ds["ac_e"], 1e-6), trad_e)), np.nan), "Hyp S1_D10_08", es="2021_plus_only")
        del bb10; ds.pop("rz_chg5", None); ds.pop("vwap120", None)
        _add_h("S1_D10_09", "20cm_Tech_Dip_After_Phase1_Burst_Combo", is_20_e * ((dhr >= 2.0) & (dhr <= 5.0)).astype(np.float32) * (ds["r1_e"] <= -0.015).astype(np.float32) * (col1d("mkt_amt_ratio20", 1.0) >= 1.35).astype(np.float32) * is_semi_ai, "Hyp S1_D10_09")
        _add_h("S1_D10_10", "AntiTrap_False_Bounce_Day3_Exit_Signal", ((col1d("mkt_amt_ratio20", 1.0) < 1.10) & (ds["ret_5d"] < -0.02) & (ds["ac_e"] < ds["ma5_e"])).astype(np.float32), "Hyp S1_D10_10", "binary")
        ds.pop("ret_5d", None); ds.pop("ma5_e", None)
        _add_h("S1_D10_11", "Regime_Shift_Wide_Ride_Hold_Signal", ((col1d("up_ratio_ma5") >= 0.55) & (col1d("mkt_amt_ratio20", 1.0) >= 1.30) & (col1d("nt_tapering_stop") == 0.0) & (ds["ac_e"] >= ds["ma10_e"])).astype(np.float32), "Hyp S1_D10_11", "binary")
        ds.pop("ac_e", None); ds.pop("ma10_e", None)
        _add_h("S1_D10_12", "AntiTrap_Toxic_MicroCap_Crackdown_Veto", ((rtx_180 >= 1.0) | ((ds["total_mv_yi"] < 25.0) & (col1d("me_t_nsec_micro_neg_5d") >= 1.0))).astype(np.float32), "Hyp S1_D10_12", "binary", es="2021_plus_only")
        del rtx_180; ds.pop("total_mv_yi", None)
        _add_h("S1_D10_13", "Four_Gate_S2_Resonance_Multiplier", np.broadcast_to((col1d("four_gate_cnt") >= 3.0).astype(np.float32) * (col1d("v3_max_both") / 100.0) * (1.0 + cl10_1d / 5.0), (T_ev, N)), "Hyp S1_D10_13", "regime")
        _add_h("S1_D10_14", "Smart_Money_Survey_Plus_Contract_Liab_Leader", np.log1p(ds["surv_60"]) * cs_rank_pct(ds["st_contract_liab_yoy"], trad_e) * ds["rk_dd60"], "Hyp S1_D10_14", es="2021_plus_only")
        ds.pop("surv_60", None); ds.pop("st_contract_liab_yoy", None)
        _add_h("S1_D10_15", "Non_Distress_Tech_Reform_Continuation_Branch", ((col1d("bench_dd_60d") > -0.05) & (col1d("llm_hl_TECH_BOARD_REFORM_10d") >= 1.0) & (col1d("mkt_amt_ratio20", 1.0) >= 1.10) & is_semi_ai).astype(np.float32), "Hyp S1_D10_15", "binary")

        ds.put("rk_roe", cs_rank_pct(ds["fn_roe"], trad_e)); ds.pop("fn_roe", None)
        ds.put("rk_fund", cs_rank_pct(np.log1p(np.nan_to_num(ds["fh_fund_cnt"], nan=0.0)), trad_e)); ds.pop("fh_fund_cnt", None)

        del pan, sw1_e, sw3_e, is_brk_fin, is_semi_ai, is_hardtech, is_soe_bank, is_tech_mfg
        ds._lru.clear()
        gc.collect()
        check_mem("w2b_part2_after_d3")
        print(f"[Part2 D3] Done 104/105 hypotheses (S1_D9_07 in D5) in {time.time()-t0:.1f}s | total={len(collector.registry)}", flush=True)

        # =========================================================================
        # DOMAIN 4: IR Q&A Stock Hard-Verify & Institutional Density (60 factors, 2021+)
        # =========================================================================
        t1 = time.time()
        def _ir_m(arr: np.ndarray) -> np.ndarray:
            res = np.where(trad_e, arr, np.nan).astype(np.float32)
            res[:i21_ev] = np.nan
            return res

        add4 = lambda nm, mat, desc, gr="continuous": collector.add(nm, "D4_IR_QA_HardVerify_InstDensity", _ir_m(mat), desc, gr, "2021_plus_only")

        m_ir_cnt = _mat_txt("ir_cnt")
        ir_15 = rolling_sum(m_ir_cnt, 15, min_p=1)
        ir_30 = rolling_sum(m_ir_cnt, 30, min_p=1)
        ir_60 = rolling_sum(m_ir_cnt, 60, min_p=1)
        ir_120 = rolling_sum(m_ir_cnt, 120, min_p=1)
        ir_prev45 = lag_mat(rolling_sum(m_ir_cnt, 45, min_p=1), 15) / np.float32(3.0)
        ir_prev90 = lag_mat(rolling_sum(m_ir_cnt, 90, min_p=1), 30) / np.float32(3.0)
        del m_ir_cnt
        ir_surge_15 = (ir_15 + np.float32(0.5)) / np.maximum(ir_prev45 + np.float32(0.5), np.float32(0.5))
        ir_surge_30 = (ir_30 + np.float32(0.5)) / np.maximum(ir_prev90 + np.float32(0.5), np.float32(0.5))
        del ir_prev45, ir_prev90

        ir_tot_mkt = np.maximum(np.sum(np.where(trad_e & np.isfinite(ir_30), ir_30, np.float32(0.0)), axis=1, keepdims=True, dtype=np.float64), 1.0)
        ir_share30 = (ir_30 * (1.0 / ir_tot_mkt).astype(np.float32)).astype(np.float32)
        del ir_tot_mkt

        add4("d4_ir_cnt_15d_log", np.log1p(ir_15), "IR Q&A 15d log count")
        add4("d4_ir_cnt_30d_log", np.log1p(ir_30), "IR Q&A 30d log count")
        add4("d4_ir_cnt_60d_log", np.log1p(ir_60), "IR Q&A 60d log count")
        add4("d4_ir_cnt_120d_log", np.log1p(ir_120), "IR Q&A 120d log count")
        add4("d4_ir_surge_15d_vs_45d", ir_surge_15, "IR Q&A 15d surge vs prior 45d")
        add4("d4_ir_surge_30d_vs_90d", ir_surge_30, "IR Q&A 30d surge vs prior 90d")
        add4("d4_ir_cs_share_30d", ir_share30, "IR Q&A de-drifted cross-sectional 30d share")
        rk_ir30 = cs_rank_pct(ir_30, trad_e)
        add4("d4_ir_cs_rk_30d", rk_ir30, "IR Q&A 30d cross-sectional rank")
        add4("d4_ir_sw2_rk_30d", within_sw_rank_pct(ir_30, sw2_e, trad_e, vocab["unk2"], 3), "IR Q&A 30d rank within SW2")
        ds.put("rk_ir30", rk_ir30)
        ds.put("rk_ir_surge", cs_rank_pct(ir_surge_15, trad_e))
        del ir_15, ir_30, ir_60, ir_120, ir_surge_15, ir_surge_30, ir_share30, rk_ir30
        gc.collect()

        m_ht = _mat_txt("ir_hard_tot")
        m_et = _mat_txt("ir_evas_tot")
        hv_ema = _ema_mat(m_ht, 30.0)
        ev_ema = _ema_mat(m_et, 30.0)
        hv_60 = rolling_sum(m_ht, 60, min_p=1)
        ev_60 = rolling_sum(m_et, 60, min_p=1)
        del m_ht, m_et

        net_auth_ema = hv_ema - ev_ema
        net_auth_60 = hv_60 - ev_60
        hard_ratio_60 = (hv_60 + np.float32(0.1)) / (hv_60 + ev_60 + np.float32(1.0))
        ds.put("rk_net_auth", cs_rank_pct(net_auth_ema, trad_e))
        ds.put("rk_hard_rat", cs_rank_pct(hard_ratio_60, trad_e))

        add4("d4_ir_hard_ema30", hv_ema, "Hard-verify total score (30d half-life + negation guard)")
        add4("d4_ir_hard_60d", hv_60, "Hard-verify 60d total score")
        add4("d4_ir_evasion_ema30_neg", -ev_ema, "Negated IR evasion penalty (30d EMA)")
        add4("d4_ir_evasion_60d_neg", -ev_60, "Negated IR evasion penalty (60d)")
        add4("d4_ir_net_authenticity_ema30", net_auth_ema, "Net IR authenticity (Hard - Evasion, 30d EMA)")
        add4("d4_ir_net_authenticity_60d", net_auth_60, "Net IR authenticity 60d")
        add4("d4_ir_hard_to_total_ratio_60d", hard_ratio_60, "Hard / (Hard + Evasion + 1) purity ratio")
        add4("d4_ir_hard_minus_evas_sw2_rk", within_sw_rank_pct(net_auth_60, sw2_e, trad_e, vocab["unk2"], 3), "Net IR authenticity rank within SW2")
        del hv_ema, ev_ema, hv_60, ev_60, net_auth_ema, net_auth_60, hard_ratio_60

        for _nm, _k, _desc in (
            ("d4_ir_hard_mass_deliv_60d", "ir_hard_mass", "HARD_MASS_DELIVERY 60d score"),
            ("d4_ir_hard_design_cert_60d", "ir_hard_cert", "HARD_DESIGN_WIN_CERT 60d score"),
            ("d4_ir_hard_full_cap_60d", "ir_hard_cap", "HARD_FULL_CAP_EXPAND 60d score"),
            ("d4_ir_hard_contract_60d", "ir_hard_cont", "HARD_CONTRACT_ACCEPTANCE 60d score"),
        ):
            _m_s = rolling_sum(_mat_txt(_k), 60, min_p=1)
            add4(_nm, _m_s, _desc)
            del _m_s
        for _nm, _k, _desc in (
            ("d4_ir_evas_vague_neg", "ir_evas_vague", "Negated SOFT_VAGUE_INTEREST 60d"),
            ("d4_ir_evas_trial_neg", "ir_evas_trial", "Negated SOFT_EARLY_TRIAL 60d"),
            ("d4_ir_evas_norev_neg", "ir_evas_norev", "Negated SOFT_NO_REV_OR_DENIAL 60d"),
            ("d4_ir_negation_guard_hits_neg", "ir_neg_trig", "Negated negation-guard trap triggers"),
        ):
            _m_s = -rolling_sum(_mat_txt(_k), 60, min_p=1)
            add4(_nm, _m_s, _desc)
            del _m_s

        m_ih = _mat_txt("ir_inst_hits")
        inst_30 = rolling_sum(m_ih, 30, min_p=1)
        inst_60 = rolling_sum(m_ih, 60, min_p=1)
        inst_prev90 = lag_mat(rolling_sum(m_ih, 90, min_p=1), 30) / np.float32(3.0)
        del m_ih
        inst_surge = (inst_30 + np.float32(1.0)) / np.maximum(inst_prev90 + np.float32(1.0), np.float32(1.0))
        del inst_prev90
        add4("d4_ir_inst_hits_30d_log", np.log1p(inst_30), "IR Q&A institutional keyword intensity 30d")
        add4("d4_ir_inst_hits_60d_log", np.log1p(inst_60), "IR Q&A institutional keyword intensity 60d")
        add4("d4_ir_inst_surge_30v90", inst_surge, "IR Q&A institutional participation 30v90 surge")
        add4("d4_ir_inst_surge_sw2_rk", within_sw_rank_pct(inst_surge, sw2_e, trad_e, vocab["unk2"], 3), "IR institutional surge rank within SW2")
        ds.put("rk_inst_sg", cs_rank_pct(inst_surge, trad_e))
        del inst_30, inst_60, inst_surge

        brok_30_cnt = _mat_txt("dist_brok_30")
        brok_base = _mat_txt("dist_brok_base150")
        first_cov_flag = ((brok_30_cnt >= 3.0) & (brok_base <= 1.0)).astype(np.float32)
        brok_inflect = brok_30_cnt - np.float32(0.5) * brok_base
        ds.put("rk_brok", cs_rank_pct(brok_inflect, trad_e))
        add4("d4_ir_top19_brokers_30d", brok_30_cnt, "Distinct Top-19 brokers in IR Q&A over 30d")
        add4("d4_ir_first_coverage_surge", first_cov_flag, "Broker first-coverage inflection (30d>=3 & 180d<=1)", "binary")
        add4("d4_ir_broker_inflect_score", brok_inflect, "Top-19 brokers 30d minus 0.5*prior150d")
        del brok_30_cnt, brok_base, first_cov_flag, brok_inflect

        pol_15 = rolling_sum(_mat_txt("ir_pol_hits"), 15, min_p=1)
        pol_60 = rolling_sum(_mat_txt("ir_pol_hits"), 60, min_p=1)
        len_60 = rolling_sum(_mat_txt("ir_len_sum"), 60, min_p=1)
        add4("d4_ir_policy_kw_15d", np.log1p(pol_15), "IR Q&A policy keyword hits 15d")
        add4("d4_ir_policy_kw_60d", np.log1p(pol_60), "IR Q&A policy keyword hits 60d")
        add4("d4_ir_text_depth_60d", np.log1p(len_60), "IR Q&A total disclosure length depth 60d")
        ds.put("pol_15", pol_15); ds.put("pol_60", pol_60)
        del pol_15, pol_60, len_60; ds.pop("ir_pol_30", None)

        ntc_surv_30 = rolling_sum(_mat_txt("ntc_surv"), 30, min_p=1)
        ntc_surv_tot = np.maximum(np.sum(np.where(trad_e & np.isfinite(ntc_surv_30), ntc_surv_30, np.float32(0.0)), axis=1, keepdims=True, dtype=np.float64), 1.0)
        ntc_surv_sh = (ntc_surv_30 * (1.0 / ntc_surv_tot).astype(np.float32)).astype(np.float32)
        del ntc_surv_30
        ntc_boost_60 = _ema_mat(_mat_txt("ntc_boost"), 60.0)
        ntc_tox_60 = _ema_mat(_mat_txt("ntc_tox"), 60.0) + _ema_mat(_mat_txt("reg_tox"), 90.0) * np.float32(2.0)
        ntc_net_60 = ntc_boost_60 - np.float32(1.5) * ntc_tox_60
        ds.put("rk_ntc_net", cs_rank_pct(ntc_net_60, trad_e))
        add4("d4_ntc_survey_share_30d", ntc_surv_sh, "CNINFO survey notice de-drifted 30d share")
        add4("d4_ntc_boost_ema60", ntc_boost_60, "CNINFO contract/win/expand/pre-inc boost EMA60")
        add4("d4_ntc_toxic_ema60_neg", -ntc_tox_60, "Negated CNINFO toxic/reduction/inquiry EMA60")
        add4("d4_ntc_net_boost_ema60", ntc_net_60, "CNINFO net positive minus 1.5*toxic EMA60")
        _m_na = _ema_mat(_mat_txt("ir_hard_tot") - _mat_txt("ir_evas_tot"), 30.0)
        add4("d4_ir_plus_ntc_auth_score", _m_na + ntc_net_60, "Combined IR hard-verify + CNINFO net boost")
        del ntc_surv_sh, ntc_boost_60, ntc_tox_60, ntc_net_60, _m_na
        del txt_sp
        gc.collect()

        add4("d4_ix_net_auth_x_dd60", ds["rk_net_auth"] * ds["rk_dd60"], "IR net authenticity x dd60")
        add4("d4_ix_net_auth_x_mr40", ds["rk_net_auth"] * ds["rk_mr40"], "IR net authenticity x prev-wave mr40")
        add4("d4_ix_net_auth_x_spk", ds["rk_net_auth"] * ds["rk_spk"], "IR net authenticity x T0 vol spike")
        add4("d4_ix_net_auth_x_20cm", ds["rk_net_auth"] * (np.float32(0.4) + np.float32(0.6) * is_20_e) * ds["rk_r1"], "IR net authenticity x 20cm T0 return")
        add4("d4_ix_net_auth_x_roe", ds["rk_net_auth"] * ds["rk_roe"], "IR net authenticity x ROE")
        add4("d4_ix_ir_surge_x_dd60", ds["rk_ir_surge"] * ds["rk_dd60"], "IR 15d surge x dd60 oversold")
        add4("d4_ix_ir_surge_x_spk", ds["rk_ir_surge"] * ds["rk_spk"], "IR 15d surge x T0 vol spike")
        add4("d4_ix_ir_surge_x_mr40", ds["rk_ir_surge"] * ds["rk_mr40"], "IR 15d surge x mr40")
        add4("d4_ix_brok_inflect_x_dd60", ds["rk_brok"] * ds["rk_dd60"], "Broker first-coverage inflection x dd60")
        add4("d4_ix_brok_inflect_x_20cm", ds["rk_brok"] * (np.float32(0.4) + np.float32(0.6) * is_20_e) * ds["rk_spk"], "Broker first-coverage inflection x 20cm spike")
        add4("d4_ix_ir30_x_low_fund", ds["rk_ir30"] * (np.float32(1.0) - ds["rk_fund"]), "IR institutional visits on under-owned stocks (early discovery)")
        add4("d4_ix_ir30_x_high_fund", ds["rk_ir30"] * ds["rk_fund"], "IR institutional visits on core fund holdings")
        add4("d4_ix_ntc_net_x_dd60", ds["rk_ntc_net"] * ds["rk_dd60"], "CNINFO net positive notices x dd60")
        add4("d4_ix_ntc_net_x_mr40", ds["rk_ntc_net"] * ds["rk_mr40"], "CNINFO net positive notices x mr40")
        add4("d4_ix_hard_rat_x_pol_kw", ds["rk_hard_rat"] * cs_rank_pct(ds["pol_60"], trad_e), "Hard-verify purity x policy keyword responsiveness")
        add4("d4_ix_hard_x_no_tox", np.where(ds["rtx_180"] == 0, np.float32(1.0), np.float32(0.2)) * ds["rk_net_auth"], "IR hard verify with zero toxic notice veto")
        add4("d4_ix_inst_surge_x_dd60", ds["rk_inst_sg"] * ds["rk_dd60"], "IR institutional surge x dd60")
        add4("d4_ix_inst_surge_x_cl10", ds["rk_inst_sg"] * (np.float32(0.5) + np.float32(0.3) * cl10_1d), "IR institutional surge x policy cluster")
        is_ht_mask = _sw_mask(vocab["sw2"], sw2_e, {"半导体", "元件", "通信设备", "计算机设备", "软件开发", "IT服务Ⅱ", "光学光电子", "电子化学品Ⅱ", "军工电子Ⅱ", "航天装备Ⅱ", "自动化设备"})
        add4("d4_ix_ir_pol_x_hardtech", cs_rank_pct(ds["pol_15"], trad_e) * (np.float32(0.3) + np.float32(0.7) * is_ht_mask) * ds["rk_spk"], "IR policy theme 15d x hardtech x vol spike")
        add4("d4_ix_ir_clean_composite", np.float32(0.35) * ds["rk_net_auth"] + np.float32(0.25) * ds["rk_ir_surge"] + np.float32(0.20) * ds["rk_brok"] + np.float32(0.20) * ds["rk_ntc_net"], "Domain 4 composite IR authenticity & broker inflection")

        del is_ht_mask
        for _k in ("rtx_180", "rk_inst_sg", "pol_15", "pol_60", "rk_ir30", "rk_brok", "rk_ntc_net", "rk_hard_rat"):
            ds.pop(_k, None)
        ds._lru.clear()
        gc.collect()
        check_mem("w2b_part2_after_d4")
        print(f"[Part2 D4] Done 60 IR Q&A factors in {time.time()-t1:.1f}s | total={len(collector.registry)}", flush=True)

        # Scan retail community ONLY NOW after D3 & D4 heavy matrices are freed, and emit S1_D9_07 cleanly
        _scan_retail_community(ctx, ds)

        xq_r = ds["ret_xq_cnt"]
        xq_z20 = (xq_r - lag_mat(rolling_mean(xq_r, 20, min_p=5), 1)) / np.maximum(lag_mat(rolling_std(xq_r, 20, min_p=5), 1), 0.5)
        del xq_r
        gb_r = ds["ret_gb_cnt"]
        gb_z20 = (gb_r - lag_mat(rolling_mean(gb_r, 20, min_p=5), 1)) / np.maximum(lag_mat(rolling_std(gb_r, 20, min_p=5), 1), 0.5)
        del gb_r
        d9_07 = np.where(listed_e, xq_z20 - np.nan_to_num(gb_z20, nan=0.0), np.nan).astype(np.float32)
        d9_07[:i21_ev] = np.nan
        _add_h("S1_D9_07", "Xueqiu_Smart_Discussion_Inflection_vs_Guba_Noise", d9_07, "Hyp S1_D9_07", es="2021_plus_only")
        del xq_z20, gb_z20, d9_07
        ds._lru.clear(); gc.collect()
        check_mem("w2b_part2_after_retail_scan")

        # =========================================================================
        # DOMAIN 5: Xueqiu/Guba De-Drifted Crowd Reversal & Inflections (60 factors, 2021+)
        # =========================================================================
        t2 = time.time()
        def _ret_m(arr: np.ndarray) -> np.ndarray:
            res = np.where(trad_e, arr, np.nan).astype(np.float32)
            res[:i21_ev] = np.nan
            return res

        add5 = lambda nm, mat, desc, gr="continuous": collector.add(nm, "D5_Xueqiu_Guba_Crowd_Inflection", _ret_m(mat), desc, gr, "2021_plus_only")

        def _share_and_cov(mat: np.ndarray, win: int, min_cov_stocks: int = 80) -> tuple[np.ndarray, np.ndarray]:
            rs = rolling_sum(mat, win, min_p=1)
            tot = np.sum(np.where(listed_e & np.isfinite(rs), rs, np.float32(0.0)), axis=1, keepdims=True, dtype=np.float64)
            n_act = np.sum(listed_e & (rs > 0), axis=1, keepdims=True)
            ok = (n_act >= min_cov_stocks) & (tot >= 50.0)
            inv_tot = np.where(ok, 1.0 / np.maximum(tot, 1.0), np.nan).astype(np.float32)
            sh = (rs * inv_tot).astype(np.float32)
            return sh, ok

        # Xueqiu shares + Z + sentiment (emit & release incrementally to keep D5 < 1.7 GB)
        xq_c = ds["ret_xq_cnt"]
        xq_sh1, _ = _share_and_cov(xq_c, 1, 20); add5("d5_xq_share_1d", xq_sh1, "Xueqiu 1d cross-sectional de-drifted share"); del xq_sh1
        xq_sh5, xq_ok5 = _share_and_cov(xq_c, 5, 80); add5("d5_xq_share_5d", xq_sh5, "Xueqiu 5d cross-sectional de-drifted share"); ds.put("xq_sh5", xq_sh5)
        xq_sh20, xq_ok20 = _share_and_cov(xq_c, 20, 150); add5("d5_xq_share_20d", xq_sh20, "Xueqiu 20d cross-sectional de-drifted share"); add5("d5_xq_ice_point_neg_sh20", -xq_sh20, "Negated Xueqiu 20d share (retail ice-point)"); ds.put("xq_sh20", xq_sh20); ds.put("rk_xq_sh20", cs_rank_pct(xq_sh20, trad_e)); del xq_sh20
        xq_sh60, _ = _share_and_cov(xq_c, 60, 150); add5("d5_xq_share_60d", xq_sh60, "Xueqiu 60d cross-sectional de-drifted share")
        add5("d5_xq_sh5_minus_sh60_rk", cs_rank_pct(xq_sh5 - xq_sh60, trad_e), "Xueqiu 5d minus 60d share delta rank"); del xq_sh60

        xq_c5 = rolling_sum(xq_c, 5, min_p=1); xq_c20 = rolling_sum(xq_c, 20, min_p=1)
        del xq_c; ds.pop("ret_xq_cnt", None)

        xq_esh5, _ = _share_and_cov(ds["ret_xq_eng"], 5, 80); add5("d5_xq_engage_share_5d", xq_esh5, "Xueqiu 5d engagement-weighted share"); del xq_esh5
        xq_esh20, _ = _share_and_cov(ds["ret_xq_eng"], 20, 150); add5("d5_xq_engage_share_20d", xq_esh20, "Xueqiu 20d engagement-weighted share"); del xq_esh20
        xq_eng5 = rolling_sum(ds["ret_xq_eng"], 5, min_p=1); add5("d5_xq_engage_per_post_5d", np.where(xq_c5 > 0, xq_eng5 / np.maximum(xq_c5, 1.0), np.nan), "Xueqiu engagement quality per post"); del xq_eng5
        ds.pop("ret_xq_eng", None)

        xq_mu60 = lag_mat(rolling_mean(xq_sh5, 60, min_p=15), 1)
        xq_sd60 = np.maximum(lag_mat(rolling_std(xq_sh5, 60, min_p=15), 1), np.float32(1e-4))
        xq_z60 = np.where(np.isfinite(xq_sh5) & np.isfinite(xq_mu60), (xq_sh5 - xq_mu60) / xq_sd60, np.nan).astype(np.float32)
        add5("d5_xq_z_60d", xq_z60, "Xueqiu 5d share Z-score vs 60d")
        add5("d5_xq_overheat_rev_neg_z", -np.maximum(xq_z60, 0.0), "Negated Xueqiu extreme crowding Z (anti-overheat)")
        del xq_z60, xq_sd60
        xq_surge_5v60 = np.where(np.isfinite(xq_sh5) & np.isfinite(xq_mu60), (xq_sh5 + np.float32(1e-4)) / (xq_mu60 + np.float32(1e-4)), np.nan).astype(np.float32)
        add5("d5_xq_surge_5v60", xq_surge_5v60, "Xueqiu 5d/60d share surge")
        ds.put("rk_xq_sg5v60", cs_rank_pct(xq_surge_5v60, trad_e)); del xq_mu60, xq_surge_5v60
        xq_mu120 = lag_mat(rolling_mean(xq_sh5, 120, min_p=25), 1)
        add5("d5_xq_surge_5v120", np.where(np.isfinite(xq_sh5) & np.isfinite(xq_mu120), (xq_sh5 + np.float32(1e-4)) / (xq_mu120 + np.float32(1e-4)), np.nan).astype(np.float32), "Xueqiu 5d/120d share surge")
        del xq_mu120, xq_sh5

        xq_p5 = rolling_sum(ds["ret_xq_pos"], 5, min_p=1); xq_n5 = rolling_sum(ds["ret_xq_neg"], 5, min_p=1)
        xq_sent5 = np.where(xq_ok5, (xq_p5 - xq_n5) / np.maximum(xq_c5 + 1.0, 1.0), np.nan).astype(np.float32)
        add5("d5_xq_sent_5d", xq_sent5, "Xueqiu 5d bullish minus panic sentiment")
        del xq_p5, xq_n5, xq_c5, xq_ok5
        xq_p20 = rolling_sum(ds["ret_xq_pos"], 20, min_p=1); xq_n20 = rolling_sum(ds["ret_xq_neg"], 20, min_p=1)
        ds.pop("ret_xq_pos", None); ds.pop("ret_xq_neg", None)
        xq_panic20 = np.where(xq_ok20, xq_n20 / np.maximum(xq_c20 + 1.0, 1.0), np.nan).astype(np.float32)
        add5("d5_xq_panic_ratio_20d", xq_panic20, "Xueqiu 20d panic/despair post ratio")
        ds.put("rk_xq_panic20", cs_rank_pct(xq_panic20, trad_e)); del xq_panic20
        xq_sent_turn = (xq_sent5 - np.where(xq_ok20, (xq_p20 - xq_n20) / np.maximum(xq_c20 + 1.0, 1.0), np.nan)).astype(np.float32)
        add5("d5_xq_sent_turnaround", xq_sent_turn, "Xueqiu 5d sentiment minus 20d sentiment inflection")
        ds.put("rk_xq_sent_turn", cs_rank_pct(xq_sent_turn, trad_e))
        del xq_p20, xq_n20, xq_c20, xq_ok20, xq_sent5, xq_sent_turn
        ds._lru.clear(); gc.collect()

        # Guba shares + Z + sentiment
        gb_c = ds["ret_gb_cnt"]
        gb_sh5, gb_ok5 = _share_and_cov(gb_c, 5, 100); add5("d5_gb_share_5d", gb_sh5, "Guba 5d de-drifted share (coverage-gated)"); add5("d5_gb_ice_point_neg_sh5", -gb_sh5, "Negated Guba 5d share (anti-retail-mob)"); ds.put("gb_sh5", gb_sh5)
        add5("d5_xq_minus_gb_smart_gap", cs_rank_pct(ds["xq_sh5"], trad_e) - np.nan_to_num(cs_rank_pct(gb_sh5, trad_e), nan=0.5), "Xueqiu smart-money share minus Guba retail noise")
        gb_sh20, _ = _share_and_cov(gb_c, 20, 100); add5("d5_gb_share_20d", gb_sh20, "Guba 20d de-drifted share (coverage-gated)"); ds.put("gb_sh20", gb_sh20); del gb_sh20
        gb_c5 = rolling_sum(gb_c, 5, min_p=1)
        del gb_c; ds.pop("ret_gb_cnt", None)
        gb_rsh5, _ = _share_and_cov(ds["ret_gb_read"], 5, 100); add5("d5_gb_read_share_5d", gb_rsh5, "Guba 5d read+comment weighted share"); del gb_rsh5
        gb_rsh20, _ = _share_and_cov(ds["ret_gb_read"], 20, 100); add5("d5_gb_read_share_20d", gb_rsh20, "Guba 20d read+comment weighted share"); del gb_rsh20
        ds.pop("ret_gb_read", None)

        gb_mu60 = lag_mat(rolling_mean(gb_sh5, 60, min_p=15), 1)
        gb_sd60 = np.maximum(lag_mat(rolling_std(gb_sh5, 60, min_p=15), 1), np.float32(1e-4))
        add5("d5_gb_z_60d", np.where(np.isfinite(gb_sh5) & np.isfinite(gb_mu60), (gb_sh5 - gb_mu60) / gb_sd60, np.nan).astype(np.float32), "Guba 5d share Z-score vs 60d")
        add5("d5_gb_surge_5v60", np.where(np.isfinite(gb_sh5) & np.isfinite(gb_mu60), (gb_sh5 + np.float32(1e-4)) / (gb_mu60 + np.float32(1e-4)), np.nan).astype(np.float32), "Guba 5d/60d share surge")
        del gb_sh5, gb_mu60, gb_sd60

        gb_p5 = rolling_sum(ds["ret_gb_pos"], 5, min_p=1); gb_n5 = rolling_sum(ds["ret_gb_neg"], 5, min_p=1)
        ds.pop("ret_gb_pos", None); ds.pop("ret_gb_neg", None)
        add5("d5_gb_sent_5d", np.where(gb_ok5, (gb_p5 - gb_n5) / np.maximum(gb_c5 + 1.0, 1.0), np.nan).astype(np.float32), "Guba 5d bullish minus panic title polarity")
        gb_panic5 = np.where(gb_ok5, gb_n5 / np.maximum(gb_c5 + 1.0, 1.0), np.nan).astype(np.float32)
        add5("d5_gb_panic_ratio_5d", gb_panic5, "Guba 5d panic/despair ratio (capitulation)")
        add5("d5_gb_panic_x_prevldr", cs_rank_pct(gb_panic5, trad_e) * ds["rk_mr40"], "Guba despair x prev-wave leader")
        del gb_p5, gb_n5, gb_c5, gb_ok5, gb_panic5
        ds._lru.clear(); gc.collect()

        # Community DB + Blended shares
        cm_c = ds["ret_cm_cnt"]
        cm_sh5, _ = _share_and_cov(cm_c, 5, 50)
        cm_sh20, _ = _share_and_cov(cm_c, 20, 50)
        del cm_c; ds.pop("ret_cm_cnt", None)
        add5("d5_comm_share_5d", cm_sh5, "Community DB 5d de-drifted share")
        add5("d5_comm_share_20d", cm_sh20, "Community DB 20d de-drifted share")

        def _blend_share(s_xq: np.ndarray, s_gb: np.ndarray, s_cm: np.ndarray) -> np.ndarray:
            num = np.nan_to_num(s_xq, nan=0.0) + np.nan_to_num(s_gb, nan=0.0) + np.nan_to_num(s_cm, nan=0.0)
            den = np.isfinite(s_xq).astype(np.float32) + np.isfinite(s_gb).astype(np.float32) + np.isfinite(s_cm).astype(np.float32)
            return np.where(den > 0, num / np.maximum(den, 1.0), np.nan).astype(np.float32)

        ret_sh5_blend = _blend_share(ds["xq_sh5"], ds["gb_sh5"], cm_sh5); ds.pop("xq_sh5", None); ds.pop("gb_sh5", None); del cm_sh5
        add5("d5_blend_retail_share_5d", ret_sh5_blend, "Multi-source blended 5d retail share")
        ds.put("rk_ret_sh5", cs_rank_pct(ret_sh5_blend, trad_e))
        ret_sh20_blend = _blend_share(ds["xq_sh20"], ds["gb_sh20"], cm_sh20); ds.pop("xq_sh20", None); ds.pop("gb_sh20", None); del cm_sh20
        add5("d5_blend_retail_share_20d", ret_sh20_blend, "Multi-source blended 20d retail share")
        rk_ret_sh20 = cs_rank_pct(ret_sh20_blend, trad_e)
        add5("d5_blend_retail_ice_20d", np.float32(1.0) - rk_ret_sh20, "Retail ice-point rank (1 - blended 20d share pct)")
        ds.put("rk_ret_sh20", rk_ret_sh20); del rk_ret_sh20
        add5("d5_blend_sh5_minus_sh20_rk", cs_rank_pct(ret_sh5_blend - ret_sh20_blend, trad_e), "Blended retail 5d minus 20d share acceleration")
        del ret_sh5_blend, ret_sh20_blend
        ds._lru.clear(); gc.collect()

        # SW2 retail crowding from pit_flash_ir_industry_heat
        heat = pd.read_parquet(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet", columns=["trade_date", "theme_layer", "theme_id", "retail_sector_share", "retail_lag_z", "retail_lag_pct_rank"])
        heat = heat[(heat["trade_date"] <= cutoff) & (heat["theme_layer"] == "SW2")].copy()
        d_ev_i = ctx["d_ev_to_i"]
        sw2_to_id = {nm: idx for idx, nm in enumerate(vocab["sw2"])}
        heat["di"] = heat["trade_date"].map(d_ev_i).fillna(-1).astype(np.int32)
        heat["ki"] = heat["theme_id"].map(sw2_to_id).fillna(-1).astype(np.int32)
        heat = heat[(heat["di"] >= 0) & (heat["ki"] >= 0)]
        K_sw2 = len(vocab["sw2"]) + 1
        sw2_idx = np.where((sw2_e >= 0) & (sw2_e < len(vocab["sw2"])), sw2_e, len(vocab["sw2"])).astype(np.int16)
        rows_t = np.arange(T_ev, dtype=np.int16)[:, None]
        def _sw2_h(col: str) -> np.ndarray:
            m = np.full((T_ev, K_sw2), np.nan, dtype=np.float32)
            m[heat["di"].to_numpy(np.int32), heat["ki"].to_numpy(np.int32)] = heat[col].to_numpy(np.float32)
            return m[rows_t, sw2_idx]
        add5("d5_sw2_retail_share", _sw2_h("retail_sector_share"), "SW2 sector retail share")
        sw2_rlz = _sw2_h("retail_lag_z")
        add5("d5_sw2_retail_lag_z", sw2_rlz, "SW2 sector retail lag Z")
        add5("d5_sw2_retail_ice_neg_z", -sw2_rlz, "Negated SW2 retail lag Z (sector retail silent)"); del sw2_rlz
        sw2_rlrk = _sw2_h("retail_lag_pct_rank")
        add5("d5_sw2_retail_ice_pct", np.float32(1.0) - sw2_rlrk, "SW2 retail ice-point percentile (1 - retail_lag_pct)")
        del heat, sw2_idx

        add5("d5_stk_minus_sw2_retail_rk", ds["rk_ret_sh5"] - sw2_rlrk, "Stock retail share rank minus SW2 retail rank")
        add5("d5_ice_xq_x_amt_spike", (np.float32(1.0) - ds["rk_xq_sh20"]) * ds["rk_spk"], "Xueqiu ice-point x T0 volume spike")
        add5("d5_ice_blend_x_amt_spike", (np.float32(1.0) - ds["rk_ret_sh20"]) * ds["rk_spk"], "Blended retail ice-point x T0 volume spike")
        add5("d5_ice_sw2_x_amt_spike", (np.float32(1.0) - sw2_rlrk) * ds["rk_spk"], "SW2 retail ice-point x T0 volume spike")
        ds.put("tmp_ldr", (np.float32(0.4) * ds["rk_mr40"] + np.float32(0.35) * ds["rk_dd60"] + np.float32(0.25) * ds["rk_fund"]).astype(np.float32))
        add5("d5_ice_xq_x_prevldr", (np.float32(1.0) - ds["rk_xq_sh20"]) * ds["tmp_ldr"], "Xueqiu ice-point x prev_leader")
        add5("d5_ice_sw2_x_prevldr", (np.float32(1.0) - sw2_rlrk) * ds["tmp_ldr"], "SW2 retail ice-point x prev_leader")
        ds.pop("tmp_ldr", None)
        add5("d5_ice_xq_x_ir_surge", (np.float32(1.0) - ds["rk_xq_sh20"]) * ds["rk_ir_surge"], "Xueqiu ice-point x IR institutional surge (smart-first)")
        add5("d5_ice_sw2_x_ir_auth", (np.float32(1.0) - sw2_rlrk) * ds["rk_net_auth"], "SW2 retail ice-point x IR hard-verify authenticity")
        add5("d5_ice_xq_x_dd60_r1", (np.float32(1.0) - ds["rk_xq_sh20"]) * np.float32(0.5) * (ds["rk_dd60"] + ds["rk_r1"]), "Xueqiu neglected oversold stock launching on T0")
        add5("d5_ice_sw2_x_dd60_r1", (np.float32(1.0) - sw2_rlrk) * np.float32(0.5) * (ds["rk_dd60"] + ds["rk_r1"]), "SW2 retail-silent oversold stock launching on T0")
        add5("d5_xq_turn_inflect_x_spk", ds["rk_xq_sg5v60"] * ds["rk_spk"], "Xueqiu 5v60 buzz inflection x T0 volume spike")
        add5("d5_xq_quiet_before_storm", np.where(ds["rk_xq_sh20"] <= 0.35, np.float32(1.0), np.float32(0.2)) * ds["rk_spk"] * ds["rk_dd60"], "Low 20d Xueqiu crowd + T0 vol breakout + dd60")
        add5("d5_overheat_crowd_avoid_rk", np.float32(1.0) - np.where(ds["rk_ret_sh5"] >= 0.90, ds["rk_ret_sh5"], np.float32(0.0)), "Avoid top-10% retail-crowded chasing penalty")
        add5("d5_overheat_x_non_oversold_pen", -ds["rk_ret_sh5"] * (np.float32(1.0) - ds["rk_dd60"]), "Retail crowded + non-oversold danger penalty")
        add5("d5_panic_despair_x_dd60", ds["rk_xq_panic20"] * ds["rk_dd60"], "Xueqiu despair/panic chatter x deep dd60 (capitulation)")
        add5("d5_panic_despair_x_spk", ds["rk_xq_panic20"] * ds["rk_spk"], "Xueqiu panic chatter x T0 absorption spike")
        add5("d5_sent_turn_x_r1", ds["rk_xq_sent_turn"] * ds["rk_r1"], "Xueqiu sentiment turnaround x T0 return")
        add5("d5_xq_vs_fund_stealth", ds["rk_fund"] * (np.float32(1.0) - ds["rk_xq_sh20"]), "High mutual fund ownership + low retail Xueqiu attention")
        add5("d5_xq_vs_roe_stealth", ds["rk_roe"] * (np.float32(1.0) - ds["rk_xq_sh20"]), "High ROE quality + low retail Xueqiu attention")
        add5("d5_xq_vs_20cm_stealth", (np.float32(0.4) + np.float32(0.6) * is_20_e) * (np.float32(1.0) - ds["rk_xq_sh20"]) * ds["rk_dd60"], "20cm neglected by Xueqiu + dd60")
        add5("d5_sw2_ice_x_20cm_spk", (np.float32(1.0) - sw2_rlrk) * is_20_e * ds["rk_spk"], "SW2 retail silent x 20cm vol spike")
        add5("d5_sw2_ice_x_cl10_spk", (np.float32(1.0) - sw2_rlrk) * (np.float32(0.5) + np.float32(0.3) * cl10_1d) * ds["rk_spk"], "SW2 retail ice x policy cluster x T0 spike")
        add5("d5_d5_crowd_composite", np.float32(0.35) * (np.float32(1.0) - ds["rk_xq_sh20"]) * ds["rk_spk"] + np.float32(0.35) * (np.float32(1.0) - sw2_rlrk) * ds["rk_dd60"] + np.float32(0.30) * ds["rk_fund"] * (np.float32(1.0) - ds["rk_ret_sh20"]), "Domain 5 composite retail ice-point reversal & stealth entry")

        del sw2_rlrk
        ds._lru.clear(); gc.collect()
        print(f"[Part2 D5] Done 60 Retail Crowd factors in {time.time()-t2:.1f}s | total={len(collector.registry)}", flush=True)
    finally:
        ds.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--mode", default="slice", choices=["slice", "cache_selected"])
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--keep-json", default="")
    args = ap.parse_args()

    cutoff = args.cutoff.strip() or None
    ctx = load_grid_context(cutoff=cutoff)

    if args.mode == "slice":
        base = np.load(W2B_DIR / "w2b_eval_base.npz")
        u_dates = [str(d) for d in base["union_dates"]]
        if cutoff is not None:
            u_dates = [d for d in u_dates if d <= cutoff]
        ev_idxs = np.array([ctx["d_ev_to_i"][d] for d in u_dates], dtype=np.int32)
        out_dir = Path(args.out_dir) if args.out_dir else TMP_SLICE_DIR
    else:
        ev_idxs = None
        out_dir = Path(args.out_dir)

    keep_names = None
    if args.keep_json:
        keep_names = set(json.load(open(args.keep_json, encoding="utf-8")))

    collector = FactorCollector(mode=args.mode, out_dir=out_dir, eval_ev_indices=ev_idxs, keep_names=keep_names)
    generate_domain3_4_5(ctx, collector)
    check_mem("w2b_part2_done")
    if args.mode == "slice" and cutoff is None:
        with open(W2B_DIR / "_part2_manifest.json", "w", encoding="utf-8") as f:
            json.dump(collector.registry, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
