#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p3_b4_concept.py
Domain 4 (`B4_Concept_MainOp_2ndCurve`, 96 factors, `ALT_5Y_2021_2026`):
  - Strictly PIT 2016-2020 = NaN (`add_21`, zero pre-2021 zero-filling!)
  - Sources: `a_concept_business_pit.parquet` (ONLY `pit_avail_date <= T-1`, NEVER `report_date`,
    `last_seen_date`, `total_appear_days`, or `is_emerging_year_add`!) + `cninfo_ir_qa_5y_pit.db` (`<= T 15:00`)
  - Key mechanics:
    * Main business product mix inflection & 2nd-curve share (`new_product_share >= 30%`, mix jump, GM upgrade)
    * Low-position KPL first concept addition (`KPL_CONCEPT_FIRST_ADD_PIT` x 250d low-pos / breakout)
    * Causal product-to-concept match (`match_concept_to_products` using PIT `MAINOP_PRODUCT_PIT` ONLY!)
    * Broker `IR_REPORT_CONCEPT_MENTION_PIT` + CNINFO IR QA 2nd-curve/capacity-ramp frequency acceleration
    * Cross-concept confirmation filtered by liquidity/trend (anti pure junk concept pump)
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import (
    DATA_DIR,
    RAW_CACHE_FULL,
    S3_W2B_DIR,
    TMP_SLICE_DIR,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    load_arr,
    load_raw_ctx,
    map_pub_dt_to_idx,
    match_concept_to_products,
    rolling_sum,
    sqlite_ro,
    within_group_rank_pct,
)

SECOND_CURVE_RE = re.compile(r"第二曲线|新产品|量产|放量|产能爬坡|定点|中标|认证通过|导入|出海|订单暴增|新业务|国产替代")
GENERIC_PRODS = frozenset({"其他", "其他业务", "其他主营业务", "未分类", "补充", "小计", "抵消", "内部抵消"})


def _build_concept_and_mainop_mats(ctx: dict, rel_21: np.ndarray) -> dict[str, np.ndarray]:
    cutoff = str(ctx["cutoff"])
    dates_ev = ctx["dates_ev"]
    i21 = ctx["i21_ev"]
    dates_21 = dates_ev[i21:]
    T21, N = len(dates_21), ctx["N"]
    M21 = len(rel_21)
    c6_map = ctx["c6_to_j"]

    buf_i0 = max(0, i21 - 260)
    dates_buf = dates_ev[buf_i0:]
    T_buf = len(dates_buf)
    sl_21 = i21 - buf_i0
    sel_buf = sl_21 + rel_21

    # STRICTLY read ONLY causal columns — NEVER report_date, last_seen_date, total_appear_days, is_emerging_year_add!
    safe_cols = ["record_type", "pit_avail_date", "code", "item_name", "revenue_pct", "gross_margin", "mainop_type"]
    df = pq.read_table(DATA_DIR / "a_concept_business_pit.parquet", columns=safe_cols).to_pandas()
    df["pit_avail_date"] = df["pit_avail_date"].astype(str).str.slice(0, 10)
    df = df[df["pit_avail_date"] <= cutoff].copy()
    df["ji"] = df["code"].astype(str).str.zfill(6).map(c6_map).fillna(-1).astype(np.int32)
    df = df[df["ji"] >= 0].copy()

    # Enforce pit_avail_date <= T - 1: trading day t is strictly after pit_avail_date (`side="right"`!)
    avail_arr = df["pit_avail_date"].to_numpy(dtype=str)
    ei_buf = np.searchsorted(dates_buf, avail_arr, side="right").astype(np.int32)
    df["bi"] = ei_buf

    # --- A. MAINOP_PRODUCT_PIT evolving second-curve inflection ---
    df_m = df[df["record_type"] == "MAINOP_PRODUCT_PIT"].copy()
    prio_map = {"2": 0, "1": 1, "3": 2}
    df_m["prio"] = df_m["mainop_type"].astype(str).map(prio_map).fillna(3).astype(np.int8)
    df_m = df_m.sort_values(["ji", "bi", "prio"])

    # Output T21 matrices (forward-filled causally from PIT snapshots)
    new_prod_shr = np.full((T21, N), np.nan, dtype=np.float32)
    sec_jump = np.full((T21, N), np.nan, dtype=np.float32)
    mix_churn = np.full((T21, N), np.nan, dtype=np.float32)
    top1_shr = np.full((T21, N), np.nan, dtype=np.float32)
    hhi_prod = np.full((T21, N), np.nan, dtype=np.float32)
    n_prods = np.full((T21, N), np.nan, dtype=np.float32)
    top_gm = np.full((T21, N), np.nan, dtype=np.float32)
    gm_chg = np.full((T21, N), np.nan, dtype=np.float32)
    days_since_shift = np.full((T21, N), 250.0, dtype=np.float32)

    # Also track causal product tuples per stock at event times for KPL matching
    stock_prod_timeline: dict[int, list[tuple[int, list[tuple[str, float]]]]] = defaultdict(list)

    for j, grp in df_m.groupby("ji", sort=False):
        j = int(j)
        prev_map: dict[str, float] = {}
        prev_w_gm: float | None = None
        last_big_bi = -1000
        snaps_b = []
        for bi_val, sg in grp.groupby("bi", sort=True):
            bi_int = int(bi_val)
            best_prio = int(sg["prio"].min())
            sg_p = sg[sg["prio"] == best_prio]
            cur_map: dict[str, float] = {}
            cur_gm_num, cur_gm_den = 0.0, 0.0
            prods_list: list[tuple[str, float]] = []
            for it, rpct, gm_v in zip(sg_p["item_name"], sg_p["revenue_pct"], sg_p["gross_margin"]):
                nm = str(it or "").strip()
                if not nm or nm in GENERIC_PRODS or nm.startswith("减"):
                    continue
                pct = float(rpct) if pd.notna(rpct) else 0.0
                if pct > 1.5:
                    pct = pct / 100.0
                pct = float(np.clip(pct, 0.0, 1.0))
                if pct <= 0.0:
                    continue
                cur_map[nm] = cur_map.get(nm, 0.0) + pct
                prods_list.append((nm, pct))
                if pd.notna(gm_v) and np.isfinite(float(gm_v)):
                    gval = float(gm_v) / 100.0 if abs(float(gm_v)) > 2.0 else float(gm_v)
                    cur_gm_num += pct * np.clip(gval, -1.0, 1.0)
                    cur_gm_den += pct
            if not cur_map:
                continue
            stock_prod_timeline[j].append((bi_int, prods_list))
            vals = sorted(cur_map.values(), reverse=True)
            t1 = vals[0]
            hhi = float(sum(v * v for v in vals))
            npd = float(len(vals))
            w_gm = (cur_gm_num / cur_gm_den) if cur_gm_den > 0.1 else np.nan
            if prev_map:
                new_shr = sum(v for k, v in cur_map.items() if prev_map.get(k, 0.0) < 0.05 and v >= 0.05)
                jmp = max((v - prev_map.get(k, 0.0) for k, v in cur_map.items()), default=0.0)
                all_keys = set(cur_map) | set(prev_map)
                churn = 0.5 * sum(abs(cur_map.get(k, 0.0) - prev_map.get(k, 0.0)) for k in all_keys)
                dg = (w_gm - prev_w_gm) if (np.isfinite(w_gm) and prev_w_gm is not None) else 0.0
            else:
                new_shr, jmp, churn, dg = 0.0, 0.0, 0.0, 0.0
            if new_shr >= 0.15 or jmp >= 0.15:
                last_big_bi = bi_int
            prev_map = cur_map
            if np.isfinite(w_gm):
                prev_w_gm = w_gm
            snaps_b.append((bi_int, new_shr, jmp, churn, t1, hhi, npd, w_gm, dg, last_big_bi))

        if not snaps_b:
            continue
        for idx_s, tup in enumerate(snaps_b):
            b0 = tup[0]
            b1 = snaps_b[idx_s + 1][0] if idx_s + 1 < len(snaps_b) else T_buf
            if b1 <= sl_21 or b0 >= T_buf:
                continue
            e0 = max(0, b0 - sl_21)
            e1 = min(T21, b1 - sl_21)
            if e0 >= e1:
                continue
            new_prod_shr[e0:e1, j] = tup[1]
            sec_jump[e0:e1, j] = tup[2]
            mix_churn[e0:e1, j] = tup[3]
            top1_shr[e0:e1, j] = tup[4]
            hhi_prod[e0:e1, j] = tup[5]
            n_prods[e0:e1, j] = tup[6]
            if np.isfinite(tup[7]):
                top_gm[e0:e1, j] = tup[7]
            gm_chg[e0:e1, j] = tup[8]
            if tup[9] >= -100:
                days_since_shift[e0:e1, j] = (np.arange(e0 + sl_21, e1 + sl_21, dtype=np.float32) - float(tup[9]))

    # --- B. KPL_CONCEPT_FIRST_ADD_PIT & IR_REPORT_CONCEPT_MENTION_PIT (strict pit_avail_date <= T-1) ---
    df_kpl = df[df["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"]
    df_ir = df[df["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"]

    kpl_d = np.zeros((T_buf, N), dtype=np.float32)
    kpl_match_d = np.zeros((T_buf, N), dtype=np.float32)
    kpl_cum = np.zeros((T21, N), dtype=np.float32)
    ir_m_d = np.zeros((T_buf, N), dtype=np.float32)

    # Precompute causal product lookup for KPL event dates
    def _lookup_prods(j_idx: int, bi_val: int) -> list[tuple[str, float]]:
        tl = stock_prod_timeline.get(j_idx)
        if not tl:
            return []
        res = []
        for b_snap, plist in tl:
            if b_snap <= bi_val:
                res = plist
            else:
                break
        return res

    for j_val, bi_val, it_name in zip(df_kpl["ji"], df_kpl["bi"], df_kpl["item_name"]):
        b_int = int(bi_val)
        j_int = int(j_val)
        if 0 <= b_int < T_buf:
            kpl_d[b_int, j_int] += 1.0
            prods_at_t = _lookup_prods(j_int, b_int)
            if prods_at_t:
                kpl_match_d[b_int, j_int] = max(kpl_match_d[b_int, j_int], match_concept_to_products(str(it_name), prods_at_t))
        if b_int < T_buf:
            e0 = max(0, b_int - sl_21)
            if e0 < T21:
                kpl_cum[e0:, j_int] += 1.0

    for j_val, bi_val in zip(df_ir["ji"], df_ir["bi"]):
        b_int = int(bi_val)
        if 0 <= b_int < T_buf:
            ir_m_d[b_int, int(j_val)] += 1.0

    del df, df_m, df_kpl, df_ir, stock_prod_timeline
    gc.collect()

    kpl_5 = rolling_sum(kpl_d, 5, min_p=1)[sel_buf]
    kpl_20 = rolling_sum(kpl_d, 20, min_p=1)[sel_buf]
    kpl_60 = rolling_sum(kpl_d, 60, min_p=1)[sel_buf]
    kpl_120 = rolling_sum(kpl_d, 120, min_p=1)[sel_buf]
    kpl_match_60 = pd.DataFrame(kpl_match_d).rolling(60, min_periods=1).max().to_numpy(np.float32)[sel_buf]
    kpl_match_250 = pd.DataFrame(kpl_match_d).rolling(250, min_periods=1).max().to_numpy(np.float32)[sel_buf]
    ir_m_20 = rolling_sum(ir_m_d, 20, min_p=1)[sel_buf]
    ir_m_60 = rolling_sum(ir_m_d, 60, min_p=1)[sel_buf]
    ir_m_180 = rolling_sum(ir_m_d, 180, min_p=1)[sel_buf]
    del kpl_d, kpl_match_d, ir_m_d

    # --- C. CNINFO IR QA Second-Curve & Concept Mentions (<= T 15:00) ---
    qa_2nd_d = np.zeros((T_buf, N), dtype=np.float32)
    qa_tot_d = np.zeros((T_buf, N), dtype=np.float32)
    conn = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    cur = conn.execute(
        "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa "
        "WHERE substr(pub_datetime_cst,1,10) <= ? AND fetch_status='DONE'",
        (cutoff,),
    )
    rows = cur.fetchmany(3000)
    while rows:
        pdts = np.array([r[1] or "" for r in rows], dtype=object)
        eod_buf = map_pub_dt_to_idx(pdts, dates_buf, "15:00:00")
        for i, (c6, _pdt, title, full_text) in enumerate(rows):
            bi_q = int(eod_buf[i])
            if bi_q < 0 or bi_q >= T_buf:
                continue
            cj = c6_map.get(str(c6).zfill(6))
            if cj is None:
                continue
            qa_tot_d[bi_q, cj] += 1.0
            txt = f"{title or ''}\n{(full_text or '')[:1200]}"
            if SECOND_CURVE_RE.search(txt):
                qa_2nd_d[bi_q, cj] += 1.0
        rows = cur.fetchmany(3000)
    conn.close()

    qa_2nd_20 = rolling_sum(qa_2nd_d, 20, min_p=1)[sel_buf]
    qa_2nd_60 = rolling_sum(qa_2nd_d, 60, min_p=1)[sel_buf]
    qa_tot_20 = rolling_sum(qa_tot_d, 20, min_p=1)[sel_buf]
    qa_tot_60 = rolling_sum(qa_tot_d, 60, min_p=1)[sel_buf]
    del qa_2nd_d, qa_tot_d
    gc.collect()

    return {
        "new_prod_shr": new_prod_shr[rel_21], "sec_jump": sec_jump[rel_21], "mix_churn": mix_churn[rel_21],
        "top1_shr": top1_shr[rel_21], "hhi_prod": hhi_prod[rel_21], "n_prods": n_prods[rel_21],
        "top_gm": top_gm[rel_21], "gm_chg": gm_chg[rel_21], "days_since_shift": days_since_shift[rel_21],
        "kpl_5": kpl_5, "kpl_20": kpl_20, "kpl_60": kpl_60, "kpl_120": kpl_120,
        "kpl_cum": kpl_cum[rel_21], "kpl_match_60": kpl_match_60, "kpl_match_250": kpl_match_250,
        "ir_m_20": ir_m_20, "ir_m_60": ir_m_60, "ir_m_180": ir_m_180,
        "qa_2nd_20": qa_2nd_20, "qa_2nd_60": qa_2nd_60, "qa_tot_20": qa_tot_20, "qa_tot_60": qa_tot_60,
    }


def build_domain4_concept(
    ctx: dict,
    collector: FactorCollector,
    out_idx: np.ndarray | None = None,
) -> None:
    t0 = time.time()
    i21 = ctx["i21_ev"]
    T_ev, N = ctx["T_ev"], ctx["N"]
    assert out_idx is not None
    M_tot = len(out_idx)
    mask21 = out_idx >= i21
    idx_21 = out_idx[mask21]
    rel_21 = idx_21 - i21
    M21 = len(rel_21)
    if M21 == 0:
        empty = np.full((M_tot, N), np.nan, dtype=np.float32)
        for nm in sorted(collector.keep_names or ()):
            if nm.startswith("b4_"):
                collector.add(nm, "B4_Concept_MainOp_2ndCurve", empty, coverage_tier="ALT_5Y_2021_2026", coverage_start_date="2021-01-04")
        return

    print(f"[S3-W2B-B4] Building Domain 4 (B4_Concept_MainOp_2ndCurve, 96 factors, M21={M21})...", flush=True)

    d = _build_concept_and_mainop_mats(ctx, rel_21)

    ht = load_arr(ctx, "has_trade", out_idx=idx_21) > 0
    is_st = load_arr(ctx, "is_st", out_idx=idx_21) > 0
    dl = load_arr(ctx, "days_listed", out_idx=idx_21) >= 60
    rc = load_arr(ctx, "raw_close", out_idx=idx_21)
    a20 = load_arr(ctx, "amt20_yi", out_idx=idx_21)
    trad = ht & (~is_st) & dl & (rc >= 1.2) & np.isfinite(a20) & (a20 >= 2.0)
    del ht, is_st, dl

    sw2_21 = load_arr(ctx, "sw2_id", out_idx=idx_21).astype(np.int32)
    ac = load_arr(ctx, "adj_close", out_idx=idx_21)
    ma20 = load_arr(ctx, "ma20", out_idx=idx_21)
    ma60 = load_arr(ctx, "ma60", out_idx=idx_21)
    p120 = load_arr(ctx, "pos_120d", out_idx=idx_21)
    p250 = load_arr(ctx, "pos_250d", out_idx=idx_21)
    dhi120 = load_arr(ctx, "dist_high_120d", out_idx=idx_21)
    dhi250 = load_arr(ctx, "dist_high_250d", out_idx=idx_21)
    r20 = load_arr(ctx, "ret_20d", out_idx=idx_21)
    r60 = load_arr(ctx, "ret_60d", out_idx=idx_21)
    amtr = load_arr(ctx, "amt_ratio_20d", out_idx=idx_21)
    a5v20 = load_arr(ctx, "amt5_vs_amt20", out_idx=idx_21)
    trn20 = load_arr(ctx, "turn_20d", out_idx=idx_21)
    vol60 = load_arr(ctx, "vol_60d", out_idx=idx_21)
    pe_ttm = load_arr(ctx, "peTTM_pit", out_idx=idx_21)

    bull_20_60 = np.where(trad & np.isfinite(ma20) & np.isfinite(ma60) & (ma20 > ma60) & (ac > ma60), 1.0, 0.0).astype(np.float32)
    del ac, ma20, ma60

    low_120 = np.clip(1.0 - p120, 0.0, 1.0).astype(np.float32)
    low_250 = np.clip(1.0 - p250, 0.0, 1.0).astype(np.float32)
    rk_low_vol = np.nan_to_num(1.0 - cs_rank_pct(vol60, trad), nan=0.5).astype(np.float32)
    rk_low_trn = np.nan_to_num(1.0 - cs_rank_pct(trn20, trad), nan=0.5).astype(np.float32)
    rk_shrink = np.nan_to_num(1.0 - cs_rank_pct(a5v20, trad), nan=0.5).astype(np.float32)
    rk_dhi120 = np.nan_to_num(cs_rank_pct(dhi120, trad), nan=0.5).astype(np.float32)
    rk_dhi250 = np.nan_to_num(cs_rank_pct(dhi250, trad), nan=0.5).astype(np.float32)
    rk_r60_in = np.nan_to_num(within_group_rank_pct(r60, sw2_21, trad, unk_id=-1), nan=0.5).astype(np.float32)
    rk_a20 = np.nan_to_num(cs_rank_pct(a20, trad), nan=0.5).astype(np.float32)
    non_junk = ((rc >= 3.0) & (np.nan_to_num(vol60, nan=0.5) < 0.70) & np.isfinite(pe_ttm) & (pe_ttm > 0) & (pe_ttm < 150)).astype(np.float32)
    liq_ok = np.clip(rk_a20 + 0.3, 0.3, 1.3).astype(np.float32)

    nps = np.nan_to_num(d["new_prod_shr"], nan=0.0)
    sjp = np.nan_to_num(d["sec_jump"], nan=0.0)
    mch = np.nan_to_num(d["mix_churn"], nan=0.0)
    t1s = np.nan_to_num(d["top1_shr"], nan=0.5)
    hhi = np.nan_to_num(d["hhi_prod"], nan=0.5)
    nprd = np.nan_to_num(d["n_prods"], nan=1.0)
    tgm = np.nan_to_num(d["top_gm"], nan=0.2)
    gmc = np.nan_to_num(d["gm_chg"], nan=0.0)
    dshift = np.exp(-np.clip(d["days_since_shift"], 0.0, 250.0) / 90.0).astype(np.float32)
    ge30 = (nps >= 0.30).astype(np.float32)
    ge15 = (nps >= 0.15).astype(np.float32)

    k5, k20, k60, k120, kcum = d["kpl_5"], d["kpl_20"], d["kpl_60"], d["kpl_120"], d["kpl_cum"]
    km60, km250 = d["kpl_match_60"], d["kpl_match_250"]
    im20, im60, im180 = d["ir_m_20"], d["ir_m_60"], d["ir_m_180"]
    qa2_20, qa2_60, qat_20, qat_60 = d["qa_2nd_20"], d["qa_2nd_60"], d["qa_tot_20"], d["qa_tot_60"]
    qa2_shr60 = np.where(qat_60 > 0, qa2_60 / np.maximum(qat_60, 1.0), 0.0).astype(np.float32)
    qa_acc = ((qat_20 / 20.0 + 0.02) / (qat_60 / 60.0 + 0.02) - 1.0).astype(np.float32)
    qa2_acc = ((qa2_20 / 20.0 + 0.01) / (qa2_60 / 60.0 + 0.01) - 1.0).astype(np.float32)
    im_acc = ((im20 / 20.0 + 0.01) / (im180 / 180.0 + 0.01) - 1.0).astype(np.float32)

    def _emit(nm: str, raw_mat: np.ndarray, desc: str, gr: str = "continuous") -> None:
        out_m = np.full((M_tot, N), np.nan, dtype=np.float32)
        if M21 > 0:
            out_m[mask21] = np.where(trad, raw_mat, np.nan).astype(np.float32)
        collector.add(
            nm, "B4_Concept_MainOp_2ndCurve", out_m,
            desc=desc, granularity=gr,
            coverage_tier="ALT_5Y_2021_2026", coverage_start_date="2021-01-04",
        )

    # === Group A (1..28): Main Business Structure Shift & 2nd-Curve Inflection (strict <= T-1) ===
    _emit("b4_c01_new_prod_share", np.where(np.isfinite(d["new_prod_shr"]), nps, np.nan), "New-product revenue share from latest PIT mainop snapshot")
    _emit("b4_c02_new_prod_ge30", ge30 * (0.5 + rk_dhi120), "Second-curve new product share >=30% x breakout proximity")
    _emit("b4_c03_new_prod_ge30_lowpos", ge30 * low_250, "Second-curve new product >=30% x 250d low-pos")
    _emit("b4_c04_new_prod_ge15_trend", ge15 * bull_20_60, "New product >=15% x MA20>MA60 uptrend")
    _emit("b4_c05_sec_prod_jump", sjp, "Max single-product revenue share jump vs prior PIT snapshot")
    _emit("b4_c06_sec_jump_x_dhi120", sjp * rk_dhi120, "Product share jump x 120d breakout proximity")
    _emit("b4_c07_sec_jump_x_lowpos", sjp * low_120, "Product share jump x 120d low-pos")
    _emit("b4_c08_mix_churn_x_trend", mch * bull_20_60, "Mainop product mix churn x uptrend")
    _emit("b4_c09_mix_churn_x_gm_up", mch * np.clip(gmc * 5.0, -1.0, 2.0), "Product mix shift paired with gross-margin upgrade")
    _emit("b4_c10_gm_upgrade_x_lowvol", gmc * rk_low_vol, "Mainop weighted gross-margin expansion x low vol")
    _emit("b4_c11_top_gm_x_new_prod", tgm * (0.3 + nps), "High gross margin x 2nd-curve expansion")
    _emit("b4_c12_shift_recency_decay", dshift * np.clip(nps + sjp, 0.0, 1.5), "Recency kernel (90d) of >=15% mainop shift")
    _emit("b4_c13_shift_recency_x_brk", dshift * rk_dhi250, "Recent mainop shift x 250d breakout")
    _emit("b4_c14_shift_recency_x_sw2_rs", dshift * rk_r60_in, "Recent mainop shift x intra-SW2 60d leader")
    _emit("b4_c15_hhi_sweet_zone", np.exp(-0.5 * ((hhi - 0.50) / 0.25) ** 2), "Product concentration HHI inverted-U sweet zone (focused 2-3 lines)")
    _emit("b4_c16_nprods_bell", np.exp(-0.5 * ((nprd - 4.0) / 2.5) ** 2), "Product line count inverted-U sweet bell")
    _emit("b4_c17_top1_share_sweet", np.exp(-0.5 * ((t1s - 0.55) / 0.25) ** 2) * (0.5 + gmc), "Top-1 product share sweet zone x GM expansion")
    _emit("b4_c18_2nd_curve_x_lowtrn", (nps + sjp) * rk_low_trn, "2nd-curve mainop share x low-turnover accumulation")
    _emit("b4_c19_2nd_curve_x_shrink", (nps + sjp) * rk_shrink, "2nd-curve mainop share x shrink-vol consolidation")
    _emit("b4_c20_2nd_curve_x_nonjunk", (nps + sjp) * non_junk, "2nd-curve mainop shift x fundamental quality non-junk")
    _emit("b4_c21_2nd_curve_x_amt_ignite", ge15 * cs_rank_pct(amtr, trad) * low_120, "2nd-curve >=15% x low-pos volume ignition")
    _emit("b4_c22_mix_shift_in_sw2", within_group_rank_pct(nps + sjp, sw2_21, trad, unk_id=-1), "Within-SW2 rank of 2nd-curve mainop transformation")
    _emit("b4_c23_gm_upgrade_in_sw2", within_group_rank_pct(gmc, sw2_21, trad, unk_id=-1), "Within-SW2 rank of mainop gross margin change")
    _emit("b4_c24_2nd_curve_x_r60", (nps + sjp) * cs_rank_pct(r60, trad), "2nd-curve mainop shift confirmed by 60d trend")
    _emit("b4_c25_anti_legacy_monolith", -(np.maximum(0.0, t1s - 0.85) * (nps == 0).astype(np.float32) * (gmc < 0).astype(np.float32)), "Shield against stagnant >85% single-legacy shrinking margin")
    _emit("b4_c26_2nd_curve_x_qa2", (0.5 + nps) * np.log1p(qa2_60) * non_junk, "PIT mainop 2nd-curve x IR QA 2nd-curve disclosures")
    _emit("b4_c27_2nd_curve_x_ir_mention", (0.5 + nps) * np.log1p(im60), "PIT mainop 2nd-curve x broker concept mention")
    _emit("b4_c28_mainop_master_score", (0.35 * cs_rank_pct(nps + sjp, trad) + 0.25 * dshift * rk_dhi120 + 0.20 * cs_rank_pct(gmc, trad) + 0.20 * non_junk).astype(np.float32), "Mainop 2nd-curve composite score")

    # === Group B (29..54): Low-Position KPL First Concept Addition & Anti-Junk Gate ===
    _emit("b4_c29_kpl_add_20d", k20, "KPL first concept additions in past 20d (<=T-1)")
    _emit("b4_c30_kpl_add_60d", k60, "KPL first concept additions in past 60d (<=T-1)")
    _emit("b4_c31_kpl_add_20d_low250", k20 * low_250, "Low-pos KPL first concept add 20d x (1 - pos250)")
    _emit("b4_c32_kpl_add_60d_low250", k60 * low_250, "Low-pos KPL first concept add 60d x (1 - pos250)")
    _emit("b4_c33_kpl_add_60d_brk120", k60 * rk_dhi120, "KPL first concept add 60d x 120d breakout proximity")
    _emit("b4_c34_kpl_add_60d_trend", k60 * bull_20_60, "KPL first concept add 60d x MA20>MA60 trend")
    _emit("b4_c35_kpl_add_nonjunk", (k20 + 0.5 * k60) * non_junk * liq_ok, "KPL concept add filtered by liquidity & PE>0 non-junk")
    _emit("b4_c36_kpl_add_lowpos_nonjunk", k60 * low_250 * non_junk, "Low-pos KPL first add x non-junk quality filter")
    _emit("b4_c37_kpl_add_5d_ignition", k5 * low_120 * bull_20_60, "Fresh 5d KPL first concept ignition x low-pos uptrend")
    _emit("b4_c38_kpl_add_amt_ignite", k20 * cs_rank_pct(amtr, trad) * low_250, "KPL first concept add 20d x low-pos volume surge")
    _emit("b4_c39_kpl_add_lowtrn", k60 * rk_low_trn * liq_ok, "KPL first add 60d x low-turnover institutional entry")
    _emit("b4_c40_kpl_add_lowvol", k60 * rk_low_vol * liq_ok, "KPL first add 60d x low-volatility steady trend")
    _emit("b4_c41_kpl_add_sw2_rs", k60 * rk_r60_in, "KPL first add 60d x intra-SW2 60d leader")
    _emit("b4_c42_kpl_real_match_60d", km60 * (0.5 + rk_dhi120), "Causal KPL-to-Mainop product match 60d x breakout")
    _emit("b4_c43_kpl_real_match_250d", km250 * low_250 * bull_20_60, "Causal KPL-to-Mainop real business match x low250 trend")
    _emit("b4_c44_kpl_real_match_nonjunk", km250 * non_junk * liq_ok, "Real mainop-backed concept match x non-junk")
    _emit("b4_c45_kpl_real_ge30_gate", (km60 >= 0.30).astype(np.float32) * (0.5 + rk_r60_in), "Binary >=30% mainop-backed KPL concept x SW2 RS")
    _emit("b4_c46_anti_pure_theme_junk", -(k20 * (km250 < 0.05).astype(np.float32) * (1.0 - non_junk) * cs_rank_pct(trn20, trad)), "Shield against zero-mainop junk concept turnover hype")
    _emit("b4_c47_anti_kpl_highpos_chase", -(k20 * np.maximum(0.0, np.nan_to_num(p120, nan=0.5) - 0.70)), "Shield against chasing KPL add at >70% 120d position")
    _emit("b4_c48_kpl_cum_sweet_bell", np.exp(-0.5 * ((np.clip(kcum, 0.0, 25.0) - 4.0) / 3.5) ** 2) * (kcum > 0).astype(np.float32), "Cumulative KPL concepts inverted-U sweet zone (focused 2-7)")
    _emit("b4_c49_kpl_cum_anti_serial_pumper", -np.maximum(0.0, kcum - 12.0) * (1.0 - non_junk), "Shield against >12-concept serial concept-chaser junk")
    _emit("b4_c50_kpl_accel_20v120", ((k20 / 20.0 + 0.01) / (k120 / 120.0 + 0.01) - 1.0) * low_250, "KPL concept addition acceleration 20v120 x low250")
    _emit("b4_c51_kpl_x_2nd_curve", (k60 > 0).astype(np.float32) * (nps + sjp) * liq_ok, "KPL concept addition backed by mainop 2nd curve")
    _emit("b4_c52_kpl_real_x_shrink", km60 * rk_shrink * bull_20_60, "Real mainop-backed KPL concept x shrink consolidation")
    _emit("b4_c53_kpl_add_clean_k", k60 * (0.5 + rk_low_vol) * non_junk, "KPL first add x low-vol non-junk")
    _emit("b4_c54_kpl_cum_x_2nd_curve", np.log1p(kcum) * np.clip(nps + sjp, 0.0, 1.0) * non_junk, "Concept ecosystem breadth x PIT 2nd-curve revenue shift")

    # === Group C (55..78): IR Report Concept Mention + CNINFO IR QA Acceleration ===
    _emit("b4_c55_ir_mention_20d", im20 * non_junk, "Broker report concept mentions 20d x non-junk")
    _emit("b4_c56_ir_mention_60d", im60 * non_junk, "Broker report concept mentions 60d x non-junk")
    _emit("b4_c57_ir_mention_acc", im_acc * liq_ok, "Broker concept mention acceleration 20v180")
    _emit("b4_c58_ir_mention_x_lowpos", im60 * low_250, "Broker concept mentions 60d x 250d low-pos")
    _emit("b4_c59_ir_mention_x_brk120", im60 * rk_dhi120 * liq_ok, "Broker concept mentions x 120d breakout")
    _emit("b4_c60_ir_mention_x_trend", im60 * bull_20_60 * non_junk, "Broker concept mentions x uptrend non-junk")
    _emit("b4_c61_ir_mention_sweet", np.exp(-0.5 * ((np.clip(im60, 0.0, 20.0) - 2.5) / 2.0) ** 2) * (im60 > 0).astype(np.float32), "Broker concept mention sweet zone (1-4 mentions)")
    _emit("b4_c62_qa_2nd_20d", qa2_20 * liq_ok, "CNINFO IR QA 2nd-curve/ramp disclosures 20d")
    _emit("b4_c63_qa_2nd_60d", qa2_60 * liq_ok, "CNINFO IR QA 2nd-curve/ramp disclosures 60d")
    _emit("b4_c64_qa_2nd_share60", qa2_shr60 * liq_ok, "Share of CNINFO IR QAs mentioning 2nd-curve/orders in 60d")
    _emit("b4_c65_qa_acc_20v60", qa_acc * liq_ok, "CNINFO IR QA frequency acceleration 20v60")
    _emit("b4_c66_qa_2nd_acc_20v60", qa2_acc * liq_ok, "CNINFO IR QA 2nd-curve frequency acceleration 20v60")
    _emit("b4_c67_qa_2nd_x_lowpos", qa2_60 * low_250 * non_junk, "IR QA 2nd-curve disclosures x 250d low-pos non-junk")
    _emit("b4_c68_qa_2nd_x_brk120", qa2_60 * rk_dhi120 * liq_ok, "IR QA 2nd-curve disclosures x 120d breakout")
    _emit("b4_c69_qa_2nd_x_sw2_rs", qa2_60 * rk_r60_in * non_junk, "IR QA 2nd-curve disclosures x intra-SW2 leader")
    _emit("b4_c70_qa_tot_sweet", np.exp(-0.5 * ((np.clip(qat_60, 0.0, 100.0) - 12.0) / 10.0) ** 2) * (qat_60 > 0).astype(np.float32) * liq_ok, "CNINFO IR QA activity sweet zone x liquidity")
    _emit("b4_c71_qa_2nd_x_lowvol", qa2_60 * rk_low_vol * liq_ok, "IR QA 2nd-curve x low volatility")
    _emit("b4_c72_qa_2nd_x_shrink", qa2_60 * rk_shrink * non_junk, "IR QA 2nd-curve x shrink consolidation")
    _emit("b4_c73_qa_shr_x_lowpos", qa2_shr60 * low_120 * liq_ok, "IR QA 2nd-curve share x 120d low-pos")
    _emit("b4_c74_ir_mention_x_qa2", np.log1p(im60) * np.log1p(qa2_60) * non_junk, "Cross-source resonance: broker concept mention x IR QA 2nd curve")
    _emit("b4_c75_kpl_x_ir_mention", np.log1p(k60) * np.log1p(im60) * non_junk, "Cross-source resonance: KPL first add x broker concept mention")
    _emit("b4_c76_kpl_x_qa2", np.log1p(k60) * np.log1p(qa2_60) * non_junk, "Cross-source resonance: KPL first add x IR QA 2nd curve")
    _emit("b4_c77_tri_concept_resonance", (np.log1p(k60) + np.log1p(im60) + np.log1p(qa2_60)) * non_junk * liq_ok, "Tri-source concept resonance (KPL + Broker + IR QA) x non-junk")
    _emit("b4_c78_tri_concept_x_trend", (np.log1p(k60) + np.log1p(im60) + np.log1p(qa2_60)) * bull_20_60 * non_junk, "Tri-source concept resonance x uptrend")

    # === Group D (79..96): Cross-Concept Resonance x Mainstream Trend & Liquidity Quality ===
    res_core = (0.35 * np.log1p(k60) + 0.35 * np.log1p(im60) + 0.30 * np.log1p(qa2_60)).astype(np.float32)
    _emit("b4_c79_res_core_x_dhi250", res_core * rk_dhi250 * non_junk, "Concept resonance x 250d high proximity non-junk")
    _emit("b4_c80_res_core_x_low250", res_core * low_250 * non_junk, "Concept resonance x 250d low-pos non-junk")
    _emit("b4_c81_res_core_x_sw2_rs", res_core * rk_r60_in * liq_ok, "Concept resonance x intra-SW2 60d relative strength")
    _emit("b4_c82_res_core_x_r20", res_core * cs_rank_pct(r20, trad) * non_junk, "Concept resonance x 20d momentum non-junk")
    _emit("b4_c83_res_core_x_r60", res_core * cs_rank_pct(r60, trad) * non_junk, "Concept resonance x 60d momentum non-junk")
    _emit("b4_c84_res_core_x_lowtrn", res_core * rk_low_trn * liq_ok, "Concept resonance x low-turnover institutional build")
    _emit("b4_c85_res_core_x_lowvol", res_core * rk_low_vol * liq_ok, "Concept resonance x low-volatility steady advance")
    _emit("b4_c86_res_core_x_mainop", res_core * (0.3 + nps + sjp) * non_junk, "Concept resonance anchored by mainop 2nd-curve shift")
    _emit("b4_c87_res_core_x_gm_up", res_core * np.clip(0.5 + gmc * 5.0, 0.0, 2.0) * non_junk, "Concept resonance x gross-margin expansion")
    _emit("b4_c88_real_kpl_vs_pure_ir", (km60 - 0.5 * (im60 == 0).astype(np.float32)) * bull_20_60, "Mainop-backed KPL concept over unbacked narrative")
    _emit("b4_c89_anti_junk_hype_concept", -((k60 > 0).astype(np.float32) * (km250 < 0.05).astype(np.float32) * cs_rank_pct(vol60, trad) * np.nan_to_num(p120, nan=0.5)), "Shield: zero-mainop concept + high vol + high pos")
    _emit("b4_c90_sw2_rank_res_core", within_group_rank_pct(res_core * non_junk, sw2_21, trad, unk_id=-1), "Within-SW2 rank of verified concept resonance")
    _emit("b4_c91_liq_gated_newface_theme", (k20 + im20) * (rk_a20 >= 0.40).astype(np.float32) * low_120, "Top-60% liquidity gated concept ignition at low-pos")
    _emit("b4_c92_2nd_curve_x_qa_acc", (0.5 + nps + sjp) * np.tanh(qa2_acc) * non_junk, "PIT 2nd-curve x IR QA 2nd-curve acceleration")
    _emit("b4_c93_2nd_curve_x_im_acc", (0.5 + nps + sjp) * np.tanh(im_acc) * non_junk, "PIT 2nd-curve x broker concept mention acceleration")
    _emit("b4_c94_concept_diffusion_20v180", ((k20 + im20) / 20.0 - (k120 + im180) / 150.0) * non_junk, "Concept attention diffusion 20d vs 150d baseline (non-junk)")
    _emit("b4_c95_2nd_curve_breakout_combo", ge15 * km250 * rk_dhi250 * non_junk, "Mainop >=15% + KPL real match + 250d breakout + non-junk")
    _emit("b4_c96_s3_concept_2ndcurve_master", (0.30 * cs_rank_pct((nps + sjp) * non_junk, trad) + 0.25 * cs_rank_pct(km250 * low_250, trad) + 0.25 * cs_rank_pct(res_core * non_junk * bull_20_60, trad) + 0.20 * cs_rank_pct(k60 * low_250 * non_junk, trad)).astype(np.float32), "S3 2nd-curve & PIT concept master composite")

    del d, trad, sw2_21, rc, a20
    gc.collect()
    check_mem("b4_concept_done")
    print(f"[S3-W2B-B4] Done 96 factors in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--raw-dir", default=str(RAW_CACHE_FULL))
    ap.add_argument("--eval-npz", default=str(S3_W2B_DIR / "s3_w2b_eval_base.npz"))
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--t-start", type=int, default=0)
    ap.add_argument("--t-end", type=int, default=-1)
    ap.add_argument("--manifest-out", default=str(S3_W2B_DIR / "_manifest_B4.json"))
    args = ap.parse_args()

    ctx = load_raw_ctx(Path(args.raw_dir))
    if args.mode == "slice":
        req_idx = np.load(args.eval_npz)["eval_ev_indices"]
    else:
        te = ctx["T_ev"] if args.t_end < 0 else min(ctx["T_ev"], args.t_end)
        req_idx = np.arange(args.t_start, te, dtype=np.int32)
    keep_names = set(json.loads(Path(args.keep_json).read_text())) if args.keep_json else None

    collector = FactorCollector(
        mode=args.mode, out_dir=Path(args.out_dir),
        eval_ev_indices=req_idx if args.mode == "slice" else None,
        keep_names=keep_names, i21_ev=ctx["i21_ev"], t_start=args.t_start,
    )
    build_domain4_concept(ctx, collector, out_idx=req_idx)
    if args.mode == "slice":
        Path(args.manifest_out).write_text(json.dumps(collector.registry, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
