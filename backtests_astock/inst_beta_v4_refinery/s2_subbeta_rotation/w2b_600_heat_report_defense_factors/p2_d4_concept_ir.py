#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p2_d4_concept_ir.py
Domain 4 (`B4_Concept_Mainop_IR_W1W4`, 102 factors, `2021_plus_only`):
  - 4A (26): Causal KPL Concept First-Add timing (low-pos/pullback, subnew/micro/chasing vetoes, plate age, hot KPL cohort, SW2 heat alignment)
  - 4B (24): Causal MAINOP (`mainop_type=='2'`, `notice_date_imputed==0`) core purity 30-50%, YoY GM & rev-pct delta, causal `>=2`-filing 5-20% new-product inflection + 3-statement co-expansion / pass-through trap veto
  - 4C (26): CNINFO IR Q&A (`cninfo_ir_qa_5y_pit.db ?mode=ro`, 12-back/8-forward negation guard) HARD_* minus SOFT_* + CNINFO Notices & Toxic (`cninfo_notices_5y_pit.db ?mode=ro` + `pit_reg_tox_notices_5y_complete.parquet`) + `KPL->IR` vs `IR->KPL` sequence
  - 4D (26): Causal LHB (`_20241231` when truncated!) non-Lhasa institutional quality + `product_tree_map.json` + Full 4D `W1_Product_30 + W2_IR_Notice_30 + W3_Broker_20 + W4_Concept_20 + Penalty` Supply-Chain Authenticity System
ZERO banned metadata cols (`last_seen_date`, `total_appear_days`, `is_emerging_year_add`).
ZERO akshare, ZERO yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1.
"""
from __future__ import annotations

import gc
import json
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa

from s2_w2b_common import (
    DATA_DIR,
    LHB_DIR,
    RESEARCH_DIR,
    TOP_INST_BROKERS,
    DiskArrayStore,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    lag_mat,
    load_raw_slice,
    map_pub_dt_to_idx,
    map_report_dt_to_idx,
    match_concept_to_products,
    rolling_max,
    rolling_mean,
    rolling_sum,
    sqlite_ro,
    stream_pit_parquet,
    within_sw_rank_pct,
)

KPL_EXCLUDE_RE = re.compile(
    r"昨日|连板|涨停|跌停|新股|次新|ST板块|首板|反包|公告|回购|预增|高送转|分红|除权|复牌|退市|B股|沪股通|深股通|融资融券|微盘|其他|超跌|业绩增长|中报增长|一季报增长|三季报增长"
)
STYLE_NOISE_SET = frozenset({"ST板块", "ST摘帽", "超跌", "股权转让", "壳资源", "次新股", "次新股(核准制次新股)", "注册制次新股", "其他"})
IND_PLATE_KW = re.compile(r"(芯片|半导|光电|光模|算力|AI|智能|机器|锂电|储能|光伏|风电|核电|氢能|汽车|汽配|医药|生物|医疗|军工|航天|低空|消费电子|PCB|液冷|化工|稀土|黄金|铜|数据|信创|华为|软件|通信|电网|机械|自动化)")


def build_domain4_concept_ir(ctx: dict, collector: FactorCollector, ds: DiskArrayStore) -> None:
    """Build 102 strictly PIT Concept First-Add + MAINOP + CNINFO IR/Notice + 4D W1-W4 Authenticity factors."""
    t0 = time.time()
    print("[S2-W2B-P2] Building Domain 4 (B4_Concept_Mainop_IR_W1W4, 102 factors)...", flush=True)
    M = int(ds.get("M"))
    ge21_pos = ds["ge21_pos"]
    i21_ev, T_ev, N = ctx["i21_ev"], ctx["T_ev"], ctx["N"]
    T_21 = T_ev - i21_ev
    dates_ev = ctx["dates_ev"]
    cutoff = ctx["cutoff"]
    c6_j = ctx["c6_to_j"]
    M21 = len(ge21_pos)

    if M21 == 0:
        assert collector.keep_names is not None, "Empty 2021+ rows only valid in cache_selected with keep_names"
        empty = np.full((M, N), np.nan, dtype=np.float32)
        for fn in sorted(collector.keep_names):
            if fn.startswith("b4_"):
                collector.add(fn, "B4_Concept_Mainop_IR_W1W4", empty, "pre-2021 masked NaN", "continuous", "2021_plus_only")
        return

    idx_21_req = ds["idx_21_req"]
    trad_21 = ds["trad_21"].copy()
    ht_21 = ds["ht_21"].copy()
    sw2_21 = ds["sw2_21"].copy()
    vocab = ds.get("vocab")
    unk2 = vocab["unk2"]
    ds._lru.clear()
    gc.collect()

    def _d(k: str) -> np.ndarray:
        return ds[k]

    def _emit(nm: str, mat21: np.ndarray, desc: str = "", gr: str = "continuous") -> None:
        full = np.full((M, N), np.nan, dtype=np.float32)
        full[ge21_pos] = np.where(ht_21, mat21, np.nan).astype(np.float32)
        collector.add(nm, "B4_Concept_Mainop_IR_W1W4", full, desc, gr, "2021_plus_only")

    # 1) Read ONLY causal columns from a_concept_business_pit.parquet (ZERO future metadata!)
    cb = pd.read_parquet(
        DATA_DIR / "a_concept_business_pit.parquet",
        columns=["record_type", "pit_avail_date", "report_date", "notice_date_imputed", "code", "item_name", "revenue_pct", "gross_margin", "revenue_amt", "mainop_type"],
    )
    pa.default_memory_pool().release_unused()
    cb["pdate"] = cb["pit_avail_date"].astype(str).str.slice(0, 10)
    cb = cb[cb["pdate"] <= cutoff].copy()
    cb["cj"] = cb["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    cb = cb[cb["cj"] >= 0].copy()

    # --- A. Causal MAINOP_PRODUCT_PIT (product only: mainop_type=='2', imputed==0) ---
    # Earliest MAINOP row is 2020-07-10 -> pad_m = max(0, i21_ev - 280) covers 100% history + 260d ffill with ~36% less RAM!
    pad_m = max(0, i21_ev - 280)
    T_m = T_ev - pad_m
    req_m = (i21_ev - pad_m) + idx_21_req

    mp = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["mainop_type"].astype(str) == "2") & (cb["notice_date_imputed"].fillna(0).astype(int) == 0)].copy()
    mp["ei"] = np.searchsorted(dates_ev, mp["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
    mp = mp[mp["ei"] < T_ev].copy()
    mp["item_s"] = mp["item_name"].astype(str).str.strip()
    mp = mp[~mp["item_s"].str.contains(r"^(?:其他|其它|合计|小计|分部间抵销|补充|抵销)", regex=True)].copy()
    mp["rev_pct"] = pd.to_numeric(mp["revenue_pct"], errors="coerce")
    mp["gm"] = pd.to_numeric(mp["gross_margin"], errors="coerce")
    mp["rev_amt"] = pd.to_numeric(mp["revenue_amt"], errors="coerce")
    mp["p_dt"] = pd.to_datetime(mp["pdate"], errors="coerce")
    mp["r_dt"] = pd.to_datetime(mp["report_date"].astype(str).str.slice(0, 10), errors="coerce")
    mp["lag_ok"] = (((mp["p_dt"] - mp["r_dt"]).dt.days > 0) & ((mp["p_dt"] - mp["r_dt"]).dt.days <= 168)).to_numpy(np.float32)
    mp["mmdd"] = mp["report_date"].astype(str).str.slice(5, 10)
    mp = mp.sort_values(["cj", "ei", "report_date", "item_s"]).reset_index(drop=True)

    mp_top1 = np.full((T_m, N), np.nan, dtype=np.float32)
    mp_top2 = np.full((T_m, N), np.nan, dtype=np.float32)
    mp_hhi = np.full((T_m, N), np.nan, dtype=np.float32)
    mp_gm = np.full((T_m, N), np.nan, dtype=np.float32)
    mp_top1_gm = np.full((T_m, N), np.nan, dtype=np.float32)
    mp_top1_gm_yoy = np.full((T_m, N), np.nan, dtype=np.float32)
    mp_top1_pct_yoy = np.full((T_m, N), np.nan, dtype=np.float32)
    mp_wtd_gm_yoy = np.full((T_m, N), np.nan, dtype=np.float32)
    mp_lag_ok = np.zeros((T_m, N), dtype=np.float32)
    mp_new_pct = np.zeros((T_m, N), dtype=np.float32)
    mp_new_gm = np.full((T_m, N), np.nan, dtype=np.float32)
    mp_new_amt = np.zeros((T_m, N), dtype=np.float32)
    prod_timeline: dict[int, list[tuple[int, list[tuple[str, float, float]]]]] = defaultdict(list)

    for cj, grp in mp.groupby("cj", sort=False):
        seen_prods: set[str] = set()
        n_filings = 0
        hist_mmdd: dict[str, tuple[int, dict[str, tuple[float, float]], float]] = {}
        for (ei, rpt), fg in grp.groupby(["ei", "report_date"], sort=True):
            ei_i = int(ei)
            mi = ei_i - pad_m
            mmdd_s = str(rpt)[5:10]
            pcts = fg["rev_pct"].dropna().to_numpy(np.float64)
            sp = np.sort(np.clip(pcts / 100.0 if (len(pcts) and np.nanmax(pcts) > 1.5) else pcts, 0.0, 1.0))[::-1]
            if len(sp) > 0 and mi >= 0:
                mp_top1[mi, cj] = np.float32(sp[0])
                mp_top2[mi, cj] = np.float32(sp[:2].sum())
                mp_hhi[mi, cj] = np.float32(np.sum(sp ** 2))
            gms = fg["gm"].to_numpy(np.float64)
            amts = fg["rev_amt"].to_numpy(np.float64)
            ok_g = np.isfinite(gms) & np.isfinite(amts) & (amts > 0)
            w_gm = np.float32(np.sum(gms[ok_g] * amts[ok_g]) / np.sum(amts[ok_g])) if ok_g.any() else (np.float32(np.nanmean(gms)) if np.isfinite(gms).any() else np.float32(np.nan))
            if mi >= 0:
                mp_gm[mi, cj] = w_gm
                mp_lag_ok[mi, cj] = float(fg["lag_ok"].max())

            item_map: dict[str, tuple[float, float]] = {}
            prods_here = []
            top_item_nm = ""
            top_item_pct = -1.0
            top_item_gm = np.nan
            new_max_p, new_g, new_a = 0.0, np.nan, 0.0
            for row in fg.itertuples(index=False):
                p_nm = row.item_s
                rp_v = float(row.rev_pct) if pd.notna(row.rev_pct) else 0.0
                rp_n = float(np.clip(rp_v / 100.0 if rp_v > 1.5 else rp_v, 0.0, 1.0))
                gm_v = float(row.gm) if pd.notna(row.gm) else np.nan
                if np.isfinite(gm_v) and abs(gm_v) > 2.0:
                    gm_v = gm_v / 100.0
                amt_v = float(row.rev_amt) if pd.notna(row.rev_amt) else 0.0
                item_map[p_nm] = (rp_n, gm_v)
                prods_here.append((p_nm, rp_n, gm_v))
                if rp_n > top_item_pct:
                    top_item_pct, top_item_nm, top_item_gm = rp_n, p_nm, gm_v
                if n_filings >= 2 and p_nm not in seen_prods and rp_n > new_max_p:
                    new_max_p, new_g, new_a = rp_n, gm_v, amt_v
                seen_prods.add(p_nm)

            if mi >= 0:
                mp_top1_gm[mi, cj] = np.float32(top_item_gm) if np.isfinite(top_item_gm) else np.nan
                if new_max_p > 0:
                    mp_new_pct[mi, cj] = np.float32(new_max_p)
                    if np.isfinite(new_g): mp_new_gm[mi, cj] = np.float32(new_g)
                    mp_new_amt[mi, cj] = np.float32(new_a)

                if mmdd_s in hist_mmdd:
                    p_ei, p_map, p_wgm = hist_mmdd[mmdd_s]
                    if p_ei < ei_i:
                        if np.isfinite(w_gm) and np.isfinite(p_wgm):
                            mp_wtd_gm_yoy[mi, cj] = np.float32(w_gm - p_wgm)
                        if top_item_nm in p_map:
                            ppct, pgm = p_map[top_item_nm]
                            mp_top1_pct_yoy[mi, cj] = np.float32(top_item_pct - ppct)
                            if np.isfinite(top_item_gm) and np.isfinite(pgm):
                                mp_top1_gm_yoy[mi, cj] = np.float32(top_item_gm - pgm)
            hist_mmdd[mmdd_s] = (ei_i, item_map, float(w_gm) if np.isfinite(w_gm) else np.nan)
            prod_timeline[int(cj)].append((ei_i, prods_here))
            n_filings += 1
    del mp
    gc.collect()

    req_rows_ev = i21_ev + idx_21_req
    def _ff_sl(m: np.ndarray, lim: int = 260) -> np.ndarray:
        for c0 in range(0, N, 400):
            c1 = min(N, c0 + 400)
            m[:, c0:c1] = pd.DataFrame(m[:, c0:c1]).ffill(limit=lim).to_numpy(np.float32)
        return m[req_m].copy()

    mp_top1_21 = _ff_sl(mp_top1); del mp_top1
    mp_top2_21 = _ff_sl(mp_top2); del mp_top2
    mp_hhi_21 = _ff_sl(mp_hhi); del mp_hhi
    mp_gm_21 = _ff_sl(mp_gm); del mp_gm
    mp_top1_gm_21 = _ff_sl(mp_top1_gm); del mp_top1_gm
    mp_top1_gm_yoy_21 = _ff_sl(mp_top1_gm_yoy); del mp_top1_gm_yoy
    mp_top1_pct_yoy_21 = _ff_sl(mp_top1_pct_yoy); del mp_top1_pct_yoy
    mp_wtd_gm_yoy_21 = _ff_sl(mp_wtd_gm_yoy); del mp_wtd_gm_yoy
    mp_lag_ok_21 = _ff_sl(mp_lag_ok); del mp_lag_ok
    mp_new_pct_120 = rolling_max(mp_new_pct, 120, min_p=1)[req_m].copy()
    mp_new_gm_120 = rolling_max(mp_new_gm, 120, min_p=1)[req_m].copy()
    mp_new_amt_120 = rolling_max(mp_new_amt, 120, min_p=1)[req_m].copy()
    fresh_nw = np.zeros((T_m, N), dtype=np.float32)
    cur_fn = np.zeros(N, dtype=np.float32)
    dec60 = np.float32(0.5 ** (1.0 / 60.0))
    for t in range(T_m):
        cur_fn = np.where((mp_new_pct[t] >= 0.05) & (mp_new_pct[t] < 0.20), 1.0, cur_fn * dec60)
        fresh_nw[t] = cur_fn
    mp_new_fresh_21 = fresh_nw[req_m].copy()
    del mp_new_pct, mp_new_gm, mp_new_amt, fresh_nw
    gc.collect()

    # Three-statements PIT co-expansion & pass-through trap -> EMIT 4B IMMEDIATELY to keep RSS < 1.2 GB!
    ts_d = stream_pit_parquet(
        ctx, DATA_DIR / "a_three_statements_pit_2015_2026.parquet", "code", "NOTICE_DATE",
        ["rd_to_rev", "capex_to_rev", "contract_liab_yoy", "ocf_to_ni", "rev_yoy", "gross_margin"],
        max_stale=240, out_start_ev=i21_ev,
    )
    ts_rd = ts_d["rd_to_rev"][idx_21_req].copy()
    ts_capex = ts_d["capex_to_rev"][idx_21_req].copy()
    ts_clyoy = ts_d["contract_liab_yoy"][idx_21_req].copy()
    ts_ocf = ts_d["ocf_to_ni"][idx_21_req].copy()
    ts_ryoy = ts_d["rev_yoy"][idx_21_req].copy()
    ts_gm = ts_d["gross_margin"][idx_21_req].copy()
    del ts_d
    gc.collect()

    # === 4B: MAINOP Core Product Purity & Causal New-Line Inflection (24 factors) ===
    tmv_21 = _d("tmv_21").copy(); r20_21 = _d("r20_21").copy(); rk_dd60_21 = _d("rk_dd60_21").copy()
    ds._lru.clear()
    sw_sweet_5_20 = ((mp_new_pct_120 >= 0.05) & (mp_new_pct_120 < 0.20)).astype(np.float32)
    _emit("b4_mainop_focus_30_50", ((mp_top1_21 >= 0.30) & (mp_top1_21 < 0.50)).astype(np.float32), "MAINOP 30%-50% balanced core product sweet spot", "binary")
    _emit("b4_mainop_top1_pct", mp_top1_21, "MAINOP top-1 product revenue share")
    _emit("b4_mainop_top2_pct", mp_top2_21, "MAINOP top-2 product combined share")
    _emit("b4_mainop_hhi_causal", mp_hhi_21, "MAINOP Herfindahl concentration")
    _emit("b4_mainop_mild_gm_0to2", ((mp_top1_21 >= 0.30) & (mp_top1_gm_yoy_21 > 0.0) & (mp_top1_gm_yoy_21 < 0.02)).astype(np.float32), "Core >=30% product mild 0..+2pct YoY GM expansion", "binary")
    _emit("b4_mainop_small50_gm_jump2", ((tmv_21 < 50.0) & (mp_top1_21 >= 0.30) & (mp_top1_gm_yoy_21 >= 0.02)).astype(np.float32), "<50yi small-cap core>=30% + >=2pct YoY GM jump", "binary")
    _emit("b4_mainop_anti_large150_peak_gm", -((tmv_21 >= 150.0) & (mp_top1_21 >= 0.30) & (mp_top1_gm_yoy_21 >= 0.02)).astype(np.float32), "Veto: >=150yi large-cap cyclical peak margin jump", "binary")
    _emit("b4_mainop_anti_crowded_hi_gm", -((mp_top1_21 >= 0.50) & (mp_top1_gm_21 >= 0.30) & (mp_top1_gm_yoy_21 >= 0.02)).astype(np.float32), "Guard: >=50% share & >=30% GM extreme jump", "binary")
    _emit("b4_mainop_wtd_gm_yoy", mp_wtd_gm_yoy_21, "Revenue-weighted MAINOP portfolio YoY GM delta")
    _emit("b4_mainop_core_pct_yoy", mp_top1_pct_yoy_21, "Top-1 product revenue share YoY expansion")
    _emit("b4_mainop_newline_5_20", sw_sweet_5_20, "Causal >=2-filing 5%-20% new-product inflection", "binary")
    _emit("b4_mainop_anti_newline_lt5", -((mp_new_pct_120 > 0.0) & (mp_new_pct_120 < 0.05)).astype(np.float32), "Veto: <5% immaterial new-product disclosure", "binary")
    _emit("b4_mainop_newline_5_20_lowpos", sw_sweet_5_20 * (r20_21 < 0.10).astype(np.float32), "5-20% new-product inflection at r20 < 10%", "binary")
    _emit("b4_mainop_newline_5_20_small50", sw_sweet_5_20 * (tmv_21 < 50.0).astype(np.float32), "5-20% new-product inflection <50yi small-cap", "binary")
    _emit("b4_mainop_newline_5_20_mid50_150", sw_sweet_5_20 * ((tmv_21 >= 50.0) & (tmv_21 < 150.0)).astype(np.float32), "5-20% new-product inflection 50-150yi mid-cap", "binary")
    _emit("b4_mainop_anti_large100_newline", -((mp_new_pct_120 > 0.0) & (tmv_21 >= 100.0) & (mp_new_gm_120 >= 0.25)).astype(np.float32), "Guard: >=100yi high-GM reclass split", "binary")
    _emit("b4_mainop_anti_reclass_ge20", -(mp_new_pct_120 >= 0.20).astype(np.float32), "Guard: >=20% sudden line jump (reclass/M&A)", "binary")
    _emit("b4_mainop_newline_freshness", mp_new_fresh_21, "60d half-life freshness of 5-20% new-product split")
    _emit("b4_mainop_report_lag_sanity", mp_lag_ok_21, "Clean disclosure lag (0 < lag <= 168d, imputed=0)", "binary")
    _emit("b4_mainop_newline_1e8_gm20", ((sw_sweet_5_20 > 0.5) & (mp_new_amt_120 >= 1e8) & (mp_new_gm_120 >= 0.20)).astype(np.float32), "5-20% new line with >=1yi revenue & >=20% GM", "binary")

    co_exp = ((np.nan_to_num(mp_wtd_gm_yoy_21, 0.0) >= 0.02).astype(np.float32) + (np.nan_to_num(ts_rd, 0.0) >= 0.04).astype(np.float32) + (np.nan_to_num(ts_capex, 0.0) >= 0.06).astype(np.float32) + (np.nan_to_num(ts_clyoy, 0.0) >= 0.15).astype(np.float32)).astype(np.float32)
    pass_trap = ((ts_ryoy >= 0.30) & (ts_gm < 0.12) & (np.nan_to_num(mp_wtd_gm_yoy_21, 0.0) < 0.0) & (ts_rd < 0.02) & (ts_ocf < 0.30)).astype(np.float32)
    _emit("b4_stmt_gm_rd_capex_cl_coexp", co_exp, "GM+2pct + RD>=4% + CapEx>=6% + ContractLiab+15% co-expansion [0..4]")
    _emit("b4_stmt_anti_passthrough_trap", -pass_trap, "Veto: low-GM<12% / low-RD<2% / poor-OCF trading pass-through trap", "binary")
    _emit("b4_stmt_coexp_x_dd60", (0.2 + 0.2 * co_exp) * rk_dd60_21, "Tech barrier co-expansion x dd60 oversold")
    _emit("b4_mainop_wtd_gm_raw", mp_gm_21, "MAINOP revenue-weighted gross margin level")
    del mp_top2_21, mp_gm_21, mp_top1_gm_21, mp_top1_pct_yoy_21, mp_wtd_gm_yoy_21, mp_lag_ok_21, mp_new_pct_120, mp_new_gm_120, mp_new_amt_120, mp_new_fresh_21, ts_rd, ts_capex, ts_clyoy, ts_ocf, ts_ryoy, ts_gm
    gc.collect()

    # --- B. Causal KPL_CONCEPT_FIRST_ADD_PIT + Fade Recidivist + Product Match + Style/Ind ---
    kpl_all = cb[cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].copy()
    kpl_all["pname"] = kpl_all["item_name"].astype(str).str.strip()
    kpl_all["ei"] = np.searchsorted(dates_ev, kpl_all["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
    kpl_all = kpl_all[kpl_all["ei"] < T_ev].copy()
    kpl_style_mask = kpl_all["pname"].isin(STYLE_NOISE_SET).to_numpy(bool)
    style_day = np.zeros((T_ev, N), dtype=np.float32)
    if kpl_style_mask.any():
        np.add.at(style_day, (kpl_all["ei"].to_numpy(np.int32)[kpl_style_mask], kpl_all["cj"].to_numpy(np.int32)[kpl_style_mask]), 1.0)
    kpl_style_15 = rolling_sum(style_day, 15, min_p=1)[req_rows_ev].copy()
    del style_day

    kpl = kpl_all[(kpl_all["pname"].str.len() >= 2) & (~kpl_all["pname"].str.contains(KPL_EXCLUDE_RE, regex=True))].copy()
    del kpl_all
    plate_birth = kpl.groupby("pname")["pdate"].min().to_dict()
    kpl["birth_ei"] = np.searchsorted(dates_ev, np.array([plate_birth[p] for p in kpl["pname"]], dtype="<U10"), side="right").astype(np.int32)
    kpl = kpl.sort_values(["cj", "ei"]).reset_index(drop=True)

    # Strictly causal 5d fade + listed mask lookup on daily adj_close / has_trade
    from s2_w2b_common import W2B_RAW
    ht_mm_ev = np.load(W2B_RAW / "has_trade.npy", mmap_mode="r")
    listed_ev_f = np.zeros((T_ev, N), dtype=bool)
    ck_ev = ctx["col_keep"]; r1_ev = ctx["t_end"]; i16_ev = ctx["i16"]
    for c0 in range(0, N, 600):
        c1 = min(N, c0 + 600)
        ht_c = np.array(ht_mm_ev[:r1_ev, ck_ev[c0:c1]], dtype=bool)
        listed_ev_f[:, c0:c1] = (np.cumsum(ht_c.astype(np.int16), axis=0) > 0)[i16_ev:]
        del ht_c
    del ht_mm_ev
    ht_ev_f = load_raw_slice(ctx, "has_trade", eval_only=True)
    ac_ev_f = np.where(ht_ev_f, load_raw_slice(ctx, "adj_close", eval_only=True), np.nan).astype(np.float32)
    del ht_ev_f
    for c0 in range(0, N, 500):
        c1 = min(N, c0 + 500)
        ac_ev_f[:, c0:c1] = pd.DataFrame(ac_ev_f[:, c0:c1]).ffill().to_numpy(np.float32)

    k_ei = kpl["ei"].to_numpy(np.int32)
    k_cj = kpl["cj"].to_numpy(np.int32)
    k_pn = kpl["pname"].tolist()
    k_bei = kpl["birth_ei"].to_numpy(np.int32)
    k_match = np.zeros(len(kpl), dtype=np.float32)
    k_match_gm = np.full(len(kpl), np.nan, dtype=np.float32)
    k_fade = np.zeros(len(kpl), dtype=np.float32)
    k_ind = np.array([1.0 if IND_PLATE_KW.search(p) else 0.0 for p in k_pn], dtype=np.float32)

    last_cj = -1
    prior_ev: list[tuple[int, float]] = []
    for i_k in range(len(kpl)):
        cj_i, ei_i = int(k_cj[i_k]), int(k_ei[i_k])
        if cj_i != last_cj:
            last_cj = cj_i
            prior_ev.clear()
        tl = prod_timeline.get(cj_i)
        if tl:
            pr_l = None
            for pei, lst in tl:
                if pei <= ei_i: pr_l = lst
                else: break
            if pr_l:
                pr2 = [(nm, pct) for nm, pct, _ in pr_l]
                k_match[i_k] = match_concept_to_products(k_pn[i_k], pr2)
        done = [r5 for ep, r5 in prior_ev if ep + 5 <= ei_i and np.isfinite(r5)]
        if len(done) >= 2 and np.mean([1.0 if r < -0.01 else 0.0 for r in done]) >= 0.70:
            k_fade[i_k] = 1.0
        r5_v = float(ac_ev_f[ei_i + 5, cj_i] / ac_ev_f[ei_i, cj_i] - 1.0) if (ei_i + 5 < T_ev and np.isfinite(ac_ev_f[ei_i, cj_i]) and ac_ev_f[ei_i, cj_i] > 0 and np.isfinite(ac_ev_f[ei_i + 5, cj_i])) else np.nan
        prior_ev.append((ei_i, r5_v))
    del ac_ev_f, prod_timeline
    gc.collect()

    kpl_d = np.zeros((T_ev, N), dtype=np.float32)
    np.add.at(kpl_d, (k_ei, k_cj), 1.0)
    kpl_cum_21 = np.cumsum(kpl_d, axis=0)[req_rows_ev].copy()
    kpl_180_21 = rolling_sum(kpl_d, 180, min_p=1)[req_rows_ev].copy()
    kpl_60_21 = rolling_sum(kpl_d, 60, min_p=1)[req_rows_ev].copy()
    kpl_30_21 = rolling_sum(kpl_d, 30, min_p=1)[req_rows_ev].copy()
    kpl_15_21 = rolling_sum(kpl_d, 15, min_p=1)[req_rows_ev].copy()
    kpl_5_21 = rolling_sum(kpl_d, 5, min_p=1)[req_rows_ev].copy()
    prior_kpl_60 = lag_mat(rolling_sum(kpl_d, 60, min_p=1), 1)[req_rows_ev].copy()

    # Causal plate age at last addition + cohort breadth of new stocks in 5d
    kpl_age_d = np.full((T_ev, N), np.nan, dtype=np.float32)
    if len(k_ei):
        kpl_age_d[k_ei, k_cj] = (k_ei - k_bei).astype(np.float32)
    kpl_age_15 = rolling_max(kpl_age_d, 15, min_p=1)[req_rows_ev].copy()
    kpl_em_30 = rolling_sum(((kpl_d > 0) & (kpl_age_d <= 120)).astype(np.float32), 30, min_p=1)[req_rows_ev].copy()
    del kpl_age_d

    # Days since last KPL add (for decay)
    kpl_days_since = np.full((T_ev, N), 999.0, dtype=np.float32)
    last_kd = np.full(N, -999.0, dtype=np.float32)
    for t in range(T_ev):
        hit = kpl_d[t] > 0
        if hit.any(): last_kd[hit] = float(t)
        kpl_days_since[t] = float(t) - last_kd
    kpl_since_21 = kpl_days_since[req_rows_ev].copy()
    del kpl_days_since, kpl_d

    kpl_m_d = np.zeros((T_ev, N), dtype=np.float32)
    np.add.at(kpl_m_d, (k_ei, k_cj), k_match)
    kpl_match_15 = rolling_max(kpl_m_d, 15, min_p=1)[req_rows_ev].copy()
    del kpl_m_d

    kpl_ind_d = np.zeros((T_ev, N), dtype=np.float32)
    np.add.at(kpl_ind_d, (k_ei, k_cj), k_ind)
    kpl_ind_15 = rolling_max(kpl_ind_d, 15, min_p=1)[req_rows_ev].copy()
    kpl_ind_cum = np.cumsum(kpl_ind_d, axis=0)[req_rows_ev].copy()
    del kpl_ind_d

    kpl_fd_d = np.zeros((T_ev, N), dtype=np.float32)
    mfd = k_fade > 0.5
    if mfd.any(): np.add.at(kpl_fd_d, (k_ei[mfd], k_cj[mfd]), 1.0)
    kpl_fade_15 = (rolling_sum(kpl_fd_d, 15, min_p=1)[req_rows_ev] > 0).astype(np.float32)
    del kpl_fd_d

    # Plate cohort breadth resonance: unique new listed stocks joining same plate in [T-5..T-1]
    p_map = {p: i for i, p in enumerate(sorted(plate_birth.keys()))}
    k_pid = np.array([p_map[p] for p in k_pn], dtype=np.int32)
    k_ok_l = listed_ev_f[k_ei, k_cj]
    pl_new_5d = np.zeros((T_ev, len(p_map) + 1), dtype=np.float32)
    if k_ok_l.any():
        np.add.at(pl_new_5d, (k_ei[k_ok_l], k_pid[k_ok_l]), 1.0)
    pl_new_5d = rolling_sum(pl_new_5d, 5, min_p=1)
    k_coh = pl_new_5d[k_ei, k_pid]
    coh_d = np.zeros((T_ev, N), dtype=np.float32)
    np.add.at(coh_d, (k_ei, k_cj), k_coh)
    kpl_coh_15 = rolling_max(coh_d, 15, min_p=1)[req_rows_ev].copy()
    del pl_new_5d, coh_d, listed_ev_f, k_ok_l, kpl, k_ei, k_cj, k_pn, k_bei, k_match, k_fade, k_ind, k_pid, k_coh, p_map

    # --- C. IR_REPORT_CONCEPT_MENTION_PIT ---
    ir_df = cb[cb["record_type"] == "IR_REPORT_CONCEPT_MENTION_PIT"].copy()
    del cb
    ir_df["pbirth"] = ir_df["item_name"].map(plate_birth)
    ir_df = ir_df[ir_df["pbirth"].notna() & (ir_df["pdate"] >= ir_df["pbirth"])].copy()
    ir_ei = np.searchsorted(dates_ev, ir_df["pdate"].to_numpy("<U10"), side="right").astype(np.int32)
    ir_cj = ir_df["cj"].to_numpy(np.int32)
    ir_qa_m = (ir_df["mainop_type"].astype(str) == "cninfo_ir_qa").to_numpy(bool)
    ir_br_m = (ir_df["mainop_type"].astype(str) == "broker_report").to_numpy(bool)
    ok_ir = ir_ei < T_ev
    ir_qa_d = np.zeros((T_ev, N), dtype=np.float32); ir_br_d = np.zeros((T_ev, N), dtype=np.float32)
    if (ok_ir & ir_qa_m).any(): np.add.at(ir_qa_d, (ir_ei[ok_ir & ir_qa_m], ir_cj[ok_ir & ir_qa_m]), 1.0)
    if (ok_ir & ir_br_m).any(): np.add.at(ir_br_d, (ir_ei[ok_ir & ir_br_m], ir_cj[ok_ir & ir_br_m]), 1.0)
    ir_tot_d = ir_qa_d + ir_br_d
    ir_qa_30 = rolling_sum(ir_qa_d, 30, min_p=1)[req_rows_ev].copy()
    ir_br_30 = rolling_sum(ir_br_d, 30, min_p=1)[req_rows_ev].copy()
    ir_tot_15 = rolling_sum(ir_tot_d, 15, min_p=1)[req_rows_ev].copy()
    prior_ir_60 = lag_mat(rolling_sum(ir_tot_d, 60, min_p=1), 1)[req_rows_ev].copy()
    del ir_df, ir_ei, ir_cj, ir_qa_m, ir_br_m, ir_qa_d, ir_br_d, ir_tot_d, plate_birth
    gc.collect()

    # --- D. CNINFO IR Q&A Hard-Verify (Negation-Guarded) vs Soft Evasion (SQLite ?mode=ro) ---
    # Earliest IR Q&A is 2021-01-20, earliest CNINFO notice is 2020-09-11 -> pad_n = i21_ev - 200 covers 100% of 150d+lag30!
    pad_n = max(0, i21_ev - 200)
    T_n = T_ev - pad_n
    req_n = (i21_ev - pad_n) + idx_21_req

    rules = json.load(open(RESEARCH_DIR / "chain_product_concept_rules.json", encoding="utf-8"))
    hv = rules["ir_hard_verify_keywords"]
    ev_r = rules["ir_evasion_penalty_keywords"]
    neg_rx = re.compile(hv["negation_guard_window"]["negation_regex"])
    lb_c = int(hv["negation_guard_window"]["lookback_chars"])
    la_c = int(hv["negation_guard_window"]["lookahead_chars"])
    h_grps = [(g["group_id"], float(g["weight"]), re.compile(g["regex"])) for g in hv["groups"]]
    s_grps = [(g["group_id"], float(g["penalty"]), re.compile(g["regex"])) for g in ev_r["groups"]]
    rx_not_boost = re.compile(hv["notice_title_boost_regex"])
    rx_not_tox = re.compile(hv["toxic_notice_veto_regex"])

    ir_hard_d = np.zeros((T_n, N), dtype=np.float32)
    ir_evas_d = np.zeros((T_n, N), dtype=np.float32)
    ir_neg_trap_d = np.zeros((T_n, N), dtype=np.float32)
    ir_mass_d = np.zeros((T_n, N), dtype=np.float32)
    ir_cert_d = np.zeros((T_n, N), dtype=np.float32)
    ir_cap_d = np.zeros((T_n, N), dtype=np.float32)

    conn_ir = sqlite_ro(DATA_DIR / "cninfo_ir_qa_5y_pit.db")
    cur_ir = conn_ir.execute("SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa WHERE substr(pub_datetime_cst,1,10) <= ? AND fetch_status='DONE'", (cutoff,))
    ib = cur_ir.fetchmany(2500)
    while ib:
        eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in ib], dtype=object), dates_ev, "15:00:00") - pad_n
        for i, (c6, _, ti, ft) in enumerate(ib):
            ei = int(eod[i])
            if ei < 0 or ei >= T_n: continue
            cj = c6_j.get(str(c6).zfill(6))
            if cj is None: continue
            txt = f"{ti or ''}\n{ft or ''}"
            h_sc = n_sc = tr_cnt = 0.0
            for gid, wt, rx in h_grps:
                g_sc = 0.0
                for m in rx.finditer(txt):
                    if neg_rx.search(txt[max(0, m.start() - lb_c) : min(len(txt), m.end() + la_c)]):
                        n_sc += 3.0; tr_cnt += 1.0
                    else:
                        g_sc += wt; h_sc += wt
                if g_sc > 0:
                    if gid == "HARD_MASS_DELIVERY": ir_mass_d[ei, cj] += g_sc
                    elif gid == "HARD_DESIGN_WIN_CERT": ir_cert_d[ei, cj] += g_sc
                    elif gid == "HARD_FULL_CAP_EXPAND": ir_cap_d[ei, cj] += g_sc
            for _gid, pen, rx in s_grps:
                n_sc += len(rx.findall(txt)) * abs(pen)
            ir_hard_d[ei, cj] += h_sc
            ir_evas_d[ei, cj] += n_sc
            ir_neg_trap_d[ei, cj] += tr_cnt
        ib = cur_ir.fetchmany(2500)
    conn_ir.close()

    def _exp_decay_sl(day_mat: np.ndarray, hl: float) -> np.ndarray:
        out_m = np.zeros((T_n, N), dtype=np.float32)
        acc = np.zeros(N, dtype=np.float32)
        dec = np.float32(0.5 ** (1.0 / hl))
        for t in range(T_n):
            acc = acc * dec + day_mat[t]
            out_m[t] = acc
        return out_m[req_n].copy()

    ir_hard_dec30 = _exp_decay_sl(ir_hard_d, 30.0)
    ir_evas_dec30 = _exp_decay_sl(ir_evas_d, 30.0)
    ir_net_dec30 = (ir_hard_dec30 - ir_evas_dec30).astype(np.float32)
    ir_neg_trap_30 = rolling_sum(ir_neg_trap_d, 30, min_p=1)[req_n].copy(); del ir_neg_trap_d
    ir_mass_dec30 = _exp_decay_sl(ir_mass_d, 30.0); del ir_mass_d
    ir_cert_dec30 = _exp_decay_sl(ir_cert_d, 30.0); del ir_cert_d
    ir_cap_dec30 = _exp_decay_sl(ir_cap_d, 30.0); del ir_cap_d
    ir_hard_45 = rolling_sum(ir_hard_d, 45, min_p=1)[req_n].copy(); del ir_hard_d
    ir_net_45 = (ir_hard_45 - rolling_sum(ir_evas_d, 45, min_p=1)[req_n]).astype(np.float32)
    del ir_evas_d
    gc.collect()

    # --- E. CNINFO Notices + Toxic Notices (SQLite ?mode=ro + pit_reg_tox_notices_5y_complete.parquet) ---
    not_boost_d = np.zeros((T_n, N), dtype=np.float32)
    not_tox_d = np.zeros((T_n, N), dtype=np.float32)
    not_surv_d = np.zeros((T_n, N), dtype=np.float32)
    conn_n = sqlite_ro(DATA_DIR / "cninfo_notices_5y_pit.db")
    cur_n = conn_n.execute("SELECT sec_code, pub_datetime_cst, title, ann_type FROM notices WHERE substr(pub_datetime_cst,1,10) <= ?", (cutoff,))
    nb = cur_n.fetchmany(20000)
    while nb:
        eod = map_pub_dt_to_idx(np.array([r[1] or "" for r in nb], dtype=object), dates_ev, "15:00:00") - pad_n
        for i, (c6, _, ti, at) in enumerate(nb):
            ei = int(eod[i])
            if ei < 0 or ei >= T_n: continue
            cj = c6_j.get(str(c6).zfill(6))
            if cj is None: continue
            s = str(ti or "")
            if rx_not_boost.search(s): not_boost_d[ei, cj] += 1.0
            if rx_not_tox.search(s): not_tox_d[ei, cj] += 1.0
            if str(at or "") == "调研活动": not_surv_d[ei, cj] += 1.0
        nb = cur_n.fetchmany(20000)
    conn_n.close()

    tx = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet", columns=["sec_code", "pub_datetime_cst", "title"])
    pa.default_memory_pool().release_unused()
    tx = tx[tx["pub_datetime_cst"].astype(str).str.slice(0, 10) <= cutoff]
    if len(tx):
        tx_eod = map_pub_dt_to_idx(tx["pub_datetime_cst"].to_numpy(object), dates_ev, "15:00:00") - pad_n
        tx_cj = tx["sec_code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).to_numpy(np.int32)
        ok_t = (tx_eod >= 0) & (tx_eod < T_n) & (tx_cj >= 0)
        if ok_t.any(): np.add.at(not_tox_d, (tx_eod[ok_t], tx_cj[ok_t]), 1.0)
    del tx

    not_boost_dec60 = _exp_decay_sl(not_boost_d, 60.0); del not_boost_d
    not_tox_30 = rolling_sum(not_tox_d, 30, min_p=1)[req_n].copy(); del not_tox_d
    not_surv_30 = rolling_sum(not_surv_d, 30, min_p=1)[req_n].copy()
    not_surv_150p30 = lag_mat(rolling_sum(not_surv_d, 150, min_p=1), 30)[req_n].copy(); del not_surv_d
    gc.collect()

    # --- F. LHB + Product Tree + SW2 Heat ---
    lhb_fn = "lhb_stockday_5y_pit_20241231.parquet" if (ctx["is_truncated"] and cutoff == "2024-12-31") else "lhb_stockday_5y_pit_20261125.parquet"
    lhb = pd.read_parquet(LHB_DIR / lhb_fn, columns=["dt", "c6", "lhb_inst_net_yi", "lhb_lhasa_share", "lhb_on"])
    pa.default_memory_pool().release_unused()
    lhb = lhb[lhb["dt"].astype(str).str.slice(0, 10) <= cutoff].copy()
    l_ei = np.searchsorted(dates_ev, lhb["dt"].astype(str).str.slice(0, 10).to_numpy("<U10"), side="right").astype(np.int32) - pad_n
    l_cj = lhb["c6"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).to_numpy(np.int32)
    ok_l = (l_ei >= 0) & (l_ei < T_n) & (l_cj >= 0)
    l_inst = np.zeros((T_n, N), dtype=np.float32)
    l_lhasa = np.zeros((T_n, N), dtype=np.float32)
    l_on = np.zeros((T_n, N), dtype=np.float32)
    if ok_l.any():
        l_inst[l_ei[ok_l], l_cj[ok_l]] = lhb["lhb_inst_net_yi"].fillna(0.0).to_numpy(np.float32)[ok_l]
        l_lhasa[l_ei[ok_l], l_cj[ok_l]] = np.where(lhb["lhb_on"].to_numpy(np.float32)[ok_l] > 0, lhb["lhb_lhasa_share"].fillna(0.5).to_numpy(np.float32)[ok_l], 0.0)
        l_on[l_ei[ok_l], l_cj[ok_l]] = lhb["lhb_on"].fillna(0.0).to_numpy(np.float32)[ok_l]
    del lhb, l_ei, l_cj
    lhb_inst_10 = rolling_sum(l_inst, 10, min_p=1)[req_n].copy(); del l_inst
    lhb_on_10 = rolling_sum(l_on, 10, min_p=1)[req_n].copy(); del l_on
    lhb_lhasa_sum10 = rolling_sum(l_lhasa, 10, min_p=1)[req_n].copy(); del l_lhasa
    lhb_lhasa_10 = np.where(lhb_on_10 > 0, lhb_lhasa_sum10 / np.maximum(lhb_on_10, 1.0), 0.5).astype(np.float32)
    del lhb_lhasa_sum10

    is_mingmen = np.zeros(N, dtype=np.float32)
    has_ptree = np.zeros(N, dtype=np.float32)
    pt = json.load(open(DATA_DIR / "product_tree_map.json", encoding="utf-8"))
    for ent in pt.get("trees", []):
        cj = c6_j.get(str(ent.get("code") or "").strip().zfill(6))
        if cj is not None:
            has_ptree[cj] = 1.0
            if ent.get("is_mingmen"): is_mingmen[cj] = 1.0
    del pt

    heat = pd.read_parquet(DATA_DIR / "pit_flash_ir_industry_heat_2021_2026.parquet", columns=["trade_date", "theme_layer", "theme_id", "retail_lag_z", "inst_lead_minus_retail_lag_3layer", "heat_z_60d"])
    heat = heat[(heat["trade_date"] <= cutoff) & (heat["theme_layer"] == "SW2")].copy()
    d21_i = {str(d): i for i, d in enumerate(dates_ev[i21_ev:])}
    sw2_names = vocab["sw2"]
    sw2_to_id = {nm: idx for idx, nm in enumerate(sw2_names)}
    heat["di"] = heat["trade_date"].map(d21_i).fillna(-1).astype(np.int32)
    heat["ki"] = heat["theme_id"].map(sw2_to_id).fillna(-1).astype(np.int32)
    heat = heat[(heat["di"] >= 0) & (heat["ki"] >= 0)]
    sw2_idx_m = np.where((sw2_21 >= 0) & (sw2_21 < len(sw2_names)), sw2_21, len(sw2_names))
    def _sw2_h(col: str) -> np.ndarray:
        m = np.full((T_21, len(sw2_names) + 1), np.nan, dtype=np.float32)
        m[heat["di"].to_numpy(np.int32), heat["ki"].to_numpy(np.int32)] = heat[col].to_numpy(np.float32)
        return m[idx_21_req[:, None], sw2_idx_m]
    sw2_rlz = _sw2_h("retail_lag_z"); sw2_lmr3 = _sw2_h("inst_lead_minus_retail_lag_3layer"); sw2_hz60 = _sw2_h("heat_z_60d")
    del heat, sw2_idx_m
    gc.collect()

    # Broker reports <=cutoff 30d & 180d for W3 component
    br = pd.read_parquet(DATA_DIR / "a_broker_reports_5y_pit.parquet", columns=["publish_date", "publish_datetime", "code", "org_name"])
    br["pdate"] = br["publish_date"].astype(str).str.slice(0, 10)
    br = br[(br["pdate"] <= cutoff) & (br["org_name"].fillna("").astype(str).str.strip() != "头豹研究院")].copy()
    br["cj"] = br["code"].astype(str).str.strip().str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    br = br[br["cj"] >= 0]
    br["ei"] = map_report_dt_to_idx(br["pdate"].to_numpy(object), br["publish_datetime"].to_numpy(object), dates_ev)
    br = br[(br["ei"] >= 0) & (br["ei"] < T_ev)]
    br_d = np.zeros((T_ev, N), dtype=np.float32)
    np.add.at(br_d, (br["ei"].to_numpy(np.int32), br["cj"].to_numpy(np.int32)), 1.0)
    br_30 = rolling_sum(br_d, 30, min_p=1)[req_rows_ev].copy()
    br_150p30 = lag_mat(rolling_sum(br_d, 150, min_p=1), 30)[req_rows_ev].copy()
    br_fc_inflect = ((br_150p30 <= 1.0) & (br_30 >= 3.0)).astype(np.float32)
    del br, br_d, br_150p30

    # === 4A/4C/4D finish (4B already emitted early to bound peak RSS) ===
    dl_21 = _d("dl_21"); r5_21 = _d("r5_21"); fmv_21 = _d("fmv_21"); rk_spk5_21 = _d("rk_spk5_21")
    ds._lru.clear()
    is_mat180 = (dl_21 >= 180.0).astype(np.float32)
    is_low20 = (r20_21 < 0.05).astype(np.float32)
    has_k15 = (kpl_15_21 >= 1.0).astype(np.float32)
    has_k5 = (kpl_5_21 >= 1.0).astype(np.float32)
    core_m30 = (kpl_match_15 >= 0.30).astype(np.float32)
    any_m5 = (kpl_match_15 >= 0.05).astype(np.float32)
    non_col_10 = (kpl_cum_21 <= 10.0).astype(np.float32)

    _emit("b4_kpl_pullback5_mature", has_k15 * is_mat180 * (r5_21 <= 0.0).astype(np.float32), "Mature stock KPL first-add + 5d pullback", "binary")
    _emit("b4_kpl_lowpos20_mature", has_k15 * is_mat180 * is_low20, "Mature stock KPL first-add + r20 < 5%", "binary")
    _emit("b4_kpl_anti_chase_spike25", -(has_k15 * (r20_21 >= 0.25).astype(np.float32)), "Veto: chasing KPL add after >=25% 20d run", "binary")
    _emit("b4_kpl_anti_subnew_180", -(has_k15 * (dl_21 < 180.0).astype(np.float32)), "Veto: sub-new <180d KPL add trap", "binary")
    _emit("b4_kpl_industrial_purity_15", (kpl_ind_15 * 2.0 - has_k15) * (1.0 - (kpl_style_15 > 0).astype(np.float32)), "Industrial concept vs style-noise tag score")
    _emit("b4_kpl_causal_plate_age", np.where(has_k15 > 0, np.log1p(np.maximum(kpl_age_15, 0.0)), np.nan).astype(np.float32), "Log1p causal plate age days at KPL add")
    _emit("b4_kpl_large_150_buffer", has_k15 * (fmv_21 >= 150.0).astype(np.float32), "Large-cap >=150yi institutional KPL absorption", "binary")
    _emit("b4_kpl_anti_micro_lt30", -(has_k15 * (fmv_21 < 30.0).astype(np.float32)), "Veto: microcap <30yi KPL shock", "binary")
    _emit("b4_kpl_midpos_decay_20d", np.where(r20_21 < 0.10, np.clip(1.0 - kpl_since_21 / 20.0, 0.0, 1.0), 0.0).astype(np.float32), "Non-chasing <10% r20 post-KPL 20d decay")
    _emit("b4_kpl_core30_lowpos", has_k15 * is_mat180 * is_low20 * core_m30, "Low-pos KPL first-add + >=30% MAINOP product match", "binary")
    _emit("b4_kpl_anti_fringe_chase", -((has_k15 > 0.5) & (kpl_ind_15 > 0) & (kpl_match_15 < 0.05) & (r20_21 >= 0.25)).astype(np.float32), "Veto: <5% match fringe concept after +25% spike", "binary")
    _emit("b4_kpl_anti_sw2_retail_overheat", -((has_k15 > 0.5) & (sw2_rlz > 1.0)).astype(np.float32), "Veto: KPL add inside retail-crowded SW2", "binary")
    _emit("b4_kpl_cool_theme_filter", ((has_k15 > 0.5) & (sw2_hz60 <= 0.0) & (r20_21 < 0.10)).astype(np.float32), "Cool-theme non-chased KPL add", "binary")
    _emit("b4_kpl_anti_hottheme_chase", -((has_k15 > 0.5) & (sw2_hz60 > 0.5) & (r20_21 >= 0.15)).astype(np.float32), "Double penalty: hot SW2 + extended +15% KPL add", "binary")
    _emit("b4_kpl_anti_serial_180d_ge3", -(kpl_180_21 >= 3.0).astype(np.float32), "Veto: >=3 distinct KPL adds in 180d serial collector", "binary")
    _emit("b4_kpl_clean_1to3_lowpos", has_k15 * is_mat180 * is_low20 * ((kpl_cum_21 >= 1.0) & (kpl_cum_21 <= 3.0)).astype(np.float32), "Clean 1..3 cumulative KPL concepts + low-pos", "binary")
    _emit("b4_kpl_anti_fade_recidivist", -kpl_fade_15, "Veto: habitual >=70% 5d fade KPL recidivist", "binary")
    _emit("b4_kpl_causal_cum_cnt_neg", -np.log1p(np.maximum(kpl_cum_21 - 3.0, 0.0)).astype(np.float32), "Anti-bloat penalty for cumulative KPL tags")
    _emit("b4_kpl_anti_style_shell_tag", -(kpl_style_15 >= 1.0).astype(np.float32), "Veto: style/shell KPL tag", "binary")
    _emit("b4_kpl_collector_ge8_unmatched", -((kpl_cum_21 >= 8.0) & (kpl_match_15 < 0.05)).astype(np.float32), "Veto: >=8 tags collector with <5% product match", "binary")
    _emit("b4_kpl_anti_60d_burst_ge2", -(kpl_60_21 >= 2.0).astype(np.float32), "Veto: >=2 new concepts added inside 60d", "binary")
    _emit("b4_kpl_clean_ind_ratio", np.where(kpl_cum_21 >= 1.0, kpl_ind_cum / np.maximum(kpl_cum_21, 1.0), np.nan).astype(np.float32), "Industrial vs total cumulative KPL concept ratio")
    _emit("b4_kpl_cohort_5d_breadth", kpl_coh_15, "Simultaneous peer additions into same KPL plate")
    _emit("b4_kpl_emerge_120d_30d", kpl_em_30, "Fresh additions into <=120d-old KPL plates 30d")
    _emit("b4_kpl_focus_le12_bonus", np.clip((12.0 - kpl_cum_21) / 12.0, 0.0, 1.0) * (kpl_cum_21 >= 1.0).astype(np.float32), "Focused <=12 concept purity bonus")
    _emit("b4_kpl_core_x_spk5", (0.2 + 0.8 * (has_k15 * non_col_10 * np.maximum(any_m5, (mp_top1_21 >= 0.30).astype(np.float32)))) * rk_spk5_21, "Clean KPL + core product x 5d volume breakout")
    del dl_21, fmv_21, rk_spk5_21, kpl_ind_15, kpl_style_15, kpl_age_15, kpl_since_21, sw2_hz60, kpl_ind_cum, kpl_coh_15, kpl_em_30, kpl_60_21, kpl_5_21, any_m5, non_col_10
    gc.collect()

    # === 4C: CNINFO IR Q&A Hard-Verify + Notices + KPL<->IR Sequencing (26 factors) ===
    seq_kpl_ir = ((prior_kpl_60 >= 1.0) & (ir_tot_15 >= 1.0)).astype(np.float32)
    seq_ir_kpl = ((prior_ir_60 >= 1.0) & (has_k5 > 0.5)).astype(np.float32)
    _emit("b4_ir_hard_decay30", ir_hard_dec30, "CNINFO IR Q&A negation-guarded HARD verify 30d decay")
    _emit("b4_ir_evasion_pen30", -ir_evas_dec30, "CNINFO IR Q&A SOFT evasion + negated claim penalty")
    _emit("b4_ir_net_auth_decay30", ir_net_dec30, "CNINFO IR Q&A Net Authenticity (Hard - Evasion) 30d")
    _emit("b4_ir_anti_negated_trap", -ir_neg_trap_30, "Negated hard-claim trap count in 30d")
    _emit("b4_ir_mass_delivery_30", ir_mass_dec30, "IR Q&A mass delivery / scale commercialization score")
    _emit("b4_ir_design_win_cert_30", ir_cert_dec30, "IR Q&A design-win / certification / NMPA-FDA score")
    _emit("b4_ir_full_cap_expand_30", ir_cap_dec30, "IR Q&A full utilization / cap expansion score")
    _emit("b4_not_major_contract_dec60", not_boost_dec60, "CNINFO Notice major contract / approval 60d decay")
    _emit("b4_not_anti_toxic_veto", -(not_tox_30 >= 1.0).astype(np.float32), "Toxic notice veto (CSRC inquiry / cut / reduce)", "binary")
    _emit("b4_not_net_pulse_60", (not_boost_dec60 - 5.0 * (not_tox_30 >= 1.0).astype(np.float32)).astype(np.float32), "Net CNINFO notice catalyst minus toxic veto")
    _emit("b4_ir_concept_qa_30d", ir_qa_30, "CNINFO IR Q&A concept first-mentions 30d")
    _emit("b4_ir_concept_br_30d", ir_br_30, "Broker report concept first-mentions 30d")
    _emit("b4_ir_qa_small_lt50", ((ir_qa_30 >= 1.0) & (tmv_21 < 50.0)).astype(np.float32), "<50yi IR Q&A concept confirmation", "binary")
    _emit("b4_ir_br_small_lt50", ((ir_br_30 >= 1.0) & (tmv_21 < 50.0)).astype(np.float32), "<50yi broker concept first discovery", "binary")
    _emit("b4_ir_br_anti_large150", -((ir_br_30 >= 1.0) & (tmv_21 >= 150.0)).astype(np.float32), "Veto: >=150yi large-cap late broker concept tag", "binary")
    _emit("b4_ir_qa_lowpos_r20", ((ir_qa_30 >= 1.0) & (r20_21 < 0.10)).astype(np.float32), "Low-pos IR Q&A concept mention (r20 < 10%)", "binary")
    _emit("b4_seq_kpl_then_ir_confirm", seq_kpl_ir, "Positive sequence: KPL add -> later IR/broker same-concept confirm", "binary")
    _emit("b4_anti_ir_then_kpl_sellnews", -seq_ir_kpl, "Sell-the-news veto: IR/broker first -> later KPL add", "binary")
    _emit("b4_seq_kpl_then_hard_ir", ((kpl_30_21 >= 1.0) & (ir_net_dec30 > 0.0)).astype(np.float32), "KPL 30d concept + net positive hard IR verify", "binary")
    _emit("b4_seq_kpl_ir_x_core30", seq_kpl_ir * (mp_top1_21 >= 0.30).astype(np.float32), "KPL->IR sequence x core >=30% product", "binary")
    _emit("b4_seq_kpl_ir_x_lowpos", seq_kpl_ir * (r20_21 < 0.10).astype(np.float32), "KPL->IR sequence x r20 < 10%", "binary")
    _emit("b4_ir_45d_net_with_kpl15", has_k15 * (ir_net_45 > 0.0).astype(np.float32), "Fresh KPL add backed by 45d net IR/notice verify", "binary")
    rk_auth = cs_rank_pct(ir_net_dec30 + not_boost_dec60, trad_21)
    _emit("b4_ir_not_rank_x_dd60", rk_auth * rk_dd60_21, "IR+Notice hard-verify rank x dd60 oversold")
    _emit("b4_ir_not_rank_x_sw2_3l", rk_auth * cs_rank_pct(sw2_lmr3, trad_21), "IR+Notice rank x SW2 3-layer LMR")
    _emit("b4_ir_hard_x_newline5_20", np.clip(ir_net_dec30, 0.0, 20.0) * sw_sweet_5_20, "IR net hard verify x 5-20% new-product split")
    _emit("b4_not_survey_inflect_30", ((not_surv_150p30 <= 1.0) & (not_surv_30 >= 2.0)).astype(np.float32), "CNINFO survey activity notice cold inflection", "binary")
    del ir_neg_trap_30, ir_mass_dec30, ir_cert_dec30, ir_cap_dec30, ir_net_45, ir_br_30, prior_ir_60, prior_kpl_60, ir_tot_15, not_surv_30, not_surv_150p30
    gc.collect()

    # === 4D: LHB Institutional Quality + ProductTree + 4D W1-W4 Authenticity Scores (26 factors) ===
    spk5_21 = _d("spk5_21")
    prev_ldr_21 = _d("prev_ldr_21")
    lhb_clean_inst = ((lhb_inst_10 > 0.0) & (lhb_lhasa_10 < 0.35)).astype(np.float32)
    _emit("b4_lhb_inst_net_10d", lhb_inst_10, "LHB institutional net buy 10d (yi, excl post-cutoff)")
    _emit("b4_lhb_non_lhasa_quality", lhb_clean_inst, "LHB inst net >0 & Lhasa retail share <35%", "binary")
    _emit("b4_lhb_lhasa_poison_veto", -((lhb_on_10 >= 1.0) & (lhb_lhasa_10 >= 0.45) & (lhb_inst_10 <= 0.0)).astype(np.float32), "Veto: LHB Lhasa retail >=45% with <=0 inst net", "binary")
    _emit("b4_kpl_15d_x_lhb_clean", has_k15 * lhb_clean_inst, "True KPL first-add x clean LHB institutional validation", "binary")
    _emit("b4_kpl_15d_x_vol18", has_k15 * (spk5_21 >= 1.80).astype(np.float32), "True KPL first-add x >=1.8x volume confirm", "binary")
    _emit("b4_ptree_is_mingmen", np.broadcast_to(is_mingmen[None, :], (M21, N)).astype(np.float32), "ProductTree map is_mingmen core bottleneck", "binary")
    _emit("b4_ptree_mapped_flag", np.broadcast_to(has_ptree[None, :], (M21, N)).astype(np.float32), "ProductTree verified supply-chain member", "binary")
    _emit("b4_ptree_x_ir_hard", np.broadcast_to(has_ptree[None, :], (M21, N)) * rk_auth, "ProductTree member x IR+Notice hard verify")
    _emit("b4_mingmen_x_new_line", np.broadcast_to(is_mingmen[None, :], (M21, N)) * (0.3 + 0.7 * sw_sweet_5_20) * rk_dd60_21, "Mingmen bottleneck x 5-20% new-product x dd60")

    # Full 4D W1-W4 Supply-Chain Authenticity Score (strictly calibrated to [0, 100])
    w1_prod = (
        np.clip(np.nan_to_num(mp_hhi_21, 0.25) * 18.0, 0.0, 12.0)
        + 10.0 * sw_sweet_5_20
        + 2.5 * co_exp
    )
    w1_prod = np.clip(w1_prod - 30.0 * pass_trap, -30.0, 30.0)

    w2_ir_not = np.clip(
        2.2 * np.maximum(ir_hard_dec30, 0.0)
        + 2.5 * np.maximum(not_boost_dec60, 0.0)
        - 1.8 * np.maximum(ir_evas_dec30, 0.0),
        -15.0, 30.0,
    )

    w3_brk = np.clip(
        12.0 * br_fc_inflect
        + 8.0 * ((br_30 >= 2.0) & (br_30 <= 8.0)).astype(np.float32),
        0.0, 20.0,
    )

    w4_kpl_tape = np.clip(
        8.0 * (has_k15 * (spk5_21 >= 1.50).astype(np.float32))
        + 7.0 * lhb_clean_inst
        + 5.0 * (has_k15 * (kpl_cum_21 <= 12.0).astype(np.float32))
        + 5.0 * seq_kpl_ir,
        0.0, 20.0,
    )

    pen_veto = (
        -35.0 * (not_tox_30 >= 1.0).astype(np.float32)
        - 25.0 * ((kpl_cum_21 > 18.0) & (kpl_match_15 < 0.05) & (ir_hard_dec30 <= 0.0)).astype(np.float32)
        - 20.0 * kpl_fade_15
        - 15.0 * seq_ir_kpl
    ).astype(np.float32)

    auth_4d = np.clip(w1_prod + w2_ir_not + w3_brk + w4_kpl_tape + pen_veto, 0.0, 100.0).astype(np.float32)

    _emit("b4_w1_product_purity_30", np.clip(w1_prod, 0.0, 30.0).astype(np.float32), "4D Authenticity W1 Product Purity Score [0..30]")
    _emit("b4_w2_ir_notice_30", np.clip(w2_ir_not, 0.0, 30.0).astype(np.float32), "4D Authenticity W2 IR+Notice Hard Verify [0..30]")
    _emit("b4_w3_broker_survey_20", w3_brk.astype(np.float32), "4D Authenticity W3 Broker Inflection [0..20]")
    _emit("b4_w4_concept_tape_20", w4_kpl_tape.astype(np.float32), "4D Authenticity W4 Concept+LHB Tape [0..20]")
    _emit("b4_auth_penalty_veto", pen_veto, "4D Authenticity Toxic/Collector/Fade Veto Penalty")
    _emit("b4_auth_4d_total_100", auth_4d, "Total 4D Supply-Chain Authenticity Score [0..100]")
    _emit("b4_s2_auth_band_gate", ((auth_4d >= 52.0) & ((auth_4d < 72.0) | (has_k15 > 0) | (br_fc_inflect > 0))).astype(np.float32), "S2 Authenticity band 52-71 or early inflection >=72", "binary")
    _emit("b4_auth_reject_lt52_veto", -(auth_4d < 52.0).astype(np.float32), "Reject <52 authenticity threshold penalty", "binary")

    # Cross-source high-coverage composites
    rk_w1 = cs_rank_pct(w1_prod, trad_21)
    rk_w4 = cs_rank_pct(auth_4d, trad_21)
    _emit("b4_auth_x_dd60", rk_w4 * rk_dd60_21, "4D Authenticity rank x dd60 oversold")
    _emit("b4_auth_x_prevldr", rk_w4 * prev_ldr_21, "4D Authenticity rank x prev_leader")
    _emit("b4_auth_x_sw2_3l", rk_w4 * cs_rank_pct(sw2_lmr3, trad_21), "4D Authenticity rank x SW2 3L LMR")
    _emit("b4_auth_x_in_sw2_mid", rk_w4 * within_sw_rank_pct(r20_21, sw2_21, trad_21, unk2, 4), "4D Authenticity rank x intra-SW2 momentum rank")
    _emit("b4_w1_x_ir_net", rk_w1 * rk_auth, "W1 Product purity x W2 IR+Notice hard verify")
    _emit("b4_s2_comp_concept_auth", (25.0 * has_k15 * is_mat180 * is_low20 + 25.0 * core_m30 + 20.0 * seq_kpl_ir + 15.0 * (kpl_cum_21 <= 3.0).astype(np.float32) + 15.0 * (np.nan_to_num(sw2_rlz, 0.0) <= 0.5).astype(np.float32) - 35.0 * np.maximum((r20_21 >= 0.25).astype(np.float32), np.maximum((kpl_180_21 >= 3.0).astype(np.float32), seq_ir_kpl))).astype(np.float32), "CP_D6_08 S2 composite concept authenticity score")
    _emit("b4_s3_comp_prod_inflect", (35.0 * sw_sweet_5_20 * (r20_21 < 0.10).astype(np.float32) + 25.0 * ((mp_top1_21 >= 0.30) & (mp_top1_gm_yoy_21 > 0) & (mp_top1_gm_yoy_21 < 0.02)).astype(np.float32) + 20.0 * seq_kpl_ir + 20.0 * ((tmv_21 >= 50.0) & (tmv_21 < 150.0)).astype(np.float32) - 30.0 * ((tmv_21 >= 150.0) & (mp_top1_gm_yoy_21 >= 0.02)).astype(np.float32)).astype(np.float32), "CP_D6_09 S3 composite product inflection score")
    _emit("b4_s1_oversold_auth_rebound", (is_mat180 * (r5_21 <= 0.0).astype(np.float32) * np.maximum(has_k15, (ir_qa_30 >= 1.0).astype(np.float32)) * np.maximum(core_m30, (mp_top1_21 >= 0.30).astype(np.float32)) * (kpl_180_21 < 3.0).astype(np.float32)).astype(np.float32), "CP_D6_10 Oversold authentic concept rebound", "binary")
    _emit("b4_auth_4d_anti_fade_master", rk_w4 * (1.0 - 0.5 * kpl_fade_15) * (1.0 - 0.5 * pass_trap) * (1.0 - 0.5 * (not_tox_30 >= 1.0).astype(np.float32)), "Master 4D authenticity minus fade/passthrough/toxic mines")

    gc.collect()
    check_mem("W2B_P2_Domain4")
    print(f"[S2-W2B-P2 D4 DONE] {len(collector.registry)} factors in {time.time()-t0:.1f}s", flush=True)
