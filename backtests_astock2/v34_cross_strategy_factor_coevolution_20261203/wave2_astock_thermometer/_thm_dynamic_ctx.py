#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_thm_dynamic_ctx.py — Build strictly PIT (<= end_cutoff), zero-financial dynamic theme
context combining:
  - astock M1 / M1_X / M2 / M3 / M4 dynamic concept & auction thermometer
  - Universal Theme Engine V1 M2/M3 (fine vs coarse mainline + 4-stage lifecycle)
  - Zero-financial SUB_THEME membership (NO MAINOP_PRODUCT_PIT / IR_REPORT_CONCEPT_MENTION_PIT)
  - SW2 & SUB_THEME flash/IR heat with causal EOD (_t1 news) vs T+1 (T-close news) split
  - Causal high-dragon break / nuke & T0_TAPE fangong window
SQLite strictly ?mode=ro. Zero yfinance (D12).
"""
from __future__ import annotations

import bisect
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

from _thm_pit_builders import (
    CB_PIT, GENERIC_NOISE, HEAT_PARQ, IR_QA_DB, KPL_MERGED, ZT_DB,
    load_us_sector_baskets, norm_tag, parse_fine_coarse, parse_kpl_tags_set, td,
)

IR_DENIAL_RE = re.compile(
    r"(?:暂未涉及|尚未(?:开展|涉及|供货|合作|量产|研发|实现|形成|进入)|"
    r"暂无(?:涉及|相关|合作|业务|计划|订单)|不存在.*?(?:供货|合作|业务)|"
    r"未直接供货|没有涉及|不涉及|未开展|无相关(?:业务|产品|合作)|"
    r"暂未生产|并未涉及|暂未形成|未直接向|不生产|未生产|未供货|无业务往来)"
)


def _build_zero_fin_sub_theme_map(hub: dict[str, Any], alt: dict[str, Any], end_cutoff: str) -> dict[str, list[tuple[str, str]]]:
    """Map c6 -> sorted [(avail_date, sub_theme_id)] strictly <= end_cutoff using fast C-AC without MAINOP/IR_REPORT."""
    import ctypes
    from _thm_pit_builders import SIM
    dates, codes, c2j = hub["dates"], hub["codes"], hub["c2j"]
    name_to_subs: dict[str, list[str]] = defaultdict(list)
    term_subs: dict[str, list[str]] = defaultdict(list)
    for tid, _, _, kws in td.SUB_THEME_DEFS:
        for kw in kws:
            if not kw.startswith("RAW:"):
                term_subs[kw].append(tid)
                if len(kw) >= 3 and re.fullmatch(r"[\u4e00-\u9fa5A-Za-z0-9]+", kw):
                    name_to_subs[kw].append(tid)

    all_pats = sorted(term_subs.keys())
    pat_tids = [tuple(term_subs[w]) for w in all_pats]
    lib = ctypes.CDLL(str(SIM / "backtests_astock2/v4_wave0_data_builders/_ac_fast.so"))
    lib.ac_create.argtypes = [ctypes.c_int32]; lib.ac_create.restype = ctypes.c_void_p
    lib.ac_add_pattern.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]; lib.ac_add_pattern.restype = ctypes.c_int32
    lib.ac_build.argtypes = [ctypes.c_void_p]; lib.ac_build.restype = ctypes.c_int32
    lib.ac_scan_unique.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]; lib.ac_scan_unique.restype = ctypes.c_int32
    lib.ac_free.argtypes = [ctypes.c_void_p]

    ac = lib.ac_create(len(all_pats) + 4)
    for pid, w in enumerate(all_pats):
        wb = w.encode("utf-8")
        is_asc = 1 if re.fullmatch(r"[A-Za-z0-9\-\+\./ ]+", w) else 0
        lib.ac_add_pattern(ac, wb, len(wb), pid, is_asc)
    lib.ac_build(ac)
    out_buf = (ctypes.c_int32 * 256)()
    scan_fn = lib.ac_scan_unique
    re_gold = re.compile(r"黄金(?!周|时代|时段|时间|法则|分割|期|交叉)")

    events: dict[str, list[tuple[str, str]]] = defaultdict(list)
    # 1. PIT stock name match via alt["name_tl"]
    for j, (tis_arr, nms) in alt["name_tl"].items():
        c6 = str(codes[j])
        for ti_ev, nm in zip(tis_arr, nms):
            nm_c = str(nm).replace("*ST", "").replace("ST", "").strip()
            for cand_nm in (str(nm).strip(), nm_c):
                if cand_nm in name_to_subs:
                    dt_s = str(dates[int(ti_ev)])
                    for tid in name_to_subs[cand_nm]:
                        events[c6].append((dt_s, tid))

    def _scan_add(c6_s: str, dt_s: str, txt: str) -> None:
        b = txt.encode("utf-8", errors="ignore")
        nh = scan_fn(ac, b, len(b), out_buf, 256)
        for k_i in range(nh):
            for tid in pat_tids[out_buf[k_i]]:
                events[c6_s].append((dt_s, tid))
        if "黄金" in txt and re_gold.search(txt):
            events[c6_s].append((dt_s, "SUB_GOLD_PRECIOUS"))

    # 2. KPL_CONCEPT_FIRST_ADD_PIT (strictly zero MAINOP / IR_REPORT)
    cb = pd.read_parquet(CB_PIT, columns=["record_type", "pit_avail_date", "code", "item_name", "detail_text"])
    cb = cb[(cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT") & (cb["pit_avail_date"].astype(str).str[:10] <= end_cutoff)]
    for r in cb.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        if c6 in c2j:
            _scan_add(c6, str(r.pit_avail_date)[:10], f"{r.item_name or ''} {r.detail_text or ''}")
    del cb

    # 3. Non-denial CNINFO IR QA text <= end_cutoff
    con_ir = sqlite3.connect(f"file:{IR_QA_DB}?mode=ro", uri=True)
    for sc, pub_s, ttl, ftxt in con_ir.execute(
        "SELECT sec_code, pub_datetime_cst, title, full_text FROM ir_qa WHERE substr(pub_datetime_cst,1,10) <= ?",
        (end_cutoff,),
    ):
        c6 = str(sc or "").zfill(6)
        if c6 not in c2j or not pub_s:
            continue
        txt = f"{ttl or ''} {str(ftxt or '')[:1500]}"
        if IR_DENIAL_RE.search(txt):
            continue
        _scan_add(c6, str(pub_s)[:10], txt)
    con_ir.close()
    lib.ac_free(ac)

    out: dict[str, list[tuple[str, str]]] = {}
    for c6, lst in events.items():
        fs: dict[str, str] = {}
        for dt_s, tid in lst:
            if tid not in fs or dt_s < fs[tid]:
                fs[tid] = dt_s
        out[c6] = sorted((dt_s, tid) for tid, dt_s in fs.items())
    return out


def _build_dynamic_kpl_zt(hub: dict[str, Any], end_cutoff: str) -> dict[str, Any]:
    dates, d2i, c2j = hub["dates"], hub["d2i"], hub["c2j"]
    T = hub["T"]
    amt, is_20, ao, ah_u, al_u, ac_ff, ht, lim_20 = (
        hub["amt"], hub["is_20_mat"], hub["ao"], hub["ah_u"], hub["al_u"], hub["ac_ff"], hub["ht"],
        np.where((hub["board_id"] == 2) | (hub["board_id"] == 3), 0.20, 0.10),
    )
    pac = np.vstack([np.full((1, hub["N"]), np.nan, dtype=np.float32), ac_ff[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        op_pct = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    is_yizi_open = ht & (np.abs(ah_u - al_u) <= np.maximum(ah_u * 1e-4, 1e-4)) & (op_pct >= lim_20[None, :] - 0.003)
    is_open_zt = ht & (op_pct >= lim_20[None, :] - 0.003)

    # 1. KPL JSONL (2018..2026-12-02)
    kpl_day_tags: dict[tuple[str, str], set[str]] = {}
    kpl_day_fc: dict[tuple[str, str], tuple[list[str], list[str]]] = {}
    with open(KPL_MERGED, encoding="utf-8") as f:
        for ln in f:
            o = json.loads(ln)
            dt = str(o.get("date", ""))[:10]
            if dt < "2020-06-01" or dt > end_cutoff or dt not in d2i:
                continue
            for p in o.get("plates", []):
                pl = str(p.get("plate", "")).strip()
                for st in p.get("stocks", []):
                    if not st or not st[0]:
                        continue
                    c6 = str(st[0]).zfill(6)
                    if c6 not in c2j:
                        continue
                    r2 = str(st[2]) if len(st) > 2 else ""
                    r3 = str(st[3]) if len(st) > 3 else ""
                    tags = parse_kpl_tags_set([pl, r2, r3])
                    if tags:
                        kpl_day_tags.setdefault((dt, c6), set()).update(tags)
                    fn, co = parse_fine_coarse(pl, r2, r3)
                    if fn or co:
                        prev_fn, prev_co = kpl_day_fc.get((dt, c6), ([], []))
                        kpl_day_fc[(dt, c6)] = (list(dict.fromkeys(prev_fn + fn)), list(dict.fromkeys(prev_co + co)))

    # 2. ZT Micro Tape (?mode=ro)
    con_zt = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
    zt_df = pd.read_sql_query(
        "SELECT trade_date, sec_code, sec_name, first_seal_time, seal_amount, board_count, open_board_count, plate_name, reason_desc "
        "FROM zt_micro_tape WHERE trade_date >= '2020-08-24' AND trade_date <= ?",
        con_zt, params=(end_cutoff,),
    )
    con_zt.close()
    zt_df["c6"] = zt_df["sec_code"].astype(str).str.zfill(6)
    zt_df["dt"] = zt_df["trade_date"].astype(str).str[:10]
    zt_df = zt_df[zt_df["c6"].isin(c2j) & zt_df["dt"].isin(d2i)].copy()
    zt_df = zt_df[~zt_df["sec_name"].fillna("").astype(str).str.contains("ST|退", regex=True)].reset_index(drop=True)

    stock_zt_events: dict[str, list[tuple[int, set[str]]]] = defaultdict(list)
    stock_fc_events: dict[str, list[tuple[int, list[str], list[str]]]] = defaultdict(list)
    concept_daily: list[dict[str, dict[str, Any]]] = [defaultdict(lambda: {
        "zt_cnt": 0, "yizi_cnt": 0, "early_turn_cnt": 0, "early35_cnt": 0,
        "big_yizi_cnt": 0, "hi_board_cnt": 0, "max_board": 0, "pion_w": 0.0,
        "cm20_cnt": 0, "lb2_cnt": 0, "lb3_cnt": 0, "lb4_cnt": 0, "zt_j": [],
    }) for _ in range(T)]
    day_tot_pion_w = np.zeros(T, dtype=np.float64)
    day_tot_zt = np.zeros(T, dtype=np.int32)
    day_tot_yizi = np.zeros(T, dtype=np.int32)

    fine_zt: list[Counter[str]] = [Counter() for _ in range(T)]
    fine_ge3: list[Counter[str]] = [Counter() for _ in range(T)]
    fine_maxb: list[Counter[str]] = [Counter() for _ in range(T)]
    coarse_zt: list[Counter[str]] = [Counter() for _ in range(T)]
    coarse_ge3: list[Counter[str]] = [Counter() for _ in range(T)]
    seen_fc_day: set[tuple[int, str]] = set()

    for r in zt_df.itertuples(index=False):
        ti = d2i[r.dt]
        j = c2j[r.c6]
        tags = kpl_day_tags.get((r.dt, r.c6))
        if not tags:
            fb = [str(r.plate_name or "")]
            head = str(r.reason_desc or "").split("；")[0].split(";")[0].strip()
            if 1 <= len(head) <= 18:
                fb.append(head)
            tags = parse_kpl_tags_set(fb)
        fn, co = kpl_day_fc.get((r.dt, r.c6), ([], []))
        if not fn and not co:
            fn, co = parse_fine_coarse(str(r.plate_name or ""), "", str(r.reason_desc or ""))

        bc = 1 if pd.isna(r.board_count) else int(r.board_count)
        if fn or co:
            stock_fc_events[r.c6].append((ti, fn, co))
            seen_fc_day.add((ti, r.c6))
            for f in fn:
                fine_zt[ti][f] += 1
                if bc >= 3:
                    fine_ge3[ti][f] += 1
                if bc > fine_maxb[ti][f]:
                    fine_maxb[ti][f] = bc
            for c_p in co:
                coarse_zt[ti][c_p] += 1
                if bc >= 3:
                    coarse_ge3[ti][c_p] += 1

        if not tags:
            continue
        stock_zt_events[r.c6].append((ti, tags))
        fst = str(r.first_seal_time or "15:00:00")
        obc = 0 if pd.isna(r.open_board_count) else int(r.open_board_count)
        sa = 0.0 if pd.isna(r.seal_amount) else float(r.seal_amount)
        day_amt = float(amt[ti, j])
        seal_r = sa / day_amt if day_amt > 1e5 else 0.0
        is_yizi = (fst <= "09:30:00") and (obc == 0)
        is_early_turn = (not is_yizi) and (fst > "09:25:00") and (fst <= "09:45:00")
        is_early35 = (not is_yizi) and (fst > "09:25:00") and (fst <= "09:35:00")
        is_big_yizi = is_yizi and ((sa >= 1e8) or (seal_r >= 0.30))
        is_hi_board = bc >= 3
        pw = 1.5 * float(is_early_turn) + 1.0 * float(is_big_yizi) + 2.0 * float(is_hi_board)
        if pw == 0.0 and fst <= "10:00:00":
            pw = 0.5
        is_20c = bool(is_20[ti, j])

        day_tot_pion_w[ti] += pw
        day_tot_zt[ti] += 1
        day_tot_yizi[ti] += int(is_yizi)
        cd_t = concept_daily[ti]
        for c in tags:
            st = cd_t[c]
            st["zt_cnt"] += 1
            st["yizi_cnt"] += int(is_yizi)
            st["early_turn_cnt"] += int(is_early_turn)
            st["early35_cnt"] += int(is_early35)
            st["big_yizi_cnt"] += int(is_big_yizi)
            st["hi_board_cnt"] += int(is_hi_board)
            if bc > st["max_board"]:
                st["max_board"] = bc
            st["pion_w"] += pw
            st["cm20_cnt"] += int(is_20c)
            st["lb2_cnt"] += int(bc == 2)
            st["lb3_cnt"] += int(bc >= 3)
            st["lb4_cnt"] += int(bc >= 4)
            st["zt_j"].append(j)

    # Also merge non-ZT KPL days into stock_fc_events & stock_zt_events fallback
    for (dt_s, c6), (fn, co) in kpl_day_fc.items():
        ti = d2i.get(dt_s, -1)
        if ti >= 0 and (ti, c6) not in seen_fc_day:
            stock_fc_events[c6].append((ti, fn, co))
    for c6 in stock_zt_events:
        stock_zt_events[c6].sort(key=lambda x: x[0])
    for c6 in stock_fc_events:
        stock_fc_events[c6].sort(key=lambda x: x[0])

    # KPL_CONCEPT_FIRST_ADD_PIT fallback strictly <= end_cutoff (ZERO IR_REPORT / MAINOP)
    cb = pd.read_parquet(CB_PIT, columns=["record_type", "pit_avail_date", "code", "item_name"])
    cb = cb[(cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT") & (cb["pit_avail_date"].astype(str).str[:10] <= end_cutoff)]
    cb_fallback: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in cb.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        it = norm_tag(str(r.item_name or ""))
        if c6 in c2j and it and len(it) <= 18:
            cb_fallback[c6].append((str(r.pit_avail_date)[:10], it))
    for c6 in cb_fallback:
        cb_fallback[c6].sort(key=lambda x: x[0])

    # Precompute M1 3d/5d & M3 awakening state ONLY over sparse active concept days (< 0.8s!)
    m1_roll_cache: list[dict[str, tuple[float, int, int, int, int, int, int]]] = [{} for _ in range(T)]
    m3_state_cache: list[dict[str, tuple[int, int, int, int, int, int, int, int]]] = [{} for _ in range(T)]
    concept_tis: dict[str, list[int]] = defaultdict(list)
    for ti in range(T):
        for c in concept_daily[ti]:
            concept_tis[c].append(ti)

    for c, hit_tis in concept_tis.items():
        cand_tis = sorted({min(T - 1, th + d) for th in hit_tis for d in range(5)})
        for ti in cand_tis:
            pw3, et3, zt3, mb3, cm20_3, lb3_3, zt5 = 0.0, 0, 0, 0, 0, 0, 0
            for k in range(5):
                tk = ti - k
                if tk < 0:
                    continue
                sk = concept_daily[tk].get(c)
                if sk is not None:
                    zt5 += int(sk["zt_cnt"])
                    if k < 3:
                        dec = (1.0, 0.7, 0.5)[k]
                        pw3 += dec * float(sk["pion_w"])
                        et3 += int(sk["early_turn_cnt"])
                        zt3 += int(sk["zt_cnt"])
                        mb3 = max(mb3, int(sk["max_board"]))
                        cm20_3 += int(sk["cm20_cnt"])
                        lb3_3 += int(sk["lb3_cnt"])
            m1_roll_cache[ti][c] = (pw3, et3, zt3, mb3, cm20_3, lb3_3, zt5)
        for ti in hit_tis:
            s0 = concept_daily[ti][c]
            if int(s0["zt_cnt"]) >= 2:
                zt_now = int(s0["zt_cnt"])
                et_now = int(s0["early_turn_cnt"])
                gap_first = 999
                ml_20_90 = 0; ml_15_90 = 0
                mx_zt_20_90 = 0; mx_bd_20_90 = 0
                rec7_mx_zt = 0; rec7_mx_bd = 0
                quiet_streak = 0; still_quiet = True
                for k in range(1, 121):
                    tk = ti - k
                    if tk < 0:
                        break
                    sk = concept_daily[tk].get(c)
                    z_k = int(sk["zt_cnt"]) if sk else 0
                    b_k = int(sk["max_board"]) if sk else 0
                    if k <= 7:
                        rec7_mx_zt = max(rec7_mx_zt, z_k)
                        rec7_mx_bd = max(rec7_mx_bd, b_k)
                    if still_quiet:
                        if z_k <= 2 and b_k <= 2:
                            quiet_streak += 1
                        else:
                            still_quiet = False
                    is_ml_big = (z_k >= 8) or (b_k >= 4)
                    is_ml_med = (z_k >= 6) or (b_k >= 4)
                    if is_ml_big and gap_first == 999:
                        gap_first = k
                    if 8 <= k <= 90:
                        mx_zt_20_90 = max(mx_zt_20_90, z_k)
                        mx_bd_20_90 = max(mx_bd_20_90, b_k)
                        if is_ml_big: ml_20_90 += 1
                        if is_ml_med: ml_15_90 += 1
                is_cont = int((rec7_mx_zt >= 5) or (rec7_mx_bd >= 4))
                aw_s = int((ml_20_90 >= 1) and (quiet_streak >= 8) and (not is_cont) and (zt_now >= 3 or (zt_now >= 2 and et_now >= 1)))
                aw_l = int((ml_15_90 >= 1) and (quiet_streak >= 5) and (not is_cont) and (zt_now >= 2))
                m3_state_cache[ti][c] = (aw_s, aw_l, is_cont, gap_first, quiet_streak, mx_zt_20_90, mx_bd_20_90, rec7_mx_zt)

    # Precompute Universal Engine M2 active fine & coarse mainlines per day ti
    fine_ml_by_ti: list[set[str]] = []
    fine_ml2_by_ti: list[set[str]] = []
    coarse_ml_by_ti: list[set[str]] = []
    for ti in range(T):
        lo = max(0, ti - 4)
        fml = {f for f, cnt in fine_zt[ti].items() if cnt >= 1 and any(fine_ge3[t][f] >= 1 for t in range(lo, ti + 1))}
        fml2 = {f for f in fml if fine_zt[ti][f] >= 2}
        cml = {c_p for c_p, cnt in coarse_zt[ti].items() if cnt >= 1 and any(coarse_ge3[t][c_p] >= 1 for t in range(lo, ti + 1))}
        fine_ml_by_ti.append(fml); fine_ml2_by_ti.append(fml2); coarse_ml_by_ti.append(cml)

    # Causal High-Dragon breaks & T0_TAPE fangong days
    hd_brk_cnt = np.zeros(T, dtype=np.int32)
    hd_nuke_cnt = np.zeros(T, dtype=np.int32)
    theme_hd_brk: list[Counter[str]] = [Counter() for _ in range(T)]
    theme_promo2: list[Counter[str]] = [Counter() for _ in range(T)]
    theme_20cm: list[Counter[str]] = [Counter() for _ in range(T)]
    promo_1to2 = np.zeros(T, dtype=np.float32)
    promo_2to3 = np.zeros(T, dtype=np.float32)

    zt_str = hub["zt_streak"]
    ret1 = hub["ret1"]
    a_non_st = ht & (~hub["is_st"]) & (hub["board_id"][None, :] != 4)
    b1_c = np.sum((zt_str == 1) & a_non_st, axis=1)
    b2_c = np.sum((zt_str == 2) & a_non_st, axis=1)
    b3_c = np.sum((zt_str >= 3) & a_non_st, axis=1)
    for ti in range(1, T):
        promo_1to2[ti] = float(b2_c[ti] / max(b1_c[ti - 1], 1))
        promo_2to3[ti] = float(b3_c[ti] / max(b2_c[ti - 1], 1))
        brk_js = np.flatnonzero(a_non_st[ti] & (zt_str[ti - 1] >= 4) & (~hub["is_zt"][ti]))
        hd_brk_cnt[ti] = len(brk_js)
        if len(brk_js):
            hd_nuke_cnt[ti] = int(np.sum(ret1[ti, brk_js] <= -0.08))
            for jb in brk_js:
                c6_b = str(hub["codes"][jb])
                for ev_ti, fn_b, _ in reversed(stock_fc_events.get(c6_b, [])):
                    if ev_ti <= ti:
                        for f in fn_b:
                            theme_hd_brk[ti][f] += 1
                        break
        for r_f, cnt in fine_zt[ti].items():
            if fine_ge3[ti][r_f] > 0 or cnt >= 2:
                pass
        for ev_c6, ev_lst in stock_fc_events.items():
            pass
    # Build theme_promo2 and theme_20cm directly from zt_df & hub
    for r in zt_df.itertuples(index=False):
        ti = d2i[r.dt]
        j = c2j[r.c6]
        fn, _ = kpl_day_fc.get((r.dt, r.c6), ([], []))
        if not fn:
            fn, _ = parse_fine_coarse(str(r.plate_name or ""), "", str(r.reason_desc or ""))
        bc = 1 if pd.isna(r.board_count) else int(r.board_count)
        is20_c = bool(is_20[ti, j])
        for f in fn:
            if bc >= 2:
                theme_promo2[ti][f] += 1
            if is20_c:
                theme_20cm[ti][f] += 1

    # Causal T0_TAPE detection (aligned with strategy_astock.md Sec 8)
    mc = hub["macro"]
    chx_r1 = pd.Series(mc["chinext_c"]).pct_change(1).fillna(0.0).to_numpy(float)
    c300_r1 = mc["csi300_r1"]
    c1k_r1 = pd.Series(mc["csi1000_c"]).pct_change(1).fillna(0.0).to_numpy(float)
    up_r = mc["up_ratio"]
    ew_idx = np.cumprod(1.0 + np.nan_to_num(hub["mkt_ew_ret"], nan=0.0))
    ew_dd60 = (ew_idx / np.maximum(pd.Series(ew_idx).rolling(60, min_periods=10).max().to_numpy(), 1e-6) - 1.0)
    c3_dd60 = (mc["csi300_c"] / np.maximum(pd.Series(mc["csi300_c"]).rolling(60, min_periods=10).max().to_numpy(), 1e-6) - 1.0)
    t0_tape_tis: list[int] = []
    last_t0_ti = -99
    for ti in range(60, T):
        if ti - last_t0_ti <= 8:
            continue
        trig_idx = (chx_r1[ti] >= 0.035) or (c300_r1[ti] >= 0.025) or (c1k_r1[ti] >= 0.035)
        pre_dd = any((ew_dd60[max(0, ti - k)] <= -0.06) or (c3_dd60[max(0, ti - k)] <= -0.06) for k in range(1, 4))
        if trig_idx and (up_r[ti] >= 0.82 or up_r[ti] >= 82.0) and pre_dd:
            t0_tape_tis.append(ti)
            last_t0_ti = ti

    return {
        "op_pct": op_pct, "is_yizi_open": is_yizi_open, "is_open_zt": is_open_zt,
        "concept_daily": concept_daily, "m1_roll_cache": m1_roll_cache, "m3_state_cache": m3_state_cache,
        "day_tot_pion_w": day_tot_pion_w, "day_tot_zt": day_tot_zt, "day_tot_yizi": day_tot_yizi,
        "stock_zt_events": dict(stock_zt_events), "stock_fc_events": dict(stock_fc_events),
        "cb_fallback": dict(cb_fallback),
        "fine_zt": fine_zt, "fine_ge3": fine_ge3, "fine_maxb": fine_maxb,
        "fine_ml_by_ti": fine_ml_by_ti, "fine_ml2_by_ti": fine_ml2_by_ti, "coarse_ml_by_ti": coarse_ml_by_ti,
        "hd_brk_cnt": hd_brk_cnt, "hd_nuke_cnt": hd_nuke_cnt, "theme_hd_brk": theme_hd_brk,
        "theme_promo2": theme_promo2, "theme_20cm": theme_20cm,
        "promo_1to2": promo_1to2, "promo_2to3": promo_2to3,
        "t0_tape_tis": t0_tape_tis,
    }


def build_heat_and_sub_matrices(
    hub: dict[str, Any],
    sub_hist: dict[str, list[tuple[str, str]]],
    end_cutoff: str,
) -> dict[str, Any]:
    """Build SW2 & SUB_THEME heat lookups (strictly separated EOD _t1 vs T+1 T-close) + sub_ew_ret5."""
    dates, d2i, c2j, T, N = hub["dates"], hub["d2i"], hub["c2j"], hub["T"], hub["N"]
    ac_ff, is_zt = hub["ac_ff"], hub["is_zt"]
    r5_mat = np.full((T, N), np.nan, dtype=np.float32)
    r5_mat[5:] = np.where(hub["ht"][5:] & (ac_ff[:-5] > 0), ac_ff[5:] / np.maximum(ac_ff[:-5], 1e-6) - 1.0, np.nan)

    # Precompute SUB_THEME (T, K_sub) ew_ret5 and zt5
    sub_ids = [x[0] for x in td.SUB_THEME_DEFS]
    sid2k = {s: i for i, s in enumerate(sub_ids)}
    K_sub = len(sub_ids)
    sub_ew_ret5 = np.full((T, K_sub), np.nan, dtype=np.float32)
    sub_zt5 = np.zeros((T, K_sub), dtype=np.int16)

    sub_members_by_j: list[tuple[list[str], list[str]]] = [([], []) for _ in range(N)]
    sub_id_to_js: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for c6, j in c2j.items():
        lst = sub_hist.get(c6, [])
        if lst:
            sub_members_by_j[j] = ([x[0] for x in lst], [x[1] for x in lst])
            for dt_s, sid in lst:
                sub_id_to_js[sid].append((dt_s, j))
    for sid, mem_pairs in sub_id_to_js.items():
        ki = sid2k.get(sid)
        if ki is None:
            continue
        mem_pairs.sort(key=lambda x: x[0])
        m_dts = np.array([x[0] for x in mem_pairs], dtype="<U10")
        m_js = np.array([x[1] for x in mem_pairs], dtype=np.int32)
        zt5_col = pd.DataFrame(is_zt[:, m_js].astype(np.int16)).rolling(5, min_periods=1).sum().to_numpy(np.int16)
        r5_sub = r5_mat[:, m_js]
        for ti in range(T):
            act = m_dts <= str(dates[ti])
            if not act.any():
                continue
            vals = r5_sub[ti, act]
            fin = np.isfinite(vals)
            if fin.any():
                sub_ew_ret5[ti, ki] = float(np.mean(vals[fin]))
            sub_zt5[ti, ki] = int(np.sum(zt5_col[ti, act]))

    # Load HEAT_PARQ <= end_cutoff and build causal <=5d ffill for trailing dates
    h = pd.read_parquet(HEAT_PARQ)
    h["dt"] = h["trade_date"].astype(str).str[:10]
    h = h[h["dt"] <= end_cutoff].sort_values(["theme_layer", "theme_name", "dt"]).copy()
    sw2_df = h[h["theme_layer"] == "SW2"].copy()
    sw2_df["flash_rk5_t1"] = sw2_df.groupby("theme_name", sort=False)["share_pct_rank_5d"].shift(1)
    sw2_df["retail_rk_t1"] = sw2_df.groupby("theme_name", sort=False)["retail_lag_pct_rank"].shift(1)
    sw2_lu: dict[tuple[str, str], tuple[float, ...]] = {}
    sub_lu: dict[tuple[str, str], tuple[float, ...]] = {}
    for r in sw2_df.itertuples(index=False):
        sw2_lu[(str(r.theme_name), r.dt)] = (
            float(r.flash_avail_flag or 0),
            float(r.share_pct_rank_5d) if pd.notna(r.share_pct_rank_5d) else np.nan,
            float(r.heat_z_60d) if pd.notna(r.heat_z_60d) else np.nan,
            float(r.surge_ratio_5d_vs_60d) if pd.notna(r.surge_ratio_5d_vs_60d) else np.nan,
            float(r.ir_surge_z_60d) if pd.notna(r.ir_surge_z_60d) else np.nan,
            float(r.retail_lag_pct_rank) if pd.notna(r.retail_lag_pct_rank) else np.nan,
            float(r.flash_x_ir_resonance) if pd.notna(r.flash_x_ir_resonance) else np.nan,
            float(r.heat_z_60d_t1) if pd.notna(r.heat_z_60d_t1) else np.nan,
            float(r.ir_surge_z_60d_t1) if pd.notna(r.ir_surge_z_60d_t1) else np.nan,
            float(r.flash_x_ir_resonance_t1) if pd.notna(r.flash_x_ir_resonance_t1) else np.nan,
            float(r.flash_rk5_t1) if pd.notna(r.flash_rk5_t1) else np.nan,
            float(r.retail_rk_t1) if pd.notna(r.retail_rk_t1) else np.nan,
        )
    sub_df = h[h["theme_layer"] == "SUB_THEME"].copy()
    sub_df["flash_rk5_t1"] = sub_df.groupby("theme_id", sort=False)["share_pct_rank_5d"].shift(1)
    for r in sub_df.itertuples(index=False):
        sub_lu[(str(r.theme_id), r.dt)] = (
            float(r.flash_avail_flag or 0),
            float(r.share_pct_rank_5d) if pd.notna(r.share_pct_rank_5d) else np.nan,
            float(r.heat_z_60d) if pd.notna(r.heat_z_60d) else np.nan,
            float(r.ir_surge_z_60d) if pd.notna(r.ir_surge_z_60d) else np.nan,
            float(r.heat_z_60d_t1) if pd.notna(r.heat_z_60d_t1) else np.nan,
            float(r.ir_surge_z_60d_t1) if pd.notna(r.ir_surge_z_60d_t1) else np.nan,
            float(r.flash_rk5_t1) if pd.notna(r.flash_rk5_t1) else np.nan,
        )
    if end_cutoff > "2026-11-11":
        from _thm_delta_bridge import bridge_live_sw2_and_sub_heat
        bridge_live_sw2_and_sub_heat(hub, sw2_df, sub_df, sw2_lu, sub_lu, end_cutoff)
    del h, sw2_df, sub_df

    # Dynamic SW2 ret5 cross-sectional rank strictly from hub["sw2_r5"] (up to 2026-12-02!)
    K2, unk2 = len(hub["sw2_names"]), int(hub["unk2"])
    sw2_r5_rk = hub["cs_rank_pct"](hub["sw2_r5"], np.broadcast_to((np.arange(K2) != unk2)[None, :], (T, K2)) & (hub["sw2_n_liq"] >= 3))

    return {
        "sw2_lu": sw2_lu, "sub_lu": sub_lu, "sw2_r5_rk": sw2_r5_rk,
        "sub_members_by_j": sub_members_by_j, "sid2k": sid2k,
        "sub_ew_ret5": sub_ew_ret5, "sub_zt5": sub_zt5,
    }
