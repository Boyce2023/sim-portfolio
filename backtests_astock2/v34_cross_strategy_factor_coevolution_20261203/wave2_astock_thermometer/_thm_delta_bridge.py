#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_thm_delta_bridge.py — Extend SW2 & SUB_THEME flash heat past 2026-11-11 up to `end_cutoff`
via flash_news_delta.parquet, strictly aligned with `theme_engine_v1_pit.py`.
Zero yfinance (D12). SQLite strictly ?mode=ro.
"""
from __future__ import annotations

import ctypes
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

from _thm_pit_builders import SIM, td  # noqa: E402
import w0_3_scanners as sc_mod  # noqa: E402

FLASH_DB = SIM / "data/flash_news_5y_pit.db"
FLASH_DELTA_PQ = SIM / "backtests_astock/v3_long_term_strategy/_live_cache/flash_news_delta.parquet"


def _roll_sh5_hz60(fl_cnt: np.ndarray, fl_av: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m_len, k_dim = fl_cnt.shape
    cs_v = np.cumsum(fl_av.astype(np.int32))
    cs_c = np.cumsum(np.where(fl_av[:, None], fl_cnt, 0.0), axis=0)
    sh5 = np.full((m_len, k_dim), np.nan, dtype=np.float64)
    for di in range(m_len):
        if not fl_av[di]:
            continue
        lo = di - 5
        if int(cs_v[di] - (cs_v[lo] if lo >= 0 else 0)) >= 3:
            rs = cs_c[di] - (cs_c[lo] if lo >= 0 else 0.0)
            sh5[di] = rs / max(float(rs.sum()), 1.0)
    ok = fl_av[:, None] & np.isfinite(sh5)
    x = np.where(ok, sh5, 0.0)
    cs_k = np.cumsum(ok.astype(np.int32), axis=0)
    cs_x = np.cumsum(x, axis=0)
    cs_x2 = np.cumsum(x * x, axis=0)
    hz60 = np.full((m_len, k_dim), np.nan, dtype=np.float64)
    for di in range(1, m_len):
        if not fl_av[di]:
            continue
        hi, lo = di - 1, di - 61
        cnt = cs_k[hi] - (cs_k[lo] if lo >= 0 else 0)
        en = (cnt >= 20) & ok[di]
        if np.any(en):
            cf = np.maximum(cnt, 1).astype(np.float64)
            mu = (cs_x[hi] - (cs_x[lo] if lo >= 0 else 0.0)) / cf
            var = np.maximum((cs_x2[hi] - (cs_x2[lo] if lo >= 0 else 0.0)) / cf - mu * mu, 0.0)
            hz60[di, en] = (x[di, en] - mu[en]) / np.maximum(np.sqrt(var), 3e-4)[en]
    rk = np.full((m_len, k_dim), np.nan, dtype=np.float64)
    for di in range(m_len):
        if fl_av[di]:
            rk[di] = pd.Series(sh5[di]).rank(pct=True, method="average").to_numpy(float)
    return rk, hz60


def bridge_live_sw2_and_sub_heat(
    hub: dict[str, Any],
    sw2_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    sw2_lu: dict[tuple[str, str], tuple[float, ...]],
    sub_lu: dict[tuple[str, str], tuple[float, ...]],
    end_cutoff: str,
) -> None:
    if end_cutoff <= "2026-11-11" or not FLASH_DELTA_PQ.exists():
        return
    dates = hub["dates"]
    cal_arr = np.array([str(d)[:10] for d in dates], dtype="<U10")
    m_len = len(cal_arr)
    d2i_l = {str(d): i for i, d in enumerate(cal_arr)}

    sw2_list = sorted({str(x) for x in sw2_df["theme_name"].dropna().unique()})
    sub_list = [x[0] for x in td.SUB_THEME_DEFS]
    if not sw2_list:
        return
    s2i = {s: i for i, s in enumerate(sw2_list)}
    sb2i = {s: i for i, s in enumerate(sub_list)}
    k2, ksb = len(sw2_list), len(sub_list)

    fl_cnt_s2 = np.zeros((m_len, k2), dtype=np.float64)
    fl_cnt_sb = np.zeros((m_len, ksb), dtype=np.float64)
    fl_av = np.zeros(m_len, dtype=bool)
    for r in sw2_df[sw2_df["dt"] <= "2026-11-11"].itertuples(index=False):
        ti, ki = d2i_l.get(r.dt, -1), s2i.get(str(r.theme_name), -1)
        if ti >= 0 and ki >= 0:
            if pd.notna(r.flash_cnt):
                fl_cnt_s2[ti, ki] = float(r.flash_cnt)
            if int(r.flash_avail_flag or 0) > 0:
                fl_av[ti] = True
    for r in sub_df[sub_df["dt"] <= "2026-11-11"].itertuples(index=False):
        ti, ki = d2i_l.get(r.dt, -1), sb2i.get(str(r.theme_id), -1)
        if ti >= 0 and ki >= 0 and pd.notna(r.flash_cnt):
            fl_cnt_sb[ti, ki] = float(r.flash_cnt)

    rows_fl: list[tuple[str, str, str]] = []
    if FLASH_DB.exists():
        cf = sqlite3.connect(f"file:{FLASH_DB}?mode=ro", uri=True)
        rows_fl.extend(cf.execute(
            "SELECT pub_datetime_cst, title, content FROM flash_news "
            "WHERE pub_datetime_cst >= '2026-11-11 15:00:00' AND pub_datetime_cst <= '2026-11-11 21:49:05'"
        ).fetchall())
        cf.close()
    fl_d = pd.read_parquet(FLASH_DELTA_PQ, columns=["pub_datetime_cst", "title", "content"])
    pdt_s = fl_d["pub_datetime_cst"].astype(str)
    fl_d = fl_d[(pdt_s > "2026-11-11 21:49:05") & (pdt_s <= f"{end_cutoff} 15:00:00")]
    if not fl_d.empty:
        rows_fl.extend(zip(fl_d["pub_datetime_cst"].astype(str), fl_d["title"].astype(str), fl_d["content"].astype(str)))
    if not rows_fl:
        return

    sw2_ac, _, hist_sw2 = td.load_pit_sw2_table(end_cutoff)
    ac_to_k2 = {i: s2i[nm] for i, nm in enumerate(sw2_ac) if nm in s2i}
    lib, ac_obj, pat_meta = sc_mod.build_ac_matcher(True, end_cutoff, set(hist_sw2.keys()), sw2_ac)
    out_buf = (ctypes.c_int32 * 512)()
    gold_wi = s2i.get("贵金属", -1)
    gold_sb = sb2i.get("SUB_GOLD_PRECIOUS", -1)

    term_subs: dict[str, list[str]] = defaultdict(list)
    for tid, _, _, kws in td.SUB_THEME_DEFS:
        for kw in kws:
            if not kw.startswith("RAW:"):
                term_subs[kw].append(tid)
    sub_pats = sorted(term_subs.keys())
    sub_pat_ids = [tuple(term_subs[w]) for w in sub_pats]
    sub_ac_obj = lib.ac_create(len(sub_pats) + 4)
    for pid, w in enumerate(sub_pats):
        wb = w.encode("utf-8")
        is_asc = 1 if re.fullmatch(r"[A-Za-z0-9\-\+\./ ]+", w) else 0
        lib.ac_add_pattern(sub_ac_obj, wb, len(wb), pid, is_asc)
    lib.ac_build(sub_ac_obj)
    sub_out = (ctypes.c_int32 * 256)()

    pdts = [str(r[0] or "") for r in rows_fl]
    dp = np.array([x[:10] for x in pdts], "<U10")
    tp = np.array([x[11:19] or "00:00:00" for x in pdts], "<U8")
    pl = np.searchsorted(cal_arr, dp, side="left")
    pr = np.searchsorted(cal_arr, dp, side="right")
    is_tr = (pl < m_len) & (cal_arr[np.minimum(pl, m_len - 1)] == dp)
    ei_arr = np.where(is_tr & (tp < "15:00:00"), pl, pr).astype(np.int32)
    fl_tot = np.zeros(m_len, dtype=np.int32)

    for ti_l, (pdt, ttl, cnt) in zip(ei_arr, rows_fl):
        if ti_l >= m_len or str(cal_arr[ti_l]) <= "2026-11-11":
            continue
        fl_tot[ti_l] += 1
        txt = f"{ttl or ''}\n{cnt or ''}"
        b = txt.encode("utf-8", errors="ignore")
        n_hits = lib.ac_scan_unique(ac_obj, b, len(b), out_buf, 512)
        sw2s: set[int] = set()
        d_raw = pdt[:10]
        for k_i in range(n_hits):
            _, w_ids, sinfo = pat_meta[out_buf[k_i]]
            for wi_ac in (w_ids or ()):
                if wi_ac in ac_to_k2:
                    sw2s.add(ac_to_k2[wi_ac])
            if sinfo and d_raw >= sinfo[1]:
                s2_nm = td.resolve_stock_sw2_asof(hist_sw2, sinfo[0], d_raw)
                if s2_nm in s2i:
                    sw2s.add(s2i[s2_nm])
        if gold_wi >= 0 and "黄金" in txt and sc_mod.RE_GOLD.search(txt):
            sw2s.add(gold_wi)
        if any(ch in txt for ch in ("(", "（", ".S", ".B")):
            for mc in sc_mod.RE_CODE6_STRICT.finditer(txt):
                s2_nm = td.resolve_stock_sw2_asof(hist_sw2, mc.group(1), d_raw)
                if s2_nm in s2i:
                    sw2s.add(s2i[s2_nm])
        for wi_g in sw2s:
            fl_cnt_s2[ti_l, wi_g] += 1.0

        nh_sb = lib.ac_scan_unique(sub_ac_obj, b, len(b), sub_out, 256)
        sbs: set[int] = set()
        for k_i in range(nh_sb):
            for sid in sub_pat_ids[sub_out[k_i]]:
                if sid in sb2i:
                    sbs.add(sb2i[sid])
        if gold_sb >= 0 and "黄金" in txt and sc_mod.RE_GOLD.search(txt):
            sbs.add(gold_sb)
        for si_g in sbs:
            fl_cnt_sb[ti_l, si_g] += 1.0
    lib.ac_free(ac_obj)
    lib.ac_free(sub_ac_obj)

    for di in range(m_len):
        if str(cal_arr[di]) > "2026-11-11":
            fl_av[di] = fl_tot[di] >= 50

    rk_s2, hz_s2 = _roll_sh5_hz60(fl_cnt_s2, fl_av)
    rk_sb, hz_sb = _roll_sh5_hz60(fl_cnt_sb, fl_av)
    ti_11 = d2i_l.get("2026-11-11", -1)
    for di in range(m_len):
        dt_s = str(cal_arr[di])
        if dt_s <= "2026-11-11" or not fl_av[di]:
            continue
        dt_prev = str(cal_arr[di - 1]) if di > 0 else ""
        for ki, s2 in enumerate(sw2_list):
            p_cur = sw2_lu.get((s2, dt_s))
            p_pre = sw2_lu.get((s2, dt_prev)) if dt_prev else None
            hz_t1 = float(p_pre[2]) if (di - 1 == ti_11 and p_pre is not None) else (float(hz_s2[di - 1, ki]) if di > 0 else np.nan)
            rk_t1 = float(p_pre[1]) if (di - 1 == ti_11 and p_pre is not None) else (float(rk_s2[di - 1, ki]) if di > 0 else np.nan)
            sw2_lu[(s2, dt_s)] = (
                1.0,
                float(rk_s2[di, ki]),
                float(hz_s2[di, ki]),
                float(p_cur[3]) if p_cur is not None else np.nan,
                float(p_cur[4]) if p_cur is not None else np.nan,
                float(p_cur[5]) if p_cur is not None else np.nan,
                float(p_cur[6]) if p_cur is not None else np.nan,
                hz_t1,
                float(p_cur[8]) if p_cur is not None else np.nan,
                float(p_cur[9]) if p_cur is not None else np.nan,
                rk_t1,
                float(p_cur[11]) if p_cur is not None else np.nan,
            )
        for ki, sb in enumerate(sub_list):
            p_cur = sub_lu.get((sb, dt_s))
            p_pre = sub_lu.get((sb, dt_prev)) if dt_prev else None
            hz_t1 = float(p_pre[2]) if (di - 1 == ti_11 and p_pre is not None) else (float(hz_sb[di - 1, ki]) if di > 0 else np.nan)
            rk_t1 = float(p_pre[1]) if (di - 1 == ti_11 and p_pre is not None) else (float(rk_sb[di - 1, ki]) if di > 0 else np.nan)
            sub_lu[(sb, dt_s)] = (
                1.0,
                float(rk_sb[di, ki]),
                float(hz_sb[di, ki]),
                float(p_cur[3]) if p_cur is not None else np.nan,
                hz_t1,
                float(p_cur[5]) if p_cur is not None else np.nan,
                rk_t1,
            )
