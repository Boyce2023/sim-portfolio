#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
pit_theme_panel.py
On-demand strictly causal PIT theme statistics & multi-membership mapping engine.
Guarantees zero lookahead and exact 2024-12-31 truncation bit-parity (diff == 0.0).
"""
from __future__ import annotations

from collections import defaultdict, deque
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import pit_theme_core as ptc


def compute_pit_theme_day_panels(
    nf_dir: Path,
    cutoff_date: str,
    target_dates: set[str],
    kpl_win: int = 250,
    include_ir: bool = True,
    max_ir_nliq: int = 150,
    max_kpl_nliq: int = 250,
    min_nliq: int = 5,
    filter_js_by_date: dict[str, set[int]] | None = None,
) -> dict[str, dict]:
    """
    Chronologically replay KPL plates + PIT concept records up to cutoff_date.
    For each date in target_dates, return:
      - theme_stats: {theme_name: dict of causal indicators}
      - stock_themes: {j: list of (theme_name, is_kpl_today, in_kpl_5d, intra_r1, intra_r5, intra_r20, intra_r60)}
      - kpl_today_cnts: {j: int} (how many KPL plates stock j hit today)
      - kpl_5d_cnts: {j: int}
    """
    dates_all = np.load(nf_dir / "dates.npy").astype("<U10")
    i_cut = int(np.searchsorted(dates_all, cutoff_date, side="right"))
    dates_ev = dates_all[:i_cut]
    T_all = len(dates_ev)
    i_21 = int(np.searchsorted(dates_ev, "2021-01-04", side="left"))

    codes = np.load(nf_dir / "codes.npy").astype(str)
    tickers = np.load(nf_dir / "tickers.npy").astype(str)
    bt = np.load(nf_dir / "board_type.npy").astype(np.int8)
    non_bj = (
        (bt != 2) & (bt != 3) & (~np.char.endswith(tickers, ".BJ"))
        & (~np.char.startswith(codes, "8")) & (~np.char.startswith(codes, "4")) & (~np.char.startswith(codes, "920"))
    )

    srcs = ptc.load_pit_theme_sources(cutoff_date, codes)
    kpl_by_d = srcs["kpl_by_d"]
    pit_events = srcs["pit_events"]
    k2_inst, sw2_names, unk2 = ptc.load_sw2_inst_matrix(nf_dir, dates_ev, cutoff_date)
    K2 = len(sw2_names)

    # Mmap NF arrays (zero large RAM allocation)
    _mm = lambda nm: np.load(nf_dir / f"{nm}.npy", mmap_mode="r")
    ht_mm = _mm("has_trade")
    tr_mm = _mm("tradable_T")
    st_mm = _mm("is_st")
    dl_mm = _mm("days_listed")
    a20_mm = _mm("amt20_yi")
    ac_mm = _mm("adj_close")
    m20_mm = _mm("ma20")
    r1_mm = _mm("r1")
    r5_mm = _mm("r5")
    r20_mm = _mm("r20")
    r60_mm = _mm("r60")
    zt_mm = _mm("zt_flag")
    sw2_mm = _mm("sw2")

    # Warm up KPL & PIT chronological state before 2021-01-04
    def _finite_rk(arr: np.ndarray) -> np.ndarray:
        res = np.full(len(arr), 0.5, dtype=np.float64)
        fin = np.isfinite(arr)
        nf = int(fin.sum())
        if nf >= 3:
            res[fin] = (rankdata(arr[fin], method="average") - 0.5) / nf
        return res

    kpl_dq: dict[str, deque[tuple[int, set[int]]]] = defaultdict(deque)
    kpl_pulse: dict[str, deque[tuple[int, int]]] = defaultdict(deque)
    stk_kpl_5d: dict[int, deque[int]] = defaultdict(deque)
    stk_kpl_20d: dict[int, deque[int]] = defaultdict(deque)
    pit_kpl_cum: dict[str, set[int]] = defaultdict(set)
    pit_ir_cum: dict[str, set[int]] = defaultdict(set)

    pre_kpl_dates = sorted(d for d in kpl_by_d if d < str(dates_ev[i_21]))
    for idx_pre, d_pre in enumerate(pre_kpl_dates):
        ti_neg = idx_pre - len(pre_kpl_dates)
        pre_j: set[int] = set()
        for pn, js in kpl_by_d[d_pre]:
            jset_p = set(js)
            kpl_dq[pn].append((ti_neg, jset_p))
            kpl_pulse[pn].append((ti_neg, len(jset_p)))
            if ti_neg >= -20:
                pre_j.update(jset_p)
                if ti_neg >= -5:
                    for j_p in jset_p:
                        stk_kpl_5d[j_p].append(ti_neg)
        for j_p in pre_j:
            stk_kpl_20d[j_p].append(ti_neg)

    pit_ptr = 0
    n_pit = len(pit_events)
    d_start_21 = str(dates_ev[i_21])
    while pit_ptr < n_pit and pit_events[pit_ptr][0] < d_start_21:
        _, j_ev, thm, is_ir, _ = pit_events[pit_ptr]
        if is_ir:
            pit_ir_cum[thm].add(j_ev)
        else:
            pit_kpl_cum[thm].add(j_ev)
        pit_ptr += 1

    out_panels: dict[str, dict] = {}
    for ti in range(i_21, T_all):
        ds = str(dates_ev[ti])
        # Advance PIT events strictly <= ds (broker_report strictly < ds)
        while pit_ptr < n_pit and pit_events[pit_ptr][0] < ds:
            _, j_ev, thm, is_ir, _ = pit_events[pit_ptr]
            (pit_ir_cum if is_ir else pit_kpl_cum)[thm].add(j_ev)
            pit_ptr += 1
        # Same-day non-broker_report PIT events (KPL_FIRST_ADD & cninfo_ir_qa trade_date_avail)
        scan_p = pit_ptr
        while scan_p < n_pit and pit_events[scan_p][0] == ds:
            _, j_ev, thm, is_ir, is_br = pit_events[scan_p]
            if not is_br:
                (pit_ir_cum if is_ir else pit_kpl_cum)[thm].add(j_ev)
            scan_p += 1

        # Advance KPL daily plates on ds
        today_stk_plates: dict[int, set[str]] = defaultdict(set)
        today_cnt: dict[str, int] = {}
        for pn, js in kpl_by_d.get(ds, []):
            jset = set(js)
            kpl_dq[pn].append((ti, jset))
            kpl_pulse[pn].append((ti, len(jset)))
            today_cnt[pn] = len(jset)
            for j in jset:
                today_stk_plates[j].add(pn)
                stk_kpl_5d[j].append(ti)
        for j in today_stk_plates:
            stk_kpl_20d[j].append(ti)

        # Prune rolling queues periodically
        if ti % 20 == 0:
            for pn, dq in list(kpl_dq.items()):
                while dq and dq[0][0] <= ti - kpl_win:
                    dq.popleft()
                if not dq:
                    del kpl_dq[pn]
            for pn, dq in list(kpl_pulse.items()):
                while dq and dq[0][0] <= ti - 20:
                    dq.popleft()
                if not dq:
                    del kpl_pulse[pn]

        if ds in target_dates:
            f_js = filter_js_by_date.get(ds) if filter_js_by_date is not None else None
            ht_t = np.asarray(ht_mm[ti], bool)
            act = ht_t & (~np.asarray(st_mm[ti], bool)) & non_bj & (np.asarray(dl_mm[ti], np.int32) >= 60)
            liq = act & (np.asarray(a20_mm[ti], np.float32) >= 2.0)
            r1_t = np.asarray(r1_mm[ti], np.float64)
            r5_t = np.asarray(r5_mm[ti], np.float64)
            r20_t = np.asarray(r20_mm[ti], np.float64)
            r60_t = np.asarray(r60_mm[ti], np.float64)
            a20_t = np.asarray(a20_mm[ti], np.float64)
            ac_t = np.asarray(ac_mm[ti], np.float64)
            m20_t = np.asarray(m20_mm[ti], np.float64)
            s2_t = np.asarray(sw2_mm[ti], np.int32)
            i3_t = np.where((s2_t >= 0) & (s2_t < K2) & (s2_t != unk2), k2_inst[ti, np.clip(s2_t, 0, K2 - 1)], np.nan)
            zt5_stk = np.sum(np.asarray(zt_mm[max(0, ti - 4) : ti + 1], np.float32), axis=0)

            lo120 = max(0, ti - 119)
            ac_w = np.asarray(ac_mm[lo120 : ti + 1], np.float32)
            ht_w = np.asarray(ht_mm[lo120 : ti + 1], bool)
            ac_w = np.where(ht_w & (ac_w > 0), ac_w, np.nan)

            # Candidate theme pool = union of active KPL_win themes and IR/KPL_cum themes
            all_pns = set(kpl_dq.keys()) | set(pit_kpl_cum.keys()) | (set(pit_ir_cum.keys()) if include_ir else set())
            theme_stats: dict[str, dict] = {}
            stk_entries: dict[int, list[tuple[str, float, float, float, float, int, int, int]]] = defaultdict(list)

            for pn in all_pns:
                dq = kpl_dq.get(pn)
                kpl_mem: set[int] = set()
                kpl_mem20: set[int] = set()
                if dq:
                    while dq and dq[0][0] <= ti - kpl_win:
                        dq.popleft()
                    for tk, s in dq:
                        kpl_mem.update(s)
                        if tk > ti - 20:
                            kpl_mem20.update(s)

                if len(kpl_mem) >= min_nliq:
                    mem_set = kpl_mem
                    src_kind = "KPL_WIN"
                    cap_hi = max_kpl_nliq
                elif include_ir:
                    mem_set = pit_kpl_cum.get(pn, set()) | pit_ir_cum.get(pn, set())
                    src_kind = "PIT_IR"
                    cap_hi = max_ir_nliq
                else:
                    mem_set = pit_kpl_cum.get(pn, set())
                    src_kind = "PIT_KPL"
                    cap_hi = max_kpl_nliq

                if len(mem_set) < min_nliq:
                    continue
                m_arr = np.fromiter(mem_set, dtype=np.int32)
                m_act = m_arr[act[m_arr]]
                m_liq = m_arr[liq[m_arr]]
                n_liq = int(len(m_liq))
                if n_liq < min_nliq or n_liq > cap_hi:
                    continue
                m_list = m_act.tolist()
                if f_js is not None and f_js.isdisjoint(m_list):
                    continue

                # 120d basket drawdown across liquid members
                sub_ac = ac_w[:, m_liq]
                col_ok = np.isfinite(sub_ac[-1]) & (np.sum(np.isfinite(sub_ac), axis=0) >= 20)
                thm_dd120 = np.nan
                if int(col_ok.sum()) >= 3:
                    # Forward fill sparse halts on valid columns and normalize by first valid price
                    sc = pd.DataFrame(sub_ac[:, col_ok]).ffill().bfill().to_numpy(np.float64)
                    bask = np.nanmean(sc / np.maximum(sc[0:1, :], 1e-6), axis=1)
                    bmax = float(np.max(bask))
                    if bmax > 0:
                        thm_dd120 = float(bask[-1] / bmax - 1.0)

                r1_v, r5_v, r20_v, r60_v = r1_t[m_act], r5_t[m_act], r20_t[m_act], r60_t[m_act]
                ew_r1 = float(np.nanmean(r1_v)) if np.isfinite(r1_v).any() else np.nan
                ew_r5 = float(np.nanmean(r5_v)) if np.isfinite(r5_v).any() else np.nan
                ew_r20 = float(np.nanmean(r20_v)) if np.isfinite(r20_v).any() else np.nan
                ew_r60 = float(np.nanmean(r60_v)) if np.isfinite(r60_v).any() else np.nan

                # Top-5 liquidity members 20d return & pab20
                a_liq = np.nan_to_num(a20_t[m_liq], nan=0.0)
                top5_j = m_liq[np.argsort(-a_liq, kind="mergesort")[:min(5, n_liq)]]
                t5_r20 = float(np.nanmean(r20_t[top5_j])) if np.isfinite(r20_t[top5_j]).any() else np.nan
                ab_m = np.isfinite(ac_t[m_liq]) & np.isfinite(m20_t[m_liq]) & (m20_t[m_liq] > 0)
                pab20 = float(np.mean(ac_t[m_liq][ab_m] > m20_t[m_liq][ab_m])) if ab_m.any() else np.nan

                # Constituent-aggregated institutional lead (amt20-weighted & equal-weight)
                iv = i3_t[m_liq]
                wv = a_liq
                ok_i = np.isfinite(iv) & (wv > 0)
                inst_aw = float(np.sum(iv[ok_i] * wv[ok_i]) / np.sum(wv[ok_i])) if ok_i.any() else np.nan
                inst_ew = float(np.mean(iv[ok_i])) if ok_i.any() else np.nan
                zt5_dens = float(np.mean(zt5_stk[m_act])) if len(m_act) else 0.0

                pq_d = kpl_pulse.get(pn)
                c1, c5, c20 = 0, 0, 0
                if pq_d:
                    while pq_d and pq_d[0][0] <= ti - 20:
                        pq_d.popleft()
                    c1 = today_cnt.get(pn, 0)
                    c5 = sum(cnt for tk, cnt in pq_d if tk >= ti - 4)
                    c20 = sum(cnt for _, cnt in pq_d)

                theme_stats[pn] = {
                    "src": src_kind, "n_liq": n_liq, "n_act": int(len(m_act)),
                    "dd120": thm_dd120, "r1": ew_r1, "r5": ew_r5, "r20": ew_r20, "r60": ew_r60,
                    "t5_r20": t5_r20, "pab20": pab20, "inst_aw": inst_aw, "inst_ew": inst_ew,
                    "zt5_dens": zt5_dens, "kpl_1d": c1, "kpl_5d": c5, "kpl_20d": c20,
                    "us_cid": ptc.map_theme_to_us_chain(pn),
                }

                # Intra-theme stock percentile ranks over active finite members
                rk1 = _finite_rk(r1_v)
                rk5 = _finite_rk(r5_v)
                rk20 = _finite_rk(r20_v)
                rk60 = _finite_rk(r60_v)
                for idx_m, j_m in enumerate(m_list):
                    if f_js is not None and j_m not in f_js:
                        continue
                    in_1d = 1 if pn in today_stk_plates.get(j_m, ()) else 0
                    in_20d = 1 if j_m in kpl_mem20 else 0
                    stk_entries[j_m].append((pn, float(rk1[idx_m]), float(rk5[idx_m]), float(rk20[idx_m]), float(rk60[idx_m]), in_1d, in_20d, c1))

            kpl_1d_map = {j: len(ps) for j, ps in today_stk_plates.items() if f_js is None or j in f_js}
            kpl_5d_map = {}
            for j, dq_s in list(stk_kpl_5d.items()):
                while dq_s and dq_s[0] <= ti - 5:
                    dq_s.popleft()
                if dq_s:
                    if f_js is None or j in f_js:
                        kpl_5d_map[j] = min(len(dq_s), 5)
                else:
                    del stk_kpl_5d[j]
            kpl_20d_map = {}
            for j, dq_20 in list(stk_kpl_20d.items()):
                while dq_20 and dq_20[0] <= ti - 20:
                    dq_20.popleft()
                if dq_20:
                    if f_js is None or j in f_js:
                        kpl_20d_map[j] = min(len(dq_20), 20)
                else:
                    del stk_kpl_20d[j]

            out_panels[ds] = {
                "theme_stats": theme_stats,
                "stk_entries": dict(stk_entries),
                "kpl_1d_stk": kpl_1d_map,
                "kpl_5d_stk": kpl_5d_map,
                "kpl_20d_stk": kpl_20d_map,
            }

        # Catch up remaining same-day broker_report PIT events AFTER scoring day ti (conservative EOD guard)
        while pit_ptr < n_pit and pit_events[pit_ptr][0] <= ds:
            _, j_ev, thm, is_ir, _ = pit_events[pit_ptr]
            (pit_ir_cum if is_ir else pit_kpl_cum)[thm].add(j_ev)
            pit_ptr += 1

    return out_panels
