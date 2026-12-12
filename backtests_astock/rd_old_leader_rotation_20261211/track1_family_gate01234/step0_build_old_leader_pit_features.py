#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_old_leader_pit_features.py — Build 10-factor PIT old-leader family & run Gate 0 audit."""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _t1_common import (
    CACHE_DIR, CMC_SW1, OUT_DIR, PURE_CONSUME_SW1, TECH_MFG_SW1,
    load_pre21_panel, load_sfc_panel, load_sw_map,
)
from _t1_r10_themes import (
    build_sub_theme_bitmask, enrich_sub_mask_with_sw3_kpl_zt, verify_mr_pit_coverage,
)


def compute_10_factors_pit(
    sfc: pd.DataFrame,
    pre21: pd.DataFrame,
    sw_df: pd.DataFrame,
    cutoff: str,
) -> pd.DataFrame:
    """Strictly causal (<= cutoff, >=15d gap) computation of R1..R10 on every SFC row."""
    sfc = sfc[sfc["date"] <= cutoff].copy().reset_index(drop=True)
    sfc_dates = sorted(sfc["date"].unique().tolist())
    pre_dates = sorted(pre21["date"].unique().tolist())
    full_cal = pre_dates + sfc_dates
    T_pre, T_full = len(pre_dates), len(full_cal)
    d2i = {d: i for i, d in enumerate(full_cal)}

    codes = sorted(set(sfc["code6"].unique()) | set(pre21["code6"].unique()))
    N = len(codes)
    c2j = {c: j for j, c in enumerate(codes)}

    # Scale pre21 adj_close/adj_high into SFC scale using each stock's first SFC row (invariant to 2024 cutoff)
    first_sfc = sfc.sort_values("date").drop_duplicates("code6", keep="first")
    sfc_prev_ac = {}
    for r in first_sfc.itertuples(index=False):
        ret_v = float(r.ret) if pd.notna(r.ret) else 0.0
        if ret_v > -0.95 and pd.notna(r.adj_close) and float(r.adj_close) > 0:
            sfc_prev_ac[r.code6] = float(r.adj_close) / (1.0 + ret_v)
    last_pre = pre21.sort_values("date").drop_duplicates("code6", keep="last")
    scale_map = {}
    for r in last_pre.itertuples(index=False):
        if r.code6 in sfc_prev_ac and float(r.adj_close) > 0:
            scale_map[r.code6] = sfc_prev_ac[r.code6] / float(r.adj_close)

    pre_sc = pre21["code6"].map(scale_map).fillna(1.0).to_numpy(float)
    is_st_m = np.zeros((T_full, N), dtype=bool)
    is_zt_m = np.zeros((T_full, N), dtype=bool)
    stk_m = np.zeros((T_full, N), dtype=np.int16)
    ac_m = np.full((T_full, N), np.nan, dtype=np.float32)
    ah_m = np.full((T_full, N), np.nan, dtype=np.float32)

    ti_p = pre21["date"].map(d2i).to_numpy(np.int32)
    jj_p = pre21["code6"].map(c2j).to_numpy(np.int32)
    is_st_m[ti_p, jj_p] = pre21["is_st"].to_numpy(bool)
    is_zt_m[ti_p, jj_p] = pre21["is_zt"].to_numpy(bool)
    stk_m[ti_p, jj_p] = pre21["streak"].to_numpy(np.int16)
    ac_m[ti_p, jj_p] = (pre21["adj_close"].to_numpy(float) * pre_sc).astype(np.float32)
    ah_m[ti_p, jj_p] = (pre21["adj_high"].to_numpy(float) * pre_sc).astype(np.float32)

    ti_s = sfc["date"].map(d2i).to_numpy(np.int32)
    jj_s = sfc["code6"].map(c2j).to_numpy(np.int32)
    is_st_m[ti_s, jj_s] = sfc["is_st"].fillna(False).to_numpy(bool)
    is_zt_m[ti_s, jj_s] = sfc["is_zt"].fillna(False).to_numpy(bool)
    stk_m[ti_s, jj_s] = sfc["streak"].fillna(0).to_numpy(np.int16)
    ac_m[ti_s, jj_s] = sfc["adj_close"].to_numpy(np.float32)
    ah_m[ti_s, jj_s] = sfc["adj_high"].to_numpy(np.float32)

    # Prior 120d high strictly [t-120, t-1]
    ah_shift = pd.DataFrame(ah_m).shift(1)
    hi120_m = ah_shift.rolling(120, min_periods=20).max().to_numpy(np.float32)
    del ah_shift

    # SW1 / SW2 arrays
    sw_lu = sw_df.set_index("code6")
    sw2_names = sorted(sw_df["sw2"].unique())
    sw2_id_map = {s: i for i, s in enumerate(sw2_names)}
    sw2_vec = np.array([sw2_id_map.get(sw_lu.at[c, "sw2"], -1) if c in sw_lu.index else -1 for c in codes], dtype=np.int16)
    uncl_id = sw2_id_map.get("未分类", -999)
    valid_sw2 = (sw2_vec >= 0) & (sw2_vec != uncl_id)
    sw1_vec = [sw_lu.at[c, "sw1"] if c in sw_lu.index else "未分类" for c in codes]
    is_cmc_v = np.array([s in CMC_SW1 for s in sw1_vec], dtype=bool)
    is_cons_v = np.array([s in PURE_CONSUME_SW1 for s in sw1_vec], dtype=bool)
    is_tech_v = np.array([s in TECH_MFG_SW1 for s in sw1_vec], dtype=bool)
    K_sw2 = len(sw2_names)

    # R10 SUB_THEME bitmask & KPL dynamic tags strictly <= cutoff
    sub_ids, sub_mask = build_sub_theme_bitmask(full_cal, codes, cutoff)
    sub_mask, kpl_day_tags = enrich_sub_mask_with_sw3_kpl_zt(sub_mask, full_cal, codes, cutoff)
    K_sub = len(sub_ids)
    sub_bits = [np.uint64(1) << np.uint64(k) for k in range(K_sub)]
    return _scan_causal_state(
        sfc, full_cal, T_pre, T_full, N, ti_s, jj_s,
        is_st_m, is_zt_m, stk_m, ac_m, hi120_m,
        sw2_vec, valid_sw2, K_sw2, is_cmc_v, is_cons_v, is_tech_v,
        sub_mask, sub_bits, K_sub, kpl_day_tags, codes,
    )


def _scan_causal_state(
    sfc: pd.DataFrame, full_cal: list[str], T_pre: int, T_full: int, N: int,
    ti_s: np.ndarray, jj_s: np.ndarray,
    is_st_m: np.ndarray, is_zt_m: np.ndarray, stk_m: np.ndarray,
    ac_m: np.ndarray, hi120_m: np.ndarray,
    sw2_vec: np.ndarray, valid_sw2: np.ndarray, K_sw2: int,
    is_cmc_v: np.ndarray, is_cons_v: np.ndarray, is_tech_v: np.ndarray,
    sub_mask: np.ndarray, sub_bits: list[np.uint64], K_sub: int,
    kpl_day_tags: dict[tuple[str, str], list[str]], codes: list[str],
) -> pd.DataFrame:
    """Single-pass strictly causal scan from day 0..T_full-1 updating history at d = t - 15."""
    c2j = {c: j for j, c in enumerate(codes)}
    kpl_by_di: list[dict[int, list[str]]] = [defaultdict(list) for _ in range(T_full)]
    d2i = {d: i for i, d in enumerate(full_cal)}
    for (dt_s, c6), pls in kpl_day_tags.items():
        di = d2i.get(dt_s)
        j = c2j.get(c6)
        if di is not None and j is not None:
            kpl_by_di[di][j] = pls

    last_top_di = np.full(N, -99999, dtype=np.int32)
    last_3b_di = np.full(N, -99999, dtype=np.int32)
    last_2b_di = np.full(N, -99999, dtype=np.int32)
    last_sw2_3b_di = np.full(K_sw2, -99999, dtype=np.int32)
    last_sub_3b_di = np.full(K_sub, -99999, dtype=np.int32)
    last_sub_top_di = np.full((K_sub, N), -99999, dtype=np.int32)
    last_kpl_3b_di: dict[str, int] = {}
    last_kpl_top_di: dict[tuple[str, int], int] = {}
    stock_kpl_hist: list[dict[str, int]] = [{} for _ in range(N)]

    T_sfc = T_full - T_pre
    out_gap_top = np.full((T_sfc, N), 99999, dtype=np.int32)
    out_gap_3b = np.full((T_sfc, N), 99999, dtype=np.int32)
    out_gap_2b = np.full((T_sfc, N), 99999, dtype=np.int32)
    out_gap_sw2_3b = np.full((T_sfc, N), 99999, dtype=np.int32)
    out_r8_ratio = np.full((T_sfc, N), np.nan, dtype=np.float32)
    out_r9_other_old_zt = np.zeros((T_sfc, N), dtype=np.int16)
    out_r10a_old = np.zeros((T_sfc, N), dtype=np.int8)
    out_r10a_fresh = np.zeros((T_sfc, N), dtype=np.int8)
    out_r10a_cov = np.zeros((T_sfc, N), dtype=np.int8)
    out_r10b_old = np.zeros((T_sfc, N), dtype=np.int8)
    out_r10b_fresh = np.zeros((T_sfc, N), dtype=np.int8)
    out_r10b_cov = np.zeros((T_sfc, N), dtype=np.int8)

    zt_ok_m = (~is_st_m) & is_zt_m
    zt3_m = zt_ok_m & (stk_m >= 3)
    zt2_m = zt_ok_m & (stk_m >= 2)

    for t in range(T_full):
        d = t - 15
        if d >= 0:
            # Update 2B/3B/SW2_top/SUB_top/KPL_top strictly at d = t - 15
            j2 = np.flatnonzero(zt2_m[d])
            if len(j2):
                last_2b_di[j2] = d
            j3 = np.flatnonzero(zt3_m[d])
            if len(j3):
                last_3b_di[j3] = d
                j3_sw = j3[valid_sw2[j3]]
                if len(j3_sw):
                    sws = sw2_vec[j3_sw]
                    stks = stk_m[d, j3_sw]
                    sw_max: dict[int, int] = {}
                    for s_id, sv in zip(sws.tolist(), stks.tolist()):
                        if sv > sw_max.get(s_id, 0):
                            sw_max[s_id] = sv
                    for s_id in sw_max:
                        last_sw2_3b_di[s_id] = d
                    for j_v, s_id, sv in zip(j3_sw.tolist(), sws.tolist(), stks.tolist()):
                        if sv == sw_max[s_id]:
                            last_top_di[j_v] = d
                sm_d = sub_mask[d, j3]
                for k in range(K_sub):
                    mk = (sm_d & sub_bits[k]) != 0
                    if mk.any():
                        jk = j3[mk]
                        mx_k = int(stk_m[d, jk].max())
                        last_sub_3b_di[k] = d
                        last_sub_top_di[k, jk[stk_m[d, jk] == mx_k]] = d
                pl_3b: dict[str, list[tuple[int, int]]] = defaultdict(list)
                kd_map = kpl_by_di[d]
                for j_v in j3.tolist():
                    sv = int(stk_m[d, j_v])
                    for p in kd_map.get(j_v, ()):
                        pl_3b[p].append((j_v, sv))
                for p, lst in pl_3b.items():
                    last_kpl_3b_di[p] = d
                    mx_p = max(sv for _, sv in lst)
                    for j_v, sv in lst:
                        if sv == mx_p:
                            last_kpl_top_di[(p, j_v)] = d

        for j_v, pls in kpl_by_di[t].items():
            h = stock_kpl_hist[j_v]
            for p in pls:
                h[p] = t

        if t < T_pre:
            continue
        ts = t - T_pre
        g_top = t - last_top_di
        g_3b = t - last_3b_di
        g_2b = t - last_2b_di
        out_gap_top[ts] = g_top
        out_gap_3b[ts] = g_3b
        out_gap_2b[ts] = g_2b
        out_gap_sw2_3b[ts] = np.where(valid_sw2, t - last_sw2_3b_di[np.maximum(sw2_vec, 0)], 99999)
        with np.errstate(divide="ignore", invalid="ignore"):
            out_r8_ratio[ts] = np.where(hi120_m[t] > 0, ac_m[t] / hi120_m[t], np.nan)

        # R9 crowding today (t)
        is_old_t = (g_top <= 180) & valid_sw2
        old_zt_t = is_old_t & zt_ok_m[t]
        if old_zt_t.any():
            sw_cnt = np.bincount(sw2_vec[old_zt_t], minlength=K_sw2)
            all_cnt = np.where(valid_sw2, sw_cnt[np.maximum(sw2_vec, 0)], 0)
            out_r9_other_old_zt[ts] = (all_cnt - old_zt_t.astype(np.int16)).astype(np.int16)

        # R10a SUB_THEME
        sm_t = sub_mask[t]
        out_r10a_cov[ts] = (sm_t != 0).astype(np.int8)
        act_sub = np.uint64(0)
        for k in range(K_sub):
            if (t - last_sub_3b_di[k]) <= 180:
                act_sub |= sub_bits[k]
        out_r10a_fresh[ts] = (((sm_t & act_sub) != 0) & (g_3b > 180)).astype(np.int8)
        old_sub_hit = np.zeros(N, dtype=bool)
        for k in range(K_sub):
            in_k = (sm_t & sub_bits[k]) != 0
            if in_k.any():
                old_sub_hit |= in_k & ((t - last_sub_top_di[k]) <= 180)
        out_r10a_old[ts] = old_sub_hit.astype(np.int8)

        # R10b KPL direct plates (active if tag seen in [t-180, t], prioritizing today's tag)
        kd_t = kpl_by_di[t]
        for j_v in range(N):
            pls = kd_t.get(j_v)
            if not pls:
                pls = [p for p, dt_i in stock_kpl_hist[j_v].items() if (t - dt_i) <= 180]
            if not pls:
                continue
            out_r10b_cov[ts, j_v] = 1
            if any((t - last_kpl_top_di.get((p, j_v), -99999)) <= 180 for p in pls):
                out_r10b_old[ts, j_v] = 1
            if (g_3b[j_v] > 180) and any((t - last_kpl_3b_di.get(p, -99999)) <= 180 for p in pls):
                out_r10b_fresh[ts, j_v] = 1

    return _assemble_output_df(
        sfc, ti_s - T_pre, jj_s, valid_sw2, is_cmc_v, is_cons_v, is_tech_v,
        out_gap_top, out_gap_3b, out_gap_2b, out_gap_sw2_3b, out_r8_ratio,
        out_r9_other_old_zt, out_r10a_old, out_r10a_fresh, out_r10a_cov,
        out_r10b_old, out_r10b_fresh, out_r10b_cov,
    )


def _assemble_output_df(
    sfc: pd.DataFrame, ti: np.ndarray, jj: np.ndarray,
    valid_sw2: np.ndarray, is_cmc_v: np.ndarray, is_cons_v: np.ndarray, is_tech_v: np.ndarray,
    out_gap_top: np.ndarray, out_gap_3b: np.ndarray, out_gap_2b: np.ndarray, out_gap_sw2_3b: np.ndarray,
    out_r8_ratio: np.ndarray, out_r9_other_old_zt: np.ndarray,
    out_r10a_old: np.ndarray, out_r10a_fresh: np.ndarray, out_r10a_cov: np.ndarray,
    out_r10b_old: np.ndarray, out_r10b_fresh: np.ndarray, out_r10b_cov: np.ndarray,
) -> pd.DataFrame:
    vsw = valid_sw2[jj]
    g_top = out_gap_top[ti, jj]
    g_3b = out_gap_3b[ti, jj]
    g_2b = out_gap_2b[ti, jj]
    g_sw2 = out_gap_sw2_3b[ti, jj]
    r8_r = out_r8_ratio[ti, jj].astype(float)
    r9_o = out_r9_other_old_zt[ti, jj]
    zt_ok = (~sfc["is_st"].fillna(False).to_numpy(bool)) & sfc["is_zt"].fillna(False).to_numpy(bool)

    r1 = (vsw & (g_top >= 15) & (g_top <= 180)).astype(np.int8)
    r2 = (vsw & (g_top >= 15) & (g_top <= 60)).astype(np.int8)
    r3 = (vsw & (g_top >= 61) & (g_top <= 180)).astype(np.int8)
    r4 = (r1 & is_cmc_v[jj]).astype(np.int8)
    r5 = (r1 & is_cons_v[jj]).astype(np.int8)
    r6 = (r1 & is_tech_v[jj]).astype(np.int8)
    r7_180 = (vsw & (g_sw2 >= 15) & (g_sw2 <= 180) & (g_3b > 180)).astype(np.int8)
    r7_500 = (vsw & (g_sw2 >= 15) & (g_sw2 <= 180) & (g_3b > 500)).astype(np.int8)
    r8_old_2b = (g_2b >= 15) & (g_2b <= 120)
    r8_trap = (r8_old_2b & np.isfinite(r8_r) & (r8_r <= 0.85)).astype(np.int8)
    r8_brk = (r8_old_2b & np.isfinite(r8_r) & (r8_r >= 0.95)).astype(np.int8)
    r9_old = ((r1 == 1) & zt_ok).astype(np.int8)
    r9_fresh = (vsw & (g_3b > 180) & (r9_o >= 1) & zt_ok).astype(np.int8)
    r9_any_other = (vsw & (r9_o >= 1)).astype(np.int8)

    return pd.DataFrame({
        "date": sfc["date"].to_numpy(),
        "code6": sfc["code6"].to_numpy(),
        "valid_sw2": vsw.astype(np.int8),
        "is_zt_nonst": zt_ok.astype(np.int8),
        "gap_self_top": g_top,
        "gap_self_3b": g_3b,
        "gap_self_2b": g_2b,
        "gap_sw2_3b": g_sw2,
        "r8_ratio": r8_r,
        "r9_other_old_zt_cnt": r9_o,
        "R1_sw2_old_top_15_180": r1,
        "R2_sw2_old_top_15_60": r2,
        "R3_sw2_old_top_61_180": r3,
        "R4_cmc_old_15_180": r4,
        "R5_pure_consume_old_15_180": r5,
        "R6_tech_mfg_old_15_180": r6,
        "R7_fresh_in_active_sw2_180": r7_180,
        "R7_fresh_in_active_sw2_500": r7_500,
        "R8_overhead_trap_old": r8_trap,
        "R8_breakout_old": r8_brk,
        "R9_old_leader_crowding": r9_old,
        "R9_fresh_crowded_by_old": r9_fresh,
        "R9_any_other_old_zt": r9_any_other,
        "R10a_sub_old_15_180": out_r10a_old[ti, jj],
        "R10a_sub_fresh": out_r10a_fresh[ti, jj],
        "R10a_sub_cov": out_r10a_cov[ti, jj],
        "R10b_kpl_old_15_180": out_r10b_old[ti, jj],
        "R10b_kpl_fresh": out_r10b_fresh[ti, jj],
        "R10b_kpl_cov": out_r10b_cov[ti, jj],
    })


def run_gate0(full_df: pd.DataFrame, cut_df: pd.DataFrame, sfc: pd.DataFrame) -> dict[str, Any]:
    """Gate 0: Coverage, 21-24 vs 25-26 continuity, and 2024-12-31 truncation drift <= 1e-6."""
    assert "yfinance" not in sys.modules
    check_cols = [
        "valid_sw2", "r8_ratio",
        "R1_sw2_old_top_15_180", "R2_sw2_old_top_15_60", "R3_sw2_old_top_61_180",
        "R4_cmc_old_15_180", "R5_pure_consume_old_15_180", "R6_tech_mfg_old_15_180",
        "R7_fresh_in_active_sw2_180", "R7_fresh_in_active_sw2_500",
        "R8_overhead_trap_old", "R8_breakout_old",
        "R9_old_leader_crowding", "R9_fresh_crowded_by_old", "R9_any_other_old_zt",
        "R10a_sub_old_15_180", "R10a_sub_fresh", "R10a_sub_cov",
        "R10b_kpl_old_15_180", "R10b_kpl_fresh", "R10b_kpl_cov",
    ]
    a_full = full_df[full_df["date"] <= "2024-12-31"].sort_values(["date", "code6"]).reset_index(drop=True)
    b_cut = cut_df.sort_values(["date", "code6"]).reset_index(drop=True)
    assert len(a_full) == len(b_cut)

    m_elig = (~sfc["is_st"].fillna(False)) & (sfc["listed_days"].fillna(0) > 20) & (sfc["date"] >= "2021-01-04")
    f_sub = full_df.loc[m_elig].copy()
    zt_sub = f_sub[f_sub["is_zt_nonst"] == 1].copy()
    f_sub["era"] = np.where(f_sub["date"] < "2025-01-01", "21-24", "25-26")
    zt_sub["era"] = np.where(zt_sub["date"] < "2025-01-01", "21-24", "25-26")

    stats, max_drift = {}, 0.0
    for col in check_cols:
        arr_a = a_full[col].fillna(-999.0).to_numpy(float)
        arr_b = b_cut[col].fillna(-999.0).to_numpy(float)
        dr = float(np.max(np.abs(arr_a - arr_b)))
        max_drift = max(max_drift, dr)
        cov_all = float(f_sub[col].notna().mean() * 100.0)
        cov_21 = float(f_sub.loc[f_sub["era"] == "21-24", col].notna().mean() * 100.0)
        cov_25 = float(f_sub.loc[f_sub["era"] == "25-26", col].notna().mean() * 100.0)
        rate_21 = float((zt_sub.loc[zt_sub["era"] == "21-24", col] > 0).mean() * 100.0)
        rate_25 = float((zt_sub.loc[zt_sub["era"] == "25-26", col] > 0).mean() * 100.0)
        cnt_21 = int((zt_sub.loc[zt_sub["era"] == "21-24", col] > 0).sum())
        cnt_25 = int((zt_sub.loc[zt_sub["era"] == "25-26", col] > 0).sum())
        stats[col] = {
            "cov_all%": round(cov_all, 2), "cov_21_24%": round(cov_21, 2), "cov_25_26%": round(cov_25, 2),
            "zt_hit_21_24": cnt_21, "zt_rate_21_24%": round(rate_21, 2),
            "zt_hit_25_26": cnt_25, "zt_rate_25_26%": round(rate_25, 2),
            "trunc_drift": round(dr, 9),
        }

    mr_cov = verify_mr_pit_coverage("2026-12-10")
    return {
        "gate": "Gate0_PIT",
        "pass": max_drift <= 1e-6,
        "data_as_of_date": str(sfc["date"].max()),
        "n_rows": int(len(full_df)),
        "n_zt_nonst": int(len(zt_sub)),
        "max_truncation_drift": round(max_drift, 9),
        "mr_table2_audit": mr_cov,
        "factors": stats,
    }


def main() -> None:
    t0 = time.time()
    print("[Step0] Loading SFC, pre-2021 warmup & SW map...", flush=True)
    sfc = load_sfc_panel()
    pre21 = load_pre21_panel()
    sw_df = load_sw_map()
    print(f"  SFC={len(sfc):,} ({sfc['date'].min()}..{sfc['date'].max()}) | pre21={len(pre21):,}", flush=True)

    full_df = compute_10_factors_pit(sfc, pre21, sw_df, "2026-12-10")
    cut_df = compute_10_factors_pit(sfc, pre21, sw_df, "2024-12-31")
    g0 = run_gate0(full_df, cut_df, sfc)

    full_df.to_parquet(CACHE_DIR / "pit_old_leader_10f.parquet", index=False)
    (OUT_DIR / "gate0_summary.json").write_text(json.dumps(g0, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Step0 DONE in {time.time()-t0:.1f}s] Gate0 pass={g0['pass']} asof={g0['data_as_of_date']} max_drift={g0['max_truncation_drift']}", flush=True)
    for k, v in g0["factors"].items():
        print(f"  {k:28s} | cov={v['cov_all%']:6.2f}% | ZT_hit 21-24={v['zt_hit_21_24']:5d}({v['zt_rate_21_24%']:5.2f}%) vs 25-26={v['zt_hit_25_26']:5d}({v['zt_rate_25_26%']:5.2f}%) | drift={v['trunc_drift']:.1e}")


if __name__ == "__main__":
    main()
