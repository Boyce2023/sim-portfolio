#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""dominant_concept_bt_lib.py — Strictly PIT Top-1 / Family-Merged / Share-Weighted ZSXQ Theme Engine for L4.7."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
US_SPLIT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l47_us_chain_split_20261207")
for _p in (str(THIS_DIR), str(US_SPLIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402
import pol_t2_common as p2c  # noqa: E402
import zsxq_theme_lib as ztl  # noqa: E402
import zsxq_theme_bt_lib as zbt  # noqa: E402
from l43_common import B1_SPEC, compute_daily_max_nonclx_sc, compute_row_sw2_flags, prepare_l41_extras, score_l41_scheme  # noqa: E402
from l44_common import _row_pct_rank, compute_best_comp_rk, extract_row_0925_feats  # noqa: E402
from l45_common import extract_row_greeks_aligned  # noqa: E402
from l46_w1_common import build_row_maps  # noqa: E402
from w10_common import DATA_DIR, MAINLINE_PQ  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

RAW_V2_EV_PQ = THIS_DIR / "zsxq_pit_raw_events_v2.parquet"
FAM_EV_PQ = THIS_DIR / "zsxq_pit_family_events.parquet"
ZSXQ_LO = "2025-02-13"


def build_family_t2_mats(tctx_base: dict[str, Any], sub_raw: dict[str, np.ndarray], cutoff: str) -> dict[str, Any]:
    """Build 56-family Table-2 matrices and 60->56 mask converter strictly <= cutoff."""
    T = int(tctx_base["T"])
    KF = len(ztl.FAM_IDS)
    sub_ids = list(ztl.SUB_THEME_IDS)
    sub_to_k = {s: i for i, s in enumerate(sub_ids)}

    nc_s = np.nan_to_num(tctx_base["sub"]["n_const"], nan=0.0)
    t4_s = np.nan_to_num(tctx_base["sub"]["t4_reflex"], nan=50.0)
    t2_s = np.nan_to_num(tctx_base["sub"]["t2_money"], nan=50.0)
    d1_s = np.nan_to_num(tctx_base["sub"]["d1_inst"], nan=0.0)
    sp2_s = sub_raw["sp2"]
    ext_s = sub_raw["ext_zt"]
    brk_s = (sub_raw["brk"] > 0.5).astype(np.float32)

    fam_nc = np.zeros((T, KF), dtype=np.float32)
    fam_t4 = np.zeros((T, KF), dtype=np.float32)
    fam_t2 = np.zeros((T, KF), dtype=np.float32)
    fam_d1 = np.zeros((T, KF), dtype=np.float32)
    fam_sp2 = np.zeros((T, KF), dtype=np.float32)
    fam_ext = np.zeros((T, KF), dtype=np.float32)
    fam_brk = np.zeros((T, KF), dtype=np.float32)

    for fi, fid in enumerate(ztl.FAM_IDS):
        mems = [sub_to_k[m] for m in ztl.FAM_TO_MEMBERS[fid]]
        if len(mems) == 1:
            k = mems[0]
            fam_nc[:, fi] = nc_s[:, k]
            fam_t4[:, fi] = t4_s[:, k]
            fam_t2[:, fi] = t2_s[:, k]
            fam_d1[:, fi] = d1_s[:, k]
            fam_sp2[:, fi] = sp2_s[:, k]
            fam_ext[:, fi] = ext_s[:, k]
            fam_brk[:, fi] = brk_s[:, k]
        else:
            w_raw = np.where(nc_s[:, mems] >= 3.0, nc_s[:, mems], 0.0)
            w_sum = w_raw.sum(axis=1, keepdims=True)
            w_fb = np.maximum(nc_s[:, mems], 1.0)
            w = np.where(w_sum > 0, w_raw / np.maximum(w_sum, 1.0), w_fb / np.maximum(w_fb.sum(axis=1, keepdims=True), 1.0))
            fam_nc[:, fi] = nc_s[:, mems].sum(axis=1)
            fam_t4[:, fi] = (w * t4_s[:, mems]).sum(axis=1)
            fam_t2[:, fi] = (w * t2_s[:, mems]).sum(axis=1)
            fam_d1[:, fi] = (w * d1_s[:, mems]).sum(axis=1)
            fam_sp2[:, fi] = (w * sp2_s[:, mems]).sum(axis=1)
            fam_ext[:, fi] = (w * ext_s[:, mems]).sum(axis=1)
            fam_brk[:, fi] = ((w * brk_s[:, mems]).sum(axis=1) >= 0.5).astype(np.float32)

    # Convert 60-bit sub_mask -> 56-bit fam_mask
    sub_mask_orig = tctx_base["sub_mask"]
    fam_mask_orig = np.zeros_like(sub_mask_orig)
    for si, sid in enumerate(sub_ids):
        fi = ztl.FAM_TO_IDX[ztl.SUB_TO_FAM[sid]]
        m_on = (sub_mask_orig & (np.uint64(1) << np.uint64(si))) != 0
        fam_mask_orig = np.where(m_on, fam_mask_orig | (np.uint64(1) << np.uint64(fi)), fam_mask_orig)

    return {
        "KF": KF, "fam_mask_orig": fam_mask_orig,
        "nc": fam_nc, "t4": fam_t4, "t2": fam_t2, "d1": fam_d1,
        "sp2": fam_sp2, "ext_zt": fam_ext, "brk": fam_brk,
    }


def build_has_clean_existing_matrix(cal: np.ndarray, codes: np.ndarray, sub_mask_orig: np.ndarray, cutoff: str) -> np.ndarray:
    """Return (T, N) bool: True when stock already has Buwen override / sw3_rule / PIT MAINOP match."""
    T, N = len(cal), len(codes)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    clean = np.zeros((T, N), dtype=bool)

    tm = pd.read_parquet(DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "source"])
    for r in tm.itertuples(index=False):
        if str(r.source) in ("buwen_override", "buwen_knowledge", "sw3_rule"):
            j = c2j.get(str(r.code6).zfill(6))
            if j is not None:
                clean[:, j] = True

    sub_to_idx = {tid: i for i, tid in enumerate(ztl.SUB_THEME_IDS)}
    mainop_rx = {sub_to_idx[tid]: re.compile("|".join(ztl.tax.wrap_term(t) for t in terms)) for tid, terms in ztl.tax.MAINOP_STRICT_TERMS.items()}
    cb = pd.read_parquet(DATA_DIR / "a_concept_business_pit.parquet", columns=["record_type", "pit_avail_date", "code", "item_name"])
    cb = cb[(cb["record_type"] == "MAINOP_PRODUCT_PIT") & (cb["pit_avail_date"].astype(str).str[:10] <= cutoff)].copy()
    cb["c6"] = cb["code"].astype(str).str.zfill(6)
    cb = cb[cb["c6"].isin(c2j)]
    item_hit = {s: any(rx.search(s) for rx in mainop_rx.values()) for s in set(cb["item_name"].astype(str))}
    cb["hit"] = cb["item_name"].astype(str).map(item_hit)
    cb_hit = cb[cb["hit"]].groupby("c6")["pit_avail_date"].min().astype(str).str[:10]
    for c6, dt_s in cb_hit.items():
        j = c2j[c6]
        ti0 = int(np.searchsorted(cal, dt_s, side="left"))
        if ti0 < T:
            clean[ti0:, j] = True
    clean &= (sub_mask_orig != 0)
    return clean


def compute_zsxq_replacement_plan(
    cal: np.ndarray,
    codes: np.ndarray,
    cutoff: str,
    use_family: bool,
    mode: str,
    min_share: float = 0.50,
    clean_existing_mat: np.ndarray | None = None,
    lead_weighted: bool = False,
) -> dict[str, Any]:
    """Build strictly PIT replacement arrays on (T, N) for B1..B8 (zero changes before 2025-02-13)."""
    T, N = len(cal), len(codes)
    K_TH = len(ztl.FAM_IDS) if use_family else len(ztl.SUB_THEME_IDS)
    rep_flag = np.zeros((T, N), dtype=bool)
    rep_mask = np.zeros((T, N), dtype=np.uint64)
    rep_ids = np.full((T, N, 3), -1, dtype=np.int16)
    rep_wts = np.zeros((T, N, 3), dtype=np.float32)

    if cutoff < ZSXQ_LO:
        return {"rep_flag": rep_flag, "rep_mask": rep_mask, "rep_ids": rep_ids, "rep_wts": rep_wts, "K_TH": K_TH}

    ev_pq = FAM_EV_PQ if use_family else RAW_V2_EV_PQ
    ev = pd.read_parquet(ev_pq)
    ev = ev[ev["activation_date"].astype(str) <= cutoff].copy()
    ev["ti"] = np.searchsorted(cal, ev["activation_date"].astype(str).to_numpy(), side="left").astype(np.int32)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    ev["j"] = ev["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    ev = ev[(ev["ti"] < T) & (ev["j"] >= 0)].sort_values(["j", "ti", "theme_idx"], kind="mergesort")

    ti_lo = int(np.searchsorted(cal, ZSXQ_LO, side="left"))

    for j, g in ev.groupby("j", sort=False):
        state: dict[int, tuple[int, int, int, float, float]] = {}
        ti_groups = list(g.groupby("ti", sort=False))
        for ig, (ti_s, tg) in enumerate(ti_groups):
            ti_e = int(ti_groups[ig + 1][0]) if ig + 1 < len(ti_groups) else T
            for r in tg.itertuples(index=False):
                state[int(r.theme_idx)] = (
                    int(r.cum_cnt), int(r.cum_n1_cnt), int(r.cum_stock_posts),
                    float(r.cum_lead_wt), float(r.cum_stock_lead_wt),
                )
            if ti_e <= ti_lo:
                continue
            s_lo = max(int(ti_s), ti_lo)
            if lead_weighted:
                ranked = sorted(
                    ((wt, cnt, n1, -tidx, tidx, cnt, wt / max(stk_wt, 1.0)) for tidx, (cnt, n1, stk, wt, stk_wt) in state.items()),
                    reverse=True,
                )
            else:
                ranked = sorted(
                    ((float(cnt), cnt, n1, -tidx, tidx, cnt, cnt / max(stk, 1)) for tidx, (cnt, n1, stk, wt, stk_wt) in state.items()),
                    reverse=True,
                )
            if not ranked:
                continue
            _, _, _, _, t1, c1, sh1 = ranked[0]
            if c1 < 3:
                continue

            chosen: list[tuple[int, int]] = []  # (theme_idx, cnt)
            if mode in ("top1_ge50", "top1_cross"):
                if sh1 < min_share:
                    continue
                chosen = [(t1, c1)]
            elif mode == "top1_any":
                chosen = [(t1, c1)]
            elif mode == "top3_cap":
                chosen = [(t1, c1)]
                if len(ranked) >= 2:
                    _, _, _, _, t2_, c2_, sh2 = ranked[1]
                    if c2_ >= 3 and sh2 >= 0.15:
                        chosen.append((t2_, c2_))
                if len(ranked) >= 3:
                    _, _, _, _, t3_, c3_, sh3 = ranked[2]
                    if c3_ >= 3 and sh3 >= 0.10:
                        chosen.append((t3_, c3_))
            else:
                raise ValueError(mode)

            m_val = 0
            tot_c = sum(x[1] for x in chosen)
            ids_v = [-1, -1, -1]
            wts_v = [0.0, 0.0, 0.0]
            for pos, (tidx, cv) in enumerate(chosen[:3]):
                m_val |= (1 << tidx)
                ids_v[pos] = tidx
                wts_v[pos] = cv / max(tot_c, 1)

            if mode == "top1_cross" and clean_existing_mat is not None:
                ok_seg = ~clean_existing_mat[s_lo:ti_e, int(j)]
                if not ok_seg.any():
                    continue
                rep_flag[s_lo:ti_e, int(j)] = ok_seg
                rep_mask[s_lo:ti_e, int(j)] = np.where(ok_seg, np.uint64(m_val), np.uint64(0))
                for pos in range(3):
                    rep_ids[s_lo:ti_e, int(j), pos] = np.where(ok_seg, ids_v[pos], -1)
                    rep_wts[s_lo:ti_e, int(j), pos] = np.where(ok_seg, wts_v[pos], 0.0)
            else:
                rep_flag[s_lo:ti_e, int(j)] = True
                rep_mask[s_lo:ti_e, int(j)] = np.uint64(m_val)
                rep_ids[s_lo:ti_e, int(j), :] = ids_v
                rep_wts[s_lo:ti_e, int(j), :] = wts_v

    return {"rep_flag": rep_flag, "rep_mask": rep_mask, "rep_ids": rep_ids, "rep_wts": rep_wts, "K_TH": K_TH}


def rebuild_ctx_dominant_variant(
    base_v1_ctx: dict[str, Any],
    base_v1_pctx: dict[str, Any],
    base_v1_zf: dict[str, Any],
    w8_aux: dict[str, Any],
    caches: dict[str, Any],
    cutoff: str,
    use_family: bool,
    mode: str,
    weighted: bool = False,
    min_share: float = 0.50,
    use_us_remap: bool = False,
    lead_weighted: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Rebuild strictly PIT L4.7 context for B1..B8 dominant-concept variants."""
    b0 = base_v1_ctx["b"]
    px = b0["px"]
    cal, codes = px["dates"], px["codes"]
    T = int(px["T"])
    df = b0["df"].copy()

    if cutoff < ZSXQ_LO:
        return base_v1_ctx, base_v1_pctx, base_v1_zf

    tctx = caches["tctx"]
    fam_info = caches["fam"]
    clean_mat = caches["clean_existing"] if mode == "top1_cross" else None
    plan = compute_zsxq_replacement_plan(
        cal, codes, cutoff, use_family, mode,
        min_share=min_share, clean_existing_mat=clean_mat, lead_weighted=lead_weighted,
    )

    ti_all = df["sig_ti"].to_numpy(np.int32)
    jj_all = df["j"].to_numpy(np.int32)
    ds_all = df["date"].astype(str).to_numpy()
    m_win = ds_all >= ZSXQ_LO

    rep_flag = plan["rep_flag"]
    row_rep = m_win & rep_flag[ti_all, jj_all]

    w4a_new = dict(base_v1_ctx["w4a"])
    w45_new = dict(base_v1_ctx["w45"])
    ctx44_new = b0["ctx44"]
    rf_new = b0["rf"]
    def_rk_new = b0["def_rk"]
    proj_new = b0["proj"]

    if row_rep.any():
        if use_family:
            K_TH = fam_info["KF"]
            base_mask = fam_info["fam_mask_orig"]
            th_nc, th_t4, th_t2, th_d1 = fam_info["nc"], fam_info["t4"], fam_info["t2"], fam_info["d1"]
            th_sp2, th_ext, th_brk = fam_info["sp2"], fam_info["ext_zt"], fam_info["brk"] > 0.5
            id_names = list(ztl.FAM_IDS)
        else:
            K_TH = len(ztl.SUB_THEME_IDS)
            base_mask = tctx["sub_mask"]
            th_nc = np.nan_to_num(tctx["sub"]["n_const"], nan=0.0)
            th_t4 = np.nan_to_num(tctx["sub"]["t4_reflex"], nan=50.0)
            th_t2 = np.nan_to_num(tctx["sub"]["t2_money"], nan=50.0)
            th_d1 = np.nan_to_num(tctx["sub"]["d1_inst"], nan=0.0)
            th_sp2 = caches["sub_raw"]["sp2"]
            th_ext = caches["sub_raw"]["ext_zt"]
            th_brk = caches["sub_raw"]["brk"] > 0.5
            id_names = list(ztl.SUB_THEME_IDS)

        eff_mask = np.where(rep_flag, plan["rep_mask"], base_mask)
        rk20_mat = zbt._compute_sub_rk20_from_mask(px, eff_mask, K_TH)

        # Build causal 09:25 ctx44 opening arrays on eff_mask + th_t4
        ht, st, ao, pac, bid = px["ht"], px["is_st"], px["ao"], px["pac"], px["board_id"]
        valid = ht & (~st) & np.isfinite(ao) & (ao > 0) & np.isfinite(pac) & (pac > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            op_ret = np.where(valid, ao / pac - 1.0, 0.0).astype(np.float64)
        op_zt = valid & np.where((bid >= 2)[None, :], op_ret >= 0.195, op_ret >= 0.096)

        th_open_mean = np.zeros((T, K_TH), dtype=np.float32)
        th_open_zt = np.zeros((T, K_TH), dtype=np.float32)
        for s in range(K_TH):
            bit = np.uint64(1) << np.uint64(s)
            mem = (eff_mask[:-1] & bit) != 0
            ms = valid[1:] & mem
            cs = ms.sum(axis=1)
            th_open_mean[1:, s] = np.where(cs >= 3, np.where(ms, op_ret[1:], 0.0).sum(axis=1) / np.maximum(cs, 1), 0.0)
            th_open_zt[1:, s] = (ms & op_zt[1:]).sum(axis=1)

        th_t4_prev = np.zeros((T, K_TH), dtype=np.float32)
        th_t4_prev[1:] = th_t4[:-1]
        th_op_rk = _row_pct_rank(th_open_mean)
        th_zt_rk = _row_pct_rank(th_open_zt)
        th_t4_rk = _row_pct_rank(th_t4_prev)
        th_comp_rk = _row_pct_rank(0.40 * th_op_rk + 0.30 * th_zt_rk + 0.30 * th_t4_rk)

        # Update ONLY replaced rows in window (zero drift on untouched rows & pre-2025-02-13!)
        idx_u = np.flatnonzero(row_rep)
        tc, jc = ti_all[idx_u], jj_all[idx_u]
        ent_tc = np.minimum(tc + 1, T - 1)

        fine_arr = w4a_new["fine_sub_buw"].copy()
        dual_t4_arr = df["t2_dual_t4"].to_numpy(np.float32).copy()
        sp2_arr = df["t2_bsub_sp2"].to_numpy(np.float32).copy()
        ext_arr = df["t2_bsub_ext_zt_sh"].to_numpy(np.float32).copy()
        brk_arr = df["t2_any_brk"].to_numpy(np.float32).copy()
        def_rk_arr = b0["def_rk"].copy()

        sw2_t4_u = df["t2_sw2_t4"].to_numpy(np.float32)[idx_u]
        has_th_u = caches["has_th"][idx_u]
        r_th_u = w4a_new["r_th_rk20"][idx_u]

        sw2_ctx44 = b0["ctx44"]
        sw2_rk_mat = _row_pct_rank(0.40 * sw2_ctx44["sw2_op_rk"] + 0.30 * sw2_ctx44["sw2_zt_rk"] + 0.30 * sw2_ctx44["sw2_t4_rk"])
        r_sw2_u = np.where(b0["rf"]["vk"][idx_u], sw2_rk_mat[ent_tc, b0["rf"]["sk_c"][idx_u]], 0.0)

        ids_u = plan["rep_ids"][tc, jc]  # (U, 3)
        wts_u = plan["rep_wts"][tc, jc]  # (U, 3)

        if weighted:
            ids_safe = np.maximum(ids_u, 0)
            w_rk20 = (wts_u * rk20_mat[tc[:, None], ids_safe]).sum(axis=1)
            w_t4 = (wts_u * th_t4[tc[:, None], ids_safe]).sum(axis=1)
            w_sp2 = (wts_u * th_sp2[tc[:, None], ids_safe]).sum(axis=1)
            w_ext = (wts_u * th_ext[tc[:, None], ids_safe]).sum(axis=1)
            brk_mat_u = th_brk[tc[:, None], ids_safe]
            w_brk = (brk_mat_u[:, 0]) | ((wts_u * brk_mat_u).sum(axis=1) >= 0.50)
            w_comp = (wts_u * th_comp_rk[ent_tc[:, None], ids_safe]).sum(axis=1)

            fine_arr[idx_u] = np.where(has_th_u, 0.5 * w_rk20 + 0.5 * r_th_u, w_rk20).astype(np.float32)
            dual_t4_arr[idx_u] = np.maximum(w_t4, sw2_t4_u).astype(np.float32)
            sp2_arr[idx_u] = w_sp2.astype(np.float32)
            ext_arr[idx_u] = w_ext.astype(np.float32)
            brk_arr[idx_u] = w_brk.astype(np.float32)
            def_rk_arr[idx_u] = np.maximum(r_sw2_u, w_comp).astype(np.float32)
        else:
            bits = np.uint64(1) << np.arange(K_TH, dtype=np.uint64)
            mem = (eff_mask[tc, jc, None] & bits[None, :]) != 0
            m_big = mem & (th_nc[tc] >= 5.0)
            mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
            bi_t4 = np.argmax(np.where(mem_eff, th_t4[tc] + 1e-4 * th_t2[tc], -1e9), axis=1)
            bi_t2 = np.argmax(np.where(mem_eff, th_t2[tc] + 1e-4 * th_d1[tc], -1e9), axis=1)

            r_sub_u = rk20_mat[tc, bi_t2]
            fine_arr[idx_u] = np.where(has_th_u, 0.5 * r_sub_u + 0.5 * r_th_u, r_sub_u).astype(np.float32)
            dual_t4_arr[idx_u] = np.maximum(th_t4[tc, bi_t4], sw2_t4_u).astype(np.float32)
            sp2_arr[idx_u] = th_sp2[tc, bi_t4].astype(np.float32)
            ext_arr[idx_u] = th_ext[tc, bi_t4].astype(np.float32)
            brk_arr[idx_u] = (mem_eff & th_brk[tc]).any(axis=1).astype(np.float32)

            r_comp_max = np.where(mem, th_comp_rk[ent_tc[:, None], np.arange(K_TH)[None, :]], 0.0).max(axis=1)
            def_rk_arr[idx_u] = np.maximum(r_sw2_u, r_comp_max).astype(np.float32)

        w4a_new["fine_sub_buw"] = fine_arr
        df["t2_dual_t4"] = dual_t4_arr
        df["t2_bsub_sp2"] = sp2_arr
        df["t2_bsub_ext_zt_sh"] = ext_arr
        df["t2_any_brk"] = brk_arr
        def_rk_new = def_rk_arr

        if use_us_remap:
            m_w8 = w8_aux["m_w8"]
            idx_w8 = np.flatnonzero(m_w8)
            us_ctx = caches["us_ctx"]
            new_cids = df["us_cid"].to_numpy(np.float32).copy()
            r1_all = df["us_chain_r1"].to_numpy(np.float32).copy()
            ex20_all = df["us_chain_ex20"].to_numpy(np.float32).copy()
            sc20_all = df["us_scissor_20d"].to_numpy(np.float32).copy()
            sc60_all = df["us_scissor_60d"].to_numpy(np.float32).copy()
            r20_arr = df["ret_20d"].fillna(0.0).to_numpy(np.float32)
            r60_arr = df["ret_60d"].fillna(0.0).to_numpy(np.float32)
            sw2_arr = df["sw2"].astype(str).to_numpy()
            kpl_w8 = w8_aux["kpl_best_plate"]
            zt_pl = w8_aux["zt_pl"]
            ds_w8 = ds_all[idx_w8]
            c6_w8 = df["code6"].astype(str).str.zfill(6).to_numpy()[idx_w8]
            w8_set = set(idx_w8.tolist())
            w8_pos = {int(ri): wp for wp, ri in enumerate(idx_w8)}

            for ri in idx_u:
                if int(ri) not in w8_set:
                    continue
                wp = w8_pos[int(ri)]
                top1_i = int(plan["rep_ids"][ti_all[ri], jj_all[ri], 0])
                top1_id = id_names[top1_i]
                anc_sub = ztl.FAM_TO_ANCHOR.get(top1_id, top1_id) if use_family else top1_id
                extra_txt = f"{kpl_w8[wp]} {zt_pl.get((ds_w8[wp], c6_w8[wp]), '')}"
                cid_n = ztl.map_us_cid_with_zsxq(
                    sw2_arr[ri], anc_sub, extra_txt, zsxq_primary_sub=anc_sub, base_map_fn=ulib.map_v1,
                )
                if cid_n != int(new_cids[ri]):
                    new_cids[ri] = float(cid_n)
                    tv = int(ti_all[ri])
                    if cid_n >= 0:
                        r1_all[ri] = float(np.nan_to_num(us_ctx["r1"][tv, cid_n], nan=0.0))
                        ex20_all[ri] = float(np.nan_to_num(us_ctx["ex20"][tv, cid_n], nan=0.0))
                        sc20_all[ri] = float(np.nan_to_num(us_ctx["r20"][tv, cid_n], nan=0.0)) - float(r20_arr[ri])
                        sc60_all[ri] = float(np.nan_to_num(us_ctx["r60"][tv, cid_n], nan=0.0)) - float(r60_arr[ri])
                    else:
                        r1_all[ri] = ex20_all[ri] = sc20_all[ri] = sc60_all[ri] = 0.0

            df["us_cid"] = new_cids
            df["us_chain_r1"] = r1_all
            df["us_chain_ex20"] = ex20_all
            df["us_scissor_20d"] = sc20_all
            df["us_scissor_60d"] = sc60_all

    feat = prepare_w10_features(df, px)
    extras = prepare_l41_extras(df)
    sc0, hd0, br0, rc0, tr0 = score_l41_scheme(feat, extras, B1_SPEC)
    flags43 = compute_row_sw2_flags(df, b0["ctx43"])
    max_sc = compute_daily_max_nonclx_sc(df, sc0, flags43["is_climax"], b0["ctx43"]["T"], B1_SPEC["thr"])
    greeks = extract_row_greeks_aligned(px, df, sc0 >= 95.0)
    b_new = {
        **b0, "df": df, "feat": feat, "extras": extras,
        "sc0": sc0, "hd0": hd0, "br0": br0, "rc0": rc0, "tr0": tr0,
        "max_sc": max_sc, "greeks": greeks,
        "ctx44": ctx44_new, "rf": rf_new, "def_rk": def_rk_new, "proj": proj_new,
    }
    w45_new["t4"] = pd.to_numeric(df["t2_dual_t4"], errors="coerce").fillna(40.0).to_numpy(np.float32)
    rmaps = build_row_maps(b_new, sc0 >= 75.0)
    row_lookup = {(int(ti_all[i]), int(jj_all[i])): i for i in np.flatnonzero(sc0 >= 50.0)}
    pctx_new = {**base_v1_pctx, "row_lookup": row_lookup}
    return {"b": b_new, "w2": base_v1_ctx["w2"], "w4a": w4a_new, "w45": w45_new, "rmaps": rmaps}, pctx_new, base_v1_zf
