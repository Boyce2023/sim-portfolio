#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""zsxq_theme_bt_lib.py — Strictly PIT ZSXQ theme injector for L4.7 (10-bucket US_CHAINS baseline)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from collections import defaultdict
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
import step2_s2_zsxq as s2  # noqa: E402
import _w8_policy_us_lib as w8lib  # noqa: E402
import zsxq_theme_lib as ztl  # noqa: E402

from l43_common import B1_SPEC, compute_daily_max_nonclx_sc, compute_row_sw2_flags, prepare_l41_extras, score_l41_scheme  # noqa: E402
from l44_common import _load_t4_sub, _row_pct_rank, compute_best_comp_rk, extract_row_0925_feats  # noqa: E402
from l44b_common import build_t2_theme_mats  # noqa: E402
from l44b_project import project_t2_atoms_to_df  # noqa: E402
from l45_common import extract_row_greeks_aligned  # noqa: E402
from l46_w1_common import build_row_maps  # noqa: E402
from w10_common import RES_CACHE  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

EVENTS_PQ = THIS_DIR / "zsxq_pit_theme_events.parquet"
ZSXQ_LO = "2025-02-13"


def build_zsxq_pit_sub_matrices(
    cal: np.ndarray, codes: np.ndarray, cutoff: str, k_thr: int, clean_share: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly PIT (T, N) uint64 zsxq_mask_add and (T, N) int16 zsxq_primary_sub (zero before 2025-02-13)."""
    T, N = len(cal), len(codes)
    mask_add = np.zeros((T, N), dtype=np.uint64)
    pri_sub = np.full((T, N), -1, dtype=np.int16)
    if cutoff < ZSXQ_LO or not EVENTS_PQ.exists():
        return mask_add, pri_sub

    cal_l = [str(d) for d in cal]
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    ev = pd.read_parquet(EVENTS_PQ)
    ev = ev[ev["activation_date"].astype(str) <= cutoff].copy()
    if ev.empty:
        return mask_add, pri_sub

    # Map activation_date -> first trading index >= activation_date
    ev["ti"] = np.searchsorted(cal, ev["activation_date"].astype(str).to_numpy(), side="left").astype(np.int32)
    ev = ev[ev["ti"] < T].copy()
    if ev.empty:
        return mask_add, pri_sub

    ev["j"] = ev["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    ev = ev[ev["j"] >= 0].sort_values(["j", "ti", "sub_idx"], kind="mergesort")

    for j, g in ev.groupby("j", sort=False):
        # Track active counts per sub_idx chronologically
        state: dict[int, tuple[int, int, int]] = {}  # sub_idx -> (cum_cnt, cum_n1, cum_stk)
        ti_groups = list(g.groupby("ti", sort=False))
        for idx_g, (ti_s, tg) in enumerate(ti_groups):
            ti_e = int(ti_groups[idx_g + 1][0]) if idx_g + 1 < len(ti_groups) else T
            for r in tg.itertuples(index=False):
                state[int(r.sub_idx)] = (int(r.cum_cnt), int(r.cum_n1_cnt), int(r.cum_stock_posts))
            m_val = 0
            best_key = (-1, -1, -999)
            best_s = -1
            for s_idx, (cnt, n1, stk_tot) in state.items():
                if cnt < k_thr:
                    continue
                if clean_share and (cnt / max(stk_tot, 1) < 0.15) and (n1 < 2):
                    continue
                m_val |= (1 << s_idx)
                k_rank = (cnt, n1, -s_idx)
                if k_rank > best_key:
                    best_key = k_rank
                    best_s = s_idx
            if m_val and ti_e > ti_s:
                mask_add[int(ti_s) : ti_e, int(j)] = np.uint64(m_val)
                pri_sub[int(ti_s) : ti_e, int(j)] = np.int16(best_s)

    # Enforce strict zero before ZSXQ_LO
    ti_lo = int(np.searchsorted(cal, ZSXQ_LO, side="left"))
    if ti_lo > 0:
        mask_add[:ti_lo] = 0
        pri_sub[:ti_lo] = -1
    return mask_add, pri_sub


def _compute_sub_rk20_from_mask(px: dict[str, Any], sub_mask: np.ndarray, ks: int) -> np.ndarray:
    T, N = int(px["T"]), int(px["N"])
    ht, ac = px["ht"], px["ac_ff"]
    ac_c = np.where(ht & (ac > 0), ac, np.nan)
    r20_m = np.full((T, N), np.nan, dtype=np.float32)
    r20_m[20:] = ac_c[20:] / np.maximum(ac_c[:-20], 1e-6) - 1.0
    sub_r20 = np.full((T, ks), np.nan, dtype=np.float32)
    for s in range(ks):
        bit = np.uint64(1) << np.uint64(s)
        ok = ht & (~px["is_st"]) & ((sub_mask & bit) != 0) & np.isfinite(r20_m)
        cnt = ok.sum(axis=1)
        m_ok = cnt >= 3
        sub_r20[m_ok, s] = np.nansum(np.where(ok[m_ok], r20_m[m_ok], 0.0), axis=1) / cnt[m_ok]
    return pd.DataFrame(sub_r20).rank(axis=1, pct=True).fillna(0.5).to_numpy(np.float32)


def _rebuild_ctx44_with_sub_mask(
    px: dict[str, Any], base_ctx44: dict[str, Any], sub_mask_new: np.ndarray, cutoff: str,
) -> dict[str, Any]:
    """Recompute ONLY SUB_THEME 09:25 opening arrays in ctx44 using upgraded sub_mask."""
    T, N = int(px["T"]), int(px["N"])
    KS = int(base_ctx44["KS"])
    ht, st, ao, pac, bid = px["ht"], px["is_st"], px["ao"], px["pac"], px["board_id"]
    is_zt_close = px["is_zt"]
    valid = ht & (~st) & np.isfinite(ao) & (ao > 0) & np.isfinite(pac) & (pac > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(valid, ao / pac - 1.0, 0.0).astype(np.float64)
    op_zt = valid & np.where((bid >= 2)[None, :], op_ret >= 0.195, op_ret >= 0.096)
    zt_clean = ht & (~st) & is_zt_close

    sub_open_mean = np.zeros((T, KS), dtype=np.float32)
    sub_open_zt = np.zeros((T, KS), dtype=np.float32)
    sub_zt_prem = np.zeros((T, KS), dtype=np.float32)
    sub_zt_nuke = np.zeros((T, KS), dtype=np.float32)
    sub_zt_pcnt = np.zeros((T, KS), dtype=np.float32)
    pzt_full = np.zeros((T, N), dtype=bool)
    pzt_full[1:] = zt_clean[:-1] & valid[1:]
    nuke_full = np.zeros((T, N), dtype=bool)
    nuke_full[1:] = pzt_full[1:] & (op_ret[1:] <= -0.05)

    for s in range(KS):
        bit = np.uint64(1) << np.uint64(s)
        mem = (sub_mask_new[:-1] & bit) != 0
        ms = valid[1:] & mem
        cs = ms.sum(axis=1)
        sub_open_mean[1:, s] = np.where(cs >= 3, np.where(ms, op_ret[1:], 0.0).sum(axis=1) / np.maximum(cs, 1), 0.0)
        sub_open_zt[1:, s] = (ms & op_zt[1:]).sum(axis=1)
        mp = pzt_full[1:] & mem
        cp = mp.sum(axis=1)
        sub_zt_pcnt[1:, s] = cp
        sub_zt_prem[1:, s] = np.where(cp > 0, np.where(mp, op_ret[1:], 0.0).sum(axis=1) / np.maximum(cp, 1), 0.0)
        sub_zt_nuke[1:, s] = (nuke_full[1:] & mem).sum(axis=1)

    return {
        **base_ctx44,
        "sub_mask": sub_mask_new,
        "sub_open_mean": sub_open_mean,
        "sub_open_zt": sub_open_zt,
        "sub_zt_prem": sub_zt_prem,
        "sub_zt_nuke": sub_zt_nuke,
        "sub_zt_pcnt": sub_zt_pcnt,
        "sub_op_rk": _row_pct_rank(sub_open_mean),
        "sub_zt_rk": _row_pct_rank(sub_open_zt),
    }


def rebuild_ctx_for_zsxq_variant(
    base_v1_ctx: dict[str, Any],
    base_v1_pctx: dict[str, Any],
    base_v1_zf: dict[str, Any],
    w8_aux: dict[str, Any],
    static_caches: dict[str, Any],
    cutoff: str,
    k_thr: int,
    use_sub: bool,
    use_us: bool,
    use_pol: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Rebuild strictly PIT L4.7 context on top of V1_SPLIT_3PURE 10-bucket baseline."""
    b0 = base_v1_ctx["b"]
    px = b0["px"]
    cal = px["dates"]
    T = int(px["T"])
    df = b0["df"].copy()

    if cutoff < ZSXQ_LO:
        return base_v1_ctx, base_v1_pctx, base_v1_zf

    mask_add, pri_sub = build_zsxq_pit_sub_matrices(cal, px["codes"], cutoff, k_thr, clean_share=True)
    ti_all = df["sig_ti"].to_numpy(np.int32)
    jj_all = df["j"].to_numpy(np.int32)
    ds_all = df["date"].astype(str).to_numpy()
    m_win = ds_all >= ZSXQ_LO

    tctx_base = static_caches["tctx"]
    sub_ids_list = list(ztl.SUB_THEME_IDS)
    KS = len(sub_ids_list)
    sub_mask_orig = tctx_base["sub_mask"]

    w4a_new = dict(base_v1_ctx["w4a"])
    w45_new = dict(base_v1_ctx["w45"])
    proj_new = b0["proj"]
    ctx44_new = b0["ctx44"]
    rf_new = b0["rf"]
    def_rk_new = b0["def_rk"]
    best_sub_w8 = w8_aux["best_sub_id"].copy()
    sub_mask_eff = sub_mask_orig

    # Track rows where ZSXQ actually added >= 1 sub-theme bit
    row_add_mask = mask_add[ti_all, jj_all]
    row_pri_idx = pri_sub[ti_all, jj_all]
    m_has_add = m_win & (row_add_mask != 0)

    if use_sub and m_has_add.any():
        sub_mask_eff = sub_mask_orig | mask_add
        tctx_new = {**tctx_base, "sub_mask": sub_mask_eff}
        proj_new = project_t2_atoms_to_df(df, tctx_new)

        # Update fine_sub_buw in w4a
        sub_rk20_new = _compute_sub_rk20_from_mask(px, sub_mask_eff, KS)
        r_sub_new = np.where(proj_new["has_sub"], sub_rk20_new[ti_all, np.maximum(proj_new["b_idx"], 0)], 0.5).astype(np.float32)
        r_th_rk20 = w4a_new["r_th_rk20"]
        has_th = (w4a_new["r_th_rk20"] != 0.5) | (w4a_new["r_th_r20"] != 0.0)
        has_th = static_caches["has_th"]
        has_sub = proj_new["has_sub"]
        w4a_new["r_sub_rk20"] = r_sub_new
        w4a_new["fine_sub_buw"] = np.where(
            has_sub & has_th, 0.5 * r_sub_new + 0.5 * r_th_rk20,
            np.where(has_th, r_th_rk20, r_sub_new),
        ).astype(np.float32)

        # Update Table 2 best_sub columns ONLY on rows with newly added sub bits (100% parity elsewhere)
        idx_upd = np.flatnonzero(m_has_add)
        tc_u, jc_u = ti_all[idx_upd], jj_all[idx_upd]
        bits = np.uint64(1) << np.arange(KS, dtype=np.uint64)
        sub_nc = np.nan_to_num(tctx_base["sub"]["n_const"], nan=0.0)
        sub_t4 = np.nan_to_num(tctx_base["sub"]["t4_reflex"], nan=50.0)
        sub_t2 = np.nan_to_num(tctx_base["sub"]["t2_money"], nan=50.0)
        # Use raw t2_sp2 / t2_ext / t2_brk from static_caches["sub_raw"]!
        sr = static_caches["sub_raw"]
        mem = (sub_mask_eff[tc_u, jc_u, None] & bits[None, :]) != 0
        m_big = mem & (sub_nc[tc_u] >= 5.0)
        mem_eff = np.where(m_big.any(axis=1)[:, None], m_big, mem)
        hs = mem_eff.any(axis=1)
        bi = np.argmax(np.where(mem_eff, sub_t4[tc_u] + 1e-4 * sub_t2[tc_u], -1e9), axis=1)

        sw2_t4_arr = df["t2_sw2_t4"].to_numpy(np.float32)[idx_upd]
        sw2_sp2_arr = df["t2_sw2_sp2"].to_numpy(np.float32)[idx_upd]
        sw2_brk_arr = df["t2_sw2_brk"].to_numpy(np.float32)[idx_upd]

        t4_v = np.where(hs, sub_t4[tc_u, bi], sw2_t4_arr)
        dual_t4_arr = df["t2_dual_t4"].to_numpy(np.float32).copy()
        dual_t4_arr[idx_upd] = np.maximum(t4_v, sw2_t4_arr)
        df["t2_dual_t4"] = dual_t4_arr

        sp2_arr = df["t2_bsub_sp2"].to_numpy(np.float32).copy()
        sp2_arr[idx_upd] = np.where(hs, sr["sp2"][tc_u, bi], sw2_sp2_arr)
        df["t2_bsub_sp2"] = sp2_arr

        ext_arr = df["t2_bsub_ext_zt_sh"].to_numpy(np.float32).copy()
        ext_arr[idx_upd] = np.where(hs, sr["ext_zt"][tc_u, bi], ext_arr[idx_upd])
        df["t2_bsub_ext_zt_sh"] = ext_arr

        brk_arr = df["t2_any_brk"].to_numpy(np.float32).copy()
        sub_brk_mat = sr["brk"] > 0.5
        brk_arr[idx_upd] = np.where(hs, (mem_eff & sub_brk_mat[tc_u]).any(axis=1), sw2_brk_arr > 0.5).astype(np.float32)
        df["t2_any_brk"] = brk_arr

        # Update best_sub_id on w8 rows
        m_w8 = w8_aux["m_w8"]
        idx_w8 = np.flatnonzero(m_w8)
        w8_pos_of_row = np.full(len(df), -1, dtype=np.int32)
        w8_pos_of_row[idx_w8] = np.arange(len(idx_w8), dtype=np.int32)
        for u_pos, r_idx in enumerate(idx_upd):
            wp = w8_pos_of_row[r_idx]
            if wp >= 0 and hs[u_pos]:
                best_sub_w8[wp] = sub_ids_list[int(bi[u_pos])]

        # Update ctx44 / rf / def_rk (A1c tier)
        ctx44_new = _rebuild_ctx44_with_sub_mask(px, b0["ctx44"], sub_mask_eff, cutoff)
        rf_new = extract_row_0925_feats(df, ctx44_new)
        def_rk_new = compute_best_comp_rk(ctx44_new, rf_new)

    if use_us or use_pol:
        m_w8 = w8_aux["m_w8"]
        idx_w8 = np.flatnonzero(m_w8)
        w8_win = m_win[idx_w8] & (row_add_mask[idx_w8] != 0)
        ti_w8 = ti_all[idx_w8]
        ds_w8 = ds_all[idx_w8]
        c6_w8 = df["code6"].astype(str).str.zfill(6).to_numpy()[idx_w8]
        sw2_w8 = df["sw2"].astype(str).to_numpy()[idx_w8]
        zt_pl = w8_aux["zt_pl"]
        kpl_w8 = w8_aux["kpl_best_plate"]

        if use_us:
            us_ctx = static_caches["us_ctx"]
            new_cids = df["us_cid"].to_numpy(np.float32).copy()
            r1_all = df["us_chain_r1"].to_numpy(np.float32).copy()
            ex20_all = df["us_chain_ex20"].to_numpy(np.float32).copy()
            sc20_all = df["us_scissor_20d"].to_numpy(np.float32).copy()
            sc60_all = df["us_scissor_60d"].to_numpy(np.float32).copy()
            r20_arr = df["ret_20d"].fillna(0.0).to_numpy(np.float32)
            r60_arr = df["ret_60d"].fillna(0.0).to_numpy(np.float32)

            for wp in np.flatnonzero(w8_win):
                ri = int(idx_w8[wp])
                zpri_i = int(row_pri_idx[ri])
                zpri_s = sub_ids_list[zpri_i] if zpri_i >= 0 else ""
                extra_txt = f"{kpl_w8[wp]} {zt_pl.get((ds_w8[wp], c6_w8[wp]), '')}"
                cid_n = ztl.map_us_cid_with_zsxq(
                    sw2_w8[wp], str(best_sub_w8[wp]), extra_txt,
                    zsxq_primary_sub=zpri_s, base_map_fn=ulib.map_v1,
                )
                if cid_n != int(new_cids[ri]):
                    new_cids[ri] = float(cid_n)
                    tv = int(ti_all[ri])
                    if cid_n >= 0:
                        ur1 = float(np.nan_to_num(us_ctx["r1"][tv, cid_n], nan=0.0))
                        ur20 = float(np.nan_to_num(us_ctx["r20"][tv, cid_n], nan=0.0))
                        ur60 = float(np.nan_to_num(us_ctx["r60"][tv, cid_n], nan=0.0))
                        uex20 = float(np.nan_to_num(us_ctx["ex20"][tv, cid_n], nan=0.0))
                        r1_all[ri] = ur1
                        ex20_all[ri] = uex20
                        sc20_all[ri] = ur20 - float(r20_arr[ri])
                        sc60_all[ri] = ur60 - float(r60_arr[ri])
                    else:
                        r1_all[ri] = ex20_all[ri] = sc20_all[ri] = sc60_all[ri] = 0.0

            df["us_cid"] = new_cids
            df["us_chain_r1"] = r1_all
            df["us_chain_ex20"] = ex20_all
            df["us_scissor_20d"] = sc20_all
            df["us_scissor_60d"] = sc60_all

        if use_pol:
            pol_ctx = static_caches["pol_ctx"]
            pol_all = df["pol_dom_5d"].to_numpy(np.float32).copy()
            for wp in np.flatnonzero(w8_win):
                ri = int(idx_w8[wp])
                tv = int(ti_all[ri])
                am = int(row_add_mask[ri])
                z_subs = [sub_ids_list[s] for s in range(KS) if (am >> s) & 1]
                extra_txt = f"{kpl_w8[wp]} {zt_pl.get((ds_w8[wp], c6_w8[wp]), '')}"
                doms = ztl.classify_domains_with_zsxq(sw2_w8[wp], str(best_sub_w8[wp]), extra_txt, z_subs)
                spec_d = [d for d in doms if d != "BROAD_TECH"]
                pol_all[ri] = max((float(pol_ctx["dom_5d"][d][tv]) for d in spec_d), default=0.0)
            df["pol_dom_5d"] = pol_all

    # Rescore B1 / L4.1 features using updated df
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
