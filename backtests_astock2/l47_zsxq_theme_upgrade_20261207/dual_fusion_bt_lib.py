#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""dual_fusion_bt_lib.py — Strictly PIT Dual-Source (Orig Shenwan/MAINOP + ZSXQ Family) Weighted Fusion for L4.7."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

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
import dominant_concept_bt_lib as dlib  # noqa: E402
import zsxq_theme_lib as ztl  # noqa: E402
import zsxq_theme_bt_lib as zbt  # noqa: E402
from l43_common import B1_SPEC, compute_daily_max_nonclx_sc, compute_row_sw2_flags, prepare_l41_extras, score_l41_scheme  # noqa: E402
from l44_common import _row_pct_rank  # noqa: E402
from l45_common import extract_row_greeks_aligned  # noqa: E402
from l46_w1_common import build_row_maps  # noqa: E402
from w10_common_scorers import prepare_w10_features  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True


def compute_zsxq_plan_with_lead(
    cal: np.ndarray,
    codes: np.ndarray,
    cutoff: str,
    mode: str,
    min_share: float = 0.50,
    min_lead_share: float = 0.0,
    clean_existing_mat: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute base family replacement plan plus Top-1 share matrix and optional lead_pos_share floor."""
    plan = dlib.compute_zsxq_replacement_plan(
        cal, codes, cutoff, use_family=True, mode=mode, min_share=min_share,
        clean_existing_mat=clean_existing_mat, lead_weighted=False,
    )
    T, N = len(cal), len(codes)
    rep_sh1 = np.zeros((T, N), dtype=np.float32)
    plan["rep_sh1"] = rep_sh1
    if cutoff < dlib.ZSXQ_LO:
        return plan

    ev = pd.read_parquet(dlib.FAM_EV_PQ)
    ev = ev[ev["activation_date"].astype(str) <= cutoff].copy()
    ev["ti"] = np.searchsorted(cal, ev["activation_date"].astype(str).to_numpy(), side="left").astype(np.int32)
    c2j = {str(c).zfill(6): j for j, c in enumerate(codes)}
    ev["j"] = ev["code6"].astype(str).str.zfill(6).map(c2j).fillna(-1).to_numpy(np.int32)
    ev = ev[(ev["ti"] < T) & (ev["j"] >= 0)].sort_values(["j", "ti", "theme_idx"], kind="mergesort")
    ti_lo = int(np.searchsorted(cal, dlib.ZSXQ_LO, side="left"))
    ok_lead = np.ones((T, N), dtype=bool) if min_lead_share <= 0.0 else np.zeros((T, N), dtype=bool)

    for j, g in ev.groupby("j", sort=False):
        st_l: dict[int, tuple[int, int, int]] = {}
        ti_gs = list(g.groupby("ti", sort=False))
        for ig, (ti_s, tg) in enumerate(ti_gs):
            ti_e = int(ti_gs[ig + 1][0]) if ig + 1 < len(ti_gs) else T
            for r in tg.itertuples(index=False):
                st_l[int(r.theme_idx)] = (int(r.cum_cnt), int(r.cum_pos0_cnt), int(r.cum_stock_posts))
            if ti_e <= ti_lo:
                continue
            s_lo = max(int(ti_s), ti_lo)
            top1_id = int(plan["rep_ids"][s_lo, int(j), 0])
            if top1_id >= 0 and top1_id in st_l:
                cnt, p0, stk = st_l[top1_id]
                rep_sh1[s_lo:ti_e, int(j)] = float(cnt / max(stk, 1))
                if min_lead_share > 0.0 and (p0 / max(cnt, 1) >= min_lead_share):
                    ok_lead[s_lo:ti_e, int(j)] = True
    if min_lead_share > 0.0:
        plan["rep_flag"] = plan["rep_flag"] & ok_lead
        plan["rep_mask"] = np.where(plan["rep_flag"], plan["rep_mask"], np.uint64(0))
    return plan


def precompute_zsxq_feature_bundle(
    base_v1_ctx: dict[str, Any],
    caches: dict[str, Any],
    plan: dict[str, Any],
) -> dict[str, Any]:
    """Precompute ZSXQ-side (S_zsxq) feature vectors for all replaced rows in window."""
    b0 = base_v1_ctx["b"]
    px, df = b0["px"], b0["df"]
    T = int(px["T"])
    fam_info = caches["fam"]
    K_TH = fam_info["KF"]
    ti_all = df["sig_ti"].to_numpy(np.int32)
    jj_all = df["j"].to_numpy(np.int32)
    ds_all = df["date"].astype(str).to_numpy()

    row_rep = (ds_all >= dlib.ZSXQ_LO) & plan["rep_flag"][ti_all, jj_all]
    idx_u = np.flatnonzero(row_rep)
    if len(idx_u) == 0:
        return {"idx_u": idx_u, "plan": plan}

    eff_mask = np.where(plan["rep_flag"], plan["rep_mask"], fam_info["fam_mask_orig"])
    rk20_mat = zbt._compute_sub_rk20_from_mask(px, eff_mask, K_TH)

    ht, st, ao, pac, bid = px["ht"], px["is_st"], px["ao"], px["pac"], px["board_id"]
    valid = ht & (~st) & np.isfinite(ao) & (ao > 0) & np.isfinite(pac) & (pac > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(valid, ao / pac - 1.0, 0.0).astype(np.float64)
    op_zt = valid & np.where((bid >= 2)[None, :], op_ret >= 0.195, op_ret >= 0.096)
    th_open_mean = np.zeros((T, K_TH), dtype=np.float32)
    th_open_zt = np.zeros((T, K_TH), dtype=np.float32)
    for s in range(K_TH):
        mem = (eff_mask[:-1] & (np.uint64(1) << np.uint64(s))) != 0
        ms = valid[1:] & mem
        cs = ms.sum(axis=1)
        th_open_mean[1:, s] = np.where(cs >= 3, np.where(ms, op_ret[1:], 0.0).sum(axis=1) / np.maximum(cs, 1), 0.0)
        th_open_zt[1:, s] = (ms & op_zt[1:]).sum(axis=1)

    th_t4 = fam_info["t4"]
    th_t4_prev = np.zeros((T, K_TH), dtype=np.float32)
    th_t4_prev[1:] = th_t4[:-1]
    th_comp_rk = _row_pct_rank(0.40 * _row_pct_rank(th_open_mean) + 0.30 * _row_pct_rank(th_open_zt) + 0.30 * _row_pct_rank(th_t4_prev))

    tc, jc = ti_all[idx_u], jj_all[idx_u]
    ent_tc = np.minimum(tc + 1, T - 1)
    sw2_ctx44 = b0["ctx44"]
    sw2_rk_mat = _row_pct_rank(0.40 * sw2_ctx44["sw2_op_rk"] + 0.30 * sw2_ctx44["sw2_zt_rk"] + 0.30 * sw2_ctx44["sw2_t4_rk"])
    r_sw2_u = np.where(b0["rf"]["vk"][idx_u], sw2_rk_mat[ent_tc, b0["rf"]["sk_c"][idx_u]], 0.0)

    ids_safe = np.maximum(plan["rep_ids"][tc, jc], 0)
    wts_u = plan["rep_wts"][tc, jc]
    w_rk20 = (wts_u * rk20_mat[tc[:, None], ids_safe]).sum(axis=1)
    w_t4 = (wts_u * th_t4[tc[:, None], ids_safe]).sum(axis=1)
    w_sp2 = (wts_u * fam_info["sp2"][tc[:, None], ids_safe]).sum(axis=1)
    w_ext = (wts_u * fam_info["ext_zt"][tc[:, None], ids_safe]).sum(axis=1)
    w_comp = (wts_u * th_comp_rk[ent_tc[:, None], ids_safe]).sum(axis=1)
    th_brk = fam_info["brk"] > 0.5
    z_brk_top1 = th_brk[tc, ids_safe[:, 0]].astype(np.float32)

    has_th_u = caches["has_th"][idx_u]
    r_th_u = base_v1_ctx["w4a"]["r_th_rk20"][idx_u]
    sw2_t4_u = df["t2_sw2_t4"].to_numpy(np.float32)[idx_u]
    orig_has_sub = (caches["tctx"]["sub_mask"][tc, jc] != 0)
    clean_u = caches["clean_existing"][tc, jc]
    sh1_u = plan["rep_sh1"][tc, jc]

    return {
        "idx_u": idx_u,
        "plan": plan,
        "orig_has_sub": orig_has_sub,
        "clean_u": clean_u,
        "sh1_u": sh1_u,
        "z_fine": np.where(has_th_u, 0.5 * w_rk20 + 0.5 * r_th_u, w_rk20).astype(np.float32),
        "z_dual_t4": np.maximum(w_t4, sw2_t4_u).astype(np.float32),
        "z_sp2": w_sp2.astype(np.float32),
        "z_ext": w_ext.astype(np.float32),
        "z_def_rk": np.maximum(r_sw2_u, w_comp).astype(np.float32),
        "z_brk_dom": z_brk_top1,
    }


def build_dual_fusion_ctx(
    base_v1_ctx: dict[str, Any],
    base_v1_pctx: dict[str, Any],
    base_v1_zf: dict[str, Any],
    w8_aux: dict[str, Any],
    caches: dict[str, Any],
    zbundle: dict[str, Any],
    w_zsxq_mode: float | str,
    brk_mode: str = "orig",
    use_us_remap: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Apply dual-source weighted blend (w_orig * S_orig + w_zsxq * S_zsxq) cleanly to L4.7."""
    idx_u = zbundle["idx_u"]
    if len(idx_u) == 0:
        return base_v1_ctx, base_v1_pctx, base_v1_zf

    b0 = base_v1_ctx["b"]
    px = b0["px"]
    df = b0["df"].copy()
    w4a_new = dict(base_v1_ctx["w4a"])
    w45_new = dict(base_v1_ctx["w45"])
    ti_all = df["sig_ti"].to_numpy(np.int32)
    jj_all = df["j"].to_numpy(np.int32)

    orig_has_sub = zbundle["orig_has_sub"]
    if w_zsxq_mode == "tiered":
        clean_u = zbundle["clean_u"]
        sh1_u = zbundle["sh1_u"]
        w_z = np.where(clean_u, 0.35, np.where(sh1_u >= 0.60, np.where(orig_has_sub, 0.75, 1.0), 0.0)).astype(np.float32)
    else:
        wz = float(w_zsxq_mode)
        w_z = np.where(orig_has_sub, wz, 1.0).astype(np.float32)
    w_o = (1.0 - w_z).astype(np.float32)

    fine_arr = w4a_new["fine_sub_buw"].copy()
    dual_t4_arr = df["t2_dual_t4"].to_numpy(np.float32).copy()
    sp2_arr = df["t2_bsub_sp2"].to_numpy(np.float32).copy()
    ext_arr = df["t2_bsub_ext_zt_sh"].to_numpy(np.float32).copy()
    brk_arr = df["t2_any_brk"].to_numpy(np.float32).copy()
    def_rk_arr = b0["def_rk"].copy()

    fine_arr[idx_u] = (w_o * fine_arr[idx_u] + w_z * zbundle["z_fine"]).astype(np.float32)
    dual_t4_arr[idx_u] = (w_o * dual_t4_arr[idx_u] + w_z * zbundle["z_dual_t4"]).astype(np.float32)
    sp2_arr[idx_u] = (w_o * sp2_arr[idx_u] + w_z * zbundle["z_sp2"]).astype(np.float32)
    ext_arr[idx_u] = (w_o * ext_arr[idx_u] + w_z * zbundle["z_ext"]).astype(np.float32)
    def_rk_arr[idx_u] = (w_o * def_rk_arr[idx_u] + w_z * zbundle["z_def_rk"]).astype(np.float32)

    if brk_mode == "dom":
        brk_arr[idx_u] = np.where(w_z > 0.0, zbundle["z_brk_dom"], brk_arr[idx_u]).astype(np.float32)
    elif brk_mode == "orig":
        brk_arr[idx_u] = np.where((w_z > 0.0) & (~orig_has_sub), zbundle["z_brk_dom"], brk_arr[idx_u]).astype(np.float32)
    else:
        raise ValueError(brk_mode)

    w4a_new["fine_sub_buw"] = fine_arr
    df["t2_dual_t4"] = dual_t4_arr
    df["t2_bsub_sp2"] = sp2_arr
    df["t2_bsub_ext_zt_sh"] = ext_arr
    df["t2_any_brk"] = brk_arr

    if use_us_remap:
        plan = zbundle["plan"]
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
        ds_all = df["date"].astype(str).to_numpy()
        c6_all = df["code6"].astype(str).str.zfill(6).to_numpy()
        kpl_w8 = w8_aux["kpl_best_plate"]
        zt_pl = w8_aux["zt_pl"]
        w8_pos = {int(ri): wp for wp, ri in enumerate(idx_w8)}
        for pos_u, ri in enumerate(idx_u):
            if w_z[pos_u] <= 0.0 or int(ri) not in w8_pos:
                continue
            wp = w8_pos[int(ri)]
            top1_i = int(plan["rep_ids"][ti_all[ri], jj_all[ri], 0])
            top1_id = ztl.FAM_IDS[top1_i]
            anc_sub = ztl.FAM_TO_ANCHOR.get(top1_id, top1_id)
            extra_txt = f"{kpl_w8[wp]} {zt_pl.get((ds_all[ri], c6_all[ri]), '')}"
            cid_n = ztl.map_us_cid_with_zsxq(sw2_arr[ri], anc_sub, extra_txt, zsxq_primary_sub=anc_sub, base_map_fn=ulib.map_v1)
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
        "max_sc": max_sc, "greeks": greeks, "def_rk": def_rk_arr,
    }
    w45_new["t4"] = pd.to_numeric(df["t2_dual_t4"], errors="coerce").fillna(40.0).to_numpy(np.float32)
    rmaps = build_row_maps(b_new, sc0 >= 75.0)
    row_lookup = {(int(ti_all[i]), int(jj_all[i])): i for i in np.flatnonzero(sc0 >= 50.0)}
    pctx_new = {**base_v1_pctx, "row_lookup": row_lookup}
    return {"b": b_new, "w2": base_v1_ctx["w2"], "w4a": w4a_new, "w45": w45_new, "rmaps": rmaps}, pctx_new, base_v1_zf
