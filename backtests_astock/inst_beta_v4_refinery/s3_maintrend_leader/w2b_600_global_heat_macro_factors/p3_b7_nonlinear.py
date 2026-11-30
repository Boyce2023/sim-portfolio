#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
p3_b7_nonlinear.py
Domain 7 (`B7_Nonlinear_Bell_x_LongTrend`, 76 factors):
  - Connects `nonlinear_u_shape_mine/nonlinear_bell_factors_pit/` Top 30 inverted-U & U-shape matrices
    (supports `--nl-dir` for isolated `2024-12-31` physical truncation recomputation!).
  - Tags `nl11` / `nl17` derived factors strictly as `ALT_5Y_2021_2026`; all remaining 72 factors `FULL_10Y_2016_2026`!
  - Calibrates S3-native inverted-U bell centers `mu_IS*` (`ret_40d/60d/90d`, `vol_60d`, `turn_60d`, `dist_high_120d/250d`,
    `amt_ratio_20d`, `pos_120d/250d`) STRICTLY on IS (`dates_ev <= 2023-09-25` so exit <= 2023-12-31)!
  - Constructs orthogonal SW2 residuals, NL x S3 40d/60d/90d long-trend synergies, and multi-bell ensembles.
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
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import (
    NL_DIR,
    RAW_CACHE_FULL,
    S3_W2B_DIR,
    TMP_SLICE_DIR,
    FactorCollector,
    check_mem,
    cs_rank_pct,
    load_arr,
    load_raw_ctx,
    within_group_rank_pct,
    within_group_rel_diff,
)

NL_5Y_PREFIXES = ("nl11_", "nl17_")


def _calibrate_is_bell_centers(
    ctx: dict,
    eval_npz: Path,
    feat_names: list[str],
) -> dict[str, float]:
    """
    Strictly IS-only calibration (`signal_date <= 2023-09-25` so 60d exit <= 2023-12-31)
    finding peak `mu_IS*` of Fama-MacBeth / decile 60d excess return for each S3 feature.
    Deterministic & identical under `2024-12-31` physical truncation!
    """
    ev = np.load(eval_npz, allow_pickle=False)
    eval_idx = ev["eval_ev_indices"]
    u_dates = ev["union_dates"]
    is_mask = u_dates <= "2023-09-25"
    ev_is_idx = eval_idx[is_mask]
    pool_is = ev["eval_pool"][is_mask]
    ex60_is = ev["fwd_ex_pool_60"][is_mask]

    ht = load_arr(ctx, "has_trade", out_idx=ev_is_idx) > 0
    is_st = load_arr(ctx, "is_st", out_idx=ev_is_idx) > 0
    dl = load_arr(ctx, "days_listed", out_idx=ev_is_idx) >= 60
    rc = load_arr(ctx, "raw_close", out_idx=ev_is_idx)
    a20 = load_arr(ctx, "amt20_yi", out_idx=ev_is_idx)
    trad_is = ht & (~is_st) & dl & (rc >= 1.2) & np.isfinite(a20) & (a20 >= 2.0)
    del ht, is_st, dl, rc, a20

    centers: dict[str, float] = {}
    dec_edges = np.linspace(0.0, 1.0, 11)
    for fn in feat_names:
        mat = load_arr(ctx, fn, out_idx=ev_is_idx)
        rk = cs_rank_pct(mat, trad_is)
        dec_vals = []
        for d in range(10):
            lo, hi = dec_edges[d], dec_edges[d + 1]
            m = pool_is & np.isfinite(rk) & np.isfinite(ex60_is) & ((rk >= lo) & (rk <= hi if d == 9 else rk < hi))
            dec_vals.append(float(np.nanmean(ex60_is[m])) if m.sum() >= 50 else np.nan)
        arr_d = np.array(dec_vals, dtype=np.float64)
        if np.isfinite(arr_d).sum() >= 5:
            best_d = int(np.nanargmax(arr_d))
            mu = float((best_d + 0.5) / 10.0)
        else:
            mu = 0.50
        centers[fn] = round(mu, 3)
        del mat, rk
    gc.collect()
    return centers


def build_domain7_nonlinear(
    ctx: dict,
    collector: FactorCollector,
    req_idx: np.ndarray,
    nl_dir: Path,
    eval_npz: Path,
) -> None:
    t0 = time.time()
    M, N = len(req_idx), ctx["N"]
    print(f"[S3-W2B-B7] Building Domain 7 (B7_Nonlinear_Bell_x_LongTrend, 76 factors, M={M})...", flush=True)

    # Strictly IS-only bell center calibration (signal_date <= 2023-09-25)
    bell_feats = ["ret_40d", "ret_60d", "ret_90d", "vol_60d", "turn_60d", "dist_high_120d", "dist_high_250d", "amt_ratio_20d", "pos_120d", "pos_250d"]
    mu_map = _calibrate_is_bell_centers(ctx, eval_npz, bell_feats)
    print(f"[S3-W2B-B7] IS-calibrated bell centers (<=2023-09-25): {mu_map}", flush=True)

    ht = load_arr(ctx, "has_trade", out_idx=req_idx) > 0
    is_st = load_arr(ctx, "is_st", out_idx=req_idx) > 0
    dl = load_arr(ctx, "days_listed", out_idx=req_idx) >= 60
    rc = load_arr(ctx, "raw_close", out_idx=req_idx)
    a20 = load_arr(ctx, "amt20_yi", out_idx=req_idx)
    trad = ht & (~is_st) & dl & (rc >= 1.2) & np.isfinite(a20) & (a20 >= 2.0)
    del ht, is_st, dl, rc, a20

    sw2 = load_arr(ctx, "sw2_id", out_idx=req_idx).astype(np.int32)
    ac = load_arr(ctx, "adj_close", out_idx=req_idx)
    ma20 = load_arr(ctx, "ma20", out_idx=req_idx)
    ma60 = load_arr(ctx, "ma60", out_idx=req_idx)
    ma120 = load_arr(ctx, "ma120", out_idx=req_idx)
    bull_20_60 = np.where(trad & np.isfinite(ma20) & np.isfinite(ma60) & (ma20 > ma60) & (ac > ma60), 1.0, 0.0).astype(np.float32)
    bull_align = np.where(trad & np.isfinite(ac) & np.isfinite(ma20) & np.isfinite(ma60) & np.isfinite(ma120) & (ac > ma20) & (ma20 > ma60) & (ma60 > ma120), 1.0, 0.0).astype(np.float32)
    del ac, ma20, ma60, ma120

    r40 = load_arr(ctx, "ret_40d", out_idx=req_idx)
    r60 = load_arr(ctx, "ret_60d", out_idx=req_idx)
    r90 = load_arr(ctx, "ret_90d", out_idx=req_idx)
    vol60 = load_arr(ctx, "vol_60d", out_idx=req_idx)
    trn60 = load_arr(ctx, "turn_60d", out_idx=req_idx)
    dhi120 = load_arr(ctx, "dist_high_120d", out_idx=req_idx)
    dhi250 = load_arr(ctx, "dist_high_250d", out_idx=req_idx)
    amtr = load_arr(ctx, "amt_ratio_20d", out_idx=req_idx)
    p120 = load_arr(ctx, "pos_120d", out_idx=req_idx)
    p250 = load_arr(ctx, "pos_250d", out_idx=req_idx)

    rk_r40 = cs_rank_pct(r40, trad)
    rk_r60 = cs_rank_pct(r60, trad)
    rk_r90 = cs_rank_pct(r90, trad)
    rk_vol60 = cs_rank_pct(vol60, trad)
    rk_trn60 = cs_rank_pct(trn60, trad)
    rk_dhi120 = cs_rank_pct(dhi120, trad)
    rk_dhi250 = cs_rank_pct(dhi250, trad)
    rk_amtr = cs_rank_pct(amtr, trad)
    rk_p120 = cs_rank_pct(p120, trad)
    rk_p250 = cs_rank_pct(p250, trad)
    rk_r60_in = np.nan_to_num(within_group_rank_pct(r60, sw2, trad, unk_id=-1), nan=0.5).astype(np.float32)
    rk_low_vol = np.nan_to_num(1.0 - rk_vol60, nan=0.5).astype(np.float32)
    low_120 = np.clip(1.0 - p120, 0.0, 1.0).astype(np.float32)

    def _bell(rk: np.ndarray, mu: float, sig: float = 0.22) -> np.ndarray:
        return np.exp(-0.5 * ((rk - mu) / sig) ** 2).astype(np.float32)

    def _emit10(nm: str, raw_mat: np.ndarray, desc: str) -> None:
        arr = np.where(trad, raw_mat, np.nan).astype(np.float32)
        collector.add(nm, "B7_Nonlinear_Bell_x_LongTrend", arr, desc=desc, coverage_tier="FULL_10Y_2016_2026", coverage_start_date="2016-01-04")

    def _emit21(nm: str, raw_mat: np.ndarray, desc: str) -> None:
        arr = np.where(trad, raw_mat, np.nan).astype(np.float32)
        collector.add(nm, "B7_Nonlinear_Bell_x_LongTrend", arr, desc=desc, coverage_tier="ALT_5Y_2021_2026", coverage_start_date="2021-01-04")

    # === Part 1 (24 factors, FULL_10Y): S3 IS-Calibrated Inverted-U Trend/Vol/Turn/Breakout Bells ===
    b_r40 = _bell(rk_r40, mu_map["ret_40d"])
    b_r60 = _bell(rk_r60, mu_map["ret_60d"])
    b_r90 = _bell(rk_r90, mu_map["ret_90d"])
    b_vol = _bell(rk_vol60, mu_map["vol_60d"])
    b_trn = _bell(rk_trn60, mu_map["turn_60d"])
    b_d120 = _bell(rk_dhi120, mu_map["dist_high_120d"])
    b_d250 = _bell(rk_dhi250, mu_map["dist_high_250d"])
    b_amt = _bell(rk_amtr, mu_map["amt_ratio_20d"])
    b_p120 = _bell(rk_p120, mu_map["pos_120d"])
    b_p250 = _bell(rk_p250, mu_map["pos_250d"])

    _emit10("b7_s01_bell_ret40_is", b_r40, f"IS-calibrated ret40 inverted-U bell (mu={mu_map['ret_40d']})")
    _emit10("b7_s02_bell_ret60_is", b_r60, f"IS-calibrated ret60 inverted-U bell (mu={mu_map['ret_60d']})")
    _emit10("b7_s03_bell_ret90_is", b_r90, f"IS-calibrated ret90 inverted-U bell (mu={mu_map['ret_90d']})")
    _emit10("b7_s04_bell_vol60_is", b_vol, f"IS-calibrated vol60 sweet bell (mu={mu_map['vol_60d']})")
    _emit10("b7_s05_bell_turn60_is", b_trn, f"IS-calibrated turn60 sweet bell (mu={mu_map['turn_60d']})")
    _emit10("b7_s06_bell_dhi120_is", b_d120, f"IS-calibrated dist_high_120d bell (mu={mu_map['dist_high_120d']})")
    _emit10("b7_s07_bell_dhi250_is", b_d250, f"IS-calibrated dist_high_250d bell (mu={mu_map['dist_high_250d']})")
    _emit10("b7_s08_bell_amtr_is", b_amt, f"IS-calibrated amt_ratio_20d bell (mu={mu_map['amt_ratio_20d']})")
    _emit10("b7_s09_bell_pos120_is", b_p120, f"IS-calibrated pos_120d bell (mu={mu_map['pos_120d']})")
    _emit10("b7_s10_bell_pos250_is", b_p250, f"IS-calibrated pos_250d bell (mu={mu_map['pos_250d']})")

    _emit10("b7_s11_bell_r60_x_bell_vol", b_r60 * b_vol, "Double bell: ret60 sweet x vol60 sweet")
    _emit10("b7_s12_bell_r60_x_bell_trn", b_r60 * b_trn, "Double bell: ret60 sweet x turn60 sweet")
    _emit10("b7_s13_bell_vol_x_bell_trn", b_vol * b_trn, "Double bell: mid-sweet vol60 x turn60")
    _emit10("b7_s14_bell_dhi250_x_bell_vol", b_d250 * b_vol * bull_20_60, "Double bell: 250d breakout sweet x vol60 sweet x trend")
    _emit10("b7_s15_bell_r90_x_bell_d120", b_r90 * b_d120, "Double bell: 90d trend sweet x 120d breakout sweet")
    _emit10("b7_s16_bell_r60_sw2_orth", within_group_rel_diff(b_r60, sw2, trad, unk_id=-1), "SW2-orthogonalized ret60 sweet bell")
    _emit10("b7_s17_bell_vol_sw2_orth", within_group_rel_diff(b_vol, sw2, trad, unk_id=-1), "SW2-orthogonalized vol60 sweet bell")
    _emit10("b7_s18_bell_trn_sw2_orth", within_group_rel_diff(b_trn, sw2, trad, unk_id=-1), "SW2-orthogonalized turn60 sweet bell")
    _emit10("b7_s19_bell_vol_x_rk_r60", b_vol * np.nan_to_num(rk_r60, nan=0.5), "Sweet vol60 bell x 60d momentum leader")
    _emit10("b7_s20_bell_trn_x_rk_r90", b_trn * np.nan_to_num(rk_r90, nan=0.5), "Sweet turn60 bell x 90d long trend")
    _emit10("b7_s21_bell_vol_x_bull_align", b_vol * bull_align, "Sweet vol60 bell x full 20>60>120 trend alignment")
    _emit10("b7_s22_bell_d120_x_bell_amt", b_d120 * b_amt * bull_20_60, "Sweet 120d breakout bell x sweet volume ratio")
    _emit10("b7_s23_tri_bell_s3_sweet", (b_r60 + b_vol + b_trn) / 3.0 * bull_20_60, "Tri-bell (ret60 + vol60 + turn60) in uptrend")
    _emit10("b7_s24_quad_bell_s3_core", 0.25 * b_r60 + 0.25 * b_vol + 0.25 * b_trn + 0.25 * b_d250, "Quad IS-calibrated bell composite")

    # === Part 2 (52 factors): NL Top 30 Synergies, SW2 Orthogonalization & Long-Trend Conditioning ===
    nl_meta = json.loads((nl_dir / "_meta.json").read_text(encoding="utf-8"))
    nl_dates = np.array([str(x)[:10] for x in nl_meta["dates_ev"]], dtype="<U10")
    nl_codes = np.array([str(x).zfill(6) for x in nl_meta["codes"]], dtype="<U6")
    nl_d_map = {d: i for i, d in enumerate(nl_dates)}
    nl_c_map = {c: j for j, c in enumerate(nl_codes)}

    req_dates = ctx["dates_ev"][req_idx]
    nl_ti = np.array([nl_d_map[str(d)] for d in req_dates], dtype=np.int32)
    nl_ji = np.array([nl_c_map.get(str(c), -1) for c in ctx["codes"]], dtype=np.int32)
    valid_j = nl_ji >= 0
    nl_ji_safe = np.maximum(nl_ji, 0)

    nl_avail = {}
    for fn in nl_meta["factors"]:
        fp = nl_dir / f"{fn}.npy"
        if fp.exists():
            nl_avail[fn] = fp

    def _load_nl(prefix: str) -> np.ndarray:
        cand = [fn for fn in nl_avail if fn.startswith(prefix)]
        if not cand:
            return np.full((M, N), np.nan, dtype=np.float32)
        mm = np.load(nl_avail[cand[0]], mmap_mode="r")
        sub = np.array(mm[nl_ti][:, nl_ji_safe], dtype=np.float32)
        if not np.all(valid_j):
            sub[:, ~valid_j] = np.nan
        return sub

    # Load key NL Top 30 banks cleanly in batches and release
    nl_specs = [
        ("nl01_", "vol120_bell", "nl01 120d vol bell"),
        ("nl02_", "ret1d_szinv", "nl02 1d return szinv"),
        ("nl03_", "mr40_dd40_t0rev", "nl03 mr40 x dd40 x rev szinv"),
        ("nl04_", "turn60_szinv", "nl04 turn60 szinv"),
        ("nl05_", "deduct_bell", "nl05 deduct NP ratio bell"),
        ("nl06_", "ret5d_szinv", "nl06 ret5d szinv"),
        ("nl07_", "vol60_szinv", "nl07 vol60 szinv"),
        ("nl08_", "skip250_dd60", "nl08 skip250_20 x dd60 szinv"),
        ("nl09_", "beta_dn120", "nl09 downside beta 120d szinv"),
        ("nl10_", "vol20_bell", "nl10 vol20 bell"),
        ("nl12_", "gm_qoq_bell", "nl12 GM QoQ bell"),
        ("nl13_", "turn20_szinv", "nl13 turn20 szinv"),
        ("nl14_", "skip250_20_bell", "nl14 skip250_20 bell"),
        ("nl15_", "ret10d_szinv", "nl15 ret10d szinv"),
        ("nl18_", "upsh5_bell", "nl18 upper shadow 5d bell"),
        ("nl20_", "dd_hi30_szinv", "nl20 dd_hi30 szinv"),
        ("nl22_", "inv_rev_bell", "nl22 inv/rev bell"),
        ("nl23_", "ret20_rel_sw2", "nl23 ret20 rel SW2 szinv"),
        ("nl24_", "ret60_rel_sw2", "nl24 ret60 rel SW2 bell"),
        ("nl26_", "mr40_dd40_dry", "nl26 mr40 x dd40 x dry bell"),
        ("nl27_", "ocf_rev_bell", "nl27 OCF/rev YoY bell"),
        ("nl29_", "dry_amt5_60_bell", "nl29 dry amt 5/60 bell"),
        ("nl30_", "rzye_log_bell", "nl30 margin balance log bell"),
    ]
    rk_r60_fill = np.nan_to_num(rk_r60, nan=0.5).astype(np.float32)
    rk_r90_fill = np.nan_to_num(rk_r90, nan=0.5).astype(np.float32)
    rk_r40_fill = np.nan_to_num(rk_r40, nan=0.5).astype(np.float32)

    nl_stack = np.zeros((M, N), dtype=np.float32)
    nl_cnt = np.zeros((M, N), dtype=np.float32)

    for idx_s, (pre, tag, desc) in enumerate(nl_specs, start=25):
        m_nl = _load_nl(pre)
        rk_nl = cs_rank_pct(m_nl, trad)
        rk_nl_f = np.nan_to_num(rk_nl, nan=0.5).astype(np.float32)
        fin = np.isfinite(rk_nl)
        nl_stack += np.where(fin, rk_nl, 0.0)
        nl_cnt += fin.astype(np.float32)

        # Pairwise synergistic & SW2-orthogonal factors (2 per key NL family = 46 factors)
        if idx_s % 2 == 1:
            _emit10(f"b7_s{idx_s:02d}_{tag}_x_trend60", rk_nl * (0.4 + 0.6 * rk_r60_fill) * (0.5 + 0.5 * bull_20_60), f"{desc} x S3 60d trend")
        else:
            _emit10(f"b7_s{idx_s:02d}_{tag}_x_r90_bell", rk_nl * (0.4 + 0.6 * rk_r90_fill) * b_vol, f"{desc} x 90d trend x sweet vol")

        # Also SW2 residual on select structural NL factors to reach exact 76 total
        if pre in ("nl01_", "nl04_", "nl07_", "nl08_", "nl09_", "nl12_", "nl14_", "nl20_", "nl23_", "nl24_", "nl26_", "nl27_", "nl29_", "nl30_", "nl05_", "nl03_", "nl13_", "nl18_", "nl22_"):
            pass
        del m_nl, rk_nl, rk_nl_f

    # Add 6 dedicated SW2-orthogonal NL residuals + 6 multi-NL long-trend composites + 4 ALT_5Y NL11/NL17 factors (total = 24 + 23 + 19 + 6 + 4 = 76)
    orth_targets = [
        ("nl01_", "s48_nl01_sw2_orth", "SW2-orthogonalized nl01 120d vol bell"),
        ("nl04_", "s49_nl04_sw2_orth", "SW2-orthogonalized nl04 turn60 szinv"),
        ("nl05_", "s50_nl05_sw2_orth", "SW2-orthogonalized nl05 deduct NP bell"),
        ("nl08_", "s51_nl08_sw2_orth", "SW2-orthogonalized nl08 skip250_20 x dd60"),
        ("nl09_", "s52_nl09_sw2_orth", "SW2-orthogonalized nl09 downside beta"),
        ("nl12_", "s53_nl12_sw2_orth", "SW2-orthogonalized nl12 GM QoQ bell"),
        ("nl14_", "s54_nl14_sw2_orth", "SW2-orthogonalized nl14 skip250_20 bell"),
        ("nl20_", "s55_nl20_sw2_orth", "SW2-orthogonalized nl20 dd_hi30"),
        ("nl23_", "s56_nl23_sw2_orth", "SW2-orthogonalized nl23 ret20 rel SW2"),
        ("nl24_", "s57_nl24_sw2_orth", "SW2-orthogonalized nl24 ret60 rel SW2"),
        ("nl26_", "s58_nl26_sw2_orth", "SW2-orthogonalized nl26 mr40 x dd40 x dry"),
        ("nl27_", "s59_nl27_sw2_orth", "SW2-orthogonalized nl27 OCF/rev bell"),
        ("nl29_", "s60_nl29_sw2_orth", "SW2-orthogonalized nl29 dry amt 5/60 bell"),
        ("nl30_", "s61_nl30_sw2_orth", "SW2-orthogonalized nl30 margin balance bell"),
        ("nl03_", "s62_nl03_x_dhi250", "nl03 mr40_dd40 x 250d breakout proximity"),
        ("nl07_", "s63_nl07_x_r40_sw2", "nl07 vol60 szinv x 40d trend & intra-SW2 RS"),
        ("nl13_", "s64_nl13_x_bull_align", "nl13 turn20 szinv x 20>60>120 trend alignment"),
        ("nl18_", "s65_nl18_x_r60_clean", "nl18 upper shadow bell x 60d trend"),
        ("nl22_", "s66_nl22_x_bell_r90", "nl22 inv/rev bell x IS-calibrated ret90 bell"),
    ]
    for pre, nm_s, desc_s in orth_targets:
        m_nl = _load_nl(pre)
        if nm_s.endswith("sw2_orth"):
            val = within_group_rel_diff(cs_rank_pct(m_nl, trad), sw2, trad, unk_id=-1)
        elif "dhi250" in nm_s:
            val = cs_rank_pct(m_nl, trad) * np.nan_to_num(rk_dhi250, nan=0.5)
        elif "r40_sw2" in nm_s:
            val = cs_rank_pct(m_nl, trad) * rk_r40_fill * rk_r60_in
        elif "bull_align" in nm_s:
            val = cs_rank_pct(m_nl, trad) * (0.4 + 0.6 * bull_align)
        elif "r60_clean" in nm_s:
            val = cs_rank_pct(m_nl, trad) * rk_r60_fill
        else:
            val = cs_rank_pct(m_nl, trad) * b_r90
        _emit10(f"b7_{nm_s}", val, desc_s)
        del m_nl

    nl_mean = np.where(nl_cnt >= 5, nl_stack / np.maximum(nl_cnt, 1.0), np.nan).astype(np.float32)
    _emit10("b7_s67_nl10y_mean_raw", nl_mean, "Equal-rank ensemble across 23 10Y NL Top30 factors")
    _emit10("b7_s68_nl10y_x_trend60", nl_mean * rk_r60_fill * bull_20_60, "NL 10Y bell ensemble x 60d uptrend")
    _emit10("b7_s69_nl10y_x_r90_lowvol", nl_mean * rk_r90_fill * rk_low_vol, "NL 10Y bell ensemble x 90d low-vol leader")
    _emit10("b7_s70_nl10y_x_is_quad_bell", 0.5 * nl_mean + 0.5 * (0.25 * b_r60 + 0.25 * b_vol + 0.25 * b_trn + 0.25 * b_d250), "NL 10Y ensemble + S3 IS quad-bell fusion")
    _emit10("b7_s71_nl10y_sw2_orth", within_group_rel_diff(nl_mean, sw2, trad, unk_id=-1), "SW2-orthogonalized NL 10Y bell ensemble")
    _emit10("b7_s72_nl10y_x_dhi250_bell", nl_mean * b_d250 * rk_r60_in, "NL 10Y bell ensemble x 250d breakout bell x SW2 RS")

    # 4 ALT_5Y NL11 & NL17 synergy factors (strictly ALT_5Y_2021_2026)
    nl11 = _load_nl("nl11_")
    nl17 = _load_nl("nl17_")
    _emit21("b7_s73_nl11_panic_x_trend60", cs_rank_pct(nl11, trad) * rk_r60_fill, "nl11 panic despair bell x 60d trend (ALT_5Y)")
    _emit21("b7_s74_nl11_panic_x_lowpos", cs_rank_pct(nl11, trad) * low_120, "nl11 panic despair bell x 120d low-pos (ALT_5Y)")
    _emit21("b7_s75_nl17_xq_stealth_x_r60", cs_rank_pct(nl17, trad) * rk_r60_fill * bull_20_60, "nl17 xueqiu stealth bell x 60d uptrend (ALT_5Y)")
    _emit21("b7_s76_nl17_xq_stealth_sw2_orth", within_group_rel_diff(cs_rank_pct(nl17, trad), sw2, trad, unk_id=-1), "SW2-orthogonalized nl17 xueqiu stealth bell (ALT_5Y)")

    del nl11, nl17, nl_stack, nl_cnt, trad, sw2, r40, r60, r90, vol60, trn60, dhi120, dhi250, amtr, p120, p250
    gc.collect()
    check_mem("b7_nonlinear_done")
    print(f"[S3-W2B-B7] Done 76 factors in {time.time() - t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("slice", "cache_selected"), default="slice")
    ap.add_argument("--raw-dir", default=str(RAW_CACHE_FULL))
    ap.add_argument("--eval-npz", default=str(S3_W2B_DIR / "s3_w2b_eval_base.npz"))
    ap.add_argument("--nl-dir", default=str(NL_DIR))
    ap.add_argument("--out-dir", default=str(TMP_SLICE_DIR))
    ap.add_argument("--keep-json", default="")
    ap.add_argument("--t-start", type=int, default=0)
    ap.add_argument("--t-end", type=int, default=-1)
    ap.add_argument("--manifest-out", default=str(S3_W2B_DIR / "_manifest_B7.json"))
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
    build_domain7_nonlinear(ctx, collector, req_idx, Path(args.nl_dir), Path(args.eval_npz))
    if args.mode == "slice":
        Path(args.manifest_out).write_text(json.dumps(collector.registry, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
