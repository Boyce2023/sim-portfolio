#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_r1_to_r4_arch_explore.py — R1..R4 Zero-Shell Architecture Exploration (IS + VAL_EX924 ONLY, Zero VAULT).

Explores 3 Pure Zero-Shell Architectures (plus 4-way atomic competition):
  1. A1_1Core (Single Unified Continuous Atomic Scorer + catalyst-matched hold)
  2. A2_2Core (Exogenous EXO [POL+US] vs Endogenous ENDO [WAVE+IGN20])
  3. A3_3Core (EXO + WAVE [SG+PB] + IGN20 [20cm Cold-Start/Beacon])
Runs 4 rounds:
  R1: IS-quantile baseline + 6-bin monotonicity check
  R2: Orthogonal weight & hold-horizon salvage (w_exo/w_wave/w_ign/w_inst/is20_w)
  R3: Dynamic exit physics sweep (FIXED vs ZT_EXT3 vs ZT3_MA5HARV vs ZT3_FATTRAIL vs ZT3_DEAD6)
  R4: IS-only cross-core calibration, idle-only arbitration & open-gap hygiene sweep
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from _w8_atomic_scorers import compute_pure_atomic_components, load_atomic_feat_df
from _w8_build_px_hub import load_px_hub
from w8_common import (
    CACHE_DIR, CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO,
    compute_6bin_mono, rss_mb, slice_d15_metrics,
)
from w8_sim_engine import build_atomic_queue, run_w8_sim

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def _eval_iv(px: dict[str, Any], queues: dict[str, dict[int, list[dict[str, Any]]]],
             active_cores: tuple[str, ...], thrs: dict[str, float],
             arb_mode: str = "U_SCORE", prio_order: tuple[str, ...] = ("EXO", "IGN", "WAVE"),
             idle_only_cores: tuple[str, ...] = (), exit_cfg: dict[str, Any] | None = None,
             max_gap_pct: float | None = None, min_gap_pct: float | None = None) -> dict[str, Any]:
    r_inc = run_w8_sim(
        px, queues, active_cores, IS_LO, VAL_HI, rt_bps=30.0, thrs=thrs,
        arb_mode=arb_mode, prio_order=prio_order, idle_only_cores=idle_only_cores,
        exit_cfg=exit_cfg, exclude_924=False, max_gap_pct=max_gap_pct, min_gap_pct=min_gap_pct,
    )
    r_ex = run_w8_sim(
        px, queues, active_cores, IS_LO, VAL_HI, rt_bps=30.0, thrs=thrs,
        arb_mode=arb_mode, prio_order=prio_order, idle_only_cores=idle_only_cores,
        exit_cfg=exit_cfg, exclude_924=True, max_gap_pct=max_gap_pct, min_gap_pct=min_gap_pct,
    )
    m_is = slice_d15_metrics(r_inc, IS_LO, IS_HI, exclude_924=False)
    m_vl = slice_d15_metrics(r_ex, VAL_LO, VAL_HI, exclude_924=True)
    m_iv = slice_d15_metrics(r_ex, IS_LO, VAL_HI, exclude_924=True)
    yrs = {y: slice_d15_metrics(r_ex, f"{y}-01-01", f"{y}-12-31", exclude_924=True)["mult"] for y in ("2021", "2022", "2023", "2024")}
    yrs["2025H1"] = slice_d15_metrics(r_ex, "2025-01-01", "2025-06-30", exclude_924=True)["mult"]
    tr = r_ex["trades"]
    cores_n = tr["strat"].value_counts().to_dict() if not tr.empty else {}
    return {
        "is_mult": m_is["mult"], "is_ex3": m_is["ex3_mult"], "is_mdd": m_is["mdd_pct"], "is_n": m_is["n"], "is_wr": m_is["wr_pct"],
        "val_ex924_mult": m_vl["mult"], "val_ex3": m_vl["ex3_mult"], "val_mdd": m_vl["mdd_pct"], "val_n": m_vl["n"], "val_wr": m_vl["wr_pct"],
        "iv_ex924_mult": m_iv["mult"], "iv_ex3": m_iv["ex3_mult"], "iv_ex5": m_iv["ex5_mult"], "iv_mdd": m_iv["mdd_pct"],
        "iv_calmar": m_iv["calmar"], "iv_n": m_iv["n"], "iv_wr": m_iv["wr_pct"], "iv_pnl_r": m_iv["pnl_ratio"], "iv_util": m_iv["util_pct"],
        "yrs": yrs, "cores_n": cores_n,
    }


def _mono_check(df: pd.DataFrame, scores: np.ndarray, fwd_ret: np.ndarray, label: str) -> dict[str, Any]:
    ds = df["date"].astype(str).to_numpy()
    ok = (scores > -1e8) & np.isfinite(fwd_ret)
    m_is = ok & (ds >= IS_LO) & (ds <= IS_HI)
    m_vl = ok & (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    sc_i = scores[m_is]
    if len(sc_i) < 30:
        return {"label": label, "is_sp": 0.0, "val_sp": 0.0}
    lo_q, hi_q = np.quantile(sc_i, 0.05), np.quantile(sc_i, 0.98)
    span = max(hi_q - lo_q, 1e-6)
    norm_s = np.clip(45.0 + (scores - lo_q) / span * 52.0, 0.0, 120.0)
    mi = compute_6bin_mono(norm_s[m_is], fwd_ret[m_is])
    mv = compute_6bin_mono(norm_s[m_vl], fwd_ret[m_vl])
    return {
        "label": label, "is_sp": mi["spearman"], "is_row_sp": mi["row_spearman"],
        "val_sp": mv["spearman"], "val_row_sp": mv["row_spearman"],
        "is_bins": {k: v["mean_pct"] for k, v in mi["bins"].items()},
        "val_bins": {k: v["mean_pct"] for k, v in mv["bins"].items()},
    }


def _build_queues(df_keys: pd.DataFrame, px: dict[str, Any], comp: dict[str, np.ndarray],
                  thrs_min: dict[str, float], u_scales: dict[str, tuple[float, float]] | None = None) -> dict[str, dict[int, list[dict[str, Any]]]]:
    us = u_scales or {}
    df_w = df_keys.copy()
    specs = [
        ("1CORE", "sc_1core", "hold_1core"),
        ("EXO", "sc_exo", "hold_exo"),
        ("ENDO", "sc_endo", "hold_endo"),
        ("WAVE", "sc_wave", None),
        ("IGN", "sc_ign", None),
        ("POL", "sc_pol", None),
        ("US", "sc_us", None),
        ("SG", "sc_sg", None),
        ("PB", "sc_pb", None),
    ]
    def_holds = {"WAVE": 10, "IGN": 5, "POL": 15, "US": 20, "SG": 10, "PB": 10}
    q: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for cname, sc_k, h_k in specs:
        sc = comp[sc_k].astype(np.float32)
        a, b = us.get(cname, (1.0, 0.0))
        df_w["_sc"] = sc
        df_w["_usc"] = np.where(sc > -1e8, a * sc + b, -1e9).astype(np.float32)
        df_w["_h"] = comp[h_k] if h_k else np.int16(def_holds[cname])
        qd = build_atomic_queue(df_w, px, "_sc", thrs_min[cname], core_col=None, hold_col="_h", u_score_col="_usc", end_cutoff=VAL_HI, top_k=4)
        for items in qd.values():
            for it in items:
                it["core"] = cname
        q[cname] = qd
    del df_w
    gc.collect()
    return q


def _qv(v_all: np.ndarray, m_is: np.ndarray, p: float, fallback: float = 80.0) -> float:
    v = v_all[m_is]
    v = v[v > -1e8]
    return round(float(np.quantile(v, p)), 1) if len(v) else fallback


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2025-06-30")
    df = load_atomic_feat_df("iv", include_str=False)
    fwd = pd.read_parquet(CACHE_DIR / "w8_fwd_iv.parquet", columns=["fwd_5d", "fwd_10d", "fwd_15d", "fwd_20d"])
    assert len(df) == len(fwd)
    df_keys = df[["date", "code6", "sig_ti", "j", "ret", "t2_dual_t4", "pol_aligned_score", "t2_any_brk"]].copy()
    is20_mask = df["is_20cm"].to_numpy() == 1
    ds = df["date"].astype(str).to_numpy()
    m_is = (ds >= IS_LO) & (ds <= IS_HI)

    # R1: Baseline Components + Monotonicity
    comp_r1 = compute_pure_atomic_components(df)
    qstats = {}
    for k in ("sc_1core", "sc_exo", "sc_endo", "sc_wave", "sc_ign", "sc_pol", "sc_us", "sc_sg", "sc_pb"):
        v = comp_r1[k][m_is]; v = v[v > -1e8]
        qstats[k] = {f"q{int(q*100)}": round(float(np.quantile(v, q)), 1) for q in (0.50, 0.75, 0.85, 0.90, 0.95)} if len(v) else {}
        qstats[k]["n_is"] = int(len(v))
    print("IS Quantiles:", json.dumps(qstats, indent=2))

    mono = [
        _mono_check(df_keys, comp_r1["sc_1core"], fwd["fwd_10d"].to_numpy(float), "A1_1Core(10d)"),
        _mono_check(df_keys, comp_r1["sc_exo"], fwd["fwd_15d"].to_numpy(float), "EXO(15d)"),
        _mono_check(df_keys, comp_r1["sc_wave"], fwd["fwd_10d"].to_numpy(float), "WAVE(10d)"),
        _mono_check(df_keys, comp_r1["sc_ign"], fwd["fwd_5d"].to_numpy(float), "IGN20(5d)"),
    ]
    for m in mono:
        print(f"Mono {m['label']:15s}: IS_sp={m['is_sp']:+.3f} VAL_sp={m['val_sp']:+.3f} | IS={m['is_bins']} | VAL={m['val_bins']}")
    del fwd
    gc.collect()

    def build_tmap(comp: dict[str, np.ndarray], p_wv: float, p_ig: float, p_ex: float) -> dict[str, float]:
        return {
            "1CORE": _qv(comp["sc_1core"], m_is, p_wv),
            "EXO": _qv(comp["sc_exo"], m_is, p_ex),
            "ENDO": _qv(comp["sc_endo"], m_is, p_wv),
            "WAVE": _qv(comp["sc_wave"], m_is, p_wv),
            "IGN": _qv(comp["sc_ign"], m_is, p_ig),
            "POL": _qv(comp["sc_pol"], m_is, 0.85),
            "US": _qv(comp["sc_us"], m_is, 0.45),
            "SG": _qv(comp["sc_sg"], m_is, 0.88),
            "PB": _qv(comp["sc_pb"], m_is, 0.93),
        }

    tmin_r1 = build_tmap(comp_r1, 0.86, 0.72, 0.80)
    q_r1 = _build_queues(df_keys, px, comp_r1, tmin_r1)
    del comp_r1
    gc.collect()

    results: list[dict[str, Any]] = []
    # R1: Baseline sweep across smooth quantile levels (FIXED hold + ZT_EXT3)
    for tag, t_off in [("lo", -3.0), ("mid", 0.0), ("hi", +3.0)]:
        tm = {k: round(v + t_off, 1) for k, v in tmin_r1.items()}
        for nm, cores, io in [
            (f"R1_A1_1Core_{tag}", ("1CORE",), ()),
            (f"R1_A2_2Core_{tag}", ("EXO", "ENDO"), ()),
            (f"R1_A3_3Core_{tag}", ("EXO", "WAVE", "IGN"), ()),
            (f"R1_A3_3CoreSG_{tag}", ("EXO", "SG", "IGN"), ()),
            (f"R1_A3_3CoreIdle_{tag}", ("EXO", "SG", "IGN"), ("IGN",)),
            (f"R1_A4_5Core_{tag}", ("POL", "US", "SG", "PB", "IGN"), ("IGN",)),
        ]:
            m = _eval_iv(px, q_r1, cores, tm, idle_only_cores=io, exit_cfg={"zt_ext_max": 3})
            m.update({"round": "R1", "name": nm, "thrs": {c: tm[c] for c in cores}})
            results.append(m)
    del q_r1
    gc.collect()

    # R2: Atomic Weight & Hold Salvage Variants
    r2_cfgs = [
        ("R2_Base", {}),
        ("R2_IgnWaveBoost", {"w_wave": 1.15, "w_ign": 1.20, "w_inst": 1.20, "sg_off": -4.0, "ign_off": 70.0}),
        ("R2_ExoWave", {"w_exo": 1.15, "w_wave": 1.10, "pol_off": 18.0, "us_off": 8.0, "h_ign": 6, "h_wave": 10}),
        ("R2_ShortWave8", {"w_wave": 1.10, "w_ign": 1.15, "h_wave": 8, "h_ign": 5, "h_pol": 15, "h_us": 15}),
        ("R2_20cmHeavy", {"is20_w": 1.25, "w_ign": 1.15, "ign_off": 72.0}),
    ]
    for cfg_nm, scfg in r2_cfgs:
        comp_s = compute_pure_atomic_components(df, scfg)
        tm_s = build_tmap(comp_s, 0.88, 0.75, 0.82)
        qs = _build_queues(df_keys, px, comp_s, tm_s)
        del comp_s
        for nm, cores, io in [
            (f"{cfg_nm}_A1", ("1CORE",), ()),
            (f"{cfg_nm}_A2", ("EXO", "ENDO"), ()),
            (f"{cfg_nm}_A3_Comp", ("EXO", "WAVE", "IGN"), ()),
            (f"{cfg_nm}_A3_Idle", ("EXO", "WAVE", "IGN"), ("IGN",)),
            (f"{cfg_nm}_A4_Prio", ("POL", "US", "SG", "PB", "IGN"), ("IGN",)),
        ]:
            m = _eval_iv(px, qs, cores, tm_s, idle_only_cores=io, exit_cfg={"zt_ext_max": 3})
            m.update({"round": "R2", "name": nm, "cfg": scfg, "thrs": {c: tm_s[c] for c in cores}})
            results.append(m)
        del qs
        gc.collect()

    print("\nTop R1-R2 by IV_EX924_MULT:")
    print(pd.DataFrame(results).sort_values("iv_ex924_mult", ascending=False).head(12)[["round", "name", "is_mult", "val_ex924_mult", "iv_ex924_mult", "iv_ex3", "iv_mdd", "iv_n", "iv_wr"]].to_string(index=False))

    # R3: Dynamic Exit Sweep across best R2 cfg ("R2_IgnWaveBoost" & "R2_Base")
    best_cfg = {"w_wave": 1.15, "w_ign": 1.20, "w_inst": 1.20, "sg_off": -4.0, "ign_off": 70.0}
    comp_3 = compute_pure_atomic_components(df, best_cfg)
    tm_3 = build_tmap(comp_3, 0.88, 0.75, 0.82)
    q_3 = _build_queues(df_keys, px, comp_3, tm_3)
    del comp_3
    gc.collect()

    exits = [
        ("FIXED", {"zt_ext_max": 0}),
        ("ZT_EXT3", {"zt_ext_max": 3}),
        ("ZT3_MA5HARV14", {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.14}),
        ("ZT3_MA5HARV18", {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.18}),
        ("ZT3_FATTRAIL18", {"zt_ext_max": 3, "fat_arm": 0.18, "fat_keep": 0.75}),
        ("ZT3_FATTRAIL15", {"zt_ext_max": 3, "fat_arm": 0.15, "fat_keep": 0.72}),
        ("ZT3_DEAD6", {"zt_ext_max": 3, "dead_age": 6, "dead_max_ret": 0.01}),
    ]
    for ex_nm, ex_c in exits:
        for arch_nm, cores, io, arb in [
            ("A1", ("1CORE",), (), "U_SCORE"),
            ("A2", ("EXO", "ENDO"), (), "U_SCORE"),
            ("A3_Comp", ("EXO", "WAVE", "IGN"), (), "U_SCORE"),
            ("A3_Idle", ("EXO", "WAVE", "IGN"), ("IGN",), "U_SCORE"),
            ("A4_Prio", ("POL", "US", "SG", "PB", "IGN"), ("IGN",), "PRIORITY"),
        ]:
            m = _eval_iv(px, q_3, cores, tm_3, arb_mode=arb, prio_order=("POL", "IGN", "US", "SG", "PB"), idle_only_cores=io, exit_cfg=ex_c)
            m.update({"round": "R3", "name": f"R3_{arch_nm}_{ex_nm}", "exit": ex_nm, "thrs": {c: tm_3[c] for c in cores}})
            results.append(m)
    del q_3
    gc.collect()

    # R4: IS-Only Quantile/Expected-Return U_SCORE Alignment + Priority & Open-Gap Hygiene
    comp_4 = compute_pure_atomic_components(df, best_cfg)
    tm_4 = build_tmap(comp_4, 0.87, 0.72, 0.80)
    # Calibrate linear U_SCORE cleanly from IS percentiles [q80 -> 80, q95 -> 95] so cross-core scores align on IS rarity!
    u_cal: dict[str, tuple[float, float]] = {}
    for cn, sk in [("1CORE", "sc_1core"), ("EXO", "sc_exo"), ("ENDO", "sc_endo"), ("WAVE", "sc_wave"),
                   ("IGN", "sc_ign"), ("POL", "sc_pol"), ("US", "sc_us"), ("SG", "sc_sg"), ("PB", "sc_pb")]:
        v = comp_4[sk][m_is]; v = v[v > -1e8]
        if len(v) >= 20:
            q75, q95 = float(np.quantile(v, 0.75)), float(np.quantile(v, 0.95))
            a = 20.0 / max(q95 - q75, 1.0)
            b = 75.0 - a * q75
            u_cal[cn] = (round(a, 4), round(b, 4))
        else:
            u_cal[cn] = (1.0, 0.0)
    q_4 = _build_queues(df_keys, px, comp_4, tm_4, u_scales=u_cal)
    del comp_4
    gc.collect()

    for gap_cap, gap_min in [(None, None), (5.0, -2.2), (4.5, -2.0)]:
        for ex_nm, ex_c in [("ZT3", {"zt_ext_max": 3}), ("ZT3_FATTRAIL18", {"zt_ext_max": 3, "fat_arm": 0.18, "fat_keep": 0.75}), ("ZT3_HARV14", {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.14})]:
            for arch_nm, cores, io, arb in [
                ("A1", ("1CORE",), (), "U_SCORE"),
                ("A2_U", ("EXO", "ENDO"), (), "U_SCORE"),
                ("A3_U_Comp", ("EXO", "WAVE", "IGN"), (), "U_SCORE"),
                ("A3_SG_Comp", ("EXO", "SG", "IGN"), (), "U_SCORE"),
                ("A3_Prio_IGN", ("EXO", "SG", "IGN"), (), "PRIORITY"),
                ("A4_U_Comp", ("POL", "US", "SG", "PB", "IGN"), (), "U_SCORE"),
                ("A4_Prio", ("POL", "US", "SG", "PB", "IGN"), ("IGN",), "PRIORITY"),
            ]:
                m = _eval_iv(px, q_4, cores, tm_4, arb_mode=arb, prio_order=("POL", "IGN", "US", "SG", "PB"), idle_only_cores=io, exit_cfg=ex_c, max_gap_pct=gap_cap, min_gap_pct=gap_min)
                m.update({"round": "R4", "name": f"R4_{arch_nm}_{ex_nm}_g{gap_min}_{gap_cap}", "u_cal": u_cal, "gap": (gap_min, gap_cap)})
                results.append(m)

    out_d = {
        "qstats_is": qstats, "mono_r1": mono, "u_cal_is": u_cal,
        "results": results, "p1_ref": {"is_30": 4.7832, "val_ex924_30": 5.3918, "iv_ex924_prod": 25.79},
    }
    (CACHE_DIR / "r1_to_r4_results.json").write_text(json.dumps(out_d, indent=2, ensure_ascii=False))
    df_res = pd.DataFrame(results).sort_values("iv_ex924_mult", ascending=False)
    print(f"\n[Step 3 R1-R4 done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB] Top 18 IV_EX924:")
    print(df_res.head(18)[["round", "name", "is_mult", "val_ex924_mult", "iv_ex924_mult", "iv_ex3", "iv_mdd", "iv_calmar", "iv_n", "iv_wr"]].to_string(index=False))
    assert rss_mb() <= 1500.0, f"RSS > 1500: {rss_mb()}"


if __name__ == "__main__":
    main()
