#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_r5_to_r9_evolve_freeze.py — R5..R9 Evolution, 15-Cell Plateau, Ablations & R9 Freeze (IS + VAL_EX924 ONLY, Zero VAULT)."""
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

ALL_CORES = [
    ("1CORE", "sc_1core", "hold_1core", 10),
    ("EXO", "sc_exo", "hold_exo", 15),
    ("ENDO", "sc_endo", "hold_endo", 10),
    ("WAVE", "sc_wave", "hold_wave", 10),
    ("POL", "sc_pol", None, 15),
    ("US", "sc_us", None, 20),
    ("SG", "sc_sg", None, 10),
    ("PB", "sc_pb", None, 10),
    ("IGN", "sc_ign", None, 5),
]


def _qv(v_all: np.ndarray, m_is: np.ndarray, p: float, fb: float = 80.0) -> float:
    v = v_all[m_is]
    v = v[v > -1e8]
    return round(float(np.quantile(v, p)), 2) if len(v) else fb


def compute_is_ucal(comp: dict[str, np.ndarray], m_is: np.ndarray) -> dict[str, list[float]]:
    uc: dict[str, list[float]] = {}
    for cn, sk, _, _ in ALL_CORES:
        v = comp[sk][m_is]
        v = v[v > -1e8]
        if len(v) >= 20:
            q75, q95 = float(np.quantile(v, 0.75)), float(np.quantile(v, 0.95))
            a = 20.0 / max(q95 - q75, 1.0)
            b = 75.0 - a * q75
            uc[cn] = [round(a, 5), round(b, 5)]
        else:
            uc[cn] = [1.0, 0.0]
    return uc


def build_queues_from_comp(
    df_keys: pd.DataFrame, px: dict[str, Any], comp: dict[str, np.ndarray],
    thrs_min: dict[str, float], u_cal: dict[str, list[float]] | None = None,
    hold_mult: float = 1.0, end_cutoff: str = VAL_HI,
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    uc = u_cal or {}
    df_w = df_keys.copy()
    q: dict[str, dict[int, list[dict[str, Any]]]] = {}
    for cn, sc_k, h_k, def_h in ALL_CORES:
        sc = comp[sc_k].astype(np.float32)
        a, b = uc.get(cn, [1.0, 0.0])
        df_w["sc_tmp"] = sc
        df_w["usc_tmp"] = np.where(sc > -1e8, a * sc + b, -1e9).astype(np.float32)
        h_raw = comp[h_k] if h_k else np.full(len(df_w), def_h, dtype=np.int16)
        df_w["h_tmp"] = np.maximum(2, np.rint(h_raw.astype(np.float32) * hold_mult)).astype(np.int16)
        qd = build_atomic_queue(df_w, px, "sc_tmp", float(thrs_min[cn]), hold_col="h_tmp", u_score_col="usc_tmp", end_cutoff=end_cutoff, top_k=4)
        for items in qd.values():
            for it in items:
                it["core"] = cn
        q[cn] = qd
    del df_w
    gc.collect()
    return q


def eval_iv_spec(px: dict[str, Any], queues: dict[str, dict[int, list[dict[str, Any]]]], spec: dict[str, Any]) -> dict[str, Any]:
    cores = tuple(spec["active_cores"])
    thrs = spec["thrs"]
    arb = spec.get("arb_mode", "U_SCORE")
    prio = tuple(spec.get("prio_order", ["POL", "IGN", "SG", "PB", "US"]))
    io = tuple(spec.get("idle_only_cores", []))
    ex_c = spec.get("exit_cfg", {"zt_ext_max": 3})
    mg, ng = spec.get("max_gap_pct", 4.5), spec.get("min_gap_pct", -2.0)
    cd = spec.get("core_cooldowns", {})

    r_inc = run_w8_sim(px, queues, cores, IS_LO, VAL_HI, rt_bps=30.0, thrs=thrs, arb_mode=arb, prio_order=prio, idle_only_cores=io, exit_cfg=ex_c, exclude_924=False, core_cooldowns=cd, max_gap_pct=mg, min_gap_pct=ng)
    r_ex = run_w8_sim(px, queues, cores, IS_LO, VAL_HI, rt_bps=30.0, thrs=thrs, arb_mode=arb, prio_order=prio, idle_only_cores=io, exit_cfg=ex_c, exclude_924=True, core_cooldowns=cd, max_gap_pct=mg, min_gap_pct=ng)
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
        "yrs": yrs, "cores_n": cores_n, "min_iv": round(min(m_is["mult"], m_vl["mult"]), 4),
    }


def mono_audit(ds: np.ndarray, comp: dict[str, np.ndarray], fwd: pd.DataFrame) -> list[dict[str, Any]]:
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    m_vl = (ds >= VAL_LO) & (ds <= VAL_HI) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    out = []
    for lbl, sk, hc in [
        ("1CORE(10d)", "sc_1core", "fwd_10d"), ("EXO(15d)", "sc_exo", "fwd_15d"),
        ("ENDO(10d)", "sc_endo", "fwd_10d"), ("WAVE(10d)", "sc_wave", "fwd_10d"),
        ("POL(15d)", "sc_pol", "fwd_15d"), ("SG(10d)", "sc_sg", "fwd_10d"),
        ("PB(10d)", "sc_pb", "fwd_10d"), ("IGN20(5d)", "sc_ign", "fwd_5d"),
    ]:
        sc = comp[sk]; y = fwd[hc].to_numpy(float)
        ok_i = m_is & (sc > -1e8) & np.isfinite(y); ok_v = m_vl & (sc > -1e8) & np.isfinite(y)
        if ok_i.sum() < 30 or ok_v.sum() < 20:
            continue
        lo_q, hi_q = np.quantile(sc[ok_i], 0.05), np.quantile(sc[ok_i], 0.98)
        ns = np.clip(45.0 + (sc - lo_q) / max(hi_q - lo_q, 1e-6) * 52.0, 0.0, 120.0)
        mi = compute_6bin_mono(ns[ok_i], y[ok_i]); mv = compute_6bin_mono(ns[ok_v], y[ok_v])
        out.append({
            "label": lbl, "is_sp": mi["spearman"], "val_sp": mv["spearman"],
            "is_bins": {k: v["mean_pct"] for k, v in mi["bins"].items()},
            "val_bins": {k: v["mean_pct"] for k, v in mv["bins"].items()},
        })
    return out


def main() -> None:
    t0 = time.time()
    px = load_px_hub("2025-06-30")
    df = load_atomic_feat_df("iv", include_str=False)
    fwd = pd.read_parquet(CACHE_DIR / "w8_fwd_iv.parquet", columns=["fwd_5d", "fwd_10d", "fwd_15d", "fwd_20d"])
    ds = df["date"].astype(str).to_numpy()
    m_is = (ds >= IS_LO) & (ds <= IS_HI)
    df_keys = df[["date", "code6", "sig_ti", "j", "ret", "t2_dual_t4", "pol_aligned_score", "t2_any_brk"]].copy()

    # R8 Early Monotonicity Audit on upgraded pure atomic scorers
    comp_base = compute_pure_atomic_components(df, {})
    mono = mono_audit(ds, comp_base, fwd)
    del fwd
    gc.collect()
    print("=== R8 6-Bin Monotonicity (Upgraded Pure Atoms, IS + VAL_EX924) ===")
    for m in mono:
        print(f"  {m['label']:11s}: IS_sp={m['is_sp']:+.3f} VAL_sp={m['val_sp']:+.3f} | IS={m['is_bins']} | VAL={m['val_bins']}")

    # R5: Synergy, Score Offsets, Exits, and Gap Hygiene across A1/A2/A3
    r5_records: list[dict[str, Any]] = []
    scorer_cfgs = [
        ("C0_Std", {"pb_off": -8.0, "sg_off": 0.0, "ign_off": 36.0, "pol_off": -24.0, "us_off": 10.0}),
        ("C1_PBSharp", {"pb_off": -12.0, "sg_off": 0.0, "ign_off": 38.0, "pol_off": -22.0, "us_off": 6.0}),
        ("C2_20cmHeavy", {"pb_off": -10.0, "sg_off": 0.0, "ign_off": 40.0, "pol_off": -22.0, "is20_w": 1.25, "w_ign": 1.15}),
    ]
    exits = [
        ("ZT3", {"zt_ext_max": 3}),
        ("ZT3_FAT18", {"zt_ext_max": 3, "fat_arm": 0.18, "fat_keep": 0.75}),
        ("ZT3_HARV16", {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}),
        ("ZT3_FATHARV", {"zt_ext_max": 3, "fat_arm": 0.22, "fat_keep": 0.78, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06}),
        ("ZT3_DEAD7_HARV", {"zt_ext_max": 3, "ma5_harv": True, "harv_min_age": 4, "harv_pk": 0.16, "harv_dd": 0.06, "dead_age": 7, "dead_max_ret": -0.02}),
    ]
    gaps = [(None, 4.0), (-2.0, 4.5), (-2.5, 4.0), (None, 3.5)]
    q_presets = {
        "qHi": {"1CORE": 0.91, "EXO": 0.85, "ENDO": 0.91, "WAVE": 0.91, "POL": 0.82, "US": 0.85, "SG": 0.90, "PB": 0.92, "IGN": 0.80},
        "qMid": {"1CORE": 0.88, "EXO": 0.80, "ENDO": 0.88, "WAVE": 0.89, "POL": 0.76, "US": 0.80, "SG": 0.86, "PB": 0.91, "IGN": 0.74},
    }

    for sc_nm, sc_cfg in scorer_cfgs:
        comp = comp_base if sc_nm == "C0_Std" and not sc_cfg else compute_pure_atomic_components(df, sc_cfg)
        uc = compute_is_ucal(comp, m_is)
        # Build min-threshold queues at qMid - 4.0 so R6 offsets work in-place
        th_mid = {cn: _qv(comp[sk], m_is, q_presets["qMid"][cn]) for cn, sk, _, _ in ALL_CORES}
        th_min = {k: round(v - 5.0, 2) for k, v in th_mid.items()}
        qs = build_queues_from_comp(df_keys, px, comp, th_min, u_cal=uc, hold_mult=1.0, end_cutoff=VAL_HI)
        for q_nm, qp in q_presets.items():
            thrs = {cn: _qv(comp[sk], m_is, qp[cn]) for cn, sk, _, _ in ALL_CORES}
            for arch_nm, cores, arb, io in [
                ("A1_1Core", ["1CORE"], "U_SCORE", []),
                ("A2_2Core", ["EXO", "ENDO"], "U_SCORE", []),
                ("A3_ExoSgIgn", ["POL", "SG", "IGN"], "U_SCORE", []),
                ("A3_ExoWaveIgn", ["EXO", "WAVE", "IGN"], "U_SCORE", []),
                ("A3_IdleIgn", ["POL", "SG", "IGN"], "U_SCORE", ["IGN"]),
                ("A3_Prio_PSGI", ["POL", "SG", "IGN"], "PRIORITY", []),
                ("A4_FullPrio", ["POL", "SG", "PB", "IGN"], "PRIORITY", ["IGN"]),
            ]:
                for ex_nm, ex_c in exits:
                    for ng, mg in gaps:
                        spec = {
                            "arch": arch_nm, "scorer_nm": sc_nm, "scorer_cfg": sc_cfg,
                            "active_cores": cores, "thr_quantiles": {c: qp[c] for c in cores},
                            "thrs": {c: thrs[c] for c in cores}, "u_cal": uc,
                            "arb_mode": arb, "prio_order": ["POL", "IGN", "SG", "PB", "US"],
                            "idle_only_cores": io, "exit_cfg": ex_c, "min_gap_pct": ng, "max_gap_pct": mg,
                        }
                        m = eval_iv_spec(px, qs, spec)
                        r5_records.append({
                            "name": f"{arch_nm}_{sc_nm}_{q_nm}_{ex_nm}_g{ng}_{mg}",
                            "arch": arch_nm, "scorer_nm": sc_nm, "q_nm": q_nm, "ex_nm": ex_nm, "gap": [ng, mg],
                            "spec": spec, **m,
                        })
        del comp, qs
        gc.collect()
    del comp_base
    gc.collect()

    df_r5 = pd.DataFrame(r5_records)
    print("\n=== R5 Best Per Architecture (Sorted by IV_EX924_MULT, Balanced Min(IS, VAL) >= 1.15 preferred) ===")
    for arch in ("A1_1Core", "A2_2Core", "A3_ExoSgIgn", "A3_ExoWaveIgn", "A3_IdleIgn", "A3_Prio_PSGI", "A4_FullPrio"):
        sub = df_r5[df_r5["arch"] == arch].sort_values("iv_ex924_mult", ascending=False).head(3)
        for _, r in sub.iterrows():
            print(f"  {r['name']:46s} | IS={r['is_mult']:5.2f}x VAL={r['val_ex924_mult']:5.2f}x IV={r['iv_ex924_mult']:5.2f}x MDD={r['iv_mdd']:6.1f}% Cal={r['iv_calmar']:5.2f} n={r['iv_n']:2d} {r['cores_n']}")

    # R6 & R7: Evaluate 15-cell plateau on top-4 balanced R5 configs per architecture -> pick true plateau champion!
    champions: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for arch_grp, sub_df in [
        ("A1_1Core", df_r5[df_r5["arch"] == "A1_1Core"]),
        ("A2_2Core", df_r5[df_r5["arch"] == "A2_2Core"]),
        ("A3_U_Core", df_r5[df_r5["arch"].isin(["A3_ExoSgIgn", "A3_ExoWaveIgn", "A3_IdleIgn"])]),
        ("A3_Prio", df_r5[df_r5["arch"].isin(["A3_Prio_PSGI", "A4_FullPrio"])]),
    ]:
        cand_df = sub_df.copy()
        cand_df["obj"] = cand_df["iv_ex924_mult"] * np.power(np.maximum(cand_df["min_iv"], 0.3), 0.35) * (1.0 + np.clip(cand_df["iv_calmar"], 0, 5) * 0.08)
        top_cands = list(cand_df.sort_values("obj", ascending=False).head(3).iterrows())
        bal_cand = cand_df.sort_values(["min_iv", "iv_ex924_mult"], ascending=False).iloc[0]
        if all(r["name"] != bal_cand["name"] for _, r in top_cands):
            top_cands.append((0, bal_cand))
        best_grp_ch: dict[str, Any] | None = None
        for _, row in top_cands:
            sp = row["spec"]
            comp = compute_pure_atomic_components(df, sp["scorer_cfg"])
            uc = compute_is_ucal(comp, m_is)
            base_th = {cn: _qv(comp[sk], m_is, sp["thr_quantiles"].get(cn, 0.85)) for cn, sk, _, _ in ALL_CORES}
            min_th = {k: round(v - 3.0, 2) for k, v in base_th.items()}
            mults_15, mdds_15 = [], []
            r6_offsets: dict[str, float] = {}
            for hm in (0.8, 1.0, 1.2):
                q_h = build_queues_from_comp(df_keys, px, comp, min_th, u_cal=uc, hold_mult=hm, end_cutoff=VAL_HI)
                for toff in (-2.0, -1.0, 0.0, 1.0, 2.0):
                    sp_p = dict(sp)
                    sp_p["thrs"] = {c: round(sp["thrs"][c] + toff, 2) for c in sp["active_cores"]}
                    mp = eval_iv_spec(px, q_h, sp_p)
                    mults_15.append(mp["iv_ex924_mult"]); mdds_15.append(mp["iv_mdd"])
                    if hm == 1.0:
                        r6_offsets[f"off{toff:+.0f}"] = mp["iv_ex924_mult"]
                del q_h
            del comp
            gc.collect()
            med15 = round(float(np.median(mults_15)), 4)
            min15 = round(float(np.min(mults_15)), 4)
            wmdd15 = round(float(np.min(mdds_15)), 2)
            plat_obj = med15 * (max(min15, 0.1) ** 0.35)
            ch_entry = {
                "group": arch_grp, "base_name": row["name"], "spec": sp,
                "iv": {k: row[k] for k in ("is_mult", "val_ex924_mult", "iv_ex924_mult", "iv_ex3", "iv_mdd", "iv_calmar", "iv_n", "iv_wr", "yrs", "cores_n")},
                "r6_plateau_iv": r6_offsets,
                "r7_15cell_iv": {"med15": med15, "min15": min15, "max15": round(float(np.max(mults_15)), 4), "wmdd15": wmdd15},
                "_plat_obj": plat_obj,
            }
            if best_grp_ch is None or plat_obj > best_grp_ch["_plat_obj"]:
                best_grp_ch = ch_entry
        assert best_grp_ch is not None
        best_grp_ch.pop("_plat_obj", None)
        champions.append(best_grp_ch)
        seen_names.add(best_grp_ch["base_name"])

    # Also keep best A1_HARV16 balanced variant & ABS_PEAK_IV if not already selected
    for tag_nm, row_pick in [
        ("A1_HARV16_BAL", df_r5[(df_r5["arch"] == "A1_1Core") & (df_r5["ex_nm"] == "ZT3_HARV16")].sort_values("iv_ex924_mult", ascending=False).iloc[0]),
        ("ABS_PEAK_IV", df_r5.sort_values("iv_ex924_mult", ascending=False).iloc[0]),
    ]:
        if row_pick["name"] in seen_names:
            continue
        sp = row_pick["spec"]
        comp = compute_pure_atomic_components(df, sp["scorer_cfg"])
        uc = compute_is_ucal(comp, m_is)
        base_th = {cn: _qv(comp[sk], m_is, sp["thr_quantiles"].get(cn, 0.85)) for cn, sk, _, _ in ALL_CORES}
        min_th = {k: round(v - 3.0, 2) for k, v in base_th.items()}
        mults_15, mdds_15, r6_offsets = [], [], {}
        for hm in (0.8, 1.0, 1.2):
            q_h = build_queues_from_comp(df_keys, px, comp, min_th, u_cal=uc, hold_mult=hm, end_cutoff=VAL_HI)
            for toff in (-2.0, -1.0, 0.0, 1.0, 2.0):
                sp_p = dict(sp); sp_p["thrs"] = {c: round(sp["thrs"][c] + toff, 2) for c in sp["active_cores"]}
                mp = eval_iv_spec(px, q_h, sp_p)
                mults_15.append(mp["iv_ex924_mult"]); mdds_15.append(mp["iv_mdd"])
                if hm == 1.0:
                    r6_offsets[f"off{toff:+.0f}"] = mp["iv_ex924_mult"]
            del q_h
        del comp; gc.collect()
        champions.append({
            "group": tag_nm, "base_name": row_pick["name"], "spec": sp,
            "iv": {k: row_pick[k] for k in ("is_mult", "val_ex924_mult", "iv_ex924_mult", "iv_ex3", "iv_mdd", "iv_calmar", "iv_n", "iv_wr", "yrs", "cores_n")},
            "r6_plateau_iv": r6_offsets,
            "r7_15cell_iv": {"med15": round(float(np.median(mults_15)), 4), "min15": round(float(np.min(mults_15)), 4), "max15": round(float(np.max(mults_15)), 4), "wmdd15": round(float(np.min(mdds_15)), 2)},
        })
        seen_names.add(row_pick["name"])

    print("\n=== R6/R7 Plateau Champions (IS+VAL_EX924 15-Cell Grid) ===")
    for ch in champions:
        print(f"  {ch['group']:13s} {ch['base_name']:46s} | IS={ch['iv']['is_mult']:5.2f}x VAL={ch['iv']['val_ex924_mult']:5.2f}x IV={ch['iv']['iv_ex924_mult']:5.2f}x | R7 med15={ch['r7_15cell_iv']['med15']:5.2f}x min15={ch['r7_15cell_iv']['min15']:5.2f}x wmdd={ch['r7_15cell_iv']['wmdd15']:6.1f}% | R6={ch['r6_plateau_iv']}")

    # R8 Ablations on the single best plateau champion
    best_ch = max(champions, key=lambda x: x["r7_15cell_iv"]["med15"] * (max(x["r7_15cell_iv"]["min15"], 0.1) ** 0.35))
    sp_b = best_ch["spec"]
    ablations: list[dict[str, Any]] = []
    for ab_nm, cfg_mod, ex_mod, gap_mod, cores_mod in [
        ("BASE", {}, {}, None, None),
        ("ABL_DEMINE_OFF", {"w_dem": 0.0}, {}, None, None),
        ("ABL_ZT_EXT_OFF", {}, {"zt_ext_max": 0}, None, None),
        ("ABL_GAP_OFF", {}, {}, (None, None), None),
        ("ABL_NO_PB", {"pb_off": -999.0}, {}, None, [c for c in sp_b["active_cores"] if c != "PB"] or sp_b["active_cores"]),
    ]:
        sc_c = dict(sp_b["scorer_cfg"]); sc_c.update(cfg_mod)
        comp = compute_pure_atomic_components(df, sc_c)
        uc = compute_is_ucal(comp, m_is)
        cores_use = cores_mod or sp_b["active_cores"]
        thrs_use = {cn: _qv(comp[sk], m_is, sp_b["thr_quantiles"].get(cn, 0.85)) for cn, sk, _, _ in ALL_CORES}
        min_th = {k: round(v - 1.0, 2) for k, v in thrs_use.items()}
        q_a = build_queues_from_comp(df_keys, px, comp, min_th, u_cal=uc, hold_mult=1.0, end_cutoff=VAL_HI)
        sp_a = dict(sp_b)
        sp_a["active_cores"] = cores_use
        sp_a["thrs"] = {c: thrs_use[c] for c in cores_use}
        ex_c = dict(sp_b["exit_cfg"]); ex_c.update(ex_mod)
        sp_a["exit_cfg"] = ex_c
        if gap_mod is not None:
            sp_a["min_gap_pct"], sp_a["max_gap_pct"] = gap_mod
        ma = eval_iv_spec(px, q_a, sp_a)
        ablations.append({"name": ab_nm, **ma})
        print(f"  Ablation {ab_nm:16s}: IS={ma['is_mult']:5.2f}x VAL={ma['val_ex924_mult']:5.2f}x IV={ma['iv_ex924_mult']:5.2f}x MDD={ma['iv_mdd']:6.1f}%")
        del comp, q_a
        gc.collect()

    def _jsafe(o: Any) -> Any:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    # R9 Physical Freeze
    r9_out = {
        "frozen_at_note": "Strictly R5-R9 IS + VAL_EX924 only; VAULT untouched",
        "mono_r8": mono,
        "r5_summary_top20": df_r5.sort_values("iv_ex924_mult", ascending=False).head(20).drop(columns=["spec"]).to_dict(orient="records"),
        "frozen_champions": champions,
        "r8_ablations_best": ablations,
    }
    (CACHE_DIR / "r9_frozen_architectures.json").write_text(json.dumps(r9_out, indent=2, ensure_ascii=False, default=_jsafe))
    print(f"\n[Step 4 R5-R9 Freeze Done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB] Frozen {len(champions)} architectures -> _cache/r9_frozen_architectures.json")


if __name__ == "__main__":
    main()
