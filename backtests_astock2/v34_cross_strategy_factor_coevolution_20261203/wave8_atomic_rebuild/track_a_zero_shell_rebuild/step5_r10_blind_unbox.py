#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_r10_blind_unbox.py — Subprocess-Isolated R10 Blind-Box Unboxing & 5-Gate Showdown vs V3.4 (P1)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

from _w8_atomic_scorers import ACTIVE_1A_COLS, ACTIVE_1B_COLS, FORBIDDEN_OLD_SHELLS, compute_pure_atomic_components
from _w8_build_px_hub import load_px_hub
from w8_common import (
    A_DAILY_PQ, A_DELIST_PQ, ANCHORS_12, ANCHORS_6, CACHE_DIR,
    CUTOFF_924_HI, CUTOFF_924_LO, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, VLT_LO, W8_DIR,
    compute_6bin_mono, load_parquet_sharded, rss_mb, slice_d15_metrics,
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


def _jsafe(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _load_comp_npz(tag: str) -> dict[str, np.ndarray]:
    with np.load(CACHE_DIR / f"_tmp_r10_comp_{tag}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _build_q_for_spec(df_keys: pd.DataFrame, px: dict[str, Any], comp: dict[str, np.ndarray],
                      spec: dict[str, Any], thrs_min: dict[str, float], hold_mult: float = 1.0,
                      end_cutoff: str = VLT_HI) -> dict[str, dict[int, list[dict[str, Any]]]]:
    uc = spec["u_cal"]
    df_w = df_keys.copy()
    q: dict[str, dict[int, list[dict[str, Any]]]] = {}
    need_cores = set(spec["active_cores"])
    for cn, sc_k, h_k, def_h in ALL_CORES:
        if cn not in need_cores:
            continue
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


def _run_spec(px: dict[str, Any], queues: dict[str, dict[int, list[dict[str, Any]]]], spec: dict[str, Any],
              start_date: str = IS_LO, end_date: str = VLT_HI, rt_bps: float = 30.0,
              thr_off: float = 0.0, exclude_924: bool = False) -> dict[str, Any]:
    cores = tuple(spec["active_cores"])
    thrs = {c: round(float(spec["thrs"][c]) + thr_off, 4) for c in cores}
    return run_w8_sim(
        px, queues, cores, start_date, end_date, rt_bps=rt_bps, thrs=thrs,
        arb_mode=spec.get("arb_mode", "U_SCORE"),
        prio_order=tuple(spec.get("prio_order", ["POL", "IGN", "SG", "PB", "US"])),
        idle_only_cores=tuple(spec.get("idle_only_cores", [])),
        exit_cfg=spec.get("exit_cfg", {"zt_ext_max": 3}),
        exclude_924=exclude_924,
        core_cooldowns=spec.get("core_cooldowns", {}),
        max_gap_pct=spec.get("max_gap_pct", None),
        min_gap_pct=spec.get("min_gap_pct", None),
    )


def _stage_prep() -> None:
    t0 = time.time()
    r9 = json.loads((CACHE_DIR / "r9_frozen_architectures.json").read_text())
    champs = r9["frozen_champions"]

    p1a_list = sorted(CACHE_DIR.glob("w8_feat_1a_full_part*.parquet"))
    p1b_list = sorted(CACHE_DIR.glob("w8_feat_1b_full_part*.parquet"))
    assert len(p1a_list) == len(p1b_list) and len(p1a_list) > 0

    by_sc: dict[str, dict[str, Any]] = {}
    for idx, ch in enumerate(champs):
        key = json.dumps(ch["spec"]["scorer_cfg"], sort_keys=True)
        if key not in by_sc:
            by_sc[key] = {"tag": f"sc{len(by_sc)}", "cfg": ch["spec"]["scorer_cfg"], "ch_indices": []}
        by_sc[key]["ch_indices"].append(idx)
    sc_tag_map = {k: v["tag"] for k, v in by_sc.items()}

    sp0 = champs[0]["spec"]
    abl_cfgs = {"abl_nodem": {**sp0["scorer_cfg"], "w_dem": 0.0}, "abl_nopb": {**sp0["scorer_cfg"], "pb_off": -999.0}}
    sk0 = dict((x[0], x[1]) for x in ALL_CORES)[sp0["active_cores"][0]]

    # Stream 25 shards (each ~49K rows) -> Peak RSS stays < 650 MB!
    keys_parts: list[pd.DataFrame] = []
    buy_safe_parts: list[np.ndarray] = []
    date_parts: list[np.ndarray] = []
    comp_accum: dict[str, dict[str, list[np.ndarray]]] = {v["tag"]: {} for v in by_sc.values()}
    abl_accum: dict[str, dict[str, list[np.ndarray]]] = {t: {sk0: [], "hold_1core": []} for t in abl_cfgs}

    for pa_p, pb_p in zip(p1a_list, p1b_list):
        a = pd.read_parquet(pa_p, columns=ACTIVE_1A_COLS)
        b = pd.read_parquet(pb_p, columns=ACTIVE_1B_COLS)
        assert len(a) == len(b)
        assert FORBIDDEN_OLD_SHELLS.isdisjoint(set(a.columns) | set(b.columns)), "OLD SHELL!"
        df_s = pd.concat([a, b], axis=1)
        del a, b

        keys_parts.append(df_s[["date", "code6", "sig_ti", "j", "pol_aligned_score", "t2_any_brk", "ret", "t2_dual_t4"]])
        date_parts.append(df_s["date"].astype(str).to_numpy())
        buy_safe_parts.append(
            (df_s["buyable_t1o"].to_numpy() == 1) & (df_s["tox_90d_t1_0925"].to_numpy() == 0)
            & (df_s["reg_risk_10d"].to_numpy() == 0) & (df_s["is_yizi"].to_numpy() == 0)
            & (np.nan_to_num(df_s["lhb_lasa_buy_pct"].to_numpy(np.float32), nan=0.0) <= 16.0)
        )
        for info in by_sc.values():
            cs = compute_pure_atomic_components(df_s, info["cfg"])
            acc = comp_accum[info["tag"]]
            for ck, cv in cs.items():
                acc.setdefault(ck, []).append(cv)
        for ab_t, ab_c in abl_cfgs.items():
            ca = compute_pure_atomic_components(df_s, ab_c)
            abl_accum[ab_t][sk0].append(ca[sk0])
            abl_accum[ab_t]["hold_1core"].append(ca["hold_1core"])
        del df_s

    keys_df = pd.concat(keys_parts, ignore_index=True)
    keys_df.to_parquet(CACHE_DIR / "_tmp_r10_keys.parquet", index=False, compression="zstd")
    del keys_parts, keys_df

    ds = np.concatenate(date_parts); del date_parts
    buy_safe = np.concatenate(buy_safe_parts); del buy_safe_parts
    is_mask = (ds >= IS_LO) & (ds <= IS_HI)
    oos_mask = (ds >= VAL_LO) & (~((ds >= CUTOFF_924_LO) & (ds <= CUTOFF_924_HI)))
    vlt_mask = (ds >= VLT_LO) & (ds <= VLT_HI)

    fwd = pd.read_parquet(CACHE_DIR / "w8_fwd_full.parquet", columns=["fwd_5d", "fwd_10d", "fwd_15d", "fwd_20d"])
    assert len(ds) == len(fwd)
    base_pool_means = {
        h: {
            "oos": float(np.nanmean(fwd[f"fwd_{h}d"].to_numpy()[buy_safe & oos_mask]) * 100.0),
            "vlt": float(np.nanmean(fwd[f"fwd_{h}d"].to_numpy()[buy_safe & vlt_mask]) * 100.0),
        }
        for h in (5, 10, 15, 20)
    }
    del buy_safe

    mono_unbox: list[dict[str, Any]] = []
    for key, info in by_sc.items():
        tag = info["tag"]
        comp = {ck: np.concatenate(cl) for ck, cl in comp_accum.pop(tag).items()}
        for idx in info["ch_indices"]:
            sp = champs[idx]["spec"]
            for cn, sk, _, _ in ALL_CORES:
                if cn in sp["thr_quantiles"]:
                    v = comp[sk][is_mask]; v = v[v > -1e8]
                    t_chk = round(float(np.quantile(v, sp["thr_quantiles"][cn])), 2)
                    assert abs(t_chk - sp["thrs"][cn]) <= 0.02, f"IS thr drift {cn}: {t_chk} vs {sp['thrs'][cn]}"
        if tag == "sc0":
            for lbl, sk, hc in [
                ("1CORE(10d)", "sc_1core", "fwd_10d"), ("EXO(15d)", "sc_exo", "fwd_15d"),
                ("ENDO(10d)", "sc_endo", "fwd_10d"), ("WAVE(10d)", "sc_wave", "fwd_10d"),
                ("POL(15d)", "sc_pol", "fwd_15d"), ("SG(10d)", "sc_sg", "fwd_10d"),
                ("IGN20(5d)", "sc_ign", "fwd_5d"),
            ]:
                sc = comp[sk]; y = fwd[hc].to_numpy(float)
                ok_i = is_mask & (sc > -1e8) & np.isfinite(y)
                ok_v = vlt_mask & (sc > -1e8) & np.isfinite(y)
                ok_o = oos_mask & (sc > -1e8) & np.isfinite(y)
                lo_q, hi_q = np.quantile(sc[ok_i], 0.05), np.quantile(sc[ok_i], 0.98)
                ns = np.clip(45.0 + (sc - lo_q) / max(hi_q - lo_q, 1e-6) * 52.0, 0.0, 120.0)
                mi, mv, mo = compute_6bin_mono(ns[ok_i], y[ok_i]), compute_6bin_mono(ns[ok_v], y[ok_v]), compute_6bin_mono(ns[ok_o], y[ok_o])
                mono_unbox.append({
                    "label": lbl, "is_sp": mi["spearman"], "oos_sp": mo["spearman"], "vault_sp": mv["spearman"],
                    "is_bins": {k: v["mean_pct"] for k, v in mi["bins"].items()},
                    "vault_bins": {k: v["mean_pct"] for k, v in mv["bins"].items()},
                })
        np.savez_compressed(CACHE_DIR / f"_tmp_r10_comp_{tag}.npz", **comp)
        del comp
        gc.collect()

    del fwd
    gc.collect()

    abl_thrs: dict[str, float] = {}
    c0 = sp0["active_cores"][0]
    for ab_t in abl_cfgs:
        ca = {ck: np.concatenate(cl) for ck, cl in abl_accum.pop(ab_t).items()}
        v = ca[sk0][is_mask]; v = v[v > -1e8]
        abl_thrs[ab_t] = round(float(np.quantile(v, sp0["thr_quantiles"][c0])), 2)
        np.savez_compressed(CACHE_DIR / f"_tmp_r10_comp_{ab_t}.npz", **ca)
        del ca
        gc.collect()

    pa.default_memory_pool().release_unused()

    meta = {
        "base_pool_means_pct": base_pool_means, "mono_unbox": mono_unbox,
        "sc_tag_map": sc_tag_map, "abl_thrs": abl_thrs, "rss_mb": rss_mb(),
    }
    (CACHE_DIR / "_tmp_r10_prep.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=_jsafe))
    print(f"[R10 Prep done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)
    assert rss_mb() <= 1600.0, f"Prep RSS > 1600: {rss_mb()}"


def _stage_unbox() -> None:
    t0 = time.time()
    r9 = json.loads((CACHE_DIR / "r9_frozen_architectures.json").read_text())
    p1 = json.loads((CACHE_DIR / "p1_benchmark.json").read_text())
    prep = json.loads((CACHE_DIR / "_tmp_r10_prep.json").read_text())
    champs = r9["frozen_champions"]

    px = load_px_hub("2026-12-02")
    df_keys = pd.read_parquet(CACHE_DIR / "_tmp_r10_keys.parquet")
    str_df = load_parquet_sharded(CACHE_DIR / "w8_feat_1a_full.parquet", columns=["date", "code6", "name", "sw2"])
    str_map = str_df.drop_duplicates(["date", "code6"]).set_index(["date", "code6"])
    del str_df
    gc.collect()

    unboxed: list[dict[str, Any]] = []
    daily_ret_map: dict[str, list[float]] = {}
    base_pool_means = {int(k): v for k, v in prep["base_pool_means_pct"].items()}

    comp_cache: dict[str, dict[str, np.ndarray]] = {}
    for ch in champs:
        sp = ch["spec"]
        tag = prep["sc_tag_map"][json.dumps(sp["scorer_cfg"], sort_keys=True)]
        if tag not in comp_cache:
            comp_cache[tag] = _load_comp_npz(tag)
        comp = comp_cache[tag]
        th_min = {c: sp["thrs"][c] for c in sp["active_cores"]}
        qs = _build_q_for_spec(df_keys, px, comp, sp, th_min, hold_mult=1.0, end_cutoff=VLT_HI)

        r30 = _run_spec(px, qs, sp, IS_LO, VLT_HI, 30.0, exclude_924=False)
        r50 = _run_spec(px, qs, sp, IS_LO, VLT_HI, 50.0, exclude_924=False)
        r120 = _run_spec(px, qs, sp, IS_LO, VLT_HI, 120.0, exclude_924=False)
        r_ex924 = _run_spec(px, qs, sp, IS_LO, VLT_HI, 30.0, exclude_924=True)

        m_full = slice_d15_metrics(r30, IS_LO, VLT_HI)
        m_50 = slice_d15_metrics(r50, IS_LO, VLT_HI)
        m_120 = slice_d15_metrics(r120, IS_LO, VLT_HI)
        m_is = slice_d15_metrics(r30, IS_LO, IS_HI)
        m_val = slice_d15_metrics(r30, VAL_LO, VAL_HI, exclude_924=False)
        m_valx = slice_d15_metrics(r_ex924, VAL_LO, VAL_HI, exclude_924=True)
        m_vlt = slice_d15_metrics(r30, VLT_LO, VLT_HI)
        m_vlt_120 = slice_d15_metrics(r120, VLT_LO, VLT_HI)
        yearly = {str(y): slice_d15_metrics(r30, f"{y}-01-01", VLT_HI if y == 2026 else f"{y}-12-31")["mult"] for y in range(2021, 2027)}

        a6_120 = {dt: slice_d15_metrics(_run_spec(px, qs, sp, dt, VLT_HI, 120.0), dt, VLT_HI)["mult"] for dt in ANCHORS_6}
        a12, w_p1, t_p1, l_p1 = {}, 0, 0, 0
        p1_a12 = p1["p1_anchors_12"]
        for dt in ANCHORS_12:
            ma = slice_d15_metrics(_run_spec(px, qs, sp, dt, VLT_HI, 30.0), dt, VLT_HI)
            a12[dt] = {"mult": ma["mult"], "ex3": ma["ex3_mult"], "mdd": ma["mdd_pct"], "n": ma["n"]}
            p1v = float(p1_a12[dt])
            if ma["mult"] > p1v + 1e-4:
                w_p1 += 1
            elif ma["mult"] < p1v - 1e-4:
                l_p1 += 1
            else:
                t_p1 += 1
        a12_m = [v["mult"] for v in a12.values()]
        a12_mdd = [v["mdd"] for v in a12.values()]

        tr = r30["trades"].copy()
        if not tr.empty:
            tr["code"] = tr["code"].astype(str).str.zfill(6)
            nms, sws = [], []
            for r_tr in tr.itertuples(index=False):
                k_pair = (str(r_tr.signal_date), str(r_tr.code))
                if k_pair in str_map.index:
                    rec_s = str_map.loc[k_pair]
                    nms.append(str(rec_s["name"])); sws.append(str(rec_s["sw2"]))
                else:
                    nms.append(str(r_tr.code)); sws.append("未知")
            tr["name"], tr["sw2"] = nms, sws
        tr.to_csv(CACHE_DIR / f"r10_trades_{ch['group']}.csv", index=False)

        tr_oos = tr[(tr["signal_date"] >= VAL_LO) & (~((tr["signal_date"] >= CUTOFF_924_LO) & (tr["signal_date"] <= CUTOFF_924_HI)))] if not tr.empty else tr
        tr_vlt = tr[tr["signal_date"] >= VLT_LO] if not tr.empty else tr

        def _sel_alpha(t_sub: pd.DataFrame, sk_s: str) -> float:
            if t_sub.empty:
                return 0.0
            hm = {"POL": 15, "EXO": 15, "US": 20, "IGN": 5}
            return round(float(t_sub["ret_pct"].mean() - np.mean([base_pool_means[hm.get(str(st), 10)][sk_s] for st in t_sub["strat"]])), 2)

        sel_oos, sel_vlt = _sel_alpha(tr_oos, "oos"), _sel_alpha(tr_vlt, "vlt")
        cores_n = tr["strat"].value_counts().to_dict() if not tr.empty else {}

        unboxed.append({
            "group": ch["group"], "base_name": ch["base_name"], "arch": sp["arch"],
            "full_30": m_full, "full_50": m_50, "full_120": m_120,
            "is_30": m_is, "val_30": m_val, "val_ex924_30": m_valx,
            "vault_30": m_vlt, "vault_120": m_vlt_120, "yearly_30": yearly,
            "anchors_6_120": a6_120, "anchors_12": a12,
            "anchors_12_summary": {
                "wtl_vs_p1": f"{w_p1}/{t_p1}/{l_p1}", "min": round(float(min(a12_m)), 4),
                "med": round(float(np.median(a12_m)), 4), "max": round(float(max(a12_m)), 4),
                "worst_mdd": round(float(min(a12_mdd)), 2),
            },
            "selection_alpha_oos_pp": sel_oos, "selection_alpha_vault_pp": sel_vlt,
            "cores_n": cores_n, "spec": sp, "r7_iv_15cell": ch["r7_15cell_iv"], "r6_iv_plateau": ch["r6_plateau_iv"],
        })
        daily_ret_map[ch["group"]] = r30["daily_ret"].tolist()
        print(f"  [{ch['group']:11s}] Full={m_full['mult']:6.2f}x (ex3={m_full['ex3_mult']:5.2f}x, 50bp={m_50['mult']:5.2f}x, 120bp={m_120['mult']:5.2f}x, MDD={m_full['mdd_pct']:5.1f}%, n={m_full['n']}) | VLT={m_vlt['mult']:5.2f}x | A12={w_p1}/{t_p1}/{l_p1} med={np.median(a12_m):.2f}x | selA_OOS={sel_oos:+.2f}pp", flush=True)
        del qs
        gc.collect()

    # Full-period ablations on R9 plateau #0 (A1_1Core)
    sp0 = champs[0]["spec"]
    abl_full: list[dict[str, Any]] = []
    comp0 = comp_cache[prep["sc_tag_map"][json.dumps(sp0["scorer_cfg"], sort_keys=True)]]
    for ab_nm, comp_use, thr_use, ex_m, gap_m in [
        ("BASE", comp0, sp0["thrs"], {}, None),
        ("ABL_DEMINE_OFF", _load_comp_npz("abl_nodem"), {sp0["active_cores"][0]: prep["abl_thrs"]["abl_nodem"]}, {}, None),
        ("ABL_ZT_EXT_OFF", comp0, sp0["thrs"], {"zt_ext_max": 0}, None),
        ("ABL_GAP_OFF", comp0, sp0["thrs"], {}, (None, None)),
        ("ABL_NO_PB", _load_comp_npz("abl_nopb"), {sp0["active_cores"][0]: prep["abl_thrs"]["abl_nopb"]}, {}, None),
    ]:
        sp_a = dict(sp0)
        sp_a["thrs"] = thr_use
        ex_a = dict(sp0["exit_cfg"]); ex_a.update(ex_m); sp_a["exit_cfg"] = ex_a
        if gap_m is not None:
            sp_a["min_gap_pct"], sp_a["max_gap_pct"] = gap_m
        qa = _build_q_for_spec(df_keys, px, comp_use, sp_a, thr_use, hold_mult=1.0, end_cutoff=VLT_HI)
        ra = _run_spec(px, qa, sp_a, IS_LO, VLT_HI, 30.0)
        mf, mv = slice_d15_metrics(ra, IS_LO, VLT_HI), slice_d15_metrics(ra, VLT_LO, VLT_HI)
        abl_full.append({"name": ab_nm, "full_mult": mf["mult"], "full_ex3": mf["ex3_mult"], "full_mdd": mf["mdd_pct"], "vault_mult": mv["mult"], "n": mf["n"]})
        del qa
        gc.collect()

    out_s1 = {
        "mono_unbox": prep["mono_unbox"], "base_pool_means_pct": base_pool_means,
        "unboxed": unboxed, "ablations_full_top0": abl_full,
        "daily_ret_map": daily_ret_map, "dates_full": px["dates"].tolist(), "rss_mb": rss_mb(),
    }
    (CACHE_DIR / "r10_unbox_stage1.json").write_text(json.dumps(out_s1, indent=2, ensure_ascii=False, default=_jsafe))
    print(f"[R10 Unbox done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)
    assert rss_mb() <= 1600.0, f"Unbox RSS > 1600: {rss_mb()}"


def _stage_grid15() -> None:
    t0 = time.time()
    r9 = json.loads((CACHE_DIR / "r9_frozen_architectures.json").read_text())
    prep = json.loads((CACHE_DIR / "_tmp_r10_prep.json").read_text())
    champs = r9["frozen_champions"]
    px = load_px_hub("2026-12-02")
    df_keys = pd.read_parquet(CACHE_DIR / "_tmp_r10_keys.parquet")
    c300_mult = float(px["c300_c"][-1] / px["c300_c"][int(np.searchsorted(px["dates"], IS_LO))])

    comp_cache: dict[str, dict[str, np.ndarray]] = {}
    grid_res: dict[str, Any] = {}
    for ch in champs:
        sp = ch["spec"]
        tag = prep["sc_tag_map"][json.dumps(sp["scorer_cfg"], sort_keys=True)]
        if tag not in comp_cache:
            comp_cache[tag] = _load_comp_npz(tag)
        comp = comp_cache[tag]
        min_th = {c: round(float(sp["thrs"][c]) - 3.0, 2) for c in sp["active_cores"]}
        mults_15, mdds_15, c300_beats = [], [], 0
        mean_rets_by_off: dict[float, float] = {}
        for hm in (0.8, 1.0, 1.2):
            qh = _build_q_for_spec(df_keys, px, comp, sp, min_th, hold_mult=hm, end_cutoff=VLT_HI)
            for toff in (-2.0, -1.0, 0.0, 1.0, 2.0):
                r = _run_spec(px, qh, sp, IS_LO, VLT_HI, 30.0, thr_off=toff)
                m = slice_d15_metrics(r, IS_LO, VLT_HI)
                mults_15.append(m["mult"]); mdds_15.append(m["mdd_pct"])
                if m["mult"] > max(1.5, c300_mult):
                    c300_beats += 1
                if hm == 1.0:
                    mean_rets_by_off[toff] = float(r["trades"]["ret_pct"].mean()) if not r["trades"].empty else 0.0
            del qh
        offs = [-2.0, -1.0, 0.0, 1.0, 2.0]
        max_cliff_pp = round(float(max(abs(mean_rets_by_off[offs[k + 1]] - mean_rets_by_off[offs[k]]) for k in range(4))), 2)
        base_m = float(mults_15[7])
        grid_res[ch["group"]] = {
            "med15_all": round(float(np.median(mults_15)), 4),
            "min15_all": round(float(np.min(mults_15)), 4),
            "max15_all": round(float(np.max(mults_15)), 4),
            "wmdd15_all": round(float(np.min(mdds_15)), 2),
            "max_threshold_cliff_pp": max_cliff_pp,
            "perturbation_pass_rate": round(float(c300_beats / 15.0), 4),
            "perturbation_rel_pass_rate": round(float(sum(1 for x in mults_15 if x >= max(1.5, 0.35 * base_m)) / 15.0), 4),
            "mean_ret_by_off": mean_rets_by_off,
            "mults_15": [round(x, 4) for x in mults_15],
        }
        print(f"  [Grid15 {ch['group']:11s}] med15={grid_res[ch['group']]['med15_all']:5.2f}x min15={grid_res[ch['group']]['min15_all']:5.2f}x wmdd={grid_res[ch['group']]['wmdd15_all']:5.1f}% | cliff={max_cliff_pp:.2f}pp | pass={c300_beats}/15", flush=True)
        gc.collect()
    (CACHE_DIR / "r10_grid15.json").write_text(json.dumps(grid_res, indent=2, ensure_ascii=False))
    print(f"[R10 Grid15 done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB]", flush=True)
    assert rss_mb() <= 1600.0, f"Grid15 RSS > 1600: {rss_mb()}"


def _stage_gate5_raw_trunc(winner_group: str) -> None:
    t0 = time.time()
    s1 = json.loads((CACHE_DIR / "r10_unbox_stage1.json").read_text())
    win_rec = next(u for u in s1["unboxed"] if u["group"] == winner_group)
    sp = win_rec["spec"]

    px_t = load_px_hub("2024-12-31")
    p1a_t = sorted(CACHE_DIR.glob("w8_feat_1a_trunc_part*.parquet"))
    p1b_t = sorted(CACHE_DIR.glob("w8_feat_1b_trunc_part*.parquet"))
    assert len(p1a_t) == len(p1b_t) and len(p1a_t) > 0
    kt_parts, comp_acc = [], {}
    for pa_p, pb_p in zip(p1a_t, p1b_t):
        a = pd.read_parquet(pa_p, columns=ACTIVE_1A_COLS)
        b = pd.read_parquet(pb_p, columns=ACTIVE_1B_COLS)
        df_s = pd.concat([a, b], axis=1)
        del a, b
        kt_parts.append(df_s[["date", "code6", "sig_ti", "j", "pol_aligned_score", "t2_any_brk", "ret", "t2_dual_t4"]])
        cs = compute_pure_atomic_components(df_s, sp["scorer_cfg"])
        for ck in set([c for _, sc_k, h_k, _ in ALL_CORES for c in ([sc_k, h_k] if h_k else [sc_k])]):
            comp_acc.setdefault(ck, []).append(cs[ck])
        del df_s
    df_kt = pd.concat(kt_parts, ignore_index=True); del kt_parts
    comp_t = {ck: np.concatenate(cl) for ck, cl in comp_acc.items()}; del comp_acc
    gc.collect()
    qt = _build_q_for_spec(df_kt, px_t, comp_t, sp, {c: sp["thrs"][c] for c in sp["active_cores"]}, hold_mult=1.0, end_cutoff="2024-12-31")
    rt = _run_spec(px_t, qt, sp, IS_LO, "2024-12-31", 30.0)
    n_t = len(rt["dates"])
    full_ret = np.array(s1["daily_ret_map"][winner_group][:n_t], dtype=np.float64)
    trunc_ret = rt["daily_ret"]
    diff_all = float(np.max(np.abs(full_ret - trunc_ret)))
    diff_ex_eod = float(np.max(np.abs(full_ret[:-1] - trunc_ret[:-1])))
    del px_t, df_kt, comp_t, qt
    gc.collect()

    tr = pd.read_csv(CACHE_DIR / f"r10_trades_{winner_group}.csv")
    tr["code"] = tr["code"].astype(str).str.zfill(6)
    tickers = sorted(tr["ticker"].astype(str).unique().tolist())
    raw_frames = []
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if pq_p.exists():
            sub = pd.read_parquet(pq_p, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"], filters=[("ticker", "in", tickers)])
            if not sub.empty:
                raw_frames.append(sub)
    raw_df = pd.concat(raw_frames, ignore_index=True)
    raw_df["d"] = pd.to_datetime(raw_df["date"]).dt.strftime("%Y-%m-%d")
    raw_df = raw_df.drop_duplicates(subset=["d", "ticker"], keep="first").set_index(["d", "ticker"])

    max_in_err, max_out_err, max_ret_err, same_day_viols, vol_viols = 0.0, 0.0, 0.0, 0, 0
    prev_ex = ""
    for row in tr.itertuples(index=False):
        ed, xd, tk = str(row.entry_date), str(row.exit_date), str(row.ticker)
        if prev_ex and ed <= prev_ex:
            same_day_viols += 1
        prev_ex = xd
        rin = raw_df.loc[(ed, tk)]
        if float(rin["volume"]) <= 0 or float(rin["open"]) <= 0:
            vol_viols += 1
        ac_in = float(rin["adj_close"]) if (np.isfinite(rin["adj_close"]) and rin["adj_close"] > 0) else float(rin["close"])
        raw_in_ao = float(rin["open"]) * (ac_in / float(rin["close"]))
        max_in_err = max(max_in_err, abs(raw_in_ao - float(row.entry_adj_px)) / float(row.entry_adj_px))

        rout = raw_df.loc[(xd, tk)]
        if float(rout["volume"]) <= 0 or float(rout["close"]) <= 0:
            vol_viols += 1
        ac_out = float(rout["adj_close"]) if (np.isfinite(rout["adj_close"]) and rout["adj_close"] > 0) else float(rout["close"])
        raw_out_px = ac_out if str(row.exit_reason) == "HOLDING_OPEN_EOD" else float(rout["open"]) * (ac_out / float(rout["close"]))
        max_out_err = max(max_out_err, abs(raw_out_px - float(row.exit_adj_px)) / float(row.exit_adj_px))
        raw_net_r = (raw_out_px * (1.0 - 0.00175)) / (raw_in_ao * (1.0 + 0.00125)) - 1.0
        max_ret_err = max(max_ret_err, abs(raw_net_r - float(row.ret)))

    out_g5 = {
        "winner_group": winner_group, "truncation_days_checked": n_t,
        "truncation_drift": diff_all, "truncation_drift_ex_eod": diff_ex_eod,
        "raw_audit_trades": int(len(tr)), "max_entry_px_rel_err": max_in_err,
        "max_exit_px_rel_err": max_out_err, "max_trade_ret_diff": max_ret_err,
        "same_day_switch_violations": same_day_viols, "zero_vol_violations": vol_viols, "rss_mb": rss_mb(),
    }
    assert diff_all <= 1e-6, f"Truncation drift > 1e-6: {diff_all}"
    assert max_in_err < 1e-5 and max_out_err < 1e-5 and max_ret_err < 1e-5, out_g5
    assert same_day_viols == 0 and vol_viols == 0, out_g5
    (CACHE_DIR / "r10_gate5_raw_trunc.json").write_text(json.dumps(out_g5, indent=2, ensure_ascii=False))
    print(f"[R10 Gate4+5 Raw+Trunc PASS in {time.time()-t0:.1f}s | RSS={rss_mb()} MB] trunc_drift={diff_all:.2e} | in_err={max_in_err:.2e} out_err={max_out_err:.2e} ret_err={max_ret_err:.2e}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "prep", "unbox", "grid15", "gate5_raw_trunc"])
    ap.add_argument("--winner-group", default="ABS_PEAK_IV")
    args = ap.parse_args()
    if args.stage == "all":
        py = sys.executable
        for st in ("prep", "unbox", "grid15"):
            subprocess.run([py, str(W8_DIR / "step5_r10_blind_unbox.py"), "--stage", st], check=True)
        s1 = json.loads((CACHE_DIR / "r10_unbox_stage1.json").read_text())
        g15 = json.loads((CACHE_DIR / "r10_grid15.json").read_text())
        best_u = max(
            s1["unboxed"],
            key=lambda u: (g15[u["group"]]["max_threshold_cliff_pp"] <= 2.5, g15[u["group"]]["med15_all"] * (max(u["vault_30"]["mult"], 0.3) ** 0.4)),
        )
        subprocess.run([py, str(W8_DIR / "step5_r10_blind_unbox.py"), "--stage", "gate5_raw_trunc", "--winner-group", best_u["group"]], check=True)
        return
    {"prep": _stage_prep, "unbox": _stage_unbox, "grid15": _stage_grid15}.get(args.stage, lambda: _stage_gate5_raw_trunc(args.winner_group))()


if __name__ == "__main__":
    main()
