#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Direction A (S1/S2 + A2 Ballast -> S3_V4_FINAL_SEALED) isolated experiment runner.
Covers:
  - Exact S3_V4_FINAL_SEALED & S3_A2_Challenger reproductions
  - A1_S2_Pillar_Into_S3 (S2 100%-neutral 10Y pillars into S3 ranking)
  - A2_S1_PolPulse_Into_S3 (S1_CORE_MIX / S1_RES_10Y during Ladder_S1_F616 / pol_win20/40)
  - A3_S3_Sealed_x_A2_Ballast_Blend (portfolio capital blends + 3-rail + slot-level dedup blends)
Strictly IS 2016-2023 locked selection, full unblinded evaluation, +/-20% plateau, true rolling WF 2019->2026.
ZERO akshare/yfinance, SQLite ?mode=ro, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from meeting_common_s3 import (
    OUT_DIR,
    S1_ON_S2_CACHE,
    S2_PILLAR_DIR,
    S2_W2A_CACHE,
    S3_A2_DIR,
    S3_ROOT,
    S3_SEAL_DIR,
    S3_W1_DIR,
    S3_W2A_CACHE,
    S3_W567A_DIR,
    SHARED_AUDIT_DIR,
    STAGE4A_DIR,
    build_pol_pulse_vectors,
    build_sw2_prosperity_panel,
    rank01_unit_slice,
    rss_mb,
    save_json,
)

for _p in (str(S3_W1_DIR), str(S3_W567A_DIR), str(S3_SEAL_DIR), str(S3_A2_DIR), str(SHARED_AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w567a_core as wc  # noqa: E402
from s3_exit_engine_v4 import E6Config, S3PanelStore  # noqa: E402
from s3_pit_hygiene import assert_no_forbidden_imports  # noqa: E402
import s3_v4_seal_engine as eng  # noqa: E402
import a2_pool_sim as a2  # noqa: E402
import run_a2_s3_frontier as r_a2  # noqa: E402

assert_no_forbidden_imports()


def _sub_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    return env


def build_dir_a_extra_cache(
    sig_parquet: Path,
    out_parquet: Path,
    s2_pillar_dir: Path = S2_PILLAR_DIR,
    s1_cache_dir: Path = S1_ON_S2_CACHE,
    cutoff_date: str | None = None,
) -> dict:
    """
    Build strictly causal extra S2/S1 pillar columns aligned 1-to-1 with `sig_parquet` rows.
    Ranks strictly per date inside `is_s3_trend_pool` into [0, 1] (`0.50` default).
    """
    t0 = time.time()
    sig = pd.read_parquet(sig_parquet, columns=["date", "ticker", "sw2_name", "is_s3_trend_pool"] if "is_s3_trend_pool" in set(pq.ParquetFile(sig_parquet).schema_arrow.names) else ["date", "ticker", "sw2_name"])
    sig["date"] = sig["date"].astype(str)
    sig["code6"] = sig["ticker"].astype(str).str.slice(0, 6).str.zfill(6)
    n_sig = len(sig)

    s2_meta = json.loads((s2_pillar_dir / "_meta.json").read_text())
    s2_w2a_meta = json.loads((S2_W2A_CACHE / "_meta.json").read_text())
    s2_dates = [str(d)[:10] for d in s2_meta["dates"]]
    s2_codes = [str(c).zfill(6) for c in s2_w2a_meta["codes"]]
    assert len(s2_codes) == int(s2_meta["N"]), "S2 pillar N mismatch"

    d_map_s2 = {d: i for i, d in enumerate(s2_dates)}
    c_map_s2 = {c: j for j, c in enumerate(s2_codes)}
    sig_d_arr = sig["date"].to_numpy(dtype=object)
    sig_c_arr = sig["code6"].to_numpy(dtype=object)
    tf_s2 = np.array([d_map_s2.get(d, -1) for d in sig_d_arr], dtype=np.int32)
    jf_s2 = np.array([c_map_s2.get(c, -1) for c in sig_c_arr], dtype=np.int32)

    s1_meta = json.loads((s1_cache_dir / "_meta.json").read_text())
    # Stage 4A S1 cache uses S2FrontierEnv dates/codes (2648 x 5828 or cutoff T x 5828)
    assert int(s1_meta["N"]) == len(s2_codes), "S1 cache N mismatch"

    # Precompute day slices on sorted `sig`
    d_chg = np.flatnonzero(sig_d_arr[1:] != sig_d_arr[:-1]) + 1
    d_st = np.concatenate([[0], d_chg])
    d_ed = np.concatenate([d_chg, [n_sig]])
    day_groups = []
    for a, b in zip(d_st, d_ed):
        tc = int(tf_s2[a])
        if tc < 0:
            continue
        r_idx = np.arange(a, b, dtype=np.int32)
        j_sub = jf_s2[a:b]
        ok = j_sub >= 0
        if ok.any():
            day_groups.append((str(sig_d_arr[a]), tc, r_idx[ok], j_sub[ok]))

    def _extract_s3_ranked_npy(npy_path: Path, t_lim: int | None = None) -> np.ndarray:
        vec = np.full(n_sig, 0.5, dtype=np.float32)
        mm = np.load(npy_path, mmap_mode="r")
        tmax = mm.shape[0] if t_lim is None else min(mm.shape[0], t_lim)
        for _, tc, r_idx, j_idx in day_groups:
            if tc >= tmax:
                continue
            raw_v = np.asarray(mm[tc, j_idx], dtype=np.float32)
            vec[r_idx] = rank01_unit_slice(raw_v, direction=1)
        del mm
        return vec

    out = pd.DataFrame({
        "date": sig["date"],
        "ticker": sig["ticker"],
        "p_s2_pm_fund": _extract_s3_ranked_npy(s2_pillar_dir / "pm_fund.npy"),
        "p_s2_fwd_order": _extract_s3_ranked_npy(s2_pillar_dir / "fwd_order.npy"),
        "p_s1_core_mix": _extract_s3_ranked_npy(s1_cache_dir / "S1_CORE_MIX.npy"),
        "p_s1_res_10y": _extract_s3_ranked_npy(s1_cache_dir / "S1_RES_10Y.npy"),
    })

    # Build SW2 prosperity rank strictly on W1A_SW_PQ <= cutoff_date
    sw2_names = sorted({str(x) for x in sig["sw2_name"].unique() if str(x) and str(x) != "未知"})
    sw2_panel = build_sw2_prosperity_panel(s2_dates, sw2_names, cutoff_date=cutoff_date)
    prosp_01 = sw2_panel["prosp_01"]
    sw2_to_m = {s: j for j, s in enumerate(sw2_names)}
    sw2_ids = sig["sw2_name"].astype(str).map(sw2_to_m).fillna(-1).to_numpy(dtype=np.int32)
    vec_sw2 = np.full(n_sig, 0.5, dtype=np.float32)
    for _, tc, r_idx, _ in day_groups:
        if tc >= prosp_01.shape[0]:
            continue
        s_sub = sw2_ids[r_idx]
        ok_s = s_sub >= 0
        raw_v = np.full(len(r_idx), np.nan, dtype=np.float32)
        if ok_s.any():
            raw_v[ok_s] = prosp_01[tc, s_sub[ok_s]]
        vec_sw2[r_idx] = rank01_unit_slice(raw_v, direction=1)
    out["p_s2_sw2_prosp"] = vec_sw2

    # Clean 10y-full S2 composite (0.40 pm_fund + 0.30 sw2_prosp + 0.30 fwd_order), re-ranked per date
    comp_raw = (
        0.40 * out["p_s2_pm_fund"].to_numpy(np.float32)
        + 0.30 * out["p_s2_sw2_prosp"].to_numpy(np.float32)
        + 0.30 * out["p_s2_fwd_order"].to_numpy(np.float32)
    )
    vec_comp = np.full(n_sig, 0.5, dtype=np.float32)
    for _, _, r_idx, _ in day_groups:
        vec_comp[r_idx] = rank01_unit_slice(comp_raw[r_idx], direction=1)
    out["p_s2_comp10y"] = vec_comp

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_parquet, index=False)
    info = {
        "n_rows": int(len(out)),
        "cutoff_date": cutoff_date or "FULL",
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_rss_mb": rss_mb(),
    }
    print(f"[DirAExtraCache] cutoff={info['cutoff_date']} rows={info['n_rows']} RSS={info['peak_rss_mb']} MB ({info['elapsed_sec']}s)", flush=True)
    return info


def ensure_dir_a_extra_cache(sig_pq: Path, extra_pq: Path, cutoff_date: str | None = None) -> None:
    if extra_pq.exists():
        cols = set(pq.ParquetFile(extra_pq).schema_arrow.names)
        if {"p_s2_pm_fund", "p_s2_fwd_order", "p_s2_sw2_prosp", "p_s2_comp10y", "p_s1_core_mix", "p_s1_res_10y"}.issubset(cols):
            return
    cmd = [
        "nice", "-n", "10", sys.executable, str(Path(__file__).resolve()),
        "--phase", "build-cache", "--sig-parquet", str(sig_pq), "--extra-parquet", str(extra_pq),
    ]
    if cutoff_date:
        cmd.extend(["--cutoff-date", cutoff_date])
    proc = subprocess.run(cmd, env=_sub_env(), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"build-cache failed:\n{proc.stdout}\n{proc.stderr}")
    if proc.stdout.strip():
        print(proc.stdout.strip(), flush=True)


def load_s3_and_extra(sig_pq: Path, extra_pq: Path) -> pd.DataFrame:
    sig = pd.read_parquet(sig_pq)
    ext = pd.read_parquet(extra_pq)
    assert len(sig) == len(ext)
    assert (sig["date"].values == ext["date"].values).all() and (sig["ticker"].values == ext["ticker"].values).all()
    for c in ("p_s2_pm_fund", "p_s2_fwd_order", "p_s2_sw2_prosp", "p_s2_comp10y", "p_s1_core_mix", "p_s1_res_10y"):
        sig[c] = ext[c].to_numpy(np.float32)
    del ext
    gc.collect()
    return sig


def build_by_day_v4_pulsed(
    sig_df: pd.DataFrame,
    store: S3PanelStore,
    base_weights: dict[str, float],
    pulse_col: str,
    pulse_weight: float,
    pulse_day_mask: np.ndarray,
    ks_mode: str = "HYGIENE4",
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Build per-day S3 candidates where `pulse_col` is blended at `pulse_weight` ONLY when `pulse_day_mask[di]` is True."""
    m = sig_df["is_bull_align_20_60_120"].to_numpy(dtype=bool)
    if ks_mode == "HYGIENE4":
        m &= ~sig_df["ks_hygiene_4"].to_numpy(dtype=bool)
    elif ks_mode == "FULL_PIT":
        m &= ~sig_df["ks_hard_full"].to_numpy(dtype=bool)
    sub = sig_df.loc[m]
    if sub.empty:
        return {}

    acc = np.zeros(len(sub), dtype=np.float64)
    w_tot = 0.0
    for col, wt in base_weights.items():
        if wt > 0:
            acc += float(wt) * sub[col].to_numpy(dtype=np.float64)
            w_tot += float(wt)
    base_sc = acc / max(w_tot, 1e-9)

    tkr_to_tid = {t: i for i, t in enumerate(store.ticker_vocab)}
    d_idx_s = sub["date"].map(store.date_to_idx)
    valid = d_idx_s.notna().to_numpy()
    d_arr = d_idx_s[valid].to_numpy(dtype=np.int32)
    t_arr = sub["ticker"].iloc[valid].map(tkr_to_tid).fillna(-1).to_numpy(dtype=np.int32)
    ok_t = t_arr >= 0
    d_arr, t_arr = d_arr[ok_t], t_arr[ok_t]
    base_valid = base_sc[valid][ok_t]
    p_valid = sub[pulse_col].to_numpy(dtype=np.float64)[valid][ok_t]
    ramt_valid = sub["r_amt20"].to_numpy(dtype=np.float64)[valid][ok_t]

    in_win = pulse_day_mask[d_arr]
    pw = float(pulse_weight)
    s_arr = np.where(in_win, (1.0 - pw) * base_valid + pw * p_valid, base_valid) + 1e-6 * ramt_valid

    if len(d_arr) == 0:
        return {}
    order = np.lexsort((t_arr, -s_arr, d_arr))
    d_arr, t_arr, s_arr = d_arr[order], t_arr[order], s_arr[order]
    by_day: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    chg = np.flatnonzero(d_arr[1:] != d_arr[:-1]) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [len(d_arr)]])
    for a, b in zip(starts, ends):
        by_day[int(d_arr[a])] = (t_arr[a:b], s_arr[a:b])
    return by_day


def _make_s3_policy(sp: dict, w_vec: np.ndarray, one_way_bps: float = 30.0) -> wc.SimPolicy:
    e6 = E6Config(
        mode="E6_STAGED_V4",
        max_hold_days=int(sp.get("max_hold_days", 120)),
        early_stop_pct=float(sp.get("early_stop_pct", 0.12)),
        early_stop_gain_cap=0.15,
        trim_gain_thresh=float(sp.get("trim_gain_thresh", 0.40)),
        enable_early_stop=True,
        enable_terminal_exits=True,
        enable_pm_cut=True,
        enable_fund_cracks=True,
        enable_heavy_ma30=True,
        enable_staged_trim=True,
        enable_xq_p95_trim=False,
        enable_washout_shield=True,
        enable_ma60_floor=False,
        one_way_bps=one_way_bps,
    )
    return wc.SimPolicy(
        config_id=str(sp.get("config_id", "S3_EXP")),
        e6_cfg=e6,
        exit_style="E6",
        entry_mode="OPEN_SWEET",
        sweet_lo=float(sp.get("sweet_lo", -0.02)),
        sweet_hi_10cm=float(sp.get("sweet_hi_10cm", 0.02)),
        sweet_hi_20cm=float(sp.get("sweet_hi_20cm", 0.04)),
        max_slots=int(sp.get("max_slots", 5)),
        max_sw2_cap=int(sp.get("max_sw2_cap", 1)),
        max_super_cap=0,
        swap_mode="NONE",
        apr_veto_col="",
        entry_weight_vec=w_vec,
        valve_force_exit_mode="NONE",
    )


def blend_multi_rails(
    rails: list[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, str]],
    config_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Blend N independent tracks with capital weights summing to <= 1.0."""
    leg_parts, diag_parts = [], []
    r_blend = np.zeros(len(rails[0][2]), dtype=np.float64)
    exp_blend = np.zeros(len(rails[0][2]), dtype=np.float64)
    for idx_r, (lg, dg, nv, wt, label) in enumerate(rails):
        offset = idx_r * 100_000
        if not lg.empty:
            lc = lg.copy()
            lc["config_id"] = config_id
            lc["rail"] = label
            lc["parent_trade_id"] = lc["parent_trade_id"].astype(np.int64) + offset
            lc["alloc_frac"] = lc["alloc_frac"].astype(np.float64) * float(wt)
            leg_parts.append(lc)
        if not dg.empty:
            dc = dg.copy()
            dc["rail"] = label
            dc["parent_trade_id"] = dc["parent_trade_id"].astype(np.int64) + offset
            diag_parts.append(dc)
        r_blend += float(wt) * nv["ret"].to_numpy(np.float64)
        exp_blend += float(wt) * nv["exposure"].to_numpy(np.float64)

    legs = pd.concat(leg_parts, ignore_index=True) if leg_parts else pd.DataFrame()
    if not legs.empty:
        legs = legs.sort_values(["entry_date", "exit_date", "ticker", "parent_trade_id"]).reset_index(drop=True)
    diags = pd.concat(diag_parts, ignore_index=True) if diag_parts else pd.DataFrame()
    nav_df = pd.DataFrame({
        "date": rails[0][2]["date"].to_numpy(),
        "ret": r_blend,
        "nav": np.cumprod(1.0 + r_blend),
        "exposure": exp_blend,
    })
    return legs, diags, nav_df


def run_slot_fusion_a2(
    store: S3PanelStore,
    sig_df: pd.DataFrame,
    a2_sig_df: pd.DataFrame,
    gates_a2: dict[str, np.ndarray],
    spec: dict[str, Any],
    max_t: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run unified slot-layer dual-species simulation (`S3_Rail` x `A2_Ballast` with unified ticker/SW2 dedup)."""
    s3_weights = spec["s3_weights"]
    bd_g = eng.build_by_day_v4(sig_df, store, s3_weights, require_bull_align=True, ks_mode=spec.get("g_ks", "HYGIENE4"))
    _, b_sc = r_a2.compute_species_scores(a2_sig_df, g_mode="G_B", b_mode="B_E")
    bd_b = a2.build_by_day_from_scores(a2_sig_df, store, b_sc, ks_mode=spec.get("b_ks", "HYGIENE_4"))

    cfg = E6Config(
        mode="E6_STAGED_V4",
        max_hold_days=int(spec.get("hold_days", 150)),
        enable_ma60_floor=False,
        one_way_bps=30.0,
    )
    pol = a2.DualSpeciesPolicy(
        config_id=spec["cid"],
        e6_cfg=cfg,
        entry_mode="OPEN_SWEET",
        sweet_lo=-0.02,
        sweet_hi_10cm=0.02,
        sweet_hi_20cm=0.04,
        max_g_slots=spec["mg"],
        max_b_slots=spec["mb"],
        g_slot_alloc=spec["ga"],
        b_slot_alloc=spec["ba"],
        max_sw2_cap=1,
        max_super_cap=0,
        g_ks_mode=spec.get("g_ks", "HYGIENE_4"),
        b_ks_mode=spec.get("b_ks", "HYGIENE_4"),
        g_entry_weight_vec=gates_a2[spec.get("gw", "SYM_CHX_W10A")],
        b_entry_weight_vec=gates_a2[spec.get("bw", "ASYM_C3BULL_EQ1_HALF")],
    )
    if max_t is not None and max_t < store.n_dates:
        orig_n, orig_d = store.n_dates, store.dates_ev
        try:
            store.n_dates = max_t
            store.dates_ev = orig_d[:max_t]
            legs, diags, _ = a2.simulate_dual_species_portfolio(store, bd_g, bd_b, pol)
        finally:
            store.n_dates = orig_n
            store.dates_ev = orig_d
        nav = eng.build_daily_nav_v4_exact(store, legs, one_way_bps=30.0)
        nav = nav.iloc[:max_t].copy()
        nav["nav"] = np.cumprod(1.0 + nav["ret"].to_numpy(np.float64))
        return legs, diags, nav

    legs, diags, _ = a2.simulate_dual_species_portfolio(store, bd_g, bd_b, pol)
    nav = eng.build_daily_nav_v4_exact(store, legs, one_way_bps=30.0)
    return legs, diags, nav


def _scale_s3_with_injection(base_wts: dict[str, float], col: str, w: float) -> dict[str, float]:
    out = {k: round(v * (1.0 - float(w)), 6) for k, v in base_wts.items()}
    out[col] = round(float(w), 6)
    return out


def run_dir_a_experiments() -> dict:
    t0 = time.time()
    sig_pq = S3_SEAL_DIR / "_cache_s3_v4_signals.parquet"
    extra_pq = OUT_DIR / "_cache_dir_a_extra.parquet"
    ensure_dir_a_extra_cache(sig_pq, extra_pq, cutoff_date=None)

    sig_df = load_s3_and_extra(sig_pq, extra_pq)
    a2_sig_df = r_a2.ensure_pool_cache(S3_A2_DIR / "_cache_full", cutoff_date=None)
    store = S3PanelStore.from_parquet(cols_override=wc.SIM_PANEL_COLS, cutoff_date=None)
    mdf, csi_ret, valves = wc.load_macro_and_benchmark(store.dates_ev, cutoff_date=None)
    dates_ev = store.dates_ev.astype(str)

    cx_20_60 = np.where(mdf["gw_w8_chinext_gt20_gt60"].fillna(0) > 0.5, 1.0, 0.0)
    w_cx_w10a = np.minimum(cx_20_60, valves["std"])
    gates_a2 = r_a2.build_macro_gates(mdf, valves, cutoff_date=None)
    pol_vecs = build_pol_pulse_vectors(dates_ev, cutoff_date=None)

    bundle = json.loads((S3_SEAL_DIR / "_s3_v4_sealed_configs.json").read_text())
    ra0 = bundle["rail_a_spec"]
    rb0 = bundle["rail_b_spec"]
    w_a0 = float(bundle["w_rail_a"])

    t_is_end = int(np.searchsorted(dates_ev, "2023-12-31", side="right"))

    def _run_s3_dual(ra_sp, rb_sp, w_a, cid, grp, max_t=None, pulse_a=None, pulse_b=None, keep_art=False):
        if pulse_a is None:
            bda = eng.build_by_day_v4(sig_df, store, ra_sp["weights"], True, ra_sp["ks_mode"])
        else:
            p_col, p_w, p_mask = pulse_a
            bda = build_by_day_v4_pulsed(sig_df, store, ra_sp["weights"], p_col, p_w, p_mask, ra_sp["ks_mode"])
        if pulse_b is None:
            bdb = eng.build_by_day_v4(sig_df, store, rb_sp["weights"], True, rb_sp["ks_mode"])
        else:
            p_col, p_w, p_mask = pulse_b
            bdb = build_by_day_v4_pulsed(sig_df, store, rb_sp["weights"], p_col, p_w, p_mask, rb_sp["ks_mode"])

        pa_pol = _make_s3_policy(ra_sp, w_cx_w10a)
        pb_pol = _make_s3_policy(rb_sp, w_cx_w10a)
        la, da, na = eng.simulate_s3_v4(store, bda, pa_pol, max_t=max_t)
        lb, db, nb = eng.simulate_s3_v4(store, bdb, pb_pol, max_t=max_t)
        l30, d30, n30 = eng.blend_dual_rail_v4(la, da, na, lb, db, nb, w_a, cid)
        if max_t is not None:
            r = n30["ret"].to_numpy(np.float64)
            e = n30["exposure"].to_numpy(np.float64)
            d_sub = dates_ev[:max_t]
            c_sub = csi_ret[:max_t]
            wis = wc._window_stats(d_sub, r, c_sub, e, "2016-01-01", "2023-12-31")
            era_pos = sum(1 for _, d0, d1 in eng.SIX_ERAS[:5] if wc._window_stats(d_sub, r, c_sub, e, d0, d1)["excess_ret_pct"] > 0)
            return {"is_cagr": wis["cagr_pct"], "is_mdd": wis["mdd_pct"], "is_calmar": wis["calmar"], "is_ex_cagr": wis["excess_cagr_pct"], "is_era_pos": era_pos}
        res = eng.evaluate_s3_v4_full(store, l30, d30, n30, csi_ret, cid, grp)
        if keep_art:
            return res, (l30, d30, n30, (la, da, na), (lb, db, nb))
        return res, None

    # 1. Exact Baselines: S3_V4_FINAL_SEALED & S3_A2_Challenger
    res_s3_base, art_s3 = _run_s3_dual(ra0, rb0, w_a0, "S3_V4_FINAL_SEALED", "BASE", keep_art=True)
    l30_s3, d30_s3, n30_s3, art_ra0, art_rb0 = art_s3
    ref_s3 = pd.read_csv(S3_SEAL_DIR / "s3_v4_final_trades_10y.csv")
    s3_exact = (
        len(l30_s3) == len(ref_s3)
        and l30_s3["ticker"].astype(str).tolist() == ref_s3["ticker"].astype(str).tolist()
        and float(np.max(np.abs(l30_s3["ret"].to_numpy() - ref_s3["ret"].to_numpy()))) < 1e-12
    )
    print(f"[DirA] S3_V4_FINAL_SEALED repro exact={s3_exact} 10Y={res_s3_base['y10_ret']}% CAGR={res_s3_base['y10_cagr']}% MDD={res_s3_base['y10_mdd']}% Cal={res_s3_base['y10_calmar']} OOS24={res_s3_base['oos24_cagr']}%", flush=True)

    a2_specs = {s["cid"]: s for s in r_a2.get_grid_specs()}
    sp_a2_chal = a2_specs["DUAL_3G3B_50_50_ASYM_C3B_H"]
    sp_a2_pureb = a2_specs["PURE_B_ASYM_C3BULL_HALF"]
    la2, da2, na2 = r_a2.run_single_spec(a2_sig_df, store, gates_a2, sp_a2_chal)
    res_a2_base = eng.evaluate_s3_v4_full(store, la2, da2, na2, csi_ret, "S3_A2_CHALLENGER", "BASE")
    ref_a2 = pd.read_csv(S3_A2_DIR / "a2_s3_frontier_trades_10y.csv")
    a2_exact = len(la2) == len(ref_a2) and la2["ticker"].astype(str).tolist() == ref_a2["ticker"].astype(str).tolist()
    print(f"[DirA] S3_A2_CHALLENGER repro exact={a2_exact} 10Y={res_a2_base['y10_ret']}% CAGR={res_a2_base['y10_cagr']}% MDD={res_a2_base['y10_mdd']}% Cal={res_a2_base['y10_calmar']}", flush=True)

    # IS-truncated baselines for A3 Capital Blends
    is_s3 = _run_s3_dual(ra0, rb0, w_a0, "S3_IS", "IS", max_t=t_is_end)
    orig_n, orig_d = store.n_dates, store.dates_ev
    try:
        store.n_dates = t_is_end
        store.dates_ev = orig_d[:t_is_end]
        la_is, da_is, _ = eng.simulate_s3_v4(store, eng.build_by_day_v4(sig_df, store, ra0["weights"], True, ra0["ks_mode"]), _make_s3_policy(ra0, w_cx_w10a))
        lb_is, db_is, _ = eng.simulate_s3_v4(store, eng.build_by_day_v4(sig_df, store, rb0["weights"], True, rb0["ks_mode"]), _make_s3_policy(rb0, w_cx_w10a))
        l_a2c_is, d_a2c_is, _ = r_a2.run_single_spec(a2_sig_df, store, gates_a2, sp_a2_chal)
        l_a2b_is, d_a2b_is, _ = r_a2.run_single_spec(a2_sig_df, store, gates_a2, sp_a2_pureb)
    finally:
        store.n_dates = orig_n
        store.dates_ev = orig_d
    na_is = eng.build_daily_nav_v4_exact(store, la_is, 30.0).iloc[:t_is_end].copy()
    nb_is = eng.build_daily_nav_v4_exact(store, lb_is, 30.0).iloc[:t_is_end].copy()
    _, _, ns3_is = eng.blend_dual_rail_v4(la_is, da_is, na_is, lb_is, db_is, nb_is, w_a0, "S3_IS")
    n_a2c_is = eng.build_daily_nav_v4_exact(store, l_a2c_is, 30.0).iloc[:t_is_end].copy()
    n_a2b_is = eng.build_daily_nav_v4_exact(store, l_a2b_is, 30.0).iloc[:t_is_end].copy()

    l_a2b_full, d_a2b_full, n_a2b_full = r_a2.run_single_spec(a2_sig_df, store, gates_a2, sp_a2_pureb)

    # 2. Build all Direction A Variant Registry (A1, A2, A3) & run STRICTLY IS 2016-2023 sweep
    variants: list[dict[str, Any]] = []

    # A1: S2 -> S3 (4 neutral 10Y features x 4 weights x {BothRails, RailA})
    for fn_col, fn_lbl in (
        ("p_s2_pm_fund", "S2_PM_FUND"),
        ("p_s2_sw2_prosp", "S2_SW2_PROSP"),
        ("p_s2_fwd_order", "S2_FWD_ORDER"),
        ("p_s2_comp10y", "S2_COMP10Y"),
    ):
        for scope_lbl in ("Both", "RailA"):
            fam = f"A1_{scope_lbl}__{fn_lbl}"
            for w in (0.10, 0.15, 0.20, 0.25):
                variants.append({
                    "id": f"{fam}__w{int(w*100)}", "sub_dir": "A1_S2_Into_S3", "family": fam,
                    "kind": "A1", "feat": fn_col, "scope": scope_lbl, "w": w,
                })

    # A2: S1 PolPulse -> S3 (2 S1 feats x 2 windows [pol_win20, pol_win40, f616_win20, f616_win40] -> keep 2 core windows x 2 scopes x 5 weights)
    for fn_col, fn_lbl in (("p_s1_core_mix", "S1_CORE_MIX"), ("p_s1_res_10y", "S1_RES_10Y")):
        for win_col, win_lbl in (("pol_win20", "PW20"), ("pol_win40", "PW40"), ("f616_win20", "F616W20")):
            for scope_lbl in ("Both", "RailA"):
                fam = f"A2_{scope_lbl}_{win_lbl}__{fn_lbl}"
                for w in (0.10, 0.15, 0.20, 0.25, 0.30):
                    variants.append({
                        "id": f"{fam}__w{int(w*100)}", "sub_dir": "A2_S1_PolPulse_Into_S3", "family": fam,
                        "kind": "A2", "feat": fn_col, "win": win_col, "scope": scope_lbl, "w": w,
                    })

    # A3: S3_V4_FINAL_SEALED x A2 Ballast Blends (Capital-level & Slot-level)
    for w_s3 in (0.80, 0.75, 0.70, 0.60, 0.50):
        variants.append({
            "id": f"A3_Cap_S3xA2Chal__w{int(w_s3*100)}", "sub_dir": "A3_S3_x_A2_Ballast",
            "family": "A3_Cap_S3xA2Chal", "kind": "A3_CAP_CHAL", "w": w_s3,
        })
        variants.append({
            "id": f"A3_Cap_S3xA2PureB__w{int(w_s3*100)}", "sub_dir": "A3_S3_x_A2_Ballast",
            "family": "A3_Cap_S3xA2PureB", "kind": "A3_CAP_PUREB", "w": w_s3,
        })
    for wa, wb, wc_b, lbl in (
        (0.40, 0.40, 0.20, "40_40_20"),
        (0.40, 0.30, 0.30, "40_30_30"),
        (0.35, 0.35, 0.30, "35_35_30"),
        (0.50, 0.25, 0.25, "50_25_25"),
    ):
        variants.append({
            "id": f"A3_3Rail_AB_A2B__{lbl}", "sub_dir": "A3_S3_x_A2_Ballast",
            "family": "A3_3Rail_AB_A2B", "kind": "A3_3RAIL", "w": wc_b, "wa": wa, "wb": wb, "wc": wc_b,
        })

    slot_specs = [
        ("A3_Slot_S3A_A2B_5G3B_H150", "A3_Slot_S3A_A2B", ra0["weights"], 5, 3, 0.125, 0.125, 150, 0.625),
        ("A3_Slot_S3A_A2B_4G3B_H150", "A3_Slot_S3A_A2B", ra0["weights"], 4, 3, 1.0/7.0, 1.0/7.0, 150, 4.0/7.0),
        ("A3_Slot_S3A_A2B_3G3B_H150", "A3_Slot_S3A_A2B", ra0["weights"], 3, 3, 1.0/6.0, 1.0/6.0, 150, 0.50),
        ("A3_Slot_S3F_A2B_3G3B_H150", "A3_Slot_S3F_A2B", rb0["weights"], 3, 3, 1.0/6.0, 1.0/6.0, 150, 0.50),
        ("A3_Slot_S3F_A2B_4G2B_H150", "A3_Slot_S3F_A2B", rb0["weights"], 4, 2, 1.0/6.0, 1.0/6.0, 150, 4.0/6.0),
    ]
    for cid_s, fam_s, s3w, mg, mb, ga, ba, hd, w_rat in slot_specs:
        variants.append({
            "id": cid_s, "sub_dir": "A3_S3_x_A2_Ballast", "family": fam_s,
            "kind": "A3_SLOT", "s3_weights": s3w, "mg": mg, "mb": mb, "ga": ga, "ba": ba,
            "hold_days": hd, "w": w_rat,
        })

    def _eval_is_cap(r_arr, e_arr) -> dict:
        d_sub = dates_ev[:t_is_end]
        c_sub = csi_ret[:t_is_end]
        wis = wc._window_stats(d_sub, r_arr, c_sub, e_arr, "2016-01-01", "2023-12-31")
        ep = sum(1 for _, d0, d1 in eng.SIX_ERAS[:5] if wc._window_stats(d_sub, r_arr, c_sub, e_arr, d0, d1)["excess_ret_pct"] > 0)
        return {"is_cagr": wis["cagr_pct"], "is_mdd": wis["mdd_pct"], "is_calmar": wis["calmar"], "is_ex_cagr": wis["excess_cagr_pct"], "is_era_pos": ep}

    is_records = []
    for idx_v, v in enumerate(variants):
        k = v["kind"]
        if k == "A1":
            ra_v = {**ra0, "weights": _scale_s3_with_injection(ra0["weights"], v["feat"], v["w"])}
            rb_v = {**rb0, "weights": _scale_s3_with_injection(rb0["weights"], v["feat"], v["w"])} if v["scope"] == "Both" else rb0
            m_is = _run_s3_dual(ra_v, rb_v, w_a0, v["id"], v["sub_dir"], max_t=t_is_end)
        elif k == "A2":
            pa_arg = (v["feat"], v["w"], pol_vecs[v["win"]])
            pb_arg = (v["feat"], v["w"], pol_vecs[v["win"]]) if v["scope"] == "Both" else None
            m_is = _run_s3_dual(ra0, rb0, w_a0, v["id"], v["sub_dir"], max_t=t_is_end, pulse_a=pa_arg, pulse_b=pb_arg)
        elif k == "A3_CAP_CHAL":
            w_s = float(v["w"])
            _, _, nb = blend_multi_rails([(pd.DataFrame(), pd.DataFrame(), ns3_is, w_s, "S3"), (pd.DataFrame(), pd.DataFrame(), n_a2c_is, 1.0 - w_s, "A2C")], v["id"])
            m_is = _eval_is_cap(nb["ret"].to_numpy(np.float64), nb["exposure"].to_numpy(np.float64))
        elif k == "A3_CAP_PUREB":
            w_s = float(v["w"])
            _, _, nb = blend_multi_rails([(pd.DataFrame(), pd.DataFrame(), ns3_is, w_s, "S3"), (pd.DataFrame(), pd.DataFrame(), n_a2b_is, 1.0 - w_s, "A2B")], v["id"])
            m_is = _eval_is_cap(nb["ret"].to_numpy(np.float64), nb["exposure"].to_numpy(np.float64))
        elif k == "A3_3RAIL":
            _, _, nb = blend_multi_rails([
                (pd.DataFrame(), pd.DataFrame(), na_is, v["wa"], "RA"),
                (pd.DataFrame(), pd.DataFrame(), nb_is, v["wb"], "RB"),
                (pd.DataFrame(), pd.DataFrame(), n_a2b_is, v["wc"], "A2B"),
            ], v["id"])
            m_is = _eval_is_cap(nb["ret"].to_numpy(np.float64), nb["exposure"].to_numpy(np.float64))
        else:  # A3_SLOT
            sp_sl = {"cid": v["id"], **v}
            _, _, n_sl = run_slot_fusion_a2(store, sig_df, a2_sig_df, gates_a2, sp_sl, max_t=t_is_end)
            m_is = _eval_is_cap(n_sl["ret"].to_numpy(np.float64), n_sl["exposure"].to_numpy(np.float64))

        is_records.append({"id": v["id"], "sub_dir": v["sub_dir"], "family": v["family"], "kind": k, "w": v["w"], **m_is})
        if idx_v % 20 == 19:
            gc.collect()

    df_is = pd.DataFrame(is_records)
    vmap = {v["id"]: v for v in variants}

    # Strictly IS-only family winner selection!
    fam_winners = []
    for fam, grp in df_is.groupby("family", sort=False):
        sub_dir = str(grp["sub_dir"].iloc[0])
        if sub_dir == "A3_S3_x_A2_Ballast":
            elig = grp[(grp["is_era_pos"] == 5) & (grp["is_mdd"] >= -22.0)]
            if len(elig) == 0:
                elig = grp[grp["is_era_pos"] == 5]
            if len(elig) == 0:
                elig = grp
            best = elig.sort_values(["is_calmar", "is_cagr"], ascending=[False, False]).iloc[0]
        else:
            elig = grp[(grp["is_era_pos"] == 5) & (grp["is_mdd"] >= -25.0)]
            if len(elig) == 0:
                elig = grp[grp["is_era_pos"] == 5]
            if len(elig) == 0:
                elig = grp
            best = elig.assign(_obj=elig["is_calmar"] + 0.02 * elig["is_cagr"]).sort_values("_obj", ascending=False).iloc[0]
        fam_winners.append(str(best["id"]))

    # Also log top IS challenger per sub_dir
    top_by_subdir: dict[str, str] = {}
    for sd in ("A1_S2_Into_S3", "A2_S1_PolPulse_Into_S3", "A3_S3_x_A2_Ballast"):
        g_sd = df_is[(df_is["sub_dir"] == sd) & (df_is["id"].isin(fam_winners))]
        if sd == "A3_S3_x_A2_Ballast":
            g_elig = g_sd[g_sd["is_mdd"] >= -22.0]
            if len(g_elig) == 0:
                g_elig = g_sd
            top_by_subdir[sd] = str(g_elig.sort_values(["is_calmar", "is_cagr"], ascending=[False, False]).iloc[0]["id"])
        else:
            top_by_subdir[sd] = str(g_sd.assign(_obj=g_sd["is_calmar"] + 0.02 * g_sd["is_cagr"]).sort_values("_obj", ascending=False).iloc[0]["id"])
    print(f"[DirA IS-Locked Top Challengers] {top_by_subdir} (Base IS CAGR={res_s3_base['is_cagr']}% Cal={res_s3_base['is_calmar']} MDD={res_s3_base['is_mdd']}%)", flush=True)

    # Unblind ONLY IS-locked family winners onto Full 10Y
    def _run_full_variant(v: dict, cid_out: str | None = None):
        cid_e = cid_out or v["id"]
        k = v["kind"]
        if k == "A1":
            ra_v = {**ra0, "weights": _scale_s3_with_injection(ra0["weights"], v["feat"], v["w"])}
            rb_v = {**rb0, "weights": _scale_s3_with_injection(rb0["weights"], v["feat"], v["w"])} if v["scope"] == "Both" else rb0
            return _run_s3_dual(ra_v, rb_v, w_a0, cid_e, v["sub_dir"], max_t=None, keep_art=True)
        if k == "A2":
            pa_arg = (v["feat"], v["w"], pol_vecs[v["win"]])
            pb_arg = (v["feat"], v["w"], pol_vecs[v["win"]]) if v["scope"] == "Both" else None
            return _run_s3_dual(ra0, rb0, w_a0, cid_e, v["sub_dir"], max_t=None, pulse_a=pa_arg, pulse_b=pb_arg, keep_art=True)
        if k == "A3_CAP_CHAL":
            w_s = float(v["w"])
            lg, dg, nv = blend_multi_rails([(l30_s3, d30_s3, n30_s3, w_s, "S3_SEALED"), (la2, da2, na2, 1.0 - w_s, "A2_CHAL")], cid_e)
            return eng.evaluate_s3_v4_full(store, lg, dg, nv, csi_ret, cid_e, v["sub_dir"]), (lg, dg, nv)
        if k == "A3_CAP_PUREB":
            w_s = float(v["w"])
            lg, dg, nv = blend_multi_rails([(l30_s3, d30_s3, n30_s3, w_s, "S3_SEALED"), (l_a2b_full, d_a2b_full, n_a2b_full, 1.0 - w_s, "A2_PUREB")], cid_e)
            return eng.evaluate_s3_v4_full(store, lg, dg, nv, csi_ret, cid_e, v["sub_dir"]), (lg, dg, nv)
        if k == "A3_3RAIL":
            lg, dg, nv = blend_multi_rails([
                (art_ra0[0], art_ra0[1], art_ra0[2], v["wa"], "RAIL_A"),
                (art_rb0[0], art_rb0[1], art_rb0[2], v["wb"], "RAIL_B"),
                (l_a2b_full, d_a2b_full, n_a2b_full, v["wc"], "A2_PUREB"),
            ], cid_e)
            return eng.evaluate_s3_v4_full(store, lg, dg, nv, csi_ret, cid_e, v["sub_dir"]), (lg, dg, nv)
        sp_sl = {"cid": cid_e, **v}
        lg, dg, nv = run_slot_fusion_a2(store, sig_df, a2_sig_df, gates_a2, sp_sl, max_t=None)
        return eng.evaluate_s3_v4_full(store, lg, dg, nv, csi_ret, cid_e, v["sub_dir"]), (lg, dg, nv)

    ablation_rows = [
        {**res_s3_base, "direction": "BASELINE", "family": "SEALED_BASELINE", "is_locked": True, "status": "SEALED_BASELINE", "note": "Exact 273 legs repro"},
        {**res_a2_base, "direction": "BASELINE", "family": "A2_BALLAST_CHALLENGER", "is_locked": True, "status": "ANCHOR_CHALLENGER", "note": "Exact 224 legs repro"},
    ]
    beat_cids = []
    full_cache: dict[str, tuple[dict, Any]] = {}

    for cid in fam_winners:
        v = vmap[cid]
        res, art = _run_full_variant(v)
        full_cache[cid] = (res, art)

        # Strict non-overfit net-beat bar vs S3_V4_FINAL_SEALED:
        if v["sub_dir"] == "A3_S3_x_A2_Ballast":
            beats_all = (
                res["is_calmar"] > res_s3_base["is_calmar"]
                and res["y10_calmar"] > res_s3_base["y10_calmar"]
                and res["y10_mdd"] >= -22.0
                and res["oos24_calmar"] > res_s3_base["oos24_calmar"]
                and res["oos24_ex_cagr"] >= res_s3_base["oos24_ex_cagr"]
                and res["oos25_ex_cagr"] >= res_s3_base["oos25_ex_cagr"]
                and res["bps80_10y_cagr"] >= res_s3_base["bps80_10y_cagr"]
                and res["ex_top2_10y_cagr"] >= res_s3_base["ex_top2_10y_cagr"]
                and res["era6_beat_csi_cnt"] == 6
            )
        else:
            beats_all = (
                res["is_cagr"] > res_s3_base["is_cagr"]
                and res["is_calmar"] >= res_s3_base["is_calmar"]
                and res["oos24_cagr"] > res_s3_base["oos24_cagr"]
                and res["oos25_cagr"] >= res_s3_base["oos25_cagr"]
                and res["y10_cagr"] > res_s3_base["y10_cagr"]
                and res["y10_calmar"] > res_s3_base["y10_calmar"]
                and res["bps80_10y_cagr"] > res_s3_base["bps80_10y_cagr"]
                and res["ex_top2_10y_cagr"] > res_s3_base["ex_top2_10y_cagr"]
                and res["era6_beat_csi_cnt"] == 6
                and res["tmt_share_pct"] <= 35.0
            )
        status = "CANDIDATE_BEAT" if beats_all else "FALSIFIED_PRUNE"
        if beats_all:
            beat_cids.append(cid)
        ablation_rows.append({
            **res, "direction": v["sub_dir"], "family": v["family"], "is_locked": True,
            "status": status, "note": f"IS-locked w={v['w']}",
        })
        print(
            f"  [{v['sub_dir']:20s}] {cid:36s} | 10Y={res['y10_cagr']:+5.2f}% MDD={res['y10_mdd']:+6.2f}% Cal={res['y10_calmar']:.3f} | "
            f"IS={res['is_cagr']:+5.2f}({res['is_calmar']:.3f}) OOS24={res['oos24_cagr']:+5.2f}({res['oos24_calmar']:.3f}) OOS25={res['oos25_cagr']:+5.2f} | "
            f"80b={res['bps80_10y_cagr']:+5.2f} ex2={res['ex_top2_10y_cagr']:+5.2f} | {status}",
            flush=True,
        )

    # 3. +/-20% Plateau & True Rolling Walk-Forward 2019->2026 on Top Challenger per sub_dir + any beating candidates
    eval_cids = list(dict.fromkeys(list(top_by_subdir.values()) + beat_cids))
    plateau_res: dict[str, dict] = {}
    wf_res: dict[str, dict] = {}

    for cid in eval_cids:
        v = vmap[cid]
        w0 = float(v["w"])
        plat_pts = []
        for mult in (0.8, 0.9, 1.0, 1.1, 1.2):
            wm = min(0.90, max(0.05, round(w0 * mult, 4)))
            vp = {**v, "w": wm}
            if v["kind"] == "A3_3RAIL":
                rem = 1.0 - wm
                r_ab = v["wa"] / (v["wa"] + v["wb"])
                vp["wa"] = round(rem * r_ab, 4)
                vp["wb"] = round(rem * (1.0 - r_ab), 4)
                vp["wc"] = wm
            elif v["kind"] == "A3_SLOT":
                # Perturb hold_days +/-20% around center
                vp["hold_days"] = int(round(v["hold_days"] * mult))
            rp, _ = _run_full_variant(vp, cid_out=f"{cid}_m{mult}")
            beats_10y_cal = rp["y10_calmar"] > res_s3_base["y10_calmar"]
            beats_oos_cal = rp["oos24_calmar"] > res_s3_base["oos24_calmar"]
            beats_oos_ret = rp["oos24_cagr"] > res_s3_base["oos24_cagr"]
            plat_pts.append({
                "mult": mult, "w": wm,
                "y10_ret": rp["y10_ret"], "y10_cagr": rp["y10_cagr"], "y10_mdd": rp["y10_mdd"], "y10_calmar": rp["y10_calmar"],
                "oos24_cagr": rp["oos24_cagr"], "oos24_calmar": rp["oos24_calmar"], "oos24_ex": rp["oos24_ex_cagr"],
                "wr_pct": rp["wr_pct"],
                "beats_sealed_calmar": bool(beats_10y_cal and beats_oos_cal),
                "beats_sealed_ret_oos": bool(rp["y10_cagr"] > res_s3_base["y10_cagr"] and beats_oos_ret),
                "pass": bool(rp["y10_calmar"] >= 1.25 and rp["oos24_ex_cagr"] > 0.0),
            })
        plateau_res[cid] = {
            "points": plat_pts,
            "all_beat_sealed_calmar": all(p["beats_sealed_calmar"] for p in plat_pts),
            "all_beat_sealed_ret": all(p["beats_sealed_ret_oos"] for p in plat_pts),
            "pass_rate_pct": round(float(np.mean([p["pass"] for p in plat_pts]) * 100.0), 1),
        }

        # True expanding Walk-Forward 2019->2026 across family grid
        fam_vars = [x for x in variants if x["family"] == v["family"]]
        if len(fam_vars) == 1:
            fam_vars = [{**v, "w": round(w0 * m, 4), "id": f"{cid}_wf_{m}"} for m in (0.8, 0.9, 1.0, 1.1, 1.2)]
        wf_runs = {}
        for fv in fam_vars:
            _, f_art = _run_full_variant(fv, cid_out=fv["id"])
            wf_runs[fv["w"]] = (f_art[0], f_art[2])

        chosen_w = {}
        wf_r_chunks, wf_c_chunks = [], []
        for yr in range(2019, 2027):
            d_cut = f"{yr - 1}-12-31"
            m_tr = dates_ev <= d_cut
            best_w = fam_vars[0]["w"]
            best_sc = -1e9
            for fv in fam_vars:
                nv_w = wf_runs[fv["w"]][1]
                w_st = wc._window_stats(dates_ev[m_tr], nv_w["ret"].to_numpy(np.float64)[m_tr], csi_ret[m_tr], nv_w["exposure"].to_numpy(np.float64)[m_tr], "2016-01-01", d_cut)
                sc_val = w_st["calmar"] + 0.02 * w_st["cagr_pct"] if v["sub_dir"] != "A3_S3_x_A2_Ballast" else w_st["calmar"]
                if sc_val > best_sc:
                    best_sc = sc_val
                    best_w = fv["w"]
            chosen_w[str(yr)] = best_w
            m_yr = (dates_ev >= f"{yr}-01-01") & (dates_ev <= f"{yr}-12-31")
            wf_r_chunks.append(wf_runs[best_w][1]["ret"].to_numpy(np.float64)[m_yr])
            wf_c_chunks.append(csi_ret[m_yr])

        wf_pr = np.concatenate(wf_r_chunks)
        wf_cr = np.concatenate(wf_c_chunks)
        m_1926 = dates_ev >= "2019-01-01"
        base_pr = n30_s3["ret"].to_numpy(np.float64)[m_1926]
        wf_nav_v = np.cumprod(1.0 + wf_pr)
        base_nav_v = np.cumprod(1.0 + base_pr)
        wf_pk = np.maximum.accumulate(np.r_[1.0, wf_nav_v])
        base_pk = np.maximum.accumulate(np.r_[1.0, base_nav_v])
        wf_mdd = float(np.min(np.r_[1.0, wf_nav_v] / wf_pk - 1.0)) * 100.0
        base_mdd = float(np.min(np.r_[1.0, base_nav_v] / base_pk - 1.0)) * 100.0
        wf_cagr = (float(wf_nav_v[-1]) ** (252.0 / len(wf_pr)) - 1.0) * 100.0
        base_cagr = (float(base_nav_v[-1]) ** (252.0 / len(base_pr)) - 1.0) * 100.0
        wf_cal = wf_cagr / abs(wf_mdd)
        base_cal = base_cagr / abs(base_mdd)

        # Also check OOS 2024-2026 inside WF
        n_o24 = int(np.sum(dates_ev >= "2024-01-01"))
        wf_o24_r = wf_pr[-n_o24:]
        base_o24_r = base_pr[-n_o24:]
        wf_o24_ret = (float(np.prod(1.0 + wf_o24_r)) - 1.0) * 100.0
        base_o24_ret = (float(np.prod(1.0 + base_o24_r)) - 1.0) * 100.0

        wf_beats = bool(wf_cagr > base_cagr and wf_cal > base_cal and wf_o24_ret > base_o24_ret)
        wf_res[cid] = {
            "chosen_w_by_year": chosen_w,
            "wf_2019_2026_ret_pct": round((float(wf_nav_v[-1]) - 1.0) * 100.0, 2),
            "wf_2019_2026_cagr": round(wf_cagr, 2),
            "wf_2019_2026_mdd": round(wf_mdd, 2),
            "wf_2019_2026_calmar": round(wf_cal, 3),
            "wf_oos24_ret_pct": round(wf_o24_ret, 2),
            "base_2019_2026_ret_pct": round((float(base_nav_v[-1]) - 1.0) * 100.0, 2),
            "base_2019_2026_cagr": round(base_cagr, 2),
            "base_2019_2026_mdd": round(base_mdd, 2),
            "base_2019_2026_calmar": round(base_cal, 3),
            "base_oos24_ret_pct": round(base_o24_ret, 2),
            "wf_beats_sealed": wf_beats,
        }
        del wf_runs
        gc.collect()

    # Determine final verdicts per sub-direction (A1, A2, A3) and overall Direction A
    approved_id = None
    for cid in beat_cids:
        v = vmap[cid]
        pl_ok = plateau_res[cid]["all_beat_sealed_calmar"] if v["sub_dir"] == "A3_S3_x_A2_Ballast" else plateau_res[cid]["all_beat_sealed_ret"]
        if pl_ok and wf_res[cid]["wf_beats_sealed"]:
            approved_id = cid
            for r in ablation_rows:
                if r["config_id"] == cid:
                    r["status"] = "UPGRADE_APPROVED"
            break

    sub_verdicts = {}
    for sd in ("A1_S2_Into_S3", "A2_S1_PolPulse_Into_S3", "A3_S3_x_A2_Ballast"):
        sd_beats = [c for c in beat_cids if vmap[c]["sub_dir"] == sd and c == approved_id]
        sub_verdicts[sd] = {
            "verdict": "UPGRADE_APPROVED" if sd_beats else "FALSIFIED_PRUNE_KEEP_SEALED",
            "top_is_challenger": top_by_subdir[sd],
            "top_metrics": [r for r in ablation_rows if r["config_id"] == top_by_subdir[sd]][0],
            "plateau": plateau_res[top_by_subdir[sd]],
            "walk_forward": wf_res[top_by_subdir[sd]],
        }

    overall_verdict = "UPGRADE_APPROVED" if approved_id else "FALSIFIED_PRUNE_KEEP_SEALED"
    if approved_id:
        _, win_art = full_cache[approved_id]
        win_legs, _, win_nav = win_art[0], win_art[1], win_art[2]
        win_legs.to_csv(OUT_DIR / "s3_upgraded_trades_10y.csv", index=False)
        win_nav_out = win_nav.copy()
        win_nav_out["port_ret"] = win_nav_out["ret"]
        win_nav_out["csi300_ret"] = csi_ret
        win_nav_out["csi300_nav"] = np.cumprod(1.0 + csi_ret)
        win_nav_out.to_parquet(OUT_DIR / "s3_upgraded_daily_nav.parquet", index=False)

    out_obj = {
        "verdict": overall_verdict,
        "approved_id": approved_id,
        "s3_repro_exact": bool(s3_exact),
        "a2_repro_exact": bool(a2_exact),
        "baseline_s3": res_s3_base,
        "baseline_a2": res_a2_base,
        "sub_verdicts": sub_verdicts,
        "top_by_subdir": top_by_subdir,
        "plateau": plateau_res,
        "walk_forward": wf_res,
        "ablation_rows": ablation_rows,
        "all_is_grid_count": int(len(is_records)),
        "peak_rss_mb": rss_mb(),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    save_json(OUT_DIR / "_dir_a_results.json", out_obj)
    pd.DataFrame(ablation_rows).to_csv(OUT_DIR / "_dir_a_ablation.csv", index=False)
    print(f"[DirA DONE] verdict={overall_verdict} approved={approved_id} peak_rss={rss_mb()} MB ({out_obj['elapsed_sec']}s)", flush=True)
    return out_obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="run", choices=["build-cache", "run"])
    ap.add_argument("--sig-parquet", default=str(S3_SEAL_DIR / "_cache_s3_v4_signals.parquet"))
    ap.add_argument("--extra-parquet", default=str(OUT_DIR / "_cache_dir_a_extra.parquet"))
    ap.add_argument("--cutoff-date", default=None)
    args = ap.parse_args()

    if args.phase == "build-cache":
        build_dir_a_extra_cache(Path(args.sig_parquet), Path(args.extra_parquet), cutoff_date=args.cutoff_date)
    else:
        run_dir_a_experiments()


if __name__ == "__main__":
    main()
