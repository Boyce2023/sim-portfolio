#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_wave3_assets.py — Build Wave 3 Compact Pools (ERBO + 20cm IS/VAL) & Unified 6-Strategy PX Hub.

Strictly isolated subprocess stages so Peak RSS < 1800 MB in EVERY process.
Read-only on all upstream/Wave2A/Wave2B directories; zero yfinance (D12); SQLite ?mode=ro.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import pickle
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

W3_DIR = Path(__file__).resolve().parent
COEV_DIR = W3_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
V33_DIR = COEV_DIR.parent / "v33_e2_e3_swing_fusion_20261203"
CACHE_DIR = W3_DIR / "_cache"
TMP_DIR = Path("/tmp/w3_tmp")

for _p in (str(COEV_DIR), str(W2_DIR), str(COEV_DIR / "track_e2_coev"), str(COEV_DIR / "track_e3_coev"),
           str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _keep_cols(df: pd.DataFrame) -> list[str]:
    """Select all columns needed for Wave 2A scorecards, gates, regime analysis, and causal exit outcomes."""
    keep = {
        "sig_date", "code", "ticker", "pit_name", "best_theme", "sig_ti",
        "t1_date", "t1_tox_blocked", "t0_sell_c_str", "t0_p_in", "t1_p_in", "t1_buyable_open",
        "is_5d_eod_ret", "is_5d_t1o_ret",
        "w1a_sc_final", "w1a_sc_t1o", "w1a_sc_inst", "w1a_sc_inst_t1o", "w1a_tie_coev",
    }
    prefixes = ("thm_", "t1o_", "f_", "d9_", "d11_")
    extra = {
        "d1_amt_yi", "d1_fmv_yi", "d1_pos180", "d1_pos60", "d1_ret1", "d1_ret3", "d1_ret5",
        "d1_ret10", "d1_ret20", "d1_ret60", "d1_real_turn", "d1_bias_ma20", "d1_clv",
        "d1_lower_shadow", "d1_upper_shadow", "d1_clx_mine", "d2_hr10_t", "d2_hr10_min5",
        "d2_hr10_min10", "d2_hr30_t", "d2_is_20cm", "d2_days_listed", "d3_lhasa_max_10d",
        "d4_c_sec_score", "d4_sw2_dd120", "d4_sw2_r1", "d4_sw2_r5", "d4_sw2_r20",
        "d5_inst3_t1", "d6_s5a_strict", "d6_us_scissor_20d", "d6_us_scissor_60d",
        "d7_th_rk_r5", "d7_th_zt_3d", "d8_xq_crowd_trap",
    }
    keep |= extra
    return [c for c in df.columns if c in keep or c.startswith(prefixes)]


def _shrink_f64_to_32(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    f64_keep = {"t0_p_in", "t1_p_in", "w1a_tie_coev", "is_5d_eod_ret", "is_5d_t1o_ret"}
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]) and out[c].dtype == np.float64 and c not in f64_keep:
            out[c] = out[c].astype(np.float32)
    return out


def stage_hub(cutoff: str) -> None:
    import _zflib_core as zc
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    hub = zc.build_shared_pit_hub(start_slice="2020-01-02", end_cutoff=cutoff, include_bj=True)
    gc.collect()
    pa.default_memory_pool().release_unused()
    with open(TMP_DIR / f"hub_{cutoff}.pkl", "wb") as f:
        pickle.dump(hub, f, protocol=pickle.HIGHEST_PROTOCOL)
    alt_keys = [
        "N", "T", "ac_ff", "board_id", "c2j", "codes", "d2i", "dates",
        "days_listed", "hr10_pit", "ht", "is_st", "is_zt", "ret1", "touched_zt", "zt_streak",
    ]
    with open(TMP_DIR / f"hub_altmin_{cutoff}.pkl", "wb") as f:
        pickle.dump({k: hub[k] for k in alt_keys}, f, protocol=pickle.HIGHEST_PROTOCOL)
    thm_keys = [
        "N", "T", "ac_ff", "ah_u", "al_u", "amt", "ao", "board_id", "c2j", "codes",
        "cs_rank_pct", "d2i", "dates", "ht", "is_20_mat", "is_st", "is_zt", "macro",
        "mkt_ew_ret", "ret1", "sw2_n_liq", "sw2_names", "sw2_r5", "unk2", "zt_streak",
        "float_mv", "mkt_max_streak", "mkt_zt_tot", "sw1", "sw1_names", "sw2",
        "sw2_zt5", "us_s4_sw1_cid", "us_s4_sw2_cid", "yest_zt20_open_prem", "zb20_rate", "zt_20_cnt",
    ]
    with open(TMP_DIR / f"hub_thmmin_{cutoff}.pkl", "wb") as f:
        pickle.dump({k: hub[k] for k in thm_keys}, f, protocol=pickle.HIGHEST_PROTOCOL)
    fwd_keys = [
        "T", "N", "d2i", "c2j", "dates", "tox_dt_by_code", "reg_dt_by_code",
        "sellable_close_strict", "ac_ff", "ao", "buyable_open", "ht", "ah_u", "al_u",
        "is_zt", "sellable_open", "sellable_close_nonldt", "is_locked_dt",
    ]
    with open(TMP_DIR / f"hub_fwdmin_{cutoff}.pkl", "wb") as f:
        pickle.dump({k: hub[k] for k in fwd_keys}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(TMP_DIR / f"cal_{cutoff}.pkl", "wb") as f:
        pickle.dump({"dates": hub["dates"], "d2i": hub["d2i"]}, f, protocol=pickle.HIGHEST_PROTOCOL)
    r = rss_mb()
    print(f"[stage_hub {cutoff}] RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_alt(cutoff: str) -> None:
    import _zflib_alt_themes as za
    with open(TMP_DIR / f"hub_altmin_{cutoff}.pkl", "rb") as f:
        hub_min = pickle.load(f)
    alt = za.build_alt_theme_context(hub_min, end_cutoff=cutoff)
    gc.collect()
    pa.default_memory_pool().release_unused()
    with open(TMP_DIR / f"alt_{cutoff}.pkl", "wb") as f:
        pickle.dump(alt, f, protocol=pickle.HIGHEST_PROTOCOL)
    r = rss_mb()
    print(f"[stage_alt {cutoff}] RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_raw_swing(cutoff: str) -> None:
    from build_e2_pool import build_raw_e2_candidates
    from build_e3_pool import build_raw_e3_candidates
    with open(TMP_DIR / f"hub_{cutoff}.pkl", "rb") as f:
        hub = pickle.load(f)
    with open(TMP_DIR / f"alt_{cutoff}.pkl", "rb") as f:
        alt = pickle.load(f)
    env = {"hub": hub, "alt": alt}
    max_dt = "2025-06-30" if cutoff == "2026-12-02" else cutoff

    raw_e2 = build_raw_e2_candidates(env)
    raw_e2 = raw_e2[raw_e2["sig_date"].astype(str) <= max_dt].sort_values(["sig_date", "code"]).reset_index(drop=True)
    raw_e2.to_parquet(TMP_DIR / f"raw_erbo_{cutoff}.parquet", index=False, compression="zstd")
    del raw_e2
    gc.collect()

    raw_e3 = build_raw_e3_candidates(env)
    raw_e3 = raw_e3[raw_e3["sig_date"].astype(str) <= max_dt].sort_values(["sig_date", "code"]).reset_index(drop=True)
    raw_e3.to_parquet(TMP_DIR / f"raw_20cm_{cutoff}.parquet", index=False, compression="zstd")
    r = rss_mb()
    print(f"[stage_raw_swing {cutoff}] RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_zflib_one(cutoff: str, track: str, lo: str = "", hi: str = "") -> None:
    from _zflib_core import assert_zero_fin_compliance
    from _wave2_pool_helpers import enrich_chunked_pure
    from build_e2_pool import add_e2_specific_factors
    from build_e3_pool import add_e3_specific_factors

    with open(TMP_DIR / f"hub_{cutoff}.pkl", "rb") as f:
        hub = pickle.load(f)
    with open(TMP_DIR / f"alt_{cutoff}.pkl", "rb") as f:
        alt = pickle.load(f)
    env = {"hub": hub, "alt": alt}

    raw = pd.read_parquet(TMP_DIR / f"raw_{track}_{cutoff}.parquet")
    if lo:
        raw = raw[raw["sig_date"].astype(str) >= lo]
    if hi:
        raw = raw[raw["sig_date"].astype(str) <= hi]
    raw = raw.reset_index(drop=True)
    mode = "e2" if track == "erbo" else "e3"
    spec_fn = add_e2_specific_factors if track == "erbo" else add_e3_specific_factors

    ds = raw["sig_date"].astype(str)
    qt = ds.str[:7] if lo.startswith("2024-10") or lo.startswith("2024-11") or lo.startswith("2024-12") else (ds.str[:4] + "-Q" + (((ds.str[5:7].astype(int) - 1) // 3) + 1).astype(str))
    parts_p = TMP_DIR / f"zflib_{track}_{cutoff}.parts.json"
    parts = json.loads(parts_p.read_text()) if parts_p.exists() else []
    for k, g in raw.groupby(qt, sort=True):
        enr, cat = enrich_chunked_pure(g.reset_index(drop=True), env, mode=mode, chunk_size=800)
        enr, _ = spec_fn(enr, env, cat)
        assert_zero_fin_compliance(enr, allow_inst_holdings=False)
        p_out = TMP_DIR / f"zflib_{track}_{k}_{cutoff}.parquet"
        enr.to_parquet(p_out, index=False, compression="zstd")
        if str(p_out) not in parts:
            parts.append(str(p_out))
        del enr, cat
        gc.collect()
        pa.default_memory_pool().release_unused()
    parts_p.write_text(json.dumps(sorted(set(parts))))
    r = rss_mb()
    print(f"[stage_zflib_one {track} {cutoff} {lo}..{hi}] parts={len(parts)} | RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_fwd_one(cutoff: str, track: str) -> None:
    from _pool_utils import attach_causal_fwd_paths
    with open(TMP_DIR / f"hub_fwdmin_{cutoff}.pkl", "rb") as f:
        hub_f = pickle.load(f)
    env_f = {"hub": hub_f}
    parts = json.loads((TMP_DIR / f"zflib_{track}_{cutoff}.parts.json").read_text())
    for p in parts:
        df = pd.read_parquet(p)
        df = attach_causal_fwd_paths(df, env_f)
        df.to_parquet(p, index=False, compression="zstd")
        del df
        gc.collect()
        pa.default_memory_pool().release_unused()
    r = rss_mb()
    print(f"[stage_fwd_one {track} {cutoff}] parts={len(parts)} | RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_inst_subhist(cutoff: str) -> None:
    import astock_theme_thermometer_bridge as thm_br
    from _wave2_pool_helpers import attach_whitelisted_inst

    for track in ("erbo", "20cm"):
        parts = json.loads((TMP_DIR / f"zflib_{track}_{cutoff}.parts.json").read_text())
        for p in parts:
            df = pd.read_parquet(p)
            df, _ = attach_whitelisted_inst(df, end_cutoff=cutoff)
            df.to_parquet(p, index=False, compression="zstd")
            del df
            gc.collect()

    with open(TMP_DIR / f"hub_altmin_{cutoff}.pkl", "rb") as f:
        hub_min = pickle.load(f)
    with open(TMP_DIR / f"alt_{cutoff}.pkl", "rb") as f:
        alt = pickle.load(f)
    alt_lite = {"zt_tape_map": alt["zt_tape_map"], "name_tl": alt["name_tl"]}
    del alt
    gc.collect()
    sub_hist = thm_br._build_zero_fin_sub_theme_map(hub_min, alt_lite, cutoff)
    with open(TMP_DIR / f"thm_min_{cutoff}.pkl", "wb") as f:
        pickle.dump({"sub_hist": sub_hist, **alt_lite}, f, protocol=pickle.HIGHEST_PROTOCOL)
    r = rss_mb()
    print(f"[stage_inst_subhist {cutoff}] RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_thm_hs(cutoff: str) -> None:
    import astock_theme_thermometer_bridge as thm_br
    with open(TMP_DIR / f"hub_thmmin_{cutoff}.pkl", "rb") as f:
        hub_thmmin = pickle.load(f)
    with open(TMP_DIR / f"thm_min_{cutoff}.pkl", "rb") as f:
        thm_min = pickle.load(f)
    hs = thm_br.build_heat_and_sub_matrices(hub_thmmin, thm_min["sub_hist"], cutoff)
    with open(TMP_DIR / f"hs_{cutoff}.pkl", "wb") as f:
        pickle.dump(hs, f, protocol=pickle.HIGHEST_PROTOCOL)
    r = rss_mb()
    print(f"[stage_thm_hs {cutoff}] RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_thm_core(cutoff: str) -> None:
    import astock_theme_thermometer_bridge as thm_br
    from _thm_attach import _resolve_fc_themes
    from _zflib_core import assert_zero_fin_compliance

    with open(TMP_DIR / f"hub_thmmin_{cutoff}.pkl", "rb") as f:
        hub = pickle.load(f)
    with open(TMP_DIR / f"thm_min_{cutoff}.pkl", "rb") as f:
        thm_min = pickle.load(f)
    with open(TMP_DIR / f"hs_{cutoff}.pkl", "rb") as f:
        hs = pickle.load(f)
    dyn = thm_br._build_dynamic_kpl_zt(hub, cutoff)
    us_ctx = thm_br.load_us_dual_ctx(cutoff)

    env_light = {"hub": hub, "alt": {"zt_tape_map": thm_min["zt_tape_map"], "name_tl": thm_min["name_tl"]}}
    thm_ctx = {
        "end_cutoff": cutoff, "env": env_light, "own_env": False,
        "dyn": dyn, "hs": hs, "us_ctx": us_ctx, "flash_avail": np.zeros(hub["T"], dtype=np.int8),
    }
    gc.collect()
    pa.default_memory_pool().release_unused()

    d2i, c2j, dates, T = hub["d2i"], hub["c2j"], hub["dates"], hub["T"]
    name_tl = thm_min["name_tl"]

    for track in ("erbo", "20cm"):
        parts = json.loads((TMP_DIR / f"zflib_{track}_{cutoff}.parts.json").read_text())
        core_parts = []
        for idx_p, p in enumerate(parts):
            df_zf = pd.read_parquet(p)
            thm_df, _ = thm_br.attach_thermometer_features(
                df_zf[["sig_date", "code", "ticker"]].copy(),
                thm_ctx, env=env_light, include_flash_dedup=False, allow_inst_holdings=True,
            )
            assert len(thm_df) == len(df_zf), f"Row mismatch: {len(thm_df)} vs {len(df_zf)}"
            new_cols = [c for c in thm_df.columns if c not in df_zf.columns]
            df_m = pd.concat([df_zf, thm_df[new_cols]], axis=1)
            assert_zero_fin_compliance(df_m, allow_inst_holdings=True)
            cp = TMP_DIR / f"core_{track}_p{idx_p}_{cutoff}.parquet"
            df_m.to_parquet(cp, index=False, compression="zstd")

            n = len(df_m)
            d_arr = df_m["sig_date"].astype(str).str[:10].to_numpy()
            c_arr = df_m["code"].astype(str).str[:6].str.zfill(6).to_numpy()
            names_clean, prim_fn, t0_l, t1_l = [""] * n, [""] * n, [""] * n, [""] * n
            for i in range(n):
                t0_dt, c6 = str(d_arr[i]), str(c_arr[i])
                ti = d2i.get(t0_dt, -1)
                j = c2j.get(c6, -1)
                t0_l[i] = t0_dt
                t1_l[i] = str(dates[ti + 1]) if (0 <= ti and ti + 1 < T) else ""
                if j >= 0:
                    tl = name_tl.get(j)
                    if tl is not None:
                        idx_nm = int(np.searchsorted(tl[0], ti, side="right")) - 1
                        if idx_nm >= 0:
                            nm_raw = str(tl[1][idx_nm]).replace("Ａ", "A").strip()
                            cn_s = nm_raw.replace("*ST", "").replace("ST", "").strip()
                            names_clean[i] = cn_s if len(cn_s) >= 3 else nm_raw
                    if ti >= 0:
                        fn_list, _ = _resolve_fc_themes(c6, ti, t0_dt, dyn)
                        if fn_list:
                            prim_fn[i] = max(fn_list, key=lambda f: (dyn["fine_zt"][ti][f], sum(dyn["fine_zt"][t][f] for t in range(max(0, ti - 4), ti + 1))))
            fp = TMP_DIR / f"flash_in_{track}_p{idx_p}_{cutoff}.pkl"
            with open(fp, "wb") as fpk:
                pickle.dump({"names_clean": names_clean, "primary_themes_fn": prim_fn, "t0_dates": t0_l, "t1_dates": t1_l}, fpk, protocol=pickle.HIGHEST_PROTOCOL)
            core_parts.append((str(cp), str(fp)))
            del df_zf, thm_df, df_m
            gc.collect()
        (TMP_DIR / f"core_{track}_{cutoff}.parts.json").write_text(json.dumps(core_parts))

    r = rss_mb()
    print(f"[stage_thm_core {cutoff}] RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_flash_batch(cutoff: str, track: str, p_idx: int, split_idx: int = -1, n_splits: int = 1) -> None:
    import astock_theme_thermometer_bridge as thm_br
    from _thm_flash_dedup import compute_flash_features_dual_ts
    from _zflib_core import assert_zero_fin_compliance
    from scorecards_e2 import compute_e2_scorecards
    from scorecards_e3 import compute_e3_scorecards

    out_pq = TMP_DIR / f"comp_{track}_p{p_idx}_{cutoff}.parquet"
    if out_pq.exists():
        return
    with open(TMP_DIR / f"cal_{cutoff}.pkl", "rb") as fc:
        cal = pickle.load(fc)
    dates, d2i = cal["dates"], cal["d2i"]
    flash_avail = thm_br.load_flash_daily_avail(dates, cutoff)
    pa.default_memory_pool().release_unused()

    core_parts = json.loads((TMP_DIR / f"core_{track}_{cutoff}.parts.json").read_text())
    w1a_sc_fn = compute_e2_scorecards if track == "erbo" else compute_e3_scorecards
    w1a_prefix = "sc_e2" if track == "erbo" else "sc_e3"

    cp_s, fp_s = core_parts[p_idx]
    df_c = pd.read_parquet(cp_s)
    with open(fp_s, "rb") as fp:
        fin = pickle.load(fp)

    if n_splits > 1 and split_idx >= 0:
        # Partition by unique stock name so each subprocess scans <= ~450 stocks!
        uniq_names = sorted(set(fin["names_clean"]))
        name_to_bucket = {nm: (i * n_splits) // max(1, len(uniq_names)) for i, nm in enumerate(uniq_names)}
        idxs = [i for i, nm in enumerate(fin["names_clean"]) if name_to_bucket[nm] == split_idx]
        df_c = df_c.iloc[idxs].copy().reset_index(drop=True)
        names_c = [fin["names_clean"][i] for i in idxs]
        prim_c = [fin["primary_themes_fn"][i] for i in idxs]
        t0_c = [fin["t0_dates"][i] for i in idxs]
        t1_c = [fin["t1_dates"][i] for i in idxs]
        sub_pq = TMP_DIR / f"comp_{track}_p{p_idx}_b{split_idx}of{n_splits}_{cutoff}.parquet"
    else:
        names_c = fin["names_clean"]
        prim_c = fin["primary_themes_fn"]
        t0_c = fin["t0_dates"]
        t1_c = fin["t1_dates"]
        sub_pq = out_pq

    if len(df_c) == 0:
        _shrink_f64_to_32(df_c.iloc[:0]).to_parquet(sub_pq, index=False)
        return

    fn_dict = compute_flash_features_dual_ts(
        names_c, prim_c, t0_c, t1_c,
        dates, d2i, flash_avail, cutoff,
    )
    fn_df = pd.DataFrame({nm: arr.astype(np.float32) for nm, arr in fn_dict.items()}, index=df_c.index)
    ov = [c for c in fn_df.columns if c in df_c.columns]
    if ov:
        df_c = df_c.drop(columns=ov)
    full = pd.concat([df_c, fn_df], axis=1)
    assert_zero_fin_compliance(full, allow_inst_holdings=True)

    p0 = full["t0_p_in"].to_numpy(float)
    p1 = full["t1_p_in"].to_numpy(float)
    p5 = full["f_ac_5"].to_numpy(float)
    full["is_5d_eod_ret"] = np.where((p0 > 0) & np.isfinite(p5) & (full["f_ht_5"] == 1), p5 / np.maximum(p0, 1e-6) - 1.0, np.nan)
    full["is_5d_t1o_ret"] = np.where((p1 > 0) & np.isfinite(p5) & (full["f_ht_5"] == 1) & (full["t1_buyable_open"] == 1), p5 / np.maximum(p1, 1e-6) - 1.0, np.nan)

    w1a_df = w1a_sc_fn(full)
    full["w1a_sc_final"] = w1a_df[f"{w1a_prefix}_final"].to_numpy(np.float32)
    full["w1a_sc_t1o"] = w1a_df[f"{w1a_prefix}_t1o_final"].to_numpy(np.float32)
    full["w1a_sc_inst"] = w1a_df[f"{w1a_prefix}_inst_final"].to_numpy(np.float32)
    full["w1a_sc_inst_t1o"] = w1a_df[f"{w1a_prefix}_inst_t1o_final"].to_numpy(np.float32)
    full["w1a_tie_coev"] = w1a_df["tie_coev"].to_numpy(np.float32)

    kcols = _keep_cols(full)
    comp = _shrink_f64_to_32(full[kcols].copy())
    comp.to_parquet(sub_pq, index=False, compression="zstd")
    r = rss_mb()
    print(f"[stage_flash_batch {track} {cutoff} p{p_idx} b={split_idx}/{n_splits}] rows={len(comp)} | RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_flash_merge(cutoff: str, track: str) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    core_parts = json.loads((TMP_DIR / f"core_{track}_{cutoff}.parts.json").read_text())
    dfs = [pd.read_parquet(TMP_DIR / f"comp_{track}_p{idx}_{cutoff}.parquet") for idx in range(len(core_parts))]
    df_all = pd.concat(dfs, ignore_index=True).sort_values(["sig_date", "code"]).reset_index(drop=True)
    del dfs
    gc.collect()
    if cutoff == "2026-12-02":
        m_is = df_all["sig_date"].astype(str) <= "2023-12-31"
        p_is = CACHE_DIR / f"pool_{track}_is.parquet"
        p_va = CACHE_DIR / f"pool_{track}_val.parquet"
        df_all.loc[m_is].to_parquet(p_is, index=False, compression="zstd")
        df_all.loc[~m_is].to_parquet(p_va, index=False, compression="zstd")
        vt_src = W2_DIR / ("track_erbo_thermo/_cache/w2_erbo_vault_locked.parquet" if track == "erbo" else "track_20cm_thermo/_cache/w2_20cm_vault_locked.parquet")
        vt_df = pd.read_parquet(vt_src, columns=[c for c in df_all.columns])
        vt_df = _shrink_f64_to_32(vt_df).sort_values(["sig_date", "code"]).reset_index(drop=True)
        p_vt = CACHE_DIR / f"pool_{track}_vault.parquet"
        vt_df.to_parquet(p_vt, index=False, compression="zstd")
        for p in (p_is, p_va, p_vt):
            sz = p.stat().st_size / 1e6
            assert sz < 45.0, f"Cache file >=45MB: {p.name} ({sz:.1f}MB)"
        print(f"[stage_flash_merge {track} {cutoff}] IS={len(df_all[m_is])}({p_is.stat().st_size/1e6:.1f}MB) VAL={len(df_all[~m_is])}({p_va.stat().st_size/1e6:.1f}MB) VAULT={len(vt_df)}({p_vt.stat().st_size/1e6:.1f}MB) | RSS={rss_mb()} MB", flush=True)
    else:
        p_tr = CACHE_DIR / f"trunc_{track}_{cutoff.replace('-','')}.parquet"
        df_all.to_parquet(p_tr, index=False, compression="zstd")
        sz = p_tr.stat().st_size / 1e6
        assert sz < 49.5, f"Trunc file >=49.5MB: {p_tr.name} ({sz:.1f}MB)"
        print(f"[stage_flash_merge {track} {cutoff}] TRUNC={len(df_all)}({sz:.1f}MB) | RSS={rss_mb()} MB", flush=True)
    assert rss_mb() < 1800.0, f"RSS exceeded 1800: {rss_mb()}"


def stage_build_px_hub(cutoff: str) -> None:
    """Build unified px_hub covering ALL tickers in S1..S4 (Wave2B) + ERBO + 20cm (Wave2A), saved in /tmp/w3_tmp/."""
    t0 = time.time()
    sys.path.insert(0, str(V33_DIR))
    import _data_hub as dh  # read-only constants

    tks: set[str] = set()
    if cutoff == "2024-12-31":
        for fam in ("s1", "s2", "s3", "s4"):
            p = W2B_DIR / "_cache" / f"trunc_{fam}_20241231.parquet"
            tks.update(pd.read_parquet(p, columns=["ticker"])["ticker"].astype(str).tolist())
        for track in ("erbo", "20cm"):
            p = CACHE_DIR / f"trunc_{track}_20241231.parquet"
            tks.update(pd.read_parquet(p, columns=["ticker"])["ticker"].astype(str).tolist())
    else:
        for fam in ("s1", "s2", "s3", "s4"):
            for split in ("isval", "vault"):
                p = W2B_DIR / "_cache" / f"pool_{fam}_{split}.parquet"
                tks.update(pd.read_parquet(p, columns=["ticker"])["ticker"].astype(str).tolist())
        for track in ("erbo", "20cm"):
            for split in ("is", "val", "vault"):
                p = CACHE_DIR / f"pool_{track}_{split}.parquet"
                if p.exists():
                    tks.update(pd.read_parquet(p, columns=["ticker"])["ticker"].astype(str).tolist())
    cand_tks = sorted(t for t in tks if dh._classify_board_id(t) in (1, 2, 3))
    tk_set = set(cand_tks)
    t_cut = pd.Timestamp("2019-06-01")
    t_end = pd.Timestamp(cutoff)

    try:
        pa.set_memory_pool(pa.system_memory_pool())
    except Exception:
        pass

    # Pass 1: collect exact sorted date axis using minimal columns (RSS < 150 MB)
    all_dates_set: set[str] = set()
    for p in (dh.AD_PARQ, dh.DELIST_PARQ):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=300_000, columns=["date", "ticker"]):
            df_b = batch.to_pandas()
            m_d = (df_b["date"] >= t_cut) & (df_b["date"] <= t_end)
            if p == dh.AD_PARQ:
                if m_d.any():
                    all_dates_set.update(pd.to_datetime(df_b.loc[m_d, "date"].unique()).strftime("%Y-%m-%d").tolist())
            else:
                m_d &= df_b["ticker"].isin(tk_set)
                if m_d.any():
                    all_dates_set.update(pd.to_datetime(df_b.loc[m_d, "date"].unique()).strftime("%Y-%m-%d").tolist())
        pa.default_memory_pool().release_unused()

    dates = np.array(sorted(all_dates_set), dtype="<U10")
    tickers = np.array(cand_tks, dtype=str)
    codes = np.array([t[:6] for t in tickers], dtype="<U6")
    T, M = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2m = {str(t): m for m, t in enumerate(tickers)}
    c2m = {str(c): m for m, c in enumerate(codes)}

    # Pass 2: stream batches directly into float32 (T, M) matrices with keep='first' semantics
    open_raw = np.full((T, M), np.nan, dtype=np.float32)
    high_raw = np.full((T, M), np.nan, dtype=np.float32)
    low_raw = np.full((T, M), np.nan, dtype=np.float32)
    close_raw = np.full((T, M), np.nan, dtype=np.float32)
    ac = np.full((T, M), np.nan, dtype=np.float32)
    qfq = np.full((T, M), np.nan, dtype=np.float32)
    ht = np.zeros((T, M), dtype=bool)
    seen = np.zeros((T, M), dtype=bool)

    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "qfq_factor"]
    for p in (dh.AD_PARQ, dh.DELIST_PARQ):
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=200_000, columns=cols):
            df_b = batch.to_pandas()
            df_b = df_b[(df_b["date"] >= t_cut) & (df_b["date"] <= t_end) & df_b["ticker"].isin(tk_set)]
            if df_b.empty:
                continue
            df_b["date_s"] = pd.to_datetime(df_b["date"]).dt.strftime("%Y-%m-%d")
            df_b = df_b.drop_duplicates(["ticker", "date_s"], keep="first")
            ti = df_b["date_s"].map(d2i).to_numpy(np.int32)
            tm = df_b["ticker"].map(t2m).to_numpy(np.int32)
            mask = ~seen[ti, tm]
            if not mask.any():
                continue
            ti = ti[mask]
            tm = tm[mask]
            seen[ti, tm] = True
            op_v = df_b["open"].to_numpy(np.float32)[mask]
            hi_v = df_b["high"].to_numpy(np.float32)[mask]
            lo_v = df_b["low"].to_numpy(np.float32)[mask]
            cl_v = df_b["close"].to_numpy(np.float32)[mask]
            ac_v = df_b["adj_close"].to_numpy(np.float32)[mask]
            qf_v = df_b["qfq_factor"].to_numpy(np.float32)[mask]
            vl_v = df_b["volume"].to_numpy(np.float32)[mask]
            na_q = (~np.isfinite(qf_v)) | (qf_v <= 0)
            if na_q.any():
                qf_v = np.where(na_q, 1.0, qf_v).astype(np.float32)
                ac_v = np.where(na_q, cl_v, ac_v).astype(np.float32)
            open_raw[ti, tm] = op_v
            high_raw[ti, tm] = hi_v
            low_raw[ti, tm] = lo_v
            close_raw[ti, tm] = cl_v
            ac[ti, tm] = ac_v
            qfq[ti, tm] = qf_v
            ht[ti, tm] = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(vl_v) & (vl_v > 0) & np.isfinite(op_v) & (op_v > 0)
        pa.default_memory_pool().release_unused()
    del seen
    gc.collect()

    ao = np.where(ht & (qfq > 0), open_raw / qfq, np.nan).astype(np.float32)
    ah = np.where(ht & (qfq > 0), high_raw / qfq, np.nan).astype(np.float32)
    al = np.where(ht & (qfq > 0), low_raw / qfq, np.nan).astype(np.float32)
    ac_ff = np.where(ht & np.isfinite(ac) & (ac > 0), ac, np.nan).astype(np.float32)
    for t_idx in range(1, T):
        m_na = np.isnan(ac_ff[t_idx])
        if m_na.any():
            ac_ff[t_idx, m_na] = ac_ff[t_idx - 1, m_na]
    pac = np.vstack([np.full((1, M), np.nan, dtype=np.float32), ac_ff[:-1]])
    ref_prev_c = pac * qfq

    is_st_i8 = np.full((T, M), -1, dtype=np.int8)
    pf_val = pq.ParquetFile(dh.VAL_PARQ)
    for batch in pf_val.iter_batches(batch_size=200_000, columns=["date", "ticker", "isST"]):
        vb = batch.to_pandas()
        vb = vb[(vb["date"] >= "2019-06-01") & (vb["date"] <= cutoff) & vb["ticker"].isin(tk_set)]
        if vb.empty:
            continue
        v_ti = vb["date"].map(d2i).to_numpy()
        v_tm = vb["ticker"].map(t2m).to_numpy()
        ok_v = pd.notna(v_ti) & pd.notna(v_tm) & pd.notna(vb["isST"].to_numpy())
        if ok_v.any():
            is_st_i8[v_ti[ok_v].astype(np.int32), v_tm[ok_v].astype(np.int32)] = (vb.loc[ok_v, "isST"].to_numpy(np.float32) > 0.5).astype(np.int8)
    pa.default_memory_pool().release_unused()
    for t_idx in range(1, T):
        m_na = is_st_i8[t_idx] < 0
        if m_na.any():
            is_st_i8[t_idx, m_na] = is_st_i8[t_idx - 1, m_na]
    is_st = is_st_i8 > 0
    del is_st_i8
    gc.collect()
    if cutoff > "2026-11-26":
        st_j = json.loads(dh.ST_UNIV_JSON.read_text(encoding="utf-8"))
        st_codes = {str(x)[-6:].zfill(6) for x in st_j.get("codes", [])}
        st_m = np.array([c in st_codes for c in codes], dtype=bool)
        is_st[dates > "2026-11-26", :] |= st_m[None, :]

    board_id = np.array([dh._classify_board_id(str(t)) for t in tickers], dtype=np.int8)
    is_20_mat = (board_id[None, :] == 3) | ((board_id[None, :] == 2) & (dates[:, None] >= "2020-08-24"))
    lim_v3 = np.where(is_st, 0.05, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)
    st_lim_e = np.where((~is_20_mat) & (dates[:, None] < "2026-07-06"), 0.05, np.where(is_20_mat, 0.20, 0.10))
    lim_e = np.where(is_st, st_lim_e, np.where(is_20_mat, 0.20, 0.10)).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    one_zt_v3 = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret >= (lim_v3 - 0.0025))
    one_dt_v3 = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret <= (-lim_v3 + 0.0025))
    buyable_v3 = ht & (~is_st) & (~one_zt_v3) & (op_ret < (lim_v3 - 0.0025))
    sellable_open_v3 = ht & (~one_dt_v3) & (op_ret > (-lim_v3 + 0.0025))
    del one_zt_v3, one_dt_v3, lim_v3

    zt_px = dh._round2(ref_prev_c * (1.0 + lim_e))
    dt_px = dh._round2(ref_prev_c * (1.0 - lim_e))
    zt_px_adj = np.where(np.isfinite(zt_px) & (qfq > 0), zt_px / qfq, np.nan).astype(np.float32)
    is_zt = ht & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    is_dt = ht & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    one_zt_e = ht & (np.abs(high_raw - low_raw) <= 0.005) & is_zt
    is_zt_open_e = ht & np.isfinite(zt_px) & (open_raw >= zt_px - 0.005)
    buyable_open_e = ht & (~is_st) & (~one_zt_e) & (~is_zt_open_e) & np.isfinite(ao) & (ao > 0)
    sellable_open_e = ht & np.isfinite(ao) & (ao > 0) & np.isfinite(dt_px) & (open_raw > dt_px + 0.005)
    sellable_close_strict = ht & (~is_dt) & np.isfinite(ac) & (ac > 0)
    sellable_close_nonldt = ht & (~is_locked_dt) & np.isfinite(ac) & (ac > 0)
    del open_raw, high_raw, low_raw, close_raw, qfq, ref_prev_c, lim_e, st_lim_e, zt_px, dt_px, one_zt_e, is_zt_open_e, op_ret, ac
    gc.collect()

    last_idx = np.full(M, -1, dtype=np.int32)
    for m in range(M):
        nz = np.flatnonzero(ht[:, m])
        if len(nz) > 0:
            last_idx[m] = int(nz[-1])

    c300 = pd.read_parquet(dh.CSI300_PARQ)
    c300["ds"] = pd.to_datetime(c300["date"]).dt.strftime("%Y-%m-%d")
    c3_map = dict(zip(c300["ds"], c300["csi300_close"]))
    c300_c = pd.Series([c3_map.get(str(d), np.nan) for d in dates]).ffill().bfill().to_numpy(np.float64)

    hub = {
        "dates": dates, "tickers": tickers, "codes": codes, "d2i": d2i, "t2m": t2m, "c2m": c2m, "T": T, "M": M,
        "ht": ht, "ao": ao, "ah": ah, "al": al, "ac_ff": ac_ff, "pac": pac, "is_st": is_st,
        "buyable_v3": buyable_v3, "sellable_open_v3": sellable_open_v3,
        "is_zt": is_zt, "zt_px_adj": zt_px_adj, "buyable_open_e": buyable_open_e,
        "sellable_open_e": sellable_open_e, "sellable_close_strict": sellable_close_strict,
        "sellable_close_nonldt": sellable_close_nonldt, "last_idx": last_idx, "c300_c": c300_c,
    }
    out_p = TMP_DIR / f"w3_px_hub_{cutoff}.pkl"
    with open(out_p, "wb") as f:
        pickle.dump(hub, f, protocol=pickle.HIGHEST_PROTOCOL)
    r = rss_mb()
    print(f"[stage_build_px_hub {cutoff}] {T}x{M} ({out_p.stat().st_size/1e6:.1f}MB) in {time.time()-t0:.1f}s | RSS={r} MB", flush=True)
    assert r < 1800.0, f"RSS exceeded 1800: {r}"


def stage_verify_parity() -> None:
    """Verify exact 0.0 parity for Wave 2A ERBO & 20cm AND build merged 200+ factor atlas."""
    from _r10_common import eval_d15_suite
    from _coev_engine import precompute_exit_outcomes
    from scorecards_erbo_thermo import compute_erbo_thermo_scorecards
    from scorecards_20cm_thermo import compute_20cm_thermo_scorecards
    from run_erbo_r1_to_r9 import gate_erbo
    from run_20cm_r1_to_r9 import gate_20cm

    parity_out = {}
    for track, dir_nm, sc_fn, gate_fn, sc_col, thr, bm, ek, cd, targets in [
        ("erbo", "track_erbo_thermo", compute_erbo_thermo_scorecards, gate_erbo, "sc_inst_t1o", 88.0, "OPEN", "BASE", 3,
         {"FULL": 7.1120, "VAULT": 1.7453, "120bps": 2.9258, "ex3": 4.2661, "n": 98}),
        ("20cm", "track_20cm_thermo", compute_20cm_thermo_scorecards, gate_20cm, "sc_final_eod", 82.0, "EOD", "TP25_T15_60", 0,
         {"FULL": 13.0335, "VAULT": 0.4581, "120bps": 3.1985, "ex3": 4.6335, "n": 155}),
    ]:
        tdir = W2_DIR / dir_nm
        frozen = json.loads((tdir / "round_9_frozen_params.json").read_text())
        cal_df = pd.read_parquet(tdir / "_cache/market_cal.parquet")
        df_is = pd.read_parquet(CACHE_DIR / f"pool_{track}_is.parquet")
        df_val = pd.read_parquet(CACHE_DIR / f"pool_{track}_val.parquet")
        df_vt = pd.read_parquet(CACHE_DIR / f"pool_{track}_vault.parquet")
        full_raw = pd.concat([df_is, df_val, df_vt], ignore_index=True).sort_values(["sig_date", "code"]).reset_index(drop=True)
        sc_df = sc_fn(full_raw, float(frozen["k_default"]), float(frozen["k_default"]))
        df = pd.concat([full_raw, sc_df], axis=1)
        gate = gate_fn(df, float(frozen["base_amt"]), float(frozen["base_fmv"]))
        sub_k = "inst_t1o" if track == "erbo" else "eod"
        out_map = {f"{bm}_{ek}": precompute_exit_outcomes(df, bm, frozen[sub_k]["exit_cfg"])}
        res = eval_d15_suite(df, out_map, cal_df, bm, ek, sc_col, thr, "tie_thermo", gate, cd_stop=cd, end_date=str(cal_df["date"].max())[:10])
        m30 = res["metrics"]["30bps"]
        m120 = res["metrics"]["120bps"]
        got = {
            "FULL": m30["FULL_21_26"]["mult"],
            "VAULT": m30["VAULT"]["mult"],
            "120bps": m120["FULL_21_26"]["mult"],
            "ex3": m30["FULL_21_26"]["ex3_mult"],
            "n": m30["FULL_21_26"]["n"],
        }
        print(f"[W2A Parity {track}] got={got} vs target={targets}", flush=True)
        for k in targets:
            assert abs(got[k] - targets[k]) < 1e-3, f"Parity mismatch {track} {k}: {got[k]} vs {targets[k]}"
        parity_out[track] = {"got": got, "target": targets}
        del cal_df, df_is, df_val, df_vt, full_raw, sc_df, df, gate, out_map, res
        gc.collect()

    # Check truncation diff on erbo & 20cm <= 2024-12-30
    for track in ("erbo", "20cm"):
        df_is = pd.read_parquet(CACHE_DIR / f"pool_{track}_is.parquet")
        df_val = pd.read_parquet(CACHE_DIR / f"pool_{track}_val.parquet")
        df_f = pd.concat([df_is, df_val], ignore_index=True)
        df_f = df_f[df_f["sig_date"].astype(str) <= "2024-12-31"].sort_values(["sig_date", "code"]).reset_index(drop=True)
        df_t = pd.read_parquet(CACHE_DIR / f"trunc_{track}_20241231.parquet").sort_values(["sig_date", "code"]).reset_index(drop=True)
        assert len(df_f) == len(df_t)
        m30 = (df_f["sig_date"].astype(str) <= "2024-12-30").to_numpy()
        d_eod = max(float(np.nanmax(np.abs(df_f[c].to_numpy(float) - df_t[c].to_numpy(float)))) for c in ("w1a_sc_final", "w1a_sc_inst") if c in df_f.columns)
        d_t1o = max(float(np.nanmax(np.abs(df_f.loc[m30, c].to_numpy(float) - df_t.loc[m30, c].to_numpy(float)))) for c in ("w1a_sc_t1o", "w1a_sc_inst_t1o") if c in df_f.columns)
        print(f"[Trunc Parity {track}] rows={len(df_t)} eod_diff={d_eod:.2e} t1o_diff={d_t1o:.2e}", flush=True)
        assert d_eod < 1e-4 and d_t1o < 1e-4
        parity_out[f"trunc_{track}"] = {"rows": len(df_t), "eod_diff": d_eod, "t1o_diff": d_t1o}

    # Build merged >= 200 unique zero-fin PIT factor atlas across all 6 strategies
    a_w2b = pd.read_csv(W2B_DIR / "factor_atlas_200plus.csv")
    a_eb = pd.read_csv(W2_DIR / "track_erbo_thermo/factor_atlas_200plus.csv")
    a_20 = pd.read_csv(W2_DIR / "track_20cm_thermo/factor_atlas_200plus.csv")
    merged_atlas = pd.concat([
        a_w2b.assign(source_pool="Wave2B_S1_S4"),
        a_eb.assign(source_pool="Wave2A_ERBO"),
        a_20.assign(source_pool="Wave2A_20CM"),
    ], ignore_index=True).drop_duplicates("factor", keep="first").reset_index(drop=True)
    merged_atlas.to_csv(W3_DIR / "factor_atlas_200plus.csv", index=False)
    print(f"[Atlas] Saved {len(merged_atlas)} unique PIT factors to {W3_DIR / 'factor_atlas_200plus.csv'}", flush=True)
    (W3_DIR / "pools_parity.json").write_text(json.dumps(parity_out, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "hub", "alt", "raw_swing", "zflib_one", "fwd_one", "inst_subhist", "thm_hs", "thm_core", "flash_batch", "flash_merge", "px_hub", "verify_parity"])
    ap.add_argument("--cutoff", default="2026-12-02")
    ap.add_argument("--track", default="erbo")
    ap.add_argument("--lo", default="")
    ap.add_argument("--hi", default="")
    ap.add_argument("--p0", type=int, default=0)
    ap.add_argument("--p1", type=int, default=-1)
    ap.add_argument("--nsplits", type=int, default=1)
    args = ap.parse_args()

    if args.stage == "hub":
        stage_hub(args.cutoff)
    elif args.stage == "alt":
        stage_alt(args.cutoff)
    elif args.stage == "raw_swing":
        stage_raw_swing(args.cutoff)
    elif args.stage == "zflib_one":
        stage_zflib_one(args.cutoff, args.track, args.lo, args.hi)
    elif args.stage == "fwd_one":
        stage_fwd_one(args.cutoff, args.track)
    elif args.stage == "inst_subhist":
        stage_inst_subhist(args.cutoff)
    elif args.stage == "thm_hs":
        stage_thm_hs(args.cutoff)
    elif args.stage == "thm_core":
        stage_thm_core(args.cutoff)
    elif args.stage == "flash_batch":
        stage_flash_batch(args.cutoff, args.track, args.p0, args.p1, args.nsplits)
    elif args.stage == "flash_merge":
        stage_flash_merge(args.cutoff, args.track)
    elif args.stage == "px_hub":
        stage_build_px_hub(args.cutoff)
    elif args.stage == "verify_parity":
        stage_verify_parity()
    elif args.stage == "all":
        py = sys.executable
        sc = str(Path(__file__).resolve())
        for cut in ("2026-12-02", "2024-12-31"):
            if (TMP_DIR / f"w3_px_hub_{cut}.pkl").exists():
                continue
            if not (TMP_DIR / f"hub_fwdmin_{cut}.pkl").exists():
                subprocess.run([py, sc, "--stage", "hub", "--cutoff", cut], check=True)
            if not (TMP_DIR / f"alt_{cut}.pkl").exists():
                subprocess.run([py, sc, "--stage", "alt", "--cutoff", cut], check=True)
            if not (TMP_DIR / f"raw_20cm_{cut}.parquet").exists():
                subprocess.run([py, sc, "--stage", "raw_swing", "--cutoff", cut], check=True)
            if not (TMP_DIR / f"core_20cm_{cut}.parts.json").exists():
                for trk in ("erbo", "20cm"):
                    pf = TMP_DIR / f"zflib_{trk}_{cut}.parts.json"
                    if pf.exists():
                        pf.unlink()
                    slices = [("2021-01-01", "2022-12-31"), ("2023-01-01", "2024-06-30"), ("2024-07-01", "2024-09-30"), ("2024-10-01", "2024-10-31"), ("2024-11-01", "2024-11-30"), ("2024-12-01", "2024-12-31"), ("2025-01-01", "2025-06-30")] if cut == "2026-12-02" else [("2021-01-01", "2022-12-31"), ("2023-01-01", "2024-06-30"), ("2024-07-01", "2024-09-30"), ("2024-10-01", "2024-10-31"), ("2024-11-01", "2024-11-30"), ("2024-12-01", "2024-12-31")]
                    for lo, hi in slices:
                        subprocess.run([py, sc, "--stage", "zflib_one", "--cutoff", cut, "--track", trk, "--lo", lo, "--hi", hi], check=True)
                    subprocess.run([py, sc, "--stage", "fwd_one", "--cutoff", cut, "--track", trk], check=True)
                for stg in ("inst_subhist", "thm_hs", "thm_core"):
                    subprocess.run([py, sc, "--stage", stg, "--cutoff", cut], check=True)
            for trk in ("erbo", "20cm"):
                core_parts = json.loads((TMP_DIR / f"core_{trk}_{cut}.parts.json").read_text())
                for idx_p, (_, fp_s) in enumerate(core_parts):
                    out_pq = TMP_DIR / f"comp_{trk}_p{idx_p}_{cut}.parquet"
                    if out_pq.exists():
                        continue
                    with open(fp_s, "rb") as fp:
                        fin = pickle.load(fp)
                    n_stk = len(set(fin["names_clean"]))
                    ns = max(1, (n_stk + 449) // 450) if n_stk >= 650 else 1
                    if ns > 1:
                        sub_paths = []
                        for s_i in range(ns):
                            spq = TMP_DIR / f"comp_{trk}_p{idx_p}_b{s_i}of{ns}_{cut}.parquet"
                            if not spq.exists():
                                subprocess.run([py, sc, "--stage", "flash_batch", "--cutoff", cut, "--track", trk, "--p0", str(idx_p), "--p1", str(s_i), "--nsplits", str(ns)], check=True)
                            sub_paths.append(spq)
                        df_m = pd.concat([pd.read_parquet(sp) for sp in sub_paths if len(pd.read_parquet(sp)) > 0], ignore_index=True)
                        df_m.to_parquet(out_pq, index=False, compression="zstd")
                        del df_m
                    else:
                        subprocess.run([py, sc, "--stage", "flash_batch", "--cutoff", cut, "--track", trk, "--p0", str(idx_p), "--p1", "-1", "--nsplits", "1"], check=True)
                subprocess.run([py, sc, "--stage", "flash_merge", "--cutoff", cut, "--track", trk], check=True)
            subprocess.run([py, sc, "--stage", "px_hub", "--cutoff", cut], check=True)
        subprocess.run([py, sc, "--stage", "verify_parity"], check=True)


if __name__ == "__main__":
    main()
