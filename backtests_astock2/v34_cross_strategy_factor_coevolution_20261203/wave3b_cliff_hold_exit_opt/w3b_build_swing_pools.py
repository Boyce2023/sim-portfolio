#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w3b_build_swing_pools.py — Fast, Memory-Lean, Zero-Diff Builder for ERBO & 20cm Pools.

Reuses read-only Wave 2A VAULT lockbox parquets (`w2_20cm_vault_locked.parquet`) and
verified Wave 3A ERBO pools, while building 20cm IS+VAL (<=2025-06-30) and 2024-12-31 truncations
using ONE-PASS C-AC flash scanning per cutoff (< 1800 MB Peak RSS, < 40 MB per cache file).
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
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

W3B_DIR = Path(__file__).resolve().parent
COEV_DIR = W3B_DIR.parent
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
CACHE_DIR = W3B_DIR / "_cache"
TMP_DIR = Path("/tmp/w3b_tmp")

for _p in (str(COEV_DIR), str(W2_DIR), str(COEV_DIR / "track_e2_coev"), str(COEV_DIR / "track_e3_coev"),
           str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _keep_cols(df: pd.DataFrame) -> list[str]:
    keep = {
        "sig_date", "code", "ticker", "pit_name", "best_theme", "sig_ti",
        "t1_date", "t1_tox_blocked", "t0_sell_c_str", "t0_p_in", "t1_p_in", "t1_buyable_open",
        "is_5d_eod_ret", "is_5d_t1o_ret",
        "w1a_sc_final", "w1a_sc_t1o", "w1a_sc_inst", "w1a_sc_inst_t1o", "w1a_tie_coev",
    }
    prefixes = ("thm_", "t1o_", "f_", "d9_", "d11_")
    extra = {
        "d1_amt_yi", "d1_fmv_yi", "d1_real_free_mcap", "d1_pos180", "d1_pos60", "d1_ret1", "d1_ret3", "d1_ret5",
        "d1_ret10", "d1_ret20", "d1_ret60", "d1_real_turn", "d1_bias_ma20", "d1_clv",
        "d1_lower_shadow", "d1_upper_shadow", "d1_clx_mine", "d2_hr10_t", "d2_hr10_min5",
        "d2_hr10_min10", "d2_hr30_t", "d2_is_20cm", "d2_days_listed", "d3_lhasa_max_10d",
        "d4_c_sec_score", "d4_sw2_dd120", "d4_sw2_r1", "d4_sw2_r5", "d4_sw2_r20",
        "d5_inst3_t1", "d6_s5a_strict", "d6_us_scissor_20d", "d6_us_scissor_60d",
        "d7_th_rk_r5", "d7_th_zt_3d", "d8_xq_crowd_trap", "d8_xq_cs_5d",
        "e2_shrink_vs_pk", "e2_wave_gain_pk", "e3_raw_vol_surge", "e3_raw_r5_prev",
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
    print(f"[stage_hub {cutoff}] RSS={rss_mb()} MB", flush=True)


def stage_alt_raw(cutoff: str, tracks: tuple[str, ...]) -> None:
    import _zflib_alt_themes as za
    from build_e2_pool import build_raw_e2_candidates
    from build_e3_pool import build_raw_e3_candidates

    with open(TMP_DIR / f"hub_altmin_{cutoff}.pkl", "rb") as f:
        hub_min = pickle.load(f)
    alt = za.build_alt_theme_context(hub_min, end_cutoff=cutoff)
    del hub_min
    gc.collect()
    with open(TMP_DIR / f"alt_{cutoff}.pkl", "wb") as f:
        pickle.dump(alt, f, protocol=pickle.HIGHEST_PROTOCOL)

    with open(TMP_DIR / f"hub_{cutoff}.pkl", "rb") as f:
        hub = pickle.load(f)
    env = {"hub": hub, "alt": alt}
    max_dt = "2025-06-30" if cutoff == "2026-12-02" else cutoff

    for trk in tracks:
        raw = build_raw_e2_candidates(env) if trk == "erbo" else build_raw_e3_candidates(env)
        raw = raw[raw["sig_date"].astype(str) <= max_dt].sort_values(["sig_date", "code"]).reset_index(drop=True)
        raw.to_parquet(TMP_DIR / f"raw_{trk}_{cutoff}.parquet", index=False, compression="zstd")
        del raw
        gc.collect()
    print(f"[stage_alt_raw {cutoff} {tracks}] RSS={rss_mb()} MB", flush=True)


def stage_zflib_one(cutoff: str, track: str, lo: str, hi: str) -> None:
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
    raw = raw[(raw["sig_date"].astype(str) >= lo) & (raw["sig_date"].astype(str) <= hi)].reset_index(drop=True)
    if raw.empty:
        return
    mode = "e2" if track == "erbo" else "e3"
    spec_fn = add_e2_specific_factors if track == "erbo" else add_e3_specific_factors

    enr, cat = enrich_chunked_pure(raw, env, mode=mode, chunk_size=1200)
    enr, _ = spec_fn(enr, env, cat)
    assert_zero_fin_compliance(enr, allow_inst_holdings=False)
    tag = f"{lo.replace('-','')}_{hi.replace('-','')}"
    p_out = TMP_DIR / f"zflib_{track}_{tag}_{cutoff}.parquet"
    enr.to_parquet(p_out, index=False, compression="zstd")

    parts_p = TMP_DIR / f"zflib_{track}_{cutoff}.parts.json"
    parts = json.loads(parts_p.read_text()) if parts_p.exists() else []
    if str(p_out) not in parts:
        parts.append(str(p_out))
    parts_p.write_text(json.dumps(sorted(set(parts))))
    print(f"[stage_zflib {track} {cutoff} {lo}..{hi}] rows={len(enr)} | RSS={rss_mb()} MB", flush=True)


def stage_fwd_inst_thm(cutoff: str, tracks: tuple[str, ...]) -> None:
    import astock_theme_thermometer_bridge as thm_br
    from _pool_utils import attach_causal_fwd_paths
    from _wave2_pool_helpers import attach_whitelisted_inst
    from _thm_attach import _resolve_fc_themes
    from _zflib_core import assert_zero_fin_compliance

    with open(TMP_DIR / f"hub_fwdmin_{cutoff}.pkl", "rb") as f:
        hub_f = pickle.load(f)
    env_f = {"hub": hub_f}
    for trk in tracks:
        parts = json.loads((TMP_DIR / f"zflib_{trk}_{cutoff}.parts.json").read_text())
        for p in parts:
            df = pd.read_parquet(p)
            df = attach_causal_fwd_paths(df, env_f)
            df, _ = attach_whitelisted_inst(df, end_cutoff=cutoff)
            df.to_parquet(p, index=False, compression="zstd")
            del df
            gc.collect()
    del hub_f, env_f
    gc.collect()

    with open(TMP_DIR / f"hub_altmin_{cutoff}.pkl", "rb") as f:
        hub_min = pickle.load(f)
    with open(TMP_DIR / f"alt_{cutoff}.pkl", "rb") as f:
        alt = pickle.load(f)
    alt_lite = {"zt_tape_map": alt["zt_tape_map"], "name_tl": alt["name_tl"]}
    del alt
    gc.collect()
    sub_hist = thm_br._build_zero_fin_sub_theme_map(hub_min, alt_lite, cutoff)
    del hub_min
    gc.collect()

    with open(TMP_DIR / f"hub_thmmin_{cutoff}.pkl", "rb") as f:
        hub_thm = pickle.load(f)
    hs = thm_br.build_heat_and_sub_matrices(hub_thm, sub_hist, cutoff)
    dyn = thm_br._build_dynamic_kpl_zt(hub_thm, cutoff)
    us_ctx = thm_br.load_us_dual_ctx(cutoff)
    env_light = {"hub": hub_thm, "alt": alt_lite}
    thm_ctx = {
        "end_cutoff": cutoff, "env": env_light, "own_env": False,
        "dyn": dyn, "hs": hs, "us_ctx": us_ctx, "flash_avail": np.zeros(hub_thm["T"], dtype=np.int8),
    }

    d2i, c2j, dates, T = hub_thm["d2i"], hub_thm["c2j"], hub_thm["dates"], hub_thm["T"]
    name_tl = alt_lite["name_tl"]

    for trk in tracks:
        parts = json.loads((TMP_DIR / f"zflib_{trk}_{cutoff}.parts.json").read_text())
        core_parts = []
        for idx_p, p in enumerate(parts):
            df_zf = pd.read_parquet(p)
            thm_df, _ = thm_br.attach_thermometer_features(
                df_zf[["sig_date", "code", "ticker"]].copy(),
                thm_ctx, env=env_light, include_flash_dedup=False, allow_inst_holdings=True,
            )
            new_cols = [c for c in thm_df.columns if c not in df_zf.columns]
            df_m = pd.concat([df_zf, thm_df[new_cols]], axis=1)
            assert_zero_fin_compliance(df_m, allow_inst_holdings=True)
            cp = TMP_DIR / f"core_{trk}_p{idx_p}_{cutoff}.parquet"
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
            fp = TMP_DIR / f"flash_in_{trk}_p{idx_p}_{cutoff}.pkl"
            with open(fp, "wb") as fpk:
                pickle.dump({"names_clean": names_clean, "primary_themes_fn": prim_fn, "t0_dates": t0_l, "t1_dates": t1_l}, fpk, protocol=pickle.HIGHEST_PROTOCOL)
            core_parts.append((str(cp), str(fp)))
            del df_zf, thm_df, df_m
            gc.collect()
        (TMP_DIR / f"core_{trk}_{cutoff}.parts.json").write_text(json.dumps(core_parts))

    print(f"[stage_fwd_inst_thm {cutoff} {tracks}] RSS={rss_mb()} MB", flush=True)


def stage_onepass_flash_finalize(cutoff: str, tracks: tuple[str, ...]) -> None:
    """ONE single C-AC flash scan per cutoff across ALL chunks of target tracks!"""
    import astock_theme_thermometer_bridge as thm_br
    from _thm_flash_dedup import compute_flash_features_dual_ts
    from _zflib_core import assert_zero_fin_compliance
    from scorecards_e2 import compute_e2_scorecards
    from scorecards_e3 import compute_e3_scorecards

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(TMP_DIR / f"cal_{cutoff}.pkl", "rb") as fc:
        cal = pickle.load(fc)
    dates, d2i = cal["dates"], cal["d2i"]
    flash_avail = thm_br.load_flash_daily_avail(dates, cutoff)

    # Concatenate all flash inputs for ONE pass
    all_names, all_prim, all_t0, all_t1 = [], [], [], []
    slices_meta = []
    cur = 0
    for trk in tracks:
        cparts = json.loads((TMP_DIR / f"core_{trk}_{cutoff}.parts.json").read_text())
        for cp_s, fp_s in cparts:
            with open(fp_s, "rb") as fp:
                fin = pickle.load(fp)
            m = len(fin["t0_dates"])
            all_names.extend(fin["names_clean"])
            all_prim.extend(fin["primary_themes_fn"])
            all_t0.extend(fin["t0_dates"])
            all_t1.extend(fin["t1_dates"])
            slices_meta.append((trk, cp_s, cur, cur + m))
            cur += m

    fn_all = compute_flash_features_dual_ts(all_names, all_prim, all_t0, all_t1, dates, d2i, flash_avail, cutoff)
    del all_names, all_prim, all_t0, all_t1
    gc.collect()

    for trk in tracks:
        w1a_sc_fn = compute_e2_scorecards if trk == "erbo" else compute_e3_scorecards
        w1a_prefix = "sc_e2" if trk == "erbo" else "sc_e3"
        parts_df = []
        for s_trk, cp_s, s0, s1 in slices_meta:
            if s_trk != trk:
                continue
            df_c = pd.read_parquet(cp_s)
            fn_df = pd.DataFrame({nm: arr[s0:s1].astype(np.float32) for nm, arr in fn_all.items()}, index=df_c.index)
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
            parts_df.append(_shrink_f64_to_32(full[kcols].copy()))
            del df_c, fn_df, full, w1a_df
            gc.collect()

        df_all = pd.concat(parts_df, ignore_index=True).sort_values(["sig_date", "code"]).reset_index(drop=True)
        del parts_df
        gc.collect()

        if cutoff == "2026-12-02":
            m_is = df_all["sig_date"].astype(str) <= "2023-12-31"
            df_all.loc[m_is].to_parquet(CACHE_DIR / f"pool_{trk}_is.parquet", index=False, compression="zstd")
            df_all.loc[~m_is].to_parquet(CACHE_DIR / f"pool_{trk}_val.parquet", index=False, compression="zstd")
            vt_src = W2_DIR / ("track_erbo_thermo/_cache/w2_erbo_vault_locked.parquet" if trk == "erbo" else "track_20cm_thermo/_cache/w2_20cm_vault_locked.parquet")
            vt_df = pd.read_parquet(vt_src, columns=[c for c in df_all.columns])
            vt_df = _shrink_f64_to_32(vt_df).sort_values(["sig_date", "code"]).reset_index(drop=True)
            vt_df.to_parquet(CACHE_DIR / f"pool_{trk}_vault.parquet", index=False, compression="zstd")
            print(f"[Finalize {trk} {cutoff}] IS={int(m_is.sum())} VAL={int((~m_is).sum())} VAULT={len(vt_df)} | RSS={rss_mb()} MB", flush=True)
        else:
            df_all.to_parquet(CACHE_DIR / f"trunc_{trk}_20241231.parquet", index=False, compression="zstd")
            print(f"[Finalize {trk} {cutoff}] TRUNC={len(df_all)} | RSS={rss_mb()} MB", flush=True)
        del df_all
        gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--cutoff", default="2026-12-02")
    ap.add_argument("--track", default="20cm")
    ap.add_argument("--lo", default="")
    ap.add_argument("--hi", default="")
    args = ap.parse_args()

    if args.stage == "copy_erbo":
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        for sp in ("is", "val", "vault"):
            shutil.copy2(W3_DIR / "_cache" / f"pool_erbo_{sp}.parquet", CACHE_DIR / f"pool_erbo_{sp}.parquet")
        print("[copy_erbo] Copied verified pool_erbo_{is,val,vault}.parquet")
        return

    tracks_main = ("20cm",) if args.cutoff == "2026-12-02" else ("erbo", "20cm")
    if args.stage == "hub":
        stage_hub(args.cutoff)
    elif args.stage == "alt_raw":
        stage_alt_raw(args.cutoff, tracks_main)
    elif args.stage == "zflib_one":
        stage_zflib_one(args.cutoff, args.track, args.lo, args.hi)
    elif args.stage == "fwd_inst_thm":
        stage_fwd_inst_thm(args.cutoff, tracks_main)
    elif args.stage == "flash_finalize":
        stage_onepass_flash_finalize(args.cutoff, tracks_main)
    elif args.stage == "all":
        py = sys.executable
        sc = str(Path(__file__).resolve())
        subprocess.run([py, sc, "--stage", "copy_erbo"], check=True)
        for cut, trks in [("2026-12-02", ("20cm",)), ("2024-12-31", ("erbo", "20cm"))]:
            if not (TMP_DIR / f"hub_{cut}.pkl").exists():
                subprocess.run([py, sc, "--stage", "hub", "--cutoff", cut], check=True)
            if not (TMP_DIR / f"raw_20cm_{cut}.parquet").exists():
                subprocess.run([py, sc, "--stage", "alt_raw", "--cutoff", cut], check=True)
            slices = (
                [("2021-01-01", "2022-06-30"), ("2022-07-01", "2023-12-31"), ("2024-01-01", "2024-09-30"), ("2024-10-01", "2025-06-30")]
                if cut == "2026-12-02"
                else [("2021-01-01", "2022-06-30"), ("2022-07-01", "2023-12-31"), ("2024-01-01", "2024-12-31")]
            )
            for trk in trks:
                pf = TMP_DIR / f"zflib_{trk}_{cut}.parts.json"
                if pf.exists():
                    pf.unlink()
                for lo, hi in slices:
                    subprocess.run([py, sc, "--stage", "zflib_one", "--cutoff", cut, "--track", trk, "--lo", lo, "--hi", hi], check=True)
            subprocess.run([py, sc, "--stage", "fwd_inst_thm", "--cutoff", cut], check=True)
            subprocess.run([py, sc, "--stage", "flash_finalize", "--cutoff", cut], check=True)


if __name__ == "__main__":
    main()
