#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_prep_data.py — Strict Low-RSS (<=1500MB) Subprocess PIT Data Prep & Round 0 Parity.

Stages:
  --stage iv        : IS+VAL (<=2025-06-30, ZERO VAULT)
  --stage full      : R10 ONLY (<=2026-12-02)
  --stage trunc     : R10 ONLY (<=2024-12-31)
  --stage r0_p1     : Verify exact Round 0 parity for frozen P1_V34_Base (158.4283x)
"""
from __future__ import annotations

import argparse
import gc
import gzip
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from w7c_common import (
    CACHE_DIR, IS_HI, IS_LO, VAL_HI, VAL_LO, VLT_HI, W2B_DIR, W3B_DIR, W6A_DIR, W6B_DIR,
    attach_theme_keys, gcol, load_theme_maps, rss_mb,
)
import w5_prep_data as w5p
import table2_pit_bridge as t2b
from step1_decomposition_atlas import build_slim_daily_t2_ctx

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def prep_v3_t2(mode: str) -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = {"iv": "2025-06-30", "full": "2026-12-02", "trunc": "2024-12-31"}[mode]
    ctx = t2b.load_table2_context(cutoff)
    keep_base = w5p._w2b_w3b_keep_cols()
    req_tickers: set[str] = set()

    for fam in ("S1", "S2", "S3", "S4"):
        fl = fam.lower()
        if mode == "iv":
            df = pd.read_parquet(W2B_DIR / "_cache" / f"pool_{fl}_isval.parquet")
            df = df[df["date"].astype(str) <= "2025-06-30"].copy()
        elif mode == "trunc":
            df = pd.read_parquet(W2B_DIR / "_cache" / f"trunc_{fl}_20241231.parquet")
        else:
            df = pd.concat([
                pd.read_parquet(W2B_DIR / "_cache" / f"pool_{fl}_isval.parquet"),
                pd.read_parquet(W2B_DIR / "_cache" / f"pool_{fl}_vault.parquet"),
            ], ignore_index=True)

        keep_c = [
            c for c in df.columns
            if (not c.startswith("fwd_")) and (
                (c in keep_base) or ("tag" in c.lower()) or (not c.startswith(("d1_", "d2_", "d3_", "d4_", "d5_", "d6_", "d7_", "d8_", "d9_", "d10_", "d11_", "thm_", "t1o_")))
            )
        ]
        df = df[list(dict.fromkeys(keep_c))].copy()
        assert all(not c.startswith("fwd_") for c in df.columns)
        df = t2b.attach_table2_features(df, ctx, t1_df=None)
        df["code6"] = df["ticker"].astype(str).str[:6].str.zfill(6)
        req_tickers.update(df["code6"])
        df.to_parquet(CACHE_DIR / f"_tmp_{mode}_{fl}.parquet", index=False)
        del df; gc.collect()

    slim_ctx = build_slim_daily_t2_ctx(ctx, keep_tickers=req_tickers)
    with gzip.open(CACHE_DIR / f"w7c_{mode}_slim_t2.pkl.gz", "wb") as f:
        pickle.dump(slim_ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[prep_v3_t2:{mode}] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0, f"RSS > 1500: {rss_mb()}"


def prep_v3_t1(mode: str) -> None:
    t0 = time.time()
    cutoff = {"iv": "2025-06-30", "full": "2026-12-02", "trunc": "2024-12-31"}[mode]
    pairs_req: set[tuple[str, str]] = set()
    for fl in ("s1", "s2", "s3", "s4"):
        tmp_df = pd.read_parquet(CACHE_DIR / f"_tmp_{mode}_{fl}.parquet", columns=["date", "code6"])
        pairs_req.update(zip(tmp_df["date"].astype(str).str[:10], tmp_df["code6"].astype(str).str.zfill(6)))
    t1_df = t2b.load_table1_for_candidates(pairs_req, cutoff).drop_duplicates(["date", "code6"], keep="first")
    pa.default_memory_pool().release_unused()
    tmap = load_theme_maps(cutoff)

    for fl in ("s1", "s2", "s3", "s4"):
        tmp_p = CACHE_DIR / f"_tmp_{mode}_{fl}.parquet"
        df = pd.read_parquet(tmp_p).drop(columns=[], errors="ignore")
        df = df.drop(columns=[c for c in df.columns if c.startswith("t1_")], errors="ignore")
        df["_dt_k"] = df["date"].astype(str).str[:10]
        res = df.merge(t1_df, left_on=["_dt_k", "code6"], right_on=["date", "code6"], how="left", suffixes=("", "_drop_t1"))
        drop_c = [c for c in res.columns if c.endswith("_drop_t1") or c == "_dt_k"]
        res = res.drop(columns=[c for c in drop_c if c in res.columns])
        res = attach_theme_keys(res, tmap, "date", "code6")
        assert all(not c.startswith("fwd_") for c in res.columns)
        res.to_parquet(CACHE_DIR / f"w7c_{mode}_{fl}.parquet", index=False)
        tmp_p.unlink(missing_ok=True)
        del df, res; gc.collect()
    print(f"[prep_v3_t1:{mode}] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0, f"RSS > 1500: {rss_mb()}"


def prep_w6b(mode: str) -> None:
    t0 = time.time()
    cutoff = {"iv": "2025-06-30", "full": "2026-12-02", "trunc": "2024-12-31"}[mode]
    tmap = load_theme_maps(cutoff)
    from _wave6b_scorecard import compute_wave6b_scorecard

    if mode == "iv":
        df = pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet")
        df = df[df["sig_date"].astype(str) <= "2025-06-30"].reset_index(drop=True)
    elif mode == "trunc":
        df = pd.read_parquet(W6B_DIR / "_cache/pool_trunc2024.parquet")
    else:
        df = pd.concat([
            pd.read_parquet(W6B_DIR / "_cache/pool_isval.parquet"),
            pd.read_parquet(W6B_DIR / "_cache/pool_vault.parquet"),
        ], ignore_index=True)
    assert all(not c.startswith("fwd_") for c in df.columns)
    df["sc_w6b_B"] = compute_wave6b_scorecard(df, {"buy_mode": "MODE_B", "w_wash": 1.0, "w_demine": 1.3})
    df["sc_w6b_A"] = compute_wave6b_scorecard(df, {"buy_mode": "MODE_A", "w_wash": 1.0, "w_demine": 1.3})
    df = attach_theme_keys(df, tmap, "sig_date", "code6")
    out_p = CACHE_DIR / f"w7c_{mode}_w6b.parquet"
    df.to_parquet(out_p, index=False, compression="zstd")
    sz_mb = out_p.stat().st_size / (1024 * 1024)
    print(f"[prep_w6b:{mode}] rows={len(df)} size={sz_mb:.1f}MB | {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert sz_mb < 50.0 and rss_mb() <= 1500.0


def prep_swing_base(mode: str, kind: str) -> None:
    t0 = time.time()
    from scorecards_erbo_thermo import compute_erbo_thermo_scorecards
    from scorecards_20cm_thermo import compute_20cm_thermo_scorecards
    from readout_erbo import get_erbo_gate
    from readout_20cm import get_cm20_gate

    if mode == "iv":
        paths = [W3B_DIR / "_cache" / f"pool_{kind}_is.parquet", W3B_DIR / "_cache" / f"pool_{kind}_val.parquet"]
    elif mode == "trunc":
        paths = [W3B_DIR / "_cache" / f"trunc_{kind}_20241231.parquet"]
    else:
        paths = [W3B_DIR / "_cache" / f"pool_{kind}_{s}.parquet" for s in ("is", "val", "vault")]

    schema_cols = pq.ParquetFile(paths[0]).schema.names
    keep_cols = [c for c in schema_cols if not c.startswith("fwd_") and not (c.startswith("f_") and c not in ("f_dt_0", "f_dt_1"))]
    df = pd.concat([pd.read_parquet(p, columns=keep_cols) for p in paths], ignore_index=True)
    df = df.loc[:, ~df.columns.duplicated()].sort_values(["sig_date", "code"]).reset_index(drop=True)
    if mode == "iv":
        df = df[df["sig_date"].astype(str) <= "2025-06-30"].reset_index(drop=True)

    keep_base = [c for c in ("sig_date", "code", "ticker", "f_dt_0", "f_dt_1", "t0_p_in", "t1_p_in", "t0_sell_c_str", "t1_buyable_open", "t1o_gap_pct", "d1_amt_yi", "d1_fmv_yi", "pit_name", "best_theme") if c in df.columns]
    if kind == "erbo":
        sc_w2 = compute_erbo_thermo_scorecards(df, 0.80, 0.80)
        gate_arr = get_erbo_gate(df)
    else:
        sc_w2 = compute_20cm_thermo_scorecards(df, 0.85, 0.85)
        gate_arr = get_cm20_gate(df)
    out = pd.concat([df[keep_base], sc_w2], axis=1)
    out["_gate"] = gate_arr
    out = out.loc[out["_gate"]].reset_index(drop=True)
    out.to_parquet(CACHE_DIR / f"_tmp_{mode}_{kind}.parquet", index=False)
    print(f"[prep_swing_base:{mode}:{kind}] rows={len(out)} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0


def prep_swing_mr(mode: str, kind: str) -> None:
    t0 = time.time()
    import wave4b_features as w4f
    cutoff = {"iv": "2025-06-30", "full": "2026-12-02", "trunc": "2024-12-31"}[mode]
    tmp_p = CACHE_DIR / f"_tmp_{mode}_{kind}.parquet"
    out = pd.read_parquet(tmp_p)
    ctx = w4f.Wave4BFeatureContext(cutoff=cutoff, max_date_load=cutoff)
    feats_mr = ctx.attach_to_pool(out[["sig_date", "code"]], include_sfc=False)
    del ctx; gc.collect()
    keep_mr = [c for c in feats_mr.columns if c in w5p.SWING_MR_KEEP]
    res = pd.concat([out, feats_mr[keep_mr]], axis=1)
    res.to_parquet(tmp_p, index=False)
    print(f"[prep_swing_mr:{mode}:{kind}] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0


def prep_swing_sfc(mode: str, kind: str) -> None:
    t0 = time.time()
    import wave4b_features as w4f
    from step1_systematic_decomposition import SFC_COMPACT_COLS
    from readout_erbo import compute_erbo_readouts
    from readout_20cm import compute_cm20_readouts

    cutoff = {"iv": "2025-06-30", "full": "2026-12-02", "trunc": "2024-12-31"}[mode]
    tmap = load_theme_maps(cutoff)
    tmp_p = CACHE_DIR / f"_tmp_{mode}_{kind}.parquet"
    df_mr = pd.read_parquet(tmp_p)
    keys_df = pd.DataFrame({"date": df_mr["sig_date"].astype(str), "code6": df_mr["code"].astype(str).str.zfill(6)})
    sfc_df = w4f._stream_sfc_for_keys(keys_df, cutoff, SFC_COMPACT_COLS, tmap["cal"])
    feats = pd.concat([df_mr[[c for c in df_mr.columns if c.startswith("mr_") or c in ("d1_fmv_yi", "sc_final_eod", "sc_inst_eod", "sc_inst_t1o", "tie_thermo")]], sfc_df], axis=1)
    ro = compute_erbo_readouts(feats) if kind == "erbo" else compute_cm20_readouts(feats)
    ro_cols = [c for c in ro.columns if c not in df_mr.columns]
    sfc_cols = [c for c in sfc_df.columns if c not in df_mr.columns and c not in ro_cols]
    res = pd.concat([df_mr, ro[ro_cols], sfc_df[sfc_cols]], axis=1)
    res["code6"] = res["code"].astype(str).str.zfill(6)
    res = attach_theme_keys(res, tmap, "sig_date", "code6")
    out_name = "erbo" if kind == "erbo" else "cm20"
    res.to_parquet(CACHE_DIR / f"w7c_{mode}_{out_name}.parquet", index=False, compression="zstd")
    tmp_p.unlink(missing_ok=True)
    print(f"[prep_swing_sfc:{mode}:{out_name}] rows={len(res)} | {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1500.0


def prep_w6a(mode: str) -> None:
    t0 = time.time()
    cutoff = {"iv": "2025-06-30", "full": "2026-12-02", "trunc": "2024-12-31"}[mode]
    tmap = load_theme_maps(cutoff)
    import w6_sim_lib as w6
    import step3_r1_to_r9_coevolution as r19_w6a

    p = W6A_DIR / "_cache" / ("pool_w6_full.parquet" if mode == "full" else "pool_w6_isval.parquet")
    df = pd.read_parquet(p)
    df = df[df["date"].astype(str) <= cutoff].reset_index(drop=True)
    rec = r19_w6a.build_candidate_recipes()["R5_HighConv_MidSwing"]
    sc_v, _, _ = w6.score_from_recipe(df, rec, 1.0)
    df["sc_w6a_r5"] = sc_v
    df["ticker"] = [f"{c}.{'SH' if c.startswith(('60','68')) else 'SZ'}" for c in df["code6"].astype(str).str.zfill(6)]
    df = attach_theme_keys(df, tmap, "date", "code6")
    out_p = CACHE_DIR / f"w7c_{mode}_w6a.parquet"
    df.to_parquet(out_p, index=False, compression="zstd")
    sz_mb = out_p.stat().st_size / (1024 * 1024)
    print(f"[prep_w6a:{mode}] rows={len(df)} size={sz_mb:.1f}MB | {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert sz_mb < 50.0 and rss_mb() <= 1500.0


def verify_round0_p1() -> None:
    t0 = time.time()
    import w3b_engine as eng
    import wave2b_engine as w2be
    import wave2b_coev_harness as harn
    import run_s2_wave2b_10rounds as rs2
    import run_s4_wave2b_10rounds as rs4
    import wave3_unified_engine as w3e
    import w5_sim_engine as sim_e
    import w7c_engine as w7e

    hub, siphon = eng.load_w3b_hub_and_siphon("2026-12-02")
    w2b_c = W2B_DIR / "_cache"
    dfs = {f: pd.concat([pd.read_parquet(w2b_c / f"pool_{f.lower()}_isval.parquet"), pd.read_parquet(w2b_c / f"pool_{f.lower()}_vault.parquet")], ignore_index=True) for f in ("S1", "S2", "S3", "S4")}
    dfs["S1"] = w2be.recompute_s1_buyable_post_1127(dfs["S1"], hub)
    tags = eng.load_mapped_tags(hub, dfs)
    s2_t, s4_t = rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"], rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"]
    dfs["S1"]["sc_eval"] = gcol(dfs["S1"], "sc_C_sector_leader", np.nan)
    dfs["S2"]["sc_eval"] = harn.score_from_terms(dfs["S2"].assign(sc_orig_raw=gcol(dfs["S2"], "sc_orig", np.nan)), "sc_orig_raw", s2_t, 1.0)
    dfs["S3"]["sc_eval"] = gcol(dfs["S3"], "score", np.nan)
    dfs["S4"]["sc_eval"] = harn.score_from_terms(dfs["S4"].assign(sc_orig_raw=gcol(dfs["S4"], "orig_sc", np.nan)), "sc_orig_raw", s4_t, 1.0)

    th0 = {"S1": 125.0, "S2": 91.0, "S3": 118.0, "S4": 118.0}
    holds0 = {"S1": 15, "S2": 10, "S3": 10, "S4": 20}
    q0 = {f: sim_e.build_fam_queue_w5(dfs[f], f, hub, "sc_eval", th0[f]) for f in ("S1", "S2", "S3", "S4")}
    q_w7 = {}
    for f, lst_map in q0.items():
        q_w7[f] = {}
        for ts, lst in lst_map.items():
            et = ts + 1
            if et >= hub["T"] - 1:
                continue
            out_l = []
            for c in lst:
                m = c["m"]
                if f == "S2" and not (hub["ht"][et, m] and hub["buyable_v3"][et, m] and np.isfinite(hub["ao"][et, m]) and hub["ao"][et, m] > 0):
                    continue
                if not c["buyable_next"]:
                    continue
                if f in ("S1", "S2", "S3") and tags.get((ts, m), False):
                    continue
                out_l.append({
                    "m": m, "sig_t": ts, "ent_t": et, "score": float(c["score"]),
                    "u_score": float(c["score"]), "tie": 0.0, "rank": c["rank"],
                    "p_in": float(hub["ao"][et, m]), "gap_pct": float(c["gap_pct"]),
                    "buy_mode": "OPEN", "name": c["name"], "sw2": c["sw2"],
                    "hold_override": None, "pol_amp": 0.0,
                })
                if len(out_l) >= 3:
                    break
            if out_l:
                q_w7[f][et] = out_l

    r30 = w7e.run_w7c_sim(hub, siphon, q_w7, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 30.0, th0, holds0, "PRIO", ("S1", "S3", "S2", "S4"))
    r120 = w7e.run_w7c_sim(hub, siphon, q_w7, ("S1", "S2", "S3", "S4"), IS_LO, VLT_HI, 120.0, th0, holds0, "PRIO", ("S1", "S3", "S2", "S4"))
    r07 = w7e.run_w7c_sim(hub, siphon, q_w7, ("S1", "S2", "S3", "S4"), "2025-07-01", VLT_HI, 30.0, th0, holds0, "PRIO", ("S1", "S3", "S2", "S4"))
    m30, m120, m07 = w3e.slice_7metrics(r30, IS_LO, VLT_HI), w3e.slice_7metrics(r120, IS_LO, VLT_HI), w3e.slice_7metrics(r07, "2025-07-01", VLT_HI)
    print(f"[Round 0 P1 Parity] 12/02={m30['mult']:.4f}x (n={m30['n']}, ex3={m30['ex3_mult']:.4f}x) | 120bp={m120['mult']:.4f}x | VLT07={m07['mult']:.4f}x | RSS={rss_mb()} MB")
    assert abs(m30["mult"] - 158.4283) < 1e-3 and m30["n"] == 85 and rss_mb() <= 1500.0


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    args = ap.parse_args()
    st = args.stage
    if st in ("iv", "full", "trunc"):
        subs = [f"{st}_v3_t2", f"{st}_v3_t1", f"{st}_w6b", f"{st}_erbo_base", f"{st}_erbo_mr", f"{st}_erbo_sfc", f"{st}_20cm_base", f"{st}_20cm_mr", f"{st}_20cm_sfc", f"{st}_w6a"]
        for s in subs:
            subprocess.run([sys.executable, __file__, "--stage", s], check=True)
    elif st.endswith("_v3_t2"):
        prep_v3_t2(st.split("_")[0])
    elif st.endswith("_v3_t1"):
        prep_v3_t1(st.split("_")[0])
    elif st.endswith("_w6b"):
        prep_w6b(st.split("_")[0])
    elif st.endswith("_base"):
        m, k, _ = st.split("_"); prep_swing_base(m, k)
    elif st.endswith("_mr"):
        m, k, _ = st.split("_"); prep_swing_mr(m, k)
    elif st.endswith("_sfc"):
        m, k, _ = st.split("_"); prep_swing_sfc(m, k)
    elif st.endswith("_w6a"):
        prep_w6a(st.split("_")[0])
    elif st == "r0_p1":
        verify_round0_p1()
    else:
        raise ValueError(f"Unknown stage: {st}")


if __name__ == "__main__":
    main()
