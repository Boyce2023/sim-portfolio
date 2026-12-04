#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""w5_prep_data.py — Strict PIT Data Preparation for Wave 5.

Stages:
  --stage iv_v3     : IS+VAL (<=2025-06-30, ZERO VAULT) S1..S4 + Table 2 + Table 1 + slim_t2
  --stage iv_swing  : IS+VAL (<=2025-06-30, ZERO VAULT) ERBO + CM20 + Wave 4B Table 2 + Table 1
  --stage full_v3   : R10 ONLY (<=2026-12-02) S1..S4 + Table 2 + Table 1 + slim_t2
  --stage full_swing: R10 ONLY (<=2026-12-02) ERBO + CM20 + Wave 4B Table 2 + Table 1
  --stage trunc_v3  : <=2024-12-31 physical truncation S1..S4 + Table 2 + Table 1 + slim_t2
  --stage trunc_swing: <=2024-12-31 physical truncation ERBO + CM20 + Wave 4B Table 2 + Table 1

Zero yfinance (D12). Zero fwd_* columns retained. Peak RSS <= 1800 MB.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import os
import pickle
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION"

W5_DIR = Path(__file__).resolve().parent
COEV_DIR = W5_DIR.parent
W4A_DIR = COEV_DIR / "wave4a_core4_mainline_reflexivity"
W4B_DIR = COEV_DIR / "wave4b_erbo_20cm_mainline_reflexivity"
W2B_DIR = COEV_DIR / "wave2b_true_base_thermometer"
W2_DIR = COEV_DIR / "wave2_astock_thermometer"
W3_DIR = COEV_DIR / "wave3_six_strategy_grand_showdown"
W3B_DIR = COEV_DIR / "wave3b_cliff_hold_exit_opt"
W3C_DIR = COEV_DIR / "wave3b_adversarial_critic"
CACHE_DIR = W5_DIR / "_cache"

for _p in (
    str(W5_DIR), str(W4A_DIR), str(W4B_DIR), str(W2B_DIR), str(W2_DIR),
    str(W2_DIR / "track_erbo_thermo"), str(W2_DIR / "track_20cm_thermo"),
    str(W3_DIR), str(W3B_DIR), str(W3C_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import table2_pit_bridge as t2b  # noqa: E402
import run_s2_wave2b_10rounds as rs2  # noqa: E402
import run_s3_wave2b_10rounds as rs3  # noqa: E402
import run_s4_wave2b_10rounds as rs4  # noqa: E402
from step1_decomposition_atlas import build_slim_daily_t2_ctx  # noqa: E402


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _collect_term_cols(terms: list[dict[str, Any]]) -> set[str]:
    cols: set[str] = set()
    for t in terms:
        if t.get("kind") == "inter_mul":
            cols |= _collect_term_cols([t["a"], t["b"]])
        elif "col" in t:
            cols.add(str(t["col"]))
    return cols


def _w2b_w3b_keep_cols() -> set[str]:
    cols = {
        "ts", "date", "ticker", "j", "name", "sw2", "pol_sc", "r1", "amt20_yi",
        "buyable_next", "gap_pct", "orig_pass_gate",
        "sc_C_sector_leader", "sc_orig", "tie_orig", "tie_sec", "score", "orig_sc",
        "sc_T3_sec_in20", "sc_T3_dual_in20", "sc_T1B_k5", "sc_T1A_bnd_k1str", "sc_T1A_bnd_in20",
        "sc_unmap_k20_0", "sc_dual_unmap_only",
        "stk_kpl_1d", "stk_kpl_5d", "s5a_strict", "d6_s5a_strict",
        "d1_real_turn", "d1_real_free_mcap", "d1_clx_mine", "d1_pos180",
        "d2_is_star_688", "d2_is_20cm", "d2_hr10_t", "d2_hr30_t",
        "d3_lhasa_max_10d", "d4_sw2_r20", "d5_br_z60_t1", "d5_flash_sh5_t1", "d5_inst3_t1",
        "d8_xq_cs_5d", "d9_hb4_repack_10d", "d11_pm_hold",
        "thm_m1_early_no_siphon", "thm_m1x_20cm_1d", "thm_m1_max_board_1d", "thm_m1x_lb3_1d",
        "thm_m2_dead_any_sw2", "thm_m2_dead_narrative_sw2", "thm_m2_sw2_flash_rk5",
        "thm_m2_sw2_news_minus_px", "thm_cs_same_theme_promo2", "thm_fn_stk_24h_novel",
        "thm_st_zb20_rate_t",
        "t1o_m2_dead_any_sw2", "t1o_m2_sw2_flash_rk5", "t1o_lhb_t0_lhasa", "t1o_lhb_t0_org_buy",
        "t1o_m4_mkt_yizi", "t1o_us_drop_x_low_open", "t1o_us_1d_ret", "t1o_fn_stale_rehash",
    }
    cols |= _collect_term_cols(rs2.build_stage_candidates()["R9_Thm_B_Lock"]["terms"])
    cols |= _collect_term_cols(rs3.build_stage_candidates()["R7_Thm_A_Lock"]["terms"])
    cols |= _collect_term_cols(rs4.build_stage_candidates()["R9_Thm_B_Lock"]["terms"])
    return cols


def prep_v3(mode: str) -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = {"iv": "2025-06-30", "full": "2026-12-02", "trunc": "2024-12-31"}[mode]
    ctx = t2b.load_table2_context(cutoff)
    keep_base = _w2b_w3b_keep_cols()

    dfs: dict[str, pd.DataFrame] = {}
    pairs_req: set[tuple[str, str]] = set()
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
        keep_c = list(dict.fromkeys(keep_c))
        df = df[keep_c].copy()
        for c in df.columns:
            assert not c.startswith("fwd_"), f"FWD LEAK: {c}"
        df = t2b.attach_table2_features(df, ctx, t1_df=None)
        req_tickers.update(df["ticker"].astype(str).str[:6])
        pairs_req.update(zip(df["date"].astype(str).str[:10], df["ticker"].astype(str).str[:6]))
        dfs[fam] = df
        del df
        gc.collect()

    slim_ctx = build_slim_daily_t2_ctx(ctx, keep_tickers=req_tickers)
    with gzip.open(CACHE_DIR / f"w5_slim_t2_{mode}.pkl.gz", "wb") as f:
        pickle.dump(slim_ctx, f, protocol=pickle.HIGHEST_PROTOCOL)
    del ctx, slim_ctx
    gc.collect()

    t1_df = t2b.load_table1_for_candidates(pairs_req, cutoff).drop_duplicates(["date", "code6"], keep="first")
    for fam in ("S1", "S2", "S3", "S4"):
        df = dfs[fam].drop(columns=[c for c in dfs[fam].columns if c.startswith("t1_")], errors="ignore")
        df["_dt_k"] = df["date"].astype(str).str[:10]
        df["_c6_k"] = df["ticker"].astype(str).str[:6]
        res = df.merge(t1_df, left_on=["_dt_k", "_c6_k"], right_on=["date", "code6"], how="left", suffixes=("", "_drop_t1"))
        drop_c = [c for c in res.columns if c.endswith("_drop_t1") or c in ("_dt_k", "_c6_k", "code6")]
        res = res.drop(columns=[c for c in drop_c if c in res.columns])
        for c in res.columns:
            assert not c.startswith("fwd_"), f"FWD LEAK: {c}"
        res.to_parquet(CACHE_DIR / f"w5_{mode}_{fam.lower()}.parquet", index=False)
        del df, res
        gc.collect()
    del t1_df, dfs
    gc.collect()
    print(f"[prep_v3:{mode}] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0, f"RSS exceeded 1800 MB: {rss_mb()}"


SWING_MR_KEEP = [
    "mr_any_q1", "mr_any_q2", "mr_any_q1q2", "mr_any_q3", "mr_any_brk", "mr_any_brk_rec",
    "mr_any_q2q1", "mr_bsub_tr_q1_to_q34", "mr_bsub_q1_streak", "mr_bsub_score_track2_money",
    "mr_bsub_score_track4_reflex", "mr_dual_score_track4_reflex", "mr_max_el20_2d",
    "mr_max_b05_2d", "mr_max_b08_2d", "mr_dual_F_lhb_inst_cnt_2d", "mr_sw2_F_flash_1d_z60",
    "mr_sw2_F_us_decouple_signal", "mr_dual_F_big_core_dn", "mr_dual_other_top1_r1",
    "mr_scis_rel5", "mr_dual_F_rel_spread_ratio_2d", "mr_bsub_F_reg_suppression_5d",
    "mr_bsub_ex_10d_prior", "mr_bsub_F_news_to_flow_spiral",
]


def prep_swing_base(mode: str, kind: str) -> None:
    t0 = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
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
    print(f"[prep_swing_base:{mode}:{kind}] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0, f"RSS exceeded 1800 MB: {rss_mb()}"


def prep_swing_mr(mode: str, kind: str) -> None:
    t0 = time.time()
    import wave4b_features as w4f

    cutoff = {"iv": "2025-06-30", "full": "2026-12-02", "trunc": "2024-12-31"}[mode]
    tmp_p = CACHE_DIR / f"_tmp_{mode}_{kind}.parquet"
    out = pd.read_parquet(tmp_p)
    ctx = w4f.Wave4BFeatureContext(cutoff=cutoff, max_date_load=cutoff)
    feats_mr = ctx.attach_to_pool(out[["sig_date", "code"]], include_sfc=False)
    del ctx; gc.collect()
    keep_mr = [c for c in feats_mr.columns if c in SWING_MR_KEEP]
    res = pd.concat([out, feats_mr[keep_mr]], axis=1)
    res.to_parquet(tmp_p, index=False)
    print(f"[prep_swing_mr:{mode}:{kind}] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0, f"RSS exceeded 1800 MB: {rss_mb()}"


def prep_swing_sfc(mode: str, kind: str) -> None:
    t0 = time.time()
    import wave4b_features as w4f
    from step1_systematic_decomposition import SFC_COMPACT_COLS
    from readout_erbo import compute_erbo_readouts
    from readout_20cm import compute_cm20_readouts

    cutoff = {"iv": "2025-06-30", "full": "2026-12-02", "trunc": "2024-12-31"}[mode]
    tag = "20241231" if cutoff == "2024-12-31" else "20261202"
    cal = list(np.load(w4f.RES_CACHE / f"stock_theme_pit_{tag}.npz", allow_pickle=True)["cal"])
    tmp_p = CACHE_DIR / f"_tmp_{mode}_{kind}.parquet"
    df_mr = pd.read_parquet(tmp_p)
    keys_df = pd.DataFrame({"date": df_mr["sig_date"].astype(str), "code6": df_mr["code"].astype(str).str.zfill(6)})
    sfc_df = w4f._stream_sfc_for_keys(keys_df, cutoff, SFC_COMPACT_COLS, cal)
    feats = pd.concat([df_mr[[c for c in df_mr.columns if c.startswith("mr_") or c in ("d1_fmv_yi", "sc_final_eod", "sc_inst_eod", "sc_inst_t1o", "tie_thermo")]], sfc_df], axis=1)
    ro = compute_erbo_readouts(feats) if kind == "erbo" else compute_cm20_readouts(feats)
    ro_cols = [c for c in ro.columns if c not in df_mr.columns]
    sfc_cols = [c for c in sfc_df.columns if c not in df_mr.columns and c not in ro_cols]
    res = pd.concat([df_mr, ro[ro_cols], sfc_df[sfc_cols]], axis=1)
    out_name = "erbo" if kind == "erbo" else "cm20"
    res.to_parquet(CACHE_DIR / f"w5_{mode}_{out_name}.parquet", index=False)
    tmp_p.unlink(missing_ok=True)
    print(f"[prep_swing_sfc:{mode}:{kind}] done in {time.time()-t0:.1f}s | RSS={rss_mb()} MB")
    assert rss_mb() <= 1800.0, f"RSS exceeded 1800 MB: {rss_mb()}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    args = ap.parse_args()
    st = args.stage
    if st in ("iv", "full", "trunc"):
        subs = [f"{st}_v3", f"{st}_erbo_base", f"{st}_erbo_mr", f"{st}_erbo_sfc", f"{st}_20cm_base", f"{st}_20cm_mr", f"{st}_20cm_sfc"]
        for s in subs:
            subprocess.run([sys.executable, __file__, "--stage", s], check=True)
    elif st.endswith("_swing"):
        mode = st.split("_")[0]
        for s in (f"{mode}_erbo_base", f"{mode}_erbo_mr", f"{mode}_erbo_sfc", f"{mode}_20cm_base", f"{mode}_20cm_mr", f"{mode}_20cm_sfc"):
            subprocess.run([sys.executable, __file__, "--stage", s], check=True)
    elif st.endswith("_v3"):
        prep_v3(st.split("_")[0])
    elif st.endswith("_base"):
        m, k, _ = st.split("_")
        prep_swing_base(m, k)
    elif st.endswith("_mr"):
        m, k, _ = st.split("_")
        prep_swing_mr(m, k)
    elif st.endswith("_sfc"):
        m, k, _ = st.split("_")
        prep_swing_sfc(m, k)
    else:
        raise ValueError(f"Unknown stage: {st}")


if __name__ == "__main__":
    main()
