#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_extract_strategy_pools.py — Build all 7 raw base pools + active S4 pools + ledgers (2025-02-13..2026-12-03)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

from _zsxq_factor_lib import FACTOR_NAMES  # noqa: E402
import _atlas_eval_lib as ev  # noqa: E402

PANEL_130_PQ = CACHE_DIR / "panel_130f_2025_2026.parquet"
V22_CHAMP_CSV = SIM / "backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly/v22_trades_champion.csv"
PWL20_TRADES_CSV = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204/trades_best.csv"
PWL20_PANEL_PQ = SIM / "backtests_astock/rd_20cm_unified_pwl_20261204/_cache/panel20_enriched.parquet"
W2_FANGONG_PQ = SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet"


def attach_factors(df_in: pd.DataFrame, f_panel: pd.DataFrame, dt_col: str = "dt") -> pd.DataFrame:
    df = df_in.copy()
    if "dt" not in df.columns:
        df["dt"] = df[dt_col].astype(str).str[:10]
    if "c6" not in df.columns:
        src = "code6" if "code6" in df.columns else "code"
        df["c6"] = df[src].astype(str).str.zfill(6)
    drop_ov = [c for c in FACTOR_NAMES if c in df.columns]
    if drop_ov:
        df.drop(columns=drop_ov, inplace=True)
    m = df.merge(f_panel, on=["dt", "c6"], how="left")
    for c in FACTOR_NAMES:
        m[c] = m[c].fillna(0.0).astype(np.float32)
    return m


def main() -> None:
    t0 = time.time()
    print("[Step2] Loading 130-factor panel...", flush=True)
    panel = pd.read_parquet(PANEL_130_PQ)
    panel = panel[panel["dt"] >= "2025-02-13"].sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    cal_dates = sorted(panel["dt"].unique().tolist())
    c300_ret = ev.load_csi300_series(cal_dates)
    idx_map = ev.build_daily_index(panel)

    f_keep = ["dt", "c6", "open_ret", "prev_stk_amt_mkt_bps", "prev_amt_ratio_20d", "prev_ret_1d", "prev_ret_5d",
              "prev_lhb_lasa_buy_pct", "prev_seal_ratio", "prev_first_seal_hhmm", "prev_real_free_mcap_yi", "sw2"] + FACTOR_NAMES
    f_keep = list(dict.fromkeys(f_keep))
    f_panel = panel[f_keep].drop_duplicates(["dt", "c6"])
    print(f"[Step2] Panel loaded ({len(panel)} rows, {len(cal_dates)} dates) in {time.time()-t0:.1f}s", flush=True)

    hyg = (~panel["is_st"]) & (panel["listed_days"] > 5) & (~panel["is_yizi_open"]) & (panel["open"] > 0)
    raw_specs = [
        ("raw_1to2", hyg & (~panel["is_20cm"]) & (panel["prev_streak"] == 1), "zt_chain_t1"),
        ("raw_2to3", hyg & (~panel["is_20cm"]) & (panel["prev_streak"] == 2), "zt_chain_t1"),
        ("raw_3to4", hyg & (~panel["is_20cm"]) & (panel["prev_streak"] == 3), "zt_chain_t1"),
        ("raw_4to5", hyg & (~panel["is_20cm"]) & (panel["prev_streak"] >= 4), "zt_chain_t1"),
        ("raw_20cm_div", hyg & panel["is_20cm"] & (panel["prev_streak"] == 1) & (~panel["prev_is_yizi"].fillna(False)), "t1_close"),
        ("raw_20cm_lowdiv", hyg & panel["is_20cm"] & (panel["prev_streak"] == 1) & (~panel["prev_is_yizi"].fillna(False)) & (panel["open_ret"] < 0.0), "t1_close"),
        ("raw_high_dragon", hyg & (~panel["is_20cm"]) & (panel["prev_streak"] == 0) & (panel["prev_max_streak_5d"] >= 3), "t1_close"),
    ]

    datasets: dict[str, dict[str, Any]] = {}
    base_cols = ["dt", "c6", "name", "open_ret", "prev_streak", "prev_stk_amt_mkt_bps", "prev_amt_ratio_20d",
                 "prev_ret_1d", "prev_ret_5d", "prev_seal_ratio", "prev_first_seal_hhmm", "prev_lhb_lasa_buy_pct",
                 "prev_real_free_mcap_yi", "sw2"] + FACTOR_NAMES
    base_cols = list(dict.fromkeys(base_cols))

    for sname, mask, mode in raw_specs:
        sub = panel.loc[mask, base_cols].copy()
        sim = ev.batch_simulate(sub, idx_map, mode=mode)
        if mode == "zt_chain_t1":
            sim_t1 = ev.batch_simulate(sub[["dt", "c6"]], idx_map, mode="t1_close")
            sim["ret_t1_030"] = sim_t1["ret_030"].to_numpy()
            sim["ret_t1_080"] = sim_t1["ret_080"].to_numpy()
        d25 = (sim["dt"] <= "2025-12-31").sum()
        d26 = (sim["dt"] >= "2026-01-01").sum()
        print(f"  {sname:16s}: total={len(sim):5d} (2025={d25:4d}, 2026={d26:4d}, mode={mode})", flush=True)
        datasets[sname] = {
            "df": sim,
            "raw_day_030": sim.groupby("dt")["ret_030"].mean(),
            "raw_day_080": sim.groupby("dt")["ret_080"].mean(),
            "mode": mode,
            "kind": "raw_pool",
        }

    # Fangong surge days (ALL 7 completed surge waves in 2025-02..2026-12 + 2026-11-30 h3)
    print("[Step2] Loading s_fangong waves (2025-02..2026-12)...", flush=True)
    w2 = pd.read_parquet(W2_FANGONG_PQ)
    w2["dt"] = w2["buy_date"].astype(str).str[:10]
    w2["c6"] = w2["code6"].astype(str).str.zfill(6)
    w2 = w2[w2["dt"] >= "2025-02-13"].copy()
    # Attach 130 factors cleanly (overwrite base_cols from f_panel except fangong-specific cols)
    f_only = f_panel[["dt", "c6", "prev_stk_amt_mkt_bps"] + FACTOR_NAMES].drop_duplicates(["dt", "c6"])
    w2 = w2.merge(f_only, on=["dt", "c6"], how="left")
    for c in FACTOR_NAMES + ["prev_stk_amt_mkt_bps"]:
        w2[c] = w2[c].fillna(0.0).astype(np.float32)

    # For completed h5 waves (ret_h5 notna), use exact ret_h5; also simulate t3_close for 2026-11-30 check
    w2_comp = w2[w2["ret_h5"].notna()].copy()
    w2_comp["ret_030"] = w2_comp["ret_h5"].astype(float)
    w2_comp["ret_080"] = ((1.0 + w2_comp["ret_030"]) / (1.0 - 0.0030) * (1.0 - 0.0080) - 1.0)
    w2_comp["exit_date"] = w2_comp["exit_date_h5"].astype(str).str[:10]
    w2_comp["exit_hhmm"] = 1500
    w2_pg0 = w2_comp[w2_comp["p_gate"] == 0].copy()
    for fn, fdf in [("raw_fangong_pg0", w2_pg0), ("raw_fangong_all", w2_comp)]:
        print(f"  {fn:16s}: total={len(fdf):5d} (2025={(fdf['dt']<='2025-12-31').sum():4d}, 2026={(fdf['dt']>='2026-01-01').sum():4d}, waves={fdf['dt'].nunique()})", flush=True)
        datasets[fn] = {
            "df": fdf,
            "raw_day_030": fdf.groupby("dt")["ret_030"].mean(),
            "raw_day_080": fdf.groupby("dt")["ret_080"].mean(),
            "mode": "h5_fangong",
            "kind": "fangong",
        }

    # Active 20cm unified PWL pools (Branch A + Branch B eligible pools & trades_best.csv)
    print("[Step2] Loading rd_20cm_unified_pwl pools & trades_best...", flush=True)
    sys.path.insert(0, str(SIM / "backtests_astock/rd_20cm_unified_pwl_20261204"))
    import _unified_core as uc  # noqa: E402
    p20 = pd.read_parquet(PWL20_PANEL_PQ)
    p20 = p20[p20["dt"] >= "2025-02-13"].sort_values(["c6", "dt"], kind="mergesort").reset_index(drop=True)
    sc20 = uc.compute_unified_scores(p20)
    p20["score_a"] = sc20["raw_a"]
    p20["score_b"] = sc20["raw_b"]
    p20["score_unified"] = sc20["sc_rank"]
    p20["pass_unified"] = sc20["hit_u"]
    p20["elig_a"] = sc20["elig_a"]
    p20["elig_b"] = sc20["elig_b"]
    p20["hit_a"] = sc20["hit_a"]
    p20["hit_b"] = sc20["hit_b"]
    ab_mask = p20["elig_a"] | (p20["elig_b"] & (p20["score_b"] >= 6.0)) | p20["pass_unified"]
    p20_ab = p20.loc[ab_mask, ["dt", "c6", "name", "open_ret", "elig_a", "elig_b", "hit_a", "hit_b", "score_a", "score_b", "score_unified", "pass_unified"]].copy()
    p20_ab = ev.batch_simulate(p20_ab, idx_map, mode="t1_close")
    p20_ab = attach_factors(p20_ab, f_panel[["dt", "c6", "prev_stk_amt_mkt_bps"] + FACTOR_NAMES].drop_duplicates(["dt", "c6"]))
    datasets["pwl20_elig_ab"] = {
        "df": p20_ab,
        "raw_day_030": p20_ab.groupby("dt")["ret_030"].mean(),
        "raw_day_080": p20_ab.groupby("dt")["ret_080"].mean(),
        "mode": "t1_close",
        "kind": "pwl20_pool",
    }
    t20 = pd.read_csv(PWL20_TRADES_CSV)
    t20 = t20[t20["dt"] >= "2025-02-13"].copy()
    t20["c6"] = t20["c6"].astype(str).str.zfill(6)
    t20 = attach_factors(t20, f_panel[["dt", "c6", "prev_stk_amt_mkt_bps"] + FACTOR_NAMES].drop_duplicates(["dt", "c6"]))
    datasets["pwl20_best_trades"] = {
        "df": t20,
        "raw_day_030": t20.groupby("dt")["ret_030"].mean(),
        "raw_day_080": t20.groupby("dt")["ret_080"].mean(),
        "mode": "pwl20_trail",
        "kind": "ledger",
    }
    print(f"  pwl20_elig_ab={len(p20_ab)}, pwl20_best_trades={len(t20)}", flush=True)

    # Active S4 Tribunal Pools & v22_trades_champion
    print("[Step2] Loading S4 tribunal pools & v22_trades_champion...", flush=True)
    sys.path.insert(0, str(SIM / "backtests_astock/rd_v25_all7_human_factor_tribunal_20261203"))
    import tribunal_adapters_b as tb  # noqa: E402
    ctx = tb.load_all_context_and_bundles()
    f_join = f_panel[["dt", "c6", "prev_stk_amt_mkt_bps"] + FACTOR_NAMES].drop_duplicates(["dt", "c6"])
    trib_frames = []
    for sname in ("1to2", "2to3", "3to4", "4to5", "20cm", "high"):
        bdf = ctx["bundles"][sname]["full"].copy()
        bdf["dt"] = bdf["buy_date"].astype(str).str[:10]
        bdf = bdf[bdf["dt"] >= "2025-02-13"].copy()
        bdf["c6"] = bdf["c6"].astype(str).str.zfill(6)
        bdf["ret_030"] = bdf["net_ret_030"].astype(float)
        bdf["ret_080"] = bdf["net_ret_080"].astype(float)
        keep_t = ["dt", "c6", "exit_date", "exit_hhmm", "ret_030", "ret_080", "mtm_030", "mtm_080", "score_v25", "orig_pass_v25"]
        bdf = bdf[[c for c in keep_t if c in bdf.columns]].copy()
        bdf["strategy"] = sname
        bdf = attach_factors(bdf, f_join)
        datasets[f"trib_{sname}"] = {
            "df": bdf,
            "raw_day_030": bdf.groupby("dt")["ret_030"].mean(),
            "raw_day_080": bdf.groupby("dt")["ret_080"].mean(),
            "mode": f"trib_{sname}",
            "kind": "tribunal_pool",
        }
        trib_frames.append(bdf)
        print(f"  trib_{sname:8s}: total={len(bdf):4d} (pass={int(bdf['orig_pass_v25'].sum())})", flush=True)

    trib_all_pass = pd.concat([x[x["orig_pass_v25"].fillna(False)] for x in trib_frames], ignore_index=True)
    datasets["trib_s4_pass_all"] = {
        "df": trib_all_pass,
        "raw_day_030": trib_all_pass.groupby("dt")["ret_030"].mean(),
        "raw_day_080": trib_all_pass.groupby("dt")["ret_080"].mean(),
        "mode": "trib_pass",
        "kind": "tribunal_pass",
    }

    v22 = pd.read_csv(V22_CHAMP_CSV)
    v22 = v22[v22["buy_date"] >= "2025-02-13"].copy()
    v22["dt"] = v22["buy_date"].astype(str).str[:10]
    v22["c6"] = v22["code"].astype(str).str.zfill(6)
    v22["ret_030"] = v22["net_ret"].astype(float)
    v22["ret_080"] = v22["net_ret_080"].astype(float)
    v22 = attach_factors(v22, f_join)
    datasets["s4_v22_champ"] = {
        "df": v22,
        "raw_day_030": v22.groupby("dt")["ret_030"].mean(),
        "raw_day_080": v22.groupby("dt")["ret_080"].mean(),
        "mode": "v22_champ",
        "kind": "ledger",
    }
    print(f"  s4_v22_champ: total={len(v22)} (2025={(v22['dt']<='2025-12-31').sum()}, 2026={(v22['dt']>='2026-01-01').sum()})", flush=True)

    out_pkl = CACHE_DIR / "eval_datasets.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump({"cal_dates": cal_dates, "c300_ret": c300_ret, "datasets": datasets}, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step2] Saved {out_pkl} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
