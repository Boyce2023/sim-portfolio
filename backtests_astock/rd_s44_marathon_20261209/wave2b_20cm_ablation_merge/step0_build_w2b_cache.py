#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_build_w2b_cache.py — Build unified 5Y & 2Y Wave 2B cache with Wave 1 features, 5Y C2, and alt exits."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w2b_lib as w2b  # noqa: E402
import _wave1c_lib as wlib  # noqa: E402
import _ice_lib as il  # noqa: E402
import _yf_data_lib as ydl  # noqa: E402
import step5_forward_mirror_daybyday_c2 as s5  # noqa: E402
import h6_mainline_height_and_guba_surge as h6m  # noqa: E402
import _exit_5m_lib as e5m  # noqa: E402
import engine_eval as d_ev  # noqa: E402
from step2_exit_tree_and_switch_is import build_is_score_features, make_equity_switch  # noqa: E402


def _enrich_df_5y(
    df: pd.DataFrame,
    sig_col: str,
    c6_col: str,
    abn_df: pd.DataFrame,
    h6_df: pd.DataFrame,
    c2_df: pd.DataFrame,
    dm: pd.DataFrame,
    h5: pd.DataFrame,
    dt5: pd.DataFrame,
) -> pd.DataFrame:
    d = df.copy()
    d["_sd"] = d[sig_col].astype(str).str[:10]
    d["_c6"] = d[c6_col].astype(str).str.zfill(6)
    abn_m = abn_df.rename(columns={"sig_date": "_sd", "code6": "_c6"}).drop_duplicates(["_sd", "_c6"])
    h6_m = h6_df.rename(columns={"sig_date": "_sd", "code6": "_c6"}).drop_duplicates(["_sd", "_c6"])
    c2_m = c2_df.rename(columns={"sig_date": "_sd", "c6": "_c6"}).drop_duplicates(["_sd", "_c6"])

    drop_ov = [c for c in abn_m.columns if c not in ("_sd", "_c6") and c in d.columns]
    if drop_ov:
        d = d.drop(columns=drop_ov)
    d = d.merge(abn_m, on=["_sd", "_c6"], how="left")

    h6_cols = ["_sd", "_c6", "sw2", "sw2_max_r20", "sw2_max_stk", "sw2_peer_stk", "kpl_max_r20", "kpl_max_stk", "kpl_peer_stk", "sec_max_r20", "sec_max_stk"]
    d = d.drop(columns=[c for c in h6_cols[2:] if c in d.columns]).merge(h6_m[h6_cols], on=["_sd", "_c6"], how="left")

    c2_cols = [c for c in c2_m.columns if c not in ("_sd", "_c6")]
    d = d.drop(columns=[c for c in c2_cols if c in d.columns]).merge(c2_m, on=["_sd", "_c6"], how="left")

    dm_m = dm[["date", "mkt_ice_flag", "mkt_ice_streak", "mkt_ice_3d_max"]].rename(columns={"date": "_sd"})
    h5_m = h5[["sig_date", "mkt_t", "ma60_ratio", "pct_250d"]].rename(columns={"sig_date": "_sd", "pct_250d": "mkt_amt_pct_250d"})
    dt_m = dt5[["date", "t1_max_dt", "t1_dt_cnt", "t1_wave1_dt", "t1_wave2_dt"]].rename(columns={"date": "_sd"})
    for tbl, cols in [(dm_m, ["mkt_ice_flag", "mkt_ice_streak", "mkt_ice_3d_max"]),
                      (h5_m, ["mkt_t", "ma60_ratio", "mkt_amt_pct_250d"]),
                      (dt_m, ["t1_max_dt", "t1_dt_cnt", "t1_wave1_dt", "t1_wave2_dt"])]:
        d = d.drop(columns=[c for c in cols if c in d.columns]).merge(tbl.drop_duplicates("_sd"), on="_sd", how="left")
    return d.drop(columns=["_sd", "_c6"])


def main() -> None:
    t0 = time.time()
    print("[Step0] Loading core caches & Wave 1 regime tables...", flush=True)
    p7c = pickle.load(open(w2b.S7C_DIR / "_cache/step7c_pit_cache.pkl", "rb"))
    daily_idx = pickle.load(open(w2b.PB20_DIR / "_cache/daily_idx20_full.pkl", "rb"))
    enr = pickle.load(open(w2b.W1C_DIR / "_cache/s41_enriched_with_abn.pkl", "rb"))
    assets = ydl.load_all_assets()
    import _ice_lib as il
    dm = il.build_or_load_ice_table()
    h5 = pd.read_csv(w2b.W1B_DIR / "h5_daily_mkt_turnover_regime.csv")
    dt5 = pd.read_csv(w2b.W1A_DIR / "h2a_daily_dt_regime_5y.csv")
    bars_12 = e5m.build_5m_map(w2b.SIM / "backtests_astock/rd_20cm_l1_l2_independent_5m_exit_20261204/_cache/exit_5m_l1_l2.parquet")

    all_dts = p7c["all_dts"]
    prev_5y = {all_dts[i]: all_dts[i - 1] for i in range(1, len(all_dts))}
    cal_full = [str(d)[:10] for d in assets["cal_full"]]
    prev_s4 = {cal_full[i]: cal_full[i - 1] for i in range(1, len(cal_full))}

    l4 = p7c["l4"].copy().reset_index(drop=True)
    l2 = p7c["l2"].copy().reset_index(drop=True)
    l1_raw = p7c["l1"]
    l1 = l1_raw[(l1_raw["old_elig_a"] | (l1_raw["old_elig_b"] & (l1_raw["old_score_uni"] >= 50.0)))].copy().reset_index(drop=True)
    for d in (l4, l2, l1):
        d["dt"] = d["dt"].astype(str).str[:10]
        d["c6"] = d["c6"].astype(str).str.zfill(6)
        d["sig_date"] = d["dt"].map(prev_5y).fillna(d["prev_dt"].astype(str).str[:10])

    duli_raw = pd.read_parquet(w2b.DULI_DIR / "_cache/master_full.parquet")
    duli = build_is_score_features(duli_raw)
    duli["dt"] = duli["buy_date"].astype(str).str[:10]
    duli["c6"] = duli["code6"].astype(str).str.zfill(6)
    duli["sig_date"] = duli["sig_date"].astype(str).str[:10]

    def _prep_s4(df_in: pd.DataFrame) -> pd.DataFrame:
        d = s5.apply_live_c2(s5.attach_live_helper_daybyday(df_in, prev_s4), 8.0)
        mcols = ["sid", "buy_date", "code6", "sig_date", "space_10d100_t1", "space_30d200_t1", "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "zdjk_json_same_dt"]
        src = df_in[mcols].drop_duplicates(["sid", "buy_date", "code6"])
        d = d.drop(columns=[c for c in mcols[3:] if c in d.columns]).merge(src, on=["sid", "buy_date", "code6"], how="left")
        d["sig_date"] = d["sig_date"].fillna(d["buy_date"].map(prev_5y)).astype(str).str[:10]
        return d

    d30_9, d80_9 = _prep_s4(enr["df30_9"]), _prep_s4(enr["df80_9"])
    dd20_s4 = enr["df_d20"][enr["df_d20"]["l6b_switch_on"]].copy()
    dd20_s4["sig_date"] = dd20_s4["signal_date"].astype(str).str[:10]

    # Collect all unique (sig_date, c6) across 5Y legs, duli, and ALL S4.3 >= 2025-01-01 candidates
    s4_p30 = d30_9[d30_9["buy_date"] >= "2025-01-01"]
    s4_p80 = d80_9[d80_9["buy_date"] >= "2025-01-01"]
    all_pairs = sorted(
        set(zip(l4["sig_date"], l4["c6"]))
        | set(zip(l2["sig_date"], l2["c6"]))
        | set(zip(l1["sig_date"], l1["c6"]))
        | set(zip(duli["sig_date"], duli["c6"]))
        | set(zip(s4_p30["sig_date"].astype(str), s4_p30["code6"].astype(str)))
        | set(zip(s4_p80["sig_date"].astype(str), s4_p80["code6"].astype(str)))
        | set(zip(dd20_s4["sig_date"], dd20_s4["code6"].astype(str).str.zfill(6)))
    )
    print(f"[Step0] Enriching {len(all_pairs)} unique (sig_date, c6) pairs (abn, H6a height, C2/SFC)...", flush=True)
    abn_df = wlib.compute_pit_abn_for_pairs(all_pairs)
    pair_u = pd.DataFrame(all_pairs, columns=["sig_date", "code6"])
    h6_df = h6m.attach_h6a_sector_height(pair_u, all_dts)
    c2_df = w2b.attach_5y_c2_and_sfc(all_pairs)

    l4 = _enrich_df_5y(l4, "sig_date", "c6", abn_df, h6_df, c2_df, dm, h5, dt5)
    l2 = _enrich_df_5y(l2, "sig_date", "c6", abn_df, h6_df, c2_df, dm, h5, dt5)
    l1 = _enrich_df_5y(l1, "sig_date", "c6", abn_df, h6_df, c2_df, dm, h5, dt5)
    duli = _enrich_df_5y(duli, "sig_date", "c6", abn_df, h6_df, c2_df, dm, h5, dt5)
    d30_9 = _enrich_df_5y(d30_9, "sig_date", "code6", abn_df, h6_df, c2_df, dm, h5, dt5)
    d80_9 = _enrich_df_5y(d80_9, "sig_date", "code6", abn_df, h6_df, c2_df, dm, h5, dt5)

    # Attach b1_250 / b2_clean / c1k_below onto s43 d30_9 & d80_9 for parity audit
    l4_flags = l4[["dt", "c6", "b1_250", "b1_pen", "b2_clean", "c1k_below", "old_ov"]].drop_duplicates(["dt", "c6"])
    for ds4 in (d30_9, d80_9):
        m = ds4.merge(l4_flags.rename(columns={"dt": "buy_date", "c6": "code6"}), on=["buy_date", "code6"], how="left")
        for c in ("b1_250", "b1_pen", "b2_clean", "c1k_below", "old_ov"):
            ds4[c] = m[c].values

    print("[Step0] Computing 5Y alternative exits for L4 / L2 / L1...", flush=True)
    mr_5y, si_5y = assets["mkt_risk_full"], assets["stk_inst_full"]
    l4 = w2b.sim_extra_20cm_exits(l4, daily_idx, mr_5y, si_5y, bars_map=None)
    l2 = w2b.sim_extra_20cm_exits(l2, daily_idx, mr_5y, si_5y, bars_map=bars_12)
    l1 = w2b.sim_extra_20cm_exits(l1, daily_idx, mr_5y, si_5y, bars_map=bars_12)

    pack = {
        "l4": l4, "l2": l2, "l1": l1, "duli": duli,
        "d30_9": d30_9, "d80_9": d80_9, "df_5b": enr["df_5b"], "df_d20": enr["df_d20"],
        "all_dts": all_dts, "adjc": p7c["adjc"], "csi300": p7c["csi300"], "csi1000": p7c["csi1000"],
        "abn_df": abn_df, "h6_df": h6_df, "c2_df": c2_df,
    }
    out_pkl = w2b.OUT_DIR / "_cache_w2b.pkl"
    with open(out_pkl, "wb") as f:
        pickle.dump(pack, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[Step0 DONE in {time.time() - t0:.1f}s] Saved {out_pkl.name}: l4={len(l4)}, l2={len(l2)}, l1={len(l1)}, duli={len(duli)}", flush=True)


if __name__ == "__main__":
    main()
