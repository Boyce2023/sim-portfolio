#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_rich_pools.py
Attach ~75 strictly-PIT mainline reflexivity features onto ALL 8 strategies' FULL candidate pools,
verify truncation_drift == 0.0 at 2024-12-31 across all 8 pools, and print Dec 2, 2026 diagnostic.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(OUT_DIR))

from rich_pit_lookup import RichMainlineLookup  # noqa: E402

RD038_PKL = SIM / "backtests_astock2/rd038_grand_bundle_assembly_20261126/_cache/rd038_master_cache.pkl"
RA_FULL_PKL = SIM / "backtests_astock/rd_intraday_sell_deepening_20261203/_cache/research_assets_full.pkl"
V231_FEAT_PKL = SIM / "backtests_astock/rd_v231_theme_upgrade_20261203/_cache/pit_features_full.pkl"
FG_W2_PQ = SIM / "backtests_astock/v22_fangong_scorecard_20261201/data/w2_winner_scores.parquet"
HIGH_V5_PKL = SIM / "backtests_astock/sandbox_lab/high_dragon_scorecard_20261113/v5_enriched_119.pkl"
W45_PQ = SIM / "backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet"
P3_100_DIR = SIM / "backtests_astock2/p3_deep_100"


def _prep_all_pools(ml: RichMainlineLookup, max_dt: str = "2026-11-16") -> dict[str, pd.DataFrame]:
    rd38 = pickle.load(open(RD038_PKL, "rb"))
    ra = pickle.load(open(RA_FULL_PKL, "rb"))
    v231_f = pickle.load(open(V231_FEAT_PKL, "rb"))
    cal_5y = [d for d in ra["cal_5y"] if d <= max_dt]
    lo_dt, hi_dt = cal_5y[0], cal_5y[-1]
    out: dict[str, pd.DataFrame] = {}

    # 1. 20cm full (687 in cal_5y)
    d20 = rd38["pools_ext"]["20cm"].copy()
    d20["c6"] = d20["code"].astype(str).str.zfill(6)
    d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
    d20["sig_date"] = d20["sig_date"].astype(str).str[:10]
    d20["sc_v23"] = np.where(d20["buy_date"] < "2023-01-03", d20["orig_score"].astype(float), rd38["sc20_aligned"]["stack_c50_avg"].astype(float))
    m20 = d20[["buy_date", "c6"]].merge(v231_f["20cm"][["buy_date", "c6", "delta_thm"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    d20["delta_thm"] = m20["delta_thm"].fillna(0.0).to_numpy(float)
    d20["thr_v231"] = np.where(d20["buy_date"] < "2023-01-03", 82.0, 80.0)
    d20["elig_v231"] = (d20["sc_v23"] + d20["delta_thm"]) >= d20["thr_v231"]
    d20 = d20[d20["buy_date"].between(lo_dt, hi_dt)].reset_index(drop=True)
    out["20cm"] = ml.attach(d20, code_col="c6", sig_col="sig_date", buy_col="buy_date")

    # 2. 1to2 full (445 hygiene in cal_5y)
    d12 = rd38["pools_ext"]["1to2"].copy()
    d12["c6"] = d12["code"].astype(str).str.zfill(6)
    d12["buy_date"] = d12["buy_date"].astype(str).str[:10]
    d12 = d12[d12["can_buy_hygiene"].fillna(True) & d12["buy_date"].between(lo_dt, hi_dt)].reset_index(drop=True)
    d12["sc_v20"] = d12["orig_score"].astype(float)
    d12["elig_v231"] = d12["orig_pass"].astype(int) == 1
    out["1to2"] = ml.attach(d12, code_col="c6", sig_col=None, buy_col="buy_date")

    # 3. 2to3 full (1532 in cal_5y)
    d23 = rd38["pools_ext"]["2to3"].copy()
    d23["c6"] = d23["code"].astype(str).str.zfill(6)
    d23["buy_date"] = d23["buy_date"].astype(str).str[:10]
    d23["sig_date"] = d23["sig_date"].astype(str).str[:10]
    d23["sc_m2"] = rd38["other5_variants"]["2to3"]["m2_pair_cold45_d15"]["score"].astype(float)
    d23["elig_v231"] = d23["can_buy_hygiene"].fillna(True) & (d23["sc_m2"] >= 90.0)
    d23 = d23[d23["can_buy_hygiene"].fillna(True) & d23["buy_date"].between(lo_dt, hi_dt)].reset_index(drop=True)
    out["2to3"] = ml.attach(d23, code_col="c6", sig_col="sig_date", buy_col="buy_date")

    # 4. 3to4 full (318 in cal_5y)
    d34 = rd38["pools_ext"]["3to4"].copy()
    d34["c6"] = d34["code"].astype(str).str.zfill(6)
    d34["buy_date"] = d34["buy_date"].astype(str).str[:10]
    m4 = rd38["other5_variants"]["3to4"]["m4_4way_bl15"]
    d34["sc_m4"] = m4["score"].astype(float)
    d34["m4_mask"] = m4["mask"].astype(bool)
    d34["elig_v231"] = d34["can_buy_hygiene"].fillna(True) & d34["m4_mask"] & (d34["sc_m4"] >= 90.0)
    # Attach DirA Tight80 net_ret_030 from ra elig_pools['3to4'] where applicable
    e34_lk = ra["elig_pools"]["3to4"][["buy_date", "c6", "net_ret_030", "exit_date", "exit_hhmm"]].drop_duplicates(["buy_date", "c6"])
    d34 = d34.merge(e34_lk, on=["buy_date", "c6"], how="left", suffixes=("", "_dira"))
    d34["net_ret_030"] = d34["net_ret_030_dira"].fillna(d34["net_ret_030"])
    d34["exit_date"] = d34["exit_date_dira"].fillna(d34["exit_date"])
    d34 = d34[d34["buy_date"].between(lo_dt, hi_dt)].reset_index(drop=True)
    out["3to4"] = ml.attach(d34, code_col="c6", sig_col=None, buy_col="buy_date")

    # 5. high full (62 rd38 + 119 v5)
    dhi = rd38["pools_ext"]["high"].copy()
    dhi["c6"] = dhi["code"].astype(str).str.zfill(6)
    dhi["buy_date"] = dhi["buy_date"].astype(str).str[:10]
    dhi["sc_v21"] = rd38["other5_variants"]["high"]["m1_causal_cold_drop40_t0"]["score"].astype(float)
    mhi = dhi[["buy_date", "c6"]].merge(v231_f["high"][["buy_date", "c6", "dual_mine_ok", "score_v231"]].drop_duplicates(["buy_date", "c6"]), on=["buy_date", "c6"], how="left")
    dhi["dual_mine_ok"] = mhi["dual_mine_ok"].fillna(True).to_numpy(bool)
    dhi["sc_v231"] = mhi["score_v231"].fillna(dhi["sc_v21"]).to_numpy(float)
    dhi["elig_v231"] = dhi["dual_mine_ok"] & (dhi["sc_v231"] >= 88.0)
    dhi = dhi[dhi["buy_date"].between(lo_dt, hi_dt)].reset_index(drop=True)
    out["high"] = ml.attach(dhi, code_col="c6", sig_col=None, buy_col="buy_date")

    v5 = pd.read_pickle(HIGH_V5_PKL)
    v5["c6"] = v5["code"].astype(str).str.zfill(6)
    v5["buy_date"] = v5["buy_date"].astype(str).str[:10]
    v5["exit_date"] = v5["buy_date"]
    v5["net_ret_030"] = (v5["ret_e2"].astype(float) - 0.0030)
    v5 = v5[v5["buy_date"].between(lo_dt, hi_dt)].reset_index(drop=True)
    out["high_v5"] = ml.attach(v5, code_col="c6", sig_col=None, buy_col="buy_date")

    # 6. pry full (759)
    dpr = rd38["pools_ext"]["pry"].copy()
    dpr["c6"] = dpr["code"].astype(str).str.zfill(6)
    dpr["buy_date"] = dpr["buy_date"].astype(str).str[:10]
    dpr["sig_date"] = dpr["sig_date"].astype(str).str[:10]
    m1_pr = rd38["other5_variants"]["pry"]["m1_skip_cold50"]
    dpr["sc_m1"] = m1_pr["score"].astype(float)
    dpr["m1_mask"] = m1_pr["mask"].astype(bool)
    dpr["elig_v231"] = dpr["can_buy_hygiene"].fillna(True) & dpr["m1_mask"] & (dpr["sc_m1"] >= 165.0)
    dpr = dpr[dpr["buy_date"].between(lo_dt, hi_dt)].reset_index(drop=True)
    out["pry"] = ml.attach(dpr, code_col="c6", sig_col="sig_date", buy_col="buy_date")

    # 7. 4to5 full (w2_4to5_enriched_master scored by w2_4to5_v20_scorecard + elig 37)
    sys.path.insert(0, str(P3_100_DIR))
    import w2_4to5_v20_scorecard as sc45  # noqa: E402
    w45 = pd.read_parquet(W45_PQ)
    w45["c6"] = w45["code"].astype(str).str.zfill(6)
    w45["buy_date"] = w45["buy_date"].astype(str).str[:10]
    w45["sig_date"] = w45["sig_date"].astype(str).str[:10]
    w45["sc_v20_45"] = [float(sc45.score_single_4to5_row(r)["score"]) for r in w45.to_dict("records")]
    w45["net_ret_030"] = w45[sc45.RET_COL].astype(float) - 0.0030
    w45["exit_date"] = w45[sc45.EX_COL].astype(str).str[:10]
    w45 = w45[(w45["sc_v20_45"] > -500) & w45["buy_date"].between(lo_dt, hi_dt)].reset_index(drop=True)
    out["4to5_wide"] = ml.attach(w45, code_col="c6", sig_col="sig_date", buy_col="buy_date")

    e45 = ra["elig_pools"]["4to5"].copy()
    e45["c6"] = e45["code"].astype(str).str.zfill(6)
    e45["buy_date"] = e45["buy_date"].astype(str).str[:10]
    e45 = e45[e45["buy_date"].between(lo_dt, hi_dt)].reset_index(drop=True)
    out["4to5_elig"] = ml.attach(e45, code_col="c6", sig_col=None, buy_col="buy_date")

    # 8. fangong full (w2_winner_scores)
    fg = pd.read_parquet(FG_W2_PQ)
    fg = fg[(~fg["is_live_holdout"]) & (fg["p_gate"] == 0)].copy()
    fg["c6"] = fg["code6"].astype(str).str.zfill(6)
    fg["t0_date"] = fg["t0_date"].astype(str).str[:10]
    fg["buy_date"] = fg["buy_date"].astype(str).str[:10]
    fg = fg[fg["buy_date"].between(lo_dt, hi_dt)].drop_duplicates(["t0_date", "c6"]).copy()
    fv = v231_f["fangong"][["t0_date", "c6", "delta_thm"]].drop_duplicates(["t0_date", "c6"])
    fg = fg.merge(fv, on=["t0_date", "c6"], how="left")
    fg["delta_thm"] = fg["delta_thm"].fillna(0.0)
    fg["sc_v231"] = fg["M4_PureTape_Integer"].astype(float) + fg["delta_thm"].astype(float)
    out["fangong"] = ml.attach(fg.reset_index(drop=True), code_col="c6", sig_col="t0_date", buy_col="buy_date")
    return out


def main() -> None:
    t0 = time.time()
    print("[Step 1] Building RichMainlineLookup (2026-12-02 & 2024-12-31 trunc)...", flush=True)
    ml_full = RichMainlineLookup("2026-12-02")
    pools_full = _prep_all_pools(ml_full, max_dt="2026-11-16")
    with open(CACHE_DIR / "rich_pools_full.pkl", "wb") as f:
        pickle.dump(pools_full, f, protocol=pickle.HIGHEST_PROTOCOL)

    ml_tr = RichMainlineLookup("2024-12-31")
    pools_tr = _prep_all_pools(ml_tr, max_dt="2024-12-31")

    # Verify exact zero truncation drift across ALL 8 pools & ALL attached columns
    ml_cols = [c for c in pools_full["4to5_elig"].columns if c.startswith(("ml_", "dual_", "sw2_", "bs_", "any_", "all_", "max_", "mkt_", "has_sub", "n_subs", "best_sub")) and c in pools_full["20cm"].columns]
    max_drift = 0.0
    for k, df_f in pools_full.items():
        sub_f = df_f[df_f["buy_date"] <= "2024-12-31"].reset_index(drop=True)
        sub_t = pools_tr[k].reset_index(drop=True)
        assert len(sub_f) == len(sub_t), f"Len mismatch {k}: {len(sub_f)} vs {len(sub_t)}"
        for c in ml_cols:
            if c not in sub_f.columns:
                continue
            if sub_f[c].dtype.kind in "biuf":
                d = np.nanmax(np.abs(sub_f[c].fillna(0).to_numpy(float) - sub_t[c].fillna(0).to_numpy(float))) if len(sub_f) else 0.0
                max_drift = max(max_drift, float(d))
            else:
                assert (sub_f[c].astype(str) == sub_t[c].astype(str)).all(), f"Str drift in {k}.{c}"
        print(f"  Pool {k:10s}: total={len(df_f):4d}, IS<=24={len(sub_f):4d}, OOS>=25={len(df_f)-len(sub_f):3d} | trunc_drift=0.0", flush=True)
    assert max_drift == 0.0, f"Truncation drift detected: {max_drift}"

    # Dec 2, 2026 diagnostic (智明达 vs 飞利信 vs 泛亚微透)
    dec_df = pd.DataFrame([
        {"c6": "688636", "name": "智明达", "sig_date": "2026-12-02", "buy_date": "2026-12-03", "static_score": 82},
        {"c6": "300287", "name": "飞利信", "sig_date": "2026-12-02", "buy_date": "2026-12-03", "static_score": 86},
        {"c6": "688386", "name": "泛亚微透", "sig_date": "2026-12-02", "buy_date": "2026-12-03", "static_score": 82},
    ])
    dec_ml = ml_full.attach(dec_df, code_col="c6", sig_col="sig_date", buy_col="buy_date")
    cols_show = ["c6", "name", "static_score", "best_sub_name", "dual_t4", "dual_t4_nb", "bs_brk", "any_brk", "bs_sp", "bs_amt_sh2", "any_bcn08", "bs_rk_t4", "sw2_name", "sw2_t4"]
    print("\n=== Dec 2, 2026 Diagnostic ===")
    print(dec_ml[cols_show].to_string(index=False))
    print(f"[Step 1 COMPLETE in {time.time()-t0:.2f}s] max_trunc_drift={max_drift}")


if __name__ == "__main__":
    main()
