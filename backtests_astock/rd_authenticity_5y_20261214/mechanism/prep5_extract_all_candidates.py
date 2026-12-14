#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Extract ALL passing candidate pools (before single-slot top-1 pick) for same-day rerank & 5-dim tests."""
from __future__ import annotations
import json, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT = SIM / "backtests_astock/rd_authenticity_5y_20261214/mechanism"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
W2B = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge"
for _p in (W2A, W2B):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2a_common as wc  # noqa: E402
import step1_lo_factor_ablation as s1a  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL, REBUILD_PKL, load_daily_ashare  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
import _s9b_dual_lib as s9b  # noqa: E402

def main() -> None:
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    ra_full = pickle.load(open(REBUILD_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
    df_d18 = load_daily_ashare("2018-01-01", "2026-12-03")

    # Capture sub (full passing candidate pool) by monkey-patching wc.eval_single_slot_d15 temporarily
    pools = {}
    orig_eval = wc.eval_single_slot_d15
    def _cap(sub, strat, cal, c300):
        pools[strat] = sub.copy()
        return orig_eval(sub, strat, cal, c300)
    wc.eval_single_slot_d15 = _cap

    d12 = pickle.load(open(W2A / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]
    s1a.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, hf["score_active"].to_numpy(float),
        hf["sp_v"].to_numpy(float), hf["score_active"].to_numpy(float) - hf["f_v18_t3"].to_numpy(float),
        tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float), tf["sc_kpl"].to_numpy(float) - tf["f_v18_t3"].to_numpy(float))
    # Attach plate_sz & plate from hf/tf onto 1to2 pool
    p12_meta = pd.concat([
        hf[["d2_dt", "c6", "plate", "p_sz"]].rename(columns={"d2_dt": "dt", "p_sz": "plate_sz"}),
        tf[["dt", "c6", "plate", "p_sz"]].rename(columns={"p_sz": "plate_sz"}),
    ], ignore_index=True).drop_duplicates(["dt", "c6"])
    pools["1to2"] = pools["1to2"].merge(p12_meta, on=["dt", "c6"], how="left")

    d23 = pickle.load(open(W2A / "_cache/w2a_2to3_data.pkl", "rb"))
    s1a.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, d23["df_h"]["base_sc"].to_numpy(float), d23["df_tf"]["base_sc"].to_numpy(float), 15)
    p23_meta = pd.concat([
        d23["df_h"][["dt", "c6", "plate", "plate_sz", "sig_date"]],
        d23["df_tf"][["dt", "c6", "plate", "plate_sz", "sig_date"]],
    ], ignore_index=True).drop_duplicates(["dt", "c6"])
    pools["2to3"] = pools["2to3"].merge(p23_meta, on=["dt", "c6"], how="left")

    d34 = pickle.load(open(W2A / "_cache/w2a_3to4_data.pkl", "rb"))
    s1a.eval_3to4_variant(d34, s42, d34["df_all"]["base_sc"].to_numpy(float), 90.0, True)
    d45 = pickle.load(open(W2A / "_cache/w2a_4to5_data.pkl", "rb"))
    s1a.eval_4to5_variant(d45, s42, d45["df_all"]["base_sc"].to_numpy(float), 114.0)
    wc.eval_single_slot_d15 = orig_eval

    # 20cm L4, L2, L1 passing candidates
    pack = pickle.load(open(W2B / "_cache_w2b.pkl", "rb"))
    for leg in ("L4", "L2", "L1"):
        df = pack[leg.lower()].copy().reset_index(drop=True)
        if leg == "L4":
            km = (~(df["c1k_below"].fillna(False) & df["old_ov"].fillna(False))).to_numpy(bool)
            sc = df["old_score_uni"].to_numpy(float)
        elif leg == "L2":
            km = df["fund_same_chg"].fillna(0.0).to_numpy(float) < 8.0
            sc0 = df["old_score_uni"].to_numpy(float)
            sc = np.where((df["hn_chg_pct"].fillna(0.0).to_numpy(float) >= 10.0) | (df["brok_orgs90"].fillna(0.0).to_numpy(float) >= 2.0), np.maximum(70.01, sc0 - 5.0), sc0)
        else:
            km = (df["old_elig_a"] | df["old_elig_b"]).to_numpy(bool)
            sc = df["old_score_uni"].to_numpy(float)
        m = km & (sc >= 70.0) & df["ret_use"].notna()
        sub = df.loc[m].copy()
        sub["_sc_use"] = sc[m]
        sub["dt"] = sub["dt"].astype(str).str[:10]
        sub["c6"] = sub["c6"].astype(str).str.zfill(6)
        sub["net_ret_080"] = (1.0 + sub["ret_use"].astype(float)) / 0.997 * 0.992 - 1.0
        pools[f"20cm_{leg}"] = sub.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)

    pickle.dump({"pools": pools, "cal_10cm": s42["cal"], "c300_10cm": s42["c300"]}, open(OUT / "passing_pools.pkl", "wb"))
    for k, v in pools.items():
        dc = v.groupby("dt").size()
        print(f"{k}: cands={len(v)} days={len(dc)} multi_cand_days={(dc>=2).sum()} ({(dc>=2).mean()*100:.1f}%) max_per_day={dc.max()}")

if __name__ == "__main__":
    main()
