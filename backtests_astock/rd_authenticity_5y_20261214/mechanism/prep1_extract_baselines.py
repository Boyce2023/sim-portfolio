#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Extract 5Y baseline ledgers (10cm ladders + 20cm L4/L2/L1) & Top30 winner/loser anatomy."""
from __future__ import annotations
import json, os, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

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

import step1_lo_factor_ablation as s1a  # noqa: E402
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL, REBUILD_PKL, load_daily_ashare  # noqa: E402
import _s42_pool_lib as spl  # noqa: E402
import step4_merged_portfolio_comparison as s4  # noqa: E402
import _w2b_lib as w2b  # noqa: E402

def _get_20cm_picked(pack: dict, leg: str) -> pd.DataFrame:
    df = pack[leg.lower()].copy().reset_index(drop=True)
    if leg == "L4":
        km = (~(df["c1k_below"].fillna(False) & df["old_ov"].fillna(False))).to_numpy(bool)
        sc = df["old_score_uni"].to_numpy(float)
    elif leg == "L2":
        f_same = df["fund_same_chg"].fillna(0.0).to_numpy(float)
        hn, br = df["hn_chg_pct"].fillna(0.0).to_numpy(float), df["brok_orgs90"].fillna(0.0).to_numpy(float)
        km = f_same < 8.0
        sc0 = df["old_score_uni"].to_numpy(float)
        sc = np.where((hn >= 10.0) | (br >= 2.0), np.maximum(70.01, sc0 - 5.0), sc0)
    else:
        km = (df["old_elig_a"] | df["old_elig_b"]).to_numpy(bool)
        sc = df["old_score_uni"].to_numpy(float)
    m = km & (sc >= 70.0) & df["ret_use"].notna()
    sub = df.loc[m].copy()
    sub["__sc"] = sc[m]
    cands = pd.DataFrame({
        "dt": sub["dt"].astype(str).str[:10], "exit_dt": sub["ed_use"].astype(str).str[:10],
        "hhmm": 925, "c6": sub["c6"].astype(str).str.zfill(6), "name": sub["name"].astype(str),
        "ret_gross": (1.0 + sub["ret_use"].astype(float)) / 0.997 - 1.0,
        "score": sub["__sc"].astype(float), "tie_bps": sub["tie_bps"].fillna(0.0).astype(float),
        "buy_ao": sub["adj_open"].astype(float), "leg": leg,
    }).sort_values(["dt", "c6", "score", "tie_bps"], ascending=[True, True, False, False], kind="mergesort")
    cands = cands.drop_duplicates(["dt", "c6"], keep="first").reset_index(drop=True)
    ev = w2b.calc_slot1_5y_metrics(cands, pack["all_dts"], pack["adjc"], pack["csi300"], pack["csi1000"],
                                   epochs=[("FULL_5Y", "2021-01-04", "2026-12-03")], keep_picked=True)
    pk = ev["FULL_5Y"]["_picked80"].copy()
    pk["net_ret_080"] = pk["net_ret"].astype(float)
    pk["strat"] = f"20cm_{leg}"
    return pk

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
    ledgers = {}
    d12 = pickle.load(open(W2A / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]
    ev12 = s1a.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, hf["score_active"].to_numpy(float),
        hf["sp_v"].to_numpy(float), hf["score_active"].to_numpy(float) - hf["f_v18_t3"].to_numpy(float),
        tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float), tf["sc_kpl"].to_numpy(float) - tf["f_v18_t3"].to_numpy(float))
    ledgers["1to2"] = ev12["_picked"].assign(strat="1to2")
    d23 = pickle.load(open(W2A / "_cache/w2a_2to3_data.pkl", "rb"))
    ev23 = s1a.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, d23["df_h"]["base_sc"].to_numpy(float), d23["df_tf"]["base_sc"].to_numpy(float), 15)
    ledgers["2to3"] = ev23["_picked"].assign(strat="2to3")
    d34 = pickle.load(open(W2A / "_cache/w2a_3to4_data.pkl", "rb"))
    ledgers["3to4"] = s1a.eval_3to4_variant(d34, s42, d34["df_all"]["base_sc"].to_numpy(float), 90.0, True)["_picked"].assign(strat="3to4")
    d45 = pickle.load(open(W2A / "_cache/w2a_4to5_data.pkl", "rb"))
    ledgers["4to5"] = s1a.eval_4to5_variant(d45, s42, d45["df_all"]["base_sc"].to_numpy(float), 114.0)["_picked"].assign(strat="4to5")
    pack = pickle.load(open(W2B / "_cache_w2b.pkl", "rb"))
    for leg in ("L4", "L2", "L1"):
        ledgers[f"20cm_{leg}"] = _get_20cm_picked(pack, leg)
    pickle.dump(ledgers, open(OUT / "baseline_ledgers.pkl", "wb"))
    print({k: (len(v), round(float(np.prod(1.0 + v["net_ret_080"])), 3)) for k, v in ledgers.items()})

if __name__ == "__main__":
    main()
