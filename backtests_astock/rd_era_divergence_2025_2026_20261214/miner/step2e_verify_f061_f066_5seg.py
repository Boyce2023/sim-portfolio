#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2e_verify_f061_f066_5seg.py — 5-period + turnover verification for F061 atomic pool & F066 old-leader clues."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _miner_common import OUT_DIR, SIM, eval_dew_spread_5seg, load_mkt_amt_t1_map

L23_DIR = SIM / "backtests_astock/rd_tgb_top10_3lines_20261211/line23_atomic_inject_replace"
if str(L23_DIR) not in sys.path:
    sys.path.insert(0, str(L23_DIR))
import _atomic_common  # noqa: E402, F401


def main() -> None:
    t0 = time.time()
    amt_map = load_mkt_amt_t1_map()
    pkg = pickle.load(open(L23_DIR / "_cache/_atomic_pools_cache.pkl", "rb"))
    lps = pkg["leg_pools"]

    # 1. Verify top F061 atomic pool signals on exact S4.5 strategy pools
    specs_f061 = [
        ("s_1to2", "t1_amt_ratio20", lambda d: d["t1_amt_ratio20"].fillna(0) >= 1.0, ">=1.0"),
        ("s_1to2", "t1_dd_from_20d_high", lambda d: d["t1_dd_from_20d_high"].fillna(-1) >= -0.05, ">=-5%"),
        ("s_1to2", "t1_margin_elig", lambda d: d["t1_margin_elig"].fillna(0) > 0.5, "==1"),
        ("s_2to3", "t1_dd_from_20d_high", lambda d: d["t1_dd_from_20d_high"].fillna(-1) >= -0.05, ">=-5%"),
        ("s_2to3", "t1_rz_amt_share", lambda d: d["t1_rz_amt_share"].fillna(0) >= 0.08, ">=8%"),
        ("s_3to4", "t1_fund_cnt_strict_pit", lambda d: d["t1_fund_cnt_strict_pit"].fillna(0) > 0, ">=1"),
        ("s_3to4", "t1_mkt_amt_ratio_20d", lambda d: d["t1_mkt_amt_ratio_20d"].fillna(0) >= 1.0, ">=1.0"),
        ("s_3to4", "t1_lhb_5d_inst_yi", lambda d: d["t1_lhb_5d_inst_yi"].fillna(0) > 0, ">0"),
        ("s_4to5", "t1_amt_yi", lambda d: d["t1_amt_yi"].fillna(0) >= 10.0, ">=10yi"),
        ("s_4to5", "t1_turn_pct", lambda d: d["t1_turn_pct"].fillna(0) >= 20.0, ">=20%"),
        ("s_20cm_l4_v11", "t1_lock_top10_pct", lambda d: d["t1_lock_top10_pct"].fillna(0) >= 40.0, ">=40%"),
        ("s_20cm_l4_v11", "t1_lhb_5d_inst_yi", lambda d: d["t1_lhb_5d_inst_yi"].fillna(0) > 0, ">0"),
        ("s_20cm_l2_inst", "t1_turn_20d_mean", lambda d: d["t1_turn_20d_mean"].fillna(0) >= 4.0, ">=4%"),
        ("s_20cm_l1_lowopen", "t1_zt_cnt_60d", lambda d: d["t1_zt_cnt_60d"].fillna(0) >= 2.0, ">=2"),
    ]
    out_f061: list[dict[str, Any]] = []
    for leg, col, mfn, rule in specs_f061:
        df = lps[leg].copy()
        rcol = "net_ret_080" if "net_ret_080" in df.columns else "net_ret"
        dt_c = "buy_date" if "buy_date" in df.columns else "dt"
        gm = mfn(df).to_numpy(bool)
        seg5 = eval_dew_spread_5seg(df, gm, ~gm, amt_map, dt_c, rcol)
        out_f061.append({"source": "F061_ATOMIC_S1", "fid": "F061_POOL", "strategy": leg, "factor": col, "rule": rule, "seg5": seg5})

    # 2. Verify F066 old_leader Table 1 unbiased transitions
    u = pd.read_parquet(SIM / "backtests_astock/rd_old_leader_rotation_20261211/track1_family_gate01234/_cache/unbiased_transitions_5y.parquet")
    out_f066: list[dict[str, Any]] = []
    for grp, col in [("10cm_4B+", "R8_breakout_old"), ("10cm_4B+", "R7_fresh_in_active_sw2_500"), ("20cm_2B+", "R7_fresh_in_active_sw2_180"), ("20cm_2B+", "R10b_kpl_fresh")]:
        sub = u[u["grp"] == grp].copy()
        gm = (sub[col].fillna(0) > 0.5).to_numpy(bool)
        seg5 = eval_dew_spread_5seg(sub, gm, ~gm, amt_map, "buy_date", "net_ret_080")
        out_f066.append({"source": "F066_G1", "fid": "F066", "strategy": grp, "factor": col, "rule": ">0.5", "seg5": seg5})

    payload = {"f061_pool": out_f061, "f066_g1": out_f066}
    (OUT_DIR / "_verified_f061_f066_5seg.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Verified {len(out_f061)} F061 + {len(out_f066)} F066 in {time.time()-t0:.1f}s")
    for r in out_f061 + out_f066:
        s = r["seg5"]
        sp = lambda k: s.get(k, {}).get("sp")
        print(f"  {r['strategy']:16s} | {r['factor']:24s} ({r['rule']:6s}) | 21Q3/24Q4/25/26/26H2: "
              f"{sp('P1a_21_24Q3')}/{sp('P1b_24Q4')}/{sp('P2_2025')}/{sp('P3_2026OOS')}/{sp('P4_26H2')} "
              f"| AMT: {sp('AMT_LT_13T')}/{sp('AMT_GE_13T')} (Y25:{sp('Y25_LT_13T')}/{sp('Y25_GE_13T')})")


if __name__ == "__main__":
    main()
