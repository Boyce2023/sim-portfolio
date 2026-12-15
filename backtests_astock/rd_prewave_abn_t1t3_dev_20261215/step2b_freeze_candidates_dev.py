#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_freeze_candidates_dev.py — Final DEV (2021-2025) plateau check before freezing finalists for 2026 blind test."""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import _lib_prewave as lp  # noqa: E402
import _lib_sim as ls  # noqa: E402


def main() -> None:
    bms, c3_px, c3_ret, d2prev = lp.load_indices()
    cal = sorted(c3_px.keys())
    imaps = {k: np.array([float(bms[k].get(d, 0.0)) for d in cal], dtype=np.float64) for k in ("60", "00")}
    p_dev = pd.read_parquet(lp.CACHE_DIR / "prewave_mother_pool.parquet")
    p_dev = p_dev[p_dev["t1_date"] <= "2025-12-31"].copy().reset_index(drop=True)
    ohlc = pd.read_parquet(lp.CACHE_DIR / "prewave_cand_ohlc.parquet")
    stk_map = ls.build_stk_dict(ohlc[ohlc["date"] <= "2025-12-31"].copy(), cal)
    del ohlc

    a14 = p_dev["a14_t_ok"] & (p_dev["sp10_t"] > 0.0) & (p_dev["sp10_t"] <= 12.0)
    pw12 = (p_dev["wave_class"] == "PreWave_1_8d") & p_dev["pre_stk"].isin([1, 2])
    pwall = p_dev["wave_class"] == "PreWave_1_8d"

    skels = [
        ("RA_PW12_3_5B_AllMkt", False, a14 & pw12 & p_dev["streak"].between(3, 5)),
        ("RA_PW12_3_5B_Mkt1.3T", False, a14 & pw12 & p_dev["streak"].between(3, 5) & (p_dev["mkt_t"] >= 1.3)),
        ("RA_PWAll_3_5B_AllMkt", False, a14 & pwall & p_dev["streak"].between(3, 5)),
        ("RA_PWAll_3_5B_Mkt1.3T", False, a14 & pwall & p_dev["streak"].between(3, 5) & (p_dev["mkt_t"] >= 1.3)),
        ("RB_PW12_3_5B_AllMkt", True, a14 & pw12 & p_dev["streak"].between(3, 5)),
        ("RB_PW12_3_5B_Mkt1.3T", True, a14 & pw12 & p_dev["streak"].between(3, 5) & (p_dev["mkt_t"] >= 1.3)),
        ("RB_PWAll_3_5B_AllMkt", True, a14 & pwall & p_dev["streak"].between(3, 5)),
        ("RB_PWAll_3_5B_Mkt1.3T", True, a14 & pwall & p_dev["streak"].between(3, 5) & (p_dev["mkt_t"] >= 1.3)),
        ("RB_PW12_2_5B_AllMkt", True, a14 & pw12 & p_dev["streak"].between(2, 5)),
        ("RB_PW12_2_5B_Mkt1.3T", True, a14 & pw12 & p_dev["streak"].between(2, 5) & (p_dev["mkt_t"] >= 1.3)),
        ("RB_PWAll_2_5B_AllMkt", True, a14 & pwall & p_dev["streak"].between(2, 5)),
        ("RB_PWAll_2_5B_Mkt1.3T", True, a14 & pwall & p_dev["streak"].between(2, 5) & (p_dev["mkt_t"] >= 1.3)),
    ]
    exits = [
        ("H1_ZT", {"hold_cap": 1, "zt_ride": True}),
        ("H2_Fix", {"hold_cap": 2, "zt_ride": False}),
        ("H2_ZT", {"hold_cap": 2, "zt_ride": True}),
        ("H2_Fix_WC5", {"hold_cap": 2, "zt_ride": False, "weak_open_cut": -0.05}),
        ("H2_ZT_WC5", {"hold_cap": 2, "zt_ride": True, "weak_open_cut": -0.05}),
        ("H2_Fix_Abn97", {"hold_cap": 2, "zt_ride": False, "abn_dev": 0.97}),
    ]
    rows = []
    for snm, is_cl, msk in skels:
        for enm, cfg in exits:
            recs = []
            for r in p_dev[msk].itertuples(index=False):
                stk = stk_map.get(r.code6)
                if not stk or r.t1_date not in stk["d2i"] or not r.t1_is_next_td:
                    continue
                ok_e = (not r.t1_is_st and not r.t1_is_zt and not r.t1_is_dt and r.a14_t1_ok) if is_cl else (not r.t1_is_st and not (r.t1_is_yizi and r.t1_is_zt) and r.t1_open_ret < 0.095)
                if not ok_e:
                    continue
                ex = ls.sim_trade_daily(stk, stk["d2i"][r.t1_date], is_cl, imaps[r.code6[:2]], cfg)
                if ex.get("ok") and ex["exit_date"] <= "2025-12-31":
                    recs.append({**ex, "sig_date": r.t1_date if is_cl else r.sig_date, "code6": r.code6, "name": r.name, "t_amt_yi": r.t1_amt_yi if is_cl else r.t_amt_yi})
            df_t = pd.DataFrame(recs).drop_duplicates(["buy_date", "code6"]) if recs else pd.DataFrame()
            m21 = ls.eval_d15(df_t, cal, c3_px, c3_ret, d2prev, "2021-02-01", "2024-12-31", 1, 80)
            m25 = ls.eval_d15(df_t, cal, c3_px, c3_ret, d2prev, "2025-01-01", "2025-12-31", 1, 80)
            rows.append({"skel": snm, "exit": enm, "n21": m21["n_raw"], "wr21%": m21["wr%"], "dew21%": m21["dew%"], "nav21": m21["nav"],
                         "n25": m25["n_raw"], "wr25%": m25["wr%"], "avg25%": m25["avg%"], "nav25": m25["nav"], "ex1_25": m25["ex1_nav"], "mdd25%": m25["mdd%"]})
    out = pd.DataFrame(rows)
    out.to_csv(lp.OUT_DIR / "stage2b_dev_finalists.csv", index=False)
    print(out[out["exit"].isin(["H2_Fix", "H2_Fix_WC5", "H2_ZT_WC5"])].to_string(index=False))


if __name__ == "__main__":
    main()
