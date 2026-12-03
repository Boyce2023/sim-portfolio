#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1a_dissect_3to4.py
Strictly IS (<= 2024-12-31) forensic dissection of 3to4 V4.1+DirA exits:
  - Breakdown by exit reason (a_d5_cut, c_1345_guard, d_eod_close, dt_deferred)
  - What 13:45 guard saved vs 15:00 EOD close
  - Intraday 5m anatomy of IS losers & big-giveback winners (multi-window, VWAP, pullback, 2nd board-break, high-open fade)
Zero OOS peeking. Zero yfinance (D12).
"""
from __future__ import annotations

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.dont_write_bytecode = True
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent
P1A_DIR = SIM / "backtests_astock/v22_grand_convergence_20261126/p1a_3to4_4to5_mutual"

if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import step0_audit_baseline_and_coverage as s0  # noqa: E402


def main() -> None:
    v23_base = pickle.load(open(s0.TEN_CACHE / "v23_pools_full.pkl", "rb"))
    d_full = s0.e3v3_loader.load_e3v3_data(start_slice="2019-05-01", end_cutoff="2026-12-01", use_cache=True)

    p6 = v23_base["pools_by_fee"]["030"]["pool6"]
    p34_ss = p6[p6["strategy"] == "3to4"].copy()
    ss_keys = set(zip(p34_ss["buy_date"], p34_ss["code6"]))

    dirA = pd.read_parquet(P1A_DIR / "dirA_pass_Risk7D2_Tight80_raw.parquet")
    dirA["c6"] = dirA["code"].astype(str).str.zfill(6)
    dirA["bd"] = dirA["buy_date"].astype(str).str[:10]
    dirA["in_v23_ss"] = [((r.bd, r.c6) in ss_keys) for r in dirA.itertuples(index=False)]

    codes34 = set(dirA["c6"])
    raw_open_map, daily_by_code = s0.build_raw_open_and_daily(d_full, codes34)
    idx_5m = s0.load_intraday_indexes(codes34, raw_open_map)
    b5m = idx_5m["b5m_union"]

    # STRICTLY IS <= 2024-12-31 ONLY!
    is_df = dirA[dirA["bd"] <= "2024-12-31"].copy().reset_index(drop=True)
    print(f"[IS <= 2024-12-31] 3to4 total raw={len(is_df)}, in_v23_ss={int(is_df['in_v23_ss'].sum())}")
    print("\n--- Breakdown by baseline exit reason (IS raw / IS v23_ss) ---")
    for rsn, grp in is_df.groupby("reason"):
        g_ss = grp[grp["in_v23_ss"]]
        print(
            f"  {rsn:16s} | raw n={len(grp):2d} wr={(grp['net_ret_030']>0).mean()*100:5.1f}% mean={grp['net_ret_030'].mean()*100:+6.2f}% "
            f"| ss n={len(g_ss):2d} wr={(g_ss['net_ret_030']>0).mean()*100 if len(g_ss) else 0:5.1f}% mean={g_ss['net_ret_030'].mean()*100 if len(g_ss) else 0:+6.2f}%"
        )

    # Dissect c_1345_guard in IS: actual 13:45 exit vs holding to that day's 15:00 close
    print("\n--- 13:45 Guard Forensic in IS (13:45 sell vs same-day 15:00 close) ---")
    g_rows = []
    for r in is_df[is_df["reason"] == "c_1345_guard"].itertuples(index=False):
        dc = daily_by_code[r.c6]
        bi, ei = dc["d2i"][r.bd], dc["d2i"][str(r.exit_date)[:10]]
        e_cl_adj = float(dc["ac"][ei])
        b_adj = float(r.buy_price) * float(dc["adjf"][bi])
        eod_ret = (e_cl_adj / b_adj) * 0.9970 - 1.0
        g_rows.append({
            "bd": r.bd, "ed": str(r.exit_date)[:10], "c6": r.c6, "name": r.name,
            "ss": r.in_v23_ss, "hh": r.exit_hhmm,
            "act_ret": round(r.net_ret_030 * 100, 2), "eod_ret": round(eod_ret * 100, 2),
            "saved_pp": round((r.net_ret_030 - eod_ret) * 100, 2),
            "exit_day_cl_pct": round((dc["close_raw"][ei] / (dc["pac"][ei]/dc["adjf"][ei]) - 1)*100, 2),
            "exit_day_ex_pct": round((r.exit_price / (dc["pac"][ei]/dc["adjf"][ei]) - 1)*100, 2),
        })
    gdf = pd.DataFrame(g_rows)
    print(f"  Total 1345 triggers IS: n={len(gdf)}, mean actual={gdf['act_ret'].mean():+.2f}%, mean EOD={gdf['eod_ret'].mean():+.2f}%, mean saved={gdf['saved_pp'].mean():+.2f}pp, win_save={(gdf['saved_pp']>0).mean()*100:.1f}%")
    print(gdf.to_string(index=False))

    # Dissect IS losing trades & big giveback trades
    print("\n--- IS Losers & Big-Giveback (>5pp from peak) Intraday Dissection ---")
    f_rows = []
    for r in is_df.itertuples(index=False):
        dc = daily_by_code[r.c6]
        bi, ei = dc["d2i"][r.bd], dc["d2i"][str(r.exit_date)[:10]]
        b_adj = float(r.buy_price) * float(dc["adjf"][bi])
        max_ah = float(np.max(dc["ah"][bi + 1 : ei + 1]))
        peak_ret = (max_ah / b_adj) * 0.9970 - 1.0
        giveback = peak_ret - r.net_ret_030
        if r.net_ret_030 >= 0.0 and giveback < 0.05:
            continue
        ed_s = str(r.exit_date)[:10]
        arr_ed = b5m.get((r.c6, ed_s))
        zt_cnt_hold = sum(bool(dc["is_zt"][k]) for k in range(bi + 1, ei))
        ed_pck = float(dc["pac"][ei] / dc["adjf"][ei])
        ed_zt = float(dc["zt_px"][ei])
        ed_hi = float(dc["high_raw"][ei])
        ed_op = float(dc["open_raw"][ei])
        ed_cl = float(dc["close_raw"][ei])
        ed_op_pct = (ed_op / ed_pck - 1.0) * 100.0 if ed_pck > 0 else 0.0
        ed_hi_pct = (ed_hi / ed_pck - 1.0) * 100.0 if ed_pck > 0 else 0.0
        ed_cl_pct = (ed_cl / ed_pck - 1.0) * 100.0 if ed_pck > 0 else 0.0

        n_reopen = 0
        first_below_vwap_hh = None
        if arr_ed is not None and len(arr_ed) > 0 and r.exit_hhmm > 925:
            cv, ca = 0.0, 0.0
            was_zt = False
            for row5 in arr_ed:
                hh5, bo5, bh5, bl5, bc5, v5, a5 = row5
                cv += v5; ca += a5
                vw = ca / cv if cv > 0 else bc5
                if bh5 >= ed_zt - 0.01 and bc5 >= ed_zt - 0.01:
                    was_zt = True
                elif was_zt and bc5 < ed_zt - 0.01:
                    n_reopen += 1
                    was_zt = False
                if first_below_vwap_hh is None and hh5 >= 1000 and bc5 < vw:
                    first_below_vwap_hh = int(hh5)

        f_rows.append({
            "bd": r.bd, "ed": ed_s, "c6": r.c6, "nm": r.name, "ss": r.in_v23_ss,
            "rsn": r.reason, "eh": r.exit_hhmm, "hb": ei - bi, "dt_def": bool(r.dt_deferred),
            "ret": round(r.net_ret_030 * 100, 2), "pk": round(peak_ret * 100, 2),
            "gb": round(giveback * 100, 2),
            "ed_op%": round(ed_op_pct, 1), "ed_hi%": round(ed_hi_pct, 1), "ed_cl%": round(ed_cl_pct, 1),
            "zt_d": zt_cnt_hold, "reop": n_reopen, "vw_brk": first_below_vwap_hh,
        })
    fdf = pd.DataFrame(f_rows).sort_values(["ss", "ret"], ascending=[False, True])
    print(f"  IS losers/big-givebacks count={len(fdf)} (in v23_ss={int(fdf['ss'].sum())}):")
    print(fdf.head(45).to_string(index=False))


if __name__ == "__main__":
    main()
