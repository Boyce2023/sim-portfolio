#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""backtest_sell_relay.py — 5m Dynamic Sell-Tree Backtest across 1to2, 2to3, 3to4."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
W2A = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation")
for _p in (CUR, W2A):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _relay_sim as rsim  # noqa: E402
import _w2a_common as wc  # noqa: E402


def _run_variant(df: pd.DataFrame, strat: str, pkg: dict, name: str, rcfg: dict | None) -> tuple[dict, pd.DataFrame]:
    sub = df.copy()
    recs = sub.to_dict("records")
    new_r80, new_r30, new_ed, new_eh, new_pairs, new_eao, new_rsn = [], [], [], [], [], [], []
    for r in recs:
        res80 = rsim.sim_10cm_with_relay(r, strat, pkg, rcfg, fee_rt=0.0080)
        res30 = rsim.sim_10cm_with_relay(r, strat, pkg, rcfg, fee_rt=0.0030)
        new_r80.append(res80["net_ret"])
        new_r30.append(res30["net_ret"])
        new_ed.append(res80["exit_dt"])
        new_eh.append(res80["exit_hhmm"])
        new_pairs.append(res30["mtm_pairs"])
        new_eao.append(res80["exit_at_open"])
        new_rsn.append(res80["exit_reason"])
    sub["net_ret_080"] = new_r80
    sub["net_ret_030"] = new_r30
    sub["exit_dt"] = new_ed
    sub["exit_hhmm"] = new_eh
    sub["mtm_pairs_030"] = new_pairs
    sub["exit_at_open"] = new_eao
    sub["exit_reason"] = new_rsn
    ev = wc.eval_single_slot_d15(sub, strat, pkg["cal"], pkg["c300"])
    return ev, sub


def _summarize(strat: str, name: str, ev: dict, sub: pd.DataFrame, base_sub: pd.DataFrame) -> dict[str, Any]:
    row: dict[str, Any] = {"strat": strat, "variant": name}
    for ep, short in [("P1_21_24", "21_24"), ("P2_2025", "25"), ("P5_26_ALL", "26"), ("P6_5Y", "5Y")]:
        m = ev[ep]
        for k in ("n", "wr80", "avg80", "nav80", "ex300_pp", "mdd80", "plr80"):
            row[f"{short}_{k}"] = m[k]
    row["5Y_nav30"] = ev["P6_5Y"]["nav30"]
    row["5Y_ex3_x80"] = ev["P6_5Y"]["ex3_x80"]
    # Full-pool equal-weight & DEW across sealed trades
    s_all = sub[sub["t0_is_zt"]]
    b_all = base_sub[base_sub["t0_is_zt"]]
    diff_mask = np.abs(s_all["net_ret_080"].to_numpy(float) - b_all["net_ret_080"].to_numpy(float)) > 1e-6
    row["mod_n"] = int(diff_mask.sum())
    row["pool_avg80"] = round(float(s_all["net_ret_080"].mean() * 100.0), 2) if not s_all.empty else 0.0
    row["pool_dew80"] = round(float(s_all.groupby("dt")["net_ret_080"].mean().mean() * 100.0), 2) if not s_all.empty else 0.0
    return row


def _get_variants(strat: str) -> list[tuple[str, dict | None]]:
    b_zt = lambda r: bool(r.get("t0_is_zt", False))
    v_fd = lambda r: b_zt(r) and bool(r.get("nxt_veto_fund", False))
    v_oh = lambda r: b_zt(r) and bool(r.get("nxt_veto_open_hi", False)) and (not bool(r.get("nxt_veto_fund", False)))
    v_ol = lambda r: b_zt(r) and bool(r.get("nxt_veto_open_lo", False)) and (not bool(r.get("nxt_veto_fund", False)))
    p_nx = lambda r: b_zt(r) and bool(r.get("nxt_passed_next", False))

    if strat == "1to2":
        lo_in = lambda r: v_fd(r) or (b_zt(r) and (not bool(r.get("nxt_veto_open_win", False))) and float(r.get("nxt_score_raw") or 999) < 70.0)
        hi_nop = lambda r: b_zt(r) and (not bool(r.get("nxt_veto_fund", False))) and float(r.get("nxt_score_no_open") or -999) >= 85.0
        true_df = lambda r: b_zt(r) and bool(r.get("nxt_tox_90d") or r.get("nxt_reg_10d") or r.get("nxt_a1_a4") or float(r.get("nxt_sv_org_60d") or 0) >= 20 or float(r.get("nxt_xq_cnt_next") or 0) >= 4)
        no_df = lambda r: b_zt(r) and (not true_df(r))
        true_df_or_lo = lambda r: true_df(r) or (b_zt(r) and (not bool(r.get("nxt_veto_open_win", False))) and float(r.get("nxt_score_raw") or 999) < 70.0)
        tox_only = lambda r: b_zt(r) and bool(r.get("nxt_tox_90d"))
        return [
            ("00_BASE", None),
            ("01_DROP_M1", {"mode": "drop_m1", "cond_fn": b_zt}),
            ("CTRL_ALL_0935_WK", {"mode": "cut_0935_weak", "cond_fn": b_zt}),
            ("CTRL_NODEF_0935_WK", {"mode": "cut_0935_weak", "cond_fn": no_df}),
            ("L1_DEFECT_0925", {"mode": "open_0925", "cond_fn": v_fd}),
            ("L2_DEFECT_0935_WK", {"mode": "cut_0935_weak", "cond_fn": v_fd}),
            ("L2b_TRUEDEF_0935_WK", {"mode": "cut_0935_weak", "cond_fn": true_df}),
            ("L2c_TRUEDEF_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": true_df}),
            ("L2d_TOXONLY_0935_WK", {"mode": "cut_0935_weak", "cond_fn": tox_only}),
            ("L2e_TRUEDEFLO70_0935_WK", {"mode": "cut_0935_weak", "cond_fn": true_df_or_lo}),
            ("L2f_TRUEDEFLO70_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": true_df_or_lo}),
            ("L3_DEFECT_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": v_fd}),
            ("L4_LOSC70_0925", {"mode": "open_0925", "cond_fn": lo_in}),
            ("L5_LOSC70_0935_WK", {"mode": "cut_0935_weak", "cond_fn": lo_in}),
            ("L6_LOSC70_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": lo_in}),
            ("L7_OPENLO_0925", {"mode": "open_0925", "cond_fn": v_ol}),
            ("L8_OPENHI_0925_ANTI", {"mode": "open_0925", "cond_fn": v_oh}),
            ("H1_PASSED_CANCEL1030", {"mode": "cancel_1030", "cond_fn": p_nx}),
            ("H2_HISCNOP85_CANCEL1030", {"mode": "cancel_1030", "cond_fn": hi_nop}),
            ("H3_OPENHI_CANCEL1030", {"mode": "cancel_1030", "cond_fn": v_oh}),
            ("H4_PASSED_EOD_YANG", {"mode": "exempt_eod_yang", "cond_fn": p_nx}),
            ("H5_HISCNOP85_EOD_YANG", {"mode": "exempt_eod_yang", "cond_fn": hi_nop}),
        ]
    if strat == "2to3":
        lo_in = lambda r: v_fd(r) or (b_zt(r) and (not bool(r.get("nxt_veto_open_win", False))) and float(r.get("nxt_score_raw") or 999) < 78.0)
        hi_sc = lambda r: b_zt(r) and (not bool(r.get("nxt_veto_fund", False))) and float(r.get("nxt_score_raw") or -999) >= 90.0
        v_obc = lambda r: b_zt(r) and bool(r.get("nxt_veto_obc0", False)) and (not bool(r.get("nxt_veto_fund", False)))
        return [
            ("00_BASE", None),
            ("L1_DEFECT_0925", {"mode": "open_0925", "cond_fn": v_fd}),
            ("L2_DEFECT_0935_WK", {"mode": "cut_0935_weak", "cond_fn": v_fd}),
            ("L3_DEFECT_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": v_fd}),
            ("L4_LOSC78_0925", {"mode": "open_0925", "cond_fn": lo_in}),
            ("L5_LOSC78_0935_WK", {"mode": "cut_0935_weak", "cond_fn": lo_in}),
            ("L6_LOSC78_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": lo_in}),
            ("L7_OBC0_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": v_obc}),
            ("H1_PASSED_RELAX1345_FL4", {"mode": "relax_1345_floor4", "cond_fn": p_nx}),
            ("H2_PASSED_RELAX1345_OFF", {"mode": "relax_1345_off", "cond_fn": p_nx}),
            ("H3_HISC90_RELAX1345_OFF", {"mode": "relax_1345_off", "cond_fn": hi_sc}),
            ("H4_PASSED_EOD_YANG", {"mode": "exempt_eod_yang", "cond_fn": p_nx}),
        ]
    lo_in = lambda r: v_fd(r) or (b_zt(r) and (not bool(r.get("nxt_veto_open_win", False))) and float(r.get("nxt_score_raw") or 999) < 104.0)
    hi_sc = lambda r: b_zt(r) and (not bool(r.get("nxt_veto_fund", False))) and float(r.get("nxt_score_raw") or -999) >= 114.0
    v_hr = lambda r: b_zt(r) and bool(r.get("nxt_veto_hr12", False)) and (not bool(r.get("nxt_veto_fund", False)))
    return [
        ("00_BASE", None),
        ("L1_DEFECT_0925", {"mode": "open_0925", "cond_fn": v_fd}),
        ("L2_DEFECT_0935_WK", {"mode": "cut_0935_weak", "cond_fn": v_fd}),
        ("L3_DEFECT_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": v_fd}),
        ("L4_LOSC104_0925", {"mode": "open_0925", "cond_fn": lo_in}),
        ("L5_LOSC104_0935_WK", {"mode": "cut_0935_weak", "cond_fn": lo_in}),
        ("L6_LOSC104_1030_VWAP", {"mode": "tight_1030_vwap", "cond_fn": lo_in}),
        ("L7_HRLT12_0925", {"mode": "open_0925", "cond_fn": v_hr}),
        ("H1_PASSED_RELAX1345_FL3", {"mode": "relax_1345_floor4", "cond_fn": p_nx}),
        ("H2_PASSED_RELAX1345_OFF", {"mode": "relax_1345_off", "cond_fn": p_nx}),
        ("H3_HISC114_RELAX1345_OFF", {"mode": "relax_1345_off", "cond_fn": hi_sc}),
        ("H4_PASSED_EOD_YANG", {"mode": "exempt_eod_yang", "cond_fn": p_nx}),
        ("H5_HISC114_EOD_YANG", {"mode": "exempt_eod_yang", "cond_fn": hi_sc}),
    ]


def main() -> None:
    pkg = pickle.load(open(CUR / "_cache/relay_master.pkl", "rb"))
    all_rows = []
    for strat, df_key in [("1to2", "df12"), ("2to3", "df23"), ("3to4", "df34")]:
        df_orig = pkg[df_key].copy()
        ev_w2a = wc.eval_single_slot_d15(df_orig, strat, pkg["cal"], pkg["c300"])
        ev_b, sub_b = _run_variant(df_orig, strat, pkg, "00_BASE", None)
        print(f"[PARITY {strat}] W2A 5Y_nav80={ev_w2a['P6_5Y']['nav80']} vs Sim 5Y_nav80={ev_b['P6_5Y']['nav80']} | max_ret_diff={np.max(np.abs(df_orig['net_ret_080'] - sub_b['net_ret_080'])):.5f}")
        for vname, rcfg in _get_variants(strat):
            ev_v, sub_v = _run_variant(df_orig, strat, pkg, vname, rcfg)
            all_rows.append(_summarize(strat, vname, ev_v, sub_v, sub_b))
    res = pd.DataFrame(all_rows)
    res.to_csv(CUR / "sell_relay_5m_backtest.csv", index=False)
    for st in ("1to2", "2to3", "3to4"):
        print(f"\n=== 5m SELL RELAY BACKTEST: {st} ===")
        cols = ["variant", "mod_n", "pool_avg80", "pool_dew80", "5Y_n", "5Y_wr80", "5Y_nav80", "5Y_mdd80", "21_24_nav80", "25_nav80", "26_nav80"]
        print(res[res["strat"] == st][cols].to_string(index=False))


if __name__ == "__main__":
    main()
