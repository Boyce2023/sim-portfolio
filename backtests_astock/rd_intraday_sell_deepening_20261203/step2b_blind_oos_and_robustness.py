#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2b_blind_oos_and_robustness.py
Blind OOS (2025-2026 split into Y2025, Y2026, OOS_25_26) + Full 5Y + 80bps Stress +
±25% Parameter Perturbation + 1m Execution Cross-Check + Bidirectional Ablation
on the STRICTLY IS-LOCKED candidate shortlist from step2a_is_discovery.py.
Outputs: _cache/step2b_oos_results.json
"""
from __future__ import annotations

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

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
sys.path.insert(0, str(OUT_DIR))

import intraday_sell_engine as ise  # noqa: E402


def eval_full_windows(
    strat: str,
    spec_id: str,
    rule_cfg: dict[str, Any] | None,
    c: dict[str, Any],
    strict_base_t1: bool = True,
    fee_rt: float = 0.0030,
    use_1m_in_win: bool = False,
    fg_universe: str = "tape17",
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    cal_5y = c["cal_5y"]
    c300 = c["c300_ret"]
    cal_set = set(cal_5y)

    if strat == "fangong":
        waves = c["fg_waves"][fg_universe]
        recs = [ise.sim_fangong_wave_causal(w, c, rule_cfg, fee_rt=fee_rt) for w in waves]
        raw_df = pd.DataFrame([r for r in recs if r])
        slot_df = raw_df.copy()
        w = ise.eval_standalone_metrics(slot_df, raw_df, cal_5y, c300)
        return w, slot_df, raw_df

    elig = c["elig_pools"][strat]
    recs = [
        ise.sim_trade_causal(
            r, strat, c, rule_cfg, fee_rt=fee_rt, cal_set=cal_set,
            strict_base_t1=strict_base_t1, use_1m_in_win=use_1m_in_win,
        )
        for r in elig.to_dict("records")
    ]
    raw_df = pd.DataFrame(recs)
    slot_df = ise.select_standalone_single_slot(raw_df, strat)
    w = ise.eval_standalone_metrics(slot_df, raw_df, cal_5y, c300)
    return w, slot_df, raw_df


def locked_shortlist() -> dict[str, list[tuple[str, dict[str, Any] | None, bool]]]:
    """
    Strictly IS-locked candidate specs (spec_id, rule_cfg, strict_base_t1).
    No OOS information was used to pick or tune these parameters.
    """
    return {
        "3to4": [
            ("00_Base_StrictT1", {}, True),
            ("01_Base_ExactLegacy", None, False),
            ("34_VwapBrk_1100_k4_neg", {"vwap_brk": {"t_start": 1100, "k_bars": 4, "max_cur_pct": 0.00}}, True),
            ("34_VwapBrk_1330_k3_le4", {"vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": 0.04}}, True),
            ("34_G1345_tight_065_080", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}, True),
            ("34_G_t1115_vwap_065_075", {"guard": {"t_start": 1115, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.075, "vwap_req": True}}, True),
            ("34_Reopen_k2_vwap", {"reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}, True),
            ("34_ImmStrip_Risk1", {"strip_imm": {"risk_thr": 1}}, True),
            ("34_Imm1_Reopen", {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}, True),
            ("34_Imm1_Reopen_G6580", {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}, True),
            ("34_Combo_Vwap1100_G1345_65_80", {"vwap_brk": {"t_start": 1100, "k_bars": 4, "max_cur_pct": 0.00}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}, True),
            ("34_Combo_Vwap1100_G1330_vw", {"vwap_brk": {"t_start": 1100, "k_bars": 4, "max_cur_pct": 0.00}, "guard": {"t_start": 1330, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.075, "vwap_req": True}}, True),
        ],
        "20cm": [
            ("00_Base", {}, True),
            ("20_Stop_1315_m4_vw", {"stop_loss": {"t_start": 1315, "cur_pct_le": -0.04, "vwap_req": True}}, True),
            ("20_Stop_1315_m5_vw", {"stop_loss": {"t_start": 1315, "cur_pct_le": -0.05, "vwap_req": True}}, True),
            ("20_Stop_1315_m6_vw", {"stop_loss": {"t_start": 1315, "cur_pct_le": -0.06, "vwap_req": True}}, True),
            ("20_Stop_1100_m6_vw", {"stop_loss": {"t_start": 1100, "cur_pct_le": -0.06, "vwap_req": True}}, True),
            ("20_Trail_1315_a8_d35_vw", {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}, True),
            ("20_Trail_1100_a8_d35_vw", {"trail": {"t_start": 1100, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}, True),
            ("20_AMFade_pk5_d35", {"am_fade": {"t_start": 1000, "t_end": 1130, "pk_min": 0.05, "drop_pk": 0.035, "vwap_req": True, "raw_scale": True}}, True),
            ("20_Combo_Trail_AMFade", {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}, "am_fade": {"t_start": 1000, "t_end": 1130, "pk_min": 0.05, "drop_pk": 0.035, "vwap_req": True, "raw_scale": True}}, True),
            ("20_Combo_Stop1315_m4_Trail_a8_d35", {"stop_loss": {"t_start": 1315, "cur_pct_le": -0.04, "vwap_req": True}, "trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}, True),
            ("20_Combo_Stop1315_m5_Trail_a8_d35", {"stop_loss": {"t_start": 1315, "cur_pct_le": -0.05, "vwap_req": True}, "trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}, True),
            ("20_Combo_Stop1315_m6_Trail_a8_d35", {"stop_loss": {"t_start": 1315, "cur_pct_le": -0.06, "vwap_req": True}, "trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}, True),
        ],
        "high": [
            ("00_Base", {}, True),
            ("hi_Tail_1435_all", {"reopen": {"t_tail": 1435, "tail_vwap_req": False}}, True),
            ("hi_G_1345_a85_f70_vw", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.070, "vwap_req": True}}, True),
            ("hi_G_1345_a85_f65_vw", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "vwap_req": True}}, True),
            ("hi_DblDev_MinBoth_m5", {"dbl_dev_min_open_pct": -0.05, "dbl_dev_min_intra_pct": -0.05}, True),
            ("hi_DblOp0_G_1345_f70", {"dbl_dev_min_open_pct": 0.0, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.070}}, True),
            ("hi_ImmStrip_BelowVWAP", {"strip_imm": {"below_vwap": True}}, True),
        ],
        "1to2": [
            ("00_Base", {}, True),
            ("12_G_1315_a60_f30", {"guard": {"t_start": 1315, "arm": 0.060, "floor_0": 0.030}}, True),
            ("12_G_1415_a85_f65", {"guard": {"t_start": 1415, "arm": 0.085, "floor_0": 0.065}}, True),
            ("12_G_1415_a60_f30", {"guard": {"t_start": 1415, "arm": 0.060, "floor_0": 0.030}}, True),
            ("12_G_1415_a70_f45", {"guard": {"t_start": 1415, "arm": 0.070, "floor_0": 0.045}}, True),
            ("12_Trail_1035_a85_d45_vw", {"trail": {"t_start": 1035, "arm": 0.085, "dd": 0.045, "vwap_req": True}}, True),
            ("12_Trail_1315_a60_d35_vw", {"trail": {"t_start": 1315, "arm": 0.060, "dd": 0.035, "vwap_req": True}}, True),
            ("12_VwapBrk_1330_k3_le2", {"vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": 0.02}}, True),
        ],
        "2to3": [
            ("00_Base_StrictT1", {}, True),
            ("01_Base_Legacy", None, False),
            ("23_U_Vwap_1030_k4_all", {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}}, True),
            ("23_U_Vwap_1115_k4_all", {"unseal_cfg": {"vwap_brk": {"t_start": 1115, "k_bars": 4}}}, True),
            ("23_All_Vwap1330_k3_m2", {"vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}, True),
            ("23_Z_G1345_a85_f75", {"zt_only": True, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.075}, "override_base_guard": True}, True),
            ("23_U_Guard_1315_a7_f4", {"unseal_cfg": {"guard": {"t_start": 1315, "arm": 0.070, "floor_0": 0.040, "vwap_req": True}}}, True),
            ("23_U_Trail_1030_a5_d35", {"unseal_cfg": {"trail": {"t_start": 1030, "arm": 0.050, "dd": 0.035, "vwap_req": True}}}, True),
            ("23_Combo_UVwap1030k4_ZG1345_f75", {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.075}, "override_base_guard": True}, True),
            ("23_Combo_UVwap1030k4_AllVwap1330m2", {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}, True),
        ],
        "4to5": [
            ("00_Base_StrictT1", {}, True),
            ("01_Base_LegacyV15", None, False),
            ("02_Base_100pct5m_Legacy", {}, False),
            ("45_Tail_1435_all", {"reopen": {"t_tail": 1435, "tail_vwap_req": False}}, True),
            ("45_G_1345_all_70", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.070, "floor_risk": 0.070}, "override_base_guard": True}, True),
            ("45_G_1345_tight_65_80", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}, True),
        ],
        "fangong": [
            ("00_Base_Hold5d", None, True),
            ("fg_Trail_d2_pm1330_a25_dd10", {"trail": {"t_start": 1330, "day_min": 2, "use_cum": True, "arm": 0.25, "dd": 0.10, "vwap_req": True}}, True),
            ("fg_Trail_d1_pm1330_a25_dd10", {"trail": {"t_start": 1330, "day_min": 1, "use_cum": True, "arm": 0.25, "dd": 0.10, "vwap_req": True}}, True),
            ("fg_Trail_d2_pm1330_a30_dd12", {"trail": {"t_start": 1330, "day_min": 2, "use_cum": True, "arm": 0.30, "dd": 0.12, "vwap_req": True}}, True),
            ("fg_Trail_d2_a25_dd10_vw", {"trail": {"t_start": 1000, "day_min": 2, "use_cum": True, "arm": 0.25, "dd": 0.10, "vwap_req": True}}, True),
            ("fg_Combo_Trail_d2_a25_dd10_Stop_d3_m7", {"trail": {"t_start": 1315, "day_min": 2, "use_cum": True, "arm": 0.25, "dd": 0.10, "vwap_req": True}, "stop_loss": {"t_start": 1030, "day_min": 3, "cum_ret_le": -0.07, "vwap_req": True}}, True),
            ("fg_Vwap_d4_1330_k4_all", {"vwap_brk": {"t_start": 1330, "day_min": 4, "k_bars": 4}}, True),
        ],
    }


def _fmt_row(st: str, sid: str, w30: dict, w80: dict, n_chg: int, ex1_diff: float) -> dict[str, Any]:
    return {
        "strat": st, "spec_id": sid, "n_chg": n_chg, "ex1_pp": round(ex1_diff, 2),
        "is_n": w30["IS_21_24"]["n"], "is_wr": w30["IS_21_24"]["wr_pct"], "is_nav": w30["IS_21_24"]["nav"], "is_ew": w30["IS_21_24"]["ew_nav"], "is_mdd": w30["IS_21_24"]["mdd_pct"],
        "oos_n": w30["OOS_25_26"]["n"], "oos_wr": w30["OOS_25_26"]["wr_pct"], "oos_mean": w30["OOS_25_26"]["mean_pct"], "oos_nav": w30["OOS_25_26"]["nav"], "oos_ew": w30["OOS_25_26"]["ew_nav"], "oos_mdd": w30["OOS_25_26"]["mdd_pct"],
        "y25_nav": w30["Y2025"]["nav"], "y25_mean": w30["Y2025"]["mean_pct"],
        "y26_nav": w30["Y2026"]["nav"], "y26_mean": w30["Y2026"]["mean_pct"],
        "full_nav": w30["FULL_5Y"]["nav"], "full_mdd": w30["FULL_5Y"]["mdd_pct"], "full_sh": w30["FULL_5Y"]["sharpe"], "full_cal": w30["FULL_5Y"]["calmar"],
        "s80_full": w80["FULL_5Y"]["nav"], "s80_oos": w80["OOS_25_26"]["nav"],
    }


def perturbation_suite(c: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Run ±20%~±30% parameter perturbation checks on top candidate families across FULL_5Y & OOS_25_26."""
    pert_specs: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "3to4_Vwap1100": [
            (f"t{ts}_k{kb}_m{mp}", {"vwap_brk": {"t_start": ts, "k_bars": kb, "max_cur_pct": mp / 100.0}})
            for ts in (1030, 1100, 1130)
            for kb in (3, 4, 5)
            for mp in (-1, 0, 1)
        ],
        "20cm_Stop1315": [
            (f"t{ts}_m{mp}", {"stop_loss": {"t_start": ts, "cur_pct_le": -mp / 100.0, "vwap_req": True}})
            for ts in (1115, 1300, 1315, 1330, 1345)
            for mp in (3, 4, 5, 6)
        ],
        "20cm_Trail1315": [
            (f"t{ts}_a{a}_dd{dd}", {"trail": {"t_start": ts, "arm": a / 100.0, "dd": dd / 100.0, "vwap_req": True, "raw_scale": True}})
            for ts in (1100, 1300, 1315, 1345)
            for a, dd in [(6, 3), (8, 3.5), (8, 4.5), (10, 4.5)]
        ],
        "20cm_AMFade": [
            (f"te{te}_pk{pk}_dp{dp}", {"am_fade": {"t_start": 1000, "t_end": te, "pk_min": pk / 100.0, "drop_pk": dp / 100.0, "vwap_req": True, "raw_scale": True}})
            for te in (1115, 1130) for pk in (4, 5, 6, 7) for dp in (3.0, 3.5, 4.5)
        ],
        "3to4_ReopenK2_vw": [
            (f"t{ts}_k2", {"reopen": {"k_reopen": 2, "t_start": ts, "vwap_req": True}})
            for ts in (940, 1000, 1015, 1030, 1100, 1300)
        ],
        "3to4_G1345_tight": [
            (f"t{ts}_f{int(f0*100)}_{int(fr*100)}", {"guard": {"t_start": ts, "arm": 0.085, "floor_0": f0 / 100.0, "floor_risk": fr / 100.0}, "override_base_guard": True})
            for ts in (1330, 1345, 1400) for f0, fr in [(5.5, 7.5), (6.0, 7.5), (6.5, 8.0), (7.0, 8.5)]
        ],
        "1to2_Guard1315": [
            (f"t{ts}_a{int(a*10)}_f{int(f*10)}", {"guard": {"t_start": ts, "arm": a / 10.0, "floor_0": f / 10.0}})
            for ts in (1300, 1315, 1330, 1400, 1415)
            for a, f in [(0.5, 0.25), (0.6, 0.30), (0.7, 0.40), (0.85, 0.50), (0.85, 0.65)]
        ],
        "2to3_UVwap1030": [
            (f"t{ts}_k{kb}", {"unseal_cfg": {"vwap_brk": {"t_start": ts, "k_bars": kb}}})
            for ts in (1015, 1030, 1100, 1115, 1300)
            for kb in (3, 4, 5)
        ],
        "2to3_AllVwap1330": [
            (f"t{ts}_k{kb}_m{mp}", {"vwap_brk": {"t_start": ts, "k_bars": kb, "max_cur_pct": -mp / 100.0}})
            for ts in (1300, 1330, 1400)
            for kb in (2, 3, 4)
            for mp in (1, 2, 3)
        ],
        "2to3_Combo_UVw_AllVw": [
            (f"u{tu}_{ku}_a{ta}_{mp}", {"unseal_cfg": {"vwap_brk": {"t_start": tu, "k_bars": ku}}, "vwap_brk": {"t_start": ta, "k_bars": 3, "max_cur_pct": -mp / 100.0}})
            for tu in (1015, 1030, 1100) for ku in (3, 4) for ta in (1315, 1330, 1400) for mp in (1, 2, 3)
        ],
        "4to5_G1345_tight": [
            (f"t{ts}_f{int(f0*100)}_{int(fr*100)}", {"guard": {"t_start": ts, "arm": 0.085, "floor_0": f0 / 100.0, "floor_risk": fr / 100.0}, "override_base_guard": True})
            for ts in (1330, 1345, 1400) for f0, fr in [(5.5, 7.0), (6.0, 7.5), (6.5, 8.0), (7.0, 8.5)]
        ],
        "high_Tail1435": [
            (f"tail_{tt}", {"reopen": {"t_tail": tt, "tail_vwap_req": False}})
            for tt in (1415, 1425, 1435, 1445)
        ],
        "fangong_Trail_d2": [
            (f"d{dm}_t{ts}_a{a}_dd{dd}", {"trail": {"t_start": ts, "day_min": dm, "use_cum": True, "arm": a / 100.0, "dd": dd / 100.0, "vwap_req": True}})
            for dm in (1, 2, 3)
            for ts in (1300, 1330, 1400)
            for a, dd in [(20, 8), (25, 10), (30, 12)]
        ],
    }

    strat_map = {
        "3to4_Vwap1100": "3to4", "3to4_ReopenK2_vw": "3to4", "3to4_G1345_tight": "3to4",
        "20cm_Stop1315": "20cm", "20cm_Trail1315": "20cm", "20cm_AMFade": "20cm",
        "1to2_Guard1315": "1to2", "2to3_UVwap1030": "2to3", "2to3_AllVwap1330": "2to3",
        "2to3_Combo_UVw_AllVw": "2to3", "4to5_G1345_tight": "4to5",
        "high_Tail1435": "high", "fangong_Trail_d2": "fangong",
    }

    out: dict[str, list[dict[str, Any]]] = {}
    for pname, plist in pert_specs.items():
        st = strat_map[pname]
        b_w, _, _ = eval_full_windows(st, "base", {} if st != "fangong" else None, c, True, 0.0030)
        b_is, b_oos, b_full = b_w["IS_21_24"]["nav"], b_w["OOS_25_26"]["nav"], b_w["FULL_5Y"]["nav"]
        b_cal = b_w["FULL_5Y"]["calmar"]
        prows = []
        for lbl, cfg in plist:
            w, _, _ = eval_full_windows(st, lbl, cfg, c, True, 0.0030)
            prows.append({
                "label": lbl,
                "is_nav": w["IS_21_24"]["nav"], "oos_nav": w["OOS_25_26"]["nav"],
                "y25_nav": w["Y2025"]["nav"], "y26_nav": w["Y2026"]["nav"],
                "full_nav": w["FULL_5Y"]["nav"], "full_mdd": w["FULL_5Y"]["mdd_pct"], "full_cal": w["FULL_5Y"]["calmar"],
                "beat_is": w["IS_21_24"]["nav"] > b_is,
                "beat_oos": w["OOS_25_26"]["nav"] > b_oos,
                "beat_full": w["FULL_5Y"]["nav"] > b_full,
                "beat_cal": w["FULL_5Y"]["calmar"] > b_cal,
            })
        out[pname] = prows
    return out


def main() -> None:
    t0 = time.time()
    c = pickle.load(open(CACHE_DIR / "research_assets_full.pkl", "rb"))
    shortlist = locked_shortlist()
    all_oos_rows: dict[str, list[dict[str, Any]]] = {}

    for st in ("3to4", "20cm", "high", "1to2", "2to3", "4to5", "fangong"):
        print(f"\n================ BLIND OOS & 80BPS VALIDATION: {st.upper()} ================", flush=True)
        rows = []
        _, _, base_raw = eval_full_windows(st, "base", {} if st != "fangong" else None, c, True, 0.0030)
        for sid, rcfg, s_t1 in shortlist[st]:
            w30, _, n_raw = eval_full_windows(st, sid, rcfg, c, s_t1, 0.0030)
            w80, _, _ = eval_full_windows(st, sid, rcfg, c, s_t1, 0.0080)
            if st == "fangong":
                # Check diffs across legs & also print Union22
                w30_u, _, _ = eval_full_windows(st, sid, rcfg, c, s_t1, 0.0030, fg_universe="union22")
                diff_m = (n_raw["net_ret"].to_numpy(float) - base_raw["net_ret"].to_numpy(float))
                n_chg = int((np.abs(diff_m) > 1e-4).sum())
                ex1 = float(np.sum(np.sort(diff_m)[:-1]) * 100.0) if n_chg else 0.0
                row = _fmt_row(st, sid, w30, w80, n_chg, ex1)
                row["u22_is"] = w30_u["IS_21_24"]["nav"]
                row["u22_oos"] = w30_u["OOS_25_26"]["nav"]
                row["u22_y25"] = w30_u["Y2025"]["nav"]
                row["u22_y26"] = w30_u["Y2026"]["nav"]
                rows.append(row)
            else:
                m = base_raw[["buy_date", "code6", "net_ret"]].merge(n_raw[["buy_date", "code6", "net_ret"]], on=["buy_date", "code6"], suffixes=("_b", "_n"))
                diffs = (m["net_ret_n"] - m["net_ret_b"]).to_numpy(float)
                n_chg = int((np.abs(diffs) > 1e-4).sum())
                nz_diffs = diffs[np.abs(diffs) > 1e-4]
                ex1 = float(np.sum(np.sort(nz_diffs)[:-1]) * 100.0) if len(nz_diffs) > 1 else 0.0
                rows.append(_fmt_row(st, sid, w30, w80, n_chg, ex1))
        df_show = pd.DataFrame(rows)
        print(df_show.to_string(index=False), flush=True)
        all_oos_rows[st] = rows

    print("\n================ ±20%~±30% PARAMETER PERTURBATION ROBUSTNESS ================", flush=True)
    pert = perturbation_suite(c)
    pert_summary = {}
    for pname, prows in pert.items():
        pdf = pd.DataFrame(prows)
        sm = {
            "n_grid": int(len(pdf)),
            "pct_beat_is": round(float(pdf["beat_is"].mean() * 100.0), 1),
            "pct_beat_oos": round(float(pdf["beat_oos"].mean() * 100.0), 1),
            "pct_beat_full": round(float(pdf["beat_full"].mean() * 100.0), 1),
            "pct_beat_calmar": round(float(pdf["beat_cal"].mean() * 100.0), 1),
            "med_oos_nav": round(float(pdf["oos_nav"].median()), 3),
            "med_full_nav": round(float(pdf["full_nav"].median()), 3),
        }
        pert_summary[pname] = sm
        print(f"  {pname:18s}: grid={sm['n_grid']:2d} | beat_IS={sm['pct_beat_is']:5.1f}% beat_OOS={sm['pct_beat_oos']:5.1f}% beat_FULL={sm['pct_beat_full']:5.1f}% beat_Calmar={sm['pct_beat_calmar']:5.1f}% | med_OOS={sm['med_oos_nav']:.3f}x med_FULL={sm['med_full_nav']:.3f}x", flush=True)

    # 1m granular verification on 2025-12-04..2026-11-16 overlapping trades
    print("\n================ 1m BAR EXECUTION SENSITIVITY (2025-12-04..2026-11-16) ================", flush=True)
    m1_audit = {}
    m1_targets = [
        ("3to4", "34_Imm1_Reopen", {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}),
        ("3to4_Full", "34_Imm1_Reopen_G6580", {"strip_imm": {"risk_thr": 1}, "reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}),
        ("20cm", "20_Trail_1315_a8_d35_vw", {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}),
        ("2to3", "23_U_Vwap_1030_k4_all", {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}}),
        ("2to3_Combo", "23_Combo_UVwap1030k4_AllVwap1330m2", {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}),
        ("1to2", "12_G_1415_a85_f65", {"guard": {"t_start": 1415, "arm": 0.085, "floor_0": 0.065}}),
        ("high", "hi_G_1345_a85_f70_vw", {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.070, "vwap_req": True}}),
    ]
    for label_k, best_sid, best_cfg in m1_targets:
        st_real = label_k.split("_")[0]
        _, sl5, raw5 = eval_full_windows(st_real, best_sid, best_cfg, c, True, 0.0030, use_1m_in_win=False)
        _, sl1, raw1 = eval_full_windows(st_real, best_sid, best_cfg, c, True, 0.0030, use_1m_in_win=True)
        w5 = raw5[raw5["buy_date"] >= "2025-12-04"].merge(raw1[raw1["buy_date"] >= "2025-12-04"], on=["buy_date", "code6"], suffixes=("_5m", "_1m"))
        mean_5m = float(w5["net_ret_5m"].mean() * 100.0) if not w5.empty else 0.0
        mean_1m = float(w5["net_ret_1m"].mean() * 100.0) if not w5.empty else 0.0
        m1_audit[label_k] = {"spec": best_sid, "n_in_1m_win": int(len(w5)), "mean_5m_pct": round(mean_5m, 3), "mean_1m_pct": round(mean_1m, 3), "diff_bps": round((mean_1m - mean_5m) * 100.0, 1)}
        print(f"  {label_k:10s} ({best_sid}): n={len(w5):2d} | 5m_mean={mean_5m:+.2f}% vs 1m_mean={mean_1m:+.2f}% (diff={m1_audit[label_k]['diff_bps']:+.1f}bps)", flush=True)

    out_json = {
        "oos_validation": all_oos_rows,
        "perturbation_summary": pert_summary,
        "perturbation_grid": pert,
        "m1_granular_audit": m1_audit,
    }
    (CACHE_DIR / "step2b_oos_results.json").write_text(json.dumps(out_json, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Step 2b Blind OOS DONE in {time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
