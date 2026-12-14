#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_opt_y4a.py — V3.0 3-round optimization & exit tree study for Target 1 (Y4a)."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

TRACK_DIR = Path(__file__).resolve().parent
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

from _data_pit import CACHE_DIR, WINDOWS_V3, load_cal_and_idx
from _eval_v3 import eval_window_d15
from _panel_loader import load_5m_for_pool, load_abn_resets, load_panel_dict
from _sim_daily import sim_daily_exit
from _sim_5m import sim_5m_exit

OUT_DIR = TRACK_DIR / "y4a"
BENCH_MAP = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}


def _run_daily_sim(
    sub: pd.DataFrame, panel: dict[str, Any], idx_maps: dict[str, dict[str, float]],
    rst_map: dict[str, tuple[list[str], list[str]]], exit_mode: str,
    sim_cache: dict[tuple[str, str, str], dict[str, Any]], score_col: str = "t1_amt_yi",
) -> pd.DataFrame:
    recs = []
    for r in sub.itertuples(index=False):
        bd, c6 = str(r.date)[:10], str(r.code6).zfill(6)
        key = (bd, c6, exit_mode)
        if key not in sim_cache:
            stk = panel.get(c6)
            if stk is not None:
                im = idx_maps.get(BENCH_MAP.get(c6[:2], "sz399107"), {})
                t10, t30 = rst_map.get(c6, ([], []))
                res = sim_daily_exit(stk, bd, exit_mode, im, t10, t30, 0.0080)
                if res.get("ok"):
                    sim_cache[key] = res
        res = sim_cache.get(key)
        if res is None:
            continue
        sc = float(getattr(r, score_col))
        recs.append({
            "sig_date": str(r.t1_date)[:10], "buy_date": bd, "buy_hhmm": 925,
            "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
            "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
            "code6": c6, "name": str(r.name), "mkt": str(r.mkt),
            "score": sc if np.isfinite(sc) else 0.0,
            "gross_ret": res["gross_ret"], "net_ret_080": res["net_ret_080"],
            "net_ret_120": round((1.0 + res["gross_ret"]) * 0.988 - 1.0, 6),
            "net_ret_150": round((1.0 + res["gross_ret"]) * 0.985 - 1.0, 6),
            "net_ret_200": round((1.0 + res["gross_ret"]) * 0.980 - 1.0, 6),
            "mtm_pairs_json": res["mtm_pairs_json"],
        })
    return pd.DataFrame(recs)


def _eval_row(
    tag: str, rnd: str, exm: str, n_sl: int, tdf: pd.DataFrame,
    cal: list[str], c3: dict[str, float], windows: list[tuple[str, str, str]], run_rand: bool = False,
) -> dict[str, Any]:
    rec: dict[str, Any] = {"tag": tag, "round": rnd, "exit_mode": exm, "slots": n_sl}
    for wn, lo, hi in windows:
        m = eval_window_d15(tdf, cal, c3, lo, hi, n_slots=n_sl, run_rand=(run_rand and wn in ("ALL_5Y", "VAULT_25_26")))
        for k, v in m.items():
            rec[f"{wn}_{k}"] = v
    return rec


def run_y4a_research() -> None:
    t0 = time.time()
    p = pd.read_parquet(CACHE_DIR / "y4a_pool.parquet")
    panel = load_panel_dict()
    rst_map = load_abn_resets()
    cal, idx_maps, c3 = load_cal_and_idx()
    sim_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    a14 = p["a14_pass"].fillna(False) & (~p["any_act"].fillna(False))
    is10 = p["mkt"] != "20cm"
    base_gzb = a14 & is10 & (p["t1_ret"] < 0.0) & (p["t1_amt_yi"] >= 10.0)
    core = base_gzb & p["t0_open_ret"].between(0.01, 0.06)

    # Round 0 & 1: Base Pool, Morphology & Open Band (IS_21_23 + VAL_2024 for design)
    r1_specs = [
        ("R0_RawZB_All_A14", "R0_Base", a14 & is10, "T1_C", "t1_amt_yi"),
        ("R0_GreenZB_Amt10_AnyGap", "R0_Base", base_gzb, "T1_C", "t1_amt_yi"),
        ("R0_Core_GZB_O10_60", "R0_Base", core, "T1_C", "t1_amt_yi"),
        ("R1_1B_Only", "R1_Morph", core & (p["t1_prev_streak"] == 0), "T1_C", "t1_amt_yi"),
        ("R1_MultiB_Only", "R1_Morph", core & (p["t1_prev_streak"] >= 1), "T1_C", "t1_amt_yi"),
        ("R1_HighGene20d", "R1_Morph", core & (p["t1_max_stk_20d"] >= 2), "T1_C", "t1_amt_yi"),
        ("R1_Ret_LT_m1", "R1_Morph", core & (p["t1_ret"] <= -0.01), "T1_C", "t1_amt_yi"),
        ("R1_Ret_LT_m3", "R1_Morph", core & (p["t1_ret"] <= -0.03), "T1_C", "t1_amt_yi"),
        ("R1_Amp_GE12", "R1_Morph", core & (p["t1_amp"] >= 0.12), "T1_C", "t1_amt_yi"),
        ("R1_Turn_GE15", "R1_Morph", core & (p["t1_real_turn"] >= 15.0), "T1_C", "t1_amt_yi"),
        ("R1_Turn_GE20", "R1_Morph", core & (p["t1_real_turn"] >= 20.0), "T1_C", "t1_amt_yi"),
        ("R1_VR5_GE12", "R1_Morph", core & (p["t1_vol_ratio_5d"] >= 1.2), "T1_C", "t1_amt_yi"),
        ("R1_VR5_GE15", "R1_Morph", core & (p["t1_vol_ratio_5d"] >= 1.5), "T1_C", "t1_amt_yi"),
        ("R1_Amt8", "R1_Plat", a14 & is10 & (p["t1_ret"] < 0.0) & (p["t1_amt_yi"] >= 8.0) & p["t0_open_ret"].between(0.01, 0.06), "T1_C", "t1_amt_yi"),
        ("R1_Amt12", "R1_Plat", a14 & is10 & (p["t1_ret"] < 0.0) & (p["t1_amt_yi"] >= 12.0) & p["t0_open_ret"].between(0.01, 0.06), "T1_C", "t1_amt_yi"),
        ("R1_Amt15", "R1_Plat", a14 & is10 & (p["t1_ret"] < 0.0) & (p["t1_amt_yi"] >= 15.0) & p["t0_open_ret"].between(0.01, 0.06), "T1_C", "t1_amt_yi"),
        ("R1_Op00_50", "R1_Plat", base_gzb & p["t0_open_ret"].between(0.00, 0.05), "T1_C", "t1_amt_yi"),
        ("R1_Op05_55", "R1_Plat", base_gzb & p["t0_open_ret"].between(0.005, 0.055), "T1_C", "t1_amt_yi"),
        ("R1_Op15_65", "R1_Plat", base_gzb & p["t0_open_ret"].between(0.015, 0.065), "T1_C", "t1_amt_yi"),
        ("R1_Op10_50", "R1_Plat", base_gzb & p["t0_open_ret"].between(0.01, 0.05), "T1_C", "t1_amt_yi"),
        ("R1_NegCtrl_LowOpen", "R1_Neg", base_gzb & p["t0_open_ret"].between(-0.06, -0.02), "T1_C", "t1_amt_yi"),
        ("R1_20cm_GZB", "R1_Mkt", a14 & (~is10) & (p["t1_ret"] < 0.0) & (p["t1_amt_yi"] >= 10.0) & p["t0_open_ret"].between(0.01, 0.06), "T1_C", "t1_amt_yi"),
        # Round 2: LHB 1d, KPL sector heat, market eco, sorting
        ("R2_NoLasa25", "R2_Sel", core & (p["t1_lhb1d_lasa_pct"] < 25.0), "T1_C", "t1_amt_yi"),
        ("R2_NoLasa35", "R2_Sel", core & (p["t1_lhb1d_lasa_pct"] < 35.0), "T1_C", "t1_amt_yi"),
        ("R2_YzNetPos", "R2_Sel", core & (p["t1_lhb1d_yz_pos_net_yi"] > 0.0), "T1_C", "t1_amt_yi"),
        ("R2_InstNonNeg", "R2_Sel", core & (p["t1_lhb1d_inst_net_yi"] >= 0.0), "T1_C", "t1_amt_yi"),
        ("R2_PlateZT_GE2", "R2_Sel", core & (p["t1_plate_zt_cnt"] >= 2), "T1_C", "t1_amt_yi"),
        ("R2_PlateZT_GE3", "R2_Sel", core & (p["t1_plate_zt_cnt"] >= 3), "T1_C", "t1_amt_yi"),
        ("R2_PlateRetPos", "R2_Sel", core & (p["t1_plate_avg_ret"] > 0.0), "T1_C", "t1_amt_yi"),
        ("R2_Sort_Turn", "R2_Sort", core, "T1_C", "t1_real_turn"),
        ("R2_Sort_Open", "R2_Sort", core, "T1_C", "t0_open_ret"),
        ("R2_Sort_VR5", "R2_Sort", core, "T1_C", "t1_vol_ratio_5d"),
        ("R2_Sort_PlateZT", "R2_Sort", core, "T1_C", "t1_plate_zt_cnt"),
        ("R2_Sort_YzNet", "R2_Sort", core, "T1_C", "t1_lhb1d_yz_net_yi"),
        ("R2_Eco_Mkt10T", "R2_Eco", core & (p["t1_mkt_t"] >= 1.0), "T1_C", "t1_amt_yi"),
        ("R2_Eco_Mkt13T", "R2_Eco", core & (p["t1_mkt_t"] >= 1.3), "T1_C", "t1_amt_yi"),
        ("R2_Eco_Adv40", "R2_Eco", core & (p["t1_adv_pct"] >= 40.0), "T1_C", "t1_amt_yi"),
    ]
    rows = []
    dev_wins = [w for w in WINDOWS_V3 if w[0] in ("IS_21_23", "VAL_2024")]
    for tag, rnd, mask, exm, sc in r1_specs:
        tdf = _run_daily_sim(p[mask], panel, idx_maps, rst_map, exm, sim_cache, sc)
        for ns in (1, 2):
            rows.append(_eval_row(tag, rnd, exm, ns, tdf, cal, c3, WINDOWS_V3))

    # Round 3: Systematic Daily Exit Tree on core (and T+1/T+2/T+3/ZT/ZT93/TY1/D0YinO/D1WeakO)
    daily_exits = [
        "T1_C", "T2_C", "T3_C", "E1_ZT", "E1_ZT93", "E1_ZT_TY1", "E1_ZT93_TY1",
        "E_D0Yin_T1O", "E_D0Loss2_T1O", "E_D1WeakO_T1O",
        "E_ZT93_D0YinO", "E_ZT93_D0Loss2O", "E_ZT93_D1WeakO", "E_ZT93_TY1_D0YinO", "E_ZT93_TY1_D0Loss2O",
    ]
    core_df = p[core].copy()
    for exm in daily_exits:
        tdf = _run_daily_sim(core_df, panel, idx_maps, rst_map, exm, sim_cache, "t1_amt_yi")
        for ns in (1, 2):
            rows.append(_eval_row(f"R3_Exit_{exm}", "R3_ExitDaily", exm, ns, tdf, cal, c3, WINDOWS_V3, run_rand=(ns == 2)))

    _run_y4a_5m_matched(core_df, panel, idx_maps, rst_map, cal, c3, rows, t0)


def _run_y4a_5m_matched(
    core_df: pd.DataFrame, panel: dict[str, Any], idx_maps: dict[str, dict[str, float]],
    rst_map: dict[str, tuple[list[str], list[str]]], cal: list[str],
    c3: dict[str, float], rows: list[dict[str, Any]], t0: float,
) -> None:
    bars_5m = load_5m_for_pool(core_df, panel)
    ex5m_modes = [
        "E5m_1030VWAP_1455", "E5m_Youzi1000", "E5m_FastCut",
        "E5m_ZT93_G1345_Only", "E5m_ZT93_G1345_1030", "E5m_ZT93_G1345_D0YinO_1030",
    ]
    # Collect matched subset where eval_day has verified 5m bars in all_strategies_5m_complete_pit.parquet
    matched_keys: set[tuple[str, str]] = set()
    ex5m_res: dict[str, list[dict[str, Any]]] = {m: [] for m in ex5m_modes}
    base_res: dict[str, list[dict[str, Any]]] = {m: [] for m in ("T1_C", "E1_ZT", "E1_ZT93", "E_ZT93_D0YinO")}

    for r in core_df.itertuples(index=False):
        bd, c6 = str(r.date)[:10], str(r.code6).zfill(6)
        stk = panel.get(c6)
        if stk is None:
            continue
        im = idx_maps.get(BENCH_MAP.get(c6[:2], "sz399107"), {})
        t10, t30 = rst_map.get(c6, ([], []))
        # Check D1 5m availability (and for D0 ZT stocks, check first non-ZT eval_day)
        probe = sim_5m_exit(stk, bars_5m, c6, bd, "E5m_ZT93_G1345_Only", im, t10, t30, 0.0080)
        if not probe.get("ok"):
            continue
        ev_d = str(probe["eval_day"])
        if (c6, ev_d) not in bars_5m:
            continue
        matched_keys.add((bd, c6))
        meta = {"sig_date": str(r.t1_date)[:10], "buy_date": bd, "buy_hhmm": 925, "code6": c6, "name": str(r.name), "mkt": str(r.mkt), "score": float(r.t1_amt_yi)}
        for m in ex5m_modes:
            rs = sim_5m_exit(stk, bars_5m, c6, bd, m, im, t10, t30, 0.0080)
            if rs.get("ok"):
                ex5m_res[m].append({**meta, "exit_date": rs["exit_date"], "exit_hhmm": rs["exit_hhmm"], "gross_ret": rs["gross_ret"], "net_ret_080": rs["net_ret_080"], "mtm_pairs_json": rs["mtm_pairs_json"]})
        for m in base_res:
            rs = sim_daily_exit(stk, bd, m, im, t10, t30, 0.0080)
            if rs.get("ok"):
                base_res[m].append({**meta, "exit_date": rs["exit_date"], "exit_hhmm": rs["exit_hhmm"], "gross_ret": rs["gross_ret"], "net_ret_080": rs["net_ret_080"], "mtm_pairs_json": rs["mtm_pairs_json"]})

    cov_pct = len(matched_keys) / max(len(core_df), 1) * 100.0
    print(f"Y4a 5m matched coverage (all_strategies_5m_complete_pit only): {len(matched_keys)}/{len(core_df)} ({cov_pct:.1f}%)")
    for m, lst in {**base_res, **ex5m_res}.items():
        tdf = pd.DataFrame(lst)
        for ns in (1, 2):
            rows.append(_eval_row(f"R3_5mSame_{m}", "R3_5mMatched", m, ns, tdf, cal, c3, WINDOWS_V3))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mdf = pd.DataFrame(rows)
    mdf.to_csv(OUT_DIR / "opt_matrix.csv", index=False)
    print(f"Saved {OUT_DIR / 'opt_matrix.csv'} ({len(mdf)} rows) in {time.time()-t0:.1f}s")

    s_dev = mdf[(mdf["slots"] == 2) & (~mdf["round"].eq("R3_5mMatched"))]
    cols = ["tag", "round", "IS_21_23_pool_n", "IS_21_23_nav120", "VAL_2024_pool_n", "VAL_2024_nav120", "ALL_5Y_nav120", "ALL_5Y_mdd120%", "ALL_5Y_exTop3_120"]
    print("\n=== Y4a IS + VAL + 5Y (2-slot, Daily) ===")
    print(s_dev[cols].to_string(index=False))
    s_5m = mdf[(mdf["slots"] == 2) & (mdf["round"] == "R3_5mMatched")]
    print(f"\n=== Y4a STRICT SAME-SAMPLE 5m SUBSET (n={len(matched_keys)}/{len(core_df)}, {cov_pct:.1f}%) ===")
    print(s_5m[["tag", "IS_21_23_avg80%", "IS_21_23_nav120", "VAL_2024_avg80%", "VAL_2024_nav120", "VAULT_25_26_avg80%", "VAULT_25_26_nav120", "ALL_5Y_avg80%", "ALL_5Y_nav120"]].to_string(index=False))


if __name__ == "__main__":
    run_y4a_research()
