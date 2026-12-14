#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""03_opt_y5.py — V3.0 3-round optimization, >=1.3T eco switch & Youzi exit tree for Target 2 (Y5)."""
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

OUT_DIR = TRACK_DIR / "y5"
BENCH_MAP = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}


def _run_sim(
    sub: pd.DataFrame, panel: dict[str, Any], idx_maps: dict[str, dict[str, float]],
    rst_map: dict[str, tuple[list[str], list[str]]], exit_mode: str,
    sim_cache: dict[tuple[str, str, str], dict[str, Any]],
    score_col: str = "t1_amt_yi", score_sign: float = 1.0,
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
        sc = float(getattr(r, score_col)) * score_sign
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
    cal: list[str], c3: dict[str, float], run_rand: bool = False,
) -> dict[str, Any]:
    rec: dict[str, Any] = {"tag": tag, "round": rnd, "exit_mode": exm, "slots": n_sl}
    for wn, lo, hi in WINDOWS_V3:
        m = eval_window_d15(tdf, cal, c3, lo, hi, n_slots=n_sl, run_rand=(run_rand and wn in ("ALL_5Y", "VAULT_25_26")))
        for k, v in m.items():
            rec[f"{wn}_{k}"] = v
    return rec


def run_y5_research() -> None:
    t0 = time.time()
    p = pd.read_parquet(CACHE_DIR / "y5_pool.parquet")
    panel = load_panel_dict()
    rst_map = load_abn_resets()
    cal, idx_maps, c3 = load_cal_and_idx()
    sim_cache: dict[tuple[str, str, str], dict[str, Any]] = {}

    a14 = p["a14_pass"].fillna(False) & (~p["any_act"].fillna(False))
    raw_base = a14 & (p["t1_max_stk_45d"] >= 4) & p["t1_ds_zt"].between(2, 5) & (p["t1_amt_yi"] >= 10.0) & (p["t1_real_turn"] >= 15.0)
    w_un = (p["t1_ret"] <= -0.03) | ((p["t1_high_ret"] - p["t1_ret"] >= 0.06) & (p["t1_ret"] < 0.0))
    c4_op = raw_base & w_un & p["t0_open_ret"].between(0.005, 0.055)
    curr = c4_op & (p["t1_amt_vs_ma5"] <= 1.0) & (p["t1_lb_promo"] >= 20.0)
    above_ma10 = p["t1_adj_close"] >= p["t1_ma10_adj"]
    above_ma20 = p["t1_adj_close"] >= p["t1_ma20_adj"]

    specs = [
        ("R0_Raw_HighPullback", "R0_Base", raw_base, "E1_ZT", "t1_amt_yi", 1.0),
        ("R0_Base_C4_Op05_55", "R0_Base", c4_op, "E1_ZT", "t1_amt_yi", 1.0),
        ("R0_Curr_Sh10_Pr20", "R0_Base", curr, "E1_ZT", "t1_amt_yi", 1.0),
        ("R1_BigYin_Only", "R1_Morph", curr & (p["t1_ret"] <= -0.03), "E1_ZT", "t1_amt_yi", 1.0),
        ("R1_ZhabanYin_Only", "R1_Morph", curr & (p["t1_high_ret"] - p["t1_ret"] >= 0.06) & (p["t1_ret"] < 0.0), "E1_ZT", "t1_amt_yi", 1.0),
        ("R1_DeepYin_m5", "R1_Morph", curr & (p["t1_ret"] <= -0.05), "E1_ZT", "t1_amt_yi", 1.0),
        ("R1_ds2_4", "R1_Morph", curr & p["t1_ds_zt"].between(2, 4), "E1_ZT", "t1_amt_yi", 1.0),
        ("R1_AboveMA10", "R1_MA", curr & above_ma10, "E1_ZT", "t1_amt_yi", 1.0),
        ("R1_AboveMA20", "R1_MA", curr & above_ma20, "E1_ZT", "t1_amt_yi", 1.0),
        ("R1_NearMA20_98", "R1_MA", curr & (p["t1_adj_close"] >= p["t1_ma20_adj"] * 0.98), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_NoLasa25", "R2_Sel", curr & (p["t1_lhb1d_lasa_pct"] < 25.0), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_NoLasa35", "R2_Sel", curr & (p["t1_lhb1d_lasa_pct"] < 35.0), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_YzPos", "R2_Sel", curr & (p["t1_lhb1d_yz_pos_net_yi"] > 0.0), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_InstNonNeg", "R2_Sel", curr & (p["t1_lhb1d_inst_net_yi"] >= 0.0), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_PlateZT_GE2", "R2_Sel", curr & (p["t1_plate_zt_cnt"] >= 2), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_Sort_Open", "R2_Sort", curr, "E1_ZT", "t0_open_ret", 1.0),
        ("R2_Sort_MaxStk", "R2_Sort", curr, "E1_ZT", "t1_max_stk_45d", 1.0),
        ("R2_Sort_Turn", "R2_Sort", curr, "E1_ZT", "t1_real_turn", 1.0),
        ("R2_Sort_Shrink", "R2_Sort", curr, "E1_ZT", "t1_amt_vs_ma5", -1.0),
        ("R2_Eco_Mkt10T", "R2_Eco", curr & (p["t1_mkt_t"] >= 1.0), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_Eco_Mkt11T", "R2_Eco", curr & (p["t1_mkt_t"] >= 1.1), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_Eco_Mkt12T", "R2_Eco", curr & (p["t1_mkt_t"] >= 1.2), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_Eco_Mkt13T", "R2_Eco", curr & (p["t1_mkt_t"] >= 1.3), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_Eco_Mkt14T", "R2_Eco", curr & (p["t1_mkt_t"] >= 1.4), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_Eco_Mkt13T_NoPr20", "R2_Eco", c4_op & (p["t1_amt_vs_ma5"] <= 1.0) & (p["t1_mkt_t"] >= 1.3), "E1_ZT", "t1_amt_yi", 1.0),
        ("R2_Eco_Mkt13T_BaseC4", "R2_Eco", c4_op & (p["t1_mkt_t"] >= 1.3), "E1_ZT", "t1_amt_yi", 1.0),
    ]
    rows = []
    for tag, rnd, mask, exm, sc, sg in specs:
        tdf = _run_sim(p[mask], panel, idx_maps, rst_map, exm, sim_cache, sc, sg)
        for ns in (1, 2):
            rows.append(_eval_row(tag, rnd, exm, ns, tdf, cal, c3, run_rand=(ns == 2 and rnd in ("R0_Base", "R2_Eco"))))

    daily_exits = [
        "T1_C", "E1_ZT", "E1_ZT93", "E1_ZT_TY1", "E1_ZT93_TY1",
        "E_D0Yin_T1O", "E_D0Loss2_T1O", "E_D1WeakO_T1O",
        "E_ZT93_D0YinO", "E_ZT93_D0Loss2O", "E_ZT93_D1WeakO", "E_ZT93_TY1_D0YinO", "E_ZT93_TY1_D0Loss2O",
    ]
    for grp_lbl, mask_df in [("Curr", p[curr].copy()), ("Curr13T", p[curr & (p["t1_mkt_t"] >= 1.3)].copy())]:
        for exm in daily_exits:
            tdf = _run_sim(mask_df, panel, idx_maps, rst_map, exm, sim_cache, "t1_amt_yi", 1.0)
            rows.append(_eval_row(f"R3_{grp_lbl}_{exm}", "R3_ExitDaily", exm, 2, tdf, cal, c3, run_rand=(exm in ("E1_ZT", "E1_ZT93", "E_ZT93_D0YinO", "E_ZT93_D1WeakO"))))

    _run_y5_5m_matched(p[curr].copy(), panel, idx_maps, rst_map, cal, c3, rows, t0)


def _run_y5_5m_matched(
    curr_df: pd.DataFrame, panel: dict[str, Any], idx_maps: dict[str, dict[str, float]],
    rst_map: dict[str, tuple[list[str], list[str]]], cal: list[str],
    c3: dict[str, float], rows: list[dict[str, Any]], t0: float,
) -> None:
    bars_5m = load_5m_for_pool(curr_df, panel)
    ex5m_modes = [
        "E5m_1030VWAP_1455", "E5m_Youzi1000", "E5m_FastCut",
        "E5m_ZT93_G1345_Only", "E5m_ZT93_G1345_1030", "E5m_ZT93_G1345_D0YinO_1030",
    ]
    matched_keys: set[tuple[str, str]] = set()
    ex5m_res: dict[str, list[dict[str, Any]]] = {m: [] for m in ex5m_modes}
    base_res: dict[str, list[dict[str, Any]]] = {m: [] for m in ("T1_C", "E1_ZT", "E1_ZT93", "E_ZT93_D0YinO")}

    for r in curr_df.itertuples(index=False):
        bd, c6 = str(r.date)[:10], str(r.code6).zfill(6)
        stk = panel.get(c6)
        if stk is None:
            continue
        im = idx_maps.get(BENCH_MAP.get(c6[:2], "sz399107"), {})
        t10, t30 = rst_map.get(c6, ([], []))
        probe = sim_5m_exit(stk, bars_5m, c6, bd, "E5m_ZT93_G1345_Only", im, t10, t30, 0.0080)
        if not probe.get("ok") or (c6, str(probe["eval_day"])) not in bars_5m:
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

    cov_pct = len(matched_keys) / max(len(curr_df), 1) * 100.0
    print(f"Y5 5m matched coverage (all_strategies_5m_complete_pit only): {len(matched_keys)}/{len(curr_df)} ({cov_pct:.1f}%)")
    for m, lst in {**base_res, **ex5m_res}.items():
        tdf = pd.DataFrame(lst)
        rows.append(_eval_row(f"R3_5mSame_{m}", "R3_5mMatched", m, 2, tdf, cal, c3))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mdf = pd.DataFrame(rows)
    mdf.to_csv(OUT_DIR / "opt_matrix.csv", index=False)
    print(f"Saved {OUT_DIR / 'opt_matrix.csv'} ({len(mdf)} rows) in {time.time()-t0:.1f}s")

    s2 = mdf[(mdf["slots"] == 2) & (~mdf["round"].eq("R3_5mMatched"))]
    cols = ["tag", "round", "P1a_Pre924_pool_n", "P1a_Pre924_nav120", "VAULT_25_26_pool_n", "VAULT_25_26_nav120", "VAULT_25_26_mdd120%", "VAULT_25_26_exTop3_120", "P4_26H2_nav120", "ALL_5Y_nav120"]
    print("\n=== Y5 2-SLOT OPTIMIZATION MATRIX (Daily) ===")
    print(s2[cols].to_string(index=False))
    s_5m = mdf[mdf["round"] == "R3_5mMatched"]
    print(f"\n=== Y5 STRICT SAME-SAMPLE 5m SUBSET (n={len(matched_keys)}/{len(curr_df)}, {cov_pct:.1f}%) ===")
    print(s_5m[["tag", "ALL_5Y_avg80%", "ALL_5Y_nav120", "VAULT_25_26_pool_n", "VAULT_25_26_avg80%", "VAULT_25_26_nav120", "VAULT_25_26_mdd120%"]].to_string(index=False))


if __name__ == "__main__":
    run_y5_research()
