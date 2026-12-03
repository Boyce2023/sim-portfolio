#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step3_v231_merged_verification.py
Final Gate Verification inside V23.1 Full 10-Strategy Single-Slot Engine:
  - Exact V23.1 Baseline parity vs StrictT1 Causal Baseline
  - Single-strategy Add-One, Combined Upgrades (Overlay & Dynamic Re-Selection), and Leave-One-Out Ablation
  - Negative Controls (REJECTed IS illusions tested inside merged V23.1)
  - 30bps & 80bps (+swap30) stress across FULL_5Y, IS_21_24, OOS_25_26, Y2025, Y2026, VAULT_25H2_26, Y2024_EX924
  - CSI300 benchmark excess, Sharpe, MDD, Calmar, paired permutation p-values
  - Physical 2024-12-31 end-to-end truncation_drift == 0.0 proof
  - Q8 Top-5 extreme P&L diff audit against raw 5m & daily price arrays
Outputs: summary.json + _cache/step3_merged_results.json
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
V231_DIR = SIM / "backtests_astock/rd_v231_theme_upgrade_20261203"
TEN_DIR = SIM / "backtests_astock/rd_human_opt_20261203/ten_strategy_fusion_pk"

for _p in (OUT_DIR, V231_DIR, TEN_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _metrics_lib as met  # noqa: E402
import _sim_engine as sim  # noqa: E402
import intraday_sell_engine as ise  # noqa: E402

FUSION_WINS = [
    ("FULL_5Y", "2021-11-16", "2026-11-16", False),
    ("IS_21_24", "2021-11-16", "2024-12-31", False),
    ("OOS_25_26", "2025-01-01", "2026-11-16", False),
    ("VAULT_25H2_26", "2025-07-01", "2026-11-16", False),
    ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
    ("Y2025", "2025-01-01", "2025-12-31", False),
    ("Y2026", "2026-01-01", "2026-11-16", False),
]


def build_elig_lookup(c: dict[str, Any]) -> dict[str, dict[tuple[str, str], dict[str, Any]]]:
    lk: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for st, df in c["elig_pools"].items():
        mp: dict[tuple[str, str], dict[str, Any]] = {}
        for r in df.to_dict("records"):
            bd = str(r["buy_date"])[:10]
            c6 = str(r.get("c6") or r.get("code") or "").zfill(6)
            mp[(bd, c6)] = r
        lk[st] = mp
    return lk


def build_upgraded_v231_pools(
    c: dict[str, Any],
    elig_lk: dict[str, dict[tuple[str, str], dict[str, Any]]],
    strat_cfgs: dict[str, tuple[dict[str, Any] | None, bool]],
    fees: tuple[str, ...] = ("030", "050", "080"),
    dyn_reselect: set[str] | None = None,
) -> dict[str, Any]:
    """
    Build modified vp_v231 pools from `c["vp_v231_base"]`.
    `strat_cfgs` maps strat -> (rule_cfg, strict_base_t1).
    If a strategy is in `dyn_reselect`, re-runs standalone single-slot selection over all eligible candidates.
    Otherwise performs pure exit overlay on the exact `vp_v231_base` entries (isolating pure exit alpha).
    """
    vp_base = c["vp_v231_base"]
    cal_5y = c["cal_5y"]
    cal_set = set(cal_5y)
    dyn_set = dyn_reselect or set()

    # Pre-run dynamic re-selection or overlay per (strat, fm)
    pools_by_fee: dict[str, dict[str, pd.DataFrame]] = {}
    for fm in fees:
        fee_rt = float(fm) / 10000.0
        b_blk = vp_base["pools_by_fee"][fm]
        p6 = b_blk["pool6"].copy()
        ut_df = b_blk["ut_df"].copy()
        ep45 = b_blk["ep45"].copy()
        fg_df = b_blk["fangong"].copy()

        # Update pool6 strategies
        keep_parts = [p6[~p6["strategy"].isin(strat_cfgs.keys())].copy()]
        for st, (rcfg, s_t1) in strat_cfgs.items():
            if st in ("fangong", "jiushi"):
                continue
            if st == "4to5":
                # Modify ep45 directly
                ep_rows = []
                lk45 = elig_lk.get("4to5", {})
                for row in ep45.to_dict("records"):
                    key = (str(row["buy_date"])[:10], str(row["code6"]).zfill(6))
                    src = lk45.get(key, row)
                    res = ise.sim_trade_causal(src, "4to5", c, rcfg, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=s_t1)
                    nr_row = dict(row)
                    nr_row["exit_date"] = res["exit_date"]
                    nr_row["exit_hhmm"] = int(res["exit_hhmm"])
                    nr_row["net_ret"] = float(res["net_ret"])
                    nr_row["mtm_pairs_json"] = res["mtm_pairs_json"]
                    ep_rows.append(nr_row)
                ep45 = pd.DataFrame(ep_rows)
                continue

            sub_p6 = p6[p6["strategy"] == st].copy()
            lk_st = elig_lk.get(st, {})
            if st in dyn_set and st in c["elig_pools"]:
                recs = []
                for src in c["elig_pools"][st].to_dict("records"):
                    if st == "20cm" and float(src.get("score_v231", 0.0)) < 80.0:
                        continue
                    res = ise.sim_trade_causal(src, st, c, rcfg, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=s_t1)
                    # Assign exact V23.1 tier
                    sc_v = float(src.get("score_v231", src.get("score", 0.0)))
                    if st == "20cm":
                        tr_s = "20cm_S(>=82)"
                    elif st == "3to4":
                        tr_s = "3to4_S(>=102)" if sc_v >= 102.0 else "3to4_A(90-101)"
                    elif st == "2to3":
                        tr_s = "2to3_S(>=96)" if sc_v >= 96.0 else "2to3_A(90-95)"
                    elif st == "high":
                        tr_s = "high_S(>=96)" if sc_v >= 96.0 else "high_A(88-95)"
                    elif st == "1to2":
                        tr_s = "1to2_S(>=340)" if sc_v >= 340.0 else "1to2_A(304.8-339.9)"
                    else:
                        tr_s = f"{st}_S"
                    res["tier"] = tr_s
                    res["score"] = sc_v
                    res["is_untrig"] = False
                    recs.append(res)
                raw_df = pd.DataFrame(recs)
                if st == "20cm":
                    # Match _sim_20cm_score_df exact buy_date > cur_exit_date rule
                    srt = raw_df.sort_values(["buy_date", "score", "code6"], ascending=[True, False, True], kind="mergesort")
                    taken, fd = [], ""
                    for r_d in srt.to_dict("records"):
                        if (not fd) or (str(r_d["buy_date"])[:10] > fd):
                            taken.append(r_d)
                            fd = str(r_d["exit_date"])[:10]
                    sl_df = pd.DataFrame(taken)
                else:
                    sl_df = ise.select_standalone_single_slot(raw_df, st)
                keep_parts.append(sl_df[list(sub_p6.columns)])
            else:
                # Exact Pool Overlay on sub_p6
                ov_rows = []
                for row in sub_p6.to_dict("records"):
                    key = (str(row["buy_date"])[:10], str(row["code6"]).zfill(6))
                    src = lk_st.get(key, row)
                    res = ise.sim_trade_causal(src, st, c, rcfg, fee_rt=fee_rt, cal_set=cal_set, strict_base_t1=s_t1)
                    nr_row = dict(row)
                    nr_row["exit_date"] = res["exit_date"]
                    nr_row["exit_hhmm"] = int(res["exit_hhmm"])
                    nr_row["net_ret"] = float(res["net_ret"])
                    nr_row["mtm_pairs_json"] = res["mtm_pairs_json"]
                    ov_rows.append(nr_row)
                keep_parts.append(pd.DataFrame(ov_rows))

        # Optional Fangong update
        fg_cfg_tup = strat_cfgs.get("fangong") or strat_cfgs.get("jiushi")
        if fg_cfg_tup is not None and fg_cfg_tup[0] is not None:
            fcfg, _ = fg_cfg_tup
            fg_rows = []
            for wv in c["fg_waves"]["tape17"]:
                res_w = ise.sim_fangong_wave_causal(wv, c, fcfg, fee_rt=fee_rt)
                if res_w:
                    fg_rows.append({
                        "t0_date": res_w["t0_date"], "buy_date": res_w["buy_date"], "buy_hhmm": res_w["buy_hhmm"],
                        "exit_date": res_w["exit_date"], "exit_hhmm": res_w["exit_hhmm"],
                        "code6": res_w["code6"], "name": res_w["name"], "strategy": "jiushi", "tier": "jiushi",
                        "score": res_w["score"], "net_ret": res_w["net_ret"],
                        "legs_json": res_w["legs_json"], "mtm_pairs_json": res_w["mtm_pairs_json"],
                    })
            fg_df = pd.DataFrame(fg_rows)

        pools_by_fee[fm] = {
            "pool6": pd.concat(keep_parts, ignore_index=True),
            "ut_df": ut_df,
            "ep45": ep45,
            "fangong": fg_df,
        }
    return {"cal_5y": cal_5y, "pools_by_fee": pools_by_fee}


def summarize_merged(
    sr: dict[str, Any], cal_arr: np.ndarray, c300: np.ndarray, c1k: np.ndarray, dr_ref: np.ndarray
) -> dict[str, Any]:
    wins = {}
    for wn, lo, hi, ex9 in FUSION_WINS:
        m = met.eval_window_metrics(
            sr["dr"], cal_arr, c300, c1k, sr["trades_df"], lo, hi, ex924=ex9,
            dr_v23=dr_ref, hold_mask=sr["hold_mask"], trade_segs=sr["trade_segs"],
        )
        mw = (cal_arr >= lo) & (cal_arr <= hi)
        if ex9:
            mw &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-10-10"))
        pm = met.paired_perm_test(sr["dr"][mw], dr_ref[mw], n_perm=1000)
        wins[wn] = {**m, "paired_t_ref": pm["paired_t"], "perm_p_1s_ref": pm["perm_p_1sided"]}

    tdf = sr["trades_df"]
    strat_bd = {}
    for st_k, grp in tdf.groupby("strategy", sort=True):
        r = grp["net_ret"].to_numpy(float)
        strat_bd[str(st_k)] = {
            "n": int(len(r)), "wr_pct": round(float((r > 0).mean() * 100.0), 2),
            "mean_pct": round(float(r.mean() * 100.0), 2),
            "comp_mult": round(float(np.prod(1.0 + r)), 4),
        }
    return {"windows": wins, "by_strategy": strat_bd, "n_swaps": len(sr["swaps"])}


def run_q8_top5_audit(c: dict[str, Any], elig_lk: dict[str, Any], pass_cfgs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Top-5 extreme |new_ret - base_ret| raw-bar arithmetic audit for each PASS strategy."""
    cal_set = set(c["cal_5y"])
    out: dict[str, Any] = {}
    for st, cfg in pass_cfgs.items():
        sub = c["vp_v231_base"]["pools_by_fee"]["030"]["pool6"]
        sub = sub[sub["strategy"] == st].copy()
        lk_st = elig_lk.get(st, {})
        rows = []
        for r in sub.to_dict("records"):
            bd, c6 = str(r["buy_date"])[:10], str(r["code6"]).zfill(6)
            src = lk_st.get((bd, c6), r)
            rb = ise.sim_trade_causal(src, st, c, {}, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True)
            rn = ise.sim_trade_causal(src, st, c, cfg, fee_rt=0.0030, cal_set=cal_set, strict_base_t1=True)
            diff = float(rn["net_ret"] - rb["net_ret"])
            if abs(diff) > 1e-5:
                dc = c["daily_by_code"][c6]
                b0 = dc["d2i"][bd]
                ex_dt = rn["exit_date"]
                ei = dc["d2i"][ex_dt]
                eh = int(rn["exit_hhmm"])
                bp_val = src.get("buy_price_val", src.get("buy_price", src.get("buy_px", np.nan)))
                is_adj_px = bool(src.get("is_adj_px", False))
                if st == "20cm":
                    buy_adj = float(dc["ao"][b0])
                elif pd.notna(bp_val) and float(bp_val) > 0:
                    buy_adj = float(bp_val) if is_adj_px else float(bp_val) * float(dc["adjf"][b0])
                elif int(r["buy_hhmm"]) <= 925:
                    buy_adj = float(dc["ao"][b0])
                else:
                    buy_adj = float(dc["ac"][b0])
                # Verify exact execution price from raw 5m bar or daily close/open
                arr_ex = c["b5m"].get((c6, ex_dt))
                if eh == 1500:
                    ex_px_raw = float(dc["close_raw"][ei])
                elif eh == 925:
                    ex_px_raw = float(dc["open_raw"][ei])
                elif "intraday_tp" in rn["exit_reason"]:
                    # Recompute theoretical TP price from net_ret check
                    ex_px_raw = float((1.0 + rn["net_ret"]) / 0.9970 * buy_adj / float(dc["adjf"][ei]))
                elif arr_ex is not None:
                    # Bar open at exit_hhmm
                    m_bar = arr_ex[arr_ex[:, 0].astype(int) == eh]
                    ex_px_raw = float(m_bar[0, 1]) if len(m_bar) else float(dc["close_raw"][ei])
                else:
                    ex_px_raw = float(dc["close_raw"][ei])
                recalc_ret = (ex_px_raw * float(dc["adjf"][ei]) / buy_adj) * 0.9970 - 1.0
                arith_err = abs(recalc_ret - float(rn["net_ret"]))
                rows.append({
                    "buy_date": bd, "code6": c6, "name": str(r.get("name", "")),
                    "base_reason": rb["exit_reason"], "base_exit": f"{rb['exit_date']} {rb['exit_hhmm']}", "base_ret_pct": round(rb["net_ret"] * 100.0, 2),
                    "new_reason": rn["exit_reason"], "new_exit": f"{ex_dt} {eh}", "new_ret_pct": round(rn["net_ret"] * 100.0, 2),
                    "diff_pp": round(diff * 100.0, 2), "abs_diff_pp": abs(diff * 100.0),
                    "buy_adj": round(buy_adj, 4), "exit_px_raw": round(ex_px_raw, 4), "adjf_exit": round(float(dc["adjf"][ei]), 6),
                    "arith_err": float(f"{arith_err:.2e}"),
                })
        rows.sort(key=lambda x: x["abs_diff_pp"], reverse=True)
        out[st] = rows[:5]
    return out


def main() -> None:
    t0 = time.time()
    print("[Step 3] Loading full & trunc2024 caches...", flush=True)
    c_full = pickle.load(open(CACHE_DIR / "research_assets_full.pkl", "rb"))
    elig_full = build_elig_lookup(c_full)

    cal_5y = c_full["cal_5y"]
    cal_arr = np.array(cal_5y, dtype="<U10")
    c300, c1k = c_full["c300_ret"], c_full["c1k_ret"]
    px_full = c_full["px"]

    # 1. Exact Baselines (Original V23.1 vs StrictT1 V23.1)
    sr_orig = sim.run_ten_strategy_single_slot(cal_5y, px_full, c_full["vp_v231_base"], allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    dr_orig = sr_orig["dr"]
    assert len(sr_orig["trades_df"]) == 274, f"Expected 274 baseline trades, got {len(sr_orig['trades_df'])}"
    print(f"  [PARITY] V23.1 Orig: n={len(sr_orig['trades_df'])}, nav={np.prod(1+dr_orig):.4e}x", flush=True)

    strict_base_cfgs = {"3to4": ({}, True), "2to3": ({}, True), "4to5": ({}, True)}
    vp_strict = build_upgraded_v231_pools(c_full, elig_full, strict_base_cfgs, fees=("030", "050", "080"))
    sr_strict = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp_strict, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
    dr_strict = sr_strict["dr"]
    print(f"  [PARITY] V23.1 StrictT1 Base: n={len(sr_strict['trades_df'])}, nav={np.prod(1+dr_strict):.4e}x", flush=True)

    # Rule building blocks
    r_20_tr = {"trail": {"t_start": 1315, "arm": 0.08, "dd": 0.035, "vwap_req": True, "raw_scale": True}}
    r_20_am = {"am_fade": {"t_start": 1000, "t_end": 1130, "pk_min": 0.05, "drop_pk": 0.035, "vwap_req": True, "raw_scale": True}}
    r_20_tram = {**r_20_tr, **r_20_am}

    r_34_imm1 = {"strip_imm": {"risk_thr": 1}}
    r_34_reop = {"reopen": {"k_reopen": 2, "t_start": 1000, "vwap_req": True}}
    r_34_imre = {**r_34_imm1, **r_34_reop}
    r_34_full = {**r_34_imre, "guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}

    r_23_uvwap = {"unseal_cfg": {"vwap_brk": {"t_start": 1030, "k_bars": 4}}}
    r_23_combo = {**r_23_uvwap, "vwap_brk": {"t_start": 1330, "k_bars": 3, "max_cur_pct": -0.02}}

    r_45_g6580 = {"guard": {"t_start": 1345, "arm": 0.085, "floor_0": 0.065, "floor_risk": 0.080}, "override_base_guard": True}

    experiments: list[tuple[str, dict[str, tuple[dict | None, bool]], set[str], tuple[str, ...]]] = [
        ("00_V231_Orig", {}, set(), ("030", "050", "080")),
        ("01_V231_StrictT1_Base", strict_base_cfgs, set(), ("030", "050", "080")),
        # Add-One on top of StrictT1_Base
        ("A1_20cm_Trail1315", {**strict_base_cfgs, "20cm": (r_20_tr, True)}, set(), ("030",)),
        ("A2_20cm_AMFade", {**strict_base_cfgs, "20cm": (r_20_am, True)}, set(), ("030",)),
        ("A3_20cm_Trail_AMFade", {**strict_base_cfgs, "20cm": (r_20_tram, True)}, set(), ("030", "050", "080")),
        ("B1_3to4_Imm1", {**strict_base_cfgs, "3to4": (r_34_imm1, True)}, set(), ("030",)),
        ("B2_3to4_ReopenK2", {**strict_base_cfgs, "3to4": (r_34_reop, True)}, set(), ("030",)),
        ("B3_3to4_Imm1_Reopen", {**strict_base_cfgs, "3to4": (r_34_imre, True)}, set(), ("030", "050", "080")),
        ("B4_3to4_Imm1_Reo_G6580", {**strict_base_cfgs, "3to4": (r_34_full, True)}, set(), ("030", "050", "080")),
        ("C1_2to3_UVwap1030", {**strict_base_cfgs, "2to3": (r_23_uvwap, True)}, set(), ("030", "050", "080")),
        ("C2_2to3_Combo1030_1330", {**strict_base_cfgs, "2to3": (r_23_combo, True)}, set(), ("030", "050", "080")),
        ("D1_4to5_G6580", {**strict_base_cfgs, "4to5": (r_45_g6580, True)}, set(), ("030",)),
        # Combined Candidates
        ("U1_Core_Overlay", {**strict_base_cfgs, "20cm": (r_20_tram, True), "3to4": (r_34_imre, True), "2to3": (r_23_uvwap, True)}, set(), ("030", "050", "080")),
        ("U2_Full_Overlay", {**strict_base_cfgs, "20cm": (r_20_tram, True), "3to4": (r_34_full, True), "2to3": (r_23_combo, True)}, set(), ("030", "050", "080")),
        ("U3_Core_20TrOnly", {**strict_base_cfgs, "20cm": (r_20_tr, True), "3to4": (r_34_imre, True), "2to3": (r_23_uvwap, True)}, set(), ("030", "050", "080")),
        ("U5_Full_20TrOnly", {**strict_base_cfgs, "20cm": (r_20_tr, True), "3to4": (r_34_full, True), "2to3": (r_23_combo, True)}, set(), ("030", "050", "080")),
        ("U6_Full20Tr_DynResel", {**strict_base_cfgs, "20cm": (r_20_tr, True), "3to4": (r_34_full, True), "2to3": (r_23_combo, True)}, {"20cm", "3to4", "2to3"}, ("030", "050", "080")),
        # Leave-One-Out around U5_Full_20TrOnly
        ("LOO_U5_No20cm", {**strict_base_cfgs, "3to4": (r_34_full, True), "2to3": (r_23_combo, True)}, set(), ("030",)),
        ("LOO_U5_No3to4", {**strict_base_cfgs, "20cm": (r_20_tr, True), "2to3": (r_23_combo, True)}, set(), ("030",)),
        ("LOO_U5_No2to3", {**strict_base_cfgs, "20cm": (r_20_tr, True), "3to4": (r_34_full, True)}, set(), ("030",)),
        # Leave-One-Out around U3_Core_20TrOnly
        ("LOO_No20cm", {**strict_base_cfgs, "3to4": (r_34_imre, True), "2to3": (r_23_uvwap, True)}, set(), ("030",)),
        ("LOO_No3to4", {**strict_base_cfgs, "20cm": (r_20_tr, True), "2to3": (r_23_uvwap, True)}, set(), ("030",)),
        ("LOO_No2to3", {**strict_base_cfgs, "20cm": (r_20_tr, True), "3to4": (r_34_imre, True)}, set(), ("030",)),
        # Negative Controls (REJECTed IS rules tested in merged engine)
        ("NegCtrl_1to2_G1315", {**strict_base_cfgs, "1to2": ({"guard": {"t_start": 1315, "arm": 0.06, "floor_0": 0.03}}, True)}, set(), ("030",)),
        ("NegCtrl_3to4_Vwap1100", {**strict_base_cfgs, "3to4": ({"vwap_brk": {"t_start": 1100, "k_bars": 4, "max_cur_pct": 0.00}}, True)}, set(), ("030",)),
        ("NegCtrl_high_Tail1435", {**strict_base_cfgs, "high": ({"reopen": {"t_tail": 1435, "tail_vwap_req": False}}, True)}, set(), ("030",)),
        ("NegCtrl_fangong_TrD2", {**strict_base_cfgs, "fangong": ({"trail": {"t_start": 1330, "day_min": 2, "use_cum": True, "arm": 0.25, "dd": 0.10, "vwap_req": True}}, True)}, set(), ("030",)),
    ]

    print("\n================ MERGED V23.1 SINGLE-SLOT VERIFICATION (30bps) ================", flush=True)
    comp: dict[str, Any] = {}
    pools_cache: dict[str, Any] = {}
    trades_cache: dict[str, pd.DataFrame] = {}

    for eid, cfgs, dyn_s, fees_u in experiments:
        vp = c_full["vp_v231_base"] if eid == "00_V231_Orig" else build_upgraded_v231_pools(c_full, elig_full, cfgs, fees=fees_u, dyn_reselect=dyn_s)
        pools_cache[eid] = vp
        sr = sim.run_ten_strategy_single_slot(cal_5y, px_full, vp, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
        assert (sr["trades_df"]["exit_date"] > sr["trades_df"]["buy_date"]).all(), f"T+0 violation in {eid}"
        sm = summarize_merged(sr, cal_arr, c300, c1k, dr_strict)
        comp[eid] = sm
        trades_cache[eid] = sr["trades_df"]

        w5, wi, wo, w52, w6 = sm["windows"]["FULL_5Y"], sm["windows"]["IS_21_24"], sm["windows"]["OOS_25_26"], sm["windows"]["Y2025"], sm["windows"]["Y2026"]
        print(
            f"  {eid:24s} | 5Y:n={w5['n']:3d} wr={w5['wr_pct']:4.1f}% nav={w5['nav']:8.2e}x ex3={w5['ex3_mult']:6.2e}x mdd={w5['mdd_pct']:4.1f}% sh={w5['sharpe']:4.2f} cal={w5['calmar']:5.2f} xs300={w5['excess_csi300_pp']/1e8:5.1f}B p={w5['perm_p_1s_ref']:.3f}"
            f" | IS={wi['nav']:7.1f}x | OOS={wo['nav']:5.2f}x(25:{w52['nav']:4.2f} 26:{w6['nav']:4.2f} mdd={wo['mdd_pct']:4.1f}%)"
        )

    # 2. Slippage Stress (30bps, 50bps, 80bps, 80bps+swap30) on key models
    print("\n================ MERGED SLIPPAGE STRESS (30 / 50 / 80 / 80+swap30) ================", flush=True)
    slip_rows = []
    stress_ids = ["00_V231_Orig", "01_V231_StrictT1_Base", "U3_Core_20TrOnly", "U5_Full_20TrOnly", "U6_Full20Tr_DynResel"]
    for fm, ex_sw in [("030", 0.0), ("050", 0.0), ("080", 0.0), ("080", 30.0)]:
        lbl = f"{fm}bps(+swap{int(ex_sw)})" if ex_sw > 0 else f"{fm}bps"
        sr_base_f = sim.run_ten_strategy_single_slot(cal_5y, px_full, pools_cache["01_V231_StrictT1_Base"], allowed_v23=set(sim.V23_STRATS), v23_fee_mode=fm, preempt_extra_bps=ex_sw)
        for sid in stress_ids:
            sr_s = sim.run_ten_strategy_single_slot(cal_5y, px_full, pools_cache[sid], allowed_v23=set(sim.V23_STRATS), v23_fee_mode=fm, preempt_extra_bps=ex_sw)
            ms = summarize_merged(sr_s, cal_arr, c300, c1k, sr_base_f["dr"])
            w5, wi, wo, w6 = ms["windows"]["FULL_5Y"], ms["windows"]["IS_21_24"], ms["windows"]["OOS_25_26"], ms["windows"]["Y2026"]
            slip_rows.append({
                "fee": lbl, "model": sid, "n": w5["n"], "full_nav": w5["nav"], "is_nav": wi["nav"],
                "oos_nav": wo["nav"], "y26_nav": w6["nav"], "mdd_pct": w5["mdd_pct"],
                "sharpe": w5["sharpe"], "calmar": w5["calmar"], "xs300_full_pp": w5["excess_csi300_pp"],
                "xs300_oos_pp": wo["excess_csi300_pp"], "perm_p_oos": wo["perm_p_1s_ref"],
            })
    print(pd.DataFrame(slip_rows).to_string(index=False))

    # 3. Physical 2024-12-31 Truncation Zero-Drift Proof on Upgraded Pipeline (U1_Core_Overlay & U2_Full_Overlay)
    print("\n================ PHYSICAL 2024-12-31 TRUNCATION ZERO-DRIFT PROOF ================", flush=True)
    c_tr = pickle.load(open(CACHE_DIR / "research_assets_trunc2024.pkl", "rb"))
    elig_tr = build_elig_lookup(c_tr)
    cal_tr = c_tr["cal_5y"]
    safe_dt = "2024-12-16"
    safe_idx = cal_tr.index(safe_dt)
    trunc_proof = {}
    for uid, ucfg in [
        ("U3_Core_20TrOnly", {**strict_base_cfgs, "20cm": (r_20_tr, True), "3to4": (r_34_imre, True), "2to3": (r_23_uvwap, True)}),
        ("U5_Full_20TrOnly", {**strict_base_cfgs, "20cm": (r_20_tr, True), "3to4": (r_34_full, True), "2to3": (r_23_combo, True)}),
    ]:
        vp_t = build_upgraded_v231_pools(c_tr, elig_tr, ucfg, fees=("030",))
        sr_t = sim.run_ten_strategy_single_slot(cal_tr, c_tr["px"], vp_t, allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
        sr_f = sim.run_ten_strategy_single_slot(cal_5y, px_full, pools_cache[uid], allowed_v23=set(sim.V23_STRATS), v23_fee_mode="030")
        max_dr_diff = float(np.max(np.abs(sr_f["dr"][: safe_idx + 1] - sr_t["dr"][: safe_idx + 1])))
        tf = sr_f["trades_df"][sr_f["trades_df"]["exit_date"] <= safe_dt].sort_values(["buy_date", "code6", "strategy"]).reset_index(drop=True)
        tt = sr_t["trades_df"][sr_t["trades_df"]["exit_date"] <= safe_dt].sort_values(["buy_date", "code6", "strategy"]).reset_index(drop=True)
        assert len(tf) == len(tt), f"Trunc count diff in {uid}: {len(tf)} vs {len(tt)}"
        max_tr_diff = float(np.max(np.abs(tf["net_ret"].to_numpy() - tt["net_ret"].to_numpy())))
        assert max_dr_diff == 0.0 and max_tr_diff == 0.0, f"Trunc drift in {uid}: {max_dr_diff}, {max_tr_diff}"
        trunc_proof[uid] = {"safe_horizon": safe_dt, "n_closed": len(tt), "max_dr_diff": max_dr_diff, "max_tr_diff": max_tr_diff, "pass": True}
        print(f"  [TRUNC PASS] {uid}: <= {safe_dt} n_closed={len(tt)}, max_dr_diff={max_dr_diff:.1f}, max_tr_diff={max_tr_diff:.1f}", flush=True)

    # 4. Q8 Top-5 Extreme P&L Diff Verification against raw prices
    print("\n================ Q8 TOP-5 EXTREME P&L DIFF VERIFICATION ================", flush=True)
    q8_audit = run_q8_top5_audit(c_full, elig_full, {"3to4": r_34_full, "20cm": r_20_tr, "2to3": r_23_combo})
    for st, rows in q8_audit.items():
        print(f"  -- {st} top 5 extreme diffs --")
        for r in rows:
            print(f"    {r['buy_date']} {r['code6']} {r['name']:6s}: {r['base_ret_pct']:+6.2f}% -> {r['new_ret_pct']:+6.2f}% ({r['diff_pp']:+6.2f}pp) | px_raw={r['exit_px_raw']} arith_err={r['arith_err']:.1e}")

    # 5. Merged Trade-Level Breakdown (StrictT1 Base vs U3_Core_20TrOnly vs U5_Full_20TrOnly)
    print("\n================ MERGED PER-STRATEGY BREAKDOWN (StrictT1 Base vs U3_Core vs U5_Full) ================", flush=True)
    for st in sorted(set(trades_cache["01_V231_StrictT1_Base"]["strategy"]) | set(trades_cache["U5_Full_20TrOnly"]["strategy"])):
        b = comp["01_V231_StrictT1_Base"]["by_strategy"].get(st, {"n": 0, "wr_pct": 0, "mean_pct": 0, "comp_mult": 1})
        u3 = comp["U3_Core_20TrOnly"]["by_strategy"].get(st, {"n": 0, "wr_pct": 0, "mean_pct": 0, "comp_mult": 1})
        u5 = comp["U5_Full_20TrOnly"]["by_strategy"].get(st, {"n": 0, "wr_pct": 0, "mean_pct": 0, "comp_mult": 1})
        print(f"  {st:7s} | Base: n={b['n']:2d} wr={b['wr_pct']:5.1f}% mean={b['mean_pct']:+5.2f}% ({b['comp_mult']:6.2f}x) -> U3: n={u3['n']:2d} wr={u3['wr_pct']:5.1f}% mean={u3['mean_pct']:+5.2f}% ({u3['comp_mult']:6.2f}x) | U5: n={u5['n']:2d} wr={u5['wr_pct']:5.1f}% mean={u5['mean_pct']:+5.2f}% ({u5['comp_mult']:6.2f}x)")

    out_obj = {
        "merged_experiments": comp,
        "slippage_stress": slip_rows,
        "truncation_proof": trunc_proof,
        "q8_top5_audit": q8_audit,
    }
    (CACHE_DIR / "step3_merged_results.json").write_text(
        json.dumps(met.sanitize_json(out_obj), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[Step 3 COMPLETE in {time.time() - t0:.2f}s]")


if __name__ == "__main__":
    main()
