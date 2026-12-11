#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_part_a_isval.py — Part A Same-Stock 5m Entry Timing Audit (STRICTLY IS+VAL <= 2025-12-31)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave2_5m_20261211/w2_a_l51_intraday_5m"
sys.path.insert(0, str(L50_DIR))
sys.path.insert(0, str(OUT_DIR))

import l50_referee as ref  # noqa: E402
from l50_px_builder import calc_fee_rates  # noqa: E402
import w2a_eval_lib as lib  # noqa: E402

DEV_CUT = "2025-12-31"


def try_trigger_bar(
    bar: dict[str, np.ndarray], idx: int, r: dict[str, Any], cond: bool
) -> tuple[bool, float, float, str]:
    if not cond:
        return False, np.nan, np.nan, "NO_TRIG"
    return lib.causal_fill_at_next_bar(bar, idx, float(r["limit_up_raw"]), float(r["qr_px"]))


def make_part_a_rules(bars_dict: dict[tuple[str, str], dict[str, np.ndarray]], px: dict[str, Any]) -> list[tuple[str, Callable[[dict[str, Any]], tuple[bool, float, str]]]]:
    """Return list of (name, fn(cand_row) -> (filled, p_fill_qfq, tag))."""
    idx935 = lib.HHMM_TO_IDX[935]
    idx1000 = lib.HHMM_TO_IDX[1000]
    idx1040 = lib.HHMM_TO_IDX[1040]
    idx1130 = lib.HHMM_TO_IDX[1130]
    idx1305 = lib.HHMM_TO_IDX[1305]
    idx1345 = lib.HHMM_TO_IDX[1345]
    idx1445 = lib.HHMM_TO_IDX[1445]

    def _base_0925(r: dict[str, Any]) -> tuple[bool, float, str]:
        return True, float(px["ao"][int(r["ent_ti"]), int(r["j"])]), "BASE_0925"

    def _get_bar(r: dict[str, Any]) -> dict[str, np.ndarray] | None:
        return bars_dict.get((r["ent_date"], r["code6"]))

    def _uncond_node(trig_idx: int, tag: str) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
        def _fn(r: dict[str, Any]) -> tuple[bool, float, str]:
            bar = _get_bar(r)
            if bar is None:
                return _base_0925(r)[0], _base_0925(r)[1], "MISSING_5M_FB"
            ok, _, pq, tg = lib.causal_fill_at_next_bar(bar, trig_idx, float(r["limit_up_raw"]), float(r["qr_px"]))
            return (True, pq, f"{tag}_{tg}") if ok else (False, np.nan, tg)
        return _fn

    def _fallback_1450(bar: dict[str, np.ndarray], r: dict[str, Any]) -> tuple[bool, float, str]:
        ok, _, pq, tg = lib.causal_fill_at_next_bar(bar, idx1445, float(r["limit_up_raw"]), float(r["qr_px"]))
        return (True, pq, f"FB1450_{tg}") if ok else (False, np.nan, f"FB1450_{tg}")

    def _wrap_0935(mode: str, fb: bool) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
        def _fn(r: dict[str, Any]) -> tuple[bool, float, str]:
            bar = _get_bar(r)
            if bar is None:
                return True, float(px["ao"][int(r["ent_ti"]), int(r["j"])]), "MISSING_5M_FB"
            op0, cl0, vw0 = float(bar["open"][0]), float(bar["close"][0]), float(bar["vwap"][0])
            ret0 = cl0 / float(r["raw_pre_close"]) - 1.0
            if mode == "YANG":
                cond = cl0 >= op0
            elif mode == "VWAP":
                cond = (cl0 > vw0) and (ret0 > -0.025)
            elif mode == "BOTH":
                cond = (cl0 >= op0) and (cl0 > vw0) and (ret0 > -0.025)
            elif mode == "RED2GRN":
                cond = (cl0 >= op0) and (ret0 > 0.0)
            else:
                raise ValueError(mode)
            if cond:
                ok, _, pq, tg = lib.causal_fill_at_next_bar(bar, idx935, float(r["limit_up_raw"]), float(r["qr_px"]))
                return (True, pq, f"TRIG_{tg}") if ok else (False, np.nan, tg)
            return _fallback_1450(bar, r) if fb else (False, np.nan, "SKIP_UNCONF")
        return _fn

    def _wrap_1040_node(pull_up: bool, fb: bool) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
        def _fn(r: dict[str, Any]) -> tuple[bool, float, str]:
            bar = _get_bar(r)
            if bar is None:
                return True, float(px["ao"][int(r["ent_ti"]), int(r["j"])]), "MISSING_5M_FB"
            op_day = float(bar["open"][0])
            cl, vw = float(bar["close"][idx1040]), float(bar["vwap"][idx1040])
            cond = (cl > vw) and (cl > op_day)
            if pull_up:
                cond = cond and (cl > float(bar["close"][idx1000]))
            if cond:
                ok, _, pq, tg = lib.causal_fill_at_next_bar(bar, idx1040, float(r["limit_up_raw"]), float(r["qr_px"]))
                return (True, pq, f"TRIG_{tg}") if ok else (False, np.nan, tg)
            return _fallback_1450(bar, r) if fb else (False, np.nan, "SKIP_UNCONF")
        return _fn

    def _wrap_scan_1040(mode: str, fb: bool) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
        def _fn(r: dict[str, Any]) -> tuple[bool, float, str]:
            bar = _get_bar(r)
            if bar is None:
                return True, float(px["ao"][int(r["ent_ti"]), int(r["j"])]), "MISSING_5M_FB"
            op_day = float(bar["open"][0])
            had_div = (float(bar["low"][0]) < op_day) or (float(bar["close"][0]) < float(bar["vwap"][0]))
            for t in range(1, idx1040 + 1):
                cl, vw = float(bar["close"][t]), float(bar["vwap"][t])
                prev_hi = float(np.max(bar["high"][:t]))
                ma_vol = float(np.mean(bar["volume"][:t]))
                if mode == "VWAP":
                    cond = (cl > vw) and (cl > op_day) and (cl > float(bar["close"][t - 1]))
                elif mode == "RECLAIM":
                    cond = had_div and (cl > vw) and (cl > op_day) and (cl >= prev_hi * 0.995)
                elif mode == "BRKVOL":
                    cond = (cl > vw) and (cl > op_day) and (cl > prev_hi) and (float(bar["volume"][t]) > 1.2 * ma_vol)
                else:
                    raise ValueError(mode)
                if cond:
                    ok, _, pq, tg = lib.causal_fill_at_next_bar(bar, t, float(r["limit_up_raw"]), float(r["qr_px"]))
                    return (True, pq, f"TRIG_{tg}") if ok else (False, np.nan, tg)
                if float(bar["low"][t]) < op_day or cl < vw:
                    had_div = True
            return _fallback_1450(bar, r) if fb else (False, np.nan, "SKIP_UNCONF")
        return _fn

    def _wrap_1345(scan: bool, pm_str: bool, brk_am: bool, fb: bool) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
        def _fn(r: dict[str, Any]) -> tuple[bool, float, str]:
            bar = _get_bar(r)
            if bar is None:
                return True, float(px["ao"][int(r["ent_ti"]), int(r["j"])]), "MISSING_5M_FB"
            op_day = float(bar["open"][0])
            cl1130 = float(bar["close"][idx1130])
            am_hi = float(np.max(bar["high"][: idx1130 + 1]))
            ts = range(idx1305, idx1345 + 1) if scan else [idx1345]
            for t in ts:
                cl, vw = float(bar["close"][t]), float(bar["vwap"][t])
                cond = cl > vw
                if pm_str:
                    cond = cond and (cl > cl1130)
                elif brk_am:
                    cond = cond and (cl > am_hi)
                else:
                    cond = cond and (cl > op_day)
                if cond:
                    ok, _, pq, tg = lib.causal_fill_at_next_bar(bar, t, float(r["limit_up_raw"]), float(r["qr_px"]))
                    return (True, pq, f"TRIG_{tg}") if ok else (False, np.nan, tg)
            return _fallback_1450(bar, r) if fb else (False, np.nan, "SKIP_UNCONF")
        return _fn

    def _wrap_multi_nodes(fb: bool) -> Callable[[dict[str, Any]], tuple[bool, float, str]]:
        def _fn(r: dict[str, Any]) -> tuple[bool, float, str]:
            bar = _get_bar(r)
            if bar is None:
                return True, float(px["ao"][int(r["ent_ti"]), int(r["j"])]), "MISSING_5M_FB"
            op_day = float(bar["open"][0])
            for t in (idx935, idx1040, idx1345):
                cl, vw = float(bar["close"][t]), float(bar["vwap"][t])
                cond = (cl > vw) and ((cl >= op_day) if t == idx935 else (cl > op_day))
                if cond:
                    ok, _, pq, tg = lib.causal_fill_at_next_bar(bar, t, float(r["limit_up_raw"]), float(r["qr_px"]))
                    return (True, pq, f"TRIG_{tg}") if ok else (False, np.nan, tg)
            return _fallback_1450(bar, r) if fb else (False, np.nan, "SKIP_UNCONF")
        return _fn

    rules: list[tuple[str, Callable[[dict[str, Any]], tuple[bool, float, str]]]] = [
        ("A0_BASE_0925", _base_0925),
        ("A0_UNCOND_0940", _uncond_node(idx935, "U0940")),
        ("A0_UNCOND_1045", _uncond_node(idx1040, "U1045")),
        ("A0_UNCOND_1350", _uncond_node(idx1345, "U1350")),
        ("A0_UNCOND_1450", _uncond_node(idx1445, "U1450")),
    ]
    for m in ("YANG", "VWAP", "BOTH", "RED2GRN"):
        rules.append((f"T1_0935_{m}_SKIP", _wrap_0935(m, False)))
        rules.append((f"T1_0935_{m}_FB", _wrap_0935(m, True)))
    for pu, nm in [(False, "VWAP"), (True, "PULL")]:
        rules.append((f"T2_1040NODE_{nm}_SKIP", _wrap_1040_node(pu, False)))
        rules.append((f"T2_1040NODE_{nm}_FB", _wrap_1040_node(pu, True)))
    for m in ("VWAP", "RECLAIM", "BRKVOL"):
        rules.append((f"T2_SCAN1040_{m}_SKIP", _wrap_scan_1040(m, False)))
        rules.append((f"T2_SCAN1040_{m}_FB", _wrap_scan_1040(m, True)))
    for sc_f, pm_f, ba_f, nm in [
        (False, False, False, "1345NODE_VWAP"),
        (False, True, False, "1345NODE_PMSTR"),
        (True, True, False, "SCAN1345_PMSTR"),
        (True, False, True, "SCAN1345_BRKAM"),
    ]:
        rules.append((f"T3_{nm}_SKIP", _wrap_1345(sc_f, pm_f, ba_f, False)))
        rules.append((f"T3_{nm}_FB", _wrap_1345(sc_f, pm_f, ba_f, True)))
    rules.append(("T5_NODES_935_1040_1345_SKIP", _wrap_multi_nodes(False)))
    rules.append(("T5_NODES_935_1040_1345_FB", _wrap_multi_nodes(True)))
    return rules


def analyze_t4_out_of_sweet_dev(
    cand_dev: pd.DataFrame, bars_dict: dict[tuple[str, str], dict[str, np.ndarray]], px: dict[str, Any], i1_dev: int
) -> pd.DataFrame:
    """Evaluate T4 weak-open / high-open rescue strictly on DEV25 (2021-2025)."""
    sw_days = set(cand_dev.loc[cand_dev["in_sweet"] & (~cand_dev["in_924"]), "ent_date"])
    out_df = cand_dev[(~cand_dev["in_sweet"]) & (cand_dev["buyable_t1o"]) & (~cand_dev["in_924"])].copy()
    out_df["is_empty_day"] = ~out_df["ent_date"].isin(sw_days)
    out_df["gap_side"] = np.where(out_df["gap_pct"] < -2.0, "WEAK_LT_M2", "HIGH_GT_P45")

    cb30, cs30 = calc_fee_rates(30.0)
    cb120, cs120 = calc_fee_rates(120.0)
    idx935, idx1040, idx1345 = lib.HHMM_TO_IDX[935], lib.HHMM_TO_IDX[1040], lib.HHMM_TO_IDX[1345]

    rows = []
    for _, r in out_df.sort_values(["ent_date", "tier", "score", "tie"], ascending=[True, False, False, False]).iterrows():
        ed, c6, jv, et, hb = r["ent_date"], r["code6"], int(r["j"]), int(r["ent_ti"]), int(r["hd"])
        px_ao = float(px["ao"][et, jv])
        _, _, r0_30 = ref._trace_trade_px(px, jv, et, i1_dev, hb, px_ao, cb30, cs30)
        _, _, r0_120 = ref._trace_trade_px(px, jv, et, i1_dev, hb, px_ao, cb120, cs120)
        bar = bars_dict.get((ed, c6))
        rec = {
            "ent_date": ed, "period": "IS" if ed <= "2023-12-31" else "VAL",
            "code6": c6, "name": r["name"], "branch": r["branch"],
            "is_empty_day": bool(r["is_empty_day"]), "gap_side": r["gap_side"], "gap_pct": float(r["gap_pct"]),
            "r0_30": float(r0_30) * 100.0, "r0_120": float(r0_120) * 100.0,
        }
        # Test rescue trigger across 935..1345:
        # For WEAK_LT_M2: ret_t >= -0.02 and close_t > vwap_t and close_t > open_day
        # For HIGH_GT_P45: -0.02 <= ret_t <= 0.045 and close_t > vwap_t
        for nm_t, t_list in [("RESCUE_NODES", (idx935, idx1040, idx1345)), ("RESCUE_SCAN_935_1345", range(0, idx1345 + 1))]:
            filled_qfq = np.nan
            if bar is not None:
                op_day = float(bar["open"][0])
                pre_c = float(r["raw_pre_close"])
                for t in t_list:
                    cl, vw = float(bar["close"][t]), float(bar["vwap"][t])
                    ret_t = cl / pre_c - 1.0
                    if r["gap_side"] == "WEAK_LT_M2":
                        ok_c = (ret_t >= -0.02) and (cl > vw) and (cl > op_day)
                    else:
                        ok_c = (-0.02 <= ret_t <= 0.045) and (cl > vw)
                    if ok_c:
                        ok, _, pq, _ = lib.causal_fill_at_next_bar(bar, t, float(r["limit_up_raw"]), float(r["qr_px"]))
                        if ok:
                            filled_qfq = pq
                        break
            if np.isfinite(filled_qfq):
                _, _, rr30 = ref._trace_trade_px(px, jv, et, i1_dev, hb, filled_qfq, cb30, cs30)
                _, _, rr120 = ref._trace_trade_px(px, jv, et, i1_dev, hb, filled_qfq, cb120, cs120)
                rec[f"{nm_t}_30"] = float(rr30) * 100.0
                rec[f"{nm_t}_120"] = float(rr120) * 100.0
            else:
                rec[f"{nm_t}_30"] = np.nan
                rec[f"{nm_t}_120"] = np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    px_dev = ref._get_px(DEV_CUT)
    i1_dev = int(np.searchsorted(px_dev["dates"], DEV_CUT, side="right")) - 1
    with open(OUT_DIR / "_cache/w2a_l51_5m_hub.pkl", "rb") as f:
        hub = pickle.load(f)

    cand = hub["cand_df"]
    cand_dev = cand[cand["ent_date"] <= DEV_CUT].copy()
    bars_dict = hub["bars_dict"]

    # Build day_pools of sweet-zone buyable candidates (keep 924 flagged so we can test both excl/incl)
    sw_dev = cand_dev[cand_dev["in_sweet"]].copy()
    raw_day_pools: dict[int, list[dict[str, Any]]] = {}
    for _, r in sw_dev.iterrows():
        raw_day_pools.setdefault(int(r["ent_ti"]), []).append(r.to_dict())

    rules = make_part_a_rules(bars_dict, px_dev)
    res_rows: list[dict[str, Any]] = []
    base_records: list[dict[str, Any]] | None = None
    p5_ref_dev: dict[str, list[float]] | None = None

    for r_name, r_fn in rules:
        # Build filled day_pools for this rule
        filled_pools: dict[int, list[dict[str, Any]]] = {}
        tag_counts: dict[str, int] = {}
        for et, clist in raw_day_pools.items():
            out_c = []
            for idx_c, c_row in enumerate(clist):
                ok, pq, tg = r_fn(c_row)
                if idx_c == 0 and not c_row["in_924"]:
                    tag_counts[tg] = tag_counts.get(tg, 0) + 1
                if ok:
                    d_copy = dict(c_row)
                    d_copy["p_fill_qfq"] = pq
                    out_c.append(d_copy)
            if out_c:
                filled_pools[et] = out_c

        # Top1-only selection on same stock: only look at raw_day_pools[et][0] (the exact baseline Top1 stock!)
        # Wait: in Part A, we evaluate the EXACT same L5.1 Top1 stock! So select_fn checks whether raw_day_pools[et][0] passed!
        top1_only_pools: dict[int, list[dict[str, Any]]] = {}
        for et, clist in raw_day_pools.items():
            c0 = clist[0]
            ok, pq, _ = r_fn(c0)
            if ok:
                d_copy = dict(c0)
                d_copy["p_fill_qfq"] = pq
                top1_only_pools[et] = [d_copy]

        # Evaluate Top1 (EW, Act_1S, MC50) on exact same Top1 stock, and 2Slot on unheld pool
        ev = lib.evaluate_pick_dict(px_dev, top1_only_pools, lambda et, cs: cs[0], DEV_CUT, p5_ref=p5_ref_dev, excl_924=True)
        ev_2s = lib.evaluate_pick_dict(px_dev, filled_pools, lambda et, cs: cs[0], DEV_CUT, excl_924=True)
        ev_fullval = lib.evaluate_pick_dict(px_dev, top1_only_pools, lambda et, cs: cs[0], DEV_CUT, excl_924=False)
        if r_name == "A0_BASE_0925":
            base_records = ev["top1_records"]
            p5_ref_dev = ev["perturb5_raw_mults"]

        pd_is = lib.paired_delta_stats(base_records, ev["top1_records"], px_dev, i1_dev, "2021-01-04", "2023-12-31", excl_924=True)
        pd_vl = lib.paired_delta_stats(base_records, ev["top1_records"], px_dev, i1_dev, "2024-01-01", "2025-12-31", excl_924=True)
        pd_dv = lib.paired_delta_stats(base_records, ev["top1_records"], px_dev, i1_dev, "2021-01-04", "2025-12-31", excl_924=True)

        res_rows.append({
            "Spec": r_name,
            "nTop1": ev["EW"]["n_trades"],
            "FillPct": pd_dv[30]["fill_rate_pct"],
            "nChg": pd_dv[30]["n_changed"],
            "IS_dAll30": pd_is[30]["delta_all_mean_pp"], "IS_dChg30": pd_is[30]["delta_chg_mean_pp"],
            "IS_dChgEx1": pd_is[30]["delta_chg_exTop1_pp"], "IS_WR_Chg": pd_is[30]["chg_win_rate_pct"],
            "IS_dAll120": pd_is[120]["delta_all_mean_pp"],
            "VL_dAll30": pd_vl[30]["delta_all_mean_pp"], "VL_dChg30": pd_vl[30]["delta_chg_mean_pp"],
            "VL_dChgEx1": pd_vl[30]["delta_chg_exTop1_pp"], "VL_WR_Chg": pd_vl[30]["chg_win_rate_pct"],
            "VL_dAll120": pd_vl[120]["delta_all_mean_pp"],
            "DV_dAll30": pd_dv[30]["delta_all_mean_pp"], "DV_dAll80": pd_dv[80]["delta_all_mean_pp"], "DV_dAll120": pd_dv[120]["delta_all_mean_pp"],
            "EW_IS30": ev["EW"][30]["IS"]["mult"], "EW_VL30": ev["EW"][30]["VAL"]["mult"], "EW_VLfull": ev_fullval["EW"][30]["VAL"]["mult"],
            "EW_DV30": ev["EW"][30]["FULL"]["mult"], "EW_DV80": ev["EW"][80]["FULL"]["mult"], "EW_DV120": ev["EW"][120]["FULL"]["mult"],
            "2S_DV30": ev_2s["TwoSlot"][30]["FULL"]["mult"], "2S_DV120": ev_2s["TwoSlot"][120]["FULL"]["mult"],
            "1S_DV30": ev["Act_1S"][30]["FULL"]["mult"], "1S_Ex3": ev["Act_1S"][30]["FULL"]["ex3_mult"],
            "P5_Med": ev["MC50_Perturb5"]["FULL"]["Perturb5_Med"], "Beat%": ev["MC50_Perturb5"]["FULL"]["Beat_L48_Pct"],
            "MissWin": pd_dv[30]["n_missed_winners"], "SkipMean": pd_dv[30]["skipped_base_mean_pct"],
        })

    df_res = pd.DataFrame(res_rows)
    df_res.to_csv(OUT_DIR / "part_a_isval_grid.csv", index=False)

    t4_df = analyze_t4_out_of_sweet_dev(cand_dev, bars_dict, px_dev, i1_dev)
    t4_df.to_csv(OUT_DIR / "part_a_t4_outofsweet_dev.csv", index=False)

    # Print summary
    cols_p = ["Spec", "nTop1", "FillPct", "nChg", "IS_dAll30", "VL_dAll30", "IS_dChg30", "VL_dChg30", "IS_WR_Chg", "VL_WR_Chg", "EW_IS30", "EW_VL30", "EW_DV30", "EW_DV80", "2S_DV30", "1S_DV30", "P5_Med", "MissWin"]
    print(f"=== PART A IS+VAL GRID (N_rows={len(df_res)}, elapsed={time.time()-t0:.1f}s) ===")
    print(df_res[cols_p].to_string(index=False))

    print("\n=== PART A T4 OUT-OF-SWEET-ZONE ANATOMY (DEV25) ===")
    for grp_nm, sub in [
        ("ALL_OUT_SWEET", t4_df),
        ("EMPTY_DAY_ALL", t4_df[t4_df["is_empty_day"]]),
        ("EMPTY_WEAK_LT_M2", t4_df[t4_df["is_empty_day"] & (t4_df["gap_side"] == "WEAK_LT_M2")]),
        ("EMPTY_HIGH_GT_P45", t4_df[t4_df["is_empty_day"] & (t4_df["gap_side"] == "HIGH_GT_P45")]),
        ("RANK1_OUT_SWEET_WEAK", t4_df[t4_df["gap_side"] == "WEAK_LT_M2"]),
        ("RANK1_OUT_SWEET_HIGH", t4_df[t4_df["gap_side"] == "HIGH_GT_P45"]),
    ]:
        n_g = len(sub)
        r0_m = sub["r0_30"].mean() if n_g else np.nan
        rn_sub = sub.dropna(subset=["RESCUE_NODES_30"])
        rs_sub = sub.dropna(subset=["RESCUE_SCAN_935_1345_30"])
        print(f"  {grp_nm:<22}: n={n_g:3d} base0925={r0_m:+.2f}% | NODES(n={len(rn_sub):2d})={rn_sub['RESCUE_NODES_30'].mean() if len(rn_sub) else np.nan:+.2f}% | SCAN(n={len(rs_sub):2d})={rs_sub['RESCUE_SCAN_935_1345_30'].mean() if len(rs_sub) else np.nan:+.2f}%")


if __name__ == "__main__":
    main()
