#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_freeze_and_blind_oos.py — Freeze IS+VAL Candidates & Run ONE-SHOT Blind 2026 OOS + Full D15."""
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
from typing import Any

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
import step1_part_a_isval as s1  # noqa: E402
import step2_part_b_isval as s2  # noqa: E402

END_DATE = "2026-12-02"


def eval_t4a_empty_weak_rescue(
    cand: pd.DataFrame, sw_pools: dict[int, list[dict[str, Any]]],
    bars_dict: dict[tuple[str, str], dict[str, np.ndarray]], px: dict[str, Any], p5_ref: dict[str, list[float]],
) -> dict[str, Any]:
    """T4a: Only on empty sweet-zone days, rescue out-of-sweet gap < -2.0% at 09:35/10:40/13:45."""
    idx935, idx1040, idx1345 = lib.HHMM_TO_IDX[935], lib.HHMM_TO_IDX[1040], lib.HHMM_TO_IDX[1345]
    pools_t4 = {et: [dict(c, p_fill_qfq=float(px["ao"][et, int(c["j"])])) for c in cl] for et, cl in sw_pools.items()}
    sw_ets = {et for et, cl in sw_pools.items() if any(not c["in_924"] for c in cl)}

    out_w = cand[(~cand["in_sweet"]) & (cand["buyable_t1o"]) & (cand["gap_pct"] < -2.0)].copy()
    for et, grp in out_w.groupby("ent_ti", sort=False):
        if int(et) in sw_ets:
            continue
        added = []
        for _, r in grp.iterrows():
            d = r.to_dict()
            bar = bars_dict.get((d["ent_date"], d["code6"]))
            if bar is None:
                continue
            op_day, pre_c = float(bar["open"][0]), float(d["raw_pre_close"])
            for t in (idx935, idx1040, idx1345):
                cl, vw = float(bar["close"][t]), float(bar["vwap"][t])
                if (cl / pre_c - 1.0 >= -0.02) and (cl > vw) and (cl > op_day):
                    ok, _, pq, _ = lib.causal_fill_at_next_bar(bar, t, float(d["limit_up_raw"]), float(d["qr_px"]))
                    if ok:
                        d["p_fill_qfq"] = pq
                        added.append(d)
                    break
        if added:
            pools_t4[int(et)] = added
    return lib.evaluate_pick_dict(px, pools_t4, lambda et, cs: cs[0], END_DATE, p5_ref=p5_ref, excl_924=True)


def flatten_full_row(
    spec_nm: str, track: str, ev: dict[str, Any], ev_2s: dict[str, Any], ev_fv: dict[str, Any],
    base_records: list[dict[str, Any]], px: dict[str, Any], i1_cut: int,
) -> dict[str, Any]:
    ew30, ew80, ew120 = ev["EW"][30], ev["EW"][80], ev["EW"][120]
    s2_30, s2_80, s2_120 = ev_2s["TwoSlot"][30], ev_2s["TwoSlot"][80], ev_2s["TwoSlot"][120]
    a1_30, a1_80, a1_120 = ev["Act_1S"][30], ev["Act_1S"][80], ev["Act_1S"][120]
    p5f, p5o = ev["MC50_Perturb5"]["FULL"], ev["MC50_Perturb5"]["OOS26"]

    pd_is = lib.paired_delta_stats(base_records, ev["top1_records"], px, i1_cut, "2021-01-04", "2023-12-31", True)
    pd_vl = lib.paired_delta_stats(base_records, ev["top1_records"], px, i1_cut, "2024-01-01", "2025-12-31", True)
    pd_26 = lib.paired_delta_stats(base_records, ev["top1_records"], px, i1_cut, "2026-01-01", END_DATE, True)
    pd_fu = lib.paired_delta_stats(base_records, ev["top1_records"], px, i1_cut, "2021-01-04", END_DATE, True)

    return {
        "Spec": spec_nm, "Track": track, "nDays": ev["EW"]["n_trades"],
        "FillPct": pd_fu[30]["fill_rate_pct"], "nDiffStk": pd_fu[30]["n_diff_stock"],
        "IS_dAll30": pd_is[30]["delta_all_mean_pp"], "VL_dAll30": pd_vl[30]["delta_all_mean_pp"],
        "O26_dAll30": pd_26[30]["delta_all_mean_pp"], "FU_dAll30": pd_fu[30]["delta_all_mean_pp"],
        "FU_dAll80": pd_fu[80]["delta_all_mean_pp"], "FU_dAll120": pd_fu[120]["delta_all_mean_pp"],
        "FU_dChg30": pd_fu[30]["delta_chg_mean_pp"], "FU_dChgEx1": pd_fu[30]["delta_chg_exTop1_pp"],
        "FU_WR_Chg": pd_fu[30]["chg_win_rate_pct"], "MissWin": pd_fu[30]["n_missed_winners"],
        "EW_IS30": ew30["IS"]["mult"], "EW_VL30": ew30["VAL"]["mult"], "EW_VLfull": ev_fv["EW"][30]["VAL"]["mult"],
        "EW_26_30": ew30["OOS26"]["mult"], "EW_FU30": ew30["FULL"]["mult"],
        "EW_FU80": ew80["FULL"]["mult"], "EW_FU120": ew120["FULL"]["mult"],
        "EW_Ex3": ew30["FULL"]["ex3_mult"], "EW_Ex5": ew30["FULL"]["ex5_mult"],
        "EW_WR": ew30["FULL"]["wr_pct"], "EW_MDD": ew30["FULL"]["mdd_pct"], "EW_Cal": ew30["FULL"]["calmar"],
        "EW_Ex300": ew30["FULL"]["ex300_pct"],
        "2S_IS30": s2_30["IS"]["mult"], "2S_VL30": s2_30["VAL"]["mult"], "2S_26_30": s2_30["OOS26"]["mult"],
        "2S_FU30": s2_30["FULL"]["mult"], "2S_FU80": s2_80["FULL"]["mult"], "2S_FU120": s2_120["FULL"]["mult"],
        "2S_MDD": s2_30["FULL"]["mdd_pct"], "2S_Cal": s2_30["FULL"]["calmar"], "2S_Ex300": s2_30["FULL"]["ex300_pct"],
        "1S_FU30": a1_30["FULL"]["mult"], "1S_FU80": a1_80["FULL"]["mult"], "1S_FU120": a1_120["FULL"]["mult"],
        "1S_Ex3": a1_30["FULL"]["ex3_mult"], "1S_Ex5": a1_30["FULL"]["ex5_mult"],
        "1S_MDD": a1_30["FULL"]["mdd_pct"], "1S_Cal": a1_30["FULL"]["calmar"],
        "1S_WR": a1_30["FULL"]["wr_pct"], "1S_Ex300": a1_30["FULL"]["ex300_pct"],
        "1S_26_30": a1_30["OOS26"]["mult"], "1S_26_WR": a1_30["OOS26"]["wr_pct"],
        "1S_26_Ex300": a1_30["OOS26"]["ex300_pct"], "1S_26_N": a1_30["OOS26"]["n"],
        "P5_Med": p5f["Perturb5_Med"], "P5_P10": p5f["Perturb5_P10"], "Beat_L51%": p5f["Beat_L48_Pct"],
        "O26_P5_Med": p5o.get("Perturb5_Med", np.nan),
    }


def export_diff_trades(
    base_records: list[dict[str, Any]], comp_map: dict[str, list[dict[str, Any]]],
    px: dict[str, Any], i1_cut: int,
) -> pd.DataFrame:
    cb30, cs30 = calc_fee_rates(30.0)
    cb120, cs120 = calc_fee_rates(120.0)
    b_map = {r["ent_date"]: r for r in base_records if not r["in_924"]}
    rows = []
    for sp_nm, recs in comp_map.items():
        n_map = {r["ent_date"]: r for r in recs if not r["in_924"]}
        for ed in sorted(set(b_map) | set(n_map)):
            rb, rn = b_map.get(ed), n_map.get(ed)
            r_b30 = ref._trace_trade_px(px, int(rb["j"]), int(rb["ent_ti"]), i1_cut, int(rb["hd"]), float(rb["p_fill_qfq"]), cb30, cs30)[2] * 100.0 if rb else 0.0
            r_b120 = ref._trace_trade_px(px, int(rb["j"]), int(rb["ent_ti"]), i1_cut, int(rb["hd"]), float(rb["p_fill_qfq"]), cb120, cs120)[2] * 100.0 if rb else 0.0
            r_n30 = ref._trace_trade_px(px, int(rn["j"]), int(rn["ent_ti"]), i1_cut, int(rn["hd"]), float(rn["p_fill_qfq"]), cb30, cs30)[2] * 100.0 if rn else 0.0
            r_n120 = ref._trace_trade_px(px, int(rn["j"]), int(rn["ent_ti"]), i1_cut, int(rn["hd"]), float(rn["p_fill_qfq"]), cb120, cs120)[2] * 100.0 if rn else 0.0
            if rb and rn and rb["code6"] == rn["code6"] and abs(r_n30 - r_b30) < 1e-6:
                continue
            rows.append({
                "spec": sp_nm, "ent_date": ed,
                "period": "IS" if ed <= "2023-12-31" else ("VAL" if ed <= "2025-12-31" else "OOS26"),
                "base_code6": rb["code6"] if rb else "CASH", "base_name": rb["name"] if rb else "CASH",
                "base_branch": rb["branch"] if rb else "-", "base_gap_pct": round(float(rb["gap_pct"]), 2) if rb else np.nan,
                "base_p_qfq": round(float(rb["p_fill_qfq"]), 4) if rb else np.nan,
                "new_code6": rn["code6"] if rn else "CASH", "new_name": rn["name"] if rn else "CASH",
                "new_p_qfq": round(float(rn["p_fill_qfq"]), 4) if rn else np.nan,
                "base_net30_pct": round(float(r_b30), 3), "new_net30_pct": round(float(r_n30), 3),
                "delta30_pp": round(float(r_n30 - r_b30), 3), "delta120_pp": round(float(r_n120 - r_b120), 3),
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    px = ref._get_px("2026-12-09")
    i1_cut = int(np.searchsorted(px["dates"], END_DATE, side="right")) - 1
    with open(OUT_DIR / "_cache/w2a_l51_5m_hub.pkl", "rb") as f:
        hub = pickle.load(f)

    cand = hub["cand_df"]
    sw = cand[cand["in_sweet"]].copy()
    bars_dict = hub["bars_dict"]
    p5_ref = hub["parity"]["perturb5_raw_mults"]

    raw_day_pools: dict[int, list[dict[str, Any]]] = {}
    for _, r in sw.iterrows():
        raw_day_pools.setdefault(int(r["ent_ti"]), []).append(r.to_dict())

    part_a_map = dict(s1.make_part_a_rules(bars_dict, px))
    part_b_map = dict(s2.make_part_b_selectors(bars_dict, px))

    frozen_part_a = [
        "A0_BASE_0925",
        "A0_UNCOND_0940",
        "T1_0935_VWAP_SKIP",
        "T1_0935_RED2GRN_FB",
        "T2_SCAN1040_VWAP_SKIP",
        "T2_SCAN1040_VWAP_FB",
        "T3_SCAN1345_PMSTR_SKIP",
        "T3_1345NODE_PMSTR_FB",
        "T5_NODES_935_1040_1345_SKIP",
        "T5_NODES_935_1040_1345_FB",
    ]
    frozen_part_b = [
        "M1_T5_1040_VWAP_VOL_SK",
        "M1_T5_1040_VWAP_VOL_FB",
        "M1_T5_1040_RECLAIM_FB",
        "M2_T3_1000_RETOP_FB",
        "M2_T5_1040_BLEND_VW",
        "M3_T3_0935_GAP0_STR_SK",
        "M3_T3_0935_GAP0_STR_FB",
        "M3_T3_0935_WAIT_STR_FB",
    ]

    rows = []
    comp_map: dict[str, list[dict[str, Any]]] = {}
    base_records = None

    for nm in frozen_part_a:
        r_fn = part_a_map[nm]
        filled_pools, top1_pools = {}, {}
        for et, clist in raw_day_pools.items():
            out_c = []
            for ic, c_row in enumerate(clist):
                ok, pq, _ = r_fn(c_row)
                if ok:
                    d_c = dict(c_row, p_fill_qfq=pq)
                    out_c.append(d_c)
                    if ic == 0:
                        top1_pools[et] = [d_c]
            if out_c:
                filled_pools[et] = out_c
        ev = lib.evaluate_pick_dict(px, top1_pools, lambda et, cs: cs[0], END_DATE, p5_ref=p5_ref, excl_924=True)
        ev_2s = lib.evaluate_pick_dict(px, filled_pools, lambda et, cs: cs[0], END_DATE, excl_924=True)
        ev_fv = lib.evaluate_pick_dict(px, top1_pools, lambda et, cs: cs[0], END_DATE, excl_924=False)
        if nm == "A0_BASE_0925":
            base_records = ev["top1_records"]
        else:
            comp_map[nm] = ev["top1_records"]
        rows.append(flatten_full_row(nm, "PartA", ev, ev_2s, ev_fv, base_records, px, i1_cut))

    # T4a Empty-day weak rescue
    ev_t4 = eval_t4a_empty_weak_rescue(cand, raw_day_pools, bars_dict, px, p5_ref)
    t4_pools_fv = {}  # quick full-val run
    rows.append(flatten_full_row("T4a_EMPTY_WEAK_NODES", "PartA_T4", ev_t4, ev_t4, ev_t4, base_records, px, i1_cut))
    comp_map["T4a_EMPTY_WEAK_NODES"] = ev_t4["top1_records"]

    for nm in frozen_part_b:
        s_fn = part_b_map[nm]
        ev = lib.evaluate_pick_dict(px, raw_day_pools, s_fn, END_DATE, p5_ref=p5_ref, excl_924=True)
        ev_fv = lib.evaluate_pick_dict(px, raw_day_pools, s_fn, END_DATE, excl_924=False)
        rows.append(flatten_full_row(nm, "PartB", ev, ev, ev_fv, base_records, px, i1_cut))
        comp_map[nm] = ev["top1_records"]

    fdf = pd.DataFrame(rows)
    fdf.to_csv(OUT_DIR / "full_blind_oos26_d15.csv", index=False)

    diff_df = export_diff_trades(base_records, comp_map, px, i1_cut)
    diff_df.to_csv(OUT_DIR / "w2_a_diff_trades.csv", index=False)

    cols_s = ["Spec", "nDays", "FillPct", "IS_dAll30", "VL_dAll30", "O26_dAll30", "EW_26_30", "EW_FU30", "EW_FU80", "EW_FU120", "2S_FU30", "1S_FU30", "1S_Ex3", "1S_26_30", "P5_Med", "Beat_L51%"]
    print(f"=== BLIND 2026 OOS & FULL D15 (N={len(fdf)}, elapsed={time.time()-t0:.1f}s) ===")
    print(fdf[cols_s].to_string(index=False))


if __name__ == "__main__":
    main()
