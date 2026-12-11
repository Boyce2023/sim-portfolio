#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_part_b_isval.py — Part B Multi-Stock Concurrent Watchlist 5m Selection (STRICTLY IS+VAL <= 2025-12-31)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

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


def make_part_b_selectors(
    bars_dict: dict[tuple[str, str], dict[str, np.ndarray]], px: dict[str, Any]
) -> list[tuple[str, Callable[[int, list[dict[str, Any]]], dict[str, Any] | None]]]:
    """Build causal multi-candidate selectors; single-candidate days keep 09:25 Rank #1."""
    idx935 = lib.HHMM_TO_IDX[935]
    idx1000 = lib.HHMM_TO_IDX[1000]
    idx1040 = lib.HHMM_TO_IDX[1040]
    idx1345 = lib.HHMM_TO_IDX[1345]

    def _base_pick(c: dict[str, Any]) -> dict[str, Any]:
        d = dict(c)
        d["p_fill_qfq"] = float(px["ao"][int(c["ent_ti"]), int(c["j"])])
        return d

    def _sel_base(et: int, cands: list[dict[str, Any]]) -> dict[str, Any] | None:
        return _base_pick(cands[0])

    def _m1_first(K: int, max_idx: int, mode: str, fb_r1: bool) -> Callable[[int, list[dict[str, Any]]], dict[str, Any] | None]:
        def _fn(et: int, cands: list[dict[str, Any]]) -> dict[str, Any] | None:
            if len(cands) == 1:
                return _base_pick(cands[0])
            sub = cands[:K]
            # Precompute bar refs
            b_list = [bars_dict.get((c["ent_date"], c["code6"])) for c in sub]
            if all(b is None for b in b_list):
                return _base_pick(cands[0])
            start_t = 1 if mode == "RECLAIM" else 0
            for t in range(start_t, max_idx + 1):
                for c, bar in zip(sub, b_list):  # strictly in L5.1 rank order (tier, score, tie)
                    if bar is None:
                        continue
                    op_day = float(bar["open"][0])
                    cl, vw = float(bar["close"][t]), float(bar["vwap"][t])
                    ret_t = cl / float(c["raw_pre_close"]) - 1.0
                    if mode == "VWAP_VOL":
                        if t == 0:
                            trig = (cl >= op_day) and (cl > vw)
                        else:
                            ma_v = float(np.mean(bar["volume"][:t]))
                            trig = (cl > vw) and (cl > op_day) and (float(bar["volume"][t]) > 1.2 * ma_v)
                    elif mode == "W2S_FIRST":
                        trig = (cl >= op_day if t == 0 else cl > op_day) and (cl > vw) and (ret_t > 0.0)
                    elif mode == "RECLAIM":
                        had_dip = bool(np.min(bar["low"][:t]) <= op_day or np.any(bar["close"][:t] < bar["vwap"][:t]))
                        prev_hi = float(np.max(bar["high"][:t]))
                        trig = had_dip and (cl > vw) and (cl > op_day) and (cl >= prev_hi * 0.995)
                    else:
                        raise ValueError(mode)
                    if trig:
                        ok, _, pq, _ = lib.causal_fill_at_next_bar(bar, t, float(c["limit_up_raw"]), float(c["qr_px"]))
                        if ok:
                            d = dict(c)
                            d["p_fill_qfq"] = pq
                            return d
            if fb_r1:
                b0 = b_list[0]
                if b0 is not None:
                    ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, max_idx, float(sub[0]["limit_up_raw"]), float(sub[0]["qr_px"]))
                    if ok:
                        d = dict(sub[0])
                        d["p_fill_qfq"] = pq
                        return d
            return None
        return _fn

    def _m2_node(K: int, node_idx: int, rank_mode: str, req_vwap: bool, fb_r1: bool) -> Callable[[int, list[dict[str, Any]]], dict[str, Any] | None]:
        def _fn(et: int, cands: list[dict[str, Any]]) -> dict[str, Any] | None:
            if len(cands) == 1:
                return _base_pick(cands[0])
            sub = cands[:K]
            scored: list[tuple[float, int, dict[str, Any], dict[str, np.ndarray]]] = []
            for rank_i, c in enumerate(sub):
                bar = bars_dict.get((c["ent_date"], c["code6"]))
                if bar is None:
                    continue
                op_day = float(bar["open"][0])
                cl, vw = float(bar["close"][node_idx]), float(bar["vwap"][node_idx])
                if req_vwap and not (cl > vw and cl >= op_day):
                    continue
                if rank_mode == "RET_OPEN":
                    val = cl / op_day - 1.0
                elif rank_mode == "RET_PRE":
                    val = cl / float(c["raw_pre_close"]) - 1.0
                elif rank_mode == "VWAP_GAP":
                    val = cl / vw - 1.0
                elif rank_mode == "BLEND":
                    val = (float(c["score"]) - 95.0) / 30.0 + 10.0 * (cl / op_day - 1.0)
                else:
                    raise ValueError(rank_mode)
                scored.append((val, -rank_i, c, bar))
            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            for _, _, c, bar in scored:
                ok, _, pq, _ = lib.causal_fill_at_next_bar(bar, node_idx, float(c["limit_up_raw"]), float(c["qr_px"]))
                if ok:
                    d = dict(c)
                    d["p_fill_qfq"] = pq
                    return d
            if fb_r1:
                b0 = bars_dict.get((sub[0]["ent_date"], sub[0]["code6"]))
                if b0 is not None:
                    ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, node_idx, float(sub[0]["limit_up_raw"]), float(sub[0]["qr_px"]))
                    if ok:
                        d = dict(sub[0])
                        d["p_fill_qfq"] = pq
                        return d
            return None
        return _fn

    def _m3_veto_fallback(K: int, node_idx: int, gap_cond: float | None, alt_req: str, cash_if_none: bool) -> Callable[[int, list[dict[str, Any]]], dict[str, Any] | None]:
        def _fn(et: int, cands: list[dict[str, Any]]) -> dict[str, Any] | None:
            c0 = cands[0]
            if gap_cond is not None and float(c0["gap_pct"]) >= gap_cond:
                return _base_pick(c0)
            b0 = bars_dict.get((c0["ent_date"], c0["code6"]))
            if b0 is None:
                return _base_pick(c0)
            op0, cl0, vw0 = float(b0["open"][0]), float(b0["close"][node_idx]), float(b0["vwap"][node_idx])
            ret0 = cl0 / float(c0["raw_pre_close"]) - 1.0
            r1_fail = (cl0 < op0) and (cl0 < vw0) and (ret0 < -0.01)
            if not r1_fail:
                ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, node_idx, float(c0["limit_up_raw"]), float(c0["qr_px"]))
                if ok:
                    d = dict(c0)
                    d["p_fill_qfq"] = pq
                    return d
            # Rank 1 failed check -> switch to Rank 2..K if confirmed strong
            if len(cands) >= 2:
                for alt in cands[1:K]:
                    ba = bars_dict.get((alt["ent_date"], alt["code6"]))
                    if ba is None:
                        continue
                    opa, cla, vwa = float(ba["open"][0]), float(ba["close"][node_idx]), float(ba["vwap"][node_idx])
                    if alt_req == "STRONG":
                        ok_a = (cla >= opa) and (cla > vwa)
                    elif alt_req == "VWAP":
                        ok_a = cla > vwa
                    elif alt_req == "ANY":
                        ok_a = True
                    else:
                        raise ValueError(alt_req)
                    if ok_a:
                        ok, _, pq, _ = lib.causal_fill_at_next_bar(ba, node_idx, float(alt["limit_up_raw"]), float(alt["qr_px"]))
                        if ok:
                            d = dict(alt)
                            d["p_fill_qfq"] = pq
                            return d
            if not cash_if_none:
                ok, _, pq, _ = lib.causal_fill_at_next_bar(b0, node_idx, float(c0["limit_up_raw"]), float(c0["qr_px"]))
                if ok:
                    d = dict(c0)
                    d["p_fill_qfq"] = pq
                    return d
            return None
        return _fn

    sels: list[tuple[str, Callable[[int, list[dict[str, Any]]], dict[str, Any] | None]]] = [("B0_BASE_0925_R1", _sel_base)]
    # M1_FIRST_CONFIRM
    for K in (3, 5, 999):
        kl = "ALL" if K == 999 else f"T{K}"
        for mode in ("VWAP_VOL", "W2S_FIRST", "RECLAIM"):
            sels.append((f"M1_{kl}_1040_{mode}_SK", _m1_first(K, idx1040, mode, False)))
            sels.append((f"M1_{kl}_1040_{mode}_FB", _m1_first(K, idx1040, mode, True)))
        sels.append((f"M1_{kl}_1345_W2S_SK", _m1_first(K, idx1345, "W2S_FIRST", False)))
        sels.append((f"M1_{kl}_1345_W2S_FB", _m1_first(K, idx1345, "W2S_FIRST", True)))

    # M2_NODE_STRONGEST
    for K in (3, 5, 999):
        kl = "ALL" if K == 999 else f"T{K}"
        for n_nm, n_idx in [("0935", idx935), ("1000", idx1000), ("1040", idx1040), ("1345", idx1345)]:
            sels.append((f"M2_{kl}_{n_nm}_RETOP_VW", _m2_node(K, n_idx, "RET_OPEN", True, False)))
            sels.append((f"M2_{kl}_{n_nm}_RETOP_FB", _m2_node(K, n_idx, "RET_OPEN", True, True)))
            if n_nm in ("0935", "1040"):
                sels.append((f"M2_{kl}_{n_nm}_RETOP_ANY", _m2_node(K, n_idx, "RET_OPEN", False, False)))
                sels.append((f"M2_{kl}_{n_nm}_BLEND_VW", _m2_node(K, n_idx, "BLEND", True, True)))

    # M3_RANK1_VETO_FALLBACK
    for K in (3, 5):
        for n_nm, n_idx in [("0935", idx935), ("1000", idx1000), ("1040", idx1040)]:
            sels.append((f"M3_T{K}_{n_nm}_WAIT_STR_SK", _m3_veto_fallback(K, n_idx, None, "STRONG", True)))
            sels.append((f"M3_T{K}_{n_nm}_WAIT_STR_FB", _m3_veto_fallback(K, n_idx, None, "STRONG", False)))
            if n_nm == "0935":
                sels.append((f"M3_T{K}_{n_nm}_GAP0_STR_SK", _m3_veto_fallback(K, n_idx, 0.0, "STRONG", True)))
                sels.append((f"M3_T{K}_{n_nm}_GAP0_STR_FB", _m3_veto_fallback(K, n_idx, 0.0, "STRONG", False)))
    return sels


def main() -> None:
    t0 = time.time()
    px_dev = ref._get_px(DEV_CUT)
    i1_dev = int(np.searchsorted(px_dev["dates"], DEV_CUT, side="right")) - 1
    with open(OUT_DIR / "_cache/w2a_l51_5m_hub.pkl", "rb") as f:
        hub = pickle.load(f)

    cand = hub["cand_df"]
    cand_dev = cand[(cand["ent_date"] <= DEV_CUT) & (cand["in_sweet"])].copy()
    bars_dict = hub["bars_dict"]

    day_pools: dict[int, list[dict[str, Any]]] = {}
    for _, r in cand_dev.iterrows():
        day_pools.setdefault(int(r["ent_ti"]), []).append(r.to_dict())

    multi_ets = {et for et, cl in day_pools.items() if len([c for c in cl if not c["in_924"]]) >= 2}
    print(f"DEV25 sweet-zone buyable days={len([et for et, cl in day_pools.items() if any(not c['in_924'] for c in cl)])}, multi-cand (>=2) days={len(multi_ets)}")

    sels = make_part_b_selectors(bars_dict, px_dev)
    res_rows = []
    base_records = None
    p5_ref_dev = None
    cb30, cs30 = calc_fee_rates(30.0)

    for s_name, s_fn in sels:
        ev = lib.evaluate_pick_dict(px_dev, day_pools, s_fn, DEV_CUT, p5_ref=p5_ref_dev, excl_924=True)
        ev_fv = lib.evaluate_pick_dict(px_dev, day_pools, s_fn, DEV_CUT, excl_924=False)
        if s_name == "B0_BASE_0925_R1":
            base_records = ev["top1_records"]
            p5_ref_dev = ev["perturb5_raw_mults"]

        pd_is = lib.paired_delta_stats(base_records, ev["top1_records"], px_dev, i1_dev, "2021-01-04", "2023-12-31", excl_924=True)
        pd_vl = lib.paired_delta_stats(base_records, ev["top1_records"], px_dev, i1_dev, "2024-01-01", "2025-12-31", excl_924=True)
        pd_dv = lib.paired_delta_stats(base_records, ev["top1_records"], px_dev, i1_dev, "2021-01-04", "2025-12-31", excl_924=True)

        # Also paired delta on MULTI-CANDIDATE days only!
        b_mc = [r for r in base_records if r["ent_ti"] in multi_ets]
        n_mc = [r for r in ev["top1_records"] if r["ent_ti"] in multi_ets]
        pd_mc = lib.paired_delta_stats(b_mc, n_mc, px_dev, i1_dev, "2021-01-04", "2025-12-31", excl_924=True)

        res_rows.append({
            "Spec": s_name,
            "nTop1": ev["EW"]["n_trades"],
            "nChg": pd_dv[30]["n_changed"],
            "nDiffStk": pd_dv[30]["n_diff_stock"],
            "MC_dAll30": pd_mc[30]["delta_all_mean_pp"], "MC_dChg30": pd_mc[30]["delta_chg_mean_pp"],
            "MC_WR_Chg": pd_mc[30]["chg_win_rate_pct"],
            "IS_dAll30": pd_is[30]["delta_all_mean_pp"], "VL_dAll30": pd_vl[30]["delta_all_mean_pp"],
            "IS_dChg30": pd_is[30]["delta_chg_mean_pp"], "VL_dChg30": pd_vl[30]["delta_chg_mean_pp"],
            "IS_WR_Chg": pd_is[30]["chg_win_rate_pct"], "VL_WR_Chg": pd_vl[30]["chg_win_rate_pct"],
            "DV_dAll120": pd_dv[120]["delta_all_mean_pp"],
            "EW_IS30": ev["EW"][30]["IS"]["mult"], "EW_VL30": ev["EW"][30]["VAL"]["mult"], "EW_VLfull": ev_fv["EW"][30]["VAL"]["mult"],
            "EW_DV30": ev["EW"][30]["FULL"]["mult"], "EW_DV80": ev["EW"][80]["FULL"]["mult"], "EW_DV120": ev["EW"][120]["FULL"]["mult"],
            "2S_DV30": ev["TwoSlot"][30]["FULL"]["mult"], "2S_DV120": ev["TwoSlot"][120]["FULL"]["mult"],
            "1S_DV30": ev["Act_1S"][30]["FULL"]["mult"], "1S_Ex3": ev["Act_1S"][30]["FULL"]["ex3_mult"],
            "P5_Med": ev["MC50_Perturb5"]["FULL"]["Perturb5_Med"], "Beat%": ev["MC50_Perturb5"]["FULL"]["Beat_L48_Pct"],
        })

    df_b = pd.DataFrame(res_rows)
    df_b.to_csv(OUT_DIR / "part_b_isval_grid.csv", index=False)
    cols_p = ["Spec", "nTop1", "nChg", "nDiffStk", "MC_dAll30", "IS_dAll30", "VL_dAll30", "IS_WR_Chg", "VL_WR_Chg", "EW_IS30", "EW_VL30", "EW_DV30", "EW_DV80", "2S_DV30", "1S_DV30", "P5_Med"]
    print(f"=== PART B IS+VAL GRID (N={len(df_b)}, elapsed={time.time()-t0:.1f}s) ===")
    print(df_b[cols_p].to_string(index=False))


if __name__ == "__main__":
    main()
