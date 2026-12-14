#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_l4_yield_fixed.py — Test L4 > 1to2 WITHOUT breaking KeepZT yield to 3to4/high/2to3/4to5."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _rp_common as rpc  # noqa: E402
import _rp_eval_fast as rpe  # noqa: E402


def make_clean_l4_vs_1to2_rk(amt_t1_by_dt: dict[str, float], lo_t: float, hi_t: float, swap_l1_l2: bool = False, strict_noph: bool = False):
    """L4 keeps grp=13.0 for yielding to <=4.5, only beats s_1to2 (4.8 vs 5.0) inside [lo_t, hi_t)."""
    def _rk(r: dict, dt: str = "", m=None) -> tuple:
        bd = str(dt or r["buy_date"])[:10]
        amt = amt_t1_by_dt.get(bd, float("nan"))
        in_rng = (amt == amt) and (lo_t <= amt < hi_t)
        sid = str(r["sid"])
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", sid))
        tie_last = -float(r.get("tie_amt_bps", 0.0) or 0.0)
        is_w = 1 if bool(r.get("is_wide", False)) else 0
        sp = {"s_20cm_l4_v11": 1.0, "s_20cm_l2_inst": 3.0 if swap_l1_l2 else 2.0, "s_20cm_l1_lowopen": 2.0 if swap_l1_l2 else 3.0}
        if in_rng and sid == "s_20cm_l4_v11":
            if str(r.get("buy_date", ""))[:10] != bd:
                return (is_w, 13.0, 0, 1.0, -sc, bh, tie_last)
            return (is_w, 0.0, 0, 4.8, -sc, bh, tie_last)
        p_val = float(rpc.S45_PRIO_DEFAULT[sid])
        grp = 0.0 if p_val < 10.0 else p_val
        if sid in rpc.jwc.RANGLU_SIDS:
            return (is_w, grp, 0, sp[sid], -sc, bh, tie_last)
        if sid in ("s_4to5", "s_fangong"):
            return (is_w, grp, 0, p_val, -sc, bh, tie_last)
        ph = 0 if ((in_rng and strict_noph) or bh == 925 or tier in rpc.jwc.T1_S_TIERS) else 1
        return (is_w, grp, ph, p_val, -sc, bh, tie_last)
    return _rk


def main() -> None:
    t0 = time.time()
    st, cache = rpe.load_fast_state()
    base = st["ctx"]["base"]
    mkt_amt_t, prev_all = base["raw_pit"]["mkt_amt_t"], base["prev_all"]
    all_dts = sorted(set(base["cal_h"]) | set(base["cal_l"]))
    amt_t1_by_dt = {d: float(mkt_amt_t.get(prev_all.get(d, ""), float("nan"))) for d in all_dts}

    rows = []
    diffs_all = {}
    for bname in ("00_BASE", "BND2_TIERED_HYBRID"):
        v2, v3 = cache["pools"][bname]["v2"], cache["pools"][bname]["v3"]
        rk_def = rpe.make_regime_rank_fn(amt_t1_by_dt, rpc.S45_PRIO_DEFAULT, rpc.S45_SUB_DEFAULT, [], True)
        ref_r2 = rpc.fe.run_daybyday_forward_mirror(base["assets"], v2, rk_def, base["cal_h"], prev_all, base["raw_pit"]["hs300_map"], "080", ice_3d_map=base["raw_pit"]["ice_3d_max"])
        ref_r3 = rpc.fe.run_daybyday_forward_mirror(base["assets"], v3, rk_def, base["cal_l"], prev_all, base["raw_pit"]["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=mkt_amt_t, ice_3d_map=base["raw_pit"]["ice_3d_max"])
        for tg, lo, hi, sw20, snp in [
            ("DEF", 0.0, 0.0, False, False),
            ("L4gtS12_All_KeepYield", -1e9, 1e9, False, False),
            ("L4gtS12_All_StrictNoPh", -1e9, 1e9, False, True),
            ("L4gtS12_lt13T_KeepYield", -1e9, 1.3, False, False),
            ("L4gtS12_lt13T_StrictNoPh", -1e9, 1.3, False, True),
            ("L4gtS12_lt12T_StrictNoPh", -1e9, 1.2, False, True),
            ("L4gtS12_lt14T_StrictNoPh", -1e9, 1.4, False, True),
            ("L4gtS12_ge13T_StrictNoPh", 1.3, 1e9, False, True),
            ("L4gtS12_ge20T_StrictNoPh", 2.0, 1e9, False, True),
            ("L4gtS12_lt13T_Plus_L4L1L2", -1e9, 1.3, True, True),
        ]:
            rk = rk_def if tg == "DEF" else make_clean_l4_vs_1to2_rk(amt_t1_by_dt, lo, hi, sw20, snp)
            res = rpe.eval_rank_variant(st, v2, v3, ref_r2, ref_r3, tg, rk, rk)
            w, i25 = res["w8"], res["is21_25"]
            rows.append({
                "bundle": bname, "tag": tg,
                "IS_n": i25["n"], "IS_wr": i25["wr%"], "IS_ex1": i25["exTop1_dew%"], "IS_80x": i25["nav_80x"],
                "P3_wr": w["P3_2026_OOS"]["wr%"], "P3_ex1": w["P3_2026_OOS"]["exTop1_dew%"], "P3_80x": w["P3_2026_OOS"]["nav_80x"], "P3_stC": res["stCasc_80x"]["P3_2026_OOS"],
                "M3_wr": w["M3_Live2Y"]["wr%"], "M3_ex1": w["M3_Live2Y"]["exTop1_dew%"], "M3_med": w["M3_Live2Y"]["median%"],
                "M3_80x": w["M3_Live2Y"]["nav_80x"], "M3_120x": w["M3_Live2Y"]["nav_120x"], "M3_stC": res["stCasc_80x"]["M3_Live2Y"], "M3_st1m": res["stTop1_marg_80x"]["M3"],
                "Y3_80x": w["Y3_24_26"]["nav_80x"], "Y3_stC": res["stCasc_80x"]["Y3_24_26"],
                "swM2": res["swap_n"]["M2"], "swM3": res["swap_n"]["M3"], "cM2": res["casc_n"]["M2"], "cM3": res["casc_n"]["M3"],
            })
            if tg in ("L4gtS12_All_StrictNoPh", "L4gtS12_lt13T_StrictNoPh", "L4gtS12_lt13T_KeepYield"):
                dl = []
                for ep, lk in [("M2", res["lk2"]), ("M3", res["lk3"])]:
                    for k in lk["dr_list"]: dl.append(f"{ep} DROP {k[0]} {k[1]} {k[2]} {lk['b_keys'][k][0]} {lk['b_keys'][k][1]*100:+.2f}% (amt={amt_t1_by_dt.get(k[0],0):.2f}T)")
                    for kd, lst in [("SWAP", lk["swaps"]), ("CASC", lk["cascs"]), ("UNLK", lk["unlocks"])]:
                        for k in lst: dl.append(f"{ep} {kd} {k[0]} {k[1]} {k[2]} {lk['v_keys'][k][0]} {lk['v_keys'][k][1]*100:+.2f}% (amt={amt_t1_by_dt.get(k[0],0):.2f}T)")
                diffs_all[f"{bname}__{tg}"] = dl
    df = pd.DataFrame(rows)
    df.to_csv(rpc.OUT_DIR / "step2b_l4_yield_fixed.csv", index=False)
    (rpc.OUT_DIR / "step2b_l4_diffs.json").write_text(json.dumps(diffs_all, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STEP2B DONE in {time.time()-t0:.1f}s]")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
