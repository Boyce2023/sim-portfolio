#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_gate5_authenticity_audit.py — Full S4.5+F061 Gate 5 Forward-Mirror Audit for Authenticity 5Y."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _g5_auth_loader import load_gate5_auth_context
from _g5_hooks_buy import build_buy_cases
from _g5_hooks_exit import load_1to2_exit_panel, make_p4_1to2_exit_hook

from _atomic_common import calc_120bps_daily_nav
from _atomic_joint_engine import assemble_with_hooks
from _t4_eval import eval_1to2_raw_t4
from run_partA_gate5 import _l4_f061_hook
import _fm_daybyday_engine as fe
import _jw_common as jwc
import _jw_eval as jwe
import _t1_patcher_1to2 as pat12


def _dew(tdf: pd.DataFrame, lo: str, hi: str) -> float:
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
    return round(float(sub.groupby("buy_date")["net_ret"].mean().mean() * 100.0), 2) if not sub.empty else 0.0


def _strip_code_blk(base: dict[str, Any], vdf: pd.DataFrame, rk: Any, cal: list[str],
                    is_live: bool, blk_dc: list[tuple[str, str]], lo: str, hi: str) -> float:
    if not blk_dc:
        return np.nan
    rp, bset = base["raw_pit"], set(blk_dc)
    m = pd.Series(list(zip(vdf["buy_date"].astype(str).str[:10], vdf["code6"].astype(str).str.zfill(6)))).isin(bset).to_numpy(bool)
    rs = fe.run_daybyday_forward_mirror(
        base["assets"], vdf[~m], rk, cal, base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"] if is_live else None, apply_u1_zdjk=is_live,
        apply_u6_5ban_amt=is_live, mkt_amt_map=rp["mkt_amt_t"] if is_live else None, ice_3d_map=rp["ice_3d_max"],
    )
    return fe.calc_full_d15_metrics(rs["dr"], rs["dr"], rs["c300"], rs["tdf"], rs["cal"], lo, hi)["nav_80x"]


def eval_case(bundle: dict[str, Any], tag: str, grp: str, hooks: dict[str, Any], rk_wrap: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ctx, b2, b3, rb2, rb3 = bundle["ctx"], bundle["b2"], bundle["b3"], bundle["rb2"], bundle["rb3"]
    base, rp = ctx["base"], ctx["base"]["raw_pit"]
    use_h = {k: v for k, v in hooks.items() if k != "_s12_custom_demote"}
    if "l4" not in use_h:
        use_h.update(_l4_f061_hook())

    demote_keys = hooks.get("_s12_custom_demote")
    orig_12 = pat12._eval_1to2_raw
    orig_cache = base.pop("_s12_eval_cache", None)
    if demote_keys is not None:
        if "s12" not in use_h:
            use_h["s12"] = lambda df_h, p12h, df_tf, p12t: {}
        b_pk0, b_ut0 = orig_12(base["d12"])
        base.setdefault("_s12_eval_cache", {})[()] = (b_pk0, b_ut0)
        pat12._eval_1to2_raw = lambda d12, _dk=demote_keys, **kw: eval_1to2_raw_t4(d12, fresh_first_old_keys=_dk, **kw)
    try:
        v2, v3 = assemble_with_hooks(ctx, use_h)
    finally:
        pat12._eval_1to2_raw = orig_12
        base.pop("_s12_eval_cache", None)
        if orig_cache is not None:
            base["_s12_eval_cache"] = orig_cache

    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    if rk_wrap is not None:
        rk2, rk3 = rk_wrap(rk2), rk_wrap(rk3)
    r2 = fe.run_daybyday_forward_mirror(base["assets"], v2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"])
    r3 = fe.run_daybyday_forward_mirror(base["assets"], v3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"])

    hi_l = str(base["cal_l"][-1])
    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", hi_l)
    m25 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2025-12-31")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", hi_l)
    m2_120, _ = calc_120bps_daily_nav(r2, "2021-11-16", "2024-12-31")
    m3_120, _ = calc_120bps_daily_nav(r3, "2025-02-13", hi_l)
    o26_120, _ = calc_120bps_daily_nav(r3, "2026-01-01", hi_l)

    lk2 = jwe._strip_luck_joint(base["assets"], b2, rb2["tdf"], v2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = jwe._strip_luck_joint(base["assets"], b3, rb3["tdf"], v3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)
    pos2 = [k for k in sorted(lk2["ad_list"], key=lambda x: lk2["v_keys"][x][1], reverse=True) if lk2["v_keys"][k][1] > 0]
    pos3 = [k for k in sorted(lk3["ad_list"], key=lambda x: lk3["v_keys"][x][1], reverse=True) if lk3["v_keys"][k][1] > 0]
    m2_stc = _strip_code_blk(base, v2, rk2, base["cal_h"], False, [(k[0], k[2]) for k in lk2["cascs"]], "2021-11-16", "2024-12-31") if lk2["cascs"] else m2["nav_80x"]
    m2_st1 = _strip_code_blk(base, v2, rk2, base["cal_h"], False, [(k[0], k[2]) for k in pos2[:1]], "2021-11-16", "2024-12-31") if pos2 else m2["nav_80x"]
    m3_stc = _strip_code_blk(base, v3, rk3, base["cal_l"], True, [(k[0], k[2]) for k in lk3["cascs"]], "2025-02-13", hi_l) if lk3["cascs"] else m3["nav_80x"]
    m3_st1 = _strip_code_blk(base, v3, rk3, base["cal_l"], True, [(k[0], k[2]) for k in pos3[:1]], "2025-02-13", hi_l) if pos3 else m3["nav_80x"]
    c26 = [(k[0], k[2]) for k in lk3["cascs"] if k[0] >= "2026-01-01"]
    o26_stc = _strip_code_blk(base, v3, rk3, base["cal_l"], True, c26, "2026-01-01", hi_l) if c26 else m26["nav_80x"]

    # Also detect same-key exit return diffs (crucial for P4 exit adaptation!)
    exit_chg_2, exit_chg_3, diffs = 0, 0, []
    for ep, lk in [("M2", lk2), ("M3", lk3)]:
        for k in lk["dr_list"]:
            diffs.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["b_keys"][k][0], "ret80%": round(lk["b_keys"][k][1] * 100, 2), "delta_pp": np.nan})
        for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
            for k in lst:
                diffs.append({"tag": tag, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100, 2), "delta_pp": np.nan})
        for k in sorted(set(lk["b_keys"]) & set(lk["v_keys"])):
            dr_pp = (lk["v_keys"][k][1] - lk["b_keys"][k][1]) * 100.0
            if abs(dr_pp) > 0.05:
                if ep == "M2":
                    exit_chg_2 += 1
                else:
                    exit_chg_3 += 1
                diffs.append({"tag": tag, "epoch": ep, "kind": "EXIT_CHG", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100, 2), "delta_pp": round(dr_pp, 2)})

    row = {
        "group": grp, "tag": tag,
        "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_plr": m2["plr"], "m2_dew%": _dew(r2["tdf"], "2021-11-16", "2024-12-31"),
        "m2_80x": m2["nav_80x"], "m2_120x": m2_120, "m2_ex300x": m2["geo_ex300_x"], "m2_mdd%": m2["mdd%"],
        "m2_stCasc": m2_stc, "m2_stTop1": m2_st1, "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m2_casc": lk2["casc_n"], "m2_exChg": exit_chg_2,
        "y25_80x": m25["nav_80x"], "y25_wr%": m25["wr%"], "y25_plr": m25["plr"],
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_plr": m3["plr"], "m3_dew%": _dew(r3["tdf"], "2025-02-13", hi_l),
        "m3_80x": m3["nav_80x"], "m3_120x": m3_120, "m3_ex300x": m3["geo_ex300_x"], "m3_mdd%": m3["mdd%"],
        "m3_stCasc": m3_stc, "m3_stTop1": m3_st1, "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_casc": lk3["casc_n"], "m3_exChg": exit_chg_3,
        "oos26_n": m26["n"], "oos26_wr%": m26["wr%"], "oos26_plr": m26["plr"], "oos26_dew%": _dew(r3["tdf"], "2026-01-01", hi_l),
        "oos26_80x": m26["nav_80x"], "oos26_120x": o26_120, "oos26_ex300x": m26["geo_ex300_x"], "oos26_mdd%": m26["mdd%"], "oos26_stCasc": o26_stc,
    }
    return row, diffs


def main() -> None:
    t0 = time.time()
    bundle = load_gate5_auth_context()
    auth_map = bundle["auth_map"]
    sfc_panel = load_1to2_exit_panel(bundle["b2"], bundle["b3"])
    cases = build_buy_cases(bundle["ctx"], auth_map)

    # Append P4 exact-entry conditional exit cases + controls
    c_ge020 = lambda a: (a is not None) and np.isfinite(a.tape_corr_60d) and (float(a.tape_corr_60d) >= 0.20)
    c_lt020 = lambda a: (a is None) or (not np.isfinite(a.tape_corr_60d)) or (float(a.tape_corr_60d) < 0.20)
    c_rk10 = lambda a: (a is not None) and (a.target_kpl_corr_rank_60d is not None) and (1 <= int(a.target_kpl_corr_rank_60d) <= 10)
    cases += [
        ("P4a_1to2_c60ge020_FirstYinMA5", "P4_CondExit", make_p4_1to2_exit_hook(sfc_panel, auth_map, c_ge020, "first_yin_ma5", True), None),
        ("P4b_1to2_c60ge020_TrueYang5", "P4_CondExit", make_p4_1to2_exit_hook(sfc_panel, auth_map, c_ge020, "true_yang_cap5", True), None),
        ("P4c_1to2_rk10_FirstYinMA5", "P4_CondExit", make_p4_1to2_exit_hook(sfc_panel, auth_map, c_rk10, "first_yin_ma5", True), None),
        ("P4d_CTRL_c60ge020_ZTRideClose", "P4_CondExit", make_p4_1to2_exit_hook(sfc_panel, auth_map, c_ge020, "zt_ride_ctrl", True), None),
        ("P4e_PLACEBO_c60lt020_FirstYinMA5", "P4_CondExit", make_p4_1to2_exit_hook(sfc_panel, auth_map, c_lt020, "first_yin_ma5", True), None),
        ("P4f_CTRL_ALL_1to2_FirstYinMA5", "P4_CondExit", make_p4_1to2_exit_hook(sfc_panel, auth_map, lambda a: True, "first_yin_ma5", True), None),
    ]

    rows, all_diffs = [], []
    for tag, grp, hooks, rk_w in cases:
        row, dfs = eval_case(bundle, tag, grp, hooks, rk_w)
        rows.append(row)
        all_diffs.extend(dfs)
        print(
            f"[{tag:34s}] M2={row['m2_80x']:9.1f}(stC {row['m2_stCasc']:9.1f}|mdd {row['m2_mdd%']:6.2f}|-{row['m2_drop']}/+{row['m2_add']}/e{row['m2_exChg']}) "
            f"M3={row['m3_80x']:10.1f}(stC {row['m3_stCasc']:10.1f}|mdd {row['m3_mdd%']:6.2f}|-{row['m3_drop']}/+{row['m3_add']}/e{row['m3_exChg']}) "
            f"26={row['oos26_80x']:6.1f}(stC {row['oos26_stCasc']:6.1f})",
            flush=True,
        )

    pd.DataFrame(rows).to_csv(HERE / "gate5_authenticity_results.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(HERE / "gate5_authenticity_trade_diffs.csv", index=False)
    print(f"[Gate5 DONE in {time.time()-t0:.1f}s] cases={len(rows)} diffs={len(all_diffs)}", flush=True)


if __name__ == "__main__":
    main()
