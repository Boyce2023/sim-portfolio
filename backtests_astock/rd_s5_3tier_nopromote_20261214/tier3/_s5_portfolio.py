#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_s5_portfolio.py — Full-portfolio S4.5+F061 REORDER vs NO_PROMOTE evaluator with stripCasc & stripTop1."""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Any
import numpy as np
import pandas as pd

from _s5_common import (
    ERA_G5, LINE23, OLD_T3, STRAT_TO_SID, ec, fe, keep_rk1_pool, stitch_y3,
)
from _s5_metrics import apply_3tier_switch, eval_all_8_windows, eval_marginal_universality
from _s5_single import _get_1to2_thr_map
from _s5_specs import _eval_rule_vec

from _atomic_joint_engine import assemble_with_hooks  # noqa: E402
from run_partA_gate5 import _l4_f061_hook  # noqa: E402
from step2_line2_injection import _l1_mod, _l2_mod, _s12_mod, _s23_mod, _s34_mod, _s45_mod, _sh_mod  # noqa: E402
import _jw_eval as jwe  # noqa: E402


def prepare_portfolio_state(st: dict[str, Any]) -> dict[str, Any]:
    """Attach locked Rank #1 baseline pools (b2_rk1, b3_rk1) & 1to2 thr_map to state."""
    if "b2_rk1" not in st:
        st["b2_rk1"] = keep_rk1_pool(st["b2"], st["rk2"])
        st["b3_rk1"] = keep_rk1_pool(st["b3"], st["rk3"])
        st["thr_1to2"] = _get_1to2_thr_map(st["ctx"]["base"])
    return st


def _apply_exit_override_df(
    df: pd.DataFrame, ov_map: dict[tuple[str, str, str], dict[str, Any]],
    sfc_map: dict[str, dict[str, Any]], mkt_amt_t: dict[str, float],
    prev_all: dict[str, str], track: str,
) -> pd.DataFrame:
    import _relay_mtm_lib as rmtm
    d = df.copy()
    if d.empty:
        return d
    dts_b = d["buy_date"].astype(str).str[:10].to_numpy(dtype="<U10")
    amt_t1 = np.array([mkt_amt_t.get(prev_all.get(x, ""), np.nan) for x in dts_b], dtype=float)
    _, km_act = apply_3tier_switch(np.zeros(len(d)), np.zeros(len(d), dtype=bool), dts_b, amt_t1, track)
    is_act = ~km_act if km_act is not None else np.ones(len(d), dtype=bool)
    for idx in range(len(d)):
        if not is_act[idx] or bool(d.at[idx, "is_untrig"] if pd.notna(d.at[idx, "is_untrig"]) else False):
            continue
        key = (str(d.at[idx, "sid"]), dts_b[idx], str(d.at[idx, "code6"]).zfill(6))
        ov = ov_map.get(key)
        if ov is None:
            continue
        dc = sfc_map.get(key[2])
        if dc is None or key[1] not in dc["d2i"] or ov["exit_date"] not in dc["d2i"]:
            continue
        nr, mp = rmtm.recompute_exit_mtm(
            dc, key[1], d.at[idx, "mtm_pairs_json"],
            str(ov["exit_date"])[:10], int(ov["exit_hhmm"]), float(ov["exit_px_raw"]), fee_rt=0.0080,
        )
        d.at[idx, "exit_date"] = str(ov["exit_date"])[:10]
        d.at[idx, "exit_hhmm"] = int(ov["exit_hhmm"])
        d.at[idx, "net_ret"] = float(nr)
        d.at[idx, "mtm_pairs_json"] = mp
    return d


def _build_reorder_hooks(
    specs: list[dict[str, Any]], hub: Any, mkt_amt_t: dict[str, float], prev_all: dict[str, str],
    track: str, tox_lu: dict[str, list[str]], ov_maps: dict[str, dict], sfc_map: dict[str, dict],
) -> dict[str, Any]:
    by_leg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exit_specs: list[dict[str, Any]] = []
    for sp in specs:
        if sp["mode"] == "EXIT_OVERRIDE":
            exit_specs.append(sp)
        else:
            by_leg[sp["strategy"]].append(sp)

    def _mk_fns(leg_specs: list[dict[str, Any]]):
        def _eval(psub: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
            dts_b = psub["buy_date"].astype(str).str[:10].to_numpy(dtype="<U10")
            dts_s = psub["sig_date"].astype(str).str[:10].to_numpy(dtype="<U10")
            c6s = psub["code6"].astype(str).str.zfill(6).to_numpy()
            amt_t1 = np.array([mkt_amt_t.get(prev_all.get(d, ""), np.nan) for d in dts_b], dtype=float)
            tot_d = np.zeros(len(psub), dtype=float)
            km_all = np.ones(len(psub), dtype=bool)
            for sp in leg_specs:
                dr, kmr = _eval_rule_vec(sp, hub, dts_b, dts_s, c6s, tox_lu=tox_lu)
                d_tr, km_tr = apply_3tier_switch(dr, kmr, dts_b, amt_t1, sp.get("track", track))
                tot_d += d_tr
                if km_tr is not None:
                    km_all &= km_tr
            return tot_d, km_all
        return (lambda p: _eval(p)[0]), (lambda p: _eval(p)[1])

    hooks: dict[str, Any] = {}
    if by_leg["1to2"]:
        d, m = _mk_fns(by_leg["1to2"]); hooks.update(_s12_mod(d, m))
    if by_leg["2to3"]:
        d, m = _mk_fns(by_leg["2to3"]); hooks.update(_s23_mod(d, m))
    if by_leg["3to4_S45"]:
        d, m = _mk_fns(by_leg["3to4_S45"]); hooks.update(_s34_mod(d, m))
    if by_leg["4to5_S45"]:
        d, m = _mk_fns(by_leg["4to5_S45"]); hooks.update(_s45_mod(d, m))
    if by_leg["s_high_S45"]:
        d, m = _mk_fns(by_leg["s_high_S45"]); hooks.update(_sh_mod(d, m))
    if by_leg["L4_F061_S45"]:
        d, m = _mk_fns(by_leg["L4_F061_S45"]); hooks.update(_l4_f061_hook(delta_fn=d, mask_fn=m))
    else:
        hooks.update(_l4_f061_hook())
    if by_leg["L2_C2"]:
        d, m = _mk_fns(by_leg["L2_C2"]); hooks.update(_l2_mod(d, m))
    if by_leg["L1"]:
        d, m = _mk_fns(by_leg["L1"]); hooks.update(_l1_mod(d, m))
    if exit_specs:
        def _post(v2: pd.DataFrame, v3: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            for sp in exit_specs:
                ov = ov_maps[sp["col"]]
                sp_trk = sp.get("track", track)
                v2 = _apply_exit_override_df(v2, ov, sfc_map, mkt_amt_t, prev_all, sp_trk)
                v3 = _apply_exit_override_df(v3, ov, sfc_map, mkt_amt_t, prev_all, sp_trk)
            return v2, v3
        hooks["post_pool"] = _post
    return hooks


def _filter_nopromote_pool(
    df: pd.DataFrame, specs: list[dict[str, Any]], hub: Any, mkt_amt_t: dict[str, float],
    prev_all: dict[str, str], thr_1to2: dict[tuple[str, str], float],
    track: str, tox_lu: dict[str, list[str]], ov_maps: dict[str, dict], sfc_map: dict[str, dict],
) -> pd.DataFrame:
    d = df.copy().reset_index(drop=True)
    by_sid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    exit_specs: list[dict[str, Any]] = []
    for sp in specs:
        if sp["mode"] == "EXIT_OVERRIDE":
            exit_specs.append(sp)
        else:
            by_sid[STRAT_TO_SID[sp["strategy"]]].append(sp)

    keep = np.ones(len(d), dtype=bool)
    for sid, leg_specs in by_sid.items():
        idx = np.flatnonzero(d["sid"].to_numpy() == sid)
        if len(idx) == 0:
            continue
        sub = d.iloc[idx]
        dts_b = sub["buy_date"].astype(str).str[:10].to_numpy(dtype="<U10")
        dts_s = sub["sig_date"].astype(str).str[:10].to_numpy(dtype="<U10")
        c6s = sub["code6"].astype(str).str.zfill(6).to_numpy()
        amt_t1 = np.array([mkt_amt_t.get(prev_all.get(x, ""), np.nan) for x in dts_b], dtype=float)

        tot_d = np.zeros(len(idx), dtype=float)
        km_all = np.ones(len(idx), dtype=bool)
        for sp in leg_specs:
            dr, kmr = _eval_rule_vec(sp, hub, dts_b, dts_s, c6s, tox_lu=tox_lu)
            d_tr, km_tr = apply_3tier_switch(dr, kmr, dts_b, amt_t1, sp.get("track", track))
            tot_d += d_tr
            if km_tr is not None:
                km_all &= km_tr

        sc0 = sub["score"].to_numpy(float)
        sc_new = sc0 + tot_d
        pass_sc = np.ones(len(idx), dtype=bool)
        if sid == "s_1to2":
            for j, (bd, c6, s0, sn) in enumerate(zip(dts_b, c6s, sc0, sc_new)):
                thr = thr_1to2.get((bd, c6), 304.8)
                if s0 >= 304.8 and sn < thr:
                    pass_sc[j] = False
                elif 295.0 <= s0 < 304.8 and sn < 295.0:
                    pass_sc[j] = False
        else:
            thr = 114.0 if sid == "s_4to5" else (90.0 if sid in ("s_2to3", "s_3to4") else (88.0 if sid == "s_high" else 70.0))
            pass_sc = sc_new >= thr

        surv = km_all & pass_sc
        keep[idx] = surv
        for j, ri in enumerate(idx):
            if surv[j]:
                sn = float(sc_new[j])
                d.at[ri, "score"] = sn
                if sid == "s_3to4":
                    d.at[ri, "tier"] = "3to4_S(>=102)" if sn >= 102.0 else "3to4_A(90-101)"
                elif sid == "s_high":
                    d.at[ri, "tier"] = "high_S(>=96)" if sn >= 96.0 else "high_A(88-95)"

    d_out = d.loc[keep].copy().reset_index(drop=True)
    for sp in exit_specs:
        d_out = _apply_exit_override_df(d_out, ov_maps[sp["col"]], sfc_map, mkt_amt_t, prev_all, sp.get("track", track))
    return d_out


def eval_portfolio_variant(
    st: dict[str, Any], hub: Any, tag: str, specs: list[dict[str, Any]],
    track: str, mode: str, tox_lu: dict[str, list[str]],
    ov_maps: dict[str, dict], sfc_map: dict[str, dict],
) -> dict[str, Any]:
    """Run full S4.5+F061 Gate 5 evaluation under mode in ('REORDER', 'NO_PROMOTE')."""
    st = prepare_portfolio_state(st)
    base = st["ctx"]["base"]
    rp = base["raw_pit"]
    mkt_amt_t, prev_all = rp["mkt_amt_t"], base["prev_all"]

    if mode == "NO_PROMOTE":
        v2 = _filter_nopromote_pool(st["b2_rk1"], specs, hub, mkt_amt_t, prev_all, st["thr_1to2"], track, tox_lu, ov_maps, sfc_map)
        v3 = _filter_nopromote_pool(st["b3_rk1"], specs, hub, mkt_amt_t, prev_all, st["thr_1to2"], track, tox_lu, ov_maps, sfc_map)
    elif mode == "REORDER":
        hooks = _build_reorder_hooks(specs, hub, mkt_amt_t, prev_all, track, tox_lu, ov_maps, sfc_map)
        v2, v3 = assemble_with_hooks(st["ctx"], hooks)
    else:
        raise ValueError(mode)

    r2 = fe.run_daybyday_forward_mirror(
        base["assets"], v2, st["rk2"], base["cal_h"], prev_all, rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"],
    )
    r3 = fe.run_daybyday_forward_mirror(
        base["assets"], v3, st["rk3"], base["cal_l"], prev_all, rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"],
    )
    w8 = eval_all_8_windows(st, r2, r3)

    lk2 = jwe._strip_luck_joint(
        base["assets"], st["b2"], st["rb2"]["tdf"], v2, r2["tdf"], st["rk2"], base["cal_h"],
        prev_all, rp["hs300_map"], base["zdjk_fn"], False, False, mkt_amt_t, rp["ice_3d_max"], False,
    )
    lk3 = jwe._strip_luck_joint(
        base["assets"], st["b3"], st["rb3"]["tdf"], v3, r3["tdf"], st["rk3"], base["cal_l"],
        prev_all, rp["hs300_map"], base["zdjk_fn"], True, True, mkt_amt_t, rp["ice_3d_max"], True,
    )

    # Exact stripCasc across P1a, P1b, Y3, P2, P3, P4, M2, M3
    def _run_blk(vdf, rk, cal, az, u6, blk):
        if not blk:
            return None
        bset = set(blk)
        m = pd.Series(list(zip(vdf["buy_date"].astype(str).str[:10], vdf["code6"].astype(str).str.zfill(6)))).isin(bset).to_numpy(bool)
        return fe.run_daybyday_forward_mirror(
            base["assets"], vdf[~m], rk, cal, prev_all, rp["hs300_map"], "080",
            zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=az, apply_u6_5ban_amt=u6,
            mkt_amt_map=mkt_amt_t, ice_3d_map=rp["ice_3d_max"],
        )

    c2_blk = [(str(k[0])[:10], str(k[2]).zfill(6)) for k in lk2["cascs"]]
    c3_blk = [(str(k[0])[:10], str(k[2]).zfill(6)) for k in lk3["cascs"]]
    rc2 = _run_blk(v2, st["rk2"], base["cal_h"], False, False, c2_blk) or r2
    rc3 = _run_blk(v3, st["rk3"], base["cal_l"], True, True, c3_blk) or r3
    w8_sc = eval_all_8_windows(st, rc2, rc3)

    # Marginal drop/add & loss_ratio on key windows
    ry3_b = stitch_y3(st["rb2"], st["rb3"])
    ry3_v = stitch_y3(r2, r3)
    hi_l = st["hi_l"]
    marg: dict[str, Any] = {}
    for wkey, btdf, vtdf, lo, hi in [
        ("P1a", st["rb2"]["tdf"], r2["tdf"], "2021-11-16", "2024-09-23"),
        ("P1b", st["rb2"]["tdf"], r2["tdf"], "2024-09-24", "2024-12-31"),
        ("Y3", ry3_b["tdf"], ry3_v["tdf"], "2024-01-01", hi_l),
        ("P2", st["rb3"]["tdf"], r3["tdf"], "2025-02-13", "2025-12-31"),
        ("P3", st["rb3"]["tdf"], r3["tdf"], "2026-01-01", hi_l),
        ("P4", st["rb3"]["tdf"], r3["tdf"], "2026-07-01", hi_l),
        ("M2", st["rb2"]["tdf"], r2["tdf"], "2021-11-16", "2024-12-31"),
        ("M3", st["rb3"]["tdf"], r3["tdf"], "2025-02-13", hi_l),
    ]:
        marg[wkey] = eval_marginal_universality(btdf, vtdf, lo, hi)

    # Gate 5 stripTop1_marg across P1a, P1b, M2, Y3, P2, P3, P4, M3
    st1_marg: dict[str, float] = {}
    for wk, lk, r_ep, vdf, rk, cal, az, u6, lo, hi in [
        ("P1a", lk2, r2, v2, st["rk2"], base["cal_h"], False, False, "2021-11-16", "2024-09-23"),
        ("P1b", lk2, r2, v2, st["rk2"], base["cal_h"], False, False, "2024-09-24", "2024-12-31"),
        ("M2", lk2, r2, v2, st["rk2"], base["cal_h"], False, False, "2021-11-16", "2024-12-31"),
        ("M3", lk3, r3, v3, st["rk3"], base["cal_l"], True, True, "2025-02-13", hi_l),
        ("P2", lk3, r3, v3, st["rk3"], base["cal_l"], True, True, "2025-02-13", "2025-12-31"),
        ("P3", lk3, r3, v3, st["rk3"], base["cal_l"], True, True, "2026-01-01", hi_l),
        ("P4", lk3, r3, v3, st["rk3"], base["cal_l"], True, True, "2026-07-01", hi_l),
    ]:
        base_n = float(fe.calc_full_d15_metrics(r_ep["dr"], r_ep["dr"], r_ep["c300"], r_ep["tdf"], r_ep["cal"], lo, hi)["nav_80x"])
        adds = [k for k in lk["ad_list"] if lo <= str(k[0])[:10] <= hi and lk["v_keys"][k][1] > 0]
        drops = [k for k in lk["dr_list"] if lo <= str(k[0])[:10] <= hi and lk["b_keys"][k][1] < 0]
        cvals = [base_n]
        if adds:
            best_a = max(adds, key=lambda x: lk["v_keys"][x][1])
            ra = _run_blk(vdf, rk, cal, az, u6, [(str(best_a[0])[:10], str(best_a[2]).zfill(6))])
            if ra is not None:
                cvals.append(float(fe.calc_full_d15_metrics(ra["dr"], ra["dr"], ra["c300"], ra["tdf"], ra["cal"], lo, hi)["nav_80x"]))
        if drops:
            worst_d = min(drops, key=lambda x: lk["b_keys"][x][1])
            cvals.append(round(base_n * (1.0 + float(lk["b_keys"][worst_d][1])), 2))
        st1_marg[wk] = round(min(cvals), 2)

    # Compute stitched Y3 stTop1_marg_80x
    y3_base_n = float(w8["Y3_24_26"]["nav_80x"])
    y3_cvals = [y3_base_n]
    y3_adds = [("M2", k, lk2["v_keys"][k][1]) for k in lk2["ad_list"] if "2024-01-01" <= str(k[0])[:10] <= hi_l and lk2["v_keys"][k][1] > 0]
    y3_adds += [("M3", k, lk3["v_keys"][k][1]) for k in lk3["ad_list"] if "2024-01-01" <= str(k[0])[:10] <= hi_l and lk3["v_keys"][k][1] > 0]
    if y3_adds:
        ep_a, best_y3a, _ = max(y3_adds, key=lambda x: x[2])
        blk_k = [(str(best_y3a[0])[:10], str(best_y3a[2]).zfill(6))]
        r2_tmp = (_run_blk(v2, st["rk2"], base["cal_h"], False, False, blk_k) or r2) if ep_a == "M2" else r2
        r3_tmp = (_run_blk(v3, st["rk3"], base["cal_l"], True, True, blk_k) or r3) if ep_a == "M3" else r3
        ry3_tmp = stitch_y3(r2_tmp, r3_tmp)
        y3_cvals.append(float(fe.calc_full_d15_metrics(ry3_tmp["dr"], ry3_tmp["dr"], ry3_tmp["c300"], ry3_tmp["tdf"], ry3_tmp["cal"], "2024-01-01", hi_l)["nav_80x"]))
    y3_drops = [lk2["b_keys"][k][1] for k in lk2["dr_list"] if "2024-01-01" <= str(k[0])[:10] <= hi_l and lk2["b_keys"][k][1] < 0]
    y3_drops += [lk3["b_keys"][k][1] for k in lk3["dr_list"] if "2024-01-01" <= str(k[0])[:10] <= hi_l and lk3["b_keys"][k][1] < 0]
    if y3_drops:
        y3_cvals.append(round(y3_base_n * (1.0 + float(min(y3_drops))), 2))
    st1_marg["Y3"] = round(min(y3_cvals), 2)

    # Check 2025-12-19 forensic trade (detects 002865 Junda vs 002361 Shenjian!)
    t1219 = r3["tdf"][r3["tdf"]["buy_date"] == "2025-12-19"] if not r3["tdf"].empty else pd.DataFrame()
    d1219 = f"{t1219.iloc[0]['sid']}:{t1219.iloc[0]['code6']}({t1219.iloc[0]['net_ret']*100:+.2f}%)" if not t1219.empty else "EMPTY"

    luck_n = {
        "M2": {"drop": lk2["drop_n"], "add": lk2["add_n"], "swap": lk2["swap_n"], "unlock": lk2["unlock_n"], "casc": lk2["casc_n"]},
        "M3": {"drop": lk3["drop_n"], "add": lk3["add_n"], "swap": lk3["swap_n"], "unlock": lk3["unlock_n"], "casc": lk3["casc_n"]},
    }

    return {
        "tag": tag, "mode": mode, "track": track,
        "w8": w8,
        "stCasc_80x": {wk: w8_sc[wk]["nav_80x"] for wk in w8_sc},
        "stTop1_marg_80x": st1_marg,
        "casc_n": {"M2": lk2["casc_n"], "M3": lk3["casc_n"]},
        "luck_n": luck_n,
        "marg": marg,
        "forensic_251219": d1219,
    }
