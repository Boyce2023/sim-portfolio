#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_jw_eval.py — Fast Wave 5B joint evaluator, luck-stripper (stripCasc/stripTop1) & diff tracker."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

import _fm_daybyday_engine as fe  # noqa: E402
import _jw_common as jwc  # noqa: E402


def _strip_luck_joint(
    assets: dict[str, Any], base_df80: pd.DataFrame, base_tdf: pd.DataFrame,
    var_df80: pd.DataFrame, var_tdf: pd.DataFrame, rk_v: Callable,
    cal: list[str], prev_map: dict[str, str], hs300_map: dict[str, float],
    zdjk_fn: Any, apply_zdjk: bool, apply_u6: bool, mkt_amt_map: dict[str, float],
    ice_3d_map: dict[str, int], is_live: bool,
) -> dict[str, Any]:
    b_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in base_tdf.itertuples(index=False)}
    v_keys = {(r.buy_date, r.sid, r.code6): (r.name, float(r.net_ret)) for r in var_tdf.itertuples(index=False)}
    b_pool = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6))
              for r in base_df80[~base_df80["is_untrig"].fillna(False)].itertuples(index=False)}
    dr = sorted(set(b_keys) - set(v_keys))
    ad = sorted(set(v_keys) - set(b_keys))
    dr_dts = {k[0] for k in dr}
    swaps, unlocks, cascs, non_same_dt = [], [], [], []
    for k in ad:
        if k[0] in dr_dts:
            swaps.append(k)
        elif k[1] == "s_abn12" or (k not in b_pool):
            unlocks.append(k)
        else:
            cascs.append(k)
        if k[0] not in dr_dts and k[1] != "s_abn12":
            non_same_dt.append(k)

    raw_nav = float(np.prod(1.0 + var_tdf["net_ret"].to_numpy(float))) if not var_tdf.empty else 1.0
    lo, hi = cal[0], cal[-1]
    out: dict[str, Any] = {
        "drop_n": len(dr), "add_n": len(ad),
        "swap_n": len(swaps), "unlock_n": len(unlocks), "casc_n": len(cascs),
        "dr_list": dr, "ad_list": ad, "swaps": swaps, "unlocks": unlocks, "cascs": cascs,
        "b_keys": b_keys, "v_keys": v_keys,
    }
    pos_adds = [k for k in sorted(ad, key=lambda x: v_keys[x][1], reverse=True) if v_keys[k][1] > 0]
    for tag, blk in [("stripTop1", pos_adds[:1]), ("stripCasc", cascs), ("stripAllNonSame", non_same_dt)]:
        if not blk:
            out[f"{tag}_80x"] = round(raw_nav, 2)
            out[f"{tag}_26x"] = np.nan
            out[f"{tag}_mdd%"] = np.nan
            continue
        bset = set(blk)
        m8 = pd.Series(list(zip(var_df80["buy_date"].astype(str), var_df80["sid"].astype(str), var_df80["code6"].astype(str)))).isin(bset).to_numpy(bool)
        rs80 = fe.run_daybyday_forward_mirror(
            assets, var_df80[~m8], rk_v, cal, prev_map, hs300_map, "080",
            zdjk_fn=zdjk_fn, apply_u1_zdjk=apply_zdjk, apply_u6_5ban_amt=apply_u6,
            mkt_amt_map=mkt_amt_map, ice_3d_map=ice_3d_map,
        )
        met_s = fe.calc_full_d15_metrics(rs80["dr"], rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], lo, hi)
        out[f"{tag}_80x"] = met_s["nav_80x"]
        out[f"{tag}_mdd%"] = met_s["mdd%"]
        if is_live:
            out[f"{tag}_26x"] = fe.calc_full_d15_metrics(rs80["dr"], rs80["dr"], rs80["c300"], rs80["tdf"], rs80["cal"], "2026-01-01", "2026-12-03")["nav_80x"]
        else:
            out[f"{tag}_26x"] = np.nan
    return out


def eval_joint_portfolio(
    tag: str,
    base: dict[str, Any],
    assets: dict[str, Any],
    v80_m2: pd.DataFrame,
    v80_m3: pd.DataFrame,
    arch_mode: str = "arch_a",
    pm2: dict[str, float] | None = None,
    pm3: dict[str, float] | None = None,
    sp2: dict[str, float] | None = None,
    sp3: dict[str, float] | None = None,
    use_phase_split: bool = True,
    collect_diffs: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run strict Wave 5B M2 (21-24) and M3 (25-26) + 2026 OOS + stripCasc + stripTop1."""
    rp = base["raw_pit"]
    p2 = pm2 or base["pm_h"]
    p3 = pm3 or base["pm_l"]
    s2 = sp2 or base["sp_h"]
    s3 = sp3 or base["sp_l"]
    if use_phase_split:
        rk2 = jwc.make_joint_rank_key(p2, s2, arch_mode)
        rk3 = jwc.make_joint_rank_key(p3, s3, arch_mode)
    else:
        def _flat_rk(pm: dict[str, float], sp: dict[str, float]):
            def _k(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
                sid = str(r["sid"])
                is_w = 1 if bool(r.get("is_wide", False)) else 0
                pv = float(pm[sid])
                sub = float(sp[sid]) if sid in jwc.RANGLU_SIDS and pv >= 10.0 else 0.0
                return (is_w, pv, sub, -float(r["score"]), int(r["buy_hhmm"]), -float(r.get("tie_amt_bps", 0.0) or 0.0))
            return _k
        rk2, rk3 = _flat_rk(p2, s2), _flat_rk(p3, s3)

    r2 = fe.run_daybyday_forward_mirror(
        assets, v80_m2, rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], "080",
        ice_3d_map=rp["ice_3d_max"],
    )
    r3 = fe.run_daybyday_forward_mirror(
        assets, v80_m3, rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    m2 = fe.calc_full_d15_metrics(r2["dr"], r2["dr"], r2["c300"], r2["tdf"], r2["cal"], "2021-11-16", "2024-12-31")
    m3 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2026-12-03")
    m25 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2025-02-13", "2025-12-31")
    m26 = fe.calc_full_d15_metrics(r3["dr"], r3["dr"], r3["c300"], r3["tdf"], r3["cal"], "2026-01-01", "2026-12-03")

    lk2 = _strip_luck_joint(assets, base["b_h80"], base["rb_h80"]["tdf"], v80_m2, r2["tdf"], rk2, base["cal_h"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], False, False, rp["mkt_amt_t"], rp["ice_3d_max"], False)
    lk3 = _strip_luck_joint(assets, base["b_l80"], base["rb_l80"]["tdf"], v80_m3, r3["tdf"], rk3, base["cal_l"], base["prev_all"], rp["hs300_map"], base["zdjk_fn"], True, True, rp["mkt_amt_t"], rp["ice_3d_max"], True)

    t2, t3 = r2["tdf"], r3["tdf"]
    w2_n = int(t2["is_wide"].sum()) if (not t2.empty and "is_wide" in t2.columns) else 0
    w3_n = int(t3["is_wide"].sum()) if (not t3.empty and "is_wide" in t3.columns) else 0
    w26_n = int((t3["is_wide"] & (t3["buy_date"] >= "2026-01-01")).sum()) if (not t3.empty and "is_wide" in t3.columns) else 0

    row = {
        "tag": tag, "arch": arch_mode,
        "m2_n": m2["n"], "m2_wr%": m2["wr%"], "m2_80x": m2["nav_80x"], "m2_ex300x": m2["geo_ex300_x"],
        "m2_mdd%": m2["mdd%"], "m2_cal": m2["calmar"], "m2_bl7%": m2["big_loss_lt7%"],
        "m2_stCasc_80x": lk2["stripCasc_80x"], "m2_stTop1_80x": lk2["stripTop1_80x"],
        "m2_drop": lk2["drop_n"], "m2_add": lk2["add_n"], "m2_swap": lk2["swap_n"], "m2_unlock": lk2["unlock_n"], "m2_casc": lk2["casc_n"], "m2_wide_n": w2_n,
        "m3_n": m3["n"], "m3_wr%": m3["wr%"], "m3_80x": m3["nav_80x"], "m3_ex300x": m3["geo_ex300_x"],
        "m3_mdd%": m3["mdd%"], "m3_cal": m3["calmar"], "m3_bl7%": m3["big_loss_lt7%"],
        "y25_80x": m25["nav_80x"], "y25_mdd%": m25["mdd%"],
        "oos26_n": m26["n"], "oos26_80x": m26["nav_80x"], "oos26_ex300x": m26["geo_ex300_x"], "oos26_wr%": m26["wr%"], "oos26_mdd%": m26["mdd%"],
        "m3_stCasc_80x": lk3["stripCasc_80x"], "m3_stCasc_26x": lk3["stripCasc_26x"] if not np.isnan(lk3["stripCasc_26x"]) else m26["nav_80x"],
        "m3_stCasc_mdd%": lk3["stripCasc_mdd%"] if not np.isnan(lk3["stripCasc_mdd%"]) else m3["mdd%"],
        "m3_stTop1_80x": lk3["stripTop1_80x"],
        "m3_drop": lk3["drop_n"], "m3_add": lk3["add_n"], "m3_swap": lk3["swap_n"], "m3_unlock": lk3["unlock_n"], "m3_casc": lk3["casc_n"], "m3_wide_n": w3_n, "oos26_wide_n": w26_n,
    }
    diffs: list[dict[str, Any]] = []
    if collect_diffs:
        for ep, lk, tdf_ep in [("M2", lk2, t2), ("M3", lk3, t3)]:
            tmap = {(r.buy_date, r.sid, r.code6): r for r in tdf_ep.itertuples(index=False)} if not tdf_ep.empty else {}
            for k in lk["dr_list"]:
                diffs.append({"tag": tag, "epoch": ep, "kind": "DROP", "buy_date": k[0], "sid": k[1], "code6": k[2], "name": lk["b_keys"][k][0], "ret80%": round(lk["b_keys"][k][1] * 100, 2), "is_wide": False, "k_wide": 0, "wide_tags": ""})
            for kd, lst in [("SWAP", lk["swaps"]), ("UNLOCK", lk["unlocks"]), ("CASCADE", lk["cascs"])]:
                for k in lst:
                    tr = tmap.get(k)
                    diffs.append({
                        "tag": tag, "epoch": ep, "kind": kd, "buy_date": k[0], "sid": k[1], "code6": k[2],
                        "name": lk["v_keys"][k][0], "ret80%": round(lk["v_keys"][k][1] * 100, 2),
                        "is_wide": bool(getattr(tr, "is_wide", False)) if tr else False,
                        "k_wide": int(getattr(tr, "k_wide", 0)) if tr else 0,
                        "wide_tags": str(getattr(tr, "wide_tags", "")) if tr else "",
                    })
    return row, diffs, {"r2": r2, "r3": r3, "lk2": lk2, "lk3": lk3}
