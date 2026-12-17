#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w6_eval.py — Unified S6.1/S6.2 multi-window evaluation (80/120bps, Luck-Strip, Top-2 Trim, DEW, HS300)."""
from __future__ import annotations

from typing import Any, Callable
import numpy as np
import pandas as pd

from _w6_common import p3


def _ex_top2_prod(r_vec: np.ndarray) -> float:
    return round(float(np.prod(1.0 + np.sort(r_vec)[:-2])), 4) if len(r_vec) > 2 else 1.0


def build_ref(v2: pd.DataFrame, v3: pd.DataFrame, ve: pd.DataFrame, t2: pd.DataFrame, t2e: pd.DataFrame, ctx: dict[str, Any], rk_fn: Callable | None = None) -> dict[str, Any]:
    rk = rk_fn or ctx["rk_fn"]
    sm, ch, cl, c26 = ctx["stk_map"], ctx["cal_h"], ctx["cal_l"], ctx["cal_26"]
    pa, hs, zd, mk = ctx["prev_all"], ctx["hs300_map"], ctx["zdjk_fn"], ctx["mkt_amt_t"]
    r2 = p3.run_s6_forward_mirror(v2, t2, sm, rk, ch, pa, hs, 120.0, 30.0, "plan_A")
    r3 = p3.run_s6_forward_mirror(v3, t2, sm, rk, cl, pa, hs, 120.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
    re = p3.run_s6_forward_mirror(ve, t2e, sm, rk, c26, pa, hs, 120.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
    return {"v2": v2, "v3": v3, "ve": ve, "t2": t2, "t2e": t2e, "r2": r2, "r3": r3, "re": re}


def eval_variant(
    tag: str, layer: str, desc: str,
    v2: pd.DataFrame, v3: pd.DataFrame, ve: pd.DataFrame,
    t2: pd.DataFrame, t2e: pd.DataFrame,
    ref_base: dict[str, Any], ref_oh3: dict[str, Any], ctx: dict[str, Any],
    rk_fn: Callable | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rk = rk_fn or ctx["rk_fn"]
    sm, ch, cl, c26 = ctx["stk_map"], ctx["cal_h"], ctx["cal_l"], ctx["cal_26"]
    pa, hs, zd, mk = ctx["prev_all"], ctx["hs300_map"], ctx["zdjk_fn"], ctx["mkt_amt_t"]

    r2_80 = p3.run_s6_forward_mirror(v2, t2, sm, rk, ch, pa, hs, 80.0, 30.0, "plan_A")
    r2_120 = p3.run_s6_forward_mirror(v2, t2, sm, rk, ch, pa, hs, 120.0, 30.0, "plan_A")
    r3_80 = p3.run_s6_forward_mirror(v3, t2, sm, rk, cl, pa, hs, 80.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
    r3_120 = p3.run_s6_forward_mirror(v3, t2, sm, rk, cl, pa, hs, 120.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
    re_80 = p3.run_s6_forward_mirror(ve, t2e, sm, rk, c26, pa, hs, 80.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)
    re_120 = p3.run_s6_forward_mirror(ve, t2e, sm, rk, c26, pa, hs, 120.0, 30.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk)

    lk2 = p3.strip_luck_vs_ref(ref_oh3["v2"], ref_oh3["r2"]["tdf"], v2, t2, r2_120, sm, rk, ch, pa, hs, 120.0, "plan_A", ref_t2_df=ref_oh3["t2"])
    lk3 = p3.strip_luck_vs_ref(ref_oh3["v3"], ref_oh3["r3"]["tdf"], v3, t2, r3_120, sm, rk, cl, pa, hs, 120.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk, ref_t2_df=ref_oh3["t2"])
    lke = p3.strip_luck_vs_ref(ref_oh3["ve"], ref_oh3["re"]["tdf"], ve, t2e, re_120, sm, rk, c26, pa, hs, 120.0, "plan_A", zdjk_fn=zd, apply_u1_zdjk=True, mkt_amt_map=mk, ref_t2_df=ref_oh3["t2e"])

    cal5, c3_5 = np.concatenate([r2_120["cal"], r3_120["cal"]]), np.concatenate([r2_120["c300"], r3_120["c300"]])
    dr80, dr120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
    tdf5 = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)
    hi_l = str(cl[-1])
    wins = [
        ("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_l),
        ("5Y", "2021-11-16", hi_l), ("2025", "2025-02-13", "2025-12-31"),
        ("2026", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l),
    ]
    rows: list[dict[str, Any]] = []
    for wn, lo, hi in wins:
        p80, p120 = p3._compute_perf(cal5, dr80, c3_5, lo, hi), p3._compute_perf(cal5, dr120, c3_5, lo, hi)
        st = tdf5[(tdf5["buy_date"] >= lo) & (tdf5["buy_date"] <= hi)]
        rv = st["net_ret"].to_numpy(float) if not st.empty else np.array([])
        dew = p3._dew_stats(v2, v3, t2, lo, hi, 120.0)
        if wn == "M2_IS":
            casc = p3._compute_perf(lk2["res_casc"]["cal"], lk2["res_casc"]["dr"], lk2["res_casc"]["c300"], lo, hi)["nav"]
        elif wn == "5Y":
            c2 = p3._compute_perf(lk2["res_casc"]["cal"], lk2["res_casc"]["dr"], lk2["res_casc"]["c300"], "2021-11-16", "2024-12-31")["nav"]
            c3 = p3._compute_perf(lk3["res_casc"]["cal"], lk3["res_casc"]["dr"], lk3["res_casc"]["c300"], "2025-02-13", hi_l)["nav"]
            casc = round(c2 * c3, 4)
        else:
            casc = p3._compute_perf(lk3["res_casc"]["cal"], lk3["res_casc"]["dr"], lk3["res_casc"]["c300"], lo, hi)["nav"]
        rows.append({
            "layer": layer, "variant": tag, "desc": desc, "window": wn, "n_tr": len(st),
            "wr120%": round(float((rv > 0).mean() * 100), 1) if len(rv) else 0.0,
            "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc,
            "exTop2_120x": _ex_top2_prod(rv), "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"],
            "c300_x": p120["c300_x"], "ex300_120pp": p120["ex300_pp"], **dew,
        })
    pe80 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", c26[-1])
    pe120 = p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", c26[-1])
    rve = re_120["tdf"]["net_ret"].to_numpy(float) if not re_120["tdf"].empty else np.array([])
    ce = p3._compute_perf(lke["res_casc"]["cal"], lke["res_casc"]["dr"], lke["res_casc"]["c300"], "2026-01-05", c26[-1])["nav"]
    rows.append({
        "layer": layer, "variant": tag, "desc": desc, "window": "Ext26", "n_tr": len(re_120["tdf"]),
        "wr120%": round(float((rve > 0).mean() * 100), 1) if len(rve) else 0.0,
        "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": ce,
        "exTop2_120x": _ex_top2_prod(rve), "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"],
        "c300_x": pe120["c300_x"], "ex300_120pp": pe120["ex300_pp"],
        **p3._dew_stats(v2, ve, t2e, "2026-01-05", c26[-1], 120.0),
    })

    diffs: list[dict[str, Any]] = []
    for wn_d, rt_v, rt_r in [("M2_IS", r2_120["tdf"], ref_oh3["r2"]["tdf"]), ("M3_OOS", r3_120["tdf"], ref_oh3["r3"]["tdf"]), ("Ext26", re_120["tdf"], ref_oh3["re"]["tdf"])]:
        kv = {(str(r.buy_date)[:10], str(r.code6), str(r.sid)): r for r in rt_v.itertuples(index=False)}
        kr = {(str(r.buy_date)[:10], str(r.code6), str(r.sid)): r for r in rt_r.itertuples(index=False)}
        for k in sorted(set(kv) - set(kr)):
            r = kv[k]
            diffs.append({"variant": tag, "window": wn_d, "side": "ADDED_IN", "buy_date": k[0], "code6": k[1], "name": r.name, "sid": k[2], "net_ret_120%": round(float(r.net_ret) * 100, 2)})
        for k in sorted(set(kr) - set(kv)):
            r = kr[k]
            diffs.append({"variant": tag, "window": wn_d, "side": "DROPPED_OUT", "buy_date": k[0], "code6": k[1], "name": r.name, "sid": k[2], "net_ret_120%": round(float(r.net_ret) * 100, 2)})
    return rows, diffs
