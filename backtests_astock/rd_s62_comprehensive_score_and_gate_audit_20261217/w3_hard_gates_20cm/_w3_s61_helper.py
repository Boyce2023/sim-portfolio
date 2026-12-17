#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w3_s61_helper.py — Pool-swapping and S6.1 dual-base (P0 + F_Joint) evaluation helpers for W3."""
from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from _w3_gate_lib import RANGLU_SIDS, _r_l1, apply_f_joint, p3

KEEP_COLS = [
    "buy_date", "buy_hhmm", "exit_date", "exit_hhmm", "code6", "name",
    "sid", "strategy", "tier", "score", "net_ret", "is_untrig", "mtm_pairs_json",
    "tie_amt_bps", "is_wide", "days_since_peak_60d", "sig_date",
]


def swap_20cm_leg(
    base_pool: pd.DataFrame, sid: str, new_leg_df: pd.DataFrame, is_f_joint: bool,
    lo_dt: str, hi_dt: str,
) -> pd.DataFrame:
    """Replace `sid` rows in `base_pool` with `new_leg_df` inside [lo_dt, hi_dt], preserving F_Joint L1 penalty."""
    keep_other = base_pool[base_pool["sid"] != sid].copy()
    sub = new_leg_df[(new_leg_df["buy_date"] >= lo_dt) & (new_leg_df["buy_date"] <= hi_dt)].copy()
    if not sub.empty:
        sub["sid"] = sid
        sub["strategy"] = sid[2:] if sid.startswith("s_") else sid
        sub["is_untrig"] = False
        sub["is_wide"] = False
        if "tier" not in sub.columns:
            sub["tier"] = sid
        if "days_since_peak_60d" not in sub.columns:
            sub["days_since_peak_60d"] = 0.0
        if sid == "s_20cm_l2_inst" and "l2_tiebreak_bonus" in sub.columns:
            sub["score"] = sub["score"].astype(float) + sub["l2_tiebreak_bonus"].fillna(0.0).astype(float)
        if is_f_joint and sid == "s_20cm_l1_lowopen":
            sub = _r_l1(sub, "pen4")
        for c in KEEP_COLS:
            if c not in sub.columns:
                sub[c] = "" if c in ("sig_date", "name", "tier") else 0.0
        for c in keep_other.columns:
            if c not in sub.columns:
                sub[c] = np.nan
        sub = sub[keep_other.columns]
    return pd.concat([keep_other, sub], ignore_index=True)


def run_s61_one_variant(
    base_tag: str, var_name: str, scope: str,
    v2_ref: pd.DataFrame, v3_ref: pd.DataFrame, vext_ref: pd.DataFrame,
    t2_m3: pd.DataFrame, t2_ext: pd.DataFrame,
    r2_ref_res: dict[str, Any], r3_ref_res: dict[str, Any],
    v2_f: pd.DataFrame, v3_f: pd.DataFrame, vext_f: pd.DataFrame,
    stk_map: dict[str, Any], rk_fn: Any,
    cal_h: list[str], cal_l: list[str], cal_26: list[str],
    prev_all: dict[str, str], hs300_map: dict[str, float],
    zdjk_fn: Any, mkt_amt_t: dict[str, float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one variant on S6.1 (80/120bps, M2/M3/5Y/2026/2026H2/Ext26) + Luck-Strip + Top-2 Trim."""
    r2_80 = p3.run_s6_forward_mirror(v2_f, t2_m3, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
    r3_80 = p3.run_s6_forward_mirror(v3_f, t2_m3, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    r2_120 = p3.run_s6_forward_mirror(v2_f, t2_m3, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_120 = p3.run_s6_forward_mirror(v3_f, t2_m3, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    re_80 = p3.run_s6_forward_mirror(vext_f, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    re_120 = p3.run_s6_forward_mirror(vext_f, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

    hi_l = str(cal_l[-1])
    cal5 = np.concatenate([r2_120["cal"], r3_120["cal"]])
    c3_5 = np.concatenate([r2_120["c300"], r3_120["c300"]])
    dr80 = np.concatenate([r2_80["dr"], r3_80["dr"]])
    dr120 = np.concatenate([r2_120["dr"], r3_120["dr"]])
    tdf_all = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)

    lk2 = p3.strip_luck_vs_ref(v2_ref, r2_ref_res["tdf"], v2_f, t2_m3, r2_120, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_m3) if var_name != "BASE" else None
    lk3 = p3.strip_luck_vs_ref(v3_ref, r3_ref_res["tdf"], v3_f, t2_m3, r3_120, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_m3) if var_name != "BASE" else None

    # Top-2 win trim for M2 & M3 (blocking top-2 winning trades in window)
    tk2 = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in r2_120["tdf"].nlargest(2, "net_ret").itertuples()} if not r2_120["tdf"].empty else set()
    tk3 = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in r3_120["tdf"].nlargest(2, "net_ret").itertuples()} if not r3_120["tdf"].empty else set()
    r2_t2 = p3.run_s6_forward_mirror(v2_f, t2_m3, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A", blocked_keys=tk2)
    r3_t2 = p3.run_s6_forward_mirror(v3_f, t2_m3, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, blocked_keys=tk3)
    dr_t2 = np.concatenate([r2_t2["dr"], r3_t2["dr"]])

    wins = [
        ("M2_IS", "2021-11-16", "2024-12-31"),
        ("M3_OOS", "2025-02-13", hi_l),
        ("Y2026", "2026-01-01", hi_l),
        ("H2_2026", "2026-07-01", hi_l),
        ("FULL_5Y", "2021-11-16", hi_l),
    ]
    rows: list[dict[str, Any]] = []
    for wn, lo, hi in wins:
        p80 = p3._compute_perf(cal5, dr80, c3_5, lo, hi)
        p120 = p3._compute_perf(cal5, dr120, c3_5, lo, hi)
        pt2 = p3._compute_perf(cal5, dr_t2, c3_5, lo, hi)
        sub_t = tdf_all[(tdf_all["buy_date"] >= lo) & (tdf_all["buy_date"] <= hi)]
        wr120 = round(float((sub_t["net_ret"] > 0).mean() * 100.0), 1) if not sub_t.empty else 0.0
        dew = p3._dew_stats(v2_f, v3_f, t2_m3, lo, hi, 120.0)

        casc_nav, add1_nav = p120["nav"], p120["nav"]
        if var_name != "BASE" and wn in ("M2_IS", "M3_OOS"):
            lk = lk2 if wn == "M2_IS" else lk3
            assert lk is not None
            rc, ra = lk["res_casc"], lk["res_add1"]
            casc_nav = p3._compute_perf(rc["cal"], rc["dr"], rc["c300"], lo, hi)["nav"]
            add1_nav = p3._compute_perf(ra["cal"], ra["dr"], ra["c300"], lo, hi)["nav"]
        elif var_name != "BASE" and wn == "FULL_5Y":
            assert lk2 is not None and lk3 is not None
            c_c = np.concatenate([lk2["res_casc"]["cal"], lk3["res_casc"]["cal"]])
            d_c = np.concatenate([lk2["res_casc"]["dr"], lk3["res_casc"]["dr"]])
            c3_c = np.concatenate([lk2["res_casc"]["c300"], lk3["res_casc"]["c300"]])
            casc_nav = p3._compute_perf(c_c, d_c, c3_c, lo, hi)["nav"]
            d_a = np.concatenate([lk2["res_add1"]["dr"], lk3["res_add1"]["dr"]])
            add1_nav = p3._compute_perf(c_c, d_a, c3_c, lo, hi)["nav"]

        rows.append({
            "base": base_tag, "variant": var_name, "scope": scope, "window": wn,
            "n_tr": int(len(sub_t)), "wr120%": wr120,
            "nav80x": p80["nav"], "nav120x": p120["nav"], "mdd120%": p120["mdd%"],
            "calmar120": p120["calmar"], "c300_x": p120["c300_x"],
            "ex300_120x": p120["ex300_x"], "ex300_120pp": p120["ex300_pp"],
            "casc_nav120x": casc_nav, "stripTop1_nav120x": add1_nav, "top2trim_nav120x": pt2["nav"],
            **dew,
        })

    pe80 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", str(cal_26[-1]))
    pe120 = p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", str(cal_26[-1]))
    te = re_120["tdf"]
    dew_e = p3._dew_stats(v2_f, vext_f, t2_ext, "2026-01-05", str(cal_26[-1]), 120.0)
    rows.append({
        "base": base_tag, "variant": var_name, "scope": scope, "window": "Ext26",
        "n_tr": int(len(te)), "wr120%": round(float((te["net_ret"] > 0).mean() * 100.0), 1) if not te.empty else 0.0,
        "nav80x": pe80["nav"], "nav120x": pe120["nav"], "mdd120%": pe120["mdd%"],
        "calmar120": pe120["calmar"], "c300_x": pe120["c300_x"],
        "ex300_120x": pe120["ex300_x"], "ex300_120pp": pe120["ex300_pp"],
        "casc_nav120x": np.nan, "stripTop1_nav120x": np.nan, "top2trim_nav120x": np.nan,
        **dew_e,
    })

    diffs: list[dict[str, Any]] = []
    if var_name != "BASE":
        for ep, lk in (("M2", lk2), ("M3", lk3)):
            assert lk is not None
            diffs.append({
                "base": base_tag, "variant": var_name, "epoch": ep,
                "drop_n": lk["drop_n"], "add_n": lk["add_n"],
                "swap_n": lk["swap_n"], "unlock_n": lk["unlock_n"], "casc_n": lk["casc_n"],
                "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][0]}:{lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]),
                "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][0]}:{lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"]),
            })
    return rows, diffs
