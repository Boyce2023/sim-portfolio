#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w9_step4_lib.py — S6.1 injection, OH3, Luck-Strip runner, and raw K-line spot-check helpers."""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from _w9_common import RD_PREV, SFC_PQ, SIM, W1_OH_DIR
import sys
for _p in (RD_PREV, W1_OH_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import step3_portfolio_ablation as p3  # noqa: E402
from step1_build_overhead_features import load_stock_series_with_amt  # noqa: E402


def apply_oh3_to_pools(d: pd.DataFrame) -> pd.DataFrame:
    """Apply W4-approved F_Joint OH3 rules to S6.1 pool DataFrame."""
    out = d.copy()
    if {"dd20_hl", "pos20_cc"}.issubset(out.columns):
        m34 = (out["sid"] == "s_3to4") & out["dd20_hl"].between(-0.25, -0.10, inclusive="both").fillna(False) & (out["pos20_cc"].fillna(1.0) <= 0.50)
        out.loc[m34, "score"] = out.loc[m34, "score"].astype(float) - 15.0
        out = out[~(m34 & (~out["is_untrig"].astype(bool)) & (out["score"].astype(float) < 90.0))].copy().reset_index(drop=True)
        dem34 = (out["sid"] == "s_3to4") & (out["score"].astype(float) < 102.0) & (out["tier"] == "3to4_S(>=102)")
        out.loc[dem34, "tier"] = "3to4_A(90-101)"
    if "days_since_peak_60d" in out.columns:
        m_l1 = (out["sid"] == "s_20cm_l1_lowopen") & (out["days_since_peak_60d"].fillna(-1.0) > 20.0)
        out.loc[m_l1, "score"] = out.loc[m_l1, "score"].astype(float) - 4.0
        out = out[~(m_l1 & (out["score"].astype(float) < 70.0))].copy().reset_index(drop=True)
    if {"dd20_hl", "runup_20d_hl", "overhead_amt_ratio_20d"}.issubset(out.columns):
        m12 = (out["sid"] == "s_1to2") & ((out["dd20_hl"] < -0.35) | (out["dd20_hl"].between(-0.35, -0.25, inclusive="left") & (out["runup_20d_hl"] >= 0.25) & (out["overhead_amt_ratio_20d"] >= 0.85)))
        out.loc[m12, "score"] = out.loc[m12, "score"].astype(float) - 45.0
        out = out[~(m12 & (out["score"].astype(float) < 304.8))].copy().reset_index(drop=True)
        dem12 = (out["sid"] == "s_1to2") & (out["score"].astype(float) < 340.0) & (out["tier"] == "1to2_S(>=340)")
        out.loc[dem12, "tier"] = "1to2_A(304.8-339.9)"
    return out


def replace_sid_in_pools(ctx: dict[str, Any], replacements: dict[str, tuple[pd.DataFrame, str]], apply_oh3: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Replace one or more sids in v2_b, v3_b, v3_e while preserving untrig placeholders & post-max_bd rows."""
    def _rep(base_df: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
        cur = base_df.copy()
        for sid, (df_new, max_bd) in replacements.items():
            keep = cur[cur["sid"] != sid].copy()
            hi_eff = min(hi, max_bd)
            add = df_new[(df_new["buy_date"] >= lo) & (df_new["buy_date"] <= hi_eff)].copy()
            tail_orig = cur[(cur["sid"] == sid) & (cur["buy_date"] > max_bd) & (cur["buy_date"] <= hi)].copy()
            if sid in ("s_high", "s_3to4"):
                add_dts = set(add["buy_date"].astype(str).str[:10])
                un_orig = cur[(cur["sid"] == sid) & cur["is_untrig"].astype(bool) & (cur["buy_date"] <= hi_eff) & (~cur["buy_date"].astype(str).str[:10].isin(add_dts))].copy()
                cur = pd.concat([keep, add, un_orig, tail_orig], ignore_index=True)
            else:
                cur = pd.concat([keep, add, tail_orig], ignore_index=True)
        return apply_oh3_to_pools(cur) if apply_oh3 else cur
    return _rep(ctx["v2_b"], "2021-01-01", "2024-12-31"), _rep(ctx["v3_b"], "2025-01-01", "2026-12-03"), _rep(ctx["v3_e"], "2026-01-01", "2026-12-14")


def run_s61_one(ctx: dict[str, Any], tag: str, base_lbl: str, v2f: pd.DataFrame, v3f: pd.DataFrame, vef: pd.DataFrame, stk_map: dict[str, Any], ref_pack: dict[str, Any] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    cal_h, cal_l, cal_26 = ctx["cal_h"], ctx["cal_l"], ctx["cal_26"]
    prev_all, mkt_amt_t, hs300_map, zdjk_fn, rk_fn = ctx["prev_all"], ctx["mkt_amt_t"], ctx["hs300_map"], ctx["zdjk_fn"], ctx["rk_fn"]
    t2_abn, t2_ext = ctx["t2_abn"], ctx["t2_ext"]
    hi_l, hi_e = str(cal_l[-1]), str(cal_26[-1])

    r2_80 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
    r3_80 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    re_80 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    r2_120 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_120 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    re_120 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

    lk2 = p3.strip_luck_vs_ref(ref_pack["v2"], ref_pack["r2"]["tdf"], v2f, t2_abn, r2_120, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_abn) if ref_pack else None
    lk3 = p3.strip_luck_vs_ref(ref_pack["v3"], ref_pack["r3"]["tdf"], v3f, t2_abn, r3_120, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn) if ref_pack else None
    lke = p3.strip_luck_vs_ref(ref_pack["ve"], ref_pack["re"]["tdf"], vef, t2_ext, re_120, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_ext) if ref_pack else None

    cal5, c3_5 = np.concatenate([r2_120["cal"], r3_120["cal"]]), np.concatenate([r2_120["c300"], r3_120["c300"]])
    dr80, dr120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
    tdf = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)
    wins = [("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_l), ("2026", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l), ("5Y", "2021-11-16", hi_l)]
    rows = []
    for wn, lo, hi in wins:
        p80, p120 = p3._compute_perf(cal5, dr80, c3_5, lo, hi), p3._compute_perf(cal5, dr120, c3_5, lo, hi)
        st = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
        rs = np.sort(st["net_ret"].to_numpy(float)) if len(st) else np.array([])
        top2_f = float(np.prod(1.0 + rs[-2:])) if len(rs) > 2 else 1.0
        casc_nav = p120["nav"]
        if lk2 is not None:
            rc = lk2["res_casc"] if wn == "M2_IS" else lk3["res_casc"]
            if wn == "5Y":
                casc_nav = p3._compute_perf(np.concatenate([lk2["res_casc"]["cal"], lk3["res_casc"]["cal"]]), np.concatenate([lk2["res_casc"]["dr"], lk3["res_casc"]["dr"]]), np.concatenate([lk2["res_casc"]["c300"], lk3["res_casc"]["c300"]]), lo, hi)["nav"]
            else:
                casc_nav = p3._compute_perf(rc["cal"], rc["dr"], rc["c300"], lo, hi)["nav"]
        rows.append({"base": base_lbl, "variant": tag, "window": wn, "n_tr": len(st), "wr120%": round((st["net_ret"] > 0).mean() * 100, 1) if len(st) else 0.0,
                     "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc_nav, "exTop2_120x": round(p120["nav"] / max(top2_f, 1e-9), 4),
                     "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"], "ex300_120pp": p120["ex300_pp"], **p3._dew_stats(v2f, v3f, t2_abn, lo, hi, 120.0)})
    pe80, pe120 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", hi_e), p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", hi_e)
    rse = np.sort(re_120["tdf"]["net_ret"].to_numpy(float)) if len(re_120["tdf"]) else np.array([])
    ce_nav = p3._compute_perf(lke["res_casc"]["cal"], lke["res_casc"]["dr"], lke["res_casc"]["c300"], "2026-01-05", hi_e)["nav"] if lke else pe120["nav"]
    rows.append({"base": base_lbl, "variant": tag, "window": "Ext26", "n_tr": len(re_120["tdf"]), "wr120%": round((re_120["tdf"]["net_ret"] > 0).mean() * 100, 1) if len(re_120["tdf"]) else 0.0,
                 "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": ce_nav, "exTop2_120x": round(pe120["nav"] / max(float(np.prod(1.0 + rse[-2:])) if len(rse) > 2 else 1.0, 1e-9), 4),
                 "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"], "ex300_120pp": pe120["ex300_pp"], **p3._dew_stats(v2f, vef, t2_ext, "2026-01-05", hi_e, 120.0)})
    diffs = []
    if lk2 is not None:
        for ep, lk in (("M2", lk2), ("M3", lk3), ("Ext26", lke)):
            diffs.append({"base": base_lbl, "variant": tag, "epoch": ep, "drop_n": lk["drop_n"], "add_n": lk["add_n"], "casc_n": lk["casc_n"],
                          "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][0]}:{lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]),
                          "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][0]}:{lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"])})
    return rows, diffs, {"v2": v2f, "v3": v3f, "ve": vef, "r2": r2_120, "r3": r3_120, "re": re_120}
