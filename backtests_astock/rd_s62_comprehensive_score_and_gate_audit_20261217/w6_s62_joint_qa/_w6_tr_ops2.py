#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w6_tr_ops2.py — Additional S6.2 operators (abn12 S4<1.3T, W1 rules, W9 L1 rules, W2 astock2)."""
from __future__ import annotations

import pickle, sys
from typing import Any, Callable
import numpy as np
import pandas as pd

from _w6_common import RD_PREV, RD_S62, _adj, p3


def op_abn12_s4_lt13t(t2: pd.DataFrame, t2e: pd.DataFrame, aux: dict[str, Any], ctx: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    s4 = aux["abn_d"]["s4_sim"].copy()
    for c in ("t1_mkt_t", "open_ret", "net_ret_080"):
        s4[c] = pd.to_numeric(s4[c], errors="coerce")
    ms4 = s4["open_ret"].between(-0.075, 0.045) & (s4["t1_mkt_t"] < 1.3)
    if not ms4.any():
        return t2, t2e
    t2_add = p3.prepare_tier2_candidates(s4.loc[ms4], "Abn_1s", ctx["prev_all"], ctx["mkt_amt_t"], ctx["ice_3d_max"], min_amt_t=0.0, sub_prio=0.0)
    have = set(zip(t2["buy_date"].astype(str).str[:10], t2["code6"].astype(str).str.zfill(6)))
    t2_add = t2_add[~t2_add.apply(lambda r: (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)) in have, axis=1)]
    return pd.concat([t2, t2_add], ignore_index=True), pd.concat([t2e, t2_add], ignore_index=True)


def op_w1_rule(d: pd.DataFrame, rule: str, pen: float | None = None) -> pd.DataFrame:
    if rule == "3to4_zt20eq1":
        return _adj(d, "s_3to4", d["zt_cnt_pre20"] == 1, pen if pen is not None else -6.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")
    if rule == "2to3_shallow_slow":
        return _adj(d, "s_2to3", (d["ret_pre20"] >= 0.20) & (d["dd20_hl"] > -0.10), pen if pen is not None else -8.0, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")
    if rule == "L1_stepup20_gt5":
        return _adj(d, "s_20cm_l1_lowopen", d["stepup_20d"] > 0.05, pen if pen is not None else -6.0, 70.0)
    if rule == "1to2_nozt15":
        return _adj(d, "s_1to2", (d["zt_cnt_pre20"] == 0) & (d["ret_pre20"] >= 0.15), pen if pen is not None else -35.0, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")
    return d


def op_w9_l1_bonus(v2: pd.DataFrame, v3: pd.DataFrame, ve: pd.DataFrame, aux: dict[str, Any], ctx: dict[str, Any], mode: str, pts: float = 3.0) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    w9 = aux["w9_df"]
    l1 = w9[(w9["sid"] == "s_20cm_l1_lowopen") & w9["gates_active"].astype(bool)].copy()
    sc = l1["score_oh3"].to_numpy(float)
    if mode == "dp2_flip":
        dp2 = l1["d_p2_siph"].fillna(0.0).to_numpy(float)
        sc_new = sc - dp2 + np.where(dp2 < 0.0, pts, 0.0)
    elif mode == "pre20zt_pb":
        m_hit = (l1["zt_cnt_pre20"].fillna(0) >= 1) & (l1["post_zt_cum_ret_20d"].fillna(99.0) <= 0.0)
        sc_new = sc + np.where(m_hit, pts, 0.0)
    else:
        return v2, v3, ve
    pass_new = sc_new >= 70.0
    l1["score"] = sc_new
    sub_ok = l1.loc[pass_new].sort_values(["buy_date", "score", "tie_amt_bps", "code6"], ascending=[True, False, False, True]).drop_duplicates(["buy_date"], keep="first")
    tmpl = v3[v3["sid"] == "s_20cm_l1_lowopen"].iloc[0].to_dict()
    def _swap(d: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
        out = d[d["sid"] != "s_20cm_l1_lowopen"].copy()
        s = sub_ok[(sub_ok["buy_date"].astype(str) >= lo) & (sub_ok["buy_date"].astype(str) <= hi)]
        if s.empty:
            return out.reset_index(drop=True)
        adds = []
        for r in s.to_dict("records"):
            rec = dict(tmpl)
            rec.update({
                "buy_date": str(r["buy_date"])[:10], "sig_date": str(r["sig_date"])[:10], "t0_date": str(r["sig_date"])[:10],
                "buy_hhmm": int(r.get("buy_hhmm", 925)), "exit_date": str(r["exit_date"])[:10], "exit_hhmm": int(r.get("exit_hhmm", 1500)),
                "code6": str(r["code6"]).zfill(6), "name": str(r.get("name", "")), "score": float(r["score"]),
                "net_ret": float(r["net_ret_080"]), "is_untrig": bool(r.get("is_untrig", False)),
                "mtm_pairs_json": str(r["mtm_pairs_json"]), "tie_amt_bps": float(r.get("tie_amt_bps", 0.0) or 0.0),
                "legs_json": np.nan, "leg_details": np.nan, "days_since_peak_60d": float(r.get("days_since_peak_60d", 0.0) or 0.0),
            })
            adds.append(rec)
        add_df = pd.DataFrame(adds)
        for c in out.columns:
            if c not in add_df.columns:
                add_df[c] = np.nan
        return pd.concat([out, add_df[out.columns]], ignore_index=True)
    return _swap(v2, "2021-11-16", "2024-12-31"), _swap(v3, "2025-02-13", ctx["cal_l"][-1]), _swap(ve, "2026-01-05", ctx["cal_26"][-1])


def load_w2_astock2_helper() -> dict[str, Any]:
    w2p = str(RD_S62 / "w2_astock2_scoring_system")
    if w2p not in sys.path:
        sys.path.insert(0, w2p)
    from _w2_common import build_daily_track_signals  # noqa: E402
    from _w2_s61_sim import tag_s61_df  # noqa: E402
    from step2b_cashfill_and_standalone import _make_cashfill_rank_fn, _inject_marked_promo  # noqa: E402
    _, daily_sig, l3_info, code_to_l3 = build_daily_track_signals()
    pool_2y = pickle.load(open(RD_S62 / "w2_astock2_scoring_system/_cache/w2_scored_pools_2y.pkl", "rb"))["pool"]
    return {
        "daily_sig": daily_sig, "l3_info": l3_info, "code_to_l3": code_to_l3,
        "tag_fn": tag_s61_df, "mk_rk_fn": _make_cashfill_rank_fn, "inj_fn": _inject_marked_promo, "pool_2y": pool_2y,
    }
