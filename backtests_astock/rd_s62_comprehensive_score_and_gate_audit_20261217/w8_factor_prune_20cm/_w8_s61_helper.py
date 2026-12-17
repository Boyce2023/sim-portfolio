#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w8_s61_helper.py — S6.1 single-slot mirror + Luck-Strip + Top-2 Win Trim helper for W8."""
from __future__ import annotations

import json
import pickle
import sys
from typing import Any

import numpy as np
import pandas as pd

from _w8_common import OH_PQ, POOLS_PKL, S5_CACHE, S6_CACHE, SIM

RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
RD_OH3 = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217/w4_portfolio_ablation_and_qa"
for _p in (RD_PREV, RD_OH3):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402
from step2_s61_joint_ablation_and_sensitivity import attach_feats  # noqa: E402
from _qa_s61_variants import _r_1to2_c, _r_3to4, _r_l1  # noqa: E402


def load_s61_context(use_oh3: bool = False, extra_codes: set[str] | None = None) -> dict[str, Any]:
    s5 = pickle.load(open(S5_CACHE, "rb"))
    s6 = pickle.load(open(S6_CACHE, "rb"))
    pools = pickle.load(open(POOLS_PKL, "rb"))
    cal_h, cal_l = s5["cal_h"], s5["cal_l"]
    cal_26 = [str(d) for d in s6["cal_2026"]]
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()

    fdf = pd.read_parquet(OH_PQ, columns=["strategy_id", "buy_date", "code6", "dd20_hl", "dd60_hl", "pos20_cc", "pos20_hl", "overhead_amt_ratio_60d", "days_since_peak_60d"])
    fmap = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in fdf.itertuples(index=False)}
    v2_b = attach_feats(pools["v2_plus_a"], fmap, mkt_amt_t, prev_all)
    v3_b = attach_feats(pools["v3_plus_a"], fmap, mkt_amt_t, prev_all)
    v3_e = attach_feats(pools["v3_ext"], fmap, mkt_amt_t, prev_all)
    if use_oh3:
        oh3_fn = lambda d: _r_l1(_r_3to4(_r_1to2_c(d), "pos20_cc"), "pen4")
        v2_b, v3_b, v3_e = oh3_fn(v2_b), oh3_fn(v3_b), oh3_fn(v3_e)

    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)

    all_codes = set(v2_b["code6"]) | set(v3_b["code6"]) | set(v3_e["code6"]) | set(t2_ext["code6"]) | (extra_codes or set())
    for lj in pd.concat([v2_b["legs_json"], v3_b["legs_json"], v3_e["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")
    return {
        "v2_b": v2_b, "v3_b": v3_b, "v3_e": v3_e, "t2_abn": t2_abn, "t2_ext": t2_ext,
        "cal_h": cal_h, "cal_l": cal_l, "cal_26": cal_26, "prev_all": prev_all,
        "mkt_amt_t": mkt_amt_t, "hs300_map": hs300_map, "zdjk_fn": zdjk_fn, "rk_fn": rk_fn,
        "stk_map": stk_map, "fmap": fmap,
    }


def to_s61_rows(df_sub: pd.DataFrame, sid: str, ref_cols: list[str]) -> pd.DataFrame:
    if df_sub.empty:
        return pd.DataFrame(columns=ref_cols)
    tier_m = {"s_20cm_l4_v11": "L4_V11_DeepOpen", "s_20cm_l2_inst": "L2_Inst", "s_20cm_l1_lowopen": "L1_LowOpen"}
    d = df_sub.copy()
    d["_rk"] = d["score"].astype(float) + (d["l2_tiebreak_bonus"].fillna(0.0).astype(float) if sid == "s_20cm_l2_inst" else 0.0)
    d = d.sort_values(["buy_date", "_rk", "tie_amt_bps", "code6"], ascending=[True, False, False, True], kind="mergesort")
    d = d.drop_duplicates(["buy_date"], keep="first").drop(columns=["_rk"]).copy()
    d["buy_hhmm"] = 925
    d["is_untrig"] = False
    d["is_wide"] = False
    d["prio"] = 13.0
    d["strategy"] = sid.replace("s_", "")
    d["tier"] = tier_m[sid]
    d["leg"] = tier_m[sid]
    d["legs_json"] = None
    for c in ref_cols:
        if c not in d.columns:
            d[c] = np.nan
    return d[ref_cols].copy()
