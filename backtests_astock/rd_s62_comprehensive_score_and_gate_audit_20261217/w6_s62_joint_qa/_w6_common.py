#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w6_common.py — Unified S6.2 simulator, OH3 transform, and metric extractor."""
from __future__ import annotations

import json, os, pickle, sys
from pathlib import Path
from typing import Any, Callable
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_S62 = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217"
RD_OH3 = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
OUT = RD_S62 / "w6_s62_joint_qa"

for _p in (RD_PREV, RD_OH3 / "w4_portfolio_ablation_and_qa"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402
from _qa_s61_variants import _adj, _r_3to4, _r_l1  # noqa: E402
from step3_final_joint_check import _r_1to2_qs  # noqa: E402


def apply_oh3(d: pd.DataFrame) -> pd.DataFrame:
    return _r_l1(_r_3to4(_r_1to2_qs(d), "pos20_cc"), "pen4")


def load_base_ctx(extra_codes: set[str] | None = None) -> dict[str, Any]:
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    cal_h, cal_l, cal_26 = [str(d) for d in s5["cal_h"]], [str(d) for d in s5["cal_l"]], [str(d) for d in s6["cal_2026"]]
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()

    fdf = pd.read_parquet(RD_OH3 / "s61_overhead_features_all.parquet")
    fdf["buy_date"] = fdf["buy_date"].astype(str).str[:10]
    fdf["code6"] = fdf["code6"].astype(str).str.zfill(6)
    fmap = {(str(r.strategy_id), r.buy_date, r.code6): r._asdict() for r in fdf.itertuples(index=False)}

    w1f = pd.read_parquet(RD_S62 / "w1_prezt_bad_pattern_penalties/w1_prezt_features.parquet")
    w1f["buy_date"] = w1f["buy_date"].astype(str).str[:10]
    w1f["code6"] = w1f["code6"].astype(str).str.zfill(6)
    if "stepup_20d" not in w1f.columns and "post_zt_cum_ret_20d" in w1f.columns:
        w1f["stepup_20d"] = w1f["post_zt_cum_ret_20d"]
    w1map = {(str(r.strategy_id), r.buy_date, r.code6): r._asdict() for r in w1f.itertuples(index=False)}

    def _att(pool: pd.DataFrame) -> pd.DataFrame:
        d = pool.copy()
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)
        d["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(r.buy_date, ""), np.nan)) for r in d.itertuples(index=False)]
        for c in ("dd20_hl", "dd60_hl", "pos20_cc", "pos20_hl", "runup_20d_hl", "overhead_amt_ratio_20d", "overhead_amt_ratio_60d", "days_since_peak_60d"):
            d[c] = [fmap.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan) for r in d.itertuples(index=False)]
        for c in ("zt_cnt_pre20", "ret_pre20", "stepup_20d", "post_zt_cum_ret_20d", "bias20_pre"):
            d[c] = [w1map.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan) for r in d.itertuples(index=False)]
        return d

    v2_p0, v3_p0, ve_p0 = _att(pools["v2_plus_a"]), _att(pools["v3_plus_a"]), _att(pools["v3_ext"])
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)

    all_codes = set(v2_p0["code6"]) | set(v3_p0["code6"]) | set(ve_p0["code6"]) | set(t2_ext["code6"]) | (extra_codes or set())
    for lj in pd.concat([v2_p0["legs_json"], v3_p0["legs_json"], ve_p0["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map({str(c).zfill(6) for c in all_codes}, min_date="2021-01-01")
    return {
        "cal_h": cal_h, "cal_l": cal_l, "cal_26": cal_26, "prev_all": prev_all,
        "mkt_amt_t": mkt_amt_t, "ice_3d_max": ice_3d_max, "hs300_map": hs300_map,
        "zdjk_fn": zdjk_fn, "rk_fn": rk_fn, "stk_map": stk_map, "fmap": fmap,
        "v2_p0": v2_p0, "v3_p0": v3_p0, "ve_p0": ve_p0, "t2_abn": t2_abn, "t2_ext": t2_ext,
    }
