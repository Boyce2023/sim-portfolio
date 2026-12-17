#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_w1_nonlinear_penalty_and_s61.py — Nonlinear pre-ZT penalty single-strat + S6.1 + Luck-Strip + Top-2 Trim + BH-FDR."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD_S61 = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
QA_DIR = RD_S61 / "w4_portfolio_ablation_and_qa"
for _p in (RD_PREV, QA_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402
from _qa_s61_variants import _adj, _veto, _r_3to4, _r_l1  # noqa: E402

FEAT_PQ = CUR / "w1_prezt_features.parquet"

PREZT_COLS = [
    "dd20_hl", "dd60_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d",
    "ret_pre5", "ret_pre10", "ret_pre20", "ret_pre30",
    "runup_pre10_hl", "runup_pre20_hl", "yang_ratio_10d", "yang_ratio_20d",
    "up_days_ratio_10d", "up_days_ratio_20d", "bias20_pre", "sum_turn_pre10", "sum_turn_pre20",
    "zt_cnt_pre10", "zt_cnt_pre20", "max_consec_zt_pre20",
    "post_zt_cum_ret_10d", "post_zt_cum_ret_20d",
]


def apply_fjoint(d: pd.DataFrame) -> pd.DataFrame:
    m12 = (d["dd20_hl"] < -0.35) | ((d["dd20_hl"] < -0.25) & (d["runup_20d_hl"] >= 0.25) & (d["overhead_amt_ratio_20d"] >= 0.85))
    out = _adj(d, "s_1to2", m12, -45.0, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")
    out = _r_3to4(out, "pos20_cc", -0.25, -0.10, -15.0)
    out = _r_l1(out, "pen4")
    return out


def _r_3to4_zt1(d: pd.DataFrame, pts: float) -> pd.DataFrame:
    return _adj(d, "s_3to4", d["zt_cnt_pre20"] == 1, pts, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")


def _r_3to4_zt1_nonlin(d: pd.DataFrame, p_wo: float = -8.0, p_up: float = -18.0) -> pd.DataFrame:
    m = d["zt_cnt_pre20"] == 1
    pen = pd.Series(np.where(d["post_zt_cum_ret_20d"].fillna(-1.0) > 0.0, p_up, p_wo), index=d.index)
    return _adj(d, "s_3to4", m, pen, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")


def _r_3to4_stepup(d: pd.DataFrame, thr: float = 0.05, pts: float = -15.0, ztmax: int = 99) -> pd.DataFrame:
    m = (d["zt_cnt_pre20"] >= 1) & (d["zt_cnt_pre20"] <= ztmax) & (d["post_zt_cum_ret_20d"] > thr)
    return _adj(d, "s_3to4", m, pts, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")


def _r_l1_stepup(d: pd.DataFrame, w: int = 20, thr: float = 0.05, pts: float = -6.0) -> pd.DataFrame:
    zc = f"zt_cnt_pre{w}"
    pc = f"post_zt_cum_ret_{w}d"
    m = (d[zc] >= 1) & (d[pc] > thr)
    return _adj(d, "s_20cm_l1_lowopen", m, pts, 70.0)


def _r_l1_slow0_10(d: pd.DataFrame, lo: float = 0.0, hi: float = 0.10, pts: float = -6.0) -> pd.DataFrame:
    return _adj(d, "s_20cm_l1_lowopen", d["ret_pre20"].between(lo, hi, inclusive="both"), pts, 70.0)


def _r_l4_stepup10(d: pd.DataFrame, thr: float = 0.05, pts: float = -8.0) -> pd.DataFrame:
    m = (d["zt_cnt_pre10"] >= 1) & (d["post_zt_cum_ret_10d"] > thr)
    return _adj(d, "s_20cm_l4_v11", m, pts, 70.0)


def _r_2to3_yang(d: pd.DataFrame, thr: float = 0.65, pts: float = -8.0) -> pd.DataFrame:
    return _adj(d, "s_2to3", d["yang_ratio_20d"] >= thr, pts, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")


def _r_2to3_updays(d: pd.DataFrame, thr: float = 0.60, pts: float = -8.0) -> pd.DataFrame:
    return _adj(d, "s_2to3", d["up_days_ratio_20d"] >= thr, pts, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")


def _r_2to3_slow_or_step(d: pd.DataFrame, pts: float = -8.0) -> pd.DataFrame:
    m = ((d["ret_pre20"] >= 0.20) & (d["dd20_hl"] > -0.10)) | ((d["zt_cnt_pre20"] >= 1) & (d["post_zt_cum_ret_20d"] > 0.05))
    return _adj(d, "s_2to3", m, pts, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")


def _r_2to3_highturn(d: pd.DataFrame, thr: float = 120.0, pts: float = -6.0) -> pd.DataFrame:
    return _adj(d, "s_2to3", d["sum_turn_pre20"] >= thr, pts, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")


def _r_1to2_noztslow(d: pd.DataFrame, thr: float = 0.15, pts: float = -30.0) -> pd.DataFrame:
    m = (d["zt_cnt_pre20"] == 0) & (d["ret_pre20"] >= thr)
    return _adj(d, "s_1to2", m, pts, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")


def _r_uni_stepup20(d: pd.DataFrame, thr: float = 0.05, sc: float = 1.0) -> pd.DataFrame:
    out = _r_1to2_noztslow(d, 0.15, -30.0 * sc)
    out = _r_3to4_stepup(out, thr, -15.0 * sc)
    out = _adj(out, "s_2to3", (out["zt_cnt_pre20"] >= 1) & (out["post_zt_cum_ret_20d"] > thr), -10.0 * sc, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")
    out = _r_l1_stepup(out, 20, thr, -6.0 * sc)
    return out


def get_w1_rules() -> list[tuple[str, Callable[[pd.DataFrame], pd.DataFrame]]]:
    return [
        ("R0_Identity", lambda d: d.copy()),
        # s_3to4
        ("R1_3to4_ZT20eq1_Pen10", lambda d: _r_3to4_zt1(d, -10.0)),
        ("R2_3to4_ZT20eq1_Pen15", lambda d: _r_3to4_zt1(d, -15.0)),
        ("R3_3to4_ZT20eq1_Pen20", lambda d: _r_3to4_zt1(d, -20.0)),
        ("R4_3to4_ZT20eq1_Hard", lambda d: _veto(d, "s_3to4", d["zt_cnt_pre20"] == 1)),
        ("R5_3to4_ZT20eq1_NonlinStep", lambda d: _r_3to4_zt1_nonlin(d, -8.0, -18.0)),
        ("R6_3to4_StepUp20gt5_Pen15", lambda d: _r_3to4_stepup(d, 0.05, -15.0)),
        ("R7_3to4_StepUp20gt0_ZTle2_Pen15", lambda d: _r_3to4_stepup(d, 0.0, -15.0, ztmax=2)),
        # s_20cm_l1_lowopen
        ("R8_L1_StepUp20gt5_Pen4", lambda d: _r_l1_stepup(d, 20, 0.05, -4.0)),
        ("R9_L1_StepUp20gt5_Pen6", lambda d: _r_l1_stepup(d, 20, 0.05, -6.0)),
        ("R10_L1_StepUp20gt5_Pen8", lambda d: _r_l1_stepup(d, 20, 0.05, -8.0)),
        ("R11_L1_StepUp10gt5_Pen6", lambda d: _r_l1_stepup(d, 10, 0.05, -6.0)),
        ("R12_L1_Slow0_10_Pen6", lambda d: _r_l1_slow0_10(d, 0.0, 0.10, -6.0)),
        # s_20cm_l4_v11
        ("R13_L4_StepUp10gt5_Pen8", lambda d: _r_l4_stepup10(d, 0.05, -8.0)),
        # s_2to3
        ("R14_2to3_Yang20ge65_Pen8", lambda d: _r_2to3_yang(d, 0.65, -8.0)),
        ("R15_2to3_Updays20ge60_Pen8", lambda d: _r_2to3_updays(d, 0.60, -8.0)),
        ("R16_2to3_SlowOrStep_Pen8", lambda d: _r_2to3_slow_or_step(d, -8.0)),
        ("R17_2to3_HighTurn20ge120_Pen6", lambda d: _r_2to3_highturn(d, 120.0, -6.0)),
        # s_1to2
        ("R18_1to2_NoZTSlow15_Pen25", lambda d: _r_1to2_noztslow(d, 0.15, -25.0)),
        ("R19_1to2_NoZTSlow15_Pen35", lambda d: _r_1to2_noztslow(d, 0.15, -35.0)),
        ("R20_1to2_NoZTSlow20_Pen30", lambda d: _r_1to2_noztslow(d, 0.20, -30.0)),
        # Joint combos
        ("C1_3to4ZT1P15_1to2NZ15P35", lambda d: _r_1to2_noztslow(_r_3to4_zt1(d, -15.0), 0.15, -35.0)),
        ("C2_3to4ZT1P15_L1StepP6", lambda d: _r_l1_stepup(_r_3to4_zt1(d, -15.0), 20, 0.05, -6.0)),
        ("C3_3to4ZT1P15_L1Slow_1to2NZ", lambda d: _r_1to2_noztslow(_r_l1_slow0_10(_r_3to4_zt1(d, -15.0), 0.0, 0.10, -6.0), 0.15, -35.0)),
        ("C4_3to4ZT1NL_L1StepP6_1to2NZ", lambda d: _r_1to2_noztslow(_r_l1_stepup(_r_3to4_zt1_nonlin(d, -8.0, -18.0), 20, 0.05, -6.0), 0.15, -35.0)),
        ("C5_Uni_StepUp20gt5", lambda d: _r_uni_stepup20(d, 0.05, 1.0)),
    ]


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return q
    pv = p[ok]
    m = len(pv)
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out_ok = np.empty_like(pv)
    out_ok[order] = adj
    q[ok] = out_ok
    return q


def run_fdr_on_buckets() -> None:
    b = pd.read_csv(CUR / "w1_strategy_buckets_is_oos.csv")
    # Compute BH-FDR within ALL_5Y across primary+secondary strategies for non-BASE buckets with N>=5
    sub = b[(b["window"] == "ALL_5Y") & (b["feature"] != "BASE") & (b["group"].isin(["s_3to4", "s_4to5", "s_high", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_2to3", "s_1to2"])) & (b["N"] >= 4)].copy()
    sub["q_bh_welch"] = bh_fdr(sub["p_welch"].to_numpy(float))
    sub["q_bh_mw"] = bh_fdr(sub["p_mw"].to_numpy(float))
    sub.sort_values(["p_welch", "q_bh_welch"]).to_csv(CUR / "w1_fdr_audit.csv", index=False)
    print(f"BH-FDR audit: total tests N>=4 = {len(sub)}, p<=0.05 = {(sub['p_welch']<=0.05).sum()}, q_bh<=0.20 = {(sub['q_bh_welch']<=0.20).sum()}")
    print(sub[sub["q_bh_welch"] <= 0.30][["group", "feature", "bucket", "N", "WR_120", "avg_120", "p_welch", "q_bh_welch"]].head(20).to_string(index=False))


def eval_single_strat_and_top2_trim(df_feat: pd.DataFrame) -> pd.DataFrame:
    """Evaluate every rule on target single strategy (on top of F_Joint) with Top-2 Win Trim."""
    base_fj = apply_fjoint(df_feat.rename(columns={"strategy_id": "sid", "orig_score": "score", "orig_tier": "tier"}))
    thr_map = {"s_1to2": 304.8, "s_2to3": 90.0, "s_3to4": 90.0, "s_4to5": 114.0, "s_high": 88.0, "s_20cm_l4_v11": 70.0, "s_20cm_l2_inst": 70.0, "s_20cm_l1_lowopen": 70.0}
    rows = []
    rule_targets = {
        "R1_3to4_ZT20eq1_Pen10": "s_3to4", "R2_3to4_ZT20eq1_Pen15": "s_3to4", "R3_3to4_ZT20eq1_Pen20": "s_3to4",
        "R4_3to4_ZT20eq1_Hard": "s_3to4", "R5_3to4_ZT20eq1_NonlinStep": "s_3to4",
        "R6_3to4_StepUp20gt5_Pen15": "s_3to4", "R7_3to4_StepUp20gt0_ZTle2_Pen15": "s_3to4",
        "R8_L1_StepUp20gt5_Pen4": "s_20cm_l1_lowopen", "R9_L1_StepUp20gt5_Pen6": "s_20cm_l1_lowopen",
        "R10_L1_StepUp20gt5_Pen8": "s_20cm_l1_lowopen", "R11_L1_StepUp10gt5_Pen6": "s_20cm_l1_lowopen",
        "R12_L1_Slow0_10_Pen6": "s_20cm_l1_lowopen", "R13_L4_StepUp10gt5_Pen8": "s_20cm_l4_v11",
        "R14_2to3_Yang20ge65_Pen8": "s_2to3", "R15_2to3_Updays20ge60_Pen8": "s_2to3",
        "R16_2to3_SlowOrStep_Pen8": "s_2to3", "R17_2to3_HighTurn20ge120_Pen6": "s_2to3",
        "R18_1to2_NoZTSlow15_Pen25": "s_1to2", "R19_1to2_NoZTSlow15_Pen35": "s_1to2", "R20_1to2_NoZTSlow20_Pen30": "s_1to2",
    }
    rules_dict = dict(get_w1_rules())
    for rname, sid in rule_targets.items():
        fn = rules_dict[rname]
        b_sub = base_fj[base_fj["sid"] == sid].copy()
        a_sub = fn(b_sub)
        kept_keys = set(zip(a_sub["buy_date"], a_sub["code6"]))
        dropped = b_sub[~b_sub.apply(lambda r: (r["buy_date"], r["code6"]) in kept_keys, axis=1)]
        for wn, wlo, whi in [("ALL_5Y", "2021-01-01", "2026-12-31"), ("IS_21_24", "2021-01-01", "2024-12-31"), ("OOS_25_26", "2025-01-01", "2026-12-31"), ("Y2026", "2026-01-01", "2026-12-31")]:
            bw = b_sub[(b_sub["buy_date"] >= wlo) & (b_sub["buy_date"] <= whi)]
            aw = a_sub[(a_sub["buy_date"] >= wlo) & (a_sub["buy_date"] <= whi)]
            dw = dropped[(dropped["buy_date"] >= wlo) & (dropped["buy_date"] <= whi)]
            # Top-2 win trim on both base and kept
            bw_t2 = bw.sort_values("net_ret_120").iloc[:-2] if len(bw) > 4 else bw
            aw_t2 = aw.sort_values("net_ret_120").iloc[:-2] if len(aw) > 4 else aw
            rows.append({
                "rule": rname, "sid": sid, "window": wn,
                "base_N": len(bw), "base_WR": round(float((bw["net_ret_120"] > 0).mean() * 100), 1) if len(bw) else np.nan,
                "base_120": round(float(bw["net_ret_120"].mean() * 100), 3) if len(bw) else np.nan,
                "keep_N": len(aw), "keep_WR": round(float((aw["net_ret_120"] > 0).mean() * 100), 1) if len(aw) else np.nan,
                "keep_080": round(float(aw["net_ret_080"].mean() * 100), 3) if len(aw) else np.nan,
                "keep_120": round(float(aw["net_ret_120"].mean() * 100), 3) if len(aw) else np.nan,
                "drop_N": len(dw), "drop_WR": round(float((dw["net_ret_120"] > 0).mean() * 100), 1) if len(dw) else np.nan,
                "drop_120": round(float(dw["net_ret_120"].mean() * 100), 3) if len(dw) else np.nan,
                "delta_120": round(float(aw["net_ret_120"].mean() - bw["net_ret_120"].mean()) * 100, 3) if (len(aw) and len(bw)) else np.nan,
                "base_t2_120": round(float(bw_t2["net_ret_120"].mean() * 100), 3) if len(bw_t2) else np.nan,
                "keep_t2_120": round(float(aw_t2["net_ret_120"].mean() * 100), 3) if len(aw_t2) else np.nan,
                "delta_t2_120": round(float(aw_t2["net_ret_120"].mean() - bw_t2["net_ret_120"].mean()) * 100, 3) if (len(aw_t2) and len(bw_t2)) else np.nan,
            })
    out = pd.DataFrame(rows)
    out.to_csv(CUR / "w1_single_strategy_rule_ablation.csv", index=False)
    return out


def attach_prezt_feats(df_pool: pd.DataFrame, fmap: dict) -> pd.DataFrame:
    d = df_pool.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    for c in PREZT_COLS:
        d[c] = [fmap.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan) for r in d.itertuples(index=False)]
    return d


def run_s61_ablation() -> None:
    t0 = time.time()
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    cal_h, cal_l = s5["cal_h"], s5["cal_l"]
    cal_26 = [str(d) for d in s6["cal_2026"]]
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()

    fdf = pd.read_parquet(FEAT_PQ, columns=["strategy_id", "buy_date", "code6"] + PREZT_COLS)
    fmap = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in fdf.itertuples(index=False)}
    v2_b = attach_prezt_feats(pools["v2_plus_a"], fmap)
    v3_b = attach_prezt_feats(pools["v3_plus_a"], fmap)
    v3_e = attach_prezt_feats(pools["v3_ext"], fmap)

    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)

    all_codes = set(v2_b["code6"]) | set(v3_b["code6"]) | set(v3_e["code6"]) | set(t2_ext["code6"])
    for lj in pd.concat([v2_b["legs_json"], v3_b["legs_json"], v3_e["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")

    r2_p0_ref = p3.run_s6_forward_mirror(v2_b, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_p0_ref = p3.run_s6_forward_mirror(v3_b, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

    v2_fj, v3_fj, ve_fj = apply_fjoint(v2_b), apply_fjoint(v3_b), apply_fjoint(v3_e)
    r2_fj_ref = p3.run_s6_forward_mirror(v2_fj, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_fj_ref = p3.run_s6_forward_mirror(v3_fj, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

    hi_l = str(cal_l[-1])
    wins = [("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_l), ("5Y", "2021-11-16", hi_l), ("2026", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l)]

    rows, diffs = [], []
    # Run each W1 rule on BOTH P0 and F_Joint bases (skip R0 on F_Joint? No, include R0 on both!)
    for base_tag, bv2, bv3, bve, r2_ref, r3_ref in [
        ("F_Joint", v2_fj, v3_fj, ve_fj, r2_fj_ref, r3_fj_ref),
        ("P0_Base", v2_b, v3_b, v3_e, r2_p0_ref, r3_p0_ref),
    ]:
        # On P0_Base, run R0 + key individual & combo rules to avoid redundant slow runs while checking both bases
        rule_list = get_w1_rules() if base_tag == "F_Joint" else [
            x for x in get_w1_rules()
            if x[0] in ("R0_Identity", "R2_3to4_ZT20eq1_Pen15", "R5_3to4_ZT20eq1_NonlinStep", "R6_3to4_StepUp20gt5_Pen15",
                        "R9_L1_StepUp20gt5_Pen6", "R12_L1_Slow0_10_Pen6", "R13_L4_StepUp10gt5_Pen8",
                        "R14_2to3_Yang20ge65_Pen8", "R15_2to3_Updays20ge60_Pen8", "R16_2to3_SlowOrStep_Pen8",
                        "R19_1to2_NoZTSlow15_Pen35", "C1_3to4ZT1P15_1to2NZ15P35", "C2_3to4ZT1P15_L1StepP6",
                        "C3_3to4ZT1P15_L1Slow_1to2NZ", "C4_3to4ZT1NL_L1StepP6_1to2NZ", "C5_Uni_StepUp20gt5")
        ]
        for rname, fn in rule_list:
            v2f, v3f, vef = fn(bv2), fn(bv3), fn(bve)
            r2_80 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
            r3_80 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
            r2_120 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
            r3_120 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
            re_80 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
            re_120 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

            cal5, c3_5 = np.concatenate([r2_120["cal"], r3_120["cal"]]), np.concatenate([r2_120["c300"], r3_120["c300"]])
            dr80, dr120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
            tdf = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)

            lk2 = p3.strip_luck_vs_ref(bv2, r2_ref["tdf"], v2f, t2_abn, r2_120, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_abn) if rname != "R0_Identity" else None
            lk3 = p3.strip_luck_vs_ref(bv3, r3_ref["tdf"], v3f, t2_abn, r3_120, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn) if rname != "R0_Identity" else None

            for wn, lo, hi in wins:
                p80, p120 = p3._compute_perf(cal5, dr80, c3_5, lo, hi), p3._compute_perf(cal5, dr120, c3_5, lo, hi)
                st = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
                dew = p3._dew_stats(v2f, v3f, t2_abn, lo, hi, 120.0)
                casc_nav = p120["nav"]
                if rname != "R0_Identity" and wn in ("M2_IS", "M3_OOS"):
                    rc = (lk2 if wn == "M2_IS" else lk3)["res_casc"]
                    casc_nav = p3._compute_perf(rc["cal"], rc["dr"], rc["c300"], lo, hi)["nav"]
                rows.append({
                    "base": base_tag, "variant": rname, "window": wn,
                    "n_tr": len(st), "wr120%": round((st["net_ret"] > 0).mean() * 100, 1) if len(st) else 0.0,
                    "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc_nav,
                    "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"],
                    "c300_x": p120["c300_x"], "ex300_120pp": p120["ex300_pp"], **dew,
                })
            pe80 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", cal_26[-1])
            pe120 = p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", cal_26[-1])
            rows.append({
                "base": base_tag, "variant": rname, "window": "Ext26",
                "n_tr": len(re_120["tdf"]), "wr120%": round((re_120["tdf"]["net_ret"] > 0).mean() * 100, 1),
                "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": pe120["nav"],
                "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"],
                "c300_x": pe120["c300_x"], "ex300_120pp": pe120["ex300_pp"],
                **p3._dew_stats(v2f, vef, t2_ext, "2026-01-05", cal_26[-1], 120.0),
            })
            if rname != "R0_Identity":
                for ep, lk in (("M2", lk2), ("M3", lk3)):
                    diffs.append({
                        "base": base_tag, "variant": rname, "epoch": ep,
                        "drop_n": lk["drop_n"], "add_n": lk["add_n"], "casc_n": lk["casc_n"],
                        "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][0]}:{lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]),
                        "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][0]}:{lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"]),
                    })
            m2r = next(r for r in rows if r["base"] == base_tag and r["variant"] == rname and r["window"] == "M2_IS")
            m3r = next(r for r in rows if r["base"] == base_tag and r["variant"] == rname and r["window"] == "M3_OOS")
            print(f"[{base_tag:7s}|{rname:30s}] M2={m2r['nav_120x']:9.1f}x(casc={m2r['casc_120x']:9.1f}x,mdd={m2r['mdd_120%']}%) | M3={m3r['nav_120x']:9.1f}x(casc={m3r['casc_120x']:9.1f}x,mdd={m3r['mdd_120%']}%) | Ext26={pe120['nav']:6.1f}x", flush=True)

    pd.DataFrame(rows).to_csv(CUR / "w1_s61_portfolio_ablation.csv", index=False)
    pd.DataFrame(diffs).to_csv(CUR / "w1_s61_trade_diffs.csv", index=False)
    print(f"[W1 Step 3 DONE in {time.time()-t0:.1f}s]")


def main() -> None:
    run_fdr_on_buckets()
    df_feat = pd.read_parquet(FEAT_PQ)
    df_feat["buy_date"] = df_feat["buy_date"].astype(str).str[:10]
    df_feat["code6"] = df_feat["code6"].astype(str).str.zfill(6)
    s_res = eval_single_strat_and_top2_trim(df_feat)
    print("\n=== Single-Strategy Rule Ablation (ALL_5Y / IS / OOS) ===")
    print(s_res[s_res["window"].isin(["ALL_5Y", "IS_21_24", "OOS_25_26"])][["rule", "sid", "window", "base_120", "keep_N", "keep_120", "drop_N", "drop_120", "delta_120", "delta_t2_120"]].to_string(index=False))
    run_s61_ablation()


if __name__ == "__main__":
    main()
