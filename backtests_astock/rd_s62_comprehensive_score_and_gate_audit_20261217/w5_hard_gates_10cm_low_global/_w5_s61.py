#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w5_s61.py — Shared S6.1 (P0 & F_Joint) portfolio evaluator with Luck-Strip & Top-2 trim."""
from __future__ import annotations

import json, os, pickle, sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
RD_OH = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
W4_QA = RD_OH / "w4_portfolio_ablation_and_qa"
for _p in (RD_PREV, W4_QA):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402
from _qa_s61_variants import _adj, _r_3to4, _r_l1  # noqa: E402


def apply_f_joint(d: pd.DataFrame) -> pd.DataFrame:
    m = (d["dd20_hl"] < -0.35) | (
        (d["dd20_hl"] < -0.25) & (d["runup_20d_hl"] >= 0.25) & (d["overhead_amt_ratio_20d"] >= 0.85)
    )
    d1 = _adj(d, "s_1to2", m, -45.0, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")
    return _r_l1(_r_3to4(d1, "pos20_cc"), "pen4")


def load_s61_ctx(extra_codes: set[str] | None = None) -> dict[str, Any]:
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    fdf = pd.read_parquet(
        RD_OH / "s61_overhead_features_all.parquet",
        columns=["strategy_id", "buy_date", "code6", "dd20_hl", "dd60_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"],
    )
    fmap = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in fdf.itertuples(index=False)}

    def _att(pool: pd.DataFrame) -> pd.DataFrame:
        d = pool.copy()
        d["buy_date"] = d["buy_date"].astype(str).str[:10]
        d["code6"] = d["code6"].astype(str).str.zfill(6)
        for c in ("dd20_hl", "dd60_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"):
            d[c] = [fmap.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan) for r in d.itertuples(index=False)]
        return d

    v2_b, v3_b, v3_e = _att(pools["v2_plus_a"]), _att(pools["v3_plus_a"]), _att(pools["v3_ext"])
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)

    all_codes = set(v2_b["code6"]) | set(v3_b["code6"]) | set(v3_e["code6"]) | set(t2_ext["code6"])
    if extra_codes:
        all_codes |= {str(c).zfill(6) for c in extra_codes}
    for lj in pd.concat([v2_b["legs_json"], v3_b["legs_json"], v3_e["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()
    r2_p0 = p3.run_s6_forward_mirror(v2_b, t2_abn, stk_map, rk_fn, s5["cal_h"], prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_p0 = p3.run_s6_forward_mirror(v3_b, t2_abn, stk_map, rk_fn, s5["cal_l"], prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    v2_fj, v3_fj, ve_fj = apply_f_joint(v2_b), apply_f_joint(v3_b), apply_f_joint(v3_e)
    r2_fj = p3.run_s6_forward_mirror(v2_fj, t2_abn, stk_map, rk_fn, s5["cal_h"], prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_fj = p3.run_s6_forward_mirror(v3_fj, t2_abn, stk_map, rk_fn, s5["cal_l"], prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    return {
        "cal_h": s5["cal_h"], "cal_l": s5["cal_l"], "cal_26": [str(d) for d in s6["cal_2026"]],
        "prev_all": prev_all, "mkt_amt_t": mkt_amt_t, "ice_3d_max": ice_3d_max, "hs300_map": hs300_map,
        "v2_p0": v2_b, "v3_p0": v3_b, "ve_p0": v3_e, "v2_fj": v2_fj, "v3_fj": v3_fj, "ve_fj": ve_fj,
        "t2_abn": t2_abn, "t2_ext": t2_ext, "stk_map": stk_map, "zdjk_fn": zdjk_fn, "rk_fn": rk_fn,
        "r2_p0": r2_p0, "r3_p0": r3_p0, "r2_fj": r2_fj, "r3_fj": r3_fj,
    }


def eval_s61_one(
    ctx: dict[str, Any], tag: str, base_kind: str,
    v2f: pd.DataFrame, v3f: pd.DataFrame, vef: pd.DataFrame,
    t2_abn: pd.DataFrame | None = None, t2_ext: pd.DataFrame | None = None,
    do_top2_trim: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    t2a = ctx["t2_abn"] if t2_abn is None else t2_abn
    t2e = ctx["t2_ext"] if t2_ext is None else t2_ext
    stk, rk, prev, hs = ctx["stk_map"], ctx["rk_fn"], ctx["prev_all"], ctx["hs300_map"]
    cal_h, cal_l, cal_26 = ctx["cal_h"], ctx["cal_l"], ctx["cal_26"]
    zdjk, mkt_t = ctx["zdjk_fn"], ctx["mkt_amt_t"]
    r2_80 = p3.run_s6_forward_mirror(v2f, t2a, stk, rk, cal_h, prev, hs, 80.0, 30.0, "plan_A")
    r3_80 = p3.run_s6_forward_mirror(v3f, t2a, stk, rk, cal_l, prev, hs, 80.0, 30.0, "plan_A", zdjk_fn=zdjk, apply_u1_zdjk=True, mkt_amt_map=mkt_t)
    r2_120 = p3.run_s6_forward_mirror(v2f, t2a, stk, rk, cal_h, prev, hs, 120.0, 30.0, "plan_A")
    r3_120 = p3.run_s6_forward_mirror(v3f, t2a, stk, rk, cal_l, prev, hs, 120.0, 30.0, "plan_A", zdjk_fn=zdjk, apply_u1_zdjk=True, mkt_amt_map=mkt_t)
    re_80 = p3.run_s6_forward_mirror(vef, t2e, stk, rk, cal_26, prev, hs, 80.0, 30.0, "plan_A", zdjk_fn=zdjk, apply_u1_zdjk=True, mkt_amt_map=mkt_t)
    re_120 = p3.run_s6_forward_mirror(vef, t2e, stk, rk, cal_26, prev, hs, 120.0, 30.0, "plan_A", zdjk_fn=zdjk, apply_u1_zdjk=True, mkt_amt_map=mkt_t)

    cal5 = np.concatenate([r2_120["cal"], r3_120["cal"]])
    c3_5 = np.concatenate([r2_120["c300"], r3_120["c300"]])
    dr80 = np.concatenate([r2_80["dr"], r3_80["dr"]])
    dr120 = np.concatenate([r2_120["dr"], r3_120["dr"]])
    tdf = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)

    ref_v2, ref_r2 = (ctx["v2_p0"], ctx["r2_p0"]["tdf"]) if base_kind == "P0" else (ctx["v2_fj"], ctx["r2_fj"]["tdf"])
    ref_v3, ref_r3 = (ctx["v3_p0"], ctx["r3_p0"]["tdf"]) if base_kind == "P0" else (ctx["v3_fj"], ctx["r3_fj"]["tdf"])
    is_base = tag.startswith("00_BASE")
    lk2 = None if is_base else p3.strip_luck_vs_ref(ref_v2, ref_r2, v2f, t2a, r2_120, stk, rk, cal_h, prev, hs, 120.0, "plan_A", ref_t2_df=ctx["t2_abn"])
    lk3 = None if is_base else p3.strip_luck_vs_ref(ref_v3, ref_r3, v3f, t2a, r3_120, stk, rk, cal_l, prev, hs, 120.0, "plan_A", zdjk_fn=zdjk, apply_u1_zdjk=True, mkt_amt_map=mkt_t, ref_t2_df=ctx["t2_abn"])

    hi_l = str(cal_l[-1])
    wins = [("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_l), ("5Y", "2021-11-16", hi_l), ("2026", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l)]
    rows, diffs = [], []
    for wn, lo, hi in wins:
        p80, p120 = p3._compute_perf(cal5, dr80, c3_5, lo, hi), p3._compute_perf(cal5, dr120, c3_5, lo, hi)
        st = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
        dew = p3._dew_stats(v2f, v3f, t2a, lo, hi, 120.0)
        casc_nav = p120["nav"]
        if (not is_base) and wn in ("M2_IS", "M3_OOS"):
            rc = (lk2 if wn == "M2_IS" else lk3)["res_casc"]
            casc_nav = p3._compute_perf(rc["cal"], rc["dr"], rc["c300"], lo, hi)["nav"]
        top2_nav = np.nan
        if do_top2_trim and wn in ("M2_IS", "M3_OOS") and not st.empty:
            tk2 = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in st.nlargest(2, "net_ret").itertuples()}
            rx = p3.run_s6_forward_mirror(v2f if wn == "M2_IS" else v3f, t2a, stk, rk, cal_h if wn == "M2_IS" else cal_l, prev, hs, 120.0, 30.0, "plan_A", zdjk_fn=zdjk if wn == "M3_OOS" else None, apply_u1_zdjk=(wn == "M3_OOS"), mkt_amt_map=mkt_t, blocked_keys=tk2)
            top2_nav = p3._compute_perf(rx["cal"], rx["dr"], rx["c300"], lo, hi)["nav"]
        rows.append({
            "base": base_kind, "variant": tag, "window": wn, "n_tr": len(st),
            "wr120%": round((st["net_ret"] > 0).mean() * 100.0, 1) if len(st) else 0.0,
            "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc_nav, "top2trim_120x": top2_nav,
            "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"], "c300_x": p120["c300_x"], "ex300_120x": p120["ex300_x"], "ex300_120pp": p120["ex300_pp"], **dew,
        })
    pe80, pe120 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", cal_26[-1]), p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", cal_26[-1])
    rows.append({
        "base": base_kind, "variant": tag, "window": "Ext26", "n_tr": len(re_120["tdf"]),
        "wr120%": round((re_120["tdf"]["net_ret"] > 0).mean() * 100.0, 1) if len(re_120["tdf"]) else 0.0,
        "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": pe120["nav"], "top2trim_120x": np.nan,
        "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"], "c300_x": pe120["c300_x"], "ex300_120x": pe120["ex300_x"], "ex300_120pp": pe120["ex300_pp"], **p3._dew_stats(v2f, vef, t2e, "2026-01-05", cal_26[-1], 120.0),
    })
    if not is_base:
        for ep, lk in (("M2", lk2), ("M3", lk3)):
            diffs.append({
                "base": base_kind, "variant": tag, "epoch": ep,
                "drop_n": lk["drop_n"], "add_n": lk["add_n"], "swap_n": lk["swap_n"], "unlock_n": lk["unlock_n"], "casc_n": lk["casc_n"],
                "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][0]}:{lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]),
                "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][0]}:{lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"]),
            })
    return rows, diffs
