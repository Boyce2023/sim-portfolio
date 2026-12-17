#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_refine_checks.py — Test s_1to2 (dd20<-35 or dd20<-25 & runup20>=25) and s_3to4 pos20 sensitivity in S6.1."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
RD_DIR = CUR.parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
for _p in (RD_PREV, CUR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402
from _qa_s61_variants import _adj, _veto, _r_3to4, _r_l1  # noqa: E402


def _r_1to2_trap(d: pd.DataFrame, ru_thr: float = 0.25, pen_mid: float = -30.0, pen_deep: float = -50.0) -> pd.DataFrame:
    m_deep = d["dd20_hl"] < -0.35
    m_mid = (d["dd20_hl"] >= -0.35) & (d["dd20_hl"] < -0.25) & (d["runup_20d_hl"] >= ru_thr)
    pen = pd.Series(0.0, index=d.index)
    pen[m_mid] = pen_mid
    pen[m_deep] = pen_deep
    return _adj(d, "s_1to2", m_deep | m_mid, pen, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")


def main() -> None:
    s5, s6 = pickle.load(open(p3.S5_CACHE, "rb")), pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    cal_h, cal_l, cal_26 = s5["cal_h"], s5["cal_l"], [str(d) for d in s6["cal_2026"]]
    prev_all, mkt_amt_t = {**s5["prev_all"], **s6["prev_all"]}, {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max, hs300_map = {**s5["ice_3d_max"], **s6["ice_3d_max"]}, {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()

    fdf = pd.read_parquet(RD_DIR / "s61_overhead_features_all.parquet", columns=["strategy_id", "buy_date", "code6", "dd20_hl", "dd60_hl", "pos20_cc", "pos20_hl", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"])
    fmap = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in fdf.itertuples(index=False)}
    def _att(pool):
        d = pool.copy(); d["buy_date"] = d["buy_date"].astype(str).str[:10]; d["code6"] = d["code6"].astype(str).str.zfill(6)
        for c in ("dd20_hl", "dd60_hl", "pos20_cc", "pos20_hl", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"):
            d[c] = [fmap.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan) for r in d.itertuples(index=False)]
        return d
    v2_b, v3_b, v3_e = _att(pools["v2_plus_a"]), _att(pools["v3_plus_a"]), _att(pools["v3_ext"])
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)
    import json
    all_codes = set(v2_b["code6"]) | set(v3_b["code6"]) | set(v3_e["code6"]) | set(t2_ext["code6"])
    for lj in pd.concat([v2_b["legs_json"], v3_b["legs_json"], v3_e["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")
    r2_ref = p3.run_s6_forward_mirror(v2_b, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_ref = p3.run_s6_forward_mirror(v3_b, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    hi_l = str(cal_l[-1])

    tests = [
        ("1to2_Trap_ru25_p30_50", lambda d: _r_1to2_trap(d, 0.25, -30.0, -50.0)),
        ("1to2_Trap_ru30_p30_50", lambda d: _r_1to2_trap(d, 0.30, -30.0, -50.0)),
        ("1to2_Trap_ru25_Veto", lambda d: _veto(d, "s_1to2", (d["dd20_hl"] < -0.35) | ((d["dd20_hl"] < -0.25) & (d["runup_20d_hl"] >= 0.25)))),
        ("3to4_pos20cc_045", lambda d: _adj(d, "s_3to4", d["dd20_hl"].between(-0.25, -0.10) & (d["pos20_cc"] <= 0.45), -15.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("3to4_pos20cc_052", lambda d: _adj(d, "s_3to4", d["dd20_hl"].between(-0.25, -0.10) & (d["pos20_cc"] <= 0.52), -15.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("3to4_pos20cc_050_oh50", lambda d: _adj(d, "s_3to4", d["dd20_hl"].between(-0.25, -0.10) & (d["pos20_cc"] <= 0.50) & (d["overhead_amt_ratio_20d"] >= 0.50), -15.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("Joint_1to2Trap25_3to4_L1", lambda d: _r_l1(_r_3to4(_r_1to2_trap(d, 0.25, -30.0, -50.0), "pos20_cc"), "pen4")),
    ]
    rows = []
    for tag, fn in tests:
        v2f, v3f, vef = fn(v2_b), fn(v3_b), fn(v3_e)
        r2 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        lk2 = p3.strip_luck_vs_ref(v2_b, r2_ref["tdf"], v2f, t2_abn, r2, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_abn)
        lk3 = p3.strip_luck_vs_ref(v3_b, r3_ref["tdf"], v3f, t2_abn, r3, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
        p2, p3p = p3._compute_perf(r2["cal"], r2["dr"], r2["c300"], "2021-11-16", "2024-12-31"), p3._compute_perf(r3["cal"], r3["dr"], r3["c300"], "2025-02-13", hi_l)
        c2, c3 = p3._compute_perf(lk2["res_casc"]["cal"], lk2["res_casc"]["dr"], lk2["res_casc"]["c300"], "2021-11-16", "2024-12-31"), p3._compute_perf(lk3["res_casc"]["cal"], lk3["res_casc"]["dr"], lk3["res_casc"]["c300"], "2025-02-13", hi_l)
        pe = p3._compute_perf(re["cal"], re["dr"], re["c300"], "2026-01-05", cal_26[-1])
        dew5 = p3._dew_stats(v2f, v3f, t2_abn, "2021-11-16", hi_l, 120.0)["dew_avg%"]
        print(f"[{tag:26s}] M2={p2['nav']:9.1f}x(c={c2['nav']:9.1f}x,mdd={p2['mdd%']}%) | M3={p3p['nav']:9.1f}x(c={c3['nav']:9.1f}x,mdd={p3p['mdd%']}%) | Ext26={pe['nav']:6.1f}x | DEW5={dew5:.3f}%")
        rows.append({"tag": tag, "m2": p2["nav"], "m2_casc": c2["nav"], "m2_mdd": p2["mdd%"], "m3": p3p["nav"], "m3_casc": c3["nav"], "m3_mdd": p3p["mdd%"], "ext26": pe["nav"], "dew5": dew5})
    pd.DataFrame(rows).to_csv(CUR / "qa_s61_refine_checks.csv", index=False)


if __name__ == "__main__":
    main()