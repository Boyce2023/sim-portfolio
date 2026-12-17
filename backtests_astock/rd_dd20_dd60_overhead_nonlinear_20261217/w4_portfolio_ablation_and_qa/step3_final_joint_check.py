#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_final_joint_check.py — Final verified S6.1 matrix (80/120bps, Calmar, HS300, DEW, Luck-Strip) for approved rules."""
from __future__ import annotations

import json, os, pickle, sys, time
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


def _r_1to2_qs(d: pd.DataFrame) -> pd.DataFrame:
    m = (d["dd20_hl"] < -0.35) | ((d["dd20_hl"] < -0.25) & (d["runup_20d_hl"] >= 0.25) & (d["overhead_amt_ratio_20d"] >= 0.85))
    return _adj(d, "s_1to2", m, -45.0, 304.8, 340.0, "1to2_S(>=340)", "1to2_A(304.8-339.9)")


def main() -> None:
    s5, s6 = pickle.load(open(p3.S5_CACHE, "rb")), pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    cal_h, cal_l, cal_26 = s5["cal_h"], s5["cal_l"], [str(d) for d in s6["cal_2026"]]
    prev_all, mkt_amt_t = {**s5["prev_all"], **s6["prev_all"]}, {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max, hs300_map = {**s5["ice_3d_max"], **s6["ice_3d_max"]}, {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()
    fdf = pd.read_parquet(RD_DIR / "s61_overhead_features_all.parquet", columns=["strategy_id", "buy_date", "code6", "dd20_hl", "dd60_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"])
    fmap = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in fdf.itertuples(index=False)}
    def _att(pool):
        d = pool.copy(); d["buy_date"] = d["buy_date"].astype(str).str[:10]; d["code6"] = d["code6"].astype(str).str.zfill(6)
        for c in ("dd20_hl", "dd60_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"):
            d[c] = [fmap.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan) for r in d.itertuples(index=False)]
        return d
    v2_b, v3_b, v3_e = _att(pools["v2_plus_a"]), _att(pools["v3_plus_a"]), _att(pools["v3_ext"])
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)
    all_codes = set(v2_b["code6"]) | set(v3_b["code6"]) | set(v3_e["code6"]) | set(t2_ext["code6"])
    for lj in pd.concat([v2_b["legs_json"], v3_b["legs_json"], v3_e["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")
    r2_ref = p3.run_s6_forward_mirror(v2_b, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_ref = p3.run_s6_forward_mirror(v3_b, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    hi_l = str(cal_l[-1])
    wins = [("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_l), ("5Y", "2021-11-16", hi_l), ("2026H2", "2026-07-01", hi_l)]
    variants = [
        ("F_1to2_QingshanTrap_Pen45", _r_1to2_qs),
        ("F_Joint_1to2QS_3to4_L1Pen4", lambda d: _r_l1(_r_3to4(_r_1to2_qs(d), "pos20_cc"), "pen4")),
        ("F_Joint_1to2QS_3to4_L1D60DD60P10", lambda d: _r_l1(_r_3to4(_r_1to2_qs(d), "pos20_cc"), "d60_dd60_pen10")),
    ]
    rows = []
    for tag, fn in variants:
        v2f, v3f, vef = fn(v2_b), fn(v3_b), fn(v3_e)
        r2_80, r3_80 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A"), p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        r2_120, r3_120 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A"), p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re_80, re_120 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t), p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        lk2 = p3.strip_luck_vs_ref(v2_b, r2_ref["tdf"], v2f, t2_abn, r2_120, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_abn)
        lk3 = p3.strip_luck_vs_ref(v3_b, r3_ref["tdf"], v3f, t2_abn, r3_120, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
        cal5, c3_5, dr80, dr120 = np.concatenate([r2_120["cal"], r3_120["cal"]]), np.concatenate([r2_120["c300"], r3_120["c300"]]), np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
        tdf = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)
        for wn, lo, hi in wins:
            p80, p120 = p3._compute_perf(cal5, dr80, c3_5, lo, hi), p3._compute_perf(cal5, dr120, c3_5, lo, hi)
            st = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
            dew = p3._dew_stats(v2f, v3f, t2_abn, lo, hi, 120.0)
            casc = p120["nav"] if wn not in ("M2_IS", "M3_OOS") else p3._compute_perf((lk2 if wn == "M2_IS" else lk3)["res_casc"]["cal"], (lk2 if wn == "M2_IS" else lk3)["res_casc"]["dr"], (lk2 if wn == "M2_IS" else lk3)["res_casc"]["c300"], lo, hi)["nav"]
            rows.append({"variant": tag, "window": wn, "n_tr": len(st), "wr120%": round((st["net_ret"] > 0).mean() * 100, 1), "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc, "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"], "c300_x": p120["c300_x"], "ex300_120pp": p120["ex300_pp"], **dew})
        pe80, pe120 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", cal_26[-1]), p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", cal_26[-1])
        rows.append({"variant": tag, "window": "Ext26", "n_tr": len(re_120["tdf"]), "wr120%": round((re_120["tdf"]["net_ret"] > 0).mean() * 100, 1), "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": pe120["nav"], "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"], "c300_x": pe120["c300_x"], "ex300_120pp": pe120["ex300_pp"], **p3._dew_stats(v2f, vef, t2_ext, "2026-01-05", cal_26[-1], 120.0)})
    out = pd.DataFrame(rows)
    out.to_csv(CUR / "qa_s61_final_approved.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()