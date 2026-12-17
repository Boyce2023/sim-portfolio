#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s61_joint_ablation_and_sensitivity.py — Full S6.1 cross-strategy ablation + Luck-Strip + sensitivity."""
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
from _qa_s61_variants import get_variants  # noqa: E402


def attach_feats(df_pool: pd.DataFrame, fmap: dict, mkt_amt_t: dict, prev_all: dict) -> pd.DataFrame:
    d = df_pool.copy()
    d["buy_date"] = d["buy_date"].astype(str).str[:10]
    d["code6"] = d["code6"].astype(str).str.zfill(6)
    d["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(r.buy_date, ""), np.nan)) for r in d.itertuples(index=False)]
    cols = ["dd20_hl", "dd60_hl", "pos20_cc", "pos20_hl", "overhead_amt_ratio_60d", "days_since_peak_60d"]
    for c in cols:
        d[c] = [fmap.get((str(r.sid), r.buy_date, r.code6), {}).get(c, np.nan) for r in d.itertuples(index=False)]
    return d


def main() -> None:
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

    fdf = pd.read_parquet(RD_DIR / "s61_overhead_features_all.parquet", columns=["strategy_id", "buy_date", "code6", "dd20_hl", "dd60_hl", "pos20_cc", "pos20_hl", "overhead_amt_ratio_60d", "days_since_peak_60d"])
    fmap = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in fdf.itertuples(index=False)}
    v2_b = attach_feats(pools["v2_plus_a"], fmap, mkt_amt_t, prev_all)
    v3_b = attach_feats(pools["v3_plus_a"], fmap, mkt_amt_t, prev_all)
    v3_e = attach_feats(pools["v3_ext"], fmap, mkt_amt_t, prev_all)
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)

    all_codes = set(v2_b["code6"]) | set(v3_b["code6"]) | set(v3_e["code6"]) | set(t2_ext["code6"])
    import json
    for lj in pd.concat([v2_b["legs_json"], v3_b["legs_json"], v3_e["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")

    r2_ref = p3.run_s6_forward_mirror(v2_b, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_ref = p3.run_s6_forward_mirror(v3_b, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    hi_l = str(cal_l[-1])
    wins = [("M2_IS", "2021-11-16", "2024-12-31"), ("M3_OOS", "2025-02-13", hi_l), ("5Y", "2021-11-16", hi_l), ("2026", "2026-01-01", hi_l), ("2026H2", "2026-07-01", hi_l)]
    rows, diffs = [], []
    for tag, fn in get_variants():
        v2f, v3f, vef = fn(v2_b), fn(v3_b), fn(v3_e)
        r2_80 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
        r3_80 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        r2_120 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3_120 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re_80 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re_120 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

        cal5, c3_5 = np.concatenate([r2_120["cal"], r3_120["cal"]]), np.concatenate([r2_120["c300"], r3_120["c300"]])
        dr80, dr120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
        tdf = pd.concat([r2_120["tdf"], r3_120["tdf"]], ignore_index=True)

        lk2 = p3.strip_luck_vs_ref(v2_b, r2_ref["tdf"], v2f, t2_abn, r2_120, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_abn) if tag != "P0_S61_Base" else None
        lk3 = p3.strip_luck_vs_ref(v3_b, r3_ref["tdf"], v3f, t2_abn, r3_120, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn) if tag != "P0_S61_Base" else None

        for wn, lo, hi in wins:
            p80, p120 = p3._compute_perf(cal5, dr80, c3_5, lo, hi), p3._compute_perf(cal5, dr120, c3_5, lo, hi)
            st = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
            dew = p3._dew_stats(v2f, v3f, t2_abn, lo, hi, 120.0)
            casc_nav = p120["nav"]
            if tag != "P0_S61_Base" and wn in ("M2_IS", "M3_OOS"):
                rc = (lk2 if wn == "M2_IS" else lk3)["res_casc"]
                casc_nav = p3._compute_perf(rc["cal"], rc["dr"], rc["c300"], lo, hi)["nav"]
            rows.append({"variant": tag, "window": wn, "n_tr": len(st), "wr120%": round((st["net_ret"] > 0).mean() * 100, 1) if len(st) else 0.0, "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc_nav, "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"], "c300_x": p120["c300_x"], "ex300_120pp": p120["ex300_pp"], **dew})
        pe80, pe120 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], "2026-01-05", cal_26[-1]), p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", cal_26[-1])
        rows.append({"variant": tag, "window": "Ext26", "n_tr": len(re_120["tdf"]), "wr120%": round((re_120["tdf"]["net_ret"] > 0).mean() * 100, 1), "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": pe120["nav"], "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"], "c300_x": pe120["c300_x"], "ex300_120pp": pe120["ex300_pp"], **p3._dew_stats(v2f, vef, t2_ext, "2026-01-05", cal_26[-1], 120.0)})
        if tag != "P0_S61_Base":
            for ep, lk in (("M2", lk2), ("M3", lk3)):
                diffs.append({"variant": tag, "epoch": ep, "drop_n": lk["drop_n"], "add_n": lk["add_n"], "casc_n": lk["casc_n"], "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][0]}:{lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]), "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][0]}:{lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"])})
        m2r = next(r for r in rows if r["variant"] == tag and r["window"] == "M2_IS")
        m3r = next(r for r in rows if r["variant"] == tag and r["window"] == "M3_OOS")
        print(f"[{tag:30s}] M2={m2r['nav_120x']:9.1f}x(casc={m2r['casc_120x']:9.1f}x,mdd={m2r['mdd_120%']}%) | M3={m3r['nav_120x']:9.1f}x(casc={m3r['casc_120x']:9.1f}x,mdd={m3r['mdd_120%']}%) | Ext26={pe120['nav']:6.1f}x", flush=True)

    pd.DataFrame(rows).to_csv(CUR / "qa_s61_joint_ablation.csv", index=False)
    pd.DataFrame(diffs).to_csv(CUR / "qa_s61_joint_diffs.csv", index=False)
    print(f"[QA Step 2 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()