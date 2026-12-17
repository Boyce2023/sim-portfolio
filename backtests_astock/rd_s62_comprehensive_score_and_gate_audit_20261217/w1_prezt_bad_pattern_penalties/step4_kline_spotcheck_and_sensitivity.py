#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_kline_spotcheck_and_sensitivity.py — ±25% perturbation table + 12-trade raw K-line zero-error spot check."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))
import step3_w1_nonlinear_penalty_and_s61 as s3  # noqa: E402
import step3_portfolio_ablation as p3  # noqa: E402


def run_perturbation_suite() -> pd.DataFrame:
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(s3.RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    cal_h, cal_l, cal_26 = s5["cal_h"], s5["cal_l"], [str(d) for d in s6["cal_2026"]]
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()

    fdf = pd.read_parquet(s3.FEAT_PQ, columns=["strategy_id", "buy_date", "code6"] + s3.PREZT_COLS)
    fmap = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in fdf.itertuples(index=False)}
    v2_fj = s3.apply_fjoint(s3.attach_prezt_feats(pools["v2_plus_a"], fmap))
    v3_fj = s3.apply_fjoint(s3.attach_prezt_feats(pools["v3_plus_a"], fmap))
    ve_fj = s3.apply_fjoint(s3.attach_prezt_feats(pools["v3_ext"], fmap))
    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)

    all_codes = set(v2_fj["code6"]) | set(v3_fj["code6"]) | set(ve_fj["code6"]) | set(t2_ext["code6"])
    for lj in pd.concat([v2_fj["legs_json"], v3_fj["legs_json"], ve_fj["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")
    r2_ref = p3.run_s6_forward_mirror(v2_fj, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_ref = p3.run_s6_forward_mirror(v3_fj, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

    cases = [
        ("F_Joint_Ref", lambda d: d.copy()),
        # 3to4 ZT20==1 perturbations
        ("P_3to4_ZT1_Pen5", lambda d: s3._r_3to4_zt1(d, -5.0)),
        ("P_3to4_ZT1_Pen6", lambda d: s3._r_3to4_zt1(d, -6.0)),
        ("P_3to4_ZT1_Pen7", lambda d: s3._r_3to4_zt1(d, -7.0)),
        ("P_3to4_ZT1_Pen10", lambda d: s3._r_3to4_zt1(d, -10.0)),
        ("P_3to4_ZT1_Pen15", lambda d: s3._r_3to4_zt1(d, -15.0)),
        # L1 StepUp20 perturbations
        ("P_L1_SU20_3.5pct_P4", lambda d: s3._r_l1_stepup(d, 20, 0.035, -4.0)),
        ("P_L1_SU20_5.0pct_P6", lambda d: s3._r_l1_stepup(d, 20, 0.050, -6.0)),
        ("P_L1_SU20_6.5pct_P6", lambda d: s3._r_l1_stepup(d, 20, 0.065, -6.0)),
        ("P_L1_SU20_5.0pct_P8", lambda d: s3._r_l1_stepup(d, 20, 0.050, -8.0)),
        # 2to3 ShallowPBSlow perturbations
        ("P_2to3_SlowPB_15pct_m8_P8", lambda d: s3._adj(d, "s_2to3", (d["ret_pre20"] >= 0.15) & (d["dd20_hl"] > -0.08), -8.0, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")),
        ("P_2to3_SlowPB_20pct_m10_P6", lambda d: s3._adj(d, "s_2to3", (d["ret_pre20"] >= 0.20) & (d["dd20_hl"] > -0.10), -6.0, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")),
        ("P_2to3_SlowPB_20pct_m10_P8", lambda d: s3._adj(d, "s_2to3", (d["ret_pre20"] >= 0.20) & (d["dd20_hl"] > -0.10), -8.0, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")),
        ("P_2to3_SlowPB_25pct_m12_P10", lambda d: s3._adj(d, "s_2to3", (d["ret_pre20"] >= 0.25) & (d["dd20_hl"] > -0.12), -10.0, 90.0, 96.0, "2to3_S(>=96)", "2to3_A(90-95)")),
        # 1to2 NoZTSlow perturbations
        ("P_1to2_NZ_12pct_P25", lambda d: s3._r_1to2_noztslow(d, 0.12, -25.0)),
        ("P_1to2_NZ_15pct_P35", lambda d: s3._r_1to2_noztslow(d, 0.15, -35.0)),
        ("P_1to2_NZ_18pct_P35", lambda d: s3._r_1to2_noztslow(d, 0.18, -35.0)),
    ]
    hi_l = str(cal_l[-1])
    rows = []
    for nm, fn in cases:
        v2f, v3f, vef = fn(v2_fj), fn(v3_fj), fn(ve_fj)
        r2 = p3.run_s6_forward_mirror(v2f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        lk2 = p3.strip_luck_vs_ref(v2_fj, r2_ref["tdf"], v2f, t2_abn, r2, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, "plan_A", ref_t2_df=t2_abn) if nm != "F_Joint_Ref" else None
        lk3 = p3.strip_luck_vs_ref(v3_fj, r3_ref["tdf"], v3f, t2_abn, r3, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn) if nm != "F_Joint_Ref" else None
        p2 = p3._compute_perf(r2["cal"], r2["dr"], r2["c300"], "2021-11-16", "2024-12-31")
        p3_ = p3._compute_perf(r3["cal"], r3["dr"], r3["c300"], "2025-02-13", hi_l)
        c2 = p3._compute_perf(lk2["res_casc"]["cal"], lk2["res_casc"]["dr"], lk2["res_casc"]["c300"], "2021-11-16", "2024-12-31")["nav"] if lk2 else p2["nav"]
        c3 = p3._compute_perf(lk3["res_casc"]["cal"], lk3["res_casc"]["dr"], lk3["res_casc"]["c300"], "2025-02-13", hi_l)["nav"] if lk3 else p3_["nav"]
        pe = p3._compute_perf(re["cal"], re["dr"], re["c300"], "2026-01-05", cal_26[-1])["nav"]
        dew5 = p3._dew_stats(v2f, v3f, t2_abn, "2021-11-16", hi_l, 120.0)
        rows.append({
            "case": nm, "m2_nav120": p2["nav"], "m2_casc120": c2, "m2_mdd%": p2["mdd%"],
            "m3_nav120": p3_["nav"], "m3_casc120": c3, "m3_mdd%": p3_["mdd%"],
            "ext26_nav120": pe, "dew_5y_avg%": dew5["dew_avg%"], "dew_5y_nav": dew5["dew_nav"],
        })
    res = pd.DataFrame(rows)
    res.to_csv(CUR / "w1_perturbation_table.csv", index=False)
    print(res.to_string(index=False))
    return res


def run_kline_spotcheck() -> pd.DataFrame:
    """Independently recompute pre-ZT features from raw stock_flow_chip_pit.parquet on 12 core cases."""
    df = pd.read_parquet(s3.FEAT_PQ)
    df["buy_date"] = df["buy_date"].astype(str).str[:10]
    df["ws_date"] = df["ws_date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)

    targets = [
        ("s_3to4", "2025-10-15", "002208"),   # 合肥城建 stepup>5% & zt20=1
        ("s_3to4", "2025-08-20", "002272"),   # 川润股份 stepup>5% & zt20=1
        ("s_3to4", "2022-09-29", "002084"),   # 海鸥住工 zt20=1 washout
        ("s_3to4", "2025-02-13", "000785"),   # 居然智家 zt20=1 washout
        ("s_4to5", "2025-10-27", "002748"),   # 世龙实业
        ("s_4to5", "2026-04-01", "002361"),   # 神剑股份
        ("s_high", "2025-02-13", "000818"),   # 航锦科技
        ("s_20cm_l1_lowopen", "2024-05-31", "300637"),  # 扬帆新材 stepup>5%
        ("s_20cm_l1_lowopen", "2026-07-02", "300481"),  # 濮阳惠成 stepup>5%
        ("s_20cm_l4_v11", "2025-09-24", "301421"),      # 波长光电
        ("s_20cm_l2_inst", "2026-01-19", "688362"),     # 甬矽电子
        ("s_2to3", "2022-04-20", "600062"),             # 华润双鹤 shallow PB slow
        ("s_1to2", "2026-01-19", "603216"),             # 梦天家居 NoZT slow climb
    ]
    codes = sorted({t[2] for t in targets})
    sfc = pq.read_table(
        SFC_PQ,
        columns=["date", "code6", "open", "high", "low", "close", "adj_close", "qfq_factor", "turn_pct", "is_zt"],
        filters=[("code6", "in", codes)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last")

    out_rows = []
    for sid, bd, c6 in targets:
        row = df[(df["strategy_id"] == sid) & (df["buy_date"] == bd) & (df["code6"] == c6)]
        assert len(row) == 1, f"Missing target {(sid, bd, c6)}"
        r = row.iloc[0]
        ws_dt = str(r["ws_date"])

        g = sfc[sfc["code6"] == c6].reset_index(drop=True)
        idx = int(g.index[g["date"] == ws_dt][0])
        qf = np.where(g["qfq_factor"].to_numpy(float) > 0, g["qfq_factor"].to_numpy(float), 1.0)
        ac = np.where(g["adj_close"].to_numpy(float) > 0, g["adj_close"].to_numpy(float), g["close"].to_numpy(float) / qf)
        ah = g["high"].to_numpy(float) / qf
        al = g["low"].to_numpy(float) / qf
        trn = g["turn_pct"].fillna(0.0).to_numpy(float)
        iz = g["is_zt"].fillna(False).to_numpy(bool)

        ret_pre5 = float(ac[idx] / ac[idx - 5] - 1.0)
        ret_pre20 = float(ac[idx] / ac[idx - 20] - 1.0)
        bias20 = float(ac[idx] / np.mean(ac[idx - 19 : idx + 1]) - 1.0)
        sum_turn20 = float(np.sum(trn[idx - 19 : idx + 1]))
        zt20 = int(np.sum(iz[idx - 19 : idx + 1]))
        dd20_hl = float(ac[idx] / np.max(ah[idx - 19 : idx + 1]) - 1.0)
        z_idx = [j for j in range(idx - 19, idx + 1) if iz[j]]
        post_zt20 = float(ac[idx] / ac[z_idx[-1]] - 1.0) if z_idx else np.nan

        checks = {
            "ret_pre5": abs(ret_pre5 - float(r["ret_pre5"])),
            "ret_pre20": abs(ret_pre20 - float(r["ret_pre20"])),
            "bias20_pre": abs(bias20 - float(r["bias20_pre"])),
            "sum_turn_pre20": abs(sum_turn20 - float(r["sum_turn_pre20"])),
            "zt_cnt_pre20": abs(zt20 - int(r["zt_cnt_pre20"])),
            "dd20_hl": abs(dd20_hl - float(r["dd20_hl"])),
            "post_zt_cum_ret_20d": 0.0 if (np.isnan(post_zt20) and pd.isna(r["post_zt_cum_ret_20d"])) else abs(post_zt20 - float(r["post_zt_cum_ret_20d"])),
        }
        max_err = max(checks.values())
        assert max_err < 1e-6, f"K-line mismatch on {(sid, bd, c6)}: {checks}"
        out_rows.append({
            "strategy_id": sid, "buy_date": bd, "ws_date": ws_dt, "code6": c6, "name": r["name"],
            "ret_pre5": round(ret_pre5, 6), "ret_pre20": round(ret_pre20, 6), "bias20_pre": round(bias20, 6),
            "sum_turn_pre20": round(sum_turn20, 4), "zt_cnt_pre20": zt20, "dd20_hl": round(dd20_hl, 6),
            "post_zt_cum_ret_20d": round(post_zt20, 6) if np.isfinite(post_zt20) else np.nan,
            "net_ret_120": round(float(r["net_ret_120"]), 6),
            "max_abs_err": float(f"{max_err:.2e}"),
        })

    out = pd.DataFrame(out_rows)
    out.to_csv(CUR / "w1_kline_spotcheck.csv", index=False)
    print(f"\n=== K-line Spot-Check ({len(out)} trades, max_err={out['max_abs_err'].max():.2e}) ===")
    print(out.to_string(index=False))
    return out


def main() -> None:
    t0 = time.time()
    run_perturbation_suite()
    run_kline_spotcheck()
    print(f"[Step 4 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
