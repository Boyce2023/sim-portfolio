#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_w2_s61_ablation_and_sensitivity.py — S6.1 single-slot + DEW + Luck-Strip + boundary sensitivity for W2."""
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

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
RD_PREV = SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217"
RD_DIR = SIM / "backtests_astock/rd_dd20_dd60_overhead_nonlinear_20261217"
W1_DIR = RD_DIR / "w1_1to2_2to3_and_features"
OUT_DIR = RD_DIR / "w2_3to4_4to5_high_abn_transient"

for _p in (RD_PREV, W1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import step3_portfolio_ablation as p3  # noqa: E402
import step1_build_overhead_features as s1_feat  # noqa: E402
import _prior_surge_features as psf  # noqa: E402


def attach_ws_overhead_to_pool(
    df_pool: pd.DataFrame,
    feat_map: dict[tuple[str, str, str], dict[str, float]],
    stk_map: dict[str, Any],
    prev_all: dict[str, str],
) -> pd.DataFrame:
    d = df_pool.copy()
    dd20, dd60, pos20, oh20 = [], [], [], []
    for r in d.itertuples(index=False):
        sid = str(r.sid)
        bd = str(r.buy_date)[:10]
        c6 = str(r.code6).zfill(6)
        if (sid, bd, c6) in feat_map:
            f = feat_map[(sid, bd, c6)]
            dd20.append(f["dd20_hl"])
            dd60.append(f["dd60_hl"])
            pos20.append(f["pos20_cc"])
            oh20.append(f["overhead_amt_ratio_20d"])
            continue
        if sid not in ("s_3to4", "s_4to5", "s_high"):
            dd20.append(np.nan); dd60.append(np.nan); pos20.append(np.nan); oh20.append(np.nan)
            continue
        sd_raw = getattr(r, "sig_date", None)
        sd = str(sd_raw)[:10] if (sd_raw is not None and pd.notna(sd_raw) and str(sd_raw)[:4].isdigit()) else prev_all.get(bd, "")
        stk = stk_map.get(c6)
        if stk is None or sd not in stk["d2i"]:
            dd20.append(np.nan); dd60.append(np.nan); pos20.append(np.nan); oh20.append(np.nan)
            continue
        i_sig = stk["d2i"][sd]
        ws = psf.find_wave_start_idx(stk, i_sig, sid)
        wf = s1_feat.compute_ws_overhead_features(stk, ws)
        dd20.append(float(wf["dd20_hl"]))
        dd60.append(float(wf["dd60_hl"]))
        pos20.append(float(wf["pos20_cc"]))
        oh20.append(float(wf["overhead_amt_ratio_20d"]))
    d["dd20_hl"] = dd20
    d["dd60_hl"] = dd60
    d["pos20_cc"] = pos20
    d["overhead_amt_ratio_20d"] = oh20
    return d


def adjust_score_and_filter(
    df: pd.DataFrame, sid: str, mask: pd.Series, delta_pts: float, thr: float, s_thr: float, s_tier_name: str, a_tier_name: str
) -> pd.DataFrame:
    d = df.copy()
    hit = (d["sid"] == sid) & mask.fillna(False)
    if not hit.any():
        return d
    d.loc[hit, "score"] = d.loc[hit, "score"].astype(float) + float(delta_pts)
    if thr > 0:
        drop_m = hit & (d["score"].astype(float) < thr)
        d = d[~drop_m].copy().reset_index(drop=True)
        # Re-evaluate tier for remaining hit rows
        hit2 = (d["sid"] == sid) & (d["score"].astype(float) < s_thr) & (d["tier"] == s_tier_name)
        d.loc[hit2, "tier"] = a_tier_name
    return d


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))

    cal_h, cal_l = s5["cal_h"], s5["cal_l"]
    prev_all = {**s5["prev_all"], **s6["prev_all"]}
    mkt_amt_t = {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    ice_3d_max = {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    hs300_map = {**s5["hs300_map"], **s6["hs300_map"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())
    rk_fn = p3.make_rank_fn()

    feat_df = pd.read_parquet(
        RD_DIR / "s61_overhead_features_all.parquet",
        columns=["strategy_id", "buy_date", "code6", "dd20_hl", "dd60_hl", "pos20_cc", "overhead_amt_ratio_20d"],
    )
    feat_map = {
        (str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): {
            "dd20_hl": float(r.dd20_hl), "dd60_hl": float(r.dd60_hl),
            "pos20_cc": float(r.pos20_cc), "overhead_amt_ratio_20d": float(r.overhead_amt_ratio_20d),
        }
        for r in feat_df.itertuples(index=False)
    }

    v2_raw, v3_raw, v3e_raw = pools["v2_plus_a"], pools["v3_plus_a"], pools["v3_ext"]
    extra_codes = set(
        pd.concat([v2_raw, v3_raw, v3e_raw])
        .query("sid in ('s_3to4','s_4to5','s_high')")["code6"]
        .astype(str).str.zfill(6).tolist()
    )
    stk_amt_map = s1_feat.load_stock_series_with_amt(extra_codes)

    v2_base = attach_ws_overhead_to_pool(v2_raw, feat_map, stk_amt_map, prev_all)
    v3_base = attach_ws_overhead_to_pool(v3_raw, feat_map, stk_amt_map, prev_all)
    v3_ext = attach_ws_overhead_to_pool(v3e_raw, feat_map, stk_amt_map, prev_all)
    for d in (v2_base, v3_base, v3_ext):
        d["mkt_t1_T"] = [float(mkt_amt_t.get(prev_all.get(str(r.buy_date)[:10], ""), np.nan)) for r in d.itertuples()]

    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_d4b = pools["t2_d4b_26"].copy()
    t2_ext = pd.concat([t2_abn, t2_d4b], ignore_index=True)

    all_codes = (
        set(v2_base["code6"].astype(str).str.zfill(6))
        | set(v3_base["code6"].astype(str).str.zfill(6))
        | set(v3_ext["code6"].astype(str).str.zfill(6))
        | set(t2_ext["code6"].astype(str).str.zfill(6))
    )
    for lj in pd.concat([v2_base["legs_json"], v3_base["legs_json"], v3_ext["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2021-01-01")

    r2_ref = p3.run_s6_forward_mirror(v2_base, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3_ref = p3.run_s6_forward_mirror(v3_base, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
    cal_26 = [str(d) for d in s6["cal_2026"]]

    def _m34_u01(d: pd.DataFrame, lo: float = -0.25, hi: float = -0.10, pos_max: float = 0.50) -> pd.Series:
        return (d["dd20_hl"] >= lo) & (d["dd20_hl"] <= hi) & (d["pos20_cc"] <= pos_max)

    variants: list[tuple[str, str, Callable[[pd.DataFrame], pd.DataFrame]]] = [
        ("P0_S61_Base", "S6.1基线无新增扣分", lambda d: d.copy()),
        ("W2_34_NoU01_MidDD", "3to4中回撤[-25,-10]&pos20<=0.5取消U01(-5分)", lambda d: adjust_score_and_filter(d, "s_3to4", _m34_u01(d), -5.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("W2_34_MidDD_U01_m10", "3to4中回撤[-25,-10]&pos20<=0.5扣10分", lambda d: adjust_score_and_filter(d, "s_3to4", _m34_u01(d), -10.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("W2_34_MidDD_U01_m15", "3to4中回撤[-25,-10]&pos20<=0.5扣15分", lambda d: adjust_score_and_filter(d, "s_3to4", _m34_u01(d), -15.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("W2_34_MidDD_U01_m20", "3to4中回撤[-25,-10]&pos20<=0.5扣20分", lambda d: adjust_score_and_filter(d, "s_3to4", _m34_u01(d), -20.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("W2_34_HardCut_MidDD_U01", "3to4中回撤[-25,-10]&pos20<=0.5硬切(-99)", lambda d: adjust_score_and_filter(d, "s_3to4", _m34_u01(d), -99.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("W2_34_HardCut_MidDD_All", "3to4中回撤[-25,-10]全硬切(含强股)", lambda d: adjust_score_and_filter(d, "s_3to4", (d["dd20_hl"] >= -0.25) & (d["dd20_hl"] <= -0.10), -99.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("W2_34_Sens_lo28_hi08", "稳健性[-28,-8]&pos20<=0.5硬切", lambda d: adjust_score_and_filter(d, "s_3to4", _m34_u01(d, -0.28, -0.08, 0.50), -99.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("W2_34_Sens_lo22_hi12", "稳健性[-22,-12]&pos20<=0.5硬切", lambda d: adjust_score_and_filter(d, "s_3to4", _m34_u01(d, -0.22, -0.12, 0.50), -99.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("W2_34_Sens_m15_lo28_hi08", "稳健性[-28,-8]&pos20<=0.5扣15分", lambda d: adjust_score_and_filter(d, "s_3to4", _m34_u01(d, -0.28, -0.08, 0.50), -15.0, 90.0, 102.0, "3to4_S(>=102)", "3to4_A(90-101)")),
        ("W2_High_B1_m10", "高标dd20>-10%扣10分(降S/退A)", lambda d: adjust_score_and_filter(d, "s_high", d["dd20_hl"] > -0.10, -10.0, 88.0, 96.0, "high_S(>=96)", "high_A(88-95)")),
        ("W2_High_B1_Cut", "高标dd20>-10%硬切", lambda d: adjust_score_and_filter(d, "s_high", d["dd20_hl"] > -0.10, -99.0, 88.0, 96.0, "high_S(>=96)", "high_A(88-95)")),
        ("W2_4to5_MidDD_Cut", "反事实测试:四进五[-25,-10]硬切", lambda d: adjust_score_and_filter(d, "s_4to5", (d["dd20_hl"] >= -0.25) & (d["dd20_hl"] <= -0.10), -99.0, 114.0, 999.0, "4to5", "4to5")),
    ]

    hi_l = str(cal_l[-1])
    rows, diffs = [], []
    for tag, desc, fn in variants:
        v2_f, v3_f, v3e_f = fn(v2_base), fn(v3_base), fn(v3_ext)
        r2_80 = p3.run_s6_forward_mirror(v2_f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 80.0, 30.0, "plan_A")
        r3_80 = p3.run_s6_forward_mirror(v3_f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        r2_120 = p3.run_s6_forward_mirror(v2_f, t2_abn, stk_map, rk_fn, cal_h, prev_all, hs300_map, 120.0, 30.0, "plan_A")
        r3_120 = p3.run_s6_forward_mirror(v3_f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re_120 = p3.run_s6_forward_mirror(v3e_f, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

        m2_120 = p3._compute_perf(r2_120["cal"], r2_120["dr"], r2_120["c300"], "2021-11-16", "2024-12-31")
        m3_120 = p3._compute_perf(r3_120["cal"], r3_120["dr"], r3_120["c300"], "2025-02-13", hi_l)
        cal5 = np.concatenate([r2_120["cal"], r3_120["cal"]])
        c3_5 = np.concatenate([r2_120["c300"], r3_120["c300"]])
        dr5_80, dr5_120 = np.concatenate([r2_80["dr"], r3_80["dr"]]), np.concatenate([r2_120["dr"], r3_120["dr"]])
        p5_80 = p3._compute_perf(cal5, dr5_80, c3_5, "2021-11-16", hi_l)
        p5_120 = p3._compute_perf(cal5, dr5_120, c3_5, "2021-11-16", hi_l)
        pe120 = p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], "2026-01-05", cal_26[-1])
        dew_5 = p3._dew_stats(v2_f, v3_f, t2_abn, "2021-11-16", hi_l, 120.0)
        dew_m2 = p3._dew_stats(v2_f, v3_f, t2_abn, "2021-11-16", "2024-12-31", 120.0)
        dew_m3 = p3._dew_stats(v2_f, v3_f, t2_abn, "2025-02-13", hi_l, 120.0)

        lk_m2 = lk_m3 = {"casc_nav": m2_120["nav"], "casc_mdd": m2_120["mdd%"], "drop_n": 0, "add_n": 0, "casc_n": 0}
        if tag != "P0_S61_Base":
            res_d = {}
            for ep, ref_d, ref_t, vf, rr, c_ep, lo_e, hi_e in [
                ("M2", v2_base, r2_ref["tdf"], v2_f, r2_120, cal_h, "2021-11-16", "2024-12-31"),
                ("M3", v3_base, r3_ref["tdf"], v3_f, r3_120, cal_l, "2025-02-13", hi_l),
            ]:
                lk = p3.strip_luck_vs_ref(ref_d, ref_t, vf, t2_abn, rr, stk_map, rk_fn, c_ep, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=(ep == "M3"), mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn)
                rc = lk["res_casc"]
                cp = p3._compute_perf(rc["cal"], rc["dr"], rc["c300"], lo_e, hi_e)
                res_d[ep] = {"casc_nav": cp["nav"], "casc_mdd": cp["mdd%"], "drop_n": lk["drop_n"], "add_n": lk["add_n"], "casc_n": lk["casc_n"]}
                diffs.append({
                    "variant": tag, "epoch": ep, "drop_n": lk["drop_n"], "add_n": lk["add_n"],
                    "swap_n": lk["swap_n"], "casc_n": lk["casc_n"],
                    "casc_nav_120x": cp["nav"], "casc_mdd_120%": cp["mdd%"],
                    "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['b_keys'][k][1]*100:+.1f}%)" for k in lk["dr"]),
                    "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk['v_keys'][k][1]*100:+.1f}%)" for k in lk["ad"]),
                })
            lk_m2, lk_m3 = res_d["M2"], res_d["M3"]

        rows.append({
            "variant": tag, "desc": desc,
            "m2_nav120": m2_120["nav"], "m2_mdd": m2_120["mdd%"], "m2_casc120": lk_m2["casc_nav"], "m2_drop": lk_m2["drop_n"],
            "m3_nav120": m3_120["nav"], "m3_mdd": m3_120["mdd%"], "m3_casc120": lk_m3["casc_nav"], "m3_drop": lk_m3["drop_n"],
            "y5_nav80": p5_80["nav"], "y5_nav120": p5_120["nav"], "y5_mdd": p5_120["mdd%"],
            "ext26_nav120": pe120["nav"], "ext26_mdd": pe120["mdd%"],
            "dew5_avg": dew_5["dew_avg%"], "dew_m2_avg": dew_m2["dew_avg%"], "dew_m3_avg": dew_m3["dew_avg%"],
        })
        print(f"[{tag:24s}] M2={m2_120['nav']:8.1f}x(casc={lk_m2['casc_nav']:8.1f}x,mdd={m2_120['mdd%']}%) | M3={m3_120['nav']:9.1f}x(casc={lk_m3['casc_nav']:9.1f}x,mdd={m3_120['mdd%']}%) | Ext26={pe120['nav']:6.1f}x | DEW={dew_5['dew_avg%']:+.3f}%", flush=True)

    pd.DataFrame(rows).to_csv(OUT_DIR / "w2_s61_portfolio_ablation.csv", index=False)
    pd.DataFrame(diffs).to_csv(OUT_DIR / "w2_s61_trade_diffs.csv", index=False)
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
