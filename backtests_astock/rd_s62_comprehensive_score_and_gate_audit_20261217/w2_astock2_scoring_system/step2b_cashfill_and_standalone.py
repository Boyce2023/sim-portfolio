#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_cashfill_and_standalone.py — Test Cash-Fill MechA in S6.1, Protected MechC, Standalone & ±25% Perturb."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _w2_common import CACHE_DIR, OUT_DIR, RD_PREV, SIM, STRAT_SCALE, W4_DIR, build_daily_track_signals  # noqa: E402
from _w2_s61_sim import apply_fjoint_to_s61_df, make_w2_rank_fn, tag_s61_df  # noqa: E402
import step3_portfolio_ablation as p3  # noqa: E402


def _make_cashfill_rank_fn(protect_5ban: bool = False, res_col: str = "") -> Callable[[dict[str, Any], str, Any], tuple]:
    def _fn(r: dict[str, Any], dt: str = "", m: Any = None) -> tuple:
        is_promo = 1 if bool(r.get("is_promoted", False)) else 0
        sid = str(r["sid"])
        bh = int(r["buy_hhmm"])
        sc = float(r["score"])
        tier = str(r.get("tier", sid))
        tie_last = -float(r.get("tie_amt_bps", 0.0) or 0.0)
        p_val = float(p3.S45_PRIO[sid])
        is_w = 1 if bool(r.get("is_wide", False)) else 0
        grp = 0.0 if p_val < 10.0 else p_val
        if sid in p3.RANGLU_SIDS:
            base_mid, phase = float(p3.S45_SUB[sid]), 0
        elif sid in ("s_4to5", "s_fangong"):
            base_mid, phase = p_val, 0
        else:
            base_mid = p_val
            phase = 0 if (bh == 925 or tier in p3.T1_S_TIERS) else 1
        if protect_5ban and res_col:
            is_leader = 0 if p_val < 1.0 else 1
            res_f = 1 if bool(r.get(res_col, False)) else 0
            return (is_promo, is_w, grp, is_leader, phase, -res_f, base_mid, -sc, bh, tie_last)
        return (is_promo, is_w, grp, phase, base_mid, -sc, bh, tie_last)
    return _fn


def _inject_marked_promo(base_df: pd.DataFrame, pool_2y: pd.DataFrame, sig: str, pts_100: float, sc_col: str, min_dt: str, max_dt: str) -> pd.DataFrame:
    out = base_df.copy()
    out["buy_date"] = out["buy_date"].astype(str).str[:10]
    out["code6"] = out["code6"].astype(str).str.zfill(6)
    out["is_promoted"] = False
    sub = pool_2y[(pool_2y["buy_date"] >= min_dt) & (pool_2y["buy_date"] <= max_dt)].copy()
    scales = sub["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float) / 100.0
    bonus = np.where(sub[sig].fillna(False).to_numpy(bool), pts_100 * scales, 0.0)
    sc0 = sub[sc_col].to_numpy(float)
    thr = sub["thr"].to_numpy(float)
    pm = (sc0 < thr) & (sc0 + bonus >= thr)
    if not pm.any():
        return out
    exist = set(zip(out["buy_date"], out["sid"].astype(str), out["code6"]))
    adds = []
    for r, nsc in zip(sub.loc[pm].to_dict("records"), (sc0 + bonus)[pm]):
        k = (str(r["buy_date"])[:10], str(r["sid"]), str(r["code6"]).zfill(6))
        if k in exist:
            continue
        exist.add(k)
        rec = {c: np.nan for c in out.columns}
        rec.update({
            "buy_date": k[0], "sig_date": str(r["sig_date"])[:10], "exit_date": str(r["exit_date"])[:10],
            "buy_hhmm": int(r["buy_hhmm"]), "exit_hhmm": int(r["exit_hhmm"]),
            "code6": k[2], "name": str(r["name"]), "sid": k[1], "strategy": k[1],
            "tier": str(r["tier"]), "score": float(nsc), "net_ret": float(r["net_ret_080"]),
            "mtm_pairs_json": str(r["mtm_pairs_json"]), "is_untrig": bool(r["is_untrig"]),
            "tie_amt_bps": float(r["tie_amt_bps"]), "is_wide": bool(r["is_wide"]),
            "legs_json": None, "prio": float(p3.S45_PRIO.get(k[1], 10.0)), "is_promoted": True,
        })
        adds.append(rec)
    if adds:
        out = pd.concat([out, pd.DataFrame(adds)], ignore_index=True)
    return out


def run_standalone_strategies(pool_2y: pd.DataFrame, cal_l: list[str], prev_all: dict, hs300_map: dict, stk_map: dict, zdjk_fn: Callable, mkt_amt_t: dict) -> pd.DataFrame:
    """Test standalone single-slot performance per strategy (Base vs +5% / +8% / +10% on ai_top2 / ai_top2_tech / ai_r1)."""
    rows = []
    rk_base = make_w2_rank_fn("base")
    empty_t2 = pd.DataFrame(columns=["buy_date", "sid", "code6"])
    hi_l = str(cal_l[-1])
    for sid in sorted(pool_2y["sid"].unique()):
        sub = pool_2y[pool_2y["sid"] == sid].copy()
        sc_scale = STRAT_SCALE[sid] / 100.0
        configs = [
            ("Base", None, 0.0),
            ("ai_r1_p5", "ai_r1", 5.0), ("ai_r1_p8", "ai_r1", 8.0),
            ("ai_top2_p5", "ai_top2", 5.0), ("ai_top2_p8", "ai_top2", 8.0), ("ai_top2_p10", "ai_top2", 10.0),
            ("ai_top2_tech_p5", "ai_top2_tech", 5.0), ("ai_top2_tech_p8", "ai_top2_tech", 8.0), ("ai_top2_tech_p10", "ai_top2_tech", 10.0),
            ("ai_top3_tech_p8", "ai_top3_tech", 8.0),
        ]
        for cname, sig, pts in configs:
            d = sub.copy()
            if sig is not None:
                d["score"] = d["score"].to_numpy(float) + np.where(d[sig].fillna(False), pts * sc_scale, 0.0)
            kept = d[d["score"] >= d["thr"]].copy()
            kept["strategy"] = kept["sid"]
            kept["net_ret"] = kept["net_ret_080"]
            if kept.empty:
                continue
            r120 = p3.run_s6_forward_mirror(kept, None, stk_map, rk_base, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
            for wn, lo, hi in [("M3_2Y", "2025-02-13", hi_l), ("IS_2025", "2025-02-13", "2025-12-31"), ("OOS_2026", "2026-01-01", hi_l)]:
                p120 = p3._compute_perf(r120["cal"], r120["dr"], r120["c300"], lo, hi)
                st = r120["tdf"][(r120["tdf"]["buy_date"] >= lo) & (r120["tdf"]["buy_date"] <= hi)]
                rows.append({
                    "sid": sid, "config": cname, "window": wn, "n_tr": len(st),
                    "wr120%": round(float((st["net_ret"] > 0).mean() * 100), 1) if len(st) else 0.0,
                    "nav_120x": p120["nav"], "mdd_120%": p120["mdd%"], "ex300_120pp": p120["ex300_pp"],
                })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "w2_standalone_strategy_ablation.csv", index=False)
    return out


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    pool_2y = pickle.load(open(CACHE_DIR / "w2_scored_pools_2y.pkl", "rb"))["pool"]
    _, daily_sig, l3_info, code_to_l3 = build_daily_track_signals()

    cal_l, cal_26 = s5["cal_l"], [str(d) for d in s6["cal_2026"]]
    prev_all, mkt_amt_t = {**s5["prev_all"], **s6["prev_all"]}, {**s5["mkt_amt_t"], **s6["mkt_amt_t"]}
    hs300_map, ice_3d_max = {**s5["hs300_map"], **s6["hs300_map"]}, {**s5["ice_3d_max"], **s6["ice_3d_max"]}
    zdjk_fn = p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records())

    abn_raw = p3._norm_tr(p3.RD_V3 / "track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = p3.prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, pools["t2_d4b_26"].copy()], ignore_index=True)

    fdf = pd.read_parquet(W4_DIR.parent / "s61_overhead_features_all.parquet", columns=["strategy_id", "buy_date", "code6", "dd20_hl", "pos20_cc", "runup_20d_hl", "overhead_amt_ratio_20d", "days_since_peak_60d"])
    fmap = {(str(r.strategy_id), str(r.buy_date)[:10], str(r.code6).zfill(6)): r._asdict() for r in fdf.itertuples(index=False)}

    v3_p0 = tag_s61_df(pools["v3_plus_a"], prev_all, daily_sig, l3_info, code_to_l3)
    ve_p0 = tag_s61_df(pools["v3_ext"], prev_all, daily_sig, l3_info, code_to_l3)
    t2_abn = tag_s61_df(t2_abn, prev_all, daily_sig, l3_info, code_to_l3)
    t2_ext = tag_s61_df(t2_ext, prev_all, daily_sig, l3_info, code_to_l3)
    v3_fj = apply_fjoint_to_s61_df(v3_p0, fmap)
    ve_fj = apply_fjoint_to_s61_df(ve_p0, fmap)

    all_codes = set(v3_p0["code6"].astype(str).str.zfill(6)) | set(ve_p0["code6"].astype(str).str.zfill(6)) | set(t2_ext["code6"].astype(str).str.zfill(6)) | set(pool_2y["code6"].astype(str).str.zfill(6))
    for lj in pd.concat([v3_p0["legs_json"], ve_p0["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2024-12-01")

    st_df = run_standalone_strategies(pool_2y, cal_l, prev_all, hs300_map, stk_map, zdjk_fn, mkt_amt_t)
    print("=== STANDALONE STRATEGY ABLATION (M3_2Y / IS_2025 / OOS_2026, 120bps) ===")
    piv_s = st_df.pivot(index=["sid", "config"], columns="window", values="nav_120x")[["M3_2Y", "IS_2025", "OOS_2026"]]
    piv_n = st_df[st_df["window"] == "M3_2Y"].set_index(["sid", "config"])[["n_tr", "wr120%", "mdd_120%"]]
    print(pd.concat([piv_n, piv_s], axis=1).round(2).to_string())

    hi_l = str(cal_l[-1])
    rows = []
    tests = [
        ("00_Base", None, 0.0, False, ""),
        ("CF_aiR1_p8", "ai_r1", 8.0, False, ""),
        ("CF_aiTop2_p8", "ai_top2", 8.0, False, ""),
        ("CF_aiTop2Tech_p6", "ai_top2_tech", 6.0, False, ""),
        ("CF_aiTop2Tech_p8", "ai_top2_tech", 8.0, False, ""),
        ("CF_aiTop2Tech_p10", "ai_top2_tech", 10.0, False, ""),
        ("CProt_aiTop2", None, 0.0, True, "ai_top2"),
        ("CProt_aiTop2Tech", None, 0.0, True, "ai_top2_tech"),
        ("CProt_aiTop3Tech", None, 0.0, True, "ai_top3_tech"),
        ("CProt_consecTop2", None, 0.0, True, "consec_top2_2d"),
        ("Combo_CFTop2Tech8_CProtConsec", "ai_top2_tech", 8.0, True, "consec_top2_2d"),
        ("Combo_CFTop2Tech8_CProtTop2", "ai_top2_tech", 8.0, True, "ai_top2"),
    ]
    for bname, v3b, veb, sc_col in [("P0_Base", v3_p0, ve_p0, "score"), ("F_Joint", v3_fj, ve_fj, "score_fjoint")]:
        r_ref = p3.run_s6_forward_mirror(v3b, t2_abn, stk_map, _make_cashfill_rank_fn(), cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        for tag, sig, pts, p5, rcol in tests:
            v3f = _inject_marked_promo(v3b, pool_2y, sig, pts, sc_col, "2025-02-13", hi_l) if sig else v3b.assign(is_promoted=False)
            vef = _inject_marked_promo(veb, pool_2y, sig, pts, sc_col, "2026-01-05", str(cal_26[-1])) if sig else veb.assign(is_promoted=False)
            rk = _make_cashfill_rank_fn(p5, rcol)
            r3 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
            re = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
            lk = p3.strip_luck_vs_ref(v3b, r_ref["tdf"], v3f, t2_abn, r3, stk_map, rk, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn) if tag != "00_Base" else None
            p_m3 = p3._compute_perf(r3["cal"], r3["dr"], r3["c300"], "2025-02-13", hi_l)
            p_is = p3._compute_perf(r3["cal"], r3["dr"], r3["c300"], "2025-02-13", "2025-12-31")
            p_oos = p3._compute_perf(r3["cal"], r3["dr"], r3["c300"], "2026-01-01", hi_l)
            p_ext = p3._compute_perf(re["cal"], re["dr"], re["c300"], "2026-01-05", str(cal_26[-1]))
            casc = p_m3["nav"] if lk is None else p3._compute_perf(lk["res_casc"]["cal"], lk["res_casc"]["dr"], lk["res_casc"]["c300"], "2025-02-13", hi_l)["nav"]
            rows.append({"base": bname, "variant": tag, "n_tr": len(r3["tdf"]), "M3_120": p_m3["nav"], "IS_25": p_is["nav"], "OOS_26": p_oos["nav"], "Ext26": p_ext["nav"], "casc_M3": casc, "mdd%": p_m3["mdd%"], "drop_n": lk["drop_n"] if lk else 0, "add_n": lk["add_n"] if lk else 0})
    out_cf = pd.DataFrame(rows)
    out_cf.to_csv(OUT_DIR / "w2_s61_cashfill_and_protected_c.csv", index=False)
    print("\n=== CASHFILL & PROTECTED C IN S6.1 (120bps) ===")
    print(out_cf.to_string(index=False))
    print(f"[Step 2b DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
