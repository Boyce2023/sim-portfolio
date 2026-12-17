#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_s61_portfolio_ablation.py — S6.1 single-slot ablation on P0 & F_Joint (80/120bps, Luck-Strip, Top-2 Trim)."""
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
from _w2_s61_sim import apply_fjoint_to_s61_df, inject_promoted_into_s61, make_w2_rank_fn, tag_s61_df  # noqa: E402

import step3_portfolio_ablation as p3  # noqa: E402


def _eval_trim2_nav(
    v3_df: pd.DataFrame, t2_df: pd.DataFrame, tdf: pd.DataFrame, stk_map: dict,
    rk_fn: Callable, cal: list[str], prev_all: dict, hs300_map: dict,
    zdjk_fn: Callable, mkt_amt_t: dict, lo: str, hi: str,
) -> float:
    sub = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)]
    if len(sub) <= 2:
        return 1.0
    tk = {(str(r.buy_date)[:10], str(r.sid), str(r.code6).zfill(6)) for r in sub.nlargest(2, "net_ret").itertuples()}
    rx = p3.run_s6_forward_mirror(
        v3_df, t2_df, stk_map, rk_fn, cal, prev_all, hs300_map, 120.0, 30.0, "plan_A",
        zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, blocked_keys=tk,
    )
    return float(p3._compute_perf(rx["cal"], rx["dr"], rx["c300"], lo, hi)["nav"])


def _bonus_vec(df: pd.DataFrame, sig: str | None, pts_100: float, neg_sig: str | None = None, neg_100: float = 0.0) -> np.ndarray:
    scales = df["sid"].map(STRAT_SCALE).fillna(100.0).to_numpy(float) / 100.0
    out = np.zeros(len(df), dtype=float)
    if sig is not None and sig in df.columns:
        out += np.where(df[sig].fillna(False).to_numpy(bool), pts_100 * scales, 0.0)
    if neg_sig is not None and neg_sig in df.columns:
        out -= np.where(df[neg_sig].fillna(False).to_numpy(bool), neg_100 * scales, 0.0)
    return out


def _build_variants() -> list[tuple[str, str, Callable[[pd.DataFrame], np.ndarray] | None, Callable]]:
    """Return (tag, desc, bonus_fn_or_None, rank_fn)."""
    base_rk = make_w2_rank_fn("base")
    vs: list[tuple[str, str, Callable[[pd.DataFrame], np.ndarray] | None, Callable]] = [
        ("00_Base", "现役无astock2加分", None, base_rk),
        ("A1_aiR1_p5", "MechA: ai_r1 +5%", lambda d: _bonus_vec(d, "ai_r1", 5.0), base_rk),
        ("A2_aiR1_p8", "MechA: ai_r1 +8%", lambda d: _bonus_vec(d, "ai_r1", 8.0), base_rk),
        ("A3_aiTop2_p5", "MechA: ai_top2 +5%", lambda d: _bonus_vec(d, "ai_top2", 5.0), base_rk),
        ("A4_aiTop2_p8", "MechA: ai_top2 +8%", lambda d: _bonus_vec(d, "ai_top2", 8.0), base_rk),
        ("A5_aiTop2_p10", "MechA: ai_top2 +10%", lambda d: _bonus_vec(d, "ai_top2", 10.0), base_rk),
        ("A6_aiTop2Tech_p5", "MechA: ai_top2_tech +5%", lambda d: _bonus_vec(d, "ai_top2_tech", 5.0), base_rk),
        ("A7_aiTop2Tech_p8", "MechA: ai_top2_tech +8%", lambda d: _bonus_vec(d, "ai_top2_tech", 8.0), base_rk),
        ("A8_aiTop2Tech_p10", "MechA: ai_top2_tech +10%", lambda d: _bonus_vec(d, "ai_top2_tech", 10.0), base_rk),
        ("A9_aiTop3Tech_p8", "MechA: ai_top3_tech +8%", lambda d: _bonus_vec(d, "ai_top3_tech", 8.0), base_rk),
        ("A10_aiTop2NoR2R1_p8", "MechA: ai_top2_no_r2r1 +8%", lambda d: _bonus_vec(d, "ai_top2_no_r2r1", 8.0), base_rk),
        ("A11_consecTop2_p8", "MechA: consec_top2_2d +8%", lambda d: _bonus_vec(d, "consec_top2_2d", 8.0), base_rk),
        ("B1_rerank_aiTop3Tech_tb", "MechB: 同策略内部排序 ai_top3_tech优先", None, base_rk),
        ("C1_withinTier_aiTop2", "MechC1: 同梯队内 ai_top2优先", None, make_w2_rank_fn("within_tier", "ai_top2")),
        ("C2_withinSP_aiTop2", "MechC2: 同梯队同阶段 ai_top2优先", None, make_w2_rank_fn("within_tier_same_phase", "ai_top2")),
        ("C3_withinSP_aiTop3Tech", "MechC3: 同梯队同阶段 ai_top3_tech优先", None, make_w2_rank_fn("within_tier_same_phase", "ai_top3_tech")),
        ("C4_withinSP_consecTop2", "MechC4: 同梯队同阶段 consec_top2优先", None, make_w2_rank_fn("within_tier_same_phase", "consec_top2_2d")),
        ("C5_crossTier_aiTop2", "MechC5: 跨梯队 ai_top2优先", None, make_w2_rank_fn("cross_tier", "ai_top2")),
        ("C6_crossSP_aiTop2", "MechC6: 同阶段跨梯队 ai_top2优先", None, make_w2_rank_fn("cross_tier_same_phase", "ai_top2")),
        ("C7_crossSP_aiR1", "MechC7: 同阶段跨梯队 ai_r1优先", None, make_w2_rank_fn("cross_tier_same_phase", "ai_r1")),
        ("C8_crossSP_consecTop2", "MechC8: 同阶段跨梯队 consec_top2优先", None, make_w2_rank_fn("cross_tier_same_phase", "consec_top2_2d")),
        ("C9_crossSP_aiTop2Tech", "MechC9: 同阶段跨梯队 ai_top2_tech优先", None, make_w2_rank_fn("cross_tier_same_phase", "ai_top2_tech")),
        ("D1_negNonInL3_m3", "MechD: 非L3池扣3%", lambda d: _bonus_vec(d, None, 0.0, "not_in_l3", 3.0), base_rk),
        ("D2_posTop2T8_negAvoid5", "MechD: ai_top2_tech+8% & avoid/R2R1-5%", lambda d: _bonus_vec(d, "ai_top2_tech", 8.0, "bad_res", 5.0), base_rk),
    ]
    return vs


def _prep_extra_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["not_in_l3"] = ~out["in_l3"].fillna(False).to_numpy(bool)
    out["bad_res"] = out["ai_avoid"].fillna(False).to_numpy(bool) | out["R2_to_R1"].fillna(False).to_numpy(bool)
    return out


def _eval_one_base(
    base_name: str, v3_base: pd.DataFrame, ve_base: pd.DataFrame,
    t2_abn: pd.DataFrame, t2_ext: pd.DataFrame, pool_2y: pd.DataFrame, score_col: str,
    stk_map: dict, cal_l: list[str], cal_26: list[str], prev_all: dict,
    hs300_map: dict, zdjk_fn: Callable, mkt_amt_t: dict,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base_rk = make_w2_rank_fn("base")
    r3_ref = p3.run_s6_forward_mirror(
        v3_base, t2_abn, stk_map, base_rk, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A",
        zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t,
    )
    hi_l = str(cal_l[-1])
    wins = [
        ("M3_2Y", "2025-02-13", hi_l),
        ("IS_2025", "2025-02-13", "2025-12-31"),
        ("OOS_2026", "2026-01-01", hi_l),
        ("OOS_2026H2", "2026-07-01", hi_l),
    ]
    rows, diffs = [], []
    for tag, desc, bfn, rk_fn in _build_variants():
        if tag == "B1_rerank_aiTop3Tech_tb":
            v3f = v3_base.copy()
            v3f["score"] = v3f["score"].astype(float) + _bonus_vec(v3f, "ai_top3_tech", 100.0)
            vef = ve_base.copy()
            vef["score"] = vef["score"].astype(float) + _bonus_vec(vef, "ai_top3_tech", 100.0)
        elif bfn is not None:
            v3f = _prep_extra_flags(inject_promoted_into_s61(v3_base, pool_2y, bfn, score_col=score_col, min_dt="2025-02-13", max_dt=hi_l))
            vef = _prep_extra_flags(inject_promoted_into_s61(ve_base, pool_2y, bfn, score_col=score_col, min_dt="2026-01-05", max_dt=str(cal_26[-1])))
        else:
            v3f, vef = v3_base, ve_base

        r3_80 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        r3_120 = p3.run_s6_forward_mirror(v3f, t2_abn, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re_80 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 80.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)
        re_120 = p3.run_s6_forward_mirror(vef, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t)

        lk3 = p3.strip_luck_vs_ref(v3_base, r3_ref["tdf"], v3f, t2_abn, r3_120, stk_map, rk_fn, cal_l, prev_all, hs300_map, 120.0, "plan_A", zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t, ref_t2_df=t2_abn) if tag != "00_Base" else None

        for wn, lo, hi in wins:
            p80 = p3._compute_perf(r3_80["cal"], r3_80["dr"], r3_80["c300"], lo, hi)
            p120 = p3._compute_perf(r3_120["cal"], r3_120["dr"], r3_120["c300"], lo, hi)
            st = r3_120["tdf"][(r3_120["tdf"]["buy_date"] >= lo) & (r3_120["tdf"]["buy_date"] <= hi)]
            dew = p3._dew_stats(v3f.iloc[0:0], v3f, t2_abn, lo, hi, 120.0)
            casc = p120["nav"] if lk3 is None else p3._compute_perf(lk3["res_casc"]["cal"], lk3["res_casc"]["dr"], lk3["res_casc"]["c300"], lo, hi)["nav"]
            trim2 = _eval_trim2_nav(v3f, t2_abn, r3_120["tdf"], stk_map, rk_fn, cal_l, prev_all, hs300_map, zdjk_fn, mkt_amt_t, lo, hi) if wn in ("M3_2Y", "IS_2025", "OOS_2026") else np.nan
            rows.append({
                "base": base_name, "variant": tag, "desc": desc, "window": wn,
                "n_tr": len(st), "wr120%": round(float((st["net_ret"] > 0).mean() * 100), 1) if len(st) else 0.0,
                "nav_80x": p80["nav"], "nav_120x": p120["nav"], "casc_120x": casc, "trim2_120x": trim2,
                "mdd_120%": p120["mdd%"], "calmar120": p120["calmar"], "c300_x": p120["c300_x"], "ex300_120pp": p120["ex300_pp"], **dew,
            })
        for wn, lo, hi in [("Ext26", "2026-01-05", str(cal_26[-1])), ("Ext26H2", "2026-07-01", str(cal_26[-1]))]:
            pe80 = p3._compute_perf(re_80["cal"], re_80["dr"], re_80["c300"], lo, hi)
            pe120 = p3._compute_perf(re_120["cal"], re_120["dr"], re_120["c300"], lo, hi)
            ste = re_120["tdf"][(re_120["tdf"]["buy_date"] >= lo) & (re_120["tdf"]["buy_date"] <= hi)]
            dew_e = p3._dew_stats(vef.iloc[0:0], vef, t2_ext, lo, hi, 120.0)
            rows.append({
                "base": base_name, "variant": tag, "desc": desc, "window": wn,
                "n_tr": len(ste), "wr120%": round(float((ste["net_ret"] > 0).mean() * 100), 1) if len(ste) else 0.0,
                "nav_80x": pe80["nav"], "nav_120x": pe120["nav"], "casc_120x": pe120["nav"], "trim2_120x": np.nan,
                "mdd_120%": pe120["mdd%"], "calmar120": pe120["calmar"], "c300_x": pe120["c300_x"], "ex300_120pp": pe120["ex300_pp"], **dew_e,
            })
        if lk3 is not None and (lk3["drop_n"] > 0 or lk3["add_n"] > 0 or lk3["swap_n"] > 0):
            diffs.append({
                "base": base_name, "variant": tag, "drop_n": lk3["drop_n"], "add_n": lk3["add_n"],
                "swap_n": lk3["swap_n"], "casc_n": lk3["casc_n"],
                "dropped": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk3['b_keys'][k][0]}:{lk3['b_keys'][k][1]*100:+.1f}%)" for k in lk3["dr"]),
                "added": "; ".join(f"{k[0]}|{k[1]}|{k[2]}({lk3['v_keys'][k][0]}:{lk3['v_keys'][k][1]*100:+.1f}%)" for k in lk3["ad"]),
            })
    return rows, diffs


def main() -> None:
    t0 = time.time()
    s5 = pickle.load(open(p3.S5_CACHE, "rb"))
    s6 = pickle.load(open(p3.S6_CACHE, "rb"))
    pools = pickle.load(open(RD_PREV / "portfolio_pools_enriched.pkl", "rb"))
    pack = pickle.load(open(CACHE_DIR / "w2_scored_pools_2y.pkl", "rb"))
    pool_2y = pack["pool"]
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

    v3_p0 = _prep_extra_flags(tag_s61_df(pools["v3_plus_a"], prev_all, daily_sig, l3_info, code_to_l3))
    ve_p0 = _prep_extra_flags(tag_s61_df(pools["v3_ext"], prev_all, daily_sig, l3_info, code_to_l3))
    t2_abn = _prep_extra_flags(tag_s61_df(t2_abn, prev_all, daily_sig, l3_info, code_to_l3))
    t2_ext = _prep_extra_flags(tag_s61_df(t2_ext, prev_all, daily_sig, l3_info, code_to_l3))

    v3_fj = _prep_extra_flags(apply_fjoint_to_s61_df(v3_p0, fmap))
    ve_fj = _prep_extra_flags(apply_fjoint_to_s61_df(ve_p0, fmap))

    all_codes = set(v3_p0["code6"].astype(str).str.zfill(6)) | set(ve_p0["code6"].astype(str).str.zfill(6)) | set(t2_ext["code6"].astype(str).str.zfill(6)) | set(pool_2y["code6"].astype(str).str.zfill(6))
    for lj in pd.concat([v3_p0["legs_json"], ve_p0["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = p3.load_universal_stk_map(all_codes, min_date="2024-12-01")

    all_rows, all_diffs = [], []
    for bname, v3b, veb, sc_col in [("P0_Base", v3_p0, ve_p0, "score"), ("F_Joint", v3_fj, ve_fj, "score_fjoint")]:
        rs, ds = _eval_one_base(bname, v3b, veb, t2_abn, t2_ext, pool_2y, sc_col, stk_map, cal_l, cal_26, prev_all, hs300_map, zdjk_fn, mkt_amt_t)
        all_rows.extend(rs)
        all_diffs.extend(ds)

    df_res = pd.DataFrame(all_rows)
    df_res.to_csv(OUT_DIR / "w2_s61_ablation_results.csv", index=False)
    pd.DataFrame(all_diffs).to_csv(OUT_DIR / "w2_s61_trade_diffs.csv", index=False)

    print("=== S6.1 ABLATION (M3_2Y / IS_2025 / OOS_2026 / Ext26, 120bps) ===")
    for bname in ("P0_Base", "F_Joint"):
        print(f"\n--- {bname} ---")
        sub = df_res[df_res["base"] == bname]
        piv = sub.pivot(index="variant", columns="window", values="nav_120x")
        casc = sub[sub["window"] == "M3_2Y"].set_index("variant")["casc_120x"]
        trim2 = sub[sub["window"] == "M3_2Y"].set_index("variant")["trim2_120x"]
        mdd = sub[sub["window"] == "M3_2Y"].set_index("variant")["mdd_120%"]
        ex3 = sub[sub["window"] == "M3_2Y"].set_index("variant")["ex300_120pp"]
        out_tbl = piv[["M3_2Y", "IS_2025", "OOS_2026", "OOS_2026H2", "Ext26", "Ext26H2"]].copy()
        out_tbl["casc_M3"] = casc
        out_tbl["trim2_M3"] = trim2
        out_tbl["mdd_M3%"] = mdd
        out_tbl["ex300_pp"] = ex3
        print(out_tbl.round(2).to_string())
    print(f"[Step 2 DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
