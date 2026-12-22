#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2_run_s62_and_audit.py — Exact S6.2 1-slot / Tier2 / Shadow ablation + a_daily spot audit."""
from __future__ import annotations

import os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"

OUT = Path(__file__).resolve().parent
CACHE = OUT / "_cache"
from _nm_eval_lib import build_near_mask
from _nm_s62_sim import build_t2_from_mask, inject_t1_from_mask, lib, load_base_ctx, load_s62_ssot, p3, run_shadow_1slot


def _eval_s62(df_t1: pd.DataFrame, df_t2: pd.DataFrame, cal: list[str], ctx: dict, rk, hi_dt: str) -> tuple[dict, pd.DataFrame]:
    r80 = p3.run_s6_forward_mirror(df_t1, df_t2, ctx["stk_map"], rk, cal, ctx["prev_all"], ctx["hs300_map"], 80.0, 30.0, "plan_A", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=ctx["mkt_amt_t"])
    r120 = p3.run_s6_forward_mirror(df_t1, df_t2, ctx["stk_map"], rk, cal, ctx["prev_all"], ctx["hs300_map"], 120.0, 30.0, "plan_A", zdjk_fn=ctx["zdjk_fn"], apply_u1_zdjk=True, mkt_amt_map=ctx["mkt_amt_t"])
    tdf = r120["tdf"].copy()
    p_all_80 = p3._compute_perf(r80["cal"], r80["dr"], r80["c300"], "2025-02-13", hi_dt)
    p_all = p3._compute_perf(r120["cal"], r120["dr"], r120["c300"], "2025-02-13", hi_dt)
    p_25 = p3._compute_perf(r120["cal"], r120["dr"], r120["c300"], "2025-02-13", "2025-12-31")
    p_26 = p3._compute_perf(r120["cal"], r120["dr"], r120["c300"], "2026-01-01", hi_dt)
    p_h2 = p3._compute_perf(r120["cal"], r120["dr"], r120["c300"], "2026-07-01", hi_dt)
    rets = tdf["net_ret"].to_numpy(float) if not tdf.empty else np.array([])
    trim2_nav = float(p_all["nav"] / np.prod(1.0 + np.sort(rets)[-2:])) if len(rets) > 2 else p_all["nav"]
    return {
        "n_tr": len(tdf), "wr120": round(float((rets > 0).mean() * 100), 1) if len(rets) else 0.0,
        "nav80": round(p_all_80["nav"], 1), "nav120": round(p_all["nav"], 1),
        "trim2_120": round(trim2_nav, 1), "IS25": round(p_25["nav"], 2),
        "OOS26": round(p_26["nav"], 2), "H2_26": round(p_h2["nav"], 2),
        "MDD": round(p_all["mdd%"], 2), "ex300": round(p_all["ex300_pp"], 1),
    }, tdf


def main() -> None:
    t0 = time.time()
    pkg = load_s62_ssot(verify_sha=True)
    cached = pickle.load(open(CACHE / "tagged_pools.pkl", "rb"))
    tpool, spot_df = cached["tpool"], cached["spot_df"]

    cal_m3, hi_dt = pkg["cal_m3"], pkg["hi_dt"]
    v3_s62, t2_s62 = pkg["v3_s62"].copy(), pkg["t2_m3_s62"].copy()
    t2_core = t2_s62[t2_s62["strategy"] != "s_a2_tech_top2_yield"].copy().reset_index(drop=True)
    all_codes = set(v3_s62["code6"].astype(str).str.zfill(6)) | set(t2_s62["code6"].astype(str).str.zfill(6)) | set(tpool["code6"].astype(str).str.zfill(6))
    for lj in v3_s62["legs_json"].dropna():
        import json as _json
        for lg in _json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    ctx = {
        "prev_all": pkg["prev_all"], "mkt_amt_t": pkg["mkt_amt_t"],
        "ice_3d_max": pkg["ice_3d_max"], "hs300_map": pkg["hs300_map"],
        "zdjk_fn": p3.pa.make_strict_zdjk_checker(p3.pa.load_zdjk_records()),
        "stk_map": p3.load_universal_stk_map(all_codes, min_date="2024-12-01"),
    }
    rk = lib.make_s62_rank_fn(use_cprot=True)

    # Masks on tpool (strict PIT only!)
    m_tight = build_near_mask(tpool, "tight_8pct")
    m_no12 = tpool["sid"] != "s_1to2"
    m_t1t2_tech = tpool["ai_top2_tech"].fillna(False)
    masks = {
        "TodayPush_Top3_L3Tech": tpool["l3_today_t3"] & tpool["is_tech_a"],
        "PrevOrToday_Top3_L3Tech": tpool["l3_u2d_t3"] & tpool["is_tech_a"],
        "Past5d_Top1_L3Tech": tpool["l3_p5d_t1"] & tpool["is_tech_a"],
        "Past5d_Top1_L3All": tpool["l3_p5d_t1"],
        "Past5d_Top3_L3Tech": tpool["l3_p5d_t3"] & tpool["is_tech_a"],
        "Union_T1Top2_or_P5Top1_L3Tech": m_t1t2_tech | (tpool["l3_p5d_t1"] & tpool["is_tech_a"]),
        "Union_T1Top2_or_P5Top1_No1to2": (m_t1t2_tech | (tpool["l3_p5d_t1"] & tpool["is_tech_a"])) & m_no12,
        "Past5d_Top1_L3Tech_No1to2": tpool["l3_p5d_t1"] & tpool["is_tech_a"] & m_no12,
        "Past5d_Top1_BroadL1KPL": tpool["b1_p5d_t1"],
        "Auc0925_Top3_L3": tpool["l3_auc0925_t3"],
    }

    rows, tdfs = [], {}
    # Baselines
    for lbl, d1, d2 in [("00_S62_LIVE_BASE", v3_s62, t2_s62), ("01_S62_NO_A2YIELD", v3_s62, t2_core)]:
        m, tdf = _eval_s62(d1, d2, cal_m3, ctx, rk, hi_dt)
        rows.append({"variant": lbl, "mode": "BASE", "cand_n": len(d2[d2["strategy"] == "s_a2_tech_top2_yield"]), **m})
        tdfs[lbl] = tdf

    # Tier2 CashFill replacements + Tier1 direct promotion checks
    for nm, mk in masks.items():
        t2_new = build_t2_from_mask(tpool, mk, v3_s62, ctx["prev_all"], ctx["mkt_amt_t"], ctx["ice_3d_max"], "2025-02-13", hi_dt)
        t2_comb = pd.concat([t2_core, t2_new], ignore_index=True) if not t2_new.empty else t2_core.copy()
        m, tdf = _eval_s62(v3_s62, t2_comb, cal_m3, ctx, rk, hi_dt)
        rows.append({"variant": f"T2_{nm}", "mode": "Tier2_CashFill", "cand_n": len(t2_new), **m})
        tdfs[f"T2_{nm}"] = tdf

    for nm in ("Past5d_Top1_L3Tech", "PrevOrToday_Top3_L3Tech", "Union_T1Top2_or_P5Top1_L3Tech", "Past5d_Top1_BroadL1KPL"):
        v3_prom = inject_t1_from_mask(v3_s62, tpool, masks[nm], "2025-02-13", hi_dt)
        m, tdf = _eval_s62(v3_prom, t2_core, cal_m3, ctx, rk, hi_dt)
        rows.append({"variant": f"T1_{nm}", "mode": "Tier1_Direct", "cand_n": len(v3_prom) - len(v3_s62), **m})
        tdfs[f"T1_{nm}"] = tdf

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT / "s62_portfolio_ablation.csv", index=False)

    # Mode C: Dedicated independent 2nd slot (never clogs S6.2)
    sh_rows = []
    for nm, mk in masks.items():
        c = tpool.loc[m_tight & mk].copy()
        sh_rows.append({"signal": nm, "pool_n": len(c), **run_shadow_1slot(c, cal_m3, ctx["hs300_map"])})
    sh_df = pd.DataFrame(sh_rows)
    sh_df.to_csv(OUT / "shadow_2nd_slot_results.csv", index=False)

    # Trade diffs vs 00_S62_LIVE_BASE for key Tier2 & Tier1 variants
    base_t = tdfs["00_S62_LIVE_BASE"]
    b_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): r for r in base_t.itertuples(index=False)}
    diffs = []
    for vkey in ["01_S62_NO_A2YIELD", "T2_Past5d_Top1_L3Tech", "T2_PrevOrToday_Top3_L3Tech", "T2_Union_T1Top2_or_P5Top1_L3Tech", "T2_Union_T1Top2_or_P5Top1_No1to2", "T2_Past5d_Top1_BroadL1KPL", "T1_Past5d_Top1_L3Tech"]:
        nt = tdfs[vkey]
        n_keys = {(str(r.buy_date)[:10], str(r.code6).zfill(6)): r for r in nt.itertuples(index=False)}
        for k in sorted(set(b_keys) ^ set(n_keys)):
            act = "ADDED" if k in n_keys else "DROPPED"
            rec = n_keys[k] if act == "ADDED" else b_keys[k]
            diffs.append({"variant": vkey, "action": act, "buy_date": k[0], "exit_date": str(rec.exit_date)[:10], "code6": k[1], "name": rec.name, "sid": rec.sid, "strategy": rec.strategy, "ret120%": round(float(rec.net_ret) * 100, 2)})
    pd.DataFrame(diffs).to_csv(OUT / "s62_trade_diffs.csv", index=False)

    # Q8 Gate 2 Independent a_daily audit on Union_T1Top2_or_P5Top1_L3Tech + Past5d_Top1_L3Tech
    aud_c = tpool.loc[m_tight & masks["Union_T1Top2_or_P5Top1_L3Tech"]].copy()
    aud_m = aud_c.merge(spot_df.rename(columns={"dt": "buy_date"}), on=["buy_date", "code6"], how="left")
    aud_cols = ["buy_date", "sig_date", "sid", "code6", "name", "pit_plate", "margin", "net_ret_080", "net_ret_120", "open_ret", "close_ret", "is_yizi", "qfq_factor", "l3_today_t1", "l3_p5d_t1", "ai_top2_tech"]
    aud_m[aud_cols].sort_values("buy_date").to_csv(OUT / "q8_independent_spotcheck.csv", index=False)
    print(f"Done step2 in {time.time()-t0:.1f}s | yizi_cnt={int(aud_m['is_yizi'].fillna(False).sum())}/{len(aud_m)}")


if __name__ == "__main__":
    main()
