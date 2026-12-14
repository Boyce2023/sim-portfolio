#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Verify rk60==-1 sentinel handling, inspect Gate 1 full-market table, & assemble final candidate benchmarks."""
from __future__ import annotations
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mech_loader as ml  # noqa: E402

def main() -> None:
    pools, led, cal10, c300 = ml.load_enriched_pools_and_ledgers()
    pack20 = pickle.load(open(ml.W2B / "_cache_w2b.pkl", "rb"))

    # 1. Exact sentinel-clean audit of target_kpl_corr_rank_60d & target_kpl_corr_rank_20d
    print("=== 1. SENTINEL-CLEAN RK60 AUDIT (rk==-1 = no KPL, 1..10 = Top10, 11..30 = Mid, >30 = Tail) ===")
    rk_rows = []
    for st in ("1to2", "2to3", "3to4", "20cm_L4", "20cm_L2"):
        df = pools[st].copy()
        rk = df["target_kpl_corr_rank_60d"].fillna(-1).to_numpy(float)
        c60 = df["tape_corr_60d"].fillna(-99).to_numpy(float)
        for bn, m in [("NoKPL(-1)", rk <= 0), ("Top5(1..5)", (rk >= 1) & (rk <= 5)),
                      ("Mid(6..30)", (rk >= 6) & (rk <= 30)), ("Tail(>30)", rk > 30),
                      ("Tail_&_NegC60(<0.10)", (rk > 30) & (c60 < 0.10))]:
            s_all = ml.dew_stats(df.loc[m])
            s_21 = ml.dew_stats(df.loc[m & (df["dt"] <= "2024-12-31").to_numpy()])
            s_25 = ml.dew_stats(df.loc[m & (df["dt"] >= "2025-01-01").to_numpy()])
            rk_rows.append({"strat": st, "bucket": bn, "n": s_all["n"], "dew5Y": s_all["dew_pct"],
                            "wr5Y": s_all["wr_pct"], "n21": s_21["n"], "dew21": s_21["dew_pct"],
                            "n25": s_25["n"], "dew25": s_25["dew_pct"]})
    rkdf = pd.DataFrame(rk_rows)
    print(rkdf.to_string(index=False))

    # 2. Check Gate 1 full-market Table 1 top/bottom authenticity spreads (zero financial metrics vs neg control)
    g1_path = ml.RD_DIR / "gate1_4/gate1_fullmarket.csv"
    g1_summary = {}
    if g1_path.exists():
        g1 = pd.read_csv(g1_path)
        print("\n=== 2. GATE 1 FULL-MARKET (UNBIASED TABLE 1) KEY FACTORS ===")
        print("g1 cols:", list(g1.columns)[:16])
        focus_f = ["auth_inst_trad_score", "broker_org_cnt_180d", "fund_cnt_pit", "is_orthodox_union",
                   "mainbiz_match_kpl", "mainop_match_kpl", "target_kpl_corr_pct_60d", "target_kpl_corr_rank_60d",
                   "tape_corr_60d", "tape_top15_ex_ret", "tape_main_up_sync_score", "kpl_theme_focus_180d",
                   "hard_falsify_flag", "ir_neg_coldwater_90d", "notice_abn_clarify_90d", "auth_tape_nonfin_score"]
        f_col = "factor" if "factor" in g1.columns else g1.columns[0]
        s_col = "sample" if "sample" in g1.columns else ("leg" if "leg" in g1.columns else g1.columns[1])
        sub_g1 = g1[g1[f_col].isin(focus_f)].copy()
        show_cols = [c for c in [s_col, f_col, "spread_5y", "spread_21_24", "spread_25_26", "dew_sp_5y", "dew_sp_21_24", "dew_sp_25_26", "spread_pp", "sp_21_24", "sp_25_26", "mono_5y", "p_val"] if c in sub_g1.columns]
        if show_cols:
            print(sub_g1[show_cols].head(45).to_string(index=False))
        g1_summary = {"cols": list(g1.columns), "rows": len(g1)}

    # 3. Clean sentinel-fixed candidate tests on 20cm_L2 & 20cm_L4 & 3to4 & 1to2
    print("\n=== 3. SENTINEL-FIXED CANDIDATE BENCHMARKS (ZERO FINANCIAL METRICS) ===")
    cand_rows = []
    for st in ("1to2", "2to3", "3to4", "20cm_L4", "20cm_L2"):
        df = pools[st].copy().reset_index(drop=True)
        base = ml.eval_slot_fast(df, st, cal10, c300, pack20)
        rk60 = df["target_kpl_corr_rank_60d"].fillna(-1).to_numpy(float)
        c60 = df["tape_corr_60d"].fillna(0.2).to_numpy(float)
        cw90 = df["ir_neg_coldwater_90d"].fillna(0).to_numpy(float)
        mop = df["mainop_match_kpl"].fillna(0).to_numpy(float)
        ortho = df["is_orthodox_union"].fillna(0).to_numpy(float)
        sc0 = df["_sc_use"].to_numpy(float)
        # Strict Sentinel-Clean Tail Fake: actually ON KPL (rk60 > 30) AND corr60 < 0.05 AND mainop == 0
        tail_fake = (rk60 > 30) & (c60 < 0.05) & (mop == 0)
        # Non-KPL or Top15 or corr60 >= 0.20 (does NOT kill missing-KPL stocks!)
        not_tail_or_good = ~((rk60 > 15) & (c60 < 0.20))
        tests = [
            ("C1_Veto_Clean000030(rk60>30&c60<0.05&mop=0)", df.loc[~tail_fake].copy()),
            ("C2_Veto_TailWeak(rk60>15&c60<0.20)", df.loc[not_tail_or_good].copy()),
            ("C3_Veto_IR_ColdWater90", df.loc[cw90 == 0].copy()),
            ("C4_Rerank_TailFake_Demote_NoVeto", df.assign(_sc_use=sc0 - np.where(tail_fake, 200.0, 0.0))),
            ("C5_Rerank_Orthodox_Demote_Weak_NoVeto", df.assign(_sc_use=sc0 - np.where((ortho == 0) & (c60 < 0.10), 200.0, 0.0))),
            ("C6_SoftPen_20cmL2_TailWeak(-5pt)", df.assign(_sc_use=sc0 - np.where((rk60 > 15) & (c60 < 0.20), 5.0, 0.0)).loc[lambda d: d["_sc_use"] >= (70.0 if st.startswith("20cm_") else 0.0)]),
        ]
        for cn, cdf in tests:
            ev = ml.eval_slot_fast(cdf, st, cal10, c300, pack20)
            b_pk, v_pk = base["_picked"], ev["_picked"]
            bk = set(zip(b_pk["dt"], b_pk["c6"])) if not b_pk.empty else set()
            vk = set(zip(v_pk["dt"], v_pk["c6"])) if not v_pk.empty else set()
            dr = b_pk[b_pk.apply(lambda r: (r["dt"], r["c6"]) in (bk - vk), axis=1)] if not b_pk.empty else pd.DataFrame()
            cand_rows.append({"strat": st, "cand": cn, "b5Y": base["5Y"], "n5Y": ev["5Y"],
                              "r5Y": round(ev["5Y"]/max(base["5Y"],1e-6), 3),
                              "b21": base["21_24"], "n21": ev["21_24"], "b25": base["25"], "n25": ev["25"],
                              "b26": base["26"], "n26": ev["26"], "b_mdd": base["mdd"], "n_mdd": ev["mdd"],
                              "drop_n": len(dr), "add_n": len(vk - bk)})
    cdf_out = pd.DataFrame(cand_rows)
    print(cdf_out[cdf_out["drop_n"] > 0].to_string(index=False))
    cdf_out.to_csv(ml.OUT / "sentinel_clean_candidates.csv", index=False)
    rkdf.to_csv(ml.OUT / "rk60_bucket_audit.csv", index=False)

if __name__ == "__main__":
    main()
