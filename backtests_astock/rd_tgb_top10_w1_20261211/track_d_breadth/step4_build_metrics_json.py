from __future__ import annotations
import json, math, sys
from pathlib import Path

assert "yfinance" not in sys.modules
import pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
from _breadth_common import BREADTH_PQ, OUT_DIR, SIM

def _clean(obj):
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    return obj

def main() -> None:
    g0 = json.loads((OUT_DIR / "gate0_summary.json").read_text(encoding="utf-8"))
    g0_col = pd.read_csv(OUT_DIR / "gate0_collinearity_rd049.csv")
    g1 = pd.read_csv(OUT_DIR / "gate1_fullmarket_breadth.csv")
    g23_perf = pd.read_csv(OUT_DIR / "gate23_isolated_legs_perf.csv")
    g23_drop = pd.read_csv(OUT_DIR / "gate23_isolated_legs_drop_anatomy.csv")
    c10 = pd.read_csv(OUT_DIR / "gate23_10cm.csv")
    c20 = pd.read_csv(OUT_DIR / "gate23_20cm.csv")
    g4 = pd.read_csv(OUT_DIR / "gate4_collinearity_full.csv")
    g5 = pd.read_csv(OUT_DIR / "gate5_joint_s45_breadth.csv")
    g5_bon = pd.read_csv(OUT_DIR / "gate5_bonus_check.csv")
    g5_diff = pd.read_csv(OUT_DIR / "gate5_joint_s45_diffs.csv")

    sub_g = g1[g1["kind"] == "GATE"].pivot_table(index=["grp", "bucket"], columns="epoch", values="dew_sp_pp")
    neg_pass = sub_g[(sub_g["21_23_IS"] <= -0.3) & (sub_g["24_25_VAL"] <= -0.3) & (sub_g["26_OOS"] <= -0.3)]
    pos_pass = sub_g[(sub_g["21_23_IS"] >= 0.3) & (sub_g["24_25_VAL"] >= 0.3) & (sub_g["26_OOS"] >= 0.3)]

    mb = pd.read_parquet(BREADTH_PQ)[["date", "t1_adv_pct", "adv_pct"]].copy()
    mb["date"] = mb["date"].astype(str).str[:10]
    tgb = pd.read_parquet(SIM / "data/tgb_annual_top10_buys_enriched.parquet")
    tgb["dt_s"] = tgb["date"].astype(str).str[:10]
    mt = tgb.merge(mb, left_on="dt_s", right_on="date", how="left")
    tgb_stats = {}
    for lbl, m in [("ALL", mt["t1_adv_pct"].notna()), ("lt30", mt["t1_adv_pct"] < 30), ("lt35", mt["t1_adv_pct"] < 35), ("lt37", mt["t1_adv_pct"] < 37), ("ge37", mt["t1_adv_pct"] >= 37)]:
        s_an, s_n1 = mt.loc[m, "acct_next_ret"].dropna(), mt.loc[m, "n1_ret"].dropna()
        tgb_stats[lbl] = {"total_buys": int(m.sum()), "share_pct": round(float(m.mean() * 100), 1), "acct_next_ret_n": int(len(s_an)), "acct_next_ret_mean_pct": round(float(s_an.mean()), 4), "acct_next_ret_wr_pct": round(float((s_an > 0).mean() * 100), 1), "n1_ret_n": int(len(s_n1)), "n1_ret_mean_pct": round(float(s_n1.mean() * 100), 2)}

    sd = g5_diff[(g5_diff["arch"] == "S45_List1_Narrow") & (g5_diff["gate"] == "V_lt37") & (g5_diff["kind"] == "DROP")].copy()
    sd["dt_s"] = sd["buy_date"].astype(str).str[:10]
    sd = sd.merge(mb, left_on="dt_s", right_on="date", how="left")
    direct_drops = sd[sd["t1_adv_pct"] < 37.0].sort_values("ret80%", ascending=False).head(15)

    out = {
        "track": "W1_D_BREADTH_GATE",
        "candidate": "t1_adv_pct < 37% / < 40% / < 35% / < 30% / < 25% / < 45% + 2d persistence + opposite bonus",
        "overall_verdict": "FAIL",
        "gate_verdicts": {"Gate0_PIT": "PASS", "Gate1_FullMarket": "FAIL", "Gate23_IsolatedLegs": "FAIL", "Gate4_Collinearity": "PASS", "Gate5_JointS45": "FAIL"},
        "gate0": g0,
        "gate0_collinearity_rd049": g0_col.loc[g0_col["breadth_cut"].isin(["t1_adv<30", "t1_adv<35", "t1_adv<37", "t1_adv<40"])].to_dict("records"),
        "gate1": {"total_rows": int(len(g1)), "all10cm_20cm_gates": g1[(g1["grp"].isin(["ALL_10CM", "ALL_20CM"])) & (g1["kind"] == "GATE") & (g1["epoch"].isin(["21_23_IS", "24_25_VAL", "26_OOS", "21_24", "25_26", "5Y"]))].to_dict("records"), "strict_neg_pass_cells": neg_pass.reset_index().round(3).to_dict("records"), "strict_pos_pass_cells": pos_pass.reset_index().round(3).to_dict("records")},
        "gate23_isolated": {"perf": g23_perf.where(g23_perf.notna(), None).to_dict("records"), "drop_anatomy_v_lt37": g23_drop[(g23_drop["gate"] == "V_lt37") & (g23_drop["epoch"].isin(["21_23_IS", "24_25_VAL", "26_OOS", "21_24", "2025", "ALL"]))].where(lambda x: x.notna(), None).to_dict("records")},
        "gate23_soft_ladder": {"cm10_beats_base": {st: grp[grp["5Y_nav80"] > grp.iloc[0]["5Y_nav80"]][["variant", "21_24_nav80", "25_nav80", "26_nav80", "5Y_nav80", "5Y_mdd80"]].to_dict("records") for st, grp in c10.groupby("strategy", sort=False)}, "cm20_beats_base": {sc: grp[grp["FULL_5Y_nav80x"] > grp.iloc[0]["FULL_5Y_nav80x"]][["scheme", "Y21_24_nav80x", "Y2025_nav80x", "OOS_2026_nav80x", "FULL_5Y_nav80x", "FULL_5Y_mdd80%"]].to_dict("records") for sc, grp in c20.groupby("scope", sort=False)}},
        "gate4_collinearity_top": {"lt37_top25_by_abs_r": g4[g4["breadth_cut"] == "t1_adv<37"].assign(abs_r=lambda x: x["pearson_r"].abs()).sort_values("abs_r", ascending=False).head(25).drop(columns=["abs_r"]).to_dict("records"), "top15_by_jaccard": g4.sort_values("jaccard", ascending=False).head(15).to_dict("records")},
        "gate5_joint_s45": g5.where(g5.notna(), None).to_dict("records"),
        "gate5_bonus_check": g5_bon.where(g5_bon.notna(), None).to_dict("records"),
        "tgb_top10_actual_buys_breadth": tgb_stats,
        "top_direct_dropped_winners_s45_lt37": direct_drops[["epoch", "buy_date", "sid", "code6", "name", "ret80%", "t1_adv_pct", "adv_pct"]].to_dict("records"),
    }
    (OUT_DIR / "w1_d_breadth_metrics.json").write_text(json.dumps(_clean(out), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("[Gate 4/Metrics JSON DONE] bytes=", (OUT_DIR / "w1_d_breadth_metrics.json").stat().st_size)

if __name__ == "__main__":
    main()
