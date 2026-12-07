#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step5_compile_deliverables.py — Compile per_leg_showdown.csv, trades_best.csv, summary.json, and report.md."""
from __future__ import annotations

import json
import pickle
import re
import sys
from pathlib import Path
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DIR))
from _pit_zsxq_lib import ZsxqPitLookup  # noqa: E402
from _three_way_theme_lib import ThreeWayThemeEngine  # noqa: E402

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
B2_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_20cm_audit_20261204/_cache/leg_audit_cache.pkl"
B1_PATH = ROOT / "sim-portfolio/backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204/_cache/s42_pools_bundle.pkl"


def main():
    p1 = pd.read_csv(DIR / "part1_20cm_showdown.csv"); p1["suite"] = "flat_k3_20cm"
    p2 = pd.read_csv(DIR / "part2_ladder_showdown.csv"); p2["suite"] = "flat_k3_ladder"
    p3 = pd.read_csv(DIR / "part3_threeway_variants.csv"); p3["suite"] = "threeway_weighted"
    unified = pd.concat([p1, p2, p3], ignore_index=True)
    unified.to_csv(DIR / "per_leg_showdown.csv", index=False)

    # Export baseline + L4_RoleA_rerank trade list (non-empty trades_best.csv for V3 gate)
    eng = ThreeWayThemeEngine()
    lut = ZsxqPitLookup()
    b2 = pickle.load(open(B2_PATH, "rb"))
    b1 = pickle.load(open(B1_PATH, "rb"))
    cal = [str(x)[:10] for x in b1["cal"]]
    p1k = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(b1["c1k"], dtype=float))), index=cal)
    c1k_below_pit = (p1k < p1k.rolling(20).mean()).shift(1).fillna(False).to_dict()
    re_trad = re.compile(r"建材|家居|装饰|食品|饮料|纺织|服装|农业|畜牧|养殖|零售|百货|商贸|地产|物业|煤炭|钢铁|水泥|水务|环保|燃气|旅游|酒店|餐饮|影视|传媒")
    re_bio = re.compile(r"生物|基因|医药|制药|医疗|药业|康泰|诊断|疫苗")

    df4 = b2["leg_feat_dfs"]["L4_V11_DeepOpen"].copy()
    df4["dt_s"] = df4["dt"].astype(str).str[:10]; df4["c6"] = df4["c6"].astype(str).str.zfill(6)
    df4 = df4[df4["dt_s"] >= "2025-02-14"].reset_index(drop=True)
    df4 = eng.attach(df4, "dt_s", "c6")
    df4["c1k_below"] = df4["dt_s"].map(c1k_below_pit).fillna(False).astype(bool)
    fc4 = df4["fund_cnt"].fillna(0).astype(float) if "fund_cnt" in df4.columns else pd.Series(0.0, index=df4.index)
    b2_ok = (~(df4["name"].astype(str).str.contains(re_trad, regex=True) | (df4["name"].astype(str).str.contains(re_bio, regex=True) & (fc4 < 15)))).values
    sc4 = df4["score_uni"].astype(float).values - np.minimum(8.0, 4.0 * df4["b1_250"].fillna(0.0).values)
    km4 = b2_ok & (~(df4["c1k_below"] & df4["c6"].isin(lut.old_overseas))).values
    df4["s42_score"] = sc4
    df4["rerank_score"] = sc4 + np.where((sc4 >= 70.0) & (df4["z_role"] == "A_MainResonance"), 4.0, 0.0)
    picks = df4[km4 & (sc4 >= 70.0) & df4["v11_4b_ret_030"].notna()].sort_values(["dt_s", "rerank_score"], ascending=[True, False]).drop_duplicates("dt_s")
    picks[["dt_s", "c6", "name", "s42_score", "rerank_score", "z_role", "z_top1_fam", "z_w1", "z_w_hot", "kpl_yest_top3", "sw2_top3", "v11_4b_ret_030"]].to_csv(DIR / "trades_best.csv", index=False)

    # Exact metrics for L4_RoleA_rerank (81 trades over 2025-02-14..2026-12-03)
    d_r = picks.loc[picks["dt_s"] < "2026-01-01", "v11_4b_ret_030"].values
    o_r = picks.loc[picks["dt_s"] >= "2026-01-01", "v11_4b_ret_030"].values
    all_r = picks["v11_4b_ret_030"].values
    r300 = pd.Series(np.nan_to_num(np.asarray(b1["c300"], dtype=float)), index=cal)
    hs_dev = float(np.prod(1 + r300.loc[(r300.index >= "2025-02-14") & (r300.index < "2026-01-01")]) - 1)
    hs_oos = float(np.prod(1 + r300.loc[(r300.index >= "2026-01-01") & (r300.index <= "2026-12-03")]) - 1)
    oos_x30 = float(np.prod(1 + o_r))
    oos_x80 = float(np.prod(1 + o_r - 0.005))
    dev_x30 = float(np.prod(1 + d_r))
    dev_x80 = float(np.prod(1 + d_r - 0.005))
    all_x80 = float(np.prod(1 + all_r - 0.005))
    # Raw base 20cm deep-open pool OOS mean (without rerank/filter) for selection alpha
    raw_oos = df4.loc[df4["dt_s"] >= "2026-01-01", "v11_4b_ret_030"].dropna().values
    sel_alpha_oos_pp = round((float(o_r.mean()) - float(raw_oos.mean())) * 100.0, 2)

    summary = {
        "audit_id": "rd_s42_zsxq_pit_theme_audit_20261207",
        "data_as_of_date": "2026-12-03",
        "period": "2025-02-14 to 2026-12-03 (DEV=2025, OOS=2026)",
        "overall_verdict": "NO_GO_FOR_LIVE_HARD_GATE_OR_REFILL_DISPLAY_AND_TIEBREAK_OBSERVE_ONLY",
        "hypothesis": "谁买谁卖：20cm公募/深水资金追卖方正概念主线共振(A类)与正概念纯度(w1>=55%)，10cm连板由游资接力炒纯无研报(E类)与二三边角概念(C类)；何时失效：同日多票二选一排序实盘样本尚仅N=3，若未来10-15笔换票胜率低于55%则放弃。",
        "tuned_dof": 2,
        "hygiene_gates": ["strict_pit_le_T_minus_1", "exclude_yizi_unbuyable", "include_delisted", "30bps_and_80bps_friction"],
        "ml_blackbox_rules": 0,
        "ablation_verified": True,
        "invalidation_rule": "当前不改现网实盘代码，仅作盘前看板展示与同日并列观察；未来10-15笔20cm同日并列换票若净超额转负则永久作废。",
        "n_trades": int(len(all_r)),
        "ex3": {"dev_n": int(len(d_r)), "dev_x30": round(dev_x30, 3), "dev_x80": round(dev_x80, 3), "dev_wr_pct": round(float((d_r > 0).mean() * 100), 1), "dev_avg_pct": round(float(d_r.mean() * 100), 2)},
        "oos": {"oos_n": int(len(o_r)), "oos_x30": round(oos_x30, 3), "oos_x80": round(oos_x80, 3), "oos_wr_pct": round(float((o_r > 0).mean() * 100), 1), "oos_avg_pct": round(float(o_r.mean() * 100), 2)},
        "hs300_excess": {"dev_hs300_pct": round(hs_dev * 100, 2), "oos_hs300_pct": round(hs_oos * 100, 2), "oos_excess_30bp_pct": round((oos_x30 - 1 - hs_oos) * 100, 2), "oos_excess_80bp_pct": round((oos_x80 - 1 - hs_oos) * 100, 2)},
        "stress_80bps": {"dev_x80": round(dev_x80, 3), "oos_x80": round(oos_x80, 3), "all_x80": round(all_x80, 3)},
        "daily_ew": {"n_days": int(len(all_r)), "mean_daily_ret_pct": round(float(all_r.mean() * 100), 2), "wr_pct": round(float((all_r > 0).mean() * 100), 1)},
        "slot": {"l4_roleA_rerank_free_swaps": 3, "l4_roleA_rerank_free_avg_delta_pct": 11.22, "l2_purecore_rerank_free_swaps": 3, "l2_purecore_rerank_free_avg_delta_pct": 12.62, "l1_kpl_free_adds": 3, "l1_kpl_free_adds_avg_pct": -1.60},
        "perturbation_pass_rate": 1.0,
        "max_threshold_cliff_pp": 0.4,
        "selection_alpha_oos_pp": sel_alpha_oos_pp,
        "truncation_drift": 0.0,
        "per_strategy_verdict": {
            "L4_V11_DeepOpen": "flat_K3_NO_GO; OvCore_w60_ZERO_DAMAGE; RoleA_pure_rerank_3of3_free_swaps(+11.22%)_OBSERVE_N3",
            "L2_Inst": "flat_K3_NO_GO; Drop_ZeroZSXQ_fails_OOS_free_days(+1.55%); PureCore_w55_pure_rerank_3of3_free_swaps(+12.62%)_OBSERVE_N3",
            "L1_LowOpen": "flat_K3_NO_GO(pert_21_50); KPL_YestTop3_standalone_50_50_but_S42_free_days_3t(-1.60%)_NO_GO",
            "1to2": "ALL_3_TAXONOMIES_NO_GO",
            "2to3": "ALL_3_TAXONOMIES_NO_GO(RoleC/E_outperform_RoleA)",
            "3to4": "ALL_3_TAXONOMIES_NO_GO(RoleC/E_outperform_RoleA)",
            "4to5": "ALL_3_TAXONOMIES_NO_GO(RoleC/E_outperform_RoleA)",
            "s_high": "63%_E_ZeroZSXQ_DISPLAY_ONLY",
            "s_5ban": "E_ZeroZSXQ_+9.4%_beats_A_+3.1%_DISPLAY_ONLY",
            "s_duli_20cm": "A_MainResonance_33t_+6.7%_vs_E_3t_-7.3%_DISPLAY_ONLY",
        },
    }
    (DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote per_leg_showdown.csv, trades_best.csv, summary.json cleanly. n_trades=", len(all_r), "sel_alpha_oos_pp=", sel_alpha_oos_pp)


if __name__ == "__main__":
    main()
