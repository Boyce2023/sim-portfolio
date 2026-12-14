#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_build_master_summary.py — Build unified decay_master_summary.json across all 8 strategies + Gate 5."""
from __future__ import annotations

import json, sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
TEN = BASE / "ten_cm"


def main() -> None:
    d10_b = pd.read_csv(TEN / "decay_10cm_baselines.csv")
    d10_f = pd.read_csv(TEN / "decay_10cm_factors.csv")
    d20_j = json.loads((HERE / "decay_20cm_results.json").read_text(encoding="utf-8"))
    d20_f = pd.read_csv(HERE / "decay_20cm_factors.csv")
    g5_j = json.loads((HERE / "gate5_decay_experiment.json").read_text(encoding="utf-8"))

    # Correct L2_D_zsxq verdict using w2b verification (d25_80 mirror omitted stk_sol60; live + w2b has +5.35/+3.95/+3.25pp)
    d20_f.loc[d20_f["factor"] == "L2_D_zsxq", "verdict"] = "[核心铁脊梁]"

    # 1. Per-strategy 4-period health matrix (all 8 strategies)
    strat_health: dict[str, Any] = {}
    for s in ("s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high"):
        sub = d10_b[d10_b["strategy"] == s]
        strat_health[s] = {
            str(r.window): {
                "n": int(r.n), "nav80x": round(float(r.nav80), 2), "c300x": round(float(r.c300), 3),
                "geo_ex300x": round(float(r.geo_ex300_x), 2), "wr%": round(float(r.wr80), 1),
                "avg%": round(float(r.avg80), 2), "mdd%": round(float(r.mdd80), 2),
                "bl7%": round(float(r.bl7), 1), "stripTop1x": round(float(r.stripTop1_nav80), 2),
            }
            for r in sub.itertuples(index=False)
        }
    for s in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
        b = d20_j["legs"][s]["baseline"]
        strat_health[s] = {
            wn: {
                "n": int(v["n"]), "nav80x": round(float(v["nav80x"]), 2), "c300x": round(float(v["c300_x"]), 3),
                "geo_ex300x": round(float(v["geo_ex300_x"]), 2), "wr%": round(float(v["wr%"]), 1),
                "avg%": round(float(v["avg%"]), 2), "mdd%": round(float(v["mdd%"]), 2),
                "bl7%": round(float(v["bigloss%"]), 1), "stripTop1x": round(float(v["stripTop1_x"]), 2),
                "dew_avg%": round(float(v["dew_avg%"]), 2),
            }
            for wn, v in b.items()
        }

    # 2. Tier counts across 188 total items (143 10cm + 45 20cm)
    c10 = d10_f["tier"].value_counts().to_dict()
    c20 = d20_f["verdict"].value_counts().to_dict()
    all_tiers = sorted(set(c10) | set(c20))
    tier_totals = {t: int(c10.get(t, 0)) + int(c20.get(t, 0)) for t in all_tiers}

    # 3. Master JSON
    master = {
        "audit_date": "2026-12-14",
        "data_cutoff": g5_j["cutoff"],
        "fee_bps": 80,
        "scope": {
            "strategies_10cm": ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high"],
            "strategies_20cm": ["s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"],
            "total_items_audited": int(len(d10_f) + len(d20_f)),
            "items_10cm": int(len(d10_f)),
            "items_20cm": int(len(d20_f)),
        },
        "tier_distribution": {"total": tier_totals, "ten_cm": c10, "twenty_cm": c20},
        "executive_verdict": (
            "现役打分制策略系统不存在整体或腿级系统性衰减：全仓 S4.5+F061 近1年 948.68x（胜率 82.3%，回撤 -16.70%）、"
            "2026年7月以来 12.79x（同期沪深300 0.815x，几何超额 15.69x，胜率 83.8%，回撤 -13.36%）。"
            "全系统 188 项原子因子与硬门中 0 项满足实盘级结构拖累标准；Gate 5 对照实测显示任何切除操作均系后视镜过拟合或零改善。"
        ),
        "strategy_health_8legs": strat_health,
        "gate5_portfolio_experiment": g5_j["variants"],
        "w2b_supplement": {
            "L2_D_zsxq": {"P2_2025_sp": 5.35, "P3_1Y_sp": 3.95, "P4_Recent_sp": 3.25, "note": "d25_80 mirror omitted stk_sol60; verified strong backbone in live & w2b"},
            "L1_Branch_B": {"P1_pass70": 0, "P2_pass70": 5, "P3_1Y_pass70": 8, "P4_Recent_pass70": 2, "note": "ultra-low frequency edge branch"},
        },
    }
    (HERE / "decay_master_summary.json").write_text(json.dumps(master, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[MASTER JSON SAVED] total_items=", master["scope"]["total_items_audited"], "tiers=", tier_totals)


if __name__ == "__main__":
    main()
