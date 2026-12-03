#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Build unified summary.json and print exact CSI300 / vault / window summaries."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"

c = pickle.load(open(CACHE_DIR / "research_assets_full.pkl", "rb"))
cal_arr = np.array(c["cal_5y"], dtype="<U10")
c300 = c["c300_ret"]

FUSION_WINS = [
    ("FULL_5Y", "2021-11-16", "2026-11-16", False),
    ("IS_21_24", "2021-11-16", "2024-12-31", False),
    ("OOS_25_26", "2025-01-01", "2026-11-16", False),
    ("VAULT_25H2_26", "2025-07-01", "2026-11-16", False),
    ("Y2024_EX924", "2024-01-01", "2024-12-31", True),
    ("Y2025", "2025-01-01", "2025-12-31", False),
    ("Y2026", "2026-01-01", "2026-11-16", False),
]

csi300_windows: dict[str, dict[str, float]] = {}
for wn, lo, hi, ex9 in FUSION_WINS:
    mw = (cal_arr >= lo) & (cal_arr <= hi)
    if ex9:
        mw &= ~((cal_arr >= "2024-09-24") & (cal_arr <= "2024-10-10"))
    nav_c = float(np.prod(1.0 + c300[mw]))
    csi300_windows[wn] = {"nav_mult": round(nav_c, 4), "cum_ret_pct": round((nav_c - 1.0) * 100.0, 2)}

s0 = json.loads((OUT_DIR / "step0_coverage_and_scissors.json").read_text(encoding="utf-8"))
s2a = json.loads((CACHE_DIR / "step2a_is_results.json").read_text(encoding="utf-8"))
s2b = json.loads((CACHE_DIR / "step2b_oos_results.json").read_text(encoding="utf-8"))
s3 = json.loads((CACHE_DIR / "step3_merged_results.json").read_text(encoding="utf-8"))

verdicts = {
    "3to4": {
        "status": "PASS",
        "rule": "34_Imm1_Reopen_G6580 (risk7>=1剥离15:00首阴豁免 + 10:00起二次炸板且破均价线t+1卖出 + 13:45护利底线由+5%/+7%收紧至+6.5%/+8%)",
        "perturbation": "Reopen_k2(vwap=True) 6/6 IS & 6/6 OOS; G1345_tight 8/12 IS & 12/12 OOS; Imm1零新增连续参数",
        "1m_diff_bps": s2b["m1_granular_audit"]["3to4_Full"]["diff_bps"],
    },
    "20cm": {
        "status": "PASS",
        "rule": "20_Trail_1315_a8_d35_vw (13:15起日内峰值>=+8.0%且自峰值回撤>=3.5pp并跌破均价线时t+1卖出; 保留原0.30%穿价限价止盈优先)",
        "perturbation": "16/16 (100%) IS, 16/16 (100%) OOS, 16/16 (100%) FULL, 16/16 (100%) Calmar",
        "1m_diff_bps": s2b["m1_granular_audit"]["20cm"]["diff_bps"],
        "rejected_subrule": "20_Stop_1315 (OOS负贡献: 11.71x->11.11x, 25% OOS pass) & 20_AMFade (合并V23.1 IS负贡献: 489.9k->446.6k)",
    },
    "2to3": {
        "status": "PASS",
        "rule": "23_Combo_UVwap1030k4_AllVwap1330m2 (D3不涨停股10:30起连续4根5m破均价线t+1卖出 + 全部持仓13:30起连续3根破均价线且涨幅<=-2%t+1卖出)",
        "perturbation": "UVwap1030 15/15 IS & 12/15 (80%) OOS; Combo 54/54 IS & 40/54 (74.1%) OOS & 54/54 FULL",
        "1m_diff_bps": s2b["m1_granular_audit"]["2to3_Combo"]["diff_bps"],
    },
    "high": {
        "status": "REJECT",
        "reason": "IS样本仅16笔,全部IS微调(14:35尾盘炸板/13:45护利)在OOS(n=22)均跑输基准(4.83x->4.47x..4.71x),扰动OOS通过率0/4;保留93%双异动+首阴豁免",
    },
    "1to2": {
        "status": "REJECT",
        "reason": "IS护利规则(10.93x vs 9.37x)在OOS彻底崩塌(39.29x->16.92x..26.30x),25组参数扰动OOS通过率0/25(0%),并入V23.1使OOS降至10,110x;保留10:30均价线(M1豁免)+14:30尾盘出清",
    },
    "4to5": {
        "status": "REJECT",
        "reason": "样本极小(IS仅14笔/仅5笔变动,合并单仓仅14笔/变动极微,IS仅1.88x->1.93x),新增利润不足以排除过拟合;保留现有13:45护利",
    },
    "fangong": {
        "status": "REJECT",
        "reason": "Tape17 OOS(n=3)零触发(1.235x==1.235x),Union22 OOS(n=8)反被截断大牛股(2.001x->1.917x,-5.18pp),参数扰动OOS仅33.3%胜基线;保留5日持股反攻框架",
    },
    "pry": {
        "status": "REJECT",
        "reason": "全5年仅11笔(合并单仓仅4笔/OOS仅0笔),峰谷回撤仅2.54pp,无统计支撑改动",
    },
}

summary = {
    "meta": {
        "study_dir": str(OUT_DIR),
        "sample_window": "2021-01-01..2026-11-16",
        "is_window": "2021-11-16..2024-12-31",
        "oos_window": "2025-01-01..2026-11-16",
        "execution_model": "Causal bar[t] trigger -> bar[t+1] open fill (+DtDefer)",
    },
    "csi300_windows": csi300_windows,
    "verdicts": verdicts,
    "coverage_and_scissors": s0,
    "standalone_oos_validation": s2b["oos_validation"],
    "perturbation_summary": s2b["perturbation_summary"],
    "m1_granular_audit": s2b["m1_granular_audit"],
    "merged_v231_comparison": s3["merged_experiments"],
    "slippage_stress": s3["slippage_stress"],
    "truncation_proof": s3["truncation_proof"],
    "q8_top5_audit": s3["q8_top5_audit"],
}

(OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print("CSI300 Windows:", csi300_windows)
for mid in ("00_V231_Orig", "01_V231_StrictT1_Base", "U3_Core_20TrOnly", "U5_Full_20TrOnly", "U6_Full20Tr_DynResel"):
    w = s3["merged_experiments"][mid]["windows"]
    print(f"MODEL {mid}:")
    for wn, _, _, _ in FUSION_WINS:
        m = w[wn]
        print(f"  {wn:14s}: n={m['n']:3d} nav={m['nav']} mdd={m['mdd_pct']}% sh={m['sharpe']} cal={m['calmar']} xs300_pp={m['excess_csi300_pp']} p={m['perm_p_1s_ref']}")
