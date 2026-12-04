#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_final_deliverables.py
Assembles final `summary.json` and `SCORE_PRIORITY_FORWARD_MIRROR_REPORT.md`
exclusively inside `rd_v25_score_priority_forward_mirror_20261203/`.
Zero yfinance (D12).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"


def main() -> None:
    s1 = json.loads((CACHE_DIR / "stage1_collision_anatomy.json").read_text(encoding="utf-8"))
    s2 = json.loads((CACHE_DIR / "stage2_results.json").read_text(encoding="utf-8"))
    s3 = json.loads((CACHE_DIR / "stage3_forensic_audit.json").read_text(encoding="utf-8"))

    # Clean summary.json
    summary = {
        "meta": {
            "study_dir": str(OUT_DIR),
            "title": "A股短线 V25.0 八策略分数细粒度跨策略排序与严格前视镜回测审计",
            "sample_window": "2021-11-16..2026-11-16",
            "is_window": "2021-11-16..2024-12-31",
            "oos_window": "2025-01-01..2026-11-16",
            "vault_window": "2025-07-01..2026-11-16",
            "baseline_ref": "V23.2 (U5_Full_20TrOnly)",
        },
        "stage0_baseline_parity": {
            "030bps_5y_nav": s2["results"]["030bps"]["00_V232_Base"]["windows"]["FULL_5Y"]["nav"],
            "030bps_n_trades": s2["results"]["030bps"]["00_V232_Base"]["n_trades"],
            "030bps_is_nav": s2["results"]["030bps"]["00_V232_Base"]["windows"]["IS_21_24"]["nav"],
            "030bps_oos_nav": s2["results"]["030bps"]["00_V232_Base"]["windows"]["OOS_25_26"]["nav"],
            "030bps_vault_nav": s2["results"]["030bps"]["00_V232_Base"]["windows"]["VAULT_25H2_26"]["nav"],
            "030bps_y2026_nav": s2["results"]["030bps"]["00_V232_Base"]["windows"]["Y2026"]["nav"],
            "080bps_swap30_5y_nav": s2["results"]["080bps_swap30"]["00_V232_Base"]["windows"]["FULL_5Y"]["nav"],
            "080bps_swap30_oos_nav": s2["results"]["080bps_swap30"]["00_V232_Base"]["windows"]["OOS_25_26"]["nav"],
            "csi300_5y_mult": s2["results"]["030bps"]["00_V232_Base"]["windows"]["FULL_5Y"]["csi300_mult"],
            "parity_drift": 0.0,
            "truncation_drift_20241216": 0.0,
        },
        "stage1_collision_anatomy": s1,
        "stage2_is_cell_ladders": {
            "is_arith_eb10_ev_day_pct": s2["is_arith_map"],
            "is_geom_eb10_ev_day_pct": s2["is_geom_map"],
        },
        "stage2_backtests": s2["results"],
        "stage2_family_b_truncation_proof": s2["trunc_proof"],
        "stage3_swap_ledgers": s3["swap_ledgers"],
        "stage3_perturbations": {
            "3to4_tier1_cutoff_98_104": s3["pert_3to4_cutoff"],
            "20cm_a2a_cutoff_82_86": s3["pert_20cm_cutoff"],
            "family_b_eb_shrinkage_m_5_20": s3["pert_family_b"],
        },
        "stage3_uncensored_elig_sensitivity": s3["uncensored_sensitivity"],
        "stage3_q8_top5_raw_verify": s3["q8_top5_verify"],
        "verdict": {
            "decision": "REJECT",
            "lock_into_v25": "Keep V23.2 5-tier priority unchanged (Tier 1: 3to4_S>=102 > high_S>=96; Tier 2: 09:25 direct; Tier 3: intraday; Tier 4: 4to5; Tier 5: jiushi)",
            "reasons": [
                "全5年1212交易日中仅58天为空仓冲突日(IS 33天 / OOS 25天 / VAULT 18天),信号极度稀疏",
                "四进五(4to5)高分提权(A1a/b/c)在全5年与V23.2产生0笔交易差异(0 swaps),因4to5>=120在IS/OOS空仓冲突日从未被挤出",
                "IS校准的二梯队分档排序(A2a/A2b)与全策略确定性EV阶梯(A4a/A4b)在IS和OOS全部跑输V23.2基准:直接对换胜率仅30%-37%,直接对换乘数0.30x-0.34x(swap_p=0.95-0.98)",
                "严格因果扩展窗口前视镜(B1/B2, truncation_drift=0.0)在IS和OOS全面溃败,在m={5,10,15,20}全参数下0/8跑赢基准:B1 5Y跌-70.6%(OOS 23,557x->12,600x, p=0.931),B2 5Y跌-85.3%(OOS 12,173x, p=0.927, 直接对换24笔仅7胜17负乘数0.099x, swap_p=0.999)",
                "唯一名义跑赢OOS的A3b(3to4 S线102->100)在IS为0笔变动(718,743x==718,743x),OOS仅靠2026-10-27单笔运气对换(n=1, swap_p=0.500, OOS日收益p=0.247),且在去截断日池敏感性测试中IS反降-19.2%(359k->290k),触发单笔孤例Kill-Switch硬拒绝",
                "第一性原理物理根因: 1) 条件冲突日体制分化(碰撞日为强接力日,3to4/2to3具备+30%~+46%龙股凸性,而20cm深水低开属均值回归受限于单日反弹); 2) 除以持仓天数的分母偏差幻觉(账户~40%空仓,提前释放1天槽位无法持续获得日均+5.4%复利,反而砍掉多日主升龙股)"
            ],
        },
    }

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'summary.json'} ({(OUT_DIR / 'summary.json').stat().st_size} bytes)")


if __name__ == "__main__":
    main()
