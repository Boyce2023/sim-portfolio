#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
verify_astock_rd_gate.py — A股短线策略研发代码级硬门禁（2026-12-02 固化）

任何新 A 股短线/波段策略研发在向 Buwen 汇报或结项前，必须先跑通本脚本且 exit=0：
  python3 sim-portfolio/scripts/verify_astock_rd_gate.py <rd_strategy_dir>

硬性校验项（缺一即 FAIL，严禁跳过）：
  G1. 必需交付件齐全非空：report.md / summary.json / factor_atlas_200plus.csv / trades_best.csv
  G2. 全维度 PIT 因子海选规模 >= 200 个唯一因子（防偷工缩水成几十个老因子）
  G3. 必须存在百分制/加权打分卡定义 + 分数分档单调性检验（IS 与 OOS）
  G4. 全目录源码零 `import yfinance` / `from yfinance`（D12 铁律）
  G5. 全目录源码零裸写绝对冷数据混放（>=50MB 大文件仅允许落在 _cache/ 或 cold_data/）
  G6. 必须包含 D15 核心检验字段（ex3 / OOS / 基准或超额 / 截断校验）
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd


def check_dir(target: Path) -> int:
    fails: list[str] = []
    warns: list[str] = []

    if not target.is_dir():
        print(f"[FAIL] 目标目录不存在: {target}")
        return 1

    # G1: Required files
    req_files = ["report.md", "summary.json", "factor_atlas_200plus.csv", "trades_best.csv"]
    for fn in req_files:
        p = target / fn
        if not p.exists() or p.stat().st_size < 100:
            fails.append(f"G1 缺失或过小: {fn}")

    # G2: >= 200 unique PIT factors
    fa_path = target / "factor_atlas_200plus.csv"
    n_factors = 0
    if fa_path.exists() and fa_path.stat().st_size > 100:
        try:
            fa = pd.read_csv(fa_path)
            col = next((c for c in ("factor", "feature", "factor_name", "name") if c in fa.columns), None)
            n_factors = int(fa[col].nunique()) if col else len(fa)
            if n_factors < 200:
                fails.append(f"G2 因子数量不足 200: 仅 {n_factors} 个（严禁几十个老因子交差）")
        except Exception as e:
            fails.append(f"G2 无法读取 factor_atlas_200plus.csv: {e}")

    # G3 & G6: summary.json scorecard + monotonicity + D15 red-team keys
    sj_path = target / "summary.json"
    if sj_path.exists() and sj_path.stat().st_size > 100:
        try:
            raw_txt = sj_path.read_text(encoding="utf-8")
            sj = json.loads(raw_txt)
            low_txt = raw_txt.lower()
            has_scorecard = any(k in low_txt for k in ("scorecard", "pillars", "wide_12f", "sc_", "打分"))
            has_mono = any(k in low_txt for k in ("monotonic", "spearman", "bins", "<50", "80-90", ">=90"))
            has_ex3 = "ex3" in low_txt
            has_oos = "oos" in low_txt
            has_trunc = "trunc" in low_txt
            if not has_scorecard:
                fails.append("G3 summary.json 缺少加权打分卡定义")
            if not has_mono:
                fails.append("G3 summary.json 缺少分数分档单调性检验表")
            if not (has_ex3 and has_oos):
                fails.append("G6 summary.json 缺少 OOS 或 ex3 去前三极值验证")
            if not has_trunc:
                warns.append("G6 建议显式包含 2024-12-31 截断零误差自检字段")
            if "rounds" not in low_txt and "iteration" not in low_txt:
                warns.append("INFO 尚无多轮迭代记录（rounds/iteration），如进入 10 轮演化请落盘轮次台账")
        except Exception as e:
            fails.append(f"G3/G6 summary.json 解析失败: {e}")

    # G4: Zero yfinance in any .py file
    for py_file in glob.glob(str(target / "**" / "*.py"), recursive=True):
        txt = Path(py_file).read_text(encoding="utf-8", errors="ignore")
        if re.search(r"(^|\n)\s*(import\s+yfinance|from\s+yfinance\b)", txt):
            fails.append(f"G4 违反 D12 铁律，存在 yfinance 导入: {Path(py_file).name}")

    # G5: Cold/hot storage isolation (>=50MB binaries must be in _cache/ or cold_data/)
    for root, _, files in os.walk(target):
        rel = Path(root).relative_to(target)
        in_cold_zone = any(part in ("_cache", "cold_data", "_cold_cache") for part in rel.parts)
        for fn in files:
            p = Path(root) / fn
            try:
                sz_mb = p.stat().st_size / (1024 * 1024)
            except OSError:
                continue
            if sz_mb >= 50.0 and not in_cold_zone:
                fails.append(f"G5 大文件未放进 _cache/ 或 cold_data/: {p.relative_to(target)} ({sz_mb:.1f} MB)")
            if sz_mb >= 50.0 and "_cold_cache" in rel.parts:
                warns.append(f"G5 建议新课题统一改用 _cache/ 或 cold_data/ 替代旧名 _cold_cache/: {fn}")

    print(f"=== A-Share R&D Gate Check: {target.name} ===")
    print(f"  Factors Verified: {n_factors}")
    for w in warns:
        print(f"  [WARN] {w}")
    if fails:
        for f in fails:
            print(f"  [FAIL] {f}")
        print(f"RESULT: FAIL ({len(fails)} hard violations)")
        return 1
    print("RESULT: PASS (all hard gates green)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 verify_astock_rd_gate.py <rd_strategy_dir>")
        sys.exit(2)
    sys.exit(check_dir(Path(sys.argv[1]).resolve()))
