#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
verify_astock_rd_gate.py — A股短线策略研发代码级硬门禁 V3.0（2026-12-03 极简防过拟合升级）

用法：
  python3 sim-portfolio/scripts/verify_astock_rd_gate.py <rd_strategy_dir> [--mode v3|v2|legacy] [--track logic|scorecard]

默认模式为 --mode v3 --track logic（向后 100% 兼容 --mode v2 与 --mode legacy）：
  V3.0（--mode v3）彻底废除 V2.0「强制 >=200 因子海选 + 强制 0-100 打分卡 + 机器学习豁免」温床，
  针对 --track logic（极简资金逻辑/暂态/短波段，默认）与 --track scorecard（极简等权/粗整数打分卡）执行：
    G1.     必需交付件齐全非空：report.md / summary.json / trades_best.csv（不强制 factor_atlas_200plus.csv）
    G2_V3.  书面资金逻辑假设 + 极简调优自由度（拆分物理排雷）与零黑箱：
              - hypothesis 非空（写明谁卖、谁买、何时失效）
              - 优先读取 tuned_dof（缺省向后兼容回退至 dof）：
                tuned_dof <= 15（logic 轨）或 tuned_dof <= 20（scorecard 轨），且 n_trades / tuned_dof >= 3.0
              - hygiene_gates 可选记录（剔 ST/毒公告/停牌/非一字可买/跌停顺延等物理排雷常识，不计入 tuned_dof 上限）
              - ml_blackbox_rules == 0（硬性归零，V3 模式下零豁免）
              - scorecard 轨额外要求 equal/coarse 整数权重（scorecard_weights 全为整数，无小数微调）
    G3_V3.  留一消融与明确失效退出：
              - ablation_verified == True（布尔真值，每条保留规则均经留一消融证真）
              - invalidation_rule 非空（实盘明确的失效停手或止损条件）
    G4/G5.  全目录代码与存储卫生：
              - 零 import yfinance / from yfinance（D12）
              - 零非 ?mode=ro 的 sqlite3 连接或写入（防污染共享 PIT 数据库）
              - >=50MB 大文件仅允许落在 _cache/ 或 cold_data/
    G6_V3.  D15 与摩擦完备性（禁止单口径挑好看报告）：
              - summary.json 必须同时包含非空的 ex3 / oos / csi300(hs300)超额 / 80bps压力 / daily_ew / slot
    G8-G10. 统计防伪硬护栏：
              - scorecard 轨强制 score_monotonicity_spearman > 0.0
              - max_threshold_cliff_pp <= 2.5
              - selection_alpha_oos_pp > 0.0（样本外跑赢同板原始基础池）
              - abs(truncation_drift) <= 1e-6
              - perturbation_pass_rate 与 pbo 不能同时缺失；在场项必须达标
                （perturbation_pass_rate >= 0.70；pbo <= 0.25）

V2.0（--mode v2）与 Legacy（--mode legacy）保持 100% 原样逻辑不变，确保历史脚本与 astock2 既有调用零破坏。
"""
from __future__ import annotations

import ast
import argparse
import glob
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

GATE_V2_SCHEMA = """GATE_V2_SCHEMA (populate under summary.json["gate_v2"] or top-level keys):
{
  "gate_v2": {
    "n_trades": 90,
    "dof": 12,
    "n_over_dof": 7.5,
    "ml_blackbox_rules": 0,
    "ml_waiver_reason": "",
    "score_monotonicity_spearman": 0.85,
    "max_threshold_cliff_pp": 1.20,
    "selection_alpha_oos_pp": 2.40,
    "truncation_drift": 0.0,
    "pbo": 0.12,
    "perturbation_pass_rate": 0.85
  }
}"""

GATE_V3_SCHEMA = """GATE_V3_SCHEMA (populate under summary.json["gate_v3"] or top-level keys):
{
  "gate_v3": {
    "hypothesis": "谁在恐慌抛售、谁在T+1承接、何时逻辑失效",
    "invalidation_rule": "连续亏损4笔或市场成交额跌破阈值即停机退出",
    "ablation_verified": true,
    "n_trades": 75,
    "tuned_dof": 10,
    "hygiene_gates": 5,
    "n_over_dof": 7.5,
    "ml_blackbox_rules": 0,
    "max_threshold_cliff_pp": 1.20,
    "selection_alpha_oos_pp": 2.40,
    "truncation_drift": 0.0,
    "perturbation_pass_rate": 0.85,
    "pbo": 0.12,
    "score_monotonicity_spearman": 0.80,
    "scorecard_weights": {"f1": 1, "f2": 1, "f3": 1, "f4": 1, "f5": 1}
  },
  "d15_metrics": {
    "daily_ew": {"oos_pct": 2.1, "ex3_pct": 1.4},
    "slot": {"oos_pct": 2.5, "ex3_pct": 1.7},
    "oos": {"mean_pct": 2.5},
    "ex3": {"oos_pct": 1.7},
    "csi300_excess": {"oos_pp": 3.2},
    "stress_80bps": {"oos_pct": 1.9}
  }
}"""


def _extract_numeric(
    sj: dict[str, Any],
    gate_block: dict[str, Any] | None,
    keys: tuple[str, ...],
) -> tuple[str | None, float | None, str | None]:
    """Extract a real finite numeric value from gate block first, then top-level summary."""
    containers: list[dict[str, Any]] = []
    if isinstance(gate_block, dict):
        containers.append(gate_block)
    containers.append(sj)

    for container in containers:
        for k in keys:
            if k not in container:
                continue
            val = container[k]
            if val is None:
                continue
            if isinstance(val, bool):
                return k, None, f"非法布尔值 {val!r}（必须为真实数值）"
            if not isinstance(val, (int, float)):
                return k, None, f"非数值类型 {val!r} ({type(val).__name__})"
            fval = float(val)
            if not math.isfinite(fval):
                return k, None, f"非有限数值 {val!r}"
            return k, fval, None
    return None, None, None


def _extract_str(
    sj: dict[str, Any],
    gate_block: dict[str, Any] | None,
    keys: tuple[str, ...],
) -> str:
    containers: list[dict[str, Any]] = []
    if isinstance(gate_block, dict):
        containers.append(gate_block)
    containers.append(sj)

    for container in containers:
        for k in keys:
            val = container.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _extract_raw(
    sj: dict[str, Any],
    gate_block: dict[str, Any] | None,
    keys: tuple[str, ...],
) -> tuple[str | None, Any, bool]:
    containers: list[dict[str, Any]] = []
    if isinstance(gate_block, dict):
        containers.append(gate_block)
    containers.append(sj)
    for container in containers:
        for k in keys:
            if k in container:
                return k, container[k], True
    return None, None, False


def _iter_py_files(target: Path) -> list[Path]:
    files: list[Path] = []
    for py_str in glob.glob(str(target / "**" / "*.py"), recursive=True):
        p = Path(py_str)
        if "__pycache__" in p.parts:
            continue
        files.append(p)
    return sorted(files)


def _check_yfinance_imports(target: Path, fails: list[str]) -> None:
    for p in _iter_py_files(target):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        hit = bool(re.search(r"(^|\n)\s*(import\s+yfinance|from\s+yfinance\b)", txt))
        if not hit:
            try:
                tree = ast.parse(txt, filename=str(p))
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        if any(a.name == "yfinance" or a.name.startswith("yfinance.") for a in node.names):
                            hit = True
                            break
                    elif isinstance(node, ast.ImportFrom):
                        if node.module and (node.module == "yfinance" or node.module.startswith("yfinance.")):
                            hit = True
                            break
            except SyntaxError:
                pass
        if hit:
            fails.append(f"G4 违反 D12 铁律，存在 yfinance 导入: {p.name}")


def _check_cold_storage(target: Path, fails: list[str], warns: list[str]) -> None:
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


def _is_memory_sqlite_arg(arg_node: ast.AST, arg_src: str) -> bool:
    if isinstance(arg_node, ast.Constant) and isinstance(arg_node.value, str):
        return arg_node.value.strip() == ":memory:"
    return '":memory:"' in arg_src or "':memory:'" in arg_src


def _expr_contains_ro_mode(node: ast.AST, txt: str, assign_map: dict[str, list[str]]) -> bool:
    seg = ast.get_source_segment(txt, node) or ""
    if "mode=ro" in seg:
        return True
    if isinstance(node, ast.Name) and node.id in assign_map:
        return any("mode=ro" in rhs for rhs in assign_map[node.id])
    return False


def _expr_has_rw_mode(node: ast.AST, txt: str, assign_map: dict[str, list[str]]) -> bool:
    seg = ast.get_source_segment(txt, node) or ""
    if re.search(r"mode=rw\b|mode=rwc\b", seg):
        return True
    if isinstance(node, ast.Name) and node.id in assign_map:
        return any(re.search(r"mode=rw\b|mode=rwc\b", rhs) for rhs in assign_map[node.id])
    return False


def _check_sqlite_ro_only(target: Path, fails: list[str]) -> None:
    """Enforce zero non-?mode=ro sqlite3 connections or writes in V3 R&D directories."""
    for p in _iter_py_files(target):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "sqlite3" not in txt:
            continue
        try:
            tree = ast.parse(txt, filename=str(p))
        except SyntaxError as e:
            fails.append(f"G4 Python 语法无法解析，无法验证 SQLite 只读安全: {p.name} ({e})")
            continue

        sqlite_aliases: set[str] = set()
        connect_aliases: set[str] = set()
        assign_map: dict[str, list[str]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "sqlite3":
                        sqlite_aliases.add(a.asname or "sqlite3")
            elif isinstance(node, ast.ImportFrom) and node.module == "sqlite3":
                for a in node.names:
                    if a.name == "connect":
                        connect_aliases.add(a.asname or "connect")
            elif isinstance(node, ast.Assign):
                rhs_seg = ast.get_source_segment(txt, node.value) or ""
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        assign_map.setdefault(tgt.id, []).append(rhs_seg)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
                rhs_seg = ast.get_source_segment(txt, node.value) or ""
                assign_map.setdefault(node.target.id, []).append(rhs_seg)

        if not sqlite_aliases and not connect_aliases:
            continue

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            is_sqlite_connect = False
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "connect"
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id in sqlite_aliases
            ):
                is_sqlite_connect = True
            elif isinstance(node.func, ast.Name) and node.func.id in connect_aliases:
                is_sqlite_connect = True
            if not is_sqlite_connect:
                continue

            arg0: ast.AST | None = node.args[0] if node.args else None
            if arg0 is None:
                for kw in node.keywords:
                    if kw.arg == "database":
                        arg0 = kw.value
                        break
            if arg0 is None:
                fails.append(f"G4 违反只读数据库铁律: {p.name}:L{node.lineno} sqlite3.connect 缺少路径参数")
                continue

            arg0_src = ast.get_source_segment(txt, arg0) or ""
            if _is_memory_sqlite_arg(arg0, arg0_src):
                continue

            has_uri_true = any(
                kw.arg == "uri" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            )
            has_ro = _expr_contains_ro_mode(arg0, txt, assign_map)
            has_rw = _expr_has_rw_mode(arg0, txt, assign_map)
            if has_rw or not has_ro or not has_uri_true:
                fails.append(
                    f"G4 违反只读数据库铁律: {p.name}:L{node.lineno} sqlite3.connect 必须使用 ?mode=ro 且 uri=True"
                )


def _check_gate_v2(sj: Any, fails: list[str]) -> tuple[list[str], str]:
    missing_keys: list[str] = []
    if not isinstance(sj, dict):
        fails.append("G7-G10 summary.json 顶层必须为 JSON object（无法校验 gate_v2 数值护栏）")
        return ["gate_v2"], ""

    gate_v2_raw = sj.get("gate_v2")
    if gate_v2_raw is not None and not isinstance(gate_v2_raw, dict):
        fails.append("G7-G10 summary.json['gate_v2'] 存在但不是 JSON object")
        gate_v2 = None
    else:
        gate_v2 = gate_v2_raw

    # Extract shared PBO early because both G7 waiver and G10 consume it.
    _, pbo, err_pbo = _extract_numeric(sj, gate_v2, ("pbo",))

    # G7: DOF / Sample-Size & Anti-Blackbox Hard Rail
    _, n_trades, err_nt = _extract_numeric(sj, gate_v2, ("n_trades",))
    _, dof, err_dof = _extract_numeric(sj, gate_v2, ("dof",))
    _, n_over_dof, err_nod = _extract_numeric(sj, gate_v2, ("n_over_dof",))
    _, ml_rules, err_ml = _extract_numeric(sj, gate_v2, ("ml_blackbox_rules",))

    if err_nt:
        fails.append(f"G7 n_trades 无效: {err_nt}")
    elif n_trades is None:
        fails.append("G7 缺失必需数值字段: n_trades")
        missing_keys.append("n_trades")

    if err_dof:
        fails.append(f"G7 dof 无效: {err_dof}")
    elif dof is None:
        fails.append("G7 缺失必需数值字段: dof")
        missing_keys.append("dof")

    if err_nod:
        fails.append(f"G7 n_over_dof 无效: {err_nod}")

    ratio_str = "NA"
    if n_trades is not None and dof is not None:
        if n_trades <= 0 or dof <= 0:
            fails.append(f"G7 样本量与自由度必须 > 0 (n_trades={n_trades:g}, dof={dof:g})")
        else:
            ratio = n_trades / dof
            ratio_str = f"{ratio:.2f} ({n_trades:g}/{dof:g})"
            if ratio < 3.0:
                fails.append(
                    f"G7 样本自由度比不达标: n_trades/dof = {n_trades:g}/{dof:g} = {ratio:.2f} < 3.0"
                )
            if n_over_dof is not None:
                if n_over_dof < 3.0 and ratio >= 3.0:
                    fails.append(f"G7 n_over_dof 不达标: {n_over_dof:.2f} < 3.0")
                elif abs(n_over_dof - ratio) > 0.1:
                    fails.append(
                        f"G7 n_over_dof ({n_over_dof:.3f}) 与 n_trades/dof ({ratio:.3f}) 不一致"
                    )
    elif n_over_dof is not None and n_over_dof < 3.0:
        fails.append(f"G7 n_over_dof 不达标: {n_over_dof:.2f} < 3.0")

    if err_ml:
        fails.append(f"G7 ml_blackbox_rules 无效: {err_ml}")
    elif ml_rules is None:
        fails.append("G7 缺失必需数值字段: ml_blackbox_rules")
        missing_keys.append("ml_blackbox_rules")
    elif ml_rules < 0:
        fails.append(f"G7 ml_blackbox_rules 不能为负: {ml_rules:g}")
    elif ml_rules > 0:
        waiver = _extract_str(sj, gate_v2, ("ml_waiver_reason",))
        waiver_errs: list[str] = []
        if not waiver:
            waiver_errs.append("缺少非空 ml_waiver_reason")
        if err_pbo:
            waiver_errs.append(f"pbo 无效({err_pbo})")
        elif pbo is None:
            waiver_errs.append("缺少 pbo (须 <= 0.15)")
        elif pbo < 0.0 or pbo > 0.15:
            waiver_errs.append(f"pbo={pbo:.3f} 不满足 <= 0.15")
        if waiver_errs:
            fails.append(
                f"G7 反黑箱硬护栏触发: ml_blackbox_rules={ml_rules:g} > 0 且未通过豁免 ({'; '.join(waiver_errs)})"
            )

    # G8: Score Monotonicity & Threshold Cliff Hard Rail
    k_sp, spearman, err_sp = _extract_numeric(
        sj, gate_v2, ("score_monotonicity_spearman", "monotonicity_spearman")
    )
    _, cliff_pp, err_cl = _extract_numeric(sj, gate_v2, ("max_threshold_cliff_pp",))

    if err_sp:
        fails.append(f"G8 {k_sp} 无效: {err_sp}")
    elif spearman is None:
        fails.append("G8 缺失必需数值字段: score_monotonicity_spearman (或 monotonicity_spearman)")
        missing_keys.append("score_monotonicity_spearman")
    elif spearman <= 0.0:
        fails.append(
            f"G8 评分单调性不达标: {k_sp}={spearman:.4f} <= 0.0 (严禁斜率倒挂或零单调性)"
        )

    if err_cl:
        fails.append(f"G8 max_threshold_cliff_pp 无效: {err_cl}")
    elif cliff_pp is None:
        fails.append("G8 缺失必需数值字段: max_threshold_cliff_pp")
        missing_keys.append("max_threshold_cliff_pp")
    elif cliff_pp < 0.0:
        fails.append(f"G8 max_threshold_cliff_pp 不能为负: {cliff_pp:.2f}")
    elif cliff_pp > 2.5:
        fails.append(
            f"G8 阈值悬崖超限: max_threshold_cliff_pp={cliff_pp:.2f}pp > 2.50pp (严禁单阈值垂直悬崖)"
        )

    # G9: Pure Selection Alpha over Matched Raw Base Pool
    _, sel_alpha, err_sa = _extract_numeric(sj, gate_v2, ("selection_alpha_oos_pp",))
    if err_sa:
        fails.append(f"G9 selection_alpha_oos_pp 无效: {err_sa}")
    elif sel_alpha is None:
        fails.append("G9 缺失必需数值字段: selection_alpha_oos_pp")
        missing_keys.append("selection_alpha_oos_pp")
    elif sel_alpha <= 0.0:
        fails.append(
            f"G9 OOS 纯选股超额不达标: selection_alpha_oos_pp={sel_alpha:+.2f}pp <= 0.00pp (相对同源基础池无正 Alpha)"
        )

    # G10: Overfit Probability / Perturbation & Zero-Drift Truncation
    _, trunc_drift, err_td = _extract_numeric(sj, gate_v2, ("truncation_drift",))
    _, pert_pass, err_ppr = _extract_numeric(sj, gate_v2, ("perturbation_pass_rate",))

    if err_td:
        fails.append(f"G10 truncation_drift 无效: {err_td}")
    elif trunc_drift is None:
        fails.append("G10 缺失必需数值字段: truncation_drift")
        missing_keys.append("truncation_drift")
    elif abs(trunc_drift) > 1e-6:
        fails.append(
            f"G10 物理截断漂移超限: abs(truncation_drift)={abs(trunc_drift):.2e} > 1e-6"
        )

    if err_pbo:
        fails.append(f"G10 pbo 无效: {err_pbo}")
    if err_ppr:
        fails.append(f"G10 perturbation_pass_rate 无效: {err_ppr}")

    if pbo is None and pert_pass is None and not err_pbo and not err_ppr:
        fails.append("G10 缺失必需字段: 至少需提供 pbo (<=0.25) 或 perturbation_pass_rate (>=0.70)")
        missing_keys.append("pbo / perturbation_pass_rate")
    else:
        if pbo is not None and (pbo < 0.0 or pbo > 0.25):
            fails.append(f"G10 过拟合概率超限: pbo={pbo:.3f} (要求 0 <= pbo <= 0.25)")
        if pert_pass is not None and (pert_pass < 0.0 or pert_pass < 0.70):
            fails.append(
                f"G10 邻域扰动通过率不足: perturbation_pass_rate={pert_pass:.3f} < 0.70"
            )

    summary_str = (
        f"n/dof={ratio_str}, ml_rules={ml_rules if ml_rules is not None else 'NA'}, "
        f"spearman={f'{spearman:.3f}' if spearman is not None else 'NA'}, "
        f"cliff={f'{cliff_pp:.2f}pp' if cliff_pp is not None else 'NA'}, "
        f"sel_alpha={f'{sel_alpha:+.2f}pp' if sel_alpha is not None else 'NA'}, "
        f"trunc_drift={f'{trunc_drift:.2e}' if trunc_drift is not None else 'NA'}, "
        f"pbo={f'{pbo:.3f}' if pbo is not None else 'NA'}, "
        f"pert_pass={f'{pert_pass:.3f}' if pert_pass is not None else 'NA'}"
    )
    return missing_keys, summary_str


def _is_nonempty_metric(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, (int, float)):
        return math.isfinite(float(val))
    if isinstance(val, str):
        return bool(val.strip())
    if isinstance(val, (dict, list, tuple)):
        return len(val) > 0
    return False


def _collect_nonempty_keys(obj: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if _is_nonempty_metric(v):
                found.add(kl)
            if isinstance(v, (dict, list)):
                found.update(_collect_nonempty_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                found.update(_collect_nonempty_keys(item))
    return found


def _extract_scorecard_weights(sj: dict[str, Any], gate_v3: dict[str, Any] | None) -> tuple[Any, str]:
    containers: list[dict[str, Any]] = []
    if isinstance(gate_v3, dict):
        containers.append(gate_v3)
    containers.append(sj)

    for c in containers:
        for k in ("scorecard_weights", "weights"):
            if k in c and c[k] is not None:
                return c[k], k
    sc = sj.get("scorecard")
    if isinstance(sc, dict):
        for k in ("scorecard_weights", "weights"):
            if k in sc and sc[k] is not None:
                return sc[k], f"scorecard.{k}"
        if sc:
            return sc, "scorecard"
    return None, ""


def _validate_integer_weights(weights_obj: Any, src_label: str, fails: list[str]) -> None:
    vals: list[tuple[str, Any]] = []
    if isinstance(weights_obj, dict):
        skip_meta = {"cutoff", "threshold", "base", "base_score", "min_score", "max_score", "n_factors"}
        for k, v in weights_obj.items():
            if str(k).lower() in skip_meta:
                continue
            if isinstance(v, (int, float, bool)):
                vals.append((str(k), v))
            elif isinstance(v, dict) and "weight" in v:
                vals.append((f"{k}.weight", v["weight"]))
    elif isinstance(weights_obj, list):
        for i, v in enumerate(weights_obj):
            if isinstance(v, dict) and "weight" in v:
                vals.append((f"[{i}].weight", v["weight"]))
            else:
                vals.append((f"[{i}]", v))
    else:
        fails.append(f"G2_V3 {src_label} 必须为 dict 或 list，禁止非结构化权重")
        return

    if not vals:
        fails.append(f"G2_V3 {src_label} 不能为空，scorecard 轨必须明确列出整数权重")
        return

    non_int: list[str] = []
    for name, w in vals:
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)):
            non_int.append(f"{name}={w!r}")
        elif abs(float(w) - round(float(w))) > 1e-6:
            non_int.append(f"{name}={w}")
    if non_int:
        fails.append(
            f"G2_V3 scorecard 轨严禁小数微调或机器学习连续权重（须为等权或粗整数）: {', '.join(non_int)}"
        )


def _check_gate_v3(sj: Any, track: str, fails: list[str], warns: list[str] | None = None) -> tuple[list[str], str]:
    if warns is None:
        warns = []
    missing_keys: list[str] = []
    if not isinstance(sj, dict):
        fails.append("G2_V3-G10 summary.json 顶层必须为 JSON object")
        return ["gate_v3"], ""

    gate_v3_raw = sj.get("gate_v3")
    if gate_v3_raw is not None and not isinstance(gate_v3_raw, dict):
        fails.append("G2_V3-G10 summary.json['gate_v3'] 存在但不是 JSON object")
        gate_v3 = None
    else:
        gate_v3 = gate_v3_raw

    # G2_V3: Logic Hypothesis & Simplicity + Hard Zero ML
    hypothesis = _extract_str(sj, gate_v3, ("hypothesis", "logic_hypothesis", "capital_flow_hypothesis"))
    if not hypothesis:
        fails.append("G2_V3 缺失书面资金逻辑假设 hypothesis（须说明谁在卖出、谁在承接、何时失效）")
        missing_keys.append("hypothesis")

    _, n_trades, err_nt = _extract_numeric(sj, gate_v3, ("n_trades",))
    k_td, tuned_dof, err_tdof = _extract_numeric(sj, gate_v3, ("tuned_dof",))
    if k_td is None and err_tdof is None:
        k_dof, tuned_dof, err_tdof = _extract_numeric(sj, gate_v3, ("dof",))
        dof_key = k_dof or "tuned_dof"
    else:
        dof_key = k_td or "tuned_dof"
    _, n_over_dof, err_nod = _extract_numeric(sj, gate_v3, ("n_over_dof",))
    _, ml_rules, err_ml = _extract_numeric(sj, gate_v3, ("ml_blackbox_rules",))
    _, hygiene_raw, hygiene_found = _extract_raw(sj, gate_v3, ("hygiene_gates",))

    hygiene_str = ""
    if hygiene_found and hygiene_raw is not None:
        if isinstance(hygiene_raw, bool):
            fails.append(f"G2_V3 hygiene_gates 非法布尔值 {hygiene_raw!r}（应为非负数值或过滤项列表）")
        elif isinstance(hygiene_raw, (int, float)):
            hval = float(hygiene_raw)
            if not math.isfinite(hval) or hval < 0:
                fails.append(f"G2_V3 hygiene_gates 无效数值 {hygiene_raw!r}（须为 >= 0 的有限数值）")
            else:
                hygiene_str = f", hygiene_gates={hval:g}"
        elif isinstance(hygiene_raw, (list, tuple, dict)):
            hygiene_str = f", hygiene_gates={len(hygiene_raw)}"
        elif isinstance(hygiene_raw, str) and hygiene_raw.strip():
            hygiene_str = f", hygiene_gates={hygiene_raw.strip()}"
        else:
            fails.append(f"G2_V3 hygiene_gates 类型无效: {type(hygiene_raw).__name__}")

    max_dof = 15.0 if track == "logic" else 20.0

    if err_nt:
        fails.append(f"G2_V3 n_trades 无效: {err_nt}")
    elif n_trades is None:
        fails.append("G2_V3 缺失必需数值字段: n_trades")
        missing_keys.append("n_trades")

    if err_tdof:
        fails.append(f"G2_V3 {dof_key} 无效: {err_tdof}")
    elif tuned_dof is None:
        fails.append("G2_V3 缺失必需数值字段: tuned_dof (或兼容字段 dof)")
        missing_keys.append("tuned_dof")
    elif tuned_dof <= 0:
        fails.append(f"G2_V3 {dof_key} 必须 > 0 (当前={tuned_dof:g})")
    elif tuned_dof > max_dof:
        warns.append(
            f"参考提醒 G2_V3 规则参数偏多 ({track} 轨参考线 <= {int(max_dof)}): {dof_key}={tuned_dof:g}（仅作参考不拦截）"
        )

    if err_nod:
        fails.append(f"G2_V3 n_over_dof 无效: {err_nod}")

    ratio_str = "NA"
    if n_trades is not None and tuned_dof is not None:
        if n_trades <= 0 or tuned_dof <= 0:
            fails.append(f"G2_V3 样本量与自由度必须 > 0 (n_trades={n_trades:g}, {dof_key}={tuned_dof:g})")
        else:
            ratio = n_trades / tuned_dof
            ratio_str = f"{ratio:.2f} ({n_trades:g}/{tuned_dof:g})"
            if ratio < 3.0:
                warns.append(
                    f"参考提醒 G2_V3 样本参数比偏低: n_trades/{dof_key} = {n_trades:g}/{tuned_dof:g} = {ratio:.2f} < 3.0（仅作参考不拦截）"
                )
            if n_over_dof is not None:
                if abs(n_over_dof - ratio) > 0.1:
                    fails.append(
                        f"G2_V3 n_over_dof ({n_over_dof:.3f}) 与 n_trades/{dof_key} ({ratio:.3f}) 不一致"
                    )

    if err_ml:
        fails.append(f"G2_V3 ml_blackbox_rules 无效: {err_ml}")
    elif ml_rules is None:
        fails.append("G2_V3 缺失必需数值字段: ml_blackbox_rules")
        missing_keys.append("ml_blackbox_rules")
    elif ml_rules != 0:
        fails.append(
            f"G2_V3 触发零黑箱硬锁: ml_blackbox_rules={ml_rules:g} != 0（V3 模式严禁任何机器学习或黑箱外挂，零豁免）"
        )

    if track == "scorecard":
        weights_obj, w_src = _extract_scorecard_weights(sj, gate_v3)
        if weights_obj is None:
            fails.append("G2_V3 scorecard 轨缺失整数打分卡权重定义: scorecard_weights")
            missing_keys.append("scorecard_weights")
        else:
            _validate_integer_weights(weights_obj, w_src, fails)

    # G3_V3: Leave-One-Out Ablation & Exit Clarity
    k_ab, ab_val, ab_found = _extract_raw(sj, gate_v3, ("ablation_verified",))
    if not ab_found or ab_val is None:
        fails.append("G3_V3 缺失必需布尔字段: ablation_verified（必须为 true，证明每条保留规则经留一消融证真）")
        missing_keys.append("ablation_verified")
    elif ab_val is not True:
        warns.append(f"参考提醒 G3_V3 单条留一消融未标 true: {k_ab}={ab_val!r}（多弱因子组合可按大类消融，仅作参考）")

    inv_rule = _extract_str(sj, gate_v3, ("invalidation_rule", "exit_invalidation_rule"))
    if not inv_rule:
        fails.append("G3_V3 缺失明确实盘失效退出条件: invalidation_rule")
        missing_keys.append("invalidation_rule")

    # G6_V3: D15 + Friction Completeness (transient track only enforces applicable-window 80bps/csi300/daily_ew/slot)
    nonempty_keys = _collect_nonempty_keys(sj)
    nonempty_keys_for_oos = nonempty_keys - {"selection_alpha_oos_pp"}
    if track == "transient":
        req_d15_checks = [
            ("csi300_excess", ("csi300", "hs300", "000300", "沪深300"), "csi300_excess (沪深300超额)", nonempty_keys),
            ("80bps", ("80bps", "80_bps", "bps80", "stress_80"), "80bps (高滑点压力)", nonempty_keys),
            ("daily_ew", ("daily_ew", "daily_equal_weight", "eq_nav"), "daily_ew (按日等权)", nonempty_keys),
            ("slot", ("slot", "slot_nav", "single_slot"), "slot (单仓轮动)", nonempty_keys),
        ]
        app_win = _extract_str(sj, gate_v3, ("applicable_window", "regime_window", "window"))
        if not app_win:
            fails.append("G6_V3 transient 轨必须声明适用窗口 applicable_window（如 2026-10 至最新，严禁拿 5 年充数）")
            missing_keys.append("applicable_window")
    else:
        req_d15_checks = [
            ("ex3", ("ex3",), "ex3 (去前三极值)", nonempty_keys),
            ("oos", ("oos",), "oos (样本外)", nonempty_keys_for_oos),
            ("csi300_excess", ("csi300", "hs300", "000300", "沪深300"), "csi300_excess (沪深300超额)", nonempty_keys),
            ("80bps", ("80bps", "80_bps", "bps80", "stress_80"), "80bps (高滑点压力)", nonempty_keys),
            ("daily_ew", ("daily_ew", "daily_equal_weight", "eq_nav"), "daily_ew (按日等权)", nonempty_keys),
            ("slot", ("slot", "slot_nav", "single_slot"), "slot (单仓轮动)", nonempty_keys),
        ]
    for label, tokens, desc, key_pool in req_d15_checks:
        if not any(any(tok in k for tok in tokens) for k in key_pool):
            fails.append(f"G6_V3 summary.json 缺失完备检验字段 {desc}（严禁单口径挑好看报告）")
            missing_keys.append(label)

    # G8-G10
    k_sp, spearman, err_sp = _extract_numeric(
        sj, gate_v3, ("score_monotonicity_spearman", "monotonicity_spearman")
    )
    if track == "scorecard":
        if err_sp:
            fails.append(f"G8_V3 {k_sp} 无效: {err_sp}")
        elif spearman is None:
            fails.append("G8_V3 scorecard 轨缺失必需字段: score_monotonicity_spearman")
            missing_keys.append("score_monotonicity_spearman")
        elif spearman <= 0.0:
            fails.append(f"G8_V3 评分单调性不达标: {k_sp}={spearman:.4f} <= 0.0")
    elif err_sp:
        fails.append(f"G8_V3 {k_sp} 无效: {err_sp}")

    _, cliff_pp, err_cl = _extract_numeric(sj, gate_v3, ("max_threshold_cliff_pp",))
    if err_cl:
        fails.append(f"G8_V3 max_threshold_cliff_pp 无效: {err_cl}")
    elif cliff_pp is None:
        if track != "transient":
            fails.append("G8_V3 缺失必需数值字段: max_threshold_cliff_pp")
            missing_keys.append("max_threshold_cliff_pp")
    elif cliff_pp < 0.0:
        fails.append(f"G8_V3 max_threshold_cliff_pp 不能为负: {cliff_pp:.2f}")
    elif cliff_pp > 2.5:
        warns.append(f"参考提醒 G8_V3 阈值台阶偏大: max_threshold_cliff_pp={cliff_pp:.2f}pp > 2.50pp（请核对分档曲线，仅作参考）")

    _, sel_alpha, err_sa = _extract_numeric(sj, gate_v3, ("selection_alpha_oos_pp",))
    if err_sa:
        fails.append(f"G9_V3 selection_alpha_oos_pp 无效: {err_sa}")
    elif sel_alpha is None:
        if track != "transient":
            fails.append("G9_V3 缺失必需数值字段: selection_alpha_oos_pp")
            missing_keys.append("selection_alpha_oos_pp")
    elif sel_alpha <= 0.0:
        fails.append(
            f"G9_V3 OOS 纯选股超额不达标: selection_alpha_oos_pp={sel_alpha:+.2f}pp <= 0.00pp"
        )

    _, trunc_drift, err_td = _extract_numeric(sj, gate_v3, ("truncation_drift",))
    _, pert_pass, err_ppr = _extract_numeric(sj, gate_v3, ("perturbation_pass_rate",))
    _, pbo, err_pbo = _extract_numeric(sj, gate_v3, ("pbo",))

    if err_td:
        fails.append(f"G10_V3 truncation_drift 无效: {err_td}")
    elif trunc_drift is None:
        if track != "transient":
            fails.append("G10_V3 缺失必需数值字段: truncation_drift")
            missing_keys.append("truncation_drift")
    elif abs(trunc_drift) > 1e-6:
        fails.append(f"G10_V3 物理截断漂移超限: abs(truncation_drift)={abs(trunc_drift):.2e} > 1e-6")

    if err_pbo:
        fails.append(f"G10_V3 pbo 无效: {err_pbo}")
    if err_ppr:
        fails.append(f"G10_V3 perturbation_pass_rate 无效: {err_ppr}")

    if pbo is None and pert_pass is None and not err_pbo and not err_ppr:
        if track != "transient":
            fails.append("G10_V3 缺失稳健性字段: perturbation_pass_rate (>=0.70) 与 pbo (<=0.25) 不能同时缺失")
            missing_keys.append("perturbation_pass_rate / pbo")
    else:
        if pert_pass is not None:
            if pert_pass < 0.0 or pert_pass > 1.0:
                fails.append(f"G10_V3 邻域扰动通过率数值非法: perturbation_pass_rate={pert_pass:.3f}")
            elif pert_pass < 0.70:
                warns.append(f"参考提醒 G10_V3 邻域扰动通过率偏低: perturbation_pass_rate={pert_pass:.3f} < 0.70（仅作参考）")
        if pbo is not None:
            if pbo < 0.0 or pbo > 1.0:
                fails.append(f"G10_V3 过拟合概率数值非法: pbo={pbo:.3f}")
            elif pbo > 0.25:
                warns.append(f"参考提醒 G10_V3 过拟合概率偏高: pbo={pbo:.3f} > 0.25（小样本易失真，仅作参考）")

    summary_str = (
        f"track={track}, n/{dof_key}={ratio_str}, {dof_key}_limit<={int(max_dof)}{hygiene_str}, "
        f"ml_rules={ml_rules if ml_rules is not None else 'NA'}, "
        f"ablation={ab_val!r}, cliff={f'{cliff_pp:.2f}pp' if cliff_pp is not None else 'NA'}, "
        f"sel_alpha={f'{sel_alpha:+.2f}pp' if sel_alpha is not None else 'NA'}, "
        f"trunc_drift={f'{trunc_drift:.2e}' if trunc_drift is not None else 'NA'}, "
        f"pert_pass={f'{pert_pass:.3f}' if pert_pass is not None else 'NA'}, "
        f"pbo={f'{pbo:.3f}' if pbo is not None else 'NA'}"
        + (f", spearman={f'{spearman:.3f}' if spearman is not None else 'NA'}" if track == "scorecard" else "")
    )
    return missing_keys, summary_str


def _check_dir_v2_legacy(target: Path, mode: str) -> int:
    fails: list[str] = []
    warns: list[str] = []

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
    sj_obj: Any = None
    sj_parsed = False
    if sj_path.exists() and sj_path.stat().st_size > 100:
        try:
            raw_txt = sj_path.read_text(encoding="utf-8")
            sj_obj = json.loads(raw_txt)
            sj_parsed = True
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

    # G4 & G5
    _check_yfinance_imports(target, fails)
    _check_cold_storage(target, fails, warns)

    # G7-G10: Institutional Numeric Hard Rails (v2 mode)
    missing_v2_keys: list[str] = []
    v2_summary = ""
    if mode == "v2":
        if sj_parsed:
            missing_v2_keys, v2_summary = _check_gate_v2(sj_obj, fails)
        else:
            fails.append("G7-G10 summary.json 缺失或不可解析，无法通过 V2.0 数值硬护栏")
            missing_v2_keys = ["gate_v2"]

    print(f"=== A-Share R&D Gate Check: {target.name} ===")
    print(f"  Mode: {mode}")
    print(f"  Factors Verified: {n_factors}")
    if mode == "v2" and v2_summary:
        print(f"  Gate V2 Metrics: {v2_summary}")
    for w in warns:
        print(f"  [WARN] {w}")
    if fails:
        for f in fails:
            print(f"  [FAIL] {f}")
        if mode == "v2" and missing_v2_keys:
            print(f"  Missing Gate V2 Keys: {', '.join(missing_v2_keys)}")
            print(GATE_V2_SCHEMA)
        print(f"RESULT: FAIL ({len(fails)} hard violations)")
        return 1
    print("RESULT: PASS (all hard gates green)")
    return 0




def _check_multi_strategy_independence(target: Path, sj_path: Path, sj_obj: Any, fails: list[str]) -> None:
    """Enforce per-strategy DEV+OOS breakdown on multi-strategy R&D dirs via strategy_independence_guard."""
    if not isinstance(sj_obj, dict):
        return
    multi_flag = bool(sj_obj.get("multi_strategy") or sj_obj.get("is_multi_strategy"))
    expected_ids: list[str] | None = None
    for k in ("strategies", "sub_strategies", "strategy_ids", "legs", "sleeves"):
        val = sj_obj.get(k)
        if isinstance(val, (list, dict)) and len(val) >= 2:
            multi_flag = True
            if isinstance(val, list) and all(isinstance(x, str) and x.strip() for x in val):
                expected_ids = [x.strip() for x in val]
            elif isinstance(val, dict):
                expected_ids = [str(x).strip() for x in val.keys()]
            break
    if any(k in sj_obj for k in ("per_strategy_metrics", "per_leg_metrics", "gate_v3_sleeves")):
        multi_flag = True
    trades_csv = target / "trades_best.csv"
    if (not multi_flag) and trades_csv.exists():
        try:
            t_df = pd.read_csv(trades_csv)
            for col in ("strategy", "leg"):
                if col in t_df.columns:
                    uniq = [str(x).strip() for x in t_df[col].dropna().unique() if str(x).strip()]
                    if len(uniq) >= 2:
                        multi_flag = True
                        break
        except Exception:
            pass
    if not multi_flag:
        return
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from strategy_independence_guard import verify_backtest_per_strategy_audit
    ok_ind, errs_ind = verify_backtest_per_strategy_audit(sj_path, expected_ids=expected_ids)
    if not ok_ind:
        for e in errs_ind:
            fails.append(f"G_INDEPENDENCE {e}")


def _check_dir_v3(target: Path, track: str) -> int:
    fails: list[str] = []
    warns: list[str] = []

    # G1: Required files (NO factor_atlas_200plus.csv requirement in V3!)
    for fn in ("report.md", "summary.json", "trades_best.csv"):
        p = target / fn
        if not p.exists() or p.stat().st_size < 100:
            fails.append(f"G1 缺失或过小: {fn}")

    # G4 & G5: yfinance + SQLite ?mode=ro + cold/hot storage separation
    _check_yfinance_imports(target, fails)
    _check_sqlite_ro_only(target, fails)
    _check_cold_storage(target, fails, warns)
    if "backtests_astock2" in str(target):
        _check_astock2_hard_rails(target, fails, warns)
    elif "backtests_astock" in str(target):
        _check_astock_ssot_and_hygiene(target, fails, warns)

    # Parse summary.json & validate V3 anti-overfitting rails
    sj_path = target / "summary.json"
    sj_obj: Any = None
    sj_parsed = False
    if sj_path.exists() and sj_path.stat().st_size >= 100:
        try:
            sj_obj = json.loads(sj_path.read_text(encoding="utf-8"))
            sj_parsed = True
        except Exception as e:
            fails.append(f"G1/G6 summary.json 解析失败: {e}")

    missing_v3_keys: list[str] = []
    v3_summary = ""
    if sj_parsed:
        missing_v3_keys, v3_summary = _check_gate_v3(sj_obj, track=track, fails=fails, warns=warns)
        _check_multi_strategy_independence(target, sj_path, sj_obj, fails)
    else:
        fails.append("G2_V3-G10 summary.json 缺失或不可解析，无法通过 V3.0 极简防过拟合门禁")
        missing_v3_keys = ["gate_v3"]

    print(f"=== A-Share R&D Gate Check V3.0: {target.name} ===")
    print(f"  Mode: v3 | Track: {track}")
    if v3_summary:
        print(f"  Gate V3 Metrics: {v3_summary}")
    for w in warns:
        print(f"  [WARN] {w}")
    if fails:
        for f in fails:
            print(f"  [FAIL] {f}")
        if missing_v3_keys:
            print(f"  Missing Gate V3 Keys: {', '.join(missing_v3_keys)}")
            print(GATE_V3_SCHEMA)
        print(f"RESULT: FAIL ({len(fails)} hard violations)")
        return 1
    print("RESULT: PASS (all V3.0 hard gates green)")
    return 0


def _check_astock_ssot_and_hygiene(target: Path, fails: list[str], warns: list[str]) -> None:
    """Enforce S6.2+ SSOT & anti-stale-pool hard rails on astock short-term research directories."""
    stale_re = re.compile(
        r"(?:portfolio_pools_enriched\.pkl|w4d_s5_plus_cache\.pkl|s5_p13_baseline_cache\.pkl|"
        r"s6_ext_2026_1214\.pkl|backtests_astock/_archive/)"
    )
    old_prio_re = re.compile(r'["\']s_duli_20cm["\']\s*:\s*0\.2\b')
    for p in _iter_py_files(target):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if stale_re.search(txt):
            fails.append(f"G_STALE_POOL_REF 禁止读取已归档旧底池，请改用 load_s62_backtest_ssot / astock_backtest_engine: {p.name}")
        if old_prio_re.search(txt):
            fails.append(f"G_HARDCODED_OLD_PRIO 禁止硬编码过时 S45_PRIO(s_duli_20cm=0.2)，请从 astock_strategy_catalog.json 动态读取: {p.name}")
    # Check trade/diff CSVs for raw opaque tier2_fill or out-of-window transient trades
    cat_p = Path(__file__).resolve().parents[2] / "sim-portfolio/data/astock_strategy_catalog.json"
    start_map = {}
    if cat_p.exists():
        cat = json.loads(cat_p.read_text(encoding="utf-8"))
        start_map = {s["id"]: str(s.get("effective_start_date", "2021-11-16")) for s in cat.get("strategies", [])}
    cn_to_sid = {"独立五板": "s_5ban", "独立卡异动": "s_duli_kayidong", "独立四板": "s_duli_4b", "Duli4b": "s_duli_4b", "控异动S4": "s_abn12", "控异动C3": "s_abn12"}
    for csv_p in sorted(target.glob("*.csv")):
        if not any(k in csv_p.name.lower() for k in ("trade", "diff", "ledger")):
            continue
        try:
            df = pd.read_csv(csv_p)
        except Exception:
            continue
        for col in ("cn_strategy", "strategy", "sid"):
            if col in df.columns and "cn_strategy" not in df.columns and col == "sid":
                if (df[col].astype(str) == "tier2_fill").any():
                    fails.append(f"G_OPAQUE_TIER2_FILL 交易表未展开 tier2_fill 真实策略名: {csv_p.name}")
            elif col in df.columns and col != "sid":
                if (df[col].astype(str) == "tier2_fill").any():
                    fails.append(f"G_OPAQUE_TIER2_FILL 交易表含未解析 tier2_fill: {csv_p.name}")
        if "buy_date" in df.columns:
            scol = "cn_strategy" if "cn_strategy" in df.columns else ("sid" if "sid" in df.columns else ("strategy" if "strategy" in df.columns else None))
            if scol:
                for bd_v, sv in zip(df["buy_date"].astype(str).str[:10], df[scol].astype(str)):
                    sid = cn_to_sid.get(sv, sv)
                    esd = start_map.get(sid)
                    if esd and len(bd_v) == 10 and bd_v < esd:
                        fails.append(f"G_OUT_OF_WINDOW_TRADE {csv_p.name}: {sid} buy_date={bd_v} < {esd}")
                        break


def _check_astock2_hard_rails(target: Path, fails: list[str], warns: list[str]) -> None:
    """Enforce astock2 single-line & anti-illusion hard rails (P1-06):
    1) Zero rd_era_* / _era_gate5_lib imports (pure astock2 single line, no astock S4.5 mixing).
    2) Buyer-DNA / cohort classification must use hold_pct_float or hold_mv (never fund_cnt alone).
    3) Joint50 / MC perturbation evaluators must mask CUTOFF_924 or delegate to _slice_metrics.
    """
    dna_re = re.compile(r"(buyer_dna|inst_cohort|youzi_cohort|INST_DOMINANT|is_whitehorse)")
    fc_re = re.compile(r"\b(fund_cnt|fund_full_cnt)\b")
    hpf_re = re.compile(r"\b(hold_pct_float|hold_mv|hpf_full|hmv_full)\b")
    j50_re = re.compile(r"def\s+(eval_joint50|_quick_ew_1s|run_joint50|eval_mc50)\w*\s*\(")
    era_re = re.compile(r"(?:import\s+.*_era_gate5_lib|from\s+.*_era_gate5_lib|rd_era_[A-Za-z0-9_]+)")
    for p in _iter_py_files(target):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if era_re.search(txt):
            fails.append(f"G_ASTOCK2_NO_RD_ERA 禁止混入短线 rd_era_* / _era_gate5_lib: {p.name}")
        if dna_re.search(txt) and fc_re.search(txt) and not hpf_re.search(txt):
            fails.append(f"G_ASTOCK2_HOLD_PCT_FLOAT 买家基因/白马分层禁止仅用 fund_cnt，须引入 hold_pct_float/hold_mv: {p.name}")
        if j50_re.search(txt) and ("CUTOFF_924" not in txt and "_slice_metrics" not in txt):
            fails.append(f"G_ASTOCK2_CUTOFF_924 Joint50/MC快评函数必须剔除 CUTOFF_924 或调用 _slice_metrics: {p.name}")


def _check_schema_contract_and_wave_elo(fails: list[str], warns: list[str]) -> dict[str, Any]:
    """Validate sim-portfolio/data/mainline_master/SCHEMA_CONTRACT.json & Wave-Elo lag amber light (P1-05/P1-07)."""
    import pyarrow.parquet as pq
    repo = Path(__file__).resolve().parents[2]
    contract_p = repo / "sim-portfolio/data/mainline_master/SCHEMA_CONTRACT.json"
    info: dict[str, Any] = {"contract_ok": False, "tables_checked": 0, "elo_lag_td": None, "elo_health": "UNKNOWN"}
    if not contract_p.exists():
        fails.append(f"G_SCHEMA_CONTRACT 缺失契约文件: {contract_p}")
        return info
    cobj = json.loads(contract_p.read_text(encoding="utf-8"))
    for tname, tspec in (cobj.get("tables") or {}).items():
        tp = repo / str(tspec["path"])
        if not tp.exists():
            fails.append(f"G_SCHEMA_CONTRACT 表不存在: {tname} -> {tspec['path']}")
            continue
        names = set(pq.ParquetFile(tp).schema_arrow.names)
        missing = [c for c in (tspec.get("required_cols") or []) if c not in names]
        if missing:
            fails.append(f"G_SCHEMA_CONTRACT 列漂移 {tname}: 缺失 {missing}")
        info["tables_checked"] += 1
    info["contract_ok"] = not any("G_SCHEMA_CONTRACT" in f for f in fails)
    # Wave-Elo lag check against a_daily trading calendar
    ad_p = repo / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
    elo_p = repo / "sim-portfolio/data/mainline_master/stock_wave_elo_pit_5y.parquet"
    thr_td = int(cobj.get("wave_elo_amber_lag_trading_days", 3))
    if ad_p.exists() and elo_p.exists():
        ad_dates = sorted(pd.read_parquet(ad_p, columns=["date"])["date"].astype(str).str[:10].unique().tolist())
        elo_max = str(pd.read_parquet(elo_p, columns=["as_of_date"])["as_of_date"].astype(str).str[:10].max())
        ad_max = ad_dates[-1] if ad_dates else ""
        lag_td = sum(1 for d in ad_dates if d > elo_max)
        info.update({"a_daily_max": ad_max, "elo_max": elo_max, "elo_lag_td": int(lag_td), "amber_thr_td": thr_td})
        if lag_td > thr_td:
            info["elo_health"] = "AMBER_STALE"
            warns.append(f"G_WAVE_ELO_AMBER Wave-Elo滞后 {lag_td} 交易日(> {thr_td}日阈值): elo_max={elo_max} vs a_daily_max={ad_max}")
        else:
            info["elo_health"] = "OK"
    return info


def _check_dir_astock2(target: Path, check_contract: bool = True) -> int:
    fails: list[str] = []
    warns: list[str] = []
    _check_yfinance_imports(target, fails)
    _check_sqlite_ro_only(target, fails)
    _check_cold_storage(target, fails, warns)
    _check_astock2_hard_rails(target, fails, warns)
    cinfo = _check_schema_contract_and_wave_elo(fails, warns) if check_contract else {}
    print(f"=== A-Share astock2 R&D Gate Check: {target.name} ===")
    if cinfo:
        print(f"  SchemaContract: ok={cinfo.get('contract_ok')} ({cinfo.get('tables_checked')} tables) | WaveElo: {cinfo.get('elo_health')} (elo={cinfo.get('elo_max')}, ad={cinfo.get('a_daily_max')}, lag={cinfo.get('elo_lag_td')}td)")
    for w in warns:
        print(f"  [WARN] {w}")
    if fails:
        for f in fails:
            print(f"  [FAIL] {f}")
        print(f"RESULT: FAIL ({len(fails)} hard violations)")
        return 1
    print("RESULT: PASS (all astock2 hard gates green)")
    return 0


def check_dir(target: Path, mode: str = "v3", track: str = "logic") -> int:
    if not target.is_dir():
        print(f"[FAIL] 目标目录不存在: {target}")
        return 1
    if mode == "astock2":
        return _check_dir_astock2(target)
    if mode in ("v2", "legacy"):
        return _check_dir_v2_legacy(target, mode=mode)
    return _check_dir_v3(target, track=track)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="A股策略研发代码级硬门禁 V3.1 (支持短线 v3/v2/legacy 与 astock2 单线硬门/Schema契约/Wave-Elo黄灯检测)"
    )
    parser.add_argument("rd_strategy_dir", nargs="?", default=None, help="研发策略输出目录路径（仅跑 --check-wave-elo 时可省）")
    parser.add_argument(
        "--mode",
        choices=("v3", "v2", "legacy", "astock2"),
        default="v3",
        help="校验模式: v3 (短线默认), astock2 (长线单线3硬门+Schema契约+Wave-Elo黄灯), v2/legacy (历史兼容)",
    )
    parser.add_argument(
        "--track",
        choices=("logic", "scorecard", "transient"),
        default="logic",
        help="V3 轨道选择: logic (常驻极简逻辑, tuned_dof<=15), scorecard (常驻整数打分卡), transient (独立/暂态策略专用, 严禁强拉5年, 只验适用期+零未来函数+80bps+失效开关)",
    )
    parser.add_argument("--check-wave-elo", action="store_true", help="独立校验 SCHEMA_CONTRACT.json 与 Wave-Elo 滞后黄灯")
    args = parser.parse_args(argv)
    if args.check_wave_elo and not args.rd_strategy_dir:
        fails, warns = [], []
        cinfo = _check_schema_contract_and_wave_elo(fails, warns)
        print(json.dumps({"ok": len(fails) == 0, "fails": fails, "warns": warns, **cinfo}, ensure_ascii=False))
        return 1 if fails else 0
    if not args.rd_strategy_dir:
        parser.error("rd_strategy_dir is required unless --check-wave-elo is specified")
    return check_dir(Path(args.rd_strategy_dir).resolve(), mode=args.mode, track=args.track)


if __name__ == "__main__":
    sys.exit(main())
