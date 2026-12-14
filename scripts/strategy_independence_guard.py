#!/usr/bin/env python3
"""S4 策略独立性代码校验：严禁合并多条子策略混测或共用调参空间。"""
import json
import sys
from pathlib import Path

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
REGISTRY_PATH = ROOT / "sim-portfolio/data/s4_strategy_registry.json"


def verify_registry_independence(registry_path: Path = REGISTRY_PATH) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not registry_path.exists():
        return False, [f"注册表缺失: {registry_path}"]
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    rows = data.get("strategies", [])
    retired = set(data.get("retired_strategies", []))
    seen_ids, seen_ns = set(), set()

    for r in rows:
        sid = r.get("id", "")
        ns = r.get("param_namespace", "")
        if not sid or sid in seen_ids:
            errors.append(f"重复或空 strategy_id: {sid}")
        seen_ids.add(sid)
        if sid in retired:
            errors.append(f"已退役策略仍留在活跃列表: {sid}")
        if not ns or ns in seen_ns:
            errors.append(f"多条策略共用参数命名空间（违规混参）: {sid} -> {ns}")
        seen_ns.add(ns)
        if r.get("allow_shared_tuning") is not False:
            errors.append(f"策略未锁死独立调参禁令 (allow_shared_tuning!=false): {sid}")
        for req in ("independent_module", "exit_tree", "display_group"):
            if not r.get(req):
                errors.append(f"策略 {sid} 缺少独立声明字段: {req}")

    # 确认连板 4 条与 20cm 让路 3 条均保持独立条目，未被合并
    for must_sep in ("s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11"):
        if must_sep not in seen_ids:
            errors.append(f"核心子策略被合并或缺失独立注册: {must_sep}")
    return len(errors) == 0, errors


def verify_backtest_per_strategy_audit(summary_path: Path, expected_ids: list[str] | None = None) -> tuple[bool, list[str]]:
    """校验多策略回测 summary.json 必须包含逐策略独立的 DEV 与 OOS 指标，禁只报合体数。"""
    errors: list[str] = []
    if not summary_path.exists():
        return False, [f"summary.json 不存在: {summary_path}"]
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    per_leg = data.get("per_strategy_metrics") or data.get("per_leg_metrics") or data.get("gate_v3_sleeves")
    if not isinstance(per_leg, dict) or len(per_leg) < 2:
        errors.append("多策略回测缺少 per_strategy_metrics/per_leg_metrics 逐条独立明细，禁止合体混测！")
        return False, errors
    for sid in (expected_ids or list(per_leg.keys())):
        if sid not in per_leg:
            errors.append(f"缺少独立子策略回测记录: {sid}")
            continue
        item = per_leg[sid]
        if not isinstance(item, dict) or not any(k in str(item).lower() for k in ("oos", "2026")):
            errors.append(f"子策略 {sid} 缺少独立样本外指标")
    return len(errors) == 0, errors


if __name__ == "__main__":
    ok, errs = verify_registry_independence()
    if not ok:
        print("FAIL:", errs)
        sys.exit(1)
    if len(sys.argv) > 1:
        ok2, errs2 = verify_backtest_per_strategy_audit(Path(sys.argv[1]))
        if not ok2:
            print("FAIL_BACKTEST_AUDIT:", errs2)
            sys.exit(1)
    n_act = len(json.loads(REGISTRY_PATH.read_text(encoding="utf-8")).get("strategies", []))
    print(f"PASS: S6 strategy independence guard verified ({n_act} active independent strategies, 0 shared tuning).")
