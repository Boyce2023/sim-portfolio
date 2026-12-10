#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_factor_audit.py — Standardized CLI Runner for S4.4 New-Factor Backtest SOP (Gates 0 to 4 + Registry)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parent
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import factor_test_kit as ftk  # noqa: E402


def _load_plugin(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("factor_plugin", str(path))
    assert spec and spec.loader, f"无法加载插件: {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_lu(sfc_f: pd.DataFrame, cols: list[str]) -> dict[tuple[str, str], dict[str, Any]]:
    sub = sfc_f[sfc_f["date"] >= "2021-01-01"]
    dts = sub["date"].tolist()
    c6s = sub["code6"].tolist()
    arrs = {c: sub[c].tolist() for c in cols}
    lu: dict[tuple[str, str], dict[str, Any]] = {}
    for i in range(len(dts)):
        lu[(dts[i], c6s[i])] = {c: arrs[c][i] for c in cols}
    return lu


def _write_verdict_md(out_dir: Path, meta: dict[str, Any], summary: dict[str, Any]) -> None:
    lines = [
        f"# 新因子标准审计结论：{meta['fid']} {meta['name']}",
        "",
        f"- 日期：{meta.get('date', datetime.now().strftime('%Y-%m-%d'))} | 时间类别：{meta.get('time_class')} | 预期方向：{meta.get('expected_dir')}",
        f"- 资金逻辑：{meta.get('hypothesis')}",
        f"- 终局裁决：**{summary['overall_verdict']}**（{summary['next_action']}）",
        "",
        "## 各关自动裁决",
    ]
    for k in ("gate0", "gate1", "gate23_10cm", "gate23_20cm", "gate4"):
        if k in summary:
            lines.append(f"- `{k}`: `{json.dumps(summary[k], ensure_ascii=False)[:320]}`")
    (out_dir / "VERDICT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="S4.4 Standardized New-Factor Audit Runner")
    ap.add_argument("--plugin", required=True, help="Path to factor plugin .py file")
    ap.add_argument("--gates", default="0,1,23,4", help="Comma-separated gates to run: 0,1,23,4")
    ap.add_argument("--out-dir", default="", help="Optional output directory")
    ap.add_argument("--register", action="store_true", help="Write final verdict into FACTOR_REGISTRY")
    ap.add_argument("--skip-trunc", action="store_true", help="Skip 2024-12-31 truncation recompute (fast smoke)")
    args = ap.parse_args()

    t0 = time.time()
    plugin_p = Path(args.plugin).resolve()
    mod = _load_plugin(plugin_p)
    meta = mod.FACTOR_META
    fid = str(meta["fid"])
    fcols = list(meta["factor_cols"])
    gates = {g.strip() for g in args.gates.split(",") if g.strip()}
    day_tag = datetime.now().strftime("%Y%m%d")
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (ftk.SIM / f"backtests_astock/rd_factor_{fid.lower()}_{day_tag}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[FactorLab] Running {fid} ({meta['name']}) | gates={sorted(gates)} | out={out_dir}", flush=True)
    sfc = ftk.load_sfc(meta.get("extra_sfc_cols"))
    sfc_f = mod.compute_sfc_factor(sfc)
    summary: dict[str, Any] = {"fid": fid, "name": meta["name"], "gates_run": sorted(gates)}
    lu: dict[tuple[str, str], dict[str, Any]] | None = None

    if "0" in gates:
        trunc_fn = None if args.skip_trunc else mod.compute_sfc_factor
        g0 = ftk.run_gate0_pit_audit(sfc_f, fcols, meta, bool(meta.get("is_sparse_event", False)), trunc_fn)
        summary["gate0"] = g0
        print(f"  [Gate 0 PIT] pass={g0['pass']} asof={g0['data_as_of_date']} drift={g0['truncation_drift']} issues={g0['issues']}", flush=True)
        if not g0["pass"]:
            summary["overall_verdict"] = "FAIL_GATE0"
            summary["next_action"] = "数据或PIT不合规，禁止进入后续回测"
            (out_dir / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
            _write_verdict_md(out_dir, meta, summary)
            return

    if "1" in gates:
        fm = ftk.build_unbiased_board_transitions(sfc_f, fcols)
        _, g1 = ftk.run_gate1_fullmarket(fm, mod.GATE1_BUCKETS_10, getattr(mod, "GATE1_BUCKETS_20", None), out_dir)
        summary["gate1"] = g1
        print(f"  [Gate 1 FullMkt] pass={g1['pass']} robust_cells={g1['n_robust_cells']} ({time.time()-t0:.1f}s)", flush=True)

    if "23" in gates or "4" in gates:
        lu = _build_lu(sfc_f, fcols)

    passed_strats: list[str] = []
    if "23" in gates and lu is not None:
        if hasattr(mod, "make_deltas_10cm"):
            _, v10 = ftk.run_gate23_10cm(lu, mod.make_deltas_10cm, out_dir)
            summary["gate23_10cm"] = v10
            passed_strats.extend([f"10cm:{k}" for k, v in v10.items() if v["pass"]])
            print("  [Gate 2+3 10cm]", {k: (v["pass"], v["flags"]) for k, v in v10.items()}, flush=True)
        if hasattr(mod, "make_deltas_20cm"):
            _, v20 = ftk.run_gate23_20cm(lu, mod.make_deltas_20cm, out_dir)
            summary["gate23_20cm"] = v20
            passed_strats.extend([f"20cm:{k}" for k, v in v20.items() if v["pass"]])
            print("  [Gate 2+3 20cm]", {k: (v["pass"], v["flags"]) for k, v in v20.items()}, flush=True)

    if "4" in gates and lu is not None:
        okey = str(meta.get("ortho_key", fcols[0]))
        _, g4 = ftk.run_gate4_orthogonality(lu, okey, meta.get("ortho_event_fn"), out_dir)
        summary["gate4"] = g4
        print(f"  [Gate 4 Ortho] pass={g4['pass']} max_abs_corr={g4['max_abs_corr']} dups={len(g4['dups'])}", flush=True)

    if passed_strats and summary.get("gate4", {}).get("pass", True):
        summary["overall_verdict"] = "CANDIDATE_FOR_GATE5"
        summary["next_action"] = f"通过单策略高原与正交门({', '.join(passed_strats)})，立即进入Gate 5全仓S4.4前视镜+去运气检验"
    else:
        summary["overall_verdict"] = "FAIL"
        summary["next_action"] = "未通过单策略三期与高原门禁，维持现役S4.4不变，已存档防复测"

    summary["elapsed_sec"] = round(time.time() - t0, 1)
    (out_dir / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_verdict_md(out_dir, meta, summary)
    print(f"[FactorLab DONE in {summary['elapsed_sec']}s] verdict={summary['overall_verdict']} -> {out_dir / 'VERDICT.md'}", flush=True)

    if args.register:
        ftk.register_factor({
            "fid": fid, "date": meta.get("date", datetime.now().strftime("%Y-%m-%d")),
            "name": meta["name"], "time_class": meta["time_class"],
            "verdict": summary["overall_verdict"],
            "gates_passed": ",".join(sorted(gates)),
            "summary": summary["next_action"],
            "artifact_path": str(out_dir.resolve().relative_to(ftk.SIM.resolve())),
        })


if __name__ == "__main__":
    main()
