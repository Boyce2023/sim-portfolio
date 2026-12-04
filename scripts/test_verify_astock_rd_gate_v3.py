#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_verify_astock_rd_gate_v3.py — Comprehensive Automated Test Suite for verify_astock_rd_gate.py V3.0

Verifies:
  1. Default mode is --mode v3 --track logic (NO factor_atlas_200plus.csv or 0-100 scorecard forced).
  2. Clean logic strategy PASSES (exit 0) even with no factor_atlas_200plus.csv and no scorecard/spearman.
  3. Bloated DOF (dof=25 under logic, dof=21 under scorecard, or n_trades/dof < 3.0) FAILS.
  4. ml_blackbox_rules=1 FAILS (hard zero, even if ml_waiver_reason + low pbo supplied).
  5. max_threshold_cliff_pp=3.0 FAILS (> 2.5).
  6. selection_alpha_oos_pp=-0.1 (and 0.0) FAILS.
  7. truncation_drift=0.01 FAILS.
  8. Missing/false ablation_verified, missing/empty hypothesis, or missing/empty invalidation_rule FAILS.
  9. G4/G5 hygiene: import yfinance FAILS; non-?mode=ro sqlite3.connect FAILS; ?mode=ro + uri=True PASSES;
     >=50MB outside _cache/ or cold_data/ FAILS.
  10. G6_V3 completeness: missing any of ex3/oos/csi300_excess/80bps/daily_ew/slot FAILS.
  11. G10_V3 logic: both pbo & pert missing FAILS; pert_pass>=0.70 alone PASSES; pbo<=0.25 alone PASSES;
      pert_pass>=0.70 + pbo=0.30 FAILS; pert_pass=0.65 + pbo=0.10 FAILS.
  12. --track scorecard: clean integer-weight scorecard PASSES; float/ML weights FAIL; spearman<=0 FAIL.
  13. Backward compatibility: --mode v2 PASSES on existing Wave 8B / synthetic V2 fixture, and --mode legacy
      PASSES on existing rd_duli20cm_resonance_deep_dev_20261203.
  14. Hygiene vs Tuned DOF split: tuned_dof=8 + hygiene_gates=6 (and tuned_dof=12 + hygiene_gates=6, total 18 > 15)
      PASSES under default --track logic, while tuned_dof=16 FAILS under --track logic.
"""
from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import tempfile
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 violation"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
GATE_SCRIPT = SIM_DIR / "scripts" / "verify_astock_rd_gate.py"
DULI20CM_DIR = SIM_DIR / "backtests_astock" / "rd_duli20cm_resonance_deep_dev_20261203"
WAVE8B_DIR = (
    SIM_DIR
    / "backtests_astock2"
    / "v34_cross_strategy_factor_coevolution_20261203"
    / "wave8_atomic_rebuild"
    / "track_b_bugfree_atomic_synthesis"
)


def _run_gate(target: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["/opt/homebrew/bin/python3.13", str(GATE_SCRIPT), str(target), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _base_v3_summary() -> dict:
    return {
        "gate_v3": {
            "hypothesis": "跌停错杀次日低开时短线恐慌盘出清，承接盘在09:25买入收割T+1修复溢价，大盘跌停潮超上限即失效",
            "invalidation_rule": "连续亏损4笔或近15笔均值低于0%立即停机",
            "ablation_verified": True,
            "n_trades": 60,
            "dof": 8,
            "n_over_dof": 7.5,
            "ml_blackbox_rules": 0,
            "max_threshold_cliff_pp": 1.15,
            "selection_alpha_oos_pp": 2.40,
            "truncation_drift": 0.0,
            "perturbation_pass_rate": 0.88,
            "pbo": 0.12,
        },
        "d15_metrics": {
            "oos": {"mean_pct": 3.10, "win_rate": 0.61},
            "ex3": {"mean_pct": 1.85},
            "csi300_excess": {"excess_pp": 4.20},
            "stress_80bps": {"mean_pct": 2.50},
            "daily_ew": {"mean_pct": 2.75, "nav": 12.4},
            "slot": {"mean_pct": 3.10, "nav": 18.2},
        },
    }


def _make_v3_dir(
    root: Path,
    name: str,
    summary_obj: dict | None,
    *,
    extra_py: dict[str, str] | None = None,
    include_factor_atlas: bool = False,
    omit_file: str | None = None,
) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    if omit_file != "report.md":
        (d / "report.md").write_text(
            "# V3 Logic Strategy Report\n" + ("Clean capital-flow logic validation report line.\n" * 6),
            encoding="utf-8",
        )
    if omit_file != "trades_best.csv":
        (d / "trades_best.csv").write_text(
            "date,code,ret_pct\n" + "\n".join(f"2025-02-{(i % 28) + 1:02d},300001.SZ,3.2" for i in range(10)) + "\n",
            encoding="utf-8",
        )
    if include_factor_atlas:
        (d / "factor_atlas_200plus.csv").write_text(
            "factor,ic\n" + "\n".join(f"f_{i:03d},0.05" for i in range(210)) + "\n",
            encoding="utf-8",
        )
    if omit_file != "summary.json" and summary_obj is not None:
        (d / "summary.json").write_text(
            json.dumps(summary_obj, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    if extra_py:
        for fn, src in extra_py.items():
            fp = d / fn
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(src, encoding="utf-8")
    return d


def main() -> int:
    passed: list[str] = []

    def ok(name: str, detail: str) -> None:
        passed.append(name)
        print(f"[PASS] {name}: {detail}")

    # 0. Compile check
    py_compile.compile(str(GATE_SCRIPT), doraise=True)
    ok("T00_PY_COMPILE", "verify_astock_rd_gate.py compiles cleanly")

    with tempfile.TemporaryDirectory() as tmpd:
        root = Path(tmpd)

        # 1. Clean logic strategy PASSES with DEFAULT CLI args (no --mode, no --track, NO factor_atlas_200plus.csv, NO scorecard)
        d_clean = _make_v3_dir(
            root,
            "t01_clean_logic",
            _base_v3_summary(),
            extra_py={
                "run_clean.py": (
                    "import sqlite3\n"
                    "def load_notices(db_path):\n"
                    "    con = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True)\n"
                    "    return con\n"
                )
            },
            include_factor_atlas=False,
        )
        p1 = _run_gate(d_clean)
        assert p1.returncode == 0 and "Mode: v3 | Track: logic" in p1.stdout and "RESULT: PASS" in p1.stdout, p1.stdout + p1.stderr
        ok("T01_CLEAN_LOGIC_DEFAULT_PASS", "Default --mode v3 --track logic passes without factor_atlas or scorecard")

        # 2. Bloated dof=25 FAILS under logic & scorecard; n_trades/dof < 3.0 FAILS
        s_dof25 = _base_v3_summary()
        s_dof25["gate_v3"].update({"dof": 25, "n_trades": 100, "n_over_dof": 4.0})
        p2 = _run_gate(_make_v3_dir(root, "t02_dof25", s_dof25))
        assert p2.returncode == 1 and "G2_V3" in p2.stdout and "dof=25" in p2.stdout, p2.stdout

        s_ratio = _base_v3_summary()
        s_ratio["gate_v3"].update({"dof": 12, "n_trades": 30, "n_over_dof": 2.5})
        p2b = _run_gate(_make_v3_dir(root, "t02b_ratio", s_ratio))
        assert p2b.returncode == 1 and "G2_V3" in p2b.stdout and "3.0" in p2b.stdout, p2b.stdout
        ok("T02_BLOATED_DOF_FAIL", "dof=25 and n_trades/dof=2.5 both rejected under V3")

        # 3. ml_blackbox_rules=1 FAILS (NO waiver allowed in V3 even with ml_waiver_reason & pbo=0.05!)
        s_ml1 = _base_v3_summary()
        s_ml1["gate_v3"].update({"ml_blackbox_rules": 1, "ml_waiver_reason": "tried to waive", "pbo": 0.05})
        p3 = _run_gate(_make_v3_dir(root, "t03_ml1", s_ml1))
        assert p3.returncode == 1 and "G2_V3" in p3.stdout and "零豁免" in p3.stdout, p3.stdout
        ok("T03_ML_BLACKBOX_ZERO_NO_WAIVER", "ml_blackbox_rules=1 strictly rejected without waiver")

        # 4. max_threshold_cliff_pp=3.0 FAILS
        s_cliff = _base_v3_summary()
        s_cliff["gate_v3"]["max_threshold_cliff_pp"] = 3.0
        p4 = _run_gate(_make_v3_dir(root, "t04_cliff", s_cliff))
        assert p4.returncode == 1 and "G8_V3" in p4.stdout and "3.00pp" in p4.stdout, p4.stdout
        ok("T04_CLIFF_3PP_FAIL", "max_threshold_cliff_pp=3.00pp rejected")

        # 5. selection_alpha_oos_pp=-0.1 (and 0.0) FAILS
        for lbl, val in (("neg", -0.1), ("zero", 0.0)):
            s_sa = _base_v3_summary()
            s_sa["gate_v3"]["selection_alpha_oos_pp"] = val
            p5 = _run_gate(_make_v3_dir(root, f"t05_sel_{lbl}", s_sa))
            assert p5.returncode == 1 and "G9_V3" in p5.stdout, p5.stdout
        ok("T05_SELECTION_ALPHA_FAIL", "selection_alpha_oos_pp <= 0 rejected")

        # 6. truncation_drift=0.01 FAILS
        s_td = _base_v3_summary()
        s_td["gate_v3"]["truncation_drift"] = 0.01
        p6 = _run_gate(_make_v3_dir(root, "t06_drift", s_td))
        assert p6.returncode == 1 and "G10_V3" in p6.stdout, p6.stdout
        ok("T06_TRUNCATION_DRIFT_FAIL", "truncation_drift=0.01 rejected")

        # 7. Missing/False ablation_verified, empty/missing hypothesis, empty/missing invalidation_rule FAIL
        s_no_ab = _base_v3_summary()
        del s_no_ab["gate_v3"]["ablation_verified"]
        p7a = _run_gate(_make_v3_dir(root, "t07a_no_ab", s_no_ab))
        assert p7a.returncode == 1 and "ablation_verified" in p7a.stdout, p7a.stdout

        s_false_ab = _base_v3_summary()
        s_false_ab["gate_v3"]["ablation_verified"] = False
        p7b = _run_gate(_make_v3_dir(root, "t07b_false_ab", s_false_ab))
        assert p7b.returncode == 1 and "ablation_verified" in p7b.stdout, p7b.stdout

        s_no_hyp = _base_v3_summary()
        s_no_hyp["gate_v3"]["hypothesis"] = "   "
        p7c = _run_gate(_make_v3_dir(root, "t07c_no_hyp", s_no_hyp))
        assert p7c.returncode == 1 and "hypothesis" in p7c.stdout, p7c.stdout

        s_no_inv = _base_v3_summary()
        del s_no_inv["gate_v3"]["invalidation_rule"]
        p7d = _run_gate(_make_v3_dir(root, "t07d_no_inv", s_no_inv))
        assert p7d.returncode == 1 and "invalidation_rule" in p7d.stdout, p7d.stdout
        ok("T07_HYPOTHESIS_ABLATION_INVALIDATION_FAIL", "Missing/false ablation, hypothesis, and invalidation_rule all rejected")

        # 8. G4/G5: yfinance import FAILS; non-ro SQLite FAILS
        p8a = _run_gate(
            _make_v3_dir(
                root,
                "t08a_yf",
                _base_v3_summary(),
                extra_py={"bad_yf.py": "import yfinance as yf\n"},
            )
        )
        assert p8a.returncode == 1 and "yfinance" in p8a.stdout, p8a.stdout

        p8b = _run_gate(
            _make_v3_dir(
                root,
                "t08b_sqlite_rw",
                _base_v3_summary(),
                extra_py={"bad_db.py": "import sqlite3\ncon = sqlite3.connect('/tmp/shared.db')\n"},
            )
        )
        assert p8b.returncode == 1 and "?mode=ro" in p8b.stdout, p8b.stdout

        d8c = _make_v3_dir(root, "t08c_cold_bad", _base_v3_summary())
        with (d8c / "huge_blob.parquet").open("wb") as fh:
            fh.seek(51 * 1024 * 1024)
            fh.write(b"\0")
        p8c = _run_gate(d8c)
        assert p8c.returncode == 1 and "G5" in p8c.stdout, p8c.stdout

        d8d = _make_v3_dir(root, "t08d_cold_ok", _base_v3_summary())
        (d8d / "_cache").mkdir()
        with (d8d / "_cache" / "huge_blob.parquet").open("wb") as fh:
            fh.seek(51 * 1024 * 1024)
            fh.write(b"\0")
        assert _run_gate(d8d).returncode == 0
        ok("T08_YFINANCE_SQLITE_RO_AND_COLD_STORAGE", "yfinance, non-?mode=ro SQLite, and >=50MB cold/hot storage enforced")

        # 9. G6 completeness: missing any of ex3/oos/csi300/80bps/daily_ew/slot FAILS
        for drop_k in ("ex3", "oos", "csi300_excess", "stress_80bps", "daily_ew", "slot"):
            s_g6 = _base_v3_summary()
            del s_g6["d15_metrics"][drop_k]
            p9 = _run_gate(_make_v3_dir(root, f"t09_drop_{drop_k}", s_g6))
            assert p9.returncode == 1 and "G6_V3" in p9.stdout, f"Failed to catch missing {drop_k}:\n{p9.stdout}"
        ok("T09_D15_COMPLETENESS_FAIL", "Missing any of ex3/oos/csi300_excess/80bps/daily_ew/slot rejected")

        # 10. G10 perturbation/pbo combinations
        s_only_pert = _base_v3_summary()
        del s_only_pert["gate_v3"]["pbo"]
        assert _run_gate(_make_v3_dir(root, "t10a_only_pert", s_only_pert)).returncode == 0

        s_only_pbo = _base_v3_summary()
        del s_only_pbo["gate_v3"]["perturbation_pass_rate"]
        assert _run_gate(_make_v3_dir(root, "t10b_only_pbo", s_only_pbo)).returncode == 0

        s_both_miss = _base_v3_summary()
        del s_both_miss["gate_v3"]["pbo"]
        del s_both_miss["gate_v3"]["perturbation_pass_rate"]
        assert _run_gate(_make_v3_dir(root, "t10c_both_miss", s_both_miss)).returncode == 1

        s_pert_ok_pbo_bad = _base_v3_summary()
        s_pert_ok_pbo_bad["gate_v3"].update({"perturbation_pass_rate": 0.90, "pbo": 0.30})
        assert _run_gate(_make_v3_dir(root, "t10d_pbo_bad", s_pert_ok_pbo_bad)).returncode == 1

        s_pert_bad_pbo_ok = _base_v3_summary()
        s_pert_bad_pbo_ok["gate_v3"].update({"perturbation_pass_rate": 0.65, "pbo": 0.10})
        assert _run_gate(_make_v3_dir(root, "t10e_pert_bad", s_pert_bad_pbo_ok)).returncode == 1
        ok("T10_G10_PERTURB_PBO_MATRIX", "All perturbation_pass_rate & pbo combinations verified")

        # 11. --track scorecard tests
        s_sc_ok = _base_v3_summary()
        s_sc_ok["gate_v3"].update(
            {
                "dof": 18,
                "n_trades": 72,
                "n_over_dof": 4.0,
                "score_monotonicity_spearman": 0.72,
                "scorecard_weights": {"f1": 1, "f2": 1, "f3": 1, "f4": 1, "f5": 1},
            }
        )
        p11_ok = _run_gate(_make_v3_dir(root, "t11a_sc_ok", s_sc_ok), "--mode", "v3", "--track", "scorecard")
        assert p11_ok.returncode == 0 and "Track: scorecard" in p11_ok.stdout, p11_ok.stdout

        s_sc_float = _base_v3_summary()
        s_sc_float["gate_v3"].update(
            {
                "dof": 14,
                "n_trades": 70,
                "n_over_dof": 5.0,
                "score_monotonicity_spearman": 0.72,
                "scorecard_weights": {"f1": 0.37, "f2": 0.63},
            }
        )
        p11_fl = _run_gate(_make_v3_dir(root, "t11b_sc_float", s_sc_float), "--mode", "v3", "--track", "scorecard")
        assert p11_fl.returncode == 1 and "整数" in p11_fl.stdout, p11_fl.stdout

        s_sc_mono = _base_v3_summary()
        s_sc_mono["gate_v3"].update(
            {
                "dof": 14,
                "n_trades": 70,
                "n_over_dof": 5.0,
                "score_monotonicity_spearman": -0.05,
                "scorecard_weights": [1, 1, 1, 1],
            }
        )
        p11_mn = _run_gate(_make_v3_dir(root, "t11c_sc_mono", s_sc_mono), "--mode", "v3", "--track", "scorecard")
        assert p11_mn.returncode == 1 and "单调性" in p11_mn.stdout, p11_mn.stdout

        s_sc_dof21 = _base_v3_summary()
        s_sc_dof21["gate_v3"].update(
            {
                "dof": 21,
                "n_trades": 84,
                "n_over_dof": 4.0,
                "score_monotonicity_spearman": 0.72,
                "scorecard_weights": [1, 1, 1, 1, 1],
            }
        )
        p11_d21 = _run_gate(_make_v3_dir(root, "t11d_sc_dof21", s_sc_dof21), "--mode", "v3", "--track", "scorecard")
        assert p11_d21.returncode == 1 and "dof=21" in p11_d21.stdout, p11_d21.stdout
        ok("T11_SCORECARD_TRACK", "Scorecard track passes clean integer weights & rejects float weights / negative spearman / dof>20")

        # 12. Backward compatibility: --mode v2 and --mode legacy on real existing fixtures + synthetic v2 fixture
        assert DULI20CM_DIR.is_dir(), f"Missing fixture: {DULI20CM_DIR}"
        p12_leg = _run_gate(DULI20CM_DIR, "--mode", "legacy")
        assert p12_leg.returncode == 0 and "RESULT: PASS" in p12_leg.stdout, p12_leg.stdout

        assert WAVE8B_DIR.is_dir(), f"Missing fixture: {WAVE8B_DIR}"
        p12_w8b = _run_gate(WAVE8B_DIR, "--mode", "v2")
        assert p12_w8b.returncode == 0 and "RESULT: PASS" in p12_w8b.stdout, p12_w8b.stdout

        s_v2_syn = {
            "scorecard": {"wide_12f": {"a": 1}},
            "monotonicity": {"spearman": 0.8},
            "oos": {"mean": 2.1},
            "ex3": {"mean": 1.5},
            "truncation": {"drift": 0.0},
            "gate_v2": {
                "n_trades": 90,
                "dof": 12,
                "n_over_dof": 7.5,
                "ml_blackbox_rules": 0,
                "score_monotonicity_spearman": 0.85,
                "max_threshold_cliff_pp": 1.2,
                "selection_alpha_oos_pp": 2.4,
                "truncation_drift": 0.0,
                "pbo": 0.12,
                "perturbation_pass_rate": 0.85,
            },
        }
        p12_v2 = _run_gate(
            _make_v3_dir(root, "t12_v2_syn", s_v2_syn, include_factor_atlas=True),
            "--mode",
            "v2",
        )
        assert p12_v2.returncode == 0 and "RESULT: PASS" in p12_v2.stdout, p12_v2.stdout
        ok("T12_BACKWARD_COMPAT_V2_LEGACY", "--mode v2 PASS on Wave8B + synthetic V2; --mode legacy PASS on rd_duli20cm")

        # 13. Hygiene vs Tuned DOF Split PASSES (tuned_dof=8+hygiene=6, and tuned_dof=12+hygiene=6 even though 12+6=18 > 15)
        s_split_8 = _base_v3_summary()
        del s_split_8["gate_v3"]["dof"]
        s_split_8["gate_v3"].update({"tuned_dof": 8, "hygiene_gates": 6, "n_trades": 60, "n_over_dof": 7.5})
        p13_a = _run_gate(_make_v3_dir(root, "t13a_split_8_6", s_split_8))
        assert p13_a.returncode == 0 and "hygiene_gates=6" in p13_a.stdout and "RESULT: PASS" in p13_a.stdout, p13_a.stdout

        s_split_12 = _base_v3_summary()
        del s_split_12["gate_v3"]["dof"]
        s_split_12["gate_v3"].update({"tuned_dof": 12, "hygiene_gates": 6, "n_trades": 60, "n_over_dof": 5.0})
        p13_b = _run_gate(_make_v3_dir(root, "t13b_split_12_6", s_split_12))
        assert p13_b.returncode == 0 and "hygiene_gates=6" in p13_b.stdout and "RESULT: PASS" in p13_b.stdout, p13_b.stdout

        # Also verify tuned_dof takes precedence over legacy dof if both are supplied
        s_split_pref = _base_v3_summary()
        s_split_pref["gate_v3"].update({"tuned_dof": 12, "dof": 18, "hygiene_gates": 6, "n_trades": 60, "n_over_dof": 5.0})
        p13_c = _run_gate(_make_v3_dir(root, "t13c_tuned_pref", s_split_pref))
        assert p13_c.returncode == 0 and "hygiene_gates=6" in p13_c.stdout and "RESULT: PASS" in p13_c.stdout, p13_c.stdout
        ok("T13_HYGIENE_VS_TUNED_DOF_SPLIT_PASS", "tuned_dof=8/12 + hygiene_gates=6 PASSES (hygiene excluded from cap)")

        # 14. tuned_dof=16 FAILS under default --track logic even with hygiene_gates split
        s_td16 = _base_v3_summary()
        del s_td16["gate_v3"]["dof"]
        s_td16["gate_v3"].update({"tuned_dof": 16, "hygiene_gates": 6, "n_trades": 80, "n_over_dof": 5.0})
        p14 = _run_gate(_make_v3_dir(root, "t14_tuned_dof_16", s_td16))
        assert p14.returncode == 1 and "G2_V3" in p14.stdout and "tuned_dof=16" in p14.stdout, p14.stdout
        ok("T14_TUNED_DOF_16_LOGIC_FAIL", "tuned_dof=16 strictly FAILS under default --track logic")

    print(f"\n=== VERIFY_ASTOCK_RD_GATE_V3 ALL PASS ({len(passed)}/{len(passed)}) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
