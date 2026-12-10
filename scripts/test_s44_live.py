#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""test_s44_live.py — Comprehensive automated verification suite for S4.4 production scripts."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
SIM_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fast_s44_abn12_today as abn12  # noqa: E402
import run_s44_morning_pipeline as pipe  # noqa: E402
import s44_rules_engine as eng  # noqa: E402


class TestS44Live(unittest.TestCase):
    def test_01_zero_yfinance(self) -> None:
        self.assertNotIn("yfinance", sys.modules)
        s44_files = [
            "s44_rules_engine.py", "fast_s44_abn12_today.py", "run_s44_morning_pipeline.py",
            "test_s44_live.py", "fast_20cm_ranglu_today.py", "zsxq_pit_theme_overlay.py",
            "astock_attention_pit_helper.py", "astock_rules.py", "live_3to4_v40_engine.py",
            "fast_3to4_today.py", "fast_4to5_today.py", "fast_high_dragon_today.py",
            "fast_1to2_today.py", "fast_2to3_today.py", "fast_five_board_today.py",
            "dual_core_temp_radar.py", "fast_26q4_special_today.py", "fast_v22_shadow_today.py",
            "daily_3strategies_score_report.py", "v231_auto_signal_json_emitter.py",
        ]
        for py in [SCRIPTS_DIR / fn for fn in s44_files]:
            self.assertTrue(py.exists(), msg=str(py))
            tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotEqual(alias.name.split(".")[0], "yfinance", msg=str(py))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotEqual(node.module.split(".")[0], "yfinance", msg=str(py))

    def test_02_zdjk_pit_and_window_boundaries(self) -> None:
        # 2026-12-07 -> 2026-12-08: 002148 (end=12-08) & 301391 & 688489 must be active
        z08 = eng.load_zdjk_pit("2026-12-07", "2026-12-08")
        self.assertIn("002148", z08)
        self.assertIn("301391", z08)
        self.assertIn("688489", z08)
        # 2026-12-08 -> 2026-12-09: 002148 expired, 301391 still active
        z09 = eng.load_zdjk_pit("2026-12-08", "2026-12-09")
        self.assertNotIn("002148", z09)
        self.assertIn("301391", z09)
        # start=T boundary: 20261203.json has 603030 start=2026-12-04; 20261127.json has 301391 start=2026-11-30
        z_samedt = eng.load_zdjk_pit("2026-12-03", "2026-12-04")
        self.assertIn("603030", z_samedt)
        z_nov = eng.load_zdjk_pit("2026-11-27", "2026-11-30")
        self.assertIn("301391", z_nov)
        # No future leak: 2026-12-02 must NOT see 20261203.json's 603030
        self.assertNotIn("603030", eng.load_zdjk_pit("2026-12-02", "2026-12-03"))
        with self.assertRaises(AssertionError):
            eng.load_zdjk_pit("2026-12-09", "2026-12-08")

    def test_03_abn_spaces_reset_and_severe_his_alignment(self) -> None:
        cases = [
            ("605011", "2023-05-30", "2023-05-30", 59.47, "30d"),
            ("000628", "2023-11-07", "2023-11-07", 68.18, "30d"),
            ("601606", "2025-06-30", "2025-06-30", 37.99, "10d"),
            ("601606", "2025-08-13", "2025-08-13", 79.43, "10d"),
            ("600376", "2025-09-12", "2025-09-12", 7.74, "10d"),
        ]
        for c6, sig_dt, rst_dt, exp_93, kind in cases:
            r = eng.compute_abn_spaces_with_reset(c6, sig_dt)
            self.assertAlmostEqual(r["px_93_limit"], exp_93, places=2, msg=f"{c6} {sig_dt}")
            if kind == "10d":
                self.assertTrue(r["trig10_on_sig"])
                self.assertEqual(r["last_reset_10d"], rst_dt)
                self.assertTrue(r["veto_a3"])
            else:
                self.assertTrue(r["trig30_on_sig"])
                self.assertEqual(r["last_reset_30d"], rst_dt)
                self.assertTrue(r["veto_a4"])

        # ChiNext (sz399102) & STAR (sh000688) alignment with severe_his.json
        r_cyb = eng.compute_abn_spaces_with_reset("301391", "2026-11-27")
        self.assertEqual(r_cyb["bench_index"], "sz399102")
        self.assertTrue(r_cyb["trig10_on_sig"])
        self.assertTrue(r_cyb["veto_a3"])
        r_kcb = eng.compute_abn_spaces_with_reset("688489", "2026-12-04")
        self.assertEqual(r_kcb["bench_index"], "sh000688")
        self.assertTrue(r_kcb["trig10_on_sig"])
        self.assertTrue(r_kcb["veto_a3"])


    def test_04_macro_switches_and_reg_pit(self) -> None:
        reg = eng.load_reg_pit("2026-12-08")
        self.assertGreater(reg["603030"]["reg_letter_10d"], 0)
        ice = eng.compute_mkt_ice_3d_max("2026-12-08")
        self.assertEqual(ice["mkt_ice_3d_max"], 2)
        self.assertFalse(ice["veto_l4_ice3"])
        amt = eng.compute_mkt_amt_t1("2026-12-08")
        self.assertAlmostEqual(amt["mkt_amt_yi"], 15479.37, delta=5.0)
        self.assertFalse(amt["veto_5ban_amt_ge22t"])
        sw2 = eng.compute_sw2_max_streak("2026-12-08")
        self.assertIn("计算机设备", sw2["blocked_sw2_ge4"])

    def test_05_filter_and_rank_s44(self) -> None:
        # Use clean non-blocked stocks + blocked ones (301391 zdjk, 603030 letter, 300xxx in 计算机设备 sw2>=4)
        cands = [
            {"sid": "s_20cm_l1_lowopen", "code6": "300001", "score": 95.0},
            {"sid": "s_20cm_l2_inst", "code6": "300002", "score": 71.0},
            {"sid": "s_20cm_l4_v11", "code6": "300003", "score": 99.0},
            {"sid": "s_fangong", "code6": "000001", "score": 90.0},
            {"sid": "s_1to2", "code6": "000002", "score": 99.0},
            {"sid": "s_4to5", "code6": "000004", "score": 80.0},
            {"sid": "s_2to3", "code6": "000005", "score": 85.0},
            {"sid": "s_high", "code6": "000006", "score": 90.0},
            {"sid": "s_3to4", "code6": "000007", "score": 88.0},
            {"sid": "s_5ban", "code6": "000008", "score": 5.0},
            {"sid": "s_duli_20cm", "code6": "300004", "score": 10.0},
            {"sid": "s_3to4", "code6": "301391", "score": 99.0},  # zdjk active on 12-09
            {"sid": "s_3to4", "code6": "603030", "score": 99.0},  # reg_letter_10d > 0
            {"sid": "s_20cm_l1_lowopen", "code6": "300229", "score": 95.0},  # 计算机设备? verify below
        ]
        # Find one real stock in 计算机设备 (blocked on 2026-12-08) to verify L1 veto & L2 non-veto
        sw2 = eng.compute_sw2_max_streak("2026-12-08")
        jsj_code = next(c for c, s in sw2["stock_sw2"].items() if s == "计算机设备" and c.startswith(("30", "68")))
        cands[-1] = {"sid": "s_20cm_l1_lowopen", "code6": jsj_code, "score": 99.0}
        cands.append({"sid": "s_20cm_l4_v11", "code6": jsj_code, "score": 99.0})
        cands.append({"sid": "s_20cm_l2_inst", "code6": jsj_code, "score": 72.0})

        res = eng.filter_and_rank_s44(cands, "2026-12-08", "2026-12-09")
        v_map = {(x["sid"], x["code6"]): x["veto_reasons"] for x in res["vetoed"]}
        self.assertIn(("s_3to4", "301391"), v_map)
        self.assertIn(("s_3to4", "603030"), v_map)
        self.assertIn(("s_20cm_l1_lowopen", jsj_code), v_map)
        self.assertIn(("s_20cm_l4_v11", jsj_code), v_map)
        self.assertNotIn(("s_20cm_l2_inst", jsj_code), v_map)  # U4b never vetoes L2!

        passed_sids = [x["sid"] for x in res["passed"] if x["code6"] != jsj_code]
        self.assertEqual(
            passed_sids,
            ["s_duli_20cm", "s_5ban", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"],
        )

        # Real macro gate checks: 2026-11-24 (ice>=3 vetoes L4 only), 2026-11-30 (amt>=2.2T vetoes s_5ban)
        r_ice = eng.filter_and_rank_s44([
            {"sid": "s_20cm_l4_v11", "code6": "300003", "score": 99.0},
            {"sid": "s_20cm_l2_inst", "code6": "300002", "score": 71.0},
        ], "2026-11-24", "2026-11-25")
        self.assertTrue(r_ice["macro_gates"]["ice"]["veto_l4_ice3"])
        self.assertIn(("s_20cm_l4_v11", "300003"), {(x["sid"], x["code6"]) for x in r_ice["vetoed"]})
        self.assertIn(("s_20cm_l2_inst", "300002"), {(x["sid"], x["code6"]) for x in r_ice["passed"]})

        r_amt = eng.filter_and_rank_s44([
            {"sid": "s_5ban", "code6": "000008", "score": 5.0},
            {"sid": "s_3to4", "code6": "000007", "score": 90.0},
        ], "2026-11-30", "2026-12-01")
        self.assertTrue(r_amt["macro_gates"]["amt"]["veto_5ban_amt_ge22t"])
        self.assertIn(("s_5ban", "000008"), {(x["sid"], x["code6"]) for x in r_amt["vetoed"]})
        self.assertEqual(r_amt["top_pick"]["sid"], "s_3to4")

    def test_06_abn12_oos_and_cli(self) -> None:
        for bd, exp_code in [("2026-02-11", "603618"), ("2026-06-08", "600367"), ("2026-11-11", "002086")]:
            p = subprocess.run([sys.executable, str(SCRIPTS_DIR / "fast_s44_abn12_today.py"), "--date", bd, "--json"], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, msg=p.stderr)
            obj = json.loads(p.stdout)
            self.assertIn(exp_code, [x["code6"] for x in obj["s4_triggered"]])
        for extra in (["--date", "2026-12-09"], ["--sig-date", "2026-12-09", "--live"]):
            p = subprocess.run([sys.executable, str(SCRIPTS_DIR / "fast_s44_abn12_today.py"), *extra], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, msg=p.stderr)
            self.assertIn("独立小副仓（不与100%主仓混用资金）", p.stdout)

    def test_07_morning_pipeline_cli(self) -> None:
        self.assertEqual(eng.S44_IDX_CACHE, SCRIPTS_DIR / "s44_index_klines_cache.json")
        idx5 = json.loads(eng.IDX5_CACHE.read_text(encoding="utf-8"))
        self.assertIn("sz399102", idx5)
        self.assertIn("sh000688", idx5)
        for sym in ("sh000002", "sz399107", "sh000300", "sz399102", "sh000688"):
            self.assertIsInstance(next(iter(idx5[sym].values())), float)
        tmp_out = Path("/tmp/test_s44_morning_latest.json")
        for dt in ("2026-12-08", "2026-12-09"):
            p = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "run_s44_morning_pipeline.py"), "--date", dt, "--out", str(tmp_out)],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, msg=p.stderr)
        latest = json.loads(tmp_out.read_text(encoding="utf-8"))
        self.assertEqual(latest["buy_date"], "2026-12-09")
        src_map = {x["name"]: x["status"] for x in latest["health"]["sources"]}
        for core_nm in ("SFC_PQ", "TABLE2_PQ", "CNINFO_DB", "ZDJK_DIR", "S44_IDX_CACHE", "IDX5_CACHE_ORIG", "ZSXQ_STK_PQ", "ZSXQ_THM_PQ"):
            self.assertEqual(src_map.get(core_nm), "GREEN", msg=core_nm)
        for hist_nm in ("ZSXQ_IND_PQ", "REG_TOX_PQ", "KPL_5Y"):
            self.assertEqual(src_map.get(hist_nm), "AMBER", msg=hist_nm)

    def test_08_p1_helpers_and_20cm_s44(self) -> None:
        import astock_rules as ar  # noqa: E402
        import fast_20cm_ranglu_today as f20  # noqa: E402
        import zsxq_pit_theme_overlay as zov  # noqa: E402

        self.assertEqual(ar.limit_up_price(1.15, "600000"), 1.27)
        self.assertTrue(ar.is_limit_up(1.27, 1.15, "600000"))
        self.assertFalse(ar.is_limit_up(1.26, 1.15, "600000"))
        self.assertEqual(f20.PARAMS_L2_INST["w_us_bear"], 0.0)

        stk_p, _, _ = f20._load_kpl_recent("2026-12-09")
        self.assertGreater(len(stk_p), 0)
        self.assertTrue(all(len(k) == 6 and k.isdigit() for k in stk_p))

        _, thm_map = f20._load_zsxq_context("2026-12-09", set())
        self.assertGreater(len(thm_map), 0)

        r08 = f20.evaluate_20cm_ranglu_today(asof_date="2026-12-08", premarket=True, mock_open={"301252": -0.05})
        self.assertTrue(r08["ok"])
        self.assertEqual(r08["sig_date"], "2026-12-08")
        self.assertEqual(r08["buy_date"], "2026-12-09")

        ov = zov.evaluate_zsxq_pit_overlay("2026-12-09", ["301252"])
        self.assertTrue(ov["301252"]["zsxq_overlay_ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
