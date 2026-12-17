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
from unittest import mock

import pandas as pd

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
            "fast_duli_kayidong_today.py", "independent_regime_guard.py",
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
            self.assertGreater(r["px_95_limit"], r["px_93_limit"], msg=f"{c6} {sig_dt}")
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
        self.assertEqual(eng.A4_SPACE30_VETO_LE_PCT, 18.0)


    def test_04_macro_switches_and_reg_pit(self) -> None:
        reg = eng.load_reg_pit("2026-12-08")
        self.assertGreater(reg["603030"]["reg_letter_10d"], 0)
        ice = eng.compute_mkt_ice_3d_max("2026-12-08")
        self.assertEqual(ice["mkt_ice_3d_max"], 2)
        self.assertFalse(ice["veto_l4_ice3"])
        amt = eng.compute_mkt_amt_t1("2026-12-08")
        self.assertAlmostEqual(amt["mkt_amt_yi"], 15576.0, delta=10.0)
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
            {"sid": "s_duli_kayidong", "code6": "000009", "score": 6.0},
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

        # S6.1: s_5ban(0.1) > s_duli_kayidong(0.2) + Main 9 fixed order; s_duli_20cm in sub-account (14.2) with >=1.7T gate
        passed_sids = [x["sid"] for x in res["passed"] if x["code6"] != jsj_code]
        exp_main = ["s_5ban", "s_duli_kayidong", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"]
        if res["macro_gates"]["amt"].get("duli20cm_amt_ok"):
            exp_main.append("s_duli_20cm")
        self.assertEqual(passed_sids, exp_main)
        self.assertTrue(all(x.get("px_95_limit", 0.0) > 0.0 for x in res["passed"]))
        px95_b = eng.compute_abn_spaces_batch(["002268"], "2026-12-09")["002268"]
        self.assertAlmostEqual(px95_b["px_95_limit"], 22.70, places=2)
        self.assertGreater(px95_b["px_95_limit"], px95_b["px_93_limit"])

        # s_duli_kayidong [1.3T, 2.2T) volume gate: <1.3T veto, >=2.2T veto, [1.3T, 2.2T) pass
        r_kd_low = eng.filter_and_rank_s44([
            {"sid": "s_duli_kayidong", "code6": "000009", "score": 6.0},
            {"sid": "s_3to4", "code6": "000007", "score": 90.0},
        ], "2025-06-05", "2025-06-06")
        self.assertTrue(r_kd_low["macro_gates"]["amt"]["veto_kayidong_amt_oob"])
        self.assertFalse(r_kd_low["macro_gates"]["amt"]["kayidong_amt_ok"])
        self.assertIn(("s_duli_kayidong", "000009"), {(x["sid"], x["code6"]) for x in r_kd_low["vetoed"]})
        self.assertEqual(r_kd_low["top_pick"]["sid"], "s_3to4")

        r_kd_hi = eng.filter_and_rank_s44([
            {"sid": "s_duli_kayidong", "code6": "000009", "score": 6.0},
            {"sid": "s_3to4", "code6": "000007", "score": 90.0},
        ], "2026-11-30", "2026-12-01")
        self.assertTrue(r_kd_hi["macro_gates"]["amt"]["veto_kayidong_amt_oob"])
        self.assertFalse(r_kd_hi["macro_gates"]["amt"]["kayidong_amt_ok"])
        self.assertIn(("s_duli_kayidong", "000009"), {(x["sid"], x["code6"]) for x in r_kd_hi["vetoed"]})
        self.assertEqual(r_kd_hi["top_pick"]["sid"], "s_3to4")

        r_kd_ok = eng.filter_and_rank_s44([
            {"sid": "s_duli_kayidong", "code6": "000009", "score": 6.0},
            {"sid": "s_3to4", "code6": "000007", "score": 90.0},
        ], "2026-12-08", "2026-12-09")
        self.assertFalse(r_kd_ok["macro_gates"]["amt"]["veto_kayidong_amt_oob"])
        self.assertTrue(r_kd_ok["macro_gates"]["amt"]["kayidong_amt_ok"])
        self.assertIn(("s_duli_kayidong", "000009"), {(x["sid"], x["code6"]) for x in r_kd_ok["passed"]})
        self.assertEqual(r_kd_ok["top_pick"]["sid"], "s_duli_kayidong")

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

        # S4.5 A4 <= 18.0% boundary inside filter_and_rank_s44 (16% vetoed vs 18.5% passed)
        def _fake_abn(codes, _sd):
            return {
                "000001": {"space_10d100": 45.0, "space_30d200": 16.0, "min_abn_space": 16.0, "veto_a3": False, "veto_a4": True, "px_93_limit": 20.0},
                "000002": {"space_10d100": 45.0, "space_30d200": 18.5, "min_abn_space": 18.5, "veto_a3": False, "veto_a4": False, "px_93_limit": 20.0},
            }

        with mock.patch.object(eng, "compute_abn_spaces_batch", side_effect=_fake_abn):
            r_a4 = eng.filter_and_rank_s44([
                {"sid": "s_3to4", "code6": "000001", "score": 95.0},
                {"sid": "s_3to4", "code6": "000002", "score": 92.0},
            ], "2026-12-08", "2026-12-09")
        self.assertEqual([(x["code6"], any("A4_space30" in v for v in x["veto_reasons"])) for x in r_a4["vetoed"]], [("000001", True)])
        self.assertEqual([x["code6"] for x in r_a4["passed"]], ["000002"])

    def test_06_abn12_oos_and_cli(self) -> None:
        for bd, exp_code in [("2026-02-11", "603618"), ("2026-06-08", "600367"), ("2026-11-11", "002086")]:
            p = subprocess.run([sys.executable, str(SCRIPTS_DIR / "fast_s44_abn12_today.py"), "--date", bd, "--json"], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, msg=p.stderr)
            obj = json.loads(p.stdout)
            self.assertIn(exp_code, [x["code6"] for x in obj["s4_triggered"]])
        for extra in (["--date", "2026-12-09"], ["--sig-date", "2026-12-09", "--live"]):
            p = subprocess.run([sys.executable, str(SCRIPTS_DIR / "fast_s44_abn12_today.py"), *extra], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, msg=p.stderr)
            self.assertIn("S6.0 第2层让路·控异动双引擎 s_abn12", p.stdout)

    def test_07_morning_pipeline_cli(self) -> None:
        self.assertEqual(eng.S44_IDX_CACHE, SCRIPTS_DIR / "s44_index_klines_cache.json")
        idx5 = json.loads(eng.IDX5_CACHE.read_text(encoding="utf-8"))
        self.assertIn("sz399102", idx5)
        self.assertIn("sh000688", idx5)
        for sym in ("sh000002", "sz399107", "sh000300", "sz399102", "sh000688"):
            self.assertIsInstance(next(iter(idx5[sym].values())), float)
        tmp_out = Path("/tmp/test_s44_morning_latest.json")
        last_stdout = ""
        for dt in ("2026-12-08", "2026-12-09"):
            p = subprocess.run(
                [sys.executable, str(SCRIPTS_DIR / "run_s44_morning_pipeline.py"), "--date", dt, "--out", str(tmp_out)],
                capture_output=True, text=True,
            )
            self.assertEqual(p.returncode, 0, msg=p.stderr)
            last_stdout = p.stdout
        latest = json.loads(tmp_out.read_text(encoding="utf-8"))
        self.assertEqual(latest["buy_date"], "2026-12-09")
        self.assertEqual(latest.get("rules_version"), "S6.1")
        self.assertEqual(latest.get("a4_space30_veto_le_pct"), 18.0)
        self.assertEqual(latest.get("s_high_cb_state", {}).get("rule"), "preW1_2loss_cb")
        self.assertEqual(latest.get("wide_fallback_k1"), [])
        self.assertEqual(latest.get("s_abn12_summary", {}).get("open_band_pct"), [-3.5, 3.5])
        self.assertIn("s_proto_a_3to4_watch", latest)
        self.assertIn("s_duli_20cm_sub_account", latest)
        self.assertIn("s_duli_kayidong", latest)
        self.assertIn("independent_regime_guard", latest)
        for tok in ("S6.1", "18.0%", "preW1", "S6.0 主仓 20 项宽口径 k=1 已全部退役", "±3.5%", "2026年7月后有效", "2026年10月起有效"):
            self.assertIn(tok, last_stdout)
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

    def test_09_s45_rules_and_wide_k1(self) -> None:
        import fast_20cm_ranglu_today as f20  # noqa: E402

        # 1. s45_wide_band_rules.json S6.0 schema: all 20 main wide_k1 retired, 3-tier switch + NO_PROMOTE + Tier2 AbnV3 locked
        cfg = eng.load_s45_wide_rules()
        self.assertEqual(cfg["schema_version"], "s45_wide_band_rules_v1")
        self.assertEqual(cfg["rules_version"], "S6.0")
        self.assertFalse(eng.is_wide_k1_enabled())
        self.assertEqual(cfg["list2_wide_fallback_pool_k1"], [])
        self.assertEqual(len(cfg["retired_wide_band_rules_s5"]), 20)
        self.assertEqual(len({x["id"] for x in cfg["retired_wide_band_rules_s5"]}), 20)
        self.assertEqual(len(cfg["list1_direct_main_upgrades"]), 5)
        self.assertEqual(len(cfg["excluded_conflicts"]), 8)
        self.assertEqual(cfg["s5_3tier_nopromote_spec"]["bundle"], "BND4_REF3_P13")
        self.assertEqual(cfg["s5_3tier_nopromote_spec"]["slot_mode"], "NO_PROMOTE")
        sub_r = cfg["s_abn12_sub_account_rule"]
        self.assertAlmostEqual(sub_r["direct_upgrade"]["open_ret_min"], -0.035)
        self.assertAlmostEqual(sub_r["direct_upgrade"]["open_ret_max"], 0.035)
        self.assertEqual(sub_r["yellow_wide_fallback_k1"]["days_since_last_zt_le"], 2)
        self.assertAlmostEqual(sub_r["yellow_wide_fallback_k1"]["real_turn_pct_ge"], 45.0)
        self.assertAlmostEqual(sub_r["yellow_wide_fallback_k1"]["min_abn_space_le"], 10.0)

        # 2. G_A4_18: 16.0% vetoed vs 18.5% passed (while A3 stays >0%)
        dts = [f"2026-11-{i + 1:02d}" for i in range(30)] + ["2026-12-01"]
        mi, imap, idict = list(range(31)), [1.0] * 31, {d: 1.0 for d in dts}
        r_16 = eng._calc_abn_and_px93_from_arrays("300001", dts, [10.0] * 21 + [20.0] * 9 + [30.0 / 1.16], [10.0] * 31, [1.0] * 31, [100.0] * 31, mi, imap, idict, 30.0)
        r_185 = eng._calc_abn_and_px93_from_arrays("300001", dts, [10.0] * 21 + [20.0] * 9 + [30.0 / 1.185], [10.0] * 31, [1.0] * 31, [100.0] * 31, mi, imap, idict, 30.0)
        self.assertFalse(r_16["veto_a3"])
        self.assertAlmostEqual(r_16["space_30d200"], 16.0, places=2)
        self.assertTrue(r_16["veto_a4"])
        self.assertFalse(r_185["veto_a3"])
        self.assertAlmostEqual(r_185["space_30d200"], 18.5, places=2)
        self.assertFalse(r_185["veto_a4"])

        # 3. classify_candidate_edge: S5.0 disables main wide_k1 (passed_wide_k1=False), preserves true vs fake edge
        e_nar = eng.classify_candidate_edge(70.5, 70.0, [])
        self.assertTrue(e_nar["passed_narrow"])
        self.assertFalse(e_nar["passed_wide_k1"])
        e_k1 = eng.classify_candidate_edge(69.7, 70.0, [], wide_hits=["L2_thr695"], max_k=1)
        self.assertFalse(e_k1["passed_wide_k1"])
        self.assertEqual(e_k1["k_wide"], 0)
        self.assertTrue(e_k1["is_true_edge"])
        e_k1_ov = eng.classify_candidate_edge(69.7, 70.0, [], wide_hits=["L2_thr695"], max_k=1, allow_wide_override=True)
        self.assertTrue(e_k1_ov["passed_wide_k1"])
        e_fake = eng.classify_candidate_edge(55.0, 70.0, ["A1_zdjk", "A2_reg_letter"])
        self.assertFalse(e_fake["is_true_edge"])
        self.assertIn("非卡边", e_fake["label"])
        e_true = eng.classify_candidate_edge(68.8, 70.0, [])
        self.assertTrue(e_true["is_true_edge"])
        self.assertIn("真卡边", e_true["label"])

        # 4. L4_F05_sr, L4_F08_yz20, L2_rk_slope & S5.0 L2 69.7 no longer passes wide_k1
        self.assertEqual(f20.calc_l4_f05_sr(0.08), 0.0)
        self.assertAlmostEqual(f20.calc_l4_f05_sr(0.10), -2.5)
        self.assertAlmostEqual(f20.calc_l4_f05_sr(0.125), -3.75)
        self.assertAlmostEqual(f20.calc_l4_f05_sr(0.15), -5.0)
        self.assertAlmostEqual(f20.calc_l4_f05_sr(0.20), -5.0)
        self.assertEqual((f20.calc_l4_f08_yz20(0), f20.calc_l4_f08_yz20(1), f20.calc_l4_f08_yz20(2), f20.calc_l4_f08_yz20(3)), (0.0, -3.0, -5.0, -5.0))
        self.assertEqual((f20.calc_l2_rk_wt(1), f20.calc_l2_rk_wt(2), f20.calc_l2_rk_wt(3), f20.calc_l2_rk_wt(5)), (1.0, 0.6, 0.3, 0.3))
        cand_df = pd.DataFrame([{"c6": "300001", "is_zt": True, "lhb_inst_net_yi": 1.2, "kpl_plate": "P", "close": 10.0, "listed_days": 100, "amt_yi": 5.0, "name": "T", "zt_cnt_60d": 1, "mcap_pct_20cm": 0.5, "reg_letter_10d": 0, "halt_10d": 0, "tox_90d": 0}])
        ctx_l2 = {"ok": True, "sig_date": "2026-12-08", "buy_date": "2026-12-09", "premarket": False, "cand_df": cand_df, "prev_mkt_amt_yi": 15000.0, "us_state": {"smh_vs_ma20": 0.0, "smh_dd20": 0.0, "qqq_vs_ma20": 0.0}, "q_map": {"300001": {"pre": 10.0, "open": 10.0, "q_dt": "MOCK_LIVE"}}, "thm_map": {}, "wave250_map": {}, "plate_zt_cnt": {}, "plate_rk_map": {}, "stk_sol60": {}, "cb_10_by_plate": {}, "pm_ge1_map": {}, "q_ge2_map": {}, "l2_seesaw_lead": {"ok": False}, "l2_att_map": {}, "zsxq_overlay_map": {}, "plate_stats": {}, "zdjk_map": {}, "reg_map": {}, "abn_map": {}, "ice_info": {}, "sw2_info": {}}
        probe = f20.score_l2_inst(ctx_l2)
        shift_697 = 69.7 - float(probe["candidates"][0]["score_uni"]) + float(f20.PARAMS_L2_INST["l2_shift"])
        res_l2 = f20.score_l2_inst(ctx_l2, params={"l2_shift": shift_697})
        self.assertEqual(res_l2["n_passed"], 0)
        self.assertEqual(res_l2["n_wide_k1"], 0)
        self.assertEqual(res_l2["wide_candidates"], [])

        # 5. s_abn12 -3.4% direct pass & yellow-light k=1 composite checks
        r_ab_34 = abn12.scan_abn12(buy_date="2026-02-11", mock_open={"603618": -0.034})
        self.assertEqual([x["code6"] for x in r_ab_34["s3_triggered"]], ["603618"])
        self.assertEqual(r_ab_34["s3_yellow_wide_k1"], [])
        r_ab_yk = abn12.scan_abn12(buy_date="2026-11-11", mock_open={"002086": -0.040})
        self.assertEqual(r_ab_yk["s3_triggered"], [])
        self.assertEqual([x["code6"] for x in r_ab_yk["s3_yellow_wide_k1"]], ["002086"])
        r_ab_yp = abn12.scan_abn12(buy_date="2026-11-11", mock_open={"002086": 0.038})
        self.assertEqual([x["code6"] for x in r_ab_yp["s3_yellow_wide_k1"]], ["002086"])
        self.assertEqual(abn12.scan_abn12(buy_date="2026-11-11", mock_open={"002086": -0.046})["s3_yellow_wide_k1"], [])
        self.assertEqual(abn12.scan_abn12(buy_date="2026-06-08", mock_open={"600367": -0.040})["s3_yellow_wide_k1"], [])  # turn 36.55% < 45%
        self.assertEqual(abn12.scan_abn12(buy_date="2026-02-11", mock_open={"603618": -0.040})["s3_yellow_wide_k1"], [])  # abn 11.9% > 10%


    def test_10_l4_margin_hard_gate_f061(self) -> None:
        import fast_20cm_ranglu_today as f20  # noqa: E402
        self.assertTrue(f20.PARAMS_L4_V11.get("l4_require_margin_elig"))
        r10 = f20.evaluate_20cm_ranglu_today(
            asof_date="2026-12-10",
            premarket=False,
            mock_open={"300859": -0.05, "688203": -0.05},
        )
        self.assertTrue(r10["ok"])
        l4_map = {c["code"]: c for c in r10["legs"]["s_20cm_l4_v11"]["candidates"]}
        self.assertIn("300859", l4_map)
        self.assertFalse(l4_map["300859"]["margin_elig"])
        self.assertIn("L4_非两融标的否决", l4_map["300859"]["veto_reasons"])
        self.assertFalse(l4_map["300859"]["passed"])
        self.assertFalse(l4_map["300859"]["wide_passed_k1"])
        self.assertIn("688203", l4_map)
        self.assertTrue(l4_map["688203"]["margin_elig"])
        self.assertNotIn("L4_非两融标的否决", l4_map["688203"]["veto_reasons"])


    def test_11_premarket_watchlist_and_core30(self) -> None:
        import core30_ma5_subaccount_scanner as c30
        import run_s44_morning_pipeline as pipe
        self.assertEqual(c30._verify_nov(), 0)
        rep = pipe.build_morning_report(buy_date="2026-12-11", sig_date="2026-12-10", live=False, premarket=True, out_path=Path("/tmp/test_s45_pm_11.json"))
        self.assertEqual(rep["mode"], "premarket")
        wl = rep.get("premarket_watchlist") or {}
        self.assertGreater(wl.get("total_candidates", 0), 0)
        self.assertIn("s_core30_ma5_sub_account", rep)
        txt = pipe.format_pipeline_report(rep)
        self.assertIn("盘前待盯清单", txt)
        self.assertNotIn("全市场窄口径买单: 0只（空仓）", txt)

    def test_12_live_sell_plan_guard(self):
        """实盘持仓缺少或过期 tomorrow_sell_plan.json 必须触发 RED 告警；对齐覆盖后返回 GREEN。"""
        import tempfile
        import s45_morning_watchlist_helper as wl_helper

        with tempfile.TemporaryDirectory() as td:
            bdir = Path(td)
            (bdir / "live_account_snapshot.json").write_text(json.dumps({
                "date": "2026-12-11",
                "positions": [{"code": "000030.SZ", "volume": 52800, "can_use": 0}],
            }), encoding="utf-8")
            # 1) Expired sell plan -> RED
            (bdir / "tomorrow_sell_plan.json").write_text(json.dumps({
                "trade_date": "2026-12-07", "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_l4_v11",
            }), encoding="utf-8")
            r_bad = wl_helper.check_live_sell_plan_guard("2026-12-14", bridge_dir=bdir)
            self.assertEqual(r_bad["status"], "RED")
            self.assertEqual(r_bad["missing_codes"], ["000030"])
            # 2) Valid matching sell plan -> GREEN
            (bdir / "tomorrow_sell_plan.json").write_text(json.dumps({
                "trade_date": "2026-12-14", "SELL_CODE": "000030.SZ", "SELL_STRATEGY": "s_1to2",
            }), encoding="utf-8")
            r_ok = wl_helper.check_live_sell_plan_guard("2026-12-14", bridge_dir=bdir)
            self.assertEqual(r_ok["status"], "GREEN")
            self.assertEqual(r_ok["missing_codes"], [])


    def test_13_e3_qhhmm_0925_and_eod_closeout(self):
        """E3 09:25 竞价锁定门 + Tencent 并发<=4 + A4 S4.5 EOD closeout 回归验证。"""
        import inspect
        import fast_shadow_4piece_today as sh4
        import fast_20cm_ranglu_today as r20
        import s45_eod_closeout as eod

        # E3: fetch_qq default max_workers <= 4
        sig = inspect.signature(sh4.fetch_qq)
        self.assertLessEqual(sig.parameters["max_workers"].default, 4)

        # E3: 09:24 pre-auction quote must be REJECTED; 09:25 locked quote ACCEPTED
        q_pre = {"q_dt": "2026-12-14", "q_hhmm": "0924", "open": 10.5}
        q_ok = {"q_dt": "2026-12-14", "q_hhmm": "0925", "open": 10.5}
        q_old = {"q_dt": "2026-12-11", "q_hhmm": "1500", "open": 10.5}
        self.assertFalse(sh4.is_qq_0925_live(q_pre, "2026-12-11"))
        self.assertTrue(sh4.is_qq_0925_live(q_ok, "2026-12-11"))
        self.assertFalse(sh4.is_qq_0925_live(q_old, "2026-12-11"))
        self.assertFalse(r20._is_rq_0925_live(q_pre, "2026-12-11"))
        self.assertTrue(r20._is_rq_0925_live(q_ok, "2026-12-11"))

        # A4: S4.5 EOD closeout dry-run verifies 2026-12-11 -> next 2026-12-14 GREEN (isolated bridge_dir)
        import tempfile
        with tempfile.TemporaryDirectory() as td_eod:
            bdir = Path(td_eod)
            (bdir / "live_account_snapshot.json").write_text(json.dumps({"date": "2026-12-11", "positions": []}), encoding="utf-8")
            res = eod.run_eod_closeout(trade_date="2026-12-11", dry_run=True, bridge_dir=bdir)
        self.assertEqual(res["next_trade_date"], "2026-12-14")
        self.assertEqual(res["sell_plan_guard_status"], "GREEN")

    def test_14_s5_3tier_nopromote_and_subaccounts(self):
        """S5.0 三档量能开关 + NO_PROMOTE + 独立五板[1.3T,2.2T) + 独立20cm移出主仓 + s_abn12退役S3only + ProtoA。"""
        import s5_regime_engine as s5
        import dual_core_temp_radar as dctr

        # 1. 3-tier switch & NO_PROMOTE on s_2to3 (000812) and s_20cm_l4_v11 (688798)
        r23_blk = s5.apply_s5_2to3_rank1("000812", 95.0, "2026-12-11")
        self.assertFalse(r23_blk["s5_passed"])
        self.assertTrue(r23_blk["no_promote_blocked"])
        self.assertEqual(r23_blk["delta_ref3"], -10.0)

        rl4_blk = s5.apply_s5_l4_rank1("688798", 75.0, "2026-12-11")
        self.assertFalse(rl4_blk["s5_passed"])
        self.assertTrue(rl4_blk["no_promote_blocked"])
        self.assertLess(rl4_blk["delta_e02"], 0.0)

        # <1.3T zero damage check
        r23_low = s5.apply_s5_2to3_rank1("002969", 92.0, "2025-06-05")
        self.assertTrue(r23_low["s5_passed"])
        self.assertEqual(r23_low["delta_anc"], 0.0)
        self.assertEqual(r23_low["delta_ref3"], 0.0)

        # 2. s_5ban lower volume guard <1.3T veto
        r_low_5b = eng.filter_and_rank_s44([
            {"sid": "s_5ban", "code6": "000008", "score": 5.0},
            {"sid": "s_3to4", "code6": "000007", "score": 92.0},
        ], "2025-06-05", "2025-06-06")
        self.assertTrue(r_low_5b["macro_gates"]["amt"]["veto_5ban_amt_lt13t"])
        self.assertIn(("s_5ban", "000008"), {(x["sid"], x["code6"]) for x in r_low_5b["vetoed"]})
        self.assertEqual(r_low_5b["top_pick"]["sid"], "s_3to4")

        # 3. s_duli_20cm moved out of Tier-0 main slot
        rdc = dctr.run_radar(asof_date="2026-12-11")
        self.assertTrue(all(x.get("strategy_id") == "duli_5b" for x in (rdc.get("tier0_top_picks") or [])))
        self.assertIn("sub_account_20cm_picks", rdc)

        # 4. s_abn12 S3only retired (2026-12-11 603232 ds_zt=4 must be in s3only_retired_pool, not s4_pure_pool)
        r_ab = abn12.scan_abn12(buy_date="2026-12-11", premarket=True)
        self.assertEqual(r_ab.get("rules_version"), "S6.0")
        self.assertTrue(r_ab.get("s3only_retired"))
        self.assertIn("603232", [x["code6"] for x in (r_ab.get("s3only_retired_pool") or [])])
        self.assertNotIn("603232", [x["code6"] for x in (r_ab.get("s4_pure_pool") or [])])

        # 5. Proto A zero-cash watch hits 601579 on 2026-12-09
        r_pa = s5.scan_proto_a_3to4_watch("2026-12-09", "2026-12-10")
        self.assertIn("601579", [x["code6"] for x in (r_pa.get("candidates") or [])])

    def test_15_s6_complete_upgrade_and_qmt_parity(self):
        """S6.0 全套验收：T9a_SAFE_5F 精简、L2_M30 弱开斩仓、AbnCombo_V3 (S4>C3含20cm)、plan_A无条件让路、QMT校验通过。"""
        import fast_20cm_ranglu_today as f20
        import v231_auto_signal_json_emitter as em

        # 1. T9a_SAFE_5F: A_bounce zeroed, EXIT_SPEC_L2_INST upgraded, sweet_bonus/f_lh_heavy/f_day_surf preserved
        self.assertEqual(f20.PARAMS_L2_INST["w_us_bounce"], 0.0)
        self.assertEqual(f20.EXIT_SPEC_L2_INST["exit_tree"], "t1_weak_open_m30_keepzt_yield")
        self.assertAlmostEqual(f20.EXIT_SPEC_L2_INST["SELL_0925_CUT_BELOW_PCT"], -0.03)
        sh_src = (SCRIPTS_DIR / "fast_high_dragon_today.py").read_text(encoding="utf-8")
        self.assertIn("S6.0 T9a_SAFE_5F: f_qu1 removed", sh_src)
        self.assertIn("S6.0 T9a_SAFE_5F: f_kpl_theme & f_top_locked removed", sh_src)
        self.assertIn("pts_lh_heavy = -10", sh_src)
        self.assertIn("pts_surf = -6", sh_src)
        self.assertIn('"sweet_bonus": sweet_n', sh_src)

        # 2. AbnCombo_V3 (S4_Pure > C3_A14 incl. 20cm) + >=1.3T gate
        r_c3 = abn12.scan_abn12(buy_date="2026-07-24")
        self.assertTrue(r_c3["vol_gate_ge13t_ok"])
        self.assertEqual(r_c3["pick"]["leg"], "C3_A14")
        self.assertEqual(r_c3["pick"]["code6"], "300534")
        r_both = abn12.scan_abn12(buy_date="2026-09-28")
        self.assertEqual(r_both["pick"]["leg"], "S4_Pure")
        self.assertEqual(r_both["pick"]["code6"], "605058")
        self.assertIn("688137", [x["code6"] for x in r_both["c3_a14_triggered"]])

        # 3. L2_WEAK_OPEN_M30 in emitter: D0 non-ZT sets round(pre_close*0.97, 2); D0 ZT keeps 0.0
        s_nonzt = em.default_sell_params()
        s_nonzt["SELL_CODE"] = "300418.SZ"
        s_nonzt["SELL_PRE_CLOSE"] = 30.00
        src_n = em._apply_v232_sell_fields(s_nonzt, "s_20cm_l2_inst", "300418.SZ", "2026-12-15", set(), prev_ret_hint=0.05)
        self.assertAlmostEqual(s_nonzt["SELL_0925_CUT_BELOW"], 29.10)
        self.assertEqual(src_n["SELL_0925_CUT_BELOW"], "s6_l2_weak_open_m30_d0_non_zt")

        s_zt = em.default_sell_params()
        s_zt["SELL_CODE"] = "300418.SZ"
        s_zt["SELL_PRE_CLOSE"] = 30.00
        em._apply_v232_sell_fields(s_zt, "s_20cm_l2_inst", "300418.SZ", "2026-12-15", set(), prev_ret_hint=0.20)
        self.assertEqual(s_zt["SELL_0925_CUT_BELOW"], 0.0)

        # 4. Emitter Tier 2 buy (after 20cm empty) wires BUY_STRATEGY='s_5ban' + strict plan_A uncond yield (even on ZT!)
        buy_abn, pm_abn = em.build_buy_params(
            {"v22_pick": "空仓", "v22_pick_obj": None, "top3_cards": []},
            {"triggered": False, "top3": []},
            premarket=False,
            res_20cm={"triggered": False, "legs": {}},
            res_abn12=r_c3,
        )
        self.assertEqual(buy_abn["BUY_MODE"], "OPEN_DIRECT")
        self.assertEqual(buy_abn["BUY_STRATEGY"], "s_5ban")
        self.assertEqual(buy_abn["BUY_CODE"], "300534.SZ")
        self.assertEqual(pm_abn["strategy"], "s_abn12")
        self.assertEqual(pm_abn["abn12_leg"], "C3_A14")

        # Held s_abn12 with yesterday ZT (+10%) STILL yields unconditionally to 20cm (L4) under plan_A!
        buy_l4 = em.default_buy_params()
        buy_l4.update({"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm", "BUY_CODE": "300001.SZ", "BUY_OPEN_REF_PX": 10.0, "BUY_LIMIT_PX": 12.0})
        pm_l4 = {"strategy": "s_20cm_l4_v11"}
        sell_abn = em.default_sell_params()
        sm_abn = {}
        _, sell_out, _, sm_out = em.apply_0925_conditional_yield(
            buy_l4, sell_abn, pm_l4, sm_abn,
            trade_date="2026-12-15",
            held_override={"code": "002086.SZ", "strategy": "s_abn12", "buy_date": "2026-12-14", "prev_ret": 0.10, "pre_close": 10.0},
        )
        self.assertEqual(sm_out["yield_action"], "YIELD_0925_UNCOND_PLAN_A")
        self.assertEqual(sell_out["SELL_0925_CUT_BELOW"], 9999.0)
        self.assertEqual(sell_out["SELL_STRATEGY"], "s_5ban")
        self.assertEqual(sell_out["SELL_ZT_PX"], 11.0)

        # Held 20cm MUST NOT yield to s_abn12!
        sell_20 = em.default_sell_params()
        sm_20 = {}
        _, sell_20_out, _, sm_20_out = em.apply_0925_conditional_yield(
            dict(buy_abn), sell_20, dict(pm_abn), sm_20,
            trade_date="2026-12-15",
            held_override={"code": "300002.SZ", "strategy": "s_20cm_l4_v11", "buy_date": "2026-12-14", "prev_ret": 0.02, "pre_close": 20.0},
        )
        self.assertEqual(sm_20_out["yield_action"], "NO_HIGHER_PRIORITY_SIGNAL")
        self.assertEqual(sell_20_out["SELL_0925_CUT_BELOW"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
