#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_s6_engineering_stress.py — S6.1 全场景极限工程压测套件 (独立沙盒)
========================================================================
⛔ 严格隔离：
  - 使用独立 unittest + tempfile.TemporaryDirectory；
  - 严禁碰真实 daily_order_signal.json / portfolio_state.json；
  - 严禁 import yfinance；SQLite 严格只读 (?mode=ro)。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported at boot!"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
QMT_EXEC_PATH = SIM_DIR / "qmt" / "v25_modular" / "dist" / "s4_bigqmt_autojson_executor.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import v231_auto_signal_json_emitter as emitter  # noqa: E402
import s44_rules_engine as eng  # noqa: E402
import s5_regime_engine as s5  # noqa: E402
import fast_s44_abn12_today as abn12  # noqa: E402
import fast_v22_shadow_today as v22  # noqa: E402
import duli_4b_tail_scanner as d4b  # noqa: E402
import astock_intraday_check as ic  # noqa: E402
import run_s44_morning_pipeline as pipe  # noqa: E402


def _load_qmt_module():
    spec = importlib.util.spec_from_file_location("qmt_s4_stress_chk", str(QMT_EXEC_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_full_payload(buy: dict, sell: dict, trade_date: str = "2026-12-15", sig_date: str = "2026-12-14", tag: str = "TEST") -> dict:
    return {
        "schema": "v25_daily_order_signal_v1",
        "display_version": "S6.2",
        "system_version": "V25.3",
        "source_version": "V23.2_Full",
        "trade_date": trade_date,
        "sig_date": sig_date,
        "generated_at_cst": f"{trade_date} 09:25:05",
        "signal_id": f"{trade_date}_092505_{tag}",
        "account_id": "18890995",
        "buy": buy,
        "sell": sell,
    }


def _v22_empty(sig_date: str = "2026-12-14") -> dict:
    return {"sig_date": sig_date, "v22_pick": "全线空仓观望", "v22_pick_obj": None, "top3_cards": []}


class TestS6EngineeringStress(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.qmt = _load_qmt_module()

    def _assert_qmt_valid(self, buy: dict, sell: dict | None = None, trade_date: str = "2026-12-15", tag: str = "S6") -> None:
        s_dict = sell or emitter.default_sell_params()
        payload = _make_full_payload(buy, s_dict, trade_date=trade_date, tag=tag)
        with tempfile.TemporaryDirectory() as tmpd:
            out_p = Path(tmpd) / "daily_order_signal.json"
            emitter.atomic_write_json(out_p, payload)
            loaded = json.loads(out_p.read_text(encoding="utf-8"))
        ok, code, msg = self.qmt._v25_validate_json_payload(loaded, trade_date)
        self.assertTrue(ok, f"[{tag}] QMT _v25_validate_json_payload failed: {code} {msg}")

    # (a) 11 main strategies full emission + Windows BigQMT validator 100% pass
    def test_a_all_11_strategies_emit_and_qmt_validate(self) -> None:
        # 1. s_5ban (Tier-0 duli_5b)
        res_dc = {
            "asof_date": "2026-12-14",
            "core1_5board": {"candidates": [{
                "code": "000158", "name": "常山北明", "mkt": "SZ", "streak": 5,
                "close": 20.0, "cap_open_55": 21.10, "actionable": True,
            }]},
            "core2_20cm_inst08": {"l6b_switch": {"on": False}, "candidates_ge_08": []},
        }
        b_5b, m_5b = emitter.build_buy_params(_v22_empty(), {"triggered": False}, premarket=False, res_dc=res_dc, mock_open={"000158": 0.02})
        self.assertEqual(b_5b["BUY_STRATEGY"], "s_5ban")
        self.assertEqual(b_5b["BUY_MODE"], "OPEN_DIRECT")
        self.assertTrue(m_5b["tier0_promoted"])
        self._assert_qmt_valid(b_5b, tag="s_5ban")

        # 2..6: s_3to4 / s_high / s_2to3 / s_4to5 / s_1to2
        for strat, c6, qcode, is_cond in [
            ("3to4", "002651", "002651.SZ", True),
            ("high", "000001", "000001.SZ", False),
            ("2to3", "002001", "002001.SZ", False),
            ("4to5", "002002", "002002.SZ", False),
            ("1to2", "002003", "002003.SZ", True),
        ]:
            rv = {
                "sig_date": "2026-12-14",
                "v22_pick_obj": {"code": c6, "strategy": strat, "score": 120},
                "top3_cards": [{
                    "code": c6, "strategy": strat, "score": 120,
                    "open_px": 10.50, "zt_px": 11.00, "prev_close": 10.00,
                    "is_conditional": is_cond, "trigger_px": 10.65 if is_cond else 0.0,
                }],
            }
            bx, mx = emitter.build_buy_params(rv, {"triggered": False}, premarket=False)
            self.assertEqual(bx["BUY_STRATEGY"], f"s_{strat}")
            self.assertEqual(bx["BUY_CODE"], qcode)
            self.assertEqual(mx["strategy"], f"s_{strat}")
            self._assert_qmt_valid(bx, tag=f"s_{strat}")

        # 7. s_fangong (BASKET)
        r_fg = {"triggered": True, "top3": [
            {"code": "300085", "open_px": 20.0, "zt_px": 24.0, "pre_close": 19.5, "int_score": 88},
            {"code": "688502", "open_px": 30.0, "zt_px": 36.0, "pre_close": 29.0, "int_score": 84},
        ]}
        b_fg, m_fg = emitter.build_buy_params(_v22_empty(), r_fg, premarket=False)
        self.assertEqual(b_fg["BUY_MODE"], "BASKET")
        self.assertEqual(b_fg["BUY_STRATEGY"], "s_fangong")
        self._assert_qmt_valid(b_fg, tag="s_fangong")

        # 8..10: 20cm ranglu 3 legs
        for sid_20 in ("s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen"):
            r20 = {
                "triggered": True, "sig_date": "2026-12-14", "buy_date": "2026-12-15",
                "pick": {"code": "300418", "name": "昆仑万维", "strategy_id": sid_20, "open_px": 28.5, "zt_px": 36.0, "pre_close": 30.0, "open_ret": -0.05, "score_uni": 88.0},
            }
            b20, m20 = emitter.build_buy_params(_v22_empty(), {"triggered": False}, premarket=False, res_20cm=r20)
            self.assertEqual(b20["BUY_STRATEGY"], "s_20cm")
            self.assertEqual(m20["strategy"], sid_20)
            self._assert_qmt_valid(b20, tag=sid_20)

        # 11. s_abn12 (S4_Pure & C3_A14)
        for leg, c6, open_px, zt_px, pre_c, hcap in [
            ("S4_Pure", "605058", 50.0, 55.0, 50.0, 1),
            ("C3_A14", "301316", 31.0, 36.0, 30.0, 2),
        ]:
            rabn = {
                "triggered": True, "sig_date": "2026-12-14", "buy_date": "2026-12-15",
                "vol_gate_ge13t_ok": True, "t1_mkt_amt_t": 1.49,
                "pick": {"leg": leg, "code6": c6, "name": leg, "open_px": open_px, "zt_px": zt_px, "pre_close": pre_c, "hold_cap": hcap, "px_93_limit": round(zt_px * 0.99, 2)},
            }
            ba, ma = emitter.build_buy_params(_v22_empty(), {"triggered": False}, premarket=False, res_abn12=rabn)
            self.assertEqual(ba["BUY_STRATEGY"], "s_5ban")
            self.assertEqual(ma["strategy"], "s_abn12")
            self.assertEqual(ma["abn12_leg"], leg)
            self._assert_qmt_valid(ba, tag=f"s_abn12_{leg}")

        # 12. s_duli_kayidong (S6.1 Tier-0 P0.2)
        rkd = {
            "triggered": True, "sig_date": "2026-12-09", "buy_date": "2026-12-10",
            "vol_gate_ok": True, "mkt_amt_t": 1.4217, "manually_paused": False,
            "pick": {
                "code6": "002268", "name": "电科网安", "streak": 5, "pw_sub": "PW_1B",
                "pre_close": 22.51, "open_px": 22.48, "zt_px": 24.76, "dt_px": 20.26,
                "open_ret": -0.0013, "t_amt_yi": 40.93, "px_95_limit": 22.70,
                "is_yizi_open": False, "is_locked_dt_open": False,
            },
        }
        bkd, mkd = emitter.build_buy_params(
            _v22_empty("2026-12-09"), {"triggered": False}, premarket=False, res_kayidong=rkd,
        )
        self.assertEqual(bkd["BUY_STRATEGY"], "s_duli_kayidong")
        self.assertEqual(bkd["BUY_MODE"], "OPEN_DIRECT")
        self.assertEqual(bkd["BUY_CODE"], "002268.SZ")
        self.assertTrue(mkd["tier0_promoted"])
        self._assert_qmt_valid(bkd, trade_date="2026-12-10", tag="s_duli_kayidong")

    @staticmethod
    def _symlink_data_dir_except(td: Path, override_name: str) -> None:
        real_data = SIM_DIR / "data"
        for item in real_data.iterdir():
            if item.name != override_name:
                (td / item.name).symlink_to(item)

    # (b) s_high preW1 cb_paused=True blocks v22 and emitter
    def test_b_shigh_prew1_cb_blocks_v22_and_emitter(self) -> None:
        import argparse
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            real_data = SIM_DIR / "data"
            self._symlink_data_dir_except(td, "high_dragon_premarket_cache.json")
            ch_obj = json.loads((real_data / "high_dragon_premarket_cache.json").read_text(encoding="utf-8"))
            ch_obj["cb_paused"] = True
            ch_obj["cb_reason"] = "test_preW1_2loss"
            ch_obj["candidates"] = [{
                "code": "000001", "name": "TEST_SHIGH", "static_score": 92,
                "close_d1": 10.0, "is_vetoed": False, "veto_reasons": [],
                "breakdown": {}, "in_pion_sweet": False,
            }]
            (td / "high_dragon_premarket_cache.json").write_text(json.dumps(ch_obj, ensure_ascii=False), encoding="utf-8")
            with mock.patch.object(v22, "DATA_DIR", str(td)):
                ns = argparse.Namespace(premarket=False, strict=False, refresh_cache=False, mock_open="000001=-0.01", threshold=114)
                res = v22.run_v22_shadow(ns, return_details=True)
            self.assertTrue(res["s_high_cb_state"]["cb_paused"])
            self.assertEqual([x for x in res["_details"]["hd_eval"] if x.get("passed_base")], [], "v22 hd_eval must have zero passed_base when cb_paused=True")
            if res.get("v22_pick_obj"):
                self.assertNotEqual(res["v22_pick_obj"].get("strategy"), "high")

        rv_cb = {
            "sig_date": "2026-12-14",
            "s_high_cb_state": {"cb_paused": True, "cb_reason": "test_cb"},
            "v22_pick_obj": {"code": "000001", "strategy": "high", "score": 98},
            "top3_cards": [{"code": "000001", "strategy": "high", "score": 98, "open_px": 10.0, "zt_px": 11.0, "prev_close": 10.0, "is_conditional": False}],
        }
        b_cb, m_cb = emitter.build_buy_params(rv_cb, {"triggered": False}, premarket=False)
        self.assertEqual(b_cb["BUY_MODE"], "NONE", f"emitter leaked s_high under s_high_cb_state.cb_paused=True: {b_cb} / {m_cb}")
        self.assertEqual(b_cb["BUY_CODE"], "")
        self.assertTrue(m_cb.get("s_high_cb_blocked"))

    # (c) s_2to3 S5.0 NO_PROMOTE blocks v22 and emitter
    def test_c_2to3_s5_no_promote_blocks_v22_and_emitter(self) -> None:
        r_s5 = s5.apply_s5_2to3_rank1("000812", 95.0, "2026-12-11")
        self.assertFalse(r_s5["s5_passed"], f"000812 on 2026-12-11 must fail S5.0: {r_s5}")

        import argparse
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            real_data = SIM_DIR / "data"
            self._symlink_data_dir_except(td, "2to3_premarket_cache.json")
            c23_obj = json.loads((real_data / "2to3_premarket_cache.json").read_text(encoding="utf-8"))
            (td / "2to3_premarket_cache.json").write_text(json.dumps(c23_obj, ensure_ascii=False), encoding="utf-8")
            cands23 = c23_obj.get("candidates") or []
            if cands23:
                c0 = str(cands23[0]["code"]).zfill(6)
                with mock.patch.object(v22, "DATA_DIR", str(td)), \
                     mock.patch.object(s5, "apply_s5_2to3_rank1", return_value={"s5_passed": False, "s5_score": 82.0, "delta_anc": -10.0, "delta_ref3": 0.0, "reason": "NO_PROMOTE_TEST"}):
                    ns = argparse.Namespace(premarket=False, strict=False, refresh_cache=False, mock_open=f"{c0}=0.01", threshold=114)
                    res = v22.run_v22_shadow(ns, return_details=True)
                self.assertEqual(res["_details"]["p23_v21"], [], "NO_PROMOTE must clear p23_v21 without promoting Rank #2")
                if res.get("v22_pick_obj"):
                    self.assertNotEqual(res["v22_pick_obj"].get("strategy"), "2to3")
                b_pipe, _ = emitter.build_buy_params(res, {"triggered": False}, premarket=False)
                self.assertNotEqual(b_pipe["BUY_STRATEGY"] if b_pipe["BUY_MODE"] != "NONE" else "", "s_2to3")

    # (d) s_abn12 C3_A14 Day 1/Day 2 + plan_A + 20cm no-yield
    def test_d_abn12_c3a14_day1_day2_plan_a_and_20cm_no_yield(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            sp = td / "sell_abn.json"
            # Day 1: buy_date=2026-12-08, trade_date=2026-12-09 (hold_cap=2 -> SELL_1455_MODE="NONE" + SELL_PRE_LIMIT_TP_PX > 0)
            sp.write_text(json.dumps({
                "trade_date": "2026-12-09", "buy_date": "2026-12-08",
                "SELL_CODE": "301316.SZ", "SELL_STRATEGY": "s_abn12",
                "abn12_leg": "C3_A14", "hold_cap": 2,
                "SELL_PRE_CLOSE": 30.0, "SELL_ZT_PX": 36.0,
            }), encoding="utf-8")
            s_d1, _ = emitter.build_sell_params("2026-12-09", sell_plan_path=sp, snapshot=None)
            self.assertEqual(s_d1["SELL_1455_MODE"], "NONE")
            self.assertGreater(s_d1["SELL_PRE_LIMIT_TP_PX"], 0.0)

            # Day 2: trade_date=2026-12-10 -> SELL_1455_MODE="CLOSE_NOT_ZT"
            sp.write_text(json.dumps({
                "trade_date": "2026-12-10", "buy_date": "2026-12-08",
                "SELL_CODE": "301316.SZ", "SELL_STRATEGY": "s_abn12",
                "abn12_leg": "C3_A14", "hold_cap": 2,
                "SELL_PRE_CLOSE": 31.0, "SELL_ZT_PX": 37.2,
            }), encoding="utf-8")
            s_d2, _ = emitter.build_sell_params("2026-12-10", sell_plan_path=sp, snapshot=None)
            self.assertEqual(s_d2["SELL_1455_MODE"], "CLOSE_NOT_ZT")

        # Yield plan_A when held s_abn12 meets any of top 10 strategies (even with prev_ret=0.20)
        for higher_s in ("s_3to4", "s_20cm_l4_v11"):
            buy_hi = {**emitter.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm" if "20cm" in higher_s else higher_s, "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.5, "BUY_LIMIT_PX": 11.0}
            pm_hi = {"strategy": higher_s}
            _, s_plana, _, sm_plana = emitter.apply_0925_conditional_yield(
                buy_hi, dict(s_d1), pm_hi, {"strategy": "s_abn12"},
                trade_date="2026-12-09", sig_date="2026-12-08",
                held_override={"code": "301316.SZ", "strategy": "s_abn12", "buy_date": "2026-12-08", "prev_ret": 0.20, "pre_close": 30.0},
            )
            self.assertEqual(s_plana["SELL_0925_CUT_BELOW"], 9999.0)
            self.assertEqual(sm_plana["yield_action"], "YIELD_0925_UNCOND_PLAN_A")

        # 20cm holding MUST NOT yield to s_abn12
        buy_abn = {**emitter.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_5ban", "BUY_CODE": "301316.SZ", "BUY_OPEN_REF_PX": 31.0, "BUY_LIMIT_PX": 36.0}
        _, _, _, sm_20 = emitter.apply_0925_conditional_yield(
            buy_abn, emitter.default_sell_params(), {"strategy": "s_abn12"}, {"strategy": "s_20cm_l4_v11"},
            trade_date="2026-12-15", sig_date="2026-12-14",
            held_override={"code": "300418.SZ", "strategy": "s_20cm_l4_v11", "buy_date": "2026-12-14", "prev_ret": 0.05, "pre_close": 30.0},
        )
        self.assertEqual(sm_20["yield_action"], "NO_HIGHER_PRIORITY_SIGNAL")

    # (e) s_20cm_l2_inst L2_M30 + Tencent fail parquet fallback + KeepZT + 10cm ZT != 0.20
    def test_e_20cm_l2_inst_m30_and_prev_ret_10cm_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            # D0 non-ZT -> round(pre_close * 0.97, 2)
            sp = td / "sell_l2.json"
            sp.write_text(json.dumps({
                "trade_date": "2026-12-09", "SELL_CODE": "300695.SZ", "SELL_STRATEGY": "s_20cm_l2_inst",
                "SELL_PRE_CLOSE": 30.0, "SELL_ZT_PX": 36.0, "prev_ret": 0.05,
            }), encoding="utf-8")
            s_nonzt, _ = emitter.build_sell_params("2026-12-09", sell_plan_path=sp, snapshot=None)
            self.assertAlmostEqual(s_nonzt["SELL_0925_CUT_BELOW"], 29.10, places=2)

            # Tencent quote failure fallback to parquet pre_close for 300695.SZ (non-ZT / parquet pre_close)
            sp_fb = td / "sell_l2_fb.json"
            sp_fb.write_text(json.dumps({
                "trade_date": "2026-12-09", "SELL_CODE": "300695.SZ", "SELL_STRATEGY": "s_20cm_l2_inst",
                "prev_ret": 0.05,
            }), encoding="utf-8")
            with mock.patch.object(emitter, "_fetch_tencent_pre_close", return_value=0.0):
                s_fb, _ = emitter.build_sell_params("2026-12-09", sell_plan_path=sp_fb, snapshot=None)
            self.assertGreater(s_fb["SELL_PRE_CLOSE"], 0.0, "L2_M30 must fallback to parquet pre_close when Tencent fails")
            self.assertAlmostEqual(s_fb["SELL_0925_CUT_BELOW"], round(s_fb["SELL_PRE_CLOSE"] * 0.97, 2), places=2)

            # D0 ZT -> SELL_0925_CUT_BELOW == 0.0 & KeepZT holds against higher priority
            sp_zt = td / "sell_l2_zt.json"
            sp_zt.write_text(json.dumps({
                "trade_date": "2026-12-09", "SELL_CODE": "300695.SZ", "SELL_STRATEGY": "s_20cm_l2_inst",
                "SELL_PRE_CLOSE": 30.0, "SELL_ZT_PX": 36.0, "prev_ret": 0.20,
            }), encoding="utf-8")
            s_zt, _ = emitter.build_sell_params("2026-12-09", sell_plan_path=sp_zt, snapshot=None)
            self.assertEqual(s_zt["SELL_0925_CUT_BELOW"], 0.0)
            buy_34 = {**emitter.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "002651.SZ", "BUY_OPEN_REF_PX": 10.5, "BUY_LIMIT_PX": 11.0}
            b_keep, _, _, sm_keep = emitter.apply_0925_conditional_yield(
                buy_34, s_zt, {"strategy": "s_3to4"}, {"strategy": "s_20cm_l2_inst"},
                trade_date="2026-12-09", sig_date="2026-12-08",
                held_override={"code": "300695.SZ", "strategy": "s_20cm_l2_inst", "buy_date": "2026-12-08", "prev_ret": 0.20, "pre_close": 30.0},
            )
            self.assertEqual(sm_keep["yield_action"], "KEEP_ZT")
            self.assertEqual(b_keep["BUY_MODE"], "NONE")

        # 10cm ZT (000017 on 2026-12-08) MUST NOT be mapped to 0.20 by _lookup_prev_ret_safe
        pr_10 = emitter._lookup_prev_ret_safe("000017", "2026-12-09", sig_date="2026-12-08")
        self.assertIsNotNone(pr_10)
        self.assertLess(pr_10, 0.15, f"10cm ZT mis-mapped to 0.20: {pr_10}")

    # (f) portfolio_state.json positions as list + missing/stale/dateless tomorrow_sell_plan.json
    def test_f_portfolio_list_and_dateless_sell_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            fake_sim = td / "sim"
            fake_sim.mkdir(parents=True)
            (fake_sim / "portfolio_state.json").write_text(json.dumps({
                "accounts": {"a_share": {"positions": [
                    {"ticker": "300418.SZ", "strategy_id": "s_20cm_l4_v11", "buy_date": "2026-12-14", "shares": 200},
                ]}},
            }), encoding="utf-8")
            snap_p = td / "snap.json"
            snap_p.write_text(json.dumps({
                "date": "2026-12-15", "broker_online": True,
                "account": {"available": 200000.0, "balance": 210000.0},
                "positions": [{"code": "300418.SZ", "volume": 200, "can_use": 200}],
            }), encoding="utf-8")
            missing_sp = td / "missing_sell_plan.json"
            stale_sp = td / "stale_sell_plan.json"
            stale_sp.write_text(json.dumps({"trade_date": "2026-12-10", "SELL_CODE": "300418.SZ"}), encoding="utf-8")
            dateless_sp = td / "dateless_sell_plan.json"
            dateless_sp.write_text(json.dumps({"SELL_CODE": "300418.SZ", "SELL_STRATEGY": "s_20cm_l4_v11", "SELL_PRE_CLOSE": 30.0}), encoding="utf-8")

            # Dateless tomorrow_sell_plan.json MUST be rejected
            s_dl, m_dl = emitter.build_sell_params("2026-12-15", sell_plan_path=dateless_sp, snapshot=None)
            self.assertFalse(m_dl["has_sell_plan"], f"Dateless sell_plan accepted: {m_dl}")
            self.assertEqual(s_dl["SELL_CODE"], "")
            self.assertIsNone(emitter._resolve_held_ranglu_position("2026-12-15", emitter.default_sell_params(), {}, None, dateless_sp))

            # portfolio_state positions=list + missing/stale tomorrow_sell_plan -> emit_daily_signal zero crash
            fake_v22 = {"date": "2026-12-15", "sig_date": "2026-12-14", "v22_pick": "全线空仓观望", "v22_pick_obj": None, "top3_cards": []}
            with mock.patch.object(emitter, "SIM_DIR", fake_sim), \
                 mock.patch.object(emitter.v22, "run_v22_shadow", return_value=fake_v22), \
                 mock.patch.object(emitter.ffg, "evaluate_fangong_today", return_value={"triggered": False, "top3": []}), \
                 mock.patch.object(emitter, "_safe_run_dual_core", return_value=(None, "")), \
                 mock.patch.object(emitter, "_safe_run_20cm_ranglu", return_value=({"triggered": False}, "")), \
                 mock.patch.object(emitter, "_safe_run_abn12", return_value=({"triggered": False}, "")):
                for sp_case, tag_case in [(missing_sp, "missing"), (stale_sp, "stale")]:
                    out_p = td / f"out_{tag_case}.json"
                    payload, _ = emitter.emit_daily_signal(
                        strict=False, premarket=True, dry_run_emit=True,
                        out_path=out_p, sell_plan_path=sp_case, snapshot_path=snap_p,
                        generated_at_override="2026-12-15 09:25:05", trade_date_override="2026-12-15",
                    )
                    self.assertEqual(payload["trade_date"], "2026-12-15")
                    self.assertEqual(payload["buy"]["BUY_MODE"], "NONE")

    # (g) res_fg triggered with empty basket_codes falls through to 20cm / s_abn12
    def test_g_fangong_empty_basket_fallback(self) -> None:
        fg_empty = {"triggered": True, "top3": [{"code": "300085", "open_px": 0.0, "zt_px": 24.0, "pre_close": 19.5}]}
        r20 = {
            "triggered": True, "sig_date": "2026-12-14", "buy_date": "2026-12-15",
            "pick": {"code": "300418", "name": "昆仑万维", "strategy_id": "s_20cm_l4_v11", "open_px": 28.5, "zt_px": 36.0, "pre_close": 30.0, "open_ret": -0.05, "score_uni": 88.0},
        }
        b1, m1 = emitter.build_buy_params(_v22_empty(), fg_empty, premarket=False, res_20cm=r20)
        self.assertEqual(b1["BUY_STRATEGY"], "s_20cm")
        self.assertEqual(m1["strategy"], "s_20cm_l4_v11")

        rabn = {
            "triggered": True, "sig_date": "2026-12-14", "buy_date": "2026-12-15",
            "vol_gate_ge13t_ok": True, "t1_mkt_amt_t": 1.49,
            "pick": {"leg": "C3_A14", "code6": "301316", "name": "C3", "open_px": 31.0, "zt_px": 36.0, "pre_close": 30.0, "hold_cap": 2, "px_93_limit": 35.5},
        }
        b2, m2 = emitter.build_buy_params(_v22_empty(), fg_empty, premarket=False, res_20cm={"triggered": False}, res_abn12=rabn)
        self.assertEqual(b2["BUY_STRATEGY"], "s_5ban")
        self.assertEqual(m2["strategy"], "s_abn12")

    # (h) Quote freshness rejection + duli_4b fail-closed + intraday check S6 rules & suspended guard
    def test_h_quotes_duli4b_failclosed_and_intraday_s6(self) -> None:
        # 1) fast_s44_abn12_today rejects q_hhmm < "0925" and f[5] == 0 (end-to-end via _fetch_tencent_quotes_batch + _is_abn12_live_quote_fresh)
        fake_fields = ["0"] * 35
        fake_fields[1], fake_fields[2], fake_fields[3], fake_fields[4], fake_fields[5], fake_fields[30] = "测试A", "000001", "10.00", "10.00", "0.00", "20261215092600"
        fake_fields_pre = list(fake_fields)
        fake_fields_pre[2], fake_fields_pre[5], fake_fields_pre[30] = "000002", "10.20", "20261215092000"
        fake_raw = ('v_sz000001="' + "~".join(fake_fields) + '";\nv_sz000002="' + "~".join(fake_fields_pre) + '";\n').encode("gbk")
        mock_resp = mock.MagicMock()
        mock_resp.read.return_value = fake_raw
        mock_opener = mock.MagicMock()
        mock_opener.open.return_value = mock_resp
        with mock.patch.object(abn12.urllib.request, "build_opener", return_value=mock_opener):
            q_batch = abn12._fetch_tencent_quotes_batch(["000001", "000002"])
        self.assertFalse(abn12._is_abn12_live_quote_fresh(q_batch["000001"], "2026-12-14"))
        self.assertFalse(abn12._is_abn12_live_quote_fresh(q_batch["000002"], "2026-12-14"))
        self.assertTrue(abn12._is_abn12_live_quote_fresh(
            {"source": "live_tencent", "open": 10.0, "q_dt": "2026-12-15", "q_hhmm": "0925"}, "2026-12-14",
        ))

        # 2) duli_4b_tail_scanner fail-closed on missing / offline / corrupt snapshot
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            with mock.patch.object(d4b, "SNAPSHOT_JSON", td / "missing_snap.json"):
                self.assertEqual(d4b.check_account_empty(), (False, -1, 0.0))
            off_p = td / "offline.json"
            off_p.write_text(json.dumps({"broker_online": False, "positions": []}), encoding="utf-8")
            with mock.patch.object(d4b, "SNAPSHOT_JSON", off_p):
                self.assertEqual(d4b.check_account_empty(), (False, -1, 0.0))
            bad_p = td / "corrupt.json"
            bad_p.write_text("{corrupt", encoding="utf-8")
            with mock.patch.object(d4b, "SNAPSHOT_JSON", bad_p):
                self.assertEqual(d4b.check_account_empty(), (False, -1, 0.0))

        # 3) astock_intraday_check supports s_abn12, s_20cm_l2_inst, s_1to2 S1c & suspended zero false trigger
        q_l2 = {"code": "300418", "name": "昆仑", "prev_close": 30.0, "open": 28.8, "open_pct": -4.0, "now": 28.8, "high": 29.0, "low": 28.5, "zt_price": 36.0, "dt_price": 24.0, "bid1_vol": 100, "ask1_vol": 100}
        self.assertIn("L2_M30", "\n".join(ic.build_strategy_intraday_hint("s_20cm_l2_inst", q_l2, hold_day=1)))
        q_abn = {"code": "301316", "name": "晶赛", "prev_close": 30.0, "open": 30.5, "open_pct": 1.67, "now": 31.0, "high": 31.2, "low": 30.2, "zt_price": 36.0, "dt_price": 24.0, "bid1_vol": 100, "ask1_vol": 100}
        self.assertIn("s_abn12", "\n".join(ic.build_strategy_intraday_hint("s_abn12", q_abn, hold_day=1)))
        q_susp = {"code": "000001", "name": "停牌测试", "prev_close": 10.0, "open": 0.0, "open_pct": 0.0, "now": 10.0, "volume": 0.0, "zt_price": 11.0, "dt_price": 9.0, "bid1_vol": 0, "ask1_vol": 0}
        h_12_susp = "\n".join(ic.build_strategy_intraday_hint("s_1to2", q_susp, xq_cnt=1, buy_date="2026-12-11"))
        self.assertIn("停牌", h_12_susp)
        self.assertIn("跳过 M1 暗牌区校验", h_12_susp)
        self.assertNotIn("触发 M1 暗牌区豁免", h_12_susp)
        self.assertIn("停牌", "\n".join(ic.build_strategy_intraday_hint("s_20cm_l2_inst", q_susp, hold_day=1)))

    # (i) 5 volume regimes matrix + cross-year boundary 2027-01-04 + multi-day AbnCombo replay
    def test_i_volume_regimes_cross_year_and_multiday_replay(self) -> None:
        regime_cases = [
            ("2025-07-07", "<1.3T", False, False, False, False, False),
            ("2026-12-14", "[1.3T,1.7T)", True, True, False, False, True),
            ("2026-12-02", "[1.7T,2.0T)", True, True, True, False, True),
            ("2026-11-05", ">=2.0T", True, True, True, True, True),
            ("2026-08-19", ">=2.0T", False, True, True, True, True),
        ]
        for dt_s, exp_tier, exp_5b, exp_abn, exp_d20, exp_ov, exp_s1c in regime_cases:
            rg = s5.get_s5_turnover_regime(dt_s)
            self.assertEqual(rg["tier_label"], exp_tier, f"{dt_s}: {rg}")
            self.assertEqual(rg["s5ban_vol_ok"], exp_5b, f"{dt_s}: {rg}")
            self.assertEqual(rg["abn12_vol_ok"], exp_abn, f"{dt_s}: {rg}")
            self.assertEqual(rg["duli20cm_vol_ok"], exp_d20, f"{dt_s}: {rg}")
            self.assertEqual(rg["duli4b_overheat_warn"], exp_ov, f"{dt_s}: {rg}")
            self.assertEqual(rg["s1c_active"], exp_s1c, f"{dt_s}: {rg}")

        # Cross-year boundary 2027-01-04 zero crash
        sd_ny, bd_ny, has_eod = abn12._resolve_dates("2027-01-04", None)
        self.assertEqual(bd_ny, "2027-01-04")
        self.assertFalse(has_eod)
        self.assertTrue(sd_ny < "2027-01-04")
        with tempfile.TemporaryDirectory() as tmpd:
            s_ny, _ = emitter.build_sell_params("2027-01-04", sell_plan_path=Path(tmpd) / "missing.json", snapshot=None)
            self.assertEqual(s_ny["SELL_CODE"], "")

        # Multi-day AbnCombo_V3 historical parity replay
        for bd_h, exp_leg, exp_c6 in (
            ("2026-07-24", "C3_A14", "300534"),
            ("2026-09-28", "S4_Pure", "605058"),
            ("2026-10-16", "C3_A14", "002242"),
            ("2026-10-30", "C3_A14", "688071"),
            ("2026-12-08", "C3_A14", "301316"),
        ):
            r_h = abn12.scan_abn12(buy_date=bd_h)
            pk_h = r_h.get("pick") or {}
            self.assertEqual((pk_h.get("leg"), pk_h.get("code6")), (exp_leg, exp_c6), f"{bd_h}: {pk_h}")

    # (j) Concurrent ThreadPoolExecutor running run_s44_morning_pipeline never imports yfinance
    def test_j_concurrent_pipeline_zero_yfinance(self) -> None:
        cal = eng.get_sfc_calendar()
        sd = cal[-2]
        bd = cal[-1]
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            with ThreadPoolExecutor(max_workers=3) as ex:
                futs = [
                    ex.submit(pipe.build_morning_report, buy_date=bd, sig_date=sd, live=False, premarket=True, out_path=td / f"s6_pipe_test_{i}.json")
                    for i in range(2)
                ] + [
                    ex.submit(pipe._eval_tier0_narrow, sd, bd, False, True, cal),
                ]
                for f in futs:
                    res = f.result()
                    self.assertIsNotNone(res)
        self.assertNotIn("yfinance", sys.modules, "D12 VIOLATION: yfinance imported under concurrent ThreadPoolExecutor!")

    # (k1) Round 3 P0-1: fast_high_dragon LHB 3-tuple lookup non-empty
    def test_k1_high_dragon_lhb_3tuple_nonempty(self) -> None:
        import fast_high_dragon_today as fhd
        fhd_src = (SCRIPTS_DIR / "fast_high_dragon_today.py").read_text(encoding="utf-8")
        self.assertNotIn("b_by_tid[(dt_l, c6_l)]", fhd_src)
        self.assertNotIn("s_by_tid[(dt_l, c6_l)]", fhd_src)
        self.assertNotIn("b_tid[(dt_l, c6_l)]", fhd_src)
        self.assertNotIn("s_tid[(dt_l, c6_l)]", fhd_src)
        self.assertIn("b_by_tid[(dt_l, c6_l, tid_s)]", fhd_src)
        self.assertIn("b_tid[(dt_l, c6_l, tid_s)]", fhd_src)
        prew1 = fhd.evaluate_shigh_prew1_cb("2026-12-15")
        self.assertEqual(int(prew1.get("cb_streak") or 0), 0)
        self.assertFalse(bool(prew1.get("cb_paused")))
        self.assertNotIn("000536", [str(x.get("code6") or "") for x in (prew1.get("recent_signals") or [])])

    # (k2) Round 3 P0-2: fast_2to3 benign inquiry reply & normal volatility notice NOT mis-tagged as 90d tox
    def test_k2_2to3_benign_inquiry_not_tox90(self) -> None:
        import sqlite3
        import fast_2to3_today as f23
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            db_p = td / "pit_notices.db"
            con = sqlite3.connect(str(db_p))
            con.execute("CREATE TABLE notices (sec_code TEXT, pub_datetime_cst TEXT, title TEXT)")
            con.executemany(
                "INSERT INTO notices VALUES (?, ?, ?)",
                [
                    ("000991", "2026-12-10 18:00:00", "关于深圳证券交易所审核问询函的回复"),
                    ("000992", "2026-12-10 18:00:00", "股票交易异常波动暨风险提示公告"),
                    ("000993", "2026-12-10 18:00:00", "关于收到中国证监会立案告知书的公告"),
                ],
            )
            con.commit()
            con.close()
            with mock.patch.object(f23, "DB_NOTICES", str(td / "no_old.db")), \
                 mock.patch.object(f23, "DB_PIT_NOTICES", str(db_p)), \
                 mock.patch.object(f23, "REG_TOX_PQ", str(td / "no_pq.parquet")):
                tox_s, reg_s = f23._load_reg_tox_maps(["000991", "000992", "000993"], "2026-12-14", "2026-12-15")
            self.assertNotIn("000991", tox_s)
            self.assertNotIn("000991", reg_s)
            self.assertNotIn("000992", tox_s)
            self.assertIn("000993", tox_s)

    # (k3) Round 3 P0-3: S6.0 priority alignment (3to4_Ac > 4to5_S > 1to2_d)
    def test_k3_s6_priority_3to4_ac_vs_1to2_d_vs_4to5_s(self) -> None:
        p34 = [{"code": "002651", "name": "3to4Ac", "sc_base": 95, "open_pct": 0.02, "is_direct_open": False}]
        p12 = [{"c6": "000001", "name": "1to2d", "tot_v18": 320.0, "is_direct_open": True}]
        p45 = [{"code": "000005", "name": "4to5S", "score": 122.0, "open_pct": 0.03}]
        _, arb = v22._arbitrate_v22(p34, [], [], [], p12, [], p45)
        self.assertIsNotNone(arb)
        self.assertEqual(arb["strategy"], "3to4", f"3to4_Ac stolen by {arb}")

        rv_prio = {
            "sig_date": "2026-12-14",
            "v22_pick_obj": {"code": "000001", "strategy": "1to2", "score": 320},
            "top3_cards": [
                {"code": "002651", "strategy": "3to4", "score": 95, "open_px": 10.2, "zt_px": 11.0, "prev_close": 10.0, "is_conditional": True, "trigger_px": 10.65},
                {"code": "000005", "strategy": "4to5", "score": 122, "open_px": 10.3, "zt_px": 11.0, "prev_close": 10.0, "is_conditional": False},
                {"code": "000001", "strategy": "1to2", "score": 320, "open_px": 10.1, "zt_px": 11.0, "prev_close": 10.0, "is_conditional": False},
            ],
        }
        b_pr, _ = emitter.build_buy_params(rv_prio, {"triggered": False}, premarket=False)
        self.assertEqual(b_pr["BUY_STRATEGY"], "s_3to4", f"emitter let 4to5 steal 3to4_Ac slot: {b_pr}")

    # (k4) Round 3 P0-6: s_high cb_paused=True falls through to s_2to3 (no early NONE)
    def test_k4_shigh_cb_paused_falls_through_to_2to3(self) -> None:
        rv_fall = {
            "sig_date": "2026-12-14",
            "s_high_cb_state": {"cb_paused": True, "cb_reason": "preW1"},
            "v22_pick_obj": {"code": "000001", "strategy": "high", "score": 98},
            "top3_cards": [
                {"code": "000001", "strategy": "high", "score": 98, "open_px": 10.0, "zt_px": 11.0, "prev_close": 10.0, "is_conditional": False},
                {"code": "002001", "strategy": "2to3", "score": 96, "open_px": 10.2, "zt_px": 11.0, "prev_close": 10.0, "is_conditional": False},
            ],
        }
        b_f, _ = emitter.build_buy_params(rv_fall, {"triggered": False}, premarket=False)
        self.assertEqual(b_f["BUY_MODE"], "OPEN_DIRECT", f"cb_paused killed fallback s_2to3: {b_f}")
        self.assertEqual(b_f["BUY_STRATEGY"], "s_2to3")
        self.assertEqual(b_f["BUY_CODE"], "002001.SZ")

    # (k5) Round 3 P0-4: duli_4b check_account_empty volume=100/200 MUST be non-empty
    def test_k5_duli4b_100_200_shares_not_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            for vol in (100, 200):
                sp = td / f"snap_{vol}.json"
                sp.write_text(json.dumps({
                    "broker_online": True,
                    "account": {"available": 50000.0},
                    "positions": [{"code": "688001.SH", "volume": vol}],
                }), encoding="utf-8")
                with mock.patch.object(d4b, "SNAPSHOT_JSON", sp):
                    empty_ok, n_pos, avail = d4b.check_account_empty()
                self.assertFalse(empty_ok, f"volume={vol} misclassified as empty account!")
                self.assertEqual(n_pos, 1)
                self.assertAlmostEqual(avail, 50000.0)

    # (k6) Round 3 P0-5: fangong & duli_4b A1..A4 exception fail-closed
    def test_k6_fangong_and_duli4b_a1_a4_fail_closed(self) -> None:
        import fast_fangong_today as ffg
        with mock.patch.object(eng, "load_zdjk_pit", side_effect=RuntimeError("zdjk corrupt")):
            res_fg = ffg.evaluate_fangong_today(asof="2026-04-09", premarket=True)
        self.assertEqual(res_fg.get("top3") or [], [], f"fangong failed open on zdjk error: {res_fg.get('top3')}")

        import pandas as pd
        fake_pool = pd.DataFrame([{
            "date": "2026-12-14", "code6": "000001", "name": "TEST4B", "is_st": False,
            "close": 10.0, "amt_yi": 8.0, "turn_pct": 15.0, "float_mv_yi": 20.0,
            "real_free_mcap_yi": 15.0, "is_zt": True, "streak": 4,
            "zdjk_active": 0, "halt_10d": 0, "reg_letter_10d": 0,
        }])
        fake_q = {"000001": {"price": 9.8, "prev_close": 10.0, "open": 10.1, "high": 10.3, "turnover": 7.0, "turnover_rate": 35.0, "q_dt": "2026-12-15", "q_hhmm": "1455"}}
        with tempfile.TemporaryDirectory() as tmpd:
            snap_p = Path(tmpd) / "empty_snap.json"
            snap_p.write_text(json.dumps({"broker_online": True, "account": {"available": 100000.0}, "positions": []}), encoding="utf-8")
            with mock.patch.object(d4b, "load_prev_4b_pool", return_value=("2026-12-14", fake_pool)), \
                 mock.patch.object(d4b, "SNAPSHOT_JSON", snap_p), \
                 mock.patch.object(d4b, "_fetch_tencent_quotes", return_value=fake_q), \
                 mock.patch.object(d4b, "_query_duli4b_tox_90d", return_value={}), \
                 mock.patch.object(eng, "compute_abn_spaces_batch", side_effect=RuntimeError("abn corrupt")):
                res_d4b = d4b.scan_live(asof_date="2026-12-14")
        self.assertEqual(res_d4b.get("hits") or [], [], f"duli_4b failed open on A3/A4 error: {res_d4b.get('hits')}")

    # (k7) Joint-0300 P0-1: execute_trade dynamic S6.1 13-LIVE whitelist (allows s_duli_kayidong/s_duli_4b/s_5ban/s_abn12, blocks retired)
    def test_k7_execute_trade_dynamic_s6_12_whitelist(self) -> None:
        import execute_trade as et
        for sid in ("s_5ban", "s_duli_kayidong", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong",
                    "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12", "s_duli_4b"):
            self.assertIn(sid, et.CN_VALID_BUY_STRATEGY_IDS, f"LIVE strategy missing: {sid}")
        for bad in ("s_pry", "s_fund", "s_20cm_deepopen"):
            self.assertNotIn(bad, et.CN_VALID_BUY_STRATEGY_IDS, f"Retired strategy allowed: {bad}")

    # (k8) Joint-0300 P0-2 + P1-2: duli_4b stale SFC_PQ rejection + archived_morning_sell preserved for qmt_bridge_daily_ingest
    def test_k8_duli4b_stale_sfc_pq_and_archived_morning_sell_ingest(self) -> None:
        import datetime as _dt
        import qmt_bridge_daily_ingest as qing
        fake_res = {
            "base_date": "2026-12-11", "switch_state": "ON", "account_empty": True,
            "mkt_amt_t1_t": 1.49, "mkt_amt_ratio_20d": 0.91,
            "top_pick": {"code": "601579", "name": "会稽山", "now_px": 27.70, "prev_close": 29.30,
                         "now_pct": -5.46, "real_turn_pct": 48.9, "q_dt": "2026-12-15", "q_hhmm": "1455"},
        }
        class _FakeDT(_dt.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 12, 15, 14, 55, 5)
        with tempfile.TemporaryDirectory() as tmpd:
            out_p = Path(tmpd) / "daily_order_signal.json"
            with mock.patch.object(d4b.datetime, "datetime", _FakeDT), \
                 mock.patch.object(d4b, "check_account_empty", return_value=(True, 0, 200000.0)), \
                 mock.patch.object(eng, "get_sfc_calendar", return_value=["2026-12-10", "2026-12-11"]):
                ok_stale, msg_stale = d4b.emit_tail_signal(fake_res, out_p, dry_run=False, force_time=False)
            self.assertFalse(ok_stale, f"Stale SFC_PQ 2026-12-11 passed on 2026-12-15: {msg_stale}")
            self.assertIn("prev_cn_trading_day", msg_stale)
            # Valid T-1=2026-12-14 overwriting morning sell signal preserves archived_morning_sell
            out_p.write_text(json.dumps({
                "trade_date": "2026-12-15", "signal_id": "20261215_0925_morning",
                "buy": {"BUY_MODE": "NONE"},
                "sell": {"SELL_CODE": "000030.SZ", "SELL_STRATEGY": "s_1to2", "SELL_0925_CUT_BELOW": 9999.0},
                "sell_meta": {"yield_price_tier": "plan_A"},
            }, ensure_ascii=False), encoding="utf-8")
            good_res = dict(fake_res, base_date="2026-12-14")
            with mock.patch.object(d4b.datetime, "datetime", _FakeDT), \
                 mock.patch.object(d4b, "check_account_empty", return_value=(True, 0, 200000.0)), \
                 mock.patch.object(eng, "get_sfc_calendar", return_value=["2026-12-11", "2026-12-14"]), \
                 mock.patch.object(d4b, "DULI4B_ACTIVE_POS_PATH", Path(tmpd) / "pos.json"):
                ok_good, msg_good = d4b.emit_tail_signal(good_res, out_p, dry_run=False, force_time=False)
            self.assertTrue(ok_good, f"Valid tail emit failed: {msg_good}")
            with mock.patch.object(qing, "BRIDGE_DIR", Path(tmpd)):
                attr = qing._load_s4_signal_attribution("2026-12-15")
            self.assertIn("601579.SH", attr["buy_map"])
            self.assertEqual(attr["buy_map"]["601579.SH"]["strategy"], "s_duli_4b")
            self.assertIn("000030.SZ", attr["sell_map"])
            self.assertEqual(attr["sell_map"]["000030.SZ"]["strategy"], "s_1to2")
            self.assertTrue(attr["sell_map"]["000030.SZ"]["is_yield_clear"])

    # (k9) Joint-0300 P0-3: 2027-01-01 holiday calendar across s45_eod_closeout, s5_regime_engine, fast_1to2_today
    def test_k9_2027_holiday_calendar_across_core_scripts(self) -> None:
        import s45_eod_closeout as eod
        import s5_regime_engine as s5
        import fast_1to2_today as f12
        self.assertEqual(s5._next_weekday("2026-12-31"), "2027-01-04")
        res_hol = eod.run_eod_closeout(trade_date="2027-01-01", dry_run=False)
        self.assertIn("SKIP", str(res_hol.get("status", "")))
        res_dec31 = eod.run_eod_closeout(trade_date="2026-12-31", dry_run=True)
        self.assertEqual(res_dec31["next_trade_date"], "2027-01-04")
        self.assertIn("real_ssot_parity", res_dec31)
        is_mon, gap = f12._resolve_monday_and_gap({"d1_date": "2026-12-31", "next_dt": "2027-01-04"})
        self.assertTrue(is_mon and gap == 4, f"Expected (True, 4) across New Year 2027, got {(is_mon, gap)}")

    # (k10) Joint-0300 P1-1: run_s44_morning_pipeline includes duli4b_gate_ok & mkt_amt_ratio_20d in macro_switches
    def test_k10_morning_pipeline_duli4b_gate_ok_in_macro_switches(self) -> None:
        import run_s44_morning_pipeline as mp
        with tempfile.TemporaryDirectory() as tmpd:
            rep = mp.build_morning_report(
                buy_date="2026-12-15", sig_date="2026-12-14", live=False, premarket=True,
                out_path=Path(tmpd) / "morning.json",
            )
        ms = rep["macro_switches"]
        self.assertIn("duli4b_gate_ok", ms)
        self.assertIn("mkt_amt_ratio_20d", ms)
        self.assertTrue(ms["duli4b_gate_ok"], f"2026-12-14 1.49T ratio 0.914 should be duli4b_gate_ok=True: {ms}")
        txt = mp.format_pipeline_report(rep)
        self.assertIn("独立四板", txt)
        self.assertIn("ON(甜区)", txt)

    # (k11) Joint-0300 P1-3: rd_master_trading_data_sync drops retired s7_20cm_deepopen & promotes s3_4to5 blocking
    def test_k11_rd_sync_no_retired_deepopen_and_s3_4to5_blocking(self) -> None:
        src = (SCRIPTS_DIR / "rd_master_trading_data_sync.py").read_text(encoding="utf-8")
        self.assertNotIn('"s7_20cm_deepopen"', src)
        self.assertIn("--force", src)
        self.assertIn("HOLIDAY_NOOP_SKIP", src)

    # (k12) Joint-0300 Round-2 P0 catch: stale/missing retired 20cm_deepopen cache MUST NOT crash strict v22/emitter or audit_live_data_specs
    def test_k12_retired_20cm_deepopen_cache_stale_never_blocks_strict_emitter(self) -> None:
        import argparse as _ap
        import shutil as _sh
        import audit_live_data_specs as _specs
        import fast_v22_shadow_today as _v22
        spec_names = [s[0] for s in _specs.SOURCE_SPECS]
        self.assertNotIn("cache_20cm_deepopen", spec_names)
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            for item in (SIM_DIR / "data").iterdir():
                if item.name != "20cm_deepopen_premarket_cache.json":
                    (td / item.name).symlink_to(item)
            # Simulate retired 20cm_deepopen cache stuck 3 days behind!
            (td / "20cm_deepopen_premarket_cache.json").write_text(
                json.dumps({"sig_date": "2026-12-11", "buy_date": "2026-12-14", "candidates": [{"code": "300001"}]}, ensure_ascii=False),
                encoding="utf-8",
            )
            args = _ap.Namespace(premarket=True, strict=True, refresh_cache=False, mock_open="", threshold=114)
            with mock.patch.object(_v22, "DATA_DIR", str(td)):
                res = _v22.run_v22_shadow(args, return_details=True)
            self.assertNotEqual(res["date"], "2026-12-14", "Must NOT inherit stale retired c20 buy_date!")
            self.assertEqual(res["_details"]["c20"]["candidates"], [])

    # (k13) S6.1: s_duli_kayidong Tier-0 (s_5ban > s_duli_kayidong > s_3to4), Tier-2 yield, & independent_regime_guard payload
    def test_k13_s61_kayidong_tier0_yield_and_regime_guard(self) -> None:
        import independent_regime_guard as irg

        syn_dc = {
            "asof_date": "2026-12-09",
            "core1_5board": {"candidates": [{
                "code": "000158", "name": "常山北明", "mkt": "SZ", "streak": 5,
                "close": 22.36, "cap_open_55": 23.59, "actionable": True,
            }]},
            "core2_20cm_inst08": {"l6b_switch": {"on": False}, "candidates_ge_08": []},
        }
        syn_kd = {
            "triggered": True, "sig_date": "2026-12-09", "buy_date": "2026-12-10",
            "vol_gate_ok": True, "mkt_amt_t": 1.4217, "manually_paused": False,
            "pick": {
                "code6": "002268", "name": "电科网安", "streak": 5, "pw_sub": "PW_1B",
                "pre_close": 22.51, "open_px": 22.48, "zt_px": 24.76, "dt_px": 20.26,
                "open_ret": -0.0013, "t_amt_yi": 40.93, "px_95_limit": 22.70,
                "is_yizi_open": False, "is_locked_dt_open": False,
            },
        }
        syn_v22 = {
            "sig_date": "2026-12-09",
            "v22_pick": "[一梯队]三进四 002651",
            "v22_pick_obj": {"code": "002651", "strategy": "3to4", "score": 105, "tier": "3to4_S(>=102)"},
            "top3_cards": [{"code": "002651", "strategy": "3to4", "open_px": 10.60, "zt_px": 11.00, "prev_close": 10.00, "is_conditional": False}],
        }
        # 1. s_5ban beats s_duli_kayidong when both trigger
        b_5b, m_5b = emitter.build_buy_params(
            syn_v22, {"triggered": False}, premarket=False,
            res_dc=syn_dc, res_kayidong=syn_kd, mock_open={"000158": 0.02},
        )
        self.assertEqual(b_5b["BUY_STRATEGY"], "s_5ban")
        self.assertTrue(m_5b["tier0_promoted"])

        # 2. When s_5ban is skipped/empty, s_duli_kayidong beats s_3to4
        dc_empty = {"asof_date": "2026-12-09", "core1_5board": {"candidates": []}, "core2_20cm_inst08": {"l6b_switch": {"on": False}, "candidates_ge_08": []}}
        b_kd, m_kd = emitter.build_buy_params(
            syn_v22, {"triggered": False}, premarket=False,
            res_dc=dc_empty, res_kayidong=syn_kd,
        )
        self.assertEqual(b_kd["BUY_STRATEGY"], "s_duli_kayidong")
        self.assertEqual(b_kd["BUY_CODE"], "002268.SZ")
        self.assertTrue(m_kd["tier0_promoted"])
        self._assert_qmt_valid(b_kd, trade_date="2026-12-10", tag="s61_kd_vs_3to4")

        # 3. When s_duli_kayidong is gated/paused, falls back cleanly to s_3to4
        kd_paused = dict(syn_kd, manually_paused=True, pause_reason="人工测试暂停")
        b_fb, m_fb = emitter.build_buy_params(
            syn_v22, {"triggered": False}, premarket=False,
            res_dc=dc_empty, res_kayidong=kd_paused,
        )
        self.assertEqual(b_fb["BUY_STRATEGY"], "s_3to4")
        self.assertTrue(m_fb.get("tier0_kayidong_paused"))

        # 4. Tier-2 unconditional yield (s_abn12 & s_duli_4b) + 20cm conditional yield to s_duli_kayidong
        for held_s, held_c in (("s_abn12", "301316.SZ"), ("s_duli_4b", "601579.SH")):
            _, sy, _, sm = emitter.apply_0925_conditional_yield(
                dict(b_kd), emitter.default_sell_params(), dict(m_kd), {"strategy": held_s},
                trade_date="2026-12-10",
                held_override={"code": held_c, "strategy": held_s, "buy_date": "2026-12-09", "pre_close": 20.0},
            )
            self.assertEqual(sm["yield_action"], "YIELD_0925_UNCOND_PLAN_A")
            self.assertEqual(sy["SELL_0925_CUT_BELOW"], 9999.0)
            self.assertEqual(sy["SELL_1455_MODE"], "NONE")
        _, _, _, sm_20 = emitter.apply_0925_conditional_yield(
            dict(b_kd), emitter.default_sell_params(), dict(m_kd), {"strategy": "s_20cm_l4_v11"},
            trade_date="2026-12-10",
            held_override={"code": "300418.SZ", "strategy": "s_20cm_l4_v11", "buy_date": "2026-12-09", "prev_ret": 0.05, "pre_close": 30.0},
        )
        self.assertEqual(sm_20["yield_action"], "YIELD_0925_FOR_HIGHER_PRIORITY")
        b_keep, _, _, sm_keep = emitter.apply_0925_conditional_yield(
            dict(b_kd), emitter.default_sell_params(), dict(m_kd), {"strategy": "s_20cm_l4_v11"},
            trade_date="2026-12-10",
            held_override={"code": "300418.SZ", "strategy": "s_20cm_l4_v11", "buy_date": "2026-12-09", "prev_ret": 0.20, "pre_close": 30.0},
        )
        self.assertEqual(sm_keep["yield_action"], "KEEP_ZT")
        self.assertEqual(b_keep["BUY_MODE"], "NONE")

        # 5. independent_regime_guard payload attachment in emit_daily_signal (mocked 2x -6% losses -> RED_REGIME_SHIFT)
        with tempfile.TemporaryDirectory() as tmpd:
            td = Path(tmpd)
            lg_p = td / "ledger.jsonl"
            irg.record_closed_trade("s_duli_kayidong", "002086", "2026-11-10", "2026-11-12", -6.0, ledger_path=lg_p)
            irg.record_closed_trade("s_duli_kayidong", "603232", "2026-12-08", "2026-12-10", -6.0, ledger_path=lg_p)
            orig_eval = irg.evaluate_independent_regime_guard
            fake_v22 = {"date": "2026-12-15", "sig_date": "2026-12-14", "v22_pick": "空仓", "v22_pick_obj": None, "top3_cards": []}
            snap_p = td / "snap.json"
            snap_p.write_text(json.dumps({"date": "2026-12-15", "broker_online": True, "account": {"available": 200000.0, "balance": 200000.0}, "positions": []}), encoding="utf-8")
            with mock.patch.object(emitter.v22, "run_v22_shadow", return_value=fake_v22), \
                 mock.patch.object(emitter.ffg, "evaluate_fangong_today", return_value={"triggered": False, "top3": []}), \
                 mock.patch.object(emitter, "_safe_run_dual_core", return_value=(None, "")), \
                 mock.patch.object(emitter, "_safe_run_duli_kayidong", return_value=({"triggered": False, "sig_date": "2026-12-14"}, "")), \
                 mock.patch.object(emitter, "_safe_run_20cm_ranglu", return_value=({"triggered": False}, "")), \
                 mock.patch.object(emitter, "_safe_run_abn12", return_value=({"triggered": False}, "")), \
                 mock.patch.object(
                     irg, "evaluate_independent_regime_guard",
                     side_effect=lambda asof_date=None, **kw: orig_eval(
                         asof_date=asof_date,
                         portfolio_path=td / "no_pf.json",
                         ledger_path=lg_p,
                         pause_path=td / "no_pause.json",
                     ),
                 ):
                pl_rg, _ = emitter.emit_daily_signal(
                    strict=False, premarket=True, dry_run_emit=True,
                    out_path=td / "sig_rg.json", sell_plan_path=td / "no_sp.json",
                    snapshot_path=snap_p, generated_at_override="2026-12-15 09:25:05", trade_date_override="2026-12-15",
                )
            rg_pl = pl_rg.get("independent_regime_guard") or {}
            self.assertEqual(pl_rg["display_version"], "S6.2")
            self.assertEqual(pl_rg["system_version"], "V25.3")
            self.assertEqual(rg_pl.get("overall_status"), "RED_REGIME_SHIFT")
            self.assertEqual(rg_pl.get("alert_level"), "RED_REGIME_SHIFT")
            self.assertEqual((rg_pl.get("strategies") or {}).get("s_duli_kayidong", {}).get("consec_big_losses"), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
