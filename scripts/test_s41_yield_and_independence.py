#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_s41_yield_and_independence.py — S6.1 / V25.2 实盘信号发射与策略规则升级全量单测 (7/7)
"""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
QMT_DIR = SIM_DIR / "qmt"
V24_PATH = QMT_DIR / "v24_modular" / "dist" / "v24_bigqmt_bundled_executor.py"
S4_EXEC_PATH = QMT_DIR / "v25_modular" / "dist" / "s4_bigqmt_autojson_executor.py"
PROD_SIGNAL_PATH = QMT_DIR / "qmt_bridge" / "daily_order_signal.json"
EXPECTED_V24_SHA256 = "e845df6d3e38d8208e28e5645e59ec9b9c78d7fd807e51b0375b33a77ca0f229"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import dual_core_temp_radar as dctr  # noqa: E402
import fast_20cm_ranglu_today as f20r  # noqa: E402
import s4_auto_signal_json_emitter as s4_emit  # noqa: E402
import strategy_independence_guard as sig  # noqa: E402
import v231_auto_signal_json_emitter as emitter  # noqa: E402


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load_s4_validator():
    src = S4_EXEC_PATH.read_text(encoding="gb18030")
    mod = types.ModuleType("s4_exec_val")
    mod.__dict__["get_trade_detail_data"] = lambda *a, **k: []
    mod.__dict__["passorder"] = lambda *a, **k: ""
    mod.__dict__["cancel"] = lambda *a, **k: None
    exec(compile(src, str(S4_EXEC_PATH), "exec"), mod.__dict__)
    return mod


def test_a_retired_s_20cm_deepopen() -> None:
    assert "s_20cm_deepopen" in emitter.RETIRED_BUY_STRATEGIES
    assert "s_20cm_deepopen" not in emitter.ACTIVE_BUY_STRATEGIES
    assert s4_emit.DISPLAY_VERSION == "S6.2"
    assert emitter.SYSTEM_VERSION == "V25.4"
    assert emitter.SCHEMA_VERSION == "v25_daily_order_signal_v1"

    # 1) Buy path: v22_pick_obj with s_20cm_deepopen or legacy "20cm" MUST NOT trigger buy
    for bad_strat in ("s_20cm_deepopen", "20cm"):
        b_ret, m_ret = emitter.build_buy_params(
            {
                "v22_pick_obj": {"code": "300287", "strategy": bad_strat, "score": 88},
                "top3_cards": [{"code": "300287", "strategy": bad_strat, "open_px": 4.44, "zt_px": 5.39, "prev_close": 4.49}],
            },
            {"triggered": False},
            premarket=False,
            res_20cm={"triggered": False, "legs": {}},
        )
        assert b_ret["BUY_MODE"] == "NONE" and b_ret["BUY_CODE"] == "", f"Retired {bad_strat} triggered buy: {b_ret}"
        assert m_ret.get("retired_buy_skipped") == "s_20cm_deepopen"

    # 2) Manual override with s_20cm_deepopen MUST be rejected
    b_ov, m_ov = emitter.build_buy_params(
        {"v22_pick_obj": None, "top3_cards": []},
        {"triggered": False},
        premarket=False,
        override_buy="300287:s_20cm_deepopen",
    )
    assert b_ov["BUY_MODE"] == "NONE" and "退役" in m_ov.get("buy_guard_note", "")

    # 3) Sell path: 300287.SZ s_20cm_deepopen MUST be cleanly stripped (NO legacy sell-tree!)
    with tempfile.TemporaryDirectory() as tmpd:
        sp = Path(tmpd) / "tsp_retired.json"
        _write_json(sp, {
            "trade_date": "2026-12-07",
            "buy_date": "2026-12-04",
            "SELL_CODE": "300287.SZ",
            "SELL_STRATEGY": "s_20cm_deepopen",
            "SELL_PRE_CLOSE": 4.50,
            "SELL_ZT_PX": 5.40,
            "SELL_PRE_LIMIT_TP_PX": 4.92,
        })
        sell_r, meta_r = emitter.build_sell_params("2026-12-07", sell_plan_path=sp, snapshot=None)
        assert sell_r["SELL_CODE"] == "" and sell_r["SELL_PRE_CLOSE"] == 0.0 and sell_r["SELL_PRE_LIMIT_TP_PX"] == 0.0, f"Retired sell leaked: {sell_r}"
        assert sell_r["SELL_STRATEGY"] != "s_20cm_deepopen"
        assert meta_r["has_sell_plan"] is False and meta_r.get("retired_sell_rejected") == "s_20cm_deepopen"
        assert meta_r["v232_sell_strategy"] == ""

    assert emitter.build_v232_buy_exit_ref({"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm_deepopen", "BUY_CODE": "300287.SZ"}, "2026-12-07") is None
    print("[PASS] Test(a): s_20cm_deepopen completely retired on both buy & sell paths (no legacy sell-tree).")


def test_b_and_c_0925_conditional_yield_and_keepzt() -> None:
    s4_val = _load_s4_validator()

    def _make_higher_prio_buy(strat: str = "s_3to4", code: str = "002651.SZ"):
        buy = emitter.default_buy_params()
        buy.update({
            "BUY_MODE": "OPEN_DIRECT",
            "BUY_STRATEGY": strat,
            "BUY_CODE": code,
            "BUY_OPEN_REF_PX": 12.10,
            "BUY_LIMIT_PX": 12.65,
        })
        pmeta = {"strategy": strat, "tier": "3to4_A(90-101)"}
        return buy, pmeta

    # Test(b): holding s_20cm_l4_v11 with prev_ret=+0.03 (<0.195) + S4 higher-priority buy -> YIELD_0925_FOR_HIGHER_PRIORITY
    buy_b, pmeta_b = _make_higher_prio_buy("s_3to4", "002651.SZ")
    sell_b = emitter.default_sell_params()
    sell_b.update({
        "SELL_PRE_LIMIT_TP_PX": 35.80,
        "SELL_0925_TP_ABOVE": 34.50,
        "SELL_1455_MODE": "CLOSE_NOT_ZT",
        "SELL_V232_20CM_ENABLED": True,
        "SELL_V232_3TO4_ENABLED": True,
        "SELL_V232_2TO3_ENABLED": True,
    })
    smeta_b = {"has_sell_plan": False, "sell_plan_note": ""}
    buy_b, sell_b, pmeta_b, smeta_b = emitter.apply_0925_conditional_yield(
        buy_b, sell_b, pmeta_b, smeta_b,
        trade_date="2026-12-08", sig_date="2026-12-07",
        held_override={"code": "301208.SZ", "strategy": "s_20cm_l4_v11", "buy_date": "2026-12-07", "prev_ret": 0.03, "pre_close": 31.50},
    )
    assert smeta_b["yield_action"] == "YIELD_0925_FOR_HIGHER_PRIORITY"
    assert smeta_b["yield_price_tier"] == "YIELD_20CM"
    assert sell_b["SELL_CODE"] == "301208.SZ"
    assert sell_b["SELL_STRATEGY"] == "s_20cm"
    assert sell_b["SELL_0925_CUT_BELOW"] == 9999.0
    assert sell_b["SELL_PRE_LIMIT_TP_PX"] == 0.0
    assert sell_b["SELL_0925_TP_ABOVE"] == 0.0
    assert sell_b["SELL_1455_MODE"] == "NONE"
    assert sell_b["SELL_V232_20CM_ENABLED"] is False
    assert sell_b["SELL_V232_3TO4_ENABLED"] is False
    assert sell_b["SELL_V232_2TO3_ENABLED"] is False
    assert buy_b["BUY_MODE"] == "OPEN_DIRECT" and buy_b["BUY_CODE"] == "002651.SZ"

    # Verify QMT Lock 5 payload validation passes on yielded payload
    payload_b = {
        "schema": emitter.SCHEMA_VERSION,
        "display_version": emitter.DISPLAY_VERSION,
        "system_version": emitter.SYSTEM_VERSION,
        "source_version": emitter.SOURCE_VERSION,
        "trade_date": "2026-12-08",
        "generated_at_cst": "2026-12-08 09:25:03",
        "signal_id": "2026-12-08_092503_002651.SZ",
        "account_id": emitter.DEFAULT_ACCOUNT_ID,
        "buy": buy_b,
        "sell": sell_b,
        "pick_meta": pmeta_b,
        "sell_meta": smeta_b,
    }
    ok_l5, code_l5, msg_l5 = s4_val._v25_validate_json_payload(payload_b, "2026-12-08")
    assert ok_l5, f"Lock 5 rejected yield payload: {code_l5} {msg_l5}"
    print("[PASS] Test(b): holding s_20cm_l4_v11 (prev_ret=+0.03) + higher-priority signal -> YIELD_0925_FOR_HIGHER_PRIORITY + Lock5 PASS.")

    # Test(c): holding s_20cm_l4_v11 with prev_ret=+0.20 (>=0.195) + S4 higher-priority buy -> KEEP_ZT (does NOT yield)
    buy_c, pmeta_c = _make_higher_prio_buy("s_3to4", "002651.SZ")
    sell_c = emitter.default_sell_params()
    sell_c.update({"SELL_CODE": "301208.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 36.80, "SELL_1455_MODE": "CLOSE_NOT_ZT"})
    smeta_c = {"has_sell_plan": True, "strategy": "s_20cm_l4_v11"}
    buy_c, sell_c, pmeta_c, smeta_c = emitter.apply_0925_conditional_yield(
        buy_c, sell_c, pmeta_c, smeta_c,
        trade_date="2026-12-08", sig_date="2026-12-07",
        held_override={"code": "301208.SZ", "strategy": "s_20cm_l4_v11", "buy_date": "2026-12-07", "prev_ret": 0.20, "pre_close": 36.80},
    )
    assert smeta_c["yield_action"] == "KEEP_ZT"
    assert sell_c["SELL_0925_CUT_BELOW"] == 0.0
    assert buy_c["BUY_MODE"] == "NONE" and pmeta_c.get("keep_zt_suppressed_buy", {}).get("BUY_STRATEGY") == "s_3to4"
    print("[PASS] Test(c): holding s_20cm_l4_v11 (prev_ret=+0.20) + higher-priority signal -> KEEP_ZT (no yield, slot preserved).")


def test_d_rd_gate_multi_strategy_independence() -> None:
    gate_script = SCRIPTS_DIR / "verify_astock_rd_gate.py"
    base_g3 = {
        "hypothesis": "测试多策略独立门禁：三条早盘子策略各自独立调参打分",
        "invalidation_rule": "连续亏损4笔停机",
        "ablation_verified": True,
        "n_trades": 90,
        "tuned_dof": 10,
        "n_over_dof": 9.0,
        "ml_blackbox_rules": 0,
        "max_threshold_cliff_pp": 0.8,
        "selection_alpha_oos_pp": 1.9,
        "truncation_drift": 0.0,
        "perturbation_pass_rate": 0.90,
        "pbo": 0.12,
    }
    d15 = {
        "oos": {"mean_pct": 4.0}, "ex3": {"mean_pct": 3.0},
        "csi300_excess": {"oos_pp": 50.0}, "stress_80bps": {"oos_pct": 3.4},
        "daily_ew": {"oos_pct": 3.2}, "slot": {"oos_pct": 4.0},
    }
    with tempfile.TemporaryDirectory() as tmpd:
        root = Path(tmpd)
        trades_csv_body = "buy_date,strategy,code6,net_ret\n" + "\n".join(
            f"2026-01-0{i+1},{'s_20cm_l4_v11' if i % 2 == 0 else 's_20cm_l2_inst'},301208,0.035"
            for i in range(6)
        ) + "\n"
        # 1) Mock multi-strategy summary WITHOUT per-strategy breakdown -> MUST FAIL
        d_bad = root / "multi_bad"
        d_bad.mkdir()
        (d_bad / "report.md").write_text("# Multi Strategy Report\n" * 6, encoding="utf-8")
        (d_bad / "trades_best.csv").write_text(trades_csv_body, encoding="utf-8")
        _write_json(d_bad / "summary.json", {
            "multi_strategy": True,
            "strategies": ["s_20cm_l4_v11", "s_20cm_l2_inst"],
            "gate_v3": base_g3,
            "d15_metrics": d15,
        })
        p_bad = subprocess.run(["/opt/homebrew/bin/python3.13", str(gate_script), str(d_bad)], capture_output=True, text=True)
        assert p_bad.returncode == 1 and "G_INDEPENDENCE" in p_bad.stdout, p_bad.stdout + p_bad.stderr

        # 2) Mock multi-strategy summary WITH per_strategy_metrics -> MUST PASS
        d_ok = root / "multi_ok"
        d_ok.mkdir()
        (d_ok / "report.md").write_text("# Multi Strategy Report\n" * 6, encoding="utf-8")
        (d_ok / "trades_best.csv").write_text(trades_csv_body, encoding="utf-8")
        _write_json(d_ok / "summary.json", {
            "multi_strategy": True,
            "strategies": ["s_20cm_l4_v11", "s_20cm_l2_inst"],
            "gate_v3": base_g3,
            "d15_metrics": d15,
            "per_strategy_metrics": {
                "s_20cm_l4_v11": {"dev_2025": {"n": 20, "mean_pct": 5.1}, "oos_2026": {"n": 18, "mean_pct": 4.8}},
                "s_20cm_l2_inst": {"dev_2025": {"n": 25, "mean_pct": 4.2}, "oos_2026": {"n": 24, "mean_pct": 3.9}},
            },
        })
        p_ok = subprocess.run(["/opt/homebrew/bin/python3.13", str(gate_script), str(d_ok)], capture_output=True, text=True)
        assert p_ok.returncode == 0 and "RESULT: PASS" in p_ok.stdout, p_ok.stdout + p_ok.stderr
    print("[PASS] Test(d): verify_astock_rd_gate.py rejects multi-strategy lump summary and passes per-strategy breakdown.")


def test_e_d12_yfinance_and_executor_untouched() -> None:
    files_to_check = [
        SCRIPTS_DIR / "fast_20cm_ranglu_today.py",
        SCRIPTS_DIR / "dual_core_temp_radar.py",
        SCRIPTS_DIR / "v231_auto_signal_json_emitter.py",
        SCRIPTS_DIR / "s4_auto_signal_json_emitter.py",
        SCRIPTS_DIR / "verify_astock_rd_gate.py",
        SCRIPTS_DIR / "strategy_independence_guard.py",
        Path(__file__).resolve(),
    ]
    for fp in files_to_check:
        src = fp.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not any(a.name == "yfinance" or a.name.startswith("yfinance.") for a in node.names), f"yfinance in {fp}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module and (node.module == "yfinance" or node.module.startswith("yfinance."))), f"yfinance in {fp}"

    v24_sha = hashlib.sha256(V24_PATH.read_bytes()).hexdigest()
    assert v24_sha == EXPECTED_V24_SHA256, f"v24_bigqmt_bundled_executor.py modified! {v24_sha}"

    gd = subprocess.run(
        ["git", "-C", str(SIM_DIR), "diff", "--", str(V24_PATH), str(PROD_SIGNAL_PATH)],
        capture_output=True, text=True,
    )
    assert gd.returncode == 0 and gd.stdout.strip() == "", f"Protected v24/live signal files modified:\n{gd.stdout}"

    # Verify tail integration: higher-priority S4 signal always beats 20cm让路, and 20cm让路 fires only on empty S4 days
    b_tail, m_tail = emitter.build_buy_params(
        {"v22_pick_obj": None, "top3_cards": []},
        {"triggered": False},
        premarket=False,
        res_20cm={
            "triggered": True,
            "sig_date": "2026-12-03",
            "buy_date": "2026-12-04",
            "halt_ge16": False,
            "legs": {"s_20cm_l4_v11": {"n_cands": 1, "n_passed": 1}, "s_20cm_l2_inst": {"n_cands": 0, "n_passed": 0}, "s_20cm_l1_lowopen": {"n_cands": 0, "n_passed": 0}},
            "pick": {
                "strategy_id": "s_20cm_l4_v11", "code": "301208", "name": "中亦科技",
                "score_uni": 91.85, "open_px": 30.66, "zt_px": 38.53, "pre_close": 32.11,
                "open_ret": -0.04516, "is_yizi_open": False, "exit_spec": f20r.EXIT_SPEC_L4_V11,
            },
        },
    )
    assert b_tail["BUY_MODE"] == "OPEN_DIRECT" and b_tail["BUY_STRATEGY"] == "s_20cm" and b_tail["BUY_CANCEL_HHMM"] == 0
    assert m_tail["strategy"] == "s_20cm_l4_v11" and m_tail["wire_buy_strategy"] == "s_20cm"

    # Verify independence guard and 3 separate parameter dicts
    ok_ind, errs_ind = sig.verify_registry_independence()
    assert ok_ind, errs_ind
    assert f20r.PARAMS_L4_V11["param_namespace"] != f20r.PARAMS_L2_INST["param_namespace"] != f20r.PARAMS_L1_LOWOPEN["param_namespace"]
    print("[PASS] Test(e/7): zero yfinance imports, git diff on v24 & daily_order_signal.json EMPTY, tail 20cm让路 & independence verified.")


def test_f_s42_4to5_priority_and_cancel_hhmm() -> None:
    expected_order = (
        "s_duli_kayidong", "s_3to4", "s_high", "s_2to3", "s_4to5", "s_1to2", "s_fangong",
        "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_abn12", "s_duli_4b",
    )
    assert emitter.ACTIVE_BUY_STRATEGIES == expected_order, emitter.ACTIVE_BUY_STRATEGIES
    reg = json.loads((SIM_DIR / "data" / "s4_strategy_registry.json").read_text(encoding="utf-8"))
    assert reg["version"] == "S6.2"
    reg_ids = [r["id"] for r in reg["strategies"]]
    assert reg_ids.index("s_3to4") < reg_ids.index("s_high") < reg_ids.index("s_2to3") < reg_ids.index("s_4to5") < reg_ids.index("s_1to2")

    # 1) When both 1to2 and 4to5 trigger (4to5 only in cand_4to5, not even in top3_cards), s_4to5 MUST win!
    b_45, m_45 = emitter.build_buy_params(
        {
            "v22_pick_obj": {"code": "002001", "strategy": "1to2", "score": 325.0, "tier": "1to2_925_Mon"},
            "top3_cards": [
                {"code": "002001", "name": "一进二A", "strategy": "1to2", "score": 325.0, "prev_close": 10.0, "open_px": 10.40, "zt_px": 11.00, "is_conditional": False},
            ],
            "cand_4to5": [
                {"code": "600814", "name": "杭州解百", "passed": True, "score": 118, "px_d4": 10.0, "open": 10.45, "open_pct": 0.045},
            ],
        },
        {"triggered": False},
        premarket=False,
    )
    assert b_45["BUY_STRATEGY"] == "s_4to5" and b_45["BUY_CODE"] == "600814.SH", b_45
    assert b_45["BUY_MODE"] == "OPEN_DIRECT" and b_45["BUY_CANCEL_HHMM"] == 0
    assert m_45["strategy"] == "s_4to5"

    # 2) Explicit BUY_CANCEL_HHMM on BREAKOUT vs OPEN_DIRECT
    for strat_code, is_cond, exp_hhmm in (
        ("s_4to5", True, 1030),
        ("s_4to5", False, 0),
        ("s_3to4", True, 1030),
        ("s_3to4", False, 0),
        ("s_1to2", True, 1130),
        ("s_1to2", False, 0),
        ("s_high", True, 1130),
        ("s_high", False, 0),
    ):
        b_c, _ = emitter.build_buy_params(
            {
                "v22_pick_obj": {"code": "002651", "strategy": strat_code, "score": 105},
                "top3_cards": [{
                    "code": "002651", "strategy": strat_code, "score": 105,
                    "prev_close": 10.0, "open_px": 10.30, "zt_px": 11.00,
                    "is_conditional": is_cond, "trigger_px": 10.65 if is_cond else 0.0,
                }],
            },
            {"triggered": False},
            premarket=False,
        )
        assert b_c["BUY_CANCEL_HHMM"] == exp_hhmm, f"{strat_code} cond={is_cond} got {b_c['BUY_CANCEL_HHMM']}"
    print("[PASS] Test(f/2): s_4to5 strictly beats s_1to2 & explicit BUY_CANCEL_HHMM stamped on all modes.")


def test_g_s42_duli5b_yizi_filter_and_l4_b1_b2() -> None:
    import pandas as pd

    # 1) 独立五板 rejects >=3 pure one-word days (000158 常山北明 on 2026-12-04) while keeping pure-turnover 5-boards (002261)
    r_1204 = dctr.run_core1_5board("2026-12-04")
    c1_1204 = r_1204["core1_5board"]
    assert "000158" not in {x["code"] for x in c1_1204["candidates"]}
    assert "000158" not in {x["code"] for x in c1_1204["holdings"]}
    rej_map = {x["code"]: x for x in c1_1204.get("rejected_candidates", [])}
    assert "000158" in rej_map and rej_map["000158"]["yizi_in_first5"] >= 3 and rej_map["000158"]["reason"] == "一字板>=3天否决", rej_map
    assert "002261" in {x["code"] for x in c1_1204["holdings"]}, c1_1204["holdings"]

    r_1202 = dctr.run_core1_5board("2026-12-02")
    assert "002261" in {x["code"] for x in r_1202["core1_5board"]["candidates"]}
    assert "000158" not in {x["code"] for x in r_1202["core1_5board"]["candidates"]}

    # 2) ZSXQ 49-stock collision blacklist loaded cleanly
    col_set = f20r._load_zsxq_collision_set()
    assert len(col_set) == 49 and "300024" in col_set

    # 3) score_l4_v11 applies B1_Soft4 & B2_Hard while score_l2_inst & score_l1_lowopen are untouched
    syn_df = pd.DataFrame([
        {
            "c6": "300111", "name": "向日葵科技", "is_zt": True, "streak": 1, "is_yizi": False,
            "amt_yi": 5.0, "listed_days": 500, "halt_10d": False, "reg_letter_10d": False,
            "zdjk_active": False, "tox_90d": False, "close": 10.0, "ret": 0.20, "ret_5d": 0.25,
            "real_free_mcap_yi": 15.0, "zt_cnt_60d": 2.0, "seal_ratio": 0.05,
            "lhb_inst_net_yi": 1.0, "mcap_pct_20cm": 0.5, "kpl_plate": "",
        },
        {
            "c6": "300222", "name": "测试园林", "is_zt": True, "streak": 1, "is_yizi": False,
            "amt_yi": 5.0, "listed_days": 500, "halt_10d": False, "reg_letter_10d": False,
            "zdjk_active": False, "tox_90d": False, "close": 10.0, "ret": 0.20, "ret_5d": 0.25,
            "real_free_mcap_yi": 15.0, "zt_cnt_60d": 2.0, "seal_ratio": 0.05,
            "lhb_inst_net_yi": 1.0, "mcap_pct_20cm": 0.5, "kpl_plate": "",
        },
        {
            "c6": "300333", "name": "前沿生物", "is_zt": True, "streak": 1, "is_yizi": False,
            "amt_yi": 5.0, "listed_days": 500, "halt_10d": False, "reg_letter_10d": False,
            "zdjk_active": False, "tox_90d": False, "close": 10.0, "ret": 0.20, "ret_5d": 0.25,
            "real_free_mcap_yi": 15.0, "zt_cnt_60d": 2.0, "seal_ratio": 0.05,
            "lhb_inst_net_yi": 1.0, "mcap_pct_20cm": 0.5, "kpl_plate": "",
        },
        {
            "c6": "300444", "name": "龙头生物", "is_zt": True, "streak": 1, "is_yizi": False,
            "amt_yi": 5.0, "listed_days": 500, "halt_10d": False, "reg_letter_10d": False,
            "zdjk_active": False, "tox_90d": False, "close": 10.0, "ret": 0.20, "ret_5d": 0.25,
            "real_free_mcap_yi": 15.0, "zt_cnt_60d": 2.0, "seal_ratio": 0.05,
            "lhb_inst_net_yi": 1.0, "mcap_pct_20cm": 0.5, "kpl_plate": "",
        },
    ])
    syn_q = {
        c: {"pre": 10.0, "open": 9.50, "raw_open": 9.50, "zt": 12.0, "is_yizi": False, "q_dt": "MOCK_LIVE"}
        for c in ("300111", "300222", "300333", "300444")
    }
    base_ctx = {
        "ok": True, "sig_date": "2026-12-03", "buy_date": "2026-12-04", "premarket": False,
        "is_monday": False, "prev_mkt20_zt": 4, "prev_mkt10_zt": 60, "halt_ge16": False,
        "mkt20_yz0925": 0, "prev_mkt_amt_yi": 15000.0, "idx_r3_sz399107": 0.0,
        "cand_df": syn_df, "q_map": syn_q, "ret3_map": {}, "amt20_map": {}, "wave250_map": {},
        "plate_stats": {}, "plate_180_cnt": {}, "cb_10_by_plate": {}, "q_ge2_map": {}, "pm_ge1_map": {},
        "stk_sol60": {}, "thm_map": {}, "us_state": {"smh_vs_ma20": 0.0, "smh_dd20": 0.0, "qqq_vs_ma20": 0.0},
        "plate_zt_cnt": {}, "plate_rk_map": {},
        "l4_b1_map": {"300111": 2, "300222": 0, "300333": 0, "300444": 0},
        "l4_full_fc_map": {"300111": 20.0, "300222": 20.0, "300333": 10.0, "300444": 25.0},
        "l4_margin_elig_map": {"300111": True, "300222": True, "300333": True, "300444": True},
    }
    ctx_b1_0 = {**base_ctx, "l4_b1_map": {"300111": 0, "300222": 0, "300333": 0, "300444": 0}}
    r_l4_b0 = {x["code"]: x for x in f20r.score_l4_v11(ctx_b1_0)["candidates"]}
    r_l4 = {x["code"]: x for x in f20r.score_l4_v11(base_ctx)["candidates"]}
    assert round(r_l4_b0["300111"]["score_uni"] - r_l4["300111"]["score_uni"], 4) == 8.0
    assert r_l4["300222"]["b2_veto"] is True and not r_l4["300222"]["passed"]
    assert r_l4["300333"]["b2_veto"] is True and not r_l4["300333"]["passed"]
    assert r_l4["300444"]["b2_veto"] is False and r_l4["300444"]["passed"]

    # L2 and L1 do NOT apply B1/B2 and return identical scores regardless of l4_b1_map/l4_full_fc_map
    l2_a = f20r.score_l2_inst(base_ctx)["candidates"]
    l2_b = f20r.score_l2_inst(ctx_b1_0)["candidates"]
    l1_a = f20r.score_l1_lowopen(base_ctx)["candidates"]
    l1_b = f20r.score_l1_lowopen(ctx_b1_0)["candidates"]
    assert l2_a == l2_b and l1_a == l1_b
    assert all("b1_250" not in x and "b2_veto" not in x for x in l2_a + l1_a)
    print("[PASS] Test(g/3&4): 独立五板 rejects 000158 (yizi>=3) keeping 002261, L4 B1_Soft4+B2_Hard verified, L2/L1 untouched.")



def test_h_s42_csi1000_overseas_gate_l4_l1_only() -> None:
    import pandas as pd
    ov_set = f20r._load_overseas_chain_set()
    assert len(ov_set) >= 100 and {"688618", "300852", "688655"}.issubset(ov_set), f"Unexpected overseas set: {len(ov_set)}"
    c1k = f20r._load_csi1000_below_ma20("2026-12-04")
    assert c1k["ok"] is True and c1k["as_of"] == "2026-12-04" and c1k["ma20"] > 0

    syn_df = pd.DataFrame([
        {
            "c6": "300852", "name": "四会富仕", "is_zt": True, "streak": 1, "is_yizi": False,
            "amt_yi": 5.0, "listed_days": 500, "halt_10d": False, "reg_letter_10d": False,
            "zdjk_active": False, "tox_90d": False, "close": 10.0, "ret": 0.20, "ret_5d": 0.25,
            "real_free_mcap_yi": 15.0, "zt_cnt_60d": 2.0, "seal_ratio": 0.05,
            "lhb_inst_net_yi": 1.2, "mcap_pct_20cm": 0.5, "kpl_plate": "",
        },
    ])
    syn_q = {"300852": {"pre": 10.0, "open": 9.50, "raw_open": 9.50, "zt": 12.0, "is_yizi": False, "q_dt": "MOCK_LIVE"}}
    base = {
        "ok": True, "sig_date": "2026-12-03", "buy_date": "2026-12-04", "premarket": False,
        "is_monday": False, "prev_mkt20_zt": 4, "prev_mkt10_zt": 60, "halt_ge16": False,
        "mkt20_yz0925": 0, "prev_mkt_amt_yi": 15000.0, "idx_r3_sz399107": 0.0,
        "cand_df": syn_df, "q_map": syn_q, "ret3_map": {}, "amt20_map": {}, "wave250_map": {},
        "plate_stats": {}, "plate_180_cnt": {}, "cb_10_by_plate": {}, "q_ge2_map": {"300852": 3}, "pm_ge1_map": {"300852": 2},
        "stk_sol60": {"300852": 2.0}, "thm_map": {}, "us_state": {"smh_vs_ma20": 0.0, "smh_dd20": 0.0, "qqq_vs_ma20": 0.0},
        "plate_zt_cnt": {}, "plate_rk_map": {}, "l4_b1_map": {"300852": 0}, "l4_full_fc_map": {"300852": 20.0},
        "overseas_chain_set": ov_set,
    }
    ctx_down = {**base, "csi1000_lt_ma20": True}
    ctx_up = {**base, "csi1000_lt_ma20": False}
    l4_d = f20r.score_l4_v11(ctx_down)["candidates"][0]
    l4_u = f20r.score_l4_v11(ctx_up)["candidates"][0]
    l1_d = f20r.score_l1_lowopen(ctx_down)["candidates"][0]
    l1_u = f20r.score_l1_lowopen(ctx_up)["candidates"][0]
    l2_d = f20r.score_l2_inst(ctx_down)["candidates"][0]
    l2_u = f20r.score_l2_inst(ctx_up)["candidates"][0]
    assert l4_d["overseas_down_veto"] is True and l4_d["passed"] is False and l4_u["overseas_down_veto"] is False
    assert l1_d["overseas_down_veto"] is True and l1_d["passed"] is False and l1_u["overseas_down_veto"] is False
    assert l2_d == l2_u and "overseas_down_veto" not in l2_d
    print(f"[PASS] Test(h): CSI1000<MA20 overseas gate blocks L4 & L1 only, L2 untouched (live 2026-12-04: close={c1k['close']}, ma20={c1k['ma20']}, below={c1k['below_ma20']}).")


def main() -> int:
    test_a_retired_s_20cm_deepopen()
    test_b_and_c_0925_conditional_yield_and_keepzt()
    test_d_rd_gate_multi_strategy_independence()
    test_e_d12_yfinance_and_executor_untouched()
    test_f_s42_4to5_priority_and_cancel_hhmm()
    test_g_s42_duli5b_yizi_filter_and_l4_b1_b2()
    test_h_s42_csi1000_overseas_gate_l4_l1_only()
    print("\n=== ALL S6.2 / V25.4 LIVE UPGRADE UNIT TESTS PASS (7/7) ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
