#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_astock_live_parity.py — S6.2 zero-omission, fail-closed, backtest-SSOT & live-vs-backtest parity gate."""
from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def check_catalog_and_independence() -> list[str]:
    import astock_catalog_ctl as ctl
    import strategy_independence_guard as sig
    errs: list[str] = []
    if ctl.cmd_check() != 0:
        errs.append("astock_catalog_ctl check FAILED")
    ok, ierrs = sig.verify_registry_independence()
    if not ok:
        errs.extend([f"independence_guard: {e}" for e in ierrs])
    return errs


def check_required_and_deleted_factors() -> list[str]:
    """Static + runtime manifest assertion: zero missing required rules, zero resurrected deleted rules."""
    import fast_20cm_ranglu_today as f20
    import s44_rules_engine as eng
    errs: list[str] = []

    manifest: list[tuple[str, list[str], list[str]]] = [
        (
            "fast_high_dragon_today.py",
            ['"sweet_bonus": sweet_n', "pts_lh_heavy = -10", "pts_surf = -6", "S6.0 T9a_SAFE_5F: f_qu1 removed", "S6.0 T9a_SAFE_5F: f_kpl_theme & f_top_locked removed", "立案告知书"],
            [],
        ),
        (
            "live_3to4_v40_engine.py",
            ["TOX_TRUE_EVIL_RE", "pos20_cc", "立案告知书", "space_30d200"],
            [],
        ),
        (
            "fast_2to3_today.py",
            ["立案告知书", "apply_s5_2to3_rank1"],
            [],
        ),
        (
            "fast_1to2_today.py",
            ["立案告知书"],
            [],
        ),
        (
            "fast_4to5_today.py",
            ["立案告知书", "TOX_STRICT_RE"],
            [],
        ),
        (
            "fast_20cm_ranglu_today.py",
            ["t1_weak_open_m30_keepzt_yield", "S6.0 T9a_SAFE_5F: A_bounce removed", "S6.0 T9a_SAFE_5F: KPL_spb (-4.0) removed", "apply_s5_l4_rank1"],
            ["- (4.0 if spb else 0.0)"],
        ),
        (
            "fast_s44_abn12_today.py",
            ["C3_A14", "S4_Pure", "vol_gate_ge13t_ok", "sp30 > 18.0", "ROUND_HALF_UP"],
            ["import astock_data_layer"],
        ),
        (
            "fast_fangong_today.py",
            ["82.0", "3.25", "立案告知书", "0925"],
            [],
        ),
        (
            "dual_core_temp_radar.py",
            ['RADAR_VERSION = "V25.0"', "compute_mkt_amt_t1", "18.0"],
            ["space_30d200 <= 15.0", "sp30_2 <= 15.0"],
        ),
        (
            "duli_4b_tail_scanner.py",
            ["duli4b_gate_ok", "1.85", "1.15", "TAIL_DIRECT", "DULI4B_ACTIVE_POS_PATH", "prev_close"],
            ["import astock_data_layer"],
        ),
        (
            "build_shared_feature_store.py",
            ["TOX_STRICT_RE", "立案告知书"],
            [],
        ),
        (
            "fast_v22_shadow_today.py",
            ["apply_s5_2to3_rank1", "cb_paused"],
            [],
        ),
        (
            "v231_auto_signal_json_emitter.py",
            [
                "YIELD_0925_UNCOND_PLAN_A",
                "s6_l2_weak_open_m30_d0_non_zt",
                "TIER2_ABN_STRATEGIES",
                'DISPLAY_VERSION = "S6.2"',
                'SYSTEM_VERSION = "V25.4"',
                "s_duli_kayidong",
                "independent_regime_guard",
            ],
            [],
        ),
        (
            "fast_duli_kayidong_today.py",
            ["PreWave_1_8d", "VOL_MIN_YI = 13000.0", "VOL_MAX_YI = 22000.0", "CLOSE_FORCE", "compute_kayidong_sell_params", "independent_regime_guard"],
            ["import astock_data_layer"],
        ),
        (
            "independent_regime_guard.py",
            ["RED_REGIME_SHIFT", "BIG_LOSS_PCT = -5.0", "s_5ban", "s_duli_kayidong", "s_duli_4b", "s_duli_20cm"],
            ["import astock_data_layer"],
        ),
    ]
    module_family_map = {
        "fast_v22_shadow_today.py": [
            "fast_v22_shadow_today.py",
            "astock_mac/shadow_config.py",
            "astock_mac/shadow_evaluators.py",
            "astock_mac/shadow_cards.py",
            "astock_mac/shadow_parity.py",
        ],
        "v231_auto_signal_json_emitter.py": [
            "v231_auto_signal_json_emitter.py",
            "astock_mac/common.py",
            "astock_mac/astock2_resonance.py",
            "astock_mac/emitter_config.py",
            "astock_mac/emitter_buy.py",
            "astock_mac/emitter_sell.py",
            "astock_mac/emitter_yield.py",
            "astock_mac/emitter_output.py",
        ],
        "astock_intraday_check.py": [
            "astock_intraday_check.py",
            "astock_mac/common.py",
            "astock_mac/intraday_rules.py",
        ],
        "duli_4b_tail_scanner.py": [
            "duli_4b_tail_scanner.py",
            "astock_mac/common.py",
        ],
    }
    for fname, must_have, must_not in manifest:
        family_files = module_family_map.get(fname, [fname])
        family_txts: list[tuple[str, str]] = []
        for sub_fn in family_files:
            sub_p = SCRIPTS_DIR / sub_fn
            if not sub_p.exists():
                errs.append(f"MISSING_MODULE_FILE in {fname}: {sub_fn}")
                continue
            family_txts.append((sub_fn, sub_p.read_text(encoding="utf-8")))
        txt = "\n".join(t for _, t in family_txts)
        for tok in must_have:
            if tok not in txt:
                errs.append(f"MISSING_REQUIRED_RULE in {fname}: {tok}")
        for tok in must_not:
            if tok in txt:
                errs.append(f"FORBIDDEN_OR_RESURRECTED in {fname}: {tok}")
        # AST check for D12: zero import yfinance in any live script or its astock_mac family
        for sub_fn, sub_txt in family_txts:
            try:
                tree_m = ast.parse(sub_txt, filename=sub_fn)
            except SyntaxError as exc:
                errs.append(f"SYNTAX_ERROR in {sub_fn}: {exc}")
                continue
            for nd in ast.walk(tree_m):
                if isinstance(nd, ast.Import) and any(a.name == "yfinance" or a.name.startswith("yfinance.") for a in nd.names):
                    errs.append(f"D12_AST_YFINANCE_IMPORT in {sub_fn}:{nd.lineno}")
                elif isinstance(nd, ast.ImportFrom) and nd.module and (nd.module == "yfinance" or nd.module.startswith("yfinance.")):
                    errs.append(f"D12_AST_YFINANCE_IMPORT in {sub_fn}:{nd.lineno}")

    # Mandatory check: every active script defining a poison-pill regex MUST include '立案告知书'
    import re as _re
    retired_or_skip = {
        "fast_pry_today.py", "fast_20cm_deepopen_today.py",
        "astock_gto_mapper.py", "backfill_2016_2020_pit_data.py",
        "backfill_eastmoney_datacenter_5y.py", "publish_feishu_s5_wiki.py",
    }
    py_scan_list = sorted(SCRIPTS_DIR.glob("*.py")) + sorted((SCRIPTS_DIR / "astock_mac").glob("*.py"))
    for py_fp in py_scan_list:
        if py_fp.name in retired_or_skip or py_fp.name.startswith(("test_", "verify_")):
            continue
        src_txt = py_fp.read_text(encoding="utf-8", errors="ignore")
        has_tox_regex = bool(
            _re.search(r"(?:TOX_[A-Z0-9_]*|_STRICT_TOX_PAT)\s*=\s*re\.compile", src_txt)
            or _re.search(r"re\.compile\([^\n]*(?:立案调查|收到立案)", src_txt)
        )
        if has_tox_regex and ("立案告知书" not in src_txt):
            errs.append(f"TOX_REGEX_MISSING_LIANGZS in {py_fp.name}: poison-pill regex missing '立案告知书'")

    # Static check: fast_high_dragon_today._scan_post1028_shigh_raw_signals MUST NOT hardcode score=90.0
    fhd_path = SCRIPTS_DIR / "fast_high_dragon_today.py"
    fhd_tree = ast.parse(fhd_path.read_text(encoding="utf-8"), filename="fast_high_dragon_today.py")
    for node in ast.walk(fhd_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_scan_post1028_shigh_raw_signals":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Dict):
                    for k_n, v_n in zip(sub.keys, sub.values):
                        if isinstance(k_n, ast.Constant) and k_n.value == "score":
                            is_hc_90 = isinstance(v_n, ast.Constant) and v_n.value == 90.0
                            is_hc_90_add = (
                                isinstance(v_n, ast.BinOp)
                                and isinstance(v_n.left, ast.Constant)
                                and v_n.left.value == 90.0
                            )
                            if is_hc_90 or is_hc_90_add:
                                errs.append(
                                    f"PREW1_HARDCODED_SCORE90 in fast_high_dragon_today.py:{sub.lineno} ({node.name})"
                                )

    if f20.PARAMS_L2_INST.get("w_us_bounce") != 0.0:
        errs.append(f"L2 A_bounce not zeroed: {f20.PARAMS_L2_INST.get('w_us_bounce')}")
    if f20.PARAMS_L2_INST.get("w_us_bear") != 0.0:
        errs.append(f"L2 A_bear not zeroed: {f20.PARAMS_L2_INST.get('w_us_bear')}")
    if eng.is_wide_k1_enabled():
        errs.append("Main wide_k1 must remain retired (False) in S6.1")
    return errs


def check_ast_silent_swallows() -> tuple[list[str], list[str]]:
    """Full-AST scan across all 22 core live scripts for 'except: pass' & dangerous 'return True' fallbacks."""
    warns: list[str] = []
    crit_errs: list[str] = []
    targets = (
        "fast_high_dragon_today.py", "fast_20cm_ranglu_today.py",
        "fast_s44_abn12_today.py", "fast_2to3_today.py",
        "fast_1to2_today.py", "fast_3to4_today.py", "fast_4to5_today.py",
        "fast_duli_kayidong_today.py", "independent_regime_guard.py",
        "s5_regime_engine.py", "v231_auto_signal_json_emitter.py",
        "fast_fangong_today.py", "dual_core_temp_radar.py",
        "duli_4b_tail_scanner.py", "live_3to4_v40_engine.py",
        "build_shared_feature_store.py", "fast_v22_shadow_today.py",
        "s44_rules_engine.py", "run_s44_morning_pipeline.py",
        "astock_intraday_check.py", "theme_engine_v1_pit.py",
        "fast_shadow_4piece_today.py",
        "astock_mac/common.py", "astock_mac/astock2_resonance.py",
        "astock_mac/emitter_config.py",
        "astock_mac/emitter_buy.py", "astock_mac/emitter_sell.py",
        "astock_mac/emitter_yield.py", "astock_mac/emitter_output.py",
        "astock_mac/intraday_rules.py", "astock_mac/shadow_config.py",
        "astock_mac/shadow_cards.py", "astock_mac/shadow_evaluators.py",
        "astock_mac/shadow_parity.py",
    )

    def _walk_scope(scope_node: ast.AST, fn: str, scope_name: str) -> None:
        for child in ast.iter_child_nodes(scope_node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                _walk_scope(child, fn, child.name)
                continue
            if isinstance(child, ast.ClassDef):
                _walk_scope(child, fn, child.name)
                continue
            if isinstance(child, ast.ExceptHandler):
                if len(child.body) == 1 and isinstance(child.body[0], ast.Pass):
                    warns.append(f"{fn}:{child.lineno} ({scope_name}) has silent 'except: pass'")
                for stmt in child.body:
                    if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Constant) and stmt.value.value is True:
                        msg = f"{fn}:{child.lineno} ({scope_name}) has dangerous silent fallback 'except: return True'"
                        warns.append(msg)
                        crit_errs.append(f"DANGEROUS_SILENT_RETURN_TRUE: {msg}")
            _walk_scope(child, fn, scope_name)

    for fn in targets:
        p = SCRIPTS_DIR / fn
        if not p.exists():
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"), filename=fn)
        _walk_scope(tree, fn, "<module>")
    return warns, crit_errs


def check_live_backtest_parity_and_qmt() -> list[str]:
    import fast_s44_abn12_today as abn
    import s5_regime_engine as s5
    import v231_auto_signal_json_emitter as em
    errs: list[str] = []

    # 1. AbnCombo_V3 5-date exact leg + code6 parity
    for bd, exp_leg, exp_c6 in (
        ("2026-07-24", "C3_A14", "300534"),
        ("2026-09-28", "S4_Pure", "605058"),
        ("2026-10-16", "C3_A14", "002242"),
        ("2026-10-30", "C3_A14", "688071"),
        ("2026-12-08", "C3_A14", "301316"),
    ):
        r = abn.scan_abn12(buy_date=bd)
        pk = r.get("pick") or {}
        if pk.get("leg") != exp_leg or pk.get("code6") != exp_c6:
            errs.append(f"ABN_PARITY_DRIFT {bd}: got {pk.get('leg')}:{pk.get('code6')}, exp {exp_leg}:{exp_c6}")

    # 2. S5 NO_PROMOTE parity check
    if s5.apply_s5_2to3_rank1("000812", 95.0, "2026-12-11").get("s5_passed"):
        errs.append("S5_PARITY_DRIFT: 000812 on 2026-12-11 should be NO_PROMOTE blocked")

    # 3. Untouched Windows BigQMT native payload validation
    spec = importlib.util.spec_from_file_location("qmt_exec_chk", str(SIM_DIR / "qmt/v25_modular/dist/s4_bigqmt_autojson_executor.py"))
    qmt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qmt)
    r_c3 = abn.scan_abn12(buy_date="2026-07-24")
    buy_abn, _ = em.build_buy_params({"v22_pick_obj": None, "top3_cards": []}, {"triggered": False, "top3": []}, premarket=False, res_20cm={"triggered": False}, res_abn12=r_c3)
    s_l2 = em.default_sell_params()
    s_l2.update({"SELL_CODE": "300418.SZ", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 30.0, "SELL_ZT_PX": 36.0})
    em._apply_v232_sell_fields(s_l2, "s_20cm_l2_inst", "300418.SZ", "2026-12-15", set(), prev_ret_hint=0.05)
    ok1, c1, m1 = qmt._v25_validate_json_payload({
        "schema": "v25_daily_order_signal_v1", "trade_date": "2026-12-15",
        "generated_at_cst": "2026-12-15 09:25:05", "signal_id": "parity_1",
        "source_version": "V23.2_Full", "system_version": "V25.0", "account_id": "18890995",
        "buy": buy_abn, "sell": s_l2,
    }, "2026-12-15")
    if (not ok1) or abs(float(s_l2["SELL_0925_CUT_BELOW"]) - 29.10) > 1e-6:
        errs.append(f"QMT_PARITY_FAIL_CASE1: ok={ok1} {c1} {m1} cut={s_l2['SELL_0925_CUT_BELOW']}")

    # 3b. S6.0 s_duli_4b QMT V25.1 TAIL_DIRECT + CLOSE_1345_NOT_ZT + plan_A yield + render_s4 parity
    import duli_4b_tail_scanner as d4b
    import render_v24_param_block as r24
    mock_d4b_res = {
        "switch_state": "ON", "account_empty": True, "mkt_amt_t1_t": 1.67, "mkt_amt_ratio_20d": 1.02,
        "top_pick": {"code": "601579", "name": "会稽山", "now_px": 27.70, "prev_close": 29.30, "now_pct": -5.46, "real_turn_pct": 48.9, "q_dt": "2026-12-15", "q_hhmm": "1455"},
    }
    p_tail = d4b.build_tail_signal_payload(mock_d4b_res, trade_date="2026-12-15", gen_cst="2026-12-15 14:55:02")
    ok_t, ct, mt = qmt._v25_validate_json_payload(p_tail, "2026-12-15")
    if (not ok_t) or p_tail["buy"]["BUY_LIMIT_PX"] != 32.23:
        errs.append(f"DULI4B_TAIL_QMT_FAIL: ok={ok_t} {ct} {mt} lim={p_tail['buy'].get('BUY_LIMIT_PX')}")
    r24.render_s4_block(p_tail)
    s_d4 = em.default_sell_params()
    s_d4.update({"SELL_CODE": "601579.SH", "SELL_STRATEGY": "s_duli_4b", "SELL_PRE_CLOSE": 27.70, "SELL_ZT_PX": 30.47})
    em._apply_v232_sell_fields(s_d4, "s_duli_4b", "601579.SH", "2026-12-15", set())
    ok_h, ch, mh = qmt._v25_validate_json_payload({
        "schema": "v25_daily_order_signal_v1", "trade_date": "2026-12-15",
        "generated_at_cst": "2026-12-15 09:25:05", "signal_id": "parity_d4b_hold",
        "source_version": "V23.2_Full", "system_version": "V25.0", "account_id": "18890995",
        "buy": em.default_buy_params(), "sell": s_d4,
    }, "2026-12-15")
    if (not ok_h) or s_d4.get("SELL_1455_MODE") != "CLOSE_1345_NOT_ZT":
        errs.append(f"DULI4B_HOLD_QMT_FAIL: ok={ok_h} {ch} {mh} mode={s_d4.get('SELL_1455_MODE')}")
    b_y, s_y, _, sm_y = em.apply_0925_conditional_yield(
        buy_abn.copy(), s_d4.copy(), {"strategy": "s_abn12"}, {},
        trade_date="2026-12-15", held_override={"code": "601579.SH", "strategy": "s_duli_4b", "buy_date": "2026-12-11", "pre_close": 27.70},
    )
    if sm_y.get("yield_action") != "YIELD_0925_UNCOND_PLAN_A" or s_y.get("SELL_0925_CUT_BELOW") != 9999.0 or s_y.get("SELL_1455_MODE") != "NONE":
        errs.append(f"DULI4B_YIELD_PARITY_FAIL: action={sm_y.get('yield_action')} cut={s_y.get('SELL_0925_CUT_BELOW')} m1455={s_y.get('SELL_1455_MODE')}")
    import s44_rules_engine as _eng_chk
    m_1210 = _eng_chk.compute_mkt_amt_t1("2026-12-10")
    if not m_1210.get("duli4b_gate_ok"):
        errs.append(f"DULI4B_MACRO_PARITY_FAIL: 2026-12-10 expected duli4b_gate_ok=True, got {m_1210}")

    # 3c. S6.1 s_duli_kayidong 5-date parity + QMT V25.2 + render_s4/v24 + Tier-2 yield + regime guard
    import tempfile
    import fast_duli_kayidong_today as fkd
    import independent_regime_guard as irg

    for bd_k, exp_k in (("2026-11-10", "002086"), ("2026-12-08", "603232"), ("2026-12-10", "002268")):
        rk = fkd.scan_duli_kayidong(buy_date=bd_k)
        pk_k = (rk.get("pick") or {}).get("code6")
        if pk_k != exp_k:
            errs.append(f"KAYIDONG_PARITY_DRIFT {bd_k}: got {pk_k}, exp {exp_k}")
    for bd_rej, ban_k, pm_flag in (("2026-09-02", "600371", False), ("2026-12-15", "000721", True)):
        rk_rej = fkd.scan_duli_kayidong(buy_date=bd_rej, premarket=pm_flag)
        pm_c6s = [x.get("code6") for x in (rk_rej.get("premarket_candidates") or [])]
        if (rk_rej.get("pick") or {}).get("code6") == ban_k or (ban_k in pm_c6s):
            errs.append(f"KAYIDONG_6B_LEAK {bd_rej}: {ban_k} should be rejected (>=6B)")

    rk_1210 = fkd.scan_duli_kayidong(buy_date="2026-12-10")
    b_kd, m_kd = em.build_buy_params(
        {"sig_date": "2026-12-09", "v22_pick_obj": None, "top3_cards": []},
        {"triggered": False},
        premarket=False,
        res_kayidong=rk_1210,
    )
    if b_kd.get("BUY_MODE") != "OPEN_DIRECT" or b_kd.get("BUY_STRATEGY") != "s_duli_kayidong" or b_kd.get("BUY_CODE") != "002268.SZ":
        errs.append(f"KAYIDONG_BUY_FAIL: {b_kd}")

    # D1 sell (NONE & CLOSE_NOT_ZT + -5% cut + px_95), D2 sell (CLOSE_FORCE + px_95), D3+ defer (9999.0)
    kd_d1_u = fkd.compute_kayidong_sell_params("002268", "2026-12-10", "2026-12-11", pre_close=23.40, buy_day_sealed=False)
    kd_d1_s = fkd.compute_kayidong_sell_params("002268", "2026-12-10", "2026-12-11", pre_close=23.40, buy_day_sealed=True)
    kd_d2 = fkd.compute_kayidong_sell_params("002268", "2026-12-10", "2026-12-14")
    kd_d3 = fkd.compute_kayidong_sell_params("002268", "2026-12-10", "2026-12-15")
    if kd_d1_u["SELL_1455_MODE"] != "NONE" or abs(kd_d1_u["SELL_0925_CUT_BELOW"] - 22.23) > 1e-6 or kd_d1_u["SELL_PRE_LIMIT_TP_PX"] <= 0.0:
        errs.append(f"KAYIDONG_D1_UNSEALED_FAIL: {kd_d1_u}")
    if kd_d1_s["SELL_1455_MODE"] != "CLOSE_NOT_ZT" or abs(kd_d1_s["SELL_0925_CUT_BELOW"] - 22.23) > 1e-6 or kd_d1_s["SELL_PRE_LIMIT_TP_PX"] <= 0.0:
        errs.append(f"KAYIDONG_D1_SEALED_FAIL: {kd_d1_s}")
    if kd_d2["SELL_1455_MODE"] != "CLOSE_FORCE" or kd_d2["SELL_0925_CUT_BELOW"] != 0.0 or kd_d2["SELL_PRE_LIMIT_TP_PX"] <= 0.0:
        errs.append(f"KAYIDONG_D2_FAIL: {kd_d2}")
    if kd_d3["SELL_1455_MODE"] != "CLOSE_FORCE" or kd_d3["SELL_0925_CUT_BELOW"] != 9999.0 or kd_d3["SELL_PRE_LIMIT_TP_PX"] != 0.0:
        errs.append(f"KAYIDONG_D3_FAIL: {kd_d3}")

    s_kd_pl = em.default_sell_params()
    s_kd_pl.update({"SELL_CODE": "002268.SZ", "SELL_STRATEGY": "s_duli_kayidong", "SELL_PRE_CLOSE": 24.58, "SELL_ZT_PX": 27.04})
    em._apply_v232_sell_fields(s_kd_pl, "s_duli_kayidong", "002268.SZ", "2026-12-14", set(), buy_date="2026-12-10")
    pl_kd = {
        "schema": "v25_daily_order_signal_v1", "trade_date": "2026-12-14",
        "generated_at_cst": "2026-12-14 09:25:05", "signal_id": "parity_kayidong",
        "source_version": "S6.2", "system_version": "V25.4", "account_id": "18890995",
        "buy": b_kd, "sell": s_kd_pl,
    }
    ok_kd, c_kd, m_kd_err = qmt._v25_validate_json_payload(pl_kd, "2026-12-14")
    if (not ok_kd) or s_kd_pl.get("SELL_1455_MODE") != "CLOSE_FORCE" or s_kd_pl.get("SELL_PRE_LIMIT_TP_PX", 0.0) <= 0.0:
        errs.append(f"KAYIDONG_QMT_FAIL: ok={ok_kd} {c_kd} {m_kd_err} sell={s_kd_pl}")
    blk_s4 = r24.render_s4_block(pl_kd)
    if "s_duli_kayidong" not in blk_s4 or "CLOSE_FORCE" not in blk_s4:
        errs.append("KAYIDONG_RENDER_S4_FAIL")
    try:
        r24.render_block(pl_kd, target="v24")
        errs.append("KAYIDONG_RENDER_V24_MUST_REJECT")
    except ValueError as exc_v24:
        if "s_duli_kayidong" not in str(exc_v24):
            errs.append(f"KAYIDONG_RENDER_V24_UNEXPECTED_MSG: {exc_v24}")

    for held_st, held_c in (("s_abn12", "301316.SZ"), ("s_duli_4b", "601579.SH")):
        s_h = em.default_sell_params()
        s_h.update({"SELL_CODE": held_c, "SELL_STRATEGY": held_st, "SELL_PRE_CLOSE": 20.0})
        _, sy_kd, _, sm_kd = em.apply_0925_conditional_yield(
            dict(b_kd), s_h, dict(m_kd), {"strategy": held_st},
            trade_date="2026-12-10",
            held_override={"code": held_c, "strategy": held_st, "buy_date": "2026-12-09", "pre_close": 20.0},
        )
        if sm_kd.get("yield_action") != "YIELD_0925_UNCOND_PLAN_A" or sy_kd.get("SELL_0925_CUT_BELOW") != 9999.0:
            errs.append(f"KAYIDONG_TIER2_YIELD_FAIL({held_st}): action={sm_kd.get('yield_action')} cut={sy_kd.get('SELL_0925_CUT_BELOW')}")

    with tempfile.TemporaryDirectory() as td_irg:
        tp_irg = Path(td_irg)
        lg_irg = tp_irg / "ledger.jsonl"
        irg.record_closed_trade("s_duli_kayidong", "002086", "2026-11-10", "2026-11-12", -6.0, ledger_path=lg_irg)
        irg.record_closed_trade("s_duli_kayidong", "603232", "2026-12-08", "2026-12-10", -6.0, ledger_path=lg_irg)
        rg_res = irg.evaluate_independent_regime_guard(
            asof_date="2026-12-15",
            portfolio_path=tp_irg / "missing_pf.json",
            ledger_path=lg_irg,
            pause_path=tp_irg / "missing_pause.json",
        )
        kd_rg = (rg_res.get("strategies") or {}).get("s_duli_kayidong") or {}
        if rg_res.get("overall_status") != "RED_REGIME_SHIFT" or kd_rg.get("status") != "RED_REGIME_SHIFT":
            errs.append(f"KAYIDONG_REGIME_GUARD_FAIL: {rg_res}")

    # 4. Premarket cache alignment check (all 5 active caches == latest_sfc_dt; 20cm_deepopen retired in S5/S6)
    import s44_rules_engine as eng
    cal_sfc = eng.get_sfc_calendar()
    latest_sfc_dt = str(cal_sfc[-1])[:10] if cal_sfc else ""
    if not latest_sfc_dt:
        errs.append("MISSING_LATEST_SFC_DT: s44_rules_engine.get_sfc_calendar() returned empty")
    cache_specs = [
        ("1to2", "1to2_premarket_cache.json", "d1_date"),
        ("2to3", "2to3_premarket_cache.json", "sig_date"),
        ("3to4", "3to4_premarket_cache.json", "d3_date"),
        ("4to5", "4to5_premarket_cache.json", "sig_date"),
        ("high", "high_dragon_premarket_cache.json", "as_of_d1"),
    ]
    dts = {}
    for nm, fn, key in cache_specs:
        fp = SIM_DIR / "data" / fn
        if not fp.exists():
            errs.append(f"MISSING_CACHE: {fn}")
            continue
        obj = json.loads(fp.read_text(encoding="utf-8"))
        c_dt = str(obj.get(key) or obj.get("data_as_of_date") or "")[:10]
        dts[nm] = c_dt
        if latest_sfc_dt and c_dt != latest_sfc_dt:
            errs.append(f"CACHE_STALE_VS_SFC: {nm}={c_dt} != latest_sfc_dt={latest_sfc_dt}")
    if len(set(dts.values())) > 1:
        errs.append(f"CACHE_DATE_MISMATCH: {dts}")

    # 5. Runtime check: s_high preW1 circuit-breaker on 2026-12-15 (must not pollute with 000536 / cb_streak=0)
    import fast_high_dragon_today as fhd
    prew1_r = fhd.evaluate_shigh_prew1_cb("2026-12-15")
    if int(prew1_r.get("cb_streak") or 0) != 0 or bool(prew1_r.get("cb_paused")):
        errs.append(f"PREW1_CB_POLLUTED_20261215: {prew1_r}")
    if any(str(x.get("code6") or "") == "000536" for x in (prew1_r.get("recent_signals") or [])):
        errs.append(f"PREW1_CB_000536_LEAKED: {prew1_r.get('recent_signals')}")

    if "yfinance" in sys.modules:
        errs.append("D12_VIOLATION: yfinance imported during live parity check")
    return errs


def check_backtest_ssot_parity() -> list[str]:
    """Fail closed if active backtest SSOT is missing, stale vs catalog version, or has integrity errors."""
    import hashlib
    errs: list[str] = []
    cat = json.loads((SIM_DIR / "data/astock_strategy_catalog.json").read_text(encoding="utf-8"))
    man_p = SIM_DIR / "data/backtest_ssot/s62_ssot_manifest.json"
    pkl_p = SIM_DIR / "data/backtest_ssot/s62_5y_portfolio_ssot.pkl"
    if not man_p.exists() or not pkl_p.exists():
        return [f"MISSING_BACKTEST_SSOT: {man_p} / {pkl_p}"]
    man = json.loads(man_p.read_text(encoding="utf-8"))
    if str(man.get("version")) != str(cat.get("version")):
        errs.append(f"BACKTEST_SSOT_VERSION_DRIFT: ssot={man.get('version')} != catalog={cat.get('version')}")
    sha = hashlib.sha256(pkl_p.read_bytes()).hexdigest()
    if sha != man.get("pkl_sha256"):
        errs.append(f"BACKTEST_SSOT_SHA_MISMATCH: actual={sha[:12]} != manifest={str(man.get('pkl_sha256'))[:12]}")
    integ = man.get("integrity") or {}
    for k in ("untrig", "5ban_pre2607", "kd_pre2610", "d4b_pre2610", "abn_pre25", "date_overlaps"):
        if int(integ.get(k, 1)) != 0:
            errs.append(f"BACKTEST_SSOT_INTEGRITY_FAIL: {k}={integ.get(k)}")
    try:
        import astock_backtest_engine as abe
        import pandas as pd
        pkg = abe.load_s62_ssot(verify_sha=False)
        lg = pd.read_csv(abe.SSOT_TRADES_CSV)
        abe.validate_pool_and_ledger(pkg["v2_s62"], pkg["t2_m2_s62"], lg[lg["window"] == "M2_IS"], "2021-11-16", "2024-12-31", ssot_version=pkg["version"])
        abe.validate_pool_and_ledger(pkg["v3_s62"], pkg["t2_m3_s62"], lg[lg["window"] == "M3_OOS"], "2025-02-13", pkg["hi_dt"], ssot_version=pkg["version"])
    except Exception as exc:
        errs.append(f"BACKTEST_ENGINE_PARITY_FAIL: {exc}")
    return errs


def main() -> int:
    errs: list[str] = []
    errs.extend(check_catalog_and_independence())
    errs.extend(check_backtest_ssot_parity())
    errs.extend(check_required_and_deleted_factors())
    errs.extend(check_live_backtest_parity_and_qmt())
    swallows, crit_swallows = check_ast_silent_swallows()
    errs.extend(crit_swallows)
    print(f"[ASTOCK_S62_LIVE_PARITY] errors={len(errs)} | silent_swallow_audit_items={len(swallows)}")
    for w in swallows:
        print(f"  [AUDIT_SWALLOW] {w}")
    for e in errs:
        print(f"  [ERROR] {e}")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
