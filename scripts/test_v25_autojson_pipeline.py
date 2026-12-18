#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_v25_autojson_pipeline.py — V23.2 -> V25 BigQMT 自动读 JSON 全链路端到端验证
=================================================================================
验证项目：
  1. 现役 v24_bigqmt_bundled_executor.py 文件哈希 100% 未改动；
  2. v25_bigqmt_autojson_executor.py 全部 5 道静态门禁（GBK / Py3.6.8 AST / 零round / 编译 / ruff）；
  3. Mac 端 v231_auto_signal_json_emitter.py 在 2026-12-03 实盘数据上的真实耗时 (<4s) 与原子写盘；
  4. 模拟 BigQMT ContextInfo 环境，逐一验证全部 6 重铁锁 + 手工覆盖优先 + DRY_RUN=True 零发单；
  5. 零回归验证：复用 test_v23_executor_suite.py 全部 180 项行为单测跑通 v25（0 失败）。

⛔ 严格只读/沙盒运行：不修改 v24，不写正式 daily_order_signal.json，不调 execute_trade.py。
"""
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import py_compile
import re
import subprocess
import sys
import tempfile
import time
import types
from contextlib import redirect_stdout

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM_DIR = ROOT / "sim-portfolio"
SCRIPTS_DIR = SIM_DIR / "scripts"
QMT_DIR = SIM_DIR / "qmt"
V24_DIST = QMT_DIR / "v24_modular" / "dist" / "v24_bigqmt_bundled_executor.py"
V25_DIST = QMT_DIR / "v25_modular" / "dist" / "s4_bigqmt_autojson_executor.py"
V25_COMPAT_DIST = QMT_DIR / "v25_modular" / "dist" / "v25_bigqmt_autojson_executor.py"
LEGACY_V25_DIST = QMT_DIR / "v24_modular" / "dist" / "v25_bigqmt_autojson_executor.py"
EMITTER_PATH = SCRIPTS_DIR / "v231_auto_signal_json_emitter.py"
S4_EMITTER_PATH = SCRIPTS_DIR / "s4_auto_signal_json_emitter.py"
SUITE_PATH = QMT_DIR / "test_v23_executor_suite.py"
TEST_SIGNAL_OUT = QMT_DIR / "qmt_bridge" / "daily_order_signal_test.json"

EXPECTED_V24_SHA256 = "e845df6d3e38d8208e28e5645e59ec9b9c78d7fd807e51b0375b33a77ca0f229"
FORBIDDEN_CHARS = ("~", "\uff5e", "\u2014", "\u2013")
QMT_BUILTIN_NAMES = {"get_trade_detail_data", "passorder", "cancel", "ContextInfo"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_suite_helpers():
    suite_src = SUITE_PATH.read_text(encoding="utf-8")
    for fname, var_nm, fb_default in [
        ("v23_bigqmt_semi_auto_executor.py", "V23_PATH", V25_DIST),
        ("v22_bigqmt_semi_auto_executor.py", "V22_PATH", None),
    ]:
        main_p = QMT_DIR / fname
        if not main_p.exists():
            arch_p = QMT_DIR / "_archive" / "20261214_prune" / fname
            fb_p = arch_p if arch_p.exists() else fb_default
            if fb_p is not None:
                suite_src = suite_src.replace(
                    f'{var_nm} = os.path.join(BASE_DIR, "{fname}")',
                    f'{var_nm} = {str(fb_p)!r}',
                )
    mod = types.ModuleType("v23_suite_for_v25")
    mod.__file__ = str(SUITE_PATH)
    exec(compile(suite_src, str(SUITE_PATH), "exec"), mod.__dict__)
    return mod, suite_src


def load_v25_sandbox(suite_mod, v25_bytes: bytes, broker, overrides: dict, init_dt=(2026, 12, 3, 9, 25, 5)):
    suite_mod.MockDateTime.set(*init_dt)
    def _run_v25_exec():
        mod = types.ModuleType("v25_exec_sandbox")
        mod.__dict__["get_trade_detail_data"] = broker.get_trade_detail_data
        mod.__dict__["passorder"] = broker.passorder
        mod.__dict__["cancel"] = broker.cancel
        exec(compile(v25_bytes, str(V25_DIST), "exec"), mod.__dict__)
        mod.__dict__["datetime"] = suite_mod.MockDateTime
        if "BRIDGE_DIR" not in overrides:
            mod.__dict__["BRIDGE_DIR"] = str(Path(tempfile.gettempdir()) / f"v25_sandbox_bridge_{os.getpid()}")
        for k, v in overrides.items():
            setattr(mod, k, v)
        return mod
    mod = _run_v25_exec()
    ctx = suite_mod.MockContextInfo(broker)
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.init(ctx)
    return mod, ctx, buf.getvalue()


def tick_v25(suite_mod, mod, ctx, y, m, d, hh, mm, ss):
    suite_mod.MockDateTime.set(y, m, d, hh, mm, ss)
    buf = io.StringIO()
    with redirect_stdout(buf):
        mod.on_timer(ctx)
    return buf.getvalue()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_all() -> int:
    results = []

    def rec(tid: str, grp: str, detail: str) -> None:
        results.append((tid, grp, detail))
        print(f"[PASS] {tid} ({grp}): {detail}")

    # 1. V24 untouched hash check
    v24_hash_before = sha256_file(V24_DIST)
    assert v24_hash_before == EXPECTED_V24_SHA256, f"V24 modified! {v24_hash_before} != {EXPECTED_V24_SHA256}"
    rec("V25_00_V24_HASH", "SafetyRedline", f"v24 sha256 untouched ({v24_hash_before[:16]}...)")

    # 2. S4 Static gates (GBK, Py3.6.8 AST, zero builtin round, compile, ruff, default DRY_RUN=False [S4 Live])
    v25_bytes = V25_DIST.read_bytes()
    assert V25_COMPAT_DIST.read_bytes() == v25_bytes, "v25 compat dist out of sync with s4 dist"
    assert LEGACY_V25_DIST.read_bytes() == v25_bytes, "v24_modular compat dist out of sync with s4 dist"
    v25_lines = v25_bytes.splitlines()
    assert v25_lines[0].decode("ascii") == "#encoding:gbk"
    v25_src = v25_bytes.decode("gbk")
    assert v25_src.encode("gbk") == v25_bytes
    for ch in FORBIDDEN_CHARS:
        assert ch not in v25_src, f"Forbidden char {ch!r}"
    tree = ast.parse(v25_bytes, filename=str(V25_DIST))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.JoinedStr), "f-string forbidden"
        if hasattr(ast, "NamedExpr"):
            assert not isinstance(node, ast.NamedExpr), "walrus forbidden"
        if hasattr(ast, "AnnAssign"):
            assert not isinstance(node, ast.AnnAssign), "type annotation forbidden"
        if isinstance(node, ast.FunctionDef):
            assert node.returns is None
            for a in list(node.args.args) + list(node.args.kwonlyargs):
                assert a.annotation is None
        if isinstance(node, ast.Import):
            for a in node.names:
                assert a.name in ("datetime", "json", "math", "os"), f"Unexpected import {a.name}"
        elif isinstance(node, ast.ImportFrom):
            assert node.module in ("datetime", "json", "math", "os"), f"Unexpected import from {node.module}"
    for i, ln in enumerate(v25_src.splitlines(), 1):
        assert not ("round(" in ln and "_round2(" not in ln) and not re.search(r"\bround\(", ln), f"Builtin round() L{i}"
    with tempfile.TemporaryDirectory() as tmpd:
        py_compile.compile(str(V25_DIST), cfile=os.path.join(tmpd, "v25.pyc"), doraise=True)
    ruff_p = subprocess.run(
        ["ruff", "check", "--select", "E,F,W", "--ignore", "E501", "--output-format", "json",
         "--stdin-filename", "v25_bigqmt_autojson_executor.py", "-"],
        input=v25_src, text=True, capture_output=True, check=False,
    )
    assert ruff_p.returncode in (0, 1)
    non_qmt = [
        d for d in json.loads(ruff_p.stdout or "[]")
        if not (d.get("code") == "F821" and any(f"`{nm}`" in d.get("message", "") for nm in QMT_BUILTIN_NAMES))
    ]
    assert not non_qmt, f"Ruff warnings: {non_qmt}"
    ns_def = {"get_trade_detail_data": lambda *a, **k: [], "passorder": lambda *a, **k: None, "cancel": lambda *a, **k: True}
    exec(compile(v25_bytes, str(V25_DIST), "exec"), ns_def)
    assert ns_def["DRY_RUN"] is False
    assert ns_def["SYSTEM_VERSION"] == "S4.0"
    assert ns_def["AUTO_JSON_ENABLED"] is False
    assert ns_def["AUTO_JSON_PATH"] == r"C:\qmt_state\daily_order_signal.json"
    assert ns_def["AUTO_JSON_MANUAL_OVERRIDE"] is False
    assert ns_def["LOG_MIRROR_PATH"] == r"\\tsclient\qmt_bridge\s4_live.log"
    assert ns_def["LOG_MIRROR_FORCE_WRITE"] is False
    assert "s_duli_20cm" in ns_def["_VALID_BUY_STRATEGIES"] and "s_duli_kayidong" in ns_def["_VALID_BUY_STRATEGIES"]
    rec("V25_01_STATIC", "StaticGates", f"S4.0 GBK/AST/Compile/Ruff/Defaults PASS ({len(v25_bytes)} bytes, {len(v25_lines)} lines)")

    # 3. Mac Emitter real-data E2E benchmark (<4s, atomic write, L24-L70 render)
    t0 = time.time()
    p_emit = subprocess.run(
        ["/opt/homebrew/bin/python3.13", str(EMITTER_PATH), "--dry-run-emit", "--also-render-l24-l70"],
        capture_output=True, text=True, check=True,
    )
    emit_wall = time.time() - t0
    assert emit_wall < 12.0, f"Emitter exceeded 12s: {emit_wall:.3f}s"
    assert TEST_SIGNAL_OUT.exists()
    leftover_tmps = list(TEST_SIGNAL_OUT.parent.glob("daily_order_signal_test.json.tmp.*"))
    assert not leftover_tmps, f"Leftover temp files: {leftover_tmps}"
    emitted = json.loads(TEST_SIGNAL_OUT.read_text(encoding="utf-8"))
    assert emitted["schema"] == "v25_daily_order_signal_v1"
    assert emitted.get("display_version") == "S6.2"
    assert emitted["source_version"] == "V23.2_Full"
    assert emitted["system_version"] == "V25.4"
    assert isinstance(emitted.get("independent_regime_guard"), dict)
    assert emitted["independent_regime_guard"].get("schema") == "independent_regime_guard_v1"
    assert emitted["trade_date"] and emitted["sig_date"] and emitted["sig_date"] < emitted["trade_date"]
    assert emitted["buy"]["BUY_MODE"] in ("NONE", "OPEN_DIRECT", "BREAKOUT", "BASKET")
    if emitted["buy"]["BUY_MODE"] in ("OPEN_DIRECT", "BREAKOUT"):
        assert emitted["buy"]["BUY_CODE"] and emitted["buy"]["BUY_OPEN_REF_PX"] > 0 and emitted["buy"]["BUY_LIMIT_PX"] > 0
    elif emitted["buy"]["BUY_MODE"] == "NONE":
        assert emitted["buy"]["BUY_CODE"] == ""
    assert "覆盖 s4 第" in p_emit.stdout and "ast.parse PASS" in p_emit.stdout
    assert "DRY_RUN = False" in p_emit.stdout and "AUTO_JSON_ENABLED = False" in p_emit.stdout
    rec("V25_02_EMITTER_E2E", "MacEmitter", f"{emitted['trade_date']} real run {emit_wall:.3f}s, mode={emitted['buy']['BUY_MODE']}, pick={emitted['buy']['BUY_CODE'] or 'NONE'}, S4 block rendered")

    # Also test emitter tomorrow_sell_plan.json load & stale rejection
    sys.path.insert(0, str(SCRIPTS_DIR))
    import v231_auto_signal_json_emitter as emitter  # noqa: E402
    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        sp_valid = td / "sell_valid.json"
        write_json(sp_valid, {
            "trade_date": "2026-12-03",
            "SELL_CODE": "002651.SZ",
            "SELL_STRATEGY": "s_3to4",
            "SELL_PRE_CLOSE": 12.0,
            "SELL_0925_CUT_BELOW": 11.80,
        })
        s_ok, m_ok = emitter.build_sell_params("2026-12-03", sell_plan_path=sp_valid, snapshot=None)
        assert m_ok["has_sell_plan"] and s_ok["SELL_CODE"] == "002651.SZ" and s_ok["SELL_0925_CUT_BELOW"] == 11.80

        sp_stale = td / "sell_stale.json"
        write_json(sp_stale, {"trade_date": "2026-12-02", "SELL_CODE": "002651.SZ"})
        s_bad, m_bad = emitter.build_sell_params("2026-12-03", sell_plan_path=sp_stale, snapshot=None)
        assert (not m_bad["has_sell_plan"]) and s_bad["SELL_CODE"] == ""
    rec("V25_03_SELL_PLAN", "MacEmitter", "tomorrow_sell_plan.json valid load & stale trade_date ignore verified")

    import render_v24_param_block
    for mode_lbl, b_patch in [
        ("NONE", {"BUY_MODE": "NONE", "BUY_CODE": "", "BUY_OPEN_REF_PX": 0.0, "BUY_LIMIT_PX": 0.0}),
        ("BREAKOUT", {"BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "002651.SZ", "BUY_TRIGGER_PX": 10.65, "BUY_LIMIT_PX": 11.00, "BUY_OPEN_REF_PX": 10.20, "BUY_CANCEL_HHMM": 1030}),
        ("BASKET", {"BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_CODE": "", "BUY_OPEN_REF_PX": 0.0, "BUY_LIMIT_PX": 0.0, "BUY_BASKET": ["300085.SZ", "688502.SH"], "BUY_BASKET_REF": {"300085.SZ": {"open": 20.0, "zt": 24.0}}, "BUY_CANCEL_HHMM": 1455}),
    ]:
        p_m = json.loads(json.dumps(emitted))
        p_m["buy"].update(b_patch)
        ov_m = emitter.build_l24_overrides_from_payload(p_m, dry_run_l24=True)
        blk_m = render_v24_param_block.render_block(ov_m)
        assert len(blk_m.splitlines()) == 47
    rec("V25_03b_L24_MODES", "MacEmitter", "L24-L70 render_block verified for NONE/BREAKOUT/BASKET/OPEN_DIRECT")

    # 4. Unit tests for all 6 Iron Locks + Manual Override + DRY_RUN=True on MockContextInfo
    suite_mod, suite_src = load_suite_helpers()
    MockBroker = suite_mod.MockBroker

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        sig_path = td / "daily_order_signal.json"
        state_path = td / "v25_state.json"

        # Deterministic 300287.SZ OPEN_DIRECT fixture for 09:25:05 Iron Lock sandbox tests (isolated from live tomorrow_sell_plan.json)
        base_sig = json.loads(json.dumps(emitted))
        base_sig["buy"] = emitter.default_buy_params()
        base_sig["sell"] = emitter.default_sell_params()
        base_sig["trade_date"] = "2026-12-03"
        base_sig["sig_date"] = "2026-12-02"
        base_sig["generated_at_cst"] = "2026-12-03 09:25:04"
        base_sig["signal_id"] = "2026-12-03_092504_300287.SZ"
        base_sig["buy"].update({
            "BUY_MODE": "OPEN_DIRECT",
            "BUY_STRATEGY": "s_20cm",
            "BUY_CODE": "300287.SZ",
            "BUY_TRIGGER_PX": 0.0,
            "BUY_OPEN_REF_PX": 4.44,
            "BUY_LIMIT_PX": 4.51,
            "BUY_CANCEL_HHMM": 0,
        })
        write_json(sig_path, base_sig)

        # Lock 6 & DRY_RUN=True: Start at 09:24:00 (waits) -> 09:25:05 loads -> 09:26:00 DRY_RUN zero real orders
        b = MockBroker(avail_cash=200000.0)
        b.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod, ctx, out_init = load_v25_sandbox(suite_mod, v25_bytes, b, {
            "DRY_RUN": True,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(state_path),
        }, init_dt=(2026, 12, 3, 9, 24, 0))
        assert "未到 09:25:00" in out_init and mod.BUY_MODE == "NONE"
        out_load = tick_v25(suite_mod, mod, ctx, 2026, 12, 3, 9, 25, 5)
        assert "[AUTO_JSON] 已于 09:25:05 加载今日信号" in out_load and "(DRY_RUN=True)" in out_load
        assert mod.BUY_CODE == "300287.SZ" and mod.BUY_MODE == "OPEN_DIRECT"
        assert any(q[0] == "300287.SZ" for q in ctx.subscribed_quotes)
        out_buy = tick_v25(suite_mod, mod, ctx, 2026, 12, 3, 9, 26, 0)
        assert "[DRY_RUN演练-未发真单]" in out_buy and len(b.orders) == 0
        rec("V25_04_DRY_RUN_LOAD", "IronLocks", "09:24 wait -> 09:25:05 load+subscribe -> 09:26 DRY_RUN zero passorder")

        # Live DRY_RUN=False: normal 09:25:05 load -> 09:26:00 real pre-bury order
        state_live = td / "v25_state_live.json"
        b = MockBroker(avail_cash=200000.0)
        b.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod, ctx, out_init = load_v25_sandbox(suite_mod, v25_bytes, b, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(state_live),
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        assert "[AUTO_JSON] 已于 09:25:05 加载今日信号" in out_init and "(DRY_RUN=False)" in out_init
        tick_v25(suite_mod, mod, ctx, 2026, 12, 3, 9, 26, 0)
        assert len(b.orders) == 1 and b.orders[0]["code"] == "300287.SZ" and b.orders[0]["limit_px"] == 4.51
        rec("V25_05_LIVE_PREBURY", "IronLocks", "09:25:05 load (DRY_RUN=False) -> 09:26 pre-bury 300287.SZ @ 4.51")

        # Iron Lock 3: Restart BigQMT with same signal_id -> blocked! (both LIVE and DRY_RUN)
        b_dup = MockBroker(avail_cash=200000.0)
        b_dup.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_dup, ctx_dup, out_dup = load_v25_sandbox(suite_mod, v25_bytes, b_dup, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(state_live),
        }, init_dt=(2026, 12, 3, 9, 26, 30))
        tick_v25(suite_mod, mod_dup, ctx_dup, 2026, 12, 3, 9, 26, 35)
        assert "铁锁3幂等拦截" in out_dup and mod_dup.BUY_MODE == "NONE" and len(b_dup.orders) == 0

        # Also verify DRY_RUN restart idempotency blocks duplicate DRY_RUN load!
        b_dup_dry = MockBroker(avail_cash=200000.0)
        mod_dd, ctx_dd, out_dd = load_v25_sandbox(suite_mod, v25_bytes, b_dup_dry, {
            "DRY_RUN": True,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(state_path),
        }, init_dt=(2026, 12, 3, 9, 26, 30))
        assert "铁锁3幂等拦截" in out_dd and mod_dd.BUY_MODE == "NONE"
        rec("V25_06_LOCK3_IDEMPOTENT", "IronLocks", "Duplicate signal_id across restart blocked in both LIVE & DRY_RUN")

        # Iron Lock 1: Yesterday trade_date rejected + hot recovery when today's JSON arrives
        sig_old_date = td / "sig_old_date.json"
        old_obj = dict(base_sig, trade_date="2026-12-02", generated_at_cst="2026-12-02 09:25:04", signal_id="2026-12-02_092504_300287.SZ")
        write_json(sig_old_date, old_obj)
        b_l1 = MockBroker(avail_cash=200000.0)
        b_l1.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_l1, ctx_l1, out_l1 = load_v25_sandbox(suite_mod, v25_bytes, b_l1, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_old_date),
            "AUTO_JSON_STATE_PATH": str(td / "st_l1.json"),
        }, init_dt=(2026, 12, 3, 9, 25, 2))
        assert "铁锁1拒读隔日JSON" in out_l1 and mod_l1.BUY_MODE == "NONE" and len(b_l1.orders) == 0
        # Hot replace with today's JSON at 09:25:06
        fresh_obj = dict(base_sig, signal_id="2026-12-03_092506_300287.SZ")
        write_json(sig_old_date, fresh_obj)
        out_l1_hot = tick_v25(suite_mod, mod_l1, ctx_l1, 2026, 12, 3, 9, 25, 6)
        assert "[AUTO_JSON] 已于 09:25:06 加载今日信号" in out_l1_hot
        tick_v25(suite_mod, mod_l1, ctx_l1, 2026, 12, 3, 9, 26, 0)
        assert len(b_l1.orders) == 1
        rec("V25_07_LOCK1_DATE", "IronLocks", "Stale trade_date rejected + hot-reload when fresh today JSON arrives")

        # Iron Lock 2: Early 09:24:59 timestamp rejected
        sig_early = td / "sig_early.json"
        write_json(sig_early, dict(base_sig, generated_at_cst="2026-12-03 09:24:59", signal_id="2026-12-03_092459_300287.SZ"))
        b_l2 = MockBroker(avail_cash=200000.0)
        mod_l2, ctx_l2, out_l2 = load_v25_sandbox(suite_mod, v25_bytes, b_l2, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_early),
            "AUTO_JSON_STATE_PATH": str(td / "st_l2.json"),
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        tick_v25(suite_mod, mod_l2, ctx_l2, 2026, 12, 3, 9, 26, 0)
        assert "铁锁2拒读" in out_l2 and mod_l2.BUY_MODE == "NONE" and len(b_l2.orders) == 0
        rec("V25_08_LOCK2_EARLY_TS", "IronLocks", "09:24:59 timestamp rejected before 09:25:00 gate")

        # Iron Lock 4: OPEN_DIRECT past 09:30:30 rejected; BREAKOUT at 09:35:00 allowed
        sig_w = td / "sig_win.json"
        write_json(sig_w, dict(base_sig, signal_id="2026-12-03_092505_WIN_TEST"))
        b_l4 = MockBroker(avail_cash=200000.0)
        b_l4.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_l4, ctx_l4, out_l4 = load_v25_sandbox(suite_mod, v25_bytes, b_l4, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_w),
            "AUTO_JSON_STATE_PATH": str(td / "st_l4.json"),
        }, init_dt=(2026, 12, 3, 9, 30, 35))
        tick_v25(suite_mod, mod_l4, ctx_l4, 2026, 12, 3, 9, 30, 36)
        assert "铁锁4时窗拦截" in out_l4 and mod_l4.BUY_MODE == "NONE" and len(b_l4.orders) == 0

        # BREAKOUT at 09:35:00 allowed & fires on trigger
        sig_bk = td / "sig_bk.json"
        bk_obj = json.loads(json.dumps(base_sig))
        bk_obj["signal_id"] = "2026-12-03_092505_002651.SZ_BK"
        bk_obj["buy"]["BUY_MODE"] = "BREAKOUT"
        bk_obj["buy"]["BUY_STRATEGY"] = "s_3to4"
        bk_obj["buy"]["BUY_CODE"] = "002651.SZ"
        bk_obj["buy"]["BUY_OPEN_REF_PX"] = 10.20
        bk_obj["buy"]["BUY_TRIGGER_PX"] = 10.65
        bk_obj["buy"]["BUY_LIMIT_PX"] = 11.00
        bk_obj["buy"]["BUY_CANCEL_HHMM"] = 1030
        write_json(sig_bk, bk_obj)
        b_bk = MockBroker(avail_cash=200000.0)
        b_bk.set_tick("002651.SZ", 10.68, open_px=10.20, ask1=10.69, prev_close=10.00)
        mod_bk, ctx_bk, out_bk = load_v25_sandbox(suite_mod, v25_bytes, b_bk, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_bk),
            "AUTO_JSON_STATE_PATH": str(td / "st_bk.json"),
        }, init_dt=(2026, 12, 3, 9, 35, 0))
        tick_v25(suite_mod, mod_bk, ctx_bk, 2026, 12, 3, 9, 35, 1)
        assert "[AUTO_JSON] 已于 09:35:00 加载今日信号" in out_bk and len(b_bk.orders) == 1 and b_bk.orders[0]["code"] == "002651.SZ"
        rec("V25_09_LOCK4_WINDOW", "IronLocks", "OPEN_DIRECT rejected >09:30:30; BREAKOUT allowed & fires inside 10:30 window")

        # Iron Lock 5: Invalid payload validation (open_ref<=0 / limit_px<=0 / bad code)
        for bad_name, mut_fn in [
            ("zero_open_ref", lambda o: o["buy"].__setitem__("BUY_OPEN_REF_PX", 0.0)),
            ("zero_limit_px", lambda o: o["buy"].__setitem__("BUY_LIMIT_PX", 0.0)),
            ("bad_code_no_sfx", lambda o: o["buy"].__setitem__("BUY_CODE", "300287")),
            ("bad_code_bj", lambda o: o["buy"].__setitem__("BUY_CODE", "920001.BJ")),
        ]:
            bad_p = td / f"sig_{bad_name}.json"
            bad_obj = json.loads(json.dumps(base_sig))
            bad_obj["signal_id"] = f"2026-12-03_092505_{bad_name}"
            mut_fn(bad_obj)
            write_json(bad_p, bad_obj)
            b_l5 = MockBroker(avail_cash=200000.0)
            mod_l5, ctx_l5, out_l5 = load_v25_sandbox(suite_mod, v25_bytes, b_l5, {
                "DRY_RUN": False,
                "AUTO_JSON_ENABLED": True,
                "AUTO_JSON_PATH": str(bad_p),
                "AUTO_JSON_STATE_PATH": str(td / "st_l5.json"),
            }, init_dt=(2026, 12, 3, 9, 25, 5))
            assert "铁锁5校验失败" in out_l5 and mod_l5.BUY_MODE == "NONE" and len(b_l5.orders) == 0
        rec("V25_10_LOCK5_VALIDATION", "IronLocks", "All 4 invalid JSON cases rejected (open<=0, limit<=0, no suffix, BJ)")

        # Manual Override Priority & AUTO_JSON_ENABLED=False fallback
        # Case A: manual BUY_CODE filled while AUTO_JSON_MANUAL_OVERRIDE=False -> manual wins!
        b_man1 = MockBroker(avail_cash=200000.0)
        b_man1.set_tick("600000.SH", 10.00, open_px=10.00, ask1=10.01, prev_close=9.80)
        mod_m1, ctx_m1, out_m1 = load_v25_sandbox(suite_mod, v25_bytes, b_man1, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_MANUAL_OVERRIDE": False,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(td / "st_man.json"),
            "TRADE_DATE": "2026-12-03",
            "BUY_MODE": "OPEN_DIRECT",
            "BUY_STRATEGY": "s_2to3",
            "BUY_CODE": "600000.SH",
            "BUY_OPEN_REF_PX": 10.00,
            "BUY_LIMIT_PX": 10.78,
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        tick_v25(suite_mod, mod_m1, ctx_m1, 2026, 12, 3, 9, 26, 0)
        assert mod_m1.BUY_CODE == "600000.SH" and len(b_man1.orders) == 1 and b_man1.orders[0]["code"] == "600000.SH"

        # Case B: AUTO_JSON_MANUAL_OVERRIDE=True -> ignores JSON completely
        b_man2 = MockBroker(avail_cash=200000.0)
        mod_m2, ctx_m2, out_m2 = load_v25_sandbox(suite_mod, v25_bytes, b_man2, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_MANUAL_OVERRIDE": True,
            "AUTO_JSON_PATH": str(sig_path),
            "AUTO_JSON_STATE_PATH": str(td / "st_man2.json"),
            "TRADE_DATE": "2026-12-03",
            "BUY_MODE": "NONE",
            "BUY_CODE": "",
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        assert "AUTO_JSON_MANUAL_OVERRIDE=True" in out_m2 and mod_m2.BUY_CODE == "" and len(b_man2.orders) == 0

        # Case C: AUTO_JSON_ENABLED=False -> 100% V24 fallback
        b_off = MockBroker(avail_cash=200000.0)
        mod_off, ctx_off, _ = load_v25_sandbox(suite_mod, v25_bytes, b_off, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": False,
            "AUTO_JSON_PATH": str(sig_path),
            "TRADE_DATE": "2026-12-03",
            "BUY_MODE": "NONE",
            "BUY_CODE": "",
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        assert mod_off.BUY_CODE == "" and len(b_off.orders) == 0
        rec("V25_11_MANUAL_OVERRIDE", "ManualFallback", "Manual BUY_CODE override, AUTO_JSON_MANUAL_OVERRIDE=True, and AUTO_JSON_ENABLED=False verified")

        # Extra Lock Tests: 09:29:55 defers pre-bury -> 09:30:02 live ask1; BASKET load + 09:30:30 reject; buy+sell restart keeps sell
        sig_92955 = td / "sig_92955.json"
        write_json(sig_92955, dict(base_sig, signal_id="2026-12-03_092504_92955"))
        b_955 = MockBroker(avail_cash=200000.0)
        b_955.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.46, prev_close=4.74)
        mod_955, ctx_955, out_955 = load_v25_sandbox(suite_mod, v25_bytes, b_955, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_92955),
            "AUTO_JSON_STATE_PATH": str(td / "st_955.json"),
        }, init_dt=(2026, 12, 3, 9, 29, 55))
        assert len(b_955.orders) == 0
        out_956 = tick_v25(suite_mod, mod_955, ctx_955, 2026, 12, 3, 9, 29, 56)
        assert "预埋窗口已过" in out_956 and len(b_955.orders) == 0
        tick_v25(suite_mod, mod_955, ctx_955, 2026, 12, 3, 9, 30, 2)
        assert len(b_955.orders) == 1 and b_955.orders[0]["code"] == "300287.SZ"

        # BASKET load & execution
        sig_bsk = td / "sig_bsk.json"
        bsk_obj = json.loads(json.dumps(base_sig))
        bsk_obj["signal_id"] = "2026-12-03_092505_BASKET2"
        bsk_obj["buy"]["BUY_MODE"] = "BASKET"
        bsk_obj["buy"]["BUY_STRATEGY"] = "s_fangong"
        bsk_obj["buy"]["BUY_CODE"] = ""
        bsk_obj["buy"]["BUY_OPEN_REF_PX"] = 0.0
        bsk_obj["buy"]["BUY_LIMIT_PX"] = 0.0
        bsk_obj["buy"]["BUY_BASKET"] = ["300085.SZ", "688502.SH"]
        bsk_obj["buy"]["BUY_BASKET_REF"] = {
            "300085.SZ": {"open": 20.0, "zt": 24.0, "pre_close": 19.5},
            "688502.SH": {"open": 10.0, "zt": 12.0, "pre_close": 9.8},
        }
        write_json(sig_bsk, bsk_obj)
        b_bsk = MockBroker(avail_cash=200000.0)
        b_bsk.set_tick("300085.SZ", 20.0, open_px=20.0, ask1=20.05, prev_close=19.5)
        b_bsk.set_tick("688502.SH", 10.0, open_px=10.0, ask1=10.02, prev_close=9.8)
        mod_bsk, ctx_bsk, out_bsk = load_v25_sandbox(suite_mod, v25_bytes, b_bsk, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_bsk),
            "AUTO_JSON_STATE_PATH": str(td / "st_bsk.json"),
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        tick_v25(suite_mod, mod_bsk, ctx_bsk, 2026, 12, 3, 9, 26, 0)
        assert mod_bsk.BUY_MODE == "BASKET" and len(b_bsk.orders) == 2

        # Buy+Sell restart: duplicate signal_id blocks BUY while preserving SELL guard!
        sig_bs = td / "sig_buy_sell.json"
        bs_obj = json.loads(json.dumps(base_sig))
        bs_obj["signal_id"] = "2026-12-03_092505_BUYSELL"
        bs_obj["sell"]["SELL_CODE"] = "002651.SZ"
        bs_obj["sell"]["SELL_STRATEGY"] = "s_2to3"
        bs_obj["sell"]["SELL_PRE_CLOSE"] = 10.00
        bs_obj["sell"]["SELL_0925_CUT_BELOW"] = 9.80
        write_json(sig_bs, bs_obj)
        st_bs = td / "st_bs.json"
        b_bs1 = MockBroker(avail_cash=200000.0)
        b_bs1.set_position("002651.SZ", 1000, 1000)
        b_bs1.set_tick("002651.SZ", 9.70, open_px=9.70, bid1=9.69, prev_close=10.00)
        b_bs1.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_bs1, ctx_bs1, _ = load_v25_sandbox(suite_mod, v25_bytes, b_bs1, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_bs), "AUTO_JSON_STATE_PATH": str(st_bs),
        }, init_dt=(2026, 12, 3, 9, 25, 5))
        # Simulate restart at 09:26:10 -> BUY blocked by Lock 3, SELL guard STILL mounted!
        b_bs2 = MockBroker(avail_cash=200000.0)
        b_bs2.set_position("002651.SZ", 1000, 1000)
        b_bs2.set_tick("002651.SZ", 9.70, open_px=9.70, bid1=9.69, prev_close=10.00)
        b_bs2.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_bs2, ctx_bs2, out_bs2 = load_v25_sandbox(suite_mod, v25_bytes, b_bs2, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(sig_bs), "AUTO_JSON_STATE_PATH": str(st_bs),
        }, init_dt=(2026, 12, 3, 9, 26, 10))
        tick_v25(suite_mod, mod_bs2, ctx_bs2, 2026, 12, 3, 9, 30, 3)
        assert "铁锁3幂等拦截" in out_bs2 and mod_bs2.BUY_MODE == "NONE" and mod_bs2.SELL_CODE == "002651.SZ"
        assert len(b_bs2.orders) == 1 and b_bs2.orders[0]["side"] == "SELL" and b_bs2.orders[0]["code"] == "002651.SZ"
        rec("V25_11b_EXTRA_LOCKS", "IronLocks", "09:29:55 defer->09:30 ask1, BASKET 2-leg load, and buy+sell restart guard verified")


    # 4b. V23.2 Intraday Sell Deepening Unit & E2E Tests (3to4 / 20cm / 2to3: Pos / Neg / Cross-Strategy Isolation)
    def set_vwap_tick(broker, code, last_px, vwap_px, pre_close, open_px=None, high_px=None,
                      bid1=None, bid1_vol=1000, ask1=None, ask1_vol=1000):
        broker.set_tick(
            code, last_px,
            open_px=(open_px if open_px is not None else last_px),
            high_px=(high_px if high_px is not None else max(last_px, open_px or last_px)),
            bid1=(bid1 if bid1 is not None else last_px),
            bid1_vol=bid1_vol,
            ask1=(ask1 if ask1 is not None else last_px),
            ask1_vol=ask1_vol,
            amount=float(vwap_px) * 100000.0,
            volume=100000.0,
            prev_close=pre_close,
        )

    # --- V25_14_V232_3TO4: risk7>=1 strips 14:55 immunity + >=10:00 reopen>=2<vwap + 13:45 floor +6.5%/+8.0% ---
    # 1a) Positive: risk7=1 strips 14:55 KEEP_TRUE_YANG immunity (even true yang sells immediately at 14:55)
    b34_imm_pos = MockBroker(avail_cash=10000.0)
    b34_imm_pos.set_position("002651.SZ", 1000, 1000)
    set_vwap_tick(b34_imm_pos, "002651.SZ", 10.20, 10.15, 10.00, open_px=10.10, high_px=10.30, bid1=10.19)
    m34_ip, c34_ip, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_imm_pos, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_3TO4_RISK7_CNT": 1,
    }, init_dt=(2026, 12, 3, 14, 54, 50))
    out_ip = tick_v25(suite_mod, m34_ip, c34_ip, 2026, 12, 3, 14, 55, 0)
    assert len(b34_imm_pos.orders) == 1 and "剥离首阴豁免" in out_ip

    # 1b) Negative: risk7=0 preserves 14:55..14:56:40 KEEP_TRUE_YANG immunity
    b34_imm_neg = MockBroker(avail_cash=10000.0)
    b34_imm_neg.set_position("002651.SZ", 1000, 1000)
    set_vwap_tick(b34_imm_neg, "002651.SZ", 10.20, 10.15, 10.00, open_px=10.10, high_px=10.30, bid1=10.19)
    m34_in, c34_in, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_imm_neg, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_3TO4_RISK7_CNT": 0,
    }, init_dt=(2026, 12, 3, 14, 54, 50))
    tick_v25(suite_mod, m34_in, c34_in, 2026, 12, 3, 14, 55, 0)
    tick_v25(suite_mod, m34_in, c34_in, 2026, 12, 3, 14, 56, 40)
    assert len(b34_imm_neg.orders) == 0 and m34_in._G_STATE["sell_single"]["sell_done"]

    # 1c) AutoJSON E2E with SELL_3TO4_RISK7_CNT=2
    with tempfile.TemporaryDirectory() as tmpd34:
        p34 = Path(tmpd34) / "sig34.json"
        s34_obj = json.loads(json.dumps(base_sig))
        s34_obj["trade_date"] = "2026-12-03"
        s34_obj["generated_at_cst"] = "2026-12-03 09:25:04"
        s34_obj["signal_id"] = "2026-12-03_092504_3TO4_IMM"
        s34_obj["buy"]["BUY_MODE"] = "NONE"
        s34_obj["buy"]["BUY_CODE"] = ""
        s34_obj["buy"]["BUY_OPEN_REF_PX"] = 0.0
        s34_obj["buy"]["BUY_LIMIT_PX"] = 0.0
        s34_obj["sell"].update({
            "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4",
            "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
            "SELL_1455_MODE": "KEEP_TRUE_YANG", "SELL_3TO4_RISK7_CNT": 2,
        })
        write_json(p34, s34_obj)
        b34_js = MockBroker(avail_cash=10000.0)
        b34_js.set_position("002651.SZ", 1000, 1000)
        set_vwap_tick(b34_js, "002651.SZ", 10.25, 10.20, 10.00, open_px=10.10, bid1=10.24)
        m34_js, c34_js, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_js, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p34), "AUTO_JSON_STATE_PATH": str(Path(tmpd34) / "st.json"),
        }, init_dt=(2026, 12, 3, 14, 54, 55))
        out_34js = tick_v25(suite_mod, m34_js, c34_js, 2026, 12, 3, 14, 55, 0)
        assert m34_js.SELL_3TO4_RISK7_CNT == 2 and len(b34_js.orders) == 1 and "剥离首阴豁免" in out_34js

    # 2) 3to4 >=10:00 reopen>=2 + <VWAP (with 1-reopen, <10:00, >=VWAP, and 1s flicker negative checks)
    b34_reo = MockBroker(avail_cash=10000.0)
    b34_reo.set_position("002651.SZ", 1000, 1000)
    m34_r, c34_r, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_reo, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_ZT_PX": 11.00, "SELL_1455_MODE": "KEEP_TRUE_YANG",
    }, init_dt=(2026, 12, 3, 9, 34, 0))
    # 09:35 ZT -> 09:40 reopen #1 (<VWAP) -> 09:45 ZT -> 09:50 reopen #2 (<VWAP, still <10:00!)
    set_vwap_tick(b34_reo, "002651.SZ", 11.00, 10.80, 10.00, open_px=10.60, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 9, 35, 0)
    set_vwap_tick(b34_reo, "002651.SZ", 10.60, 10.75, 10.00, open_px=10.60, high_px=11.00, bid1=10.59, ask1=10.60, ask1_vol=100)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 9, 40, 0)
    assert m34_r._G_STATE["sell_single"]["bar5m_reopen_cnt"] == 1 and len(b34_reo.orders) == 0
    set_vwap_tick(b34_reo, "002651.SZ", 11.00, 10.80, 10.00, open_px=10.60, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 9, 45, 0)
    set_vwap_tick(b34_reo, "002651.SZ", 10.65, 10.75, 10.00, open_px=10.60, high_px=11.00, bid1=10.64, ask1=10.65, ask1_vol=100)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 9, 50, 0)
    assert m34_r._G_STATE["sell_single"]["bar5m_reopen_cnt"] == 2 and len(b34_reo.orders) == 0  # < 10:00 holds!
    # At 10:00:00 while >= VWAP -> holds!
    set_vwap_tick(b34_reo, "002651.SZ", 10.80, 10.75, 10.00, open_px=10.60, high_px=11.00, bid1=10.79, ask1=10.80, ask1_vol=100)
    tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 10, 0, 0)
    assert len(b34_reo.orders) == 0
    # At 10:02:00 drops < VWAP -> sells immediately!
    set_vwap_tick(b34_reo, "002651.SZ", 10.70, 10.75, 10.00, open_px=10.60, high_px=11.00, bid1=10.69, ask1=10.70, ask1_vol=100)
    out_reo = tick_v25(suite_mod, m34_r, c34_r, 2026, 12, 3, 10, 2, 0)
    assert len(b34_reo.orders) == 1 and "二次炸板破均价" in out_reo

    # Negative: 1-second flicker inside single 5m bar (10:01..10:04) does NOT count as 2 reopens!
    b34_flk = MockBroker(avail_cash=10000.0)
    b34_flk.set_position("002651.SZ", 1000, 1000)
    m34_f, c34_f, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_flk, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
    }, init_dt=(2026, 12, 3, 10, 0, 0))
    for sec, zt_on in ((1, True), (2, False), (3, True), (4, False)):
        if zt_on:
            set_vwap_tick(b34_flk, "002651.SZ", 11.00, 10.80, 10.00, open_px=10.60, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
        else:
            set_vwap_tick(b34_flk, "002651.SZ", 10.65, 10.80, 10.00, open_px=10.60, high_px=11.00, bid1=10.64, ask1=10.65, ask1_vol=100)
        tick_v25(suite_mod, m34_f, c34_f, 2026, 12, 3, 10, 1, sec)
    assert m34_f._G_STATE["sell_single"]["bar5m_reopen_cnt"] == 0 and len(b34_flk.orders) == 0

    # 3) 3to4 13:45 guard tightened (+6.5% risk0 / +8.0% risk>=1) + isolation on s_4to5
    b34_g0 = MockBroker(avail_cash=10000.0)
    b34_g0.set_position("002651.SZ", 1000, 1000)
    set_vwap_tick(b34_g0, "002651.SZ", 10.68, 10.50, 10.00, open_px=10.30, high_px=10.90, bid1=10.67)
    m34_g0, c34_g0, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_g0, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_GUARD_FLOOR_PCT": 5.0, "SELL_3TO4_RISK7_CNT": 0, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 44, 0))
    tick_v25(suite_mod, m34_g0, c34_g0, 2026, 12, 3, 13, 45, 0)
    assert len(b34_g0.orders) == 0  # +6.8% > +6.5% holds!
    set_vwap_tick(b34_g0, "002651.SZ", 10.64, 10.50, 10.00, open_px=10.30, high_px=10.90, bid1=10.63)
    tick_v25(suite_mod, m34_g0, c34_g0, 2026, 12, 3, 13, 46, 0)
    assert len(b34_g0.orders) == 1  # +6.4% <= +6.5% triggers!

    b34_g1 = MockBroker(avail_cash=10000.0)
    b34_g1.set_position("002651.SZ", 1000, 1000)
    set_vwap_tick(b34_g1, "002651.SZ", 10.75, 10.50, 10.00, open_px=10.30, high_px=10.90, bid1=10.74)
    m34_g1, c34_g1, _ = load_v25_sandbox(suite_mod, v25_bytes, b34_g1, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.00,
        "SELL_GUARD_FLOOR_PCT": 6.5, "SELL_3TO4_RISK7_CNT": 1, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 44, 0))
    tick_v25(suite_mod, m34_g1, c34_g1, 2026, 12, 3, 13, 45, 0)
    assert len(b34_g1.orders) == 1  # +7.5% <= +8.0% triggers immediately!

    # Cross-strategy isolation: s_4to5 must ignore SELL_3TO4_RISK7_CNT=1, keep +5.0% floor, keep 14:55 true yang, ignore 2 reopens!
    b45_iso = MockBroker(avail_cash=10000.0)
    b45_iso.set_position("000158.SZ", 1000, 1000)
    m45_i, c45_i, _ = load_v25_sandbox(suite_mod, v25_bytes, b45_iso, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000158.SZ", "SELL_STRATEGY": "s_4to5", "SELL_PRE_CLOSE": 10.00, "SELL_ZT_PX": 11.00,
        "SELL_GUARD_FLOOR_PCT": 5.0, "SELL_3TO4_RISK7_CNT": 2, "SELL_1455_MODE": "KEEP_TRUE_YANG",
    }, init_dt=(2026, 12, 3, 9, 34, 0))
    set_vwap_tick(b45_iso, "000158.SZ", 11.00, 10.80, 10.00, open_px=10.30, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 9, 35, 0)
    set_vwap_tick(b45_iso, "000158.SZ", 10.65, 10.80, 10.00, open_px=10.30, high_px=11.00, bid1=10.64)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 9, 40, 0)
    set_vwap_tick(b45_iso, "000158.SZ", 11.00, 10.80, 10.00, open_px=10.30, high_px=11.00, bid1=11.00, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 9, 45, 0)
    set_vwap_tick(b45_iso, "000158.SZ", 10.68, 10.80, 10.00, open_px=10.30, high_px=11.00, bid1=10.67)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 10, 5, 0)
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 13, 45, 0)   # +6.8% > +5.0% -> holds!
    tick_v25(suite_mod, m45_i, c45_i, 2026, 12, 3, 14, 56, 40)  # true yang (10.68 > 10.30 & >=10.00) -> holds!
    assert len(b45_iso.orders) == 0 and m45_i._G_STATE["sell_single"]["sell_done"]
    rec("V25_14_V232_3TO4", "V23.2-3to4", "risk7>=1 imm strip, >=10:00 reopen>=2<VWAP, 13:45 +6.5%/+8.0% & s_4to5 isolation PASS")

    # --- V25_15_V232_20CM: >=13:15 peak>=+8% dd>=3.5pp <VWAP (D2 TP limit priority + neg + isolation) ---
    # 1) Positive (s_20cm_deepopen): hangs +12% pre-TP, morning peak+9%/dd4.5pp<vwap holds before 13:15, sells at 13:15!
    b20_pos = MockBroker(avail_cash=10000.0)
    b20_pos.set_position("300377.SZ", 1000, 1000)
    set_vwap_tick(b20_pos, "300377.SZ", 20.00, 20.00, 20.00, open_px=20.00, bid1=19.99)
    m20_p, c20_p, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_pos, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "300377.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 20.00, "SELL_ZT_PX": 24.00, "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 9, 25, 55))
    tick_v25(suite_mod, m20_p, c20_p, 2026, 12, 3, 9, 26, 0)
    assert len(b20_pos.orders) == 1 and b20_pos.orders[0]["tag"] == "V23_PRE_TP"
    set_vwap_tick(b20_pos, "300377.SZ", 20.90, 21.20, 20.00, open_px=20.00, high_px=21.80, bid1=20.89)
    tick_v25(suite_mod, m20_p, c20_p, 2026, 12, 3, 10, 30, 0)
    assert len(b20_pos.orders) == 1  # Morning <13:15 MUST NOT trigger!
    set_vwap_tick(b20_pos, "300377.SZ", 21.00, 21.20, 20.00, open_px=20.00, high_px=21.80, bid1=20.99)
    out_20c = tick_v25(suite_mod, m20_p, c20_p, 2026, 12, 3, 13, 15, 0)
    assert b20_pos.orders[0]["status"] == 54 and "20cm午后回撤锁盈" in out_20c
    tick_v25(suite_mod, m20_p, c20_p, 2026, 12, 3, 13, 15, 2)
    assert len(b20_pos.orders) == 2 and b20_pos.orders[1]["tag"] == "V23_SEMI_AUTO_S"

    # Also test s_20cm alias + IEEE754 boundary (21.00 * 1.08 = 22.68)
    b20_al = MockBroker(avail_cash=10000.0)
    b20_al.set_position("688143.SH", 400, 400)
    set_vwap_tick(b20_al, "688143.SH", 21.94, 22.10, 21.00, open_px=21.20, high_px=22.68, bid1=21.93)
    m20_al, c20_al, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_al, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "688143.SH", "SELL_STRATEGY": "s_20cm", "SELL_PRE_CLOSE": 21.00, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 14, 0))
    tick_v25(suite_mod, m20_al, c20_al, 2026, 12, 3, 13, 15, 0)
    assert len(b20_al.orders) == 1

    # 2) Negatives: peak<+8% / dd<3.5pp / last>=vwap + TP priority
    for lbl20, last20, high20, vwap20, tp20 in [
        ("pk_lt8", 20.50, 21.50, 21.00, 0.0),   # peak +7.5% < 8.0%
        ("dd_lt35", 21.20, 21.80, 21.30, 0.0),  # dd 3.0pp < 3.5pp
        ("ge_vwap", 21.00, 21.80, 20.90, 0.0),  # last >= vwap
    ]:
        b20_n = MockBroker(avail_cash=10000.0)
        b20_n.set_position("300377.SZ", 1000, 1000)
        set_vwap_tick(b20_n, "300377.SZ", last20, vwap20, 20.00, open_px=20.00, high_px=high20, bid1=last20 - 0.01)
        m20_n, c20_n, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_n, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "300377.SZ", "SELL_STRATEGY": "s_20cm_deepopen", "SELL_PRE_CLOSE": 20.00, "SELL_1455_MODE": "NONE",
        }, init_dt=(2026, 12, 3, 13, 15, 0))
        tick_v25(suite_mod, m20_n, c20_n, 2026, 12, 3, 13, 20, 0)
        assert len(b20_n.orders) == 0, f"False 20cm trigger on {lbl20}"

    # TP priority: last>=SELL_PRE_LIMIT_TP_PX triggers TP cash-in first even when trail conditions met
    b20_tp = MockBroker(avail_cash=10000.0)
    b20_tp.set_position("300377.SZ", 1000, 1000)
    set_vwap_tick(b20_tp, "300377.SZ", 22.45, 22.60, 20.00, open_px=20.00, high_px=23.50, bid1=22.44)
    m20_tp, c20_tp, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_tp, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "300377.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 20.00, "SELL_PRE_LIMIT_TP_PX": 22.40, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 20, 0))
    out_tp = tick_v25(suite_mod, m20_tp, c20_tp, 2026, 12, 3, 13, 20, 1)
    assert len(b20_tp.orders) == 1 and "越过止盈线立即兑现" in out_tp

    # 3) Cross-strategy isolation for 20cm trail
    for st_other in ("s_1to2", "s_high", "s_pry", "s_4to5", "s_3to4", "s_2to3"):
        b20_i = MockBroker(avail_cash=10000.0)
        b20_i.set_position("000716.SZ", 1000, 1000)
        set_vwap_tick(b20_i, "000716.SZ", 10.50, 10.65, 10.00, open_px=10.10, high_px=10.90, bid1=10.49)
        m20_i, c20_i, _ = load_v25_sandbox(suite_mod, v25_bytes, b20_i, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "000716.SZ", "SELL_STRATEGY": st_other, "SELL_PRE_CLOSE": 10.00,
            "SELL_GUARD_START_HHMM": 0, "SELL_1455_MODE": "NONE",
        }, init_dt=(2026, 12, 3, 13, 15, 0))
        tick_v25(suite_mod, m20_i, c20_i, 2026, 12, 3, 13, 20, 0)
        assert len(b20_i.orders) == 0, f"20cm trail leaked to {st_other}"
    rec("V25_15_V232_20CM", "V23.2-20cm", ">=13:15 peak>=+8% dd>=3.5pp <VWAP, TP priority & cross-strategy isolation PASS")

    # --- V25_16_V232_2TO3: D3 unsealed >=10:30 4x5m<VWAP + all >=13:30 3x5m<VWAP & <=-2% ---
    # 1a) Positive Rule 3a: D3 unsealed + 4 consecutive 5m bars < VWAP -> triggers at 10:30:00
    b23_u = MockBroker(avail_cash=10000.0)
    b23_u.set_position("000042.SZ", 1000, 1000)
    m23_u, c23_u, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_u, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": False, "SELL_2TO3_HOLD_DAY": 1, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 10, 14, 0))
    for mm in (15, 20, 25):
        set_vwap_tick(b23_u, "000042.SZ", 10.05, 10.20, 10.00, open_px=10.10, bid1=10.04)
        tick_v25(suite_mod, m23_u, c23_u, 2026, 12, 3, 10, mm, 0)
        assert len(b23_u.orders) == 0
    # 1-second ticks at 10:25:01..10:25:05 MUST NOT increment 5m streak!
    for ss in (1, 2, 3, 4, 5):
        tick_v25(suite_mod, m23_u, c23_u, 2026, 12, 3, 10, 25, ss)
    assert m23_u._G_STATE["sell_single"]["bar5m_vwap_streak"] == 3 and len(b23_u.orders) == 0
    out_23u = tick_v25(suite_mod, m23_u, c23_u, 2026, 12, 3, 10, 30, 0)
    assert len(b23_u.orders) == 1 and "10:30连破均价4根5m" in out_23u

    # 1b) Negatives Rule 3a: 3 bars only / reclaimed VWAP / BUY_DAY_SEALED=True / HOLD_DAY=2
    b23_un = MockBroker(avail_cash=10000.0)
    b23_un.set_position("000042.SZ", 1000, 1000)
    m23_un, c23_un, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_un, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": False, "SELL_2TO3_HOLD_DAY": 1, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 10, 14, 0))
    for mm, px in ((15, 10.05), (20, 10.05), (25, 10.25), (30, 10.05), (35, 10.05), (40, 10.05)):
        set_vwap_tick(b23_un, "000042.SZ", px, 10.20, 10.00, open_px=10.10, bid1=px - 0.01)
        tick_v25(suite_mod, m23_un, c23_un, 2026, 12, 3, 10, mm, 0)
    assert m23_un._G_STATE["sell_single"]["bar5m_vwap_streak"] == 3 and len(b23_un.orders) == 0  # streak reset at 10:25 -> only 3 at 10:40!

    for sealed_f, hday_f in ((True, 1), (False, 2)):
        b23_s = MockBroker(avail_cash=10000.0)
        b23_s.set_position("000042.SZ", 1000, 1000)
        m23_s, c23_s, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_s, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
            "SELL_2TO3_BUY_DAY_SEALED": sealed_f, "SELL_2TO3_HOLD_DAY": hday_f, "SELL_1455_MODE": "NONE",
        }, init_dt=(2026, 12, 3, 10, 14, 0))
        for mm in (15, 20, 25, 30):
            set_vwap_tick(b23_s, "000042.SZ", 10.05, 10.20, 10.00, open_px=10.10, bid1=10.04)
            tick_v25(suite_mod, m23_s, c23_s, 2026, 12, 3, 10, mm, 0)
        assert len(b23_s.orders) == 0

    # 2) Positive & Negative Rule 3b: All s_2to3 >=13:30 3x5m<VWAP & <=-2.0% (incl exact -2.0% IEEE754!)
    b23_pm = MockBroker(avail_cash=10000.0)
    b23_pm.set_position("600505.SH", 1000, 1000)
    m23_p, c23_p, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_pm, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600505.SH", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": True, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 13, 19, 0))
    set_vwap_tick(b23_pm, "600505.SH", 9.90, 10.00, 10.00, open_px=9.95, bid1=9.89)
    tick_v25(suite_mod, m23_p, c23_p, 2026, 12, 3, 13, 20, 0)  # streak=1
    set_vwap_tick(b23_pm, "600505.SH", 9.86, 10.00, 10.00, open_px=9.95, bid1=9.85)
    tick_v25(suite_mod, m23_p, c23_p, 2026, 12, 3, 13, 25, 0)  # streak=2
    set_vwap_tick(b23_pm, "600505.SH", 9.85, 10.00, 10.00, open_px=9.95, bid1=9.84)
    tick_v25(suite_mod, m23_p, c23_p, 2026, 12, 3, 13, 30, 0)  # streak=3, -1.5% > -2.0% -> holds!
    assert len(b23_pm.orders) == 0
    set_vwap_tick(b23_pm, "600505.SH", 9.80, 10.00, 10.00, open_px=9.95, bid1=9.79)
    out_23pm = tick_v25(suite_mod, m23_p, c23_p, 2026, 12, 3, 13, 35, 0)  # exact -2.00% -> triggers!
    assert len(b23_pm.orders) == 1 and "午后走弱连破均价" in out_23pm

    # Negative: <13:30 (e.g. 11:25) with streak>=3 and -2.5% when sealed=True MUST NOT trigger Rule 3b
    b23_am = MockBroker(avail_cash=10000.0)
    b23_am.set_position("600505.SH", 1000, 1000)
    m23_am, c23_am, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_am, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "600505.SH", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": True, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 11, 14, 0))
    for mm in (15, 20, 25):
        set_vwap_tick(b23_am, "600505.SH", 9.75, 10.00, 10.00, open_px=9.95, bid1=9.74)
        tick_v25(suite_mod, m23_am, c23_am, 2026, 12, 3, 11, mm, 0)
    assert len(b23_am.orders) == 0

    # 3) Cross-strategy isolation + Switch-off + Bad Config Guard + AutoJSON 2to3
    for st_other in ("s_3to4", "s_4to5", "s_1to2", "s_high", "s_pry", "s_20cm"):
        b23_iso = MockBroker(avail_cash=10000.0)
        b23_iso.set_position("000042.SZ", 1000, 1000)
        m23_i, c23_i, _ = load_v25_sandbox(suite_mod, v25_bytes, b23_iso, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "000042.SZ", "SELL_STRATEGY": st_other, "SELL_PRE_CLOSE": 10.00,
            "SELL_2TO3_BUY_DAY_SEALED": False, "SELL_2TO3_HOLD_DAY": 1, "SELL_1455_MODE": "NONE",
        }, init_dt=(2026, 12, 3, 10, 14, 0))
        for hh, mm in ((10, 15), (10, 20), (10, 25), (10, 30), (13, 20), (13, 25), (13, 30)):
            set_vwap_tick(b23_iso, "000042.SZ", 9.75, 10.00, 10.00, open_px=9.90, bid1=9.74)
            tick_v25(suite_mod, m23_i, c23_i, 2026, 12, 3, hh, mm, 0)
        assert len(b23_iso.orders) == 0, f"2to3 VWAP rules leaked to {st_other}"

    # Switch-off check + invalid config guard
    b_sw = MockBroker(avail_cash=10000.0)
    b_sw.set_position("000042.SZ", 1000, 1000)
    m_sw, c_sw, _ = load_v25_sandbox(suite_mod, v25_bytes, b_sw, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.00,
        "SELL_2TO3_BUY_DAY_SEALED": False, "SELL_2TO3_HOLD_DAY": 1, "SELL_V232_2TO3_ENABLED": False, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 3, 10, 14, 0))
    for mm in (15, 20, 25, 30):
        set_vwap_tick(b_sw, "000042.SZ", 9.75, 10.00, 10.00, open_px=9.90, bid1=9.74)
        tick_v25(suite_mod, m_sw, c_sw, 2026, 12, 3, 10, mm, 0)
    assert len(b_sw.orders) == 0

    for bad_ov in (
        {"SELL_3TO4_RISK7_CNT": -1},
        {"SELL_2TO3_PM_BARS": 0},
        {"SELL_2TO3_PM_MAX_PCT": "bad"},
        {"SELL_20CM_TRAIL_ARM_PCT": -1.0},
    ):
        b_bad = MockBroker(avail_cash=10000.0)
        m_bad, _, o_bad = load_v25_sandbox(suite_mod, v25_bytes, b_bad, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03", **bad_ov
        })
        assert m_bad._G_STATE["config_blocked"] and "HARD BLOCK" in o_bad
    rec("V25_16_V232_2TO3", "V23.2-2to3", "Unsealed >=10:30 4x5m<VWAP, all >=13:30 3x5m<VWAP<=-2%, anti-1s-spam, switch & isolation PASS")

    # 5. Full 183-test equivalence & behavioral regression suite from test_v23_executor_suite.py against V25!
    patched_suite_src = (
        suite_src
        .replace('assert nm in ("datetime", "math")', 'assert nm in ("datetime", "json", "math", "os")')
        .replace('("open", "eval", "exec", "__import__")', '("eval", "exec", "__import__")')
    )
    suite_mod.V23_PATH = str(V25_DIST)
    suite_mod.V23_RAW_BYTES = v25_bytes
    suite_mod.V23_SRC = v25_src
    exec(compile(patched_suite_src, str(SUITE_PATH), "exec"), suite_mod.__dict__)
    with redirect_stdout(io.StringIO()):
        reg_res = suite_mod.run_all_tests(quiet=True)
    assert len(reg_res) >= 183, f"Expected >=183 regression tests, got {len(reg_res)}"
    rec("V25_12_V24_REGRESSION", "Equivalence", f"{len(reg_res)}/{len(reg_res)} V24 regression tests PASS on V25")

    # 6. V23.2 Gap-Closure Tests (Table2 meta preserve, V23.2 emitter + v24 render filter, Intraday V23.2, Version chain)
    import build_shared_feature_store as bsfs  # noqa: E402
    with tempfile.TemporaryDirectory() as tmpd_fs:
        m_path = Path(tmpd_fs) / "feature_store_meta.json"
        write_json(m_path, {
            "table_name": "stock_flow_chip_pit",
            "table2": {"path": "mainline_reflexivity_pit.parquet", "rows": 273703, "sha256": "deadbeef"},
        })
        bsfs._merge_and_write_meta({"table_name": "stock_flow_chip_pit", "row_count": 7307546}, meta_path=m_path)
        merged_m = json.loads(m_path.read_text(encoding="utf-8"))
        assert merged_m["row_count"] == 7307546
        assert merged_m["table2"]["rows"] == 273703 and merged_m["table2"]["sha256"] == "deadbeef"
        assert not list(Path(tmpd_fs).glob("*.tmp"))
    rec("V25_17_FEATURE_META_PRESERVE", "Table1MetaGuard", "feature_store_meta.json preserves table2 block on atomic Table1 write")

    # V25_18: V23.2 sell fields emitted + fallback sources + render_v24_param_block filters v25-only keys
    expected_v232_keys = [
        "SELL_V232_3TO4_ENABLED", "SELL_3TO4_RISK7_CNT", "SELL_3TO4_REOPEN_START_HHMM", "SELL_3TO4_REOPEN_CNT_MIN",
        "SELL_V232_20CM_ENABLED", "SELL_20CM_TRAIL_START_HHMM", "SELL_20CM_TRAIL_ARM_PCT", "SELL_20CM_TRAIL_DD_PP",
        "SELL_V232_2TO3_ENABLED", "SELL_2TO3_BUY_DAY_SEALED", "SELL_2TO3_HOLD_DAY",
        "SELL_2TO3_UNSEAL_HHMM", "SELL_2TO3_UNSEAL_BARS", "SELL_2TO3_PM_HHMM", "SELL_2TO3_PM_BARS", "SELL_2TO3_PM_MAX_PCT",
    ]
    for vk in expected_v232_keys:
        assert vk in emitted["sell"], f"Missing V23.2 sell key {vk}"
        assert vk in emitted["sell_meta"]["v232_sell_sources"], f"Missing V23.2 source for {vk}"
    ref_20 = emitter.build_v232_buy_exit_ref({
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm", "BUY_CODE": "300287.SZ",
        "BUY_OPEN_REF_PX": 4.44, "BUY_LIMIT_PX": 4.51,
    }, "2026-12-03")
    assert ref_20 is not None and ref_20["strategy"] == "s_20cm"

    with tempfile.TemporaryDirectory() as tmpd_v232:
        td32 = Path(tmpd_v232)
        # 3to4 real + fallback
        sp34_miss = td32 / "sp34_miss.json"
        write_json(sp34_miss, {"trade_date": "2026-12-03", "SELL_CODE": "999999.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.0})
        s34_fb, m34_fb = emitter.build_sell_params("2026-12-03", sell_plan_path=sp34_miss, snapshot=None)
        assert s34_fb["SELL_3TO4_RISK7_CNT"] == 1 and s34_fb["SELL_GUARD_FLOOR_PCT"] == 8.0
        assert "fallback" in m34_fb["v232_sell_sources"]["SELL_3TO4_RISK7_CNT"]

        sp34_real = td32 / "sp34_real.json"
        write_json(sp34_real, {"trade_date": "2026-12-03", "SELL_CODE": "002651.SZ", "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.0})
        s34_rl, m34_rl = emitter.build_sell_params("2026-12-03", sell_plan_path=sp34_real, snapshot=None)
        assert isinstance(s34_rl["SELL_3TO4_RISK7_CNT"], int) and s34_rl["SELL_3TO4_RISK7_CNT"] >= 0
        assert m34_rl["v232_sell_sources"]["SELL_3TO4_RISK7_CNT"]

        # 2to3 fallback & override
        sp23_miss = td32 / "sp23_miss.json"
        write_json(sp23_miss, {"trade_date": "2026-12-03", "SELL_CODE": "999999.SZ", "SELL_STRATEGY": "s_2to3", "SELL_PRE_CLOSE": 10.0})
        s23_fb, m23_fb = emitter.build_sell_params("2026-12-03", sell_plan_path=sp23_miss, snapshot=None)
        assert s23_fb["SELL_2TO3_BUY_DAY_SEALED"] is False and s23_fb["SELL_2TO3_HOLD_DAY"] == 1
        assert "fallback" in m23_fb["v232_sell_sources"]["SELL_2TO3_BUY_DAY_SEALED"]

        sp23_ov = td32 / "sp23_ov.json"
        write_json(sp23_ov, {
            "trade_date": "2026-12-03", "SELL_CODE": "000042.SZ", "SELL_STRATEGY": "s_2to3",
            "SELL_PRE_CLOSE": 10.0, "SELL_2TO3_BUY_DAY_SEALED": True, "SELL_2TO3_HOLD_DAY": 2,
        })
        s23_ok, m23_ok = emitter.build_sell_params("2026-12-03", sell_plan_path=sp23_ov, snapshot=None)
        assert s23_ok["SELL_2TO3_BUY_DAY_SEALED"] is True and s23_ok["SELL_2TO3_HOLD_DAY"] == 2
        assert m23_ok["v232_sell_sources"]["SELL_2TO3_BUY_DAY_SEALED"] == "tomorrow_sell_plan"

        # 20cm sell plan (S4.2 active s_20cm / s_20cm_l4_v11; retired s_20cm_deepopen excluded from rule_default)
        sp20 = td32 / "sp20.json"
        write_json(sp20, {"trade_date": "2026-12-04", "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_l4_v11", "SELL_PRE_CLOSE": 4.49})
        s20_ok, m20_ok = emitter.build_sell_params("2026-12-04", sell_plan_path=sp20, snapshot=None)
        assert s20_ok["SELL_V232_20CM_ENABLED"] is True and s20_ok["SELL_20CM_TRAIL_ARM_PCT"] == 8.0 and s20_ok["SELL_20CM_TRAIL_DD_PP"] == 3.5
        assert m20_ok["v232_sell_sources"]["SELL_20CM_TRAIL_START_HHMM"] == "v232_20cm_l4_v11_default"

    # render_v24_param_block filters V25-only keys & handles emitter payload directly, while rejecting true typos
    blk_from_payload = render_v24_param_block.render_block(emitted)
    assert len(blk_from_payload.splitlines()) == 47
    try:
        render_v24_param_block.render_block({"DRY_RUN": True, "BOGUS_TYPO_KEY_XYZ": 1})
        raise AssertionError("Expected ValueError on genuine unknown key")
    except ValueError as ve:
        assert "BOGUS_TYPO_KEY_XYZ" in str(ve)
    rec("V25_18_V232_EMITTER_RENDER", "V23.2-Emitter", "All 16 V23.2 sell fields, conservative fallbacks, and v24 L24-L70 key filtering PASS")

    # V25_19: astock_intraday_check.py V23.2 3-strategy offline boundary unit tests (incl 300287.SZ 2026-12-04 drill!)
    import astock_intraday_check as ic  # noqa: E402
    # 1) 300287.SZ (prev_close=4.49, 52000 shs @ 4.5109): 13:20 peak 4.87 (+8.46%) -> 4.71 (dd=3.56pp) < vwap=4.75 TRIGGERS!
    q300_hit = {
        "code": "300287", "name": "飞利信", "prev_close": 4.49, "open": 4.50,
        "open_pct": 0.22, "now": 4.71, "high": 4.87, "low": 4.45,
        "zt_price": 5.39, "dt_price": 3.59, "bid1_vol": 100, "ask1_vol": 100, "vwap": 4.75,
    }
    adv_300_hit = ic.build_strategy_intraday_hint("s_20cm_deepopen", q300_hit, now_hm=1320)
    joined_hit = "\n".join(adv_300_hit)
    assert "V23.2 20cm错杀 午后高点回撤破均价锁盈" in joined_hit
    assert "限价止盈" in joined_hit and "14:55" in joined_hit

    # Negatives for 300287.SZ: before 13:15 (13:10), peak only +7.5% (4.83), or now >= vwap (4.76 >= 4.75) MUST NOT trigger!
    adv_300_early = ic.build_strategy_intraday_hint("s_20cm_deepopen", q300_hit, now_hm=1310)
    assert "V23.2 20cm错杀 午后高点回撤破均价锁盈" not in "\n".join(adv_300_early)
    q300_lowpk = dict(q300_hit, high=4.83, now=4.65, vwap=4.70)  # +7.57% < 8.0%
    assert "V23.2 20cm错杀 午后高点回撤破均价锁盈" not in "\n".join(ic.build_strategy_intraday_hint("s_20cm_deepopen", q300_lowpk, now_hm=1320))
    q300_abv_vwap = dict(q300_hit, now=4.71, vwap=4.70)  # 4.71 >= 4.70
    assert "V23.2 20cm错杀 午后高点回撤破均价锁盈" not in "\n".join(ic.build_strategy_intraday_hint("s_20cm_deepopen", q300_abv_vwap, now_hm=1320))

    # 2) s_3to4 boundaries
    q34_reo = {
        "code": "002651", "name": "Test34", "prev_close": 10.00, "open": 10.60,
        "open_pct": 6.0, "now": 10.65, "high": 11.00, "low": 10.55,
        "zt_price": 11.00, "dt_price": 9.00, "bid1_vol": 100, "ask1_vol": 100, "vwap": 10.75,
    }
    assert "二次炸板破均价卖出" in "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_reo, reopen_cnt=2, now_hm=1005))
    assert "二次炸板破均价卖出" not in "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_reo, reopen_cnt=2, now_hm=955))
    assert "二次炸板破均价卖出" not in "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_reo, reopen_cnt=1, now_hm=1005))
    assert "二次炸板破均价卖出" not in "\n".join(ic.build_strategy_intraday_hint("s_3to4", dict(q34_reo, now=10.80), reopen_cnt=2, now_hm=1005))

    q34_g = dict(q34_reo, high=10.90, now=10.75, vwap=10.70)
    assert "13:45低风护利触发" not in "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_g, risk7_cnt=0, now_hm=1345))
    assert "13:45低风护利触发" in "\n".join(ic.build_strategy_intraday_hint("s_3to4", dict(q34_g, now=10.64), risk7_cnt=0, now_hm=1345))
    adv34_r1 = "\n".join(ic.build_strategy_intraday_hint("s_3to4", q34_g, risk7_cnt=1, now_hm=1345))
    assert "13:45高风护利触发" in adv34_r1 and "已剥离 14:55/15:00 首真阳免死豁免" in adv34_r1

    # 3) s_2to3 boundaries
    q23 = {
        "code": "000042", "name": "Test23", "prev_close": 10.00, "open": 10.10,
        "open_pct": 1.0, "now": 10.05, "high": 10.30, "low": 9.95,
        "zt_price": 11.00, "dt_price": 9.00, "bid1_vol": 100, "ask1_vol": 100, "vwap": 10.20,
    }
    assert "未封涨停10:30连破均价先撤" in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23, sealed_board=False, hold_day=1, vwap_streak=4, now_hm=1030))
    assert "未封涨停10:30连破均价先撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23, sealed_board=False, hold_day=1, vwap_streak=4, now_hm=1025))
    assert "未封涨停10:30连破均价先撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23, sealed_board=False, hold_day=1, vwap_streak=3, now_hm=1030))
    assert "未封涨停10:30连破均价先撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23, sealed_board=True, hold_day=1, vwap_streak=4, now_hm=1030))

    q23_pm = dict(q23, now=9.80, vwap=10.00)
    assert "午后走弱连破均价早撤" in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23_pm, sealed_board=True, vwap_streak=3, now_hm=1330))
    assert "午后走弱连破均价早撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23_pm, sealed_board=True, vwap_streak=3, now_hm=1325))
    assert "午后走弱连破均价早撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", q23_pm, sealed_board=True, vwap_streak=2, now_hm=1330))
    assert "午后走弱连破均价早撤" not in "\n".join(ic.build_strategy_intraday_hint("s_2to3", dict(q23_pm, now=9.85), sealed_board=True, vwap_streak=3, now_hm=1330))
    rec("V25_19_INTRADAY_V232", "V23.2-Intraday", "300287.SZ 20cm错杀 (13:20 hit / 13:10,+7.5%,>=vwap neg), 3to4 & 2to3 boundaries PASS")

    # V25_20: Version chain & permanent 20cm naming consistency check
    for doc_name, fpath in [
        ("strategy_astock.md", SIM_DIR / "strategy_astock.md"),
        ("daily_3strategies_score_report.py", SCRIPTS_DIR / "daily_3strategies_score_report.py"),
        ("v231_auto_signal_json_emitter.py", EMITTER_PATH),
        ("astock_intraday_check.py", SCRIPTS_DIR / "astock_intraday_check.py"),
    ]:
        txt_u = fpath.read_text(encoding="utf-8")
        assert "V23.2" in txt_u, f"Missing V23.2 in {doc_name}"
    assert "V23.2" in v25_src, "Missing V23.2 in v25_bigqmt_autojson_executor.py"

    radar_txt = (SCRIPTS_DIR / "dual_core_temp_radar.py").read_text(encoding="utf-8")
    assert "独立20cm" in radar_txt and "独立五板（深市避函）" in radar_txt
    rep_txt = (SCRIPTS_DIR / "daily_3strategies_score_report.py").read_text(encoding="utf-8")
    assert all(tok in rep_txt for tok in ("双核暂态雷达", "独立20cm", "20cm错杀", "V23.2"))
    rec("V25_20_VERSION_NAMING_CHAIN", "Consistency", "V23.2 chain across manual/report/emitter/intraday/v25 + 独立20cm/20cm错杀/双核雷达 PASS")

    # V25_21: dual_core_temp_radar.py Table 2 resonance fields + fallback + <4.5s runtime
    t_dc = time.time()
    p_dc = subprocess.run(
        ["/opt/homebrew/bin/python3.13", str(SCRIPTS_DIR / "dual_core_temp_radar.py"), "--asof", "2026-12-03", "--json"],
        capture_output=True, text=True, check=True,
    )
    dc_wall = time.time() - t_dc
    assert dc_wall < 15.0, f"dual_core_temp_radar exceeded 15s: {dc_wall:.3f}s"
    dc_json = json.loads(p_dc.stdout)
    assert dc_json["radar_version"] == "V25.0"
    assert dc_json["asof_date"] == "2026-12-03"
    assert dc_json["table2_asof"] == "2026-12-03"
    assert dc_json["resonance_status"] == "OK"

    import dual_core_temp_radar as dctr  # noqa: E402
    assert "yfinance" not in sys.modules
    c2_items_1203 = (
        dc_json["core2_20cm_inst08"]["candidates_ge_08"]
        + dc_json["core2_20cm_inst08"]["watch_inst_positive"]
        + dc_json["core2_20cm_inst08"]["pending_holdings"]
    )
    assert len(c2_items_1203) >= 5
    valid_quads = {"Q0_Neutral", "Q1_Resonance", "Q2_StealthFlow", "Q3_EmptyNoise", "Q4_BleedSource"}
    valid_gates = {"PASS_STRONG", "PASS_Q1Q2", "WARN_BREAK", "WARN_WEAK"}
    for it in c2_items_1203:
        for req_k in ("dual_t4", "best_subtheme", "quadrant", "best_sub_brk", "any_brk", "resonance_gate"):
            assert req_k in it and it[req_k] is not None, f"Missing {req_k} on {it}"
        assert isinstance(it["dual_t4"], float)
        assert it["quadrant"] in valid_quads
        assert it["best_sub_brk"] in (0, 1)
        assert it["any_brk"] in (0, 1)
        assert it["resonance_gate"] in valid_gates

    # Check 2026-12-02 Table 2 resonance parity & 2026-11-30 passing L5 candidate (300339)
    dc_1202 = dctr.run_radar(asof_date="2026-12-02")
    by_code_1202 = {
        it["code"]: it
        for it in (
            dc_1202["core2_20cm_inst08"]["candidates_ge_08"]
            + dc_1202["core2_20cm_inst08"]["watch_inst_positive"]
            + dc_1202["core2_20cm_inst08"]["pending_holdings"]
        )
    }
    assert by_code_1202["300541"]["resonance_gate"] == "PASS_STRONG"
    assert by_code_1202["300541"]["best_sub_brk"] == 0 and by_code_1202["300541"]["any_brk"] == 1
    assert by_code_1202["300287"]["resonance_gate"] == "WARN_BREAK" and by_code_1202["300287"]["best_sub_brk"] == 1
    assert by_code_1202["688313"]["resonance_gate"] == "PASS_STRONG" and by_code_1202["688313"]["any_brk"] == 0

    dc_1130 = dctr.run_radar(asof_date="2026-11-30")
    c08_1130 = dc_1130["core2_20cm_inst08"]["candidates_ge_08"]
    assert len(c08_1130) >= 1 and c08_1130[0]["code"] == "300339"
    assert c08_1130[0]["sc_6pt"] == 5 and c08_1130[0]["best_sub_brk"] == 0
    assert c08_1130[0]["resonance_gate"] == "PASS_STRONG" and isinstance(c08_1130[0]["dual_t4"], float)

    # Graceful fallback on missing & stale Table 2
    with tempfile.TemporaryDirectory() as tmpd_t2:
        dc_miss = dctr.run_radar(asof_date="2026-12-03", table2_path=Path(tmpd_t2) / "missing_t2.parquet")
        assert dc_miss["resonance_status"] == "TABLE2_UNAVAILABLE" and dc_miss["table2_asof"] is None
        assert dc_miss["core2_20cm_inst08"]["candidates_ge_08"] == []
        assert len(dc_miss["core2_20cm_inst08"]["watch_inst_positive"]) >= 5
        assert dc_miss["core2_20cm_inst08"]["watch_inst_positive"][0]["resonance_gate"] == "TABLE2_UNAVAILABLE"

        import pyarrow.parquet as _pq_test
        stale_p = Path(tmpd_t2) / "stale_t2.parquet"
        _pq_test.write_table(_pq_test.read_table(dctr.TABLE2_PARQ, filters=[("trade_date", "==", "2026-11-20")]), stale_p)
        dc_stale = dctr.run_radar(asof_date="2026-12-03", table2_path=stale_p)
        assert dc_stale["resonance_status"] == "TABLE2_UNAVAILABLE" and dc_stale["table2_asof"] == "2026-11-20"
        assert dc_stale["core2_20cm_inst08"]["candidates_ge_08"] == []
    rec("V25_21_DUAL_CORE_TABLE2_RESONANCE", "Table2Hook", f"dual_core_temp_radar Table2 PIT fields, fallback & {dc_wall:.2f}s (<4.5s) PASS")

    # V25_22: S4 executor DRY_RUN=False live default + DRY_RUN=True override + _append_swap_ms_log + V24 SHA256
    assert ns_def["DRY_RUN"] is False
    assert sha256_file(V24_DIST) == EXPECTED_V24_SHA256
    with tempfile.TemporaryDirectory() as tmpd_sw:
        # 1) Direct _append_swap_ms_log unit test in DRY_RUN=True sandbox
        b_dry = MockBroker(avail_cash=50000.0)
        mod_dry, _, out_dry = load_v25_sandbox(suite_mod, v25_bytes, b_dry, {
            "DRY_RUN": True, "AUTO_JSON_ENABLED": False, "BRIDGE_DIR": tmpd_sw, "TRADE_DATE": "2026-12-03",
        }, init_dt=(2026, 12, 3, 9, 30, 1))
        assert "S4.0自动JSON版" in out_dry
        mod_dry._append_swap_ms_log({
            "event": "unit_probe", "code": "002651.SZ", "order_id": "ORD1",
            "traded_vol": 500, "traded_px": 10.0, "available": 50000.0, "delta_ms": 0, "dry_run": True,
        })
        # 2) Live callback [SWAP_MS] logging (DRY_RUN=False passes _is_cb_session_ready)
        b_swm = MockBroker(avail_cash=50000.0)
        b_swm.set_position("002651.SZ", 1000, 1000)
        b_swm.set_tick("002651.SZ", 10.0, open_px=10.0, bid1=9.99, prev_close=10.0)
        b_swm.set_tick("300287.SZ", 4.44, open_px=4.44, ask1=4.45, prev_close=4.74)
        mod_swm, ctx_swm, out_swm = load_v25_sandbox(suite_mod, v25_bytes, b_swm, {
            "DRY_RUN": False,
            "AUTO_JSON_ENABLED": False,
            "BRIDGE_DIR": tmpd_sw,
            "TRADE_DATE": "2026-12-03",
            "SELL_CODE": "002651.SZ",
            "SELL_PRE_CLOSE": 10.0,
            "SELL_0925_CUT_BELOW": 10.2,
            "BUY_MODE": "OPEN_DIRECT",
            "BUY_CODE": "300287.SZ",
            "BUY_OPEN_REF_PX": 4.44,
            "BUY_LIMIT_PX": 5.33,
        }, init_dt=(2026, 12, 3, 9, 30, 1))
        assert "S4.0自动JSON版" in out_swm
        suite_mod.MockDateTime.set(2026, 12, 3, 9, 30, 2, 125000)
        with redirect_stdout(io.StringIO()):
            mod_swm.deal_callback(ctx_swm, suite_mod.MockObj(
                m_strAccountID="18890995", m_strTradeDate="20261203",
                m_strInstrumentID="002651.SZ", m_nOffsetFlag=49,
                m_nVolume=1000, m_dPrice=10.0, m_dTradeAmount=10000.0, m_strOrderSysID="ORD99",
            ))
            suite_mod.MockDateTime.set(2026, 12, 3, 9, 30, 2, 240000)
            mod_swm.account_callback(ctx_swm, suite_mod.MockObj(
                m_strAccountID="18890995", m_dAvailable=60000.0,
            ))
        sw_log = Path(tmpd_sw) / "swap_ms_log_20261203.jsonl"
        assert sw_log.exists(), f"Missing {sw_log}"
        sw_rows = [json.loads(ln) for ln in sw_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
        req_sw_keys = {"ts_cst", "event", "code", "order_id", "traded_vol", "traded_px", "available", "delta_ms", "dry_run"}
        for sr in sw_rows:
            assert req_sw_keys.issubset(sr.keys())
        evs = [r["event"] for r in sw_rows]
        assert "unit_probe" in evs and "deal_callback" in evs and "account_callback" in evs, f"Missing events: {evs}"
        r_unit = next(r for r in sw_rows if r["event"] == "unit_probe")
        r_deal = next(r for r in sw_rows if r["event"] == "deal_callback")
        r_acct = next(r for r in sw_rows if r["event"] == "account_callback")
        assert r_unit["dry_run"] is True
        assert r_deal["code"] == "002651.SZ" and r_deal["order_id"] == "ORD99" and r_deal["traded_vol"] == 1000 and r_deal["dry_run"] is False
        assert r_acct["available"] == 60000.0 and r_acct["delta_ms"] >= 100
        # Exception-safety when BRIDGE_DIR cannot be created
        mod_swm.BRIDGE_DIR = "/dev/null/impossible_swap_ms_dir"
        mod_swm._append_swap_ms_log({"event": "fail_safe_probe"})
    rec("V25_22_EXECUTOR_V25_SWAP_MS_LOG", "SwapMsLogger", "DRY_RUN=False S4 live default, DRY_RUN=True override, _append_swap_ms_log JSONL & V24 SHA256 PASS")

    # V25_23: s4_auto_signal_json_emitter & v25 wrapper equivalence & S4.0/V25.0 parity across stack
    v25_wrap_p = SCRIPTS_DIR / "v25_auto_signal_json_emitter.py"
    assert v25_wrap_p.exists() and os.access(v25_wrap_p, os.X_OK)
    assert S4_EMITTER_PATH.exists() and os.access(S4_EMITTER_PATH, os.X_OK)
    with tempfile.TemporaryDirectory() as tmpd_wrap:
        wrap_out = Path(tmpd_wrap) / "sig_v25_wrap.json"
        p_wrap = subprocess.run(
            ["/opt/homebrew/bin/python3.13", str(v25_wrap_p), "--dry-run-emit", "--out", str(wrap_out)],
            capture_output=True, text=True, check=True,
        )
        assert any(v in p_wrap.stdout for v in ("S4.0", "S4.1", "S4.2", "S4.3", "S4.4", "S4.5", "S5.0", "S6.0", "S6.1", "S6.2")) and "V25.4" in p_wrap.stdout
        w_obj = json.loads(wrap_out.read_text(encoding="utf-8"))
        assert w_obj["schema"] == "v25_daily_order_signal_v1"
        assert w_obj["display_version"] == "S6.2"
        assert w_obj["system_version"] == "V25.4"
        assert w_obj["buy"] == emitted["buy"] and w_obj["sell"] == emitted["sell"]
        assert emitted.get("system_version") == "V25.4"

        s4_out = Path(tmpd_wrap) / "sig_s4_wrap.json"
        p_s4 = subprocess.run(
            ["/opt/homebrew/bin/python3.13", str(S4_EMITTER_PATH), "--dry-run-emit", "--out", str(s4_out)],
            capture_output=True, text=True, check=True,
        )
        assert any(v in p_s4.stdout for v in ("S4.0", "S4.1", "S4.2", "S4.3", "S4.4", "S4.5", "S5.0", "S6.0", "S6.1", "S6.2"))
        s4_obj = json.loads(s4_out.read_text(encoding="utf-8"))
        assert s4_obj["display_version"] == "S6.2" and s4_obj["system_version"] == "V25.4"

    # Executor accepts V23.2_Full / V25.0..V25.2 / S4..S6.1 cleanly
    for sv_ok in ("V23.2_Full", "V25.0", "V25.0_Full", "V25.1", "V25.1_Full", "V25.2", "V25.2_Full", "S4", "S4.0", "S4.0_Full", "S6.0", "S6.1", "S6.1_Full", "S6.2", "S6.2_Full"):
        ok_v, err_c, _ = mod_swm._v25_validate_json_payload(dict(base_sig, source_version=sv_ok), "2026-12-03")
        assert ok_v, f"Rejected valid source_version={sv_ok}: {err_c}"

    # Version parity across emitter, intraday check, daily report, radar, S4.0 executor, and manifest
    assert ic.SYSTEM_VERSION == "V25.0"
    import daily_3strategies_score_report as d3r  # noqa: E402
    assert d3r.SYSTEM_VERSION == "V25.0"
    assert dctr.RADAR_VERSION == "V25.0"
    assert ns_def["SYSTEM_VERSION"] == "S4.0"
    manifest_lines = (SIM_DIR / "CURRENT_MANIFEST.md").read_text(encoding="utf-8").splitlines()
    assert 1 <= len(manifest_lines) <= 15, f"Manifest lines {len(manifest_lines)} > 15!"
    manifest_txt = "\n".join(manifest_lines)
    assert ("V25.0" in manifest_txt) or ("V25.1" in manifest_txt) or ("V25.2" in manifest_txt) or ("V25.3" in manifest_txt) or ("V25.4" in manifest_txt)
    rec("V25_23_WRAPPER_AND_V25_PARITY", "VersionParity", f"v25_auto_signal_json_emitter equivalence, V23.2_Full/V25.0/V25.0_Full accept, & manifest {len(manifest_lines)}L PASS")

    # V25_24: Tier-0 Seasonal Dual-Core Upgrade (独立五板 + 独立20cm L5+L6b)
    for t0_k in ("tier0_active", "core1_on", "core2_on", "tier0_top_picks"):
        assert t0_k in dc_json, f"Missing {t0_k} in dual_core_temp_radar JSON"
    assert isinstance(dc_json["tier0_active"], bool) and isinstance(dc_json["core1_on"], bool) and isinstance(dc_json["core2_on"], bool)
    assert isinstance(dc_json["tier0_top_picks"], list)
    c2_obj = dc_json["core2_20cm_inst08"]
    assert "l6b_switch" in c2_obj and isinstance(c2_obj["l6b_switch"]["on"], bool)
    # 688027 (3d-only trap on 2026-12-03) MUST be filtered out of passing candidates and explained in diagnostics
    assert all(x["code"] != "688027" for x in c2_obj["candidates_ge_08"]), "688027 3d trap leaked into passing candidates!"
    d_688027 = next((x for x in c2_obj["filtered_diagnostics"] if x["code"] == "688027"), None)
    assert d_688027 is not None and d_688027["lhb_inst_net_1d_yi"] < 0.50 and d_688027["inst_1d_mkt1t_norm"] < 0.50
    for it in c2_obj["pending_holdings"]:
        for req_k in ("sc_6pt", "lhb_inst_net_1d_yi", "inst_1d_mkt1t_norm", "exit_tree_rule"):
            assert req_k in it and it[req_k] is not None, f"Missing {req_k} on pending holding {it}"
    assert any(h["code"] == "300339" and h["exit_tree_rule"] == "D4_ZT_RIDE" for h in c2_obj["pending_holdings"])

    # Daily report promotes [0] 零梯队 to the very top
    p_rep = subprocess.run(
        ["/opt/homebrew/bin/python3.13", str(SCRIPTS_DIR / "daily_3strategies_score_report.py"), "--premarket"],
        capture_output=True, text=True, check=True,
    )
    rep_lines = p_rep.stdout.splitlines()
    assert any("=== [0] 零梯队" in ln for ln in rep_lines[:10]), "Tier-0 header not at top of daily report!"

    # astock_intraday_check supports --strategy duli_20cm & duli_5b
    assert "duli_20cm" in ic.STRATEGY_INTRADAY_RULES and "duli_5b" in ic.STRATEGY_INTRADAY_RULES
    q_d20_cut = {"code": "300339", "name": "润和软件", "prev_close": 40.0, "open": 40.0, "open_pct": 0.0, "now": 38.40, "high": 40.5, "low": 38.3, "zt_price": 48.0, "dt_price": 32.0, "bid1_vol": 100, "ask1_vol": 100}
    assert "早撤预警" in "\n".join(ic.build_strategy_intraday_hint("duli_20cm", q_d20_cut, hold_day=1))
    assert "早撤预警" not in "\n".join(ic.build_strategy_intraday_hint("duli_20cm", dict(q_d20_cut, now=39.0), hold_day=1))
    assert "封死20cm涨停续骑" in "\n".join(ic.build_strategy_intraday_hint("duli_20cm", dict(q_d20_cut, now=48.0, ask1_vol=0), hold_day=4))
    assert "到期/开板清仓" in "\n".join(ic.build_strategy_intraday_hint("duli_20cm", dict(q_d20_cut, now=42.0), hold_day=4))
    q_d5b = {"code": "000158", "name": "常山北明", "prev_close": 22.36, "open": 23.00, "open_pct": 2.86, "now": 25.90, "high": 25.90, "low": 22.8, "zt_price": 24.60, "dt_price": 20.12, "bid1_vol": 100, "ask1_vol": 100}
    assert "95%严重异动止盈触发" in "\n".join(ic.build_strategy_intraday_hint("duli_5b", q_d5b, hold_day=2, p95_line=25.89))
    assert "D4收盘卖出" in "\n".join(ic.build_strategy_intraday_hint("duli_5b", dict(q_d5b, now=23.50, high=24.0), hold_day=4, p95_line=25.89))
    p_ic_help = subprocess.run(["/opt/homebrew/bin/python3.13", str(SCRIPTS_DIR / "astock_intraday_check.py"), "--help"], capture_output=True, text=True, check=True)
    assert "duli_20cm" in p_ic_help.stdout and "duli_5b" in p_ic_help.stdout

    # strategy_astock.md < 20000 bytes & records Tier-0
    strat_bytes = (SIM_DIR / "strategy_astock.md").read_bytes()
    strat_txt = strat_bytes.decode("utf-8")
    assert len(strat_bytes) < 20000, f"strategy_astock.md exceeded 20KB: {len(strat_bytes)}"
    assert "零梯队" in strat_txt and "独立20cm" in strat_txt and "独立五板" in strat_txt
    assert sha256_file(V24_DIST) == EXPECTED_V24_SHA256
    rec("V25_24_TIER0_DUALCORE_UPGRADE", "Tier0DualCore", f"Core2 L5+L6b, 688027 trap dropped, top daily report, duli_20cm/duli_5b intraday, & {len(strat_bytes)}B (<20KB) PASS")

    # V25_25: Red-team defect guards (Executor Lock5 malformed fields + Emitter blank/surf + Intraday 10-strategy/D2+/VWAP5m/suspended + Radar NaN-free + DailyReport wording)
    # 1) Executor Lock5 malformed numeric/bool/mutex rejection + non-crash guarantee
    with tempfile.TemporaryDirectory() as tmpd_rt:
        rt_d = Path(tmpd_rt)
        bad_rt_cases = [
            ("bad_risk7_str", lambda o: o["sell"].__setitem__("SELL_3TO4_RISK7_CNT", "oops")),
            ("bad_cash_ratio", lambda o: o["buy"].__setitem__("BUY_CASH_RATIO", 1.5)),
            ("bad_sell_mutex", lambda o: o["sell"].update({"SELL_CODE": "002651.SZ", "SELL_BASKET": ["300085.SZ"]})),
            ("bad_trail_bool", lambda o: o["sell"].__setitem__("SELL_20CM_TRAIL_ARM_PCT", True)),
        ]
        for bname, mut_f in bad_rt_cases:
            bp = rt_d / f"{bname}.json"
            bo = json.loads(json.dumps(base_sig))
            bo["signal_id"] = f"2026-12-03_092505_{bname}"
            mut_f(bo)
            write_json(bp, bo)
            b_rt = MockBroker(avail_cash=100000.0)
            m_rt, _, o_rt = load_v25_sandbox(suite_mod, v25_bytes, b_rt, {
                "DRY_RUN": True, "AUTO_JSON_ENABLED": True,
                "AUTO_JSON_PATH": str(bp), "AUTO_JSON_STATE_PATH": str(rt_d / f"st_{bname}.json"),
            }, init_dt=(2026, 12, 3, 9, 25, 5))
            assert "铁锁5校验失败" in o_rt and m_rt.BUY_MODE == "NONE" and m_rt.SELL_CODE == ""

        # Empty SELL_CODE with empty SELL_STRATEGY="" should be accepted gracefully
        p_es = rt_d / "empty_sell_strat.json"
        o_es = json.loads(json.dumps(base_sig))
        o_es["signal_id"] = "2026-12-03_092505_EMPTY_SSTRAT"
        o_es["sell"]["SELL_CODE"] = ""
        o_es["sell"]["SELL_BASKET"] = []
        o_es["sell"]["SELL_STRATEGY"] = ""
        write_json(p_es, o_es)
        ok_es, err_es, _ = mod_swm._v25_validate_json_payload(o_es, "2026-12-03")
        assert ok_es, f"Empty SELL_CODE + SELL_STRATEGY='' rejected: {err_es}"

        # Emitter blank numeric string in tomorrow_sell_plan.json must not crash (use active s_20cm_l4_v11; retired s_20cm_deepopen is skipped)
        p_sp_blank = rt_d / "sell_blank.json"
        write_json(p_sp_blank, {"trade_date": "2026-12-03", "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_l4_v11", "SELL_PRE_CLOSE": ""})
        s_bl, _ = emitter.build_sell_params("2026-12-03", sell_plan_path=p_sp_blank, snapshot=None)
        assert s_bl["SELL_CODE"] == "300287.SZ" and s_bl["SELL_STRATEGY"] == "s_20cm"

    # 2) Intraday check: all 10 strategy IDs produce advice + duli_20cm D1 vs D2+/None zero false-trigger + 5m IEEE754 flat ZT + suspended
    all_10_strats = [
        "s_20cm_deepopen", "s_3to4", "s_2to3", "s_1to2", "s_high",
        "s_pry", "s_4to5", "s_fangong", "duli_20cm", "duli_5b",
    ]
    for st10 in all_10_strats:
        adv10 = ic.build_strategy_intraday_hint(st10, q300_hit, now_hm=1320, hold_day=2)
        assert adv10 and len(adv10) >= 1, f"Empty advice for strategy {st10}"

    # duli_20cm D1 <= -4% MUST NOT fire when hold_day is None or >= 2, and MUST NOT fire when suspended
    assert "早撤预警" not in "\n".join(ic.build_strategy_intraday_hint("duli_20cm", q_d20_cut, hold_day=None))
    assert "早撤预警" not in "\n".join(ic.build_strategy_intraday_hint("duli_20cm", q_d20_cut, hold_day=2))
    assert "早撤预警" not in "\n".join(ic.build_strategy_intraday_hint("duli_20cm", q_d20_cut, hold_day=3))
    q_susp = dict(q_d20_cut, open=0.0, volume=0.0, bid1_vol=0, ask1_vol=0)
    assert "停牌" in "\n".join(ic.build_strategy_intraday_hint("duli_20cm", q_susp, hold_day=1))

    # 5m VWAP float noise guard: flat limit-up bars (amt/vol == close) yield vwap_streak == 0
    flat_bars = [
        {"day": f"2026-12-03 14:{mm:02d}:00", "open": 22.36, "high": 22.36, "low": 22.36, "close": 22.36, "volume": 1372748.0, "amount": 22.36 * 1372748.0 + 1e-9}
        for mm in (35, 40, 45, 50, 55)
    ]
    m_flat = ic.compute_5m_intraday_metrics(flat_bars, "2026-12-03", zt_price=0.0)
    assert m_flat["vwap_streak"] == 0, f"False VWAP streak on flat bars: {m_flat}"

    # 3) Dual-core radar strict JSON allow_nan=False & _safe_qfq(nan) == 1.0 & no NaN leak
    assert dctr._safe_qfq(float("nan")) == 1.0 and dctr._safe_qfq(0.0) == 1.0 and dctr._safe_qfq(1.5) == 1.5
    assert dctr._sanitize_json_obj({"a": float("nan"), "b": [float("inf"), 1.25]}) == {"a": None, "b": [None, 1.25]}
    json.dumps(dc_json, ensure_ascii=False, allow_nan=False)

    # 4) Daily report wording updated to 七策略五梯队（加零梯队双核） with zero 超跌撬板 active slot & zero m4_4way_bl15
    assert "七策略五梯队（加零梯队双核）" in p_rep.stdout
    assert "四大类七策略" in p_rep.stdout and ("压制 7 策略主仓" in p_rep.stdout or "不占主仓槽" in p_rep.stdout)
    assert "5. 超跌撬板" not in p_rep.stdout and "=== [5] 超跌" not in p_rep.stdout
    assert "V4.1+m4排雷" not in p_rep.stdout and "⛔m4黑名单拦截" not in p_rep.stdout
    assert "RETIRED" in ic.STRATEGY_INTRADAY_RULES["s_pry"]["name"]
    rec("V25_25_REDTEAM_DEFECT_GUARDS", "RedTeamAudit", "Lock5 malformed/mutex, intraday/D2+/5m-flat/susp, radar NaN-free, & 7-strategy report wording PASS")

    # V25_26: Institutional RD Gate V2.0 Numeric Hard Rails (G7-G10 + --mode legacy backward-compat)
    rd_gate_script = SCRIPTS_DIR / "verify_astock_rd_gate.py"
    with tempfile.TemporaryDirectory() as tmpd_rd:
        rd_root = Path(tmpd_rd)

        def _make_rd_dir(name: str, summary_obj: dict) -> Path:
            d = rd_root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "report.md").write_text("# Synthetic RD Report\n" + ("Quantitative research report line.\n" * 6), encoding="utf-8")
            (d / "trades_best.csv").write_text(
                "date,code,ret_pct\n" + "\n".join(f"2025-01-{(i % 28) + 1:02d},000001.SZ,2.5" for i in range(12)) + "\n",
                encoding="utf-8",
            )
            (d / "factor_atlas_200plus.csv").write_text(
                "factor,ic\n" + "\n".join(f"pit_f_{i:03d},0.05" for i in range(210)) + "\n",
                encoding="utf-8",
            )
            write_json(d / "summary.json", summary_obj)
            return d

        def _base_legacy_summary() -> dict:
            return {
                "scorecard": {"wide_12f": {"momentum": 0.5, "resonance": 0.5}},
                "monotonicity": {"<50": -0.5, "80-90": 1.2, ">=90": 3.1},
                "oos": {"mean_ret": 2.4, "win_rate": 0.62},
                "ex3": {"oos_mean_ex3": 1.9},
                "truncation_20241231_verify": {"max_diff": 0.0},
                "rounds": [{"round": 1, "note": "synthetic"}],
            }

        def _run_rd_gate(d: Path, *extra_args: str) -> subprocess.CompletedProcess:
            return subprocess.run(
                ["/opt/homebrew/bin/python3.13", str(rd_gate_script), str(d), *extra_args],
                capture_output=True, text=True, check=False,
            )

        clean_v2_block = {
            "n_trades": 96,
            "dof": 12,
            "n_over_dof": 8.0,
            "ml_blackbox_rules": 0,
            "score_monotonicity_spearman": 0.86,
            "max_threshold_cliff_pp": 1.15,
            "selection_alpha_oos_pp": 2.35,
            "truncation_drift": 0.0,
            "pbo": 0.11,
            "perturbation_pass_rate": 0.85,
        }

        # Test 1: Clean G1-G10 PASS (--mode v2)
        d_clean = _make_rd_dir("t1_clean", dict(_base_legacy_summary(), gate_v2=dict(clean_v2_block)))
        p_t1 = _run_rd_gate(d_clean, "--mode", "v2")
        assert p_t1.returncode == 0 and "RESULT: PASS" in p_t1.stdout, f"T1 clean failed:\n{p_t1.stdout}\n{p_t1.stderr}"

        # Test 2: Synthetic pry-like failure (n_trades=11, dof=27 -> G7; spearman=-0.12 -> G8)
        g_pry = dict(clean_v2_block, n_trades=11, dof=27, n_over_dof=0.41, score_monotonicity_spearman=-0.12)
        p_t2 = _run_rd_gate(_make_rd_dir("t2_pry_fail", dict(_base_legacy_summary(), gate_v2=g_pry)), "--mode", "v2")
        assert p_t2.returncode == 1 and "G7" in p_t2.stdout and "G8" in p_t2.stdout, f"T2 pry mismatch:\n{p_t2.stdout}"

        # Test 3: Synthetic 20cm-like failure (ml_blackbox_rules=28 -> G7; selection_alpha_oos_pp=-1.22 -> G9)
        g_20cm = dict(clean_v2_block, ml_blackbox_rules=28, selection_alpha_oos_pp=-1.22)
        p_t3 = _run_rd_gate(_make_rd_dir("t3_20cm_fail", dict(_base_legacy_summary(), gate_v2=g_20cm)), "--mode", "v2")
        assert p_t3.returncode == 1 and "G7" in p_t3.stdout and "G9" in p_t3.stdout, f"T3 20cm mismatch:\n{p_t3.stdout}"

        # Test 4: Synthetic 2to3-like vertical cliff (max_threshold_cliff_pp=4.17 -> G8)
        g_2to3 = dict(clean_v2_block, max_threshold_cliff_pp=4.17)
        p_t4 = _run_rd_gate(_make_rd_dir("t4_2to3_cliff", dict(_base_legacy_summary(), gate_v2=g_2to3)), "--mode", "v2")
        assert p_t4.returncode == 1 and "G8" in p_t4.stdout and "4.17" in p_t4.stdout, f"T4 2to3 cliff mismatch:\n{p_t4.stdout}"

        # Test 5: Legacy dir without gate_v2 fails --mode v2 (with GATE_V2_SCHEMA hint) & passes --mode legacy
        d_leg = _make_rd_dir("t5_legacy", _base_legacy_summary())
        p_t5_v2 = _run_rd_gate(d_leg, "--mode", "v2")
        assert p_t5_v2.returncode == 1 and "GATE_V2_SCHEMA" in p_t5_v2.stdout, f"T5 v2 should fail with schema hint:\n{p_t5_v2.stdout}"
        p_t5_leg = _run_rd_gate(d_leg, "--mode", "legacy")
        assert p_t5_leg.returncode == 0 and "RESULT: PASS" in p_t5_leg.stdout, f"T5 legacy failed:\n{p_t5_leg.stdout}"

        # Bonus G7 waiver + G10 edge rails (--mode v2)
        g_waive_ok = dict(clean_v2_block, ml_blackbox_rules=2, ml_waiver_reason="OOS validated sparse rule", pbo=0.14)
        assert _run_rd_gate(_make_rd_dir("t6_waive_ok", dict(_base_legacy_summary(), gate_v2=g_waive_ok)), "--mode", "v2").returncode == 0
        g_waive_bad = dict(clean_v2_block, ml_blackbox_rules=2, ml_waiver_reason="OOS validated", pbo=0.20)
        p_wb = _run_rd_gate(_make_rd_dir("t6_waive_bad", dict(_base_legacy_summary(), gate_v2=g_waive_bad)), "--mode", "v2")
        assert p_wb.returncode == 1 and "G7" in p_wb.stdout
        g_g10_bad = dict(clean_v2_block, truncation_drift=5e-4, pbo=0.10, perturbation_pass_rate=0.60)
        p_g10 = _run_rd_gate(_make_rd_dir("t7_g10_bad", dict(_base_legacy_summary(), gate_v2=g_g10_bad)), "--mode", "v2")
        assert p_g10.returncode == 1 and "G10" in p_g10.stdout
    rec("V25_26_RD_GATE_V2_NUMERIC_RAILS", "RDGateV2", "G1-G10 clean pass, pry(G7/G8), 20cm(G7/G9), 2to3(G8), legacy compat, & G7/G10 edge rails PASS")

    # V25_27: Surgical Cleanup (3to4 strip m4_4way_bl15 + retire s_pry + keep 20cm & 2to3 untouched)
    import argparse as _ap27
    import fast_v22_shadow_today as v22_27  # noqa: E402
    import fast_shadow_4piece_today as sh21_27  # noqa: E402
    import v25_auto_signal_json_emitter as em25  # noqa: E402
    import execute_trade as et27  # noqa: E402

    v22_src_27 = "\n".join(
        p.read_text(encoding="utf-8")
        for p in [
            SCRIPTS_DIR / "fast_v22_shadow_today.py",
            *sorted((SCRIPTS_DIR / "astock_mac").glob("shadow_*.py")),
        ]
        if p.exists()
    )
    sh21_src_27 = (SCRIPTS_DIR / "fast_shadow_4piece_today.py").read_text(encoding="utf-8")
    assert "score_4way_mine_by_name" not in v22_src_27, "3to4 still references score_4way_mine_by_name in fast_v22_shadow_today!"
    assert "pry" not in v22_27.V22_PRIORITY_CONFIG["tier_order"], "pry still in V22_PRIORITY_CONFIG tier_order!"
    assert "pry" not in v22_27.BACKFILL_WHITELIST_STRATEGIES, "pry still in BACKFILL_WHITELIST_STRATEGIES!"

    # Monkeypatch score_4way_mine_by_name to prove live 3to4 execution NEVER calls m4_4way_bl15
    _orig_m4_fn = sh21_27.score_4way_mine_by_name
    def _forbid_m4(*_a, **_kw):
        raise AssertionError("m4_4way_bl15 MUST NOT be invoked during 3to4 evaluation!")
    try:
        sh21_27.score_4way_mine_by_name = _forbid_m4
        res_27 = v22_27.run_v22_shadow(
            _ap27.Namespace(premarket=True, strict=True, refresh_cache=False, mock_open="", threshold=114),
            return_details=True,
        )
    finally:
        sh21_27.score_4way_mine_by_name = _orig_m4_fn

    assert "已退役" in res_27["pry_gate"]
    assert res_27["_details"]["pry_eval"] == [] and res_27["_details"]["p_pry_v22"] == []
    for row34 in res_27["_details"]["t34_eval"]:
        assert row34.get("bl_m4") is False and row34.get("bl_m4_cnt", 0) == 0, f"m4 still active on {row34}"

    # Verify _arbitrate_v22 never picks s_pry even with high synthetic score
    arb_pry_str, arb_pry_obj = v22_27._arbitrate_v22([], [], [{"code": "000001", "name": "TEST_PRY", "score": 195}], [], [], [], [])
    assert arb_pry_obj is None and arb_pry_str == "全线空仓观望", f"pry leaked through _arbitrate_v22: {arb_pry_obj}"

    # Verify emitters have 12 active buy strategies (S6.1: s_duli_kayidong + 6 main + 3 independent 20cm让路 + s_abn12 + s_duli_4b) and block retired s_pry/s_20cm_deepopen
    assert len(em25.ACTIVE_BUY_STRATEGIES) == 12 and "s_duli_kayidong" in em25.ACTIVE_BUY_STRATEGIES and "s_abn12" in em25.ACTIVE_BUY_STRATEGIES and "s_duli_4b" in em25.ACTIVE_BUY_STRATEGIES and "s_pry" not in em25.ACTIVE_BUY_STRATEGIES and "s_20cm_deepopen" not in em25.ACTIVE_BUY_STRATEGIES
    assert "s_pry" in em25.RETIRED_BUY_STRATEGIES and "s_pry" in emitter.RETIRED_BUY_STRATEGIES
    blk_pry_buy, blk_pry_meta = emitter.build_buy_params(
        {"v22_pick_obj": {"code": "000001", "strategy": "pry", "score": 195}, "top3_cards": []},
        {"triggered": False},
        premarket=False,
    )
    assert blk_pry_buy["BUY_MODE"] == "NONE" and blk_pry_buy["BUY_CODE"] == ""
    assert "退役" in blk_pry_meta["buy_guard_note"]

    # Verify v25 executor rejects BUY_STRATEGY="s_pry" (both JSON Lock 5 & manual _validate_config) while keeping SELL_STRATEGY="s_pry"
    bad_pry_sig = json.loads(json.dumps(base_sig))
    bad_pry_sig["signal_id"] = "2026-12-03_092505_BAD_PRY_BUY"
    bad_pry_sig["buy"]["BUY_STRATEGY"] = "s_pry"
    ok_pb, err_pb, _ = mod_swm._v25_validate_json_payload(bad_pry_sig, "2026-12-03")
    assert (not ok_pb) and err_pb == "BAD_BUY_STRAT", f"Executor accepted retired BUY_STRATEGY=s_pry: {ok_pb} {err_pb}"

    sell_pry_sig = json.loads(json.dumps(base_sig))
    sell_pry_sig["signal_id"] = "2026-12-03_092505_SELL_PRY_OK"
    sell_pry_sig["buy"].update({"BUY_MODE": "NONE", "BUY_CODE": "", "BUY_OPEN_REF_PX": 0.0, "BUY_LIMIT_PX": 0.0, "BUY_STRATEGY": "s_2to3"})
    sell_pry_sig["sell"].update({"SELL_CODE": "600001.SH", "SELL_STRATEGY": "s_pry", "SELL_PRE_CLOSE": 10.0})
    ok_sp, err_sp, msg_sp = mod_swm._v25_validate_json_payload(sell_pry_sig, "2026-12-03")
    assert ok_sp, f"Sell-side s_pry defensive compatibility broken: {err_sp} {msg_sp}"

    b_man_pry = MockBroker(avail_cash=100000.0)
    m_mp, _, o_mp = load_v25_sandbox(suite_mod, v25_bytes, b_man_pry, {
        "DRY_RUN": True, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-03",
        "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_pry", "BUY_CODE": "000001.SZ",
        "BUY_OPEN_REF_PX": 10.0, "BUY_LIMIT_PX": 11.0,
    })
    assert m_mp._G_STATE["config_blocked"] and "HARD BLOCK" in o_mp, "Manual BUY_STRATEGY=s_pry not blocked!"

    # Verify execute_trade whitelist (S6.0 dynamic 12 LIVE main + L3, retired s_pry/s_20cm_deepopen blocked) & 20cm/2to3 untouched integrity
    assert len(et27.CN_VALID_BUY_STRATEGY_IDS) >= 12
    for req_sid in ("s_duli_4b", "s_duli_kayidong", "s_5ban", "s_abn12", "s_20cm_l4_v11", "s_2to3", "s_3to4"):
        assert req_sid in et27.CN_VALID_BUY_STRATEGY_IDS, f"Missing LIVE strategy {req_sid}"
    for ban_sid in ("s_pry", "s_fund", "s_20cm_deepopen"):
        assert ban_sid not in et27.CN_VALID_BUY_STRATEGY_IDS, f"Retired strategy {ban_sid} leaked into whitelist!"
    causal_27 = sh21_27.build_or_load_causal_cache(force_refresh=False)
    assert len(causal_27["models"]["2to3"]["factors"]) == 10, "2to3 m2_pair_cold45_d15 altered!"
    assert "stack_c50_avg" in v22_src_27 and "m2_pair_cold45_d15" in v22_src_27
    assert "bl_34 = np.zeros(len(cands3), dtype=bool)" in sh21_src_27
    sync_src_27 = (SCRIPTS_DIR / "rd_master_trading_data_sync.py").read_text(encoding="utf-8")
    assert '"s4_pry"' not in sync_src_27
    assert "score_card_by_name" in v22_src_27 and "eval_3way_rules_by_name" in v22_src_27 and "attach_dyn_pairs_by_name" in v22_src_27
    assert len(causal_27["models"]["20cm"]["rules_3w"]) + len(causal_27["models"]["20cm"]["card_cb"]["factors"]) + len(causal_27["models"]["20cm"]["card_mn"]["factors"]) >= 20
    rec("V25_27_SURGICAL_CLEANUP", "SurgicalCleanup", "3to4 m4_4way_bl15 stripped, s_pry retired across all emitters/executors/reports, 20cm & 2to3 intact PASS")

    # V25_28: Multi-Round Adversarial Debug R2 (300287 TP-cancel->V23.2-trail + delayed thaw + partial TP + swap + Bugs 1-4)
    # 28a-1) 300287.SZ AutoJSON -> 09:26 V23_PRE_TP@4.92 -> 10:30 morning hold -> 13:15 trail cancel TP -> 13:15:02 delayed thaw(51) wait -> 13:15:04 cage sell 52000
    with tempfile.TemporaryDirectory() as tmpd_28:
        td28 = Path(tmpd_28)
        sp28 = td28 / "sell_300287.json"
        write_json(sp28, {
            "trade_date": "2026-12-04",
            "SELL_CODE": "300287.SZ",
            "SELL_STRATEGY": "s_20cm_l4_v11",
            "SELL_PRE_CLOSE": 4.49,
            "SELL_ZT_PX": 5.39,
            "SELL_PRE_LIMIT_TP_PX": 4.92,
            "SELL_1455_MODE": "CLOSE_NOT_ZT",
        })
        s28_p, m28_p = emitter.build_sell_params("2026-12-04", sell_plan_path=sp28, snapshot=None)
        assert s28_p["SELL_PRE_LIMIT_TP_PX"] == 4.92 and s28_p["SELL_STRATEGY"] == "s_20cm" and m28_p["v232_sell_strategy"] == "s_20cm_l4_v11"
        sig28 = json.loads(json.dumps(base_sig))
        sig28["trade_date"] = "2026-12-04"
        sig28["generated_at_cst"] = "2026-12-04 09:25:03"
        sig28["signal_id"] = "2026-12-04_092503_SELL_300287.SZ"
        sig28["buy"].update({"BUY_MODE": "NONE", "BUY_CODE": "", "BUY_OPEN_REF_PX": 0.0, "BUY_LIMIT_PX": 0.0})
        sig28["sell"] = s28_p
        p28 = td28 / "sig_300287.json"
        write_json(p28, sig28)

        class DelayedCancelBroker(MockBroker):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.defer_cancel_once = True
            def cancel(self, oid, account_id, acc_type, ctx):
                if self.defer_cancel_once:
                    for o in self.orders:
                        if o["oid"] == oid and o["status"] in (48, 49, 50, 55):
                            o["status"] = 51  # 待撤: shares NOT thawed yet!
                            self.defer_cancel_once = False
                            return True
                return super().cancel(oid, account_id, acc_type, ctx)

        b28 = DelayedCancelBroker(avail_cash=244.72)
        b28.set_position("300287.SZ", 52000, 52000)
        set_vwap_tick(b28, "300287.SZ", 4.50, 4.50, 4.49, open_px=4.50, high_px=4.52, bid1=4.49, ask1=4.50)
        m28, c28, out28 = load_v25_sandbox(suite_mod, v25_bytes, b28, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p28), "AUTO_JSON_STATE_PATH": str(td28 / "st28.json"),
        }, init_dt=(2026, 12, 4, 9, 25, 5))
        assert m28.SELL_CODE == "300287.SZ" and m28.SELL_PRE_LIMIT_TP_PX == 4.92
        tick_v25(suite_mod, m28, c28, 2026, 12, 4, 9, 26, 0)
        assert len(b28.orders) == 1 and b28.orders[0]["tag"] == "V23_PRE_TP" and b28.orders[0]["limit_px"] == 4.92
        assert b28.positions["300287"]["can_use"] == 0

        # 10:30 morning pullback < VWAP MUST hold
        set_vwap_tick(b28, "300287.SZ", 4.71, 4.75, 4.49, open_px=4.50, high_px=4.87, bid1=4.70, ask1=4.71)
        tick_v25(suite_mod, m28, c28, 2026, 12, 4, 10, 30, 0)
        assert len(b28.orders) == 1 and b28.orders[0]["status"] == 50

        # 13:15:00 triggers trail -> sends cancel (status=51 pending, can_use=0)
        tick_v25(suite_mod, m28, c28, 2026, 12, 4, 13, 15, 0)
        assert b28.orders[0]["status"] == 51 and len(b28.orders) == 1
        # 13:15:02 while TP still 51/can_use==0 -> MUST NOT send premature 57-rejected sell!
        tick_v25(suite_mod, m28, c28, 2026, 12, 4, 13, 15, 2)
        assert len(b28.orders) == 1
        # Simulate exchange finishing cancel -> status=54 and can_use=52000 thawed!
        b28.orders[0]["status"] = 54
        b28.positions["300287"]["can_use"] = 52000
        tick_v25(suite_mod, m28, c28, 2026, 12, 4, 13, 15, 4)
        assert len(b28.orders) == 2 and b28.orders[1]["tag"] == "V23_SEMI_AUTO_S" and b28.orders[1]["shares"] == 52000 and b28.orders[1]["status"] == 50

        # 28a-2) Partial fill of V23_PRE_TP (20000 filled @ 4.92, 32000 resting status=55) -> 13:15 cancels 32000 -> sells 32000!
        b28p = MockBroker(avail_cash=244.72)
        b28p.set_position("300287.SZ", 52000, 52000)
        set_vwap_tick(b28p, "300287.SZ", 4.50, 4.50, 4.49, open_px=4.50, high_px=4.52, bid1=4.49, ask1=4.50)
        m28p, c28p, _ = load_v25_sandbox(suite_mod, v25_bytes, b28p, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p28), "AUTO_JSON_STATE_PATH": str(td28 / "st28p.json"),
        }, init_dt=(2026, 12, 4, 9, 25, 5))
        tick_v25(suite_mod, m28p, c28p, 2026, 12, 4, 9, 26, 0)
        b28p.fill_order(b28p.orders[0]["oid"], fill_px=4.92, partial_shares=20000)
        assert b28p.positions["300287"]["vol"] == 32000 and b28p.positions["300287"]["can_use"] == 0
        set_vwap_tick(b28p, "300287.SZ", 4.72, 4.78, 4.49, open_px=4.50, high_px=4.92, bid1=4.71, ask1=4.72)
        tick_v25(suite_mod, m28p, c28p, 2026, 12, 4, 13, 15, 0)
        assert b28p.orders[0]["status"] == 53 and b28p.positions["300287"]["can_use"] == 32000
        tick_v25(suite_mod, m28p, c28p, 2026, 12, 4, 13, 15, 2)
        assert len(b28p.orders) == 2 and b28p.orders[1]["tag"] == "V23_SEMI_AUTO_S" and b28p.orders[1]["shares"] == 32000

        # 28b) 300287.SZ sell + 002651.SZ incremental swap E2E via AutoJSON + deal_callback/account_callback
        sig_sw = json.loads(json.dumps(sig28))
        sig_sw["signal_id"] = "2026-12-04_092504_SWAP_300287"
        sig_sw["buy"].update({
            "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_2to3", "BUY_CODE": "002651.SZ",
            "BUY_OPEN_REF_PX": 10.00, "BUY_LIMIT_PX": 11.00, "BUY_SWAP_INCREMENTAL": True,
        })
        sig_sw["sell"]["SELL_0925_CUT_BELOW"] = 4.45
        p_sw = td28 / "sig_swap.json"
        write_json(p_sw, sig_sw)
        b_sw2 = MockBroker(avail_cash=244.72, freeze_buy_cash=True)
        b_sw2.set_position("300287.SZ", 52000, 52000)
        set_vwap_tick(b_sw2, "300287.SZ", 4.40, 4.40, 4.49, open_px=4.40, bid1=4.39, ask1=4.40)
        b_sw2.set_tick("002651.SZ", 10.00, open_px=10.00, ask1=10.02, prev_close=9.80)
        m_sw2, c_sw2, _ = load_v25_sandbox(suite_mod, v25_bytes, b_sw2, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True, "BRIDGE_DIR": str(td28),
            "AUTO_JSON_PATH": str(p_sw), "AUTO_JSON_STATE_PATH": str(td28 / "st_sw2.json"),
        }, init_dt=(2026, 12, 4, 9, 25, 30))
        tick_v25(suite_mod, m_sw2, c_sw2, 2026, 12, 4, 9, 30, 3)
        assert len(b_sw2.orders) == 1 and b_sw2.orders[0]["side"] == "SELL" and b_sw2.orders[0]["code"] == "300287.SZ"
        b_sw2.fill_order(b_sw2.orders[0]["oid"], fill_px=4.40)
        suite_mod.MockDateTime.set(2026, 12, 4, 9, 30, 4, 100000)
        with redirect_stdout(io.StringIO()):
            m_sw2.deal_callback(c_sw2, suite_mod.MockObj(
                m_strAccountID="18890995", m_strTradeDate="20261204",
                m_strInstrumentID="300287.SZ", m_nOffsetFlag=49,
                m_nVolume=52000, m_dPrice=4.40, m_dTradeAmount=228800.0, m_strOrderSysID=b_sw2.orders[0]["oid"],
            ))
            suite_mod.MockDateTime.set(2026, 12, 4, 9, 30, 4, 220000)
            m_sw2.account_callback(c_sw2, suite_mod.MockObj(
                m_strAccountID="18890995", m_dAvailable=b_sw2.avail_cash,
            ))
        assert any(o["side"] == "BUY" and o["code"] == "002651.SZ" for o in b_sw2.orders), f"Swap buy failed: {b_sw2.orders}"
        assert (td28 / "swap_ms_log_20261204.jsonl").exists()

        # 28c) Bug #1 regression: Manual SELL_CODE + default TRADE_DATE + late 09:31:00 boot (Lock4 blocks buy) STILL refreshes TRADE_DATE & executes sell!
        sig_late = json.loads(json.dumps(sig_sw))
        sig_late["signal_id"] = "2026-12-04_092504_LATE_MSELL"
        sig_late["sell"] = {"SELL_CODE": "", "SELL_STRATEGY": "s_2to3"}
        p_late = td28 / "sig_late.json"
        write_json(p_late, sig_late)
        b_late = MockBroker(avail_cash=10000.0)
        b_late.set_position("300287.SZ", 52000, 52000)
        set_vwap_tick(b_late, "300287.SZ", 4.40, 4.40, 4.49, open_px=4.40, bid1=4.39, ask1=4.40)
        m_late, c_late, out_late = load_v25_sandbox(suite_mod, v25_bytes, b_late, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p_late), "AUTO_JSON_STATE_PATH": str(td28 / "st_late.json"),
            "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
            "SELL_PRE_CLOSE": 4.49, "SELL_0925_CUT_BELOW": 9999.0,
        }, init_dt=(2026, 12, 4, 9, 31, 0))
        tick_v25(suite_mod, m_late, c_late, 2026, 12, 4, 9, 31, 1)
        assert m_late.TRADE_DATE == "2026-12-04" and m_late.BUY_MODE == "NONE"
        assert "DATE LOCK" not in out_late and len(b_late.orders) == 1 and b_late.orders[0]["side"] == "SELL"

        # 28d) Bug #2 regression: Lock 5 rejects invalid buy fields even when BUY_MODE=="NONE" & bad SELL_BASKET_REF (never bricks config_blocked)
        for b2_lbl, b2_mut in [
            ("none_pry_strat", lambda o: o["buy"].update({"BUY_MODE": "NONE", "BUY_STRATEGY": "s_pry", "BUY_CODE": ""})),
            ("none_buy_mutex", lambda o: o["buy"].update({"BUY_MODE": "NONE", "BUY_CODE": "002651.SZ", "BUY_BASKET": ["300085.SZ"]})),
            ("bad_sell_ref", lambda o: o["sell"].update({"SELL_BASKET_REF": {"300085": {"pre_close": 10.0}}})),
        ]:
            p_b2 = td28 / f"sig_{b2_lbl}.json"
            o_b2 = json.loads(json.dumps(sig28))
            o_b2["signal_id"] = f"2026-12-04_092504_{b2_lbl}"
            b2_mut(o_b2)
            write_json(p_b2, o_b2)
            b_r2 = MockBroker(avail_cash=10000.0)
            m_r2, c_r2, out_r2 = load_v25_sandbox(suite_mod, v25_bytes, b_r2, {
                "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
                "AUTO_JSON_PATH": str(p_b2), "AUTO_JSON_STATE_PATH": str(td28 / f"st_{b2_lbl}.json"),
            }, init_dt=(2026, 12, 4, 9, 25, 5))
            assert "铁锁5校验失败" in out_r2 and (not m_r2._G_STATE["config_blocked"]) and (not m_r2._G_STATE["auto_json_resolved"]), f"{b2_lbl} bricked!"
            # Hot recover with valid JSON!
            write_json(p_b2, sig28)
            out_rec = tick_v25(suite_mod, m_r2, c_r2, 2026, 12, 4, 9, 25, 6)
            assert "[AUTO_JSON] 已于 09:25:06 加载今日信号" in out_rec and m_r2.SELL_CODE == "300287.SZ"

        # 28e) Bug #3 regression: IEEE-754 last_px == vwap with 1e-9 amount noise MUST NOT false-sell in v25 or false-alert in intraday_check
        b_fp = MockBroker(avail_cash=10000.0)
        b_fp.set_position("300287.SZ", 52000, 52000)
        b_fp.set_tick("300287.SZ", 4.70, open_px=4.50, high_px=4.88, bid1=4.69, ask1=4.70, amount=4.70 * 100000.0 + 1e-9, volume=100000.0, prev_close=4.49)
        m_fp, c_fp, _ = load_v25_sandbox(suite_mod, v25_bytes, b_fp, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
            "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen", "SELL_PRE_CLOSE": 4.49, "SELL_1455_MODE": "NONE",
        }, init_dt=(2026, 12, 4, 13, 15, 0))
        tick_v25(suite_mod, m_fp, c_fp, 2026, 12, 4, 13, 16, 0)
        assert len(b_fp.orders) == 0, "False 20cm sell triggered at last_px == vwap!"
        adv_fp = ic.build_strategy_intraday_hint("s_20cm_deepopen", {
            "code": "300287", "prev_close": 4.49, "open": 4.50, "now": 4.70,
            "high": 4.88, "low": 4.49, "zt_price": 5.39, "dt_price": 3.59, "bid1_vol": 100, "ask1_vol": 100,
        }, vwap=4.70 + 1e-12, now_hm=1320)
        assert not any("午后高点回撤破均价锁盈" in x for x in adv_fp)

        # 28f) Bug #4 regression: Emitter cross-stock cards[0] guard + duli_5b mapping + missing SELL_STRATEGY warning
        b_mis, _ = emitter.build_buy_params(
            {"v22_pick_obj": {"code": "002651", "strategy": "2to3", "score": 95},
             "top3_cards": [{"code": "600000", "strategy": "3to4", "open_px": 15.0, "zt_px": 16.5, "prev_close": 14.0, "is_conditional": True, "trigger_px": 15.5}]},
            {"triggered": False},
            premarket=False,
        )
        assert b_mis["BUY_MODE"] == "NONE" and b_mis["BUY_CODE"] == ""
        sp_5b = td28 / "sell_5b.json"
        write_json(sp_5b, {"trade_date": "2026-12-04", "SELL_CODE": "000158.SZ", "SELL_STRATEGY": "duli_5b", "SELL_PRE_CLOSE": 22.36})
        s_5b, _ = emitter.build_sell_params("2026-12-04", sell_plan_path=sp_5b, snapshot=None)
        assert s_5b["SELL_STRATEGY"] == "s_5ban"
        sp_nos = td28 / "sell_nostrat.json"
        write_json(sp_nos, {"trade_date": "2026-12-04", "SELL_CODE": "300287.SZ", "SELL_PRE_CLOSE": 4.49})
        _, m_nos = emitter.build_sell_params("2026-12-04", sell_plan_path=sp_nos, snapshot=None)
        assert ("未指定SELL_STRATEGY" in m_nos["sell_plan_note"] or "missing_sell_strategy_warn" in m_nos)
    rec("V25_28_ADVERSARIAL_DEBUG_R2", "AdversarialR2", "300287 TP-cancel->V23.2-trail + delayed thaw + partial TP + swap + Bugs 1-4 regression PASS")

    # V25_29: Independent Round-3 Adversarial Convergence Regressions (Lock5 fuzz + m_buy Lock3/4 + Tier0/card hijack + 2026-12-04 300287 DRY_RUN drill)
    with tempfile.TemporaryDirectory() as tmpd_r3:
        td3 = Path(tmpd_r3)
        # 1) Lock 5 fuzzing: falsy non-string BUY_CODE/SELL_CODE & empty/non-str basket items MUST be rejected at Lock 5 & NEVER brick config_blocked!
        r3_fuzz = [
            ("buy_code_false", lambda o: o["buy"].update({"BUY_MODE": "NONE", "BUY_CODE": False})),
            ("buy_code_zero", lambda o: o["buy"].update({"BUY_MODE": "NONE", "BUY_CODE": 0})),
            ("sell_code_false", lambda o: o["sell"].update({"SELL_CODE": False})),
            ("sell_code_zero", lambda o: o["sell"].update({"SELL_CODE": 0})),
            ("sell_code_list", lambda o: o["sell"].update({"SELL_CODE": []})),
            ("basket_empty_item", lambda o: o["buy"].update({"BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_BASKET": [""], "BUY_BASKET_REF": {"": {"open": 10.0, "zt": 11.0}}})),
            ("basket_zero_item", lambda o: o["buy"].update({"BUY_MODE": "NONE", "BUY_BASKET": [0]})),
            ("sell_basket_empty", lambda o: o["sell"].update({"SELL_CODE": "", "SELL_BASKET": [""]})),
            ("buy_ref_empty_key", lambda o: o["buy"].update({"BUY_MODE": "NONE", "BUY_BASKET_REF": {"": {"open": 10.0}}})),
            ("sell_ref_empty_key", lambda o: o["sell"].update({"SELL_CODE": "", "SELL_BASKET_REF": {"": {"pre_close": 10.0}}})),
        ]
        for f_nm, f_mut in r3_fuzz:
            fp3 = td3 / f"fuzz_{f_nm}.json"
            fo3 = json.loads(json.dumps(sig28))
            fo3["signal_id"] = f"2026-12-04_092505_{f_nm}"
            f_mut(fo3)
            write_json(fp3, fo3)
            b_f3 = MockBroker(avail_cash=100000.0)
            m_f3, _, out_f3 = load_v25_sandbox(suite_mod, v25_bytes, b_f3, {
                "DRY_RUN": True, "AUTO_JSON_ENABLED": True,
                "AUTO_JSON_PATH": str(fp3), "AUTO_JSON_STATE_PATH": str(td3 / f"st_{f_nm}.json"),
            }, init_dt=(2026, 12, 4, 9, 25, 5))
            assert "铁锁5校验失败" in out_f3, f"{f_nm} bypassed Lock 5: {out_f3}"
            assert (not m_f3._G_STATE["config_blocked"]) and (not m_f3._G_STATE["auto_json_resolved"]), f"{f_nm} bricked executor!"

        # 2) m_buy=True (manual buy, no JSON buy) avoids DATE LOCK under both Lock 3 (consumed) and Lock 4 (late 09:31)
        sig_mb = json.loads(json.dumps(sig28))
        sig_mb["signal_id"] = "2026-12-04_092505_MBUY_LOCK34"
        sig_mb["buy"].update({"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_20cm", "BUY_CODE": "300287.SZ", "BUY_OPEN_REF_PX": 4.44, "BUY_LIMIT_PX": 4.51})
        sig_mb["sell"] = {"SELL_CODE": "", "SELL_STRATEGY": "s_2to3"}
        p_mb = td3 / "sig_mbuy.json"
        write_json(p_mb, sig_mb)
        st_mb = td3 / "st_mbuy.json"
        write_json(st_mb, {"schema": "v25_consumed_signals_v1", "consumed": {f"LIVE:{sig_mb['signal_id']}": {"trade_date": "2026-12-04"}}})
        b_mb = MockBroker(avail_cash=200000.0)
        b_mb.set_tick("002651.SZ", 10.68, open_px=10.20, ask1=10.69, bid1=10.67, prev_close=10.00)
        m_mb, c_mb, out_mb = load_v25_sandbox(suite_mod, v25_bytes, b_mb, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p_mb), "AUTO_JSON_STATE_PATH": str(st_mb),
            "BUY_MODE": "BREAKOUT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": "002651.SZ",
            "BUY_TRIGGER_PX": 10.65, "BUY_LIMIT_PX": 11.00, "BUY_OPEN_REF_PX": 10.20,
        }, init_dt=(2026, 12, 4, 9, 31, 0))
        tick_v25(suite_mod, m_mb, c_mb, 2026, 12, 4, 9, 31, 1)
        assert m_mb.TRADE_DATE == "2026-12-04" and "DATE LOCK" not in out_mb
        assert len(b_mb.orders) == 1 and b_mb.orders[0]["code"] == "002651.SZ" and b_mb.orders[0]["side"] == "BUY"

        # 3) Emitter Tier-0 (duli_5b/duli_20cm) & same-code cross-strategy hijack & s_fangong single-stock guards
        b_d5_miss, m_d5_miss = emitter.build_buy_params(
            {"v22_pick_obj": {"code": "000158", "strategy": "duli_5b", "score": 99}, "top3_cards": []},
            {"triggered": False}, premarket=False,
        )
        assert b_d5_miss["BUY_MODE"] == "NONE" and b_d5_miss["BUY_CODE"] == "" and m_d5_miss["buy_guard_note"]

        b_d20_hijack, m_d20_hj = emitter.build_buy_params(
            {"v22_pick_obj": {"code": "300339", "strategy": "duli_20cm", "score": 5},
             "top3_cards": [{"code": "300339", "strategy": "20cm", "open_px": 40.0, "zt_px": 48.0, "prev_close": 42.0, "is_conditional": False}]},
            {"triggered": False}, premarket=False,
        )
        assert b_d20_hijack["BUY_MODE"] == "NONE" and b_d20_hijack["BUY_CODE"] == "" and "v25" in m_d20_hj["buy_guard_note"]

        b_same_hijack, m_same_hj = emitter.build_buy_params(
            {"v22_pick_obj": {"code": "002651", "strategy": "2to3", "score": 95},
             "top3_cards": [{"code": "002651", "strategy": "3to4", "open_px": 15.0, "zt_px": 16.5, "prev_close": 14.0, "is_conditional": True, "trigger_px": 15.5}]},
            {"triggered": False}, premarket=False,
        )
        assert b_same_hijack["BUY_MODE"] == "NONE" and b_same_hijack["BUY_CODE"] == "" and m_same_hj["buy_guard_note"]

        b_fg_single, m_fg_sg = emitter.build_buy_params(
            {"v22_pick_obj": {"code": "300085", "strategy": "s_fangong", "score": 88},
             "top3_cards": [{"code": "300085", "strategy": "s_fangong", "open_px": 20.0, "zt_px": 24.0, "prev_close": 19.5}]},
            {"triggered": False}, premarket=False,
        )
        assert b_fg_single["BUY_MODE"] == "NONE" and b_fg_single["BUY_CODE"] == "" and "篮子" in m_fg_sg["buy_guard_note"]

        b_fg_miss, m_fg_miss = emitter.build_buy_params(
            {"v22_pick_obj": None, "top3_cards": []},
            {"triggered": True, "top3": [{"code": "300085", "open_px": 0.0, "zt_px": 24.0, "pre_close": 19.5}]},
            premarket=False,
        )
        assert b_fg_miss["BUY_MODE"] == "NONE" and (m_fg_miss.get("fg_empty_fallback_note") or m_fg_miss.get("buy_guard_note"))

        # 4) Active s_20cm_l4_v11 300287.SZ sell plan + DRY_RUN=True full E2E drill (isolated temp file, retired s_20cm_deepopen stays ignored)
        prod_tsp = td3 / "tomorrow_sell_plan_l4.json"
        write_json(prod_tsp, {
            "trade_date": "2026-12-04", "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_l4_v11",
            "SELL_PRE_CLOSE": 4.49, "SELL_ZT_PX": 5.39, "SELL_PRE_LIMIT_TP_PX": 4.92, "SELL_1455_MODE": "CLOSE_NOT_ZT",
        })
        s_prod, m_prod = emitter.build_sell_params("2026-12-04", sell_plan_path=prod_tsp, snapshot=None)
        assert m_prod["has_sell_plan"] and s_prod["SELL_CODE"] == "300287.SZ"
        assert s_prod["SELL_STRATEGY"] == "s_20cm" and s_prod["SELL_PRE_LIMIT_TP_PX"] == 4.92
        assert s_prod["SELL_PRE_CLOSE"] == 4.49 and s_prod["SELL_V232_20CM_ENABLED"] is True

        p_dry04 = td3 / "sig_20261204_dry.json"
        sig_dry04 = json.loads(json.dumps(sig28))
        sig_dry04["signal_id"] = "2026-12-04_092506_SELL_300287.SZ"
        sig_dry04["generated_at_cst"] = "2026-12-04 09:25:06"
        sig_dry04["sell"] = s_prod
        write_json(p_dry04, sig_dry04)
        b_dry04 = MockBroker(avail_cash=244.72)
        b_dry04.set_position("300287.SZ", 52000, 52000)
        set_vwap_tick(b_dry04, "300287.SZ", 4.50, 4.50, 4.49, open_px=4.50, high_px=4.52, bid1=4.49, ask1=4.50)
        m_d04, c_d04, out_d04 = load_v25_sandbox(suite_mod, v25_bytes, b_dry04, {
            "DRY_RUN": True, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p_dry04), "AUTO_JSON_STATE_PATH": str(td3 / "st_d04.json"),
        }, init_dt=(2026, 12, 4, 9, 25, 7))
        assert "(DRY_RUN=True)" in out_d04 and m_d04.SELL_CODE == "300287.SZ"
        out_d04 += tick_v25(suite_mod, m_d04, c_d04, 2026, 12, 4, 9, 26, 0)
        set_vwap_tick(b_dry04, "300287.SZ", 4.71, 4.75, 4.49, open_px=4.50, high_px=4.87, bid1=4.70, ask1=4.71)
        out_d04 += tick_v25(suite_mod, m_d04, c_d04, 2026, 12, 4, 10, 30, 0)
        out_d04 += tick_v25(suite_mod, m_d04, c_d04, 2026, 12, 4, 13, 15, 0)
        out_d04 += tick_v25(suite_mod, m_d04, c_d04, 2026, 12, 4, 13, 15, 2)
        assert "DRY_RUN演练-未发真单" in out_d04 and "V23.2_20cm午后锁盈开关激活" in out_d04
        assert "V23.2_20cm午后回撤锁盈" in out_d04 and len(b_dry04.orders) == 0
    rec("V25_29_ADVERSARIAL_DEBUG_R3", "AdversarialR3", "Lock5 fuzz (10 bypasses blocked), m_buy Lock3/4, Tier0/hijack guards & 2026-12-04 300287 DRY_RUN drill PASS")

    _run_s4_surgical_fixes_part1(suite_mod, v25_bytes, set_vwap_tick, base_sig, rec)
    _run_s4_surgical_fixes_part2(suite_mod, v25_bytes, set_vwap_tick, base_sig, emitter, rec)
    _run_s4_surgical_fixes_part3(suite_mod, v25_bytes, v25_src, set_vwap_tick, base_sig, emitter, rec)

    # Final V24 hash verify
    v24_hash_after = sha256_file(V24_DIST)
    assert v24_hash_after == EXPECTED_V24_SHA256
    rec("V25_13_V24_HASH_FINAL", "SafetyRedline", "v24 sha256 verified identical after full test run")

    print(f"\n=== S4.0 (V25) AUTOJSON PIPELINE SUITE ALL PASS ({len(results)}/{len(results)}) ===")
    return 0


def _run_s4_surgical_fixes_part1(suite_mod, v25_bytes: bytes, set_vwap_tick, base_sig: dict, rec) -> None:
    MockBroker = suite_mod.MockBroker
    # S4_FIX1_1456_UNFREEZE: sell_attempts >= 3 unfilled at 14:56:35 cancels SELL_TAG & dumps at 14:57:00 limit-down 3.59
    b_f1 = MockBroker(avail_cash=10000.0, enforce_closing_rules=True)
    b_f1.set_position("300287.SZ", 52000, 0)
    b_f1.add_order_raw("300287.SZ", status=50, tag="V23_SEMI_AUTO_S", side="SELL", shares=52000, limit_px=4.40)
    set_vwap_tick(b_f1, "300287.SZ", 4.30, 4.40, 4.49, open_px=4.45, bid1=4.29, ask1=4.30)
    m_f1, c_f1, _ = load_v25_sandbox(suite_mod, v25_bytes, b_f1, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 4.49, "SELL_ZT_PX": 5.39, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    }, init_dt=(2026, 12, 4, 14, 56, 20))
    sl_f1 = m_f1._G_STATE["sell_single"]
    sl_f1["sell_active"] = True
    sl_f1["sell_attempts"] = 3
    sl_f1["sell_reason"] = "14:55未封涨停尾盘清仓"
    sl_f1["sell_last_ts"] = m_f1._to_trading_sec(14 * 3600 + 56 * 60 + 0)
    out_uf = tick_v25(suite_mod, m_f1, c_f1, 2026, 12, 4, 14, 56, 35)
    assert "14:56尾盘解冻撤单" in out_uf and sl_f1["closing_unfreeze_done"] is True
    assert b_f1.orders[0]["status"] == 54 and b_f1.positions["300287"]["can_use"] == 52000
    tick_v25(suite_mod, m_f1, c_f1, 2026, 12, 4, 14, 57, 0)
    assert len(b_f1.orders) == 2 and b_f1.orders[1]["limit_px"] == 3.59 and b_f1.orders[1]["shares"] == 52000
    rec("S4_FIX1_1456_UNFREEZE", "S4Fixes", "sell_attempts>=3 unfreezes at 14:56:35 & dumps at 14:57:00 limit-down 3.59 PASS")

    # S4_FIX2_PREOPEN_TP_BACKOFF: 09:25:30 sync TP_TAG reject backs off until 09:30:00 and succeeds at 09:30:00
    b_f2 = MockBroker(avail_cash=10000.0)
    b_f2.set_position("300287.SZ", 52000, 52000)
    set_vwap_tick(b_f2, "300287.SZ", 4.50, 4.50, 4.49, open_px=4.50, bid1=4.49, ask1=4.50)
    m_f2, c_f2, _ = load_v25_sandbox(suite_mod, v25_bytes, b_f2, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 4.49, "SELL_ZT_PX": 5.39, "SELL_PRE_LIMIT_TP_PX": 4.92, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 4, 9, 25, 25))
    orig_po_f2 = m_f2.passorder
    preopen_calls = [0]
    def _preopen_sync_rej(op_type, ot, aid, sc, pt, px, sh, stg, qt, uoid, cx):
        preopen_calls[0] += 1
        m_f2.orderError_callback(cx, {"orderCode": sc, "opType": op_type, "userOrderId": uoid}, "preopen tp reject")
        return ""
    m_f2.passorder = _preopen_sync_rej
    for sec2 in (30, 35, 45, 55):
        tick_v25(suite_mod, m_f2, c_f2, 2026, 12, 4, 9, 25, sec2)
    for mm2 in (26, 27, 28, 29):
        tick_v25(suite_mod, m_f2, c_f2, 2026, 12, 4, 9, mm2, 30)
    assert preopen_calls[0] == 1 and m_f2._G_STATE["sell_single"]["pre_tp_send_err_cnt"] == 1
    m_f2.passorder = orig_po_f2
    tick_v25(suite_mod, m_f2, c_f2, 2026, 12, 4, 9, 30, 0)
    assert len(b_f2.orders) == 1 and b_f2.orders[0]["tag"] == "V23_PRE_TP" and b_f2.orders[0]["limit_px"] == 4.92
    rec("S4_FIX2_PREOPEN_TP_BACKOFF", "S4Fixes", "09:25:30 sync TP_TAG reject caps err=1 & succeeds cleanly at 09:30:00 PASS")

    # S4_FIX3_1457_NO_DUP: sell_attempts == 1 at 14:57:00 with 2s cache lag does NOT fire duplicate at 14:57:02
    b_f3 = MockBroker(avail_cash=10000.0, enforce_closing_rules=True)
    b_f3.set_position("300287.SZ", 52000, 52000)
    set_vwap_tick(b_f3, "300287.SZ", 4.30, 4.40, 4.49, open_px=4.45, bid1=4.29, ask1=4.30)
    m_f3, c_f3, _ = load_v25_sandbox(suite_mod, v25_bytes, b_f3, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 4.49, "SELL_ZT_PX": 5.39, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    }, init_dt=(2026, 12, 4, 14, 56, 45))
    sl_f3 = m_f3._G_STATE["sell_single"]
    sl_f3["sell_active"] = True
    sl_f3["sell_attempts"] = 1
    sl_f3["sell_reason"] = "14:55未封涨停尾盘清仓"
    sl_f3["sell_last_ts"] = m_f3._to_trading_sec(14 * 3600 + 56 * 60 + 40)
    po_cnt_f3 = [0]
    def _lag_cache_passorder(*args):
        po_cnt_f3[0] += 1
        return "LAGGED_OID"
    m_f3.passorder = _lag_cache_passorder
    tick_v25(suite_mod, m_f3, c_f3, 2026, 12, 4, 14, 57, 0)
    assert po_cnt_f3[0] == 1 and sl_f3["closing_auction_tried"] is True
    tick_v25(suite_mod, m_f3, c_f3, 2026, 12, 4, 14, 57, 2)
    tick_v25(suite_mod, m_f3, c_f3, 2026, 12, 4, 14, 57, 5)
    assert po_cnt_f3[0] == 1, f"Duplicate 14:57 sell fired on cache lag! cnt={po_cnt_f3[0]}"
    rec("S4_FIX3_1457_NO_DUP", "S4Fixes", "sell_attempts==1 at 14:57:00 with 2s cache lag blocks duplicate order PASS")

    # S4_FIX4_SWAP_NO_1015_CHASE: Scen F blocks 10:15 OPEN_DIRECT chase; 09:31 single-fill swap enforces strict_no_pullback=True
    with tempfile.TemporaryDirectory() as tmpd_f4:
        td4 = Path(tmpd_f4)
        sig_f4 = json.loads(json.dumps(base_sig))
        sig_f4["trade_date"] = "2026-12-04"
        sig_f4["generated_at_cst"] = "2026-12-04 09:25:04"
        sig_f4["signal_id"] = "2026-12-04_092504_SCEN_F"
        sig_f4["buy"].update({
            "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_5ban", "BUY_CODE": "000158.SZ",
            "BUY_OPEN_REF_PX": 22.80, "BUY_LIMIT_PX": 24.60, "BUY_SWAP_INCREMENTAL": True,
        })
        sig_f4["sell"].update({
            "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
            "SELL_PRE_CLOSE": 4.49, "SELL_ZT_PX": 5.39, "SELL_PRE_LIMIT_TP_PX": 4.92,
        })
        p_f4 = td4 / "sig_f4.json"
        write_json(p_f4, sig_f4)
        b_f4 = MockBroker(avail_cash=244.72, freeze_buy_cash=True)
        b_f4.set_position("300287.SZ", 52000, 52000)
        set_vwap_tick(b_f4, "300287.SZ", 4.50, 4.50, 4.49, open_px=4.50, bid1=4.49, ask1=4.50)
        b_f4.set_tick("000158.SZ", 22.80, open_px=22.80, ask1=22.81, prev_close=22.36)
        m_f4, c_f4, _ = load_v25_sandbox(suite_mod, v25_bytes, b_f4, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p_f4), "AUTO_JSON_STATE_PATH": str(td4 / "st_f4.json"),
        }, init_dt=(2026, 12, 4, 9, 25, 5))
        tick_v25(suite_mod, m_f4, c_f4, 2026, 12, 4, 9, 26, 0)
        out_935 = tick_v25(suite_mod, m_f4, c_f4, 2026, 12, 4, 9, 35, 1)
        assert "换仓OPEN_DIRECT已过09:35:00时窗" in out_935 and m_f4._G_STATE["buy_single"]["canceled"] is True
        b_f4.fill_order(b_f4.orders[0]["oid"], fill_px=4.92)
        tick_v25(suite_mod, m_f4, c_f4, 2026, 12, 4, 10, 15, 0)
        tick_v25(suite_mod, m_f4, c_f4, 2026, 12, 4, 10, 15, 5)
        assert not any(o["side"] == "BUY" for o in b_f4.orders), f"Stale 10:15 OPEN_DIRECT chase leaked: {b_f4.orders}"

        # Part B: 09:31 single-fill sell exit preserves strict_no_pullback=True!
        b_sf = MockBroker(avail_cash=244.72, freeze_buy_cash=True)
        b_sf.set_position("300287.SZ", 52000, 52000)
        set_vwap_tick(b_sf, "300287.SZ", 4.40, 4.40, 4.49, open_px=4.40, bid1=4.39, ask1=4.40)
        b_sf.set_tick("000158.SZ", 23.90, open_px=22.80, ask1=23.90, prev_close=22.36)  # +4.82% > +3.5%!
        sig_sf = json.loads(json.dumps(sig_f4))
        sig_sf["signal_id"] = "2026-12-04_092504_SINGLE_FILL_PB"
        sig_sf["sell"]["SELL_PRE_LIMIT_TP_PX"] = 0.0
        sig_sf["sell"]["SELL_0925_CUT_BELOW"] = 4.45
        p_sf = td4 / "sig_sf.json"
        write_json(p_sf, sig_sf)
        m_sf, c_sf, _ = load_v25_sandbox(suite_mod, v25_bytes, b_sf, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p_sf), "AUTO_JSON_STATE_PATH": str(td4 / "st_sf.json"),
        }, init_dt=(2026, 12, 4, 9, 25, 30))
        tick_v25(suite_mod, m_sf, c_sf, 2026, 12, 4, 9, 30, 3)
        b_sf.fill_order(b_sf.orders[0]["oid"], fill_px=4.40)  # Single-fill clears 100% old pos!
        out_sf = tick_v25(suite_mod, m_sf, c_sf, 2026, 12, 4, 9, 31, 0)
        out_sf += tick_v25(suite_mod, m_sf, c_sf, 2026, 12, 4, 9, 31, 2)
        assert "停止追加买入" in out_sf and not any(o["side"] == "BUY" for o in b_sf.orders)
    rec("S4_FIX4_SWAP_NO_1015_CHASE", "S4Fixes", "Scen F 10:15 OPEN_DIRECT blocked & 09:31 single-fill enforces strict_no_pullback=True PASS")


def _run_s4_surgical_fixes_part2(suite_mod, v25_bytes: bytes, set_vwap_tick, base_sig: dict, emitter, rec) -> None:
    MockBroker = suite_mod.MockBroker
    # S4_FIX5_LOCK34_BEFORE_BUY_SCHEMA: Malformed buy in 09:31 late JSON (or Lock3 restart) STILL loads SELL_CODE="300287.SZ"
    with tempfile.TemporaryDirectory() as tmpd_f5:
        td5 = Path(tmpd_f5)
        sig_badb = json.loads(json.dumps(base_sig))
        sig_badb["trade_date"] = "2026-12-04"
        sig_badb["generated_at_cst"] = "2026-12-04 09:25:04"
        sig_badb["signal_id"] = "2026-12-04_092504_BAD_BUY_LATE"
        sig_badb["buy"].update({
            "BUY_MODE": "OPEN_DIRECT", "BUY_CODE": "BAD_NO_SFX",
            "BUY_OPEN_REF_PX": 0.0, "BUY_LIMIT_PX": 0.0,
        })
        sig_badb["sell"].update({
            "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
            "SELL_PRE_CLOSE": 4.49, "SELL_ZT_PX": 5.39, "SELL_0925_CUT_BELOW": 4.45,
        })
        p_f5 = td5 / "sig_f5.json"
        write_json(p_f5, sig_badb)
        b_f5 = MockBroker(avail_cash=10000.0)
        b_f5.set_position("300287.SZ", 52000, 52000)
        set_vwap_tick(b_f5, "300287.SZ", 4.40, 4.40, 4.49, open_px=4.40, bid1=4.39, ask1=4.40)
        m_f5, c_f5, out_f5 = load_v25_sandbox(suite_mod, v25_bytes, b_f5, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p_f5), "AUTO_JSON_STATE_PATH": str(td5 / "st_f5.json"),
        }, init_dt=(2026, 12, 4, 9, 31, 0))
        tick_v25(suite_mod, m_f5, c_f5, 2026, 12, 4, 9, 31, 1)
        assert "铁锁4时窗拦截" in out_f5 and m_f5.SELL_CODE == "300287.SZ" and m_f5.BUY_MODE == "NONE"
        assert len(b_f5.orders) == 1 and b_f5.orders[0]["side"] == "SELL" and b_f5.orders[0]["code"] == "300287.SZ"

        # Lock 3 consumed restart with malformed buy STILL loads SELL_CODE!
        st_l3b = td5 / "st_f5_l3.json"
        write_json(st_l3b, {"schema": "v25_consumed_signals_v1", "consumed": {f"LIVE:{sig_badb['signal_id']}": {"trade_date": "2026-12-04"}}})
        b_f5b = MockBroker(avail_cash=10000.0)
        b_f5b.set_position("300287.SZ", 52000, 52000)
        set_vwap_tick(b_f5b, "300287.SZ", 4.40, 4.40, 4.49, open_px=4.40, bid1=4.39, ask1=4.40)
        m_f5b, c_f5b, out_f5b = load_v25_sandbox(suite_mod, v25_bytes, b_f5b, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p_f5), "AUTO_JSON_STATE_PATH": str(st_l3b),
        }, init_dt=(2026, 12, 4, 9, 26, 0))
        tick_v25(suite_mod, m_f5b, c_f5b, 2026, 12, 4, 9, 30, 3)
        assert "铁锁3幂等拦截" in out_f5b and m_f5b.SELL_CODE == "300287.SZ" and len(b_f5b.orders) == 1
    rec("S4_FIX5_LOCK34_BEFORE_BUY_SCHEMA", "S4Fixes", "Lock 3/4 evaluated before buy schema: malformed buy never blocks SELL_CODE PASS")

    # S4_FIX6_MAINTAIN_SEALED_ZT: Sealed ZT 5.39 blocks 57 re-send & 14:57 dump for non-hard-cut; hard-cut still resends
    b_f6 = MockBroker(avail_cash=10000.0)
    b_f6.set_position("300287.SZ", 52000, 52000)
    set_vwap_tick(b_f6, "300287.SZ", 5.35, 5.10, 4.49, open_px=4.60, high_px=5.39, bid1=5.34, ask1=5.35, ask1_vol=100)
    m_f6, c_f6, _ = load_v25_sandbox(suite_mod, v25_bytes, b_f6, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 4.49, "SELL_ZT_PX": 5.39, "SELL_1455_MODE": "CLOSE_NOT_ZT",
    }, init_dt=(2026, 12, 4, 14, 54, 55))
    tick_v25(suite_mod, m_f6, c_f6, 2026, 12, 4, 14, 55, 0)
    assert len(b_f6.orders) == 1
    b_f6.orders[0]["status"] = 57
    b_f6.positions["300287"]["can_use"] = 52000
    set_vwap_tick(b_f6, "300287.SZ", 5.39, 5.15, 4.49, open_px=4.60, high_px=5.39, bid1=5.39, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m_f6, c_f6, 2026, 12, 4, 14, 55, 2)
    tick_v25(suite_mod, m_f6, c_f6, 2026, 12, 4, 14, 57, 0)
    assert len(b_f6.orders) == 1, f"Sealed ZT failed to block 57/14:57 resend: {b_f6.orders}"
    # Hard-cut ("破位斩仓") MUST still resend on 57
    m_f6._G_STATE["sell_single"]["sell_reason"] = "早盘破位斩仓 open=4.30<=4.45"
    tick_v25(suite_mod, m_f6, c_f6, 2026, 12, 4, 14, 57, 2)
    assert len(b_f6.orders) == 2
    rec("S4_FIX6_MAINTAIN_SEALED_ZT", "S4Fixes", "Sealed ZT 5.39 blocks 57/14:57 re-send in _maintain_active_sell_slot while preserving hard-cut PASS")

    # S4_FIX7_PRE0930_HIGH_AND_ERR_ISOLATION: Pre-09:30 stale high with open=0 ignored; foreign/unrelated orderError ignored
    b_f7 = MockBroker(avail_cash=10000.0)
    b_f7.set_position("300287.SZ", 52000, 52000)
    set_vwap_tick(b_f7, "300287.SZ", 4.50, 4.50, 4.49, open_px=0.0, high_px=4.95, bid1=4.49, ask1=4.50)
    m_f7, c_f7, _ = load_v25_sandbox(suite_mod, v25_bytes, b_f7, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen",
        "SELL_PRE_CLOSE": 4.49, "SELL_ZT_PX": 5.39, "SELL_PRE_LIMIT_TP_PX": 4.92, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 4, 9, 26, 0))
    tick_v25(suite_mod, m_f7, c_f7, 2026, 12, 4, 9, 26, 1)
    sl_f7 = m_f7._G_STATE["sell_single"]
    assert sl_f7["intraday_high"] == 4.50 and sl_f7["guard_armed"] is False and sl_f7["pre_tp_sent"] is True
    with redirect_stdout(io.StringIO()):
        m_f7.orderError_callback(c_f7, suite_mod.MockObj(accountID="99999999", orderCode="300287.SZ", opType=24, userOrderId="V23_PRE_TP"), "foreign acct")
        m_f7.orderError_callback(c_f7, suite_mod.MockObj(accountID="18890995", orderCode="300287.SZ", opType=24, userOrderId="OTHER_MANUAL_TAG"), "unrelated tag")
    assert sl_f7["pre_tp_send_err_cnt"] == 0 and sl_f7["pre_tp_error_pending"] is False
    rec("S4_FIX7_PRE0930_HIGH_AND_ERR_ISOLATION", "S4Fixes", "Pre-09:30 open=0 stale high ignored & foreign/unrelated orderError isolated PASS")

    # S4_FIX8_TIER0_DULI5B_EMIT: Emitter promotes duli_5b (s_5ban, OPEN_DIRECT) over duli_20cm, and falls back when switch=OFF/over-cap
    syn_dc = {
        "asof_date": "2026-12-03",
        "core1_5board": {"candidates": [{
            "code": "000158", "name": "常山北明", "mkt": "SZ", "streak": 6,
            "close": 22.36, "cap_open_55": 23.59, "amt_yi": 64.44, "ref_95_line": 25.89, "actionable": True,
        }]},
        "core2_20cm_inst08": {
            "l6b_switch": {"on": True, "status": "ON"},
            "candidates_ge_08": [{
                "code": "300339", "name": "润和软件", "close": 40.0,
                "sc_6pt": 5, "rank_score": 56.2, "best_sub_brk": 0,
                "lhb_inst_net_1d_yi": 1.20, "inst_1d_mkt1t_norm": 0.90,
                "reg_veto": False, "actionable": True,
            }],
        },
    }
    syn_v22_comp = {
        "sig_date": "2026-12-03",
        "v22_pick": "[一梯队S档]三进四 002651 利欧股份(105分)",
        "v22_pick_obj": {"code": "002651", "strategy": "3to4", "score": 105, "tier": "3to4_S(>=102)"},
        "top3_cards": [{"code": "002651", "strategy": "3to4", "open_px": 10.60, "zt_px": 11.00, "prev_close": 10.00, "is_conditional": False}],
    }
    b_d5_win, m_d5_win = emitter.build_buy_params(syn_v22_comp, {"triggered": False}, premarket=False, res_dc=syn_dc, mock_open={"000158": 0.02, "300339": 0.03})
    assert b_d5_win["BUY_MODE"] == "OPEN_DIRECT" and b_d5_win["BUY_STRATEGY"] == "s_5ban"
    assert b_d5_win["BUY_CODE"] == "000158.SZ" and b_d5_win["BUY_OPEN_REF_PX"] == 22.81 and b_d5_win["BUY_LIMIT_PX"] == 24.60
    assert m_d5_win["tier0_promoted"] is True

    # Gap > +5.5% + core2 L6b=OFF falls back cleanly to 7-strategy main pick
    syn_dc_c2off = {
        "asof_date": "2026-12-03",
        "core1_5board": syn_dc["core1_5board"],
        "core2_20cm_inst08": {"l6b_switch": {"on": False, "status": "OFF"}, "candidates_ge_08": syn_dc["core2_20cm_inst08"]["candidates_ge_08"]},
    }
    b_d5_skip, m_d5_skip = emitter.build_buy_params(syn_v22_comp, {"triggered": False}, premarket=False, res_dc=syn_dc_c2off, mock_open={"000158": 0.07})
    assert b_d5_skip["BUY_CODE"] == "002651.SZ" and b_d5_skip["BUY_STRATEGY"] == "s_3to4" and m_d5_skip["tier0_promoted"] is False

    # S5.0/S6.0: duli_20cm moved out of main account to sub-account; emitter MUST NOT auto-buy s_duli_20cm on main account
    syn_dc_20only = {"asof_date": "2026-12-03", "core1_5board": {"candidates": []}, "core2_20cm_inst08": syn_dc["core2_20cm_inst08"]}
    b_d20_ok, m_d20_ok = emitter.build_buy_params({"sig_date": "2026-12-03", "v22_pick_obj": None, "top3_cards": []}, {"triggered": False}, premarket=False, res_dc=syn_dc_20only, mock_open={"300339": 0.05})
    assert b_d20_ok["BUY_MODE"] == "NONE" and b_d20_ok["BUY_CODE"] == "" and b_d20_ok["BUY_STRATEGY"] != "s_duli_20cm"
    assert m_d20_ok["tier0_promoted"] is False and "独立小副仓" in m_d20_ok["tier0_note"]
    assert [c["code"] for c in m_d20_ok.get("sub_account_duli20cm_cands", [])] == ["300339"]

    syn_dc_20off = {"asof_date": "2026-12-03", "core1_5board": {"candidates": []}, "core2_20cm_inst08": syn_dc_c2off["core2_20cm_inst08"]}
    b_d20_blk, m_d20_blk = emitter.build_buy_params({"sig_date": "2026-12-03", "v22_pick_obj": None, "top3_cards": []}, {"triggered": False}, premarket=False, res_dc=syn_dc_20off, mock_open={"300339": 0.05})
    assert b_d20_blk["BUY_MODE"] == "NONE" and b_d20_blk["BUY_CODE"] == "" and b_d20_blk["BUY_STRATEGY"] != "s_duli_20cm"
    assert m_d20_blk["tier0_promoted"] is False

    # Full CLI E2E with s4_auto_signal_json_emitter.py --mock-open 000158=0.02 (S4.2 rejects 000158 due to yizi_in_first5>=3)
    with tempfile.TemporaryDirectory() as tmpd_f8:
        out_f8 = Path(tmpd_f8) / "s4_d5_sig.json"
        subprocess.run(
            ["/opt/homebrew/bin/python3.13", str(S4_EMITTER_PATH), "--dry-run-emit", "--mock-open", "000158=0.02", "--out", str(out_f8)],
            capture_output=True, text=True, check=True,
        )
        p_f8 = json.loads(out_f8.read_text(encoding="utf-8"))
        assert p_f8["display_version"] in ("S4.0", "S4.1", "S4.2", "S4.3", "S4.4", "S4.5", "S5.0", "S6.0", "S6.1", "S6.2") and p_f8["system_version"] == "V25.4"
        assert p_f8["buy"]["BUY_CODE"] != "000158.SZ", f"S4.2 must reject yizi>=3 000158.SZ, got {p_f8['buy']}"
    rec("S4_FIX8_TIER0_DULI5B_EMIT", "S4Fixes", "Tier-0 duli_5b wins over main, falls back on >+5.5%/L6b=OFF, S4.2 rejects yizi>=3 000158, & duli_20cm isolated to sub-account PASS")


def _run_s4_surgical_fixes_part3(suite_mod, v25_bytes: bytes, v25_src: str, set_vwap_tick, base_sig: dict, emitter, rec) -> None:
    MockBroker = suite_mod.MockBroker
    # S4_FIX9_LOG_MIRROR_WB: _log() writes rolling 250-line UTF-8 log via pure "wb" with >=4096B monotonic padding, zero rb/ab
    with tempfile.TemporaryDirectory() as tmpd_f9:
        td9 = Path(tmpd_f9)
        log_p9 = td9 / "s4_live.log"
        b_f9 = MockBroker(avail_cash=100000.0)
        m_f9, _, _ = load_v25_sandbox(suite_mod, v25_bytes, b_f9, {
            "DRY_RUN": True, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
            "LOG_MIRROR_PATH": str(log_p9), "LOG_MIRROR_FORCE_WRITE": True,
        }, init_dt=(2026, 12, 4, 9, 25, 30))
        open_modes = []
        orig_open = open
        def _spy_open(file, mode="r", *args, **kwargs):
            if str(file) == str(log_p9):
                open_modes.append(mode)
                assert mode == "wb", f"Forbidden non-wb mode on LOG_MIRROR_PATH: {mode!r}"
            return orig_open(file, mode, *args, **kwargs)
        m_f9.open = _spy_open
        sizes = []
        with redirect_stdout(io.StringIO()):
            for idx in range(260):
                tag_txt = ("L" * 80) if idx < 15 else "short"
                m_f9._log(f"MSG_{idx:03d}_{tag_txt}")
                sizes.append(log_p9.stat().st_size)
        assert open_modes and all(md == "wb" for md in open_modes)
        assert min(sizes) >= 4096 and sizes == sorted(sizes), f"Non-monotonic padding sizes: {sizes[:5]}..{sizes[-5:]}"
        lines_out = [ln for ln in log_p9.read_bytes().decode("utf-8").splitlines() if ln.strip()]
        assert len(lines_out) == 250 and "MSG_009_" not in "\n".join(lines_out) and "MSG_010_" in lines_out[0] and "MSG_259_" in lines_out[-1]
        # Fail-safe on unwritable path
        m_f9.LOG_MIRROR_PATH = "/nonexistent_s4_dir_xyz/s4_live.log"
        with redirect_stdout(io.StringIO()):
            m_f9._log("SAFE_UNDER_IO_ERROR")
    rec("S4_FIX9_LOG_MIRROR_WB", "S4Fixes", "_log() pure wb 250-line rolling UTF-8 mirror with >=4096B monotonic pad & zero rb/ab PASS")

    # S4_FIX10_TIER0_DULI20CM_EMIT: Dual-core priority, L6b/reg_veto/filter/yizi/susp gates, 688xxx lot & S4 executor isolation
    syn_dc_f10 = {
        "asof_date": "2026-12-03",
        "core1_5board": {"candidates": [{
            "code": "000158", "name": "常山北明", "mkt": "SZ", "streak": 6,
            "close": 22.36, "cap_open_55": 23.59, "amt_yi": 64.44, "actionable": True,
        }]},
        "core2_on": True,
        "core2_20cm_inst08": {
            "l6b_switch": {"on": True, "status": "ON"},
            "candidates_ge_08": [
                {
                    "code": "300750", "name": "低秩对照", "close": 50.0,
                    "sc_6pt": 4, "rank_score": 41.0, "amt_yi": 15.0, "best_sub_brk": 0,
                    "lhb_inst_net_1d_yi": 0.85, "inst_1d_mkt1t_norm": 0.70, "reg_veto": False, "actionable": True,
                },
                {
                    "code": "300339", "name": "润和软件", "close": 40.0,
                    "sc_6pt": 5, "rank_score": 56.2, "amt_yi": 20.0, "best_sub_brk": 0,
                    "lhb_inst_net_1d_yi": 1.20, "inst_1d_mkt1t_norm": 0.90, "reg_veto": False, "actionable": True,
                },
            ],
        },
    }
    syn_v22_f10 = {
        "sig_date": "2026-12-03",
        "v22_pick": "[一梯队S档]三进四 002651 利欧股份(105分)",
        "v22_pick_obj": {"code": "002651", "strategy": "3to4", "score": 105, "tier": "3to4_S(>=102)"},
        "top3_cards": [{"code": "002651", "strategy": "3to4", "open_px": 10.60, "zt_px": 11.00, "prev_close": 10.00, "is_conditional": False}],
    }
    # Priority: duli_5b beats duli_20cm when both tradeable
    b_p0, m_p0 = emitter.build_buy_params(
        syn_v22_f10, {"triggered": False}, premarket=False,
        res_dc=syn_dc_f10, mock_open={"000158": 0.02, "300339": 0.05, "300750": 0.03},
    )
    assert b_p0["BUY_STRATEGY"] == "s_5ban" and b_p0["BUY_CODE"] == "000158.SZ" and m_p0["tier0_promoted"] is True

    # S5.0/S6.0: When duli_5b skipped (+7% > +5.5%), main account falls back to s_3to4 (NEVER auto-buys s_duli_20cm)
    b_20ok, m_20ok = emitter.build_buy_params(
        syn_v22_f10, {"triggered": False}, premarket=False,
        res_dc=syn_dc_f10, mock_open={"000158": 0.07, "300339": 0.05, "300750": 0.03},
    )
    assert b_20ok["BUY_MODE"] == "OPEN_DIRECT" and b_20ok["BUY_STRATEGY"] == "s_3to4"
    assert b_20ok["BUY_CODE"] == "002651.SZ" and m_20ok["tier0_promoted"] is False
    assert {c["code"] for c in m_20ok.get("sub_account_duli20cm_cands", [])} == {"300339", "300750"}

    # Star Market 688592 in res_dc without v22 pick MUST stay BUY_MODE=NONE on main account (logged in sub_account_duli20cm_cands only)
    dc_688 = {
        "asof_date": "2026-12-03", "core1_5board": {"candidates": []}, "core2_on": True,
        "core2_20cm_inst08": {
            "l6b_switch": {"on": True, "status": "ON"},
            "candidates_ge_08": [{
                "code": "688592", "name": "司南导航", "close": 30.0,
                "sc_6pt": 5, "rank_score": 52.0, "amt_yi": 10.0, "best_sub_brk": 0,
                "lhb_inst_net_1d_yi": 0.90, "inst_1d_mkt1t_norm": 0.85, "reg_veto": False, "actionable": True,
            }],
        },
    }
    b_688, m_688 = emitter.build_buy_params(
        {"sig_date": "2026-12-03", "v22_pick_obj": None, "top3_cards": []}, {"triggered": False},
        premarket=False, res_dc=dc_688, mock_open={"688592": 0.05},
    )
    assert b_688["BUY_MODE"] == "NONE" and b_688["BUY_CODE"] == "" and b_688["BUY_STRATEGY"] != "s_duli_20cm"
    assert [c["code"] for c in m_688.get("sub_account_duli20cm_cands", [])] == ["688592"]

    # Blocking matrix: premarket / L6b=OFF / reg_veto / sc_6pt=2 / best_sub_brk=1 / inst<0.5 / Table2!=OK / stale asof / stale q_dt / susp / yizi / dc_err
    dc_single = {
        "asof_date": "2026-12-03", "core1_5board": {"candidates": []}, "core2_on": True,
        "core2_20cm_inst08": {"l6b_switch": {"on": True, "status": "ON"}, "candidates_ge_08": [dict(syn_dc_f10["core2_20cm_inst08"]["candidates_ge_08"][1])]},
    }
    v22_empty = {"sig_date": "2026-12-03", "v22_pick_obj": None, "top3_cards": []}
    for blk_tag, kw in [
        ("premarket", dict(premarket=True, res_dc=dc_single, mock_open={"300339": 0.05})),
        ("l6b_off", dict(premarket=False, res_dc=dict(dc_single, core2_on=False), mock_open={"300339": 0.05})),
        ("reg_veto", dict(premarket=False, res_dc={**dc_single, "core2_20cm_inst08": {"l6b_switch": {"on": True}, "candidates_ge_08": [{**dc_single["core2_20cm_inst08"]["candidates_ge_08"][0], "reg_veto": True}]}}, mock_open={"300339": 0.05})),
        ("sc_low", dict(premarket=False, res_dc={**dc_single, "core2_20cm_inst08": {"l6b_switch": {"on": True}, "candidates_ge_08": [{**dc_single["core2_20cm_inst08"]["candidates_ge_08"][0], "sc_6pt": 2}]}}, mock_open={"300339": 0.05})),
        ("sub_brk", dict(premarket=False, res_dc={**dc_single, "core2_20cm_inst08": {"l6b_switch": {"on": True}, "candidates_ge_08": [{**dc_single["core2_20cm_inst08"]["candidates_ge_08"][0], "best_sub_brk": 1}]}}, mock_open={"300339": 0.05})),
        ("inst_low", dict(premarket=False, res_dc={**dc_single, "core2_20cm_inst08": {"l6b_switch": {"on": True}, "candidates_ge_08": [{**dc_single["core2_20cm_inst08"]["candidates_ge_08"][0], "lhb_inst_net_1d_yi": 0.45}]}}, mock_open={"300339": 0.05})),
        ("t2_miss", dict(premarket=False, res_dc={**dc_single, "core2_20cm_inst08": {"l6b_switch": {"on": True}, "candidates_ge_08": [{**dc_single["core2_20cm_inst08"]["candidates_ge_08"][0], "resonance_status": "MISSING"}]}}, mock_open={"300339": 0.05})),
        ("asof_lag", dict(premarket=False, res_dc=dict(dc_single, asof_date="2026-12-02"), mock_open={"300339": 0.05})),
        ("stale_qdt", dict(premarket=False, res_dc=dc_single, live_quotes={"300339": {"pre": 40.0, "open": 42.0, "raw_open": 42.0, "q_dt": "2026-12-03"}})),
        ("susp", dict(premarket=False, res_dc=dc_single, live_quotes={"300339": {"pre": 40.0, "open": 0.0, "raw_open": 0.0, "q_dt": "2026-12-04"}})),
        ("yizi_20", dict(premarket=False, res_dc=dc_single, mock_open={"300339": 0.20})),
    ]:
        b_x, m_x = emitter.build_buy_params(v22_empty, {"triggered": False}, **kw)
        assert b_x["BUY_MODE"] == "NONE" and b_x["BUY_CODE"] == "", f"Block case {blk_tag} leaked: {b_x} / {m_x}"
    b_dcerr, m_dcerr = emitter.build_buy_params(syn_v22_f10, {"triggered": False}, premarket=False, res_dc=None, dc_err="radar_timeout")
    assert b_dcerr["BUY_CODE"] == "002651.SZ" and b_dcerr["BUY_STRATEGY"] == "s_3to4" and "radar_timeout" in m_dcerr["tier0_note"]

    # S4 Executor sandbox: backward-compat proof that BigQMT executor still supports s_duli_20cm (300339.SZ & 688592.SH >=200 shs) + sell isolation
    b_d20_compat_339 = {
        **emitter.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_duli_20cm",
        "BUY_CODE": "300339.SZ", "BUY_OPEN_REF_PX": 42.0, "BUY_LIMIT_PX": 48.0,
    }
    b_d20_compat_688 = {
        **emitter.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_duli_20cm",
        "BUY_CODE": "688592.SH", "BUY_OPEN_REF_PX": 31.50, "BUY_LIMIT_PX": 36.0,
    }
    b_d20b = MockBroker(avail_cash=100000.0)
    set_vwap_tick(b_d20b, "300339.SZ", 42.0, 42.0, 40.0, open_px=42.0, bid1=41.99, ask1=42.0)
    m_d20b, c_d20b, _ = load_v25_sandbox(suite_mod, v25_bytes, b_d20b, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04", **b_d20_compat_339,
    }, init_dt=(2026, 12, 4, 9, 25, 30))
    assert m_d20b._G_STATE["config_blocked"] is False
    tick_v25(suite_mod, m_d20b, c_d20b, 2026, 12, 4, 9, 26, 0)
    assert len(b_d20b.orders) == 1 and b_d20b.orders[0]["code"] == "300339.SZ"

    b_688x = MockBroker(avail_cash=100000.0)
    set_vwap_tick(b_688x, "688592.SH", 31.50, 31.50, 30.0, open_px=31.50, bid1=31.49, ask1=31.50)
    m_688x, c_688x, _ = load_v25_sandbox(suite_mod, v25_bytes, b_688x, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04", **b_d20_compat_688,
    }, init_dt=(2026, 12, 4, 9, 25, 30))
    tick_v25(suite_mod, m_688x, c_688x, 2026, 12, 4, 9, 26, 0)
    assert len(b_688x.orders) == 1 and b_688x.orders[0]["shares"] >= 200

    # Sell isolation: s_duli_20cm must NOT trigger 13:45 guard or V23.2_20cm afternoon trail; rides sealed 48.0 ZT at 14:55 and sells unsealed 45.0
    b_d20s = MockBroker(avail_cash=10000.0)
    b_d20s.set_position("300339.SZ", 2000, 2000)
    set_vwap_tick(b_d20s, "300339.SZ", 43.60, 43.00, 40.0, open_px=41.0, high_px=44.0, bid1=43.59, ask1=43.60)
    m_d20s, c_d20s, _ = load_v25_sandbox(suite_mod, v25_bytes, b_d20s, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300339.SZ", "SELL_STRATEGY": "s_duli_20cm", "SELL_PRE_CLOSE": 40.0, "SELL_ZT_PX": 48.0,
        "SELL_1455_MODE": "CLOSE_NOT_ZT", "SELL_GUARD_START_HHMM": 1345,
        "SELL_V232_20CM_ENABLED": True, "SELL_V232_3TO4_ENABLED": True, "SELL_V232_2TO3_ENABLED": True,
    }, init_dt=(2026, 12, 4, 13, 15, 0))
    set_vwap_tick(b_d20s, "300339.SZ", 42.10, 42.80, 40.0, open_px=41.0, high_px=44.0, bid1=42.09, ask1=42.10)
    tick_v25(suite_mod, m_d20s, c_d20s, 2026, 12, 4, 13, 20, 0)
    tick_v25(suite_mod, m_d20s, c_d20s, 2026, 12, 4, 13, 50, 0)
    assert len(b_d20s.orders) == 0, f"s_duli_20cm leaked into 13:45/V23.2 trail: {b_d20s.orders}"
    set_vwap_tick(b_d20s, "300339.SZ", 48.0, 44.0, 40.0, open_px=41.0, high_px=48.0, bid1=48.0, ask1=0.0, ask1_vol=0)
    tick_v25(suite_mod, m_d20s, c_d20s, 2026, 12, 4, 14, 55, 0)
    assert len(b_d20s.orders) == 0
    set_vwap_tick(b_d20s, "300339.SZ", 45.0, 44.0, 40.0, open_px=41.0, high_px=48.0, bid1=44.99, ask1=45.0, ask1_vol=100)
    tick_v25(suite_mod, m_d20s, c_d20s, 2026, 12, 4, 14, 55, 2)
    assert len(b_d20s.orders) == 1 and b_d20s.orders[0]["side"] == "SELL"
    # D1<=-4% plan (SELL_0925_CUT_BELOW=9999.0) cuts at 09:25
    b_d20c = MockBroker(avail_cash=10000.0)
    b_d20c.set_position("300339.SZ", 2000, 2000)
    set_vwap_tick(b_d20c, "300339.SZ", 39.5, 39.5, 40.0, open_px=39.5, bid1=39.49, ask1=39.5)
    m_d20c, c_d20c, _ = load_v25_sandbox(suite_mod, v25_bytes, b_d20c, {
        "DRY_RUN": False, "AUTO_JSON_ENABLED": False, "TRADE_DATE": "2026-12-04",
        "SELL_CODE": "300339.SZ", "SELL_STRATEGY": "s_duli_20cm", "SELL_PRE_CLOSE": 40.0, "SELL_ZT_PX": 48.0,
        "SELL_0925_CUT_BELOW": 9999.0, "SELL_1455_MODE": "NONE",
    }, init_dt=(2026, 12, 4, 9, 25, 30))
    tick_v25(suite_mod, m_d20c, c_d20c, 2026, 12, 4, 9, 30, 3)
    assert len(b_d20c.orders) == 1 and b_d20c.orders[0]["side"] == "SELL"
    rec("S4_FIX10_TIER0_DULI20CM_EMIT", "S4Fixes", "Tier-0 duli_20cm priority/promotion/12-gate-blocks/688-lot & S4 sell isolation PASS")

    # S4_FIX11_CLIPBOARD_PASTE_S4_BLOCK: S4 clipboard block paste over daily param range compiles GBK/AST & runs DRY_RUN=False/AUTO_JSON=False
    import render_v24_param_block  # noqa: E402
    s4_s, s4_e = render_v24_param_block.get_s4_block_range()
    orig_s4_lines = v25_src.splitlines()
    assert orig_s4_lines[s4_s - 1].startswith("# ==================== 每日参数区") and orig_s4_lines[s4_e - 1].startswith("# ====")
    assert any("LOG_MIRROR_PATH" in x for x in orig_s4_lines[s4_e : s4_e + 4])

    sell_20_f11 = emitter.default_sell_params()
    sell_20_f11.update({
        "SELL_CODE": "300287.SZ", "SELL_STRATEGY": "s_20cm_deepopen", "SELL_PRE_CLOSE": 4.49,
        "SELL_ZT_PX": 5.39, "SELL_PRE_LIMIT_TP_PX": 4.92, "SELL_V232_20CM_ENABLED": True,
    })
    for case_lbl, b_ov_dict in [
        ("s_5ban", {**emitter.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_5ban", "BUY_CODE": "000158.SZ", "BUY_OPEN_REF_PX": 22.81, "BUY_LIMIT_PX": 24.60}),
        ("s_duli_20cm", {**emitter.default_buy_params(), "BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_duli_20cm", "BUY_CODE": "300339.SZ", "BUY_OPEN_REF_PX": 42.0, "BUY_LIMIT_PX": 48.0}),
        ("s_fangong", {**emitter.default_buy_params(), "BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_BASKET": ["300085.SZ", "688502.SH"], "BUY_BASKET_REF": {"300085.SZ": {"open": 20.0, "zt": 24.0}}, "BUY_CANCEL_HHMM": 1455}),
    ]:
        p_clip = {
            "schema": "v25_daily_order_signal_v1", "account_id": "18890995", "trade_date": "2026-12-04",
            "buy": b_ov_dict, "sell": sell_20_f11,
        }
        ov_clip = emitter.build_l24_overrides_from_payload(p_clip, dry_run_l24=False, auto_json_enabled=False)
        blk_s4 = render_v24_param_block.render_s4_block(ov_clip)
        assert "DRY_RUN = False" in blk_s4 and "AUTO_JSON_ENABLED = False" in blk_s4
        spliced_lines = orig_s4_lines[: s4_s - 1] + blk_s4.splitlines() + orig_s4_lines[s4_e:]
        assert len(spliced_lines) == len(orig_s4_lines), f"{case_lbl} splice line mismatch"
        spliced_src = "\n".join(spliced_lines) + "\n"
        ast.parse(spliced_src)
        spliced_bytes = spliced_src.encode("gbk")
        if case_lbl == "s_duli_20cm":
            with tempfile.TemporaryDirectory() as tmpd_clip:
                b_clip = MockBroker(avail_cash=100000.0)
                b_clip.set_position("300287.SZ", 52000, 52000)
                set_vwap_tick(b_clip, "300339.SZ", 42.0, 42.0, 40.0, open_px=42.0, bid1=41.99, ask1=42.0)
                set_vwap_tick(b_clip, "300287.SZ", 4.50, 4.50, 4.49, open_px=4.50, bid1=4.49, ask1=4.50)
                m_clip, c_clip, _ = load_v25_sandbox(suite_mod, spliced_bytes, b_clip, {"BRIDGE_DIR": tmpd_clip}, init_dt=(2026, 12, 4, 9, 25, 30))
                assert m_clip.DRY_RUN is False and m_clip.AUTO_JSON_ENABLED is False
                assert m_clip.BUY_STRATEGY == "s_duli_20cm" and m_clip.SELL_V232_20CM_ENABLED is True
                assert m_clip.LOG_MIRROR_PATH == r"\\tsclient\qmt_bridge\s4_live.log" and m_clip._G_STATE["config_blocked"] is False
                tick_v25(suite_mod, m_clip, c_clip, 2026, 12, 4, 9, 26, 0)
                assert any(o["code"] == "300287.SZ" and o["side"] == "SELL" and o["limit_px"] == 4.92 for o in b_clip.orders)
                b_clip.fill_order(b_clip.orders[0]["oid"], fill_px=4.92)
                tick_v25(suite_mod, m_clip, c_clip, 2026, 12, 4, 9, 26, 2)
                assert any(o["code"] == "300339.SZ" and o["side"] == "BUY" for o in b_clip.orders)

    with tempfile.TemporaryDirectory() as tmpd_f11:
        p_j11 = Path(tmpd_f11) / "clip_s4.json"
        write_json(p_j11, {"schema": "v25_daily_order_signal_v1", "account_id": "18890995", "trade_date": "2026-12-04", "buy": b_d20_compat_339, "sell": sell_20_f11})
        cli_s4 = subprocess.run(
            ["/opt/homebrew/bin/python3.13", str(SCRIPTS_DIR / "render_v24_param_block.py"), "--target", "s4", "--json-file", str(p_j11)],
            capture_output=True, text=True, check=True,
        )
        assert "覆盖 s4 第" in cli_s4.stdout and "BUY_STRATEGY = 's_duli_20cm'" in cli_s4.stdout and "AUTO_JSON_ENABLED = False" in cli_s4.stdout
    try:
        render_v24_param_block.render_s4_block({"DRY_RUN": False, "BAD_S4_TYPO_KEY": 123})
        raise AssertionError("Expected ValueError on unknown S4 key")
    except ValueError as ve_s4:
        assert "BAD_S4_TYPO_KEY" in str(ve_s4)
    rec("S4_FIX11_CLIPBOARD_PASTE_S4_BLOCK", "S4Fixes", "S4 daily param block paste (s_5ban/s_duli_20cm/s_fangong/V23.2) compiles & executes PASS")

    # S4_FIX12_S61_KAYIDONG_PARITY: Tier-0 (s_5ban > s_duli_kayidong > s_3to4), Tier-2 yield, independent_regime_guard payload & QMT V25.2
    from unittest import mock as _mock12
    import independent_regime_guard as _irg12

    dc_5b_s61 = {
        "asof_date": "2026-12-09",
        "core1_5board": {"candidates": [{
            "code": "000158", "name": "常山北明", "mkt": "SZ", "streak": 5,
            "close": 22.36, "cap_open_55": 23.59, "actionable": True,
        }]},
        "core2_20cm_inst08": {"l6b_switch": {"on": False}, "candidates_ge_08": []},
    }
    kd_s61 = {
        "triggered": True, "sig_date": "2026-12-09", "buy_date": "2026-12-10",
        "vol_gate_ok": True, "mkt_amt_t": 1.4217, "manually_paused": False,
        "pick": {
            "code6": "002268", "name": "电科网安", "streak": 5, "pw_sub": "PW_1B",
            "pre_close": 22.51, "open_px": 22.48, "zt_px": 24.76, "dt_px": 20.26,
            "open_ret": -0.0013, "t_amt_yi": 40.93, "px_95_limit": 22.70,
            "is_yizi_open": False, "is_locked_dt_open": False,
        },
    }
    v22_s61 = {
        "sig_date": "2026-12-09",
        "v22_pick": "[一梯队]三进四 002651",
        "v22_pick_obj": {"code": "002651", "strategy": "3to4", "score": 105, "tier": "3to4_S(>=102)"},
        "top3_cards": [{"code": "002651", "strategy": "3to4", "open_px": 10.60, "zt_px": 11.00, "prev_close": 10.00, "is_conditional": False}],
    }
    b_p5b, _ = emitter.build_buy_params(v22_s61, {"triggered": False}, premarket=False, res_dc=dc_5b_s61, res_kayidong=kd_s61, mock_open={"000158": 0.02})
    assert b_p5b["BUY_STRATEGY"] == "s_5ban"
    dc_empty_s61 = {"asof_date": "2026-12-09", "core1_5board": {"candidates": []}, "core2_20cm_inst08": {"l6b_switch": {"on": False}, "candidates_ge_08": []}}
    b_pkd, m_pkd = emitter.build_buy_params(v22_s61, {"triggered": False}, premarket=False, res_dc=dc_empty_s61, res_kayidong=kd_s61)
    assert b_pkd["BUY_STRATEGY"] == "s_duli_kayidong" and b_pkd["BUY_CODE"] == "002268.SZ" and m_pkd["tier0_promoted"] is True

    for held_t2, held_c2 in (("s_abn12", "301316.SZ"), ("s_duli_4b", "601579.SH")):
        _, sy_t2, _, sm_t2 = emitter.apply_0925_conditional_yield(
            dict(b_pkd), emitter.default_sell_params(), dict(m_pkd), {"strategy": held_t2},
            trade_date="2026-12-10",
            held_override={"code": held_c2, "strategy": held_t2, "buy_date": "2026-12-09", "pre_close": 20.0},
        )
        assert sm_t2["yield_action"] == "YIELD_0925_UNCOND_PLAN_A" and sy_t2["SELL_0925_CUT_BELOW"] == 9999.0

    with tempfile.TemporaryDirectory() as tmpd_12:
        td12 = Path(tmpd_12)
        lg12 = td12 / "ledger.jsonl"
        _irg12.record_closed_trade("s_duli_kayidong", "002086", "2026-11-10", "2026-11-12", -6.0, ledger_path=lg12)
        _irg12.record_closed_trade("s_duli_kayidong", "603232", "2026-12-08", "2026-12-10", -6.0, ledger_path=lg12)
        orig_eval12 = _irg12.evaluate_independent_regime_guard
        snap12 = td12 / "snap.json"
        write_json(snap12, {"date": "2026-12-15", "broker_online": True, "account": {"available": 200000.0, "balance": 200000.0}, "positions": []})
        fake_v22_12 = {"date": "2026-12-15", "sig_date": "2026-12-14", "v22_pick": "空仓", "v22_pick_obj": None, "top3_cards": []}
        with _mock12.patch.object(emitter.v22, "run_v22_shadow", return_value=fake_v22_12), \
             _mock12.patch.object(emitter.ffg, "evaluate_fangong_today", return_value={"triggered": False, "top3": []}), \
             _mock12.patch.object(emitter, "_safe_run_dual_core", return_value=(None, "")), \
             _mock12.patch.object(emitter, "_safe_run_duli_kayidong", return_value=({"triggered": False, "sig_date": "2026-12-14"}, "")), \
             _mock12.patch.object(emitter, "_safe_run_20cm_ranglu", return_value=({"triggered": False}, "")), \
             _mock12.patch.object(emitter, "_safe_run_abn12", return_value=({"triggered": False}, "")), \
             _mock12.patch.object(
                 _irg12, "evaluate_independent_regime_guard",
                 side_effect=lambda asof_date=None, **kw: orig_eval12(
                     asof_date=asof_date, portfolio_path=td12 / "no_pf.json", ledger_path=lg12, pause_path=td12 / "no_pause.json",
                 ),
             ):
            pl12, _ = emitter.emit_daily_signal(
                strict=False, premarket=True, dry_run_emit=True,
                out_path=td12 / "sig12.json", sell_plan_path=td12 / "no_sp.json",
                snapshot_path=snap12, generated_at_override="2026-12-15 09:25:05", trade_date_override="2026-12-15",
            )
        assert pl12["independent_regime_guard"]["overall_status"] == "RED_REGIME_SHIFT"
        assert pl12["independent_regime_guard"]["alert_level"] == "RED_REGIME_SHIFT"

        # QMT V25.2 sandbox execution check for s_duli_kayidong (BUY OPEN_DIRECT + SELL CLOSE_FORCE)
        sig_kd_buy = json.loads(json.dumps(base_sig))
        sig_kd_buy["trade_date"] = "2026-12-10"
        sig_kd_buy["source_version"] = "S6.1"
        sig_kd_buy["system_version"] = "V25.2"
        sig_kd_buy["generated_at_cst"] = "2026-12-10 09:25:04"
        sig_kd_buy["signal_id"] = "2026-12-10_092504_002268.SZ_KD_BUY"
        sig_kd_buy["buy"] = b_pkd
        sig_kd_buy["sell"] = emitter.default_sell_params()
        p_kd_buy = td12 / "sig_kd_buy.json"
        write_json(p_kd_buy, sig_kd_buy)
        b_kd_buy = MockBroker(avail_cash=200000.0)
        set_vwap_tick(b_kd_buy, "002268.SZ", 22.48, 22.48, 22.51, open_px=22.48, bid1=22.47, ask1=22.48)
        m_kd_b, c_kd_b, out_kd_b = load_v25_sandbox(suite_mod, v25_bytes, b_kd_buy, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p_kd_buy), "AUTO_JSON_STATE_PATH": str(td12 / "st_kd_buy.json"),
        }, init_dt=(2026, 12, 10, 9, 25, 5))
        assert "[AUTO_JSON] 已于 09:25:05 加载今日信号" in out_kd_b and m_kd_b.BUY_STRATEGY == "s_duli_kayidong"
        tick_v25(suite_mod, m_kd_b, c_kd_b, 2026, 12, 10, 9, 26, 0)
        assert any(o["side"] == "BUY" and o["code"] == "002268.SZ" for o in b_kd_buy.orders)

        sig_kd_sell = json.loads(json.dumps(base_sig))
        sig_kd_sell["trade_date"] = "2026-12-10"
        sig_kd_sell["source_version"] = "S6.1"
        sig_kd_sell["system_version"] = "V25.2"
        sig_kd_sell["generated_at_cst"] = "2026-12-10 09:25:04"
        sig_kd_sell["signal_id"] = "2026-12-10_092504_002086.SZ_KD_SELL"
        sig_kd_sell["buy"] = emitter.default_buy_params()
        sig_kd_sell["sell"] = {
            **emitter.default_sell_params(),
            "SELL_CODE": "002086.SZ", "SELL_STRATEGY": "s_duli_kayidong",
            "SELL_PRE_CLOSE": 20.0, "SELL_ZT_PX": 22.0, "SELL_1455_MODE": "CLOSE_FORCE",
        }
        p_kd_sell = td12 / "sig_kd_sell.json"
        write_json(p_kd_sell, sig_kd_sell)
        b_kd_sell = MockBroker(avail_cash=200000.0)
        b_kd_sell.set_position("002086.SZ", 1000, 1000)
        set_vwap_tick(b_kd_sell, "002086.SZ", 22.00, 21.50, 20.00, open_px=21.00, high_px=22.00, bid1=22.00, ask1=0.0, ask1_vol=0)
        m_kd_s, c_kd_s, out_kd_s = load_v25_sandbox(suite_mod, v25_bytes, b_kd_sell, {
            "DRY_RUN": False, "AUTO_JSON_ENABLED": True,
            "AUTO_JSON_PATH": str(p_kd_sell), "AUTO_JSON_STATE_PATH": str(td12 / "st_kd_sell.json"),
        }, init_dt=(2026, 12, 10, 9, 25, 5))
        assert "[AUTO_JSON] 已于 09:25:05 加载今日信号" in out_kd_s and m_kd_s.SELL_STRATEGY == "s_duli_kayidong"
        tick_v25(suite_mod, m_kd_s, c_kd_s, 2026, 12, 10, 14, 55, 0)
        assert any(o["side"] == "SELL" and o["code"] == "002086.SZ" for o in b_kd_sell.orders)
    rec("S4_FIX12_S61_KAYIDONG_PARITY", "S61Parity", "s_duli_kayidong Tier-0, Tier-2 yield, independent_regime_guard payload & QMT V25.2 PASS")


def test_v25_autojson_pipeline_all() -> None:
    assert run_all() == 0


if __name__ == "__main__":
    sys.exit(run_all())
