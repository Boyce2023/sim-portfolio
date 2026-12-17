#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
v231_auto_signal_json_emitter.py — Mac 端 09:25:02 自动信号发射器统一入口 (V25.2 / S6.1 · 模块化 Facade)
====================================================================================================
核心逻辑已按单一职责拆分至 scripts/astock_mac/:
  - astock_mac/common.py          公共行情、原子读写、持仓锁、停泊仓与昨涨停唯一真源
  - astock_mac/emitter_config.py  策略层级常量、默认买卖参数与 Facade 钩子
  - astock_mac/emitter_buy.py     买单优先级路由、零梯队晋升与追价上限
  - astock_mac/emitter_sell.py    卖单参数装配、V23.2 卖点深化与 V25.3 三轨卖单微结构
  - astock_mac/emitter_yield.py   09:25 条件让路、停泊仓黑名单与昨涨停保护
  - astock_mac/emitter_output.py  总编排、持仓锁维护、尾盘四板红绿灯与纯%摘要

本文件保留 100% 向后兼容导出符号与 CLI 入口，外部脚本与定时任务零改动。
"""
import os
for _k in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_k] = "1"
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

import argparse
import json
from pathlib import Path
import subprocess
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"
sys.dont_write_bytecode = True

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import fast_v22_shadow_today as v22  # noqa: E402
import fast_shadow_4piece_today as sh21  # noqa: E402
import fast_fangong_today as ffg    # noqa: E402
import fast_4to5_today as f45       # noqa: E402
import render_v24_param_block       # noqa: E402
from cn_trading_calendar import is_cn_trading_day, next_cn_trading_day, prev_cn_trading_day  # noqa: E402
from strategy_independence_guard import verify_registry_independence  # noqa: E402

from astock_mac.common import (  # noqa: E402
    ABN12_ACTIVE_POS_PATH,
    BRIDGE_DIR,
    DEFAULT_ACCOUNT_ID,
    DULI4B_ACTIVE_POS_PATH,
    DULI_KAYIDONG_ACTIVE_POS_PATH,
    FEATURE_TABLE1_PATH,
    LIVE_SNAPSHOT_PATH,
    MANUAL_PARK_KEEP_ZT_20CM_TH,
    MANUAL_PARK_KEEP_ZT_TH,
    MANUAL_PARK_OPEN_BLACKLIST,
    PROD_SIGNAL_PATH,
    ROOT,
    SCRIPTS_DIR,
    SIM_DIR,
    TEST_SIGNAL_PATH,
    TOMORROW_SELL_PLAN_PATH,
    TZ_CST,
    atomic_write_json,
    fetch_tencent_open_ret as _fetch_tencent_open_ret,
    fetch_tencent_pre_close as _fetch_tencent_pre_close,
    index_portfolio_positions as _index_portfolio_positions,
    load_json_tolerant,
    lookup_prev_close_pit as _lookup_prev_close_table1,
    lookup_prev_ret_pit as _lookup_prev_ret_safe,
    now_cst,
    parse_code_set as _parse_code_set,
    to_qmt_code,
)
from astock_mac.emitter_config import (  # noqa: E402
    ACTIVE_BUY_STRATEGIES,
    CACHE_1TO2_PATH,
    CACHE_3TO4_PATH,
    DISPLAY_VERSION,
    IDX_5Y_CACHE_PATH,
    PRIORITY_ABOVE_ABN_STRATEGIES,
    PRIORITY_ABOVE_DULI4B_STRATEGIES,
    PRIORITY_S4_STRATEGIES,
    RANGLU_20CM_STRATEGIES,
    RD049_IDX_CACHE_PATH,
    RETIRED_BUY_STRATEGIES,
    RETIRED_STRATEGIES,
    SCHEMA_VERSION,
    SOURCE_VERSION,
    STRAT_ID_MAP,
    SYSTEM_VERSION,
    TIER0_STRATEGIES,
    TIER2_ABN_STRATEGIES,
    TIER2_DULI4B_STRATEGIES,
    TIER2_UNCOND_YIELD_STRATEGIES,
    TIER2_YIELD_STRATEGIES,
    V232_SELL_BOOL_KEYS,
    V232_SELL_FLOAT_KEYS,
    V232_SELL_INT_KEYS,
    V232_SELL_KEYS_20CM,
    V232_SELL_KEYS_2TO3,
    V232_SELL_KEYS_3TO4,
    default_buy_params,
    default_sell_params,
)
from astock_mac.emitter_buy import (  # noqa: E402
    _append_tier0_note,
    _apply_manual_override_buy,
    _apply_open_direct_chase_cap,
    _extract_shigh_cb_paused,
    _fetch_tier0_live_quotes,
    _find_best_4to5_candidate,
    _find_fallback_in_res_v22,
    _is_duli20cm_eligible,
    _populate_override_kayidong_ref95,
    _resolve_breakout_cancel_hhmm,
    _try_promote_tier0_duli20cm,
    _try_promote_tier0_duli5b,
    _try_promote_tier0_duli_kayidong,
    build_buy_params,
)
from astock_mac.emitter_sell import (  # noqa: E402
    _apply_v232_sell_fields,
    _coerce_sell_field,
    _compute_2to3_status_safe,
    _compute_3to4_risk7_safe,
    apply_v253_sell_execution_profile,
    build_sell_params,
    build_v232_buy_exit_ref,
)
from astock_mac.emitter_yield import (  # noqa: E402
    _is_s_tier_breakout,
    _resolve_held_ranglu_position,
    apply_0925_conditional_yield,
)
from astock_mac.emitter_output import (  # noqa: E402
    _collect_active_abn12_held_codes,
    _collect_active_duli_kayidong_held_codes,
    _compute_d4b_tail_traffic_light,
    _infer_target_trade_date,
    _probe_dual_exchange_ready,
    _probe_sh000001_ready,
    _safe_run_20cm_ranglu,
    _safe_run_abn12,
    _safe_run_dual_core,
    _safe_run_duli_kayidong,
    _sync_abn12_active_pos_lock,
    _sync_duli_kayidong_active_pos_lock,
    build_human_summary,
    build_l24_overrides_from_payload,
    emit_daily_signal,
    make_signal_id,
    summarize_snapshot,
    wait_until_092502_if_needed,
)

assert "yfinance" not in sys.modules, "D12 VIOLATION after imports!"
_safe_run_dual_core_5b = _safe_run_dual_core
_IND_OK, _IND_ERRS = verify_registry_independence()
assert _IND_OK, f"S4.2 strategy independence guard failed: {_IND_ERRS}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Mac 端 S4.2/V25.0 BigQMT 参数块与信号发射器 (含 20cm让路 + 09:25条件让路)")
    ap.add_argument("--dry-run-emit", action="store_true", help="演练模式：写入 daily_order_signal_test.json，不覆盖正式信号")
    ap.add_argument("--also-render-l24-l70", action="store_true", help="同步调用 render_v24_param_block 打印 S4 顶部可复制参数块")
    ap.add_argument("--pbcopy", action="store_true", help="配合 --also-render-l24-l70 写入 macOS 剪贴板")
    ap.add_argument("--premarket", action="store_true", help="盘前推演模式")
    ap.add_argument("--mock-open", type=str, default="", help="模拟竞价涨幅，如 '300287=-0.063'")
    ap.add_argument("--no-strict", dest="strict", action="store_false", default=True, help="调试时关闭 6 缓存同日严格校验")
    ap.add_argument("--wait-until-092502", action="store_true", help="09:25:00 启动时精准对齐到 09:25:02 再发射")
    ap.add_argument("--out", type=str, default="", help="自定义输出路径")
    ap.add_argument("--json-stdout", action="store_true", help="标准输出完整 JSON")
    ap.add_argument("--exclude", type=str, default="", help="人工排除股票代码(逗号分隔, 如 000158), 自动顺延下一顺位")
    ap.add_argument("--override-buy", type=str, default="", help="人工指定买入代码(如 301208 或 301208:s_20cm_l4_v11 或 NONE 强制今日不买)")
    args = ap.parse_args()

    if args.wait_until_092502:
        wait_until_092502_if_needed()

    out_p = Path(args.out) if args.out else None
    payload, written_path = emit_daily_signal(
        strict=args.strict,
        premarket=args.premarket,
        mock_open=args.mock_open,
        dry_run_emit=args.dry_run_emit,
        out_path=out_p,
        exclude_codes=args.exclude,
        override_buy=args.override_buy,
    )

    if args.json_stdout:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(
            f"[S4_EMITTER {DISPLAY_VERSION} | wire={SYSTEM_VERSION}] OK | elapsed={payload['elapsed_sec']:.3f}s | "
            f"signal_id={payload['signal_id']} | file={written_path}"
        )
        print(f"  摘要: {payload['human_summary']}")
        rg_info = payload.get("independent_regime_guard") or {}
        rg_lvl = str(rg_info.get("alert_level") or rg_info.get("overall_status") or "GREEN")
        if rg_lvl in ("RED_REGIME_SHIFT", "AMBER_1_BIG_LOSS"):
            rg_line = str(rg_info.get("short_line") or " | ".join(rg_info.get("warnings") or []) or rg_lvl)
            print(f"  ⛔[REGIME_GUARD {rg_lvl}] {rg_line}")

    if args.also_render_l24_l70:
        ov = build_l24_overrides_from_payload(payload, dry_run_l24=False, auto_json_enabled=False)
        rendered = render_v24_param_block.render_s4_block(ov)
        s4_s, s4_e = render_v24_param_block.get_s4_block_range()
        if args.pbcopy:
            clip_env = dict(os.environ, LC_ALL="en_US.UTF-8", LANG="en_US.UTF-8", __CF_USER_TEXT_ENCODING="0x1F5:0x08000100:0x08000100")
            subprocess.run(["pbcopy"], input=rendered.encode("utf-8"), check=True, env=clip_env)
        print(f"# [覆盖 s4 第 {s4_s} 行至第 {s4_e} 行 · 共 {s4_e - s4_s + 1} 行 · ast.parse PASS]")
        print(rendered)

    return 0


if __name__ == "__main__":
    main()
