#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_astock_hypothesis_properties.py — Hypothesis property tests for A-share sell emitter & S4.5 EOD closeout.
Strictly zero yfinance, zero network requests, zero mutation of production JSONs.
"""
from __future__ import annotations

from contextlib import contextmanager
import datetime
import json
import math
from pathlib import Path
import sys
import tempfile

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported before test setup!"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from hypothesis import given, settings, strategies as st  # noqa: E402

import astock_mac.common as mac_common  # noqa: E402
import astock_mac.emitter_config as emitter_config  # noqa: E402
import astock_mac.emitter_sell as emitter_sell  # noqa: E402
import astock_mac.emitter_yield as emitter_yield  # noqa: E402
import s45_eod_closeout as s45  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported by production modules!"

REQUIRED_SELL_PLAN_KEYS = frozenset({
    "schema", "plan_date", "generated_at", "account_id", "positions", "SELL_CODE", "SELL_STRATEGY",
})
CN_TRADING_DATES = ("2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18")


@contextmanager
def _isolated_astock_env(tmp_dir: Path):
    """Redirect all external paths & network/table1 lookups into tmp_dir (zero network, zero prod JSON)."""
    data_dir = tmp_dir / "data"
    bridge_dir = tmp_dir / "bridge"
    eod_dir = tmp_dir / "eod_done"
    data_dir.mkdir(parents=True, exist_ok=True)
    bridge_dir.mkdir(parents=True, exist_ok=True)
    eod_dir.mkdir(parents=True, exist_ok=True)

    patches: list[tuple[object, str, object]] = []

    def _set(obj: object, attr: str, val: object) -> None:
        if hasattr(obj, attr):
            patches.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, val)

    targets = [emitter_sell, emitter_yield, mac_common]
    em_mod = sys.modules.get("v231_auto_signal_json_emitter")
    if em_mod is not None:
        targets.append(em_mod)

    no_net_pc = lambda code, trade_date="", timeout=3.0: 0.0  # noqa: E731
    no_t1_pc = lambda code, trade_date="", table1_path=None: 0.0  # noqa: E731
    no_t1_ret = lambda code, trade_date="", table1_path=None, sig_date="": None  # noqa: E731

    for mod in targets:
        _set(mod, "_fetch_tencent_pre_close", no_net_pc)
        _set(mod, "fetch_tencent_pre_close", no_net_pc)
        _set(mod, "_lookup_prev_close_table1", no_t1_pc)
        _set(mod, "lookup_prev_close_pit", no_t1_pc)
        _set(mod, "_lookup_prev_ret_safe", no_t1_ret)
        _set(mod, "lookup_prev_ret_pit", no_t1_ret)
        _set(mod, "FEATURE_TABLE1_PATH", data_dir / "missing_table1.parquet")
        _set(mod, "CACHE_1TO2_PATH", data_dir / "missing_1to2.json")
        _set(mod, "CACHE_3TO4_PATH", data_dir / "missing_3to4.json")
        _set(mod, "RD049_IDX_CACHE_PATH", data_dir / "missing_rd049.json")
        _set(mod, "IDX_5Y_CACHE_PATH", data_dir / "missing_idx5y.json")
        _set(mod, "ABN12_ACTIVE_POS_PATH", data_dir / "s_abn12_active_pos.json")
        _set(mod, "DULI4B_ACTIVE_POS_PATH", data_dir / "s_duli4b_active_pos.json")
        _set(mod, "DULI_KAYIDONG_ACTIVE_POS_PATH", data_dir / "s_duli_kayidong_active_pos.json")
        _set(mod, "SIM_DIR", tmp_dir)
        _set(mod, "DATA_DIR", data_dir)
        _set(mod, "BRIDGE_DIR", bridge_dir)
        _set(mod, "PROD_SIGNAL_PATH", bridge_dir / "daily_order_signal.json")
        _set(mod, "TOMORROW_SELL_PLAN_PATH", bridge_dir / "tomorrow_sell_plan.json")
        _set(mod, "PORTFOLIO_STATE_PATH", tmp_dir / "portfolio_state.json")

    _set(s45, "REAL_SSOT_PATH", data_dir / "real_ssot.json")
    try:
        yield {
            "tmp": tmp_dir,
            "data": data_dir,
            "bridge": bridge_dir,
            "eod": eod_dir,
            "pf": tmp_dir / "portfolio_state.json",
            "plan": bridge_dir / "tomorrow_sell_plan.json",
            "snap": bridge_dir / "live_account_snapshot.json",
            "ssot": data_dir / "real_ssot.json",
        }
    finally:
        for obj, attr, old in reversed(patches):
            setattr(obj, attr, old)


_CODE10_ST = st.builds(
    lambda pfx, num: f"{pfx}{num:03d}.{'SH' if pfx == '600' else 'SZ'}",
    st.sampled_from(("600", "000", "002")),
    st.integers(min_value=1, max_value=999),
)
_CODE20_ST = st.builds(
    lambda pfx, num: f"{pfx}{num:03d}.{'SH' if pfx in ('688', '689') else 'SZ'}",
    st.sampled_from(("300", "301", "688", "689")),
    st.integers(min_value=1, max_value=999),
)
_ANY_CODE_ST = st.one_of(_CODE10_ST, _CODE20_ST)
_SAFE_STRATS_ST = st.sampled_from((
    "s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_5ban",
    "s_20cm", "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen",
    "s_duli_4b", "manual_astock2_park",
))


def _assert_finite_nonneg_sell_floats(sell: dict) -> None:
    for k in ("SELL_PRE_CLOSE", "SELL_ZT_PX", "SELL_0925_CUT_BELOW", "SELL_0925_TP_ABOVE", "SELL_PRE_LIMIT_TP_PX"):
        v = float(sell[k])
        assert math.isfinite(v), f"{k} is not finite: {v!r}"
        assert v >= 0.0, f"{k} is negative: {v!r}"


@settings(max_examples=60, deadline=None)
@given(
    code=_ANY_CODE_ST,
    strat=_SAFE_STRATS_ST,
    is_st=st.booleans(),
    pre_close=st.floats(min_value=0.01, max_value=10000.0, allow_nan=False, allow_infinity=False),
    cut_below=st.one_of(st.just(0.0), st.just(9999.0), st.floats(min_value=0.01, max_value=8999.0, allow_nan=False, allow_infinity=False)),
    tp_above=st.floats(min_value=0.0, max_value=8999.0, allow_nan=False, allow_infinity=False),
    open_ret=st.one_of(st.none(), st.floats(min_value=-0.30, max_value=0.30, allow_nan=False, allow_infinity=False)),
    bad_float=st.sampled_from((float("nan"), float("inf"), float("-inf"), True, False)),
)
def test_prop_01_limit_boundaries_and_coerce_sell_field(
    code: str, strat: str, is_st: bool, pre_close: float,
    cut_below: float, tp_above: float, open_ret: float | None, bad_float: object,
):
    """Property 1: Limit-up/down bounds (10cm/20cm/ST, 0.01..10000) & _coerce_sell_field reject NaN/Inf/negative."""
    c6 = code.split(".")[0]
    lim_mult = 1.05 if is_st else (1.20 if c6.startswith(("300", "301", "688", "689")) else 1.10)
    zt_px = round(math.floor(pre_close * lim_mult * 100.0 + 0.5 + 1e-9) / 100.0, 2)
    for fk in emitter_config.V232_SELL_FLOAT_KEYS:
        try:
            emitter_sell._coerce_sell_field(fk, bad_float)
            raise AssertionError(f"Expected ValueError for {fk}={bad_float!r}")
        except ValueError:
            pass
    assert emitter_sell._coerce_sell_field("SELL_PRE_CLOSE", pre_close) == pre_close
    assert emitter_sell._coerce_sell_field("SELL_OPEN_INIT_LEVEL", " BID2 ") == "bid2"

    td = "2026-12-18"
    with tempfile.TemporaryDirectory() as td_raw, _isolated_astock_env(Path(td_raw)) as env:
        plan_payload = {
            "plan_date": td,
            "SELL_CODE": code,
            "SELL_STRATEGY": strat,
            "SELL_PRE_CLOSE": round(pre_close, 2),
            "SELL_ZT_PX": zt_px,
            "SELL_0925_CUT_BELOW": round(cut_below, 2),
            "SELL_0925_TP_ABOVE": round(tp_above, 2),
        }
        env["plan"].write_text(json.dumps(plan_payload), encoding="utf-8")
        sell, meta = emitter_sell.build_sell_params(
            td, sell_plan_path=env["plan"], snapshot=None,
            portfolio_state_path=env["pf"], prev_signal_path=env["bridge"] / "daily_order_signal.json",
        )
        _assert_finite_nonneg_sell_floats(sell)
        assert sell["SELL_CODE"] == code
        assert meta["has_sell_plan"] is True

        buy = emitter_config.default_buy_params()
        sell2, sm2 = emitter_sell.apply_v253_sell_execution_profile(
            buy, dict(sell), {}, dict(meta), td, open_ret_hint=open_ret,
        )
        _assert_finite_nonneg_sell_floats(sell2)
        assert sell2["SELL_OPEN_DELAY_SEC"] >= 0
        assert sell2["SELL_OPEN_UPTREND_MAX_SEC"] >= 0
        assert sell2["SELL_CHASE_STEP_SEC"] > 0
        assert sell2["SELL_HARD_FLOOR_SEC"] >= 0
        assert isinstance(sm2.get("v253_sell_profile"), str) and sm2["v253_sell_profile"]


@settings(max_examples=60, deadline=None)
@given(
    code=_ANY_CODE_ST,
    plan_pc_raw=st.floats(min_value=1.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
    live_pc_raw=st.one_of(
        st.none(),
        st.just(0.0),
        st.floats(min_value=-500.0, max_value=-0.01, allow_nan=False, allow_infinity=False),
        st.floats(min_value=0.05, max_value=2000.0, allow_nan=False, allow_infinity=False),
    ),
    low_raw=st.floats(min_value=0.05, max_value=4000.0, allow_nan=False, allow_infinity=False),
    delta_raw=st.floats(min_value=0.05, max_value=4000.0, allow_nan=False, allow_infinity=False),
)
def test_prop_02_ex_dividend_rescale_invariance(
    code: str, plan_pc_raw: float, live_pc_raw: float | None, low_raw: float, delta_raw: float,
):
    """Property 2: Ex-dividend rescaling preserves monotonicity, non-negativity, sentinel 9999, and ignores <=0/None."""
    td = "2026-12-18"
    plan_pc = round(plan_pc_raw, 2)
    low_th = round(low_raw, 2)
    high_th = round(low_th + delta_raw, 2)
    live_pc = round(live_pc_raw, 2) if (live_pc_raw is not None and live_pc_raw > 0.0) else live_pc_raw

    with tempfile.TemporaryDirectory() as td_raw, _isolated_astock_env(Path(td_raw)) as env:
        env["plan"].write_text(json.dumps({
            "plan_date": td,
            "SELL_CODE": code,
            "SELL_STRATEGY": "s_5ban",
            "SELL_PRE_CLOSE": plan_pc,
            "SELL_0925_CUT_BELOW": low_th,
            "SELL_0925_TP_ABOVE": high_th,
            "SELL_PRE_LIMIT_TP_PX": 9999.0,
        }), encoding="utf-8")
        snapshot = {
            "date": td,
            "account_id": "18890995",
            "positions": [{"code": code, "volume": 1000, "can_use": 1000, "pre_close": live_pc}],
        }
        sell, meta = emitter_sell.build_sell_params(
            td, sell_plan_path=env["plan"], snapshot=snapshot,
            portfolio_state_path=env["pf"], prev_signal_path=env["bridge"] / "daily_order_signal.json",
        )
        _assert_finite_nonneg_sell_floats(sell)
        assert sell["SELL_PRE_LIMIT_TP_PX"] == 9999.0
        assert sell["SELL_0925_CUT_BELOW"] <= sell["SELL_0925_TP_ABOVE"]

        if (live_pc is not None) and (live_pc > 0.0) and abs(live_pc / plan_pc - 1.0) > 0.005:
            ratio = live_pc / plan_pc
            assert "ex_div_rescaled" in meta
            assert sell["SELL_PRE_CLOSE"] == round(live_pc, 2)
            assert sell["SELL_0925_CUT_BELOW"] == round(low_th * ratio, 2)
            assert sell["SELL_0925_TP_ABOVE"] == round(high_th * ratio, 2)
        else:
            assert "ex_div_rescaled" not in meta
            assert sell["SELL_PRE_CLOSE"] == plan_pc
            assert sell["SELL_0925_CUT_BELOW"] == low_th
            assert sell["SELL_0925_TP_ABOVE"] == high_th


@settings(max_examples=60, deadline=None)
@given(
    corrupt_text=st.sampled_from(("", "   ", "{bad json", "[]", "null", "12345", "\x00\xef\xbb\xbf{")),
    missing_acct=st.booleans(),
    missing_pos=st.booleans(),
    open_px=st.sampled_from((None, 0, 0.0)),
    code=_ANY_CODE_ST,
    td=st.sampled_from(CN_TRADING_DATES),
)
def test_prop_03_fail_closed_on_halt_zero_bid_corrupt_snapshot(
    corrupt_text: str, missing_acct: bool, missing_pos: bool, open_px: object, code: str, td: str,
):
    """Property 3: Corrupt JSON, missing account_id/positions, volume=0, can_use=0, open_price=0/None fail-closed."""
    with tempfile.TemporaryDirectory() as td_raw, _isolated_astock_env(Path(td_raw)) as env:
        env["plan"].write_text(corrupt_text, encoding="utf-8")
        snap_zero_vol = {}
        if not missing_acct:
            snap_zero_vol["account_id"] = ""
        snap_zero_vol["date"] = td
        if not missing_pos:
            snap_zero_vol["positions"] = [
                {"code": code, "volume": 0, "can_use": 0, "open_price": open_px, "last_price": 0.0}
            ]
        sell, meta = emitter_sell.build_sell_params(
            td, sell_plan_path=env["plan"], snapshot=snap_zero_vol,
            portfolio_state_path=env["pf"], prev_signal_path=env["bridge"] / "daily_order_signal.json",
        )
        assert sell["SELL_CODE"] == ""
        assert sell["SELL_BASKET"] == []
        assert meta["has_sell_plan"] is False
        _assert_finite_nonneg_sell_floats(sell)

        env["snap"].write_text(corrupt_text, encoding="utf-8")
        res_corrupt = s45.run_eod_closeout(
            trade_date=td, dry_run=False, bridge_dir=env["bridge"],
            auto_park_manual=True, eod_done_dir=env["eod"], data_dir=env["data"], pf_path=env["pf"],
        )
        assert res_corrupt["auto_park_manual"] is None
        assert env["plan"].read_text(encoding="utf-8") == corrupt_text

        env["plan"].unlink()
        env["snap"].write_text(json.dumps(snap_zero_vol), encoding="utf-8")
        res_zero = s45.run_eod_closeout(
            trade_date=td, dry_run=False, bridge_dir=env["bridge"],
            auto_park_manual=True, eod_done_dir=env["eod"], data_dir=env["data"], pf_path=env["pf"],
        )
        assert res_zero["auto_park_manual"] is None
        assert not env["plan"].exists()


_LOT_ITEM_ST = st.tuples(
    _ANY_CODE_ST,
    st.integers(min_value=100, max_value=100000),
    st.floats(min_value=0.5, max_value=500.0, allow_nan=False, allow_infinity=False),
)
_ODD_ITEM_ST = st.tuples(
    _ANY_CODE_ST,
    st.integers(min_value=1, max_value=99),
    st.floats(min_value=0.5, max_value=500.0, allow_nan=False, allow_infinity=False),
)


@settings(max_examples=60, deadline=None)
@given(
    odd_lots=st.lists(_ODD_ITEM_ST, min_size=0, max_size=5, unique_by=lambda x: x[0].split(".")[0]),
    td=st.sampled_from(CN_TRADING_DATES),
)
def test_prop_04_empty_and_odd_lot_never_emit_sell_plan(odd_lots: list[tuple[str, int, float]], td: str):
    """Property 4: Empty holdings or 1<=volume<100 odd lots never generate tomorrow_sell_plan.json."""
    with tempfile.TemporaryDirectory() as td_raw, _isolated_astock_env(Path(td_raw)) as env:
        snap = {
            "date": td,
            "account_id": "18890995",
            "positions": [
                {"code": c, "volume": v, "can_use": v, "last_price": round(px, 2), "market_value": round(v * px, 2)}
                for c, v, px in odd_lots
            ],
        }
        env["snap"].write_text(json.dumps(snap), encoding="utf-8")
        res = s45.run_eod_closeout(
            trade_date=td, dry_run=False, bridge_dir=env["bridge"],
            auto_park_manual=True, eod_done_dir=env["eod"], data_dir=env["data"], pf_path=env["pf"],
        )
        assert res["auto_park_manual"] is None
        assert not env["plan"].exists()
        assert len(res["odd_lot_residuals"]) == len(odd_lots)


@settings(max_examples=60, deadline=None)
@given(
    lots=st.lists(_LOT_ITEM_ST, min_size=1, max_size=5, unique_by=lambda x: x[0].split(".")[0]),
    odd_lots=st.lists(_ODD_ITEM_ST, min_size=0, max_size=2, unique_by=lambda x: x[0].split(".")[0]),
    acct_id=st.text(alphabet="0123456789", min_size=6, max_size=12),
    td=st.sampled_from(CN_TRADING_DATES),
)
def test_prop_05_multi_holding_mv_sorting_contract_and_no_oversell(
    lots: list[tuple[str, int, float]], odd_lots: list[tuple[str, int, float]], acct_id: str, td: str,
):
    """Property 5: Multi-holding auto-park picks max market_value (>=100), satisfies 7 contract keys, never oversells."""
    lot_c6s = {c.split(".")[0] for c, _, _ in lots}
    filtered_odds = [x for x in odd_lots if x[0].split(".")[0] not in lot_c6s]
    positions = []
    vol_by_c6: dict[str, int] = {}
    candidates = []
    for c, v, px in lots:
        px_r = round(px, 2)
        mv = round(v * px_r, 2)
        c6 = c.split(".")[0]
        vol_by_c6[c6] = v
        candidates.append((mv, v, mac_common.to_qmt_code(c6)))
        positions.append({"code": c, "volume": v, "can_use": v, "last_price": px_r, "market_value": mv})
    for c, v, px in filtered_odds:
        positions.append({"code": c, "volume": v, "can_use": v, "last_price": round(px, 2)})

    expected_winner = max(candidates, key=lambda x: (x[0], x[1]))[2]
    with tempfile.TemporaryDirectory() as td_raw, _isolated_astock_env(Path(td_raw)) as env:
        env["snap"].write_text(json.dumps({"date": td, "account_id": acct_id, "positions": positions}), encoding="utf-8")
        res = s45.run_eod_closeout(
            trade_date=td, dry_run=False, bridge_dir=env["bridge"],
            auto_park_manual=True, eod_done_dir=env["eod"], data_dir=env["data"], pf_path=env["pf"],
        )
        assert env["plan"].exists()
        plan = json.loads(env["plan"].read_text(encoding="utf-8"))
        assert REQUIRED_SELL_PLAN_KEYS.issubset(plan.keys())
        assert plan["account_id"] == acct_id
        assert plan["plan_date"] == s45.next_cn_trading_day(td)
        assert plan["SELL_CODE"] == expected_winner
        assert res["auto_park_manual"]["SELL_CODE"] == expected_winner
        assert len(plan["positions"]) == len(lots)
        for p in plan["positions"]:
            c6_p = mac_common.norm_code6(p["code"])
            assert c6_p in vol_by_c6
            assert p["volume"] == vol_by_c6[c6_p]
            assert p["volume"] >= 100


@settings(max_examples=60, deadline=None)
@given(
    active_code=_ANY_CODE_ST,
    other_code=_ANY_CODE_ST,
    lock_source=st.sampled_from(("duli4b", "abn12", "kayidong", "portfolio_state")),
    active_strat=st.sampled_from(("s_3to4", "s_2to3", "s_1to2", "s_20cm_l4_v11", "s_duli_kayidong")),
    price=st.floats(min_value=0.01, max_value=10000.0, allow_nan=False, allow_infinity=False),
    vol=st.integers(min_value=100, max_value=500000),
    with_other_unplanned=st.booleans(),
)
def test_prop_06_active_short_term_never_hijacked_to_manual_park(
    active_code: str, other_code: str, lock_source: str, active_strat: str,
    price: float, vol: int, with_other_unplanned: bool,
):
    """Property 6: Holdings in active_pos locks or portfolio_state are never hijacked as manual_astock2_park."""
    c6_act = active_code.split(".")[0]
    c6_oth = other_code.split(".")[0]
    td = "2026-12-18"
    with tempfile.TemporaryDirectory() as td_raw, _isolated_astock_env(Path(td_raw)) as env:
        if lock_source == "duli4b":
            (env["data"] / "s_duli4b_active_pos.json").write_text(json.dumps({"held_codes": [c6_act]}), encoding="utf-8")
        elif lock_source == "abn12":
            (env["data"] / "s_abn12_active_pos.json").write_text(json.dumps({"positions": [{"code6": c6_act}]}), encoding="utf-8")
        elif lock_source == "kayidong":
            (env["data"] / "s_duli_kayidong_active_pos.json").write_text(json.dumps({"held_codes": [c6_act]}), encoding="utf-8")
        else:
            env["pf"].write_text(json.dumps({
                "accounts": {"a_share": {"positions": {c6_act: {"ticker": c6_act, "shares": vol, "strategy_id": active_strat}}}}
            }), encoding="utf-8")

        positions = [{"code": active_code, "volume": vol, "can_use": vol, "last_price": round(price, 2)}]
        has_distinct_other = with_other_unplanned and (c6_oth != c6_act)
        if has_distinct_other:
            positions.append({"code": other_code, "volume": 200, "can_use": 200, "last_price": 10.0})
        env["snap"].write_text(json.dumps({"date": td, "account_id": "18890995", "positions": positions}), encoding="utf-8")

        res = s45.run_eod_closeout(
            trade_date=td, dry_run=False, bridge_dir=env["bridge"],
            auto_park_manual=True, eod_done_dir=env["eod"], data_dir=env["data"], pf_path=env["pf"],
        )
        if not has_distinct_other:
            assert res["auto_park_manual"] is None
            assert not env["plan"].exists()
        else:
            plan = json.loads(env["plan"].read_text(encoding="utf-8"))
            assert plan["SELL_CODE"] == mac_common.to_qmt_code(c6_oth)
            parked_c6s = {mac_common.norm_code6(p["code"]) for p in plan["positions"]}
            assert c6_act not in parked_c6s


@settings(max_examples=60, deadline=None)
@given(
    held_code=_ANY_CODE_ST,
    buy_code=_ANY_CODE_ST,
    scenario=st.sampled_from(("bl_1to2_open", "bl_fangong_basket", "bl_duli20_open", "keep_zt", "keep_zt_none", "yield_ok")),
    prev_ret_10=st.floats(min_value=0.095, max_value=0.25, allow_nan=False, allow_infinity=False),
    prev_ret_20=st.floats(min_value=0.195, max_value=0.35, allow_nan=False, allow_infinity=False),
    prev_ret_low=st.floats(min_value=-0.10, max_value=0.094, allow_nan=False, allow_infinity=False),
    pre_close=st.floats(min_value=2.0, max_value=200.0, allow_nan=False, allow_infinity=False),
)
def test_prop_07_manual_park_0925_blacklist_and_keep_zt(
    held_code: str, buy_code: str, scenario: str,
    prev_ret_10: float, prev_ret_20: float, prev_ret_low: float, pre_close: float,
):
    """Property 7: Manual park intercepts blacklisted opens & protects yesterday limit-up (KeepZT) without blind sell."""
    if buy_code == held_code:
        buy_code = "600999.SH" if held_code != "600999.SH" else "000999.SZ"
    td = "2026-12-14"  # Monday
    is_20 = held_code.split(".")[0].startswith(("300", "301", "688", "689"))

    if scenario == "keep_zt":
        pr = prev_ret_20 if is_20 else prev_ret_10
    elif scenario == "keep_zt_none":
        pr = None
    elif scenario == "yield_ok":
        pr = prev_ret_low
    else:
        pr = prev_ret_low

    buy = emitter_config.default_buy_params()
    pick_meta: dict = {}
    if scenario == "bl_1to2_open":
        buy.update({"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_1to2", "BUY_CODE": buy_code})
        pick_meta["strategy"] = "s_1to2"
    elif scenario == "bl_fangong_basket":
        buy.update({"BUY_MODE": "BASKET", "BUY_STRATEGY": "s_fangong", "BUY_BASKET": [buy_code]})
        pick_meta["strategy"] = "s_fangong"
    elif scenario == "bl_duli20_open":
        buy.update({"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_duli_20cm", "BUY_CODE": buy_code})
        pick_meta["strategy"] = "s_duli_20cm"
    else:
        buy.update({"BUY_MODE": "OPEN_DIRECT", "BUY_STRATEGY": "s_3to4", "BUY_CODE": buy_code})
        pick_meta["strategy"] = "s_3to4"

    sell = emitter_config.default_sell_params()
    sell.update({"SELL_CODE": held_code, "SELL_STRATEGY": "s_5ban", "SELL_PRE_CLOSE": round(pre_close, 2)})
    held_ov = {
        "code": held_code, "strategy": "manual_astock2_park", "yield_on_any_buy": True,
        "buy_date": "2026-12-11", "prev_ret": pr, "pre_close": round(pre_close, 2),
    }

    with tempfile.TemporaryDirectory() as td_raw, _isolated_astock_env(Path(td_raw)) as env:
        b_out, s_out, _, sm_out = emitter_yield.apply_0925_conditional_yield(
            buy, sell, pick_meta, {}, td, sell_plan_path=env["plan"], held_override=held_ov,
        )
        _assert_finite_nonneg_sell_floats(s_out)
        if scenario.startswith("bl_"):
            assert sm_out["yield_action"] == "NO_YIELD_MANUAL_PARK_BLACKLIST"
            assert b_out["BUY_MODE"] == "NONE" and b_out["BUY_CODE"] == ""
            assert s_out["SELL_0925_CUT_BELOW"] == 0.0
            assert s_out["SELL_1455_MODE"] == "NONE"
        elif scenario in ("keep_zt", "keep_zt_none"):
            assert sm_out["yield_action"] == "KEEP_ZT_MANUAL_PARK"
            assert b_out["BUY_MODE"] == "NONE" and b_out["BUY_CODE"] == ""
            assert s_out["SELL_0925_CUT_BELOW"] == 0.0
            assert s_out["SELL_1455_MODE"] == "NONE"
        else:
            assert sm_out["yield_action"] == "YIELD_0925_MANUAL_PARK_SWAP"
            assert b_out["BUY_MODE"] == "OPEN_DIRECT"
            assert s_out["SELL_0925_CUT_BELOW"] == 9999.0


@settings(max_examples=60, deadline=None)
@given(
    code=_ANY_CODE_ST,
    bad_date=st.one_of(
        st.just(""),
        st.just("   "),
        st.just("not-a-date"),
        st.dates(min_value=datetime.date(2024, 1, 1), max_value=datetime.date(2027, 12, 31))
        .filter(lambda d: d.isoformat() != "2026-12-18")
        .map(lambda d: d.isoformat()),
    ),
    retired_strat=st.sampled_from(("s_pry", "pry", "s_fund", "s_20cm_deepopen", "20cm_deepopen", "20cm")),
    use_nested_sell=st.booleans(),
    mode=st.sampled_from(("bad_date", "retired")),
)
def test_prop_08_expired_empty_date_and_retired_strategy_isolated(
    code: str, bad_date: str, retired_strat: str, use_nested_sell: bool, mode: str,
):
    """Property 8: Non-today/empty plan_date or retired strategy keeps SELL_CODE empty and never emits sell order."""
    td = "2026-12-18"
    with tempfile.TemporaryDirectory() as td_raw, _isolated_astock_env(Path(td_raw)) as env:
        if mode == "bad_date":
            payload = {"plan_date": bad_date, "SELL_CODE": code, "SELL_STRATEGY": "s_3to4", "SELL_PRE_CLOSE": 10.0}
        elif use_nested_sell:
            payload = {
                "plan_date": td,
                "sell": {"SELL_CODE": code, "SELL_STRATEGY": retired_strat, "SELL_PRE_CLOSE": 10.0},
            }
        else:
            payload = {
                "plan_date": td,
                "SELL_CODE": code,
                "SELL_STRATEGY": retired_strat,
                "SELL_PRE_CLOSE": 10.0,
            }
        env["plan"].write_text(json.dumps(payload), encoding="utf-8")
        sell, meta = emitter_sell.build_sell_params(
            td, sell_plan_path=env["plan"], snapshot=None,
            portfolio_state_path=env["pf"], prev_signal_path=env["bridge"] / "daily_order_signal.json",
        )
        assert sell["SELL_CODE"] == ""
        assert meta["has_sell_plan"] is False
        if mode == "retired":
            assert "retired_sell_rejected" in meta


@settings(max_examples=60, deadline=None)
@given(
    ssot_codes=st.lists(_ANY_CODE_ST, min_size=0, max_size=4, unique_by=lambda x: x.split(".")[0]),
    extra_live=st.lists(_ANY_CODE_ST, min_size=0, max_size=2, unique_by=lambda x: x.split(".")[0]),
    use_zero_vol=st.booleans(),
    buy_mode=st.sampled_from(("NONE", "OPEN_DIRECT", "BASKET", "BREAKOUT")),
    buy_strat=st.sampled_from(("s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_5ban")),
    sell_strat=st.sampled_from(("s_2to3", "s_3to4", "s_4to5", "s_20cm", "s_abn12", "s_duli_kayidong")),
    bo_warn=st.sampled_from((-1.0, 0.0, 1.0)),
    open_ret=st.one_of(st.none(), st.floats(min_value=-0.20, max_value=0.20, allow_nan=False, allow_infinity=False)),
)
def test_prop_09_ssot_parity_and_v254_execution_profile_invariants(
    ssot_codes: list[str], extra_live: list[str], use_zero_vol: bool,
    buy_mode: str, buy_strat: str, sell_strat: str, bo_warn: float, open_ret: float | None,
):
    """Property 9: _compute_real_ssot_parity set equivalence & V25.4 sell execution profile bounds."""
    with tempfile.TemporaryDirectory() as td_raw:
        ssot_p = Path(td_raw) / "real_ssot.json"
        assert s45._compute_real_ssot_parity(["600001.SH"], ssot_path=ssot_p) == "SSOT_MISSING"

        pos_all = [{"code": c, "volume": 1000} for c in ssot_codes]
        if use_zero_vol:
            pos_all.append({"code": "601999.SH", "volume": 0})
        ssot_p.write_text(json.dumps({"positions_all": pos_all}), encoding="utf-8")

        live_same = [c.split(".")[0] for c in ssot_codes]
        assert s45._compute_real_ssot_parity(live_same, ssot_path=ssot_p) == "MATCH"

        ssot_c6 = {c.split(".")[0] for c in ssot_codes}
        extra_c6 = [c.split(".")[0] for c in extra_live if c.split(".")[0] not in ssot_c6]
        if extra_c6:
            assert s45._compute_real_ssot_parity(live_same + extra_c6, ssot_path=ssot_p) == "MISMATCH"

    buy = emitter_config.default_buy_params()
    buy.update({"BUY_MODE": buy_mode, "BUY_STRATEGY": buy_strat, "BUY_CODE": "600001.SH"})
    sell = emitter_config.default_sell_params()
    sell.update({
        "SELL_CODE": "000001.SZ", "SELL_STRATEGY": sell_strat,
        "SELL_PRE_CLOSE": 10.0, "SELL_LINKED_BO_WARN_PCT": bo_warn,
    })
    s_out, sm_out = emitter_sell.apply_v253_sell_execution_profile(
        buy, sell, {"strategy": buy_strat}, {"strategy": sell_strat}, "2026-12-18", open_ret_hint=open_ret,
    )
    assert s_out["SELL_OPEN_DELAY_SEC"] in (0, 3)
    assert s_out["SELL_OPEN_UPTREND_MAX_SEC"] in (0, 15, 60)
    assert s_out["SELL_OPEN_INIT_LEVEL"] in ("prebury", "bid1", "bid2", "bid3")
    assert s_out["SELL_CHASE_STEP_SEC"] == 6
    assert s_out["SELL_HARD_FLOOR_SEC"] >= 12
    assert isinstance(sm_out.get("v253_sell_profile"), str) and sm_out["v253_sell_profile"]
