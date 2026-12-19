#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
test_v254_orderbook_hypothesis.py — Hypothesis Property-Based Extreme-Orderbook &
V25.4 Execution Verification Suite (read-only against dist/s4_bigqmt_autojson_executor.py).
"""
from __future__ import annotations

import io
import math
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
S4_DIST = ROOT / "sim-portfolio" / "qmt" / "v25_modular" / "dist" / "s4_bigqmt_autojson_executor.py"
HYP_SETTINGS = settings(max_examples=150, deadline=None, derandomize=True)

MAIN_CODES = ("600000.SH", "600519.SH", "601318.SH", "000001.SZ", "002472.SZ")
CHINEXT_STAR_CODES = ("300750.SZ", "301208.SZ", "688981.SH", "689009.SH")
STAR_CODES = ("688001.SH", "688981.SH", "689009.SH")
ALL_CODES = MAIN_CODES + CHINEXT_STAR_CODES
SELL_LEVELS = ("prebury", "bid1", "bid2", "bid3", "bid5", "cage_floor")


class MockObj:
    def __init__(self, **kw: Any) -> None:
        for k, v in kw.items():
            setattr(self, k, v)


class MockCtx:
    def __init__(self, env: dict[str, Any]) -> None:
        self.env = env
        self.subscribed: list[str] = []

    def set_account(self, aid: str) -> None:
        self.env["account_set"] = aid

    def run_time(self, fn: Any, interval: str, start: str) -> None:
        self.env["run_time"] = (fn, interval, start)

    def subscribe_quote(self, code: str, period: str = "tick", count: int = 1, callback: Any = None) -> None:
        self.subscribed.append(code)

    def get_full_tick(self, codes: list[str]) -> dict[str, Any]:
        return {c: self.env["ticks"][c] for c in codes if c in self.env["ticks"]}

    def get_market_data_ex(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {}


_COMPILED_SRC = compile(S4_DIST.read_text(encoding="gb18030"), str(S4_DIST), "exec")


def _new_ns(dry_run: bool = False) -> tuple[dict[str, Any], dict[str, Any], MockCtx]:
    env: dict[str, Any] = {
        "hhmmss": 92530, "today": "2026-12-18", "online": True,
        "avail": 250000.0, "frozen": 0.0, "positions": [],
        "orders": [], "deals": [], "ticks": {}, "sent": [],
        "cancels": [], "logs": [], "oid_seq": 0,
    }
    ns: dict[str, Any] = {}

    def get_trade_detail_data(aid: str, kind: str, dtype: str) -> list[Any]:
        if not env["online"]:
            return []
        if dtype == "ACCOUNT":
            return [MockObj(m_strAccountID=aid, m_dAvailable=env["avail"], m_dFrozenCash=env["frozen"])]
        if dtype == "POSITION":
            return [MockObj(m_strInstrumentID=p["code"], m_nVolume=p["vol"], m_nCanUseVolume=p["can"]) for p in env["positions"]]
        if dtype == "ORDER":
            return list(env["orders"])
        if dtype == "DEAL":
            return list(env["deals"])
        return []

    def passorder(op: int, ord_type: int, aid: str, code: str, pr_type: int, px: float, vol: int, strat: str, quick: int, remark: str, ctx: Any) -> str:
        env["oid_seq"] += 1
        oid = f"O{env['oid_seq']}"
        env["sent"].append({"oid": oid, "op": op, "code": code, "px": px, "vol": vol, "tag": remark, "hhmmss": env["hhmmss"]})
        env["orders"].append(MockObj(
            m_strInstrumentID=code.split(".")[0], m_nOrderStatus=50, m_strOrderSysID=oid,
            m_strRemark=remark, m_nOpType=op, m_dLimitPrice=px,
            m_nVolumeTotalOriginal=vol, m_nVolumeTraded=0, m_dTradedPrice=0.0, m_dTradeAmount=0.0,
        ))
        return oid

    def cancel(oid: str, aid: str, kind: str, ctx: Any) -> bool:
        env["cancels"].append((oid, env["hhmmss"]))
        return True

    ns["get_trade_detail_data"] = get_trade_detail_data
    ns["passorder"] = passorder
    ns["cancel"] = cancel
    exec(_COMPILED_SRC, ns)
    ns["DRY_RUN"] = dry_run
    ns["AUTO_JSON_ENABLED"] = False
    ns["TRADE_DATE"] = "2026-12-18"
    ns["LOG_MIRROR_PATH"] = ""
    ns["BRIDGE_DIR"] = ""
    ns["_today_str"] = lambda: env["today"]
    ns["_hhmmss_int"] = lambda: int(env["hhmmss"])
    ns["_trading_now_sec"] = lambda: (int(env["hhmmss"]) // 10000) * 3600 + ((int(env["hhmmss"]) % 10000) // 100) * 60 + (int(env["hhmmss"]) % 100)
    orig_log = ns["_log"]

    def _cap_log(msg: Any) -> None:
        env["logs"].append(str(msg))
        with redirect_stdout(io.StringIO()):
            orig_log(msg)

    ns["_log"] = _cap_log
    ctx = MockCtx(env)
    ns["init"](ctx)
    return ns, env, ctx


_NS, _ENV, _CTX = _new_ns(dry_run=False)
_DEFAULT_CFG = {
    k: _NS[k]
    for k in (
        "DRY_RUN", "AUTO_JSON_ENABLED", "ACCOUNT_ID", "TRADE_DATE",
        "BUY_MODE", "BUY_STRATEGY", "BUY_CODE", "BUY_BASKET", "BUY_BASKET_REF",
        "SELL_CODE", "SELL_BASKET", "SELL_BASKET_REF", "SELL_STRATEGY",
        "SELL_1455_MODE", "SELL_1455_YANG_SUBMODE", "SELL_BASKET_MODE",
        "SELL_OPEN_INIT_LEVEL", "SELL_OPEN_DELAY_SEC", "SELL_OPEN_UPTREND_MAX_SEC",
        "SELL_CHASE_STEP_SEC", "SELL_HARD_FLOOR_SEC", "SELL_LINKED_BO_WARN_PCT",
        "SELL_PRE_CLOSE", "SELL_ZT_PX", "SELL_0925_CUT_BELOW",
        "SELL_0925_TP_ABOVE", "SELL_PRE_LIMIT_TP_PX", "SELL_GUARD_ACTIVATE_PCT",
        "SELL_GUARD_FLOOR_PCT", "SELL_1455_YANG_MIN_PCT", "SELL_20CM_TRAIL_ARM_PCT",
        "SELL_20CM_TRAIL_DD_PP", "BUY_CASH_RATIO", "BUY_MAX_CASH", "BUY_FIXED_SHARES",
    )
}


def _reset_ns() -> None:
    _NS.update(_DEFAULT_CFG)
    _ENV.update({"hhmmss": 92530, "today": "2026-12-18", "online": True, "avail": 250000.0, "frozen": 0.0})
    _ENV["positions"].clear()
    _ENV["orders"].clear()
    _ENV["deals"].clear()
    _ENV["ticks"].clear()
    _ENV["sent"].clear()
    _ENV["cancels"].clear()
    _ENV["logs"].clear()
    _ENV["oid_seq"] = 0


def _is_tick01(px: float) -> bool:
    return math.isfinite(px) and abs(round(px * 100.0) - px * 100.0) < 1e-6


def _round2(val: float) -> float:
    return math.floor(val * 100.0 + 0.5 + 1e-9) / 100.0 if val >= 0.0 else -math.floor((-val) * 100.0 + 0.5 + 1e-9) / 100.0


def _board_limits(code: str, pre_close: float, is_st: bool) -> tuple[float, float, float]:
    """Return (ratio, dt_floor, zt_cap) including 5cm ST supplied via tick limits."""
    ratio = 0.05 if is_st else (0.20 if code[:2] in ("30", "68") else 0.10)
    dt = max(0.01, _round2(pre_close * (1.0 - ratio)))
    zt = max(dt, _round2(pre_close * (1.0 + ratio)))
    return ratio, dt, zt


def _st_code_and_pc(min_pc: float = 0.20, max_pc: float = 2000.0) -> st.SearchStrategy[tuple[str, float, bool]]:
    return st.tuples(
        st.sampled_from(ALL_CODES),
        st.integers(min_value=int(round(min_pc * 100)), max_value=int(round(max_pc * 100))).map(lambda x: x / 100.0),
        st.booleans(),
    )


def _st_hhmmss(start_sec: int = 9 * 3600 + 25 * 60 + 30, end_sec: int = 14 * 3600 + 59 * 60 + 59) -> st.SearchStrategy[int]:
    return st.integers(min_value=start_sec, max_value=end_sec).map(
        lambda s: (s // 3600) * 10000 + ((s % 3600) // 60) * 100 + (s % 60)
    )


def _price_in_band(dt: float, zt: float, allow_zero: bool = True) -> st.SearchStrategy[float]:
    lo = int(round(dt * 100))
    hi = int(round(zt * 100))
    base = st.integers(min_value=lo, max_value=hi).map(lambda x: x / 100.0)
    return st.one_of(st.just(0.0), base) if allow_zero else base


@HYP_SETTINGS
@given(spec=_st_code_and_pc(min_pc=0.20, max_pc=2000.0))
def test_prop_01_round2_and_limit_bounds_10cm_20cm_5cm(spec: tuple[str, float, bool]) -> None:
    code, pre_close, is_st = spec
    ratio, exp_dt, exp_zt = _board_limits(code, pre_close, is_st)
    tk: dict[str, Any] = {"lastClose": pre_close}
    if is_st:
        tk["upperLimit"] = exp_zt
        tk["lowerLimit"] = exp_dt
        eff_zt = _NS["_resolve_eff_zt_cap"](code, 0.0, tk)
        eff_dt = _NS["_resolve_eff_dt_floor"](code, pre_close, tk)
    else:
        eff_zt = _NS["_calc_zt_px"](code, pre_close)
        eff_dt = _NS["_calc_dt_px"](code, pre_close)
    assert _is_tick01(eff_zt) and _is_tick01(eff_dt)
    assert eff_zt == exp_zt and eff_dt == exp_dt
    assert 0.01 <= eff_dt < pre_close < eff_zt or (pre_close <= 0.25 and 0.01 <= eff_dt <= pre_close <= eff_zt)


@HYP_SETTINGS
@given(
    spec=_st_code_and_pc(min_pc=0.20, max_pc=2000.0),
    data=st.data(),
)
def test_prop_02_cage_buy_px_invariants(spec: tuple[str, float, bool], data: st.DataObject) -> None:
    code, pre_close, is_st = spec
    _, dt, zt = _board_limits(code, pre_close, is_st)
    ask1 = data.draw(_price_in_band(dt, zt))
    bid1 = data.draw(_price_in_band(dt, zt))
    last = data.draw(_price_in_band(dt, zt))
    op = data.draw(_price_in_band(dt, zt))
    tk: dict[str, Any] = {
        "lastClose": pre_close, "lastPrice": last, "open": op,
        "askPrice": [ask1, 0.0, 0.0, 0.0, 0.0],
        "bidPrice": [bid1, 0.0, 0.0, 0.0, 0.0],
        "upperLimit": zt, "lowerLimit": dt,
    }
    px = _NS["_calc_cage_buy_px"](tk, zt)
    assert _is_tick01(px)
    assert 0.01 <= px <= zt
    bench = ask1 if ask1 > 0.0 else (bid1 if bid1 > 0.0 else (last if last > 0.0 else (op if op > 0.0 else pre_close)))
    cage_hi = _round2(max(bench * 1.02, bench + 0.10))
    assert px <= min(zt, cage_hi) + 1e-9


@HYP_SETTINGS
@given(
    spec=_st_code_and_pc(min_pc=0.20, max_pc=2000.0),
    hhmmss=_st_hhmmss(),
    level=st.sampled_from(SELL_LEVELS),
    data=st.data(),
)
def test_prop_03_cage_sell_px_and_ladder_invariants(
    spec: tuple[str, float, bool], hhmmss: int, level: str, data: st.DataObject
) -> None:
    code, pre_close, is_st = spec
    _, dt, zt = _board_limits(code, pre_close, is_st)
    bids = data.draw(st.lists(_price_in_band(dt, zt), min_size=0, max_size=5))
    ask1 = data.draw(_price_in_band(dt, zt))
    last = data.draw(_price_in_band(dt, zt))
    op = data.draw(_price_in_band(dt, zt))
    tk: dict[str, Any] = {
        "lastClose": pre_close, "lastPrice": last, "open": op,
        "bidPrice": bids, "askPrice": [ask1, 0.0, 0.0, 0.0, 0.0],
        "upperLimit": zt, "lowerLimit": dt,
    }
    cage_px = _NS["_calc_cage_sell_px"](tk, dt)
    ord_px = _NS["_calc_sell_order_px"](tk, dt, pre_close, hhmmss)
    lad_px = _NS["_calc_sell_ladder_px"](tk, dt, pre_close, hhmmss, level=level, zt_px=zt)
    for px in (cage_px, ord_px, lad_px):
        assert _is_tick01(px)
        assert dt <= px <= zt
    if hhmmss >= 145700:
        assert ord_px == dt and lad_px == dt
    else:
        b1 = bids[0] if bids else 0.0
        bench = b1 if b1 > 0.0 else (ask1 if ask1 > 0.0 else (last if last > 0.0 else (op if op > 0.0 else pre_close)))
        cage_lo = max(0.01, _round2(min(bench * 0.98, bench - 0.10)))
        assert cage_px >= max(dt, cage_lo) - 1e-9
        assert ord_px == cage_px
        assert lad_px >= cage_px - 1e-9


@HYP_SETTINGS
@given(
    spec=_st_code_and_pc(min_pc=0.20, max_pc=2000.0),
    max_chase_pct=st.floats(min_value=0.0, max_value=25.0, allow_nan=False, allow_infinity=False),
    data=st.data(),
)
def test_prop_04_pre_bury_buy_and_preopen_sell_bounds(
    spec: tuple[str, float, bool], max_chase_pct: float, data: st.DataObject
) -> None:
    code, pre_close, is_st = spec
    _, dt, zt = _board_limits(code, pre_close, is_st)
    open_ref = data.draw(_price_in_band(dt, zt, allow_zero=False))
    bpx = _NS["_calc_pre_bury_buy_px"](open_ref, zt, max_chase_pct)
    spx = _NS["_calc_yield_20cm_preopen_sell_px"](open_ref, dt)
    assert _is_tick01(bpx) and _is_tick01(spx)
    assert 0.01 <= bpx <= zt
    assert bpx <= _round2(open_ref * (1.0 + max_chase_pct / 100.0)) + 1e-9
    assert dt <= spx <= max(dt, open_ref)
    assert spx >= max(dt, _round2(open_ref * 0.98)) - 1e-9


@HYP_SETTINGS
@given(
    spec=_st_code_and_pc(min_pc=0.20, max_pc=2000.0),
    was_holding=st.booleans(),
    level=st.sampled_from(SELL_LEVELS),
    hhmmss=_st_hhmmss(9 * 3600 + 30 * 60 + 3, 9 * 3600 + 34 * 60 + 59),
)
def test_prop_05_sealed_zt_and_dt_orderbook_and_sell_guard(
    spec: tuple[str, float, bool], was_holding: bool, level: str, hhmmss: int
) -> None:
    _reset_ns()
    code, pre_close, is_st = spec
    _, dt, zt = _board_limits(code, pre_close, is_st)
    _NS["SELL_OPEN_DELAY_SEC"] = 3
    _NS["SELL_OPEN_UPTREND_MAX_SEC"] = 60
    _ENV["hhmmss"] = hhmmss
    _ENV["positions"] = [{"code": code.split(".")[0], "vol": 1000, "can": 1000}]

    # Sealed limit-up: ask1=0, askVol[0]=0, bid1=zt
    tk_zt = {
        "lastPrice": zt, "lastClose": pre_close, "open": zt,
        "bidPrice": [zt, _round2(max(dt, zt - 0.01)), 0.0, 0.0, 0.0],
        "askPrice": [0.0, 0.0, 0.0, 0.0, 0.0],
        "bidVol": [50000, 1000, 0, 0, 0], "askVol": [0, 0, 0, 0, 0],
        "upperLimit": zt, "lowerLimit": dt,
    }
    assert _NS["_is_sealed_zt"](tk_zt, zt) is True
    assert _NS["_is_sealed_dt"](tk_zt, dt) is False
    assert 0.01 <= _NS["_calc_cage_buy_px"](tk_zt, zt) <= zt
    assert dt <= _NS["_calc_sell_ladder_px"](tk_zt, dt, pre_close, hhmmss, level=level, zt_px=zt) <= zt
    slot_zt = _NS["_new_sell_slot"]()
    slot_zt["uptrend_holding"] = was_holding
    ok_zt, note_zt = _NS["_eval_open_sell_uptrend_gate"](slot_zt, code, tk_zt, zt, dt, zt, hhmmss, "bid1")
    assert ok_zt is True and slot_zt["uptrend_holding"] is False
    assert note_zt == ("封涨停即兑现" if was_holding else "")

    # Sealed limit-down: bid1=0, bidVol[0]=0, ask1=dt
    tk_dt = {
        "lastPrice": dt, "lastClose": pre_close, "open": dt,
        "bidPrice": [0.0, 0.0, 0.0, 0.0, 0.0],
        "askPrice": [dt, _round2(min(zt, dt + 0.01)), 0.0, 0.0, 0.0],
        "bidVol": [0, 0, 0, 0, 0], "askVol": [50000, 1000, 0, 0, 0],
        "upperLimit": zt, "lowerLimit": dt,
    }
    assert _NS["_is_sealed_dt"](tk_dt, dt) is True
    assert _NS["_is_sealed_zt"](tk_dt, zt) is False
    assert _NS["_calc_cage_sell_px"](tk_dt, dt) == dt
    assert _NS["_calc_sell_ladder_px"](tk_dt, dt, pre_close, hhmmss, level=level, zt_px=zt) == dt
    slot_dt = _NS["_new_sell_slot"]()
    slot_dt["uptrend_holding"] = was_holding
    ok_dt, note_dt = _NS["_eval_open_sell_uptrend_gate"](slot_dt, code, tk_dt, dt, dt, zt, hhmmss, "bid1")
    assert ok_dt is True and note_dt == "" and slot_dt["uptrend_holding"] is False
    slot_defer = _NS["_new_sell_slot"]()
    _NS["_trigger_sell_chase_slot"](_CTX, slot_defer, code, tk_dt, dt, "test_dt", None, pre_close, "bid1", True, zt)
    assert len(_ENV["sent"]) == 0 and slot_defer["sell_active"] is True


_DEGEN_VAL = st.one_of(
    st.none(),
    st.just(0),
    st.just(0.0),
    st.just(-1.0),
    st.just(float("nan")),
    st.just(float("inf")),
    st.just(float("-inf")),
    st.just("bad"),
    st.floats(min_value=-100.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
)
_DEGEN_ARR = st.one_of(st.none(), st.just([]), st.lists(_DEGEN_VAL, min_size=1, max_size=6))


@HYP_SETTINGS
@given(
    tick=st.one_of(
        st.none(),
        st.just({}),
        st.fixed_dictionaries({
            "lastPrice": _DEGEN_VAL, "lastClose": _DEGEN_VAL, "open": _DEGEN_VAL,
            "volume": _DEGEN_VAL, "amount": _DEGEN_VAL,
            "bidPrice": _DEGEN_ARR, "askPrice": _DEGEN_ARR,
            "bidVol": _DEGEN_ARR, "askVol": _DEGEN_ARR,
        }),
    ),
    zt=st.one_of(st.just(0.0), st.just(float("nan")), st.floats(min_value=10.0, max_value=100.0)),
    dt=st.one_of(st.just(0.0), st.just(float("nan")), st.floats(min_value=0.01, max_value=9.99)),
    hhmmss=_st_hhmmss(),
    level=st.sampled_from(SELL_LEVELS),
)
def test_prop_06_degenerate_empty_nan_none_inverted_orderbook(
    tick: Any, zt: float, dt: float, hhmmss: int, level: str
) -> None:
    bpx = _NS["_calc_cage_buy_px"](tick, zt)
    spx = _NS["_calc_cage_sell_px"](tick, dt)
    opx = _NS["_calc_sell_order_px"](tick, dt, 10.0, hhmmss)
    lpx = _NS["_calc_sell_ladder_px"](tick, dt, 10.0, hhmmss, level=level, zt_px=zt)
    vwap = _NS["_calc_vwap"](tick, "000001.SZ", 10.0)
    eff_b1 = _NS["_extract_eff_bid1"](tick, 0.0)
    is_zt = _NS["_is_sealed_zt"](tick, zt)
    is_dt = _NS["_is_sealed_dt"](tick, dt)
    dirty, _ = _NS["_is_dirty_or_halted_tick"](tick, 10.0, zt if math.isfinite(zt) else 0.0, dt if math.isfinite(dt) else 0.0, hhmmss)
    for px in (bpx, spx, opx, lpx, vwap, eff_b1):
        assert isinstance(px, float) and math.isfinite(px) and px >= 0.0
    assert spx >= 0.01 and opx >= 0.01 and lpx >= 0.01
    assert isinstance(is_zt, bool) and isinstance(is_dt, bool) and isinstance(dirty, bool)
    if tick is None or tick == {}:
        assert is_zt is False and is_dt is False


@HYP_SETTINGS
@given(
    spec=_st_code_and_pc(min_pc=0.50, max_pc=500.0),
    vol_hands=st.integers(min_value=1, max_value=10_000_000),
    unit_mult=st.sampled_from((1.0, 100.0)),
    data=st.data(),
)
def test_prop_07_vwap_dimensional_and_bounds(
    spec: tuple[str, float, bool], vol_hands: int, unit_mult: float, data: st.DataObject
) -> None:
    code, pre_close, _ = spec
    _, dt, zt = _board_limits(code, pre_close, False)
    true_vwap = data.draw(_price_in_band(dt, zt, allow_zero=False))
    last_lo = max(dt, _round2(true_vwap * 0.80))
    last_hi = min(zt, _round2(true_vwap * 1.20))
    if last_lo > last_hi:
        last_px = true_vwap
    else:
        last_px = data.draw(_price_in_band(last_lo, last_hi, allow_zero=False))
    tk = {"lastPrice": last_px, "lastClose": pre_close, "volume": float(vol_hands), "amount": true_vwap * vol_hands * unit_mult}
    got = _NS["_calc_vwap"](tk, code, pre_close)
    assert math.isfinite(got) and got > 0.0
    assert abs(got - true_vwap) <= max(0.01, true_vwap * 1e-6)
    wild = {"lastPrice": 10.0, "lastClose": 10.0, "volume": 1e-307, "amount": 1e307}
    assert _NS["_calc_vwap"](wild, code, 10.0) == 0.0
    wild2 = {"lastPrice": 10.0, "lastClose": 10.0, "volume": 1e307, "amount": 1e-307}
    assert _NS["_calc_vwap"](wild2, code, 10.0) == 0.0


@HYP_SETTINGS
@given(
    code=st.sampled_from(ALL_CODES),
    plan_pc=st.integers(min_value=200, max_value=50000).map(lambda x: x / 100.0),
    split_ratio=st.floats(min_value=0.30, max_value=0.99, allow_nan=False, allow_infinity=False),
    glitch=st.booleans(),
)
def test_prop_08_ex_rights_dividend_jump_and_glitch_guard(
    code: str, plan_pc: float, split_ratio: float, glitch: bool
) -> None:
    _reset_ns()
    live_pc = _round2(plan_pc * split_ratio)
    _, dt_live, zt_live = _board_limits(code, live_pc, False)
    cut_orig = _round2(plan_pc * 0.96)
    tp_orig = _round2(plan_pc * 1.07)
    _NS["SELL_CODE"] = code
    _NS["SELL_PRE_CLOSE"] = plan_pc
    _NS["SELL_ZT_PX"] = _NS["_calc_zt_px"](code, plan_pc)
    _NS["SELL_0925_CUT_BELOW"] = cut_orig
    _NS["SELL_0925_TP_ABOVE"] = 9999.0  # sentinel must stay untouched
    _NS["SELL_PRE_LIMIT_TP_PX"] = tp_orig
    ref_px = _round2(zt_live * 1.25) if glitch else live_pc
    tk = {"lastClose": live_pc, "lastPrice": ref_px, "open": ref_px, "upperLimit": zt_live, "lowerLimit": dt_live}
    slot = _NS["_new_sell_slot"]()
    new_pc, new_zt = _NS["_check_runtime_ex_div_rescale"](slot, code, tk)
    assert math.isfinite(new_pc) and math.isfinite(new_zt)
    assert _is_tick01(new_pc) and _is_tick01(new_zt)
    if glitch:
        assert new_pc == plan_pc and slot["ex_div_warned"] is False
        assert _NS["SELL_0925_CUT_BELOW"] == cut_orig
    else:
        assert slot["ex_div_warned"] is True
        assert _NS["SELL_0925_TP_ABOVE"] == 9999.0
        if abs(live_pc / plan_pc - 1.0) > 0.005:
            assert new_pc == live_pc
            assert new_zt == zt_live
            assert _NS["SELL_0925_CUT_BELOW"] == _round2(cut_orig * (live_pc / plan_pc))
            assert _NS["SELL_PRE_LIMIT_TP_PX"] == _round2(tp_orig * (live_pc / plan_pc))
        else:
            assert new_pc == plan_pc


@HYP_SETTINGS
@given(
    code=st.sampled_from(ALL_CODES),
    avail_cash=st.one_of(
        st.just(0.0), st.just(-100.0), st.just(float("nan")), st.just(float("inf")),
        st.floats(min_value=0.01, max_value=10_000_000.0, allow_nan=False, allow_infinity=False),
    ),
    lim_px=st.one_of(
        st.just(0.0), st.just(0.004), st.just(float("nan")),
        st.integers(min_value=1, max_value=200000).map(lambda x: x / 100.0),
    ),
    cash_ratio=st.one_of(
        st.just(float("nan")), st.just(float("inf")), st.just(float("-inf")),
        st.floats(min_value=-0.5, max_value=1.5, allow_nan=False, allow_infinity=False),
    ),
    max_cash=st.one_of(st.just(0.0), st.floats(min_value=0.0, max_value=5_000_000.0, allow_nan=False, allow_infinity=False)),
    fixed_shares=st.one_of(st.just(0), st.integers(min_value=1, max_value=5000)),
)
def test_prop_09_buy_lot_sizing_and_budget_invariants(
    code: str, avail_cash: float, lim_px: float, cash_ratio: float, max_cash: float, fixed_shares: int
) -> None:
    shares, _ = _NS["_calc_buy_shares"](code, avail_cash, lim_px, cash_ratio=cash_ratio, max_cash=max_cash, fixed_shares=fixed_shares)
    is_star = code[:3] in ("688", "689")
    assert isinstance(shares, int) and shares >= 0
    if shares > 0:
        px2 = _round2(lim_px)
        assert math.isfinite(avail_cash) and avail_cash > 0.0 and px2 > 0.0
        safe_avail = avail_cash - max(10.0, avail_cash * 0.003)
        assert shares * px2 <= safe_avail + 1e-5
        assert shares * px2 <= avail_cash + 1e-5
        if max_cash > 0.0:
            assert shares * px2 <= max_cash + 1e-5
        if fixed_shares == 0:
            assert shares % 100 == 0
            assert shares >= (200 if is_star else 100)
        else:
            assert shares == fixed_shares
            assert (shares >= 200) if is_star else (shares >= 100 and shares % 100 == 0)


@HYP_SETTINGS
@given(
    code=st.sampled_from(ALL_CODES),
    tot=st.one_of(st.just(0), st.integers(min_value=1, max_value=99), st.just(150), st.just(1237), st.integers(min_value=100, max_value=50000)),
    data=st.data(),
)
def test_prop_10_sell_odd_lot_liquidation_invariants(code: str, tot: int, data: st.DataObject) -> None:
    _reset_ns()
    can_sell = data.draw(st.integers(min_value=0, max_value=tot))
    is_star = code[:3] in ("688", "689")
    dry_qty, is_sim = _NS["_dry_sell_shares"](code, tot, can_sell)
    assert isinstance(dry_qty, int) and dry_qty >= 0
    if can_sell > 0:
        assert dry_qty == can_sell and is_sim is False
    elif tot > 0:
        assert dry_qty == 0 and is_sim is False
    else:
        assert dry_qty == (200 if is_star else 100) and is_sim is True

    _ENV["hhmmss"] = 93010
    _ENV["positions"] = [{"code": code.split(".")[0], "vol": tot, "can": can_sell}] if tot > 0 else []
    _, dt, zt = _board_limits(code, 20.0, False)
    tk = {
        "lastPrice": 20.0, "lastClose": 20.0, "open": 20.0,
        "bidPrice": [19.99, 19.98, 19.97, 19.96, 19.95],
        "askPrice": [20.01, 20.02, 20.03, 20.04, 20.05],
        "bidVol": [500, 500, 500, 500, 500], "askVol": [500, 500, 500, 500, 500],
        "upperLimit": zt, "lowerLimit": dt,
    }
    slot = _NS["_new_sell_slot"]()
    _NS["_trigger_sell_chase_slot"](_CTX, slot, code, tk, dt, "odd_lot_test", None, 20.0, "bid1", True, zt)
    if tot == 0 or can_sell == 0:
        assert len(_ENV["sent"]) == 0
    elif 0 < can_sell < 100 and can_sell < tot:
        assert len(_ENV["sent"]) == 0 and slot["odd_lot_warned"] is True
    else:
        assert len(_ENV["sent"]) == 1
        sent = _ENV["sent"][0]
        assert sent["vol"] == can_sell and 0 < sent["vol"] <= tot
        assert dt <= sent["px"] <= zt


@HYP_SETTINGS
@given(
    delay_sec=st.one_of(st.booleans(), st.integers(min_value=-10, max_value=200)),
    uptrend_max_sec=st.one_of(st.booleans(), st.integers(min_value=-10, max_value=200)),
    init_level=st.sampled_from(SELL_LEVELS),
)
def test_prop_11_v254_config_and_iron_lock_5_cross_field(
    delay_sec: Any, uptrend_max_sec: Any, init_level: str
) -> None:
    _reset_ns()
    _NS["SELL_OPEN_DELAY_SEC"] = delay_sec
    _NS["SELL_OPEN_UPTREND_MAX_SEC"] = uptrend_max_sec
    _NS["SELL_OPEN_INIT_LEVEL"] = init_level
    errs, _ = _NS["_validate_config"]()
    payload = {
        "schema": "v25_daily_order_signal_v1", "trade_date": "2026-12-18",
        "signal_id": "2026-12-18_hyp_test", "generated_at_cst": "2026-12-18 09:26:00",
        "buy": {"BUY_MODE": "NONE"},
        "sell": {
            "SELL_OPEN_DELAY_SEC": delay_sec,
            "SELL_OPEN_UPTREND_MAX_SEC": uptrend_max_sec,
            "SELL_OPEN_INIT_LEVEL": init_level,
        },
    }
    ok_j, _, _ = _NS["_v25_validate_json_payload"](payload, "2026-12-18")
    valid_delay = isinstance(delay_sec, int) and not isinstance(delay_sec, bool) and 0 <= delay_sec <= 180
    valid_up = isinstance(uptrend_max_sec, int) and not isinstance(uptrend_max_sec, bool) and 0 <= uptrend_max_sec <= 180
    expected_ok = (
        valid_delay and valid_up
        and not (uptrend_max_sec > 0 and uptrend_max_sec < delay_sec)
        and not (init_level == "prebury" and uptrend_max_sec > 0)
    )
    assert (len(errs) == 0) is expected_ok
    assert ok_j is expected_ok


@HYP_SETTINGS
@given(
    delay_sec=st.integers(min_value=0, max_value=180),
    hhmmss=_st_hhmmss(9 * 3600 + 20 * 60, 9 * 3600 + 40 * 60),
    bid1=st.one_of(st.just(0.0), st.integers(min_value=100, max_value=5000).map(lambda x: x / 100.0)),
    open_px=st.one_of(st.just(0.0), st.integers(min_value=100, max_value=5000).map(lambda x: x / 100.0)),
    init_level=st.sampled_from(SELL_LEVELS),
)
def test_prop_12_v254_baseline_bid1_window_invariant(
    delay_sec: int, hhmmss: int, bid1: float, open_px: float, init_level: str
) -> None:
    _reset_ns()
    _NS["SELL_OPEN_DELAY_SEC"] = delay_sec
    _NS["SELL_OPEN_INIT_LEVEL"] = init_level
    ready_hms = _NS["_open_sell_ready_hhmmss"]()
    slot = _NS["_new_sell_slot"]()
    tk = {"bidPrice": [bid1, 0.0, 0.0, 0.0, 0.0], "lastPrice": 0.0}
    _NS["_record_open_sell_baseline_bid1"](slot, tk, open_px, hhmmss, ready_hms)
    eff_b1 = bid1 if bid1 > 0.0 else open_px
    if 93000 <= hhmmss < ready_hms and eff_b1 > 0.0:
        assert slot["uptrend_base_bid1"] == eff_b1
        # Once recorded, baseline must stay immutable on later ticks
        tk2 = {"bidPrice": [eff_b1 + 5.0, 0.0, 0.0, 0.0, 0.0], "lastPrice": eff_b1 + 5.0}
        _NS["_record_open_sell_baseline_bid1"](slot, tk2, open_px + 5.0, hhmmss, ready_hms)
        assert slot["uptrend_base_bid1"] == eff_b1
    else:
        assert slot["uptrend_base_bid1"] == 0.0


@HYP_SETTINGS
@given(
    delay_sec=st.integers(min_value=0, max_value=60),
    max_sec=st.integers(min_value=0, max_value=120),
    init_level=st.sampled_from(SELL_LEVELS),
    base_b1=st.integers(min_value=500, max_value=5000).map(lambda x: x / 100.0),
    delta_1=st.integers(min_value=-30, max_value=30).map(lambda x: x / 100.0),
    delta_2=st.integers(min_value=-30, max_value=30).map(lambda x: x / 100.0),
    elapsed=st.integers(min_value=0, max_value=130),
)
def test_prop_13_v254_uptrend_state_machine_invariants(
    delay_sec: int, max_sec: int, init_level: str, base_b1: float,
    delta_1: float, delta_2: float, elapsed: int,
) -> None:
    _reset_ns()
    _NS["SELL_OPEN_DELAY_SEC"] = delay_sec
    _NS["SELL_OPEN_UPTREND_MAX_SEC"] = max_sec
    _NS["SELL_OPEN_INIT_LEVEL"] = init_level
    pre_close = base_b1
    _, dt, zt = _board_limits("002472.SZ", pre_close, False)
    cur_sec = 9 * 3600 + 30 * 60 + delay_sec + elapsed
    hhmmss = (cur_sec // 3600) * 10000 + ((cur_sec % 3600) // 60) * 100 + (cur_sec % 60)
    _ENV["hhmmss"] = hhmmss
    b1_now = max(dt, min(zt, _round2(base_b1 + delta_1)))
    slot = _NS["_new_sell_slot"]()
    slot["uptrend_base_bid1"] = base_b1
    tk = {
        "lastPrice": b1_now, "lastClose": pre_close, "open": base_b1,
        "bidPrice": [b1_now, dt, dt, dt, dt], "askPrice": [min(zt, _round2(b1_now + 0.01)), zt, zt, zt, zt],
        "bidVol": [500, 500, 500, 500, 500], "askVol": [500, 500, 500, 500, 500],
    }
    ok1, note1 = _NS["_eval_open_sell_uptrend_gate"](slot, "002472.SZ", tk, base_b1, dt, zt, hhmmss, init_level)
    if max_sec <= 0 or max_sec <= delay_sec or init_level == "prebury" or hhmmss >= 93500:
        assert ok1 is True and note1 == "" and slot["uptrend_holding"] is False
        return
    cap_hms = _NS["_open_sell_uptrend_cap_hhmmss"]()
    if hhmmss >= cap_hms:
        assert ok1 is True and slot["uptrend_holding"] is False
        return
    if b1_now > base_b1 + 1e-6:
        assert ok1 is False and slot["uptrend_holding"] is True
        b1_next = max(dt, min(zt, _round2(b1_now + delta_2)))
        tk_n = dict(tk, lastPrice=b1_next, bidPrice=[b1_next, dt, dt, dt, dt])
        next_hms = hhmmss + 1 if (hhmmss % 100) < 59 else hhmmss
        if next_hms >= cap_hms or next_hms >= 93500:
            next_hms = hhmmss
        _ENV["hhmmss"] = next_hms
        ok2, note2 = _NS["_eval_open_sell_uptrend_gate"](slot, "002472.SZ", tk_n, base_b1, dt, zt, next_hms, init_level)
        if b1_next < b1_now - 1e-6:
            assert ok2 is True and slot["uptrend_holding"] is False and "拐头" in note2
        else:
            assert ok2 is False and slot["uptrend_holding"] is True
    else:
        assert ok1 is True and slot["uptrend_holding"] is False


@HYP_SETTINGS
@given(
    spec=_st_code_and_pc(min_pc=0.20, max_pc=2000.0),
    hhmmss=_st_hhmmss(),
    level=st.sampled_from(SELL_LEVELS),
    data=st.data(),
)
def test_prop_14_inverted_bid_gt_ask_orderbook(
    spec: tuple[str, float, bool], hhmmss: int, level: str, data: st.DataObject
) -> None:
    code, pre_close, is_st = spec
    _, dt, zt = _board_limits(code, pre_close, is_st)
    ask1 = data.draw(_price_in_band(dt, zt, allow_zero=False))
    bid1 = data.draw(_price_in_band(ask1, zt, allow_zero=False))
    tk: dict[str, Any] = {
        "lastPrice": ask1, "lastClose": pre_close, "open": pre_close,
        "bidPrice": [bid1, ask1, dt, dt, dt],
        "askPrice": [ask1, bid1, zt, zt, zt],
        "bidVol": [500, 500, 500, 500, 500],
        "askVol": [500, 500, 500, 500, 500],
        "upperLimit": zt, "lowerLimit": dt,
    }
    bpx = _NS["_calc_cage_buy_px"](tk, zt)
    spx = _NS["_calc_cage_sell_px"](tk, dt)
    lpx = _NS["_calc_sell_ladder_px"](tk, dt, pre_close, hhmmss, level=level, zt_px=zt)
    for px in (bpx, spx, lpx):
        assert _is_tick01(px) and dt <= px <= zt
    if hhmmss >= 145700:
        assert lpx == dt
    else:
        assert lpx >= spx - 1e-9
