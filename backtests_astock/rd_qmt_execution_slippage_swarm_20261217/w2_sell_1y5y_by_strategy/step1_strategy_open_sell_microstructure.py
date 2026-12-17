#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_strategy_open_sell_microstructure.py — Per-strategy 1m (1Y) & 5m (5Y/active) open-sell microstructure."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
for _p in (
    CUR,
    SIM / "backtests_astock/rd_prior_surge_all_strategies_20261217",
    SIM / "backtests_astock/rd_abn10d_oneboard_veto_20261215",
    SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track4_v3_critic",
    SIM / "backtests_astock/rd_lingering_dragon_repeat_20261214/w3_integration",
    SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _w2_data_lib as lib  # noqa: E402
from _t2_yield_data import load_universal_stk_map  # noqa: E402
from s5_tier2_uncond_yield_engine import prepare_tier2_candidates  # noqa: E402
from run_stage2_full_showdown import _norm_tr  # noqa: E402
from _gate5_engine_helper import run_s6_forward_mirror  # noqa: E402
import _fm_pit_audit as pa  # noqa: E402
from step3_portfolio_ablation import make_rank_fn  # noqa: E402


def _collect_portfolio_yield_events(caches: dict[str, Any]) -> list[dict[str, Any]]:
    """Run S6.1 Arch2b forward mirror across M2 + M3 + Ext26 to capture exact portfolio yield events."""
    w4d, s5, s6 = caches["w4d"], caches["s5"], caches["s6"]
    prev_all, mkt_amt_t = caches["prev_all"], caches["mkt_amt_t"]
    ice_3d_max, hs300_map = caches["ice_3d_max"], caches["hs300_map"]
    zdjk_fn = pa.make_strict_zdjk_checker(pa.load_zdjk_records())
    rk_fn = make_rank_fn()

    abn_raw = _norm_tr(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track2_abn_m5b/abn_combo/opt_trades.parquet")
    t2_abn = prepare_tier2_candidates(abn_raw, "Abn_1s", prev_all, mkt_amt_t, ice_3d_max, min_amt_t=1.3, sub_prio=0.0)
    t2_ext = pd.concat([t2_abn, s6["t2_d4b"]], ignore_index=True)

    v2_base, v3_base, v3_ext = w4d["v2_plus_a"], w4d["v3_plus_a"], s6["v3_ext"]
    all_codes = (
        set(v2_base["code6"].astype(str).str.zfill(6))
        | set(v3_base["code6"].astype(str).str.zfill(6))
        | set(v3_ext["code6"].astype(str).str.zfill(6))
        | set(t2_ext["code6"].astype(str).str.zfill(6))
    )
    for lj in pd.concat([v2_base["legs_json"], v3_base["legs_json"], v3_ext["legs_json"]]).dropna():
        for lg in json.loads(lj):
            all_codes.add(str(lg["code6"]).zfill(6))
    stk_map = load_universal_stk_map(all_codes, min_date="2021-01-01")

    r2 = run_s6_forward_mirror(v2_base, t2_abn, stk_map, rk_fn, s5["cal_h"], prev_all, hs300_map, 120.0, 30.0, "plan_A")
    r3 = run_s6_forward_mirror(
        v3_base, t2_abn, stk_map, rk_fn, s5["cal_l"], prev_all, hs300_map, 120.0, 30.0, "plan_A",
        zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t,
    )
    cal_26 = [str(d) for d in s6["cal_2026"]]
    re = run_s6_forward_mirror(
        v3_ext, t2_ext, stk_map, rk_fn, cal_26, prev_all, hs300_map, 120.0, 30.0, "plan_A",
        zdjk_fn=zdjk_fn, apply_u1_zdjk=True, mkt_amt_map=mkt_amt_t,
    )

    out = []
    seen = set()
    for ep, res in [("M2", r2), ("M3", r3), ("Ext26", re)]:
        for ev in res["yield_events"]:
            k = (str(ev["dt"])[:10], str(ev["code6"]).zfill(6))
            if k in seen:
                continue
            seen.add(k)
            sid_norm = "s_abn12" if ev["from"] == "Abn_1s" else str(ev["from"])
            out.append({"strategy_id": sid_norm, "sell_date": k[0], "code6": k[1], "yield_to": ev["to"], "epoch": ep})
    return out


def _classify_open_regime(open_ret_pct: float) -> str:
    if not np.isfinite(open_ret_pct):
        return "UNK"
    if open_ret_pct < -4.0:
        return "1_DEEP_LT_M4"
    if open_ret_pct < -1.0:
        return "2_WEAK_M4_M1"
    if open_ret_pct < 1.0:
        return "3_FLAT_M1_P1"
    if open_ret_pct < 5.0:
        return "4_HIGH_P1_P5"
    return "5_SURGE_GE_P5"


def _classify_native_sell_type(sid: str, er: str, open_ret: float, gross_ret: float) -> str:
    er_l = er.lower()
    if any(k in er_l for k in ("fail_open", "d1weak", "dev93", "dev95", "dt_defer", "ztbreak_dt")):
        return "STOP_OPEN_0925"
    if np.isfinite(open_ret) and open_ret < -0.01:
        return "STOP_OPEN_0925"
    if np.isfinite(open_ret) and open_ret < 0.0 and gross_ret <= 0.02:
        return "STOP_OPEN_0925"
    if np.isfinite(open_ret) and open_ret >= 0.02:
        return "TP_OPEN_0925"
    if gross_ret > 0.02:
        return "TP_OPEN_0925"
    return "STOP_OPEN_0925"


def _extract_1m_metrics(bars: dict[int, dict[str, float]] | None, sfc_row: dict[str, Any] | None) -> dict[str, Any]:
    if not bars or not sfc_row:
        return {"has_1m": False}
    b930 = bars.get(930)
    b931 = bars.get(931)
    if not b930 or not b931 or b930["open"] <= 0:
        return {"has_1m": False}
    op0 = b930["open"]
    pc = sfc_row["pre_close"]
    dt_px = sfc_row["dt_px"]
    day_cl = sfc_row["close"]

    def _bps(px: float | None) -> float:
        return round((px / op0 - 1.0) * 10000.0, 1) if (px is not None and px > 0) else np.nan

    b932, b933, b935, b940 = bars.get(932), bars.get(933), bars.get(935), bars.get(940)
    l931 = b931["low"]
    c935 = b935["close"] if b935 else np.nan
    return {
        "has_1m": True,
        "m1_open_ret_bps": round((op0 / pc - 1.0) * 10000.0, 1) if pc > 0 else np.nan,
        "m1_0931_low_bps": _bps(l931),
        "m1_0931_high_bps": _bps(b931["high"]),
        "m1_0931_close_bps": _bps(b931["close"]),
        "m1_0932_close_bps": _bps(b932["close"] if b932 else None),
        "m1_0933_close_bps": _bps(b933["close"] if b933 else None),
        "m1_0935_close_bps": _bps(c935 if np.isfinite(c935) else None),
        "m1_0940_close_bps": _bps(b940["close"] if b940 else None),
        "m1_bounce_931low_to_935_bps": round((c935 / l931 - 1.0) * 10000.0, 1) if (np.isfinite(c935) and l931 > 0) else np.nan,
        "m1_0931_below_m120": int(l931 <= op0 * 0.988 + 1e-6),
        "m1_0931_touch_dt": int(l931 <= dt_px + 1e-6) if dt_px > 0 else 0,
        "m1_open_dt": int(op0 <= dt_px + 1e-6) if dt_px > 0 else 0,
        "m1_close_dt": int(day_cl <= dt_px + 1e-6) if dt_px > 0 else 0,
    }


def _extract_5m_metrics(bars: dict[int, dict[str, float]] | None, sfc_row: dict[str, Any] | None) -> dict[str, Any]:
    if not bars or not sfc_row:
        return {"has_5m": False}
    b935 = bars.get(935)
    if not b935 or b935["open"] <= 0:
        return {"has_5m": False}
    op0 = b935["open"]
    pc = sfc_row["pre_close"]
    dt_px = sfc_row["dt_px"]
    day_cl = sfc_row["close"]

    def _bps(px: float | None) -> float:
        return round((px / op0 - 1.0) * 10000.0, 1) if (px is not None and px > 0) else np.nan

    b940, b1000 = bars.get(940), bars.get(1000)
    l935 = b935["low"]
    c940 = b940["close"] if b940 else np.nan
    return {
        "has_5m": True,
        "m5_open_ret_bps": round((op0 / pc - 1.0) * 10000.0, 1) if pc > 0 else np.nan,
        "m5_0935_low_bps": _bps(l935),
        "m5_0935_high_bps": _bps(b935["high"]),
        "m5_0935_close_bps": _bps(b935["close"]),
        "m5_0940_low_bps": _bps(b940["low"] if b940 else None),
        "m5_0940_close_bps": _bps(c940 if np.isfinite(c940) else None),
        "m5_1000_close_bps": _bps(b1000["close"] if b1000 else None),
        "m5_day_close_bps": _bps(day_cl),
        "m5_bounce_935low_to_940_bps": round((c940 / l935 - 1.0) * 10000.0, 1) if (np.isfinite(c940) and l935 > 0) else np.nan,
        "m5_bounce_935low_to_close_bps": round((day_cl / l935 - 1.0) * 10000.0, 1) if (day_cl > 0 and l935 > 0) else np.nan,
        "m5_0935_below_m120": int(l935 <= op0 * 0.988 + 1e-6),
        "m5_0935_touch_dt": int(l935 <= dt_px + 1e-6) if dt_px > 0 else 0,
        "m5_open_dt": int(op0 <= dt_px + 1e-6) if dt_px > 0 else 0,
        "m5_close_dt": int(day_cl <= dt_px + 1e-6) if dt_px > 0 else 0,
    }


def _agg_stats(df: pd.DataFrame, cols: list[str], flag_cols: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": int(len(df)), "small_n_lt15": int(len(df) < 15)}
    for fc in flag_cols:
        v = pd.to_numeric(df[fc], errors="coerce").dropna()
        out[f"{fc}_pct"] = round(float(v.mean() * 100.0), 1) if len(v) else np.nan
    for c in cols:
        v = pd.to_numeric(df[c], errors="coerce").dropna().to_numpy(float)
        if len(v) == 0:
            for k in ("mean", "med", "p10", "p5"):
                out[f"{c}_{k}"] = np.nan
        else:
            out[f"{c}_mean"] = round(float(np.mean(v)), 1)
            out[f"{c}_med"] = round(float(np.median(v)), 1)
            out[f"{c}_p10"] = round(float(np.percentile(v, 10)), 1)
            out[f"{c}_p5"] = round(float(np.percentile(v, 5)), 1)
    return out


def main() -> None:
    t0 = time.time()
    caches = lib.load_calendar_and_caches()
    cal = caches["cal_full"]
    d2i_cal = caches["d2i_cal"]
    u = lib.load_enriched_s61_ledger(caches)
    yield_evs = _collect_portfolio_yield_events(caches)
    yield_map = {(e["sell_date"], e["code6"]): e for e in yield_evs}

    # Build target event rows:
    # 1) ACTUAL_OPEN_SELL: native exit_hhmm <= 945 + S6.1 yield_events
    # 2) HELD_T1_MORNING: T+1 morning for every trade (buy_date + 1 trading day <= exit_date)
    events: list[dict[str, Any]] = []
    seen_actual: set[tuple[str, str, str]] = set()
    target_pairs: set[tuple[str, str]] = set()

    for r in u.itertuples(index=False):
        sid = str(r.strategy_id)
        bd = str(r.buy_date)[:10]
        ed = str(r.exit_date)[:10]
        c6 = str(r.code6).zfill(6)
        eh = int(r.exit_hhmm)
        er = str(r.exit_reason)

        # T+1 morning
        ib = d2i_cal.get(bd)
        if ib is not None and ib + 1 < len(cal):
            t1_dt = cal[ib + 1]
            if t1_dt <= ed:
                target_pairs.add((c6, t1_dt))
                events.append({
                    "sample_scope": "HELD_T1_MORNING", "strategy_id": sid, "is_transient": bool(r.is_transient),
                    "buy_date": bd, "sell_date": t1_dt, "exit_date": ed, "exit_hhmm": eh,
                    "code6": c6, "name": str(r.name), "mkt": str(r.mkt),
                    "gross_ret": float(r.gross_ret), "exit_reason": er,
                    "is_portfolio_yield": (t1_dt, c6) in yield_map,
                })

        # Actual open-sell
        if eh <= 945:
            target_pairs.add((c6, ed))
            seen_actual.add((sid, ed, c6))
            events.append({
                "sample_scope": "ACTUAL_OPEN_SELL", "strategy_id": sid, "is_transient": bool(r.is_transient),
                "buy_date": bd, "sell_date": ed, "exit_date": ed, "exit_hhmm": eh,
                "code6": c6, "name": str(r.name), "mkt": str(r.mkt),
                "gross_ret": float(r.gross_ret), "exit_reason": er,
                "is_portfolio_yield": (ed, c6) in yield_map,
            })

    # Add portfolio yield events where native exit wasn't <= 945
    u_by_ck: dict[tuple[str, str, str], list[Any]] = {}
    for r in u.itertuples(index=False):
        u_by_ck.setdefault((str(r.strategy_id), str(r.code6).zfill(6), str(r.buy_date)[:10]), []).append(r)
    for ev in yield_evs:
        sid, dt, c6 = ev["strategy_id"], ev["sell_date"], ev["code6"]
        if (sid, dt, c6) in seen_actual:
            continue
        # Match parent trade in u
        cand = u[(u["strategy_id"] == sid) & (u["code6"] == c6) & (u["buy_date"] < dt) & (u["exit_date"] >= dt)]
        nm = str(cand.iloc[0]["name"]) if not cand.empty else ""
        bd_p = str(cand.iloc[0]["buy_date"])[:10] if not cand.empty else ""
        mkt_p = str(cand.iloc[0]["mkt"]) if not cand.empty else ("20cm" if c6.startswith(("300", "301", "688", "689")) else "10cm")
        gr_p = float(cand.iloc[0]["gross_ret"]) if not cand.empty else np.nan
        is_tr = bool(cand.iloc[0]["is_transient"]) if not cand.empty else False
        target_pairs.add((c6, dt))
        seen_actual.add((sid, dt, c6))
        events.append({
            "sample_scope": "ACTUAL_OPEN_SELL", "strategy_id": sid, "is_transient": is_tr,
            "buy_date": bd_p, "sell_date": dt, "exit_date": dt, "exit_hhmm": 925,
            "code6": c6, "name": nm, "mkt": mkt_p,
            "gross_ret": gr_p, "exit_reason": f"YIELD_TO_{ev['yield_to']}",
            "is_portfolio_yield": True,
        })

    codes = {c for c, _ in target_pairs}
    sfc_map = lib.load_sfc_daily(codes, min_date="2021-01-01")
    m1_map = lib.load_1m_bars_for_pairs(target_pairs)
    m5_map = lib.load_5m_bars_for_pairs(target_pairs)
    print(f"Loaded sfc={len(sfc_map)} 1m={len(m1_map)} 5m={len(m5_map)} for {len(target_pairs)} pairs in {time.time()-t0:.1f}s", flush=True)

    detail_rows = []
    for ev in events:
        key = (ev["code6"], ev["sell_date"])
        sr = sfc_map.get(key)
        open_ret = (sr["open"] / sr["pre_close"] - 1.0) if (sr and sr["pre_close"] > 0) else np.nan
        if ev["sample_scope"] == "HELD_T1_MORNING":
            st = "T1_HELD_OPEN"
        elif ev["is_portfolio_yield"] or ev["exit_reason"].startswith("YIELD_TO_"):
            st = "YIELD_0925"
        else:
            st = _classify_native_sell_type(ev["strategy_id"], ev["exit_reason"], open_ret, ev["gross_ret"])

        m1m = _extract_1m_metrics(m1_map.get(key), sr)
        m5m = _extract_5m_metrics(m5_map.get(key), sr)
        detail_rows.append({
            **ev,
            "sell_type": st,
            "open_ret_pct": round(open_ret * 100.0, 2) if np.isfinite(open_ret) else np.nan,
            "open_regime": _classify_open_regime(open_ret * 100.0 if np.isfinite(open_ret) else np.nan),
            "day_close_vs_open_pct": round((sr["close"] / sr["open"] - 1.0) * 100.0, 2) if (sr and sr["open"] > 0) else np.nan,
            "sfc_is_dt": bool(sr["is_dt"]) if sr else False,
            "sfc_is_yizi": bool(sr["is_yizi"]) if sr else False,
            **m1m,
            **m5m,
        })

    ddf = pd.DataFrame(detail_rows)
    ddf.to_csv(CUR / "w2_open_sell_events_detail.csv", index=False)

    # Summarize 1m (1Y 2025-12+)
    m1_cols = [
        "m1_open_ret_bps", "m1_0931_low_bps", "m1_0931_high_bps", "m1_0931_close_bps",
        "m1_0932_close_bps", "m1_0933_close_bps", "m1_0935_close_bps", "m1_0940_close_bps",
        "m1_bounce_931low_to_935_bps",
    ]
    m1_flags = ["m1_open_dt", "m1_0931_touch_dt", "m1_close_dt", "m1_0931_below_m120"]
    sub1m = ddf[ddf["has_1m"].fillna(False)].copy()
    sum1m_rows = []
    for (scope, sid, st), grp in sub1m.groupby(["sample_scope", "strategy_id", "sell_type"]):
        sum1m_rows.append({"group_type": "by_sell_type", "sample_scope": scope, "strategy_id": sid, "sell_type": st, "open_regime": "ALL", **_agg_stats(grp, m1_cols, m1_flags)})
    for (scope, sid), grp in sub1m.groupby(["sample_scope", "strategy_id"]):
        sum1m_rows.append({"group_type": "strategy_all", "sample_scope": scope, "strategy_id": sid, "sell_type": "ALL", "open_regime": "ALL", **_agg_stats(grp, m1_cols, m1_flags)})
    for (scope, sid, reg), grp in sub1m.groupby(["sample_scope", "strategy_id", "open_regime"]):
        sum1m_rows.append({"group_type": "by_open_regime", "sample_scope": scope, "strategy_id": sid, "sell_type": "ALL", "open_regime": reg, **_agg_stats(grp, m1_cols, m1_flags)})
    pd.DataFrame(sum1m_rows).to_csv(CUR / "w2_strategy_1m_summary.csv", index=False)

    # Summarize 5m (5Y permanent / active window transient)
    m5_cols = [
        "m5_open_ret_bps", "m5_0935_low_bps", "m5_0935_high_bps", "m5_0935_close_bps",
        "m5_0940_low_bps", "m5_0940_close_bps", "m5_1000_close_bps", "m5_day_close_bps",
        "m5_bounce_935low_to_940_bps", "m5_bounce_935low_to_close_bps",
    ]
    m5_flags = ["m5_open_dt", "m5_0935_touch_dt", "m5_close_dt", "m5_0935_below_m120"]
    sub5m = ddf[ddf["has_5m"].fillna(False)].copy()
    sum5m_rows = []
    for (scope, sid, st), grp in sub5m.groupby(["sample_scope", "strategy_id", "sell_type"]):
        sum5m_rows.append({"group_type": "by_sell_type", "sample_scope": scope, "strategy_id": sid, "sell_type": st, "open_regime": "ALL", **_agg_stats(grp, m5_cols, m5_flags)})
    for (scope, sid), grp in sub5m.groupby(["sample_scope", "strategy_id"]):
        sum5m_rows.append({"group_type": "strategy_all", "sample_scope": scope, "strategy_id": sid, "sell_type": "ALL", "open_regime": "ALL", **_agg_stats(grp, m5_cols, m5_flags)})
    for (scope, sid, reg), grp in sub5m.groupby(["sample_scope", "strategy_id", "open_regime"]):
        sum5m_rows.append({"group_type": "by_open_regime", "sample_scope": scope, "strategy_id": sid, "sell_type": "ALL", "open_regime": reg, **_agg_stats(grp, m5_cols, m5_flags)})
    pd.DataFrame(sum5m_rows).to_csv(CUR / "w2_strategy_5m_summary.csv", index=False)

    print(f"[Step 1 DONE in {time.time()-t0:.1f}s] detail={len(ddf)} | 1m_rows={len(sub1m)} | 5m_rows={len(sub5m)}")


if __name__ == "__main__":
    main()
