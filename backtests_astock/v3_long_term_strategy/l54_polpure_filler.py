#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""l54_polpure_filler.py — Strictly-PIT L6_POL_PURE (15D l52_trail) empty-day filler for L5.4."""
from __future__ import annotations

from bisect import bisect_right
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
STOCK_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELIST_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
THEME_MASTER_PQ = DATA_DIR / "local_stock_theme_master.parquet"
ML_PIT_PQ = DATA_DIR / "mainline_master/all_a_mainline_pit_5y.parquet"
ML_LIVE_PQ = DATA_DIR / "mainline_master/all_a_mainline_live_master.parquet"
IGN_PQ = SIM / "backtests_astock2/rd064_wave_leader_engine_20261214/daily_l2_ignition_5y_pit.parquet"

import l53_track_guard as l53  # noqa: E402

L54_FILLER_SPEC: dict[str, Any] = {
    "strategy_id": "L6_POL_PURE",
    "hold_days": 15,
    "exit_mode": "l52_trail",
    "min_n": 2,
    "sweet_lo_pct": -2.0,
    "sweet_hi_pct": 4.5,
    "listed_days_min": 120,
    "lasa_max": 16.0,
    "abps_min": 2.5,
    "real_turn_max": 18.0,
    "ew_dd20_max": -0.08,
    "mkt_up_min": 0.60,
    "pos60_max": 0.55,
    "ret20_max": -0.10,
    "ret1_min": 0.035,
    "clv_min": 0.50,
    "excluded_tiers": ("T4_边缘观察", "NONE"),
}

_REQUIRED_SF_COLS = (
    "date", "code6", "name", "mkt", "is_st", "listed_days",
    "high", "low", "close", "ret", "ret_20d", "amt_yi",
    "turn_pct", "lock_top10_pct", "is_zt", "is_yizi",
    "lhb_lasa_buy_pct", "reg_risk_10d", "tox_90d", "halt_10d",
)


def _is_bj(c: Any) -> bool:
    s = str(c).strip().upper()
    return s.startswith(("4", "8", "92")) or s.endswith(".BJ")


def _parse_live_l2_weights(mainlines_json: Any, p_l2: Any, p_w: Any, s_l2: Any, s_w: Any) -> list[tuple[str, float, int]]:
    out: list[tuple[str, float, int]] = []
    p_l2_s = str(p_l2).strip() if pd.notna(p_l2) else ""
    p_w_f = float(p_w) if pd.notna(p_w) else 0.0
    s_l2_s = str(s_l2).strip() if pd.notna(s_l2) else ""
    s_w_f = float(s_w) if pd.notna(s_w) else 0.0
    if p_l2_s and np.isfinite(p_w_f) and p_w_f > 0:
        out.append((p_l2_s, p_w_f, 1))
        if s_l2_s and np.isfinite(s_w_f) and s_w_f > 0:
            out.append((s_l2_s, s_w_f, 2))
        return out
    if mainlines_json and pd.notna(mainlines_json):
        try:
            items = json.loads(str(mainlines_json))
            if isinstance(items, list):
                for rk, it in enumerate(items[:2], 1):
                    l2 = str(it.get("l2_id") or "").strip()
                    w = float(it.get("weight") or 0.0)
                    if l2 and np.isfinite(w) and w > 0:
                        out.append((l2, w, rk))
        except (TypeError, ValueError):
            out = []
    return out


def build_l54_filler_ctx(as_of: str, use_live_master_from: str = "2026-12-14") -> dict[str, Any]:
    """Load strictly-PIT financial flags, ml_any_t12, daily_l2_r1, and live-master weights <= as_of."""
    cut = str(as_of)[:10]

    fin_err = ""
    fin_codes: set[str] = set()
    if not THEME_MASTER_PQ.exists():
        fin_err = f"MISSING_THEME_MASTER:{THEME_MASTER_PQ}"
    else:
        try:
            tm = pd.read_parquet(THEME_MASTER_PQ, columns=["code6", "sw1"])
            fin_codes = set(tm[tm["sw1"].isin(["银行", "非银金融"])]["code6"].astype(str).str.zfill(6))
        except Exception as exc:
            fin_err = f"ERR_THEME_MASTER:{str(exc)[:120]}"

    ml_err = ""
    t12_map: dict[str, tuple[list[str], list[int]]] = {}
    if not ML_PIT_PQ.exists():
        ml_err = f"MISSING_ML_PIT_PQ:{ML_PIT_PQ}"
    else:
        try:
            ml = pd.read_parquet(
                ML_PIT_PQ,
                columns=["as_of_date", "code6", "core_tier"],
                filters=[("as_of_date", "<=", cut)],
            )
            ml["d"] = ml["as_of_date"].astype(str).str[:10]
            ml["code6"] = ml["code6"].astype(str).str.zfill(6)
            ml = ml[(ml["d"] <= cut) & (~ml["code6"].map(_is_bj))].copy()
            ml["is_t12"] = ml["core_tier"].fillna("NONE").astype(str).str[:2].isin(["T1", "T2"]).astype(np.int8)
            agg = ml.groupby(["code6", "d"], as_index=False)["is_t12"].max().sort_values(["code6", "d"])
            for c6, g in agg.groupby("code6", sort=False):
                t12_map[str(c6)] = (g["d"].tolist(), g["is_t12"].astype(int).tolist())
        except Exception as exc:
            ml_err = f"ERR_ML_T12_READ:{str(exc)[:120]}"

    live_asof = ""
    ml_live_err = ""
    live_t12: dict[str, int] = {}
    live_l2_by_id: dict[str, list[tuple[str, float]]] = {}
    if use_live_master_from:
        if not ML_LIVE_PQ.exists():
            ml_live_err = f"MISSING_ML_LIVE_PQ:{ML_LIVE_PQ}"
        else:
            try:
                lm = pd.read_parquet(
                    ML_LIVE_PQ,
                    columns=[
                        "code6", "live_as_of_date", "primary_core_tier",
                        "primary_l2_id", "primary_weight", "secondary_l2_id", "secondary_weight", "mainlines_json",
                    ],
                )
                if not lm.empty:
                    live_asof = str(lm["live_as_of_date"].astype(str).str[:10].max())
                for r in lm.itertuples(index=False):
                    c6 = str(r.code6).zfill(6)
                    if _is_bj(c6):
                        continue
                    t12_flag = 1 if str(r.primary_core_tier or "")[:2] in ("T1", "T2") else 0
                    pairs = _parse_live_l2_weights(
                        r.mainlines_json, r.primary_l2_id, r.primary_weight,
                        r.secondary_l2_id, r.secondary_weight,
                    )
                    if r.mainlines_json:
                        try:
                            for it in json.loads(str(r.mainlines_json)):
                                if str(it.get("core_tier") or "")[:2] in ("T1", "T2"):
                                    t12_flag = 1
                                    break
                        except (TypeError, ValueError):
                            pass
                    live_t12[c6] = t12_flag
                    for l2_id, w, _ in pairs:
                        live_l2_by_id.setdefault(l2_id, []).append((c6, w))
            except Exception as exc:
                ml_live_err = f"ERR_ML_LIVE_L54:{str(exc)[:120]}"

    ign_err = ""
    ign_by_date: dict[str, dict[str, float]] = {}
    ign_max_date = ""
    if not IGN_PQ.exists():
        ign_err = f"MISSING_IGN_PQ:{IGN_PQ}"
    else:
        try:
            ign = pd.read_parquet(
                IGN_PQ,
                columns=["trade_date", "l2_id", "daily_l2_r1"],
                filters=[("trade_date", "<=", cut)],
            )
            ign["d"] = ign["trade_date"].astype(str).str[:10]
            ign = ign[ign["d"] <= cut].drop_duplicates(["d", "l2_id"])
            if not ign.empty:
                ign_max_date = str(ign["d"].max())
                for d_s, g in ign.groupby("d", sort=False):
                    ign_by_date[str(d_s)] = {
                        str(l2): float(r1) for l2, r1 in zip(g["l2_id"], g["daily_l2_r1"]) if pd.notna(r1)
                    }
        except Exception as exc:
            ign_err = f"ERR_IGN_READ:{str(exc)[:120]}"

    return {
        "fin_codes": fin_codes, "fin_err": fin_err,
        "t12_map": t12_map, "ml_err": ml_err,
        "live_t12": live_t12, "live_l2_by_id": live_l2_by_id,
        "live_asof": live_asof, "ml_live_err": ml_live_err,
        "use_live_master_from": str(use_live_master_from or ""),
        "ign_by_date": ign_by_date, "ign_max_date": ign_max_date, "ign_err": ign_err,
    }


def _lookup_ml_any_t12(ctx: dict[str, Any], c6: str, target_date: str) -> int:
    um = ctx.get("use_live_master_from") or ""
    if um and target_date >= um and str(ctx.get("live_asof") or "") == target_date and c6 in ctx["live_t12"]:
        return int(ctx["live_t12"][c6])
    rec = ctx["t12_map"].get(c6)
    if not rec:
        return 0
    i = bisect_right(rec[0], target_date) - 1
    return 0 if i < 0 else int(rec[1][i])


def _compute_live_l2_r1_day(env: dict[str, Any], t: int, live_l2_by_id: dict[str, list[tuple[str, float]]]) -> dict[str, float]:
    """Compute exact 01_wave_detector.py weighted daily_l2_r1 on day t from env + ML_LIVE_PQ weights."""
    c2j = env["c2j"]
    ht_t = env["ht"][t]
    ld_t = env["listed_d"][t]
    ac_t = env["ac_ff"][t].astype(np.float64)
    pac_t = env["pac"][t].astype(np.float64)
    valid = ht_t & (ld_t > 5) & np.isfinite(ac_t) & (ac_t > 0) & np.isfinite(pac_t) & (pac_t > 0)
    ret_px = np.where(valid, ac_t / np.maximum(pac_t, 1e-9) - 1.0, np.nan)
    out: dict[str, float] = {}
    for l2_id, members in live_l2_by_id.items():
        w_sum, r_sum = 0.0, 0.0
        for c6, w in members:
            jv = c2j.get(c6)
            if jv is None:
                continue
            if valid[jv] and np.isfinite(ret_px[jv]):
                r_sum += float(ret_px[jv]) * float(w)
                w_sum += float(w)
        if w_sum > 0.0:
            out[l2_id] = float(r_sum / w_sum)
    return out


def _compute_px_mkt_context_t(env: dict[str, Any], t: int, target_date: str) -> tuple[float, float]:
    """Compute exact 02_l6_inst_engine ew_dd20 and 04_l60_synthesizer mkt_up at target_date (<=target_date strictly PIT)."""
    d = str(target_date)[:10]
    cal = env["cal"]
    d_lo = str(cal[max(0, t - 35)])
    pre_ts = pd.Timestamp(d_lo) - pd.Timedelta(days=15)
    hi_ts = pd.Timestamp(d)
    frames: list[pd.DataFrame] = []
    for pq_p in (A_DAILY_PQ, A_DELIST_PQ):
        if not pq_p.exists():
            continue
        sub = pd.read_parquet(
            pq_p,
            columns=["date", "ticker", "close", "adj_close", "volume"],
            filters=[("date", ">=", pre_ts), ("date", "<=", hi_ts)],
        )
        if not sub.empty:
            frames.append(sub)
    if not frames:
        ht = env["ht"][: t + 1]
        is_st = env["is_st"][: t + 1]
        ac = np.where(ht & (env["ac_ff"][: t + 1] > 0), env["ac_ff"][: t + 1].astype(np.float64), np.nan)
        pac = np.where(ht & (env["pac"][: t + 1] > 0), env["pac"][: t + 1].astype(np.float64), np.nan)
        r1_m = np.where(ht & np.isfinite(ac) & np.isfinite(pac) & (pac > 0), ac / pac - 1.0, np.nan)
        vm = (~is_st) & np.isfinite(r1_m)
        cnt_r = np.sum(vm, axis=1)
        ew_r1 = np.where(cnt_r > 0, np.nansum(np.where(vm, r1_m, 0.0), axis=1) / np.maximum(cnt_r, 1), 0.0)
        ew_idx = np.cumprod(1.0 + ew_r1)
        ew_pk20 = pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy(np.float64)
        return float((ew_idx / np.maximum(ew_pk20, 1e-9) - 1.0)[t]), float(np.sum(vm[t] & (r1_m[t] > 0)) / max(int(np.sum(vm[t])), 1))

    df = pd.concat(frames, ignore_index=True)
    df["ticker"] = df["ticker"].astype(str)
    df = df[~df["ticker"].str.upper().str.endswith(".BJ")]
    df["code6"] = df["ticker"].str[:6].str.zfill(6)
    df = df[~df["code6"].map(_is_bj)].copy()
    df["ds"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df[df["ds"] <= d].drop_duplicates(["ds", "code6"], keep="first")

    all_ds = sorted(df["ds"].unique())
    all_c6 = sorted(df["code6"].unique())
    d2i_m = {ds_s: i for i, ds_s in enumerate(all_ds)}
    c2j_m = {c6_s: j for j, c6_s in enumerate(all_c6)}
    Tm, Nm = len(all_ds), len(all_c6)
    ac_f = np.full((Tm, Nm), np.nan, dtype=np.float32)
    ht_m = np.zeros((Tm, Nm), dtype=bool)
    ti_a = df["ds"].map(d2i_m).to_numpy(np.int32)
    jj_a = df["code6"].map(c2j_m).to_numpy(np.int32)
    cl_v = df["close"].to_numpy(np.float32)
    ac_v = df["adj_close"].to_numpy(np.float32)
    vl_v = df["volume"].to_numpy(np.float32)
    ok_a = np.isfinite(cl_v) & (cl_v > 0) & np.isfinite(vl_v) & (vl_v > 0)
    ac_u = np.where(np.isfinite(ac_v) & (ac_v > 0), ac_v, cl_v).astype(np.float32)
    ht_m[ti_a[ok_a], jj_a[ok_a]] = True
    ac_f[ti_a[ok_a], jj_a[ok_a]] = ac_u[ok_a]
    for s_i in range(1, Tm):
        m_na = np.isnan(ac_f[s_i]) & np.isfinite(ac_f[s_i - 1])
        if m_na.any():
            ac_f[s_i, m_na] = ac_f[s_i - 1, m_na]
    pac_f = np.vstack([np.full((1, Nm), np.nan, dtype=np.float32), ac_f[:-1]])

    is_st_m = np.zeros((Tm, Nm), dtype=bool)
    sf_st = pd.read_parquet(STOCK_PQ, columns=["date", "code6", "is_st"], filters=[("date", ">=", all_ds[0]), ("date", "<=", d)])
    sf_st = sf_st[sf_st["is_st"].fillna(False)]
    if not sf_st.empty:
        sti = sf_st["date"].astype(str).str[:10].map(d2i_m).fillna(-1).to_numpy(np.int32)
        sjj = sf_st["code6"].astype(str).str.zfill(6).map(c2j_m).fillna(-1).to_numpy(np.int32)
        sok = (sti >= 0) & (sjj >= 0)
        is_st_m[sti[sok], sjj[sok]] = True

    ac64 = np.where(ht_m & (ac_f > 0), ac_f.astype(np.float64), np.nan)
    pac64 = np.where(ht_m & (pac_f > 0), pac_f.astype(np.float64), np.nan)
    r1_m = np.where(ht_m & np.isfinite(ac64) & np.isfinite(pac64) & (pac64 > 0), ac64 / pac64 - 1.0, np.nan)
    vm = (~is_st_m) & np.isfinite(r1_m)
    cnt_r = np.sum(vm, axis=1)
    ew_r1 = np.where(cnt_r > 0, np.nansum(np.where(vm, r1_m, 0.0), axis=1) / np.maximum(cnt_r, 1), 0.0)
    ew_idx = np.cumprod(1.0 + ew_r1)
    ew_pk20 = pd.Series(ew_idx).rolling(20, min_periods=1).max().to_numpy(np.float64)
    t_idx = d2i_m.get(d)
    if t_idx is None:
        return float("nan"), float("nan")
    ew_dd20 = float((ew_idx / np.maximum(ew_pk20, 1e-9) - 1.0)[t_idx])
    n_vm = int(np.sum(vm[t_idx]))
    mkt_up = float(np.sum(vm[t_idx] & (r1_m[t_idx] > 0)) / n_vm) if n_vm > 0 else float("nan")
    return ew_dd20, mkt_up


def _empty_result(
    as_of: str, crit: bool, errs: list[str], factor_stats: dict[str, dict[str, Any]], meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "as_of": as_of,
        "strategy_id": "L6_POL_PURE",
        "hold_days": int(L54_FILLER_SPEC["hold_days"]),
        "exit_mode": str(L54_FILLER_SPEC["exit_mode"]),
        "n_matched": 0,
        "n_passed": 0,
        "lone_wolf_blocked": False,
        "passed": [],
        "candidates": [],
        "critical": bool(crit),
        "errors": errs,
        "factor_stats": factor_stats,
        "meta": meta,
    }


def score_l54_filler_date(
    env: dict[str, Any],
    target_date: str,
    l53_ctx: dict[str, Any],
    l54_ctx: dict[str, Any] | None = None,
    spec: dict[str, Any] | None = None,
    is_live: bool | None = None,
) -> dict[str, Any]:
    """Score target_date with exact L6_POL_PURE 15D rules (Fail-Closed on missing feeds or nulls)."""
    d = str(target_date)[:10]
    if d not in env["d2i"]:
        raise KeyError(f"target_date={d} not in env calendar")
    t = int(env["d2i"][d])
    sp = {**L54_FILLER_SPEC, **(spec or {})}
    live_mode = bool(env.get("allow_live_fetch", False)) and (d == str(env.get("as_of") or d)) if is_live is None else bool(is_live)
    if l54_ctx is None:
        l54_ctx = build_l54_filler_ctx(d, use_live_master_from=str(l53_ctx.get("use_live_master_from") or "2026-12-14"))

    errs: list[str] = []
    for ek in (
        l53_ctx.get("elo_err"), l53_ctx.get("ml_err"),
        l54_ctx.get("fin_err"), l54_ctx.get("ml_err"), l54_ctx.get("ign_err"),
    ):
        if ek:
            errs.append(str(ek))

    um = str(l53_ctx.get("use_live_master_from") or l54_ctx.get("use_live_master_from") or "")
    live_asof_53 = str(l53_ctx.get("live_asof") or "")
    live_asof_54 = str(l54_ctx.get("live_asof") or "")
    if um and d >= um:
        if l53_ctx.get("ml_live_err"):
            errs.append(str(l53_ctx["ml_live_err"]))
        if l54_ctx.get("ml_live_err"):
            errs.append(str(l54_ctx["ml_live_err"]))
        if live_asof_53 != d or live_asof_54 != d:
            errs.append(f"ML_LIVE_STALE:{live_asof_53}/{live_asof_54}!={d}")

    elo_dates = l53_ctx.get("elo_dates") or []
    cal_arr = [str(x)[:10] for x in env.get("cal", [])]
    elo_max_d = elo_dates[bisect_right(elo_dates, d) - 1] if (elo_dates and bisect_right(elo_dates, d) > 0) else str(l53_ctx.get("elo_max_date", ""))
    elo_pos = bisect_right(cal_arr, elo_max_d) - 1 if (elo_max_d and cal_arr) else -1
    elo_lag_td = max(0, int(t) - int(elo_pos)) if elo_pos >= 0 else 999
    if elo_lag_td >= 999 or (live_mode and elo_lag_td > 3):
        errs.append(f"ELO_LAG_CRITICAL:lag={elo_lag_td}")

    mkt_yi = l53_ctx.get("amt_map", {}).get(d)
    if mkt_yi is None or not np.isfinite(mkt_yi):
        mkt_yi = float(np.where(env["ht"][t] & (~env["is_st"][t]), env["amt_yi"][t], 0.0).sum(dtype=np.float64))
    if (not np.isfinite(mkt_yi)) or float(mkt_yi) <= 0.0:
        errs.append(f"MKT_AMT_INVALID:{mkt_yi}")

    l2_r1_day = l54_ctx["ign_by_date"].get(d)
    l2_r1_src = "daily_l2_ignition_5y_pit"
    if l2_r1_day is None:
        if um and d >= um and live_asof_54 == d:
            l2_r1_day = _compute_live_l2_r1_day(env, t, l54_ctx["live_l2_by_id"])
            l2_r1_src = "live_master_computed"
        else:
            errs.append(f"MISSING_DAILY_L2_R1:{d}(ign_max={l54_ctx.get('ign_max_date')})")
            l2_r1_day = {}

    fstats: dict[str, dict[str, Any]] = {}
    if not STOCK_PQ.exists():
        errs.append(f"MISSING_STOCK_PQ:{STOCK_PQ}")
        return _empty_result(d, True, errs, fstats, {"ew_dd20": None, "mkt_up": None, "mkt_amt_yi": mkt_yi, "l2_r1_src": l2_r1_src})

    try:
        sf = pd.read_parquet(STOCK_PQ, columns=list(_REQUIRED_SF_COLS), filters=[("date", "==", d)])
    except Exception as exc:
        errs.append(f"ERR_STOCK_PQ_READ:{str(exc)[:120]}")
        return _empty_result(d, True, errs, fstats, {"ew_dd20": None, "mkt_up": None, "mkt_amt_yi": mkt_yi, "l2_r1_src": l2_r1_src})

    if sf.empty:
        errs.append(f"EMPTY_STOCK_PQ_DAY:{d}")
        return _empty_result(d, True, errs, fstats, {"ew_dd20": None, "mkt_up": None, "mkt_amt_yi": mkt_yi, "l2_r1_src": l2_r1_src})

    sf["code6"] = sf["code6"].astype(str).str.zfill(6)
    sf = sf[sf["mkt"].isin(["SH10", "SZ10", "20cm"]) & (~sf["code6"].map(_is_bj))].copy()
    if sf.empty:
        errs.append(f"EMPTY_A_UNIVERSE:{d}")
        return _empty_result(d, True, errs, fstats, {"ew_dd20": None, "mkt_up": None, "mkt_amt_yi": mkt_yi, "l2_r1_src": l2_r1_src})

    ld_raw = pd.to_numeric(sf["listed_days"], errors="coerce")
    st_raw = sf["is_st"].fillna(True).to_numpy(bool)
    halt_raw = pd.to_numeric(sf["halt_10d"], errors="coerce").fillna(1)
    el20 = (~st_raw) & (ld_raw.fillna(0).to_numpy() >= 20) & (halt_raw.to_numpy() == 0)
    n_el20 = int(el20.sum())
    dense_limits = {
        "tox_90d": 0.01, "reg_risk_10d": 0.01, "listed_days": 0.01,
        "is_zt": 0.01, "is_yizi": 0.01, "amt_yi": 0.01,
        "ret": 0.02, "ret_20d": 0.02, "turn_pct": 0.02,
        "high": 0.01, "low": 0.01, "close": 0.01, "lock_top10_pct": 0.40,
    }
    for col, lim in dense_limits.items():
        if col not in sf.columns:
            errs.append(f"MISSING_COL:{col}")
            fstats[col] = {"n": n_el20, "null_pct": 1.0, "raw_null_pct": 1.0}
            continue
        sub_s = sf.loc[el20, col] if n_el20 > 0 else sf[col]
        npct = round(float(sub_s.isna().mean()), 6) if len(sub_s) > 0 else 1.0
        fstats[col] = {"n": len(sub_s), "null_pct": npct, "raw_null_pct": npct}
        if npct > lim:
            errs.append(f"NULL_PCT_EXCEEDED:{col}={npct:.4f}>{lim:.4f}")

    lhb_nn = int(sf.loc[el20, "lhb_lasa_buy_pct"].notna().sum()) if (n_el20 > 0 and "lhb_lasa_buy_pct" in sf.columns) else 0
    lhb_npct = 1.0 if (n_el20 >= 1000 and lhb_nn == 0) else 0.0
    fstats["lhb_lasa_buy_pct"] = {"n": n_el20, "null_pct": lhb_npct}
    if lhb_npct > 0.05:
        errs.append(f"LHB_EMPTY_DAY:{d}")

    c2j = env["c2j"]
    ht_t = env["ht"][t]
    t0_60 = max(0, t - 59)
    fin_codes = l54_ctx.get("fin_codes") or set()
    n_fin = len(fin_codes)
    if n_fin < 50:
        errs.append(f"EMPTY_FIN_CODES:{n_fin}")
    fstats["is_financial"] = {"n": n_fin, "null_pct": 0.0 if n_fin >= 50 else 1.0}

    t12_map = l54_ctx.get("t12_map") or {}
    live_t12 = l54_ctx.get("live_t12") or {}
    use_live_t12 = bool(um and d >= um and live_asof_54 == d)
    n_t12 = len(live_t12) if use_live_t12 else len(t12_map)
    if n_t12 == 0 or (len(t12_map) == 0 and len(live_t12) == 0):
        errs.append(f"EMPTY_ML_T12:live={len(live_t12)},pit={len(t12_map)}")
    fstats["ml_any_t12"] = {"n": n_t12, "null_pct": 0.0 if n_t12 > 0 else 1.0}
    fstats["daily_l2_r1"] = {"n": len(l2_r1_day), "null_pct": 0.0 if l2_r1_day else 1.0}

    mkt_ok = bool(np.isfinite(mkt_yi) and float(mkt_yi) > 0.0)
    if n_el20 > 0 and "amt_yi" in sf.columns and mkt_ok:
        abps_npct = round(float(pd.to_numeric(sf.loc[el20, "amt_yi"], errors="coerce").isna().mean()), 6)
    else:
        abps_npct = 1.0
    fstats["abps"] = {"n": n_el20, "null_pct": abps_npct, "raw_null_pct": abps_npct}
    if abps_npct > 0.01:
        errs.append(f"NULL_PCT_EXCEEDED:abps={abps_npct:.4f}>0.0100")

    if n_el20 > 0 and all(c in sf.columns for c in ("high", "low", "close")):
        clv_bad = (
            pd.to_numeric(sf.loc[el20, "high"], errors="coerce").isna()
            | pd.to_numeric(sf.loc[el20, "low"], errors="coerce").isna()
            | pd.to_numeric(sf.loc[el20, "close"], errors="coerce").isna()
        )
        clv_npct = round(float(clv_bad.mean()), 6)
    else:
        clv_npct = 1.0
    fstats["clv"] = {"n": n_el20, "null_pct": clv_npct, "raw_null_pct": clv_npct}
    if clv_npct > 0.01:
        errs.append(f"NULL_PCT_EXCEEDED:clv={clv_npct:.4f}>0.0100")

    if n_el20 > 0 and "turn_pct" in sf.columns:
        rt_npct = round(float(pd.to_numeric(sf.loc[el20, "turn_pct"], errors="coerce").isna().mean()), 6)
    else:
        rt_npct = 1.0
    fstats["real_turn"] = {"n": n_el20, "null_pct": rt_npct, "raw_null_pct": rt_npct}

    pos60_el20_tot = 0
    pos60_el20_ok = 0
    if n_el20 > 0:
        for c6_e in sf.loc[el20, "code6"]:
            pos60_el20_tot += 1
            jv_e = c2j.get(str(c6_e).zfill(6))
            if jv_e is not None and bool(ht_t[jv_e]):
                ah_w_e = env["ah"][t0_60 : t + 1, jv_e]
                al_w_e = env["al"][t0_60 : t + 1, jv_e]
                ac_c_e = float(env["ac_ff"][t, jv_e])
                if int(np.isfinite(ah_w_e).sum()) >= 20 and int(np.isfinite(al_w_e).sum()) >= 20 and np.isfinite(ac_c_e):
                    pos60_el20_ok += 1
    pos60_npct = round(1.0 - pos60_el20_ok / max(pos60_el20_tot, 1), 6) if pos60_el20_tot > 0 else 1.0
    fstats["pos60"] = {"n": pos60_el20_tot, "null_pct": pos60_npct, "raw_null_pct": pos60_npct}
    if pos60_npct > 0.05:
        errs.append(f"NULL_PCT_EXCEEDED:pos60={pos60_npct:.4f}>0.0500")

    ml_bad = bool(l53_ctx.get("ml_err")) or (um and d >= um and (bool(l53_ctx.get("ml_live_err")) or live_asof_53 != d))
    if ml_bad or n_el20 == 0:
        ml_tier_npct = 1.0
    else:
        ml_hits = sum(1 for c6_e in sf.loc[el20, "code6"] if l53._lookup_ml(l53_ctx, str(c6_e).zfill(6), d)[0] != "NONE")
        ml_tier_npct = round(1.0 - ml_hits / max(n_el20, 1), 6)
    fstats["mainline_core_tier"] = {"n": n_el20, "null_pct": ml_tier_npct}

    elo_map = l53_ctx.get("elo_map") or {}
    elo_bad = bool(l53_ctx.get("elo_err")) or (elo_lag_td >= 999) or (live_mode and elo_lag_td > 3) or (not elo_map)
    if elo_bad or n_el20 == 0:
        elo_npct = 1.0
    else:
        elo_hits = sum(
            1 for c6_e in sf.loc[el20, "code6"]
            if (str(c6_e).zfill(6) in elo_map) and (bisect_right(elo_map[str(c6_e).zfill(6)][0], d) > 0)
        )
        elo_npct = round(1.0 - elo_hits / max(n_el20, 1), 6)
    fstats["wave_elo_score"] = {"n": n_el20, "null_pct": elo_npct}

    ew_dd20, mkt_up = _compute_px_mkt_context_t(env, t, d)
    ew_ok = bool(np.isfinite(ew_dd20))
    mkt_up_ok = bool(np.isfinite(mkt_up) and (0.0 <= float(mkt_up) <= 1.0))
    if not ew_ok:
        errs.append(f"INVALID_EW_DD20:{ew_dd20}")
    if not mkt_up_ok:
        errs.append(f"INVALID_MKT_UP:{mkt_up}")
    fstats["ew_dd20"] = {"n": 1 if ew_ok else 0, "null_pct": 0.0 if ew_ok else 1.0}
    fstats["mkt_up"] = {"n": 1 if mkt_up_ok else 0, "null_pct": 0.0 if mkt_up_ok else 1.0}

    meta: dict[str, Any] = {
        "as_of": d, "ew_dd20": (round(ew_dd20, 6) if ew_ok else None), "mkt_up": (round(mkt_up, 6) if mkt_up_ok else None),
        "mkt_amt_yi": round(float(mkt_yi), 2), "l2_r1_src": l2_r1_src,
        "elo_max_date": elo_max_d, "elo_lag_td": int(elo_lag_td),
        "live_asof": live_asof_54, "n_el20": n_el20, "critical": bool(errs), "errors": errs,
    }
    if errs:
        return _empty_result(d, True, errs, fstats, meta)

    cands_matched: list[dict[str, Any]] = []
    pos60_valid_cnt = 0
    pos60_tot_cnt = 0
    cand_df = sf[
        (~sf["is_st"].fillna(True))
        & (pd.to_numeric(sf["listed_days"], errors="coerce") >= float(sp["listed_days_min"]))
        & (pd.to_numeric(sf["amt_yi"], errors="coerce") >= 3.0)
    ]

    for row in cand_df.itertuples(index=False):
        c6 = str(row.code6).zfill(6)
        jv = c2j.get(c6)
        if jv is None or (not bool(ht_t[jv])):
            continue
        if c6 in fin_codes:
            continue
        # Fail-closed per row: never turn NaN mandatory fields into 0
        vals = (row.tox_90d, row.reg_risk_10d, row.is_zt, row.is_yizi, row.amt_yi, row.ret, row.ret_20d, row.turn_pct, row.high, row.low, row.close)
        if any(pd.isna(v) for v in vals):
            continue
        if int(bool(row.tox_90d)) != 0 or int(row.reg_risk_10d) != 0 or int(bool(row.is_zt)) != 0 or int(bool(row.is_yizi)) != 0:
            continue
        lasa_v = 0.0 if pd.isna(row.lhb_lasa_buy_pct) else float(row.lhb_lasa_buy_pct)
        if lasa_v > float(sp["lasa_max"]):
            continue
        amt_v = float(row.amt_yi)
        abps_v = amt_v / max(float(mkt_yi), 100.0) * 1e4
        if abps_v < float(sp["abps_min"]):
            continue
        lp_v = float(np.clip(0.0 if pd.isna(row.lock_top10_pct) else float(row.lock_top10_pct), 0.0, 92.0))
        rturn_v = float(row.turn_pct) / max(0.08, 1.0 - lp_v / 100.0)
        if rturn_v > float(sp["real_turn_max"]):
            continue
        ret1_v = float(row.ret)
        ret20_v = float(row.ret_20d)
        if ret20_v > float(sp["ret20_max"]) or ret1_v < float(sp["ret1_min"]):
            continue
        hi_v, lo_v, cl_v = float(row.high), float(row.low), float(row.close)
        rng_v = hi_v - lo_v
        clv_v = (cl_v - lo_v) / max(rng_v, 1e-6) if rng_v > 1e-6 else 0.5
        if clv_v < float(sp["clv_min"]):
            continue

        pos60_tot_cnt += 1
        ah_w = env["ah"][t0_60 : t + 1, jv]
        al_w = env["al"][t0_60 : t + 1, jv]
        ac_c = float(env["ac_ff"][t, jv])
        if int(np.isfinite(ah_w).sum()) < 20 or not np.isfinite(ac_c):
            continue
        pos60_valid_cnt += 1
        hi60_v = float(np.nanmax(ah_w))
        lo60_v = float(np.nanmin(al_w))
        pos60_v = (ac_c - lo60_v) / max(hi60_v - lo60_v, 1e-6)
        if pos60_v > float(sp["pos60_max"]):
            continue

        if ew_dd20 > float(sp["ew_dd20_max"]) or mkt_up < float(sp["mkt_up_min"]):
            continue

        core_tier, l1_id, l2_id = l53._lookup_ml(l53_ctx, c6, d)
        if core_tier in sp["excluded_tiers"]:
            continue

        _, wave_elo_score, _, _ = l53._lookup_elo(l53_ctx, c6, d)
        ml_any_t12 = _lookup_ml_any_t12(l54_ctx, c6, d)
        l2_r1_v = float(l2_r1_day.get(l2_id, 0.0))

        sc_v = (
            1.0 * float(np.clip(-ret20_v * 10.0, 0.0, 4.0))
            + 0.8 * float(np.clip(-ew_dd20 * 20.0, 0.0, 4.0))
            + 0.8 * (1.5 if ml_any_t12 == 1 else 0.0)
            + 0.5 * float(np.clip((float(wave_elo_score) - 1000.0) / 100.0, -1.0, 2.0))
            + 0.5 * float(np.clip(l2_r1_v * 20.0, -1.0, 2.0))
        )
        cl_raw = float(env["cl_raw"][t, jv]) if np.isfinite(env["cl_raw"][t, jv]) else cl_v
        nm = str(row.name or env["names_last"][jv] or c6)
        tk = str(env["tickers"][jv])
        cands_matched.append({
            "ticker": tk, "code": c6, "name": nm,
            "strat": "L6_POL_PURE", "branch": "L6_POL_PURE",
            "strategy_cn": "L5.4 补位纯净政策底 (L6_POL_PURE 15D)",
            "is_filler": True,
            "score": round(sc_v, 6), "sc_base": round(sc_v, 6), "bonus": 0.0,
            "res_cnt": 0, "thr": 0.0, "excess": round(sc_v, 6), "passed": True,
            "hold_days": int(sp["hold_days"]), "exit_mode": str(sp["exit_mode"]),
            "tie_ortho": round(abps_v * 1e-4, 8),
            "close_raw": round(cl_raw, 2),
            "amt_yi": round(amt_v, 2), "abps": round(abps_v, 4),
            "sweet_lo_pct": float(sp["sweet_lo_pct"]), "sweet_hi_pct": float(sp["sweet_hi_pct"]),
            "sweet_lo": round(cl_raw * (1.0 + float(sp["sweet_lo_pct"]) / 100.0), 2),
            "sweet_hi": round(cl_raw * (1.0 + float(sp["sweet_hi_pct"]) / 100.0), 2),
            "ban_cap_pct": float(sp["sweet_hi_pct"]),
            "ban_px": round(cl_raw * (1.0 + float(sp["sweet_hi_pct"]) / 100.0), 2),
            "non_dead": 1, "a1c_flag": 1, "tier": 0,
            "mainline_core_tier": core_tier, "mainline_l1_id": l1_id, "mainline_l2_id": l2_id,
            "wave_elo_score": round(float(wave_elo_score), 4),
            "ml_any_t12": int(ml_any_t12),
            "daily_l2_r1": round(l2_r1_v, 6),
            "pos60": round(pos60_v, 6), "ew_dd20": round(ew_dd20, 6), "mkt_up": round(mkt_up, 6),
            "breakdown": {
                "is_filler": True, "ret20": round(ret20_v, 6), "ret1": round(ret1_v, 6),
                "clv": round(clv_v, 4), "real_turn": round(rturn_v, 4), "abps": round(abps_v, 4),
                "ew_dd20": round(ew_dd20, 6), "mkt_up": round(mkt_up, 6), "pos60": round(pos60_v, 6),
                "ml_any_t12": int(ml_any_t12), "wave_elo_score": round(float(wave_elo_score), 4),
                "daily_l2_r1": round(l2_r1_v, 6), "l2_id": l2_id, "core_tier": core_tier,
            },
        })

    cands_matched.sort(key=lambda x: (-float(x["score"]), -float(x["abps"]), str(x["code"])))
    lone_wolf = 0 < len(cands_matched) < int(sp["min_n"])
    passed_list = [] if lone_wolf else cands_matched
    for rk, item in enumerate(passed_list, 1):
        item["rank"] = rk

    meta.update({
        "n_matched": len(cands_matched),
        "n_passed": len(passed_list),
        "lone_wolf_blocked": lone_wolf,
    })
    return {
        "as_of": d,
        "strategy_id": "L6_POL_PURE",
        "hold_days": int(sp["hold_days"]),
        "exit_mode": str(sp["exit_mode"]),
        "n_matched": len(cands_matched),
        "n_passed": len(passed_list),
        "lone_wolf_blocked": lone_wolf,
        "passed": passed_list,
        "candidates": cands_matched,
        "critical": False,
        "errors": [],
        "factor_stats": fstats,
        "meta": meta,
    }
