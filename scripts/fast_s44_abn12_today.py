#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""fast_s44_abn12_today.py — Production S6.0 scanner for s_abn12 (AbnCombo_V3: S4_Pure > C3_A14, >=1.3T, Tier 2 plan_A)."""
from __future__ import annotations

import argparse
import contextlib
import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import s44_rules_engine as eng  # noqa: E402
from cn_trading_calendar import next_cn_trading_day  # noqa: E402


def _is_20cm_code(code6: str, mkt: str = "") -> bool:
    c6 = str(code6 or "").zfill(6)
    return (str(mkt) == "20cm") or c6.startswith(("300", "301", "688", "689"))


def _to_qmt_code(code6: str) -> str:
    c6 = str(code6 or "").strip().split(".")[0].zfill(6)
    return f"{c6}.SH" if c6.startswith("6") else f"{c6}.SZ"


def _round_zt_px(pre_close: float, is_20cm: bool) -> float:
    if pre_close <= 0.0:
        return 0.0
    mult = Decimal("1.20") if is_20cm else Decimal("1.10")
    return float((Decimal(str(pre_close)) * mult).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _fetch_tencent_quotes_batch(codes: list[str]) -> dict[str, dict[str, Any]]:
    """Direct Tencent quote fetch (zero yfinance import, safe inside ThreadPoolExecutor)."""
    out: dict[str, dict[str, Any]] = {}
    clean = sorted({str(c).zfill(6) for c in codes if c})
    if not clean:
        return out
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for i in range(0, len(clean), 60):
        batch = clean[i : i + 60]
        syms = [f"sh{c}" if c.startswith("6") else f"sz{c}" for c in batch]
        url = "http://qt.gtimg.cn/q=" + ",".join(syms)
        try:
            with contextlib.closing(opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=3.0)) as resp:
                raw = resp.read().decode("gbk", "ignore")
        except Exception as exc:
            print(f"[WARN_ABN12_TENCENT] batch fetch failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue
        for ln in raw.splitlines():
            if '="' not in ln:
                continue
            body = ln.split('="', 1)[1].rstrip('"; ')
            f = body.split("~")
            if len(f) <= 5:
                continue
            c6 = str(f[2]).strip().zfill(6)
            nm = str(f[1]).strip()
            last_px = float(f[3] or 0.0)
            pc = float(f[4] or 0.0)
            op = float(f[5] or 0.0)
            q_ts = str(f[30]).strip() if len(f) > 30 else ""
            dt8 = q_ts[:8]
            q_dt = f"{dt8[:4]}-{dt8[4:6]}-{dt8[6:8]}" if len(dt8) == 8 and dt8.isdigit() else ""
            q_hhmm = q_ts[8:12] if len(q_ts) >= 12 and q_ts[8:12].isdigit() else ""
            is20 = _is_20cm_code(c6)
            zt = _round_zt_px(pc, is20)
            out[c6] = {
                "open": op, "pre_close": pc, "last": last_px, "zt_px": zt,
                "q_dt": q_dt, "q_hhmm": q_hhmm,
                "open_ret": (op / pc - 1.0) if (op > 0.0 and pc > 0.0) else None,
                "is_yizi": bool(op > 0.0 and zt > 0.0 and op >= zt - 0.005),
                "is_st": ("ST" in nm.upper()) or ("退" in nm),
                "source": "live_tencent",
            }
    return out


def _is_abn12_live_quote_fresh(bq: dict[str, Any], sd: str) -> bool:
    if not bq:
        return False
    if bq.get("source") != "live_tencent":
        return True
    q_dt = str(bq.get("q_dt") or "")
    q_hhmm = str(bq.get("q_hhmm") or "")
    return bool(
        float(bq.get("open") or 0.0) > 0.0
        and q_dt > sd
        and len(q_hhmm) == 4
        and q_hhmm.isdigit()
        and q_hhmm >= "0925"
    )


def _load_json_tolerant(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="ignore").lstrip("\ufeff \t\r\n\x00")
    if not raw:
        raise ValueError("empty json")
    obj, _ = json.JSONDecoder().raw_decode(raw)
    if not isinstance(obj, dict):
        raise ValueError("non-dict json")
    return obj


def _resolve_dates(date_arg: str | None, sig_arg: str | None) -> tuple[str, str, bool]:
    cal = eng.get_sfc_calendar()
    latest = cal[-1]
    if sig_arg:
        sd = eng._norm_date(sig_arg, "sig_date")
        if sd not in cal:
            raise AssertionError(f"sig_date {sd} not in SFC_PQ calendar (latest={latest})")
        idx = cal.index(sd)
        if idx + 1 < len(cal):
            return sd, cal[idx + 1], True
        return sd, next_cn_trading_day(sd), False

    bd = eng._norm_date(date_arg, "date") if date_arg else datetime.date.today().isoformat()
    prevs = [d for d in cal if d < bd]
    if not prevs:
        raise AssertionError(f"No trading day < {bd} in SFC_PQ")
    sd = prevs[-1]
    has_buy_eod = bd in cal
    return sd, bd, has_buy_eod


def scan_abn12(
    buy_date: str | None = None,
    sig_date: str | None = None,
    live: bool = False,
    premarket: bool = False,
    mock_open: dict[str, float] | None = None,
    exclude_codes: set[str] | None = None,
) -> dict[str, Any]:
    """Scan AbnCombo_V3 (S4_Pure 10cm ds 1..2 + C3_A14 10cm/20cm ds 3..18, >=1.3T) strictly PIT."""
    sd, bd, has_buy_eod = _resolve_dates(buy_date, sig_date)
    cal = eng.get_sfc_calendar(sd)
    lo_dt = cal[max(0, len(cal) - 42)]
    mkt_info = eng.compute_mkt_amt_t1(sd)
    t1_mkt_t = float(mkt_info.get("mkt_amt_t") or 0.0)
    vol_gate_ok = bool(t1_mkt_t >= 1.3)

    cols = [
        "date", "code6", "name", "mkt", "board_type", "is_st", "listed_days", "open", "close",
        "pre_close", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "is_zt", "is_yizi", "streak", "ret_20d", "zt_cnt_20d", "halt_10d", "tox_90d",
    ]
    df = pq.read_table(
        eng.SFC_PQ, columns=cols, filters=[("date", ">=", lo_dt), ("date", "<=", sd)]
    ).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df[df["board_type"].astype(str) != "30cm"].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    n = len(df)
    idx = np.arange(n, dtype=np.int32)
    chg = (df["code6"] != df["code6"].shift(1)).values
    gs = np.maximum.accumulate(np.where(chg, idx, 0))
    lz = np.maximum.accumulate(np.where(df["is_zt"].astype(bool).values, idx, -1))
    df["ds_zt"] = np.where(lz >= gs, idx - lz, 999).astype(np.int32)
    g = df.groupby("code6", sort=False)
    df["max_stk20"] = g["streak"].rolling(20, min_periods=1).max().to_numpy(np.int32)
    df["max_stk25"] = g["streak"].rolling(25, min_periods=1).max().to_numpy(np.int32)
    df["amt_5d_mean"] = g["amt_yi"].rolling(5, min_periods=1).mean().to_numpy(np.float64)
    df["amt_vs_ma5"] = np.where(df["amt_5d_mean"] > 0.0, df["amt_yi"].astype(float) / df["amt_5d_mean"], 99.0)
    df["real_turn"] = np.where(
        df["real_free_mcap_yi"].fillna(0.0) > 0.0,
        df["amt_yi"].astype(float) / df["real_free_mcap_yi"].astype(float) * 100.0,
        df["turn_pct"].astype(float),
    )

    zdjk_map = eng.load_zdjk_pit(sd, bd)
    reg_map = eng.load_reg_pit(sd)
    tgb = eng.load_tgb_mainline_card()

    sig_df = df[df["date"] == sd].copy()
    sig_df["reg_risk"] = sig_df["code6"].map(lambda c: reg_map.get(c, {}).get("reg_risk_10d", 0))
    sig_df["reg_let"] = sig_df["code6"].map(lambda c: reg_map.get(c, {}).get("reg_letter_10d", 0))
    sig_df["zdjk_act"] = sig_df["code6"].isin(zdjk_map)
    sig_df["halt10"] = sig_df["halt_10d"].fillna(0).astype(int)
    sig_df["tox90"] = sig_df["tox_90d"].fillna(False).astype(bool)

    pool = sig_df[
        sig_df["mkt"].isin(["SH10", "SZ10"])
        & (~sig_df["is_st"].astype(bool))
        & (sig_df["listed_days"] > 20)
        & (sig_df["max_stk20"] >= 3)
        & sig_df["ds_zt"].between(1, 5)
        & (sig_df["amt_yi"] >= 8.0)
        & (sig_df["real_turn"] > 35.0)
        & (sig_df["reg_risk"] > 0)
        & (sig_df["reg_let"] == 0)
        & (sig_df["halt10"] == 0)
        & (~sig_df["zdjk_act"])
    ].copy()

    is_sp1 = (
        (sig_df["max_stk25"] >= 3)
        | (sig_df["zt_cnt_20d"].fillna(0) >= 3)
        | (sig_df["ret_20d"].fillna(0.0) >= 0.45)
    )
    c3_pool_df = sig_df[
        sig_df["mkt"].isin(["SH10", "SZ10", "20cm"])
        & sig_df["code6"].str[:2].isin(["60", "00", "30", "68"])
        & (~sig_df["is_st"].astype(bool))
        & (sig_df["listed_days"] > 20)
        & is_sp1
        & sig_df["ds_zt"].between(3, 18)
        & (sig_df["amt_vs_ma5"] <= 0.90 + 1e-9)
        & (sig_df["reg_let"] == 0)
        & (sig_df["halt10"] == 0)
        & (~sig_df["tox90"])
        & (~sig_df["zdjk_act"])
    ].copy()

    cands = sorted(set(pool["code6"].tolist()) | set(c3_pool_df["code6"].tolist()))
    abn_map = eng.compute_abn_spaces_batch(cands, sd) if cands else {}

    buy_quotes: dict[str, dict[str, Any]] = {}
    if cands and live:
        buy_quotes = _fetch_tencent_quotes_batch(cands)
    elif cands and has_buy_eod and (not premarket):
        bdf = pq.read_table(
            eng.SFC_PQ,
            columns=["code6", "mkt", "is_st", "open", "pre_close", "open_ret", "is_yizi", "is_zt", "close"],
            filters=[("date", "==", bd), ("code6", "in", cands)],
        ).to_pandas()
        for br in bdf.itertuples(index=False):
            c6 = str(br.code6).zfill(6)
            pc_b = float(br.pre_close or 0.0)
            op_b = float(br.open or 0.0)
            is20 = _is_20cm_code(c6, str(br.mkt or ""))
            zt_b = _round_zt_px(pc_b, is20)
            buy_quotes[c6] = {
                "open": op_b, "pre_close": pc_b, "zt_px": zt_b,
                "open_ret": float(br.open_ret) if pd.notna(br.open_ret) else ((op_b / pc_b - 1.0) if (op_b > 0 and pc_b > 0) else None),
                "is_yizi": bool(op_b > 0.0 and zt_b > 0.0 and op_b >= zt_b - 0.005),
                "is_st": bool(br.is_st),
                "buy_is_zt": bool(br.is_zt), "buy_close": float(br.close or 0.0),
                "source": "sfc_replay",
            }
    if cands and mock_open and (not premarket):
        for c6_m, op_r in mock_open.items():
            c6_z = str(c6_m).strip().split(".")[0].zfill(6)
            row_m = sig_df[sig_df["code6"] == c6_z]
            pc_m = float(row_m["close"].iloc[0]) if not row_m.empty else 10.0
            mkt_m = str(row_m["mkt"].iloc[0]) if not row_m.empty else ""
            op_f = float(op_r)
            op_px = round(pc_m * (1.0 + op_f), 2)
            zt_px = _round_zt_px(pc_m, _is_20cm_code(c6_z, mkt_m))
            buy_quotes[c6_z] = {
                "open": op_px, "pre_close": pc_m, "zt_px": zt_px,
                "open_ret": op_f,
                "is_yizi": bool(op_px > 0.0 and zt_px > 0.0 and op_px >= zt_px - 0.005),
                "is_st": False,
                "source": "mock_open",
            }

    s3_items, s4_items = [], []
    for r in pool.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        ab = abn_map[c6]
        sp_min = float(ab["min_abn_space"])
        if not (0.0 < sp_min <= 12.0):
            continue
        ds_zt_i = int(r.ds_zt)
        real_turn_f = float(r.real_turn)
        yellow_guard_ok = bool((ds_zt_i <= 2) and (real_turn_f >= 45.0 - 1e-9) and (0.0 < sp_min <= 10.0 + 1e-9))

        bq = buy_quotes.get(c6, {})
        fresh_q = _is_abn12_live_quote_fresh(bq, sd)
        op_ret = bq.get("open_ret") if fresh_q else None
        in_yellow_open = False
        if buy_quotes and (op_ret is not None):
            op_f = float(op_ret)
            valid_q = (bq.get("open", 0.0) > 0.0) and (not bq.get("is_yizi", False)) and (not bq.get("is_st", False))
            open_pass = bool(valid_q and (-0.035 - 1e-9 <= op_f <= 0.035 + 1e-9))
            in_yellow_open = bool(
                valid_q
                and (not open_pass)
                and ((-0.045 - 1e-9 <= op_f < -0.035 - 1e-9) or (0.035 + 1e-9 < op_f <= 0.040 + 1e-9))
            )
        else:
            open_pass = None
        yellow_wide_k1 = bool(in_yellow_open and yellow_guard_ok)
        yellow_wide_tag = "[副仓黄灯宽口径 k=1]" if yellow_wide_k1 else ""

        px93_next_zt = None
        if bq.get("buy_is_zt"):
            px93_next_zt = eng.compute_abn_spaces_with_reset(c6, bd)["px_93_limit"]

        tgb_hit = tgb["by_code"].get(c6) if tgb["target_buy_d"] in ("", bd) else None
        close_sig = float(r.close)
        zt_10 = float(bq.get("zt_px") or _round_zt_px(close_sig, False))
        item = {
            "sid": "s_abn12", "leg": "S4_Pure", "hold_cap": 1, "mkt": str(r.mkt),
            "code6": c6, "qmt_code": _to_qmt_code(c6), "name": str(r.name),
            "sig_date": sd, "buy_date": bd,
            "ds_zt": ds_zt_i, "max_streak_20d": int(r.max_stk20),
            "amt_yi": round(float(r.amt_yi), 2), "real_turn_pct": round(real_turn_f, 2),
            "reg_risk_10d": int(r.reg_risk), "reg_letter_10d": int(r.reg_let),
            "space_10d100": ab["space_10d100"], "space_30d200": ab["space_30d200"],
            "min_abn_space": sp_min, "px_93_limit": ab["px_93_limit"],
            "px_93_driver": ab["px_93_driver"], "px_93_next_if_zt": px93_next_zt,
            "close_sig": round(close_sig, 2), "pre_close": round(float(bq.get("pre_close") or close_sig), 2),
            "open_px": round(float(bq.get("open") or 0.0), 2), "zt_px": zt_10,
            "is_yizi_open": bool(bq.get("is_yizi", False)),
            "open_range_3pct": [round(close_sig * 0.97, 2), round(close_sig * 1.03, 2)],
            "open_range_35pct": [round(close_sig * 0.965, 2), round(close_sig * 1.035, 2)],
            "open_range_yellow_pct": [round(close_sig * 0.955, 2), round(close_sig * 1.040, 2)],
            "open_ret_pct": round(float(op_ret) * 100.0, 2) if op_ret is not None else None,
            "open_ret": float(op_ret) if op_ret is not None else None,
            "open_pass": open_pass,
            "yellow_guard_ok": yellow_guard_ok,
            "yellow_wide_k1": yellow_wide_k1,
            "yellow_wide_tag": yellow_wide_tag,
            "is_s4_pure": bool(1 <= ds_zt_i <= 2),
            "is_s3_pure": bool(1 <= ds_zt_i <= 5),
            "is_c3_a14": False,
            "tgb_n_kol": int(tgb_hit["n_kol"]) if tgb_hit else 0,
            "tgb_kols": list(tgb_hit["kols"]) if tgb_hit else [],
            "tgb_tags": list(tgb_hit["tags"]) if tgb_hit else [],
        }
        s3_items.append(item)
        if item["is_s4_pure"]:
            s4_items.append(item)

    # S6.0 C3_A14 (10cm + 20cm ds_zt 3..18, space_30d > 18%, amt_vs_ma5 <= 0.90, open [-4%, +2%], T+2 KeepZT + 93% TP)
    c3_items: list[dict[str, Any]] = []
    for r in c3_pool_df.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        ab = abn_map[c6]
        sp10 = float(ab["space_10d100"])
        sp30 = float(ab["space_30d200"])
        sp_min = float(ab["min_abn_space"])
        if not (sp10 > 0.0 and sp30 > 18.0 and (0.0 < sp_min <= 12.0)):
            continue
        bq = buy_quotes.get(c6, {})
        fresh_q = _is_abn12_live_quote_fresh(bq, sd)
        op_ret = bq.get("open_ret") if fresh_q else None
        if buy_quotes and (op_ret is not None):
            op_f = float(op_ret)
            valid_q = (bq.get("open", 0.0) > 0.0) and (not bq.get("is_yizi", False)) and (not bq.get("is_st", False))
            open_pass_c3 = bool(valid_q and (-0.04 - 1e-9 <= op_f <= 0.02 + 1e-9))
        else:
            open_pass_c3 = None
        px93_next_zt = eng.compute_abn_spaces_with_reset(c6, bd)["px_93_limit"] if bq.get("buy_is_zt") else None
        tgb_hit = tgb["by_code"].get(c6) if tgb["target_buy_d"] in ("", bd) else None
        close_sig = float(r.close)
        is20 = _is_20cm_code(c6, str(r.mkt or ""))
        zt_c3 = float(bq.get("zt_px") or _round_zt_px(close_sig, is20))
        c3_items.append({
            "sid": "s_abn12", "leg": "C3_A14", "hold_cap": 2, "mkt": str(r.mkt),
            "code6": c6, "qmt_code": _to_qmt_code(c6), "name": str(r.name),
            "sig_date": sd, "buy_date": bd,
            "ds_zt": int(r.ds_zt), "max_streak_20d": int(r.max_stk20), "max_streak_25d": int(r.max_stk25),
            "amt_yi": round(float(r.amt_yi), 2), "amt_vs_ma5": round(float(r.amt_vs_ma5), 3),
            "real_turn_pct": round(float(r.real_turn), 2),
            "reg_risk_10d": int(r.reg_risk), "reg_letter_10d": int(r.reg_let),
            "space_10d100": sp10, "space_30d200": sp30,
            "min_abn_space": sp_min, "px_93_limit": ab["px_93_limit"],
            "px_93_driver": ab["px_93_driver"], "px_93_next_if_zt": px93_next_zt,
            "close_sig": round(close_sig, 2), "pre_close": round(float(bq.get("pre_close") or close_sig), 2),
            "open_px": round(float(bq.get("open") or 0.0), 2), "zt_px": zt_c3,
            "is_yizi_open": bool(bq.get("is_yizi", False)),
            "open_range_c3_pct": [round(close_sig * 0.96, 2), round(close_sig * 1.02, 2)],
            "open_ret_pct": round(float(op_ret) * 100.0, 2) if op_ret is not None else None,
            "open_ret": float(op_ret) if op_ret is not None else None,
            "open_pass": open_pass_c3,
            "yellow_guard_ok": False, "yellow_wide_k1": False, "yellow_wide_tag": "",
            "is_s4_pure": False, "is_s3_pure": False, "is_c3_a14": True,
            "tgb_n_kol": int(tgb_hit["n_kol"]) if tgb_hit else 0,
            "tgb_kols": list(tgb_hit["kols"]) if tgb_hit else [],
            "tgb_tags": list(tgb_hit["tags"]) if tgb_hit else [],
        })

    # S6.0: load active same-stock hold lock from s_abn12_active_pos.json + live_account_snapshot.json + tomorrow_sell_plan.json
    _abn12_strats = {"s_abn12", "abn12", "S4_Pure", "C3_A14"}
    held_c6: set[str] = set()
    lock_p = eng.SIM_DIR / "data/s_abn12_active_pos.json"
    if lock_p.exists():
        try:
            lk = _load_json_tolerant(lock_p)
            for hc in (lk.get("held_codes") or []):
                c_norm = str(hc).strip().split(".")[0]
                if c_norm.isdigit():
                    held_c6.add(c_norm.zfill(6))
            for hp in (lk.get("positions") or []):
                if isinstance(hp, dict) and int(hp.get("volume") or 1) > 0:
                    c_norm = str(hp.get("code") or hp.get("code6") or "").strip().split(".")[0]
                    if c_norm.isdigit():
                        held_c6.add(c_norm.zfill(6))
        except Exception as exc:
            print(f"[WARN_ABN12_LOCK_READ] {lock_p}: {exc}", file=sys.stderr)

    plan_p = eng.SIM_DIR / "qmt/qmt_bridge/tomorrow_sell_plan.json"
    if plan_p.exists():
        try:
            pl = _load_json_tolerant(plan_p)
            plan_dt = str(pl.get("plan_date") or pl.get("trade_date") or pl.get("sell_date") or pl.get("target_date") or "")[:10]
            if plan_dt and (plan_dt == bd):
                raw_sell = pl.get("sell")
                src = raw_sell if isinstance(raw_sell, dict) else pl
                p_strat = str(src.get("SELL_STRATEGY") or pl.get("SELL_STRATEGY") or src.get("strategy") or pl.get("strategy") or "").strip()
                if p_strat in _abn12_strats:
                    sc = str(src.get("SELL_CODE") or "").strip().split(".")[0]
                    if sc.isdigit():
                        held_c6.add(sc.zfill(6))
                    for bc in (src.get("SELL_BASKET") or []):
                        b_norm = str(bc or "").strip().split(".")[0]
                        if b_norm.isdigit():
                            held_c6.add(b_norm.zfill(6))
                for pp in (pl.get("positions") or []):
                    if isinstance(pp, dict) and int(pp.get("volume") or 1) > 0:
                        pp_s = str(pp.get("strategy") or pp.get("strategy_id") or pp.get("SELL_STRATEGY") or p_strat).strip()
                        if pp_s in _abn12_strats:
                            pc_s = str(pp.get("code") or pp.get("code6") or "").strip().split(".")[0]
                            if pc_s.isdigit():
                                held_c6.add(pc_s.zfill(6))
        except Exception as exc:
            print(f"[WARN_ABN12_PLAN_READ] {plan_p}: {exc}", file=sys.stderr)

    snap_p = eng.SIM_DIR / "qmt/qmt_bridge/live_account_snapshot.json"
    if snap_p.exists():
        try:
            snap = _load_json_tolerant(snap_p)
            snap_dt = str(snap.get("date") or snap.get("updated_at") or "")[:10]
            if (live and ((not snap_dt) or (sd <= snap_dt <= bd))) or ((not live) and bool(snap_dt) and (snap_dt == bd)):
                for sp in (snap.get("positions") or []):
                    if not isinstance(sp, dict) or int(sp.get("volume") or 0) <= 0:
                        continue
                    sp_strat = str(sp.get("strategy") or sp.get("strategy_id") or sp.get("sid") or "").strip()
                    if (not sp_strat) or (sp_strat in _abn12_strats):
                        sc_s = str(sp.get("code") or sp.get("code6") or "").strip().split(".")[0]
                        if sc_s.isdigit():
                            held_c6.add(sc_s.zfill(6))
        except Exception as exc:
            print(f"[WARN_ABN12_SNAP_READ] {snap_p}: {exc}", file=sys.stderr)
    excl = {str(c).strip().split(".")[0].zfill(6) for c in (exclude_codes or []) if str(c).strip()}
    for it in s4_items:
        it["blocked_same_stock_hold"] = bool((it["code6"] in held_c6) or (it["code6"] in excl))
    for it in c3_items:
        it["blocked_same_stock_hold"] = bool((it["code6"] in held_c6) or (it["code6"] in excl))
    s3only_retired = [x for x in s3_items if not x["is_s4_pure"]]
    s4_items.sort(key=lambda x: (-int(x["open_pass"] is True and (not x["blocked_same_stock_hold"])), -int(x["yellow_wide_k1"]), -x["amt_yi"], x["min_abn_space"]))
    c3_items.sort(key=lambda x: (-int(x["open_pass"] is True and (not x["blocked_same_stock_hold"])), -x["min_abn_space"], -x["amt_yi"]))
    s4_trig = [x for x in s4_items if (x["open_pass"] is True) and (not x["blocked_same_stock_hold"])]
    c3_trig = [x for x in c3_items if (x["open_pass"] is True) and (not x["blocked_same_stock_hold"])]
    s4_yel = [x for x in s4_items if x["yellow_wide_k1"] and (not x["blocked_same_stock_hold"])]

    seen_c6: set[str] = set()
    combo_pool: list[dict[str, Any]] = []
    for x in s4_items + c3_items:
        if x["code6"] not in seen_c6:
            seen_c6.add(x["code6"])
            combo_pool.append(x)
    seen_t: set[str] = set()
    combo_trig_raw: list[dict[str, Any]] = []
    for x in s4_trig + c3_trig:
        if x["code6"] not in seen_t:
            seen_t.add(x["code6"])
            combo_trig_raw.append(x)
    combo_trig = combo_trig_raw if vol_gate_ok else []
    top_pick = combo_trig[0] if combo_trig else None

    return {
        "schema": "s44_abn12_v1",
        "rules_version": "S6.0",
        "effective_period": "2025年起有效（S6.0第2层无条件让路：S4_Pure > C3_A14 含20cm，T-1>=1.3T）",
        "s3only_retired": True,
        "t1_mkt_amt_t": round(t1_mkt_t, 4),
        "vol_gate_ge13t_ok": vol_gate_ok,
        "held_dedup_codes": sorted(held_c6),
        "open_band_pct": [-3.5, 3.5],
        "c3_open_band_pct": [-4.0, 2.0],
        "yellow_open_band_pct": [-4.5, 4.0],
        "sig_date": sd, "buy_date": bd,
        "mode": "live" if live else ("premarket" if (premarket or not has_buy_eod) else "replay"),
        "triggered": bool(top_pick is not None),
        "pick": top_pick,
        "s3_pure_pool": s4_items, "s4_pure_pool": s4_items,
        "c3_a14_pool": c3_items,
        "combo_pool": combo_pool,
        "s3only_retired_pool": s3only_retired,
        "s3_triggered": s4_trig,
        "s4_triggered": s4_trig,
        "c3_a14_triggered": c3_trig,
        "combo_triggered": combo_trig,
        "s3_yellow_wide_k1": s4_yel,
        "s4_yellow_wide_k1": s4_yel,
    }


def format_cli(res: dict[str, Any]) -> str:
    y_list = res.get("s4_yellow_wide_k1") or []
    ret_l = res.get("s3only_retired_pool") or []
    c3_pool = res.get("c3_a14_pool") or []
    c3_trig = res.get("c3_a14_triggered") or []
    combo_trig = res.get("combo_triggered") or []
    vol_ok = bool(res.get("vol_gate_ge13t_ok", True))
    mkt_t = float(res.get("t1_mkt_amt_t") or 0.0)
    eff = res.get("effective_period", "2025年起有效")
    lines = [
        f"=== S6.0 第2层让路·控异动双引擎 s_abn12 [{eff}] (sig={res['sig_date']} -> buy={res['buy_date']} | mode={res['mode']} | T-1={mkt_t:.4f}T {'ON' if vol_ok else 'OFF<1.3T'}) ===",
        f"  双引擎总览(S4_Pure > C3_A14 · 排20cm让路后 · plan_A无条件09:25让路): 有效触发={len(combo_trig)}只 | S4池={len(res['s4_pure_pool'])}/触发={len(res['s4_triggered'])} | C3池={len(c3_pool)}/触发={len(c3_trig)} | 同股锁={res.get('held_dedup_codes') or '无'}",
    ]
    if ret_l:
        r_str = ", ".join(f"{x['code6']}{x['name']}(断{x['ds_zt']}d)" for x in ret_l)
        lines.append(f"  [S5已退役 S3only 断板3..5天高换手 · 禁买参考]: {len(ret_l)}只 ({r_str})")
    if (not res["s4_pure_pool"]) and (not c3_pool):
        lines.append("  今日无 S4_Pure 或 C3_A14 控异动候选。")
    for x in res["s4_pure_pool"]:
        tier_tag = "S4_Pure(锁跳过)" if x.get("blocked_same_stock_hold") else "S4_Pure"
        if x["open_pass"] is True:
            op_s = f"PASS({x['open_ret_pct']:+.2f}%)"
        elif x.get("yellow_wide_k1"):
            op_s = f"YELLOW({x['open_ret_pct']:+.2f}%)[副仓黄灯宽口径 k=1]"
        elif x["open_pass"] is None:
            op_s = "待竞价" + ("(黄灯复合门达标)" if x.get("yellow_guard_ok") else "")
        else:
            op_s = f"SKIP({x['open_ret_pct']:+.2f}%)"
        rng = x.get("open_range_35pct") or x["open_range_3pct"]
        tgb_s = f" | TGB:{x['tgb_n_kol']}人({','.join(x['tgb_kols'])})" if x["tgb_n_kol"] else ""
        nx_s = f" | 封板次日93%={x['px_93_next_if_zt']:.2f}" if x["px_93_next_if_zt"] else ""
        lines.append(
            f"  * [{tier_tag}] {x['code6']} {x['name']:6s} | 断{x['ds_zt']}d/高{x['max_streak_20d']}B | "
            f"余{x['min_abn_space']:.2f}% | 换{x['real_turn_pct']:.1f}% 额{x['amt_yi']:.1f}亿 | "
            f"竞价[{rng[0]:.2f}~{rng[1]:.2f}]->{op_s} | 93%止盈={x['px_93_limit']:.2f}({x['px_93_driver']}){nx_s}{tgb_s}"
        )
    for x in c3_pool:
        tier_tag = "C3_A14(锁跳过)" if x.get("blocked_same_stock_hold") else f"C3_A14·{x['mkt']}"
        op_s = f"PASS({x['open_ret_pct']:+.2f}%)" if x["open_pass"] is True else ("待竞价" if x["open_pass"] is None else f"SKIP({x['open_ret_pct']:+.2f}%)")
        rng = x["open_range_c3_pct"]
        lines.append(
            f"  * [{tier_tag}] {x['code6']} {x['name']:6s} | 断{x['ds_zt']}d/缩量比{x['amt_vs_ma5']:.2f} | "
            f"余{x['min_abn_space']:.2f}%(30d={x['space_30d200']:.1f}%) | 额{x['amt_yi']:.1f}亿 | "
            f"竞价[{rng[0]:.2f}~{rng[1]:.2f}]->{op_s} | T+2锁板+93%止盈={x['px_93_limit']:.2f}"
        )
    if y_list:
        lines.append("  [副仓黄灯宽口径 k=1] (open_ret in [-4.5%,-3.5%) | (+3.5%,+4.0%] 且 ds<=2 & 换>=45% & 余<=10%):")
        for y in y_list:
            lines.append(
                f"    ! [副仓黄灯宽口径 k=1] {y['code6']} {y['name']} | 竞价={y['open_ret_pct']:+.2f}% | "
                f"断{y['ds_zt']}d 换{y['real_turn_pct']:.1f}% 余{y['min_abn_space']:.2f}%"
            )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="S4.4 s_abn12 pre-market/live/replay scanner")
    ap.add_argument("--date", type=str, default="", help="Target buy_date YYYY-MM-DD (default: today)")
    ap.add_argument("--sig-date", type=str, default="", help="Explicit T-1 close sig_date YYYY-MM-DD")
    ap.add_argument("--live", action="store_true", help="Fetch live open prices via Tencent")
    ap.add_argument("--premarket", action="store_true", help="Ignore buy_date EOD open_ret in replay")
    ap.add_argument("--mock-open", type=str, default="", help="Mock open_ret e.g. 603618=-0.034")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()
    mock_map: dict[str, float] = {}
    if args.mock_open:
        for pair in args.mock_open.split(","):
            if "=" in pair:
                k, v = pair.split("=", 1)
                mock_map[k.strip().zfill(6)] = float(v.strip())
    res = scan_abn12(
        buy_date=args.date or None,
        sig_date=args.sig_date or None,
        live=args.live,
        premarket=args.premarket,
        mock_open=(mock_map or None),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else format_cli(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
