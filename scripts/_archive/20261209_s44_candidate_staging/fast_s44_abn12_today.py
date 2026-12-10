#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""fast_s44_abn12_today.py — Production S4.4 scanner for s_abn12 (S4_Pure & S3_Pure, ZTRide93)."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CAND_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = CAND_DIR.parent
for _p in (CAND_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import s44_rules_engine as eng  # noqa: E402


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
        nxt = datetime.date.fromisoformat(sd) + datetime.timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += datetime.timedelta(days=1)
        return sd, nxt.isoformat(), False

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
) -> dict[str, Any]:
    """Scan S4_Pure (ds_zt 1..2) and S3_Pure (ds_zt 1..5) candidates strictly PIT as of sig_date."""
    sd, bd, has_buy_eod = _resolve_dates(buy_date, sig_date)
    cal = eng.get_sfc_calendar(sd)
    lo_dt = cal[max(0, len(cal) - 35)]

    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "close",
        "pre_close", "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "is_zt", "is_yizi", "streak",
    ]
    df = pq.read_table(
        eng.SFC_PQ, columns=cols, filters=[("date", ">=", lo_dt), ("date", "<=", sd)]
    ).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    n = len(df)
    idx = np.arange(n, dtype=np.int32)
    chg = (df["code6"] != df["code6"].shift(1)).values
    gs = np.maximum.accumulate(np.where(chg, idx, 0))
    lz = np.maximum.accumulate(np.where(df["is_zt"].astype(bool).values, idx, -1))
    df["ds_zt"] = np.where(lz >= gs, idx - lz, 999).astype(np.int32)
    df["max_stk20"] = df.groupby("code6", sort=False)["streak"].rolling(20, min_periods=1).max().to_numpy(np.int32)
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
        & (~sig_df["zdjk_act"])
    ].copy()

    cands = pool["code6"].tolist()
    abn_map = eng.compute_abn_spaces_batch(cands, sd) if cands else {}

    buy_quotes: dict[str, dict[str, Any]] = {}
    if cands and live:
        import astock_data_layer as adl  # noqa: E402
        live_raw = adl.get_batch_prices(cands) or {}
        for c6 in cands:
            q = live_raw.get(c6) or {}
            pc = float(q.get("prev_close") or 0.0)
            op = float(q.get("open") or q.get("price") or 0.0)
            nm = str(q.get("name") or "")
            buy_quotes[c6] = {
                "open": op, "pre_close": pc,
                "open_ret": (op / pc - 1.0) if (op > 0 and pc > 0) else None,
                "is_yizi": bool(op > 0 and pc > 0 and op >= round(pc * 1.10, 2) - 0.005),
                "is_st": ("ST" in nm.upper()) or ("退" in nm),
                "source": "live_adl",
            }
    elif cands and has_buy_eod and (not premarket):
        bdf = pq.read_table(
            eng.SFC_PQ,
            columns=["code6", "is_st", "open", "pre_close", "open_ret", "is_yizi", "is_zt", "close"],
            filters=[("date", "==", bd), ("code6", "in", cands)],
        ).to_pandas()
        for br in bdf.itertuples(index=False):
            c6 = str(br.code6).zfill(6)
            buy_quotes[c6] = {
                "open": float(br.open or 0.0), "pre_close": float(br.pre_close or 0.0),
                "open_ret": float(br.open_ret) if pd.notna(br.open_ret) else None,
                "is_yizi": bool(br.is_yizi), "is_st": bool(br.is_st),
                "buy_is_zt": bool(br.is_zt), "buy_close": float(br.close or 0.0),
                "source": "sfc_replay",
            }

    s3_items, s4_items = [], []
    for r in pool.itertuples(index=False):
        c6 = str(r.code6).zfill(6)
        ab = abn_map[c6]
        sp_min = float(ab["min_abn_space"])
        if not (0.0 < sp_min <= 12.0):
            continue
        bq = buy_quotes.get(c6, {})
        op_ret = bq.get("open_ret")
        if buy_quotes and (op_ret is not None):
            open_pass = (bq.get("open", 0.0) > 0.0) and (not bq.get("is_yizi", False)) and (not bq.get("is_st", False)) and (-0.03 - 1e-9 <= float(op_ret) <= 0.03 + 1e-9)
        else:
            open_pass = None

        px93_next_zt = None
        if bq.get("buy_is_zt"):
            px93_next_zt = eng.compute_abn_spaces_with_reset(c6, bd)["px_93_limit"]

        tgb_hit = tgb["by_code"].get(c6) if tgb["target_buy_d"] in ("", bd) else None
        close_sig = float(r.close)
        item = {
            "sid": "s_abn12", "code6": c6, "name": str(r.name),
            "sig_date": sd, "buy_date": bd,
            "ds_zt": int(r.ds_zt), "max_streak_20d": int(r.max_stk20),
            "amt_yi": round(float(r.amt_yi), 2), "real_turn_pct": round(float(r.real_turn), 2),
            "reg_risk_10d": int(r.reg_risk), "reg_letter_10d": int(r.reg_let),
            "space_10d100": ab["space_10d100"], "space_30d200": ab["space_30d200"],
            "min_abn_space": sp_min, "px_93_limit": ab["px_93_limit"],
            "px_93_driver": ab["px_93_driver"], "px_93_next_if_zt": px93_next_zt,
            "close_sig": round(close_sig, 2),
            "open_range_3pct": [round(close_sig * 0.97, 2), round(close_sig * 1.03, 2)],
            "open_ret_pct": round(float(op_ret) * 100.0, 2) if op_ret is not None else None,
            "open_pass": open_pass,
            "is_s4_pure": bool(1 <= int(r.ds_zt) <= 2),
            "is_s3_pure": bool(1 <= int(r.ds_zt) <= 5),
            "tgb_n_kol": int(tgb_hit["n_kol"]) if tgb_hit else 0,
            "tgb_kols": list(tgb_hit["kols"]) if tgb_hit else [],
            "tgb_tags": list(tgb_hit["tags"]) if tgb_hit else [],
        }
        s3_items.append(item)
        if item["is_s4_pure"]:
            s4_items.append(item)

    s3_items.sort(key=lambda x: (-int(x["open_pass"] is True), -x["amt_yi"], x["min_abn_space"]))
    s4_items.sort(key=lambda x: (-int(x["open_pass"] is True), -x["amt_yi"], x["min_abn_space"]))
    return {
        "schema": "s44_abn12_v1",
        "sig_date": sd, "buy_date": bd,
        "mode": "live" if live else ("premarket" if (premarket or not has_buy_eod) else "replay"),
        "s3_pure_pool": s3_items, "s4_pure_pool": s4_items,
        "s3_triggered": [x for x in s3_items if x["open_pass"] is True],
        "s4_triggered": [x for x in s4_items if x["open_pass"] is True],
    }


def format_cli(res: dict[str, Any]) -> str:
    lines = [
        f"=== S4.4 控异动副仓扫描 s_abn12 (sig={res['sig_date']} -> buy={res['buy_date']} | mode={res['mode']}) ===",
        f"  S4_Pure (断板1..2天): 盘前池={len(res['s4_pure_pool'])}只 | 触发={len(res['s4_triggered'])}只",
        f"  S3_Pure (断板1..5天, 25%副仓主用): 盘前池={len(res['s3_pure_pool'])}只 | 触发={len(res['s3_triggered'])}只",
    ]
    if not res["s3_pure_pool"]:
        lines.append("  今日无 0<min_abn_space<=12% 符合条件标的。")
    for x in res["s3_pure_pool"]:
        tier_tag = "S4+S3" if x["is_s4_pure"] else "S3only"
        op_s = "待竞价" if x["open_pass"] is None else (f"PASS({x['open_ret_pct']:+.2f}%)" if x["open_pass"] else f"SKIP({x['open_ret_pct']:+.2f}%)")
        tgb_s = f" | TGB:{x['tgb_n_kol']}人({','.join(x['tgb_kols'])})" if x["tgb_n_kol"] else ""
        nx_s = f" | 封板次日93%={x['px_93_next_if_zt']:.2f}" if x["px_93_next_if_zt"] else ""
        lines.append(
            f"  * [{tier_tag}] {x['code6']} {x['name']:6s} | 断{x['ds_zt']}d/高{x['max_streak_20d']}B | "
            f"余{x['min_abn_space']:.2f}% | 换{x['real_turn_pct']:.1f}% 额{x['amt_yi']:.1f}亿 | "
            f"竞价[{x['open_range_3pct'][0]:.2f}~{x['open_range_3pct'][1]:.2f}]->{op_s} | "
            f"93%止盈限价={x['px_93_limit']:.2f}({x['px_93_driver']}){nx_s}{tgb_s}"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="S4.4 s_abn12 pre-market/live/replay scanner")
    ap.add_argument("--date", type=str, default="", help="Target buy_date YYYY-MM-DD (default: today)")
    ap.add_argument("--sig-date", type=str, default="", help="Explicit T-1 close sig_date YYYY-MM-DD")
    ap.add_argument("--live", action="store_true", help="Fetch live open prices via astock_data_layer")
    ap.add_argument("--premarket", action="store_true", help="Ignore buy_date EOD open_ret in replay")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()
    res = scan_abn12(
        buy_date=args.date or None,
        sig_date=args.sig_date or None,
        live=args.live,
        premarket=args.premarket,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else format_cli(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
