#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""fast_s44_abn12_today.py — Production S4.5 scanner for s_abn12 (S4_Pure & S3_Pure, ZTRide93)."""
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

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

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
    mock_open: dict[str, float] | None = None,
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
    if cands and mock_open and (not premarket):
        for c6_m, op_r in mock_open.items():
            c6_z = str(c6_m).strip().split(".")[0].zfill(6)
            row_m = sig_df[sig_df["code6"] == c6_z]
            pc_m = float(row_m["close"].iloc[0]) if not row_m.empty else 10.0
            op_f = float(op_r)
            op_px = round(pc_m * (1.0 + op_f), 2)
            zt_px = round(pc_m * 1.10, 2)
            buy_quotes[c6_z] = {
                "open": op_px, "pre_close": pc_m,
                "open_ret": op_f,
                "is_yizi": bool(op_px > 0 and pc_m > 0 and op_px >= zt_px - 0.005),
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
        op_ret = bq.get("open_ret")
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
        item = {
            "sid": "s_abn12", "code6": c6, "name": str(r.name),
            "sig_date": sd, "buy_date": bd,
            "ds_zt": ds_zt_i, "max_streak_20d": int(r.max_stk20),
            "amt_yi": round(float(r.amt_yi), 2), "real_turn_pct": round(real_turn_f, 2),
            "reg_risk_10d": int(r.reg_risk), "reg_letter_10d": int(r.reg_let),
            "space_10d100": ab["space_10d100"], "space_30d200": ab["space_30d200"],
            "min_abn_space": sp_min, "px_93_limit": ab["px_93_limit"],
            "px_93_driver": ab["px_93_driver"], "px_93_next_if_zt": px93_next_zt,
            "close_sig": round(close_sig, 2),
            "open_range_3pct": [round(close_sig * 0.97, 2), round(close_sig * 1.03, 2)],
            "open_range_35pct": [round(close_sig * 0.965, 2), round(close_sig * 1.035, 2)],
            "open_range_yellow_pct": [round(close_sig * 0.955, 2), round(close_sig * 1.040, 2)],
            "open_ret_pct": round(float(op_ret) * 100.0, 2) if op_ret is not None else None,
            "open_pass": open_pass,
            "yellow_guard_ok": yellow_guard_ok,
            "yellow_wide_k1": yellow_wide_k1,
            "yellow_wide_tag": yellow_wide_tag,
            "is_s4_pure": bool(1 <= ds_zt_i <= 2),
            "is_s3_pure": bool(1 <= ds_zt_i <= 5),
            "tgb_n_kol": int(tgb_hit["n_kol"]) if tgb_hit else 0,
            "tgb_kols": list(tgb_hit["kols"]) if tgb_hit else [],
            "tgb_tags": list(tgb_hit["tags"]) if tgb_hit else [],
        }
        s3_items.append(item)
        if item["is_s4_pure"]:
            s4_items.append(item)

    # S5.0: load active 1-slot held code lock (if ds_zt=1 held, block same-stock ds_zt=2 duplicate buy)
    held_c6: set[str] = set()
    lock_p = eng.SIM_DIR / "data/s_abn12_active_pos.json"
    if lock_p.exists():
        try:
            lk = json.loads(lock_p.read_text(encoding="utf-8"))
            for hc in (lk.get("held_codes") or []):
                if str(hc).strip():
                    held_c6.add(str(hc).strip().zfill(6))
        except Exception:
            pass
    for it in s4_items:
        it["blocked_same_stock_hold"] = bool(it["code6"] in held_c6)
    s3only_retired = [x for x in s3_items if not x["is_s4_pure"]]
    s4_items.sort(key=lambda x: (-int(x["open_pass"] is True and (not x["blocked_same_stock_hold"])), -int(x["yellow_wide_k1"]), -x["amt_yi"], x["min_abn_space"]))
    s4_trig = [x for x in s4_items if (x["open_pass"] is True) and (not x["blocked_same_stock_hold"])]
    s4_yel = [x for x in s4_items if x["yellow_wide_k1"] and (not x["blocked_same_stock_hold"])]
    return {
        "schema": "s44_abn12_v1",
        "rules_version": "S5.0",
        "effective_period": "2025年起有效（2026年7月后提纯，仅S4_Pure断板1至2天）",
        "s3only_retired": True,
        "held_dedup_codes": sorted(held_c6),
        "open_band_pct": [-3.5, 3.5],
        "yellow_open_band_pct": [-4.5, 4.0],
        "sig_date": sd, "buy_date": bd,
        "mode": "live" if live else ("premarket" if (premarket or not has_buy_eod) else "replay"),
        "s3_pure_pool": s4_items, "s4_pure_pool": s4_items,
        "s3only_retired_pool": s3only_retired,
        "s3_triggered": s4_trig,
        "s4_triggered": s4_trig,
        "s3_yellow_wide_k1": s4_yel,
        "s4_yellow_wide_k1": s4_yel,
    }


def format_cli(res: dict[str, Any]) -> str:
    y_list = res.get("s4_yellow_wide_k1") or []
    ret_l = res.get("s3only_retired_pool") or []
    eff = res.get("effective_period", "2025年起有效（2026年7月后提纯）")
    lines = [
        f"=== S5.0 独立小副仓（不与100%主仓混用资金）控异动扫描 s_abn12 [{eff}] (sig={res['sig_date']} -> buy={res['buy_date']} | mode={res['mode']} | [-3.5%,+3.5%]) ===",
        f"  S4_Pure (断板1..2天 · S5.0唯一实盘口径): 盘前池={len(res['s4_pure_pool'])}只 | 触发={len(res['s4_triggered'])}只 | 黄灯k=1={len(y_list)}只 | 同股防重锁={res.get('held_dedup_codes') or '无'}",
    ]
    if ret_l:
        r_str = ", ".join(f"{x['code6']}{x['name']}(断{x['ds_zt']}d)" for x in ret_l)
        lines.append(f"  [S5已退役 S3only 断板3..5天 · 禁买参考]: {len(ret_l)}只 ({r_str})")
    if not res["s4_pure_pool"]:
        lines.append("  今日无 0<min_abn_space<=12% 的断板1..2天(S4_Pure)标的。")
    for x in res["s4_pure_pool"]:
        tier_tag = "S4_Pure(在持防重跳过)" if x.get("blocked_same_stock_hold") else "S4_Pure"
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
            f"竞价[{rng[0]:.2f}~{rng[1]:.2f}]->{op_s} | "
            f"93%止盈限价={x['px_93_limit']:.2f}({x['px_93_driver']}){nx_s}{tgb_s}"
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
    ap.add_argument("--live", action="store_true", help="Fetch live open prices via astock_data_layer")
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
