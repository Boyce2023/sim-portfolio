#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_s44_morning_pipeline.py — One-shot S4.4 09:25 orchestrator & upstream health auditor."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import fast_s44_abn12_today as abn12  # noqa: E402
import s44_rules_engine as eng  # noqa: E402

SIM_DIR = eng.SIM_DIR
ROOT_DIR = eng.ROOT_DIR
OUT_LATEST = SIM_DIR / "data/s44_morning_latest.json"

DATA_SPECS = [
    ("SFC_PQ", SIM_DIR / "data/feature_store/stock_flow_chip_pit.parquet", "pq", "date", "core"),
    ("TABLE2_PQ", SIM_DIR / "data/feature_store/mainline_reflexivity_pit.parquet", "pq", "trade_date", "core"),
    ("CNINFO_DB", SIM_DIR / "data/cninfo_notices_5y_pit.db", "sqlite_notices", "", "core"),
    ("ZDJK_DIR", SIM_DIR / "data/kpl/zdjk", "zdjk", "", "core"),
    ("S44_IDX_CACHE", eng.S44_IDX_CACHE, "idx4", "", "core"),
    ("SEVERE_HIS", eng.SEVERE_HIS, "json_upd", "updated", "core"),
    ("KPL_V2", ROOT_DIR / "news-dashboard/output/kpl_plates_v2.jsonl", "jsonl", "date", "core"),
    ("KPL_JSONL", SIM_DIR / "data/kpl_plates_2018_2026_merged.jsonl", "jsonl", "date", "core"),
    ("TGB_CARD", eng.TGB_CARD_JSON, "json_dt", "target_buy_d", "core"),
    ("TGB_KOL", SIM_DIR / "data/tgb_kol_today_latest.json", "mtime", "", "core"),
    ("NEWS_JSON", SIM_DIR / "backtests_astock2/daily_theme_top5_journal/latest_news_catalyst.json", "json_dt", "date", "core"),
    ("HOLDER_PQ", SIM_DIR / "data/attention_pit/holder_num_pit_2021_2026.parquet", "pq", "pit_avail_date", "core"),
    ("SURVEY_PQ", SIM_DIR / "data/attention_pit/inst_survey_pit_2021_2026.parquet", "pq", "pit_avail_date", "core"),
    ("BROK_PQ", SIM_DIR / "data/a_broker_reports_5y_pit.parquet", "pq", "publish_date", "core"),
    ("ZSXQ_STK_PQ", SIM_DIR / "data/feature_store/zsxq_stock_pit_features.parquet", "pq", "trade_date", "core"),
    ("ZSXQ_THM_PQ", SIM_DIR / "data/feature_store/zsxq_theme_pit_features.parquet", "pq", "trade_date", "core"),
    ("SW_PIT_PQ", eng.SW_PIT_PQ, "pq", "start_date", "slow_fallback"),
    ("FUND_HOLD_PQ", SIM_DIR / "data/a_fund_holdings_pit_2015_2026.parquet", "pq", "pit_avail_date", "slow_fallback"),
    ("IDX5_CACHE_ORIG", eng.IDX5_CACHE, "idx_orig", "", "core"),
    ("ZSXQ_IND_PQ", SIM_DIR / "backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204/_cache/zsxq_industry_ts_pit.parquet", "pq", "dt", "slow_fallback"),
    ("EV_L47", SIM_DIR / "backtests_astock2/l47_zsxq_theme_upgrade_20261207/zsxq_pit_theme_events.parquet", "pq", "activation_date", "core"),
    ("EV_DATA", SIM_DIR / "data/zsxq_pit_theme_events.parquet", "pq", "activation_date", "core"),
    ("REG_TOX_PQ", SIM_DIR / "data/pit_reg_tox_notices_5y_complete.parquet", "pq", "pub_datetime_cst", "slow_fallback"),
    ("FLASH_DELTA_PQ", SIM_DIR / "backtests_astock/v3_long_term_strategy/_live_cache/flash_news_delta.parquet", "pq", "pub_datetime_cst", "core"),
    ("HEAT_PIT_PQ", SIM_DIR / "data/pit_flash_ir_industry_heat_2021_2026.parquet", "pq", "trade_date", "slow_fallback"),
    ("FLASH_DB", SIM_DIR / "data/flash_news_5y_pit.db", "sqlite_flash", "", "slow_fallback"),
    ("KPL_5Y", SIM_DIR / "data/kpl_plates_5y_2021_2026_complete.jsonl", "jsonl", "date", "slow_fallback"),
    ("PB_PQ", SIM_DIR / "data/v3_deps/policy_bottom_daily_pit_2016_2026.parquet", "pq", "date", "slow_fallback"),
]


def _last_jsonl_date(fp: Path, key: str) -> str:
    last = ""
    with open(fp, "r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                last = ln
    return str(json.loads(last).get(key, ""))[:10] if last else ""


def check_upstream_health(cal: list[str]) -> list[dict[str, Any]]:
    latest_dt = cal[-1]
    cut_2d = cal[max(0, len(cal) - 3)]
    out: list[dict[str, Any]] = []
    for name, path, kind, col, cat in DATA_SPECS:
        rec: dict[str, Any] = {"name": name, "category": cat, "path": str(path), "max_date": "", "status": "RED", "note": ""}
        try:
            if not path.exists():
                rec["note"] = "文件缺失"
                out.append(rec)
                continue
            if kind == "pq":
                mx = pd.read_parquet(path, columns=[col])[col].max()
                rec["max_date"] = str(mx)[:10] if pd.notna(mx) else ""
            elif kind == "sqlite_notices":
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    mx = con.execute("SELECT MAX(pub_datetime_cst) FROM notices").fetchone()[0]
                finally:
                    con.close()
                rec["max_date"] = str(mx or "")[:10]
            elif kind == "sqlite_flash":
                con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
                try:
                    mx = con.execute("SELECT MAX(pub_datetime_cst) FROM flash_news").fetchone()[0]
                finally:
                    con.close()
                rec["max_date"] = str(mx or "")[:10]
            elif kind == "zdjk":
                fs = sorted(p.stem for p in path.glob("*.json") if len(p.stem) == 8 and p.stem.isdigit())
                rec["max_date"] = f"{fs[-1][:4]}-{fs[-1][4:6]}-{fs[-1][6:8]}" if fs else ""
                rec["note"] = f"{len(fs)} files"
            elif kind == "idx4":
                raw = json.loads(path.read_text(encoding="utf-8"))
                mins = [max(raw.get(s, {"": 0}).keys()) for s in ("sh000002", "sz399107", "sz399102", "sh000688")]
                rec["max_date"] = min(mins) if mins else ""
                rec["note"] = "4指数齐备(含399102/000688)" if all(s in raw for s in ("sz399102", "sh000688")) else "缺双创指数"
            elif kind == "idx_orig":
                raw = json.loads(path.read_text(encoding="utf-8"))
                miss = [s for s in ("sz399102", "sh000688") if s not in raw]
                rec["max_date"] = max(raw.get("sh000002", {"": 0}).keys())
                if miss:
                    rec["status"] = "RED"
                    rec["note"] = f"缺官方指数 {','.join(miss)} (Wave4B已拦截)"
                    out.append(rec)
                    continue
            elif kind == "json_upd":
                d = json.loads(path.read_text(encoding="utf-8"))
                rec["max_date"] = str(d.get(col, ""))[:10]
                rec["note"] = f"rows={len(d.get('rows', []))}"
            elif kind == "json_dt":
                d = json.loads(path.read_text(encoding="utf-8"))
                rec["max_date"] = str(d.get(col, ""))[:10]
            elif kind == "jsonl":
                rec["max_date"] = _last_jsonl_date(path, col)
            elif kind == "mtime":
                rec["max_date"] = datetime.datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d")

            md = rec["max_date"]
            if cat == "slow_fallback":
                rec["status"] = "AMBER"
                rec["note"] = rec["note"] or "低频/季报源，已配增量兜底"
            elif not md:
                rec["status"] = "RED"
                rec["note"] = "空日期"
            elif md >= cal[-2]:
                rec["status"] = "GREEN"
            elif md >= cut_2d and cat == "core":
                rec["status"] = "AMBER"
                rec["note"] = rec["note"] or f"滞后于最新收盘 {latest_dt}"
            else:
                rec["status"] = "RED"
                rec["note"] = rec["note"] or f"停更/滞后(max={md} vs {latest_dt})"
        except Exception as exc:
            rec["status"] = "RED"
            rec["note"] = f"异常: {exc}"
        out.append(rec)
    return out


def _check_premarket_caches(cal: list[str]) -> list[dict[str, Any]]:
    latest_dt = cal[-1]
    specs = [
        ("cache_1to2", SIM_DIR / "data/1to2_premarket_cache.json", "d1_date", "active"),
        ("cache_2to3", SIM_DIR / "data/2to3_premarket_cache.json", "sig_date", "active"),
        ("cache_3to4", SIM_DIR / "data/3to4_premarket_cache.json", "d3_date", "active"),
        ("cache_4to5", SIM_DIR / "data/4to5_premarket_cache.json", "sig_date", "active"),
        ("cache_high_dragon", SIM_DIR / "data/high_dragon_premarket_cache.json", "as_of_d1", "active"),
        ("cache_20cm_deepopen", SIM_DIR / "data/20cm_deepopen_premarket_cache.json", "sig_date", "active"),
        ("cache_pry_retired", SIM_DIR / "data/pry_premarket_cache.json", "sig_date", "retired"),
    ]
    res = []
    for nm, fp, key, role in specs:
        if not fp.exists():
            res.append({"name": nm, "max_date": "", "status": "AMBER" if role == "retired" else "RED", "note": "缺失"})
            continue
        obj = json.loads(fp.read_text(encoding="utf-8"))
        dt = str(obj.get(key) or obj.get("data_as_of_date") or "")[:10]
        if role == "retired":
            res.append({"name": nm, "max_date": dt, "status": "AMBER", "note": "已退役(fast_26q4已摘除)"})
        else:
            st = "GREEN" if dt >= cal[-2] else "RED"
            res.append({"name": nm, "max_date": dt, "status": st, "note": "" if st == "GREEN" else f"过期(<{cal[-2]})"})
    return res


def build_morning_report(
    buy_date: str | None = None,
    sig_date: str | None = None,
    live: bool = False,
    premarket: bool = False,
    out_path: Path = OUT_LATEST,
) -> dict[str, Any]:
    t0 = time.time()
    cal = eng.get_sfc_calendar()
    sd, bd, _ = abn12._resolve_dates(buy_date, sig_date)

    health_sources = check_upstream_health(cal)
    health_caches = _check_premarket_caches(cal)
    ice = eng.compute_mkt_ice_3d_max(sd)
    amt = eng.compute_mkt_amt_t1(sd)
    sw2 = eng.compute_sw2_max_streak(sd)
    zdjk = eng.load_zdjk_pit(sd, bd)
    reg = eng.load_reg_pit(sd)
    reg_letters = sorted([c for c, v in reg.items() if v.get("reg_letter_10d", 0) > 0])
    abn12_res = abn12.scan_abn12(buy_date=bd if not sig_date else None, sig_date=sd if sig_date else None, live=live, premarket=premarket)
    tgb = eng.load_tgb_mainline_card()

    tgb_ge2 = [x for x in tgb["by_code"].values() if int(x.get("n_kol", 0)) >= 2]
    tgb_ge2.sort(key=lambda x: (-int(x.get("n_kol", 0)), -float(x.get("amt_yi", 0.0))))
    tgb_risks = [x for x in tgb["by_code"].values() if x.get("risk_alert")]

    red_items = [x for x in health_sources + health_caches if x["status"] == "RED"]
    payload = {
        "schema": "s44_morning_pipeline_v1",
        "generated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "latest_sfc_date": cal[-1],
        "sig_date": sd,
        "buy_date": bd,
        "elapsed_sec": 0.0,
        "health": {
            "green_cnt": sum(1 for x in health_sources + health_caches if x["status"] == "GREEN"),
            "amber_cnt": sum(1 for x in health_sources + health_caches if x["status"] == "AMBER"),
            "red_cnt": len(red_items),
            "red_alerts": red_items,
            "sources": health_sources,
            "premarket_caches": health_caches,
        },
        "macro_switches": {
            "mkt_ice_3d_max": ice["mkt_ice_3d_max"],
            "mkt_ice_streak": ice["mkt_ice_streak"],
            "veto_l4_ice3": ice["veto_l4_ice3"],
            "mkt_amt_yi": amt["mkt_amt_yi"],
            "mkt_amt_t": amt["mkt_amt_t"],
            "veto_5ban_amt_ge22t": amt["veto_5ban_amt_ge22t"],
            "blocked_sw2_ge4": sw2["blocked_sw2_ge4"],
            "blocked_sw2_leaders": sw2["blocked_sw2_leaders"],
            "zdjk_active": list(zdjk.values()),
            "reg_letter_10d_codes": reg_letters,
        },
        "s_abn12_sub_account": abn12_res,
        "tgb_mainline_summary": {
            "target_buy_d": tgb["target_buy_d"],
            "news_date": tgb["news_date"],
            "date_aligned_to_buy": (tgb["target_buy_d"] == bd),
            "top_themes": tgb["top_themes"],
            "news_summary": tgb.get("news_summary", ""),
            "core4_ge2_resonance": tgb_ge2,
            "risk_alerts": tgb_risks,
        },
    }
    payload["elapsed_sec"] = round(time.time() - t0, 3)
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)
    return payload


def format_pipeline_report(p: dict[str, Any]) -> str:
    h, m, ab, tg = p["health"], p["macro_switches"], p["s_abn12_sub_account"], p["tgb_mainline_summary"]
    lines = [
        f"=== S4.4 早盘总调度与健康自检 (sig={p['sig_date']} -> buy={p['buy_date']} | SFC最新={p['latest_sfc_date']} | 耗时={p['elapsed_sec']}s) ===",
        f"\n[1] 上游数据源健康灯: GREEN={h['green_cnt']} | AMBER={h['amber_cnt']} | RED={h['red_cnt']}",
    ]
    for r in h["red_alerts"]:
        lines.append(f"  [RED] {r['name']} (max={r['max_date'] or 'N/A'}) -> {r['note']}")
    for c in h["premarket_caches"]:
        if c["status"] != "GREEN":
            lines.append(f"  [{c['status']}] {c['name']} (max={c['max_date']}) -> {c['note']}")

    sw2_str = ", ".join(f"{k}({v}B:{'/'.join(m['blocked_sw2_leaders'].get(k, []))})" for k, v in m["blocked_sw2_ge4"].items()) or "无"
    zd_str = ", ".join(f"{z['code6']}{z['name']}({z['start_date']}..{z['end_date']})" for z in m["zdjk_active"]) or "无"
    lines.extend([
        "\n[2] S4.4 全市场宏观开关面板:",
        f"  * 连冰3日最大: {m['mkt_ice_3d_max']} (连冰={m['mkt_ice_streak']}) | VetoL4_Ice>=3: {'ON(停L4)' if m['veto_l4_ice3'] else 'OFF(放行L4)'}",
        f"  * T-1沪深总成交: {m['mkt_amt_yi']:.1f}亿 ({m['mkt_amt_t']:.4f}T) | s_5ban<2.2T护栏: {'VETO(>=2.2T停五板)' if m['veto_5ban_amt_ge22t'] else 'ON(<2.2T放行)'}",
        f"  * 申万二级>=4板虹吸受阻行业 (仅拦L1+L4): {sw2_str}",
        f"  * 重点监控红灯(A1, start<=buy<=end): {zd_str}",
        f"  * 近10日发函禁买(A2): {len(m['reg_letter_10d_codes'])}只 {m['reg_letter_10d_codes']}",
        "",
        abn12.format_cli(ab),
        f"\n[4] 淘股吧核心4人 x astock2 主线融合摘要 (card_buy={tg['target_buy_d']} | news={tg['news_date']} | 日期对齐={tg['date_aligned_to_buy']}):",
        f"  * 主线前5: {' / '.join(tg['top_themes']) or '空'}",
        f"  * >=2人共振({len(tg['core4_ge2_resonance'])}只): " + (" | ".join(
            f"{x['c6']}{x['name']}({x['n_kol']}人:{','.join(x['kols'])})" for x in tg["core4_ge2_resonance"][:8]
        ) or "无"),
        f"  * 主线避雷({len(tg['risk_alerts'])}只): " + (" | ".join(
            f"{x['c6']}{x['name']}[{x['risk_alert'][:16]}]" for x in tg["risk_alerts"][:6]
        ) or "无"),
    ])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="S4.4 09:25 morning pipeline & health check")
    ap.add_argument("--date", type=str, default="", help="Target buy_date YYYY-MM-DD (default: today)")
    ap.add_argument("--sig-date", type=str, default="", help="Explicit T-1 close sig_date YYYY-MM-DD")
    ap.add_argument("--live", action="store_true", help="Fetch live open prices via astock_data_layer")
    ap.add_argument("--premarket", action="store_true", help="Premarket mode (skip replay EOD open)")
    ap.add_argument("--json", action="store_true", help="Print full JSON")
    ap.add_argument("--out", type=str, default="", help="Custom output JSON path")
    args = ap.parse_args()
    out_p = Path(args.out) if args.out else OUT_LATEST
    payload = build_morning_report(
        buy_date=args.date or None,
        sig_date=args.sig_date or None,
        live=args.live,
        premarket=args.premarket,
        out_path=out_p,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2) if args.json else format_pipeline_report(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
