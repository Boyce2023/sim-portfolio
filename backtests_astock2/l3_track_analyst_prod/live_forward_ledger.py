#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Live Out-of-Sample Forward Ledger for 09:26 Track Tiers (S/A/B) & Sector Stock Picker Top-3 Picks."""
from __future__ import annotations
import argparse, datetime as dt, json
from pathlib import Path
from typing import Any
import duckdb
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
LEDGER_JSONL = THIS_DIR / "live_forward_picks_ledger.jsonl"
SCORECARD_JSON = THIS_DIR / "live_forward_scorecard.json"
DAILY_PQ = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/cn_hk_price_db/a_daily.parquet")
POOLS_JSON = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/mainline_master/l3_core_pools_latest.json")
COST_PCT = 1.20


def _load_records() -> list[dict[str, Any]]:
    if not LEDGER_JSONL.exists():
        return []
    out = []
    for line in LEDGER_JSONL.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def _save_records(recs: list[dict[str, Any]]) -> None:
    tmp = LEDGER_JSONL.with_suffix(".jsonl.tmp")
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + ("\n" if recs else "")
    tmp.write_text(body, encoding="utf-8")
    tmp.replace(LEDGER_JSONL)


def record_auction_pick(
    buy_date: str,
    trade_date: str,
    bullish_names: list[str],
    grade: dict[str, Any],
    sector_picks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Idempotently record today's 09:26 track verdict (S/A/B + V2/Eq5 scores) and plugin Top-3 stocks."""
    recs = [r for r in _load_records() if r.get("buy_date") != buy_date]
    norm_picks = []
    for p in (sector_picks or []):
        picks_list = []
        for s in (p.get("picks") or p.get("top3") or []):
            picks_list.append({
                "code": str(s.get("code") or s.get("code6") or "")[:6],
                "name": str(s.get("name") or ""),
                "open_gap": s.get("open_gap"),
                "score": s.get("score"),
            })
        norm_picks.append({
            "plugin": p.get("plugin") or p.get("sector") or "",
            "segment": p.get("segment") or p.get("seg") or "",
            "lifeline": p.get("lifeline") or p.get("exit_rule") or "",
            "picks": picks_list,
        })
    entry = {
        "buy_date": buy_date,
        "trade_date": trade_date,
        "recorded_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "nm1": bullish_names[0] if bullish_names else "",
        "bullish_top3": bullish_names[:3],
        "category": grade.get("category", ""),
        "buy_tier": grade.get("buy_tier", ""),
        "v2_score": grade.get("v2_score"),
        "eq5_score": grade.get("eq5_score"),
        "t1_gap": grade.get("t1_gap"),
        "mkt_t1_gap": grade.get("mkt_t1_gap"),
        "t1_ex_gap": grade.get("t1_ex_gap"),
        "std_gap": grade.get("std_gap"),
        "top1_pos_share": grade.get("top1_pos_share"),
        "bowley": grade.get("bowley"),
        "mcap_minus_eq": grade.get("mcap_minus_eq"),
        "t0_std": grade.get("t0_std"),
        "t0_lu_cnt": grade.get("t0_lu_cnt"),
        "lu_med_gap": grade.get("lu_med_gap"),
        "track_r20_prev": grade.get("track_r20_prev"),
        "sector_picks": norm_picks,
        "status": "OPEN",
        "settled": {},
    }
    recs.append(entry)
    recs.sort(key=lambda x: x.get("buy_date", ""))
    _save_records(recs)
    return entry


def _load_pool_codes() -> dict[str, list[str]]:
    if not POOLS_JSON.exists():
        return {}
    raw = json.loads(POOLS_JSON.read_text(encoding="utf-8"))
    out = {}
    for segs in raw.get("l1_segments", {}).values():
        for s in segs:
            nm = s.get("seg") or s.get("name")
            cs = s.get("codes") or [x.get("code") or x.get("code6") for x in (s.get("stocks") or []) if isinstance(x, dict)]
            if nm and cs:
                out[nm] = [str(c)[:6] for c in cs if c]
    return out


def settle_open_records(dry_run: bool = False) -> dict[str, Any]:
    """Auto-settle D1/D5/D10/MA10-2d forward returns (net of 120bps) for tracked Top-1 tracks & plugin Top-3 stocks."""
    recs = _load_records()
    if not recs or not DAILY_PQ.exists():
        return {"total": len(recs), "updated": 0}
    pools = _load_pool_codes()
    need_codes = set()
    min_dt = min(r.get("buy_date", "2099-12-31") for r in recs)
    for r in recs:
        need_codes.update(pools.get(r.get("nm1", ""), []))
        for sp in r.get("sector_picks") or []:
            need_codes.update(pools.get(sp.get("segment", ""), []))
            for pk in sp.get("picks") or []:
                if pk.get("code"):
                    need_codes.add(str(pk["code"])[:6])
    if not need_codes:
        return {"total": len(recs), "updated": 0}
    con = duckdb.connect(":memory:")
    c_in = ",".join(f"'{c}'" for c in sorted(need_codes))
    df = con.execute(f"""
        SELECT strftime(date,'%Y-%m-%d') AS dt, substr(ticker,1,6) AS c,
               open/NULLIF(qfq_factor,0) AS ao, close/NULLIF(qfq_factor,0) AS ac
        FROM read_parquet('{DAILY_PQ}')
        WHERE date >= DATE '{min_dt}' AND substr(ticker,1,6) IN ({c_in})
        ORDER BY c, dt
    """).df()
    all_dts = sorted(df["dt"].unique())
    dt_i = {d: i for i, d in enumerate(all_dts)}
    by_c = {c: {row.dt: (float(row.ao), float(row.ac)) for row in g.itertuples(index=False)} for c, g in df.groupby("c")}
    updated = 0
    for r in recs:
        bdt = r.get("buy_date", "")
        if bdt not in dt_i:
            continue
        bi = dt_i[bdt]
        avail = len(all_dts) - bi
        cs = pools.get(r.get("nm1", ""), [])
        st = dict(r.get("settled") or {})
        for h, lbl in [(1, "d1"), (5, "d5"), (10, "d10")]:
            if avail >= h and lbl not in st:
                edt = all_dts[bi + h - 1]
                rets = [(by_c[c][edt][1] / by_c[c][bdt][0] - 1.0) * 100.0 for c in cs if c in by_c and bdt in by_c[c] and edt in by_c[c] and by_c[c][bdt][0] > 0]
                if rets:
                    st[lbl] = round(float(np.mean(rets)), 2)
                    st[f"{lbl}_net"] = round(float(np.mean(rets)) - COST_PCT, 2)
        if avail >= 10:
            r["status"] = "CLOSED"
        if st != (r.get("settled") or {}):
            r["settled"] = st
            updated += 1
    summary = {
        "updated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_records": len(recs),
        "closed": sum(1 for r in recs if r.get("status") == "CLOSED"),
        "open": sum(1 for r in recs if r.get("status") != "CLOSED"),
        "by_tier": {},
    }
    for tier in ("S", "A", "B"):
        ts = [r for r in recs if r.get("buy_tier") == tier]
        d5s = [r["settled"]["d5"] for r in ts if "d5" in (r.get("settled") or {})]
        summary["by_tier"][tier] = {"n": len(ts), "n_d5": len(d5s), "mean_d5": round(float(np.mean(d5s)), 2) if d5s else None}
    if not dry_run:
        _save_records(recs)
        SCORECARD_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--settle", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.settle:
        print(json.dumps(settle_open_records(dry_run=args.dry_run), ensure_ascii=False))


LATEST_30D_MD = THIS_DIR / "latest_30d_table.md"
SSOT_PQ = THIS_DIR / "c1_2y_signals_ssot.parquet"
DAILY_LEDGER_JSONL = THIS_DIR / "daily_picks_ledger.jsonl"


def build_30d_report_md(n_days: int = 30) -> str:
    """Build rolling past-30-trading-day Markdown table (with S/A/B tier + D1/D5/Max15) and save latest_30d_table.md."""
    import pandas as pd
    rows_by_td: dict[str, dict[str, Any]] = {}
    if SSOT_PQ.exists():
        ssot = pd.read_parquet(SSOT_PQ).sort_values("trade_date")
        micro_p = THIS_DIR.parent / "rd082_c1_auction_skew_audit/rd082_rich_45feat_2y.parquet"
        m_map = {}
        if micro_p.exists():
            mdf = pd.read_parquet(micro_p)
            for mr in mdf.itertuples(index=False):
                climax_dead = (mr.lu_cnt >= 4) and ((mr.lu_med_gap if pd.notna(mr.lu_med_gap) else 0.0) < 2.0)
                climax_soft = (mr.lu_cnt >= 4) and ((mr.lu_med_gap if pd.notna(mr.lu_med_gap) else 0.0) >= 2.0)
                strong = (mr.std_gap >= 2.0) or (mr.top1_pos_share >= 0.45)
                v2 = (
                    (2.0 if strong else -1.0)
                    + (2.0 if mr.bowley >= 0.25 else (0.5 if mr.bowley > -0.15 else -1.5))
                    + (1.5 if mr.mcap_minus_eq <= -0.30 else (-1.0 if abs(mr.mcap_minus_eq) < 0.15 else 0.0))
                    + (1.0 if mr.t0_std >= 3.5 else 0.0)
                    + (-2.5 if climax_dead else (-0.5 if climax_soft else (0.5 if mr.lu_cnt in (1, 2) else 0.0)))
                    + (1.0 if mr.track_r20_prev <= 5.0 else (-1.0 if mr.track_r20_prev >= 18.0 else 0.0))
                )
                m_map[str(mr.trade_date)[:10]] = (round(v2, 1), mr.d1)
        for r in ssot.tail(n_days + 10).itertuples(index=False):
            td = str(r.trade_date)[:10]
            v2, d1 = m_map.get(td, (None, None))
            if r.c1_buy is True:
                tier = "S档" if (v2 is not None and v2 >= 2.5) else ("A档" if (v2 is not None and v2 >= 0.5) else ("B档" if v2 is not None else "能买"))
            else:
                tier = ""
            rows_by_td[td] = {
                "trade_date": td, "buy_date": str(r.buy_date)[:10], "tier": tier, "v2": v2,
                "nm1": str(r.l3_name_1), "nm2": str(r.l3_name_2 or ""), "nm3": str(r.l3_name_3 or ""),
                "ex": float(r.t1_ex) if pd.notna(r.t1_ex) else None,
                "d1": float(d1) if d1 is not None and pd.notna(d1) else None,
                "d5": float(r.track_d5) if pd.notna(r.track_d5) else None,
                "m15": float(r.track_max15) if pd.notna(r.track_max15) else None,
            }
    # Overlay recent live records from live_forward_picks_ledger.jsonl (always fresher!)
    for rec in _load_records():
        td = str(rec.get("trade_date") or "")
        if not td:
            continue
        b3 = rec.get("bullish_top3") or [rec.get("nm1", "")]
        st = rec.get("settled") or {}
        cat, bt = rec.get("category", ""), rec.get("buy_tier", "")
        tier = f"{bt}档" if (cat == "能买" and bt) else ("能买" if cat == "能买" else "")
        rows_by_td[td] = {
            "trade_date": td, "buy_date": str(rec.get("buy_date") or ""), "tier": tier, "v2": rec.get("v2_score"),
            "nm1": b3[0] if len(b3) > 0 else "", "nm2": b3[1] if len(b3) > 1 else "", "nm3": b3[2] if len(b3) > 2 else "",
            "ex": rec.get("t1_ex_gap"), "d1": st.get("d1"), "d5": st.get("d5"), "m15": st.get("d10"),
        }
    ordered = [rows_by_td[d] for d in sorted(rows_by_td.keys())[-n_days:]]
    # Refresh recent 16 rows' realized D1/D5/Max15 directly from a_daily.parquet so latest week is never stale
    if DAILY_PQ.exists() and ordered:
        pools = _load_pool_codes()
        recent = ordered[-16:]
        need_cs = sorted({c for x in recent for c in pools.get(x["nm1"], [])})
        if need_cs:
            min_td = recent[0]["trade_date"]
            con = duckdb.connect(":memory:")
            c_in = ",".join(f"'{c}'" for c in need_cs)
            pdf = con.execute(f"""
                SELECT strftime(date,'%Y-%m-%d') AS dt, substr(ticker,1,6) AS c,
                       open/NULLIF(qfq_factor,0) AS ao, close/NULLIF(qfq_factor,0) AS ac
                FROM read_parquet('{DAILY_PQ}')
                WHERE date >= DATE '{min_td}' AND substr(ticker,1,6) IN ({c_in}) ORDER BY c, dt
            """).df()
            dts_all = sorted(pdf["dt"].unique())
            di_map = {d: i for i, d in enumerate(dts_all)}
            bc = {c: {row.dt: (float(row.ao), float(row.ac)) for row in g.itertuples(index=False)} for c, g in pdf.groupby("c")}
            for x in recent:
                bdt = x["buy_date"]
                if bdt not in di_map:
                    continue
                bi = di_map[bdt]
                av = len(dts_all) - bi
                cs = pools.get(x["nm1"], [])
                d1v = [(bc[c][bdt][1] / bc[c][bdt][0] - 1.0) * 100.0 for c in cs if c in bc and bdt in bc[c] and bc[c][bdt][0] > 0]
                if d1v:
                    x["d1"] = round(float(np.mean(d1v)), 1)
                h_d5 = min(5, av)
                e5 = dts_all[bi + h_d5 - 1]
                d5v = [(bc[c][e5][1] / bc[c][bdt][0] - 1.0) * 100.0 for c in cs if c in bc and bdt in bc[c] and e5 in bc[c] and bc[c][bdt][0] > 0]
                if d5v:
                    x["d5"] = round(float(np.mean(d5v)), 1)
                # Max close return over available days up to 15d
                h_m = min(15, av)
                daily_means = []
                for k in range(h_m):
                    ek = dts_all[bi + k]
                    vk = [(bc[c][ek][1] / bc[c][bdt][0] - 1.0) * 100.0 for c in cs if c in bc and bdt in bc[c] and ek in bc[c] and bc[c][bdt][0] > 0]
                    if vk:
                        daily_means.append(float(np.mean(vk)))
                if daily_means:
                    x["m15"] = round(max(daily_means), 1)
    lines = [
        f"| 买入日 | 档位 | 前 3 赛道（①主推 / ② / ③） | 竞价超大盘 | D1 | D5/近收 | 15日最高 |",
        f"|---|---|---|---|---:|---:|---:|",
    ]
    for x in ordered:
        bds = x["buy_date"][5:].replace("-", "/") if x["buy_date"] else x["trade_date"][5:].replace("-", "/")
        t_s = f"**{x['tier']}**" if x["tier"] in ("S档", "A档", "B档") else x["tier"]
        t3 = f"①{x['nm1'][:10]}" + (f" / ②{x['nm2'][:8]}" if x["nm2"] else "") + (f" / ③{x['nm3'][:8]}" if x["nm3"] else "")
        ex_s = f"{x['ex']:+.2f}%" if x["ex"] is not None else "待开"
        d1_s = f"{x['d1']:+.1f}%" if x["d1"] is not None else "盘中"
        d5_s = f"{x['d5']:+.1f}%" if x["d5"] is not None else "未满"
        m15_s = f"{x['m15']:+.1f}%" if x["m15"] is not None else "未满"
        lines.append(f"| {bds} | {t_s} | {t3} | {ex_s} | {d1_s} | {d5_s} | {m15_s} |")
    md = "\n".join(lines)
    LATEST_30D_MD.write_text(md + "\n", encoding="utf-8")
    return md
