#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""daily_theme_top5_scanner.py — 全市场 5,200+ 股实时题材与申万二级聚合扫盘引擎。

主源: 中金 QMT 共享桥 `full_market_{slot}_{YYYYMMDD}.json` (支持 Windows 尾部空格容错)
兜底: `astock_data_layer._fallback_full_market_tencent()` (qt.gtimg.cn 5,200+ 股)
禁令: 严禁 import yfinance (D12); 严禁触碰 mainline_reflexivity_pit.parquet 的 fwd_* 列。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QMT_BRIDGE_DIR = SIM / "qmt" / "qmt_bridge"
DATA_DIR = SIM / "data"
SCRIPTS_DIR = SIM / "scripts"
L41_DIR = SIM / "backtests_astock" / "v3_long_term_strategy"
TD_DIR = SIM / "backtests_astock2" / "v4_wave0_data_builders"

for _p in (str(SCRIPTS_DIR), str(L41_DIR), str(TD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import l41_theme_taxonomy as lt  # noqa: E402
import w0_3_theme_dictionary as td  # noqa: E402

TABLE1_PQ = DATA_DIR / "feature_store" / "stock_flow_chip_pit.parquet"
TABLE2_PQ = DATA_DIR / "feature_store" / "mainline_reflexivity_pit.parquet"
META_JSON = DATA_DIR / "feature_store" / "feature_store_meta.json"
SW_PIT_PQ = DATA_DIR / "v3_deps" / "sw_2021_pit_clean.parquet"
CB_PIT_PQ = DATA_DIR / "a_concept_business_pit.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
ZSXQ_DIR = L41_DIR / "_live_cache" / "zsxq_daily_md"
THS_LU_DIR = DATA_DIR / "ths_limit_up_daily"


def _norm_dates(raw_date: str) -> tuple[str, str]:
    s = str(raw_date or "").strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"Invalid --date format: {raw_date!r}, expected YYYYMMDD")
    return s, f"{s[:4]}-{s[4:6]}-{s[6:8]}"


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        v = float(val)
        return v if v == v else default
    except (TypeError, ValueError):
        return default


def _is_st_name(name: str) -> bool:
    u = str(name or "").strip().upper()
    return u.startswith(("ST", "*ST", "S*ST")) or "ST" in u[:4]


def _near_zt_threshold(code6: str, is_st: bool) -> float:
    if is_st:
        return 4.7
    if code6.startswith(("4", "8", "92")):
        return 29.0
    if code6.startswith(("30", "68")):
        return 19.5
    return 9.6


def _parse_qmt_payload(path: Path) -> dict[str, Any]:
    """使用 json.JSONDecoder().raw_decode() 解析 QMT JSON，容忍 Windows 尾部空格填充。"""
    text = path.read_bytes().decode("utf-8", errors="ignore")
    obj, _ = json.JSONDecoder().raw_decode(text.lstrip("\ufeff \t\r\n\x00"))
    if not isinstance(obj, dict):
        raise ValueError(f"QMT payload root is not dict: {path}")
    return obj


def _extract_qmt_records(
    payload: dict[str, Any],
    slot: str,
    meta_names: dict[str, tuple[str, bool]],
) -> list[dict[str, Any]]:
    vol_unit = str(payload.get("vol_unit") or "shares")
    mult = 100.0 if vol_unit == "lots_100" else 1.0
    stocks_dict = payload.get("stocks") or {}
    out: list[dict[str, Any]] = []
    for raw_key, item in stocks_dict.items():
        if not isinstance(item, dict):
            continue
        c6 = str(raw_key).split(".")[0].strip().zfill(6)
        m_name, m_st = meta_names.get(c6, ("", False))
        name = str(item.get("name") or m_name or c6)
        is_st = m_st or _is_st_name(name)
        open_px = _safe_float(item.get("open"))
        last_px = _safe_float(item.get("lastPrice"))
        last_close = _safe_float(item.get("lastClose"))
        ref_px = (open_px if open_px > 0 else last_px) if slot == "0925" else (last_px if last_px > 0 else open_px)
        if ref_px <= 0 or last_close <= 0:
            continue
        pct = round((ref_px / last_close - 1.0) * 100.0, 4)
        amt_yi = _safe_float(item.get("amount")) / 1e8
        bid1_px = _safe_float(item.get("bid1_px"))
        bid1_vol = _safe_float(item.get("bid1_vol"))
        ask1_vol = _safe_float(item.get("ask1_vol"))
        thresh = _near_zt_threshold(c6, is_st)
        near_zt = (pct >= thresh) or (ask1_vol == 0.0 and bid1_vol > 0.0 and pct >= 9.5)
        seal_bid_yi = (bid1_px * bid1_vol * mult / 1e8) if (near_zt and bid1_px > 0 and bid1_vol > 0) else 0.0
        out.append({
            "code6": c6, "name": name, "is_st": is_st,
            "pct": pct, "amt_yi": amt_yi,
            "is_zt": near_zt and pct < 95.0,
            "seal_bid_yi": seal_bid_yi,
        })
    return out


def load_market_quotes(
    slot: str,
    ymd: str,
    qmt_file: str | None,
    meta_names: dict[str, tuple[str, bool]],
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """加载全市场行情: 优先 QMT 共享桥, 缺失或 count<4000 自动切腾讯 5,200 兜底。"""
    if qmt_file:
        qpath = Path(qmt_file)
        if not qpath.exists():
            raise FileNotFoundError(f"--qmt-file not found: {qpath}")
        payload = _parse_qmt_payload(qpath)
        records = _extract_qmt_records(payload, slot, meta_names)
        info = {"qmt_file": str(qpath), "qmt_count": int(payload.get("count", len(records))),
                "vol_unit": payload.get("vol_unit"), "captured_at": payload.get("captured_at")}
        return "qmt_full_tick", records, info

    default_qmt = QMT_BRIDGE_DIR / f"full_market_{slot}_{ymd}.json"
    if default_qmt.exists():
        try:
            payload = _parse_qmt_payload(default_qmt)
            raw_count = int(payload.get("count") or len(payload.get("stocks") or {}))
            if raw_count >= 4000:
                records = _extract_qmt_records(payload, slot, meta_names)
                if len(records) >= 4000:
                    info = {"qmt_file": str(default_qmt), "qmt_count": raw_count,
                            "vol_unit": payload.get("vol_unit"), "captured_at": payload.get("captured_at")}
                    return "qmt_full_tick", records, info
        except Exception as exc:
            print(f"[scanner] QMT parse failed ({exc}), switching to tencent fallback", file=sys.stderr)

    import astock_data_layer as adl
    tc_rows = adl._fallback_full_market_tencent()
    records = []
    for r in tc_rows:
        c6 = str(r.get("code") or "").zfill(6)
        m_name, m_st = meta_names.get(c6, ("", False))
        name = str(r.get("name") or m_name or c6)
        is_st = m_st or _is_st_name(name)
        prev_close = _safe_float(r.get("prev_close"))
        open_px = _safe_float(r.get("open"))
        last_px = _safe_float(r.get("price"))
        ref_px = (open_px if open_px > 0 else last_px) if slot == "0925" else (last_px if last_px > 0 else open_px)
        if ref_px <= 0 or prev_close <= 0:
            continue
        pct = round((ref_px / prev_close - 1.0) * 100.0, 4)
        thresh = _near_zt_threshold(c6, is_st)
        records.append({
            "code6": c6, "name": name, "is_st": is_st,
            "pct": pct, "amt_yi": _safe_float(r.get("turnover")),
            "is_zt": (pct >= thresh) and (pct < 95.0),
            "seal_bid_yi": 0.0,
        })
    return "tencent_5200_fallback", records, {"qmt_file": str(default_qmt), "qmt_present": default_qmt.exists()}


def load_metadata_maps(iso_date: str) -> tuple[dict[str, tuple[str, bool]], dict[str, str], dict[str, set[str]], dict[str, str]]:
    """构建 code6 -> (name, is_st), sw2, sub_themes 映射。"""
    meta_names: dict[str, tuple[str, bool]] = {}
    t1_date = None
    if META_JSON.exists():
        try:
            meta_obj = json.loads(META_JSON.read_text(encoding="utf-8"))
            d1 = str(meta_obj.get("data_as_of_date") or "")[:10]
            if d1 and d1 <= iso_date:
                t1_date = d1
        except Exception:
            pass
    if TABLE1_PQ.exists():
        if not t1_date:
            d_tbl = pq.read_table(TABLE1_PQ, columns=["date"]).to_pandas()
            valid_ds = [d for d in d_tbl["date"].astype(str).unique() if d <= iso_date]
            t1_date = max(valid_ds) if valid_ds else None
        if t1_date:
            t1 = pq.read_table(
                TABLE1_PQ, columns=["code6", "name", "is_st"],
                filters=[("date", "==", t1_date)],
            ).to_pandas()
            for r in t1.itertuples(index=False):
                meta_names[str(r.code6).zfill(6)] = (str(r.name or ""), bool(r.is_st))

    sw = pd.read_parquet(SW_PIT_PQ)
    sw = sw[sw["start_date"].astype(str).str[:10] <= iso_date]
    sw21 = sw[sw["is_sw2021"]].sort_values(["code", "start_date"]).drop_duplicates("code", keep="last")
    code_to_sw2: dict[str, str] = {}
    code_to_subs: dict[str, set[str]] = defaultdict(set)
    for r in sw21.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        if pd.notna(r.sw2):
            code_to_sw2[c6] = str(r.sw2)
        for tid in lt.SW3_TO_SUB.get(str(r.sw3 or ""), []):
            code_to_subs[c6].add(tid)

    if CB_PIT_PQ.exists():
        cb = pd.read_parquet(
            CB_PIT_PQ,
            columns=["record_type", "pit_avail_date", "report_date", "code", "item_name", "revenue_pct"],
        )
        cb = cb[cb["pit_avail_date"].astype(str).str[:10] <= iso_date]
        mainop_rx = {tid: re.compile("|".join(lt.wrap_term(t) for t in terms)) for tid, terms in lt.MAINOP_STRICT_TERMS.items()}
        cb_mp = cb[cb["record_type"] == "MAINOP_PRODUCT_PIT"].sort_values(["code", "pit_avail_date", "report_date"])
        last_key = cb_mp.groupby("code", sort=False)[["pit_avail_date", "report_date"]].last().reset_index()
        cb_mp_last = cb_mp.merge(last_key, on=["code", "pit_avail_date", "report_date"], how="inner")
        item_cache: dict[str, list[str]] = {}
        for it_s in cb_mp_last["item_name"].astype(str).unique():
            item_cache[it_s] = [tid for tid, rx in mainop_rx.items() if rx.search(it_s)]
        for c6_raw, grp in cb_mp_last.groupby("code", sort=False):
            c6 = str(c6_raw).zfill(6)
            ok_tids: set[str] = set()
            top2_tids: set[str] = set()
            for idx_i, r in enumerate(grp.itertuples(index=False)):
                tids = item_cache.get(str(r.item_name or ""), [])
                if pd.isna(r.revenue_pct) or float(r.revenue_pct) >= 0.12:
                    ok_tids.update(tids)
                if idx_i < 2:
                    top2_tids.update(tids)
            code_to_subs[c6].update(ok_tids if ok_tids else top2_tids)

        kpl_cutoff_2y = (datetime.strptime(iso_date, "%Y-%m-%d") - timedelta(days=730)).strftime("%Y-%m-%d")
        cb_kpl = cb[(cb["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT") & (cb["pit_avail_date"].astype(str).str[:10] >= kpl_cutoff_2y)]
        for r in cb_kpl.itertuples(index=False):
            c6 = str(r.code).zfill(6)
            for part in re.split(r"[+、,，()（）]", str(r.item_name or "")):
                for tid in lt.KPL_TO_SUB.get(part.strip(), []):
                    code_to_subs[c6].add(tid)

    if KPL_JSONL.exists():
        kpl_recs: list[dict[str, Any]] = []
        with open(KPL_JSONL, encoding="utf-8") as fk:
            for ln in fk:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                if str(d.get("date", ""))[:10] <= iso_date:
                    kpl_recs.append(d)
        for d in kpl_recs[-5:]:
            for p in d.get("plates", []):
                tids = lt.KPL_TO_SUB.get(str(p.get("plate", "")).strip(), [])
                for st in p.get("stocks", []):
                    c6 = str(st[0]).zfill(6)
                    code_to_subs[c6].update(tids)
                    if len(st) > 2 and st[2]:
                        code_to_subs[c6].update(lt.KPL_TO_SUB.get(str(st[2]).strip(), []))

    sub_names = {tid: nm for tid, nm, _, _ in td.SUB_THEME_DEFS}
    return meta_names, code_to_sw2, code_to_subs, sub_names


def load_table2_prev(iso_date: str) -> tuple[str, dict[tuple[str, str], dict[str, Any]]]:
    """读取前一日表 2（严格排除任何 fwd_* 列）。"""
    if not TABLE2_PQ.exists():
        return "", {}
    schema = pq.read_schema(TABLE2_PQ)
    req_cols = [
        "trade_date", "theme_layer", "theme_id", "theme_name",
        "score_track4_reflex", "score_track2_money", "score_track1_info",
        "amt_surge_20d", "quadrant",
    ]
    assert not any(c.startswith("fwd_") for c in req_cols), "FORBIDDEN: fwd_* column requested!"
    assert all(c in schema.names for c in req_cols), "Missing expected Table 2 columns"
    df = pq.read_table(
        TABLE2_PQ, columns=req_cols,
        filters=[("trade_date", "<", iso_date)],
    ).to_pandas()
    assert not any(c.startswith("fwd_") for c in df.columns), "FORBIDDEN: fwd_* column loaded!"
    if df.empty:
        return "", {}
    prev_dt = str(df["trade_date"].max())
    sub_df = df[df["trade_date"] == prev_dt]
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for r in sub_df.itertuples(index=False):
        out[(str(r.theme_layer), str(r.theme_id))] = {
            "t2_reflex": round(_safe_float(r.score_track4_reflex), 1),
            "t2_money": round(_safe_float(r.score_track2_money), 1),
            "t2_info": round(_safe_float(r.score_track1_info), 1),
            "t2_amt_surge": round(_safe_float(r.amt_surge_20d, 1.0), 2),
            "t2_quadrant": str(r.quadrant or ""),
        }
    return prev_dt, out


def load_zsxq_mentions(iso_date: str) -> tuple[bool, dict[tuple[str, str], int]]:
    """统计当日知识星球纯文本各题材/申万二级关键词提及数。"""
    md_path = ZSXQ_DIR / f"{iso_date}.md"
    if not md_path.exists():
        return False, {}
    txt = md_path.read_text(encoding="utf-8", errors="ignore")
    counts: dict[tuple[str, str], int] = {}
    sub_rx = td.compile_keyword_map({tid: kws for tid, _, _, kws in td.SUB_THEME_DEFS})
    for tid, rx in sub_rx.items():
        counts[("SUB_THEME", tid)] = len(rx.findall(txt))
    sw2_rx = td.compile_keyword_map(td.SW2_EXPLICIT_TERMS)
    for sw2_id, rx in sw2_rx.items():
        counts[("SW2", sw2_id)] = len(rx.findall(txt))
    return True, counts


def load_ths_limit_up(iso_date: str) -> list[dict[str, Any]]:
    """读取当日同花顺涨停标签前 10 统计（若文件存在）。"""
    ths_path = THS_LU_DIR / f"{iso_date}.json"
    if not ths_path.exists():
        return []
    obj = json.loads(ths_path.read_text(encoding="utf-8"))
    stocks = obj.get("stocks") or []
    cnt: Counter[str] = Counter()
    names: dict[str, list[str]] = defaultdict(list)
    for s in stocks:
        rt = str(s.get("reason_type") or "")
        nm = str(s.get("name") or s.get("code") or "")
        for part in rt.split("+"):
            tag = part.strip()
            if tag:
                cnt[tag] += 1
                if len(names[tag]) < 3 and nm:
                    names[tag].append(nm)
    return [{"tag": tag, "count": n, "samples": names[tag]} for tag, n in cnt.most_common(10)]


def _classify_status(
    slot: str,
    avg_pct: float,
    top3_avg: float,
    zt_cnt: int,
    seal_yi: float,
    t2_info: dict[str, Any],
    zsxq_hits: int,
) -> str:
    t2_reflex = t2_info.get("t2_reflex", 0.0)
    t2_money = t2_info.get("t2_money", 0.0)
    t2_quad = t2_info.get("t2_quadrant", "")
    t2_strong = (t2_reflex >= 50.0) or (t2_money >= 52.0) or (t2_quad in ("Q1_Resonance", "Q2_StealthFlow"))
    if slot == "0925":
        money_hot = (zt_cnt >= 2) or (seal_yi >= 1.5) or (avg_pct >= 0.80) or (top3_avg >= 2.0 and avg_pct >= 0.20)
    else:
        money_hot = (zt_cnt >= 3) or (seal_yi >= 2.0) or (avg_pct >= 1.80) or (top3_avg >= 3.5 and avg_pct >= 0.50)
    zsxq_hot = zsxq_hits >= 4
    if zsxq_hot and not money_hot and zt_cnt == 0 and avg_pct < 0.50 and top3_avg < 1.50:
        return "消息热资金冷照妖镜"
    if zsxq_hot and avg_pct < 0.0 and zt_cnt <= 1:
        return "消息热资金冷照妖镜"
    if t2_strong and money_hot:
        return "真螺旋延续"
    if (not t2_strong) and money_hot:
        return "新催化起爆"
    return "常态观察"


def aggregate_layer(
    layer: str,
    records: list[dict[str, Any]],
    membership: dict[str, list[str]],
    theme_names: dict[str, str],
    t2_map: dict[tuple[str, str], dict[str, Any]],
    zsxq_counts: dict[tuple[str, str], int],
    slot: str,
) -> list[dict[str, Any]]:
    """统一聚合 SUB_THEME (60) 或 SW2 (131) 双层视图。"""
    total_amt_yi = max(sum(r["amt_yi"] for r in records), 1e-6)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        for tid in membership.get(rec["code6"], ()):
            buckets[tid].append(rec)

    rows: list[dict[str, Any]] = []
    for tid, items in buckets.items():
        n = len(items)
        if n == 0:
            continue
        avg_pct = sum(s["pct"] for s in items) / n
        amt_yi = sum(s["amt_yi"] for s in items)
        amt_share_pct = amt_yi / total_amt_yi * 100.0
        zt_cnt = sum(1 for s in items if s["is_zt"])
        seal_yi = sum(s["seal_bid_yi"] for s in items)
        top3 = sorted(items, key=lambda x: (-x["amt_yi"], -x["pct"]))[:3]
        top3_avg = sum(s["pct"] for s in top3) / len(top3)
        leaders = [
            {"code": s["code6"], "name": s["name"], "pct": round(s["pct"], 2),
             "amt_yi": round(s["amt_yi"], 2), "seal_yi": round(s["seal_bid_yi"], 2)}
            for s in top3
        ]
        t2_info = t2_map.get((layer, tid), {})
        zsxq_hits = zsxq_counts.get((layer, tid), 0)
        tag = _classify_status(slot, avg_pct, top3_avg, zt_cnt, seal_yi, t2_info, zsxq_hits)
        live_score = (
            avg_pct * 2.0 + top3_avg * 0.6 + min(zt_cnt, 15) * 0.8
            + min(seal_yi, 20.0) * 0.4 + min(amt_share_pct, 10.0) * 0.15
        )
        rows.append({
            "theme_layer": layer,
            "theme_id": tid,
            "theme_name": theme_names.get(tid, tid),
            "n_stocks": n,
            "avg_pct": round(avg_pct, 2),
            "amt_yi": round(amt_yi, 2),
            "amt_share_pct": round(amt_share_pct, 2),
            "zt_count": zt_cnt,
            "seal_bid_yi": round(seal_yi, 2),
            "top3_amt_avg_pct": round(top3_avg, 2),
            "top3_leaders": leaders,
            "t2_reflex": t2_info.get("t2_reflex"),
            "t2_money": t2_info.get("t2_money"),
            "t2_amt_surge": t2_info.get("t2_amt_surge"),
            "t2_quadrant": t2_info.get("t2_quadrant", ""),
            "zsxq_mentions": zsxq_hits,
            "status_tag": tag,
            "live_score": round(live_score, 2),
        })
    rows.sort(key=lambda r: (-r["live_score"], -r["zt_count"], -r["avg_pct"]))
    return rows


def format_terminal_report(summary: dict[str, Any]) -> str:
    m = summary["meta"]
    is_qmt = m["data_source"] == "qmt_full_tick"
    lines = [
        f"[{m['iso_date']} {m['slot']}] src={m['data_source']} n={m['stock_count']} "
        f"额{m['total_amt_yi']:.1f}亿 停{m['total_zt']} 封{m['total_seal_yi']:.2f}亿 "
        f"t2={m['t2_date'] or 'NA'} {m['elapsed_sec']:.2f}s",
        "== Top 10 子题材 ==",
    ]
    for i, r in enumerate(summary["sub_themes"][:10], 1):
        ldr = ",".join(f"{x['name']}{x['pct']:+.1f}%" for x in r["top3_leaders"][:2])
        seal_s = f" 封{r['seal_bid_yi']:.1f}" if is_qmt else ""
        t2_s = f"T2[{r['t2_reflex'] or 0:.0f}/{r['t2_money'] or 0:.0f}/{r['t2_amt_surge'] or 0:.1f}x]"
        lines.append(
            f"{i:2d}.{r['theme_name']}({r['n_stocks']}) {r['avg_pct']:+.2f}% {r['amt_yi']:.0f}亿({r['amt_share_pct']:.1f}%) "
            f"停{r['zt_count']}{seal_s} 中{r['top3_amt_avg_pct']:+.1f}%[{ldr}] {t2_s} 星{r['zsxq_mentions']} [{r['status_tag']}]"
        )
    lines.append("== Top 10 申万二级 ==")
    for i, r in enumerate(summary["sw2"][:10], 1):
        ldr = ",".join(f"{x['name']}{x['pct']:+.1f}%" for x in r["top3_leaders"][:2])
        seal_s = f" 封{r['seal_bid_yi']:.1f}" if is_qmt else ""
        lines.append(
            f"{i:2d}.{r['theme_name']}({r['n_stocks']}) {r['avg_pct']:+.2f}% {r['amt_yi']:.0f}亿({r['amt_share_pct']:.1f}%) "
            f"停{r['zt_count']}{seal_s} 中{r['top3_amt_avg_pct']:+.1f}%[{ldr}] [{r['status_tag']}]"
        )
    if summary["cold_alerts"]:
        lines.append("== 消息热资金冷照妖镜 ==")
        for r in summary["cold_alerts"][:5]:
            lines.append(
                f" *{r['theme_name']}({r['theme_layer']}) 星{r['zsxq_mentions']} "
                f"均{r['avg_pct']:+.2f}% 中{r['top3_amt_avg_pct']:+.1f}% 停{r['zt_count']}"
            )
    if summary["ths_limit_up_top10"]:
        tags_s = "|".join(f"{x['tag']}({x['count']})" for x in summary["ths_limit_up_top10"])
        lines.append(f"== 同花顺涨停Top10 == {tags_s}")

    txt = "\n".join(lines)
    raw_b = txt.encode("utf-8")
    if len(raw_b) > 3000:
        txt = raw_b[:2985].decode("utf-8", errors="ignore") + "\n...(truncated)"
    return txt


def main() -> int:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="全市场 5,200+ 股题材与申万二级聚合扫盘引擎")
    parser.add_argument("--slot", required=True, choices=["0925", "1502", "live"], help="时段: 0925 | 1502 | live")
    parser.add_argument("--date", required=True, help="日期 YYYYMMDD")
    parser.add_argument("--qmt-file", default=None, help="显式指定 QMT full_market JSON 路径")
    parser.add_argument("--json-out", default=None, help="可选完整结果 JSON 输出路径")
    args = parser.parse_args()

    ymd, iso_date = _norm_dates(args.date)
    meta_names, code_to_sw2, code_to_subs, sub_names = load_metadata_maps(iso_date)
    data_source, records, src_info = load_market_quotes(args.slot, ymd, args.qmt_file, meta_names)
    t2_date, t2_map = load_table2_prev(iso_date)
    zsxq_ok, zsxq_counts = load_zsxq_mentions(iso_date)
    ths_top10 = load_ths_limit_up(iso_date)

    sw2_membership = {c6: [sw2] for c6, sw2 in code_to_sw2.items()}
    sw2_names = {sw2: sw2 for sw2 in set(code_to_sw2.values())}
    sub_membership = {c6: sorted(subs) for c6, subs in code_to_subs.items()}

    sub_rows = aggregate_layer("SUB_THEME", records, sub_membership, sub_names, t2_map, zsxq_counts, args.slot)
    sw2_rows = aggregate_layer("SW2", records, sw2_membership, sw2_names, t2_map, zsxq_counts, args.slot)
    cold_alerts = sorted(
        [r for r in (sub_rows + sw2_rows) if r["status_tag"] == "消息热资金冷照妖镜"],
        key=lambda r: (-r["zsxq_mentions"], r["avg_pct"]),
    )

    elapsed = round(time.time() - t0, 3)
    summary = {
        "meta": {
            "iso_date": iso_date,
            "ymd": ymd,
            "slot": args.slot,
            "data_source": data_source,
            "stock_count": len(records),
            "total_amt_yi": round(sum(r["amt_yi"] for r in records), 2),
            "total_zt": sum(r["is_zt"] for r in records),
            "total_seal_yi": round(sum(r["seal_bid_yi"] for r in records), 2),
            "t2_date": t2_date,
            "zsxq_present": zsxq_ok,
            "elapsed_sec": elapsed,
            "source_info": src_info,
        },
        "sub_themes": sub_rows,
        "sw2": sw2_rows,
        "cold_alerts": cold_alerts,
        "ths_limit_up_top10": ths_top10,
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(format_terminal_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
