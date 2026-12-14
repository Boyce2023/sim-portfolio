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
ZSXQ_THEME_PQ = DATA_DIR / "feature_store" / "zsxq_theme_pit_features.parquet"
META_JSON = DATA_DIR / "feature_store" / "feature_store_meta.json"
SW_PIT_PQ = DATA_DIR / "v3_deps" / "sw_2021_pit_clean.parquet"
CB_PIT_PQ = DATA_DIR / "a_concept_business_pit.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
ZSXQ_DIR = L41_DIR / "_live_cache" / "zsxq_daily_md"
THS_LU_DIR = DATA_DIR / "ths_limit_up_daily"
ZT_POOL_DIR = DATA_DIR / "zt_pool"
ORDER_SIGNAL_JSON = QMT_BRIDGE_DIR / "daily_order_signal.json"
BT_ASTOCK_DIR = SIM / "backtests_astock"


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
        near_dt = (pct <= -thresh) or (bid1_vol == 0.0 and ask1_vol > 0.0 and pct <= -9.5)
        seal_bid_yi = (bid1_px * bid1_vol * mult / 1e8) if (near_zt and bid1_px > 0 and bid1_vol > 0) else 0.0
        out.append({
            "code6": c6, "name": name, "is_st": is_st,
            "pct": pct, "amt_yi": amt_yi,
            "is_zt": near_zt and pct < 95.0,
            "is_dt": near_dt and pct > -95.0,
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
            "is_dt": (pct <= -thresh) and (pct > -95.0),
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
        "amt_surge_20d", "quadrant", "F_broker_z60", "F_spiral_break_alert",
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
            "t2_broker_z60": round(_safe_float(r.F_broker_z60), 2),
            "t2_spiral_break": int(_safe_float(r.F_spiral_break_alert, 0.0)),
        }
    return prev_dt, out


def load_zsxq_mentions(iso_date: str) -> tuple[bool, dict[tuple[str, str], int]]:
    """统计当日知识星球纯文本各题材/申万二级关键词提及数（parquet 缺失当日时的回退路径）。"""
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


def load_zsxq_pit_features(
    iso_date: str,
    slot: str,
) -> tuple[bool, dict[str, Any], dict[tuple[str, str], dict[str, Any]]]:
    """读取知识星球 PIT 60 日相对基线、涨价/纪要/订单分拆及前日四象限特征（严格零未来函数）。"""
    if not ZSXQ_THEME_PQ.exists():
        md_ok, md_cnts = load_zsxq_mentions(iso_date)
        feats = {k: {"zsxq_src": "raw_md", "zsxq_mentions": int(v)} for k, v in md_cnts.items()}
        return md_ok, {"src": "raw_md" if md_ok else "none", "preopen_date": "", "eod_date": ""}, feats

    idx_df = pq.read_table(
        ZSXQ_THEME_PQ,
        columns=["trade_date", "eod_avail_flag", "preopen_avail_flag"],
        filters=[("trade_date", "<=", iso_date)],
    ).to_pandas()
    if idx_df.empty:
        md_ok, md_cnts = load_zsxq_mentions(iso_date)
        feats = {k: {"zsxq_src": "raw_md", "zsxq_mentions": int(v)} for k, v in md_cnts.items()}
        return md_ok, {"src": "raw_md" if md_ok else "none", "preopen_date": "", "eod_date": ""}, feats

    day_flags = idx_df.groupby("trade_date", as_index=True)[["eod_avail_flag", "preopen_avail_flag"]].max()
    cur_pre_dt = iso_date if (iso_date in day_flags.index and int(day_flags.loc[iso_date, "preopen_avail_flag"]) == 1) else ""
    if slot == "1502":
        eod_cands = [str(d) for d in day_flags.index if str(d) <= iso_date and int(day_flags.loc[d, "eod_avail_flag"]) == 1]
    else:
        eod_cands = [str(d) for d in day_flags.index if str(d) < iso_date and int(day_flags.loc[d, "eod_avail_flag"]) == 1]
    eod_dt = max(eod_cands) if eod_cands else ""

    target_dts = sorted({d for d in (cur_pre_dt, eod_dt) if d})
    if not target_dts:
        md_ok, md_cnts = load_zsxq_mentions(iso_date)
        feats = {k: {"zsxq_src": "raw_md", "zsxq_mentions": int(v)} for k, v in md_cnts.items()}
        return md_ok, {"src": "raw_md" if md_ok else "none", "preopen_date": "", "eod_date": ""}, feats

    req_cols = [
        "trade_date", "theme_layer", "theme_id", "eod_avail_flag", "preopen_avail_flag",
        "eod_indep_cnt", "eod_repeat_ratio", "eod_all_z60", "eod_all_surge60",
        "eod_price_hike_cnt", "eod_price_hike_z60", "eod_price_hike_first_surge",
        "eod_minutes_cnt", "eod_minutes_z60", "eod_broker_cnt", "eod_broker_z60",
        "eod_info_lead_gap", "eod_order_cat_cnt", "eod_order_cat_z60", "eod_indep_waves_10d",
        "preopen_indep_cnt", "preopen_repeat_ratio", "preopen_z60", "preopen_surge60",
        "preopen_price_hike_cnt", "preopen_price_hike_z60", "preopen_order_cat_cnt", "preopen_order_cat_z60",
        "preopen_minutes_cnt", "preopen_broker_cnt", "preopen_minutes_z60", "preopen_broker_z60",
        "preopen_info_lead_gap", "zsxq_quadrant",
    ]
    assert not any(c.startswith("fwd_") for c in req_cols), "FORBIDDEN: fwd_* column requested!"
    df = pq.read_table(ZSXQ_THEME_PQ, columns=req_cols, filters=[("trade_date", "in", target_dts)]).to_pandas()

    pre_map: dict[tuple[str, str], Any] = {}
    eod_map: dict[tuple[str, str], Any] = {}
    for r in df.itertuples(index=False):
        k = (str(r.theme_layer), str(r.theme_id))
        if cur_pre_dt and str(r.trade_date) == cur_pre_dt:
            pre_map[k] = r
        if eod_dt and str(r.trade_date) == eod_dt:
            eod_map[k] = r

    md_cnts: dict[tuple[str, str], int] = {}
    md_ok = False
    if not cur_pre_dt:
        md_ok, md_cnts = load_zsxq_mentions(iso_date)

    out: dict[tuple[str, str], dict[str, Any]] = {}
    all_keys = set(pre_map.keys()) | set(eod_map.keys()) | set(md_cnts.keys())
    for k in all_keys:
        pr = pre_map.get(k)
        er = eod_map.get(k)
        pre_cnt = int(pr.preopen_indep_cnt) if pr is not None else int(md_cnts.get(k, 0))
        eod_cnt = int(er.eod_indep_cnt) if er is not None else 0
        out[k] = {
            "zsxq_src": "pit_parquet" if pr is not None else ("pit_eod_plus_md" if md_ok else "pit_eod_only"),
            "zsxq_mentions": eod_cnt if (slot == "1502" and eod_dt == iso_date) else pre_cnt,
            "zsxq_pre_cnt": pre_cnt,
            "zsxq_pre_z60": round(_safe_float(pr.preopen_z60 if pr is not None else 0.0), 2),
            "zsxq_pre_ph_cnt": int(pr.preopen_price_hike_cnt) if pr is not None else 0,
            "zsxq_pre_ph_z60": round(_safe_float(pr.preopen_price_hike_z60 if pr is not None else 0.0), 2),
            "zsxq_pre_oc_cnt": int(pr.preopen_order_cat_cnt) if pr is not None else 0,
            "zsxq_pre_oc_z60": round(_safe_float(pr.preopen_order_cat_z60 if pr is not None else 0.0), 2),
            "zsxq_pre_min_cnt": int(pr.preopen_minutes_cnt) if pr is not None else 0,
            "zsxq_pre_brk_cnt": int(pr.preopen_broker_cnt) if pr is not None else 0,
            "zsxq_eod_cnt": eod_cnt,
            "zsxq_all_z60": round(_safe_float(er.eod_all_z60 if er is not None else 0.0), 2),
            "zsxq_ph_cnt": int(er.eod_price_hike_cnt) if er is not None else 0,
            "zsxq_ph_z60": round(_safe_float(er.eod_price_hike_z60 if er is not None else 0.0), 2),
            "zsxq_ph_first": int(er.eod_price_hike_first_surge) if er is not None else 0,
            "zsxq_min_cnt": int(er.eod_minutes_cnt) if er is not None else 0,
            "zsxq_min_z60": round(_safe_float(er.eod_minutes_z60 if er is not None else 0.0), 2),
            "zsxq_brk_cnt": int(er.eod_broker_cnt) if er is not None else 0,
            "zsxq_brk_z60": round(_safe_float(er.eod_broker_z60 if er is not None else 0.0), 2),
            "zsxq_oc_cnt": int(er.eod_order_cat_cnt) if er is not None else 0,
            "zsxq_oc_z60": round(_safe_float(er.eod_order_cat_z60 if er is not None else 0.0), 2),
            "zsxq_info_lead_gap": round(_safe_float(er.eod_info_lead_gap if er is not None else 0.0), 2),
            "zsxq_waves_10d": int(er.eod_indep_waves_10d) if er is not None else 0,
            "zsxq_repeat_ratio": round(_safe_float(er.eod_repeat_ratio if er is not None else 1.0, 1.0), 2),
            "zsxq_t1_quad": str(er.zsxq_quadrant or "") if er is not None else "",
        }
    info = {
        "src": "pit_parquet" if cur_pre_dt else ("pit_eod_plus_md" if md_ok else "pit_eod_only"),
        "preopen_date": cur_pre_dt,
        "eod_date": eod_dt,
    }
    return bool(cur_pre_dt or eod_dt or md_ok), info, out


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


def load_prev_limit_up_pool(iso_date: str) -> tuple[str, str, dict[str, dict[str, Any]]]:
    """按交易日往前找最近一日涨停池: 优先 ths_limit_up_daily, 兜底 zt_pool。"""
    base_dt = datetime.strptime(iso_date, "%Y-%m-%d")
    _sc_dir = str(SIM / "scripts")
    if _sc_dir not in sys.path:
        sys.path.insert(0, _sc_dir)
    from cn_trading_calendar import is_cn_trading_day as _is_cn_td
    for delta in range(1, 21):
        cand = base_dt - timedelta(days=delta)
        if not _is_cn_td(cand.date()):
            continue
        c_iso, c_ymd = cand.strftime("%Y-%m-%d"), cand.strftime("%Y%m%d")
        ths_p = THS_LU_DIR / f"{c_iso}.json"
        if ths_p.exists():
            try:
                stocks = json.loads(ths_p.read_text(encoding="utf-8")).get("stocks") or []
                if stocks:
                    pool = {
                        str(s.get("code") or "").split(".")[0].zfill(6): {
                            "name": str(s.get("name") or ""),
                            "high_days": str(s.get("high_days") or ""),
                        }
                        for s in stocks if s.get("code")
                    }
                    if pool:
                        return c_iso, "ths_limit_up_daily", pool
            except Exception:
                pass
        zt_p = ZT_POOL_DIR / f"{c_ymd}.json"
        if zt_p.exists():
            try:
                rows = json.loads(zt_p.read_text(encoding="utf-8"))
                if isinstance(rows, list) and rows:
                    pool = {
                        str(r.get("代码") or "").split(".")[0].zfill(6): {
                            "name": str(r.get("名称") or ""),
                            "high_days": f"{int(r.get('连板数') or 1)}板",
                        }
                        for r in rows if r.get("代码")
                    }
                    if pool:
                        return c_iso, "zt_pool", pool
            except Exception:
                pass
    return "", "missing", {}


def load_local_signal_refs(iso_date: str) -> dict[str, Any]:
    """只读检查本地短线信号与 backtests_astock 最新当日状态文件。"""
    refs: dict[str, Any] = {}
    if ORDER_SIGNAL_JSON.exists():
        try:
            sig = json.loads(ORDER_SIGNAL_JSON.read_text(encoding="utf-8"))
            pm = sig.get("pick_meta") or {}
            refs["daily_order_signal"] = {
                "trade_date": sig.get("trade_date"),
                "is_today": str(sig.get("trade_date") or "")[:10] == iso_date,
                "rd049_light": pm.get("rd049_light"),
                "v22_pick": pm.get("v22_pick"),
                "buy_mode": (sig.get("buy") or {}).get("BUY_MODE"),
                "sell_code": (sig.get("sell") or {}).get("SELL_CODE"),
            }
        except Exception:
            pass
    if BT_ASTOCK_DIR.exists():
        ymd = iso_date.replace("-", "")
        latest_bt: tuple[float, dict[str, Any]] | None = None
        for p in BT_ASTOCK_DIR.glob("*/*.json"):
            if "cache" in p.name.lower():
                continue
            try:
                st = p.stat()
                dt_str = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")
                if dt_str == iso_date or ymd in p.parent.name or ymd in p.name:
                    if latest_bt is None or st.st_mtime > latest_bt[0]:
                        obj = json.loads(p.read_text(encoding="utf-8"))
                        if isinstance(obj, dict):
                            d_val = str(obj.get("as_of_date") or obj.get("trade_date") or obj.get("date") or dt_str)[:10]
                            if d_val == iso_date:
                                latest_bt = (st.st_mtime, {"file": str(p.relative_to(SIM)), "as_of_date": d_val})
            except Exception:
                continue
        if latest_bt:
            refs["latest_backtests_astock"] = latest_bt[1]
    return refs


def compute_short_term_sentiment(
    records: list[dict[str, Any]],
    prev_zt_date: str,
    prev_zt_source: str,
    prev_zt_pool: dict[str, dict[str, Any]],
    local_refs: dict[str, Any],
) -> dict[str, Any]:
    """基于全市场实时快照与昨日涨停池计算短线情绪细数与温度灯。"""
    rec_map = {r["code6"]: r for r in records}
    matched = [rec_map[c6] for c6 in prev_zt_pool if c6 in rec_map]
    n_pool = len(prev_zt_pool)
    n_match = len(matched)
    avg_pct = round(sum(r["pct"] for r in matched) / n_match, 2) if n_match else None
    red_cnt = sum(1 for r in matched if r["pct"] > 0.0)
    red_rate = round(red_cnt / n_match * 100.0, 1) if n_match else None
    nuke_cnt = sum(1 for r in matched if r["pct"] <= -5.0)
    nuke_rate = round(nuke_cnt / n_match * 100.0, 1) if n_match else None
    promo_cnt = sum(1 for r in matched if r["is_zt"])
    promo_rate = round(promo_cnt / n_match * 100.0, 1) if n_match else None
    mkt_zt = sum(1 for r in records if r["is_zt"])
    mkt_dt = sum(1 for r in records if r["is_dt"])
    seal_yi = round(sum(r["seal_bid_yi"] for r in records), 2)

    if n_match == 0 or avg_pct is None or nuke_rate is None:
        temp_label = "红灯偏冷/大跌多" if mkt_dt >= 15 else "黄灯分化"
    elif (avg_pct <= -1.0) or (nuke_rate >= 25.0) or (mkt_dt >= 15):
        temp_label = "红灯偏冷/大跌多"
    elif (avg_pct >= 1.5) and (nuke_rate <= 10.0) and (mkt_zt >= 20):
        temp_label = "绿灯强势"
    else:
        temp_label = "黄灯分化"

    return {
        "prev_zt_date": prev_zt_date,
        "prev_zt_source": prev_zt_source,
        "prev_zt_total": n_pool,
        "prev_zt_matched": n_match,
        "prev_zt_avg_pct": avg_pct,
        "prev_zt_red_count": red_cnt,
        "prev_zt_red_rate_pct": red_rate,
        "prev_zt_nuke_count": nuke_cnt,
        "prev_zt_nuke_rate_pct": nuke_rate,
        "prev_zt_promo_count": promo_cnt,
        "prev_zt_promo_rate_pct": promo_rate,
        "market_zt_count": mkt_zt,
        "market_dt_count": mkt_dt,
        "total_seal_bid_yi": seal_yi,
        "temperature_label": temp_label,
        "local_signal_refs": local_refs,
    }


def _classify_status(
    slot: str,
    avg_pct: float,
    top3_avg: float,
    zt_cnt: int,
    seal_yi: float,
    t2_info: dict[str, Any],
    zsxq_feat: dict[str, Any] | int,
    pzt_nuke: int = 0,
) -> tuple[str, str]:
    t2_reflex = t2_info.get("t2_reflex", 0.0)
    t2_money = t2_info.get("t2_money", 0.0)
    t2_quad = t2_info.get("t2_quadrant", "")
    t2_brk = int(t2_info.get("t2_spiral_break", 0))
    t2_strong = (t2_reflex >= 50.0) or (t2_money >= 52.0) or (t2_quad in ("Q1_Resonance", "Q2_StealthFlow"))
    if slot == "0925":
        money_hot = (zt_cnt >= 2) or (seal_yi >= 1.5) or (avg_pct >= 0.80) or (top3_avg >= 2.0 and avg_pct >= 0.20)
    else:
        money_hot = (zt_cnt >= 3) or (seal_yi >= 2.0) or (avg_pct >= 1.80) or (top3_avg >= 3.5 and avg_pct >= 0.50)

    zf = {"zsxq_src": "raw_md", "zsxq_mentions": int(zsxq_feat)} if isinstance(zsxq_feat, int) else zsxq_feat
    if zf.get("zsxq_src") in ("pit_parquet", "pit_eod_only", "pit_eod_plus_md"):
        pre_cnt = int(zf.get("zsxq_pre_cnt", 0))
        pre_z = float(zf.get("zsxq_pre_z60", 0.0))
        pre_ph_z = float(zf.get("zsxq_pre_ph_z60", 0.0))
        pre_ph_c = int(zf.get("zsxq_pre_ph_cnt", 0))
        pre_oc_z = float(zf.get("zsxq_pre_oc_z60", 0.0))
        pre_oc_c = int(zf.get("zsxq_pre_oc_cnt", 0))
        eod_cnt = int(zf.get("zsxq_eod_cnt", 0))
        eod_z = float(zf.get("zsxq_all_z60", 0.0))
        zsxq_hot = (
            (pre_z >= 1.2 and pre_cnt >= 2)
            or (pre_ph_z >= 1.5 and pre_ph_c >= 1)
            or (pre_oc_z >= 1.5 and pre_oc_c >= 1)
            or (eod_z >= 1.2 and eod_cnt >= 3)
        )
    else:
        zsxq_hot = int(zf.get("zsxq_mentions", 0)) >= 4

    t1_quad = str(zf.get("zsxq_t1_quad", ""))
    if (zsxq_hot or t1_quad == "Z_Q4_SpiralBreak") and (t2_brk == 1 or t1_quad == "Z_Q4_SpiralBreak" or t2_quad == "Q4_SpiralBreak") and (avg_pct < 0.0 or pzt_nuke > 0):
        return "高位利好分歧警报", "Z_Q4_SpiralBreak"
    if zsxq_hot and not money_hot and zt_cnt == 0 and avg_pct < 0.50 and top3_avg < 1.50:
        return "消息热但资金冷提示", "Z_Q3_FakeNoise"
    if zsxq_hot and avg_pct < 0.0 and zt_cnt <= 1:
        return "消息热但资金冷提示", "Z_Q3_FakeNoise"

    rt_quad = "Z_Q1_Resonance" if (zsxq_hot and money_hot) else (
        "Z_Q2_StealthMoney" if (money_hot or t2_quad == "Q2_StealthFlow") else "Z_Q0_Neutral"
    )
    if t2_strong and money_hot:
        return "真螺旋延续", rt_quad
    if (not t2_strong) and money_hot:
        return "新催化起爆", rt_quad
    return "常态观察", rt_quad


def aggregate_layer(
    layer: str,
    records: list[dict[str, Any]],
    membership: dict[str, list[str]],
    theme_names: dict[str, str],
    t2_map: dict[tuple[str, str], dict[str, Any]],
    zsxq_features: dict[tuple[str, str], dict[str, Any] | int],
    slot: str,
    prev_zt_codes: set[str],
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
        pzt = [s for s in items if s["code6"] in prev_zt_codes]
        pzt_cnt = len(pzt)
        pzt_avg = round(sum(s["pct"] for s in pzt) / pzt_cnt, 2) if pzt_cnt else None
        pzt_nuke = sum(1 for s in pzt if s["pct"] <= -5.0)
        top3 = sorted(items, key=lambda x: (-x["amt_yi"], -x["pct"]))[:3]
        top3_avg = sum(s["pct"] for s in top3) / len(top3)
        leaders = [
            {"code": s["code6"], "name": s["name"], "pct": round(s["pct"], 2),
             "amt_yi": round(s["amt_yi"], 2), "seal_yi": round(s["seal_bid_yi"], 2)}
            for s in top3
        ]
        t2_info = t2_map.get((layer, tid), {})
        raw_zf = zsxq_features.get((layer, tid), {})
        zf = {"zsxq_src": "raw_md", "zsxq_mentions": int(raw_zf)} if isinstance(raw_zf, int) else raw_zf
        zsxq_hits = int(zf.get("zsxq_mentions", 0))
        tag, rt_quad = _classify_status(slot, avg_pct, top3_avg, zt_cnt, seal_yi, t2_info, zf, pzt_nuke)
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
            "prev_zt_count": pzt_cnt,
            "prev_zt_avg_pct": pzt_avg,
            "prev_zt_nuke_count": pzt_nuke,
            "top3_amt_avg_pct": round(top3_avg, 2),
            "top3_leaders": leaders,
            "t2_reflex": t2_info.get("t2_reflex"),
            "t2_money": t2_info.get("t2_money"),
            "t2_amt_surge": t2_info.get("t2_amt_surge"),
            "t2_broker_z60": t2_info.get("t2_broker_z60"),
            "t2_quadrant": t2_info.get("t2_quadrant", ""),
            "zsxq_mentions": zsxq_hits,
            "zsxq_pre_cnt": int(zf.get("zsxq_pre_cnt", zsxq_hits)),
            "zsxq_pre_z60": float(zf.get("zsxq_pre_z60", 0.0)),
            "zsxq_eod_cnt": int(zf.get("zsxq_eod_cnt", 0)),
            "zsxq_all_z60": float(zf.get("zsxq_all_z60", 0.0)),
            "zsxq_ph_cnt": int(zf.get("zsxq_ph_cnt", 0)),
            "zsxq_ph_z60": float(zf.get("zsxq_ph_z60", 0.0)),
            "zsxq_ph_first": int(zf.get("zsxq_ph_first", 0)),
            "zsxq_min_cnt": int(zf.get("zsxq_min_cnt", 0)),
            "zsxq_min_z60": float(zf.get("zsxq_min_z60", 0.0)),
            "zsxq_brk_z60": float(zf.get("zsxq_brk_z60", 0.0)),
            "zsxq_oc_cnt": int(zf.get("zsxq_oc_cnt", 0)),
            "zsxq_oc_z60": float(zf.get("zsxq_oc_z60", 0.0)),
            "zsxq_info_lead_gap": float(zf.get("zsxq_info_lead_gap", 0.0)),
            "zsxq_waves_10d": int(zf.get("zsxq_waves_10d", 0)),
            "zsxq_repeat_ratio": float(zf.get("zsxq_repeat_ratio", 1.0)),
            "zsxq_t1_quad": str(zf.get("zsxq_t1_quad", "")),
            "zsxq_rt_quad": rt_quad,
            "status_tag": tag,
            "live_score": round(live_score, 2),
        })
    rows.sort(key=lambda r: (-r["live_score"], -r["zt_count"], -r["avg_pct"]))
    return rows


def _pzt_str(r: dict[str, Any]) -> str:
    if r.get("prev_zt_count", 0) <= 0:
        return "昨0"
    return f"昨{r['prev_zt_count']}({r['prev_zt_avg_pct']:+.1f}%/核{r['prev_zt_nuke_count']})"


def format_terminal_report(summary: dict[str, Any]) -> str:
    m = summary["meta"]
    s = summary["short_term_sentiment"]
    is_qmt = m["data_source"] == "qmt_full_tick"
    avg_s = f"{s['prev_zt_avg_pct']:+.2f}%" if s["prev_zt_avg_pct"] is not None else "NA"
    red_s = f"{s['prev_zt_red_rate_pct']:.1f}%" if s["prev_zt_red_rate_pct"] is not None else "NA"
    nuke_s = f"{s['prev_zt_nuke_rate_pct']:.1f}%({s['prev_zt_nuke_count']})" if s["prev_zt_nuke_rate_pct"] is not None else "NA"
    promo_s = f"{s['prev_zt_promo_rate_pct']:.1f}%({s['prev_zt_promo_count']})" if s["prev_zt_promo_rate_pct"] is not None else "NA"
    sig_ref = (s.get("local_signal_refs") or {}).get("daily_order_signal") or {}
    sig_tag = f" {sig_ref['rd049_light']}" if sig_ref.get("is_today") and sig_ref.get("rd049_light") else ""
    zinfo = m.get("zsxq_info") or {}
    zsrc_s = f"zsxq={zinfo.get('src', 'NA')}({zinfo.get('preopen_date') or zinfo.get('eod_date') or 'NA'})"
    lines = [
        f"[{m['iso_date']} {m['slot']}] src={m['data_source']} n={m['stock_count']} "
        f"额{m['total_amt_yi']:.1f}亿 停{m['total_zt']}/跌{m['total_dt']} 封{m['total_seal_yi']:.2f}亿 "
        f"t2={m['t2_date'] or 'NA'} {zsrc_s} {m['elapsed_sec']:.2f}s",
        f"== 短线资金与情绪温度 == 昨停{s['prev_zt_matched']}家({s['prev_zt_date'] or 'NA'}) "
        f"溢价{avg_s} 红{red_s} 核{nuke_s} 晋{promo_s} "
        f"涨跌停{s['market_zt_count']}/{s['market_dt_count']} 封单{s['total_seal_bid_yi']:.2f}亿 [{s['temperature_label']}]{sig_tag}",
        "== Top 10 子题材 ==",
    ]
    def _zsxq_brief(r: dict[str, Any]) -> str:
        q_short = r["zsxq_rt_quad"].split("_")[1] if "_" in r["zsxq_rt_quad"] else r["zsxq_rt_quad"]
        tag_short = {
            "真螺旋延续": "真螺旋", "新催化起爆": "新起爆",
            "消息热但资金冷提示": "星热冷", "高位利好分歧警报": "分歧", "常态观察": "观察",
        }.get(r["status_tag"], r["status_tag"])
        return (
            f"星{r['zsxq_pre_cnt']}({r['zsxq_pre_z60']:+.1f}/{r['zsxq_all_z60']:+.1f} "
            f"价{r['zsxq_ph_cnt']}纪{r['zsxq_min_cnt']}单{r['zsxq_oc_cnt']})[{q_short}|{tag_short}]"
        )
    for i, r in enumerate(summary["sub_themes"][:10], 1):
        ldr = f"{r['top3_leaders'][0]['name']}{r['top3_leaders'][0]['pct']:+.1f}%" if r["top3_leaders"] else ""
        seal_s = f"封{r['seal_bid_yi']:.0f}" if is_qmt else ""
        t2_s = f"T2[{r['t2_reflex'] or 0:.0f}/{r['t2_money'] or 0:.0f}]"
        lines.append(
            f"{i:2d}.{r['theme_name']}({r['n_stocks']}) {r['avg_pct']:+.1f}% {r['amt_yi']:.0f}亿({r['amt_share_pct']:.1f}%) "
            f"停{r['zt_count']}{seal_s} {_pzt_str(r)} 中{r['top3_amt_avg_pct']:+.1f}%[{ldr}] {t2_s} {_zsxq_brief(r)}"
        )
    lines.append("== Top 10 申万二级 ==")
    for i, r in enumerate(summary["sw2"][:10], 1):
        ldr = f"{r['top3_leaders'][0]['name']}{r['top3_leaders'][0]['pct']:+.1f}%" if r["top3_leaders"] else ""
        seal_s = f"封{r['seal_bid_yi']:.0f}" if is_qmt else ""
        lines.append(
            f"{i:2d}.{r['theme_name']}({r['n_stocks']}) {r['avg_pct']:+.1f}% {r['amt_yi']:.0f}亿({r['amt_share_pct']:.1f}%) "
            f"停{r['zt_count']}{seal_s} {_pzt_str(r)} 中{r['top3_amt_avg_pct']:+.1f}%[{ldr}] {_zsxq_brief(r)}"
        )
    if summary["cold_alerts"]:
        lines.append("== 假主线去噪提示(Z_Q3 星球热但资金冷) ==")
        for r in summary["cold_alerts"][:5]:
            lines.append(
                f" *{r['theme_name']}({r['theme_layer']}) 星{r['zsxq_pre_cnt']}(pz{r['zsxq_pre_z60']:+.1f}|ez{r['zsxq_all_z60']:+.1f}) "
                f"均{r['avg_pct']:+.2f}% 中{r['top3_amt_avg_pct']:+.1f}% 停{r['zt_count']}"
            )
    if summary.get("break_alerts"):
        lines.append("== 高位螺旋分歧警报(Z_Q4) ==")
        for r in summary["break_alerts"][:3]:
            lines.append(
                f" !{r['theme_name']}({r['theme_layer']}) 星{r['zsxq_pre_cnt']}(pz{r['zsxq_pre_z60']:+.1f}) 均{r['avg_pct']:+.2f}% 停{r['zt_count']}"
            )
    if summary["ths_limit_up_top10"]:
        tags_s = "|".join(f"{x['tag']}({x['count']})" for x in summary["ths_limit_up_top10"])
        lines.append(f"== 同花顺涨停Top10 == {tags_s}")

    txt = "\n".join(lines)
    raw_b = txt.encode("utf-8")
    if len(raw_b) > 4000:
        txt = raw_b[:3985].decode("utf-8", errors="ignore") + "\n...(truncated)"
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
    zsxq_ok, zsxq_info, zsxq_feats = load_zsxq_pit_features(iso_date, args.slot)
    ths_top10 = load_ths_limit_up(iso_date)
    prev_zt_date, prev_zt_src, prev_zt_pool = load_prev_limit_up_pool(iso_date)
    local_refs = load_local_signal_refs(iso_date)
    sentiment = compute_short_term_sentiment(records, prev_zt_date, prev_zt_src, prev_zt_pool, local_refs)

    sw2_membership = {c6: [sw2] for c6, sw2 in code_to_sw2.items()}
    sw2_names = {sw2: sw2 for sw2 in set(code_to_sw2.values())}
    sub_membership = {c6: sorted(subs) for c6, subs in code_to_subs.items()}
    prev_zt_codes = set(prev_zt_pool)

    sub_rows = aggregate_layer("SUB_THEME", records, sub_membership, sub_names, t2_map, zsxq_feats, args.slot, prev_zt_codes)
    sw2_rows = aggregate_layer("SW2", records, sw2_membership, sw2_names, t2_map, zsxq_feats, args.slot, prev_zt_codes)
    cold_alerts = sorted(
        [r for r in (sub_rows + sw2_rows) if r["status_tag"] == "消息热但资金冷提示"],
        key=lambda r: (-max(r["zsxq_pre_z60"], r["zsxq_all_z60"]), -r["zsxq_mentions"], r["avg_pct"]),
    )
    break_alerts = sorted(
        [r for r in (sub_rows + sw2_rows) if r["status_tag"] == "高位利好分歧警报"],
        key=lambda r: (r["avg_pct"], -r["zsxq_mentions"]),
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
            "total_dt": sum(r["is_dt"] for r in records),
            "total_seal_yi": round(sum(r["seal_bid_yi"] for r in records), 2),
            "t2_date": t2_date,
            "zsxq_present": zsxq_ok,
            "zsxq_info": zsxq_info,
            "elapsed_sec": elapsed,
            "source_info": src_info,
        },
        "short_term_sentiment": sentiment,
        "sub_themes": sub_rows,
        "sw2": sw2_rows,
        "cold_alerts": cold_alerts,
        "break_alerts": break_alerts,
        "ths_limit_up_top10": ths_top10,
    }
    if args.json_out:
        _v3_dir = str(SIM / "backtests_astock/v3_long_term_strategy")
        if _v3_dir not in sys.path:
            sys.path.insert(0, _v3_dir)
        from _atomic_io import atomic_write_json as _awj
        out_p = Path(args.json_out)
        _awj(out_p, summary, indent=2)

    print(format_terminal_report(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
