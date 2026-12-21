#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Shared read-only data loaders for W3 track elastic leader research."""
from __future__ import annotations
import json, sqlite3, sys
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12: yfinance forbidden"

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/w3_elastic_leader_events"
L3_PATH = ROOT / "sim-portfolio/data/mainline_master/l3_core_pools_latest.json"
DAILY_PATH = ROOT / "sim-portfolio/data/cn_hk_price_db/a_daily.parquet"
NOTICES_DB = ROOT / "sim-portfolio/data/cninfo_notices_5y_pit.db"
FLASH_DB = ROOT / "sim-portfolio/data/flash_news_5y_pit.db"
IR_QA_DB = ROOT / "sim-portfolio/data/cninfo_ir_qa_5y_pit.db"
PREANN_PATH = ROOT / "sim-portfolio/data/a_earnings_preannounce_pit_2015_2026.parquet"
ROSTER_PATH = ROOT / "sim-portfolio/backtests_astock/rd_track_leader_alpha_20261221/research_feishu_buwen_selected_roster.json"

def load_l3_tracks() -> tuple[list[dict], dict[str, str]]:
    with open(L3_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    l1_to_grp = {}
    for grp, l1_list in raw["groups"].items():
        for l1 in l1_list:
            l1_to_grp[l1] = grp
    tracks = []
    biz_map = {}
    for l1, segs in raw["l1_segments"].items():
        grp = l1_to_grp.get(l1, "其他")
        for seg_obj in segs:
            codes = [str(c).zfill(6) for c in seg_obj.get("codes", [])]
            tracks.append({
                "group": grp, "l1": l1, "seg": seg_obj["seg"],
                "track_key": f"{l1}/{seg_obj['seg']}",
                "codes": codes, "biz_notes": seg_obj.get("biz_notes", {}),
            })
            for c, note in seg_obj.get("biz_notes", {}).items():
                biz_map.setdefault(str(c).zfill(6), note)
    return tracks, biz_map

def load_stock_names() -> dict[str, str]:
    names: dict[str, str] = {}
    with sqlite3.connect(f"file:{NOTICES_DB}?mode=ro", uri=True) as con:
        rows = con.execute(
            "SELECT sec_code, sec_name FROM notices WHERE sec_code IS NOT NULL AND sec_name IS NOT NULL "
            "GROUP BY sec_code HAVING MAX(pub_ts_ms)"
        ).fetchall()
        for c, n in rows:
            names[str(c).zfill(6)] = str(n).strip()
    ep = pd.read_parquet(PREANN_PATH, columns=["SECURITY_CODE", "SECURITY_NAME_ABBR"]).drop_duplicates("SECURITY_CODE", keep="last")
    for c, n in zip(ep["SECURITY_CODE"], ep["SECURITY_NAME_ABBR"]):
        if pd.notna(c) and pd.notna(n):
            names.setdefault(str(c).zfill(6), str(n).strip())
    return names

def board_type(code6: str) -> str:
    if code6.startswith(("300", "301", "688", "689")):
        return "20cm"
    if code6.startswith(("8", "4", "920")):
        return "30cm_BJ"
    return "10cm"

def mcap_tier(mcap_yi: float) -> str:
    if pd.isna(mcap_yi) or mcap_yi <= 0:
        return "未知"
    if mcap_yi < 50:
        return "<50亿"
    if mcap_yi < 150:
        return "50至150亿"
    if mcap_yi < 500:
        return "150至500亿"
    return ">=500亿"

def load_daily_panel(codes_set: set[str], start_date: str = "2020-06-01") -> pd.DataFrame:
    df = pd.read_parquet(
        DAILY_PATH,
        columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn"],
    )
    df = df[df["date"] >= pd.Timestamp(start_date)].copy()
    df["code6"] = df["ticker"].str.slice(0, 6)
    df = df[df["code6"].isin(codes_set)].copy()
    df.sort_values(["code6", "date"], inplace=True)
    return df
