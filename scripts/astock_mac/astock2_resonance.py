# -*- coding: utf-8 -*-
"""astock_mac.astock2_resonance — 严守零未来函数与降级保护的 astock2 221 细池排名只读接入层。"""
from __future__ import annotations

from collections import defaultdict
import datetime as dt
import json
from pathlib import Path
import sys
from typing import Any

from cn_trading_calendar import cn_trading_days_between

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported!"

SIM_DIR = Path(__file__).resolve().parent.parent.parent
L3_POOLS_JSON = SIM_DIR / "data" / "mainline_master" / "l3_core_pools_latest.json"
PROD_ANALYST_DIR = SIM_DIR / "backtests_astock2" / "l3_track_analyst_prod"
RD076_CACHE_PATH = SIM_DIR / "backtests_astock2" / "rd076_full_2y_daily_track_analyst_20261216" / "rd076_validation_cache.jsonl"
RD075_CACHE_PATH = SIM_DIR / "backtests_astock2" / "rd075_consecutive_top2_2y_20261215" / "rd075_validation_cache.jsonl"
RD074_CACHE_PATH = SIM_DIR / "backtests_astock2" / "rd074_dual_table_allnews_20261215" / "rd074_validation_cache.jsonl"

MAX_LAG_TRADING_DAYS = 2

TECH10_L1 = frozenset({
    "海外AI算力与光模块", "国产算力与华为昇腾", "半导体设备材料与先进封装", "存储芯片与国产IC",
    "DeepSeek与AI大模型应用", "消费电子果链与AI端侧", "量子计算与网络安全",
    "人形机器人与具身智能", "商业航天与卫星互联网", "低空经济与eVTOL",
})
EV4_L1 = frozenset({"固态电池与锂电材料", "光伏与风电", "储能与电网出海", "可控核聚变与核电"})
TABLE_A_L1 = TECH10_L1 | EV4_L1


def _empty_result(
    sig_date: str,
    *,
    status: str = "MISSING_GRACEFUL",
    as_of_date: str = "",
    lag_trading_days: int | None = None,
    stale: bool = False,
    source: str = "",
    error: str = "",
) -> dict[str, Any]:
    return {
        "status": status,
        "sig_date": sig_date,
        "as_of_date": as_of_date,
        "lag_trading_days": lag_trading_days,
        "stale": stale,
        "source": source,
        "top2_tracks": [],
        "ai_top2_codes": set(),
        "ai_top2_tech_codes": set(),
        "track_meta_by_code": {},
        "error": error,
    }


def _normalize_iso_date(raw: str) -> str:
    s = str(raw or "").strip()[:10]
    if len(s) != 10:
        return ""
    try:
        return dt.date.fromisoformat(s).isoformat()
    except ValueError:
        return ""


def load_l3_mapping(
    l3_pools_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Load audited 221 L3 pools and return (l3_info_by_id, code6_to_l3_ids)."""
    path = Path(l3_pools_path) if l3_pools_path is not None else L3_POOLS_JSON
    if not path.exists():
        raise FileNotFoundError(f"missing L3 pools json: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    l1_segments = raw.get("l1_segments")
    if not isinstance(l1_segments, dict):
        raise ValueError(f"invalid L3 pools schema in {path}")
    l3_info: dict[str, dict[str, Any]] = {}
    code_to_l3: dict[str, list[str]] = defaultdict(list)
    idx = 1
    for l1_name, arr in l1_segments.items():
        if not isinstance(arr, list):
            continue
        for item in arr:
            if not isinstance(item, dict):
                continue
            lid = f"L3_{idx:03d}"
            codes = list(dict.fromkeys(str(c).strip().split(".")[0].zfill(6) for c in (item.get("codes") or []) if str(c).strip()))
            l3_info[lid] = {
                "id": lid,
                "l1": str(l1_name).strip(),
                "l3": str(item.get("seg") or "").strip(),
                "is_table_a": str(l1_name).strip() in TABLE_A_L1,
                "is_tech10": str(l1_name).strip() in TECH10_L1,
                "codes": codes,
            }
            for c in codes:
                code_to_l3[c].append(lid)
            idx += 1
    return l3_info, dict(code_to_l3)


def _extract_bullish_ids(raw_list: Any) -> list[str]:
    if not isinstance(raw_list, list):
        return []
    out: list[str] = []
    for item in raw_list:
        if isinstance(item, dict):
            lid = str(item.get("id") or "").strip()
        else:
            lid = str(item or "").strip()
        if lid and lid not in out:
            out.append(lid)
    return out


def _select_pit_ranking_record(
    sig_dt: str,
    prod_dir: Path,
    cache_specs: tuple[tuple[Path, float, str], ...],
) -> tuple[str, list[str], str]:
    """Select the newest PIT astock2 ranking record with trade_date <= sig_dt."""
    best_key: tuple[str, float] | None = None
    best_tracks: list[str] = []
    best_source = ""

    def _consider(dt_raw: Any, prio: float, tracks: list[str], source: str) -> None:
        nonlocal best_key, best_tracks, best_source
        rec_dt = _normalize_iso_date(str(dt_raw or ""))
        if not rec_dt or rec_dt > sig_dt or not tracks:
            return
        cand_key = (rec_dt, prio)
        if best_key is None or cand_key > best_key:
            best_key = cand_key
            best_tracks = list(tracks)
            best_source = source

    # 1. Production archive/*.json & latest_l3_track_state.json
    if prod_dir.exists():
        prod_files: list[Path] = []
        arch_dir = prod_dir / "archive"
        if arch_dir.exists():
            prod_files.extend(sorted(arch_dir.glob("*.json")))
        latest_p = prod_dir / "latest_l3_track_state.json"
        if latest_p.exists():
            prod_files.append(latest_p)
        for fp in prod_files:
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
                if not isinstance(obj, dict):
                    continue
                slot = str(obj.get("slot") or "").strip().lower()
                prio = 5.0 if slot == "morning" else (4.0 if slot == "eod" else 3.5)
                tracks = _extract_bullish_ids(obj.get("bullish_tracks"))
                _consider(obj.get("trade_date"), prio, tracks, f"prod:{fp.name}")
            except Exception as exc:
                print(f"[WARN_ASTOCK2_PIT] unreadable {fp}: {type(exc).__name__}:{exc}", file=sys.stderr)

        # 2. Production daily_picks_ledger.jsonl
        ledger_p = prod_dir / "daily_picks_ledger.jsonl"
        if ledger_p.exists():
            try:
                for ln in ledger_p.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    try:
                        rec = json.loads(ln)
                    except Exception as exc_ln:
                        print(f"[WARN_ASTOCK2_PIT] corrupt ledger line in {ledger_p}: {type(exc_ln).__name__}", file=sys.stderr)
                        continue
                    if not isinstance(rec, dict):
                        continue
                    slot = str(rec.get("slot") or "").strip().lower()
                    prio = 3.0 if slot == "morning" else (2.0 if slot == "eod" else 1.0)
                    tracks = _extract_bullish_ids(rec.get("bullish_tracks") or rec.get("bullish"))
                    _consider(rec.get("trade_date"), prio, tracks, f"ledger:{slot or 'unknown'}")
            except Exception as exc:
                print(f"[WARN_ASTOCK2_PIT] unreadable {ledger_p}: {type(exc).__name__}:{exc}", file=sys.stderr)

    # 3. Historical validation caches (rd076 > rd075 > rd074)
    for c_path, c_prio, c_tag in cache_specs:
        if not c_path.exists():
            continue
        try:
            for ln in c_path.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except Exception as exc_ln:
                    print(f"[WARN_ASTOCK2_PIT] corrupt cache line in {c_path}: {type(exc_ln).__name__}", file=sys.stderr)
                    continue
                if not isinstance(rec, dict):
                    continue
                parsed = rec.get("parsed") if isinstance(rec.get("parsed"), dict) else {}
                tracks = _extract_bullish_ids(parsed.get("bullish_tracks") or rec.get("bullish_tracks"))
                _consider(rec.get("trade_date"), c_prio, tracks, c_tag)
        except Exception as exc:
            print(f"[WARN_ASTOCK2_PIT] unreadable {c_path}: {type(exc).__name__}:{exc}", file=sys.stderr)

    if best_key is None:
        return "", [], ""
    return best_key[0], best_tracks, best_source


def _compute_trading_lag(as_of_date: str, sig_date: str) -> int | None:
    if not as_of_date or not sig_date:
        return None
    if as_of_date >= sig_date:
        return 0
    days = cn_trading_days_between(as_of_date, sig_date)
    return sum(1 for d in days if d > as_of_date)


def load_astock2_top2_pit(
    sig_date: str,
    *,
    l3_pools_path: Path | None = None,
    prod_dir: Path | None = None,
    rd076_cache_path: Path | None = None,
    rd075_cache_path: Path | None = None,
    rd074_cache_path: Path | None = None,
    max_lag_trading_days: int = MAX_LAG_TRADING_DAYS,
) -> dict[str, Any]:
    """Load strictly PIT (<= sig_date) astock2 AI Top 2 tracks & stock sets with graceful fallback."""
    sig_dt = _normalize_iso_date(sig_date)
    if not sig_dt:
        return _empty_result(str(sig_date or ""), status="MISSING_GRACEFUL", error="empty_or_invalid_sig_date")

    try:
        l3_info, _ = load_l3_mapping(l3_pools_path=l3_pools_path)
    except Exception as exc_l3:
        print(f"[WARN_ASTOCK2_PIT] L3 mapping unavailable: {type(exc_l3).__name__}:{exc_l3}", file=sys.stderr)
        return _empty_result(sig_dt, status="MISSING_GRACEFUL", error=f"l3_mapping_error:{type(exc_l3).__name__}")

    eff_prod = Path(prod_dir) if prod_dir is not None else PROD_ANALYST_DIR
    cache_specs = (
        (Path(rd076_cache_path) if rd076_cache_path is not None else RD076_CACHE_PATH, 0.3, "rd076"),
        (Path(rd075_cache_path) if rd075_cache_path is not None else RD075_CACHE_PATH, 0.2, "rd075"),
        (Path(rd074_cache_path) if rd074_cache_path is not None else RD074_CACHE_PATH, 0.1, "rd074"),
    )

    as_of_dt, bullish_tracks, src_tag = _select_pit_ranking_record(sig_dt, eff_prod, cache_specs)
    if not as_of_dt or not bullish_tracks:
        return _empty_result(sig_dt, status="MISSING_GRACEFUL", error="no_pit_ranking_on_or_before_sig_date")

    lag = _compute_trading_lag(as_of_dt, sig_dt)
    if lag is not None and lag > int(max_lag_trading_days):
        return _empty_result(
            sig_dt,
            status="STALE_GRACEFUL",
            as_of_date=as_of_dt,
            lag_trading_days=lag,
            stale=True,
            source=src_tag,
            error=f"stale_lag_{lag}d_gt_{max_lag_trading_days}d",
        )

    ai_top2_codes: set[str] = set()
    ai_top2_tech_codes: set[str] = set()
    track_meta_by_code: dict[str, dict[str, Any]] = {}
    top2_tracks: list[dict[str, Any]] = []

    for ai_rk, lid in enumerate(bullish_tracks[:2], 1):
        info = l3_info.get(lid)
        if not info:
            continue
        is_tech = bool(info["is_table_a"])
        track_name = str(info["l3"])
        l1_name = str(info["l1"])
        top2_tracks.append({
            "track_id": lid,
            "track_name": track_name,
            "l1_name": l1_name,
            "ai_rank": ai_rk,
            "is_tech": is_tech,
            "code_count": len(info["codes"]),
        })
        for c6 in info["codes"]:
            ai_top2_codes.add(c6)
            if is_tech:
                ai_top2_tech_codes.add(c6)
            cur = track_meta_by_code.get(c6)
            if cur is None:
                entry: dict[str, Any] = {
                    "track_id": lid,
                    "track_name": track_name,
                    "l1_name": l1_name,
                    "ai_rank": ai_rk,
                    "is_tech": is_tech,
                }
                if is_tech:
                    entry["tech_track_id"] = lid
                    entry["tech_track_name"] = track_name
                    entry["tech_ai_rank"] = ai_rk
                track_meta_by_code[c6] = entry
            else:
                if is_tech and not cur.get("tech_track_name"):
                    cur["is_tech"] = True
                    cur["tech_track_id"] = lid
                    cur["tech_track_name"] = track_name
                    cur["tech_ai_rank"] = ai_rk

    if not top2_tracks:
        return _empty_result(
            sig_dt,
            status="MISSING_GRACEFUL",
            as_of_date=as_of_dt,
            lag_trading_days=lag,
            source=src_tag,
            error="top2_tracks_not_in_l3_mapping",
        )

    return {
        "status": "OK",
        "sig_date": sig_dt,
        "as_of_date": as_of_dt,
        "lag_trading_days": lag,
        "stale": False,
        "source": src_tag,
        "top2_tracks": top2_tracks,
        "ai_top2_codes": ai_top2_codes,
        "ai_top2_tech_codes": ai_top2_tech_codes,
        "track_meta_by_code": track_meta_by_code,
        "error": "",
    }


def pick_tech_track_meta(res_a2: dict[str, Any] | None, code6: str) -> tuple[str, int]:
    """Return (tech_track_name, ai_rank) for a code inside Table A AI Top 2."""
    c6 = str(code6 or "").strip().split(".")[0].zfill(6)
    meta = ((res_a2 or {}).get("track_meta_by_code") or {}).get(c6) or {}
    t_name = str(meta.get("tech_track_name") or meta.get("track_name") or "").strip()
    t_rank = int(meta.get("tech_ai_rank") or meta.get("ai_rank") or 2)
    return t_name, t_rank


def annotate_stock_astock2_track(
    code6: str,
    sig_date: str = "",
    *,
    l3_pools_path: Path | None = None,
    prod_dir: Path | None = None,
) -> dict[str, Any]:
    """PIT check whether a 5-board (or any) stock belongs to astock2's 221 real industry L3 pool & its AI rank."""
    c6 = str(code6 or "").strip().split(".")[0].zfill(6)
    sig_dt = _normalize_iso_date(sig_date) or dt.date.today().isoformat()
    try:
        l3_info, code_to_l3 = load_l3_mapping(l3_pools_path=l3_pools_path)
    except Exception as exc:
        return {
            "code6": c6, "in_l3": False, "l3_tracks": [], "ai_rank": None,
            "is_tech": False, "as_of_date": "",
            "label": f"astock2赛道表读取异常({type(exc).__name__})",
        }
    lids = code_to_l3.get(c6, [])
    if not lids:
        return {
            "code6": c6, "in_l3": False, "l3_tracks": [], "ai_rank": None,
            "is_tech": False, "as_of_date": sig_dt,
            "label": "不在astock2核心赛道池(防纯概念/玄学, 推送前需问astock2核实)",
        }

    eff_prod = Path(prod_dir) if prod_dir is not None else PROD_ANALYST_DIR
    cache_specs = (
        (RD076_CACHE_PATH, 0.3, "rd076"),
        (RD075_CACHE_PATH, 0.2, "rd075"),
        (RD074_CACHE_PATH, 0.1, "rd074"),
    )
    as_of_dt, bullish_tracks, _ = _select_pit_ranking_record(sig_dt, eff_prod, cache_specs)
    rank_map = {lid: rk for rk, lid in enumerate(bullish_tracks, 1)}

    tracks_desc: list[str] = []
    best_rank: int | None = None
    best_track = ""
    is_tech = False
    for lid in lids:
        info = l3_info.get(lid)
        if not info:
            continue
        is_tech = is_tech or bool(info.get("is_table_a"))
        tname = f"{info['l1']}/{info['l3']}" if info.get("l3") else str(info.get("l1") or lid)
        tracks_desc.append(tname)
        rk = rank_map.get(lid)
        if rk is not None and (best_rank is None or rk < best_rank):
            best_rank = rk
            best_track = tname

    primary = best_track or (tracks_desc[0] if tracks_desc else lids[0])
    rk_s = f"AI排#{best_rank}" if best_rank is not None else "未入当日AI前排"
    label = f"astock2实赛道[{primary} | {rk_s}]"
    return {
        "code6": c6,
        "in_l3": True,
        "l3_tracks": tracks_desc[:3],
        "ai_rank": best_rank,
        "is_tech": is_tech,
        "as_of_date": as_of_dt or sig_dt,
        "label": label,
    }
