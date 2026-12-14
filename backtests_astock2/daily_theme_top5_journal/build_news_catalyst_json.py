#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""build_news_catalyst_json.py — 盘后主线与新闻催化摘要 JSON 生成器 (严格 PIT, <5s).

输入(全部容错降级, 严格 <= target_date):
1. scan_1502_YYYYMMDD.json (回退 scan_0925_YYYYMMDD.json)
2. zsxq_pit_upgrade_20261204/_cleaned_zsxq_pit.parquet (+ 当日 zsxq_daily_md 增量补齐)
3. policy_polymarket_v1/live_polymarket_board_YYYYMMDD.json + master_events_v2_latest.parquet
4. ~/.claude/nexus/truth/macro/_history/consensus_YYYY-MM-DD.json
5. backtests_astock/v3_long_term_strategy/latest_eod_report.json
6. data/local_stock_theme_master.parquet

输出(原子写入):
- news_catalyst_YYYYMMDD.json
- latest_news_catalyst.json

硬禁令: 严禁 import yfinance (D12); 零财务估值参数; 零 fund_cnt_qoq; 不触碰实盘状态文件。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
JOURNAL_DIR = SIM / "backtests_astock2" / "daily_theme_top5_journal"
ZSXQ_PIT_PQ = SIM / "backtests_astock2" / "zsxq_pit_upgrade_20261204" / "_cleaned_zsxq_pit.parquet"
ZSXQ_MD_DIR = SIM / "backtests_astock" / "v3_long_term_strategy" / "_live_cache" / "zsxq_daily_md"
POLICY_DIR = ROOT / "output" / "csrc_policy_100factors_20261114" / "policy_polymarket_v1"
POLICY_MASTER_PQ = POLICY_DIR / "master_events_v2_latest.parquet"
MACRO_HIST_DIR = Path.home() / ".claude" / "nexus" / "truth" / "macro" / "_history"
EOD_REPORT_JSON = SIM / "backtests_astock" / "v3_long_term_strategy" / "latest_eod_report.json"
STOCK_MASTER_PQ = SIM / "data" / "local_stock_theme_master.parquet"

TD_DIR = SIM / "backtests_astock2" / "v4_wave0_data_builders"
ZSXQ_MOD_DIR = SIM / "backtests_astock2" / "zsxq_pit_upgrade_20261204"
for _p in (str(TD_DIR), str(ZSXQ_MOD_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w0_3_theme_dictionary as td  # noqa: E402
import zsxq_common as zc  # noqa: E402

CST_TZ = timezone(timedelta(hours=8))
FORBIDDEN_KEYS = frozenset({
    "pe", "pb", "ps", "peg", "pe_ttm", "fwd_pe", "fwd_ps", "mkt_cap", "market_cap",
    "total_mv", "circ_mv", "fund_cnt_qoq", "target_price", "ev_ebitda",
})
_EMOJI_RX = re.compile(r"[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]+")
_WS_RX = re.compile(r"[\s\u00a0\u2800\u3000]+")


def _norm_dates(raw: str | None) -> tuple[str, str]:
    if not raw:
        dt = datetime.now(CST_TZ)
        return dt.strftime("%Y%m%d"), dt.strftime("%Y-%m-%d")
    s = str(raw).strip().replace("-", "")
    if len(s) != 8 or not s.isdigit():
        raise ValueError(f"Invalid --date {raw!r}, expected YYYYMMDD")
    return s, f"{s[:4]}-{s[4:6]}-{s[6:8]}"


_UNICODE_TAG_RX = re.compile(r"\[Unicode=U[0-9A-Fa-f]+\]")
_RISK_KW_RX = re.compile(
    r"解禁|减持|立案|退市|警示|监管|关注函|问询函|停牌|异动|预亏|亏损|下修|违约|调查|处罚|冻结|不具备|诉讼|关停|暴雷|造假|终止"
)


def _clean_snippet(text: str, max_len: int = 120) -> str:
    s = _UNICODE_TAG_RX.sub(" ", text or "")
    s = _EMOJI_RX.sub(" ", s)
    s = _WS_RX.sub(" ", s).strip()
    s = s.replace("—", " ").replace("--", " ")
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


def _atomic_write_json(path: Path, data: Any) -> None:
    _v3_dir = str(Path(__file__).resolve().parents[2] / "backtests_astock/v3_long_term_strategy")
    if _v3_dir not in sys.path:
        sys.path.insert(0, _v3_dir)
    from _atomic_io import atomic_write_json as _awj
    _awj(path, data, indent=2)


def load_stock_master() -> tuple[dict[str, dict[str, str]], dict[str, str], re.Pattern[str] | None, set[str]]:
    if not STOCK_MASTER_PQ.exists():
        return {}, {}, None, set()
    df = pd.read_parquet(STOCK_MASTER_PQ, columns=["code6", "name", "primary_theme", "secondary_themes", "sw1", "sw2"])
    stock_map: dict[str, dict[str, str]] = {}
    name_to_code: dict[str, str] = {}
    broker_codes: set[str] = set()
    name_counts: Counter[str] = Counter()
    rows = []
    for r in df.itertuples(index=False):
        c6 = str(r.code6 or "").strip().zfill(6)
        nm = str(r.name or "").strip()
        if not c6 or c6 == "000000":
            continue
        sw2 = str(r.sw2 or "").strip()
        if sw2 == "证券Ⅱ":
            broker_codes.add(c6)
        stock_map[c6] = {
            "name": nm,
            "sw1": str(r.sw1 or "").strip(),
            "sw2": sw2,
            "primary_theme": str(r.primary_theme or "").strip(),
            "secondary_themes": str(r.secondary_themes or "").strip(),
        }
        if nm:
            name_counts[nm] += 1
            rows.append((c6, nm))
    for c6, nm in rows:
        if (
            name_counts[nm] == 1
            and len(nm) >= 2
            and not nm.startswith(("ST", "*ST"))
            and nm not in td.STOCK_NAME_BLACKLIST
            and c6 not in zc.HARD_BLACKLIST_CODES
            and c6 not in zc.DATA_VENDOR_CODES
            and c6 not in broker_codes
        ):
            name_to_code[nm] = c6
    names_sorted = sorted(name_to_code.keys(), key=len, reverse=True)
    name_rx = re.compile("|".join(re.escape(n) for n in names_sorted)) if names_sorted else None
    return stock_map, name_to_code, name_rx, broker_codes


def load_scan_json(ymd: str, iso_date: str) -> tuple[str, dict[str, Any]]:
    for slot in ("1502", "0925"):
        p = JOURNAL_DIR / f"scan_{slot}_{ymd}.json"
        if p.exists():
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                meta = obj.get("meta") or {}
                d_str = str(meta.get("iso_date") or iso_date)
                if d_str <= iso_date:
                    return f"{d_str} (slot={slot}, stocks={meta.get('stock_count', 0)})", obj
            except Exception:
                continue
    return "missing", {}


def load_macro_consensus(iso_date: str) -> tuple[str, dict[str, Any]]:
    if not MACRO_HIST_DIR.exists():
        return "missing", {}
    exact = MACRO_HIST_DIR / f"consensus_{iso_date}.json"
    target_path: Path | None = exact if exact.exists() else None
    used_date = iso_date
    if target_path is None:
        min_dt = (datetime.strptime(iso_date, "%Y-%m-%d") - timedelta(days=3)).strftime("%Y-%m-%d")
        cands = []
        for p in MACRO_HIST_DIR.glob("consensus_*.json"):
            dt_s = p.stem.replace("consensus_", "")
            if min_dt <= dt_s <= iso_date:
                cands.append((dt_s, p))
        if cands:
            cands.sort(key=lambda x: x[0], reverse=True)
            used_date, target_path = cands[0]
    if target_path is None:
        return "missing", {}
    try:
        obj = json.loads(target_path.read_text(encoding="utf-8"))
        fresh = f"{used_date} ({obj.get('added_at', '')[:16]})"
        return fresh, obj
    except Exception:
        return "error", {}


def load_eod_report(iso_date: str) -> tuple[str, dict[str, Any]]:
    if not EOD_REPORT_JSON.exists():
        return "missing", {}
    try:
        obj = json.loads(EOD_REPORT_JSON.read_text(encoding="utf-8"))
        as_of = str(obj.get("as_of_date") or "")[:10]
        if not as_of or as_of > iso_date:
            return f"stale_or_future({as_of})", {}
        p_buys = []
        for pb in (obj.get("pending_buys") or [])[:3]:
            p_buys.append({
                "slot": pb.get("slot"),
                "code6": str(pb.get("code") or "").zfill(6),
                "name": str(pb.get("name") or ""),
                "sw1": str(pb.get("sw1") or ""),
                "sw2": str(pb.get("sw2") or ""),
                "strat": str(pb.get("strat") or ""),
                "strategy_cn": str(pb.get("strategy_cn") or ""),
                "score": pb.get("score"),
                "thr": pb.get("thr"),
                "passed": bool(pb.get("passed", False)),
                "hold_days": pb.get("hold_days"),
            })
        overlay = []
        for ov in (obj.get("buwen_macro_overlay") or []):
            overlay.append({
                "code6": str(ov.get("code") or "").zfill(6),
                "name": str(ov.get("name") or ""),
                "buwen_macro_delta": ov.get("buwen_macro_delta"),
                "buwen_reason": _clean_snippet(str(ov.get("buwen_reason") or ""), 120),
            })
        return as_of, {
            "as_of_date": as_of,
            "broad_index_ma60": obj.get("broad_index_ma60") or {},
            "policy_counter_gate": obj.get("policy_counter_gate"),
            "macro_gates": obj.get("macro_gates") or {},
            "pending_buys_top3": p_buys,
            "buwen_macro_overlay": overlay,
        }
    except Exception:
        return "error", {}


def load_policy_feeds(ymd: str, iso_date: str) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    board_data: dict[str, Any] = {}
    board_date = ""
    if POLICY_DIR.exists():
        exact = POLICY_DIR / f"live_polymarket_board_{ymd}.json"
        board_path: Path | None = exact if exact.exists() else None
        if board_path is None:
            cands = []
            for p in POLICY_DIR.glob("live_polymarket_board_*.json"):
                ds = p.stem.replace("live_polymarket_board_", "")
                if ds.isdigit() and len(ds) == 8 and ds <= ymd:
                    cands.append((ds, p))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                board_path = cands[0][1]
        if board_path is not None:
            try:
                bobj = json.loads(board_path.read_text(encoding="utf-8"))
                b_as_of = str(bobj.get("as_of_date") or "")[:10]
                if not b_as_of or b_as_of <= iso_date:
                    board_date = b_as_of or iso_date
                    snap = bobj.get("market_snapshot") or {}
                    board_data["market_snapshot"] = {
                        k: v for k, v in snap.items() if str(k).lower() not in FORBIDDEN_KEYS
                    }
                    contracts = []
                    for c in (bobj.get("live_contracts") or [])[:8]:
                        contracts.append({
                            "contract_id": c.get("contract_id"),
                            "track": c.get("track"),
                            "question": _clean_snippet(str(c.get("question") or ""), 100),
                            "deadline": c.get("deadline"),
                            "model_prob_pct": c.get("model_prob_pct"),
                            "model_verdict": c.get("model_verdict"),
                        })
                    board_data["live_contracts_summary"] = contracts
            except Exception:
                pass

    events: list[dict[str, Any]] = []
    max_ev_date = ""
    if POLICY_MASTER_PQ.exists():
        try:
            cols = [
                "master_id", "event_date", "authority_level", "action_verb_stage",
                "speaker_or_body", "title_or_occasion", "named_sectors_joined",
                "hard_levers_joined", "market_rescue_signal", "liquidity_long_term_capital",
                "tech_innovation_support", "ma_restructuring_support",
                "speculation_fraud_crackdown", "quant_short_selling_tightening",
                "share_reduction_crackdown",
            ]
            min_5d = (datetime.strptime(iso_date, "%Y-%m-%d") - timedelta(days=5)).strftime("%Y-%m-%d")
            df_p = pq.read_table(
                POLICY_MASTER_PQ,
                columns=cols,
                filters=[("event_date", "<=", iso_date)],
            ).to_pandas()
            if not df_p.empty:
                df_p["event_date_s"] = df_p["event_date"].astype(str).str[:10]
                max_ev_date = str(df_p["event_date_s"].max())
                sub_p = df_p[df_p["event_date_s"] >= min_5d].copy()
                sub_p["_imp"] = (
                    sub_p["market_rescue_signal"].fillna(0).abs()
                    + sub_p["liquidity_long_term_capital"].fillna(0).abs()
                    + sub_p["tech_innovation_support"].fillna(0).abs()
                    + sub_p["ma_restructuring_support"].fillna(0).abs()
                    + sub_p["speculation_fraud_crackdown"].fillna(0).abs()
                )
                sub_p = sub_p.sort_values(
                    ["event_date_s", "_imp", "authority_level"], ascending=[False, False, True]
                )
                seen_sigs: set[tuple[str, str, str]] = set()
                for r in sub_p.itertuples(index=False):
                    title = str(r.title_or_occasion or "").strip()
                    dt_s = str(r.event_date_s)
                    auth = str(r.authority_level or "")
                    norm_t = re.sub(r"^(?:新华社消息丨|新华社丨|中国证监会|证监会|上交所：|深交所)[：:\s]*", "", title)
                    core = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", norm_t)[:14]
                    sig = (dt_s, auth, core[:6])
                    if sig in seen_sigs:
                        continue
                    seen_sigs.add(sig)
                    rescue = int(r.market_rescue_signal or 0)
                    liq = int(r.liquidity_long_term_capital or 0)
                    tech = int(r.tech_innovation_support or 0)
                    ma_s = int(r.ma_restructuring_support or 0)
                    crack = int(r.speculation_fraud_crackdown or 0) + int(r.quant_short_selling_tightening or 0) + int(r.share_reduction_crackdown or 0)
                    domains = []
                    if rescue > 0:
                        domains.append("稳市救市")
                    elif rescue < 0:
                        domains.append("监管降温")
                    if liq > 0:
                        domains.append("流动性/长钱")
                    if tech > 0:
                        domains.append("科技创新支持")
                    if ma_s > 0:
                        domains.append("并购重组")
                    if crack > 0:
                        domains.append("严打违规/炒作")
                    if not domains:
                        domains.append(str(r.action_verb_stage or "政策跟踪"))
                    sectors = [s.strip() for s in str(r.named_sectors_joined or "").split(",") if s.strip()]
                    sent = "bullish" if (rescue > 0 or liq > 0 or tech > 0) else ("bearish" if (rescue < 0 or crack > 0) else "neutral")
                    ev_type = "risk" if (rescue < 0 or crack > 0) else "policy_macro"
                    events.append({
                        "source": "policy",
                        "event_type": ev_type,
                        "sentiment": sent,
                        "timestamp": dt_s,
                        "title_snippet": _clean_snippet(f"[{dt_s} {r.speaker_or_body}] {title}", 120),
                        "tickers": [],
                        "themes": list(dict.fromkeys(sectors + domains)),
                        "_domains": domains,
                    })
        except Exception:
            pass

    fresh_str = max_ev_date or board_date or "missing"
    if board_date and max_ev_date and board_date != max_ev_date:
        fresh_str = f"{max_ev_date} (board={board_date})"
    return fresh_str, board_data, events


def _extract_stock_risk_reason(full_text: str, code6: str, name: str) -> str:
    lines = [ln.strip() for ln in (full_text or "").splitlines() if ln.strip()]
    for idx, ln in enumerate(lines):
        if (name and name in ln) or (code6 and code6 in ln):
            parts = []
            if ln != name:
                parts.append(ln)
            for j in range(idx + 1, min(idx + 3, len(lines))):
                nxt = lines[j]
                if len(nxt) <= 6 and not _RISK_KW_RX.search(nxt):
                    break
                parts.append(nxt)
                if _RISK_KW_RX.search(nxt) and len(" ".join(parts)) >= 24:
                    break
            cleaned = re.sub(r"^(?:股票简称|主要内容|类别)\s*", "", " ".join(parts)).strip()
            return _clean_snippet(cleaned, 115)
    return "知识星球避雷/风险提示"


def _infer_md_sentiment(text: str, is_risk: bool, is_ph: bool, is_oc: bool) -> str:
    if is_risk:
        return "risk_alert"
    head = (text or "")[:350]
    neg_hits = len(re.findall(r"裂痕|下调|放缓|承压|利空|下跌|衰退|风险|跌停|下滑|见顶|终止|警示", head))
    pos_hits = len(re.findall(r"涨价|缺货|供不应求|中标|大单|订单|超预期|推荐|受益|国产替代|突破|景气|上调|新高", head))
    if neg_hits >= 2 and neg_hits > pos_hits:
        return "bearish"
    if is_ph or is_oc or pos_hits >= 2:
        return "bullish"
    return "neutral"


def _parse_supplemental_md(
    md_path: Path,
    iso_date: str,
    min_after_time: str,
    seen_norms: set[str],
    stock_map: dict[str, dict[str, str]],
    name_to_code: dict[str, str],
    name_rx: re.Pattern[str] | None,
    broker_codes: set[str],
) -> list[dict[str, Any]]:
    if not md_path.exists():
        return []
    txt = md_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"\n---\n", txt)
    rows: list[dict[str, Any]] = []
    hdr_rx = re.compile(r"^##\s+\d+\.\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s*\|\s*([^\n]+)", re.M)
    for blk in blocks:
        m = hdr_rx.search(blk)
        if not m:
            continue
        ts, author = m.group(1).strip(), m.group(2).strip()
        if ts[:10] != iso_date or (min_after_time and ts <= min_after_time):
            continue
        body = blk[m.end():].strip()
        if not body or body == "「图片」":
            continue
        st = zc.strip_broker_and_sources(body)
        nt = zc.RE_NORM_STRIP.sub("", st if len(st) >= 16 else body)[:240]
        if len(nt) < 8 or (zc.RE_AD_SPAM.search(body) and len(nt) < 120):
            continue
        if zc.RE_RECAP_HEAD.search(body[:180]):
            continue
        norm_key = nt[:32]
        if norm_key in seen_norms:
            continue
        seen_norms.add(norm_key)

        ft_no_disc = re.split(r"(?:\n|\s)(?:【?风险提示】?[:：]?|免责声明[:：]?)", body, maxsplit=1)[0]
        rk_tbl = ("避雷针" in body) or body.lstrip().startswith("今日避雷")
        rk_hit = bool(zc.RE_STOCK_RISK.search(ft_no_disc[:300])) or rk_tbl
        macro_only = bool(zc.RE_MACRO_RISK_ONLY.search(ft_no_disc[:400])) and not rk_tbl
        is_risk = rk_hit and not macro_only

        st_head = st[:700]
        st_no_neg = zc._RE_NEG_HIKE.sub(" ", st_head)
        is_ph = bool(zc.RE_PRICE_HIKE.search(st_no_neg)) and not is_risk
        is_oc = bool(zc.RE_ORDER_CAT.search(st_head)) and not is_risk
        is_pol = bool(re.search(r"政治局|国务院|证监会|央行|工信部|发改委|财政部|部委|出口管制|政策", body[:260]))
        is_min = author in zc.MINUTES_AUTHORS
        is_brk = author in zc.REPORT_AUTHORS
        is_fls = author in zc.FLASH_AUTHORS

        codes: list[str] = []
        seen_c: set[str] = set()
        for c6 in zc.RE_CODE6_ANY.findall(body):
            if c6 in stock_map and c6 not in zc.HARD_BLACKLIST_CODES and c6 not in broker_codes and c6 not in seen_c:
                seen_c.add(c6)
                codes.append(c6)
        if name_rx is not None:
            for nm in name_rx.findall(st[:1800]):
                c6 = name_to_code.get(nm)
                if c6 and c6 not in seen_c:
                    seen_c.add(c6)
                    codes.append(c6)

        sent = _infer_md_sentiment(body, is_risk, is_ph, is_oc)
        rows.append({
            "parsed_time": ts,
            "author": author,
            "sentiment": sent,
            "is_policy_macro": is_pol,
            "is_price_hike": is_ph,
            "is_order_cat": is_oc,
            "is_flash": is_fls,
            "is_broker_report": is_brk,
            "is_minutes": is_min,
            "is_stock_risk": is_risk,
            "tickers": codes[:15],
            "risk_tickers": codes[:25] if is_risk else [],
            "full_text": body[:3000],
            "stripped_text": st[:2500],
            "from_md": True,
        })
    return rows


def _pick_zsxq_event_type(r: dict[str, Any]) -> str:
    if r["is_stock_risk"]:
        return "risk"
    if r["is_price_hike"]:
        return "price_hike"
    if r["is_order_cat"]:
        return "order_cat"
    if r["is_policy_macro"]:
        return "policy_macro"
    if r["is_flash"]:
        return "flash"
    if r["is_minutes"] or r["is_broker_report"]:
        return "minutes"
    return "flash"


def _zsxq_priority(r: dict[str, Any]) -> tuple[int, int, int, str]:
    ev_t = _pick_zsxq_event_type(r)
    w_map = {"policy_macro": 6, "price_hike": 5, "order_cat": 5, "risk": 4, "flash": 3, "minutes": 2}
    sent_w = 2 if r["sentiment"] in ("bullish", "bearish", "risk_alert") else 0
    tk_w = 2 if r["tickers"] else 0
    return (w_map.get(ev_t, 1) + sent_w + tk_w, len(r["tickers"]), 1 if r["from_md"] else 0, r["parsed_time"])


def load_zsxq_feeds(
    iso_date: str,
    stock_map: dict[str, dict[str, str]],
    name_to_code: dict[str, str],
    name_rx: re.Pattern[str] | None,
    broker_codes: set[str],
    sub_rx: dict[str, re.Pattern[str]],
    sub_names: dict[str, str],
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    seen_norms: set[str] = set()
    max_pq_time_today = ""
    pq_count = 0

    if ZSXQ_PIT_PQ.exists():
        try:
            min_7d = (datetime.strptime(iso_date, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")
            cols = [
                "date", "parsed_time", "eod_trade_date", "author", "sentiment",
                "is_empty_or_ad", "is_recap", "is_minutes", "is_broker_report",
                "is_flash", "is_price_hike", "is_order_cat", "is_policy_macro",
                "is_stock_risk", "pit_listed_tickers", "risk_tickers",
                "dedup_cluster_id", "is_cluster_head", "full_clean_text", "stripped_text",
            ]
            df = pq.read_table(
                ZSXQ_PIT_PQ, columns=cols,
                filters=[("date", ">=", min_7d), ("date", "<=", iso_date)],
            ).to_pandas()
            if not df.empty:
                dt_s = df["date"].astype(str).str[:10]
                eod_s = df["eod_trade_date"].fillna("").astype(str).str[:10]
                pt_s = df["parsed_time"].fillna("").astype(str)
                mask = (
                    ((eod_s == iso_date) | (dt_s == iso_date))
                    & (dt_s <= iso_date)
                    & (pt_s.str[:10] <= iso_date)
                    & (~df["is_empty_or_ad"].fillna(False))
                )
                sub = df[mask].copy()
                pq_today = pt_s[mask & (dt_s == iso_date)]
                if not pq_today.empty:
                    max_pq_time_today = str(pq_today.max())
                # Keep deduped cluster heads (plus risk posts even if not head)
                for r in sub.itertuples(index=False):
                    if bool(r.is_recap):
                        continue
                    if not bool(r.is_cluster_head) and not bool(r.is_stock_risk):
                        continue
                    st = str(r.stripped_text or "")
                    ft = str(r.full_clean_text or st)
                    nt = zc.RE_NORM_STRIP.sub("", st if len(st) >= 16 else ft)[:32]
                    if nt in seen_norms:
                        continue
                    seen_norms.add(nt)
                    tks = [c.strip().zfill(6) for c in str(r.pit_listed_tickers or "").split(",") if c.strip()]
                    rtks = [c.strip().zfill(6) for c in str(r.risk_tickers or "").split(",") if c.strip()]
                    pq_count += 1
                    records.append({
                        "parsed_time": str(r.parsed_time or dt_s),
                        "author": str(r.author or ""),
                        "sentiment": str(r.sentiment or "neutral"),
                        "is_policy_macro": bool(r.is_policy_macro),
                        "is_price_hike": bool(r.is_price_hike),
                        "is_order_cat": bool(r.is_order_cat),
                        "is_flash": bool(r.is_flash),
                        "is_broker_report": bool(r.is_broker_report),
                        "is_minutes": bool(r.is_minutes),
                        "is_stock_risk": bool(r.is_stock_risk),
                        "tickers": tks,
                        "risk_tickers": rtks,
                        "full_text": ft,
                        "stripped_text": st,
                        "from_md": False,
                    })
        except Exception:
            pass

    md_rows = _parse_supplemental_md(
        ZSXQ_MD_DIR / f"{iso_date}.md",
        iso_date, max_pq_time_today, seen_norms,
        stock_map, name_to_code, name_rx, broker_codes,
    )
    records.extend(md_rows)
    return {"records": records, "pq_count": pq_count, "md_count": len(md_rows)}


def summarize_zsxq(
    zsxq_raw: dict[str, Any],
    stock_map: dict[str, dict[str, str]],
    sub_rx: dict[str, re.Pattern[str]],
    sub_names: dict[str, str],
) -> dict[str, Any]:
    records: list[dict[str, Any]] = zsxq_raw.get("records") or []
    stock_cnt: Counter[str] = Counter()
    stock_tags: dict[str, set[str]] = defaultdict(set)
    stock_sents: dict[str, Counter[str]] = defaultdict(Counter)
    theme_cnt: Counter[str] = Counter()
    tag_counts: Counter[str] = Counter()
    risk_map: dict[str, dict[str, str]] = {}
    max_ts = ""

    enriched_events: list[tuple[tuple[int, int, int, str], dict[str, Any]]] = []
    for r in records:
        ts = str(r.get("parsed_time") or "")
        if ts > max_ts:
            max_ts = ts
        ev_type = _pick_zsxq_event_type(r)
        if r["is_price_hike"]:
            tag_counts["涨价催化"] += 1
        if r["is_order_cat"]:
            tag_counts["订单催化"] += 1
        if r["is_policy_macro"]:
            tag_counts["政策宏观"] += 1
        if r["is_stock_risk"]:
            tag_counts["避雷风险"] += 1
        if r["is_minutes"] or r["is_broker_report"]:
            tag_counts["纪要研报"] += 1

        txt_match = (r.get("stripped_text") or r.get("full_text") or "")[:1800]
        matched_themes: list[str] = []
        for tid, rx in sub_rx.items():
            if rx.search(txt_match):
                theme_cnt[tid] += 1
                matched_themes.append(sub_names.get(tid, tid))

        valid_tks = [c6 for c6 in r["tickers"] if c6 in stock_map]
        for c6 in valid_tks:
            stock_cnt[c6] += 1
            stock_sents[c6][r["sentiment"]] += 1
            if r["is_price_hike"]:
                stock_tags[c6].add("涨价催化")
            if r["is_order_cat"]:
                stock_tags[c6].add("订单催化")
            if r["is_policy_macro"]:
                stock_tags[c6].add("政策宏观")
            if r["is_minutes"] or r["is_broker_report"]:
                stock_tags[c6].add("纪要提及")
            if r["is_flash"]:
                stock_tags[c6].add("快讯催化")

        if r["is_stock_risk"]:
            cand_rk = r["risk_tickers"] or valid_tks
            ft = r.get("full_text") or ""
            for c6 in cand_rk:
                if c6 not in stock_map:
                    continue
                nm = stock_map[c6]["name"]
                if (nm and nm in ft) or (c6 in ft):
                    reason = _extract_stock_risk_reason(ft, c6, nm)
                    is_rk_tbl = ("避雷针" in ft[:120]) or ft.lstrip().startswith("今日避雷")
                    if not is_rk_tbl and not _RISK_KW_RX.search(reason):
                        continue
                    stock_tags[c6].add("避雷风险")
                    if c6 not in risk_map:
                        risk_map[c6] = {
                            "code6": c6,
                            "name": nm,
                            "reason": reason,
                        }

        # Exclude noisy OCR raw lines unless actionable; build concise title_snippet
        lines = [ln.strip() for ln in (r.get("full_text") or "").splitlines() if ln.strip()]
        head_txt = " ".join(lines[:3]) if lines else (r.get("stripped_text") or "")
        if r["is_stock_risk"] and lines and lines[0] == "今日避雷":
            head_txt = "今日避雷: " + " / ".join(lines[3:10])
        ev_obj = {
            "source": "zsxq",
            "event_type": ev_type,
            "sentiment": r["sentiment"],
            "timestamp": ts,
            "title_snippet": _clean_snippet(head_txt, 120),
            "tickers": valid_tks[:8],
            "themes": matched_themes[:5],
        }
        enriched_events.append((_zsxq_priority(r), ev_obj))

    enriched_events.sort(key=lambda x: x[0], reverse=True)
    return {
        "zsxq_max_time": max_ts,
        "pq_count": zsxq_raw.get("pq_count", 0),
        "md_count": zsxq_raw.get("md_count", 0),
        "total_dedup_posts": len(records),
        "stock_cnt": stock_cnt,
        "stock_tags": stock_tags,
        "stock_sents": stock_sents,
        "theme_cnt": theme_cnt,
        "tag_counts": tag_counts,
        "catalyst_events": [ev for _, ev in enriched_events[:22]],
        "risk_alerts": list(risk_map.values())[:25],
    }


def _build_mainline_and_sectors(
    scan_data: dict[str, Any],
    zsxq_sum: dict[str, Any],
    macro_data: dict[str, Any],
    policy_events: list[dict[str, Any]],
    stock_map: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    sub_rows = scan_data.get("sub_themes") or []
    sw2_rows = scan_data.get("sw2") or []
    z_theme_cnt: Counter[str] = zsxq_sum["theme_cnt"]
    z_stock_cnt: Counter[str] = zsxq_sum["stock_cnt"]

    ranked_subs = sorted(
        sub_rows,
        key=lambda r: (
            0 if r.get("status_tag") in ("真螺旋延续", "新催化起爆") else 1,
            -float(r.get("live_score", 0.0)),
        ),
    )
    mainline_themes: list[dict[str, Any]] = []
    for idx, r in enumerate(ranked_subs[:10], 1):
        tid = str(r.get("theme_id") or "")
        tags = [t for t in (r.get("status_tag"), r.get("zsxq_rt_quad"), r.get("t2_quadrant")) if t]
        if int(r.get("zsxq_ph_cnt") or 0) > 0:
            tags.append("涨价催化")
        if int(r.get("zsxq_oc_cnt") or 0) > 0:
            tags.append("订单催化")
        if int(r.get("zsxq_min_cnt") or 0) >= 15:
            tags.append("纪要密集")
        core_stocks = []
        for ldr in (r.get("top3_leaders") or [])[:3]:
            c6 = str(ldr.get("code") or "").zfill(6)
            core_stocks.append({
                "code6": c6,
                "name": str(ldr.get("name") or (stock_map.get(c6) or {}).get("name") or c6),
                "pct": ldr.get("pct"),
                "amt_yi": ldr.get("amt_yi"),
                "zsxq_mentions": int(z_stock_cnt.get(c6, 0)),
            })
        mainline_themes.append({
            "rank": idx,
            "theme_id": tid,
            "theme_name": str(r.get("theme_name") or tid),
            "avg_pct": r.get("avg_pct"),
            "amt_share_pct": r.get("amt_share_pct"),
            "zt_count": int(r.get("zt_count") or 0),
            "live_score": r.get("live_score"),
            "status_tag": str(r.get("status_tag") or ""),
            "zsxq_today_posts": int(z_theme_cnt.get(tid, 0)),
            "logic_tags": list(dict.fromkeys(tags)),
            "core_stocks": core_stocks,
        })

    bullish: list[dict[str, Any]] = []
    seen_bull: set[str] = set()
    for r in ranked_subs[:6]:
        if r.get("status_tag") in ("真螺旋延续", "新催化起爆"):
            nm = str(r.get("theme_name") or "")
            seen_bull.add(nm)
            bullish.append({
                "sector": nm, "layer": "SUB_THEME", "avg_pct": r.get("avg_pct"),
                "zt_count": int(r.get("zt_count") or 0), "reason": str(r.get("status_tag")),
            })
    for r in sw2_rows[:8]:
        nm = str(r.get("theme_name") or "")
        if nm not in seen_bull and (r.get("status_tag") in ("真螺旋延续", "新催化起爆") or float(r.get("avg_pct") or 0) >= 1.5):
            seen_bull.add(nm)
            bullish.append({
                "sector": nm, "layer": "SW2", "avg_pct": r.get("avg_pct"),
                "zt_count": int(r.get("zt_count") or 0), "reason": str(r.get("status_tag")),
            })
    for eng in ((macro_data.get("for_astock") or {}).get("engines") or []):
        if "起爆" in str(eng.get("stage") or "") or int(eng.get("temperature") or 0) > 0:
            for nd in (eng.get("nodes") or [])[:4]:
                if nd not in seen_bull:
                    seen_bull.add(nd)
                    bullish.append({"sector": nd, "layer": "MACRO_NODE", "avg_pct": None, "zt_count": None, "reason": str(eng.get("name"))})

    bearish: list[dict[str, Any]] = []
    seen_bear: set[str] = set()
    for r in (scan_data.get("break_alerts") or [])[:5] + (scan_data.get("cold_alerts") or [])[:6]:
        nm = str(r.get("theme_name") or "")
        if nm and nm not in seen_bear:
            seen_bear.add(nm)
            bearish.append({
                "sector": nm, "layer": str(r.get("theme_layer") or ""),
                "avg_pct": r.get("avg_pct"), "zt_count": int(r.get("zt_count") or 0),
                "reason": str(r.get("status_tag") or "分歧/冷清警报"),
            })
    weak_sw2 = sorted(sw2_rows, key=lambda r: float(r.get("avg_pct") or 0.0))
    for r in weak_sw2[:4]:
        nm = str(r.get("theme_name") or "")
        if nm and nm not in seen_bear and float(r.get("avg_pct") or 0.0) <= -1.8:
            seen_bear.add(nm)
            bearish.append({
                "sector": nm, "layer": "SW2", "avg_pct": r.get("avg_pct"),
                "zt_count": int(r.get("zt_count") or 0), "reason": "申万二级领跌",
            })

    strong_tags: list[str] = []
    for t_nm, cnt in zsxq_sum["tag_counts"].most_common(5):
        if t_nm != "避雷风险" and cnt > 0:
            strong_tags.append(f"{t_nm}({cnt})")
    for mt in mainline_themes[:5]:
        strong_tags.append(f"{mt['theme_name']}({mt['status_tag']}/{mt['zt_count']}涨停)")
    for th in (scan_data.get("ths_limit_up_top10") or [])[:3]:
        strong_tags.append(f"{th.get('tag')}({th.get('count')})")
    return mainline_themes, bullish[:12], bearish[:12], list(dict.fromkeys(strong_tags))[:12]


def _build_core_linked_stocks(
    mainline_themes: list[dict[str, Any]],
    zsxq_sum: dict[str, Any],
    eod_data: dict[str, Any],
    stock_map: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    z_cnt: Counter[str] = zsxq_sum["stock_cnt"]
    z_tags: dict[str, set[str]] = zsxq_sum["stock_tags"]
    risk_codes = {r["code6"] for r in (zsxq_sum.get("risk_alerts") or [])}
    leader_themes: dict[str, list[str]] = defaultdict(list)
    for mt in mainline_themes[:8]:
        for cs in mt.get("core_stocks") or []:
            leader_themes[cs["code6"]].append(mt["theme_name"])

    eod_codes: dict[str, str] = {}
    for pb in (eod_data.get("pending_buys_top3") or []):
        eod_codes[pb["code6"]] = f"EOD候选({pb.get('strat', '')})"
    for ov in (eod_data.get("buwen_macro_overlay") or []):
        eod_codes.setdefault(ov["code6"], "EOD覆盖池")

    all_cands = set(leader_themes.keys()) | set(eod_codes.keys()) | {c for c, _ in z_cnt.most_common(60)} | risk_codes
    rows: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []
    for c6 in all_cands:
        if c6 not in stock_map:
            continue
        meta = stock_map[c6]
        cnt = int(z_cnt.get(c6, 0))
        tags = sorted(z_tags.get(c6, set()))
        if c6 in leader_themes:
            tags.append("主线龙头")
        if c6 in eod_codes:
            tags.append(eod_codes[c6])
        is_risk = c6 in risk_codes
        has_hard_cat = any(t in tags for t in ("涨价催化", "订单催化", "政策宏观"))
        is_strong = (not is_risk) and ((cnt >= 2 and has_hard_cat) or (c6 in leader_themes and cnt >= 1) or cnt >= 4)
        theme_str = leader_themes[c6][0] if c6 in leader_themes else (meta["primary_theme"] or meta["sw2"])
        item = {
            "code6": c6,
            "name": meta["name"] or c6,
            "sw2": meta["sw2"],
            "theme": theme_str,
            "catalyst_tags": list(dict.fromkeys(tags)),
            "zsxq_today_cnt": cnt,
            "strong_catalyst": bool(is_strong),
            "risk_alert": bool(is_risk),
        }
        sort_key = (1 if is_strong else 0, cnt, 1 if c6 in leader_themes else 0, 1 if c6 in eod_codes else 0)
        rows.append((sort_key, item))
    rows.sort(key=lambda x: x[0], reverse=True)
    return [r[1] for r in rows[:60]]


def _build_one_paragraph_summary(
    iso_date: str,
    scan_data: dict[str, Any],
    mainline_themes: list[dict[str, Any]],
    zsxq_sum: dict[str, Any],
    macro_data: dict[str, Any],
    policy_events: list[dict[str, Any]],
    bearish_sectors: list[dict[str, Any]],
) -> str:
    s_sent = scan_data.get("short_term_sentiment") or {}
    meta = scan_data.get("meta") or {}
    amt_s = f"成交{meta['total_amt_yi']:.0f}亿元" if meta.get("total_amt_yi") else "成交额待补"
    zt_n = s_sent.get("market_zt_count", meta.get("total_zt", 0))
    dt_n = s_sent.get("market_dt_count", meta.get("total_dt", 0))
    temp_lbl = s_sent.get("temperature_label") or "温度待定"
    p_avg = s_sent.get("prev_zt_avg_pct")
    p_s = f"昨涨停均溢价{p_avg:+.2f}%" if p_avg is not None else "昨涨停缺样本"
    top_names = "、".join(f"{m['theme_name']}({m['zt_count']}涨停/{m['status_tag']})" for m in mainline_themes[:3]) or "暂无明确主线"
    z_tags = "、".join(f"{k}{v}条" for k, v in zsxq_sum["tag_counts"].most_common(3) if v > 0) or "暂无增量催化"
    pol_head = policy_events[0]["title_snippet"][:58] if policy_events else "近5日无新增高级别政策"
    mac_parts = str(macro_data.get("summary") or macro_data.get("regime") or "宏观读数缺失").split("|")
    mac_reg = " | ".join(p.strip() for p in mac_parts[:2])
    avoid_s = "、".join(b["sector"] for b in bearish_sectors[:3]) or "无明显冷门警报"
    rk_n = len(zsxq_sum.get("risk_alerts") or [])
    raw = (
        f"{iso_date}全市场{amt_s}，涨跌停{zt_n}/{dt_n}家，{p_s}，情绪温度「{temp_lbl}」。"
        f"主线前排为{top_names}；知识星球去重有效帖{zsxq_sum['total_dedup_posts']}条（{z_tags}），"
        f"最近政策重点「{pol_head}」，全球宏观状态为「{mac_reg}」。"
        f"避坑方面，{avoid_s}资金反馈偏弱，另有{rk_n}只个股触发解禁/减持/异动避雷提醒。"
    )
    return raw.replace("—", " ").replace("--", " ")


def _audit_forbidden(obj: Any, path: str = "root") -> None:
    assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance imported"
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in FORBIDDEN_KEYS and not (kl == "pb" and path.endswith(".macro_gates")):
                raise AssertionError(f"Forbidden valuation/qoq key at {path}.{k}")
            _audit_forbidden(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _audit_forbidden(v, f"{path}[{i}]")


def build_payload(ymd: str, iso_date: str) -> dict[str, Any]:
    stock_map, name_to_code, name_rx, broker_codes = load_stock_master()
    sub_rx = td.compile_keyword_map({tid: kws for tid, _, _, kws in td.SUB_THEME_DEFS})
    sub_names = {tid: nm for tid, nm, _, _ in td.SUB_THEME_DEFS}

    scan_fresh, scan_data = load_scan_json(ymd, iso_date)
    macro_fresh, macro_data = load_macro_consensus(iso_date)
    eod_fresh, eod_data = load_eod_report(iso_date)
    pol_fresh, pol_board, pol_events = load_policy_feeds(ymd, iso_date)
    zsxq_raw = load_zsxq_feeds(iso_date, stock_map, name_to_code, name_rx, broker_codes, sub_rx, sub_names)
    zsxq_sum = summarize_zsxq(zsxq_raw, stock_map, sub_rx, sub_names)

    mainline_themes, bullish_sectors, bearish_sectors, strong_tags = _build_mainline_and_sectors(
        scan_data, zsxq_sum, macro_data, pol_events, stock_map
    )
    core_stocks = _build_core_linked_stocks(mainline_themes, zsxq_sum, eod_data, stock_map)

    macro_events: list[dict[str, Any]] = []
    if macro_data:
        macro_events.append({
            "source": "macro",
            "event_type": "policy_macro",
            "sentiment": "neutral",
            "timestamp": str(macro_data.get("added_at") or iso_date)[:16],
            "title_snippet": _clean_snippet(str(macro_data.get("summary") or macro_data.get("claim") or ""), 120),
            "tickers": [],
            "themes": list(dict.fromkeys(
                nd for eng in ((macro_data.get("for_astock") or {}).get("engines") or []) for nd in (eng.get("nodes") or [])[:4]
            )),
        })

    all_events: list[dict[str, Any]] = []
    for ev in zsxq_sum["catalyst_events"][:18] + pol_events[:6] + macro_events:
        cleaned_ev = {k: v for k, v in ev.items() if not str(k).startswith("_")}
        all_events.append(cleaned_ev)

    market_regime = {
        "short_term_sentiment": scan_data.get("short_term_sentiment") or {},
        "scan_meta": {
            "slot": (scan_data.get("meta") or {}).get("slot"),
            "stock_count": (scan_data.get("meta") or {}).get("stock_count"),
            "total_amt_yi": (scan_data.get("meta") or {}).get("total_amt_yi"),
            "total_zt": (scan_data.get("meta") or {}).get("total_zt"),
            "total_dt": (scan_data.get("meta") or {}).get("total_dt"),
        },
        "eod_state": eod_data,
        "macro_consensus": {
            "regime": macro_data.get("regime"),
            "summary": macro_data.get("summary"),
            "foundations": macro_data.get("foundations"),
            "for_astock": macro_data.get("for_astock"),
        } if macro_data else {},
        "policy_polymarket": pol_board,
    }

    z_max = zsxq_sum["zsxq_max_time"] or "missing"
    z_fresh = f"{z_max} (pq={zsxq_sum['pq_count']}, md={zsxq_sum['md_count']})"
    summary_cn = _build_one_paragraph_summary(
        iso_date, scan_data, mainline_themes, zsxq_sum, macro_data, pol_events, bearish_sectors
    )
    payload = {
        "schema_version": "1.0",
        "date": iso_date,
        "generated_at": datetime.now(CST_TZ).strftime("%Y-%m-%d %H:%M:%S CST"),
        "data_freshness": {
            "scan_1502": scan_fresh,
            "zsxq_max_date": z_fresh,
            "policy_max_date": pol_fresh,
            "macro_consensus": macro_fresh,
            "eod_report": eod_fresh,
        },
        "market_regime_and_sentiment": market_regime,
        "mainline_themes": mainline_themes,
        "catalyst_events": all_events,
        "bullish_sectors": bullish_sectors,
        "bearish_or_avoid_sectors": bearish_sectors,
        "core_linked_stocks": core_stocks,
        "strong_catalyst_tags": strong_tags,
        "risk_alerts": zsxq_sum["risk_alerts"],
        "one_paragraph_summary_cn": summary_cn,
    }
    _audit_forbidden(payload)
    return payload


def main() -> int:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="生成盘后主线与新闻催化摘要 JSON")
    parser.add_argument("--date", default=None, help="目标日期 YYYYMMDD (默认今日 CST)")
    args = parser.parse_args()
    ymd, iso_date = _norm_dates(args.date)
    payload = build_payload(ymd, iso_date)

    out_dated = JOURNAL_DIR / f"news_catalyst_{ymd}.json"
    out_latest = JOURNAL_DIR / "latest_news_catalyst.json"
    _atomic_write_json(out_dated, payload)
    _atomic_write_json(out_latest, payload)
    elapsed = round(time.time() - t0, 3)
    print(
        f"[OK] {out_dated.name} + latest_news_catalyst.json in {elapsed:.2f}s | "
        f"themes={len(payload['mainline_themes'])} events={len(payload['catalyst_events'])} "
        f"stocks={len(payload['core_linked_stocks'])} risks={len(payload['risk_alerts'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
