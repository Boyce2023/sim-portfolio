#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Production Packet V3 Enhancer: Clean Complete-Overnight 6-Feed + V3 Objective Columns & US Chain."""
from __future__ import annotations
import re, sys
from pathlib import Path
from typing import Any
import pandas as pd
import polars as pl

THIS_DIR = Path(__file__).resolve().parent
RD086_DIR = THIS_DIR.parent / "rd086_outlier_and_feed_audit"
for _p in (str(THIS_DIR), str(RD086_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rd074_sources import RE_CODE6, ZSXQ_SSOT_PQ, _text_grams, _zs_dedup_sig, is_zs_noise, scrub_text_v2
from rd086_p3_sources_v2 import (
    FlashNewsExtractorV2, SAFE_INDUSTRY_WORDS, TGB_EXTRA_RULES,
    query_overnight_cninfo_sector_summary,
)
from v3_sources_live import STALE_FLASH_RE, load_v3_track_extras


def _build_zs_overnight(trade_date: str, hi_ts: str, mask_rx: re.Pattern | None, anonymize: bool) -> tuple[list[str], list[str]]:
    zs_cols = [
        "parsed_time", "is_empty_or_ad", "is_recap", "is_price_hike", "is_order_cat",
        "is_minutes", "is_broker_report", "is_policy_macro", "cluster_size", "full_clean_text",
    ]
    sub = (
        pl.scan_parquet(ZSXQ_SSOT_PQ).select(zs_cols)
        .filter(
            (pl.col("parsed_time").cast(pl.String) >= f"{trade_date} 09:00")
            & (pl.col("parsed_time").cast(pl.String) <= hi_ts[:16])
            & (~pl.col("is_empty_or_ad")) & (~pl.col("is_recap"))
        ).collect().to_pandas()
    )
    if sub.empty:
        return [], []
    sub["pt"] = sub["parsed_time"].astype(str).str[:16]
    sub["full_clean_text"] = sub["full_clean_text"].astype(str).str[:360]
    sub = sub[~sub["full_clean_text"].map(is_zs_noise)].copy()
    sub = sub[~sub["full_clean_text"].str.slice(0, 45).str.contains("谷市早报|股市早报|早报汇总", regex=True, na=False)].copy()
    if sub.empty:
        return [], []
    sub["cs"] = (
        sub["is_price_hike"].astype(int) * 3 + sub["is_order_cat"].astype(int) * 3
        + sub["is_minutes"].astype(int) * 2 + sub["is_broker_report"].astype(int) + sub["is_policy_macro"].astype(int) * 2
    )
    ov_sub = sub[sub["pt"] >= f"{trade_date} 15:00"].copy()
    day_sub = sub[sub["pt"] < f"{trade_date} 15:00"].copy()
    ov_sub["rank_sc"] = (ov_sub["pt"].str[:10] > trade_date).astype(int) * 4 + ov_sub["cluster_size"].clip(upper=5) + ov_sub["cs"]
    ov_sub = ov_sub.sort_values(["rank_sc", "pt"], ascending=[False, False])
    day_sub = day_sub.sort_values(["cluster_size", "cs"], ascending=[False, False])
    seen_h, seen_g = set(), []

    def _pick(df_in: pd.DataFrame, tag_fn, cap: int) -> list[str]:
        out: list[str] = []
        for r in df_in.itertuples(index=False):
            ct = scrub_text_v2(str(r.full_clean_text or "").strip(), anonymize=anonymize)
            if anonymize:
                ct = RE_CODE6.sub("[代码]", ct)
                if mask_rx:
                    ct = mask_rx.sub("[公司]", ct)
            sig = _zs_dedup_sig(ct)
            if sig is None:
                continue
            hk, gr = sig
            if hk in seen_h or any(len(gr & g) / max(len(gr | g), 1) > 0.25 for g in seen_g):
                continue
            seen_h.add(hk); seen_g.append(gr)
            out.append(f"  - [{tag_fn(r)}] {ct[:82]}")
            if len(out) >= cap:
                break
        return out

    ov_l = _pick(ov_sub, lambda r: ("今晨星球" if str(r.pt)[:10] > trade_date else "昨夜星球") + f"·聚{int(r.cluster_size)}", 4)
    day_l = _pick(day_sub, lambda r: f"昨盘热帖·聚{int(r.cluster_size)}", 3)
    return ov_l, day_l


def upgrade_packet_to_v3(store: Any, base_pkt: dict[str, Any], trade_date: str, hi_ts: str, anonymize: bool = True) -> dict[str, Any]:
    """Upgrade base RD074 packet in-place to verified RD088 Packet V3 (clean 6-feed overnight + V3 metrics + US chain)."""
    buy_date = hi_ts[:10]
    us_date = trade_date  # US close on trade_date == CST buy_date 05:00!
    extras, us_line = load_v3_track_extras(trade_date, store.l3_map, store.code_to_l3, us_date)

    # 1) Inject V3 columns + US overnight line into Parts 1 & 2
    txt = base_pkt["packet_text"]
    p3_idx = txt.find("【三、")
    head_lines = txt[:p3_idx].rstrip().splitlines() if p3_idx > 0 else txt.splitlines()
    new_head: list[str] = []
    for ln in head_lines:
        if ln.startswith("- 风格资金结构：") and us_line:
            new_head.extend([ln, f"- 隔夜美股映射（严格截至次日05:00收盘）：{us_line}"])
        elif ln.startswith("ID|L1::L3|"):
            new_head.append(ln + "|rel_vr|t0_std|r20|rz_bps|lasa%|us5d|ir10")
        elif ln.startswith("L3_") and "|" in ln:
            lid = ln.split("|", 1)[0].strip()
            new_head.append(ln + "|" + extras[lid] if lid in extras else ln)
        else:
            new_head.append(ln)

    # 2) Clean complete-overnight Part 3 (6 feeds, zero stock_rx false kills, stale Fed/USD filler removed)
    flash_v2 = FlashNewsExtractorV2(store.stock_names, date_min=trade_date, date_max=buy_date)
    ov_flash, day_flash = flash_v2.extract_overnight_and_day(trade_date, hi_ts, anonymize=anonymize)
    ov_flash = [ln for ln in ov_flash if not STALE_FLASH_RE.search(ln)][:6]
    day_flash = [ln for ln in day_flash if not STALE_FLASH_RE.search(ln)][:4]

    mask_names = {n for n in store.stock_names if len(n) >= 3 and not n.startswith("中国") and n not in SAFE_INDUSTRY_WORDS}
    mask_rx = re.compile("|".join(map(re.escape, sorted(mask_names, key=len, reverse=True)))) if mask_names else None
    ov_zs, day_zs = _build_zs_overnight(trade_date, hi_ts, mask_rx, anonymize=anonymize)
    cn_ov = query_overnight_cninfo_sector_summary(trade_date, hi_ts, store.code_to_l3, store.l3_map)

    idx = store.d2i[trade_date]
    p_win_start = store.cal[max(0, idx - 2)]
    pe_sub = store.policy[(store.policy["event_date"] >= p_win_start) & (store.policy["event_date"] <= buy_date)].sort_values("event_date", ascending=False) if not store.policy.empty else pd.DataFrame()
    pol_lines, pol_grs = [], []
    for pr in pe_sub.to_dict("records"):
        ttl = scrub_text_v2(str(pr["title_or_occasion"] or ""), anonymize=anonymize)
        if not ttl or "*ST" in ttl or "重点监控股票" in ttl:
            continue
        gr = _text_grams(ttl)
        if gr and any(len(gr & g) / max(len(gr | g), 1) > 0.45 for g in pol_grs):
            continue
        pol_grs.append(gr)
        day_tag = "当日" if str(pr["event_date"]) >= trade_date else "近3日"
        secs = str(pr["named_sectors_joined"] or "")
        sec_note = f" (点名:{secs[:35]})" if secs and secs != "市场情绪敏感板块" else ""
        pol_lines.append(f"  - [{day_tag}·{pr['speaker_or_body']}] {ttl[:68]}{sec_note}")
        if len(pol_lines) >= 3:
            break

    # Patch TGB extra rules (通信/AI/海外链/国产链/海南)
    if store.tgb_ext is not None and not getattr(store.tgb_ext, "_patched_v2", False):
        _orig_norm = store.tgb_ext._norm_theme
        def _norm_v2(raw_name: str) -> str | None:
            res = _orig_norm(raw_name)
            if res is not None:
                return res
            s = str(raw_name or "").strip()
            for b, kws in TGB_EXTRA_RULES:
                if any(k.lower() == s.lower() or k in s for k in kws):
                    return b
            return None
        store.tgb_ext._norm_theme = _norm_v2
        store.tgb_ext._patched_v2 = True
    prev_td = store.cal[idx - 1] if idx > 0 else trade_date
    tgb_line = store.tgb_ext.extract_line(prev_td, trade_date, hi_ts=hi_ts) if store.tgb_ext else "当日无游资共识记录"

    p3 = [
        "", f"【三、全市场多源催化与隔夜前视镜（严格<={hi_ts[:16]}，隔夜增量优先）】",
        "- 隔夜至今晨重磅快讯（昨15:00至今）：",
    ] + (ov_flash or ["  - 隔夜无重大跨行业快讯"]) + [
        "- 昨日盘中主线快讯：",
    ] + (day_flash or ["  - 昨日盘中无重大补充快讯"]) + [
        "- 隔夜至今晨知识星球增量：",
    ] + (ov_zs or ["  - 隔夜无有效知识星球新增"]) + [
        "- 昨日盘中星球热帖：",
    ] + (day_zs or ["  - 昨日盘中无有效热帖"]) + [
        "- 隔夜核心池重大公告汇总：",
    ] + (cn_ov or ["  - 隔夜核心池无重大合同/注入/预增公告"]) + [
        "- 近期重大政策事件：",
    ] + (pol_lines or ["  - 近3日无重大监管/宏观政策事件"]) + [
        f"- 淘股吧游资主线共识统计：{tgb_line}",
    ]
    full_txt = "\n".join(new_head + p3)
    return {
        **base_pkt, "packet_text": full_txt, "byte_len": len(full_txt.encode("utf-8")),
        "n_ov_flash": len(ov_flash), "n_ov_zs": len(ov_zs), "n_cn_ov": len(cn_ov),
        "overnight_zs_count": len(ov_zs),
    }
