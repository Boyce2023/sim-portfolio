#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""RD086 Part 3B: Complete-Overnight Packet V2 Builder (strictly PIT <= buy_date 09:10:00)."""
from __future__ import annotations
import json, re, sys
from pathlib import Path
from typing import Any
import pandas as pd
import polars as pl

PROD_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l3_track_analyst_prod")
THIS_DIR = Path(__file__).resolve().parent
for _p in (str(PROD_DIR), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from l3_packet_builder import RD074DataStore
from rd074_sources import RE_CODE6, ZSXQ_SSOT_PQ, _text_grams, _zs_dedup_sig, is_zs_noise, scrub_text_v2
from rd086_p3_sources_v2 import (
    FlashNewsExtractorV2, SAFE_INDUSTRY_WORDS, TGB_EXTRA_RULES,
    query_overnight_cninfo_sector_summary,
)


class PacketV2Builder:
    """Upgrades Part 3 of RD074DataStore with complete overnight (T 15:00 -> T+1 09:10) multi-feed ingestion."""

    def __init__(self, target_dates: list[str], buy_dates_map: dict[str, str]) -> None:
        self.buy_dates_map = buy_dates_map
        max_buy = max(buy_dates_map.values())
        self.store = RD074DataStore(
            target_dates=target_dates, load_text_sources=True, overnight_cutoff_ts=f"{max_buy} 09:10:00"
        )
        # Patch _get_5d_reports to include buy_date morning reports (fixes `if d > trade_date: continue` bug!)
        _orig_get_5d = self.store._get_5d_reports
        def _get_5d_v2(win5_dts: list[str], trade_date: str):
            rc, rfc = _orig_get_5d(win5_dts, trade_date)
            bdt = self.buy_dates_map.get(trade_date)
            if bdt and bdt > trade_date:
                for c6, is_fc in self.store.rep_by_dt.get(bdt, []):
                    for lid in self.store.code_to_l3.get(c6, []):
                        rc[lid] += 1
                        if is_fc:
                            rfc[lid] += 1
            return rc, rfc
        self.store._get_5d_reports = _get_5d_v2
        # Patch TGB rules to fix unmapped core themes (通信/AI/海外链/国产链/海南)
        from rd074_sources import TGB_RULES
        if self.store.tgb_ext is not None:
            self._tgb_orig_norm = self.store.tgb_ext._norm_theme
            def _norm_v2(raw_name: str) -> str | None:
                res = self._tgb_orig_norm(raw_name)
                if res is not None:
                    return res
                s = str(raw_name or "").strip()
                for b, kws in TGB_EXTRA_RULES:
                    if any(k.lower() == s.lower() or k in s for k in kws):
                        return b
                return None
            self.store.tgb_ext._norm_theme = _norm_v2

        min_td = min(target_dates)
        self.flash_v2 = FlashNewsExtractorV2(self.store.stock_names, date_min=min_td, date_max=max_buy)
        mask_names = {n for n in self.store.stock_names if len(n) >= 3 and not n.startswith("中国") and n not in SAFE_INDUSTRY_WORDS}
        self.zs_mask_rx = re.compile("|".join(map(re.escape, sorted(mask_names, key=len, reverse=True)))) if mask_names else None

        # Load ZSXQ cleanly indexed by parsed_time (fixes eod_trade_date split bug!)
        zs_cols = [
            "parsed_time", "is_empty_or_ad", "is_recap", "is_price_hike", "is_order_cat",
            "is_minutes", "is_broker_report", "is_policy_macro", "cluster_size", "pit_listed_tickers", "full_clean_text",
        ]
        zdf = (
            pl.scan_parquet(ZSXQ_SSOT_PQ)
            .select(zs_cols)
            .filter(
                (pl.col("parsed_time").cast(pl.String) >= f"{min_td} 00:00")
                & (pl.col("parsed_time").cast(pl.String) <= f"{max_buy} 09:10")
                & (~pl.col("is_empty_or_ad")) & (~pl.col("is_recap"))
            )
            .collect()
            .to_pandas()
        )
        zdf["pt"] = zdf["parsed_time"].astype(str).str[:16]
        zdf["full_clean_text"] = zdf["full_clean_text"].astype(str).str[:360]
        self.zdf_all = zdf.sort_values("pt").reset_index(drop=True)

    def _build_zs_v2(self, trade_date: str, hi_ts: str, anonymize: bool) -> tuple[list[str], list[str]]:
        sub = self.zdf_all[(self.zdf_all["pt"] >= f"{trade_date} 09:00") & (self.zdf_all["pt"] <= hi_ts[:16])].copy()
        if sub.empty:
            return [], []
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
        # Give morning (00:00..09:10) breaking ZSXQ posts priority boost!
        ov_sub["am_boost"] = (ov_sub["pt"].str[:10] > trade_date).astype(int) * 4
        ov_sub["rank_sc"] = ov_sub["am_boost"] + ov_sub["cluster_size"].clip(upper=5) + ov_sub["cs"]
        ov_sub = ov_sub.sort_values(["rank_sc", "pt"], ascending=[False, False])
        day_sub = day_sub.sort_values(["cluster_size", "cs"], ascending=[False, False])

        seen_h: set[str] = set()
        seen_g: list[set[str]] = []

        def _extract(df_in: pd.DataFrame, tag_fn, cap: int) -> list[str]:
            out: list[str] = []
            for r in df_in.itertuples(index=False):
                ct = scrub_text_v2(str(r.full_clean_text or "").strip(), anonymize=anonymize)
                if anonymize:
                    ct = RE_CODE6.sub("[代码]", ct)
                    if self.zs_mask_rx:
                        ct = self.zs_mask_rx.sub("[公司]", ct)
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

        ov_lines = _extract(ov_sub, lambda r: ("今晨星球" if str(r.pt)[:10] > trade_date else "昨夜星球") + f"·聚{int(r.cluster_size)}", cap=4)
        day_lines = _extract(day_sub, lambda r: f"昨盘热帖·聚{int(r.cluster_size)}", cap=3)
        return ov_lines, day_lines

    def build_v2_packet(self, trade_date: str, section_id: str = "#V2", anonymize: bool = True) -> dict[str, Any]:
        buy_date = self.buy_dates_map[trade_date]
        hi_ts = f"{buy_date} 09:10:00"
        base = self.store.build_packet(trade_date, section_id=section_id, anonymize=anonymize)
        txt = base["packet_text"]
        p3_idx = txt.find("【三、")
        head_txt = txt[:p3_idx].rstrip()

        # Re-build Part 3 completely with full overnight PIT <= buy_date 09:10:00
        ov_flash, day_flash = self.flash_v2.extract_overnight_and_day(trade_date, hi_ts, anonymize=anonymize)
        ov_zs, day_zs = self._build_zs_v2(trade_date, hi_ts, anonymize=anonymize)
        cn_ov = query_overnight_cninfo_sector_summary(trade_date, hi_ts, self.store.code_to_l3, self.store.l3_map)

        # Policy with fuzzy dedup
        idx = self.store.d2i[trade_date]
        p_win_start = self.store.cal[max(0, idx - 2)]
        pe_sub = self.store.policy[(self.store.policy["event_date"] >= p_win_start) & (self.store.policy["event_date"] <= buy_date)].sort_values("event_date", ascending=False)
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

        prev_td = self.store.cal[idx - 1] if idx > 0 else trade_date
        tgb_line = self.store.tgb_ext.extract_line(prev_td, trade_date, hi_ts=hi_ts) if self.store.tgb_ext else "当日无游资共识记录"

        p3 = [
            "", "【三、全市场多源催化与隔夜前视镜（严格<=次日09:10，隔夜增量优先）】",
            "- 隔夜至今晨重磅快讯（昨15:00至次日09:10）：",
        ] + (ov_flash if ov_flash else ["  - 隔夜无重大跨行业快讯"]) + [
            "- 昨日盘中主线快讯：",
        ] + (day_flash if day_flash else ["  - 昨日盘中无重大补充快讯"]) + [
            "- 隔夜至今晨知识星球增量（昨15:00至次日09:10）：",
        ] + (ov_zs if ov_zs else ["  - 隔夜无有效知识星球新增"]) + [
            "- 昨日盘中星球热帖：",
        ] + (day_zs if day_zs else ["  - 昨日盘中无有效热帖"]) + [
            "- 隔夜核心池重大公告汇总：",
        ] + (cn_ov if cn_ov else ["  - 隔夜核心池无重大合同/注入/预增公告"]) + [
            "- 近期重大政策事件：",
        ] + (pol_lines if pol_lines else ["  - 近3日无重大监管/宏观政策事件"]) + [
            f"- 淘股吧游资主线共识统计：{tgb_line}",
        ]
        full_txt = head_txt + "\n" + "\n".join(p3)
        return {
            **base, "buy_date": buy_date, "packet_text": full_txt,
            "byte_len": len(full_txt.encode("utf-8")),
            "n_ov_flash": len(ov_flash), "n_ov_zs": len(ov_zs), "n_cn_ov": len(cn_ov),
        }
