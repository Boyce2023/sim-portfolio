#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_pit_market_packet_v2.py — RD070 V2 零诱导标签纯粹客观事实数据包生成器

绝对铁律：
1. 严格只读近 2 年（2025-01-01 至 2026-12-14），严禁触碰任何 2021-2024 数据。
2. 严禁 import yfinance；所有 SQLite 连接强制 ?mode=ro。
3. 严禁读取任何 fwd_*、score_*、quadrant、rk_* 列，零线性加权打分公式。
4. 彻底删除所有主观诱导标签（滞涨升份额/分歧吸金/高位分歧/失血/避雷风险误标等），
   Part 2 展示全量 60 个 SUB_THEME 客观数字，零预设筛选偏置。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from build_pit_market_packet import (  # noqa: E402
    DATE_MAX,
    DATE_MIN,
    RE_CODE6,
    SUB_NAME_MAP,
    PitMarketDataStore,
    scrub_text,
)

RE_YYMMDD = re.compile(r"(?<!\d)2[456](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)")
RE_YYMM_PDF = re.compile(r"(?<!\d)2[456](?:0[1-9]|1[0-2])(?=\.pdf|\s|\.pd|[-_]|$)")
RE_MMDD_HYPHEN = re.compile(r"(?<=[-—_：:\s#])(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?![0-9A-Za-z])")
RE_YEAR_MM = re.compile(r"当年\s*(?:0[1-9]|1[0-2])(?=\s|[^\d]|$)")
RE_MONTH_CN = re.compile(r"(?<!\d)(?:1[0-2]|[1-9])月(?=(?:初|中|底|份|以来|至今|国内|数据|起|将|或|新))")


def scrub_text_v2(text: str, anonymize: bool = True) -> str:
    """Apply V1 date/weekday scrubbing plus YYMMDD, YYMM, MMDD-suffix, and month scrubbing."""
    s = scrub_text(text, anonymize=anonymize)
    if not anonymize:
        return s
    s = RE_YYMMDD.sub("近期", s)
    s = RE_YYMM_PDF.sub("近期", s)
    s = RE_MMDD_HYPHEN.sub("近期", s)
    s = RE_YEAR_MM.sub("近期", s)
    s = RE_MONTH_CN.sub("近期", s)
    return " ".join(s.split())


class PitMarketDataStoreV2(PitMarketDataStore):
    """V2 objective PIT packet builder: zero subjective tags, all 60 SUB_THEME rows."""

    def build_packet(self, trade_date: str, section_id: str = "#00", anonymize: bool = True) -> dict[str, Any]:
        assert DATE_MIN <= trade_date <= DATE_MAX, f"Date {trade_date} out of strict 2Y window!"
        idx = self.d2i.get(trade_date)
        if idx is None:
            raise ValueError(f"Trade date {trade_date} not in calendar")

        prev_td = self.cal[idx - 1] if idx > 0 else trade_date
        win5_dts = self.cal[max(0, idx - 4):idx + 1]
        win20_dts = self.cal[max(0, idx - 19):idx + 1]

        # --- Part 1: Objective Market & Breadth Structure ---
        st_cur = self.daily_stats[trade_date]
        amt_5d_seq = [round(self.daily_stats[d]["amt_yi"]) for d in win5_dts if d in self.daily_stats]
        adv_5d_seq = [round(self.daily_stats[d]["adv_pct"], 1) for d in win5_dts if d in self.daily_stats]
        amt_20d_avg = np.mean([self.daily_stats[d]["amt_yi"] for d in win20_dts if d in self.daily_stats])
        amt_ratio_20 = st_cur["amt_yi"] / max(amt_20d_avg, 1.0)
        amt_chg_5d = ((st_cur["amt_yi"] / max(amt_5d_seq[0], 1.0)) - 1.0) * 100.0 if len(amt_5d_seq) >= 2 else 0.0

        def _fmt_pct(v: float) -> str:
            return f"{v:.1f}%" if np.isfinite(v) else "NA"

        p34_str = _fmt_pct(st_cur["p34"])
        sfc_cur = self.sfc[self.sfc["date"] == trade_date]
        high_df = sfc_cur[(sfc_cur["is_zt"]) & (sfc_cur["streak"] >= 3)].sort_values(
            ["streak", "amt_yi"], ascending=[False, False]
        ).head(6)

        high_lines: list[str] = []
        for rank_i, (_, hr) in enumerate(high_df.iterrows(), 1):
            c6 = str(hr["code6"]).zfill(6)
            nm = str(hr["name"] or "")
            sub_ids_h, plate_lbl = self._resolve_stock_subthemes_pit(c6, trade_date)
            sub_lbl = "/".join(SUB_NAME_MAP.get(s, s) for s in sub_ids_h) if sub_ids_h else (plate_lbl or "未归类")
            if plate_lbl and plate_lbl not in sub_lbl:
                sub_lbl = f"{sub_lbl}({plate_lbl})"
            notices_h = self._query_high_streak_notices_pit(c6, nm, prev_td, trade_date, anonymize=anonymize)
            extra_flags = []
            if bool(hr["zdjk_active"]):
                extra_flags.append("重点监控")
            if int(hr["reg_risk_10d"]) > 0 or int(hr["reg_letter_10d"]) > 0:
                extra_flags.append("近期监管/风险函")
            if bool(hr["tox_90d"]):
                extra_flags.append("90日减持/毒丸公告")
            yizi_tag = "缩量一字" if bool(hr["is_yizi"]) else "换手封板"
            notice_str = "；".join(notices_h + extra_flags) if (notices_h or extra_flags) else "无减值/立案/问询异常公告"
            line_h = (
                f"高标{rank_i}: {int(hr['streak'])}连板 | 题材:[{sub_lbl}] | "
                f"成交{float(hr['amt_yi']):.2f}亿(换手{float(hr['turn_pct']):.1f}%) | {yizi_tag} | 公告:{notice_str}"
            )
            high_lines.append("  - " + scrub_text_v2(line_h, anonymize=anonymize))


        # --- Part 2: ALL 60 SUB_THEME Objective Facts (ZERO pre-filtering, ZERO subjective tags) ---
        mr_cur = self.mr[self.mr["trade_date"] == trade_date].copy()
        zt_cur_df = self.zt[self.zt["trade_date"] == trade_date].copy()
        if not zt_cur_df.empty:
            mr_cur = mr_cur.merge(
                zt_cur_df[["theme_id", "eod_avail_flag", "eod_indep_cnt", "eod_all_z60",
                           "eod_price_hike_cnt", "eod_order_cat_cnt"]],
                on="theme_id", how="left",
            )
        else:
            for c in ("eod_avail_flag", "eod_indep_cnt", "eod_all_z60", "eod_price_hike_cnt", "eod_order_cat_cnt"):
                mr_cur[c] = np.nan

        mkt_yizi_t2 = int(mr_cur["ext_yizi_cnt"].max()) if not mr_cur.empty else 0
        mr_cur["theme_yizi_cnt"] = np.maximum(mkt_yizi_t2 - mr_cur["ext_yizi_cnt"].fillna(mkt_yizi_t2), 0).astype(int)
        sel_df = mr_cur.sort_values("amt_share", ascending=False)

        theme_lines: list[str] = []
        for _, r in sel_df.iterrows():
            tid = str(r["theme_id"])
            us_s = f"{float(r['us_ret_1d'])*100:+.1f}%" if pd.notna(r["us_ret_1d"]) else "NA"
            if pd.notna(r.get("eod_avail_flag")) and int(r["eod_avail_flag"]) == 1:
                zq_s = f"{int(r['eod_indep_cnt'])}/{float(r['eod_all_z60']):+.1f}({int(r['eod_price_hike_cnt'])}/{int(r['eod_order_cat_cnt'])})"
            else:
                zq_s = "NA"
            theme_lines.append(
                f"{tid}|{r['theme_name']}|{float(r['theme_r1'])*100:+.1f}%|{float(r['theme_rel_5d'])*100:+.1f}%|"
                f"{float(r['theme_rel_10d'])*100:+.1f}%|{float(r['amt_share'])*100:.2f}%({float(r['F_amt_share_2d_chg'])*100:+.2f}%)|"
                f"{int(r['F_zt_1d'])}/{int(r['theme_yizi_cnt'])}|{int(r['F_big_core_net']):+d}|"
                f"{float(r['F_lhb_inst_net_2d_yi']):+.2f}|{us_s}|{zq_s}"
            )

        # --- Part 3: ZSXQ & Policy Summaries (strict <= trade_date 23:59:59, zero mislabeled risk tags) ---
        zs_day = self.zs[
            (self.zs["eod_trade_date"] == trade_date)
            & (~self.zs["is_empty_or_ad"])
            & (~self.zs["is_recap"])
        ].copy()
        zs_lines: list[str] = []
        if not zs_day.empty:
            zs_day["_cat_score"] = (
                zs_day["is_price_hike"].astype(int) * 3
                + zs_day["is_order_cat"].astype(int) * 3
                + zs_day["is_minutes"].astype(int) * 2
                + zs_day["is_broker_report"].astype(int)
                + zs_day["is_policy_macro"].astype(int) * 2
            )
            zs_day = zs_day.sort_values(["cluster_size", "_cat_score"], ascending=[False, False])
            seen_grams: list[set[str]] = []
            seen_heads: set[str] = set()
            for _, zr in zs_day.iterrows():
                raw_t = str(zr["full_clean_text"] or "").strip()
                if len(raw_t) < 18:
                    continue
                if any(bad in raw_t[:35] for bad in ("今日上传文件列表", "复盘", "盘前策略汇总", "晚报", "收盘综述", "一些讨论点")):
                    continue
                clean_t = scrub_text_v2(raw_t, anonymize=anonymize)
                if anonymize:
                    clean_t = RE_CODE6.sub("[代码]", clean_t)
                norm_c = re.sub(r"[\W_]+", "", clean_t)[:45]
                if len(norm_c) < 12:
                    continue
                head_key = re.sub(r"(?:轮值董事长|董事长|总经理|首席执行官|CEO)", "", norm_c)[:5]
                if head_key in seen_heads:
                    continue
                grams = {norm_c[i:i+2] for i in range(len(norm_c[:28]) - 1)}
                if any(len(grams & g) / max(len(grams | g), 1) > 0.25 for g in seen_grams):
                    continue
                seen_heads.add(head_key)
                seen_grams.append(grams)
                zs_lines.append(f"  - [聚{int(zr['cluster_size'])}] {clean_t[:72]}")
                if len(zs_lines) >= 6:
                    break


        p_win_start = self.cal[max(0, idx - 2)]
        pe_sub = self.policy[
            (self.policy["event_date"] >= p_win_start) & (self.policy["event_date"] <= trade_date)
        ].sort_values("event_date", ascending=False)
        pol_lines: list[str] = []
        seen_pol = set()
        for _, pr in pe_sub.iterrows():
            ttl = scrub_text_v2(str(pr["title_or_occasion"] or ""), anonymize=anonymize)
            if ttl in seen_pol or not ttl:
                continue
            seen_pol.add(ttl)
            day_tag = "当日" if str(pr["event_date"]) == trade_date else "近3日"
            secs = str(pr["named_sectors_joined"] or "")
            sec_note = f" (点名:{secs[:35]})" if secs and secs != "市场情绪敏感板块" else ""
            pol_lines.append(f"  - [{day_tag}·{pr['speaker_or_body']}] {ttl[:68]}{sec_note}")
            if len(pol_lines) >= 3:
                break

        header_lbl = f"市场截面编号：{section_id}" if anonymize else f"市场截面：{trade_date} ({section_id})"
        p1_block = [
            header_lbl,
            "",
            "【一、大盘量能与情绪结构】",
            f"- 全A成交额：{st_cur['amt_yi']:.0f}亿（近5日：{amt_5d_seq}，5日变动{amt_chg_5d:+.1f}%，较20日均量{amt_ratio_20:.2f}x）",
            f"- 市场广度：上涨家数占比 {st_cur['adv_pct']:.1f}%（近5日轨迹：{adv_5d_seq}%）",
            f"- 涨跌停与炸板：涨停{st_cur['zt_cnt']}家（含一字{st_cur['yizi_cnt']}家）| 跌停{st_cur['dt_cnt']}家 | 炸板{st_cur['brk_cnt']}家(炸板率{st_cur['brk_rate']:.1f}%)",
            f"- 连板梯队：最高{st_cur['max_streak']}板 | 1板{st_cur['s1']} / 2板{st_cur['s2']} / 3板{st_cur['s3']} / 4板{st_cur['s4']} / 5板+{st_cur['s5p']} | 晋级率 1进2={_fmt_pct(st_cur['p12'])}, 2进3={_fmt_pct(st_cur['p23'])}, 3进4={p34_str}",
            f"- 昨涨停今日表现：均涨{_fmt_pct(st_cur['prev_zt_avg_ret'])}，跌超5%占比{_fmt_pct(st_cur['prev_zt_big_loss_pct'])}",
            "- 3连板及以上高标(streak>=3)：",
        ] + (high_lines if high_lines else ["  - 当日无 3 连板及以上高标"])

        p2_block = [
            "",
            f"【二、全市场{len(theme_lines)}个细分题材客观事实全表（按成交占比降序，零预设筛选、零主观标签、零公式打分）】",
            "ID|名称|日涨|5日超|10日超|成交占比(2日变动)|涨停/一字|大票净|2日机构亿|美股1日|星球条/z60(价/单)",
        ] + theme_lines

        p3_block = [
            "",
            "【三、当日知识星球突发催化与近期政策（严格<=当日23:59）】",
            "- 知识星球边际催化：",
        ] + (zs_lines if zs_lines else ["  - 当日无有效知识星球催化记录"]) + [
            "- 近期重大政策事件：",
        ] + (pol_lines if pol_lines else ["  - 近3日无重大监管/宏观政策事件"])

        packet_text = "\n".join(p1_block + p2_block + p3_block)
        return {
            "trade_date": trade_date,
            "section_id": section_id,
            "anonymize": anonymize,
            "packet_text": packet_text,
            "byte_len": len(packet_text.encode("utf-8")),
            "n_themes_shown": len(theme_lines),
            "shown_theme_ids": [str(x) for x in sel_df["theme_id"].tolist()],
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate V2 clean PIT objective market fact packet")
    parser.add_argument("--date", required=True, help="Trade date YYYY-MM-DD (in 2025-01-01..2026-12-14)")
    parser.add_argument("--section-id", default="#TEST", help="Anonymized section label")
    parser.add_argument("--no-anonymize", action="store_true", help="Disable date anonymization")
    args = parser.parse_args()

    store = PitMarketDataStoreV2()
    res = store.build_packet(args.date, section_id=args.section_id, anonymize=not args.no_anonymize)
    print(res["packet_text"])
    print(f"\n--- META: bytes={res['byte_len']}, themes={res['n_themes_shown']} ---", file=sys.stderr)


if __name__ == "__main__":
    main()
