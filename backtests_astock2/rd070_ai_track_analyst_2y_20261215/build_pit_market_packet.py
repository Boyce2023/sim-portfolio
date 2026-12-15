#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_pit_market_packet.py — RD070 严格 PIT 每日市场结构客观事实数据包生成器

绝对铁律：
1. 严格只读近 2 年（2025-01-01 至 2026-12-14），严禁触碰任何 2021-2024 数据。
2. 严禁 import yfinance；所有 SQLite 连接强制 ?mode=ro。
3. 严禁读取 mainline_reflexivity_pit 中的任何 fwd_*、score_*、quadrant、rk_* 列。
4. 绝对禁止写任何线性加权打分公式来筛选赛道；只做多维度客观原始事实并集与去重。
5. 支持日期与个股代码脱敏，防止大模型在盲测中通过公历日期或知名妖股名称猜历史行情。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import bisect
import json
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
SCRIPTS_DIR = ROOT / "sim-portfolio/scripts"
BUILDER_DIR = ROOT / "sim-portfolio/backtests_astock2/v4_wave0_data_builders"
for _p in (str(SCRIPTS_DIR), str(BUILDER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w0_3_theme_dictionary as td  # noqa: E402
from update_mainline_reflexivity_table2 import KPL_TO_SUB, MAINOP_STRICT_TERMS, SW3_TO_SUB  # noqa: E402

DATE_MIN = "2025-01-01"
DATE_MAX = "2026-12-14"

SFC_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
MR_PQ = FS_DIR / "mainline_reflexivity_pit.parquet"
ZSXQ_THEME_PQ = FS_DIR / "zsxq_theme_pit_features.parquet"
ZSXQ_SSOT_PQ = DATA_DIR / "zsxq_unified_ssot_pit.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
CB_PQ = DATA_DIR / "a_concept_business_pit.parquet"
SW_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
POLICY_PQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet"
POLICY_LIVE_JSON = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/live_events_store.json"

SUB_NAME_MAP: dict[str, str] = {x[0]: x[1] for x in td.SUB_THEME_DEFS}
SUB_IDS: list[str] = [x[0] for x in td.SUB_THEME_DEFS]

NOTICE_RISK_RE = re.compile(r"(?:减值|立案|问询|监管工作函|监管函|关注函|风险提示|异常波动|重点监控|减持|退市)")
NOTICE_EXC_RE = re.compile(r"(?:回复|回函|取消|撤销|更正|独立董事|保荐|解除质押)")

# Date & weekday scrubbing regexes for strict blind-replay anonymization
RE_FULL_DATE_CN = re.compile(r"20\d{2}年\s*\d{1,2}月\s*\d{1,2}日")
RE_FULL_DATE_ISO = re.compile(r"20\d{2}[-/.]\d{1,2}[-/.]\d{1,2}")
RE_MD_DATE_CN = re.compile(r"\d{1,2}月\d{1,2}日")
RE_MD_BRACKET = re.compile(r"(?<=【)\s*\d{1,2}\.\d{1,2}")
RE_YEAR_CN = re.compile(r"202[4-9]年?")
RE_WEEKDAY = re.compile(r"(?:星期[一二三四五六日天]|周[一二三四五六日天](?![期边转末报全]))")
RE_MMDD_TAG = re.compile(r"(?<![A-Za-z0-9])\d{4}(?=[-‑—_：:\s]*(?:[\u4e00-\u9fff]|早|晚|午|纪要|调研))")
RE_CODE6 = re.compile(r"(?<!\d)[036]\d{5}(?!\d)")
RE_OCR_CHROME = re.compile(r"(?:\d{2}:\d{2}\s+Q\s*鈴\s*X.*?App内打开|wX\.Zsxq\.com[^\s]*|\S+\|星主\s*近期\d{2}:\d{2})")
RE_CORP_PREFIX = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9\*]+?(?:股份有限公司|有限责任公司|集团股份有限公司)")


def scrub_text(text: str, anonymize: bool = True) -> str:
    """Clean whitespace and optionally scrub all calendar dates/weekdays."""
    s = " ".join(str(text or "").split())
    if not anonymize:
        return s
    s = RE_FULL_DATE_CN.sub("近期", s)
    s = RE_FULL_DATE_ISO.sub("近期", s)
    s = RE_MD_DATE_CN.sub("近期", s)
    s = RE_MD_BRACKET.sub("近期", s)
    s = RE_YEAR_CN.sub("当年", s)
    s = RE_WEEKDAY.sub("当日", s)
    s = RE_MMDD_TAG.sub("近期", s)
    s = RE_OCR_CHROME.sub("", s)
    return " ".join(s.split())


class PitMarketDataStore:
    """In-memory PIT data container strictly bounded to [2025-01-01, 2026-12-14]."""

    def __init__(self) -> None:
        assert "yfinance" not in sys.modules
        # 1. Load mainline_reflexivity_pit (STRICTLY NO fwd_* / score_* / quadrant / rk_*!)
        mr_cols = [
            "trade_date", "theme_layer", "theme_id", "theme_name", "n_const",
            "amt_yi", "mkt_amt_yi", "amt_share", "amt_surge_20d",
            "F_amt_share_1d_chg", "F_amt_share_2d_chg",
            "F_up_dn_spread_ratio", "F_up_dn_spread_ratio_2d",
            "F_big_core_up", "F_big_core_dn", "F_big_core_net",
            "F_zt_1d", "F_zt_breadth_2d", "F_20cm_elastic_cnt_2d", "F_early_seal_ratio_2d",
            "F_lhb_inst_net_2d_yi", "F_lhb_inst_cnt_2d", "F_margin_net_2d_chg",
            "theme_r1", "theme_rel_5d", "theme_rel_10d", "ex_5d_prior", "ex_10d_prior",
            "ext_yizi_cnt", "us_ret_1d", "F_us_decouple_signal",
            "F_reg_suppression_5d", "F_spiral_break_alert", "F_catalyst_waves_10d",
            "F_diffusion_new_5d", "F_diffusion_relay_5d",
        ]
        self.mr = pq.read_table(
            MR_PQ,
            columns=mr_cols,
            filters=[
                ("trade_date", ">=", DATE_MIN),
                ("trade_date", "<=", DATE_MAX),
                ("theme_layer", "=", "SUB_THEME"),
            ],
        ).to_pandas()
        self.cal: list[str] = sorted(self.mr["trade_date"].unique().tolist())
        self.d2i: dict[str, int] = {d: i for i, d in enumerate(self.cal)}

        # 2. Load stock_flow_chip_pit (trimmed columns, strictly 2025-01-01..2026-12-14)
        sfc_cols = [
            "date", "code6", "name", "mkt", "is_st", "listed_days",
            "high", "close", "pre_close", "ret", "amt_yi", "turn_pct",
            "is_zt", "is_yizi", "is_dt", "streak", "zdjk_active", "reg_risk_10d",
            "reg_letter_10d", "tox_90d",
        ]
        self.sfc = pq.read_table(
            SFC_PQ,
            columns=sfc_cols,
            filters=[("date", ">=", DATE_MIN), ("date", "<=", DATE_MAX)],
        ).to_pandas()
        self._precompute_daily_breadth()

        # 3. Load ZSXQ theme features (strictly 2025-01-01..2026-12-14)
        zt_cols = [
            "trade_date", "theme_id", "eod_avail_flag", "eod_indep_cnt",
            "eod_all_z60", "eod_all_surge60", "eod_price_hike_cnt",
            "eod_price_hike_first_surge", "eod_order_cat_cnt", "eod_minutes_cnt",
        ]
        self.zt = pq.read_table(
            ZSXQ_THEME_PQ,
            columns=zt_cols,
            filters=[
                ("trade_date", ">=", DATE_MIN),
                ("trade_date", "<=", DATE_MAX),
                ("theme_layer", "=", "SUB_THEME"),
            ],
        ).to_pandas()

        # 4. Load ZSXQ SSOT (strictly 2025-01-01..2026-12-14 & parsed_time <= T 23:59:59)
        zs_cols = [
            "eod_trade_date", "parsed_time", "category", "is_empty_or_ad",
            "is_recap", "is_price_hike", "is_order_cat", "is_minutes",
            "is_broker_report", "is_policy_macro", "is_cluster_head",
            "cluster_size", "full_clean_text",
        ]
        self.zs = pq.read_table(
            ZSXQ_SSOT_PQ,
            columns=zs_cols,
            filters=[("eod_trade_date", ">=", DATE_MIN), ("eod_trade_date", "<=", DATE_MAX)],
        ).to_pandas()
        # Enforce strict <= eod_trade_date 23:59:59 PIT (drops 2026-12-15 morning in 2026-12-14)
        self.zs = self.zs[
            self.zs["parsed_time"].astype(str) <= (self.zs["eod_trade_date"].astype(str) + " 23:59:59")
        ].reset_index(drop=True)
        self._fix_zsxq_theme_tail_pit()

        # 5. Load policy events strictly 2025-01-01..2026-12-14
        pe_cols = ["event_date", "tradable_date", "release_slot", "speaker_or_body", "title_or_occasion", "named_sectors_joined"]
        self.policy = pq.read_table(
            POLICY_PQ,
            columns=pe_cols,
            filters=[("event_date", ">=", DATE_MIN), ("event_date", "<=", DATE_MAX)],
        ).to_pandas()
        if POLICY_LIVE_JSON.exists():
            try:
                live_ev = json.loads(POLICY_LIVE_JSON.read_text(encoding="utf-8")).get("events", [])
                extra = []
                seen_titles = set(zip(self.policy["event_date"].astype(str), self.policy["title_or_occasion"].astype(str)))
                for e in live_ev:
                    ed = str(e.get("event_date") or "")[:10]
                    tt = str(e.get("title_or_occasion") or "")
                    if DATE_MIN <= ed <= DATE_MAX and (ed, tt) not in seen_titles:
                        extra.append({
                            "event_date": ed,
                            "tradable_date": str(e.get("tradable_date") or ""),
                            "release_slot": str(e.get("release_slot") or ""),
                            "speaker_or_body": str(e.get("speaker_or_body") or ""),
                            "title_or_occasion": tt,
                            "named_sectors_joined": str(e.get("named_sectors_joined") or ""),
                        })
                if extra:
                    self.policy = pd.concat([self.policy, pd.DataFrame(extra)], ignore_index=True)
            except Exception:
                pass
        self.policy = self.policy.sort_values("event_date").reset_index(drop=True)

        # 6. Lazy caches for stock->SUB_THEME lookup (only queried for streak >= 3 stocks)
        self._cb_df: pd.DataFrame | None = None
        self._sw_df: pd.DataFrame | None = None
        self._mainop_rx = {
            tid: re.compile("|".join(td._w(t) for t in terms))
            for tid, terms in MAINOP_STRICT_TERMS.items()
        }
        self._sub_kw_rx = td.compile_keyword_map({x[0]: x[3] for x in td.SUB_THEME_DEFS})

    def _fix_zsxq_theme_tail_pit(self) -> None:
        """If 2026-12-14 zsxq_theme_pit_features included > 23:59:59 posts, recompute strictly <= 2026-12-14 23:59:59."""
        tail_dt = "2026-12-14"
        sub_z = self.zs[(self.zs["eod_trade_date"] == tail_dt) & (~self.zs["is_empty_or_ad"]) & (~self.zs["is_recap"])]
        if sub_z.empty:
            return
        kw_rx = td.compile_keyword_map({x[0]: x[3] for x in td.SUB_THEME_DEFS})
        cnt_all = defaultdict(int)
        cnt_ph = defaultdict(int)
        cnt_oc = defaultdict(int)
        cnt_mn = defaultdict(int)
        seen_clusters = set()
        for r in sub_z.itertuples(index=False):
            txt = str(r.full_clean_text or "")
            sig = txt[:24]
            if sig in seen_clusters:
                continue
            seen_clusters.add(sig)
            for tid, rx in kw_rx.items():
                if rx.search(txt):
                    cnt_all[tid] += 1
                    if r.is_price_hike:
                        cnt_ph[tid] += 1
                    if r.is_order_cat:
                        cnt_oc[tid] += 1
                    if r.is_minutes:
                        cnt_mn[tid] += 1
        # Update 2026-12-14 z60 and surge60 using prior 60 trading days from self.zt
        idx_t = self.d2i.get(tail_dt)
        if idx_t is None or idx_t < 60:
            return
        prior_dts = set(self.cal[idx_t - 60:idx_t])
        prior_zt = self.zt[(self.zt["trade_date"].isin(prior_dts)) & (self.zt["eod_avail_flag"] == 1)]
        if prior_zt.empty:
            return
        mu_map = prior_zt.groupby("theme_id")["eod_indep_cnt"].mean().to_dict()
        sd_map = prior_zt.groupby("theme_id")["eod_indep_cnt"].std().fillna(0.3).to_dict()
        mask14 = self.zt["trade_date"] == tail_dt
        for idx_row in self.zt.index[mask14]:
            tid = str(self.zt.at[idx_row, "theme_id"])
            c_new = float(cnt_all.get(tid, 0))
            mu = float(mu_map.get(tid, 0.0))
            sd = max(float(sd_map.get(tid, 0.3)), 0.3)
            self.zt.at[idx_row, "eod_indep_cnt"] = int(c_new)
            self.zt.at[idx_row, "eod_all_z60"] = round((c_new - mu) / sd, 4)
            self.zt.at[idx_row, "eod_all_surge60"] = round(c_new / max(mu, 0.15), 3)
            self.zt.at[idx_row, "eod_price_hike_cnt"] = int(cnt_ph.get(tid, 0))
            self.zt.at[idx_row, "eod_order_cat_cnt"] = int(cnt_oc.get(tid, 0))
            self.zt.at[idx_row, "eod_minutes_cnt"] = int(cnt_mn.get(tid, 0))

    def _precompute_daily_breadth(self) -> None:
        df = self.sfc
        lim = df["mkt"].map({"SH10": 0.10, "SZ10": 0.10, "20cm": 0.20, "30cm": 0.30}).fillna(0.10).to_numpy()
        pre_c = df["pre_close"].to_numpy(dtype=np.float64)
        high_p = df["high"].to_numpy(dtype=np.float64)
        lim_px = np.floor(pre_c * (1.0 + lim) * 100.0 + 0.5 + 1e-6) / 100.0
        is_st = df["is_st"].to_numpy(dtype=bool)
        listed_ok = df["listed_days"].to_numpy(dtype=np.int32) > 5
        is_zt = df["is_zt"].to_numpy(dtype=bool)
        touched = (~is_st) & listed_ok & (pre_c > 0) & (high_p >= lim_px - 0.005)
        df = df.assign(_broken=touched & (~is_zt))

        self.daily_stats: dict[str, dict[str, Any]] = {}
        prev_zt_codes: set[str] = set()
        prev_streak_cnt: dict[int, int] = {}

        for dt_s in self.cal:
            cur = df[df["date"] == dt_s]
            if cur.empty:
                continue
            valid = cur[~cur["is_st"]]
            amt_sum = float(cur["amt_yi"].sum())
            adv_pct = float((valid["ret"] > 0).mean() * 100.0) if len(valid) else 0.0
            zt_cur = cur[cur["is_zt"]]
            zt_cnt = int(len(zt_cur))
            yizi_cnt = int(cur["is_yizi"].sum())
            dt_cnt = int(cur["is_dt"].sum())
            brk_cnt = int(cur["_broken"].sum())
            brk_rate = brk_cnt / max(zt_cnt + brk_cnt, 1) * 100.0
            max_streak = int(zt_cur["streak"].max()) if zt_cnt > 0 else 0

            s_counts = {k: int((zt_cur["streak"] == k).sum()) for k in (1, 2, 3, 4)}
            s_counts[5] = int((zt_cur["streak"] >= 5).sum())

            p12 = (s_counts[2] / prev_streak_cnt[1] * 100.0) if prev_streak_cnt.get(1, 0) > 0 else np.nan
            p23 = (s_counts[3] / prev_streak_cnt[2] * 100.0) if prev_streak_cnt.get(2, 0) > 0 else np.nan
            p34 = (s_counts[4] / prev_streak_cnt[3] * 100.0) if prev_streak_cnt.get(3, 0) > 0 else np.nan

            big_loss_rate = np.nan
            prev_zt_avg_ret = np.nan
            if prev_zt_codes:
                pz_df = cur[cur["code6"].isin(prev_zt_codes)]
                if len(pz_df) > 0:
                    big_loss_rate = float((pz_df["ret"] <= -0.05).mean() * 100.0)
                    prev_zt_avg_ret = float(pz_df["ret"].mean() * 100.0)

            self.daily_stats[dt_s] = {
                "amt_yi": amt_sum,
                "adv_pct": adv_pct,
                "zt_cnt": zt_cnt,
                "yizi_cnt": yizi_cnt,
                "dt_cnt": dt_cnt,
                "brk_cnt": brk_cnt,
                "brk_rate": brk_rate,
                "max_streak": max_streak,
                "s1": s_counts[1],
                "s2": s_counts[2],
                "s3": s_counts[3],
                "s4": s_counts[4],
                "s5p": s_counts[5],
                "p12": p12,
                "p23": p23,
                "p34": p34,
                "prev_zt_big_loss_pct": big_loss_rate,
                "prev_zt_avg_ret": prev_zt_avg_ret,
            }
            prev_zt_codes = set(zt_cur["code6"].astype(str))
            prev_streak_cnt = {
                1: s_counts[1],
                2: s_counts[2],
                3: s_counts[3],
                4: int((zt_cur["streak"] >= 4).sum()),
            }

    def _resolve_stock_subthemes_pit(self, code6: str, trade_date: str) -> tuple[list[str], str]:
        """Strictly PIT (<= trade_date) lookup of a high-streak stock's SUB_THEMEs and KPL plate."""
        if self._cb_df is None:
            cb = pd.read_parquet(CB_PQ, columns=["record_type", "pit_avail_date", "code", "item_name", "revenue_pct"])
            cb = cb[cb["pit_avail_date"].astype(str).str[:10] <= DATE_MAX].copy()
            cb["c6"] = cb["code"].astype(str).str.zfill(6)
            self._cb_df = cb
        if self._sw_df is None:
            sw = pd.read_parquet(SW_PQ, columns=["code", "start_date", "sw3"])
            sw = sw[sw["start_date"].astype(str).str[:10] <= DATE_MAX].copy()
            sw["c6"] = sw["code"].astype(str).str.zfill(6)
            self._sw_df = sw

        subs: list[str] = []
        plate_lbl = ""

        # 1. zt_micro_tape <= trade_date
        if ZT_DB.exists():
            conn_z = sqlite3.connect(f"file:{ZT_DB}?mode=ro", uri=True)
            rows_z = conn_z.execute(
                "SELECT plate_name, reason_desc FROM zt_micro_tape WHERE sec_code=? AND trade_date<=? ORDER BY trade_date DESC LIMIT 3",
                (code6, trade_date),
            ).fetchall()
            conn_z.close()
            for pname, rdesc in rows_z:
                if pname and not plate_lbl:
                    plate_lbl = str(pname)
                raw = f"{pname or ''}+{str(rdesc or '').split('；')[0]}"
                for part in re.split(r"[+、,，；;()（）]", raw):
                    for tid in KPL_TO_SUB.get(part.strip(), []):
                        if tid not in subs:
                            subs.append(tid)

        # 2. a_concept_business_pit <= trade_date
        cb_s = self._cb_df[(self._cb_df["c6"] == code6) & (self._cb_df["pit_avail_date"].astype(str).str[:10] <= trade_date)]
        if not cb_s.empty:
            mp = cb_s[cb_s["record_type"] == "MAINOP_PRODUCT_PIT"]
            for it, rpct in zip(mp["item_name"], mp["revenue_pct"]):
                if pd.notna(rpct) and float(rpct) < 0.12:
                    continue
                s_it = str(it or "")
                for tid, rx in self._mainop_rx.items():
                    if rx.search(s_it) and tid not in subs:
                        subs.append(tid)
            kp = cb_s[cb_s["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"]
            for it in kp["item_name"]:
                for part in re.split(r"[+、,，()（）]", str(it or "")):
                    for tid in KPL_TO_SUB.get(part.strip(), []):
                        if tid not in subs:
                            subs.append(tid)

        # 3. SW3 <= trade_date
        sw_s = self._sw_df[(self._sw_df["c6"] == code6) & (self._sw_df["start_date"].astype(str).str[:10] <= trade_date)]
        if not sw_s.empty:
            last_sw3 = str(sw_s.sort_values("start_date").iloc[-1]["sw3"] or "")
            if not plate_lbl and last_sw3:
                plate_lbl = last_sw3
            for tid in SW3_TO_SUB.get(last_sw3, []):
                if tid not in subs:
                    subs.append(tid)

        return subs[:3], plate_lbl

    def _query_high_streak_notices_pit(self, code6: str, sec_name: str, prev_td: str, trade_date: str, anonymize: bool) -> list[str]:
        """Strictly PIT <= trade_date 23:59:59 notices for prev_td..trade_date."""
        if not CNINFO_DB.exists():
            return []
        conn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        rows = conn.execute(
            "SELECT pub_datetime_cst, title FROM notices WHERE sec_code=? AND pub_datetime_cst >= ? AND pub_datetime_cst <= ? ORDER BY pub_datetime_cst DESC",
            (code6, f"{prev_td} 00:00:00", f"{trade_date} 23:59:59"),
        ).fetchall()
        conn.close()
        hits: list[str] = []
        seen = set()
        nm_clean = sec_name.replace("Ａ", "A").strip()
        for pdt, ttl in rows:
            ttl_s = str(ttl or "")
            if not NOTICE_RISK_RE.search(ttl_s) or NOTICE_EXC_RE.search(ttl_s):
                continue
            tag = "当日" if str(pdt)[:10] == trade_date else "前1日"
            clean_t = ttl_s
            for v in (sec_name, nm_clean):
                if v:
                    clean_t = clean_t.replace(f"{v}:", "").replace(f"{v}：", "").replace(v, "[高标]")
            clean_t = RE_CORP_PREFIX.sub("", clean_t).lstrip(":： ")
            clean_t = scrub_text(clean_t, anonymize=anonymize)[:34]
            if clean_t not in seen:
                seen.add(clean_t)
                hits.append(f"{tag}:{clean_t}")
        return hits[:2]

    def build_packet(self, trade_date: str, section_id: str = "#00", anonymize: bool = True) -> dict[str, Any]:
        assert DATE_MIN <= trade_date <= DATE_MAX, f"Date {trade_date} out of strict 2Y window!"
        idx = self.d2i.get(trade_date)
        if idx is None:
            raise ValueError(f"Trade date {trade_date} not in calendar")

        prev_td = self.cal[idx - 1] if idx > 0 else trade_date
        win5_dts = self.cal[max(0, idx - 4):idx + 1]
        win20_dts = self.cal[max(0, idx - 19):idx + 1]

        # --- Part 1: Market & Sentiment Structure ---
        st_cur = self.daily_stats[trade_date]
        amt_5d_seq = [round(self.daily_stats[d]["amt_yi"]) for d in win5_dts if d in self.daily_stats]
        adv_5d_seq = [round(self.daily_stats[d]["adv_pct"], 1) for d in win5_dts if d in self.daily_stats]
        amt_20d_avg = np.mean([self.daily_stats[d]["amt_yi"] for d in win20_dts if d in self.daily_stats])
        amt_ratio_20 = st_cur["amt_yi"] / max(amt_20d_avg, 1.0)
        amt_chg_5d = ((st_cur["amt_yi"] / max(amt_5d_seq[0], 1.0)) - 1.0) * 100.0 if len(amt_5d_seq) >= 2 else 0.0

        def _fmt_pct(v: float) -> str:
            return f"{v:.1f}%" if np.isfinite(v) else "NA"

        p34_str = _fmt_pct(st_cur["p34"])
        if st_cur["s4"] == 0 and idx > 0 and self.daily_stats.get(prev_td, {}).get("s3", 0) > 0:
            p34_str += "(3进4断层)"

        sfc_cur = self.sfc[self.sfc["date"] == trade_date]
        high_df = sfc_cur[(sfc_cur["is_zt"]) & (sfc_cur["streak"] >= 3)].sort_values(
            ["streak", "amt_yi"], ascending=[False, False]
        ).head(6)

        high_lines: list[str] = []
        high_theme_ids: set[str] = set()
        high_risk_theme_ids: set[str] = set()
        for rank_i, (_, hr) in enumerate(high_df.iterrows(), 1):
            c6 = str(hr["code6"]).zfill(6)
            nm = str(hr["name"] or "")
            sub_ids_h, plate_lbl = self._resolve_stock_subthemes_pit(c6, trade_date)
            high_theme_ids.update(sub_ids_h)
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
            if notices_h or extra_flags:
                high_risk_theme_ids.update(sub_ids_h)
            yizi_tag = "缩量一字" if bool(hr["is_yizi"]) else "换手封板"
            notice_str = "；".join(notices_h + extra_flags) if (notices_h or extra_flags) else "无减值/立案/问询异常公告"
            high_lines.append(
                f"  - 高标{rank_i}: {int(hr['streak'])}连板 | 题材:[{sub_lbl}] | 成交{float(hr['amt_yi']):.2f}亿(换手{float(hr['turn_pct']):.1f}%) | {yizi_tag} | 公告:{notice_str}"
            )

        # --- Part 2: 60 SUB_THEME Multi-View Objective Union (ZERO scoring formula!) ---
        mr_cur = self.mr[self.mr["trade_date"] == trade_date].copy()
        zt_cur_df = self.zt[self.zt["trade_date"] == trade_date].copy()
        if not zt_cur_df.empty:
            mr_cur = mr_cur.merge(
                zt_cur_df[["theme_id", "eod_avail_flag", "eod_indep_cnt", "eod_all_z60", "eod_all_surge60",
                           "eod_price_hike_cnt", "eod_price_hike_first_surge", "eod_order_cat_cnt", "eod_minutes_cnt"]],
                on="theme_id", how="left",
            )
        else:
            for c in ("eod_avail_flag", "eod_indep_cnt", "eod_all_z60", "eod_all_surge60",
                      "eod_price_hike_cnt", "eod_price_hike_first_surge", "eod_order_cat_cnt", "eod_minutes_cnt"):
                mr_cur[c] = np.nan

        mkt_yizi_t2 = int(mr_cur["ext_yizi_cnt"].max()) if not mr_cur.empty else 0
        mr_cur["theme_yizi_cnt"] = np.maximum(mkt_yizi_t2 - mr_cur["ext_yizi_cnt"].fillna(mkt_yizi_t2), 0).astype(int)

        tags_by_tid: dict[str, list[str]] = defaultdict(list)
        def _mark(sub_df: pd.DataFrame, tag: str) -> None:
            for tid in sub_df["theme_id"]:
                if tag not in tags_by_tid[tid]:
                    tags_by_tid[tid].append(tag)

        _mark(mr_cur.sort_values("amt_share", ascending=False).head(8), "成交Top")
        _mark(mr_cur.sort_values("F_amt_share_2d_chg", ascending=False).head(5), "吸金")
        _mark(mr_cur.sort_values("F_amt_share_2d_chg", ascending=True).head(4), "失血")
        _mark(mr_cur.sort_values("F_lhb_inst_net_2d_yi", ascending=False).head(5), "机构买")
        _mark(mr_cur[mr_cur["F_lhb_inst_net_2d_yi"] < -0.1].sort_values("F_lhb_inst_net_2d_yi", ascending=True).head(4), "机构卖")
        _mark(mr_cur[mr_cur["F_zt_1d"] > 0].sort_values("F_zt_1d", ascending=False).head(5), "涨停聚")
        _mark(mr_cur.sort_values("F_big_core_net", ascending=False).head(4), "大票强")

        # Forward-looking ("前视镜") objective views:
        subdued = mr_cur[(mr_cur["theme_r1"] <= 0.005) & (mr_cur["theme_rel_5d"] <= 0.025)]
        _mark(subdued[subdued["F_lhb_inst_net_2d_yi"] >= 0.3].sort_values("F_lhb_inst_net_2d_yi", ascending=False).head(4), "分歧吸金")
        _mark(subdued[subdued["F_amt_share_2d_chg"] >= 0.001].sort_values("F_amt_share_2d_chg", ascending=False).head(4), "滞涨升份额")

        us_up = mr_cur[mr_cur["us_ret_1d"].notna() & (mr_cur["us_ret_1d"] >= 0.015)].sort_values("us_ret_1d", ascending=False)
        _mark(us_up.head(4), "美股强映射")
        _mark(mr_cur[mr_cur["F_us_decouple_signal"] == 1].head(3), "美跌抗跌")

        zt_ok = mr_cur[mr_cur["eod_avail_flag"] == 1]
        if not zt_ok.empty:
            _mark(zt_ok.sort_values("eod_all_z60", ascending=False).head(5), "星球异动")
            _mark(zt_ok[zt_ok["eod_price_hike_first_surge"] == 1].sort_values("eod_price_hike_cnt", ascending=False).head(3), "涨价首异")

        for tid in high_theme_ids:
            if tid in set(mr_cur["theme_id"]):
                tags_by_tid[tid].append("含高标" + ("(有雷/一字)" if tid in high_risk_theme_ids else ""))

        selected_tids = list(tags_by_tid.keys())
        sel_df = mr_cur[mr_cur["theme_id"].isin(selected_tids)].sort_values("amt_share", ascending=False)

        theme_lines: list[str] = []
        for _, r in sel_df.iterrows():
            tid = str(r["theme_id"])
            us_s = f"{float(r['us_ret_1d'])*100:+.1f}%" if pd.notna(r["us_ret_1d"]) else "NA"
            if pd.notna(r.get("eod_avail_flag")) and int(r["eod_avail_flag"]) == 1:
                zq_s = f"{int(r['eod_indep_cnt'])}/{float(r['eod_all_z60']):+.1f}({int(r['eod_price_hike_cnt'])}/{int(r['eod_order_cat_cnt'])})"
            else:
                zq_s = "NA"
            tags_s = ",".join(tags_by_tid[tid][:3])
            brk_flag = "*" if int(r["F_spiral_break_alert"]) == 1 else ""
            theme_lines.append(
                f"{tid}|{r['theme_name']}|{float(r['theme_r1'])*100:+.1f}%|{float(r['theme_rel_5d'])*100:+.1f}%|"
                f"{float(r['theme_rel_10d'])*100:+.1f}%|{float(r['amt_share'])*100:.2f}%({float(r['F_amt_share_2d_chg'])*100:+.2f}%)|"
                f"{int(r['F_zt_1d'])}/{int(r['theme_yizi_cnt'])}|{int(r['F_big_core_net']):+d}|"
                f"{float(r['F_lhb_inst_net_2d_yi']):+.2f}|{us_s}|{zq_s}|{tags_s}{brk_flag}"
            )

        # --- Part 3: ZSXQ & Policy Summaries (strict <= trade_date 23:59:59) ---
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
                clean_t = scrub_text(raw_t, anonymize=anonymize)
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
                cat_lbl = str(zr["category"] or "快讯")
                zs_lines.append(f"  - [{cat_lbl}|聚{int(zr['cluster_size'])}] {clean_t[:56]}")
                if len(zs_lines) >= 6:
                    break

        # Policy events in trailing 3 trading days strictly <= trade_date
        p_win_start = self.cal[max(0, idx - 2)]
        pe_sub = self.policy[
            (self.policy["event_date"] >= p_win_start) & (self.policy["event_date"] <= trade_date)
        ].sort_values("event_date", ascending=False)
        pol_lines: list[str] = []
        seen_pol = set()
        for _, pr in pe_sub.iterrows():
            ttl = scrub_text(str(pr["title_or_occasion"] or ""), anonymize=anonymize)
            if ttl in seen_pol or not ttl:
                continue
            seen_pol.add(ttl)
            day_tag = "当日" if str(pr["event_date"]) == trade_date else "近3日"
            secs = str(pr["named_sectors_joined"] or "")
            sec_note = f" (点名:{secs[:35]})" if secs and secs != "市场情绪敏感板块" else ""
            pol_lines.append(f"  - [{day_tag}·{pr['speaker_or_body']}] {ttl[:68]}{sec_note}")
            if len(pol_lines) >= 3:
                break

        # Assemble compact text packet
        header_lbl = f"市场截面编号：{section_id}" if anonymize else f"市场截面：{trade_date} ({section_id})"
        p1_block = [
            header_lbl,
            "",
            "【一、大盘量能与情绪结构】",
            f"- 全A成交额：{st_cur['amt_yi']:.0f}亿（近5日：{amt_5d_seq}，5日变动{amt_chg_5d:+.1f}%，较20日均量{amt_ratio_20:.2f}x）",
            f"- 市场广度：上涨家数占比 {st_cur['adv_pct']:.1f}%（近5日轨迹：{adv_5d_seq}%）",
            f"- 涨跌停与炸板：涨停{st_cur['zt_cnt']}家（含一字{st_cur['yizi_cnt']}家）| 跌停{st_cur['dt_cnt']}家 | 炸板{st_cur['brk_cnt']}家(炸板率{st_cur['brk_rate']:.1f}%)",
            f"- 连板梯队：最高{st_cur['max_streak']}板 | 1板{st_cur['s1']} / 2板{st_cur['s2']} / 3板{st_cur['s3']} / 4板{st_cur['s4']} / 5板+{st_cur['s5p']} | 晋级率 1进2={_fmt_pct(st_cur['p12'])}, 2进3={_fmt_pct(st_cur['p23'])}, 3进4={p34_str}",
            f"- 昨涨停今日表现：均涨{_fmt_pct(st_cur['prev_zt_avg_ret'])}，大面率(<= -5%){_fmt_pct(st_cur['prev_zt_big_loss_pct'])}",
            "- 高标警示(streak>=3)：",
        ] + (high_lines if high_lines else ["  - 当日无 3 连板及以上高标"])

        p2_block = [
            "",
            f"【二、60细分题材客观切片并集（{len(theme_lines)}个赛道，按成交占比降序，零主观打分）】",
            "ID|名称|日涨|5日超|10日超|成交占比(2日变动)|涨停/一字|大票净|2日机构亿|美股1日|星球条/z60(价/单)|切片(*=高位分歧)",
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
    parser = argparse.ArgumentParser(description="Generate strictly PIT objective market fact packet")
    parser.add_argument("--date", required=True, help="Trade date YYYY-MM-DD (in 2025-01-01..2026-12-14)")
    parser.add_argument("--section-id", default="#TEST", help="Anonymized section label")
    parser.add_argument("--no-anonymize", action="store_true", help="Disable date anonymization")
    args = parser.parse_args()

    store = PitMarketDataStore()
    res = store.build_packet(args.date, section_id=args.section_id, anonymize=not args.no_anonymize)
    print(res["packet_text"])
    print(f"\n--- META: bytes={res['byte_len']}, themes={res['n_themes_shown']} ---", file=sys.stderr)


if __name__ == "__main__":
    main()
