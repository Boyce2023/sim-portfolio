#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_rd073_packet.py — RD073 全行业无偏见 32行业/221条L3核心池 · 严格PIT零诱导客观数据包生成器

绝对铁律：
1. 严格只做近 2 年（2025-01-01 至 2026-12-14），严禁评测或汇报任何 2021-2024 截面（仅允许读取 2024-12-01 起 SFC 作 2025-01 首月 20 日均线与份额滑窗缓冲）。
2. 严禁 import yfinance；所有 SQLite 连接强制 ?mode=ro；OMP_NUM_THREADS=1；控制内存 < 1.5GB。
3. 严禁读取任何 fwd_*、score_*、quadrant、rk_* 列，绝对零线性打分公式、零固定四步模板、零诱导性主观标签。
4. 只选赛道，彻底不管个股（高标与帖子彻底脱敏个股名称/代码/日期/星期）。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import re
import resource
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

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

SFC_BUF_MIN = "2024-12-01"
DATE_MIN = "2025-01-01"
DATE_MAX = "2026-12-14"

L3_POOL_JSON = DATA_DIR / "mainline_master/l3_core_pools_latest.json"
SFC_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
ZSXQ_STOCK_PQ = FS_DIR / "zsxq_stock_pit_features.parquet"
ZSXQ_SSOT_PQ = DATA_DIR / "zsxq_unified_ssot_pit.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
ZT_DB = DATA_DIR / "zt_micro_tape_5y_pit.db"
CB_PQ = DATA_DIR / "a_concept_business_pit.parquet"
SW_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
POLICY_PQ = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/master_events_v2_latest.parquet"
POLICY_LIVE_JSON = ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/live_events_store.json"

SUB_NAME_MAP: dict[str, str] = {x[0]: x[1] for x in td.SUB_THEME_DEFS}

NOTICE_RISK_RE = re.compile(r"(?:减值|立案|问询|监管工作函|监管函|关注函|风险提示|异常波动|重点监控|减持|退市)")
NOTICE_EXC_RE = re.compile(r"(?:回复|回函|取消|撤销|更正|独立董事|保荐|解除质押)")

RE_FULL_DATE_CN = re.compile(r"20\d{2}年\s*\d{1,2}月\s*\d{1,2}日")
RE_FULL_DATE_ISO = re.compile(r"20\d{2}[-/.]\d{1,2}[-/.]\d{1,2}")
RE_MD_DATE_CN = re.compile(r"\d{1,2}月\d{1,2}日")
RE_MD_BRACKET = re.compile(r"(?<=【)\s*\d{1,2}\.\d{1,2}")
RE_YEAR_CN = re.compile(r"202[4-9]年?")
RE_WEEKDAY = re.compile(r"(?:星期[一二三四五六日天]|周[一二三四五六日天](?![期边转末报全]))")
RE_MMDD_TAG = re.compile(r"(?<![A-Za-z0-9])\d{4}(?=[-‑—_：:\s]*(?:[\u4e00-\u9fff]|早|晚|午|纪要|调研))")
RE_YYMMDD = re.compile(r"(?<!\d)2[456](?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?!\d)")
RE_YYMM_PDF = re.compile(r"(?<!\d)2[456](?:0[1-9]|1[0-2])(?=\.pdf|\s|\.pd|[-_]|$)")
RE_MMDD_HYPHEN = re.compile(r"(?<=[-—_：:\s#])(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])(?![0-9A-Za-z])")
RE_YEAR_MM = re.compile(r"当年\s*(?:0[1-9]|1[0-2])(?=\s|[^\d]|$)")
RE_MONTH_CN = re.compile(r"(?<!\d)(?:1[0-2]|[1-9])月(?=(?:初|中|底|份|以来|至今|国内|数据|起|将|或|新))")
RE_CODE6 = re.compile(r"(?<!\d)[036]\d{5}(?!\d)")
RE_OCR_CHROME = re.compile(r"(?:\d{2}:\d{2}\s+Q\s*鈴\s*X.*?App内打开|wX\.Zsxq\.com[^\s]*|\S+\|星主\s*近期\d{2}:\d{2})")
RE_CORP_PREFIX = re.compile(r"^[\u4e00-\u9fffA-Za-z0-9\*]+?(?:股份有限公司|有限责任公司|集团股份有限公司)")
RE_QUOTE_SHELL = re.compile(r"^(?:[（(]板块引用[:：][^）)]+[）)]|今天\d{1,2}\.\d{1,2}群发[,，]?\s*全文如下)")

ZS_NOISE_HEAD_TERMS = (
    "今日上传文件列表", "复盘", "盘前策略", "盘前热点", "盘中热点",
    "信息总结", "早间信息", "晚间信息", "段子汇总", "收盘综述", "收评观点",
    "一些讨论点", "舆情热点", "舆情热度", "概念股汇总", "概念谷汇总",
    "热点聚焦", "涨停板复盘", "涨停复盘", "条件选股", "韭研公社", "盘面复盘",
)


def is_zs_noise(raw_t: str) -> bool:
    s = " ".join(str(raw_t or "").split())
    if len(s) < 18:
        return True
    if any(b in s[:55] for b in ZS_NOISE_HEAD_TERMS):
        return True
    if any(b in s[:110] for b in ("条件选股", "概念股汇总", "概念谷汇总", "韭研公社", "我的自选", "盘前热点事件", "板块涨停板复盘", "今日段子汇总")):
        return True
    if (s[:35].count("#调研纪要#") + s[:35].count("#国内研报#") + s[:35].count("#财联社VIP#")) >= 1 and (s.count(".pdf") + s.count(".mp3") >= 2):
        return True
    return False


def _zs_dedup_sig(clean_t: str) -> tuple[str, set[str]] | None:
    stripped = RE_QUOTE_SHELL.sub("", clean_t).strip()
    stripped = re.sub(r"^(?:[\u4e00-\u9fffA-Za-z0-9\s，,]{2,24}今天\d{1,2}\.\d{1,2}群发[,，]?\s*全文如下\s*)", "", stripped)
    norm_c = re.sub(r"[\W_]+", "", stripped or clean_t)[:45]
    if len(norm_c) < 12:
        return None
    head_key = re.sub(r"(?:轮值董事长|董事长|总经理|首席执行官|CEO)", "", norm_c)[:5]
    grams = {norm_c[i:i + 2] for i in range(len(norm_c[:28]) - 1)}
    return head_key, grams


def scrub_text_v2(text: str, anonymize: bool = True) -> str:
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
    s = RE_YYMMDD.sub("近期", s)
    s = RE_YYMM_PDF.sub("近期", s)
    s = RE_MMDD_HYPHEN.sub("近期", s)
    s = RE_YEAR_MM.sub("近期", s)
    s = RE_MONTH_CN.sub("近期", s)
    return " ".join(s.split())


def load_l3_pools() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[str]]]:
    """Load 221 audited L3 core pools with deterministic L3_001..L3_221 IDs."""
    raw = json.loads(L3_POOL_JSON.read_text(encoding="utf-8"))
    pools: list[dict[str, Any]] = []
    l3_map: dict[str, dict[str, Any]] = {}
    code_to_l3: dict[str, list[str]] = defaultdict(list)
    idx = 1
    for l1_name, arr in raw["l1_segments"].items():
        for item in arr:
            lid = f"L3_{idx:03d}"
            l3_name = str(item["seg"]).strip()
            codes = list(dict.fromkeys(str(c).zfill(6) for c in item["codes"]))
            entry = {
                "id": lid,
                "l1": l1_name,
                "l3": l3_name,
                "label": f"{l1_name}::{l3_name}",
                "codes": codes,
                "n_pool": len(codes),
            }
            pools.append(entry)
            l3_map[lid] = entry
            for c in codes:
                code_to_l3[c].append(lid)
            idx += 1
    return pools, l3_map, dict(code_to_l3)


def get_rss_mb() -> float:
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0


class RD073DataStore:
    """Low-RAM strictly PIT data store for 221 L3 core pools across 2025-01-01..2026-12-14."""

    def __init__(self, target_dates: list[str] | None = None, load_text_sources: bool = True) -> None:
        assert "yfinance" not in sys.modules
        self.pools, self.l3_map, self.code_to_l3 = load_l3_pools()
        self.pool_codes = sorted(self.code_to_l3.keys())
        self.c2j: dict[str, int] = {c: j for j, c in enumerate(self.pool_codes)}
        self.target_dates = sorted(set(target_dates)) if target_dates else None

        # 1. Stream-read SFC [2024-12-01..2026-12-14] in two chronological halves to keep peak RSS < 1.1GB
        sfc_cols = [
            "date", "code6", "name", "mkt", "is_st", "listed_days",
            "open", "high", "close", "pre_close", "ret", "open_ret",
            "amt_yi", "turn_pct", "float_mv_yi",
            "is_zt", "is_yizi", "is_dt", "streak",
            "lhb_inst_net_1d_yi", "lhb_inst_net_yi",
            "zdjk_active", "reg_risk_10d", "reg_letter_10d", "tox_90d",
        ]
        if not load_text_sources:
            sfc_cols = [
                "date", "code6", "mkt", "is_st", "listed_days",
                "open", "close", "pre_close", "ret", "open_ret",
                "amt_yi", "is_zt", "is_yizi",
            ]

        chunks = [
            (ds.field("date") >= SFC_BUF_MIN) & (ds.field("date") <= "2025-06-30"),
            (ds.field("date") >= "2025-07-01") & (ds.field("date") <= "2025-12-31"),
            (ds.field("date") >= "2026-01-01") & (ds.field("date") <= "2026-06-30"),
            (ds.field("date") >= "2026-07-01") & (ds.field("date") <= DATE_MAX),
        ]
        self.buf_cal = []
        self.buf_amt_yi = {}
        self.daily_stats = {}
        self._high_streak_by_date = defaultdict(list)
        prev_zt_codes: set[str] = set()
        prev_streak_cnt: dict[int, int] = {}

        # Accumulate filtered pool-stock rows across the two chunks (only 2160 codes -> small!)
        pool_chunks: list[pd.DataFrame] = []
        pool_cols = [
            "date", "code6", "mkt", "is_st", "listed_days",
            "open", "close", "pre_close", "ret", "open_ret",
            "amt_yi", "float_mv_yi", "is_zt", "is_yizi",
            "lhb_inst_net_1d_yi", "lhb_inst_net_yi",
        ] if load_text_sources else [
            "date", "code6", "mkt", "is_st", "listed_days",
            "open", "close", "pre_close", "ret", "open_ret",
            "amt_yi", "is_yizi",
        ]
        pool_set = set(self.pool_codes)

        for flt in chunks:
            sfc_part = ds.dataset(SFC_PQ, format="parquet").scanner(columns=sfc_cols, filter=flt).to_table().to_pandas()
            if load_text_sources:
                prev_zt_codes, prev_streak_cnt = self._precompute_daily_breadth_chunk(
                    sfc_part, prev_zt_codes, prev_streak_cnt
                )
                self._extract_high_streak_rows(sfc_part)
            else:
                dts_p = sorted(sfc_part["date"].astype(str).unique().tolist())
                self.buf_cal.extend(dts_p)
            sub_p = sfc_part[sfc_part["code6"].isin(pool_set)][pool_cols].copy()
            pool_chunks.append(sub_p)
            del sfc_part
            gc.collect()

        self.buf_cal = sorted(set(self.buf_cal))
        self.buf_d2i = {d: i for i, d in enumerate(self.buf_cal)}
        self.cal = [d for d in self.buf_cal if DATE_MIN <= d <= DATE_MAX]
        self.d2i = {d: i for i, d in enumerate(self.cal)}

        pool_sfc = pd.concat(pool_chunks, ignore_index=True)
        del pool_chunks
        self._precompute_sfc_l3_and_eval(pool_sfc, compute_features=load_text_sources)
        del pool_sfc
        gc.collect()

        # 2. Load ZSXQ SSOT & stock features strictly >= 2025-01-01 and <= eod_trade_date 23:59:59
        if load_text_sources:
            zs_filter = (
                (ds.field("eod_trade_date") >= DATE_MIN)
                & (ds.field("eod_trade_date") <= DATE_MAX)
                & (~ds.field("is_empty_or_ad"))
                & (~ds.field("is_recap"))
            )
            if self.target_dates:
                need_zs_dts = sorted(set(self.target_dates) | {"2026-12-14"})
                zs_filter = zs_filter & ds.field("eod_trade_date").isin(need_zs_dts)

            zs_cols = [
                "eod_trade_date", "parsed_time", "is_empty_or_ad", "is_recap",
                "is_price_hike", "is_order_cat", "is_minutes", "is_broker_report",
                "is_policy_macro", "is_cluster_head", "cluster_size",
                "pit_listed_tickers", "full_clean_text",
            ]
            zs_batches = []
            for b in ds.dataset(ZSXQ_SSOT_PQ, format="parquet").scanner(columns=zs_cols, filter=zs_filter).to_batches():
                dfb = b.to_pandas()
                dfb = dfb[dfb["parsed_time"].astype(str) <= (dfb["eod_trade_date"].astype(str) + " 23:59:59")]
                if not dfb.empty:
                    dfb["full_clean_text"] = dfb["full_clean_text"].astype(str).str[:400]
                    zs_batches.append(dfb)
            self.zs = pd.concat(zs_batches, ignore_index=True) if zs_batches else pd.DataFrame(columns=zs_cols)
            del zs_batches

            zs_stk_filter = (ds.field("trade_date") >= DATE_MIN) & (ds.field("trade_date") <= "2026-12-13")
            if self.target_dates:
                need_stk_dts = [d for d in self.target_dates if d <= "2026-12-13"]
                if need_stk_dts:
                    zs_stk_filter = zs_stk_filter & ds.field("trade_date").isin(need_stk_dts)
            zs_stk = ds.dataset(ZSXQ_STOCK_PQ, format="parquet").scanner(
                columns=["trade_date", "code6", "eod_indep_cnt", "eod_price_hike_cnt", "eod_order_cat_cnt"],
                filter=zs_stk_filter,
            ).to_table().to_pandas()
            zs_stk = zs_stk[zs_stk["code6"].isin(self.c2j)]
            tail_rows = self._build_zsxq_stock_tail_pit("2026-12-14")
            if not tail_rows.empty:
                tail_rows = tail_rows[tail_rows["code6"].isin(self.c2j)]
                zs_stk = pd.concat([zs_stk, tail_rows], ignore_index=True)
            self._precompute_zsxq_l3_mats(zs_stk)
            del zs_stk
            gc.collect()

            # 3. Policy events strictly 2025-01-01..2026-12-14
            pe_cols = ["event_date", "speaker_or_body", "title_or_occasion", "named_sectors_joined"]
            self.policy = ds.dataset(POLICY_PQ, format="parquet").scanner(
                columns=pe_cols,
                filter=(ds.field("event_date") >= DATE_MIN) & (ds.field("event_date") <= DATE_MAX),
            ).to_table().to_pandas()
            if POLICY_LIVE_JSON.exists():
                try:
                    live_ev = json.loads(POLICY_LIVE_JSON.read_text(encoding="utf-8")).get("events", [])
                    extra = []
                    seen = set(zip(self.policy["event_date"].astype(str), self.policy["title_or_occasion"].astype(str)))
                    for e in live_ev:
                        ed = str(e.get("event_date") or "")[:10]
                        tt = str(e.get("title_or_occasion") or "")
                        if DATE_MIN <= ed <= DATE_MAX and (ed, tt) not in seen:
                            extra.append({
                                "event_date": ed,
                                "speaker_or_body": str(e.get("speaker_or_body") or ""),
                                "title_or_occasion": tt,
                                "named_sectors_joined": str(e.get("named_sectors_joined") or ""),
                            })
                    if extra:
                        self.policy = pd.concat([self.policy, pd.DataFrame(extra)], ignore_index=True)
                except Exception:
                    pass
            self.policy = self.policy.sort_values("event_date").reset_index(drop=True)
        else:
            self.zs = pd.DataFrame()
            self.policy = pd.DataFrame()

        self._cb_df: pd.DataFrame | None = None
        self._sw_df: pd.DataFrame | None = None
        self._mainop_rx = {
            tid: re.compile("|".join(td._w(t) for t in terms))
            for tid, terms in MAINOP_STRICT_TERMS.items()
        }

    def _build_zsxq_stock_tail_pit(self, dt: str) -> pd.DataFrame:
        sub = self.zs[
            (self.zs["eod_trade_date"] == dt)
            & (~self.zs["is_empty_or_ad"])
            & (~self.zs["is_recap"])
            & (self.zs["is_cluster_head"])
        ]
        if sub.empty:
            return pd.DataFrame(columns=["trade_date", "code6", "eod_indep_cnt", "eod_price_hike_cnt", "eod_order_cat_cnt"])
        cnt_i: dict[str, int] = defaultdict(int)
        cnt_p: dict[str, int] = defaultdict(int)
        cnt_o: dict[str, int] = defaultdict(int)
        for r in sub.itertuples(index=False):
            tks = [x.strip().zfill(6) for x in str(r.pit_listed_tickers or "").split(",") if x.strip()]
            for c6 in tks:
                cnt_i[c6] += 1
                if r.is_price_hike:
                    cnt_p[c6] += 1
                if r.is_order_cat:
                    cnt_o[c6] += 1
        rows = [
            {
                "trade_date": dt,
                "code6": c6,
                "eod_indep_cnt": cnt_i[c6],
                "eod_price_hike_cnt": cnt_p.get(c6, 0),
                "eod_order_cat_cnt": cnt_o.get(c6, 0),
            }
            for c6 in cnt_i
        ]
        return pd.DataFrame(rows)

    def _precompute_daily_breadth_chunk(
        self,
        sfc: pd.DataFrame,
        prev_zt_codes: set[str],
        prev_streak_cnt: dict[int, int],
    ) -> tuple[set[str], dict[int, int]]:
        lim = sfc["mkt"].map({"SH10": 0.10, "SZ10": 0.10, "20cm": 0.20, "30cm": 0.30}).fillna(0.10).to_numpy()
        pre_c = sfc["pre_close"].to_numpy(dtype=np.float64)
        high_p = sfc["high"].to_numpy(dtype=np.float64)
        lim_px = np.floor(pre_c * (1.0 + lim) * 100.0 + 0.5 + 1e-6) / 100.0
        is_st = sfc["is_st"].to_numpy(dtype=bool)
        listed_ok = sfc["listed_days"].to_numpy(dtype=np.int32) > 5
        is_zt = sfc["is_zt"].to_numpy(dtype=bool)
        touched = (~is_st) & listed_ok & (pre_c > 0) & (high_p >= lim_px - 0.005)
        broken_ser = pd.Series(touched & (~is_zt), index=sfc.index)

        for dt_s, cur in sfc.groupby("date", sort=True):
            dt_str = str(dt_s)
            self.buf_cal.append(dt_str)
            amt_sum = float(cur["amt_yi"].sum())
            self.buf_amt_yi[dt_str] = amt_sum

            valid = cur[~cur["is_st"]]
            adv_pct = float((valid["ret"] > 0).mean() * 100.0) if len(valid) else 0.0
            zt_cur = cur[cur["is_zt"]]
            zt_cnt = int(len(zt_cur))
            yizi_cnt = int(cur["is_yizi"].sum())
            dt_cnt = int(cur["is_dt"].sum())
            brk_cnt = int(broken_ser.loc[cur.index].sum())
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

            if DATE_MIN <= dt_str <= DATE_MAX:
                self.daily_stats[dt_str] = {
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
        return prev_zt_codes, prev_streak_cnt

    def _extract_high_streak_rows(self, sfc: pd.DataFrame) -> None:
        sub = sfc[(sfc["date"] >= DATE_MIN) & (sfc["date"] <= DATE_MAX) & (sfc["is_zt"]) & (sfc["streak"] >= 3)]
        if self.target_dates:
            sub = sub[sub["date"].isin(self.target_dates)]
        if sub.empty:
            return
        sub = sub.sort_values(["date", "streak", "amt_yi"], ascending=[True, False, False])
        for dt_s, grp in sub.groupby("date", sort=False):
            recs = []
            for r in grp.head(6).itertuples(index=False):
                recs.append({
                    "code6": str(r.code6).zfill(6),
                    "name": str(r.name or ""),
                    "streak": int(r.streak),
                    "amt_yi": float(r.amt_yi),
                    "turn_pct": float(r.turn_pct),
                    "is_yizi": bool(r.is_yizi),
                    "zdjk_active": bool(r.zdjk_active),
                    "reg_risk_10d": int(r.reg_risk_10d),
                    "reg_letter_10d": int(r.reg_letter_10d),
                    "tox_90d": bool(r.tox_90d),
                })
            self._high_streak_by_date[str(dt_s)] = recs

    def _precompute_sfc_l3_and_eval(self, sub_sfc: pd.DataFrame, compute_features: bool = True) -> None:
        buf_cal = self.buf_cal
        buf_d2i = self.buf_d2i
        c2j = self.c2j
        T_buf, N, K = len(buf_cal), len(self.pool_codes), len(self.pools)

        v_mask = (
            (~sub_sfc["is_st"])
            & (sub_sfc["mkt"] != "30cm")
            & (sub_sfc["amt_yi"] > 0)
            & (sub_sfc["listed_days"] > 5)
            & sub_sfc["ret"].notna()
        )
        sub_v = sub_sfc[v_mask]
        ti = sub_v["date"].map(buf_d2i).to_numpy()
        cj = sub_v["code6"].map(c2j).to_numpy()

        ret_m = np.full((T_buf, N), np.nan, dtype=np.float64)
        ret_m[ti, cj] = sub_v["ret"].to_numpy(dtype=np.float64)

        if compute_features:
            mkt_amt = np.array([self.buf_amt_yi[d] for d in buf_cal], dtype=np.float64)
            amt_m = np.zeros((T_buf, N), dtype=np.float64)
            mv_m = np.zeros((T_buf, N), dtype=np.float64)
            zt_m = np.zeros((T_buf, N), dtype=np.int32)
            yz_m = np.zeros((T_buf, N), dtype=np.int32)
            inst_m = np.zeros((T_buf, N), dtype=np.float64)
            amt_m[ti, cj] = sub_v["amt_yi"].to_numpy(dtype=np.float64)
            mv_m[ti, cj] = sub_v["float_mv_yi"].fillna(0.0).to_numpy(dtype=np.float64)
            zt_m[ti, cj] = sub_v["is_zt"].to_numpy(dtype=np.int32)
            yz_m[ti, cj] = sub_v["is_yizi"].to_numpy(dtype=np.int32)
            inst_ser = sub_v["lhb_inst_net_1d_yi"].fillna(sub_v["lhb_inst_net_yi"]).fillna(0.0)
            inst_m[ti, cj] = inst_ser.to_numpy(dtype=np.float64)

        # Build compact evaluation matrices strictly for 2025-01-01..2026-12-14
        T_eval = len(self.cal)
        eval_sub = sub_sfc[(sub_sfc["date"] >= DATE_MIN) & (sub_sfc["date"] <= DATE_MAX)]
        e_v_mask = (
            (~eval_sub["is_st"])
            & (eval_sub["mkt"] != "30cm")
            & (eval_sub["amt_yi"] > 0)
            & (eval_sub["listed_days"] > 5)
            & eval_sub["ret"].notna()
            & (eval_sub["open"] > 0)
            & (eval_sub["close"] > 0)
            & (eval_sub["pre_close"] > 0)
        )
        eval_v = eval_sub[e_v_mask]
        eti = eval_v["date"].map(self.d2i).to_numpy()
        ecj = eval_v["code6"].map(c2j).to_numpy()

        eval_valid = np.zeros((T_eval, N), dtype=bool)
        eval_buyable = np.zeros((T_eval, N), dtype=bool)
        eval_open_ret = np.full((T_eval, N), np.nan, dtype=np.float32)
        eval_intra_ret = np.full((T_eval, N), np.nan, dtype=np.float32)
        eval_ret = np.full((T_eval, N), np.nan, dtype=np.float32)

        unbuy = (
            (eval_v["is_yizi"] == 1)
            | (eval_v["mkt"].isin(["SH10", "SZ10"]) & (eval_v["open_ret"] >= 0.095))
            | ((eval_v["mkt"] == "20cm") & (eval_v["open_ret"] >= 0.195))
        ).to_numpy()

        eval_valid[eti, ecj] = True
        eval_buyable[eti, ecj] = ~unbuy
        eval_open_ret[eti, ecj] = eval_v["open_ret"].to_numpy(dtype=np.float32)
        eval_intra_ret[eti, ecj] = (eval_v["close"] / eval_v["open"] - 1.0).to_numpy(dtype=np.float32)
        eval_ret[eti, ecj] = eval_v["ret"].to_numpy(dtype=np.float32)

        self.eval_mats = {
            "valid": eval_valid,
            "buyable": eval_buyable,
            "open_ret": eval_open_ret,
            "intra_ret": eval_intra_ret,
            "ret": eval_ret,
        }

        # Aggregate 221 L3 matrices on buf_cal, then slice to 2025-01-01..2026-12-14
        r1d = np.zeros((T_buf, K), dtype=np.float64)
        valid_m = np.isfinite(ret_m)
        self.pool_js: list[np.ndarray] = []

        if not compute_features:
            for k, pl in enumerate(self.pools):
                js = np.array([c2j[c] for c in pl["codes"]], dtype=np.int32)
                self.pool_js.append(js)
                vk = valid_m[:, js]
                rk = np.where(vk, ret_m[:, js], 0.0)
                cnt = vk.sum(axis=1)
                r1d[:, k] = np.where(cnt > 0, rk.sum(axis=1) / np.maximum(cnt, 1), 0.0)
            s0 = buf_d2i[self.cal[0]]
            self.l3_mats = {"r1d": r1d[s0:]}
            return

        n_act = np.zeros((T_buf, K), dtype=np.int32)
        amt_k = np.zeros((T_buf, K), dtype=np.float64)
        zt_k = np.zeros((T_buf, K), dtype=np.int32)
        yz_k = np.zeros((T_buf, K), dtype=np.int32)
        inst_k = np.zeros((T_buf, K), dtype=np.float64)
        big_net_k = np.zeros((T_buf, K), dtype=np.int32)

        for k, pl in enumerate(self.pools):
            js = np.array([c2j[c] for c in pl["codes"]], dtype=np.int32)
            self.pool_js.append(js)
            vk = valid_m[:, js]
            rk = np.where(vk, ret_m[:, js], 0.0)
            cnt = vk.sum(axis=1)
            n_act[:, k] = cnt
            r1d[:, k] = np.where(cnt > 0, rk.sum(axis=1) / np.maximum(cnt, 1), 0.0)
            amt_k[:, k] = amt_m[:, js].sum(axis=1)
            zt_k[:, k] = zt_m[:, js].sum(axis=1)
            yz_k[:, k] = yz_m[:, js].sum(axis=1)
            inst_k[:, k] = inst_m[:, js].sum(axis=1)

            mv_sub = mv_m[:, js]
            ret_sub = ret_m[:, js]
            for t in range(T_buf):
                idxs = np.where(vk[t])[0]
                if len(idxs) > 0:
                    top5 = idxs[np.argsort(-mv_sub[t, idxs])[:5]]
                    rs = ret_sub[t, top5]
                    big_net_k[t, k] = int((rs >= 0.02).sum() - (rs <= -0.02).sum())

        amt_sh = amt_k / np.maximum(mkt_amt[:, None], 1.0)
        sh_2d = np.copy(amt_sh)
        sh_2d[1:] = (amt_sh[1:] + amt_sh[:-1]) / 2.0
        sh_prev5 = np.copy(amt_sh)
        for t in range(6, T_buf):
            sh_prev5[t] = amt_sh[t - 6:t - 1].mean(axis=0)
        sh_chg_2d = sh_2d - sh_prev5
        sh_ratio_2d = np.where(sh_prev5 > 1e-6, sh_2d / np.maximum(sh_prev5, 1e-6), 1.0)

        inst_2d = np.copy(inst_k)
        inst_2d[1:] += inst_k[:-1]
        amt_2d = np.copy(amt_k)
        amt_2d[1:] += amt_k[:-1]
        inst_bps = inst_2d / np.maximum(amt_2d, 0.01) * 10000.0
        zt_pct = zt_k / np.maximum(n_act, 1) * 100.0

        cum5 = np.zeros_like(r1d)
        cum10 = np.zeros_like(r1d)
        for t in range(T_buf):
            cum5[t] = np.prod(1.0 + r1d[max(0, t - 4):t + 1], axis=0) - 1.0
            cum10[t] = np.prod(1.0 + r1d[max(0, t - 9):t + 1], axis=0) - 1.0

        # Slice strictly to self.cal [2025-01-01..2026-12-14]
        s0 = buf_d2i[self.cal[0]]
        self.l3_mats: dict[str, np.ndarray] = {
            "n_act": n_act[s0:], "r1d": r1d[s0:], "cum5": cum5[s0:], "cum10": cum10[s0:],
            "amt_sh": amt_sh[s0:], "sh_chg_2d": sh_chg_2d[s0:], "sh_ratio_2d": sh_ratio_2d[s0:],
            "zt_cnt": zt_k[s0:], "zt_pct": zt_pct[s0:], "yizi_cnt": yz_k[s0:],
            "big_net": big_net_k[s0:], "inst_2d": inst_2d[s0:], "inst_bps": inst_bps[s0:],
        }

    def _precompute_zsxq_l3_mats(self, zs_stk: pd.DataFrame) -> None:
        T, N, K = len(self.cal), len(self.pool_codes), len(self.pools)
        zq_ind = np.zeros((T, N), dtype=np.int32)
        zq_ph = np.zeros((T, N), dtype=np.int32)
        zq_oc = np.zeros((T, N), dtype=np.int32)
        sub_zs = zs_stk[(zs_stk["code6"].isin(self.c2j)) & (zs_stk["trade_date"].isin(self.d2i))]
        if not sub_zs.empty:
            z_ti = sub_zs["trade_date"].map(self.d2i).to_numpy()
            z_cj = sub_zs["code6"].map(self.c2j).to_numpy()
            zq_ind[z_ti, z_cj] = sub_zs["eod_indep_cnt"].fillna(0).to_numpy(dtype=np.int32)
            zq_ph[z_ti, z_cj] = sub_zs["eod_price_hike_cnt"].fillna(0).to_numpy(dtype=np.int32)
            zq_oc[z_ti, z_cj] = sub_zs["eod_order_cat_cnt"].fillna(0).to_numpy(dtype=np.int32)

        zq_i_k = np.zeros((T, K), dtype=np.int32)
        zq_ph_k = np.zeros((T, K), dtype=np.int32)
        zq_oc_k = np.zeros((T, K), dtype=np.int32)
        for k, js in enumerate(self.pool_js):
            zq_i_k[:, k] = zq_ind[:, js].sum(axis=1)
            zq_ph_k[:, k] = zq_ph[:, js].sum(axis=1)
            zq_oc_k[:, k] = zq_oc[:, js].sum(axis=1)

        self.l3_mats["zq_indep"] = zq_i_k
        self.l3_mats["zq_ph"] = zq_ph_k
        self.l3_mats["zq_oc"] = zq_oc_k

    def _resolve_stock_fallback_pit(self, code6: str, trade_date: str) -> tuple[list[str], str]:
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
        nm_clean = re.sub(r"^(?:XD|XR|DR|\*?ST)", "", sec_name.replace("Ａ", "A")).strip()
        for pdt, ttl in rows:
            ttl_s = str(ttl or "")
            if not NOTICE_RISK_RE.search(ttl_s) or NOTICE_EXC_RE.search(ttl_s):
                continue
            tag = "当日" if str(pdt)[:10] == trade_date else "前1日"
            clean_t = ttl_s
            for v in (sec_name, nm_clean):
                if v and len(v) >= 2:
                    clean_t = clean_t.replace(f"{v}:", "").replace(f"{v}：", "").replace(v, "[高标]")
            clean_t = RE_CORP_PREFIX.sub("", clean_t).lstrip(":： ")
            clean_t = scrub_text_v2(clean_t, anonymize=anonymize)
            clean_t = RE_CODE6.sub("[代码]", clean_t)[:34]
            if clean_t not in seen:
                seen.add(clean_t)
                hits.append(f"{tag}:{clean_t}")
        return hits[:2]

    def _build_part3_zs_lines(
        self,
        trade_date: str,
        df_all: pd.DataFrame,
        high_l3_ordered: list[str],
        anonymize: bool,
    ) -> list[str]:
        zs_day = self.zs[self.zs["eod_trade_date"] == trade_date].copy() if not self.zs.empty else pd.DataFrame()
        if zs_day.empty:
            return []
        zs_day = zs_day[~zs_day["full_clean_text"].astype(str).map(is_zs_noise)].copy()
        if zs_day.empty:
            return []
        zs_day["cat_score"] = (
            zs_day["is_price_hike"].astype(int) * 3
            + zs_day["is_order_cat"].astype(int) * 3
            + zs_day["is_minutes"].astype(int) * 2
            + zs_day["is_broker_report"].astype(int)
            + zs_day["is_policy_macro"].astype(int) * 2
        )
        zs_day = zs_day.sort_values(["cluster_size", "cat_score"], ascending=[False, False])

        posts: list[dict[str, Any]] = []
        for zr in zs_day.itertuples(index=False):
            clean_t = scrub_text_v2(str(zr.full_clean_text or "").strip(), anonymize=anonymize)
            if anonymize:
                clean_t = RE_CODE6.sub("[代码]", clean_t)
            sig = _zs_dedup_sig(clean_t)
            if sig is None:
                continue
            tks = {x.strip().zfill(6) for x in str(zr.pit_listed_tickers or "").split(",") if x.strip()}
            posts.append({"clean_t": clean_t, "hk": sig[0], "grams": sig[1], "tks": tks, "cl": int(zr.cluster_size), "cs": int(zr.cat_score)})

        seen_heads: set[str] = set()
        seen_grams: list[set[str]] = []

        def _is_dup(hk: str, gr: set[str]) -> bool:
            if hk in seen_heads:
                return True
            return any(len(gr & g) / max(len(gr | g), 1) > 0.25 for g in seen_grams)

        top5_lines: list[str] = []
        covered_l3: set[str] = set()
        covered_l1: set[str] = set()
        for p in posts:
            if _is_dup(p["hk"], p["grams"]):
                continue
            seen_heads.add(p["hk"])
            seen_grams.append(p["grams"])
            for c6 in p["tks"]:
                for lid in self.code_to_l3.get(c6, []):
                    covered_l3.add(lid)
                    covered_l1.add(self.l3_map[lid]["l1"])
            top5_lines.append(f"  - [聚{p['cl']}] {p['clean_t'][:72]}")
            if len(top5_lines) >= 5:
                break

        zt_top5 = df_all[df_all["zt_cnt"] > 0].sort_values(["zt_pct", "zt_cnt", "sh_ratio"], ascending=False).head(5)["id"].tolist()
        ratio_top5 = df_all[(df_all["amt_sh"] >= 0.0008) & (df_all["sh_ratio"] > 1.0)].sort_values(["sh_ratio", "sh_chg"], ascending=False).head(5)["id"].tolist()
        ordered_active: list[str] = []
        for lid in high_l3_ordered:
            if lid not in ordered_active:
                ordered_active.append(lid)
        for i in range(5):
            for lst in (zt_top5, ratio_top5):
                if i < len(lst) and lst[i] not in ordered_active:
                    ordered_active.append(lst[i])

        tier0 = [lid for lid in ordered_active if lid not in covered_l3 and self.l3_map[lid]["l1"] not in covered_l1]
        tier1 = [lid for lid in ordered_active if lid not in covered_l3 and self.l3_map[lid]["l1"] in covered_l1]
        tier2 = [lid for lid in ordered_active if lid in covered_l3]

        anchor_lines: list[str] = []
        used_l1: set[str] = set()
        used_l3: set[str] = set()
        for pass_list, diff_l1 in ((tier0, True), (tier1, True), (tier0 + tier1 + tier2, False)):
            for lid in pass_list:
                if len(anchor_lines) >= 5:
                    break
                if lid in used_l3:
                    continue
                l1_n = self.l3_map[lid]["l1"]
                if diff_l1 and l1_n in used_l1:
                    continue
                cset = set(self.l3_map[lid]["codes"])
                best: tuple[float, dict[str, Any]] | None = None
                for p in posts:
                    ov = len(p["tks"] & cset)
                    if ov <= 0 or (len(p["tks"]) > 15 and ov / len(p["tks"]) < 0.20):
                        continue
                    if _is_dup(p["hk"], p["grams"]):
                        continue
                    sc = ov * 10.0 + (ov / max(len(p["tks"]), ov)) * 8.0 + min(p["cl"], 5) * 1.5 + p["cs"] * 0.5
                    if best is None or sc > best[0]:
                        best = (sc, p)
                if best is not None:
                    bp = best[1]
                    seen_heads.add(bp["hk"])
                    seen_grams.append(bp["grams"])
                    used_l1.add(l1_n)
                    used_l3.add(lid)
                    anchor_lines.append(f"  - [关联:{self.l3_map[lid]['l3']}|聚{bp['cl']}] {bp['clean_t'][:72]}")
            if len(anchor_lines) >= 5:
                break
        return top5_lines + anchor_lines

    def build_packet(self, trade_date: str, section_id: str = "#00", anonymize: bool = True) -> dict[str, Any]:
        assert DATE_MIN <= trade_date <= DATE_MAX, f"Date {trade_date} out of 2Y window!"
        idx = self.d2i.get(trade_date)
        if idx is None:
            raise ValueError(f"Trade date {trade_date} not in calendar")

        prev_td = self.cal[idx - 1] if idx > 0 else trade_date
        buf_idx = self.buf_d2i[trade_date]
        win5_dts = self.buf_cal[max(0, buf_idx - 4):buf_idx + 1]
        win20_dts = self.buf_cal[max(0, buf_idx - 19):buf_idx + 1]

        # --- Part 1: Objective Market & High-Streak Structure ---
        st_cur = self.daily_stats[trade_date]
        amt_5d_seq = [round(self.buf_amt_yi[d]) for d in win5_dts if d in self.buf_amt_yi]
        # Breadth history strictly uses self.cal (>= 2025-01-01) or daily_stats if available
        cal_win5 = self.cal[max(0, idx - 4):idx + 1]
        adv_5d_seq = [round(self.daily_stats[d]["adv_pct"], 1) for d in cal_win5 if d in self.daily_stats]
        amt_20d_avg = float(np.mean([self.buf_amt_yi[d] for d in win20_dts if d in self.buf_amt_yi]))
        amt_ratio_20 = st_cur["amt_yi"] / max(amt_20d_avg, 1.0)
        amt_chg_5d = ((st_cur["amt_yi"] / max(amt_5d_seq[0], 1.0)) - 1.0) * 100.0 if len(amt_5d_seq) >= 2 else 0.0

        def _fmt_pct(v: float) -> str:
            return f"{v:.1f}%" if np.isfinite(v) else "NA"

        high_lines: list[str] = []
        high_l3_ids: set[str] = set()
        high_l3_ordered: list[str] = []
        for rank_i, hr in enumerate(self._high_streak_by_date.get(trade_date, []), 1):
            c6 = hr["code6"]
            nm = hr["name"]
            l3_hits = self.code_to_l3.get(c6, [])
            high_l3_ids.update(l3_hits)
            for lid in l3_hits:
                if lid not in high_l3_ordered:
                    high_l3_ordered.append(lid)
            if l3_hits:
                sub_lbl = "/".join(f"{self.l3_map[lid]['l3']}({lid})" for lid in l3_hits[:3])
            else:
                sub_ids_h, plate_lbl = self._resolve_stock_fallback_pit(c6, trade_date)
                sub_lbl = "/".join(SUB_NAME_MAP.get(s, s) for s in sub_ids_h) if sub_ids_h else (plate_lbl or "未入221核心池")
                if plate_lbl and plate_lbl not in sub_lbl:
                    sub_lbl = f"{sub_lbl}({plate_lbl})"
            notices_h = self._query_high_streak_notices_pit(c6, nm, prev_td, trade_date, anonymize=anonymize)
            extra_flags = []
            if hr["zdjk_active"]:
                extra_flags.append("重点监控")
            if hr["reg_risk_10d"] > 0 or hr["reg_letter_10d"] > 0:
                extra_flags.append("近期监管/风险函")
            if hr["tox_90d"]:
                extra_flags.append("90日减持/毒丸公告")
            yizi_tag = "缩量一字" if hr["is_yizi"] else "换手封板"
            notice_str = "；".join(notices_h + extra_flags) if (notices_h or extra_flags) else "无减值/立案/问询异常公告"
            line_h = (
                f"高标{rank_i}: {hr['streak']}连板 | 细池:[{sub_lbl}] | "
                f"成交{hr['amt_yi']:.2f}亿(换手{hr['turn_pct']:.1f}%) | {yizi_tag} | 公告:{notice_str}"
            )
            high_lines.append("  - " + scrub_text_v2(line_h, anonymize=anonymize))

        # --- Part 2: Unbiased Multi-View Objective Union across 221 L3 Core Pools ---
        M = self.l3_mats
        rows = []
        for k, pl in enumerate(self.pools):
            zq_i = int(M["zq_indep"][idx, k])
            zq_p = int(M["zq_ph"][idx, k])
            zq_o = int(M["zq_oc"][idx, k])
            rows.append({
                "id": pl["id"],
                "l1": pl["l1"],
                "l3": pl["l3"],
                "label": pl["label"],
                "n_act": int(M["n_act"][idx, k]),
                "r1d": float(M["r1d"][idx, k]),
                "cum5": float(M["cum5"][idx, k]),
                "cum10": float(M["cum10"][idx, k]),
                "amt_sh": float(M["amt_sh"][idx, k]),
                "sh_chg": float(M["sh_chg_2d"][idx, k]),
                "sh_ratio": float(M["sh_ratio_2d"][idx, k]),
                "zt_cnt": int(M["zt_cnt"][idx, k]),
                "zt_pct": float(M["zt_pct"][idx, k]),
                "yizi_cnt": int(M["yizi_cnt"][idx, k]),
                "big_net": int(M["big_net"][idx, k]),
                "inst_2d": float(M["inst_2d"][idx, k]),
                "inst_bps": float(M["inst_bps"][idx, k]),
                "zq_indep": zq_i,
                "zq_ph": zq_p,
                "zq_oc": zq_o,
                "zq_cat": zq_p + zq_o,
            })
        df_all = pd.DataFrame(rows)

        union_ids: set[str] = set(high_l3_ids)
        union_ids |= set(df_all.sort_values("amt_sh", ascending=False).head(15)["id"])
        union_ids |= set(df_all.sort_values("sh_chg", ascending=False).head(12)["id"])
        union_ids |= set(df_all[df_all["amt_sh"] >= 0.0008].sort_values("sh_ratio", ascending=False).head(8)["id"])
        union_ids |= set(df_all.sort_values("sh_chg", ascending=True).head(8)["id"])
        union_ids |= set(df_all[df_all["inst_2d"] > 0.0].sort_values("inst_2d", ascending=False).head(10)["id"])
        union_ids |= set(df_all[df_all["inst_bps"] > 0.0].sort_values("inst_bps", ascending=False).head(10)["id"])
        union_ids |= set(df_all[df_all["inst_2d"] < -0.05].sort_values("inst_2d", ascending=True).head(8)["id"])
        union_ids |= set(df_all[df_all["zt_cnt"] > 0].sort_values(["zt_pct", "zt_cnt"], ascending=False).head(12)["id"])
        union_ids |= set(df_all.sort_values("r1d", ascending=False).head(10)["id"])
        union_ids |= set(df_all.sort_values("cum5", ascending=False).head(10)["id"])
        union_ids |= set(df_all[df_all["zq_indep"] > 0].sort_values(["zq_cat", "zq_indep"], ascending=False).head(10)["id"])

        sel_df = df_all[df_all["id"].isin(union_ids)].sort_values("amt_sh", ascending=False)
        l3_lines: list[str] = []
        for r in sel_df.itertuples(index=False):
            if abs(r.inst_2d) < 0.005 and abs(r.inst_bps) < 0.5:
                inst_s = "0(0)"
            else:
                inst_s = f"{r.inst_2d:+.2f}({r.inst_bps:+.0f}bps)"
            zq_s = f"{r.zq_indep}({r.zq_ph}/{r.zq_oc})"
            l3_lines.append(
                f"{r.id}|{r.label}|{r.n_act}|{r.r1d*100:+.1f}%|{r.cum5*100:+.1f}%|{r.cum10*100:+.1f}%|"
                f"{r.amt_sh*100:.2f}%({r.sh_chg*100:+.2f}%/{r.sh_ratio:.1f}x)|{r.zt_cnt}({r.zt_pct:.0f}%)/{r.yizi_cnt}|"
                f"{r.big_net:+d}|{inst_s}|{zq_s}"
            )

        # --- Part 3: ZSXQ Marginal Catalysts (Top5 Global + Anchor5 Active Tracks) & Policy Events (strict <= T 23:59:59) ---
        zs_lines = self._build_part3_zs_lines(trade_date, df_all, high_l3_ordered, anonymize=anonymize)

        p_win_start = self.cal[max(0, idx - 2)]
        pe_sub = self.policy[
            (self.policy["event_date"] >= p_win_start) & (self.policy["event_date"] <= trade_date)
        ].sort_values("event_date", ascending=False) if not self.policy.empty else pd.DataFrame()
        pol_lines: list[str] = []
        seen_pol: set[str] = set()
        if not pe_sub.empty:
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
            f"- 连板梯队：最高{st_cur['max_streak']}板 | 1板{st_cur['s1']} / 2板{st_cur['s2']} / 3板{st_cur['s3']} / 4板{st_cur['s4']} / 5板+{st_cur['s5p']} | 晋级率 1进2={_fmt_pct(st_cur['p12'])}, 2进3={_fmt_pct(st_cur['p23'])}, 3进4={_fmt_pct(st_cur['p34'])}",
            f"- 昨涨停今日表现：均涨{_fmt_pct(st_cur['prev_zt_avg_ret'])}，跌超5%占比{_fmt_pct(st_cur['prev_zt_big_loss_pct'])}",
            "- 3连板及以上高标(streak>=3)：",
        ] + (high_lines if high_lines else ["  - 当日无 3 连板及以上高标"])

        p2_block = [
            "",
            f"【二、221条最新精洗L3核心池多视角客观并集（共{len(l3_lines)}条当日异动细池，按成交占比降序；零公式打分、零主观标签）】",
            "说明：纳入当日成交占比前15 / 2日占比增前12 / 份额相对放大倍数前8(占比>=0.08%) / 2日占比降前8 / 2日机构净买额或占成交bps前10 / 2日机构净卖前8 / 涨停占比前12 / 日涨前10 / 5日涨前10 / 星球催化前10及高标所属细池的纯客观并集。",
            "ID|L1::L3细分赛道|家数|日涨|5日累计|10日累计|成交占比(2日变动/倍数)|涨停(占比)/一字|大票(±2%)净|2日机构亿(占成交bps)|星球提及(涨价/订单)",
        ] + l3_lines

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
            "n_l3_shown": len(l3_lines),
            "shown_l3_ids": [str(x) for x in sel_df["id"].tolist()],
        }


def get_rd073_schedule() -> tuple[list[str], list[str], list[str]]:
    """Return (replay_46, m1_21, unique_66) strictly inside [2025-01-01, 2026-12-14]."""
    tbl = ds.dataset(SFC_PQ, format="parquet").scanner(
        columns=["date"],
        filter=(ds.field("date") >= DATE_MIN) & (ds.field("date") <= DATE_MAX),
    ).to_table()
    cal = sorted(set(tbl.column("date").to_pylist()))
    d_25_2611 = [d for d in cal if d <= "2026-11-30"]
    replay_46 = d_25_2611[5::10]
    m1_21 = [d for d in cal if "2026-11-16" <= d <= DATE_MAX]
    uniq_66 = sorted(set(replay_46) | set(m1_21))
    return replay_46, m1_21, uniq_66


def main() -> None:
    parser = argparse.ArgumentParser(description="RD073 221-L3 All-Sector PIT packet builder & RSS/leak self-test")
    parser.add_argument("--date", default="", help="Print packet for one date YYYY-MM-DD")
    parser.add_argument("--test-all-66", action="store_true", help="Build & audit all 66 packets and check peak RSS")
    args = parser.parse_args()

    replay_46, m1_21, uniq_66 = get_rd073_schedule()
    print(f"Schedule: replay_46={len(replay_46)}, m1_21={len(m1_21)}, uniq_66={len(uniq_66)}, peak_rss={get_rss_mb():.1f}MB", file=sys.stderr)

    if args.date:
        store = RD073DataStore(target_dates=[args.date])
        res = store.build_packet(args.date, section_id="#TEST", anonymize=True)
        print(res["packet_text"])
        print(f"META: bytes={res['byte_len']}, l3_shown={res['n_l3_shown']}, peak_rss={get_rss_mb():.1f}MB", file=sys.stderr)
        return

    if args.test_all_66:
        store = RD073DataStore(target_dates=uniq_66)
        n_l3s = []
        b_lens = []
        for i, dt in enumerate(uniq_66, 1):
            res = store.build_packet(dt, section_id=f"#S{i:02d}", anonymize=True)
            n_l3s.append(res["n_l3_shown"])
            b_lens.append(res["byte_len"])
        print(
            f"Built {len(uniq_66)} packets: n_l3 min/max={min(n_l3s)}/{max(n_l3s)}, "
            f"bytes min/max={min(b_lens)}/{max(b_lens)}, peak_rss={get_rss_mb():.1f}MB",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
