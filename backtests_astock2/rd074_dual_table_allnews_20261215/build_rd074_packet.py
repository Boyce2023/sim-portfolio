#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
build_rd074_packet.py — RD074 科技/非科技独立双表 + 全市场非偏科三路数据源 · 严格PIT零诱导数据包生成器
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

THIS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/scripts")
BUILDER_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/v4_wave0_data_builders")
for _p in (str(THIS_DIR), str(SCRIPTS_DIR), str(BUILDER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import w0_3_theme_dictionary as td  # noqa: E402
from update_mainline_reflexivity_table2 import KPL_TO_SUB, MAINOP_STRICT_TERMS, SW3_TO_SUB  # noqa: E402
from rd074_sources import (  # noqa: E402
    CAMPS, CB_PQ, CNINFO_DB, DATE_MAX, DATE_MIN, NOTICE_EXC_RE, NOTICE_RISK_RE,
    POLICY_LIVE_JSON, POLICY_PQ, RE_CODE6, RE_CORP_PREFIX, SFC_BUF_MIN, SFC_PQ,
    SW_PQ, TABLE_A_L1, ZSXQ_SSOT_PQ, ZSXQ_STOCK_PQ, ZT_DB, FlashNewsExtractor,
    TGBExtractor, _zs_dedup_sig, is_zs_noise, load_broker_reports_pit,
    load_l3_pools, scrub_text_v2,
)

SUB_NAME_MAP: dict[str, str] = {x[0]: x[1] for x in td.SUB_THEME_DEFS}


def get_rss_mb() -> float:
    val = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return val / (1024.0 * 1024.0) if sys.platform == "darwin" else val / 1024.0


def get_rd074_schedule() -> tuple[list[str], list[str], list[str]]:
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


class RD074DataStore:
    """Low-RAM strictly PIT data store for RD074 dual-table + multi-source packets."""

    def __init__(self, target_dates: list[str] | None = None, load_text_sources: bool = True) -> None:
        assert "yfinance" not in sys.modules
        self.pools, self.l3_map, self.code_to_l3 = load_l3_pools()
        self.pool_codes = sorted(self.code_to_l3.keys())
        self.c2j: dict[str, int] = {c: j for j, c in enumerate(self.pool_codes)}
        self.target_dates = sorted(set(target_dates)) if target_dates else None

        sfc_cols = [
            "date", "code6", "name", "mkt", "is_st", "listed_days",
            "open", "high", "close", "pre_close", "ret", "open_ret",
            "amt_yi", "turn_pct", "float_mv_yi", "is_zt", "is_yizi", "is_dt", "streak",
            "lhb_inst_net_1d_yi", "lhb_inst_net_yi", "zdjk_active", "reg_risk_10d", "reg_letter_10d", "tox_90d",
        ] if load_text_sources else [
            "date", "code6", "mkt", "is_st", "listed_days", "open", "close", "pre_close", "ret", "open_ret", "amt_yi", "is_yizi",
        ]
        pool_cols = [
            "date", "code6", "mkt", "is_st", "listed_days", "open", "close", "pre_close", "ret", "open_ret",
            "amt_yi", "float_mv_yi", "is_zt", "is_yizi", "lhb_inst_net_1d_yi", "lhb_inst_net_yi",
        ] if load_text_sources else [
            "date", "code6", "mkt", "is_st", "listed_days", "open", "close", "pre_close", "ret", "open_ret", "amt_yi", "is_yizi",
        ]
        chunks = [
            (ds.field("date") >= SFC_BUF_MIN) & (ds.field("date") <= "2024-12-31"),
            (ds.field("date") >= "2025-01-01") & (ds.field("date") <= "2025-06-30"),
            (ds.field("date") >= "2025-07-01") & (ds.field("date") <= "2025-12-31"),
            (ds.field("date") >= "2026-01-01") & (ds.field("date") <= "2026-06-30"),
            (ds.field("date") >= "2026-07-01") & (ds.field("date") <= DATE_MAX),
        ]
        self.buf_cal: list[str] = []
        self.buf_amt_yi: dict[str, float] = {}
        self.daily_stats: dict[str, dict[str, Any]] = {}
        self._high_streak_by_date: dict[str, list[dict[str, Any]]] = defaultdict(list)
        stock_names: set[str] = set()
        prev_zt_codes: set[str] = set()
        prev_streak_cnt: dict[int, int] = {}
        pool_chunks: list[pd.DataFrame] = []
        pool_set = set(self.pool_codes)

        for flt in chunks:
            sfc_part = ds.dataset(SFC_PQ, format="parquet").scanner(columns=sfc_cols, filter=flt).to_table().to_pandas()
            if load_text_sources:
                prev_zt_codes, prev_streak_cnt = self._precompute_daily_breadth_chunk(sfc_part, prev_zt_codes, prev_streak_cnt)
                self._extract_high_streak_rows(sfc_part)
                for nm in sfc_part["name"].dropna().unique():
                    cn = re.sub(r"^(?:XD|XR|DR|\*?ST)", "", str(nm).replace("Ａ", "A")).strip()
                    if len(cn) >= 2:
                        stock_names.add(cn)
            else:
                self.buf_cal.extend(sorted(sfc_part["date"].astype(str).unique().tolist()))
            pool_chunks.append(sfc_part[sfc_part["code6"].isin(pool_set)][pool_cols].copy())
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

        self._load_external_sources(load_text_sources, stock_names)
        self._cb_df: pd.DataFrame | None = None
        self._sw_df: pd.DataFrame | None = None
        self._mainop_rx = {tid: re.compile("|".join(td._w(t) for t in terms)) for tid, terms in MAINOP_STRICT_TERMS.items()}


    def _load_external_sources(self, load_text_sources: bool, stock_names: set[str]) -> None:
        if not load_text_sources:
            self.zs = pd.DataFrame()
            self.policy = pd.DataFrame()
            self.rep_by_dt: dict[str, list[tuple[str, bool]]] = {}
            self.flash_ext = None
            self.tgb_ext = None
            return

        zs_filter = (
            (ds.field("eod_trade_date") >= DATE_MIN) & (ds.field("eod_trade_date") <= DATE_MAX)
            & (~ds.field("is_empty_or_ad")) & (~ds.field("is_recap"))
        )
        if self.target_dates:
            zs_filter = zs_filter & ds.field("eod_trade_date").isin(sorted(set(self.target_dates) | {"2026-12-14"}))
        zs_cols = [
            "eod_trade_date", "parsed_time", "is_empty_or_ad", "is_recap",
            "is_price_hike", "is_order_cat", "is_minutes", "is_broker_report",
            "is_policy_macro", "is_cluster_head", "cluster_size", "pit_listed_tickers", "full_clean_text",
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
            columns=["trade_date", "code6", "eod_indep_cnt", "eod_price_hike_cnt", "eod_order_cat_cnt"], filter=zs_stk_filter,
        ).to_table().to_pandas()
        zs_stk = zs_stk[zs_stk["code6"].isin(self.c2j)]
        tail_rows = self._build_zsxq_stock_tail_pit("2026-12-14")
        if not tail_rows.empty:
            zs_stk = pd.concat([zs_stk, tail_rows[tail_rows["code6"].isin(self.c2j)]], ignore_index=True)
        self._precompute_zsxq_l3_mats(zs_stk)
        del zs_stk

        pe_cols = ["event_date", "speaker_or_body", "title_or_occasion", "named_sectors_joined"]
        self.policy = ds.dataset(POLICY_PQ, format="parquet").scanner(
            columns=pe_cols, filter=(ds.field("event_date") >= DATE_MIN) & (ds.field("event_date") <= DATE_MAX),
        ).to_table().to_pandas()
        if POLICY_LIVE_JSON.exists():
            try:
                live_ev = json.loads(POLICY_LIVE_JSON.read_text(encoding="utf-8")).get("events", [])
                seen = set(zip(self.policy["event_date"].astype(str), self.policy["title_or_occasion"].astype(str)))
                extra = [
                    {
                        "event_date": str(e.get("event_date") or "")[:10],
                        "speaker_or_body": str(e.get("speaker_or_body") or ""),
                        "title_or_occasion": str(e.get("title_or_occasion") or ""),
                        "named_sectors_joined": str(e.get("named_sectors_joined") or ""),
                    }
                    for e in live_ev
                    if DATE_MIN <= str(e.get("event_date") or "")[:10] <= DATE_MAX
                    and (str(e.get("event_date") or "")[:10], str(e.get("title_or_occasion") or "")) not in seen
                ]
                if extra:
                    self.policy = pd.concat([self.policy, pd.DataFrame(extra)], ignore_index=True)
            except Exception:
                pass
        self.policy = self.policy.sort_values("event_date").reset_index(drop=True)
        self.rep_by_dt = load_broker_reports_pit(self.code_to_l3)
        self.flash_ext = FlashNewsExtractor(stock_names=stock_names, target_dates=self.target_dates)
        self.tgb_ext = TGBExtractor(stock_names=stock_names)
        gc.collect()


    def _build_zsxq_stock_tail_pit(self, dt: str) -> pd.DataFrame:
        sub = self.zs[(self.zs["eod_trade_date"] == dt) & (~self.zs["is_empty_or_ad"]) & (~self.zs["is_recap"]) & (self.zs["is_cluster_head"])]
        if sub.empty:
            return pd.DataFrame(columns=["trade_date", "code6", "eod_indep_cnt", "eod_price_hike_cnt", "eod_order_cat_cnt"])
        cnt_i: dict[str, int] = defaultdict(int)
        cnt_p: dict[str, int] = defaultdict(int)
        cnt_o: dict[str, int] = defaultdict(int)
        for r in sub.itertuples(index=False):
            for c6 in [x.strip().zfill(6) for x in str(r.pit_listed_tickers or "").split(",") if x.strip()]:
                cnt_i[c6] += 1
                if r.is_price_hike:
                    cnt_p[c6] += 1
                if r.is_order_cat:
                    cnt_o[c6] += 1
        return pd.DataFrame([
            {"trade_date": dt, "code6": c6, "eod_indep_cnt": cnt_i[c6], "eod_price_hike_cnt": cnt_p.get(c6, 0), "eod_order_cat_cnt": cnt_o.get(c6, 0)}
            for c6 in cnt_i
        ])

    def _precompute_daily_breadth_chunk(
        self, sfc: pd.DataFrame, prev_zt_codes: set[str], prev_streak_cnt: dict[int, int]
    ) -> tuple[set[str], dict[int, int]]:
        lim = sfc["mkt"].map({"SH10": 0.10, "SZ10": 0.10, "20cm": 0.20, "30cm": 0.30}).fillna(0.10).to_numpy()
        pre_c = sfc["pre_close"].to_numpy(dtype=np.float64)
        high_p = sfc["high"].to_numpy(dtype=np.float64)
        lim_px = np.floor(pre_c * (1.0 + lim) * 100.0 + 0.5 + 1e-6) / 100.0
        touched = (~sfc["is_st"].to_numpy(dtype=bool)) & (sfc["listed_days"].to_numpy(dtype=np.int32) > 5) & (pre_c > 0) & (high_p >= lim_px - 0.005)
        broken_ser = pd.Series(touched & (~sfc["is_zt"].to_numpy(dtype=bool)), index=sfc.index)

        for dt_s, cur in sfc.groupby("date", sort=True):
            dt_str = str(dt_s)
            self.buf_cal.append(dt_str)
            amt_sum = float(cur["amt_yi"].sum())
            self.buf_amt_yi[dt_str] = amt_sum
            valid = cur[~cur["is_st"]]
            adv_pct = float((valid["ret"] > 0).mean() * 100.0) if len(valid) else 0.0
            zt_cur = cur[cur["is_zt"]]
            zt_cnt = int(len(zt_cur))
            brk_cnt = int(broken_ser.loc[cur.index].sum())
            s_counts = {k: int((zt_cur["streak"] == k).sum()) for k in (1, 2, 3, 4)}
            s_counts[5] = int((zt_cur["streak"] >= 5).sum())
            big_loss_rate = prev_zt_avg_ret = np.nan
            if prev_zt_codes:
                pz_df = cur[cur["code6"].isin(prev_zt_codes)]
                if len(pz_df) > 0:
                    big_loss_rate = float((pz_df["ret"] <= -0.05).mean() * 100.0)
                    prev_zt_avg_ret = float(pz_df["ret"].mean() * 100.0)
            if DATE_MIN <= dt_str <= DATE_MAX:
                self.daily_stats[dt_str] = {
                    "amt_yi": amt_sum, "adv_pct": adv_pct, "zt_cnt": zt_cnt,
                    "yizi_cnt": int(cur["is_yizi"].sum()), "dt_cnt": int(cur["is_dt"].sum()),
                    "brk_cnt": brk_cnt, "brk_rate": brk_cnt / max(zt_cnt + brk_cnt, 1) * 100.0,
                    "max_streak": int(zt_cur["streak"].max()) if zt_cnt > 0 else 0,
                    "s1": s_counts[1], "s2": s_counts[2], "s3": s_counts[3], "s4": s_counts[4], "s5p": s_counts[5],
                    "p12": (s_counts[2] / prev_streak_cnt[1] * 100.0) if prev_streak_cnt.get(1, 0) > 0 else np.nan,
                    "p23": (s_counts[3] / prev_streak_cnt[2] * 100.0) if prev_streak_cnt.get(2, 0) > 0 else np.nan,
                    "p34": (s_counts[4] / prev_streak_cnt[3] * 100.0) if prev_streak_cnt.get(3, 0) > 0 else np.nan,
                    "prev_zt_big_loss_pct": big_loss_rate, "prev_zt_avg_ret": prev_zt_avg_ret,
                }
            prev_zt_codes = set(zt_cur["code6"].astype(str))
            prev_streak_cnt = {1: s_counts[1], 2: s_counts[2], 3: s_counts[3], 4: int((zt_cur["streak"] >= 4).sum())}
        return prev_zt_codes, prev_streak_cnt

    def _extract_high_streak_rows(self, sfc: pd.DataFrame) -> None:
        sub = sfc[(sfc["date"] >= DATE_MIN) & (sfc["date"] <= DATE_MAX) & (sfc["is_zt"]) & (sfc["streak"] >= 3)]
        if self.target_dates:
            sub = sub[sub["date"].isin(self.target_dates)]
        if sub.empty:
            return
        for dt_s, grp in sub.sort_values(["date", "streak", "amt_yi"], ascending=[True, False, False]).groupby("date", sort=False):
            self._high_streak_by_date[str(dt_s)] = [
                {
                    "code6": str(r.code6).zfill(6), "name": str(r.name or ""), "streak": int(r.streak),
                    "amt_yi": float(r.amt_yi), "turn_pct": float(r.turn_pct), "is_yizi": bool(r.is_yizi),
                    "zdjk_active": bool(r.zdjk_active), "reg_risk_10d": int(r.reg_risk_10d),
                    "reg_letter_10d": int(r.reg_letter_10d), "tox_90d": bool(r.tox_90d),
                }
                for r in grp.head(6).itertuples(index=False)
            ]


    def _precompute_sfc_l3_and_eval(self, sub_sfc: pd.DataFrame, compute_features: bool = True) -> None:
        buf_cal, buf_d2i, c2j = self.buf_cal, self.buf_d2i, self.c2j
        T_buf, N, K = len(buf_cal), len(self.pool_codes), len(self.pools)

        v_mask = (~sub_sfc["is_st"]) & (sub_sfc["mkt"] != "30cm") & (sub_sfc["amt_yi"] > 0) & (sub_sfc["listed_days"] > 5) & sub_sfc["ret"].notna()
        sub_v = sub_sfc[v_mask]
        ti = sub_v["date"].map(buf_d2i).to_numpy()
        cj = sub_v["code6"].map(c2j).to_numpy()

        ret_m = np.full((T_buf, N), np.nan, dtype=np.float64)
        ret_m[ti, cj] = sub_v["ret"].to_numpy(dtype=np.float64)

        T_eval = len(self.cal)
        eval_sub = sub_sfc[(sub_sfc["date"] >= DATE_MIN) & (sub_sfc["date"] <= DATE_MAX)]
        e_v_mask = (
            (~eval_sub["is_st"]) & (eval_sub["mkt"] != "30cm") & (eval_sub["amt_yi"] > 0)
            & (eval_sub["listed_days"] > 5) & eval_sub["ret"].notna()
            & (eval_sub["open"] > 0) & (eval_sub["close"] > 0) & (eval_sub["pre_close"] > 0)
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
        self.eval_mats = {"valid": eval_valid, "buyable": eval_buyable, "open_ret": eval_open_ret, "intra_ret": eval_intra_ret, "ret": eval_ret}

        r1d = np.zeros((T_buf, K), dtype=np.float64)
        valid_m = np.isfinite(ret_m)
        self.pool_js: list[np.ndarray] = []
        s0 = buf_d2i[self.cal[0]]

        if not compute_features:
            for k, pl in enumerate(self.pools):
                js = np.array([c2j[c] for c in pl["codes"]], dtype=np.int32)
                self.pool_js.append(js)
                vk = valid_m[:, js]
                cnt = vk.sum(axis=1)
                r1d[:, k] = np.where(cnt > 0, np.where(vk, ret_m[:, js], 0.0).sum(axis=1) / np.maximum(cnt, 1), 0.0)
            self.l3_mats = {"r1d": r1d[s0:]}
            return
        self._compute_l3_and_camp_features(sub_v, ti, cj, ret_m, valid_m, r1d, s0)
