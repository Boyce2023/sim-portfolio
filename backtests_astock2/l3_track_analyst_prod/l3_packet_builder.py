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


def latest_sfc_date() -> str:
    """Return latest trade date available in stock_flow_chip_pit.parquet."""
    tbl = ds.dataset(SFC_PQ, format="parquet").scanner(
        columns=["date"],
        filter=ds.field("date") >= "2026-10-01",
    ).to_table()
    dts = sorted(set(str(x) for x in tbl.column("date").to_pylist() if x))
    if not dts:
        raise RuntimeError("stock_flow_chip_pit.parquet has no dates >= 2026-10-01")
    return dts[-1]


class RD074DataStore:
    """Low-RAM strictly PIT data store for live dual-table + multi-source 221-L3 packets."""

    def __init__(
        self,
        target_dates: list[str] | None = None,
        load_text_sources: bool = True,
        overnight_cutoff_ts: str | None = None,
    ) -> None:
        assert "yfinance" not in sys.modules
        self.pools, self.l3_map, self.code_to_l3 = load_l3_pools()
        self.pool_codes = sorted(self.code_to_l3.keys())
        self.c2j: dict[str, int] = {c: j for j, c in enumerate(self.pool_codes)}
        self.target_dates = sorted(set(target_dates)) if target_dates else [latest_sfc_date()]
        self.overnight_cutoff_ts = overnight_cutoff_ts
        self.date_max = max(self.target_dates)
        min_td = min(self.target_dates)
        self.date_min = max(DATE_MIN, (pd.Timestamp(min_td) - pd.Timedelta(days=40)).strftime("%Y-%m-%d"))
        self.buf_min = (pd.Timestamp(min_td) - pd.Timedelta(days=115)).strftime("%Y-%m-%d")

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
        t_start = pd.Timestamp(self.buf_min)
        t_end = pd.Timestamp(self.date_max)
        chunks = []
        cur_s = t_start
        while cur_s <= t_end:
            cur_e = min(cur_s + pd.Timedelta(days=29), t_end)
            chunks.append((ds.field("date") >= cur_s.strftime("%Y-%m-%d")) & (ds.field("date") <= cur_e.strftime("%Y-%m-%d")))
            cur_s = cur_e + pd.Timedelta(days=1)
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
        if load_text_sources:
            self.stock_names = stock_names
        else:
            self.stock_names = set()

        self.buf_cal = sorted(set(self.buf_cal))
        self.buf_d2i = {d: i for i, d in enumerate(self.buf_cal)}
        self.cal = [d for d in self.buf_cal if self.date_min <= d <= self.date_max]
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
        self.overnight_zs_count = 0
        if not load_text_sources:
            self.zs = pd.DataFrame()
            self.policy = pd.DataFrame()
            self.rep_by_dt: dict[str, list[tuple[str, bool]]] = {}
            self.flash_ext = None
            self.tgb_ext = None
            return

        pol_max_dt = self.overnight_cutoff_ts[:10] if self.overnight_cutoff_ts else self.date_max
        zs_dts = sorted(set(self.target_dates) | {pol_max_dt})
        zs_filter = ds.field("eod_trade_date").isin(zs_dts) & (~ds.field("is_empty_or_ad")) & (~ds.field("is_recap"))
        zs_cols = [
            "eod_trade_date", "parsed_time", "is_empty_or_ad", "is_recap",
            "is_price_hike", "is_order_cat", "is_minutes", "is_broker_report",
            "is_policy_macro", "is_cluster_head", "cluster_size", "pit_listed_tickers", "full_clean_text",
        ]
        zs_batches = []
        for b in ds.dataset(ZSXQ_SSOT_PQ, format="parquet").scanner(columns=zs_cols, filter=zs_filter).to_batches():
            dfb = b.to_pandas()
            pt_s = dfb["parsed_time"].astype(str)
            if self.overnight_cutoff_ts:
                dfb = dfb[pt_s <= self.overnight_cutoff_ts].copy()
                self.overnight_zs_count += int((pt_s.loc[dfb.index] > (self.date_max + " 23:59:59")).sum())
                dfb.loc[dfb["eod_trade_date"].astype(str) > self.date_max, "eod_trade_date"] = self.date_max
            else:
                dfb = dfb[pt_s <= (dfb["eod_trade_date"].astype(str) + " 23:59:59")].copy()
            if not dfb.empty:
                dfb["full_clean_text"] = dfb["full_clean_text"].astype(str).str[:400]
                zs_batches.append(dfb)
        self.zs = pd.concat(zs_batches, ignore_index=True) if zs_batches else pd.DataFrame(columns=zs_cols)
        del zs_batches

        tail_parts = [self._build_zsxq_stock_tail_pit(dt) for dt in self.target_dates]
        zs_stk = pd.concat([df for df in tail_parts if not df.empty], ignore_index=True) if any(not df.empty for df in tail_parts) else pd.DataFrame(
            columns=["trade_date", "code6", "eod_indep_cnt", "eod_price_hike_cnt", "eod_order_cat_cnt"]
        )
        if not zs_stk.empty:
            zs_stk = zs_stk[zs_stk["code6"].isin(self.c2j)]
        self._precompute_zsxq_l3_mats(zs_stk)
        del zs_stk

        pe_cols = ["event_date", "speaker_or_body", "title_or_occasion", "named_sectors_joined"]
        self.policy = ds.dataset(POLICY_PQ, format="parquet").scanner(
            columns=pe_cols, filter=(ds.field("event_date") >= self.date_min) & (ds.field("event_date") <= pol_max_dt),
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
                    if self.date_min <= str(e.get("event_date") or "")[:10] <= pol_max_dt
                    and (str(e.get("event_date") or "")[:10], str(e.get("title_or_occasion") or "")) not in seen
                ]
                if extra:
                    self.policy = pd.concat([self.policy, pd.DataFrame(extra)], ignore_index=True)
            except Exception:
                pass
        self.policy = self.policy.sort_values("event_date").reset_index(drop=True)
        rep_min = (pd.Timestamp(self.date_min) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
        self.rep_by_dt = load_broker_reports_pit(self.code_to_l3, date_max=pol_max_dt, date_min=rep_min)
        self.flash_ext = FlashNewsExtractor(stock_names=stock_names, target_dates=self.target_dates, date_max=self.date_max, overnight_cutoff_ts=self.overnight_cutoff_ts)
        self.tgb_ext = TGBExtractor(stock_names=stock_names, max_ts=(self.overnight_cutoff_ts[:16] if self.overnight_cutoff_ts else f"{self.date_max} 23:59"))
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
            if self.date_min <= dt_str <= self.date_max:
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
        sub = sfc[(sfc["date"] >= self.date_min) & (sfc["date"] <= self.date_max) & (sfc["is_zt"]) & (sfc["streak"] >= 3)]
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
        eval_sub = sub_sfc[(sub_sfc["date"] >= self.date_min) & (sub_sfc["date"] <= self.date_max)]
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


    def _compute_l3_and_camp_features(
        self, sub_v: pd.DataFrame, ti: np.ndarray, cj: np.ndarray,
        ret_m: np.ndarray, valid_m: np.ndarray, r1d: np.ndarray, s0: int,
    ) -> None:
        T_buf, N, K = ret_m.shape[0], ret_m.shape[1], len(self.pools)
        mkt_amt = np.array([self.buf_amt_yi[d] for d in self.buf_cal], dtype=np.float64)
        amt_m = np.zeros((T_buf, N), dtype=np.float64)
        mv_m = np.zeros((T_buf, N), dtype=np.float64)
        zt_m = np.zeros((T_buf, N), dtype=np.int32)
        yz_m = np.zeros((T_buf, N), dtype=np.int32)
        inst_m = np.zeros((T_buf, N), dtype=np.float64)
        amt_m[ti, cj] = sub_v["amt_yi"].to_numpy(dtype=np.float64)
        mv_m[ti, cj] = sub_v["float_mv_yi"].fillna(0.0).to_numpy(dtype=np.float64)
        zt_m[ti, cj] = sub_v["is_zt"].to_numpy(dtype=np.int32)
        yz_m[ti, cj] = sub_v["is_yizi"].to_numpy(dtype=np.int32)
        inst_m[ti, cj] = sub_v["lhb_inst_net_1d_yi"].fillna(sub_v["lhb_inst_net_yi"]).fillna(0.0).to_numpy(dtype=np.float64)

        n_act = np.zeros((T_buf, K), dtype=np.int32)
        amt_k = np.zeros((T_buf, K), dtype=np.float64)
        zt_k = np.zeros((T_buf, K), dtype=np.int32)
        yz_k = np.zeros((T_buf, K), dtype=np.int32)
        inst_k = np.zeros((T_buf, K), dtype=np.float64)
        big_net_k = np.zeros((T_buf, K), dtype=np.int32)
        for k, pl in enumerate(self.pools):
            js = np.array([self.c2j[c] for c in pl["codes"]], dtype=np.int32)
            self.pool_js.append(js)
            vk = valid_m[:, js]
            cnt = vk.sum(axis=1)
            n_act[:, k] = cnt
            r1d[:, k] = np.where(cnt > 0, np.where(vk, ret_m[:, js], 0.0).sum(axis=1) / np.maximum(cnt, 1), 0.0)
            amt_k[:, k] = amt_m[:, js].sum(axis=1)
            zt_k[:, k] = zt_m[:, js].sum(axis=1)
            yz_k[:, k] = yz_m[:, js].sum(axis=1)
            inst_k[:, k] = inst_m[:, js].sum(axis=1)
            for t in range(T_buf):
                idxs = np.where(vk[t])[0]
                if len(idxs) > 0:
                    top5 = idxs[np.argsort(-mv_m[t, js][idxs])[:5]]
                    rs = ret_m[t, js][top5]
                    big_net_k[t, k] = int((rs >= 0.02).sum() - (rs <= -0.02).sum())

        amt_sh = amt_k / np.maximum(mkt_amt[:, None], 1.0)
        sh_2d = np.copy(amt_sh); sh_2d[1:] = (amt_sh[1:] + amt_sh[:-1]) / 2.0
        sh_prev5 = np.copy(amt_sh)
        for t in range(6, T_buf):
            sh_prev5[t] = amt_sh[t - 6:t - 1].mean(axis=0)
        sh_chg_2d = sh_2d - sh_prev5
        amt_20 = np.copy(amt_k)
        for t in range(1, T_buf):
            amt_20[t] = amt_k[max(0, t - 20):t].mean(axis=0)
        vol_r20 = amt_k / np.maximum(amt_20, 0.01)

        inst_2d = np.copy(inst_k); inst_2d[1:] += inst_k[:-1]
        amt_2d = np.copy(amt_k); amt_2d[1:] += amt_k[:-1]
        inst_bps = inst_2d / np.maximum(amt_2d, 0.01) * 10000.0
        zt_pct = zt_k / np.maximum(n_act, 1) * 100.0
        cum5 = np.zeros_like(r1d); cum10 = np.zeros_like(r1d)
        for t in range(T_buf):
            cum5[t] = np.prod(1.0 + r1d[max(0, t - 4):t + 1], axis=0) - 1.0
            cum10[t] = np.prod(1.0 + r1d[max(0, t - 9):t + 1], axis=0) - 1.0

        self.l3_mats: dict[str, np.ndarray] = {
            "n_act": n_act[s0:], "r1d": r1d[s0:], "cum5": cum5[s0:], "cum10": cum10[s0:],
            "amt_sh": amt_sh[s0:], "sh_chg_2d": sh_chg_2d[s0:], "vol_r20": vol_r20[s0:],
            "zt_cnt": zt_k[s0:], "zt_pct": zt_pct[s0:], "yizi_cnt": yz_k[s0:],
            "big_net": big_net_k[s0:], "inst_2d": inst_2d[s0:], "inst_bps": inst_bps[s0:],
        }
        self._precompute_eq_and_camps(amt_m, mkt_amt, r1d, s0)


    def _precompute_eq_and_camps(self, amt_m: np.ndarray, mkt_amt: np.ndarray, r1d: np.ndarray, s0: int) -> None:
        T_buf = len(self.buf_cal)
        eq_nav = np.cumprod(1.0 + r1d.mean(axis=1))
        eq_ma_diff = np.zeros(T_buf, dtype=np.float64)
        eq_5d = np.zeros(T_buf, dtype=np.float64)
        eq_20d = np.zeros(T_buf, dtype=np.float64)
        for t in range(T_buf):
            ma20 = eq_nav[max(0, t - 19):t + 1].mean()
            eq_ma_diff[t] = (eq_nav[t] / ma20 - 1.0) * 100.0
            eq_5d[t] = (eq_nav[t] / eq_nav[max(0, t - 5)] - 1.0) * 100.0
            eq_20d[t] = (eq_nav[t] / eq_nav[max(0, t - 20)] - 1.0) * 100.0
        self.eq221_stats = {"ma_diff": eq_ma_diff[s0:], "ret_5d": eq_5d[s0:], "ret_20d": eq_20d[s0:]}

        self.camp_stats: dict[str, dict[str, np.ndarray]] = {}
        for cname, l1set in CAMPS.items():
            cjs = sorted({self.c2j[c] for pl in self.pools if pl["l1"] in l1set for c in pl["codes"]})
            cks = [k for k, pl in enumerate(self.pools) if pl["l1"] in l1set]
            camt = amt_m[:, cjs].sum(axis=1)
            csh = camt / np.maximum(mkt_amt, 1.0)
            csh_2d = np.copy(csh); csh_2d[1:] = (csh[1:] + csh[:-1]) / 2.0
            cp5 = np.copy(csh)
            for t in range(6, T_buf):
                cp5[t] = csh[t - 6:t - 1].mean()
            ca20 = np.copy(camt)
            for t in range(1, T_buf):
                ca20[t] = camt[max(0, t - 20):t].mean()
            cvr20 = camt / np.maximum(ca20, 0.01)
            cr1 = r1d[:, cks].mean(axis=1)
            cr5 = np.zeros(T_buf, dtype=np.float64)
            p60 = np.zeros(T_buf, dtype=np.int32)
            for t in range(T_buf):
                cr5[t] = (np.prod(1.0 + cr1[max(0, t - 4):t + 1]) - 1.0) * 100.0
                w60 = csh[max(0, t - 59):t + 1]
                p60[t] = int(round((w60 <= csh[t]).mean() * 100.0))
            self.camp_stats[cname] = {
                "sh": csh[s0:] * 100.0, "chg_2d": (csh_2d[s0:] - cp5[s0:]) * 100.0,
                "vol_r20": cvr20[s0:], "ret_5d": cr5[s0:], "p60": p60[s0:],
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
            import polars as pl
            cb = (
                pl.scan_parquet(CB_PQ)
                .select(["record_type", "pit_avail_date", "code", "item_name", "revenue_pct"])
                .filter(pl.col("pit_avail_date").cast(pl.String).str.slice(0, 10) <= self.date_max)
                .collect()
                .to_pandas()
            )
            cb["c6"] = cb["code"].astype(str).str.zfill(6)
            self._cb_df = cb
        if self._sw_df is None:
            import polars as pl
            sw = (
                pl.scan_parquet(SW_PQ)
                .select(["code", "start_date", "sw3"])
                .filter(pl.col("start_date").cast(pl.String).str.slice(0, 10) <= self.date_max)
                .collect()
                .to_pandas()
            )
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
                for part in re.split(r"[+、,，；;()（）]", f"{pname or ''}+{str(rdesc or '').split('；')[0]}"):
                    for tid in KPL_TO_SUB.get(part.strip(), []):
                        if tid not in subs:
                            subs.append(tid)
        cb_s = self._cb_df[(self._cb_df["c6"] == code6) & (self._cb_df["pit_avail_date"].astype(str).str[:10] <= trade_date)]
        if not cb_s.empty:
            for it, rpct in zip(cb_s[cb_s["record_type"] == "MAINOP_PRODUCT_PIT"]["item_name"], cb_s[cb_s["record_type"] == "MAINOP_PRODUCT_PIT"]["revenue_pct"]):
                if pd.notna(rpct) and float(rpct) < 0.12:
                    continue
                for tid, rx in self._mainop_rx.items():
                    if rx.search(str(it or "")) and tid not in subs:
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
            clean_t = RE_CODE6.sub("[代码]", scrub_text_v2(clean_t, anonymize=anonymize))[:34]
            if clean_t not in seen:
                seen.add(clean_t)
                hits.append(f"{tag}:{clean_t}")
        return hits[:2]


    def _get_5d_reports(self, win5_dts: list[str], trade_date: str) -> tuple[Counter[str], Counter[str]]:
        rep_cnt: Counter[str] = Counter()
        rep_fc: Counter[str] = Counter()
        dts_use = list(win5_dts)
        if self.overnight_cutoff_ts and self.overnight_cutoff_ts[:10] > trade_date:
            dts_use.append(self.overnight_cutoff_ts[:10])
        for d in dts_use:
            for c6, is_fc in self.rep_by_dt.get(d, []):
                for lid in self.code_to_l3.get(c6, []):
                    rep_cnt[lid] += 1
                    if is_fc:
                        rep_fc[lid] += 1
        return rep_cnt, rep_fc

    def _build_part3_zs_lines(
        self, trade_date: str, df_a: pd.DataFrame, df_b: pd.DataFrame, high_l3_ordered: list[str], anonymize: bool
    ) -> list[str]:
        zs_day = self.zs[self.zs["eod_trade_date"] == trade_date].copy() if not self.zs.empty else pd.DataFrame()
        if zs_day.empty:
            return []
        zs_day = zs_day[~zs_day["full_clean_text"].astype(str).map(is_zs_noise)].copy()
        if zs_day.empty:
            return []
        zs_day["cat_score"] = (
            zs_day["is_price_hike"].astype(int) * 3 + zs_day["is_order_cat"].astype(int) * 3
            + zs_day["is_minutes"].astype(int) * 2 + zs_day["is_broker_report"].astype(int) + zs_day["is_policy_macro"].astype(int) * 2
        )
        zs_day = zs_day.sort_values(["cluster_size", "cat_score"], ascending=[False, False])
        posts: list[dict[str, Any]] = []
        for zr in zs_day.itertuples(index=False):
            clean_t = scrub_text_v2(str(zr.full_clean_text or "").strip(), anonymize=anonymize)
            if anonymize:
                clean_t = RE_CODE6.sub("[代码]", clean_t)
            if self.flash_ext and self.flash_ext.stock_rx:
                clean_t = self.flash_ext.stock_rx.sub("[公司]", clean_t)
            sig = _zs_dedup_sig(clean_t)
            if sig is None:
                continue
            tks = {x.strip().zfill(6) for x in str(zr.pit_listed_tickers or "").split(",") if x.strip()}
            posts.append({"clean_t": clean_t, "hk": sig[0], "grams": sig[1], "tks": tks, "cl": int(zr.cluster_size), "cs": int(zr.cat_score)})

        seen_heads: set[str] = set()
        seen_grams: list[set[str]] = []

        def _is_dup(hk: str, gr: set[str]) -> bool:
            return hk in seen_heads or any(len(gr & g) / max(len(gr | g), 1) > 0.25 for g in seen_grams)

        top3_lines: list[str] = []
        covered_l3, covered_l1 = set(), set()
        for p in posts:
            if _is_dup(p["hk"], p["grams"]):
                continue
            seen_heads.add(p["hk"])
            seen_grams.append(p["grams"])
            for c6 in p["tks"]:
                for lid in self.code_to_l3.get(c6, []):
                    covered_l3.add(lid)
                    covered_l1.add(self.l3_map[lid]["l1"])
            top3_lines.append(f"  - [全市场热帖·聚{p['cl']}] {p['clean_t'][:72]}")
            if len(top3_lines) >= 3:
                break

        b_zt = df_b[df_b["zt_cnt"] > 0].sort_values(["zt_pct", "vol_r20"], ascending=False).head(4)["id"].tolist()
        b_vr = df_b[df_b["n_act"] >= 2].sort_values(["vol_r20", "cum5"], ascending=False).head(4)["id"].tolist()
        a_zt = df_a[df_a["zt_cnt"] > 0].sort_values(["zt_pct", "vol_r20"], ascending=False).head(4)["id"].tolist()
        a_vr = df_a[df_a["amt_sh"] >= 0.0005].sort_values(["vol_r20", "sh_chg"], ascending=False).head(4)["id"].tolist()
        ordered_active: list[str] = list(dict.fromkeys(high_l3_ordered))
        for i in range(4):
            for lst in (b_zt, a_zt, b_vr, a_vr):
                if i < len(lst) and lst[i] not in ordered_active:
                    ordered_active.append(lst[i])

        tier0 = [lid for lid in ordered_active if lid not in covered_l3 and self.l3_map[lid]["l1"] not in covered_l1]
        tier1 = [lid for lid in ordered_active if lid not in covered_l3 and self.l3_map[lid]["l1"] in covered_l1]
        anchor_lines: list[str] = []
        used_l1, used_l3 = set(), set()
        for pass_list, diff_l1 in ((tier0, True), (tier1, True), (ordered_active, False)):
            for lid in pass_list:
                if len(anchor_lines) >= 3:
                    break
                if lid in used_l3 or (diff_l1 and self.l3_map[lid]["l1"] in used_l1):
                    continue
                cset = set(self.l3_map[lid]["codes"])
                best = None
                for p in posts:
                    ov = len(p["tks"] & cset)
                    if ov <= 0 or (len(p["tks"]) > 15 and ov / len(p["tks"]) < 0.20) or _is_dup(p["hk"], p["grams"]):
                        continue
                    sc = ov * 10.0 + (ov / max(len(p["tks"]), ov)) * 8.0 + min(p["cl"], 5) * 1.5 + p["cs"] * 0.5
                    if best is None or sc > best[0]:
                        best = (sc, p)
                if best is not None:
                    bp = best[1]
                    seen_heads.add(bp["hk"]); seen_grams.append(bp["grams"])
                    used_l1.add(self.l3_map[lid]["l1"]); used_l3.add(lid)
                    anchor_lines.append(f"  - [关联:{self.l3_map[lid]['l3']}|聚{bp['cl']}] {bp['clean_t'][:72]}")
            if len(anchor_lines) >= 3:
                break
        return top3_lines + anchor_lines


    def _select_table_a_and_b(
        self, df_all: pd.DataFrame, high_l3_ids: set[str], eq_5d_dec: float
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        df_a = df_all[df_all["is_a"]].copy()
        df_b = df_all[~df_all["is_a"]].copy()

        ua: set[str] = high_l3_ids & set(df_a["id"])
        ua |= set(df_a.sort_values("amt_sh", ascending=False).head(7)["id"])
        ua |= set(df_a.sort_values("sh_chg", ascending=False).head(5)["id"])
        ua |= set(df_a[df_a["amt_sh"] >= 0.0005].sort_values("vol_r20", ascending=False).head(5)["id"])
        ua |= set(df_a.sort_values("cum5", ascending=False).head(5)["id"])
        ua |= set(df_a[df_a["zt_cnt"] > 0].sort_values(["zt_pct", "zt_cnt", "vol_r20"], ascending=False).head(5)["id"])
        ua |= set(df_a[df_a["inst_2d"] > 0].sort_values("inst_2d", ascending=False).head(4)["id"])
        ua |= set(df_a[df_a["rep_5d"] > 0].sort_values(["rep_5d", "rep_fc", "cum5"], ascending=False).head(4)["id"])
        ua |= set(df_a[df_a["zq_indep"] > 0].sort_values(["zq_cat", "zq_indep"], ascending=False).head(4)["id"])
        ua |= set(df_a.sort_values("sh_chg", ascending=True).head(2)["id"])
        av_a = df_a[
            (df_a["n_act"] >= 3) & (df_a["vol_r20"] < 0.90) & (df_a["sh_chg"] < 0) & (df_a["zt_cnt"] == 0)
            & (df_a["rep_5d"] == 0) & (df_a["zq_indep"] == 0) & ((df_a["cum5"] < 0) | (df_a["cum5"] < eq_5d_dec - 0.02))
        ].sort_values("vol_r20", ascending=True).head(4)
        if len(av_a) < 3:
            av_a = df_a[(df_a["n_act"] >= 3) & (df_a["vol_r20"] < 0.90) & (df_a["zt_cnt"] == 0)].sort_values("vol_r20", ascending=True).head(3)
        ua |= set(av_a["id"])

        ub: set[str] = high_l3_ids & set(df_b["id"])
        ub |= set(df_b[df_b["n_act"] >= 2].sort_values("vol_r20", ascending=False).head(10)["id"])
        ub |= set(df_b[df_b["n_act"] >= 2].sort_values("cum5", ascending=False).head(8)["id"])
        ub |= set(df_b[(df_b["zt_cnt"] > 0) & (df_b["n_act"] >= 2)].sort_values(["zt_pct", "zt_cnt", "vol_r20"], ascending=False).head(8)["id"])
        ub |= set(df_b[df_b["rep_5d"] > 0].sort_values(["rep_5d", "rep_fc", "cum5"], ascending=False).head(6)["id"])
        ub |= set(df_b[df_b["n_act"] >= 2].sort_values("r1d", ascending=False).head(6)["id"])
        ub |= set(df_b.sort_values("sh_chg", ascending=True).head(3)["id"])
        av_b = df_b[
            (df_b["n_act"] >= 3) & (df_b["vol_r20"] < 0.90) & (df_b["sh_chg"] < 0) & (df_b["zt_cnt"] == 0)
            & (df_b["rep_5d"] == 0) & (df_b["zq_indep"] == 0) & ((df_b["cum5"] < 0) | (df_b["cum5"] < eq_5d_dec - 0.02))
        ].sort_values("vol_r20", ascending=True).head(4)
        if len(av_b) < 3:
            av_b = df_b[(df_b["n_act"] >= 3) & (df_b["vol_r20"] < 0.90) & (df_b["zt_cnt"] == 0)].sort_values("vol_r20", ascending=True).head(3)
        ub |= set(av_b["id"])

        sel_a = df_a[df_a["id"].isin(ua)].sort_values("amt_sh", ascending=False)
        sel_b = df_b[df_b["id"].isin(ub)].sort_values("vol_r20", ascending=False)
        return sel_a, sel_b


    def build_packet(self, trade_date: str, section_id: str = "#00", anonymize: bool = True) -> dict[str, Any]:
        assert self.date_min <= trade_date <= self.date_max, f"Date {trade_date} out of window!"
        idx = self.d2i.get(trade_date)
        if idx is None:
            raise ValueError(f"Trade date {trade_date} not in calendar")
        prev_td = self.cal[idx - 1] if idx > 0 else trade_date
        buf_idx = self.buf_d2i[trade_date]
        win5_dts = self.buf_cal[max(0, buf_idx - 4):buf_idx + 1]
        win20_dts = self.buf_cal[max(0, buf_idx - 19):buf_idx + 1]

        st_cur = self.daily_stats[trade_date]
        amt_5d_seq = [round(self.buf_amt_yi[d]) for d in win5_dts if d in self.buf_amt_yi]
        cal_win5 = self.cal[max(0, idx - 4):idx + 1]
        adv_5d_seq = [round(self.daily_stats[d]["adv_pct"], 1) for d in cal_win5 if d in self.daily_stats]
        amt_20d_avg = float(np.mean([self.buf_amt_yi[d] for d in win20_dts if d in self.buf_amt_yi]))
        amt_ratio_20 = st_cur["amt_yi"] / max(amt_20d_avg, 1.0)
        amt_chg_5d = ((st_cur["amt_yi"] / max(amt_5d_seq[0], 1.0)) - 1.0) * 100.0 if len(amt_5d_seq) >= 2 else 0.0
        vol_tier = "<1.3万亿" if st_cur["amt_yi"] < 13000 else ("1.3至1.7万亿" if st_cur["amt_yi"] < 17000 else ("1.7至2.2万亿" if st_cur["amt_yi"] < 22000 else ">=2.2万亿"))
        eq_ma, eq_5d, eq_20d = float(self.eq221_stats["ma_diff"][idx]), float(self.eq221_stats["ret_5d"][idx]), float(self.eq221_stats["ret_20d"][idx])
        eq_pos_lbl = "20日线上" if eq_ma >= 0 else "20日线下"
        _fp = lambda v: f"{v:.1f}%" if np.isfinite(v) else "NA"

        high_lines, high_l3_ids, high_l3_ordered, out_of_pool_highs = [], set(), [], []
        for rank_i, hr in enumerate(self._high_streak_by_date.get(trade_date, []), 1):
            c6, nm = hr["code6"], hr["name"]
            l3_hits = self.code_to_l3.get(c6, [])
            high_l3_ids.update(l3_hits)
            for lid in l3_hits:
                if lid not in high_l3_ordered:
                    high_l3_ordered.append(lid)
            if l3_hits:
                sub_lbl = "/".join(f"{self.l3_map[lid]['l3']}({lid})" for lid in l3_hits[:3])
            else:
                sub_ids_h, plate_lbl = self._resolve_stock_fallback_pit(c6, trade_date)
                sub_lbl = "/".join(SUB_NAME_MAP.get(s, s) for s in sub_ids_h) if sub_ids_h else (plate_lbl or f"未入{len(self.pools)}核心池")
                if plate_lbl and plate_lbl not in sub_lbl:
                    sub_lbl = f"{sub_lbl}({plate_lbl})"
            notices_h = self._query_high_streak_notices_pit(c6, nm, prev_td, trade_date, anonymize=anonymize)
            extra = [x for cond, x in ((hr["zdjk_active"], "重点监控"), (hr["reg_risk_10d"] > 0 or hr["reg_letter_10d"] > 0, "近期监管/风险函"), (hr["tox_90d"], "90日减持/毒丸公告")) if cond]
            notice_str = "；".join(notices_h + extra) if (notices_h or extra) else "无减值/立案/问询异常公告"
            if not l3_hits:
                out_of_pool_highs.append({"streak": int(hr["streak"]), "plate": sub_lbl, "amt_yi": round(float(hr["amt_yi"]), 2), "yizi": bool(hr["is_yizi"]), "risk": "；".join(notices_h + extra)})
            high_lines.append("  - " + scrub_text_v2(
                f"高标{rank_i}: {hr['streak']}连板 | 细池:[{sub_lbl}] | 成交{hr['amt_yi']:.2f}亿(换手{hr['turn_pct']:.1f}%) | {'缩量一字' if hr['is_yizi'] else '换手封板'} | 公告:{notice_str}",
                anonymize=anonymize,
            ))

        rep_cnt, rep_fc = self._get_5d_reports(win5_dts, trade_date)
        M = self.l3_mats
        rows = [{
            "id": pl["id"], "l1": pl["l1"], "l3": pl["l3"], "label": pl["label"], "is_a": pl["l1"] in TABLE_A_L1,
            "n_act": int(M["n_act"][idx, k]), "r1d": float(M["r1d"][idx, k]), "cum5": float(M["cum5"][idx, k]), "cum10": float(M["cum10"][idx, k]),
            "amt_sh": float(M["amt_sh"][idx, k]), "sh_chg": float(M["sh_chg_2d"][idx, k]), "vol_r20": float(M["vol_r20"][idx, k]),
            "zt_cnt": int(M["zt_cnt"][idx, k]), "zt_pct": float(M["zt_pct"][idx, k]), "yizi_cnt": int(M["yizi_cnt"][idx, k]),
            "big_net": int(M["big_net"][idx, k]), "inst_2d": float(M["inst_2d"][idx, k]), "inst_bps": float(M["inst_bps"][idx, k]),
            "rep_5d": int(rep_cnt.get(pl["id"], 0)), "rep_fc": int(rep_fc.get(pl["id"], 0)),
            "zq_indep": int(M["zq_indep"][idx, k]), "zq_ph": int(M["zq_ph"][idx, k]), "zq_oc": int(M["zq_oc"][idx, k]),
            "zq_cat": int(M["zq_ph"][idx, k] + M["zq_oc"][idx, k]),
        } for k, pl in enumerate(self.pools)]
        df_all = pd.DataFrame(rows)
        sel_a, sel_b = self._select_table_a_and_b(df_all, high_l3_ids, eq_5d / 100.0)

        def _fmt_inst(r) -> str:
            return "0(0)" if (abs(r.inst_2d) < 0.005 and abs(r.inst_bps) < 0.5) else f"{r.inst_2d:+.2f}({r.inst_bps:+.0f}bps)"

        lines_a = [
            f"{r.id}|{r.label}|{r.n_act}|{r.r1d*100:+.1f}%|{r.cum5*100:+.1f}%|{r.cum10*100:+.1f}%|"
            f"{r.amt_sh*100:.2f}%({r.sh_chg*100:+.2f}%/{r.vol_r20:.2f}x)|{r.zt_cnt}({r.zt_pct:.0f}%)/{r.yizi_cnt}|"
            f"{r.big_net:+d}|{_fmt_inst(r)}|{r.rep_5d}({r.rep_fc})|{r.zq_indep}({r.zq_ph}/{r.zq_oc})"
            for r in sel_a.itertuples(index=False)
        ]
        lines_b = [
            f"{r.id}|{r.label}|{r.n_act}|{r.vol_r20:.2f}x|{r.cum5*100:+.1f}%|{r.cum10*100:+.1f}%|{r.r1d*100:+.1f}%|"
            f"{r.zt_cnt}({r.zt_pct:.0f}%)/{r.yizi_cnt}|{r.amt_sh*100:.2f}%({r.sh_chg*100:+.2f}%)|"
            f"{r.big_net:+d}|{r.rep_5d}({r.rep_fc})|{_fmt_inst(r)}|{r.zq_indep}({r.zq_ph}/{r.zq_oc})"
            for r in sel_b.itertuples(index=False)
        ]

        flash_lines = self.flash_ext.extract_day(trade_date, anonymize=anonymize) if self.flash_ext else []
        zs_lines = self._build_part3_zs_lines(trade_date, sel_a, sel_b, high_l3_ordered, anonymize=anonymize)
        tgb_line = self.tgb_ext.extract_line(prev_td, trade_date, hi_ts=self.overnight_cutoff_ts) if self.tgb_ext else "当日无游资共识记录"

        p_win_start = self.cal[max(0, idx - 2)]
        pol_cap = self.overnight_cutoff_ts[:10] if self.overnight_cutoff_ts else trade_date
        pe_sub = self.policy[(self.policy["event_date"] >= p_win_start) & (self.policy["event_date"] <= pol_cap)].sort_values("event_date", ascending=False) if not self.policy.empty else pd.DataFrame()
        pol_lines, seen_pol = [], set()
        for pr in pe_sub.to_dict("records"):
            ttl = scrub_text_v2(str(pr["title_or_occasion"] or ""), anonymize=anonymize)
            if not ttl or ttl in seen_pol or "*ST" in ttl or "重点监控股票" in ttl:
                continue
            seen_pol.add(ttl)
            day_tag = "当日" if str(pr["event_date"]) == trade_date else "近3日"
            secs = str(pr["named_sectors_joined"] or "")
            sec_note = f" (点名:{secs[:35]})" if secs and secs != "市场情绪敏感板块" else ""
            pol_lines.append(f"  - [{day_tag}·{pr['speaker_or_body']}] {ttl[:68]}{sec_note}")
            if len(pol_lines) >= 3:
                break

        t10 = self.camp_stats["科技10行业"]
        tech_str = f"科技10行业合计占比{t10['sh'][idx]:.1f}%(近60日P{int(t10['p60'][idx])} / 2日变动{t10['chg_2d'][idx]:+.2f}% / 5日均涨{t10['ret_5d'][idx]:+.1f}%)"
        non_tech_strs = [
            f"{cn}{self.camp_stats[cn]['sh'][idx]:.1f}%({self.camp_stats[cn]['chg_2d'][idx]:+.2f}%/{self.camp_stats[cn]['vol_r20'][idx]:.2f}x/5日{self.camp_stats[cn]['ret_5d'][idx]:+.1f}%)"
            for cn in ("周期资源", "医药", "消费农林", "电新电网", "军工金融制造")
        ]

        header_lbl = f"市场截面编号：{section_id}" if anonymize else f"市场截面：{trade_date} ({section_id})"
        p1 = [
            header_lbl, "", "【一、大盘客观状态与科技/非科技资金结构】",
            f"- 全A成交额：{st_cur['amt_yi']:.0f}亿（档位：[{vol_tier}] | 近5日：{amt_5d_seq}，5日变动{amt_chg_5d:+.1f}%，较20日均量{amt_ratio_20:.2f}x）",
            f"- 全市场{len(self.pools)}等权指数：位于{eq_pos_lbl}({eq_ma:+.2f}%) | 近5日{eq_5d:+.2f}% | 近20日{eq_20d:+.2f}%",
            f"- 市场广度：上涨家数占比 {st_cur['adv_pct']:.1f}%（近5日轨迹：{adv_5d_seq}%）",
            f"- 涨跌停与炸板：涨停{st_cur['zt_cnt']}家（含一字{st_cur['yizi_cnt']}家）| 跌停{st_cur['dt_cnt']}家 | 炸板{st_cur['brk_cnt']}家(炸板率{st_cur['brk_rate']:.1f}%)",
            f"- 连板梯队：最高{st_cur['max_streak']}板 | 1板{st_cur['s1']} / 2板{st_cur['s2']} / 3板{st_cur['s3']} / 4板{st_cur['s4']} / 5板+{st_cur['s5p']} | 晋级率 1进2={_fp(st_cur['p12'])}, 2进3={_fp(st_cur['p23'])}, 3进4={_fp(st_cur['p34'])}",
            f"- 昨涨停今日表现：均涨{_fp(st_cur['prev_zt_avg_ret'])}，跌超5%占比{_fp(st_cur['prev_zt_big_loss_pct'])}",
            f"- 风格资金结构：{tech_str} | 五大非科技阵营：{' | '.join(non_tech_strs)}",
            "- 3连板及以上高标(streak>=3)：",
        ] + (high_lines if high_lines else ["  - 当日无 3 连板及以上高标"])

        p2a = [
            "", f"【二A、独立表 A：科技与电新主线细池（10个科技L1+4个电新电网L1，共{len(lines_a)}条当日异动细池，按成交占比降序）】",
            "ID|L1::L3|家数|日涨|5日|10日|成交占比(2日变动/vs20日倍数)|涨停(占比)/一字|大票净|2日机构亿(bps)|近5日研报(首覆)|星球提及(涨价/订单)",
        ] + lines_a
        p2b = [
            "", f"【二B、独立表 B：非科技独立阵营细池（消费农林/周期资源/医药/军工金融制造，共{len(lines_b)}条，按相对20日放量倍数降序）】",
            "ID|L1::L3|家数|相对20日放量倍数|5日累计|10日累计|日涨|涨停(占比)/一字|成交占比(2日变动)|大票净|近5日研报(首覆)|2日机构亿(bps)|星球提及",
        ] + lines_b
        p3 = [
            "", "【三、全市场多源催化事实（零科技偏科，严格<=当日23:59）】",
            "- 全市场7x24快讯核心催化：",
        ] + (flash_lines if flash_lines else ["  - 当日无跨行业重大快讯催化"]) + [
            "- 知识星球边际催化：",
        ] + (zs_lines if zs_lines else ["  - 当日无有效知识星球催化记录"]) + [
            "- 近期重大政策事件：",
        ] + (pol_lines if pol_lines else ["  - 近3日无重大监管/宏观政策事件"]) + [
            f"- 淘股吧游资主线共识统计：{tgb_line}",
        ]

        packet_text = "\n".join(p1 + p2a + p2b + p3)
        return {
            "trade_date": trade_date, "section_id": section_id, "anonymize": anonymize,
            "packet_text": packet_text, "byte_len": len(packet_text.encode("utf-8")),
            "n_table_a": len(lines_a), "n_table_b": len(lines_b), "n_l3_shown": len(lines_a) + len(lines_b),
            "shown_l3_ids": [str(x) for x in sel_a["id"].tolist()] + [str(x) for x in sel_b["id"].tolist()],
            "out_of_pool_highs": out_of_pool_highs,
            "overnight_zs_count": int(self.overnight_zs_count),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="RD074 Dual-Table + Multi-Source PIT packet builder")
    parser.add_argument("--date", default="", help="Print packet for one date YYYY-MM-DD")
    parser.add_argument("--test-all-66", action="store_true", help="Build all 66 packets and check RSS")
    args = parser.parse_args()
    replay_46, m1_21, uniq_66 = get_rd074_schedule()
    print(f"Schedule: replay_46={len(replay_46)}, m1_21={len(m1_21)}, uniq_66={len(uniq_66)}, peak_rss={get_rss_mb():.1f}MB", file=sys.stderr)
    if args.date:
        store = RD074DataStore(target_dates=[args.date])
        res = store.build_packet(args.date, section_id="#TEST", anonymize=True)
        print(res["packet_text"])
        print(f"META: bytes={res['byte_len']}, A={res['n_table_a']}, B={res['n_table_b']}, peak_rss={get_rss_mb():.1f}MB", file=sys.stderr)
        return
    if args.test_all_66:
        store = RD074DataStore(target_dates=uniq_66)
        na, nb, bl = [], [], []
        for i, dt in enumerate(uniq_66, 1):
            res = store.build_packet(dt, section_id=f"#S{i:02d}", anonymize=True)
            na.append(res["n_table_a"]); nb.append(res["n_table_b"]); bl.append(res["byte_len"])
        print(f"Built {len(uniq_66)} packets: A={min(na)}/{max(na)}, B={min(nb)}/{max(nb)}, bytes={min(bl)}/{max(bl)}, peak_rss={get_rss_mb():.1f}MB", file=sys.stderr)


if __name__ == "__main__":
    main()
