#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_lib_20cm_data.py — Read-only PIT data loader & causal simulator for 20cm rebuild (V3.0)."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import datetime
import json
import math
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_CHIP_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
MAINLINE_PQ = DATA_DIR / "feature_store/mainline_reflexivity_pit.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
KPL_MERGED = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
REG_TOX_PQ = DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet"
CNINFO_DB = DATA_DIR / "cninfo_notices_5y_pit.db"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
IDX_CACHE_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"

NON_THEME = {
    "其他", "公告", "ST板块", "三季报增长", "业绩增长", "半年报增长",
    "年报增长", "一季报增长", "中报增长", "次新股",
}
EVENT_BASKET = {
    "并购重组", "股权转让", "资产注入", "国企改革", "央企改革",
    "地方国资改革", "业绩增长", "预盈预增", "摘帽", "回购",
    "增持", "次新股", "高送转", "参股新股", "三季报增长",
    "半年报增长", "年报增长", "一季报增长", "中报增长",
}
TOX_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")
REG_RE = re.compile(r"(?:监管工作函|监管函|关注函|重点监控|停牌核查|严重异常波动)")
REG_EXC = re.compile(r"(?:回复|回函|延期|核查意见|复牌|募集资金|监事|独立董事|保荐)")


def load_csi300_map(max_dt: str) -> dict[str, float]:
    raw = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))
    out = {}
    for k, v in (raw.get("sh000300") or {}).items():
        if k <= max_dt and v:
            out[k] = float(v)
    return out


def load_sz399107_map(max_dt: str) -> dict[str, float]:
    raw = json.loads(IDX_CACHE_JSON.read_text(encoding="utf-8"))
    out = {}
    for k, v in (raw.get("sz399107") or {}).items():
        if k <= max_dt and v:
            out[k] = float(v)
    return out


def load_merged_20cm_panel(max_dt: str = "2026-12-03") -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Merge a_daily + a_delisted_daily (2020-09-01..max_dt), adjust OHLC via qfq_factor,
    dedupe on (ticker, date) & (c6, date), attach PIT chip/flow/ST/hygiene & market breadth.
    """
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    t_lo = pd.Timestamp("2020-09-01")
    t_hi = pd.Timestamp(max_dt)
    flt = (ds.field("date") >= t_lo) & (ds.field("date") <= t_hi)

    d1 = ds.dataset(A_DAILY_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d2 = ds.dataset(A_DELISTED_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d1["from_delisted"] = False
    d2["from_delisted"] = True
    df = pd.concat([d1, d2], ignore_index=True)
    del d1, d2

    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["c6"] = df["ticker"].astype(str).str.slice(0, 6)
    is_20 = df["ticker"].astype(str).str.endswith((".SH", ".SZ")) & df["c6"].str.startswith(("300", "301", "302", "688", "689"))
    df = df[is_20 & (df["amount"] > 0) & (df["close"] > 0)].copy()

    df.sort_values(["ticker", "dt", "from_delisted"], kind="mergesort", inplace=True)
    df.drop_duplicates(subset=["ticker", "dt"], keep="first", inplace=True)
    df.sort_values(["c6", "dt", "from_delisted"], kind="mergesort", inplace=True)
    df.drop_duplicates(subset=["c6", "dt"], keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    qf = pd.to_numeric(df["qfq_factor"], errors="coerce").replace(0, np.nan).fillna(1.0).to_numpy(np.float64)
    adjf = np.where(qf > 0, 1.0 / qf, np.where((df["close"] > 0) & (df["adj_close"] > 0), df["adj_close"] / df["close"], 1.0))
    df["adjf"] = adjf
    df["adj_open"] = df["open"].to_numpy(np.float64) * adjf
    df["adj_high"] = df["high"].to_numpy(np.float64) * adjf
    df["adj_low"] = df["low"].to_numpy(np.float64) * adjf
    df["adj_c"] = df["close"].to_numpy(np.float64) * adjf

    g = df.groupby("c6", sort=False)
    prev_adj_c = g["adj_c"].shift(1).to_numpy(np.float64)
    df["pre_c"] = prev_adj_c / adjf
    df["ret"] = df["adj_c"] / prev_adj_c - 1.0
    df["open_ret"] = df["adj_open"] / prev_adj_c - 1.0
    df["high_ret"] = df["adj_high"] / prev_adj_c - 1.0
    df["low_ret"] = df["adj_low"] / prev_adj_c - 1.0
    df["amt_yi"] = df["amount"].to_numpy(np.float64) / 1e8
    df["turn_pct"] = df["turn"].to_numpy(np.float64) * 100.0
    return df


def enrich_with_chip_and_breadth(df20: pd.DataFrame, max_dt: str) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Join strictly PIT chip/flow/ST/notices from stock_flow_chip_pit & build full-market daily breadth."""
    sf_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "float_mv_yi", "high", "pre_close", "ret",
        "lock_top10_pct", "real_free_mcap_yi", "ret_5d", "ret_10d", "ret_20d", "ret_60d",
        "dd_from_20d_high", "dist_ma5", "dist_ma20", "dist_ma60", "turn_20d_mean", "amt_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "zt_cnt_60d",
        "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "lhb_listed", "lhb_inst_net_yi", "lhb_inst_net_1d_yi", "lhb_youzi_net_yi",
        "lhb_quant_net_yi", "lhb_lasa_buy_pct", "lhb_north_net_yi",
        "margin_elig", "rz_amt_share", "reg_risk_10d", "reg_letter_10d", "halt_10d",
        "zdjk_active", "tox_90d", "fund_cnt", "top50_pm_cnt",
    ]
    sf_all = pd.read_parquet(STOCK_CHIP_PQ, columns=sf_cols, filters=[("date", "<=", max_dt)])
    sf_all = sf_all.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    lim_r = np.where(sf_all["mkt"] == "30cm", 1.30, np.where(sf_all["mkt"] == "20cm", 1.20, 1.10))
    zt_p_m = np.floor(sf_all["pre_close"].fillna(0).to_numpy(np.float64) * lim_r * 100.0 + 0.5) / 100.0
    sf_all["_touch_zt"] = (~sf_all["is_st"]) & (zt_p_m > 0) & (sf_all["high"].fillna(0).to_numpy(np.float64) >= zt_p_m - 0.011)
    kpl_stat_df = sf_all[["date", "code6", "ret", "is_zt", "_touch_zt", "streak"]].rename(columns={"date": "dt", "code6": "c6", "_touch_zt": "touch_zt"}).copy()
    sf_all.drop(columns=["high", "pre_close", "ret", "_touch_zt"], inplace=True)

    # Full-market daily breadth (strictly <= date)
    is10 = sf_all["mkt"].isin(["SH10", "SZ10"]) & (~sf_all["is_st"])
    is20_m = (sf_all["mkt"] == "20cm") & (~sf_all["is_st"])
    sf_all["prev_streak_m"] = sf_all.groupby("code6", sort=False)["streak"].shift(1).fillna(0).astype(int)
    sf_all["is10_zt"] = is10 & sf_all["is_zt"]
    sf_all["is10_dt"] = is10 & sf_all["is_dt"]
    sf_all["is20_zt"] = is20_m & sf_all["is_zt"]
    sf_all["is20_dt"] = is20_m & sf_all["is_dt"]
    sf_all["is10_s1"] = is10 & (sf_all["prev_streak_m"] == 1)
    sf_all["is10_s2"] = is10 & (sf_all["prev_streak_m"] == 2)
    sf_all["is10_s1_zt"] = sf_all["is10_s1"] & sf_all["is_zt"]
    sf_all["is10_s2_zt"] = sf_all["is10_s2"] & sf_all["is_zt"]

    brd = sf_all.groupby("date", sort=True).agg(
        mkt10_zt=("is10_zt", "sum"),
        mkt10_dt=("is10_dt", "sum"),
        mkt20_zt=("is20_zt", "sum"),
        mkt20_dt=("is20_dt", "sum"),
        mkt10_s1=("is10_s1", "sum"),
        mkt10_s1_zt=("is10_s1_zt", "sum"),
        mkt10_s2=("is10_s2", "sum"),
        mkt10_s2_zt=("is10_s2_zt", "sum"),
        mkt10_maxb=("streak", "max"),
        mkt_amt_yi=("amt_20d_mean", "count"),  # replaced below
    ).reset_index()
    brd["mkt_p12"] = np.where(brd["mkt10_s1"] > 0, brd["mkt10_s1_zt"] / brd["mkt10_s1"], 0.0)
    brd["mkt_p23"] = np.where(brd["mkt10_s2"] > 0, brd["mkt10_s2_zt"] / brd["mkt10_s2"], 0.0)

    sf20 = sf_all[sf_all["mkt"] == "20cm"].drop(columns=[
        "mkt", "is_zt", "is_yizi", "is_dt", "streak", "prev_streak_m",
        "is10_zt", "is10_dt", "is20_zt", "is20_dt", "is10_s1", "is10_s1_zt", "is10_s2", "is10_s2_zt"
    ]).copy()
    del sf_all

    # Merge onto a_daily+a_delisted 20cm panel (keep 2020-09..max_dt warmup, sf covers >=2021-01-04)
    df = df20.merge(sf20, left_on=["dt", "c6"], right_on=["date", "code6"], how="left", suffixes=("", "_sf"))
    if "date_sf" in df.columns:
        df.drop(columns=["date_sf", "code6"], inplace=True)

    # Recompute exact 20cm limits & streaks directly from merged qfq-adjusted prices
    df["is_st"] = df["is_st"].eq(True).to_numpy(dtype=bool)
    df["listed_days"] = df["listed_days"].fillna(999).astype(np.int32)
    pre_c = df["pre_c"].to_numpy(np.float64)
    zt_px = np.floor(pre_c * 1.20 * 100.0 + 0.5) / 100.0
    dt_px = np.floor(pre_c * 0.80 * 100.0 + 0.5) / 100.0
    df["zt_px"] = zt_px
    df["dt_px"] = dt_px

    post_ipo = (df["listed_days"].to_numpy() > 5)
    valid = (~df["is_st"].to_numpy()) & post_ipo & (df["close"].to_numpy() > 0) & (pre_c > 0) & np.isfinite(pre_c)
    op = df["open"].to_numpy(np.float64)
    hi = df["high"].to_numpy(np.float64)
    lo = df["low"].to_numpy(np.float64)
    cl = df["close"].to_numpy(np.float64)
    rt = df["ret"].to_numpy(np.float64)

    df["is_zt"] = valid & (cl >= zt_px - 0.011) & (rt >= 0.190)
    df["touch_zt"] = valid & (hi >= zt_px - 0.011)
    df["is_yizi"] = df["is_zt"].to_numpy() & (op >= zt_px - 0.011) & (lo >= zt_px - 0.011)
    df["is_yizi_open"] = valid & (op >= zt_px - 0.011)
    df["is_dt_exact"] = valid & (cl <= dt_px + 0.011) & (rt <= -0.185)
    df["is_yizi_dt"] = valid & (op <= dt_px + 0.011) & (hi <= dt_px + 0.011)

    c6_arr = df["c6"].to_numpy()
    zt_arr = df["is_zt"].to_numpy()
    streaks = np.zeros(len(df), dtype=np.int16)
    cur_c, cur_s = None, 0
    for i in range(len(df)):
        if c6_arr[i] != cur_c:
            cur_c, cur_s = c6_arr[i], 0
        cur_s = cur_s + 1 if zt_arr[i] else 0
        streaks[i] = cur_s
    df["streak"] = streaks

    # Same-day 09:25 20cm yizi open count (visible at 09:25!)
    yz_open_day = (df["dt"] >= "2021-01-01") & (~df["is_st"]) & df["is_yizi_open"]
    yz0925_map = df.assign(_yz=yz_open_day).groupby("dt")["_yz"].sum().to_dict()
    brd["mkt20_yz0925"] = brd["date"].map(yz0925_map).fillna(0).astype(int)

    cal_dates = sorted(brd["date"].unique().tolist())
    return df, brd, cal_dates, kpl_stat_df


def load_kpl_pit_features(max_dt: str, df20: pd.DataFrame) -> tuple[dict[tuple[str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
    """Compute strictly PIT daily KPL theme strength, Elo, HHI, and 2/3-board peer counts <= max_dt."""
    stat_map = {
        (r.dt, r.c6): (float(r.ret), bool(r.is_zt), bool(r.touch_zt), int(r.streak) >= 2, int(r.streak) >= 3)
        for r in df20[["dt", "c6", "ret", "is_zt", "touch_zt", "streak"]].itertuples(index=False)
        if pd.notna(r.ret)
    }
    kpl_by_dt: dict[str, list[dict[str, Any]]] = {}
    if KPL_MERGED.exists():
        with open(KPL_MERGED, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                d = json.loads(ln)
                dt_k = d.get("date", "")
                if dt_k and dt_k <= max_dt:
                    pls = d.get("plates", [])
                    if sum(len(p.get("stocks", [])) for p in pls) > 0:
                        kpl_by_dt[dt_k] = pls

    def _split_terms(s: str) -> set[str]:
        out = set()
        for part in re.split(r"[+、,，/；;]", s or ""):
            p = part.strip()
            if 2 <= len(p) <= 20 and p not in NON_THEME:
                out.add(p)
        return out

    elo: dict[str, float] = defaultdict(lambda: 100.0)
    plate_last_idx: dict[str, int] = {}
    prev_p: dict[str, list[str]] = {}
    hist_hhi: list[float] = []
    term_seen: Counter[str] = Counter()
    term_first: dict[str, str] = {}

    stock_kpl: dict[tuple[str, str], dict[str, Any]] = {}
    day_kpl: dict[str, dict[str, Any]] = {}

    for idx, dt in enumerate(sorted(kpl_by_dt.keys())):
        plates = kpl_by_dt[dt]
        for pname, c6_list in prev_p.items():
            touches = seals = 0
            rets = []
            for c6 in c6_list:
                st = stat_map.get((dt, c6))
                if st is not None:
                    rets.append(st[0]); seals += int(st[1]); touches += int(st[2])
            if touches >= 2 and (seals / touches) < 0.50:
                elo[pname] -= 12.0 * ((touches - seals) / touches)
            elif rets and float(np.mean(rets)) < -0.025:
                elo[pname] -= 10.0
            elif seals >= 2 and (seals / max(touches, 1)) >= 0.70:
                elo[pname] += min(10.0, 5.0 + seals * 1.2)
            elif rets and float(np.mean(rets)) > 0.025:
                elo[pname] += 6.0
        for pk in list(elo.keys()):
            if idx - plate_last_idx.get(pk, idx) > 3:
                elo[pk] = 100.0 + (elo[pk] - 100.0) * 0.85

        new_prev_p: dict[str, list[str]] = {}
        sz_all, noev_list = [], []
        stk_pls: dict[str, list[tuple[str, int, bool, int, int]]] = defaultdict(list)
        day_terms: set[str] = set()
        cut15 = (datetime.date.fromisoformat(dt) - datetime.timedelta(days=15)).isoformat()

        for p in plates:
            pname = str(p.get("plate", "") or "")
            stks_p = p.get("stocks", [])
            sz = len(stks_p)
            if sz == 0 or pname in NON_THEME:
                continue
            sz_all.append(sz)
            if pname not in EVENT_BASKET:
                noev_list.append((pname, sz))
            plate_last_idx[pname] = idx
            c6_l = []
            n2 = n3 = 0
            for s in stks_p:
                c6 = str(s[0]).strip()[:6].zfill(6)
                c6_l.append(c6)
                st_i = stat_map.get((dt, c6))
                if st_i is not None:
                    n2 += int(st_i[3])
                    n3 += int(st_i[4])
            new_prev_p[pname] = c6_l
            for s in stks_p:
                c6 = str(s[0]).strip()[:6].zfill(6)
                s2 = str(s[2]).strip() if len(s) > 2 else ""
                r_lg = str(s[3]).strip() if len(s) > 3 else ""
                is_new = any((term_seen[t] == 0 or term_first.get(t, dt) >= cut15) for t in _split_terms(s2 + "+" + r_lg))
                stk_pls[c6].append((pname, sz, is_new, n2, n3))
                day_terms.update(_split_terms(pname) | _split_terms(s2))

        tot_s = sum(sz_all)
        hhi_all = sum((x / tot_s) ** 2 for x in sz_all) if tot_s > 0 else 1.0
        b01_hhi = 0
        if dt >= "2019-12-01":
            win = hist_hhi[-250:]
            hhi_pct = float(np.mean([1.0 if x <= hhi_all else 0.0 for x in win])) if len(win) >= 20 else 0.5
            hist_hhi.append(hhi_all)
            b01_hhi = int(hhi_pct <= 0.25)

        noev_list.sort(key=lambda x: x[1], reverse=True)
        rk_noev = {pn: i + 1 for i, (pn, _) in enumerate(noev_list)}
        top1_sz = noev_list[0][1] if noev_list else 0
        day_kpl[dt] = {"b01_hhi_low_q25": b01_hhi, "top1_sz": top1_sz}

        if dt >= "2020-12-01":
            for c6, pls in stk_pls.items():
                pls.sort(key=lambda x: (-x[1], rk_noev.get(x[0], 99)))
                best_pn, best_sz, is_new_t, n2_c, n3_c = pls[0]
                stock_kpl[(dt, c6)] = {
                    "kpl_plate": best_pn,
                    "kpl_plate_sz": int(best_sz),
                    "kpl_plate_rk_noev": int(rk_noev.get(best_pn, 99)),
                    "kpl_plate_elo": round(float(elo[best_pn]), 3),
                    "kpl_own_new_term": int(is_new_t),
                    "kpl_plate_2b_cnt": int(n2_c),
                    "kpl_plate_3b_cnt": int(n3_c),
                }
        for t in day_terms:
            term_seen[t] += 1
            if t not in term_first:
                term_first[t] = dt
        prev_p = new_prev_p
    return stock_kpl, day_kpl


def attach_table2_sw2_pit(df: pd.DataFrame, max_dt: str) -> pd.DataFrame:
    """Attach strictly PIT SW2 mainline reflexivity features (ZERO fwd_* columns!)."""
    if not (SW_PIT_PQ.exists() and MAINLINE_PQ.exists()):
        df["sw2_score_t4"] = np.nan
        df["sw2_amt_share"] = np.nan
        df["sw2_zt_1d"] = np.nan
        df["sw2_20cm_2d"] = np.nan
        df["sw2_rel_2d"] = np.nan
        return df

    sw = pd.read_parquet(SW_PIT_PQ)
    sw["c6"] = sw["code"].astype(str).str[-6:].str.zfill(6)
    sw = sw[sw["sw2"].notna()].copy()
    n_col = "sw2"

    mr_cols = [c for c in pq.ParquetFile(MAINLINE_PQ).schema_arrow.names if not c.startswith("fwd_")]
    assert not any(c.startswith("fwd_") for c in mr_cols)
    use_mr = ["trade_date", "theme_layer", "theme_id", "score_track4_reflex", "amt_share", "F_zt_1d", "F_20cm_elastic_cnt_2d", "F_rel_strength_2d"]
    mr = pd.read_parquet(MAINLINE_PQ, columns=[c for c in use_mr if c in mr_cols], filters=[("trade_date", "<=", max_dt), ("theme_layer", "==", "SW2")])
    mr = mr.rename(columns={
        "trade_date": "sig_dt", "theme_id": "sw2_id",
        "score_track4_reflex": "sw2_score_t4", "amt_share": "sw2_amt_share",
        "F_zt_1d": "sw2_zt_1d", "F_20cm_elastic_cnt_2d": "sw2_20cm_2d", "F_rel_strength_2d": "sw2_rel_2d",
    }).drop(columns=["theme_layer"]).drop_duplicates(["sig_dt", "sw2_id"])

    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw["ed"] = sw["end_date"].fillna("2099-12-31").astype(str).str[:10].replace({"": "2099-12-31", "None": "2099-12-31", "nan": "2099-12-31"})
    sched = defaultdict(list)
    for r in sw[["c6", "sd", "ed", n_col]].itertuples(index=False):
        if r.sd <= max_dt:
            sched[r.c6].append((r.sd, r.ed, str(getattr(r, n_col))))
    for k in sched:
        sched[k].sort()

    df = df.copy()
    res_sw = []
    for c6, sdt in zip(df["c6"], df["sig_dt"].fillna("")):
        chosen = ""
        for sd_i, ed_i, nm_i in sched.get(c6, ()):
            if sd_i <= sdt <= ed_i:
                chosen = nm_i
        if not chosen and sched.get(c6):
            chosen = sched[c6][-1][2] if sched[c6][-1][0] <= sdt else ""
        res_sw.append(chosen)
    df["sw2_id"] = res_sw
    df = df.merge(mr, on=["sig_dt", "sw2_id"], how="left")
    return df


def load_premarket_tox_reg_overlay(cands: pd.DataFrame, max_dt: str) -> tuple[np.ndarray, np.ndarray]:
    """Check strictly premarket (< buy_date 09:25:00) tox & reg notices from cninfo & reg_tox_pq."""
    if cands.empty:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    codes = sorted(cands["c6"].unique().tolist())
    events: dict[str, tuple[list[str], list[str]]] = defaultdict(lambda: ([], []))
    ph = ",".join(["?"] * len(codes))
    cut_max = f"{max_dt} 09:25:00"

    if CNINFO_DB.exists():
        con = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
        try:
            q = (
                f"SELECT sec_code, pub_datetime_cst, title FROM notices "
                f"WHERE sec_code IN ({ph}) AND pub_datetime_cst >= '2020-09-01' AND pub_datetime_cst <= ? "
                "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市%' OR title LIKE '%风险%' OR title LIKE '%函%' OR title LIKE '%核查%')"
            )
            for sc, pub, ti in con.execute(q, (*codes, cut_max)):
                c6 = str(sc).zfill(6)
                t = str(ti or "")
                p_s = str(pub)[:19]
                if TOX_RE.search(t):
                    events[c6][0].append(p_s)
                if REG_RE.search(t) and not REG_EXC.search(t):
                    events[c6][1].append(p_s)
        finally:
            con.close()

    if REG_TOX_PQ.exists():
        rt = pd.read_parquet(REG_TOX_PQ, columns=["sec_code", "pub_datetime_cst", "title"])
        rt["c6"] = rt["sec_code"].astype(str).str[:6].str.zfill(6)
        rt = rt[rt["c6"].isin(set(codes)) & (rt["pub_datetime_cst"].astype(str) <= cut_max)]
        for r in rt.itertuples(index=False):
            t = str(r.title or "")
            p_s = str(r.pub_datetime_cst)[:19]
            if TOX_RE.search(t):
                events[r.c6][0].append(p_s)
            if REG_RE.search(t) and not REG_EXC.search(t):
                events[r.c6][1].append(p_s)

    for c6 in events:
        events[c6][0].sort()
        events[c6][1].sort()

    import bisect
    tox_hit = np.zeros(len(cands), dtype=bool)
    reg_hit = np.zeros(len(cands), dtype=bool)
    for i, (c6, bd) in enumerate(zip(cands["c6"], cands["dt"])):
        ev = events.get(c6)
        if not ev:
            continue
        hi_ts = f"{bd} 09:25:00"
        d90 = (datetime.date.fromisoformat(bd) - datetime.timedelta(days=90)).isoformat()
        d10 = (datetime.date.fromisoformat(bd) - datetime.timedelta(days=10)).isoformat()
        if ev[0]:
            tox_hit[i] = bisect.bisect_left(ev[0], hi_ts) > bisect.bisect_left(ev[0], d90)
        if ev[1]:
            reg_hit[i] = bisect.bisect_left(ev[1], hi_ts) > bisect.bisect_left(ev[1], d10)
    return tox_hit, reg_hit


def build_daily_by_code(df_panel: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Pre-index per-stock daily OHLC + exact qfq adjf + zt/dt arrays for O(1) causal trade simulation."""
    daily_by_code: dict[str, dict[str, Any]] = {}
    cols = ["dt", "open", "high", "low", "close", "adjf", "adj_open", "adj_high", "adj_c", "pre_c", "zt_px", "dt_px", "is_zt", "is_dt_exact", "is_yizi_dt"]
    sub = df_panel[cols + ["c6"]].sort_values(["c6", "dt"], kind="mergesort")
    for c6, g in sub.groupby("c6", sort=False):
        dts = g["dt"].tolist()
        daily_by_code[c6] = {
            "dates": dts,
            "d2i": {d: i for i, d in enumerate(dts)},
            "open_raw": g["open"].to_numpy(np.float64),
            "high_raw": g["high"].to_numpy(np.float64),
            "low_raw": g["low"].to_numpy(np.float64),
            "close_raw": g["close"].to_numpy(np.float64),
            "adjf": g["adjf"].to_numpy(np.float64),
            "ao": g["adj_open"].to_numpy(np.float64),
            "ah": g["adj_high"].to_numpy(np.float64),
            "ac": g["adj_c"].to_numpy(np.float64),
            "pre_c": g["pre_c"].to_numpy(np.float64),
            "zt_px": g["zt_px"].to_numpy(np.float64),
            "dt_px": g["dt_px"].to_numpy(np.float64),
            "is_zt": g["is_zt"].to_numpy(bool),
            "is_dt_exact": g["is_dt_exact"].to_numpy(bool),
            "is_yizi_dt": g["is_yizi_dt"].to_numpy(bool),
        }
    return daily_by_code


def _defer_yizi_dt(dc: dict[str, Any], start_k: int) -> int:
    n = len(dc["dates"])
    k = min(max(0, start_k), n - 1)
    while k < n - 1:
        if bool(dc["is_yizi_dt"][k]):
            k += 1
            continue
        break
    return k


def _calc_ret_and_mtm(dc: dict[str, Any], b0: int, buy_adj: float, ex_i: int, exit_px_raw: float, fee_rt: float) -> tuple[float, list[list]]:
    exit_adj = float(exit_px_raw) * float(dc["adjf"][ex_i])
    net_ret = (exit_adj / buy_adj) * (1.0 - fee_rt) - 1.0
    pairs: list[list] = []
    prev_adj = buy_adj
    for tk in range(b0, ex_i + 1):
        dt_s = dc["dates"][tk]
        if tk < ex_i:
            ac_t = float(dc["ac"][tk]) if float(dc["ac"][tk]) > 0 else prev_adj
            pairs.append([dt_s, float(ac_t / prev_adj)])
            prev_adj = ac_t
        else:
            pairs.append([dt_s, float((exit_adj * (1.0 - fee_rt)) / prev_adj)])
    return float(net_ret), pairs


def _finish_close_or_defer(dc: dict[str, Any], k: int, b0: int, buy_adj: float, fee_rt: float, reason: str) -> dict[str, Any]:
    n_days = len(dc["dates"])
    if bool(dc["is_dt_exact"][k]) and k + 1 < n_days:
        kd = _defer_yizi_dt(dc, k + 1)
        px = float(dc["open_raw"][kd]) if kd > k else float(dc["close_raw"][kd])
        hh = 925 if kd > k else 1500
        nr, pairs = _calc_ret_and_mtm(dc, b0, buy_adj, kd, px, fee_rt)
        return {"exit_date": dc["dates"][kd], "exit_hhmm": hh, "net_ret": nr, "exit_reason": f"{reason}|dt_defer", "dt_deferred": True, "mtm": pairs}
    px = float(dc["close_raw"][k])
    nr, pairs = _calc_ret_and_mtm(dc, b0, buy_adj, k, px, fee_rt)
    return {"exit_date": dc["dates"][k], "exit_hhmm": 1500, "net_ret": nr, "exit_reason": reason, "dt_deferred": False, "mtm": pairs}


def sim_daily_exit(c6: str, bd: str, dc: dict[str, Any], mode: str = "simple2", fee_rt: float = 0.0030) -> dict[str, Any]:
    """
    Strictly causal T+1 daily exit simulator with is_dt_exact deferral:
      - mode='o2t1c': hold to D2 close (defer if yizi_dt open or dt_exact close)
      - mode='simple2': D1 ZT -> ride ZT chain until first non-ZT close; else D2 close
      - mode='zt1imm': Simple2 + 1st true-yang免死 (close>open & close>=pre_c) when ZT chain >= 2 boards
      - mode='o2t2c': hold to D3 close (unless D1 ZT chain extends further)
    """
    b0 = dc["d2i"][bd]
    n_days = len(dc["dates"])
    buy_adj = float(dc["ao"][b0])
    if b0 + 1 >= n_days:
        return _finish_close_or_defer(dc, b0, b0, buy_adj, fee_rt, "eod_data")

    if mode in ("simple2", "zt1imm") and bool(dc["is_zt"][b0]):
        k = b0 + 1
        imm_used = False
        boards_now = 1
        while k < n_days and (k - b0) <= 10:
            if bool(dc["is_yizi_dt"][k]) and k + 1 < n_days:
                kd = _defer_yizi_dt(dc, k)
                px = float(dc["open_raw"][kd])
                nr, pairs = _calc_ret_and_mtm(dc, b0, buy_adj, kd, px, fee_rt)
                return {"exit_date": dc["dates"][kd], "exit_hhmm": 925, "net_ret": nr, "exit_reason": "B1_dt_defer", "dt_deferred": True, "mtm": pairs}
            if bool(dc["is_zt"][k]):
                boards_now += 1
                k += 1
                continue
            if mode == "zt1imm" and (not imm_used) and boards_now >= 2:
                ok_k, ck_k, pc_k = float(dc["open_raw"][k]), float(dc["close_raw"][k]), float(dc["pre_c"][k])
                if ck_k > ok_k and ck_k >= pc_k and not bool(dc["is_dt_exact"][k]):
                    imm_used = True
                    k += 1
                    continue
            return _finish_close_or_defer(dc, k, b0, buy_adj, fee_rt, "B1_zt_break")
        return _finish_close_or_defer(dc, min(n_days - 1, b0 + 10), b0, buy_adj, fee_rt, "B1_max")

    target_off = 2 if mode == "o2t2c" else 1
    k1 = min(b0 + target_off, n_days - 1)
    if bool(dc["is_yizi_dt"][k1]) and k1 + 1 < n_days:
        kd = _defer_yizi_dt(dc, k1)
        px = float(dc["open_raw"][kd])
        nr, pairs = _calc_ret_and_mtm(dc, b0, buy_adj, kd, px, fee_rt)
        return {"exit_date": dc["dates"][kd], "exit_hhmm": 925, "net_ret": nr, "exit_reason": "D2_yizi_dt_defer", "dt_deferred": True, "mtm": pairs}
    return _finish_close_or_defer(dc, k1, b0, buy_adj, fee_rt, f"{mode}_close")
