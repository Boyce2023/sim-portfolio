#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Track C PIT Data Loader: A-share full market (incl. delisted), KPL themes, and <=14:55 PIT community DBs."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"

AD_PARQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
DELIST_PARQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet"
ST_UNIV_JSON = DATA_DIR / "st_universe.json"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
CONCEPT_PIT_PARQ = DATA_DIR / "a_concept_business_pit.parquet"
CSI300_PARQ = SIM / "backtests_astock/rd_short_chase_20261202/track3_ml_ranker/csi300_2020_2026.parquet"
XQ_GB_DB = DATA_DIR / "xueqiu_guba_5y_pit.db"
COMM_DB = DATA_DIR / "astock_community_5y_pit.db"
BAR5M_PARQ = DATA_DIR / "all_strategies_5m_complete_pit.parquet"
QMT1M_PARQ = DATA_DIR / "qmt_daily_1m_archive.parquet"
CSRC_CSV = DATA_DIR / "csrc_industry_pit_clean.csv"
ZSXQ_DAILY_JSONL = SIM / "backtests_astock/v3_long_term_strategy/_live_cache/zsxq_daily_posts/2026-12-02.jsonl"
ZSXQ_LEDGER_JSONL = SIM / "backtests_astock/v3_long_term_strategy/_live_cache/zsxq_shadow_ledger.jsonl"
ZSXQ_LATEST_JSON = ROOT / "news-dashboard/output/zsxq_latest_cache.json"

NOISE_PLATES = {
    "其他", "ST", "ST板块", "新股与次新股", "次新股", "高送转",
    "业绩增长", "年报预增", "中报预增", "三季报预增", "复牌",
}


def classify_board(ticker: str) -> int:
    c = ticker[:6]
    if c.startswith(("688", "689", "300", "301")):
        return 2
    if c.startswith(("600", "601", "603", "605", "000", "001", "002", "003", "004", "302")):
        return 1
    return 0


def round2_arr(x: np.ndarray) -> np.ndarray:
    return np.floor(x * 100.0 + 0.5 + 1e-9) / 100.0


def load_market_and_kpl(start_date: str = "2020-06-01") -> dict[str, Any]:
    t0 = time.time()
    print("[TC Loader 1/4] Loading a_daily + a_delisted_daily...")
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    ad = pd.read_parquet(AD_PARQ, columns=cols)
    dl = pd.read_parquet(DELIST_PARQ, columns=cols)
    full = pd.concat([ad, dl], ignore_index=True)
    del ad, dl
    full["date"] = pd.to_datetime(full["date"]).dt.strftime("%Y-%m-%d")
    full["board"] = [classify_board(t) for t in full["ticker"].to_numpy()]
    full = full[full["board"] > 0].copy()
    full = full.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    full["days_listed"] = full.groupby("ticker").cumcount() + 1
    sub = full[full["date"] >= start_date].copy()
    del full

    na_q = sub["qfq_factor"].isna() | (sub["qfq_factor"] <= 0)
    if na_q.any():
        sub.loc[na_q, "qfq_factor"] = 1.0
        sub.loc[na_q, "adj_close"] = sub.loc[na_q, "close"]

    dates = np.array(sorted(sub["date"].unique()), dtype=str)
    tickers = np.array(sorted(sub["ticker"].unique()), dtype=str)
    codes = np.array([t[:6] for t in tickers], dtype=str)
    T, N = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}
    t2j = {str(t): j for j, t in enumerate(tickers)}
    c2j = {str(c): j for j, c in enumerate(codes)}
    board_arr = np.array([classify_board(t) for t in tickers], dtype=np.int8)

    ti = sub["date"].map(d2i).to_numpy(dtype=np.int32)
    tj = sub["ticker"].map(t2j).to_numpy(dtype=np.int32)

    def make_mat(col: str, dtype=np.float32, fill=np.nan) -> np.ndarray:
        m = np.full((T, N), fill, dtype=dtype)
        m[ti, tj] = sub[col].to_numpy(dtype=dtype, copy=False)
        return m

    open_raw = make_mat("open")
    high_raw = make_mat("high")
    low_raw = make_mat("low")
    close_raw = make_mat("close")
    adj_close = make_mat("adj_close")
    qfq = make_mat("qfq_factor")
    vol = make_mat("volume", fill=0.0)
    amt = make_mat("amount", fill=0.0)
    turn = make_mat("turn")
    oshare = make_mat("oshare")
    days_listed = make_mat("days_listed", dtype=np.int32, fill=0)
    del sub

    has_trade = np.isfinite(close_raw) & (close_raw > 0) & (vol > 0) & np.isfinite(open_raw) & (open_raw > 0)
    adj_open = np.where(has_trade & (qfq > 0), open_raw / qfq, np.nan).astype(np.float32)
    adj_high = np.where(has_trade & (qfq > 0), high_raw / qfq, np.nan).astype(np.float32)
    adj_low = np.where(has_trade & (qfq > 0), low_raw / qfq, np.nan).astype(np.float32)
    adj_close_ff = pd.DataFrame(adj_close).ffill().to_numpy(dtype=np.float32)
    prev_adj_c = np.vstack([np.full((1, N), np.nan, dtype=np.float32), adj_close_ff[:-1]])
    ref_prev_c = prev_adj_c * qfq

    print(f"[TC Loader 2/4] Matrix {T}x{N} built in {time.time()-t0:.1f}s. Loading PIT isST & CSI300...")
    val = pd.read_parquet(VAL_PARQ, columns=["date", "ticker", "isST", "float_mv_yi"])
    val = val[(val["date"] >= start_date) & val["ticker"].isin(t2j)].copy()
    v_ti = val["date"].map(d2i).to_numpy()
    v_tj = val["ticker"].map(t2j).to_numpy()
    ok_v = pd.notna(v_ti) & pd.notna(v_tj)
    is_st = np.full((T, N), np.nan, dtype=np.float32)
    is_st[v_ti[ok_v].astype(np.int32), v_tj[ok_v].astype(np.int32)] = val.loc[ok_v, "isST"].to_numpy(dtype=np.float32)
    is_st_bool = pd.DataFrame(is_st).ffill().fillna(0.0).to_numpy() > 0.5
    float_mv = np.full((T, N), np.nan, dtype=np.float32)
    float_mv[v_ti[ok_v].astype(np.int32), v_tj[ok_v].astype(np.int32)] = val.loc[ok_v, "float_mv_yi"].to_numpy(dtype=np.float32)
    est_fmv = close_raw * oshare / 1e8
    float_mv = np.where(np.isfinite(float_mv) & (float_mv > 0), float_mv, est_fmv).astype(np.float32)
    del val

    st_json = json.load(open(ST_UNIV_JSON, encoding="utf-8"))
    st_codes = {str(x)[-6:].zfill(6) for x in (st_json.get("codes", st_json) if isinstance(st_json, dict) else st_json)}
    st_mask_j = np.array([c in st_codes for c in codes], dtype=bool)
    post_val = dates > "2026-11-26"
    if post_val.any():
        is_st_bool[post_val, :] |= st_mask_j[None, :]

    pct_lim = np.where(board_arr == 2, 0.20, 0.10).astype(np.float32)[None, :]
    st_pct = np.where((board_arr[None, :] == 1) & (dates[:, None] < "2026-07-06"), 0.05, pct_lim)
    eff_lim = np.where(is_st_bool, st_pct, pct_lim)
    zt_px = round2_arr(ref_prev_c * (1.0 + eff_lim))
    dt_px = round2_arr(ref_prev_c * (1.0 - eff_lim))

    is_zt = has_trade & np.isfinite(zt_px) & (close_raw >= zt_px - 0.005)
    touched_zt = has_trade & np.isfinite(zt_px) & (high_raw >= zt_px - 0.005)
    is_dt = has_trade & np.isfinite(dt_px) & (close_raw <= dt_px + 0.005)
    is_locked_dt = is_dt & (high_raw <= dt_px + 0.005)
    is_one_word_zt = is_zt & has_trade & (np.abs(high_raw - low_raw) <= 0.005)

    ret1 = np.where(has_trade & (prev_adj_c > 0), adj_close / prev_adj_c - 1.0, np.nan).astype(np.float32)
    open_gap = np.where(has_trade & (prev_adj_c > 0), adj_open / prev_adj_c - 1.0, np.nan).astype(np.float32)

    non_st_tr = has_trade & (~is_st_bool) & (days_listed >= 6)
    mkt_ret_ew = np.zeros(T, dtype=np.float64)
    mkt_up_ratio = np.zeros(T, dtype=np.float64)
    mkt_zt_tot = np.zeros(T, dtype=np.int32)
    mkt_zt10 = np.zeros(T, dtype=np.int32)
    mkt_zt20 = np.zeros(T, dtype=np.int32)
    for ti_d in range(T):
        m = non_st_tr[ti_d] & np.isfinite(ret1[ti_d])
        if m.any():
            r_v = ret1[ti_d, m]
            mkt_ret_ew[ti_d] = float(np.mean(r_v))
            mkt_up_ratio[ti_d] = float(np.mean(r_v > 0))
            mkt_zt10[ti_d] = int(np.sum(is_zt[ti_d] & m & (board_arr == 1)))
            mkt_zt20[ti_d] = int(np.sum(is_zt[ti_d] & m & (board_arr == 2)))
            mkt_zt_tot[ti_d] = mkt_zt10[ti_d] + mkt_zt20[ti_d]

    ma5 = pd.DataFrame(adj_close_ff).rolling(5, min_periods=3).mean().to_numpy(dtype=np.float32)
    ma20 = pd.DataFrame(adj_close_ff).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    r5 = adj_close_ff / np.vstack([np.full((5, N), np.nan, dtype=np.float32), adj_close_ff[:-5]]) - 1.0
    r20 = adj_close_ff / np.vstack([np.full((20, N), np.nan, dtype=np.float32), adj_close_ff[:-20]]) - 1.0
    ma20_amt_raw = pd.DataFrame(np.where(has_trade, amt, np.nan)).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float32)
    ma20_amt_prev = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ma20_amt_raw[:-1]])

    csi_df = pd.read_parquet(CSI300_PARQ)
    csi_df["date"] = csi_df["date"].astype(str).str[:10]
    csi_s = csi_df.set_index("date")["csi300_close"].reindex(dates).ffill()
    csi300_c = csi_s.to_numpy(dtype=np.float64)

    print(f"[TC Loader 3/4] Loading KPL plates, PIT concepts & stock names...")
    # kpl_clean[date] = list of dicts {"plate": str, "rank": int, "n_stocks": int, "j_list": list[int]}
    kpl_clean: dict[str, list[dict[str, Any]]] = {}
    name_to_c6: dict[str, str] = {}
    c6_to_name: dict[str, str] = {}

    csrc_df = pd.read_csv(CSRC_CSV)
    for r in csrc_df.itertuples(index=False):
        c6 = str(r.sec_code).zfill(6)
        nm = re.sub(r"\s+", "", str(r.code_name or "")).strip()
        if c6 in c2j and nm:
            c6_to_name.setdefault(c6, nm)
            if len(nm) >= 3 and "ST" not in nm.upper() and "PT" not in nm.upper() and "退" not in nm:
                name_to_c6.setdefault(nm, c6)

    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            dt_s = o["date"]
            if dt_s < start_date:
                continue
            plist = []
            rk = 0
            for pl in o.get("plates", []):
                pname = str(pl.get("plate", "")).strip()
                if not pname or pname in NOISE_PLATES or "ST" in pname.upper():
                    continue
                rk += 1
                j_list = []
                for s in pl.get("stocks", []):
                    c6 = str(s[0]).strip().zfill(6)
                    nm = re.sub(r"\s+", "", str(s[1] or "")).strip() if len(s) > 1 else ""
                    if c6 in c2j:
                        j_list.append(c2j[c6])
                        if nm and c6 not in c6_to_name:
                            c6_to_name[c6] = nm
                        if len(nm) >= 3 and "ST" not in nm.upper() and "退" not in nm:
                            name_to_c6.setdefault(nm, c6)
                plist.append({"plate": pname, "rank": rk, "n_stocks": len(pl.get("stocks", [])), "j_list": j_list})
            kpl_clean[dt_s] = plist

    # Build strict PIT KPL concept membership: plate -> sorted list of (first_seen_date, j)
    cb_df = pd.read_parquet(CONCEPT_PIT_PARQ, columns=["record_type", "pit_avail_date", "code", "name", "item_name", "first_seen_date"])
    cb_kpl = cb_df[cb_df["record_type"] == "KPL_CONCEPT_FIRST_ADD_PIT"].copy()
    plate_hist_members: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for r in cb_kpl.itertuples(index=False):
        c6 = str(r.code).zfill(6)
        nm = re.sub(r"\s+", "", str(r.name or "")).strip()
        if nm and c6 in c2j:
            c6_to_name.setdefault(c6, nm)
            if len(nm) >= 3 and "ST" not in nm.upper() and "退" not in nm:
                name_to_c6.setdefault(nm, c6)
        if c6 in c2j:
            fs = str(r.first_seen_date or r.pit_avail_date)[:10]
            pn = str(r.item_name or "").strip()
            if pn:
                plate_hist_members[pn].append((fs, c2j[c6]))
    # Also union historical KPL appearances with first_seen_date from kpl_clean itself
    first_kpl_pair: dict[tuple[str, int], str] = {}
    for dt_s in sorted(kpl_clean.keys()):
        for pl in kpl_clean[dt_s]:
            pn = pl["plate"]
            for j in pl["j_list"]:
                if (pn, j) not in first_kpl_pair:
                    first_kpl_pair[(pn, j)] = dt_s
    for (pn, j), dt_s in first_kpl_pair.items():
        plate_hist_members[pn].append((dt_s, j))
    # Deduplicate keeping earliest first_seen_date per (plate, j)
    plate_pit_map: dict[str, dict[int, str]] = {}
    for pn, items in plate_hist_members.items():
        mp: dict[int, str] = {}
        for fs, j in items:
            if j not in mp or fs < mp[j]:
                mp[j] = fs
        plate_pit_map[pn] = mp
    del cb_df, cb_kpl

    print(f"[TC Loader 4/4] Loading strictly PIT (<= 14:55:00) 5Y Xueqiu & Guba matrices...")
    xq_pre1455 = np.zeros((T, N), dtype=np.int32)
    xq_intraday = np.zeros((T, N), dtype=np.int32)
    xq_full = np.zeros((T, N), dtype=np.int32)
    gb_pre1455 = np.zeros((T, N), dtype=np.int32)
    gb_intraday = np.zeros((T, N), dtype=np.int32)
    gb_full = np.zeros((T, N), dtype=np.int32)

    con_xg = sqlite3.connect(f"file:{XQ_GB_DB}?mode=ro", uri=True)
    # Xueqiu 5Y (2020-12-01 .. 2026-11-13)
    for sym, ds, c_pre, c_intra, c_all in con_xg.execute(
        """
        SELECT symbol, substr(created_time_str,1,10) as d,
               SUM(CASE WHEN substr(created_time_str,12,8) <= '14:55:00' THEN 1 ELSE 0 END),
               SUM(CASE WHEN substr(created_time_str,12,8) BETWEEN '09:30:00' AND '14:55:00' THEN 1 ELSE 0 END),
               COUNT(*)
        FROM xueqiu_posts
        WHERE created_time_str >= ? AND created_time_str <= '2026-11-13 23:59:59'
        GROUP BY symbol, d
        """,
        (start_date,),
    ):
        c6 = str(sym)[-6:].zfill(6)
        ti_d = d2i.get(ds)
        tj_s = c2j.get(c6)
        if ti_d is not None and tj_s is not None:
            xq_pre1455[ti_d, tj_s] += int(c_pre)
            xq_intraday[ti_d, tj_s] += int(c_intra)
            xq_full[ti_d, tj_s] += int(c_all)

    # Guba 5Y (2020-12-01 .. 2026-11-12)
    for sec_code, ds, c_pre, c_intra, c_all in con_xg.execute(
        """
        SELECT sec_code, substr(pub_time,1,10) as d,
               SUM(CASE WHEN substr(pub_time,12,8) <= '14:55:00' THEN 1 ELSE 0 END),
               SUM(CASE WHEN substr(pub_time,12,8) BETWEEN '09:30:00' AND '14:55:00' THEN 1 ELSE 0 END),
               COUNT(*)
        FROM guba_posts
        WHERE pub_time >= ? AND pub_time <= '2026-11-12 23:59:59'
        GROUP BY sec_code, d
        """,
        (start_date,),
    ):
        c6 = str(sec_code).zfill(6)
        ti_d = d2i.get(ds)
        tj_s = c2j.get(c6)
        if ti_d is not None and tj_s is not None:
            gb_pre1455[ti_d, tj_s] += int(c_pre)
            gb_intraday[ti_d, tj_s] += int(c_intra)
            gb_full[ti_d, tj_s] += int(c_all)
    con_xg.close()

    # Append 2026-11-14 .. 2026-12-02 Xueqiu + jiuyangongshe + taoguba from astock_community_5y_pit.db
    sorted_names = sorted(name_to_c6.keys(), key=len, reverse=True)
    name_re = re.compile("|".join(re.escape(nm) for nm in sorted_names))
    code_re = re.compile(r"(?<!\d)(?:00[0123]\d{3}|30[012]\d{3}|60[0135]\d{3}|68[89]\d{3})(?!\d)")

    def extract_j_set(sym_raw: str, title_raw: str, text_raw: str) -> set[int]:
        js: set[int] = set()
        s_clean = str(sym_raw or "").strip()
        if s_clean:
            m_c = code_re.search(s_clean)
            if m_c and m_c.group(0) in c2j:
                js.add(c2j[m_c.group(0)])
        blob = f"{title_raw or ''} {text_raw or ''}"
        for m in code_re.findall(blob):
            if m in c2j:
                js.add(c2j[m])
        for nm in name_re.findall(blob):
            c6 = name_to_c6.get(nm)
            if c6 and c6 in c2j:
                js.add(c2j[c6])
        return js

    jyg_pre14 = np.zeros((T, N), dtype=np.int32)
    jyg_full = np.zeros((T, N), dtype=np.int32)
    tgb_pre14 = np.zeros((T, N), dtype=np.int32)
    tgb_full = np.zeros((T, N), dtype=np.int32)

    con_cm = sqlite3.connect(f"file:{COMM_DB}?mode=ro", uri=True)
    for src, sym, dt_s, title, text in con_cm.execute(
        """
        SELECT source, symbol, pub_datetime_cst, title, text
        FROM community_posts
        WHERE source IN ('xueqiu', 'jiuyangongshe', 'taoguba')
          AND pub_datetime_cst >= '2026-11-14 00:00:00'
        """
    ):
        ds = str(dt_s)[:10]
        hms = str(dt_s)[11:19]
        ti_d = d2i.get(ds)
        if ti_d is None:
            continue
        js = extract_j_set(sym, title, text)
        if not js:
            continue
        if src == "xueqiu":
            is_pre = hms <= "14:55:00"
            is_intra = "09:30:00" <= hms <= "14:55:00"
            for j in js:
                xq_full[ti_d, j] += 1
                if is_pre:
                    xq_pre1455[ti_d, j] += 1
                if is_intra:
                    xq_intraday[ti_d, j] += 1
        elif src == "jiuyangongshe":
            is_pre = hms <= "14:00:00"  # hourly timestamp safety buffer before 14:55
            for j in js:
                jyg_full[ti_d, j] += 1
                if is_pre:
                    jyg_pre14[ti_d, j] += 1
        elif src == "taoguba":
            is_pre = hms <= "14:00:00"
            for j in js:
                tgb_full[ti_d, j] += 1
                if is_pre:
                    tgb_pre14[ti_d, j] += 1
    con_cm.close()

    # Compute rolling 2d-to-T14:55 and 20d baseline strictly PIT (using T-2, T-1 full + T pre1455)
    xq_prev1_full = np.vstack([np.zeros((1, N), dtype=np.int32), xq_full[:-1]])
    xq_prev2_full = np.vstack([np.zeros((2, N), dtype=np.int32), xq_full[:-2]])
    xq_2d_pit = xq_pre1455 + xq_prev1_full
    xq_3d_pit = xq_2d_pit + xq_prev2_full
    xq_ma20_prev = pd.DataFrame(xq_full.astype(np.float32)).rolling(20, min_periods=5).mean().shift(1).fillna(0.0).to_numpy()

    gb_prev1_full = np.vstack([np.zeros((1, N), dtype=np.int32), gb_full[:-1]])
    gb_2d_pit = gb_pre1455 + gb_prev1_full
    gb_ma20_prev = pd.DataFrame(gb_full.astype(np.float32)).rolling(20, min_periods=5).mean().shift(1).fillna(0.0).to_numpy()

    print(f"[TC Loader Done] All PIT matrices & community ready in {time.time()-t0:.1f}s.")
    return {
        "dates": dates, "tickers": tickers, "codes": codes, "T": T, "N": N,
        "d2i": d2i, "t2j": t2j, "c2j": c2j, "board": board_arr,
        "c6_to_name": c6_to_name, "name_to_c6": name_to_c6, "name_re": name_re, "code_re": code_re,
        "open_raw": open_raw, "high_raw": high_raw, "low_raw": low_raw, "close_raw": close_raw,
        "adj_open": adj_open, "adj_high": adj_high, "adj_low": adj_low, "adj_close": adj_close,
        "adj_close_ff": adj_close_ff, "prev_adj_c": prev_adj_c, "ref_prev_c": ref_prev_c, "qfq": qfq,
        "vol": vol, "amt": amt, "turn": turn, "float_mv": float_mv, "days_listed": days_listed,
        "has_trade": has_trade, "is_st": is_st_bool, "zt_px": zt_px, "dt_px": dt_px,
        "is_zt": is_zt, "touched_zt": touched_zt, "is_dt": is_dt, "is_locked_dt": is_locked_dt,
        "is_one_word_zt": is_one_word_zt, "ret1": ret1, "open_gap": open_gap,
        "ma5": ma5, "ma20": ma20, "r5": r5, "r20": r20, "ma20_amt_prev": ma20_amt_prev,
        "mkt_ret_ew": mkt_ret_ew, "mkt_up_ratio": mkt_up_ratio, "mkt_zt_tot": mkt_zt_tot,
        "mkt_zt10": mkt_zt10, "mkt_zt20": mkt_zt20, "csi300_c": csi300_c,
        "kpl_clean": kpl_clean, "plate_pit_map": plate_pit_map,
        "xq_pre1455": xq_pre1455, "xq_intraday": xq_intraday, "xq_full": xq_full,
        "xq_2d_pit": xq_2d_pit, "xq_3d_pit": xq_3d_pit, "xq_ma20_prev": xq_ma20_prev,
        "gb_pre1455": gb_pre1455, "gb_intraday": gb_intraday, "gb_full": gb_full,
        "gb_2d_pit": gb_2d_pit, "gb_ma20_prev": gb_ma20_prev,
        "jyg_pre14": jyg_pre14, "jyg_full": jyg_full, "tgb_pre14": tgb_pre14, "tgb_full": tgb_full,
    }
