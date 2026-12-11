#!/opt/homebrew/bin/python3.13
import os
import sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import bisect
from collections import defaultdict
import gc
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
DATA_DIR = ROOT / "sim-portfolio/data"
FS_DIR = DATA_DIR / "feature_store"
SCRIPTS_DIR = ROOT / "sim-portfolio/scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from update_mainline_reflexivity_table2 import KPL_TO_SUB, _build_sw2014_crosswalk  # noqa: E402

STOCK_PQ = FS_DIR / "stock_flow_chip_pit.parquet"
TABLE2_PQ = FS_DIR / "mainline_reflexivity_pit.parquet"
BREADTH_PQ = FS_DIR / "mkt_breadth_daily_pit.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
FUND_PQ = DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
NOTICES_DB = DATA_DIR / "cninfo_notices_5y_pit.db"

TOX_STRICT_RE = re.compile(r"(?:减持.*(?:计划|预披露|公告)|(?:计划|预披露).*减持|立案调查|收到立案|退市风险|违法违规|股票交易风险提示)")
FORBIDDEN_COLS = ("pe_", "pb_", "ps_", "pcf_", "roe", "roa", "eps", "revenue", "profit", "fund_cnt_qoq", "fwd_")


def _to_days(vals: Any) -> np.ndarray:
    s = pd.to_datetime(pd.Series(vals).astype(str).str[:10], errors="coerce")
    ns = s.to_numpy(dtype="datetime64[ns]").view("int64")
    return np.where(s.isna().to_numpy(), -999999, ns // 86_400_000_000_000).astype(np.int32)


def _attach_tox_t1_0925(df: pd.DataFrame, cal: np.ndarray, cutoff: str) -> np.ndarray:
    """Strictly causal < T+1 09:25 CNINFO toxic notices (?mode=ro)."""
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    c6s = df["code6"].to_numpy()
    req_c6 = set(c6s.tolist())
    con = sqlite3.connect(f"file:{NOTICES_DB}?mode=ro&uri=True", uri=True)
    tx = pd.read_sql_query(
        "SELECT sec_code, title, pub_datetime_cst FROM notices WHERE trade_date_avail <= ? "
        "AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')",
        con, params=(cutoff,),
    )
    con.close()
    tx["c6"] = tx["sec_code"].astype(str).str[:6].str.zfill(6)
    tx = tx[tx["c6"].isin(req_c6) & tx["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
    tx["pub_dt"] = tx["pub_datetime_cst"].astype(str).str[:10]
    tx["pub_hm"] = tx["pub_datetime_cst"].astype(str).str[11:16]
    tx["eff"] = np.where(tx["pub_hm"] <= "09:25", tx["pub_dt"], pd.to_datetime(tx["pub_dt"]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))
    tx["eff_d"] = _to_days(tx["eff"])
    tx_by_c = {c: np.sort(g["eff_d"].to_numpy(np.int32)) for c, g in tx.groupby("c6", sort=False)}
    del tx

    T = len(cal)
    ent_ti = sig_ti + 1
    next_td = (pd.Timestamp(cutoff) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    t1_dates = np.where(ent_ti < T, cal[np.minimum(ent_ti, T - 1)], next_td)
    t1_ord = _to_days(t1_dates)
    tox = np.zeros(len(df), dtype=np.int8)
    for cs, r_idx in pd.Series(np.arange(len(df), dtype=np.int32)).groupby(pd.Series(c6s), sort=False):
        ev = tx_by_c.get(str(cs))
        if ev is not None:
            idx_a = r_idx.to_numpy(np.int32)
            tq = t1_ord[idx_a]
            tox[idx_a] = (np.searchsorted(ev, tq, side="right") > np.searchsorted(ev, tq - 90, side="right")).astype(np.int8)
    return tox


def _attach_pit_fund_yoy(df: pd.DataFrame, cal: np.ndarray, cutoff: str) -> tuple[np.ndarray, np.ndarray]:
    """Attach strictly PIT fund_full_cnt (06/12 semi-annual) and same-quarter fund_yoy_log."""
    fh = pd.read_parquet(FUND_PQ, columns=["code", "report_date", "pit_avail_date", "fund_cnt", "prev_yoy_fund_cnt"])
    fh["av"] = fh["pit_avail_date"].astype(str).str[:10]
    fh["rd"] = fh["report_date"].astype(str).str[:10]
    fh["c6"] = fh["code"].astype(str).str[:6].str.zfill(6)
    req = set(df["code6"].unique())
    fh = fh[(fh["av"] <= cutoff) & fh["c6"].isin(req)].sort_values(["c6", "av", "rd"], kind="mergesort")

    fh_map: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    full_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c6, g in fh.groupby("c6", sort=False):
        fh_map[str(c6)] = (
            _to_days(g["av"]),
            np.nan_to_num(g["fund_cnt"].to_numpy(np.float32), nan=0.0),
            np.nan_to_num(g["prev_yoy_fund_cnt"].to_numpy(np.float32), nan=0.0),
        )
        gs = g[g["rd"].str[5:7].isin(["06", "12"])]
        if not gs.empty:
            full_map[str(c6)] = (_to_days(gs["av"]), np.nan_to_num(gs["fund_cnt"].to_numpy(np.float32), nan=0.0))
    del fh

    sd_ord = _to_days(df["date"])
    f_yoy = np.zeros(len(df), dtype=np.float32)
    f_full = np.zeros(len(df), dtype=np.float32)
    for cs, r_idx in pd.Series(np.arange(len(df), dtype=np.int32)).groupby(df["code6"], sort=False):
        idx_a = r_idx.to_numpy(np.int32)
        sd = sd_ord[idx_a]
        rec = fh_map.get(str(cs))
        if rec is not None:
            av, fc, py = rec
            k = np.searchsorted(av, sd, side="right") - 1
            ok = k >= 0
            if ok.any():
                f_yoy[idx_a[ok]] = np.log1p(np.maximum(fc[k[ok]], 0.0)) - np.log1p(np.maximum(py[k[ok]], 0.0))
        rec_s = full_map.get(str(cs))
        if rec_s is not None:
            av_s, fs = rec_s
            ks = np.searchsorted(av_s, sd, side="right") - 1
            oks = ks >= 0
            if oks.any():
                f_full[idx_a[oks]] = fs[ks[oks]]
    return f_yoy, f_full


def _attach_pit_sw2_and_table2(df: pd.DataFrame, cutoff: str) -> pd.DataFrame:
    """Strictly PIT SW2 mapping via sw_2021_pit_clean + Table 2 SW2 & KPL SUB_THEME ranks (ZERO fwd_*)."""
    sw = pd.read_parquet(SW_PIT_PQ)
    sw = sw[sw["start_date"].astype(str).str[:10] <= cutoff].copy()
    xwalk = _build_sw2014_crosswalk(sw)
    sw["sw2_res"] = sw["sw2"].fillna(sw["industry_code"].map(xwalk))
    sw = sw[sw["sw2_res"].notna()].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["sd"] = sw["start_date"].astype(str).str[:10]
    sw = sw.sort_values(["c6", "sd", "sw2_res"], kind="mergesort")
    sw_map = {c6: (g["sd"].tolist(), g["sw2_res"].tolist()) for c6, g in sw.groupby("c6", sort=False)}
    del sw

    c6_arr = df["code6"].to_numpy()
    ds_arr = df["date"].to_numpy()
    sw2_col = np.full(len(df), "未知", dtype=object)
    for i in range(len(df)):
        rec = sw_map.get(c6_arr[i])
        if rec is not None:
            p = bisect.bisect_right(rec[0], ds_arr[i]) - 1
            if p >= 0:
                sw2_col[i] = rec[1][p]
    df["sw2"] = sw2_col

    t2_cols = [
        "trade_date", "theme_layer", "theme_id", "theme_name",
        "score_track4_reflex", "score_track2_money", "F_rel_strength_1d", "F_zt_1d", "F_big_core_net",
    ]
    assert not any("fwd_" in c for c in t2_cols), "FORBIDDEN fwd_* column!"
    mr = pd.read_parquet(TABLE2_PQ, columns=t2_cols, filters=[("trade_date", "<=", cutoff)])
    mr["date"] = mr["trade_date"].astype(str).str[:10]

    mr_sw2 = mr[mr["theme_layer"] == "SW2"].drop_duplicates(["date", "theme_name"]).copy()
    mr_sw2["sw2_rk_t4"] = mr_sw2.groupby("date")["score_track4_reflex"].rank(ascending=False, method="min").astype(np.float32)
    mr_sw2["sw2_rk_t2"] = mr_sw2.groupby("date")["score_track2_money"].rank(ascending=False, method="min").astype(np.float32)
    mr_sw2 = mr_sw2.rename(columns={
        "theme_name": "sw2", "score_track4_reflex": "sw2_t4", "score_track2_money": "sw2_t2",
        "F_rel_strength_1d": "sw2_rel1d", "F_zt_1d": "sw2_zt1d", "F_big_core_net": "sw2_big_net",
    })[["date", "sw2", "sw2_rk_t4", "sw2_rk_t2", "sw2_t4", "sw2_t2", "sw2_rel1d", "sw2_zt1d", "sw2_big_net"]]

    df = df.merge(mr_sw2, on=["date", "sw2"], how="left", sort=False)

    # Strictly PIT KPL SUB_THEME matching (causal <= S window)
    mr_sub = mr[mr["theme_layer"] == "SUB_THEME"].drop_duplicates(["date", "theme_id"]).copy()
    mr_sub["sub_rk_t4"] = mr_sub.groupby("date")["score_track4_reflex"].rank(ascending=False, method="min").astype(np.float32)
    mr_sub["sub_rk_t2"] = mr_sub.groupby("date")["score_track2_money"].rank(ascending=False, method="min").astype(np.float32)
    sub_lookup: dict[tuple[str, str], tuple[float, float, float, float]] = {}
    for r in mr_sub.itertuples(index=False):
        sub_lookup[(r.date, r.theme_id)] = (float(r.sub_rk_t4), float(r.sub_rk_t2), float(r.score_track4_reflex), float(r.score_track2_money))
    del mr, mr_sw2, mr_sub

    kpl_by_c: dict[str, list[tuple[int, set[str]]]] = defaultdict(list)
    kpl_all_by_c: dict[str, list[int]] = defaultdict(list)
    req_c6 = set(df["code6"].unique())
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            dt_s = str(d.get("date", ""))[:10]
            if dt_s < "2020-06-01" or dt_s > cutoff:
                continue
            d_ord = pd.Timestamp(dt_s).toordinal()
            for p in d.get("plates", []):
                pn = str(p.get("plate", "")).strip()
                if pn == "其他":
                    continue
                tids = KPL_TO_SUB.get(pn, [])
                for st in p.get("stocks", []):
                    c6 = str(st[0]).zfill(6)
                    if c6 not in req_c6:
                        continue
                    kpl_all_by_c[c6].append(d_ord)
                    sub_s = set(tids)
                    if len(st) > 2 and st[2]:
                        sub_s.update(KPL_TO_SUB.get(str(st[2]).strip(), []))
                    if sub_s:
                        kpl_by_c[c6].append((d_ord, sub_s))

    kpl_ords = {c: np.array(sorted(set(v)), dtype=np.int32) for c, v in kpl_all_by_c.items()}
    kpl_sub_sorted = {c: sorted(v, key=lambda x: x[0]) for c, v in kpl_by_c.items()}
    d_ords = {d: pd.Timestamp(d).toordinal() for d in df["date"].unique()}
    df_ord = np.array([d_ords[d] for d in ds_arr], dtype=np.int32)

    kpl_hit_20 = np.zeros(len(df), dtype=np.int8)
    kpl_hit_180 = np.zeros(len(df), dtype=np.int8)
    kpl_sub_rk_t4 = np.full(len(df), 99.0, dtype=np.float32)
    kpl_sub_rk_t2 = np.full(len(df), 99.0, dtype=np.float32)
    kpl_sub_t4 = np.full(len(df), np.nan, dtype=np.float32)

    for cs, r_idx in pd.Series(np.arange(len(df), dtype=np.int32)).groupby(df["code6"], sort=False):
        idx_a = r_idx.to_numpy(np.int32)
        ko = kpl_ords.get(str(cs))
        if ko is not None:
            o = df_ord[idx_a]
            r_p = np.searchsorted(ko, o, side="right")
            kpl_hit_20[idx_a] = (r_p > np.searchsorted(ko, o - 20, side="left")).astype(np.int8)
            kpl_hit_180[idx_a] = (r_p > np.searchsorted(ko, o - 180, side="left")).astype(np.int8)
        ks_list = kpl_sub_sorted.get(str(cs))
        if ks_list:
            ks_ords = [x[0] for x in ks_list]
            for ri in idx_a:
                o_i = int(df_ord[ri])
                p_r = bisect.bisect_right(ks_ords, o_i)
                p_l = bisect.bisect_left(ks_ords, o_i - 180)
                if p_r > p_l:
                    act_subs: set[str] = set()
                    for _, ss in ks_list[p_l:p_r]:
                        act_subs.update(ss)
                    ds_i = ds_arr[ri]
                    best_rk4, best_rk2, best_t4 = 99.0, 99.0, np.nan
                    for sid in act_subs:
                        val = sub_lookup.get((ds_i, sid))
                        if val is not None:
                            best_rk4 = min(best_rk4, val[0])
                            best_rk2 = min(best_rk2, val[1])
                            best_t4 = val[2] if np.isnan(best_t4) else max(best_t4, val[2])
                    kpl_sub_rk_t4[ri] = best_rk4
                    kpl_sub_rk_t2[ri] = best_rk2
                    kpl_sub_t4[ri] = best_t4

    df["kpl_hit_20d"] = kpl_hit_20
    df["kpl_hit_180d"] = kpl_hit_180
    df["kpl_sub_rk_t4"] = kpl_sub_rk_t4
    df["kpl_sub_rk_t2"] = kpl_sub_rk_t2
    df["kpl_sub_t4"] = kpl_sub_t4
    return df


def build_clean_20cm_mother_pool(px: dict[str, Any], cutoff: str = "2026-12-10") -> pd.DataFrame:
    """Build unbiased clean 20cm non-board mother pool (<= cutoff) with strict PIT features."""
    sf_cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close",
        "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "amt_yi", "float_mv_yi",
        "real_free_mcap_yi", "ret_5d", "ret_20d", "dd_from_20d_high", "dist_ma5", "dist_ma20",
        "dist_ma60", "amt_20d_mean", "is_zt", "is_yizi", "is_dt", "zt_cnt_20d", "margin_elig",
        "reg_risk_10d", "zdjk_active", "tox_90d", "fund_cnt_strict_pit", "top50_pm_cnt",
        "fund_hold_pct_float",
    ]
    assert not any(any(k in c.lower() for k in FORBIDDEN_COLS) for c in sf_cols)
    sf = pd.read_parquet(STOCK_PQ, columns=sf_cols, filters=[("date", "<=", cutoff)])
    sf["date"] = sf["date"].astype(str).str[:10]
    sf["code6"] = sf["code6"].astype(str).str.zfill(6)

    # All non-ST non-BJ A-shares for cross-sectional daily ranks
    sf = sf[(sf["mkt"].isin(["SH10", "SZ10", "20cm"])) & (~sf["is_st"].fillna(True))].copy()
    sf["amt_pct_rk"] = sf.groupby("date")["amt_yi"].rank(pct=True).astype(np.float32)
    sf["fc_strict_pct_rk"] = sf.groupby("date")["fund_cnt_strict_pit"].rank(pct=True).astype(np.float32)
    sf["fhp_pct_rk"] = sf.groupby("date")["fund_hold_pct_float"].rank(pct=True).astype(np.float32)

    # Restrict to 20cm, compute avm20 & prev_avm20 BEFORE filtering is_zt == 0!
    sf20 = sf[sf["mkt"] == "20cm"].copy()
    del sf
    gc.collect()

    sf20["amt_pct_rk_20"] = sf20.groupby("date")["amt_yi"].rank(pct=True).astype(np.float32)
    sf20["fc_strict_pct_rk_20"] = sf20.groupby("date")["fund_cnt_strict_pit"].rank(pct=True).astype(np.float32)
    sf20 = sf20.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    sf20["avm20"] = (sf20["amt_yi"] / np.maximum(sf20["amt_20d_mean"].fillna(sf20["amt_yi"]), 0.05)).astype(np.float32)
    sf20["prev_avm20"] = sf20.groupby("code6", sort=False)["avm20"].shift(1).astype(np.float32)
    sf20["first_vol_surge"] = ((sf20["prev_avm20"] < 1.5) & (sf20["avm20"] >= 1.8)).fillna(False).astype(np.int8)

    # Apply clean non-board mother pool hygiene filters
    clean_m = (
        (~sf20["is_st"].fillna(True))
        & (sf20["listed_days"].fillna(0) >= 60)
        & (~sf20["is_zt"].fillna(True))
        & (sf20["reg_risk_10d"].fillna(1) == 0)
        & (~sf20["zdjk_active"].fillna(True))
        & (~sf20["tox_90d"].fillna(True))
    )
    df = sf20.loc[clean_m].sort_values(["date", "code6"], kind="mergesort").reset_index(drop=True)
    del sf20
    gc.collect()

    # Map indices to px
    d2i, c2j = px["d2i"], px["c2m"]
    cal, T = px["dates"], int(px["T"])
    sig_ti = df["date"].map(d2i).fillna(-1).to_numpy(np.int32)
    jj = df["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
    ok_px = (sig_ti >= 0) & (jj >= 0)
    df = df.loc[ok_px].reset_index(drop=True)
    df["sig_ti"] = sig_ti[ok_px]
    df["j"] = jj[ok_px]

    # Strict < S+1 09:25 CNINFO toxic notice gate
    df["tox_90d_t1_0925"] = _attach_tox_t1_0925(df, cal, cutoff)
    df = df[df["tox_90d_t1_0925"] == 0].reset_index(drop=True)

    # Buy-day T0 = S+1 execution open columns (ZERO T0 close/intraday lookahead!)
    sig_ti = df["sig_ti"].to_numpy(np.int32)
    jj = df["j"].to_numpy(np.int32)
    ent_ti = sig_ti + 1
    in_b = ent_ti < T
    et_s = np.minimum(ent_ti, T - 1)
    ao_e = px["ao"][et_s, jj].astype(np.float64)
    pac_e = px["pac"][et_s, jj].astype(np.float64)
    df["buyable_t1o"] = (in_b & px["ht"][et_s, jj] & px["buyable_open"][et_s, jj] & np.isfinite(ao_e) & (ao_e > 0)).astype(np.int8)
    df["t1_open_gap_pct"] = np.where(
        in_b & np.isfinite(ao_e) & (ao_e > 0) & np.isfinite(pac_e) & (pac_e > 0),
        np.round((ao_e / pac_e - 1.0) * 100.0, 2), np.nan,
    ).astype(np.float32)

    # Strictly PIT fund_yoy_log & fund_full_cnt
    f_yoy, f_full = _attach_pit_fund_yoy(df, cal, cutoff)
    df["fund_yoy_log"] = f_yoy
    df["fund_full_cnt"] = f_full

    # Strictly PIT SW2 + Table 2 + KPL SUB_THEME
    df = _attach_pit_sw2_and_table2(df, cutoff)

    # Strictly PIT Breadth on signal date S (verified adv_pct on S == t1_adv_pct on S+1!)
    mb = pd.read_parquet(BREADTH_PQ, columns=["date", "adv_pct", "zt_cnt", "dt_cnt", "mkt_amt_yi", "mkt_amt_ratio_20d", "med_ret"])
    mb["date"] = mb["date"].astype(str).str[:10]
    mb = mb[mb["date"] <= cutoff].drop_duplicates("date")
    df = df.merge(mb, on="date", how="left", sort=False)

    bad = [c for c in df.columns if any(k in c.lower() for k in FORBIDDEN_COLS)]
    assert not bad, f"FORBIDDEN COLS FOUND: {bad}"
    return df
