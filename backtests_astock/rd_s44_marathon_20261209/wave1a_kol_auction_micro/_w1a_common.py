#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w1a_common.py — Strictly PIT shared data & D15 evaluator for Wave 1A."""
from __future__ import annotations
import json, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = Path(__file__).resolve().parent
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
AUC_DB = SIM / "data/auction/auction.db"
ZT_DB = SIM / "data/zt_micro_tape_5y_pit.db"
M5_PQ = SIM / "data/all_strategies_5m_complete_pit.parquet"
SW_PQ = SIM / "data/v3_deps/sw_2021_pit_clean.parquet"
CB_PQ = SIM / "data/a_concept_business_pit.parquet"

PERIODS_4 = [
    ("P1_21_24", "2021-01-04", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_26_01_09", "2026-01-01", "2026-09-30"),
    ("P4_26_1015", "2026-10-15", "2026-12-08"),
    ("P5_ALL", "2021-01-04", "2026-12-08"),
]


def load_index_maps() -> dict[str, dict[str, float]]:
    raw = json.load(open(IDX_JSON, encoding="utf-8"))
    out: dict[str, dict[str, float]] = {}
    for k in ("sh000300", "sh000002", "sz399107"):
        d = raw.get(k, {})
        out[k] = {str(dt)[:10]: float(v["close"] if isinstance(v, dict) else v) for dt, v in sorted(d.items())}
    return out


def calc_hs300_ret(sig_dates: pd.Series, exit_dates: pd.Series, hs_map: dict[str, float]) -> np.ndarray:
    s = sig_dates.map(hs_map).to_numpy(float)
    e = exit_dates.map(hs_map).to_numpy(float)
    return np.where((s > 0) & np.isfinite(s) & np.isfinite(e), e / s - 1.0, 0.0)


def eval_d15(
    df: pd.DataFrame,
    ret_col: str,
    hs_col: str,
    name: str,
    period: str,
    rank_col: str = "t1_amt_yi",
    buy_col: str = "date",
) -> dict[str, Any]:
    s = df[df[ret_col].notna()].copy()
    if s.empty:
        return {"rule": name, "period": period, "days": 0, "n": 0}
    n80 = s[ret_col].to_numpy(float) - 0.0080
    n30 = s[ret_col].to_numpy(float) - 0.0030
    hs = s[hs_col].to_numpy(float)
    tmp = pd.DataFrame({"bd": s[buy_col].values, "n80": n80, "n30": n30, "hs": hs})
    day = tmp.groupby("bd", as_index=False).agg(ew80=("n80", "mean"), ew30=("n30", "mean"), hs=("hs", "first"))
    w, l = n80[n80 > 0], n80[n80 <= 0]
    plr = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else np.nan
    ex3 = float(np.sort(n80)[:-3].mean() * 100.0) if len(n80) > 5 else np.nan
    top1 = s.sort_values([buy_col, rank_col, "code6"], ascending=[True, False, True], kind="mergesort").drop_duplicates(buy_col)
    t1_80 = top1[ret_col].to_numpy(float) - 0.0080
    t1_30 = top1[ret_col].to_numpy(float) - 0.0030
    t1_hs = top1[hs_col].to_numpy(float)
    t1_ex3 = float(np.sort(t1_80)[:-3].mean() * 100.0) if len(t1_80) > 5 else np.nan
    return {
        "rule": name, "period": period, "days": int(day["bd"].nunique()), "n": int(len(s)),
        "avg_80%": round(float(n80.mean() * 100), 2), "avg_30%": round(float(n30.mean() * 100), 2),
        "ew_80%": round(float(day["ew80"].mean() * 100), 2), "ew_30%": round(float(day["ew30"].mean() * 100), 2),
        "ex300_80%": round(float((day["ew80"] - day["hs"]).mean() * 100), 2),
        "win_80%": round(float((n80 > 0).mean() * 100), 1),
        "plr_80": round(plr, 2) if pd.notna(plr) else np.nan,
        "bl7%": round(float((n80 < -0.07).mean() * 100), 1),
        "exTop3_80%": round(ex3, 2) if pd.notna(ex3) else np.nan,
        "top1_n": int(len(top1)), "top1_80%": round(float(t1_80.mean() * 100), 2),
        "top1_30%": round(float(t1_30.mean() * 100), 2),
        "top1_ex300_80%": round(float((t1_80 - t1_hs).mean() * 100), 2),
        "top1_win_80%": round(float((t1_80 > 0).mean() * 100), 1),
        "top1_exTop3_80%": round(t1_ex3, 2) if pd.notna(t1_ex3) else np.nan,
    }


def load_sfc_panel() -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "intraday_ret", "ret_5d", "ret_20d",
        "amt_yi", "turn_pct", "float_mv_yi", "real_free_mcap_yi", "lock_top10_pct",
        "dist_ma5", "dist_ma20", "is_zt", "is_yizi", "is_dt", "streak",
        "zt_cnt_20d", "seal_ratio", "first_seal_hhmm", "reopen_cnt",
        "reg_risk_10d", "reg_letter_10d", "zdjk_active", "tox_90d",
    ]
    df = pd.read_parquet(SFC_PQ, columns=cols)
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    all_dts = sorted(df["date"].unique())
    d2i = {d: i for i, d in enumerate(all_dts)}
    df["d_idx"] = df["date"].map(d2i).astype(np.int32)

    c2 = df["code6"].str[:2]
    is20 = c2.isin(["30", "68"])
    is30 = df["code6"].str.startswith(("43", "83", "87", "92"))
    lim = np.where(is20, 0.20, np.where(is30, 0.30, 0.10))
    lim_open = np.where(is20, 0.195, np.where(is30, 0.295, 0.095))
    zt_px = np.round(df["pre_close"].astype(float) * (1.0 + lim), 2)
    dt_px = np.round(df["pre_close"].astype(float) * (1.0 - lim), 2)
    df["zt_px"] = zt_px.astype(np.float32)
    df["dt_px"] = dt_px.astype(np.float32)
    df["open_zt"] = df["open_ret"] >= lim_open
    df["open_dt"] = df["open"].astype(float) <= (dt_px + 0.005)
    df["is_yizi_dt"] = df["is_dt"].astype(bool) & df["open_dt"] & (df["high"].astype(float) <= dt_px + 0.005)
    hit_zt = (~df["is_st"].astype(bool)) & (df["listed_days"] > 5) & (df["high"].astype(float) >= zt_px - 0.011) & (
        (df["high"].astype(float) / df["pre_close"].astype(float) - 1.0) >= (lim - 0.006))
    df["is_zb"] = hit_zt & (~df["is_zt"].astype(bool))
    df["adj_open"] = (df["open"].astype(float) / df["qfq_factor"].astype(float)).astype(np.float32)
    df["real_turn_pct"] = np.where(
        df["real_free_mcap_yi"] > 0, df["amt_yi"] / df["real_free_mcap_yi"] * 100.0, df["turn_pct"]
    ).astype(np.float32)
    return df, all_dts, d2i


def attach_exits_and_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Compute vectorized next-non-limitdown sell price, D2_defer, D5_defer, dt_streak, and T-1 lags."""
    n = len(df)
    c_arr = df["code6"].to_numpy()
    d_idx = df["d_idx"].to_numpy()
    dts = df["date"].to_numpy()
    is_dt = df["is_dt"].to_numpy(bool)
    is_yz_dt = df["is_yizi_dt"].to_numpy(bool)
    is_st = df["is_st"].to_numpy(bool)
    ld = df["listed_days"].to_numpy(np.int32)
    name_arr = df["name"].astype(str).to_numpy()
    ao = df["adj_open"].to_numpy(float)
    ac = df["adj_close"].to_numpy(float)

    sell_idx = np.arange(n, dtype=np.int32)
    sell_px = ac.copy()
    dt_streak = np.zeros(n, dtype=np.int16)

    # Boundaries per stock
    chg = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts = np.concatenate([[0], chg])
    ends = np.concatenate([chg, [n]])
    for s, e in zip(starts, ends):
        # Forward dt_streak (exclude ST, listed_days<=5, name contains 退)
        cur_dt = 0
        for i in range(s, e):
            if i > s and d_idx[i] != d_idx[i - 1] + 1:
                cur_dt = 0
            valid = (not is_st[i]) and (ld[i] > 5) and ("退" not in name_arr[i])
            cur_dt = (cur_dt + 1) if (valid and is_dt[i]) else 0
            dt_streak[i] = cur_dt
        # Backward realistic limit-down deferral
        nxt_ok = e - 1
        for i in range(e - 1, s - 1, -1):
            if not is_yz_dt[i]:
                nxt_ok = i
            if (not is_dt[i]) or i == e - 1:
                sell_idx[i] = i
                sell_px[i] = ac[i]
            else:
                kd = nxt_ok if nxt_ok > i else min(e - 1, i + 1)
                sell_idx[i] = kd
                sell_px[i] = ao[kd] if (kd > i and not is_yz_dt[kd]) else ac[kd]

    df["dt_streak"] = dt_streak
    df["sell_idx"] = sell_idx
    df["sell_px"] = sell_px.astype(np.float32)

    # D2_defer (buy at i open, sell at i+1 with deferral) & D5_defer (sell at i+4)
    d2_ret = np.full(n, np.nan, dtype=np.float32)
    d5_ret = np.full(n, np.nan, dtype=np.float32)
    d2_exdt = np.array([""] * n, dtype=object)
    d5_exdt = np.array([""] * n, dtype=object)
    ok1 = (np.arange(n) + 1 < n)
    ok1[:-1] = (c_arr[:-1] == c_arr[1:])
    i1 = np.minimum(np.arange(n) + 1, n - 1)
    s1 = sell_idx[i1]
    valid1 = ok1 & (ao > 0) & np.isfinite(ao)
    d2_ret[valid1] = sell_px[i1[valid1]] / ao[valid1] - 1.0
    d2_exdt[valid1] = dts[s1[valid1]]

    ok4 = np.zeros(n, dtype=bool)
    ok4[:-4] = (c_arr[:-4] == c_arr[4:])
    i4 = np.minimum(np.arange(n) + 4, n - 1)
    s4 = sell_idx[i4]
    valid4 = ok4 & (ao > 0) & np.isfinite(ao)
    d5_ret[valid4] = sell_px[i4[valid4]] / ao[valid4] - 1.0
    d5_exdt[valid4] = dts[s4[valid4]]

    df["d2_ret"] = d2_ret
    df["d2_exdt"] = d2_exdt
    df["d5_ret"] = d5_ret
    df["d5_exdt"] = d5_exdt
    return df


def attach_t1_rolling(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly T-1 PIT rolling metrics and lagged columns."""
    g = df.groupby("code6", sort=False)
    for col in ("date", "ret", "intraday_ret", "amt_yi", "turn_pct", "real_turn_pct",
                "is_zt", "is_yizi", "is_zb", "is_dt", "streak", "dt_streak",
                "listed_days", "is_st", "zdjk_active", "tox_90d", "reg_risk_10d"):
        df[f"t1_{col}"] = g[col].shift(1)
    df["t1_date"] = df["t1_date"].fillna("").astype(str)
    # Rolling on current day then shifted 1 day -> strictly T-1..T-20!
    df["_m20_amt"] = g["amt_yi"].rolling(20, min_periods=1).max().to_numpy(np.float32)
    df["_m20_stk"] = g["streak"].rolling(20, min_periods=1).max().to_numpy(np.int16)
    df["_m5_amt"] = g["amt_yi"].rolling(5, min_periods=1).mean().to_numpy(np.float32)
    df["t1_max_amt_20d"] = g["_m20_amt"].shift(1)
    df["t1_max_streak_20d"] = g["_m20_stk"].shift(1)
    t2_mean5_amt = g["_m5_amt"].shift(2)
    df["t1_amt_ratio_5d"] = (df["t1_amt_yi"] / t2_mean5_amt.clip(lower=1e-4)).astype(np.float32)
    t2_max19_amt = g["_m20_amt"].shift(2)  # approx; exact prev19 max checked separately if needed
    df["t1_is_20d_amt_hi"] = (df["t1_amt_yi"] > t2_max19_amt).fillna(False)
    df.drop(columns=["_m20_amt", "_m20_stk", "_m5_amt"], inplace=True)
    return df


def sim_ztride93_rows(df: pd.DataFrame, mask: np.ndarray, idx_maps: dict[str, dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact ZTRide_93 gross return & exit_date for rows where mask is True."""
    n = len(df)
    ztr = np.full(n, np.nan, dtype=np.float32)
    exdt = np.array([""] * n, dtype=object)
    idxs = np.flatnonzero(mask)
    if len(idxs) == 0:
        return ztr, exdt
    c_arr = df["code6"].to_numpy()
    dts = df["date"].to_numpy()
    op = df["open"].to_numpy(float)
    hi = df["high"].to_numpy(float)
    dt_px = df["dt_px"].to_numpy(float)
    qfq = df["qfq_factor"].to_numpy(float)
    ao = df["adj_open"].to_numpy(float)
    ac = df["adj_close"].to_numpy(float)
    is_zt = df["is_zt"].to_numpy(bool)
    sell_idx = df["sell_idx"].to_numpy(np.int32)
    sell_px = df["sell_px"].to_numpy(float)
    sh_map, sz_map = idx_maps["sh000002"], idx_maps["sz399107"]

    for i in idxs:
        if ao[i] <= 0 or not np.isfinite(ao[i]) or i + 1 >= n or c_arr[i + 1] != c_arr[i]:
            continue
        if not is_zt[i]:
            s_k = sell_idx[i + 1] if c_arr[i + 1] == c_arr[i] else i
            ztr[i] = sell_px[i + 1] / ao[i] - 1.0
            exdt[i] = dts[s_k]
            continue
        imap = sh_map if str(c_arr[i]).startswith("60") else sz_map
        k = i + 1
        ex_px_adj, ex_d = sell_px[k], dts[sell_idx[k]]
        while k < n and c_arr[k] == c_arr[i] and (k - i) <= 8:
            ir = imap.get(dts[k - 1])
            pl = 99999.0
            if ir and qfq[k] > 0:
                for win, dev in ((10, 0.93), (30, 1.93)):
                    lo_m = max(0, k - win)
                    for p in range(k - 1, lo_m - 1, -1):
                        if c_arr[p] != c_arr[i]:
                            break
                        bi = imap.get(dts[p])
                        bc = ac[p] / qfq[k]
                        if bi and bc > 0:
                            pl = min(pl, bc * (1.0 + dev + (ir / bi - 1.0)))
            if op[k] >= pl and op[k] > dt_px[k] + 0.005:
                ex_px_adj, ex_d = op[k] / qfq[k], dts[k]
                break
            if hi[k] >= pl and hi[k] > dt_px[k] + 0.005:
                ex_px_adj, ex_d = max(op[k], pl) / qfq[k], dts[k]
                break
            if is_zt[k]:
                k += 1
                if k >= n or c_arr[k] != c_arr[i]:
                    k -= 1
                    ex_px_adj, ex_d = sell_px[k], dts[sell_idx[k]]
                    break
                continue
            ex_px_adj, ex_d = sell_px[k], dts[sell_idx[k]]
            break
        else:
            k_end = min(k, n - 1)
            if c_arr[k_end] != c_arr[i]:
                k_end -= 1
            ex_px_adj, ex_d = sell_px[k_end], dts[sell_idx[k_end]]
        ztr[i] = ex_px_adj / ao[i] - 1.0
        exdt[i] = ex_d
    return ztr, exdt


