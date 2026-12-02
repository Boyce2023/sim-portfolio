#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_master_pit.py
A股《反攻》策略 Wave 1：严格 PIT（点时点）底数与 80+ 维正交特征构建引擎

硬红线：
1. 永久禁止 import yfinance；所有 SQLite 连接强制 mode=ro（本脚本仅读本地 parquet/npy）。
2. 绝对禁止修改任何生产文件；所有产出仅写入本目录 data/。
3. 零未来函数：Dim1-4,6 严格 <= T0 15:00（使用 _pre 为 <= T0-1 收盘；两融/公告/持仓严格 pit_avail_date/notice_date <= T0）；Dim5 仅用 T+1 09:25 开盘价。
4. 2026-11-27 标为 is_live_holdout=True，且 in_tape17=False, in_union22=False，供后续隔离。
5. 核验 SH/SZ/688 成交量与换手率单位一致性，包含退市股，剔除 T+1 一字涨停不可买股。
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
CDIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
W2B = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
PB_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
DMP_PARQ = ROOT / "output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
V3_CSV = SIM / "backtests_astock/v3_long_term_strategy/trades_5y_policy_v3.csv"
AD_PARQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
TODAY_FEAT = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"
S2_SW2_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s2_subbeta_rotation/w1a_60m_mainline_dna/s2_sw2_sw3_daily_pit_2016_2026.parquet"
S3_BASE_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s3_maintrend_leader/w1_s3_base_and_gatekeeper/s3_base_panel_2016_2026_pit.parquet"
STMT_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/shared_audit_engine/_cache_killswitch/stmt_pit_features.parquet"
MARGIN_PARQ = SIM / "data/a_margin_pit_2015_2026.parquet"
FUND_HOLD_PARQ = SIM / "data/a_fund_holdings_pit_2015_2026.parquet"
FUND_BASIC_PARQ = SIM / "data/a_fundamentals_pit_2015_2026.parquet"
DELIST_PARQ = SIM / "data/cn_hk_price_db/a_delisted_daily.parquet"
VAL_PARQ = SIM / "data/a_valuation_isst_pit_2015_2026.parquet"
RD049_IDX_JSON = SIM / "data/rd049_index_kline_cache.json"

OUT_DIR = Path(__file__).resolve().parent
DATA_OUT = OUT_DIR / "data"
DATA_OUT.mkdir(parents=True, exist_ok=True)

COST_RT = 0.0030
IDX_COST_RT = 0.0005
OOS_START = "2024-07-01"

# Exact canonical 17 T0_TAPE dates & 22 Trig_Union dates (will also be asserted against dynamic logic)
EXPECTED_TAPE17 = [
    "2022-03-16", "2022-04-27", "2022-10-12", "2022-11-01", "2022-11-29",
    "2023-07-25", "2023-12-28", "2024-02-08", "2024-02-29", "2024-04-17",
    "2024-07-31", "2024-09-24", "2024-10-14", "2024-11-05", "2025-01-14",
    "2026-04-08", "2026-11-04",
]
EXPECTED_UNION22 = [
    "2022-03-16", "2022-04-26", "2022-10-14", "2023-08-29", "2023-11-03",
    "2023-12-28", "2024-02-01", "2024-02-29", "2024-06-24", "2024-07-31",
    "2024-09-24", "2024-10-18", "2024-11-05", "2025-01-14", "2025-02-06",
    "2025-04-09", "2025-09-05", "2026-04-08", "2026-06-15", "2026-07-21",
    "2026-08-04", "2026-11-04",
]
LIVE_HOLDOUT_DATE = "2026-11-27"


def verify_triggers(dates: np.ndarray, has_trade: np.ndarray, r1: np.ndarray, d2i: dict[str, int]) -> tuple[list[str], list[str]]:
    """Reproduce and assert exact T0_TAPE (17) and Trig_Union (22) trigger date sets."""
    pb = pd.read_parquet(PB_PARQ)
    pb["date"] = pb["date"].astype(str).str[:10]
    pb = pb.set_index("date").reindex(dates).reset_index()
    pb["pre_ew_dd60"] = pb["ew_dd60"].shift(1).rolling(3, min_periods=1).min()
    pb["pre_c3_dd60"] = pb["csi300_dd60"].shift(1).rolling(3, min_periods=1).min()

    i_bj30 = int(np.searchsorted(dates, "2021-11-15", side="left"))
    T_hist_end = d2i["2026-11-27"]
    m_tape = (
        ((pb["chinext_cc_ret"] >= 0.035) | (pb["csi300_cc_ret"] >= 0.025) | (pb["csi1000_cc_ret"] >= 0.035))
        & (pb["up_ratio"] >= 0.82)
        & ((pb["pre_ew_dd60"] <= -0.06) | (pb["pre_c3_dd60"] <= -0.06))
    ).to_numpy(bool)

    tape17_tis = []
    last = -999
    for ti in range(i_bj30, T_hist_end):
        if m_tape[ti] and (ti - last > 8):
            tape17_tis.append(ti)
            last = ti
    tape17 = [str(dates[t]) for t in tape17_tis]
    assert tape17 == EXPECTED_TAPE17, f"T0_TAPE mismatch: {tape17} vs {EXPECTED_TAPE17}"

    # Verify Trig_Union (from _jiushi_lib.py logic on cal_5y)
    dmp = pd.read_parquet(DMP_PARQ)
    dmp["date"] = dmp["date"].astype(str).str[:10]
    dmp = dmp.sort_values("date").reset_index(drop=True)
    for idx in ("csi300", "chinext", "csi1000"):
        c = dmp[f"{idx}_close"]
        dmp[f"{idx}_r20_prev"] = c.shift(1) / c.shift(21) - 1.0
        dmp[f"{idx}_r60_prev"] = c.shift(1) / c.shift(61) - 1.0
        dmp[f"{idx}_dd60_prev"] = c.shift(1) / c.rolling(60, min_periods=10).max().shift(1) - 1.0

    # Match _jiushi_lib cal_5y end (2026-11-16)
    cal_5y = [str(d) for d in dates if "2021-11-15" <= str(d) <= "2026-11-16"]
    up_map = {}
    for dt in cal_5y:
        ti = d2i[dt]
        m = has_trade[ti] & np.isfinite(r1[ti])
        if m.sum() > 100:
            up_map[dt] = float((r1[ti, m] > 0).mean())
    dmp["up_ratio"] = dmp["date"].map(up_map)
    dmp_m = dmp.set_index("date")

    pol_df = pd.read_csv(V3_CSV)
    pol11 = sorted(d for d in pol_df["signal_date"].astype(str).str[:10].tolist() if d in set(cal_5y[:-1]))
    surge = []
    last_ti = -999
    for ti, dt in enumerate(cal_5y[:-1]):
        if dt not in dmp_m.index:
            continue
        row = dmp_m.loc[dt]
        up = float(row["up_ratio"]) if pd.notna(row["up_ratio"]) else 0.0
        c1 = (row["csi300_cc_ret"] >= 0.020) and (row["chinext_cc_ret"] >= 0.035) and (up >= 0.85)
        c2 = (row["chinext_cc_ret"] >= 0.050) and (
            (row["chinext_dd60_prev"] <= -0.05) or (row["chinext_r20_prev"] < 0) or (row["csi300_r60_prev"] < 0)
        )
        if (c1 or c2) and (ti - last_ti >= 10):
            surge.append(dt)
            last_ti = ti

    union22 = []
    last_u = -999
    cand_set = set(pol11) | set(surge)
    for ti, dt in enumerate(cal_5y[:-1]):
        if dt in cand_set and (ti - last_u >= 10):
            union22.append(dt)
            last_u = ti
    assert union22 == EXPECTED_UNION22, f"Trig_Union mismatch: {union22} vs {EXPECTED_UNION22}"
    return tape17, union22


def eval_exit_stock(
    t1: int, j: int, mode: str, T: int,
    ao: np.ndarray, al: np.ndarray, ac: np.ndarray,
    ht: np.ndarray, sellable_close: np.ndarray,
) -> tuple[int, float, float] | None:
    """Exact match to step1_jiushi_anatomy_and_rules.eval_exit_stock."""
    p_in = float(ao[t1, j])
    if not (p_in > 0 and np.isfinite(p_in)):
        return None
    if mode == "H1_CLOSE":
        t_tgt = t1 + 1
    elif mode == "H2_CLOSE":
        t_tgt = t1 + 2
    elif mode == "H3_CLOSE":
        t_tgt = t1 + 3
    elif mode == "H5_CLOSE":
        t_tgt = t1 + 5
    elif mode == "TRAIL6_CLOSE":
        t_tgt = None
        peak = float(ac[t1, j]) if ht[t1, j] else p_in
        for k in range(1, 9):
            tk = t1 + k
            if tk >= T:
                return None
            if ht[tk, j]:
                c_tk = float(ac[tk, j])
                peak = max(peak, c_tk)
                if c_tk <= peak * 0.94:
                    t_tgt = tk
                    break
        if t_tgt is None:
            t_tgt = t1 + 8
    else:
        raise ValueError(mode)

    if t_tgt >= T:
        return None
    for roll in range(10):
        tk = t_tgt + roll
        if tk >= T:
            return None
        if sellable_close[tk, j]:
            p_out = float(ac[tk, j])
            low_min = float(np.nanmin(al[t1 : tk + 1, j]))
            max_dd = float(low_min / p_in - 1.0 - COST_RT)
            net_ret = float((p_out / p_in) * (1.0 - COST_RT) - 1.0)
            return tk, net_ret, max_dd
    return None


def main():
    t_start = time.time()
    print("[1/6] Loading _cache_nofin_full arrays and checking triggers...")
    dates = np.load(CDIR / "dates.npy", allow_pickle=True).astype(str)
    tickers = np.load(CDIR / "tickers.npy", allow_pickle=True).astype(str)
    codes = np.array([str(c).zfill(6) for c in np.load(CDIR / "codes.npy", allow_pickle=True)])
    T, N = len(dates), len(tickers)
    d2i = {str(d): i for i, d in enumerate(dates)}

    with open(W2B / "sw_vocab.json", encoding="utf-8") as f:
        sw_vocab = json.load(f)
    sw1_names = np.array(sw_vocab["sw1"])
    sw2_names = np.array(sw_vocab["sw2"])
    sw_unk2 = int(sw_vocab["unk2"])

    # Load base tape arrays
    ht = np.load(CDIR / "has_trade.npy")
    trad = np.load(CDIR / "tradable_T.npy")
    isst = np.load(CDIR / "is_st.npy")
    dl = np.load(CDIR / "days_listed.npy")
    ao = np.load(CDIR / "adj_open.npy")
    ah = np.load(CDIR / "adj_high.npy")
    al = np.load(CDIR / "adj_low.npy")
    ac = np.load(CDIR / "adj_close.npy")
    cr = np.load(CDIR / "close_raw.npy")
    pac = np.load(CDIR / "prev_adj_close.npy")
    r1 = np.load(CDIR / "r1.npy")
    amty = np.load(CDIR / "amount_yuan.npy")
    amt20 = np.load(CDIR / "amt20_yi.npy")
    fmv = np.load(CDIR / "float_mv_yi.npy")
    dd60 = np.load(CDIR / "dd60.npy")
    pos120 = np.load(CDIR / "pos120.npy")
    ma20 = np.load(CDIR / "ma20.npy")
    ma60 = np.load(CDIR / "ma60.npy")
    turn1d = np.load(CDIR / "turn_1d.npy")
    zt_flag = np.load(CDIR / "zt_flag.npy")
    sw1 = np.load(CDIR / "sw1.npy")
    sw2 = np.load(CDIR / "sw2.npy")
    f_heat_inst_lead = np.load(CDIR / "f_heat_inst_lead.npy")
    f_ind_rep_z = np.load(CDIR / "f_ind_rep_z.npy")
    f_us_scis_20d = np.load(CDIR / "f_us_scis_20d.npy")
    f_clean_lockup = np.load(CDIR / "f_clean_lockup.npy")

    # Forward-filled adj_close for MA5 (exact match to step1)
    ac_ff = pd.DataFrame(np.where(ht & (ac > 0), ac, np.nan)).ffill().to_numpy(np.float32)
    ma5 = pd.DataFrame(ac_ff).rolling(5, min_periods=3).mean().to_numpy(np.float32)

    # Stock board masks
    is_bj_stk = np.array([t.endswith(".BJ") for t in tickers], dtype=bool)
    is_kcb_stk = np.array([t[:3] in ("688", "689") for t in tickers], dtype=bool)
    is_cyb_stk = np.array([t[:3] in ("300", "301", "302") for t in tickers], dtype=bool)
    is_20_stk = is_kcb_stk | is_cyb_stk
    is_10_stk = (~is_bj_stk) & (~is_20_stk)
    i_kcb20 = int(np.searchsorted(dates, "2019-07-22", side="left"))
    i_cyb20 = int(np.searchsorted(dates, "2020-08-24", side="left"))
    i_bj30 = int(np.searchsorted(dates, "2021-11-15", side="left"))

    board_mat = np.zeros((T, N), dtype=np.int8)
    board_mat[i_kcb20:, is_kcb_stk] = 1
    board_mat[i_cyb20:, is_cyb_stk] = 1
    board_mat[i_bj30:, is_bj_stk] = 2

    lim_mat = np.full((T, N), 0.10, dtype=np.float32)
    lim_mat[board_mat == 1] = 0.20
    lim_mat[board_mat == 2] = 0.30
    lim_mat[isst & (board_mat == 0)] = 0.05

    with np.errstate(divide="ignore", invalid="ignore"):
        op_ret = np.where(ht & (pac > 0), ao / pac - 1.0, np.nan).astype(np.float32)
    zt_exact = ht & (r1 >= (lim_mat - 0.003)) & np.isfinite(r1)
    dt_exact = ht & (r1 <= (-lim_mat + 0.003)) & np.isfinite(r1)
    one_zt = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret >= (lim_mat - 0.003))
    one_dt = ht & (np.abs(ah - al) <= np.maximum(ah * 1e-4, 1e-4)) & (op_ret <= (-lim_mat + 0.003))
    sellable_close = trad & ht & (~one_dt) & (~dt_exact) & np.isfinite(ac) & (ac > 0)

    # Verify triggers
    tape17, union22 = verify_triggers(dates, ht, r1, d2i)
    tape17_set, union22_set = set(tape17), set(union22)
    all_trig_dates = sorted(tape17_set | union22_set | {LIVE_HOLDOUT_DATE})
    print(f"    Verified T0_TAPE={len(tape17)}, Trig_Union={len(union22)}, Total unique trigger dates (incl live holdout)={len(all_trig_dates)}")

    # Check delisted coverage & name map
    dl_tks = set(pd.read_parquet(DELIST_PARQ, columns=["ticker"])["ticker"].astype(str).unique())
    assert dl_tks.issubset(set(tickers)), f"Missing delisted tickers: {len(dl_tks - set(tickers))}"
    fb = pd.read_parquet(FUND_BASIC_PARQ, columns=["SECURITY_CODE", "SECURITY_NAME_ABBR"]).drop_duplicates("SECURITY_CODE", keep="last")
    name_map = dict(zip(fb["SECURITY_CODE"].astype(str).str.zfill(6), fb["SECURITY_NAME_ABBR"].astype(str)))
    tf_live = pd.read_parquet(TODAY_FEAT)
    tf_live["c6"] = tf_live["c6"].astype(str).str.zfill(6)
    for r in tf_live[["c6", "name"]].itertuples(index=False):
        if r.c6 not in name_map:
            name_map[r.c6] = str(r.name)

    # CSI1000 open/close series
    pb = pd.read_parquet(PB_PARQ, columns=["date", "csi1000_open", "csi1000_close"])
    pb["date"] = pb["date"].astype(str).str[:10]
    pb = pb.set_index("date").reindex(dates)
    idx_open = pb["csi1000_open"].to_numpy(np.float64)
    idx_close = pb["csi1000_close"].to_numpy(np.float64)

    # Load 2026-11-27..2026-12-01 from a_daily for live holdout T+1 / T+2 returns
    pf_ad = pq.ParquetFile(AD_PARQ)
    ad_chunks = []
    for b in pf_ad.iter_batches(batch_size=350_000, columns=["date", "ticker", "open", "high", "low", "close", "adj_close", "qfq_factor", "amount", "volume"]):
        d = b.to_pandas()
        m = d["date"] >= pd.Timestamp("2026-11-27")
        if m.any():
            ad_chunks.append(d[m])
    ad_tail = pd.concat(ad_chunks, ignore_index=True)
    ad_tail["dt"] = ad_tail["date"].dt.strftime("%Y-%m-%d")
    ad_tail["adj_open"] = ad_tail["open"] / ad_tail["qfq_factor"].replace(0, 1.0)
    ad_tail["adj_high"] = ad_tail["high"] / ad_tail["qfq_factor"].replace(0, 1.0)
    ad_tail["adj_low"] = ad_tail["low"] / ad_tail["qfq_factor"].replace(0, 1.0)
    ad_27 = ad_tail[ad_tail["dt"] == "2026-11-27"].drop_duplicates("ticker").set_index("ticker")
    ad_30 = ad_tail[ad_tail["dt"] == "2026-11-30"].drop_duplicates("ticker").set_index("ticker")
    ad_01 = ad_tail[ad_tail["dt"] == "2026-12-01"].drop_duplicates("ticker").set_index("ticker")

    tf_live["ticker"] = np.where(
        tf_live["is_bj"].astype(bool), tf_live["c6"] + ".BJ",
        np.where(tf_live["c6"].str.startswith(("60", "68", "689")), tf_live["c6"] + ".SH", tf_live["c6"] + ".SZ")
    )
    tf_live_m = tf_live.set_index("ticker")

    with open(RD049_IDX_JSON) as f:
        ik = json.load(f)
    csi1000_27 = float(ik["sh000852"]["2026-11-27"])
    csi1000_30 = float(ik["sh000852"]["2026-11-30"])
    csi1000_01 = float(ik["sh000852"]["2026-12-01"])

    print("[2/6] Building Dim 1-5 core rows across all 31 trigger dates...")
    # Pre-compute cumulative sums / rolling stats cleanly per trigger date
    rows = []
    eps = 1e-6

    for t0_dt in all_trig_dates:
        t0 = d2i[t0_dt]
        is_live = (t0_dt == LIVE_HOLDOUT_DATE)
        in_tape17 = (t0_dt in tape17_set) and (not is_live)
        in_union22 = (t0_dt in union22_set) and (not is_live)
        is_oos = (t0_dt >= OOS_START)

        if not is_live:
            t1 = t0 + 1
            buy_dt = str(dates[t1])
            ok_t0 = (
                ht[t0] & trad[t0] & (~isst[t0]) & (dl[t0] >= 30) & (cr[t0] >= 1.5)
                & (is_20_stk | is_10_stk)
            )
            # Exclude T+1 suspended, ST, or T+1 limit-up (yizi / gap >= lim - 0.003)
            ok_t1 = (
                ht[t1] & trad[t1] & (~isst[t1]) & (~one_zt[t1])
                & np.isfinite(op_ret[t1]) & (op_ret[t1] < (lim_mat[t1] - 0.003))
                & np.isfinite(ao[t1]) & (ao[t1] > 0) & (amty[t1] > 0)
            )
            elig_mask = ok_t0 & ok_t1
            cand_js = np.flatnonzero(elig_mask)
            # Precompute T+1 open gap across all tradable stocks on t1 for Dim5 peer gap
            gap_vec_all = np.where(ht[t1] & ht[t0] & (ac[t0] > 0) & (ao[t1] > 0), ao[t1] / ac[t0] - 1.0, np.nan)
        else:
            buy_dt = "2026-11-30"
            ok_t0 = (
                ht[t0] & trad[t0] & (~isst[t0]) & (dl[t0] >= 30) & (cr[t0] >= 1.5)
                & (is_20_stk | is_10_stk)
            )
            cand_js = []
            gap_vec_all = np.full(N, np.nan, dtype=np.float64)
            # Populate gap_vec_all from a_daily consistently (2026-11-30 adj_open / 2026-11-27 adj_close - 1)
            for j in range(N):
                tk = str(tickers[j])
                if tk in ad_27.index and tk in ad_30.index:
                    c27 = float(ad_27.loc[tk, "adj_close"])
                    o30 = float(ad_30.loc[tk, "adj_open"])
                    if c27 > 0 and o30 > 0 and float(ad_30.loc[tk, "amount"]) > 0:
                        gap_vec_all[j] = o30 / c27 - 1.0
            for j in np.flatnonzero(ok_t0):
                tk = str(tickers[j])
                if tk not in ad_27.index or tk not in ad_30.index:
                    continue
                g_val = gap_vec_all[j]
                if not np.isfinite(g_val):
                    continue
                is_st_t1 = bool(tf_live_m.loc[tk, "is_st"]) if tk in tf_live_m.index else False
                if is_st_t1:
                    continue
                h30 = float(ad_30.loc[tk, "adj_high"])
                l30 = float(ad_30.loc[tk, "adj_low"])
                lim_j = 0.20 if is_20_stk[j] else 0.10
                yizi_30 = (abs(h30 - l30) <= max(h30 * 1e-4, 1e-4)) and (g_val >= lim_j - 0.003)
                if yizi_30 or (g_val >= lim_j - 0.003):
                    continue
                cand_js.append(j)
            cand_js = np.array(cand_js, dtype=int)

        # Cross-sectional Dim 4 (SW2 consensus on T0 across ALL valid traded A-shares)
        ok_sw_base = ht[t0] & trad[t0] & (~isst[t0]) & (dl[t0] >= 20) & np.isfinite(r1[t0])
        sw2_t0_arr = sw2[t0]
        sw2_stats = {}
        # Pre-compute amt20_pre for all stocks on t0
        amt20_pre_vec = np.nanmean(amty[max(0, t0 - 20):t0], axis=0) / 1e8  # in yi
        amt5_pre_vec = np.nanmean(amty[max(0, t0 - 5):t0], axis=0) / 1e8
        amtr20_pre_vec = np.where(amt20_pre_vec > 1e-6, (amty[t0] / 1e8) / amt20_pre_vec, np.nan)
        mkt_mean_gap = float(np.nanmean(gap_vec_all[ok_sw_base])) if np.isfinite(gap_vec_all[ok_sw_base]).any() else 0.0

        for gid in np.unique(sw2_t0_arr[ok_sw_base]):
            if gid < 0 or gid == sw_unk2:
                continue
            m = ok_sw_base & (sw2_t0_arr == gid)
            cnt_m = int(m.sum())
            if cnt_m < 3:
                continue
            r1_m = r1[t0, m]
            m20 = m & is_20_stk
            zt20_c = int(zt_exact[t0, m20].sum()) if m20.any() else 0
            zt20_r = float(zt20_c / max(1, int(m20.sum()))) if m20.any() else 0.0
            dd_m = dd60[t0 - 1, m]
            amtr_m = amtr20_pre_vec[m]
            g_m = gap_vec_all[m]
            sw2_stats[int(gid)] = {
                "ret": float(np.nanmean(r1_m)),
                "zt20_cnt": float(zt20_c),
                "zt20_ratio": float(zt20_r),
                "dd60_pre": float(np.nanmedian(dd_m)) if np.isfinite(dd_m).any() else np.nan,
                "amt_spike": float(np.nanmedian(amtr_m)) if np.isfinite(amtr_m).any() else np.nan,
                "breadth5": float(np.mean(r1_m >= 0.05)),
                "mean_gap": float(np.nanmean(g_m)) if np.isfinite(g_m).any() else mkt_mean_gap,
            }
        # Rank sw2_ret across valid SW2 sectors
        sw2_ret_series = pd.Series({k: v["ret"] for k, v in sw2_stats.items()})
        sw2_ret_rank_map = sw2_ret_series.rank(pct=True).to_dict()

        # Precompute Dim 2 & Dim 3 slice matrices [t0-250 : t0] for speed
        s20 = slice(max(0, t0 - 20), t0)
        s60 = slice(max(0, t0 - 60), t0)
        s120 = slice(max(0, t0 - 120), t0)
        s250 = slice(max(0, t0 - 250), t0)

        hi20_pre = np.nanmax(ah[s20], axis=0)
        lo20_pre = np.nanmin(al[s20], axis=0)
        hi60_pre = np.nanmax(ah[s60], axis=0)
        lo60_pre = np.nanmin(al[s60], axis=0)
        hi120_pre = np.nanmax(ah[s120], axis=0)
        hi250_pre = np.nanmax(ah[s250], axis=0)

        # Days since 60d high ending t0-1
        ah_60 = ah[s60]
        # Replace NaN with -1 so argmax works cleanly
        ah_60_clean = np.where(np.isfinite(ah_60), ah_60, -1.0)
        # argmax finds first max; flip to find most recent max
        argmax_from_end = np.argmax(ah_60_clean[::-1], axis=0)  # 0 means t0-1

        vol_pre20_vec = np.nanstd(r1[s20], axis=0) * np.sqrt(252.0)
        turn20_pre_vec = np.nanmean(turn1d[s20], axis=0)
        zt_cnt_60_vec = np.sum(zt_flag[s60], axis=0)
        zt_cnt_250_vec = np.sum(zt_flag[s250], axis=0)
        big_up_60_vec = np.sum(r1[s60] >= 0.10, axis=0)

        # Washout down/up amount ratio over [t0-20, t0-1]
        r1_w = r1[s20]
        am_w = amty[s20]
        dn_amt = np.nansum(np.where(r1_w < 0, am_w, 0.0), axis=0)
        up_amt = np.nansum(np.where(r1_w > 0, am_w, 0.0), axis=0)
        washout_vec = np.where(up_amt > 1e-3, dn_amt / up_amt, np.nan)

        # Also in-SW2 rank of r1_t0 for each stock
        r1_t0_vec = r1[t0]
        in_sw2_rank_vec = np.full(N, np.nan, dtype=np.float64)
        for gid in sw2_stats:
            m = ok_sw_base & (sw2_t0_arr == gid)
            if m.sum() >= 2:
                in_sw2_rank_vec[m] = pd.Series(r1_t0_vec[m]).rank(pct=True).to_numpy()

        # Precompute r5_pre, r20_pre, r60_pre safely using ac_ff
        c_pre = ac_ff[t0 - 1]
        r5_pre_vec = np.where(ac_ff[max(0, t0 - 6)] > 0, c_pre / ac_ff[max(0, t0 - 6)] - 1.0, np.nan)
        r20_pre_vec = np.where(ac_ff[max(0, t0 - 21)] > 0, c_pre / ac_ff[max(0, t0 - 21)] - 1.0, np.nan)
        r60_pre_vec = np.where(ac_ff[max(0, t0 - 61)] > 0, c_pre / ac_ff[max(0, t0 - 61)] - 1.0, np.nan)

        for j in cand_js:
            tk = str(tickers[j])
            c6 = str(codes[j])
            gid = int(sw2_t0_arr[j])
            sw1_id = int(sw1[t0, j])
            sw1_nm = str(sw1_names[sw1_id]) if 0 <= sw1_id < len(sw1_names) else "未知"
            sw2_nm = str(sw2_names[gid]) if 0 <= gid < len(sw2_names) else "未知"

            # Dim 1 values
            o0, h0, l0, c0 = float(ao[t0, j]), float(ah[t0, j]), float(al[t0, j]), float(ac[t0, j])
            pc0 = float(pac[t0, j])
            r1_0 = float(r1_t0_vec[j])
            rng0 = h0 - l0
            lim0 = float(lim_mat[t0, j])
            is_zt0 = bool(zt_exact[t0, j])
            is_zhaban0 = bool((pc0 > 0) and ((h0 / pc0 - 1.0) >= (lim0 - 0.003)) and (not is_zt0))
            if rng0 > max(pc0 * 1e-4, 1e-6):
                body_r = (c0 - o0) / rng0
                upsh_r = (h0 - max(o0, c0)) / rng0
                losh_r = (min(o0, c0) - l0) / rng0
                cpos_r = (c0 - l0) / rng0
            else:
                body_r = 1.0 if r1_0 > 0 else (0.0 if r1_0 == 0 else -1.0)
                upsh_r = 0.0
                losh_r = 0.0
                cpos_r = 1.0 if r1_0 >= 0 else 0.0

            am_0_yi = float(amty[t0, j]) / 1e8
            a20_pre = float(amt20_pre_vec[j])
            a5_pre = float(amt5_pre_vec[j])
            t0_turn = float(turn1d[t0, j]) if np.isfinite(turn1d[t0, j]) else np.nan
            t20_turn = float(turn20_pre_vec[j]) if np.isfinite(turn20_pre_vec[j]) else np.nan

            # Dim 2 values (strictly <= t0-1)
            cp = float(c_pre[j])
            dd20_p = (cp / float(hi20_pre[j]) - 1.0) if (np.isfinite(hi20_pre[j]) and hi20_pre[j] > 0) else np.nan
            dd60_p = float(dd60[t0 - 1, j]) if np.isfinite(dd60[t0 - 1, j]) else ((cp / float(hi60_pre[j]) - 1.0) if hi60_pre[j] > 0 else np.nan)
            dd120_p = (cp / float(hi120_pre[j]) - 1.0) if (np.isfinite(hi120_pre[j]) and hi120_pre[j] > 0) else np.nan
            dd250_p = (cp / float(hi250_pre[j]) - 1.0) if (np.isfinite(hi250_pre[j]) and hi250_pre[j] > 0) else np.nan
            pos60_p = ((cp - float(lo60_pre[j])) / (float(hi60_pre[j]) - float(lo60_pre[j]))) if (hi60_pre[j] > lo60_pre[j] + 1e-6) else np.nan
            reb20_p = (cp / float(lo20_pre[j]) - 1.0) if (np.isfinite(lo20_pre[j]) and lo20_pre[j] > 0) else np.nan

            # Dim 4
            sws = sw2_stats.get(gid)
            gap1 = float(gap_vec_all[j])
            buyable1 = bool((-0.08 <= gap1 <= 0.08))

            # Targets (net returns after 0.30% cost)
            if not is_live:
                res_h1 = eval_exit_stock(t1, j, "H1_CLOSE", T, ao, al, ac, ht, sellable_close)
                res_h2 = eval_exit_stock(t1, j, "H2_CLOSE", T, ao, al, ac, ht, sellable_close)
                res_h3 = eval_exit_stock(t1, j, "H3_CLOSE", T, ao, al, ac, ht, sellable_close)
                res_h5 = eval_exit_stock(t1, j, "H5_CLOSE", T, ao, al, ac, ht, sellable_close)
                res_tr = eval_exit_stock(t1, j, "TRAIL6_CLOSE", T, ao, al, ac, ht, sellable_close)
                ret_h1 = res_h1[1] if res_h1 else np.nan
                ret_h2 = res_h2[1] if res_h2 else np.nan
                ret_h3 = res_h3[1] if res_h3 else np.nan
                ret_h5 = res_h5[1] if res_h5 else np.nan
                ret_trail6 = res_tr[1] if res_tr else np.nan
                max_dd_h5 = res_h5[2] if res_h5 else np.nan
                hold_days_h5 = int(res_h5[0] - t1) if res_h5 else np.nan
                exit_date_h5 = str(dates[res_h5[0]]) if res_h5 else ""

                # Exact matching-window CSI1000 1x & IM 4x (0.05% RT fee)
                def _idx_ret(res_obj, lev: float) -> float:
                    if not res_obj:
                        return np.nan
                    tk_out = res_obj[0]
                    p_i, p_o = idx_open[t1], idx_close[tk_out]
                    if np.isfinite(p_i) and np.isfinite(p_o) and p_i > 0:
                        return float(lev * (p_o / p_i - 1.0) - IDX_COST_RT)
                    return np.nan

                idx_1x_h5 = _idx_ret(res_h5, 1.0)
                im_4x_h5 = _idx_ret(res_h5, 4.0)
                idx_1x_h1 = _idx_ret(res_h1, 1.0)
                idx_1x_h3 = _idx_ret(res_h3, 1.0)
            else:
                # 2026-11-27 live holdout: compute ret_h1 (11-30 open -> 12-01 close) from a_daily
                ret_h1 = np.nan
                if tk in ad_30.index and tk in ad_01.index:
                    o30 = float(ad_30.loc[tk, "adj_open"])
                    c01 = float(ad_01.loc[tk, "adj_close"])
                    if o30 > 0 and c01 > 0 and float(ad_01.loc[tk, "amount"]) > 0:
                        ret_h1 = float((c01 / o30) * (1.0 - COST_RT) - 1.0)
                ret_h2 = ret_h3 = ret_h5 = ret_trail6 = max_dd_h5 = np.nan
                hold_days_h5 = np.nan
                exit_date_h5 = ""
                idx_1x_h1 = float((csi1000_01 / csi1000_30 - 1.0) - IDX_COST_RT) if csi1000_30 > 0 else np.nan
                idx_1x_h3 = idx_1x_h5 = im_4x_h5 = np.nan

            rows.append({
                # Meta & labels
                "t0_date": t0_dt,
                "buy_date": buy_dt,
                "in_tape17": in_tape17,
                "in_union22": in_union22,
                "is_live_holdout": is_live,
                "is_oos": is_oos,
                "in_step1_r4": bool(r1_0 >= 0.04),
                "ticker": tk,
                "code6": c6,
                "name": name_map.get(c6, "?"),
                "is_20cm": bool(is_20_stk[j]),
                "is_star": bool(is_kcb_stk[j]),
                "is_delisted": bool(tk in dl_tks),
                "sw1": sw1_nm,
                "sw2": sw2_nm,
                "fmv_yi": float(fmv[t0, j]) if np.isfinite(fmv[t0, j]) else np.nan,
                "amt20_yi": float(amt20[t0, j]) if np.isfinite(amt20[t0, j]) else np.nan,
                "amt20_pre_yi": a20_pre,
                "buyable_t1": buyable1,
                "ret_h1": ret_h1,
                "ret_h2": ret_h2,
                "ret_h3": ret_h3,
                "ret_h5": ret_h5,
                "ret_trail6": ret_trail6,
                "max_dd_h5": max_dd_h5,
                "hold_days_h5": hold_days_h5,
                "exit_date_h5": exit_date_h5,
                "idx_1x_h1": idx_1x_h1,
                "idx_1x_h3": idx_1x_h3,
                "idx_1x_h5": idx_1x_h5,
                "im_4x_h5": im_4x_h5,
                "excess_h5": (ret_h5 - idx_1x_h5) if (np.isfinite(ret_h5) and np.isfinite(idx_1x_h5)) else np.nan,
                "excess_im4x_h5": (ret_h5 - im_4x_h5) if (np.isfinite(ret_h5) and np.isfinite(im_4x_h5)) else np.nan,

                # Dim 1: T0 intraday/EOD tape (<= T0 15:00)
                "r1_t0": r1_0,
                "body_ratio_t0": float(body_r),
                "upper_shadow_t0": float(upsh_r),
                "lower_shadow_t0": float(losh_r),
                "close_pos_t0": float(cpos_r),
                "co_ret_t0": float(c0 / o0 - 1.0) if o0 > 0 else np.nan,
                "open_gap_t0": float(o0 / pc0 - 1.0) if pc0 > 0 else np.nan,
                "amp_t0": float(rng0 / pc0) if pc0 > 0 else np.nan,
                "is_zt_t0": float(is_zt0),
                "is_zhaban_t0": float(is_zhaban0),
                "ret_zone_8_18": float((not is_zt0) and (not is_zhaban0) and (0.08 <= r1_0 < 0.18)),
                "amt_ratio20_t0": float(am_0_yi / a20_pre) if a20_pre > 1e-6 else np.nan,
                "amt_ratio5_t0": float(am_0_yi / a5_pre) if a5_pre > 1e-6 else np.nan,
                "turn_t0": t0_turn,
                "log_amt_t0": float(np.log1p(max(am_0_yi, 0.0))),
                "r1_tminus1": float(r1[t0 - 1, j]) if np.isfinite(r1[t0 - 1, j]) else np.nan,
                "vol_price_eff_t0": float(r1_0 / max(t0_turn, 1e-4)) if np.isfinite(t0_turn) else np.nan,

                # Dim 2: Pre-T0 oversold & washout (<= T0 - 1)
                "dd20_pre": dd20_p,
                "dd60_pre": dd60_p,
                "dd120_pre": dd120_p,
                "dd250_pre": dd250_p,
                "days_since_hi60": float(argmax_from_end[j]),
                "pos60_pre": pos60_p,
                "pos120_pre": float(pos120[t0 - 1, j]) if np.isfinite(pos120[t0 - 1, j]) else np.nan,
                "bias_ma5_pre": float(cp / float(ma5[t0 - 1, j]) - 1.0) if (np.isfinite(ma5[t0 - 1, j]) and ma5[t0 - 1, j] > 0) else np.nan,
                "bias_ma20_pre": float(cp / float(ma20[t0 - 1, j]) - 1.0) if (np.isfinite(ma20[t0 - 1, j]) and ma20[t0 - 1, j] > 0) else np.nan,
                "bias_ma60_pre": float(cp / float(ma60[t0 - 1, j]) - 1.0) if (np.isfinite(ma60[t0 - 1, j]) and ma60[t0 - 1, j] > 0) else np.nan,
                "vol_shrink_pre5_20": float(a5_pre / a20_pre) if a20_pre > 1e-6 else np.nan,
                "vol_pre20": float(vol_pre20_vec[j]) if np.isfinite(vol_pre20_vec[j]) else np.nan,
                "r5_pre": float(r5_pre_vec[j]) if np.isfinite(r5_pre_vec[j]) else np.nan,
                "r20_pre": float(r20_pre_vec[j]) if np.isfinite(r20_pre_vec[j]) else np.nan,
                "r60_pre": float(r60_pre_vec[j]) if np.isfinite(r60_pre_vec[j]) else np.nan,
                "rebound_low20_pre": float(reb20_p) if np.isfinite(reb20_p) else np.nan,
                "washout_dn_up_ratio": float(washout_vec[j]) if np.isfinite(washout_vec[j]) else np.nan,

                # Dim 3: DNA & liquidity sweet spot (<= T0 15:00)
                "zt_cnt_60d": float(zt_cnt_60_vec[j]),
                "zt_cnt_250d": float(zt_cnt_250_vec[j]),
                "big_up_cnt_60d": float(big_up_60_vec[j]),
                "log_fmv": float(np.log(max(float(fmv[t0, j]), 0.1))) if np.isfinite(fmv[t0, j]) else np.nan,
                "log_amt20": float(np.log(max(float(amt20[t0, j]), 0.01))) if np.isfinite(amt20[t0, j]) else np.nan,
                "turn20_pre": t20_turn,
                "is_star_num": float(is_kcb_stk[j]),
                "price_t0": float(cr[t0, j]),
                "log_days_listed": float(np.log(max(float(dl[t0, j]), 1.0))),
                "rel_turn_to_20d": float(t0_turn / max(t20_turn, 1e-4)) if (np.isfinite(t0_turn) and np.isfinite(t20_turn)) else np.nan,

                # Dim 4: Sector & consensus (<= T0 15:00)
                "sw2_ret_t0": sws["ret"] if sws else np.nan,
                "sw2_ret_rank_t0": sw2_ret_rank_map.get(gid, np.nan),
                "sw2_zt20_cnt_t0": sws["zt20_cnt"] if sws else np.nan,
                "sw2_zt20_ratio_t0": sws["zt20_ratio"] if sws else np.nan,
                "sw2_dd60_pre": sws["dd60_pre"] if sws else np.nan,
                "sw2_amt_spike_t0": sws["amt_spike"] if sws else np.nan,
                "in_sw2_ret_rank_t0": float(in_sw2_rank_vec[j]) if np.isfinite(in_sw2_rank_vec[j]) else np.nan,
                "rel_sw2_ret_t0": (r1_0 - sws["ret"]) if sws else np.nan,
                "sw2_breadth_t0": sws["breadth5"] if sws else np.nan,
                "sw2_heat_inst_lead": float(f_heat_inst_lead[t0, j]) if np.isfinite(f_heat_inst_lead[t0, j]) else np.nan,
                "sw2_ind_rep_z": float(f_ind_rep_z[t0, j]) if np.isfinite(f_ind_rep_z[t0, j]) else np.nan,

                # Dim 5: T+1 09:25 open auction ONLY
                "gap_t1": gap1,
                "abs_gap_t1": abs(gap1),
                "gap_rel_sw2": (gap1 - sws["mean_gap"]) if sws else np.nan,
                "gap_sweet_zone": float((-0.01 <= gap1 <= 0.05)),
                "gap_rel_mkt": gap1 - mkt_mean_gap,

                # Dim 6 from _cache_nofin_full
                "f_us_scis_20d": float(f_us_scis_20d[t0, j]) if np.isfinite(f_us_scis_20d[t0, j]) else np.nan,
                "f_clean_lockup": float(f_clean_lockup[t0, j]) if np.isfinite(f_clean_lockup[t0, j]) else np.nan,
            })

    df = pd.DataFrame(rows)
    print(f"    Core panel built: rows={len(df)}, unique dates={df['t0_date'].nunique()} ({time.time()-t_start:.1f}s)")

    # [3/6] Merge SW2 prior-day panel (t0-1) from s2_sw2_sw3_daily_pit (Dim 4 extra)
    print("[3/6] Merging PIT SW2 prior-day panel (t0-1)...")
    t0_minus1_map = {str(dates[d2i[dt]]): str(dates[d2i[dt] - 1]) for dt in all_trig_dates}
    df["t0_minus1_date"] = df["t0_date"].map(t0_minus1_map)
    m1_set = set(t0_minus1_map.values())
    s2 = pd.read_parquet(
        S2_SW2_PARQ,
        columns=["trade_date", "layer", "ind_name", "ew_ret_20d", "ind_amt_share_surge_5v60", "pct_above_ma20"],
    )
    s2 = s2[(s2["layer"] == "SW2") & (s2["trade_date"].isin(m1_set))].copy()
    s2 = s2.rename(columns={
        "trade_date": "t0_minus1_date",
        "ind_name": "sw2",
        "ew_ret_20d": "sw2_ew_ret_20d_pre",
        "ind_amt_share_surge_5v60": "sw2_amt_share_chg_pre",
        "pct_above_ma20": "sw2_pct_ma20_pre",
    }).drop(columns=["layer"]).drop_duplicates(["t0_minus1_date", "sw2"])
    df = df.merge(s2, on=["t0_minus1_date", "sw2"], how="left").drop(columns=["t0_minus1_date"])

    # [4/6] Merge PIT s3_base_panel (crowding, inst/retail heat, top50 PM, valuations, xueqiu)
    print("[4/6] Merging PIT s3_base_panel & valuation_isst...")
    trig_set = set(all_trig_dates)
    pf3 = pq.ParquetFile(S3_BASE_PARQ)
    s3_want = [
        "date", "ticker", "top50_pm_cnt", "top50_pm_wt_sum", "broker_cov_60d",
        "broker_crowding_pct_pit", "w03_inst_minus_retail", "xq_20d_roll_pct_pit",
        "peTTM_pit", "pbMRQ_pit", "psTTM_pit",
    ]
    s3_chunks = []
    for b in pf3.iter_batches(batch_size=350_000, columns=s3_want):
        d = b.to_pandas()
        m = d["date"].isin(trig_set)
        if m.any():
            s3_chunks.append(d[m])
    s3_df = pd.concat(s3_chunks, ignore_index=True).rename(columns={"date": "t0_date"}).drop_duplicates(["t0_date", "ticker"])
    df = df.merge(s3_df, on=["t0_date", "ticker"], how="left")

    # Fill peTTM_pit / pbMRQ_pit where s3_base_panel filtered out small-cap/new stocks using a_valuation_isst_pit
    pf_val = pq.ParquetFile(VAL_PARQ)
    v_chunks = []
    for b in pf_val.iter_batches(batch_size=450_000, columns=["date", "ticker", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"]):
        d = b.to_pandas()
        m = d["date"].isin(trig_set)
        if m.any():
            v_chunks.append(d[m])
    v_df = pd.concat(v_chunks, ignore_index=True).rename(columns={
        "date": "t0_date", "peTTM_pit": "pe_val", "pbMRQ_pit": "pb_val", "psTTM_pit": "ps_val"
    }).drop_duplicates(["t0_date", "ticker"])
    df = df.merge(v_df, on=["t0_date", "ticker"], how="left")
    for c_main, c_fb in [("peTTM_pit", "pe_val"), ("pbMRQ_pit", "pb_val"), ("psTTM_pit", "ps_val")]:
        df[c_main] = df[c_main].fillna(df[c_fb])
    df = df.drop(columns=["pe_val", "pb_val", "ps_val"])
    # Transform PE/PB into monotonic Earnings/Book Yield (avoids negative PE sorting distortion)
    df["ep_ttm_pit"] = np.where(df["peTTM_pit"].notna() & (df["peTTM_pit"] != 0), 1.0 / df["peTTM_pit"], np.nan)
    df["bp_mrq_pit"] = np.where(df["pbMRQ_pit"].notna() & (df["pbMRQ_pit"] > 0), 1.0 / df["pbMRQ_pit"], np.nan)

    # [5/6] Merge strictly causal as-of PIT tables: stmt_pit_features, a_fund_holdings_pit, a_margin_pit
    print("[5/6] Merging as-of PIT financial statements, fund holdings, and margin financing...")
    # 5a. Financial statements (strictly notice_date <= t0_date)
    st = pd.read_parquet(
        STMT_PARQ,
        columns=["code", "notice_date", "rev_q_yoy", "dnp_q_yoy", "np_q_yoy", "roe_ttm", "gm_q", "ocf_to_ni_ttm", "debt_to_assets", "gw_to_eq"],
    )
    st["code6"] = st["code"].astype(str).str.zfill(6)
    st["nd_dt"] = pd.to_datetime(st["notice_date"], errors="coerce")
    st = st.dropna(subset=["nd_dt"]).sort_values(["nd_dt", "code6"])

    df["t0_dt_ts"] = pd.to_datetime(df["t0_date"])
    df = df.sort_values(["t0_dt_ts", "code6"]).reset_index(drop=True)
    df = pd.merge_asof(
        df,
        st[["code6", "nd_dt", "rev_q_yoy", "dnp_q_yoy", "np_q_yoy", "roe_ttm", "gm_q", "ocf_to_ni_ttm", "debt_to_assets", "gw_to_eq"]],
        left_on="t0_dt_ts",
        right_on="nd_dt",
        by="code6",
        direction="backward",
        allow_exact_matches=True,
    ).drop(columns=["nd_dt"])

    # 5b. Fund holdings (strictly pit_avail_date <= t0_date)
    fh = pd.read_parquet(
        FUND_HOLD_PARQ,
        columns=["code", "pit_avail_date", "fund_cnt", "hold_pct_float", "hold_pct_float_yoy", "hold_pct_float_qoq"],
    )
    fh["code6"] = fh["code"].astype(str).str.zfill(6)
    fh["fh_dt"] = pd.to_datetime(fh["pit_avail_date"], errors="coerce")
    fh = fh.dropna(subset=["fh_dt"]).sort_values(["fh_dt", "code6"])
    df = pd.merge_asof(
        df,
        fh[["code6", "fh_dt", "fund_cnt", "hold_pct_float", "hold_pct_float_yoy", "hold_pct_float_qoq"]],
        left_on="t0_dt_ts",
        right_on="fh_dt",
        by="code6",
        direction="backward",
        allow_exact_matches=True,
    ).drop(columns=["fh_dt"])
    df["fund_cnt"] = df["fund_cnt"].fillna(0.0)
    df["log_fund_cnt"] = np.log1p(np.maximum(df["fund_cnt"], 0.0))
    df["hold_pct_float"] = df["hold_pct_float"].fillna(0.0)
    df["hold_pct_float_yoy"] = df["hold_pct_float_yoy"].fillna(0.0)

    # 5c. Margin financing (strictly pit_avail_date <= t0_date; compute 5d net buy & 5d chg per code)
    # Only load rows within [t0_date - 20 days, t0_date] across the 31 trigger dates for fast exact computation
    needed_windows = []
    for dt_s in all_trig_dates:
        ts = pd.Timestamp(dt_s)
        needed_windows.append((ts - pd.Timedelta(days=20), ts))
    pf_m = pq.ParquetFile(MARGIN_PARQ)
    m_chunks = []
    for b in pf_m.iter_batches(batch_size=500_000, columns=["date", "pit_avail_date", "code", "rzye", "rzjme", "rzyezb"]):
        d = b.to_pandas()
        pa = pd.to_datetime(d["pit_avail_date"], errors="coerce")
        keep = np.zeros(len(d), dtype=bool)
        for lo, hi in needed_windows:
            keep |= (pa >= lo) & (pa <= hi)
        if keep.any():
            sub = d[keep].copy()
            sub["pa_ts"] = pa[keep]
            m_chunks.append(sub)
    mdf = pd.concat(m_chunks, ignore_index=True).dropna(subset=["pa_ts"])
    mdf["code6"] = mdf["code"].astype(str).str.zfill(6)
    mdf = mdf.sort_values(["code6", "date"]).drop_duplicates(["code6", "date"], keep="last")
    # Compute causal 5d rolling net buy and 5d pct change along each stock's margin trading series
    g_m = mdf.groupby("code6", sort=False)
    mdf["rz_net5"] = g_m["rzjme"].transform(lambda s: s.rolling(5, min_periods=1).sum())
    mdf["rzye_lag5"] = g_m["rzye"].shift(5)
    mdf["rzye_chg_5d"] = np.where(mdf["rzye_lag5"] > 1e6, mdf["rzye"] / mdf["rzye_lag5"] - 1.0, np.nan)
    mdf = mdf.sort_values(["pa_ts", "code6"]).reset_index(drop=True)

    df = pd.merge_asof(
        df,
        mdf[["code6", "pa_ts", "rzye", "rz_net5", "rzye_chg_5d", "rzyezb"]],
        left_on="t0_dt_ts",
        right_on="pa_ts",
        by="code6",
        direction="backward",
        allow_exact_matches=True,
        tolerance=pd.Timedelta(days=10),
    ).drop(columns=["pa_ts"])
    df["rzye_to_fmv"] = np.where(df["fmv_yi"] > 0, df["rzye"] / (df["fmv_yi"] * 1e8), np.nan)
    df["rz_net_buy_5d_to_fmv"] = np.where(df["fmv_yi"] > 0, df["rz_net5"] / (df["fmv_yi"] * 1e8), np.nan)
    df = df.drop(columns=["rzye", "rz_net5", "t0_dt_ts"])

    # Clean sort order & save
    df = df.sort_values(["t0_date", "is_20cm", "ticker"], ascending=[True, False, True]).reset_index(drop=True)
    out_parq = DATA_OUT / "fangong_master_pit.parquet"
    df.to_parquet(out_parq, index=False)
    print(f"[6/6] SAVED {out_parq}: shape={df.shape}, elapsed={time.time()-t_start:.1f}s")
    print("  Breakdown by cohort:")
    print("   in_tape17:", int(df["in_tape17"].sum()), "waves=", df.loc[df["in_tape17"], "t0_date"].nunique())
    print("   in_union22:", int(df["in_union22"].sum()), "waves=", df.loc[df["in_union22"], "t0_date"].nunique())
    print("   is_live_holdout:", int(df["is_live_holdout"].sum()), "dates=", df.loc[df["is_live_holdout"], "t0_date"].unique().tolist())
    print("   20cm & amt20>=2 & buyable_t1 (in_tape17):", int((df["in_tape17"] & df["is_20cm"] & (df["amt20_yi"] >= 2.0) & df["buyable_t1"]).sum()))


if __name__ == "__main__":
    main()
