#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step1_build_panel_and_regimes.py
Build survivorship-bias-free 2015-2026 A-share + Delisted + BSE(30cm) daily 2D panel,
PIT tradable/ST/limit-up masks, forward returns (H=10,20,40,60), industry/KPL maps,
and zero-lookahead Beta Uptrend regime labels.
Read-only on all upstream datasets; zero yfinance (D12).
"""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import sys, json, time
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
DATA = f"{ROOT}/sim-portfolio/data"
OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500"
CACHE = f"{OUT}/_cache"
os.makedirs(CACHE, exist_ok=True)

WARMUP_START = "2013-06-01"
EVAL_START = "2015-01-01"
EVAL_END = "2026-11-26"
BSE_LAUNCH = "2021-11-15"
CHINEXT_20CM_DATE = "2020-08-24"
ST_10CM_DATE = "2026-07-06"

CLASSIC16 = [
    ("300308.SZ", "中际旭创", "Wave1_光模块"),
    ("300502.SZ", "新易盛", "Wave1_光模块"),
    ("300750.SZ", "宁德时代", "Wave1_新能源"),
    ("601012.SH", "隆基绿能", "Wave1_光伏"),
    ("300394.SZ", "天孚通信", "Wave2_光器件"),
    ("300570.SZ", "太辰光", "Wave2_MPO连接器"),
    ("688183.SH", "生益电子", "Wave2_AI_PCB"),
    ("002463.SZ", "沪电股份", "Wave2_AI_PCB"),
    ("002938.SZ", "鹏鼎控股", "Wave2_PCB"),
    ("002428.SZ", "云南锗业", "Wave3_上游锗材料"),
    ("603678.SH", "火炬电子", "Wave3_MLCC"),
    ("300408.SZ", "三环集团", "Wave3_MLCC"),
    ("688146.SH", "中船特气", "Wave3_半导体特气"),
    ("603186.SH", "华正新材", "Wave3_高频CCL"),
    ("603629.SH", "利通电子", "Wave3_算力租赁"),
    ("002929.SZ", "润建股份", "Wave3_算力租赁"),
]


def load_and_clean_prices():
    t0 = time.time()
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close",
            "volume", "amount", "oshare", "turn", "qfq_factor"]
    a = pd.read_parquet(f"{DATA}/cn_hk_price_db/a_daily.parquet", columns=cols)
    ad = pd.read_parquet(f"{DATA}/cn_hk_price_db/a_delisted_daily.parquet", columns=cols)
    bj = pd.read_parquet(f"{DATA}/cn_hk_price_db/bj_daily.parquet", columns=cols)

    a["source_db"] = 0  # active A-share
    ad["source_db"] = 1  # delisted A-share
    bj["source_db"] = 2  # BSE 30cm

    # True IPO date / cumulative trading days from full un-truncated history
    a_days = a.groupby("ticker")["date"].rank(method="first").astype(np.int32)
    a["days_listed"] = a_days
    ad_days = ad.groupby("ticker")["date"].rank(method="first").astype(np.int32)
    ad["days_listed"] = ad_days
    # Note: for delisted stocks whose history starts at 2015-01-05, check if they existed in 2015-01-05
    # If their first date in ad is <= 2015-01-15, add +250 offset so old listed stocks aren't filtered as <60d IPOs!
    ad_first = ad.groupby("ticker")["date"].transform("min")
    ad.loc[ad_first <= pd.Timestamp("2015-01-15"), "days_listed"] += 250

    bj_post = bj[bj["date"] >= pd.Timestamp(BSE_LAUNCH)]
    bj_first_post = bj_post.groupby("ticker")["date"].transform("min")
    bj_days = bj.groupby("ticker")["date"].rank(method="first").astype(np.int32)
    bj["days_listed"] = bj_days
    # For BSE tickers that traded on NEEQ before 2021-11-15, give +60 once >= BSE_LAUNCH + 60 or keep NEEQ days

    # Slice to warmup window
    w_ts = pd.Timestamp(WARMUP_START)
    a = a[a["date"] >= w_ts].copy()
    ad = ad[ad["date"] >= w_ts].copy()
    bj = bj[bj["date"] >= pd.Timestamp("2020-07-27")].copy()

    # Fix missing qfq_factor in a (e.g. 689009.SH)
    a["qfq_factor"] = a["qfq_factor"].fillna(1.0)
    a["adj_close"] = a["close"] / a["qfq_factor"]

    # Fix unadjusted stock splits in a_delisted_daily (where qfq_factor == 1.0 everywhere)
    ad = ad.sort_values(["ticker", "date"]).reset_index(drop=True)
    ad["oshare_ff"] = ad.groupby("ticker")["oshare"].ffill()
    prev_c = ad.groupby("ticker")["close"].shift(1)
    prev_os = ad.groupby("ticker")["oshare_ff"].shift(1)
    os_ratio = ad["oshare_ff"] / prev_os
    px_ratio = ad["close"] / prev_c
    mcap_ratio = px_ratio * os_ratio
    split_share = (os_ratio > 1.15) & (px_ratio < 0.88) & (mcap_ratio > 0.75) & (mcap_ratio < 1.30)
    split_susp = (ad["volume"].fillna(0) == 0) & (px_ratio < 0.85) & (~split_share)
    step_fac = np.ones(len(ad), dtype=np.float64)
    step_fac[split_share.values] = os_ratio[split_share].values
    step_fac[split_susp.values] = (1.0 / px_ratio[split_susp]).values
    ad["_step_fac"] = step_fac
    # Reverse cumprod strictly on rows BEFORE the split date
    ad["_rev_cum"] = ad.iloc[::-1].groupby("ticker")["_step_fac"].cumprod().iloc[::-1]
    ad["qfq_factor"] = ad.groupby("ticker")["_rev_cum"].shift(-1).fillna(1.0)
    ad["adj_close"] = ad["close"] / ad["qfq_factor"]
    ad.drop(columns=["oshare_ff", "_step_fac", "_rev_cum"], inplace=True)

    df = pd.concat([a, ad, bj], ignore_index=True)
    df = df.sort_values(["date", "ticker"]).drop_duplicates(["date", "ticker"], keep="first")
    print(f"[load] rows={len(df):,}, tickers={df['ticker'].nunique()}, splits_fixed_ad={(split_share|split_susp).sum()}, time={time.time()-t0:.1f}s")
    return df


def build_pit_st_matrix(dates, tickers, df_sub):
    """Strict PIT ST/*ST flag matrix (T, N) without retroactive snapshot leakage."""
    T, N = len(dates), len(tickers)
    dt_idx = pd.Series(np.arange(T, dtype=np.int32), index=dates)
    tk_idx = pd.Series(np.arange(N, dtype=np.int32), index=tickers)
    code6_to_cols = {}
    for j, t in enumerate(tickers):
        code6_to_cols.setdefault(t[:6], []).append(j)

    is_st = np.zeros((T, N), dtype=bool)
    min_dt, max_dt = dates[0], dates[-1]

    # 1. feat.parquet (2023-01-03 .. 2026-09-28)
    ft = pd.read_parquet(f"{ROOT}/sim-portfolio/backtest/2026-09-29-wf/live/feat.parquet",
                         columns=["code", "date", "isST"])
    ft = ft[(ft["isST"] == 1) & (ft["date"] >= min_dt) & (ft["date"] <= max_dt)]
    for c6, d in zip(ft["code"].values, ft["date"].values):
        i = dt_idx.get(pd.Timestamp(d), -1)
        if i >= 0 and c6 in code6_to_cols:
            for j in code6_to_cols[c6]:
                is_st[i, j] = True

    # 2. stock_panel.parquet (2024-06-11 .. 2026-09-30)
    sp = pd.read_parquet(f"{ROOT}/sim-portfolio/backtest/2026-10-08-sector/stock_panel.parquet",
                         columns=["code", "date", "isST"])
    sp = sp[(sp["isST"] == 1) & (sp["date"] >= min_dt) & (sp["date"] <= max_dt)]
    for c6, d in zip(sp["code"].values, sp["date"].values):
        i = dt_idx.get(pd.Timestamp(d), -1)
        if i >= 0 and c6 in code6_to_cols:
            for j in code6_to_cols[c6]:
                is_st[i, j] = True

    # 3. csrc_industry_pit_clean.csv (2021-01-01 .. 2026-11-16)
    csrc = pd.read_csv(f"{DATA}/csrc_industry_pit_clean.csv")
    csrc_st = csrc[csrc["code_name"].astype(str).str.contains("ST|退", regex=True)]
    for _, r in csrc_st.iterrows():
        c6 = str(r["code"])[-6:]
        if c6 not in code6_to_cols:
            continue
        s_dt = pd.Timestamp(r["start_date"])
        e_dt = pd.Timestamp(r["end_date"])
        i0 = dates.searchsorted( s_dt, side="left")
        i1 = dates.searchsorted( e_dt, side="right")
        for j in code6_to_cols[c6]:
            is_st[i0:i1, j] = True

    # 4. st_universe.json ONLY applied for dates >= 2026-09-30 (post feat/stock_panel cutoff)
    with open(f"{DATA}/st_universe.json") as f:
        st_u = json.load(f)
    i_post = dates.searchsorted( pd.Timestamp("2026-09-30"), side="left")
    for c6 in st_u.get("codes", []):
        if c6 in code6_to_cols:
            for j in code6_to_cols[c6]:
                is_st[i_post:, j] = True

    return is_st


def build_regimes(dates):
    """Objective zero-lookahead Beta Uptrend & Regime labels up to T close."""
    mp = pd.read_parquet(
        f"{ROOT}/output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet"
    )
    mp["date_dt"] = pd.to_datetime(mp["date"])
    mp = mp[mp["date_dt"] >= pd.Timestamp(WARMUP_START)].sort_values("date_dt").reset_index(drop=True)

    # Compute rolling stats strictly <= T
    for idx_name, col in [("csi300", "csi300_close"), ("chinext", "chinext_close"),
                          ("csi1000", "csi1000_close"), ("csi500", "csi500_close")]:
        s = mp[col]
        ma5 = s.rolling(5, min_periods=3).mean()
        ma10 = s.rolling(10, min_periods=5).mean()
        ma20 = s.rolling(20, min_periods=10).mean()
        ma60 = s.rolling(60, min_periods=30).mean()
        mp[f"{idx_name}_ret5"] = s.pct_change(5)
        mp[f"{idx_name}_ret20"] = s.pct_change(20)
        mp[f"{idx_name}_dd60"] = s / s.rolling(60, min_periods=20).max() - 1.0
        mp[f"{idx_name}_up20"] = (s > ma20) & (mp[f"{idx_name}_ret20"] > 0)
        mp[f"{idx_name}_bull_ma"] = ((s > ma20) & (ma20 > ma60)) | ((ma5 > ma10) & (ma10 > ma20))
        mp[f"{idx_name}_vol20"] = s.pct_change().rolling(20, min_periods=10).std() * np.sqrt(242)

    mp["mkt_vol_ratio"] = mp["total_amount_yi"] / mp["total_amount_yi"].rolling(20, min_periods=10).mean()
    # Policy bottom / reversal shock (prior 60d drawdown <= -10%, followed by volume surge + index surge)
    prev_dd_min = mp["csi300_dd60"].shift(1).rolling(10, min_periods=1).min()
    cx_prev_dd = mp["chinext_dd60"].shift(1).rolling(10, min_periods=1).min()
    rev_shock = (
        ((prev_dd_min <= -0.08) | (cx_prev_dd <= -0.10))
        & (mp["mkt_vol_ratio"] >= 1.35)
        & ((mp["csi300_ret5"] >= 0.04) | (mp["chinext_ret5"] >= 0.06) | (mp["csi1000_ret5"] >= 0.05))
    )
    # Track trading days since last reversal shock (1..60)
    days_since_rev = np.full(len(mp), 9999, dtype=np.int32)
    last_trig = -9999
    for i, tr in enumerate(rev_shock.values):
        if tr:
            last_trig = i
        if last_trig >= 0:
            days_since_rev[i] = i - last_trig
    mp["days_since_rev"] = days_since_rev
    mp["policy_rev_60d"] = (days_since_rev >= 0) & (days_since_rev <= 60)

    n_up20 = mp["csi300_up20"].astype(int) + mp["chinext_up20"].astype(int) + mp["csi1000_up20"].astype(int)
    n_bull = mp["csi300_bull_ma"].astype(int) + mp["chinext_bull_ma"].astype(int) + mp["csi1000_bull_ma"].astype(int)
    mp["n_idx_up20"] = n_up20
    mp["n_idx_bull_ma"] = n_bull

    # Composite Beta Uptrend (captures trend bull + policy reversal waves without missing week 1)
    mp["beta_uptrend"] = (
        (n_up20 >= 2)
        | (n_bull >= 2)
        | ((mp["days_since_rev"] <= 40) & ((mp["csi300_ret5"] > 0) | (mp["chinext_ret5"] > 0) | (n_up20 >= 1)))
    )

    # Sub-regime classification (mutually exclusive within beta_uptrend)
    vol_q60 = mp["csi300_vol20"].rolling(500, min_periods=120).quantile(0.60)
    is_policy = mp["beta_uptrend"] & (mp["days_since_rev"] <= 30)
    is_frenzied = mp["beta_uptrend"] & (~is_policy) & (
        (mp["mkt_vol_ratio"] >= 1.35)
        | (mp["csi300_ret20"] >= 0.10)
        | (mp["chinext_ret20"] >= 0.12)
        | (mp["csi1000_ret20"] >= 0.12)
    )
    is_slow = mp["beta_uptrend"] & (~is_policy) & (~is_frenzied)
    regime_str = np.where(~mp["beta_uptrend"], "NonBeta",
                 np.where(is_policy, "PolicyReversal",
                 np.where(is_frenzied, "FrenziedBull", "SlowBull")))
    mp["regime_label"] = regime_str

    # Forward CSI 300 returns on exact same T+1 open -> T+1+H close execution horizon
    for H in (10, 20, 40, 60):
        c_open_next = mp["csi300_open"].shift(-1)
        c_close_fwd = mp["csi300_close"].shift(-(H + 1))
        mp[f"csi300_fwd_{H}"] = c_close_fwd / c_open_next - 1.0

    # Align onto panel dates (and handle 2026-11-26 gracefully by ffill/compute if 1 day past 11-25)
    reg = pd.DataFrame({"date": dates}).merge(
        mp.drop(columns=["date"]).rename(columns={"date_dt": "date"}), on="date", how="left"
    )
    return reg


def build_industry_and_kpl(dates, tickers):
    T, N = len(dates), len(tickers)
    tk_to_j = {t: j for j, t in enumerate(tickers)}
    c6_to_cols = {}
    for j, t in enumerate(tickers):
        c6_to_cols.setdefault(t[:6], []).append(j)

    # 1. Shenwan L1/L2 from stock_panel.parquet + CSRC fallback for delisted/BSE
    sp_meta = pd.read_parquet(
        f"{ROOT}/sim-portfolio/backtest/2026-10-08-sector/stock_panel.parquet",
        columns=["code", "l1n", "l2n"],
    ).drop_duplicates("code")
    l1_map = dict(zip(sp_meta["code"].astype(str), sp_meta["l1n"].astype(str)))
    l2_map = dict(zip(sp_meta["code"].astype(str), sp_meta["l2n"].astype(str)))

    csrc = pd.read_csv(f"{DATA}/industry.csv")
    csrc["c6"] = csrc["code"].astype(str).str[-6:]
    csrc_map = dict(zip(csrc["c6"], csrc["industry"].fillna("未知").astype(str)))

    l1_names, l2_names = [], []
    for t in tickers:
        c6 = t[:6]
        l1_names.append(l1_map.get(c6, csrc_map.get(c6, "未知")))
        l2_names.append(l2_map.get(c6, csrc_map.get(c6, "未知")))

    l1_cats = pd.Categorical(l1_names)
    l2_cats = pd.Categorical(l2_names)
    l1_id = l1_cats.codes.astype(np.int16)
    l2_id = l2_cats.codes.astype(np.int16)

    # 2. KPL PIT plates (2018-04-03 .. 2026-11-26)
    dt_idx = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    kpl_cnt = np.zeros((T, N), dtype=np.float32)
    kpl_path = f"{DATA}/kpl_plates_2018_2026_merged.jsonl"
    with open(kpl_path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            i = dt_idx.get(pd.Timestamp(obj["date"]), -1)
            if i < 0:
                continue
            for pl in obj.get("plates", []):
                pname = pl.get("plate", "")
                if pname in ("新股与次新股", "ST板块", "昨日涨停", "昨日连板"):
                    continue
                for s in pl.get("stocks", []):
                    c6 = str(s[0])[:6]
                    for j in c6_to_cols.get(c6, ()):
                        kpl_cnt[i, j] += 1.0

    return l1_id, l2_id, list(l1_cats.categories), list(l2_cats.categories), kpl_cnt


def main():
    t0 = time.time()
    df = load_and_clean_prices()

    # Unified trading calendar from active A-share market dates >= WARMUP_START
    dates = pd.DatetimeIndex(np.sort(df.loc[df["source_db"] == 0, "date"].unique()))
    tickers = np.sort(df["ticker"].unique())
    T, N = len(dates), len(tickers)
    print(f"[grid] T={T} ({pd.Timestamp(dates[0]).date()}..{pd.Timestamp(dates[-1]).date()}), N={N}")

    # Board & source per ticker
    tk_src = df.groupby("ticker")["source_db"].first().reindex(tickers).values.astype(np.int8)
    board_type = np.zeros(N, dtype=np.int8)  # 0=10cm, 1=20cm, 2=30cm
    for j, t in enumerate(tickers):
        if tk_src[j] == 2 or t.startswith(("920", "83", "87", "43")):
            board_type[j] = 2
        elif t.startswith(("300", "301", "688", "689")):
            board_type[j] = 1

    # Pivot helper via flat integer index (much faster than pandas.pivot on 12M rows!)
    dt_map = pd.Series(np.arange(T, dtype=np.int32), index=dates)
    tk_map = pd.Series(np.arange(N, dtype=np.int32), index=tickers)
    ri = dt_map.loc[df["date"]].values
    ci = tk_map.loc[df["ticker"]].values

    def to_mat(col, dtype=np.float32, fill=np.nan):
        m = np.full((T, N), fill, dtype=dtype)
        m[ri, ci] = df[col].values.astype(dtype)
        return m

    open_raw = to_mat("open")
    high_raw = to_mat("high")
    low_raw = to_mat("low")
    close_raw = to_mat("close")
    qfq = to_mat("qfq_factor", fill=np.nan)
    volume = to_mat("volume", fill=0.0)
    amount = to_mat("amount", fill=0.0)
    oshare = to_mat("oshare")
    turn = to_mat("turn", fill=0.0)
    days_listed = to_mat("days_listed", dtype=np.int32, fill=0)

    # Forward-fill oshare strictly forward within each ticker for missing days
    oshare_df = pd.DataFrame(oshare).ffill()
    oshare_ff = oshare_df.values.astype(np.float32)
    fcap = close_raw * oshare_ff  # float market cap in yuan (raw close * PIT shares)

    # Forward-adjusted OHLC & VWAP
    adj_open = open_raw / qfq
    adj_high = high_raw / qfq
    adj_low = low_raw / qfq
    adj_close = close_raw / qfq
    with np.errstate(divide="ignore", invalid="ignore"):
        vwap_raw = np.where((volume > 0) & (amount > 0), amount / volume, (open_raw + high_raw + low_raw + close_raw) / 4.0)
    adj_vwap = vwap_raw / qfq
    # Clip minor quote-unit mismatches on VWAP vs [adj_low, adj_high]
    adj_vwap = np.where(np.isfinite(adj_vwap), np.clip(adj_vwap, adj_low * 0.98, adj_high * 1.02), adj_close)

    # PIT ST matrix + trailing behavioral 5% ST detector pre-2023 on 10cm mainboard
    is_st = build_pit_st_matrix(dates, tickers, df)
    adj_c_ff = pd.DataFrame(adj_close).ffill().values
    prev_adj_c = np.vstack([np.full((1, N), np.nan, dtype=np.float32), adj_c_ff[:-1]])
    raw_ret = np.where(prev_adj_c > 0, adj_close / prev_adj_c - 1.0, np.nan)
    is_5pct_bar = (np.abs(raw_ret) >= 0.046) & (np.abs(raw_ret) <= 0.054) & (
        (np.abs(close_raw - high_raw) < 0.015) | (np.abs(close_raw - low_raw) < 0.015)
    )
    abs_r_60 = pd.DataFrame(np.abs(raw_ret)).rolling(60, min_periods=20).max().values
    cnt_5_60 = pd.DataFrame(is_5pct_bar.astype(np.float32)).rolling(60, min_periods=20).sum().values
    i_2023 = dates.searchsorted( pd.Timestamp("2023-01-03"), side="left")
    behav_st = (abs_r_60 <= 0.054) & (cnt_5_60 >= 2.0) & (board_type[None, :] == 0)
    is_st[:i_2023, :] |= behav_st[:i_2023, :]

    # Daily limit pct matrix (T, N)
    lim = np.full((T, N), 0.10, dtype=np.float32)
    i_20cm = dates.searchsorted( pd.Timestamp(CHINEXT_20CM_DATE), side="left")
    i_st10 = dates.searchsorted( pd.Timestamp(ST_10CM_DATE), side="left")
    is_star = np.array([t.startswith(("688", "689")) for t in tickers])
    is_chinext = np.array([t.startswith(("300", "301")) for t in tickers])
    lim[:, is_star] = 0.20
    lim[i_20cm:, is_chinext] = 0.20
    lim[:, board_type == 2] = 0.30
    lim[:i_st10, :] = np.where((board_type[None, :] == 0) & is_st[:i_st10, :], 0.05, lim[:i_st10, :])

    prev_ref = prev_adj_c * qfq
    zt_px = np.round(prev_ref * (1.0 + lim), 2)
    dt_px = np.round(prev_ref * (1.0 - lim), 2)
    has_trade = (volume > 0) & (amount > 0) & (open_raw > 0) & (close_raw > 0)
    is_zt = has_trade & (close_raw >= zt_px - 0.01) & (close_raw >= high_raw - 0.005)

    # Tradable on T & Buyable on T+1
    i_bse = dates.searchsorted( pd.Timestamp(BSE_LAUNCH), side="left")
    bse_ok = np.ones((T, N), dtype=bool)
    bse_ok[:i_bse, board_type == 2] = False
    tradable_T = has_trade & (~is_st) & (days_listed >= 60) & bse_ok & (close_raw >= 1.2)

    open_at_zt_next = np.zeros((T, N), dtype=bool)
    yizi_dn_next = np.zeros((T, N), dtype=bool)
    has_trade_next = np.zeros((T, N), dtype=bool)
    open_at_zt_next[:-1] = open_raw[1:] >= (zt_px[1:] - 0.01)
    yizi_dn_next[:-1] = (open_raw[1:] <= dt_px[1:] + 0.01) & (low_raw[1:] >= high_raw[1:] - 0.005)
    has_trade_next[:-1] = has_trade[1:]
    buyable_T1 = tradable_T & has_trade_next & (~open_at_zt_next) & (~yizi_dn_next)

    # Exit price matrix (bfill temp halts within life; ffill delisted final close post-delist)
    adj_c_exit = np.where(has_trade, adj_close, np.nan)
    adj_c_exit_df = pd.DataFrame(adj_c_exit)
    # Within active span [first_valid, last_valid], bfill handles suspended exit dates cleanly
    # First mark last valid trading index per column
    last_valid_idx = np.zeros(N, dtype=np.int32)
    for j in range(N):
        nz = np.flatnonzero(has_trade[:, j])
        last_valid_idx[j] = nz[-1] if len(nz) > 0 else -1
    # Apply bfill then restore NaN strictly after last_valid_idx
    exit_mat = adj_c_exit_df.bfill().values.astype(np.float32)
    for j in range(N):
        lv = last_valid_idx[j]
        if lv < 0:
            exit_mat[:, j] = np.nan
        elif lv < T - 1:
            if tk_src[j] == 1:  # Delisted: hold final delisted close!
                exit_mat[lv + 1:, j] = exit_mat[lv, j]
            else:
                exit_mat[lv + 1:, j] = np.nan

    # Forward returns: T+1 open -> T+1+H close
    adj_open_next = np.full((T, N), np.nan, dtype=np.float32)
    adj_open_next[:-1] = np.where(buyable_T1[:-1], adj_open[1:], np.nan)
    fwd_rets = {}
    for H in (10, 20, 40, 60):
        r = np.full((T, N), np.nan, dtype=np.float32)
        if H + 1 < T:
            r[: T - H - 1] = exit_mat[H + 1:] / adj_open_next[: T - H - 1] - 1.0
        fwd_rets[f"ret_fwd_{H}"] = r

    l1_id, l2_id, l1_names, l2_names, kpl_cnt = build_industry_and_kpl(dates, tickers)
    reg = build_regimes(dates)

    # Print diagnostic stats
    reg_eval = reg[reg["date"] >= pd.Timestamp(EVAL_START)]
    print("[regime counts 2015-2026]:", reg_eval["regime_label"].value_counts().to_dict())
    for era, d0, d1 in [("IS_15_21", "2015-01-01", "2021-12-31"),
                        ("Val_22_24", "2022-01-01", "2024-12-31"),
                        ("OOS_25_26", "2025-01-01", "2026-11-26")]:
        sub = reg_eval[(reg_eval["date"] >= d0) & (reg_eval["date"] <= d1)]
        print(f"  {era}: total={len(sub)}, beta_up={int(sub['beta_uptrend'].fillna(False).sum())}, {sub['regime_label'].value_counts().to_dict()}")

    # Institutional liquidity coverage check
    amt20 = pd.DataFrame(np.where(has_trade, amount, np.nan)).rolling(20, min_periods=10).mean().values.astype(np.float32)
    i_eval = dates.searchsorted( pd.Timestamp(EVAL_START), side="left")
    b_up = reg["beta_uptrend"].fillna(False).values
    eval_beta = np.zeros(T, dtype=bool)
    eval_beta[i_eval:] = b_up[i_eval:]
    for thr_name, thr in [("amt20>=2e8", 2e8), ("amt20>=3e8", 3e8), ("amt20>=5e8", 5e8)]:
        m = buyable_T1[eval_beta] & (amt20[eval_beta] >= thr)
        print(f"  [{thr_name}] avg stocks/day in BetaUptrend: {m.sum()/eval_beta.sum():.1f}")
    for bname, bid in [("10cm", 0), ("20cm", 1), ("30cm_0.5e8", 2)]:
        thr = 0.5e8 if bid == 2 else 3e8
        m = buyable_T1[eval_beta][:, board_type == bid] & (amt20[eval_beta][:, board_type == bid] >= thr)
        print(f"  [{bname} thr={thr/1e8:.1f}e8] avg stocks/day: {m.sum()/eval_beta.sum():.1f}")

    # Save compact compressed caches
    np.savez(
        f"{CACHE}/panel_2d.npz",
        dates=dates.values.astype("datetime64[D]"),
        tickers=tickers.astype("U12"),
        board_type=board_type,
        source_db=tk_src,
        l1_id=l1_id,
        l2_id=l2_id,
        open_raw=open_raw,
        high_raw=high_raw,
        low_raw=low_raw,
        close_raw=close_raw,
        adj_open=adj_open.astype(np.float32),
        adj_high=adj_high.astype(np.float32),
        adj_low=adj_low.astype(np.float32),
        adj_close=adj_close.astype(np.float32),
        adj_vwap=adj_vwap.astype(np.float32),
        volume=volume,
        amount=amount,
        turn=turn,
        fcap=fcap.astype(np.float32),
        amt20=amt20,
        is_zt=is_zt,
        is_st=is_st,
        has_trade=has_trade,
        tradable_T=tradable_T,
        buyable_T1=buyable_T1,
        kpl_cnt=kpl_cnt,
        **fwd_rets,
    )
    reg.to_parquet(f"{CACHE}/regimes.parquet", index=False)
    with open(f"{CACHE}/meta_maps.json", "w") as f:
        json.dump({"l1_names": l1_names, "l2_names": l2_names, "classic16": CLASSIC16}, f, ensure_ascii=False, indent=2)
    print(f"[step1 DONE] saved to {CACHE} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
