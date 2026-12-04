#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_build_industry_macro_ts.py — Build strictly PIT (<= T 09:25) industry & macro ZSXQ time-series tables."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_zsxq_deep_wave1_industry_ts_20261204")
sys.path.insert(0, str(OUT_DIR))
from _lib import DATA_DIR, RD049_CACHE, assert_no_forbidden, load_index_series

A_DAILY_PQ = DATA_DIR / "cn_hk_price_db/a_daily.parquet"
A_DELISTED_PQ = DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet"
STOCK_CHIP_PQ = DATA_DIR / "feature_store/stock_flow_chip_pit.parquet"
SW_PIT_PQ = DATA_DIR / "v3_deps/sw_2021_pit_clean.parquet"
CSRC_L2_CSV = DATA_DIR / "csrc_industry_l2.csv"
KPL_JSONL = DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"
ZSXQ_PQ = DATA_DIR / "cold_data/zsxq_media/zsxq_pit_backtest.parquet"

RE_NUM = r"\d+(?:\.\d+)?\s*(?:%|亿|万|元|倍|GW|MW|GWh|TWh|台|颗|片|吨|美元|RMB|nm|W)"
RE_ORD = r"涨价|提价|缺货|供不应求|中标|签约|订单|扩产|满产|排产|指引|CapEx|资本开支"
RE_GIANT = (
    r"英伟达|Nvidia|华为|苹果|Apple|字节|阿里|腾讯|小米|特斯拉|Tesla|台积电|TSMC|"
    r"微软|Microsoft|谷歌|Google|Meta|OpenAI|AMD|博通|Broadcom|宁德|CATL|比亚迪|"
    r"中芯|北方华创|寒武纪|中际旭创|新易盛|阳光电源"
)
RE_OCR = r"\|.*\||\.pdf"
RE_HYPE = r"小作文|传闻|网传|据悉|据说|吹票|龙头|妖股|连板|接力|打板|情绪|涨停|封板|地天板|大肉|主升浪|抱团|起飞"
RE_RISK = r"辟谣|证伪|澄清|减持|问询函|立案|暴雷|风险提示|异动|停牌|监管"
POS_CATS = {"订单催化", "涨价缺货", "研报纪要", "个股调研", "政策宏观"}


def load_market_panel(min_dt: str, max_dt: str) -> pd.DataFrame:
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "turn", "qfq_factor"]
    flt = (ds.field("date") >= pd.Timestamp(min_dt)) & (ds.field("date") <= pd.Timestamp(max_dt))
    d1 = ds.dataset(A_DAILY_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d2 = ds.dataset(A_DELISTED_PQ, format="parquet").scanner(columns=cols, filter=flt).to_table().to_pandas()
    d1["from_delisted"] = False
    d2["from_delisted"] = True
    df = pd.concat([d1, d2], ignore_index=True)
    del d1, d2

    df["dt"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["c6"] = df["ticker"].astype(str).str.slice(0, 6)
    tk = df["ticker"].astype(str)
    is_shsz = tk.str.endswith((".SH", ".SZ"))
    c3, c2 = df["c6"].str.slice(0, 3), df["c6"].str.slice(0, 2)
    is_20 = is_shsz & c3.isin(["300", "301", "302", "688", "689"])
    is_10 = is_shsz & c2.isin(["00", "60"])
    df = df[(is_20 | is_10) & (df["amount"] > 0) & (df["close"] > 0)].copy()
    df["is_20cm"] = df["c6"].str.slice(0, 3).isin(["300", "301", "302", "688", "689"])

    df.sort_values(["c6", "dt", "from_delisted"], kind="mergesort", inplace=True)
    df.drop_duplicates(subset=["c6", "dt"], keep="first", inplace=True)
    df.reset_index(drop=True, inplace=True)

    qf = pd.to_numeric(df["qfq_factor"], errors="coerce").to_numpy(np.float64)
    cl = df["close"].to_numpy(np.float64)
    acl = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(np.float64)
    adjf = np.where((qf > 0) & np.isfinite(qf), 1.0 / qf, np.where((cl > 0) & (acl > 0), acl / cl, 1.0))
    df["adjf"] = adjf
    df["adj_open"] = df["open"].to_numpy(np.float64) * adjf
    df["adj_c"] = cl * adjf
    g = df.groupby("c6", sort=False)
    prev_ac = g["adj_c"].shift(1).to_numpy(np.float64)
    df["pre_c"] = prev_ac / adjf
    df["ret"] = df["adj_c"] / prev_ac - 1.0
    df["open_ret"] = df["adj_open"] / prev_ac - 1.0
    df["intraday_ret"] = np.where(df["adj_open"] > 0, df["adj_c"] / df["adj_open"] - 1.0, np.nan)
    df["amt_yi"] = df["amount"].to_numpy(np.float64) / 1e8

    # Attach chip / ST / limit flags (read-only, zero forbidden cols)
    sf_cols = ["date", "code6", "is_st", "listed_days", "real_free_mcap_yi", "first_seal_hhmm", "lhb_lasa_buy_pct", "lhb_inst_net_1d_yi"]
    sf = pd.read_parquet(STOCK_CHIP_PQ, columns=sf_cols, filters=[("date", ">=", min_dt), ("date", "<=", max_dt)])
    assert_no_forbidden(sf, "stock_flow_chip_pit")
    df = df.merge(sf, left_on=["dt", "c6"], right_on=["date", "code6"], how="left", suffixes=("", "_sf"))
    df.drop(columns=[c for c in ("date_sf", "code6") if c in df.columns], inplace=True)
    df["is_st"] = df["is_st"].eq(True).to_numpy(bool)
    bar_ord = df.groupby("c6", sort=False).cumcount() + 1
    df["listed_days"] = df["listed_days"].fillna(bar_ord).astype(np.int32)

    pre_c = df["pre_c"].to_numpy(np.float64)
    is20, is_st = df["is_20cm"].to_numpy(bool), df["is_st"].to_numpy(bool)
    zt_px = np.floor(pre_c * np.where(is_st, 1.05, np.where(is20, 1.20, 1.10)) * 100.0 + 0.5) / 100.0
    dt_px = np.floor(pre_c * np.where(is_st, 0.95, np.where(is20, 0.80, 0.90)) * 100.0 + 0.5) / 100.0
    valid = (~is_st) & (df["listed_days"].to_numpy() > 5) & (cl > 0) & (pre_c > 0) & np.isfinite(pre_c)
    op, hi, lo, rt = [df[x].to_numpy(np.float64) for x in ("open", "high", "low", "ret")]
    df["is_zt"] = valid & (cl >= zt_px - 0.011) & (rt >= np.where(is20, 0.190, 0.095))
    df["is_yizi"] = df["is_zt"].to_numpy() & (op >= zt_px - 0.011) & (lo >= zt_px - 0.011)
    df["is_yizi_open"] = valid & (op >= zt_px - 0.011)
    df["is_dt_exact"] = valid & (cl <= dt_px + 0.011) & (rt <= np.where(is20, -0.185, -0.095))
    df["is_yizi_dt"] = valid & (op <= dt_px + 0.011) & (hi <= dt_px + 0.011)

    c6_arr, zt_arr = df["c6"].to_numpy(), df["is_zt"].to_numpy()
    streaks = np.zeros(len(df), dtype=np.int16)
    cur_c, cur_s = None, 0
    for i in range(len(df)):
        if c6_arr[i] != cur_c:
            cur_c, cur_s = c6_arr[i], 0
        cur_s = cur_s + 1 if zt_arr[i] else 0
        streaks[i] = cur_s
    df["streak"] = streaks

    g = df.groupby("c6", sort=False)
    df["ma5_adj"] = g["adj_c"].rolling(5, min_periods=5).mean().reset_index(level=0, drop=True)
    df["amt_20d_mean"] = g["amt_yi"].rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
    df["amt_ratio_20d"] = df["amt_yi"] / np.maximum(df["amt_20d_mean"], 0.05)
    mkt_amt = df.groupby("dt")["amt_yi"].transform("sum")
    df["stk_amt_mkt_bps"] = (df["amt_yi"] / np.maximum(mkt_amt, 100.0)) * 10000.0

    # Strictly causal SW2 PIT mapping
    sw = pd.read_parquet(SW_PIT_PQ)
    sw = sw[sw["is_sw2021"].eq(True)].copy()
    sw["c6"] = sw["code"].astype(str).str.slice(0, 6).str.zfill(6)
    sw["s_dt"] = sw["start_date"].fillna("1990-01-01").astype(str).str.slice(0, 10)
    sw["e_dt"] = sw["end_date"].fillna("2099-12-31").astype(str).str.slice(0, 10)
    sw = sw[sw["s_dt"] <= max_dt].copy()
    df = df.merge(sw[["c6", "sw2", "s_dt", "e_dt"]], on="c6", how="left")
    df["_ok"] = ((df["dt"] >= df["s_dt"]) & (df["dt"] <= df["e_dt"])).astype(np.int8)
    df.sort_values(["c6", "dt", "_ok", "s_dt"], ascending=[True, True, False, False], kind="mergesort", inplace=True)
    df.drop_duplicates(subset=["c6", "dt"], keep="first", inplace=True)
    df.loc[df["_ok"] == 0, "sw2"] = None
    df.drop(columns=["s_dt", "e_dt", "_ok"], inplace=True)

    # Fallback CSRC L2 only if sw2 is null (keeps causal priority 100% SW2)
    if CSRC_L2_CSV.exists() and df["sw2"].isna().any():
        cs = pd.read_csv(CSRC_L2_CSV)
        cs["c6"] = cs["code"].astype(str).str.slice(-6).str.zfill(6)
        cs_map = cs.dropna(subset=["industry"]).drop_duplicates("c6").set_index("c6")["industry"].to_dict()
        df["sw2"] = df["sw2"].fillna(df["c6"].map(cs_map))

    # Lagged (T-1) columns for 09:25 consumption + strictly contiguous next-day return (no gap/suspension lookahead)
    g = df.groupby("c6", sort=False)
    for c in ["is_zt", "is_yizi", "streak", "ret", "intraday_ret", "amt_yi", "amt_20d_mean", "amt_ratio_20d",
              "stk_amt_mkt_bps", "first_seal_hhmm", "lhb_lasa_buy_pct", "real_free_mcap_yi", "is_dt_exact"]:
        df[f"prev_{c}"] = g[c].shift(1)
    df["prev_ret_5d"] = g["adj_c"].shift(1) / g["adj_c"].shift(6) - 1.0
    df["prev_ret_10d"] = g["adj_c"].shift(1) / g["adj_c"].shift(11) - 1.0

    dts_all = sorted(df["dt"].unique().tolist())
    nxt_cal = {dts_all[i]: dts_all[i + 1] for i in range(len(dts_all) - 1)}
    _nxt_dt = g["dt"].shift(-1)
    _nxt_ac = g["adj_c"].shift(-1).to_numpy(np.float64)
    _exp_dt = df["dt"].map(nxt_cal)
    df["stk_t1_ret"] = np.where(
        (_nxt_dt == _exp_dt) & (df["adj_open"].to_numpy(np.float64) > 0) & np.isfinite(_nxt_ac),
        _nxt_ac / np.maximum(df["adj_open"].to_numpy(np.float64), 1e-9) - 1.0,
        np.nan,
    )
    return df


def load_kpl_rolling_map(cal_dates: list[str], max_dt: str, win: int = 20) -> pd.DataFrame:
    """Strictly causal <= T-1 rolling KPL stock->plate mapping (NEVER uses day-T KPL plates!)."""
    raw_pairs: list[tuple[str, str, str]] = []
    with open(KPL_JSONL, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            dt = str(d["date"])[:10]
            if dt < "2024-12-01" or dt > max_dt:
                continue
            for pl in d.get("plates") or []:
                pname = str(pl.get("plate", "")).strip()
                if not pname or pname == "其他":
                    continue
                for st in pl.get("stocks") or []:
                    c6 = str(st[0])[:6].zfill(6)
                    raw_pairs.append((dt, c6, pname))
    if not raw_pairs:
        return pd.DataFrame(columns=["dt", "c6", "kpl_plate"])
    kdf = pd.DataFrame(raw_pairs, columns=["kdt", "c6", "kpl_plate"]).drop_duplicates()
    # Map each trading day T to trailing [T-win..T-1] appearances (strictly < T!)
    cal_idx = {d: i for i, d in enumerate(cal_dates)}
    kdf["ki"] = kdf["kdt"].map(cal_idx)
    kdf = kdf.dropna(subset=["ki"]).copy()
    kdf["ki"] = kdf["ki"].astype(int)
    # Build active (T, c6, primary_kpl_plate) by counting occurrences in [T-win..T-1]
    records: list[tuple[str, str, str]] = []
    by_ki = {k: g for k, g in kdf.groupby("ki")}
    from collections import Counter, defaultdict
    active: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for ti, dt in enumerate(cal_dates):
        # Prune expired (> win days old) before adding ti-1
        if dt >= "2025-02-01":
            for c6, lst in list(active.items()):
                fresh = [(k, p) for k, p in lst if (ti - 1 - k) < win and k < ti]
                if fresh:
                    active[c6] = fresh
                    cnt = Counter(p for _, p in fresh)
                    best_p = max(cnt.items(), key=lambda x: (x[1], x[0]))[0]
                    records.append((dt, c6, best_p))
                else:
                    del active[c6]
        # Add ti's KPL plates AFTER emitting ti (so day ti ONLY sees <= ti-1!)
        if ti in by_ki:
            for row in by_ki[ti].itertuples(index=False):
                active[row.c6].append((ti, row.kpl_plate))
    return pd.DataFrame(records, columns=["dt", "c6", "kpl_plate"])


def score_zsxq_overnight(max_dt: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and score overnight ZSXQ messages strictly parsed_time < next_open_trade_date 09:25."""
    z = pd.read_parquet(ZSXQ_PQ)
    ov = z[
        z["session_bucket"].isin(["POST_CLOSE", "PRE_OPEN", "NON_TRADE_DAY"])
        & (z["next_open_trade_date"] <= max_dt)
        & (z["parsed_time"] < (z["next_open_trade_date"] + " 09:25"))
    ].copy()
    ov["dt"] = ov["next_open_trade_date"].astype(str).str[:10]
    txt = (
        ov["orig_text"].fillna("") + " "
        + ov["clean_text"].fillna("") + " "
        + ov["ocr_text"].fillna("") + " "
        + ov["file_names"].fillna("")
    ).astype(str)
    ov["n_tk"] = np.where(ov["tickers"].fillna("") == "", 0, ov["tickers"].str.count(",") + 1)
    ov["wt"] = np.where(ov["n_tk"] > 0, 1.0 / np.sqrt(np.maximum(ov["n_tk"].to_numpy(np.float64), 1.0)), 1.0)

    c_num = txt.str.contains(RE_NUM, regex=True)
    c_ord = ov["category"].isin(["订单催化", "涨价缺货"]) | txt.str.contains(RE_ORD, regex=True)
    c_gnt = txt.str.contains(RE_GIANT, case=False, regex=True)
    c_ocr = (ov["ocr_chars"].fillna(0) >= 200) | ov["is_text_report"].eq(True) | txt.str.contains(RE_OCR, case=False, regex=True)
    c_hype = txt.str.contains(RE_HYPE, regex=True)
    c_risk = (ov["category"] == "避雷风险") | ov["sentiment"].isin(["bearish", "risk_alert"]) | txt.str.contains(RE_RISK, regex=True)

    pts = c_num.astype(int) + c_ord.astype(int) + c_gnt.astype(int) + c_ocr.astype(int)
    ov["solid_pts"] = pts.astype(np.float64)
    ov["is_risk"] = c_risk.astype(np.float64)
    ov["is_hype"] = c_hype.astype(np.float64)
    ov["is_pos_cat"] = (ov["category"].isin(POS_CATS) & (~c_risk)).astype(np.float64)
    ov["is_solid"] = ((~c_risk) & (pts >= 3) & (ov["n_tk"] <= 15) & ov["category"].isin(POS_CATS)).astype(np.float64)
    ov["is_flaky"] = (
        (~c_risk)
        & (ov["is_solid"] == 0)
        & (ov["category"].isin(["一般快讯", "盘面复盘"]) | (c_hype & (pts < 3)) | (ov["n_tk"] >= 15) | (pts <= 1))
    ).astype(np.float64)
    ov["is_core_cat"] = (ov["category"].isin({"订单催化", "涨价缺货", "研报纪要"}) & (~c_risk)).astype(np.float64)

    for col in ("pos_cat", "solid", "flaky", "risk", "hype", "core_cat"):
        src = f"is_{col}"
        ov[f"w_{col}"] = ov[src] * ov["wt"]
    ov["w_solid_pts"] = (ov["solid_pts"] / 4.0) * ov["is_pos_cat"] * ov["wt"]

    tk_ov = ov[ov["n_tk"] > 0].copy()
    tk_ov["c6_list"] = tk_ov["tickers"].str.split(",")
    exp = tk_ov.explode("c6_list")
    exp["c6"] = exp["c6_list"].astype(str).str.strip()
    exp = exp[exp["c6"].str.match(r"^(00|60|300|301|302|688|689)\d+$")].copy()
    return ov, exp


def build_industry_ts_for_layer(
    df_panel: pd.DataFrame,
    zday_stk: pd.DataFrame,
    ind_col: str,
    layer_name: str,
    cal_dates: list[str],
) -> pd.DataFrame:
    """Build strictly PIT continuous industry state table for one taxonomy layer (SW2 or KPL_THEME)."""
    sub = df_panel[df_panel[ind_col].notna() & (df_panel["dt"] >= "2025-01-01")].copy()
    sub = sub.merge(zday_stk, on=["dt", "c6"], how="left")
    zcols = ["w_pos_cat", "w_solid", "w_flaky", "w_risk", "w_solid_pts", "w_core_cat", "msg_cnt"]
    for c in zcols:
        sub[c] = sub[c].fillna(0.0).astype(np.float64)

    # Stock-level next-day (d -> d+1 close) return precomputed on full panel (strictly contiguous, zero lookahead)
    sub["_stk_t1_ret"] = sub["stk_t1_ret"]

    # Catalyzed stock outcome contributions on day d (realized at d close, and d+1 close)
    sub["_cat_wt"] = sub["w_pos_cat"]
    sub["_cat_ret_wt"] = sub["w_pos_cat"] * sub["ret"].fillna(0.0)
    sub["_cat_intra_wt"] = sub["w_pos_cat"] * sub["intraday_ret"].fillna(0.0)
    sub["_cat_vol_hit"] = sub["w_pos_cat"] * ((sub["amt_ratio_20d"] >= 1.15) & (sub["ret"] > 0)).astype(np.float64)
    sub["_cat_t1_wt"] = np.where(sub["_stk_t1_ret"].notna(), sub["w_pos_cat"], 0.0)
    sub["_cat_t1_ret_wt"] = np.where(sub["_stk_t1_ret"].notna(), sub["w_pos_cat"] * sub["_stk_t1_ret"].fillna(0.0), 0.0)

    agg = sub.groupby(["dt", ind_col], as_index=False).agg(
        n_stk=("c6", "count"),
        ind_ret_ew=("ret", "mean"),
        ind_intra_ew=("intraday_ret", "mean"),
        ind_amt_yi=("amt_yi", "sum"),
        ind_amt_ratio_mean=("amt_ratio_20d", "mean"),
        ind_msg_cnt=("msg_cnt", "sum"),
        ind_pos_wt=("w_pos_cat", "sum"),
        ind_solid_wt=("w_solid", "sum"),
        ind_flaky_wt=("w_flaky", "sum"),
        ind_risk_wt=("w_risk", "sum"),
        ind_solid_pts_wt=("w_solid_pts", "sum"),
        cat_wt=("_cat_wt", "sum"),
        cat_ret_wt=("_cat_ret_wt", "sum"),
        cat_intra_wt=("_cat_intra_wt", "sum"),
        cat_vol_hit=("_cat_vol_hit", "sum"),
        cat_t1_wt=("_cat_t1_wt", "sum"),
        cat_t1_ret_wt=("_cat_t1_ret_wt", "sum"),
    )
    agg.rename(columns={ind_col: "industry"}, inplace=True)

    # Cross-sectional daily market share (bps, immune to ZSXQ monthly volume inflation)
    for col in ("pos_wt", "solid_wt", "flaky_wt", "risk_wt", "solid_pts_wt"):
        tot = agg.groupby("dt")[f"ind_{col}"].transform("sum")
        agg[f"ind_share_{col.replace('_wt', '')}"] = np.where(tot > 0, agg[f"ind_{col}"] / tot * 10000.0, 0.0)
    mkt_amt_d = agg.groupby("dt")["ind_amt_yi"].transform("sum")
    agg["ind_amt_share_bps"] = np.where(mkt_amt_d > 0, agg["ind_amt_yi"] / mkt_amt_d * 10000.0, 0.0)

    # Ensure full dense (dt x industry) panel for clean causal rolling/EWMA
    all_inds = sorted(agg["industry"].unique().tolist())
    use_dts = [d for d in cal_dates if d >= "2025-02-01"]
    grid = pd.MultiIndex.from_product([use_dts, all_inds], names=["dt", "industry"]).to_frame(index=False)
    ind_df = grid.merge(agg, on=["dt", "industry"], how="left")
    zero_cols = [
        "n_stk", "ind_amt_yi", "ind_msg_cnt", "ind_pos_wt", "ind_solid_wt", "ind_flaky_wt", "ind_risk_wt",
        "ind_solid_pts_wt", "ind_share_pos", "ind_share_solid", "ind_share_flaky", "ind_share_risk",
        "ind_share_solid_pts", "ind_amt_share_bps", "cat_wt", "cat_ret_wt", "cat_intra_wt",
        "cat_vol_hit", "cat_t1_wt", "cat_t1_ret_wt",
    ]
    for c in zero_cols:
        ind_df[c] = ind_df[c].fillna(0.0)
    ind_df["ind_ret_ew"] = ind_df["ind_ret_ew"].fillna(0.0)
    ind_df["ind_intra_ew"] = ind_df["ind_intra_ew"].fillna(0.0)
    ind_df["ind_amt_ratio_mean"] = ind_df["ind_amt_ratio_mean"].fillna(1.0)

    # Filter out dates before an industry ever existed (prevents 2026 KPL themes from padding into 2025)
    first_dt = agg.groupby("industry")["dt"].min().rename("_first_dt")
    ind_df = ind_df.merge(first_dt, on="industry", how="left")
    ind_df = ind_df[ind_df["dt"] >= ind_df["_first_dt"]].drop(columns=["_first_dt"]).reset_index(drop=True)
    ind_df.sort_values(["industry", "dt"], kind="mergesort", inplace=True)
    ind_df.reset_index(drop=True, inplace=True)
    gi = ind_df.groupby("industry", sort=False)

    # 1) Solidness EWMA up to T 09:25 (overnight messages for T are known before T 09:25!)
    for sp in (3, 7, 15):
        ind_df[f"solid_ewma_{sp}d"] = gi["ind_share_solid"].transform(lambda s: s.ewm(span=sp, adjust=False).mean())
    ind_df["solid_pts_ewma_7d"] = gi["ind_share_solid_pts"].transform(lambda s: s.ewm(span=7, adjust=False).mean())
    ind_df["pos_ewma_7d"] = gi["ind_share_pos"].transform(lambda s: s.ewm(span=7, adjust=False).mean())

    # 2) Flakiness / Noise ratio & 60d burst (baseline strictly <= T-1)
    pos_5 = gi["ind_pos_wt"].rolling(5, min_periods=1).sum().to_numpy(np.float64)
    flk_5 = gi["ind_flaky_wt"].rolling(5, min_periods=1).sum().to_numpy(np.float64)
    sld_5 = gi["ind_solid_wt"].rolling(5, min_periods=1).sum().to_numpy(np.float64)
    ind_df["flaky_ratio_5d"] = np.where((pos_5 + flk_5) > 0, flk_5 / (pos_5 + flk_5), 0.5)
    ind_df["solid_to_flaky_5d"] = sld_5 / np.maximum(flk_5, 0.5)

    for src, out_b in [("ind_share_flaky", "noise_burst_60d"), ("ind_share_solid", "solid_burst_60d"), ("ind_share_pos", "pos_burst_60d")]:
        ind_df["_tmp_s1"] = gi[src].shift(1)
        b60 = ind_df.groupby("industry", sort=False)["_tmp_s1"].rolling(60, min_periods=1).mean().fillna(0.0).to_numpy(np.float64)
        ind_df[out_b] = ind_df[src].to_numpy(np.float64) / np.maximum(b60, 10.0)

    # 3) Strictly closed Industry News-Acceptance Feedback (<= T-1 for same-day close; <= T-2 for d->d+1)
    for c_tmp in ("cat_wt", "cat_ret_wt", "cat_intra_wt", "cat_vol_hit"):
        ind_df[f"_s1_{c_tmp}"] = gi[c_tmp].shift(1)
    for c_tmp in ("cat_t1_wt", "cat_t1_ret_wt"):
        ind_df[f"_s2_{c_tmp}"] = gi[c_tmp].shift(2)
    gi = ind_df.groupby("industry", sort=False)
    for w in (5, 10):
        cw = gi["_s1_cat_wt"].rolling(w, min_periods=1).sum().fillna(0.0).to_numpy(np.float64)
        cr = gi["_s1_cat_ret_wt"].rolling(w, min_periods=1).sum().fillna(0.0).to_numpy(np.float64)
        ci = gi["_s1_cat_intra_wt"].rolling(w, min_periods=1).sum().fillna(0.0).to_numpy(np.float64)
        cv = gi["_s1_cat_vol_hit"].rolling(w, min_periods=1).sum().fillna(0.0).to_numpy(np.float64)
        ind_df[f"ind_money_confirm_{w}d"] = np.where(cw > 0, cr / cw, 0.0)
        ind_df[f"ind_money_intra_{w}d"] = np.where(cw > 0, ci / cw, 0.0)
        ind_df[f"ind_money_vol_{w}d"] = np.where(cw > 0, cv / cw, 0.0)

        t1w = gi["_s2_cat_t1_wt"].rolling(w, min_periods=1).sum().fillna(0.0).to_numpy(np.float64)
        t1r = gi["_s2_cat_t1_ret_wt"].rolling(w, min_periods=1).sum().fillna(0.0).to_numpy(np.float64)
        ind_df[f"ind_money_t1_{w}d"] = np.where(t1w > 0, t1r / t1w, 0.0)

    # 4) Multi-wave reflexivity & exhaustion clock (strictly <= T-1 price/flow!)
    ind_df["ind_ret_1d_prev"] = gi["ind_ret_ew"].shift(1).fillna(0.0)
    ind_df["ind_intra_1d_prev"] = gi["ind_intra_ew"].shift(1).fillna(0.0)
    ind_df["ind_amt_ratio_prev"] = gi["ind_amt_ratio_mean"].shift(1).fillna(1.0)
    ind_df["ind_amt_share_2d_chg"] = (gi["ind_amt_share_bps"].shift(1) - gi["ind_amt_share_bps"].shift(3)).fillna(0.0)
    ind_df["_s1_ret"] = gi["ind_ret_ew"].shift(1)
    gi = ind_df.groupby("industry", sort=False)
    ind_df["ind_ret_5d_prev"] = gi["_s1_ret"].rolling(5, min_periods=1).apply(lambda x: np.prod(1.0 + x) - 1.0, raw=True).fillna(0.0).to_numpy(np.float64)
    ind_df["ind_ret_10d_prev"] = gi["_s1_ret"].rolling(10, min_periods=1).apply(lambda x: np.prod(1.0 + x) - 1.0, raw=True).fillna(0.0).to_numpy(np.float64)

    # Catalyst waves in [T-10..T-1]: pos_burst_60d >= 1.5 & positive industry ret & volume expansion
    ind_df["_w_hit"] = ((ind_df["pos_burst_60d"] >= 1.5) & (ind_df["ind_ret_ew"] > 0) & (ind_df["ind_amt_ratio_mean"] >= 1.05)).astype(np.float64)
    ind_df["_s1_whit"] = ind_df.groupby("industry", sort=False)["_w_hit"].shift(1)
    ind_df["ind_waves_10d"] = ind_df.groupby("industry", sort=False)["_s1_whit"].rolling(10, min_periods=1).sum().fillna(0.0).to_numpy(np.float64)
    ind_df["pos_burst_60d_prev"] = gi["pos_burst_60d"].shift(1).fillna(0.0)
    ind_df["spiral_break_flag"] = (
        ((ind_df["ind_ret_5d_prev"] >= 0.06) | (ind_df["ind_ret_10d_prev"] >= 0.12))
        & ((ind_df["pos_burst_60d"] >= 1.5) | (ind_df["pos_burst_60d_prev"] >= 1.5))
        & (
            ((ind_df["ind_ret_1d_prev"] < 0.0) & (ind_df["ind_amt_ratio_prev"] >= 1.15))
            | (ind_df["ind_intra_1d_prev"] < -0.01)
            | (ind_df["ind_money_confirm_5d"] < 0.0)
        )
    )
    ind_df["layer"] = layer_name
    keep_cols = [
        "dt", "layer", "industry", "n_stk",
        "ind_msg_cnt", "ind_pos_wt", "ind_solid_wt", "ind_flaky_wt", "ind_risk_wt",
        "ind_share_pos", "ind_share_solid", "ind_share_flaky", "ind_share_risk",
        "solid_ewma_3d", "solid_ewma_7d", "solid_ewma_15d", "solid_pts_ewma_7d", "pos_ewma_7d",
        "flaky_ratio_5d", "solid_to_flaky_5d", "noise_burst_60d", "solid_burst_60d", "pos_burst_60d",
        "ind_money_confirm_5d", "ind_money_confirm_10d", "ind_money_intra_5d", "ind_money_intra_10d",
        "ind_money_vol_5d", "ind_money_vol_10d", "ind_money_t1_5d", "ind_money_t1_10d",
        "ind_ret_1d_prev", "ind_ret_5d_prev", "ind_ret_10d_prev", "ind_amt_ratio_prev", "ind_amt_share_2d_chg",
        "ind_waves_10d", "spiral_break_flag",
    ]
    out = ind_df.loc[ind_df["dt"] >= "2025-02-13", keep_cols].reset_index(drop=True)
    return out


def compute_rd049_states(df_panel: pd.DataFrame, cal_dates: list[str], max_dt: str) -> pd.DataFrame:
    """Load causal RD049 T-1 2D regime up to 2026-11-25, and extend cleanly to max_dt offline."""
    reg = pd.read_parquet(RD049_CACHE / "rd049_daily_regime_pit.parquet")
    reg["dt"] = reg["trade_date"].astype(str).str[:10]
    reg = reg[reg["dt"] <= max_dt].copy()
    x_ma20 = np.clip((-1.0 - reg["gz_vs_ma20_t1"].fillna(0.0)) / 5.5, 0.0, 1.0)
    x_dd20 = np.clip((-3.0 - reg["gz_dd20_t1"].fillna(0.0)) / 8.5, 0.0, 1.0)
    x_r5 = np.clip((-1.5 - reg["gz_r5_t1"].fillna(0.0)) / 5.5, 0.0, 1.0)
    x_r10 = np.clip((-2.0 - reg["gz_r10_t1"].fillna(0.0)) / 7.5, 0.0, 1.0)
    x_med5 = np.clip((-1.5 - reg["alla_med_r5_t1"].fillna(0.0)) / 5.0, 0.0, 1.0)
    reg["rd049_X"] = (0.25 * x_ma20 + 0.25 * x_dd20 + 0.20 * x_r5 + 0.15 * x_r10 + 0.15 * x_med5) * 100.0
    y_prm = np.clip((0.40 - reg["hb2_promo_t1"].fillna(0.40)) / 0.22, 0.0, 1.0)
    y_dbm = np.clip((reg["L1_duanban_damian_t1"].fillna(15.0) - 15.0) / 25.0, 0.0, 1.0)
    y_pb = np.clip((-2.0 - reg["pb_hb2_fail_open_t1"].fillna(-2.0)) / 4.0, 0.0, 1.0)
    y_zb = np.clip((reg["zb_rate_t1"].fillna(30.0) - 30.0) / 16.0, 0.0, 1.0)
    y_dt = np.clip((reg["dt_cnt_t1"].fillna(5.0) - 5.0) / 15.0, 0.0, 1.0)
    reg["rd049_Y"] = (0.20 * y_prm + 0.20 * y_dbm + 0.20 * y_pb + 0.20 * y_zb + 0.20 * y_dt) * 100.0
    reg["rd049_R_union"] = 100.0 * (1.0 - (1.0 - reg["rd049_X"] / 100.0) * (1.0 - reg["rd049_Y"] / 100.0))
    reg["is_red_floor"] = (
        (reg["gz_dd20_t1"] <= -13.5) | (reg["gz_r10_t1"] <= -11.5) | (reg["gz_r5_t1"] <= -8.5)
    ).fillna(False)

    def _cls(r):
        if r["is_red_floor"]:
            return "L5_红灯地板"
        if r["rd049_X"] >= 42.0:
            return "L4_深黄主跌"
        if r["rd049_X"] >= 20.0:
            return "L3_浅黄预警"
        if r["rd049_Y"] >= 42.0:
            return "L2_绿灯内杀"
        return "L1_纯绿畅通"

    reg["rd049_light5"] = reg.apply(_cls, axis=1)
    out = reg[["dt", "rd049_X", "rd049_Y", "rd049_R_union", "rd049_light5"]].copy()
    # Fill any tail dates (>2026-11-25) cleanly from offline sz399303 + panel
    miss = [d for d in cal_dates if d >= "2025-02-13" and d not in set(out["dt"])]
    if miss:
        gz_close, _ = load_index_series("sz399303", cal_dates)
        gz_s = pd.Series(gz_close, index=cal_dates)
        ma20 = gz_s.rolling(20, min_periods=1).mean()
        pk20 = gz_s.rolling(20, min_periods=1).max()
        r5 = (gz_s / gz_s.shift(5) - 1.0) * 100.0
        r10 = (gz_s / gz_s.shift(10) - 1.0) * 100.0
        dd20 = (gz_s / pk20 - 1.0) * 100.0
        vs20 = (gz_s / ma20 - 1.0) * 100.0
        dt_cnt = df_panel.groupby("dt")["is_dt_exact"].sum().reindex(cal_dates).fillna(0.0)
        extra_rows = []
        for d in miss:
            i = cal_dates.index(d)
            if i == 0:
                continue
            p = cal_dates[i - 1]
            xv = (
                0.25 * np.clip((-1.0 - vs20.loc[p]) / 5.5, 0.0, 1.0)
                + 0.25 * np.clip((-3.0 - dd20.loc[p]) / 8.5, 0.0, 1.0)
                + 0.20 * np.clip((-1.5 - r5.loc[p]) / 5.5, 0.0, 1.0)
                + 0.15 * np.clip((-2.0 - r10.loc[p]) / 7.5, 0.0, 1.0)
                + 0.15 * np.clip((-1.5 - r5.loc[p]) / 5.0, 0.0, 1.0)
            ) * 100.0
            yv = np.clip((dt_cnt.loc[p] - 5.0) / 15.0, 0.0, 1.0) * 20.0
            ru = 100.0 * (1.0 - (1.0 - xv / 100.0) * (1.0 - yv / 100.0))
            red = bool(dd20.loc[p] <= -13.5 or r10.loc[p] <= -11.5 or r5.loc[p] <= -8.5)
            l5 = "L5_红灯地板" if red else ("L4_深黄主跌" if xv >= 42.0 else ("L3_浅黄预警" if xv >= 20.0 else "L1_纯绿畅通"))
            extra_rows.append({"dt": d, "rd049_X": float(xv), "rd049_Y": float(yv), "rd049_R_union": float(ru), "rd049_light5": l5})
        if extra_rows:
            out = pd.concat([out, pd.DataFrame(extra_rows)], ignore_index=True)
    return out


def build_macro_ts(df_panel: pd.DataFrame, ov: pd.DataFrame, zday_stk: pd.DataFrame, cal_dates: list[str], max_dt: str) -> pd.DataFrame:
    """Build daily market-wide ZSXQ thermometer strictly PIT (<= T 09:25)."""
    # 1) Daily ZSXQ overnight post counts & composition
    ov_agg = ov.groupby("dt", as_index=False).agg(
        mkt_msg_cnt=("topic_hash", "count"),
        mkt_tk_msg_cnt=("n_tk", lambda s: int((s > 0).sum())),
        mkt_solid_cnt=("is_solid", "sum"),
        mkt_flaky_cnt=("is_flaky", "sum"),
        mkt_risk_cnt=("is_risk", "sum"),
        mkt_hype_cnt=("is_hype", "sum"),
        mkt_core_cnt=("is_core_cat", "sum"),
    )
    use_dts = [d for d in cal_dates if d >= "2025-02-01"]
    m = pd.DataFrame({"dt": use_dts}).merge(ov_agg, on="dt", how="left")
    for c in ["mkt_msg_cnt", "mkt_tk_msg_cnt", "mkt_solid_cnt", "mkt_flaky_cnt", "mkt_risk_cnt", "mkt_hype_cnt", "mkt_core_cnt"]:
        m[c] = m[c].fillna(0.0)

    denom = np.maximum(m["mkt_msg_cnt"], 1.0)
    m["mkt_solid_share_1d"] = m["mkt_solid_cnt"] / denom
    m["mkt_flaky_share_1d"] = m["mkt_flaky_cnt"] / denom
    m["mkt_risk_share_1d"] = m["mkt_risk_cnt"] / denom
    m["mkt_hype_share_1d"] = m["mkt_hype_cnt"] / denom
    m["mkt_solid_flaky_ratio_1d"] = m["mkt_solid_cnt"] / np.maximum(m["mkt_flaky_cnt"], 1.0)
    m["mkt_solid_flaky_ratio_5d"] = (
        m["mkt_solid_cnt"].rolling(5, min_periods=1).sum()
        / np.maximum(m["mkt_flaky_cnt"].rolling(5, min_periods=1).sum(), 1.0)
    )
    m["mkt_risk_share_3d"] = (
        m["mkt_risk_cnt"].rolling(3, min_periods=1).sum()
        / np.maximum(m["mkt_msg_cnt"].rolling(3, min_periods=1).sum(), 1.0)
    )

    for src, zout in [
        ("mkt_msg_cnt", "mkt_burst_z60"),
        ("mkt_tk_msg_cnt", "mkt_tk_burst_z60"),
        ("mkt_hype_share_1d", "mkt_hype_z60"),
        ("mkt_risk_share_1d", "mkt_risk_z60"),
    ]:
        mu60 = m[src].shift(1).rolling(60, min_periods=5).mean()
        sd60 = m[src].shift(1).rolling(60, min_periods=5).std().fillna(1.0)
        m[zout] = ((m[src] - mu60) / np.maximum(sd60, 1e-6)).fillna(0.0)

    # 2) Market News-Acceptance Rate (overnight core-catalyst stocks realized on closed days <= T-1 / <= T-2)
    sub = df_panel[df_panel["dt"] >= "2025-02-01"].merge(zday_stk, on=["dt", "c6"], how="inner")
    sub = sub[sub["w_core_cat"] > 0].copy()
    sub["t1_ret"] = sub["stk_t1_ret"]
    sub["_ret_hit"] = (sub["ret"] > 0).astype(np.float64)
    sub["_intra_hit"] = (sub["intraday_ret"] > 0).astype(np.float64)
    sub["_t1_hit"] = np.where(sub["t1_ret"].notna(), (sub["t1_ret"] > 0).astype(np.float64), np.nan)
    acc = sub.groupby("dt", as_index=False).agg(
        cat_n=("c6", "count"),
        cat_ret_mean=("ret", "mean"),
        cat_ret_wr=("_ret_hit", "mean"),
        cat_intra_mean=("intraday_ret", "mean"),
        cat_intra_wr=("_intra_hit", "mean"),
        cat_t1_mean=("t1_ret", "mean"),
        cat_t1_wr=("_t1_hit", "mean"),
    )
    m = m.merge(acc, on="dt", how="left")
    for w in (3, 5):
        m[f"mkt_accept_wr_{w}d"] = m["cat_ret_wr"].shift(1).rolling(w, min_periods=1).mean().fillna(0.5)
        m[f"mkt_accept_ret_{w}d"] = m["cat_ret_mean"].shift(1).rolling(w, min_periods=1).mean().fillna(0.0)
        m[f"mkt_accept_intra_wr_{w}d"] = m["cat_intra_wr"].shift(1).rolling(w, min_periods=1).mean().fillna(0.5)
        m[f"mkt_accept_intra_ret_{w}d"] = m["cat_intra_mean"].shift(1).rolling(w, min_periods=1).mean().fillna(0.0)
        # Strictly closed d <= T-2 (since d -> d+1 closes at T-1!)
        m[f"mkt_accept_t1_wr_{w}d"] = m["cat_t1_wr"].shift(2).rolling(w, min_periods=1).mean().fillna(0.5)
        m[f"mkt_accept_t1_ret_{w}d"] = m["cat_t1_mean"].shift(2).rolling(w, min_periods=1).mean().fillna(0.0)

    # 3) Lagged (T-1) market breadth, promo rates, CSI300, CSI1000, and RD049
    hyg = (~df_panel["is_st"]) & (df_panel["listed_days"] > 5)
    p_hyg = df_panel[hyg]
    mkt_d = p_hyg.groupby("dt", as_index=False).agg(
        mkt_ew_ret=("ret", "mean"),
        mkt_zt_cnt=("is_zt", "sum"),
        mkt_dt_cnt=("is_dt_exact", "sum"),
    )
    p12 = p_hyg[(~p_hyg["is_20cm"]) & (p_hyg["prev_streak"] == 1) & (~p_hyg["is_yizi_open"])]
    pr12 = p12.groupby("dt")["is_zt"].mean().rename("promo_1to2")
    p23 = p_hyg[(~p_hyg["is_20cm"]) & (p_hyg["prev_streak"] == 2) & (~p_hyg["is_yizi_open"])]
    pr23 = p23.groupby("dt")["is_zt"].mean().rename("promo_2to3")
    mkt_d = mkt_d.merge(pr12, on="dt", how="left").merge(pr23, on="dt", how="left")
    m = m.merge(mkt_d, on="dt", how="left")

    _, c300_ret = load_index_series("sh000300", use_dts)
    _, c1k_ret = load_index_series("sh000852", use_dts)
    m["csi300_ret"] = c300_ret
    m["csi1000_ret"] = c1k_ret
    for col in ("mkt_ew_ret", "mkt_zt_cnt", "mkt_dt_cnt", "promo_1to2", "promo_2to3", "csi300_ret", "csi1000_ret"):
        m[f"{col}_t1"] = m[col].shift(1)
    # Drop day-T realized market cols so macro table ONLY contains <= T 09:25 PIT predictors!
    m.drop(columns=[
        "cat_n", "cat_ret_mean", "cat_ret_wr", "cat_intra_mean", "cat_intra_wr", "cat_t1_mean", "cat_t1_wr",
        "mkt_ew_ret", "mkt_zt_cnt", "mkt_dt_cnt", "promo_1to2", "promo_2to3", "csi300_ret", "csi1000_ret",
    ], inplace=True)

    rd = compute_rd049_states(df_panel, cal_dates, max_dt)
    m = m.merge(rd, on="dt", how="left")
    out = m[m["dt"] >= "2025-02-13"].reset_index(drop=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-dt", default="2026-12-03")
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    max_dt = args.max_dt
    sfx = f"_{args.suffix}" if args.suffix else ""
    print(f"[step1] Building strictly PIT caches up to {max_dt} (suffix='{sfx}')...")
    df_panel = load_market_panel("2024-09-01", max_dt)
    cal_dates = sorted(df_panel["dt"].unique().tolist())

    # KPL strictly <= T-1 rolling map
    kpl_map = load_kpl_rolling_map(cal_dates, max_dt, win=20)
    df_panel = df_panel.merge(kpl_map, on=["dt", "c6"], how="left")

    # Overnight ZSXQ strictly parsed_time < dt 09:25
    ov, exp = score_zsxq_overnight(max_dt)
    exp["msg_cnt"] = 1.0
    zday_stk = exp.groupby(["dt", "c6"], as_index=False)[
        ["w_pos_cat", "w_solid", "w_flaky", "w_risk", "w_solid_pts", "w_core_cat", "msg_cnt"]
    ].sum()

    sw2_ts = build_industry_ts_for_layer(df_panel, zday_stk, "sw2", "SW2", cal_dates)
    kpl_ts = build_industry_ts_for_layer(df_panel, zday_stk, "kpl_plate", "KPL_THEME", cal_dates)
    ind_ts = pd.concat([sw2_ts, kpl_ts], ignore_index=True)
    assert_no_forbidden(ind_ts, "zsxq_industry_ts_pit")

    macro_ts = build_macro_ts(df_panel, ov, zday_stk, cal_dates, max_dt)
    assert_no_forbidden(macro_ts, "zsxq_macro_ts_pit")

    cache_dir = OUT_DIR / "_cache"
    ind_ts.to_parquet(cache_dir / f"zsxq_industry_ts_pit{sfx}.parquet", index=False)
    macro_ts.to_parquet(cache_dir / f"zsxq_macro_ts_pit{sfx}.parquet", index=False)
    if not sfx:
        panel_out = df_panel[df_panel["dt"] >= "2025-02-01"].drop(columns=["stk_t1_ret"]).copy()
        assert_no_forbidden(panel_out, "market_panel_pit")
        panel_out.to_parquet(cache_dir / "market_panel_pit.parquet", index=False)

    print(f"[step1] Saved industry_ts{sfx}: rows={len(ind_ts)}, SW2={len(sw2_ts)}, KPL={len(kpl_ts)}")
    print(f"[step1] Saved macro_ts{sfx}: rows={len(macro_ts)}, cols={len(macro_ts.columns)}")


if __name__ == "__main__":
    main()
