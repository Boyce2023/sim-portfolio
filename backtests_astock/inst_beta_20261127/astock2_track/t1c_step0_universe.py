#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Module 1C Step 0 (Subprocess-Isolated < 1.5 GB Peak RSS):
Build Strictly PIT Tradable A-Share Universe (2015-01-05 .. cutoff):
- Merges a_daily.parquet + a_delisted_daily.parquet + bj_daily.parquet + bj_daily_patch_20260909_20261126.parquet
- Preserves BJ 2026-09-08..09-09 qfq seam without touching <= 2026-09-08 (zero truncation drift)
- Verifies oshare unit (600519 & 300750 mcap = close * oshare / 1e8 in 亿元)
- Attaches SW2021+SW2014 PIT industry, US supply chain id, T-1 close/oshare/mcap/momentum/drawdown, and executable fwd returns
"""
import argparse
import gc
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TRACK_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track")
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))

import t1c_common as cm

N_SHARDS = 16


def _worker_pass1_split(cutoff: str, shard_dir_s: str, meta_path_s: str) -> None:
    shard_dir = Path(shard_dir_s)
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    cutoff_ts = pd.Timestamp(cutoff)
    start_ts = pd.Timestamp("2013-06-01")  # extra lookback for 500d/250d highs
    bj_start_ts = pd.Timestamp("2021-09-01")
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "qfq_factor"]

    first_dt_map: dict[str, str] = {}
    cal_set: set[str] = set()
    writers: list[pq.ParquetWriter | None] = [None] * N_SHARDS

    # Check BJ patch qfq seam factor on 2026-09-09 so <= 2026-09-08 remains 100% untouched
    bj_patch_qfq0909: dict[str, float] = {}
    bj_patch_path = cm.PATCH_DIR / "bj_daily_patch_20260909_20261126.parquet"
    if cutoff >= "2026-09-09" and bj_patch_path.exists():
        bjp = pd.read_parquet(bj_patch_path, columns=["date", "ticker", "qfq_factor"])
        bjp_first = bjp.sort_values(["ticker", "date"]).drop_duplicates("ticker", keep="first")
        for tk, qf in zip(bjp_first["ticker"], bjp_first["qfq_factor"]):
            bj_patch_qfq0909[str(tk)] = float(qf) if pd.notna(qf) and qf > 0 else 1.0
        del bjp, bjp_first

    sources = [
        (cm.DATA_DIR / "cn_hk_price_db/a_daily.parquet", 0, 0, start_ts, False),
        (cm.DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", 1, 0, start_ts, False),
        (cm.DATA_DIR / "cn_hk_price_db/bj_daily.parquet", 0, 1, bj_start_ts, False),
    ]
    if cutoff >= "2026-09-09" and bj_patch_path.exists():
        sources.append((bj_patch_path, 0, 1, pd.Timestamp("2026-09-09"), True))

    oshare_checks = {}

    for fp, src_prio, is_bj, min_ts, is_bj_patch in sources:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=250_000, columns=cols):
            df = batch.to_pandas()
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] <= cutoff_ts]
            if df.empty:
                continue
            if is_bj_patch:
                # Rescale patch adj_close by qfq_factor on 2026-09-09 so 09-08 -> 09-09 has 0 step while keeping <= 09-08 untouched
                scale = df["ticker"].map(bj_patch_qfq0909).fillna(1.0).to_numpy(dtype=np.float64)
                df["adj_close"] = df["adj_close"].to_numpy(dtype=np.float64) * scale

            df["c6"] = df["ticker"].astype(str).str.slice(0, 6)

            # Audit 600519 & 300750 oshare unit at latest available row
            for chk_code in ("600519", "300750"):
                sub_chk = df[df["c6"] == chk_code]
                if not sub_chk.empty:
                    r_last = sub_chk.sort_values("date").iloc[-1]
                    oshare_checks[chk_code] = {
                        "date": r_last["date"].strftime("%Y-%m-%d"),
                        "close": float(r_last["close"]),
                        "oshare": float(r_last["oshare"]),
                        "mcap_yi": round(float(r_last["close"] * r_last["oshare"] / 1e8), 2),
                    }

            mins = df.groupby("c6")["date"].min()
            for c6, d in mins.items():
                ds = d.strftime("%Y-%m-%d")
                if c6 not in first_dt_map or ds < first_dt_map[c6]:
                    first_dt_map[c6] = ds

            df = df[df["date"] >= min_ts]
            if df.empty:
                continue
            df["dt"] = df["date"].dt.strftime("%Y-%m-%d")
            if is_bj == 0:
                cal_set.update(df["dt"].unique())

            df = df.drop(columns=["date", "ticker", "qfq_factor"])
            df["src_prio"] = np.int8(src_prio)
            df["is_bj"] = np.int8(is_bj)
            for fc in ("open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn"):
                df[fc] = df[fc].astype(np.float64 if fc in ("adj_close", "oshare", "amount") else np.float32)

            c6_num = pd.to_numeric(df["c6"], errors="coerce").fillna(0).astype(np.int64) % N_SHARDS
            for sid in range(N_SHARDS):
                sub = df[c6_num == sid]
                if sub.empty:
                    continue
                tbl = pa.Table.from_pandas(sub, preserve_index=False)
                if writers[sid] is None:
                    writers[sid] = pq.ParquetWriter(shard_dir / f"shard_{sid}.parquet", tbl.schema, compression="snappy")
                writers[sid].write_table(tbl)
            del df
            pa.default_memory_pool().release_unused()

    for w in writers:
        if w is not None:
            w.close()
    cal_dates = sorted(cal_set)
    with open(meta_path_s, "w", encoding="utf-8") as f:
        json.dump({"first_dt_map": first_dt_map, "cal_dates": cal_dates, "oshare_checks": oshare_checks}, f)
    cm.check_mem_guard("Step0 Pass1 split")


def build_pit_st_events(cutoff: str, cal_dates: np.ndarray) -> pd.DataFrame:
    import sqlite3
    events = []
    conn = sqlite3.connect(f"file:{cm.DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    rows = conn.execute(
        """SELECT sec_code, sec_name, title, pub_datetime_cst
           FROM notices
           WHERE substr(pub_datetime_cst, 1, 10) <= ?
             AND (sec_name LIKE '%ST%' OR title LIKE '%风险警示%' OR title LIKE '%摘帽%' OR title LIKE '%退市%')""",
        (cutoff,),
    ).fetchall()
    conn.close()
    if rows:
        df_n = pd.DataFrame(rows, columns=["c6", "sec_name", "title", "pub_dt"])
        df_n["c6"] = df_n["c6"].astype(str).str.zfill(6)
        df_n["avail_idx"] = _map_pub_dt_to_avail_idx(df_n["pub_dt"].to_numpy(), cal_dates)
        df_n = df_n[df_n["avail_idx"] < len(cal_dates)]
        is_st_name = df_n["sec_name"].fillna("").str.contains("ST", regex=False)
        is_revoke = df_n["title"].fillna("").str.contains("撤销.*风险警示|摘帽", regex=True) & (~is_st_name)
        is_impose = df_n["title"].fillna("").str.contains("实施.*风险警示|实施退市风险警示", regex=True) | is_st_name
        df_n["st_flag"] = np.where(is_impose, 1, np.where(is_revoke, 0, -1))
        df_n = df_n[df_n["st_flag"] >= 0][["c6", "avail_idx", "st_flag"]]
        events.append(df_n)

    rt = pd.read_parquet(cm.DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet")
    rt["pub_dt"] = rt["pub_datetime_cst"].astype(str)
    rt = rt[rt["pub_dt"].str.slice(0, 10) <= cutoff]
    if not rt.empty:
        rt["c6"] = rt["sec_code"].astype(str).str.zfill(6)
        rt["avail_idx"] = _map_pub_dt_to_avail_idx(rt["pub_dt"].to_numpy(), cal_dates)
        rt = rt[rt["avail_idx"] < len(cal_dates)]
        t_head = rt["title"].fillna("").str.split(":").str[0]
        is_st = t_head.str.contains("ST", regex=False) | rt["title"].fillna("").str.contains("实施.*风险警示", regex=True)
        rt_sub = rt[is_st][["c6", "avail_idx"]].copy()
        rt_sub["st_flag"] = 1
        events.append(rt_sub)

    kpl_rows = []
    for kp in (cm.DATA_DIR / "kpl_plates_2016_2021.jsonl", cm.DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"):
        if not kp.exists():
            continue
        with open(kp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt = str(obj.get("date", ""))[:10]
                if dt > cutoff or dt < "2014-01-01":
                    continue
                for pl in obj.get("plates", []):
                    for st in pl.get("stocks", []):
                        if isinstance(st, list) and len(st) >= 2:
                            nm = str(st[1])
                            if "ST" in nm or "退" in nm:
                                kpl_rows.append((str(st[0]).zfill(6), f"{dt} 15:30:00", 1))
    if kpl_rows:
        df_k = pd.DataFrame(kpl_rows, columns=["c6", "pub_dt", "st_flag"]).drop_duplicates()
        df_k["avail_idx"] = _map_pub_dt_to_avail_idx(df_k["pub_dt"].to_numpy(), cal_dates)
        df_k = df_k[df_k["avail_idx"] < len(cal_dates)][["c6", "avail_idx", "st_flag"]]
        events.append(df_k)

    if not events:
        return pd.DataFrame(columns=["c6", "date_idx", "st_flag"])
    ev = pd.concat(events, ignore_index=True)
    ev = ev.groupby(["c6", "avail_idx"], as_index=False)["st_flag"].max()
    return ev.rename(columns={"avail_idx": "date_idx"}).sort_values(["c6", "date_idx"])


def _map_pub_dt_to_avail_idx(pub_dt_arr: np.ndarray, cal_dates: np.ndarray) -> np.ndarray:
    n = len(pub_dt_arr)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    s = pd.Series(pub_dt_arr, dtype="string").fillna("")
    d_part = s.str.slice(0, 10).to_numpy(dtype=str)
    t_part = s.str.slice(11, 19).fillna("00:00:00").to_numpy(dtype=str)
    t_part = np.where(np.char.str_len(t_part) < 5, "00:00:00", t_part)
    pos_left = np.searchsorted(cal_dates, d_part, side="left")
    pos_right = np.searchsorted(cal_dates, d_part, side="right")
    is_trd_day = (pos_left < len(cal_dates)) & (cal_dates[np.minimum(pos_left, len(cal_dates) - 1)] == d_part)
    before_0920 = t_part < "09:20:00"
    return np.where(is_trd_day & before_0920, pos_left, pos_right).astype(np.int32)


def load_benchmark_returns(cal_dates: np.ndarray, cutoff: str) -> pd.DataFrame:
    idx_df = pd.read_parquet(cm.ROOT / "output/csrc_policy_100factors_20261114/national_team/v3_cache/indices_to_20261124.parquet")
    idx_df["dt"] = pd.to_datetime(idx_df["date"]).dt.strftime("%Y-%m-%d")
    idx_df = idx_df[idx_df["dt"] <= cutoff]

    etf = pd.read_parquet(cm.SIM / "backtests_astock2/rd050_etf_auction_6strat_20261127/etf_pit_daily.parquet")
    etf = etf[etf["dt"] <= cutoff]

    p1 = pd.read_parquet(cm.ROOT / "output/china_policy_macro_rd027_20261125/data_pillars/pillar1_market_breadth_daily.parquet",
                         columns=["date", "csi300_close", "csi500_close"])
    p1["dt"] = pd.to_datetime(p1["date"]).dt.strftime("%Y-%m-%d")
    p1 = p1[p1["dt"] <= cutoff].set_index("dt")

    out = pd.DataFrame({"dt": cal_dates})
    for name, sym, etf_code, p1_col in [
        ("csi300", "sh000300", "510300", "csi300_close"),
        ("csi500", "sh000905", "510500", "csi500_close"),
    ]:
        sub_i = idx_df[idx_df["symbol"] == sym][["dt", "open", "close"]].drop_duplicates("dt").set_index("dt")
        sub_e = etf[etf["code"] == etf_code][["dt", "open_qfq", "close_qfq"]].drop_duplicates("dt").set_index("dt")
        op = np.full(len(cal_dates), np.nan, dtype=np.float64)
        cl = np.full(len(cal_dates), np.nan, dtype=np.float64)
        for i, d in enumerate(cal_dates):
            if d in sub_i.index:
                op[i] = float(sub_i.loc[d, "open"]); cl[i] = float(sub_i.loc[d, "close"])
            elif d in p1.index and pd.notna(p1.loc[d, p1_col]):
                cl[i] = float(p1.loc[d, p1_col])
                op[i] = cl[i - 1] if i > 0 and np.isfinite(cl[i - 1]) else cl[i]
            elif d in sub_e.index and i > 0 and np.isfinite(cl[i - 1]):
                prev_d = cal_dates[i - 1]
                if prev_d in sub_e.index:
                    e_prev_c = float(sub_e.loc[prev_d, "close_qfq"])
                    op[i] = cl[i - 1] * (float(sub_e.loc[d, "open_qfq"]) / e_prev_c)
                    cl[i] = cl[i - 1] * (float(sub_e.loc[d, "close_qfq"]) / e_prev_c)
        for h in (5, 10, 20, 60):
            cl_fut = pd.Series(cl).shift(-(h - 1)).to_numpy(dtype=np.float64)
            out[f"{name}_fwd_{h}d"] = (cl_fut / op - 1.0).astype(np.float32)
    return out


def _worker_pass2_shards(cutoff: str, shard_dir_s: str, meta_path_s: str, pre_path_s: str) -> None:
    meta = json.load(open(meta_path_s, encoding="utf-8"))
    first_dt_map = meta["first_dt_map"]
    cal_dates = np.array(meta["cal_dates"], dtype=str)
    dt_to_idx = {d: i for i, d in enumerate(cal_dates)}

    st_ev = build_pit_st_events(cutoff, cal_dates)
    bench = load_benchmark_returns(cal_dates, cutoff)
    sw_df, csrc_df, vocab = cm.load_pit_industries(cutoff)

    sw_df["date_idx"] = np.searchsorted(cal_dates, sw_df["start_date"].to_numpy(dtype=str), side="left").astype(np.int32)
    sw_df["sw1_id"] = sw_df["sw1"].map(vocab["sw1_to_id"]).fillna(-1).astype(np.int16)
    sw_df["sw2_id"] = sw_df["sw2"].map(vocab["sw2_to_id"]).fillna(-1).astype(np.int16)
    sw_df["sw3_id"] = sw_df["sw3"].map(vocab["sw3_to_id"]).fillna(-1).astype(np.int16)
    sw_df["us_chain_id"] = [cm.map_sw_to_us_chain(s1, s2) for s1, s2 in zip(sw_df["sw1"], sw_df["sw2"])]
    sw_df["us_chain_id"] = sw_df["us_chain_id"].astype(np.int8)

    csrc_df["date_idx"] = np.searchsorted(cal_dates, csrc_df["start_dt"].to_numpy(dtype=str), side="left").astype(np.int32)
    csrc_df["csrc_id"] = csrc_df["csrc_prefix"].map(vocab["csrc_to_id"]).fillna(-1).astype(np.int16)

    shard_dir = Path(shard_dir_s)
    writer = None
    for sid in range(N_SHARDS):
        sp = shard_dir / f"shard_{sid}.parquet"
        if not sp.exists():
            continue
        df = pd.read_parquet(sp)
        df = df.sort_values(["c6", "dt", "src_prio"]).drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)
        df = df.drop(columns=["src_prio"])
        df["date_idx"] = df["dt"].map(dt_to_idx).astype(np.int32)

        g = df.groupby("c6", sort=False)
        df["oshare"] = g["oshare"].ffill()
        df["mcap_yi"] = (df["close"] * df["oshare"] / 1e8).astype(np.float32)
        df["amt_yi"] = (df["amount"] / 1e8).astype(np.float32)

        ratio_adj = (df["adj_close"] / df["close"].replace(0, np.nan)).astype(np.float64)
        df["adj_open"] = (df["open"] * ratio_adj).astype(np.float64)
        df["adj_high"] = (df["high"] * ratio_adj).astype(np.float64)
        adj_c = df["adj_close"].astype(np.float64)
        adj_h = df["adj_high"]

        ret1 = g["adj_close"].pct_change(fill_method=None).astype(np.float32)
        ret5 = (adj_c / g["adj_close"].shift(5) - 1.0).astype(np.float32)
        ret20 = (adj_c / g["adj_close"].shift(20) - 1.0).astype(np.float32)
        ret60 = (adj_c / g["adj_close"].shift(60) - 1.0).astype(np.float32)
        ret120 = (adj_c / g["adj_close"].shift(120) - 1.0).astype(np.float32)
        ret250 = (adj_c / g["adj_close"].shift(250) - 1.0).astype(np.float32)

        amt5 = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=1).mean()).astype(np.float32)
        amt20 = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=5).mean()).astype(np.float32)
        turn20 = g["turn"].transform(lambda s: s.rolling(20, min_periods=5).mean()).astype(np.float32)
        ma20 = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype(np.float64)
        ma200 = g["adj_close"].transform(lambda s: s.rolling(200, min_periods=100).mean()).astype(np.float64)
        hi250 = adj_h.groupby(df["c6"], sort=False).transform(lambda s: s.rolling(250, min_periods=60).max()).astype(np.float64)
        hi500 = adj_h.groupby(df["c6"], sort=False).transform(lambda s: s.rolling(500, min_periods=120).max()).astype(np.float64)

        is_20cm = df["c6"].str.startswith(("300", "301", "302", "688", "689")).astype(np.int8)
        is_cyb = df["c6"].str.startswith(("300", "301", "302")).astype(np.int8)
        is_kcb = df["c6"].str.startswith(("688", "689")).astype(np.int8)
        is_bj = df["is_bj"].astype(np.int8)
        lim_pct = np.where(is_bj == 1, 0.295, np.where(is_20cm == 1, 0.195, 0.095))
        is_zt_raw = ((ret1 >= lim_pct) & (df["close"] >= df["high"] - 1e-6)).astype(np.int8)

        # D15: open limit-up locked on T day (for audit / tradable check)
        prev_c = g["close"].shift(1).astype(np.float64)
        open_ret_t = (df["open"].astype(np.float64) / prev_c.replace(0, np.nan) - 1.0)
        df["is_open_zt_t"] = ((open_ret_t >= lim_pct) & (df["low"] >= df["high"] - 1e-6)).astype(np.int8)

        df["close_t1"] = g["close"].shift(1).astype(np.float32)
        df["oshare_t1"] = g["oshare"].shift(1).astype(np.float64)
        df["mcap_yi_t1"] = g["mcap_yi"].shift(1).astype(np.float32)
        df["amt_yi_t1"] = g["amt_yi"].shift(1).astype(np.float32)
        df["amt5_yi_t1"] = amt5.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["amt20_yi_t1"] = amt20.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["turn_t1"] = g["turn"].shift(1).astype(np.float32)
        df["turn20_t1"] = turn20.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_1d_t1"] = ret1.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_5d_t1"] = ret5.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_20d_t1"] = ret20.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_60d_t1"] = ret60.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_120d_t1"] = ret120.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_250d_t1"] = ret250.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["dist_52w_hi_t1"] = (adj_c / hi250.replace(0, np.nan) - 1.0).groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["dist_2y_hi_t1"] = (adj_c / hi500.replace(0, np.nan) - 1.0).groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["above_ma20_t1"] = (adj_c > ma20).astype(np.int8).groupby(df["c6"], sort=False).shift(1).fillna(0).astype(np.int8)
        df["below_ma200_t1"] = (adj_c < ma200).astype(np.int8).groupby(df["c6"], sort=False).shift(1).fillna(0).astype(np.int8)
        df["is_zt_t1"] = is_zt_raw.groupby(df["c6"], sort=False).shift(1).fillna(0).astype(np.int8)
        df["is_20cm"] = is_20cm; df["is_cyb"] = is_cyb; df["is_kcb"] = is_kcb; df["is_bj"] = is_bj

        first_dt_s = pd.to_datetime(df["c6"].map(first_dt_map))
        cur_dt_s = pd.to_datetime(df["dt"])
        df["list_cal_days"] = (cur_dt_s - first_dt_s).dt.days.astype(np.int32)
        bar_in_win = g.cumcount().astype(np.int32)
        pre_2013 = df["c6"].map(first_dt_map) < "2013-06-01"
        df["list_days_t1"] = np.where(pre_2013, (df["list_cal_days"] * 0.66).astype(np.int32), bar_in_win).astype(np.int32)

        for h in (5, 10, 20, 60):
            fut_c = g["adj_close"].shift(-(h - 1)).astype(np.float64)
            df[f"fwd_ret_{h}d"] = (fut_c / df["adj_open"].replace(0, np.nan) - 1.0).astype(np.float32)

        df["is_tradable_t"] = ((df["volume"] > 0) & (df["open"] > 0) & (df["close"] > 0) & (df["adj_open"] > 0)).astype(np.int8)
        df = df.drop(columns=["open", "high", "low", "close", "adj_close", "adj_high", "volume", "amount", "oshare", "turn", "adj_open", "mcap_yi", "amt_yi"])

        shard_c6 = set(df["c6"].unique())
        st_sub = st_ev[st_ev["c6"].isin(shard_c6)]
        if not st_sub.empty:
            df_s = df[["c6", "date_idx"]].copy()
            df_s["_row"] = np.arange(len(df), dtype=np.int32)
            df_s = df_s.sort_values(["date_idx", "c6"])
            m_st = pd.merge_asof(df_s, st_sub.sort_values(["date_idx", "c6"]), on="date_idx", by="c6", direction="backward")
            st_arr = np.zeros(len(df), dtype=np.int8)
            st_arr[m_st["_row"].to_numpy()] = m_st["st_flag"].fillna(0).to_numpy(dtype=np.int8)
            df["is_st_pit"] = st_arr
        else:
            df["is_st_pit"] = np.int8(0)

        df["valid_bj_era"] = np.where((df["is_bj"] == 1) & (df["dt"] < "2021-11-15"), 0, 1).astype(np.int8)
        df = df[(df["dt"] >= "2015-01-05") & (df["valid_bj_era"] == 1) & (df["is_st_pit"] == 0) &
                (df["is_tradable_t"] == 1) & (df["list_days_t1"] >= 60) & (df["mcap_yi_t1"] > 0)].copy()
        df = df.drop(columns=["valid_bj_era", "is_st_pit", "is_tradable_t"]).reset_index(drop=True)

        df = df.merge(bench, on="dt", how="left")
        for h in (5, 10, 20, 60):
            df[f"fwd_ex300_{h}d"] = (df[f"fwd_ret_{h}d"] - df[f"csi300_fwd_{h}d"]).astype(np.float32)
            df[f"fwd_ex500_{h}d"] = (df[f"fwd_ret_{h}d"] - df[f"csi500_fwd_{h}d"]).astype(np.float32)
        df = df.drop(columns=[f"csi300_fwd_{h}d" for h in (5, 10, 20, 60)] + [f"csi500_fwd_{h}d" for h in (5, 10, 20, 60)])

        df_s2 = df[["date_idx", "c6"]].copy()
        df_s2["_row"] = np.arange(len(df), dtype=np.int32)
        df_s2 = df_s2.sort_values(["date_idx", "c6"])
        sw_sub = sw_df[sw_df["c6"].isin(shard_c6)].sort_values(["date_idx", "c6"])
        m_sw = pd.merge_asof(df_s2, sw_sub[["date_idx", "c6", "sw1_id", "sw2_id", "sw3_id", "us_chain_id"]],
                             on="date_idx", by="c6", direction="backward")
        m_sw = m_sw.sort_values("_row")
        df["sw1_id"] = m_sw["sw1_id"].fillna(-1).to_numpy(dtype=np.int16)
        df["sw2_id"] = m_sw["sw2_id"].fillna(-1).to_numpy(dtype=np.int16)
        df["sw3_id"] = m_sw["sw3_id"].fillna(-1).to_numpy(dtype=np.int16)
        df["us_chain_id"] = m_sw["us_chain_id"].fillna(-1).to_numpy(dtype=np.int8)

        cs_sub = csrc_df[csrc_df["c6"].isin(shard_c6)].sort_values(["date_idx", "c6"])
        m_cs = pd.merge_asof(df_s2, cs_sub[["date_idx", "c6", "csrc_id"]], on="date_idx", by="c6", direction="backward").sort_values("_row")
        df["csrc_id"] = m_cs["csrc_id"].fillna(-1).to_numpy(dtype=np.int16)

        tbl = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(pre_path_s, tbl.schema, compression="snappy")
        writer.write_table(tbl)
        del df, tbl, df_s2, m_sw, m_cs
        pa.default_memory_pool().release_unused()
        gc.collect()
    if writer:
        writer.close()
    cm.check_mem_guard("Step0 Pass2 shards")


def _worker_pass3a_split(cutoff: str, tag: str, pre_path_s: str, hy_dir_s: str) -> None:
    pre_path = Path(pre_path_s)
    hy_dir = Path(hy_dir_s)
    if hy_dir.exists():
        shutil.rmtree(hy_dir)
    hy_dir.mkdir(parents=True, exist_ok=True)

    bkt_writers: dict[str, pq.ParquetWriter] = {}
    pf = pq.ParquetFile(pre_path)
    for batch in pf.iter_batches(batch_size=60_000, use_threads=False):
        bdf = batch.to_pandas()
        yrs = pd.to_numeric(bdf["dt"].str.slice(0, 4), errors="coerce").fillna(2015).astype(int)
        bkts = ((yrs - 2015) // 2).clip(0, 5).astype(str)
        for bk, grp in bdf.groupby(bkts, sort=False):
            tbl = pa.Table.from_pandas(grp, preserve_index=False)
            if bk not in bkt_writers:
                bkt_writers[bk] = pq.ParquetWriter(hy_dir / f"b_{bk}.parquet", tbl.schema, compression="snappy", use_dictionary=["dt", "c6"])
            bkt_writers[bk].write_table(tbl)
        del bdf
        pa.default_memory_pool().release_unused()
        gc.collect()
    for w in bkt_writers.values():
        w.close()
    del bkt_writers, pf
    pre_path.unlink(missing_ok=True)
    gc.collect()
    cm.check_mem_guard("Step0 Pass3a split")


def _worker_pass3b_bucket(bk: str, hy_dir_s: str) -> None:
    hy_dir = Path(hy_dir_s)
    bp = hy_dir / f"b_{bk}.parquet"
    b_df = pd.read_parquet(bp)
    b_df["_hy"] = b_df["dt"].str.slice(0, 4) + "_" + np.where(b_df["dt"].str.slice(5, 7) <= "06", "H1", "H2")
    hy_keys = sorted(b_df["_hy"].unique())
    stats = []
    for hy in hy_keys:
        ydf = b_df[b_df["_hy"] == hy].drop(columns=["_hy"]).sort_values(["dt", "c6"]).reset_index(drop=True)
        ydf["mcap_pct_t1"] = ydf.groupby("date_idx", sort=False)["mcap_yi_t1"].rank(pct=True, method="average").astype(np.float32)
        tbl = pa.Table.from_pandas(ydf, preserve_index=False)
        out_hy = hy_dir / f"hy_{hy}.parquet"
        pq.write_table(tbl, out_hy, compression="snappy", use_dictionary=["dt", "c6"], row_group_size=120_000)
        c15 = ydf["c6"].unique().tolist()
        n_y = int(len(ydf))
        n_bj = int(((ydf["is_bj"] == 1) & (ydf["dt"] >= "2026-09-09")).sum()) if int(hy[:4]) >= 2021 else 0
        stats.append({"hy": hy, "file": str(out_hy), "rows": n_y, "bj_post0908": n_bj, "codes": c15})
        del ydf, tbl
        pa.default_memory_pool().release_unused()
    del b_df
    bp.unlink(missing_ok=True)
    gc.collect()
    with open(hy_dir / f"stats_{bk}.json", "w", encoding="utf-8") as f:
        json.dump(stats, f)
    cm.check_mem_guard(f"Step0 Pass3b bkt {bk}")


def _worker_pass3c_stitch(cutoff: str, tag: str, meta_path_s: str, hy_dir_s: str) -> None:
    meta = json.load(open(meta_path_s, encoding="utf-8"))
    cal_dates = meta["cal_dates"]
    hy_dir = Path(hy_dir_s)

    all_stats = []
    for sp in sorted(hy_dir.glob("stats_*.json")):
        all_stats.extend(json.load(open(sp, encoding="utf-8")))
    all_stats.sort(key=lambda x: x["hy"])

    out_path = cm.CACHE_DIR / f"univ_{tag}.parquet"
    audit = {
        "cutoff": cutoff, "rows_2015_2026": 0, "rows_2021_2026": 0,
        "rows_bj_post0908": 0, "oshare_checks": meta["oshare_checks"],
    }
    codes15, codes21 = set(), set()
    final_writer = None
    for st in all_stats:
        tbl = pq.read_table(st["file"])
        if final_writer is None:
            final_writer = pq.ParquetWriter(out_path, tbl.schema, compression="snappy", use_dictionary=["dt", "c6"])
        final_writer.write_table(tbl, row_group_size=120_000)
        Path(st["file"]).unlink(missing_ok=True)
        audit["rows_2015_2026"] += st["rows"]
        codes15.update(st["codes"])
        if int(st["hy"][:4]) >= 2021:
            audit["rows_2021_2026"] += st["rows"]
            codes21.update(st["codes"])
            audit["rows_bj_post0908"] += st["bj_post0908"]
        del tbl
        pa.default_memory_pool().release_unused()
        gc.collect()
    if final_writer:
        final_writer.close()

    with open(cm.CACHE_DIR / f"cal_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(cal_dates, f)
    audit["codes_2015_2026"] = len(codes15)
    audit["codes_2021_2026"] = len(codes21)
    audit["peak_rss_mb"] = cm.rss_mb()
    with open(cm.CACHE_DIR / f"univ_{tag}_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    cm.check_mem_guard("Step0 Pass3c stitch")


def run_step(fn, *args):
    ctx = mp.get_context("spawn")
    p = ctx.Process(target=fn, args=args)
    p.start()
    p.join()
    if p.exitcode != 0:
        raise RuntimeError(f"Subprocess {fn.__name__} failed with exitcode {p.exitcode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    args = ap.parse_args()
    cutoff = args.cutoff
    tag = cm.tag_for_cutoff(cutoff)
    t0 = time.time()
    shard_dir = cm.CACHE_DIR / f"_tmp_shards_{tag}"
    meta_path = cm.CACHE_DIR / f"_tmp_meta_{tag}.json"
    pre_path = cm.CACHE_DIR / f"_tmp_univ_pre_{tag}.parquet"
    hy_dir = cm.CACHE_DIR / f"_tmp_hy_{tag}"

    print(f"[1C-Step0] Pass 1/3 splitting price parquet for {cutoff}...", flush=True)
    run_step(_worker_pass1_split, cutoff, str(shard_dir), str(meta_path))
    print(f"[1C-Step0] Pass 2/3 processing 16 shards...", flush=True)
    run_step(_worker_pass2_shards, cutoff, str(shard_dir), str(meta_path), str(pre_path))
    shutil.rmtree(shard_dir, ignore_errors=True)
    print(f"[1C-Step0] Pass 3/3 ranking & writing sorted universe...", flush=True)
    run_step(_worker_pass3a_split, cutoff, tag, str(pre_path), str(hy_dir))
    for bk in sorted(p.stem.split("_")[1] for p in hy_dir.glob("b_*.parquet")):
        run_step(_worker_pass3b_bucket, bk, str(hy_dir))
    run_step(_worker_pass3c_stitch, cutoff, tag, str(meta_path), str(hy_dir))
    shutil.rmtree(hy_dir, ignore_errors=True)
    meta_path.unlink(missing_ok=True)
    audit = json.load(open(cm.CACHE_DIR / f"univ_{tag}_audit.json"))
    print(f"[1C-Step0] DONE in {time.time()-t0:.1f}s | {json.dumps(audit, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
