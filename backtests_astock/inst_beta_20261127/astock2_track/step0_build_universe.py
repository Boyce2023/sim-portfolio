#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 0 (Subprocess-Isolated Streaming < 1.45 GB Peak RSS):
Build Strictly PIT Tradable Market Universe (ALL A-shares + Delisted + 20cm + 30cm BSE),
PIT ST exclusion (zero snapshot lookahead), T-1 mcap/liquidity/percentile/absolute buckets,
and executable forward returns (5d/10d/20d/60d) + excess vs CSI300 / CSI500.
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

import _common_2b as cm

N_SHARDS = 16


def _worker_pass1_split(cutoff: str, shard_dir_s: str, meta_path_s: str) -> None:
    shard_dir = Path(shard_dir_s)
    if shard_dir.exists():
        shutil.rmtree(shard_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    cutoff_ts = pd.Timestamp(cutoff)
    start_ts = pd.Timestamp("2014-06-01")
    bj_start_ts = pd.Timestamp("2021-09-01")
    cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn"]

    first_dt_map: dict[str, str] = {}
    cal_set: set[str] = set()
    writers: list[pq.ParquetWriter | None] = [None] * N_SHARDS

    sources = [
        (cm.DATA_DIR / "cn_hk_price_db/a_daily.parquet", 0, 0, start_ts),
        (cm.DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", 1, 0, start_ts),
        (cm.DATA_DIR / "cn_hk_price_db/bj_daily.parquet", 0, 1, bj_start_ts),
    ]

    for fp, src_prio, is_bj, min_ts in sources:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=250_000, columns=cols):
            df = batch.to_pandas()
            df["date"] = pd.to_datetime(df["date"])
            df = df[df["date"] <= cutoff_ts]
            if df.empty:
                continue
            df["c6"] = df["ticker"].astype(str).str.slice(0, 6)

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

            df = df.drop(columns=["date", "ticker"])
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
        json.dump({"first_dt_map": first_dt_map, "cal_dates": cal_dates}, f)
    cm.check_mem_guard("Step0 Pass1 split")


def build_pit_st_events(cutoff: str, cal_dates: np.ndarray) -> pd.DataFrame:
    events = []
    conn = cm.sqlite_ro(cm.DATA_DIR / "cninfo_notices_5y_pit.db")
    cur = conn.execute(
        """SELECT sec_code, sec_name, title, pub_datetime_cst
           FROM notices
           WHERE substr(pub_datetime_cst, 1, 10) <= ?
             AND (sec_name LIKE '%ST%' OR title LIKE '%风险警示%' OR title LIKE '%摘帽%' OR title LIKE '%退市%')""",
        (cutoff,),
    )
    rows = cur.fetchall()
    conn.close()
    if rows:
        df_n = pd.DataFrame(rows, columns=["c6", "sec_name", "title", "pub_dt"])
        df_n["c6"] = df_n["c6"].astype(str).str.zfill(6)
        df_n["avail_idx"] = cm.map_pub_dt_to_avail_idx(df_n["pub_dt"].to_numpy(), cal_dates)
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
        rt["avail_idx"] = cm.map_pub_dt_to_avail_idx(rt["pub_dt"].to_numpy(), cal_dates)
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
        df_k["avail_idx"] = cm.map_pub_dt_to_avail_idx(df_k["pub_dt"].to_numpy(), cal_dates)
        df_k = df_k[df_k["avail_idx"] < len(cal_dates)][["c6", "avail_idx", "st_flag"]]
        events.append(df_k)

    if not events:
        return pd.DataFrame(columns=["c6", "date_idx", "st_flag"])
    ev = pd.concat(events, ignore_index=True)
    ev = ev.groupby(["c6", "avail_idx"], as_index=False)["st_flag"].max()
    return ev.rename(columns={"avail_idx": "date_idx"}).sort_values(["c6", "date_idx"])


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
    sw_stk, csrc_df, sw_map = cm.load_pit_sw_and_csrc(cutoff)

    # Pre-map industry lookup using integer date_idx!
    sw_stk["date_idx"] = np.searchsorted(cal_dates, sw_stk["in_dt"].to_numpy(dtype=str), side="left").astype(np.int32)
    csrc_df["date_idx"] = np.searchsorted(cal_dates, csrc_df["start_dt"].to_numpy(dtype=str), side="left").astype(np.int32)

    l1_names = sorted({v[0] for v in sw_map.values() if v[0]})
    l2_names = sorted({f"{v[0]}|{v[1]}" for v in sw_map.values() if v[1]})
    l3_names = sorted({f"{v[0]}|{v[1]}|{v[2]}" for v in sw_map.values() if v[2]})
    l1_to_id = {k: i for i, k in enumerate(l1_names)}
    l2_to_id = {k: i for i, k in enumerate(l2_names)}
    l3_to_id = {k: i for i, k in enumerate(l3_names)}
    code_to_ids = {
        cid: (l1_to_id.get(v[0], -1), l2_to_id.get(f"{v[0]}|{v[1]}", -1), l3_to_id.get(f"{v[0]}|{v[1]}|{v[2]}", -1))
        for cid, v in sw_map.items()
    }
    all_csrc_prefs = sorted(csrc_df["csrc_prefix"].unique())
    csrc_to_id = {k: i for i, k in enumerate(all_csrc_prefs)}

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

        # Q8 #1: adj_close = close / qfq_factor => adj_open = open * (adj_close / close)
        ratio_adj = (df["adj_close"] / df["close"].replace(0, np.nan)).astype(np.float64)
        df["adj_open"] = (df["open"] * ratio_adj).astype(np.float64)

        adj_c = df["adj_close"].astype(np.float64)
        ret1 = g["adj_close"].pct_change(fill_method=None).astype(np.float32)
        ret5 = (adj_c / g["adj_close"].shift(5) - 1.0).astype(np.float32)
        ret20 = (adj_c / g["adj_close"].shift(20) - 1.0).astype(np.float32)
        ret60 = (adj_c / g["adj_close"].shift(60) - 1.0).astype(np.float32)
        amt5 = g["amt_yi"].transform(lambda s: s.rolling(5, min_periods=1).mean()).astype(np.float32)
        amt20 = g["amt_yi"].transform(lambda s: s.rolling(20, min_periods=5).mean()).astype(np.float32)
        turn5 = g["turn"].transform(lambda s: s.rolling(5, min_periods=1).mean()).astype(np.float32)
        turn20 = g["turn"].transform(lambda s: s.rolling(20, min_periods=5).mean()).astype(np.float32)
        turn60 = g["turn"].transform(lambda s: s.rolling(60, min_periods=15).mean()).astype(np.float32)
        ma20 = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype(np.float64)
        hi20 = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=10).max()).astype(np.float64)
        hi60 = g["adj_close"].transform(lambda s: s.rolling(60, min_periods=20).max()).astype(np.float64)

        is_20cm = df["c6"].str.startswith(("300", "301", "302", "688", "689")).astype(np.int8)
        is_cyb = df["c6"].str.startswith(("300", "301", "302")).astype(np.int8)
        is_kcb = df["c6"].str.startswith(("688", "689")).astype(np.int8)
        is_bj = df["is_bj"].astype(np.int8)
        lim_pct = np.where(is_bj == 1, 0.295, np.where(is_20cm == 1, 0.195, 0.095))
        is_zt_raw = ((ret1 >= lim_pct) & (df["close"] >= df["high"] - 1e-6)).astype(np.int8)

        df["mcap_yi_t1"] = g["mcap_yi"].shift(1).astype(np.float32)
        df["amt_yi_t1"] = g["amt_yi"].shift(1).astype(np.float32)
        df["amt5_yi_t1"] = amt5.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["amt20_yi_t1"] = amt20.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["turn_t1"] = g["turn"].shift(1).astype(np.float32)
        df["turn5_t1"] = turn5.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["turn20_t1"] = turn20.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["turn60_t1"] = turn60.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_1d_t1"] = ret1.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_5d_t1"] = ret5.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_20d_t1"] = ret20.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["ret_60d_t1"] = ret60.groupby(df["c6"], sort=False).shift(1).astype(np.float32)
        df["above_ma20_t1"] = (adj_c > ma20 * (1.0 + 1e-8)).astype(np.int8).groupby(df["c6"], sort=False).shift(1).fillna(0).astype(np.int8)
        df["at_hi20_t1"] = (adj_c >= 0.99 * hi20 * (1.0 - 1e-8)).astype(np.int8).groupby(df["c6"], sort=False).shift(1).fillna(0).astype(np.int8)
        df["at_hi60_t1"] = (adj_c >= 0.99 * hi60 * (1.0 - 1e-8)).astype(np.int8).groupby(df["c6"], sort=False).shift(1).fillna(0).astype(np.int8)
        df["is_zt_t1"] = is_zt_raw.groupby(df["c6"], sort=False).shift(1).fillna(0).astype(np.int8)
        df["is_20cm"] = is_20cm; df["is_cyb"] = is_cyb; df["is_kcb"] = is_kcb; df["is_bj"] = is_bj

        first_dt_s = pd.to_datetime(df["c6"].map(first_dt_map))
        cur_dt_s = pd.to_datetime(df["dt"])
        df["list_cal_days"] = (cur_dt_s - first_dt_s).dt.days.astype(np.int32)
        bar_in_win = g.cumcount().astype(np.int32)
        pre_2014 = df["c6"].map(first_dt_map) < "2014-06-01"
        df["list_days_t1"] = np.where(pre_2014, (df["list_cal_days"] * 0.66).astype(np.int32), bar_in_win).astype(np.int32)

        for h in (5, 10, 20, 60):
            fut_c = g["adj_close"].shift(-(h - 1)).astype(np.float64)
            df[f"fwd_ret_{h}d"] = (fut_c / df["adj_open"].replace(0, np.nan) - 1.0).astype(np.float32)

        df["is_tradable_t"] = ((df["volume"] > 0) & (df["open"] > 0) & (df["close"] > 0) & (df["adj_open"] > 0)).astype(np.int8)
        df = df.drop(columns=["open", "high", "low", "close", "adj_close", "volume", "amount", "oshare", "turn", "adj_open", "mcap_yi", "amt_yi"])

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

        # Fast integer date_idx asof join for SW & CSRC
        df_s2 = df[["date_idx", "c6"]].copy()
        df_s2["_row"] = np.arange(len(df), dtype=np.int32)
        df_s2 = df_s2.sort_values(["date_idx", "c6"])
        sw_sub = sw_stk[sw_stk["c6"].isin(shard_c6)].sort_values(["date_idx", "c6"])
        m_sw = pd.merge_asof(df_s2, sw_sub[["date_idx", "c6", "ind_code"]], on="date_idx", by="c6", direction="backward")
        sw_code_arr = np.full(len(df), -1, dtype=np.int32)
        sw_code_arr[m_sw["_row"].to_numpy()] = m_sw["ind_code"].fillna(-1).to_numpy(dtype=np.int32)

        cs_sub = csrc_df[csrc_df["c6"].isin(shard_c6)].sort_values(["date_idx", "c6"])
        m_cs = pd.merge_asof(df_s2, cs_sub[["date_idx", "c6", "csrc_prefix"]], on="date_idx", by="c6", direction="backward")
        csrc_pref_arr = np.full(len(df), "", dtype=object)
        csrc_pref_arr[m_cs["_row"].to_numpy()] = m_cs["csrc_prefix"].fillna("").to_numpy(dtype=object)

        sw1 = np.full(len(df), -1, dtype=np.int16)
        sw2 = np.full(len(df), -1, dtype=np.int16)
        sw3 = np.full(len(df), -1, dtype=np.int16)
        for i, cid in enumerate(sw_code_arr):
            if cid in code_to_ids:
                sw1[i], sw2[i], sw3[i] = code_to_ids[cid]
        df["sw1_id"] = sw1; df["sw2_id"] = sw2; df["sw3_id"] = sw3
        df["csrc_id"] = np.array([csrc_to_id.get(x, -1) for x in csrc_pref_arr], dtype=np.int16)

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


def _worker_pass3_split_yrs(tag: str, pre_path_s: str) -> None:
    pre_path = Path(pre_path_s)
    yr_dir = cm.CACHE_DIR / f"_tmp_yrs_{tag}"
    if yr_dir.exists():
        shutil.rmtree(yr_dir)
    yr_dir.mkdir(parents=True, exist_ok=True)
    yr_writers: dict[str, pq.ParquetWriter] = {}

    pf = pq.ParquetFile(pre_path)
    for batch in pf.iter_batches(batch_size=250_000):
        bdf = batch.to_pandas()
        yrs = bdf["dt"].str.slice(0, 4)
        for yr, grp in bdf.groupby(yrs, sort=False):
            tbl = pa.Table.from_pandas(grp, preserve_index=False)
            if yr not in yr_writers:
                yr_writers[yr] = pq.ParquetWriter(yr_dir / f"y_{yr}.parquet", tbl.schema, compression="snappy")
            yr_writers[yr].write_table(tbl)
        del bdf
        pa.default_memory_pool().release_unused()
    for w in yr_writers.values():
        w.close()
    del pf, yr_writers
    pre_path.unlink(missing_ok=True)
    pa.default_memory_pool().release_unused()
    gc.collect()
    cm.check_mem_guard("Step0 Pass3 split_yrs")


def _worker_pass3_finalize(cutoff: str, tag: str, meta_path_s: str) -> None:
    meta = json.load(open(meta_path_s, encoding="utf-8"))
    cal_dates = meta["cal_dates"]
    yr_dir = cm.CACHE_DIR / f"_tmp_yrs_{tag}"
    yr_files = sorted(yr_dir.glob("y_*.parquet"))

    out_path = cm.CACHE_DIR / f"univ_{tag}.parquet"
    audit = {
        "cutoff": cutoff, "rows_2015_2026": 0, "rows_2021_2026": 0,
        "rows_inst_100y_21": 0, "rows_inst_200y_21": 0, "rows_20cm_core_21": 0,
        "rows_30cm_bj_21": 0, "rows_30cm_bj_liq_21": 0,
    }
    codes15, codes21 = set(), set()
    bj_amts, bj_mcaps = [], []
    final_writer = None
    for yf in yr_files:
        yr = yf.stem.split("_")[1]
        ydf = pd.read_parquet(yf)
        ydf.sort_values(["dt", "c6"], inplace=True)
        ydf.reset_index(drop=True, inplace=True)
        ydf["mcap_pct_t1"] = ydf.groupby("date_idx", sort=False)["mcap_yi_t1"].rank(pct=True, method="average").astype(np.float32)
        audit["rows_2015_2026"] += int(len(ydf))
        codes15.update(ydf["c6"].unique())
        if int(yr) >= 2021:
            audit["rows_2021_2026"] += int(len(ydf))
            codes21.update(ydf["c6"].unique())
            audit["rows_inst_100y_21"] += int(((ydf["is_bj"] == 0) & ((ydf["mcap_yi_t1"] >= 100) | (ydf["amt20_yi_t1"] >= 1.0))).sum())
            audit["rows_inst_200y_21"] += int(((ydf["is_bj"] == 0) & (ydf["mcap_yi_t1"] >= 200)).sum())
            audit["rows_20cm_core_21"] += int(((ydf["is_20cm"] == 1) & (ydf["mcap_yi_t1"] >= 100)).sum())
            bj_sub = ydf[ydf["is_bj"] == 1]
            audit["rows_30cm_bj_21"] += int(len(bj_sub))
            audit["rows_30cm_bj_liq_21"] += int((bj_sub["amt5_yi_t1"] >= 0.5).sum())
            if not bj_sub.empty:
                bj_amts.append(bj_sub["amt_yi_t1"].to_numpy())
                bj_mcaps.append(bj_sub["mcap_yi_t1"].to_numpy())
        # Write yearly table in 300k chunks to keep ZSTD + Arrow buffer < 900 MB
        bs = 300_000
        for s in range(0, len(ydf), bs):
            tbl = pa.Table.from_pandas(ydf.iloc[s : s + bs], preserve_index=False)
            if final_writer is None:
                final_writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
            final_writer.write_table(tbl)
            del tbl
            pa.default_memory_pool().release_unused()
        del ydf
        pa.default_memory_pool().release_unused()
        gc.collect()
    if final_writer:
        final_writer.close()
    shutil.rmtree(yr_dir, ignore_errors=True)

    with open(cm.CACHE_DIR / f"cal_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(cal_dates, f)
    audit["codes_2015_2026"] = len(codes15)
    audit["codes_2021_2026"] = len(codes21)
    audit["bj_median_amt_wan"] = float(np.median(np.concatenate(bj_amts)) * 10000.0) if bj_amts else 0.0
    audit["bj_median_mcap_yi"] = float(np.median(np.concatenate(bj_mcaps))) if bj_mcaps else 0.0
    audit["peak_rss_mb"] = cm.rss_mb()
    with open(cm.CACHE_DIR / f"univ_{tag}_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    cm.check_mem_guard("Step0 Pass3 finalize")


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

    print(f"[Step0] Pass 1/3 splitting price parquet for {cutoff}...", flush=True)
    run_step(_worker_pass1_split, cutoff, str(shard_dir), str(meta_path))
    print(f"[Step0] Pass 2/3 processing 16 shards...", flush=True)
    run_step(_worker_pass2_shards, cutoff, str(shard_dir), str(meta_path), str(pre_path))
    shutil.rmtree(shard_dir, ignore_errors=True)
    print(f"[Step0] Pass 3/3 ranking & writing sorted universe...", flush=True)
    run_step(_worker_pass3_split_yrs, tag, str(pre_path))
    run_step(_worker_pass3_finalize, cutoff, tag, str(meta_path))
    meta_path.unlink(missing_ok=True)
    audit = json.load(open(cm.CACHE_DIR / f"univ_{tag}_audit.json"))
    print(f"[Step0] ALL DONE in {time.time()-t0:.1f}s | {json.dumps(audit, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
