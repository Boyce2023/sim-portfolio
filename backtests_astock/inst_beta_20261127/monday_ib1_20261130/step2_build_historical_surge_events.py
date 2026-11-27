#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Step 2: Build strict PIT historical T0 -> T+1 surge event dataset (2015-2026).
- Group A: 14 iconic policy-bottom / deep-drawdown epic reversal T0 dates
- Group B: All days with ChiNext >= +4.0% OR STAR50 >= +5.0% OR CSI300 >= +3.0% (dedup >= 10 trading days)
- Strict adj_close = close / qfq_factor (never multiply!), merges a_daily + a_delisted + bj_daily + bj_patch
- Enforces D15 T+1 open limit-up unbuyable flag, PIT ST exclusion, list_days >= 60, A-share T+1 & limit-down exit deferral
- Peak RSS < 1.5 GB, OMP_NUM_THREADS=1, float32
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import gc
import json
import resource
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
assert "yfinance" not in sys.modules
assert "akshare" not in sys.modules

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PATCH_DIR = SIM / "backtests_astock/inst_beta_20261127/data_patches"
OUT_DIR = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130"
SHARD_DIR = Path("/tmp/ib1_hist_shards")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SHARDS = 8

GROUP_A_DATES = [
    "2015-07-09", "2015-08-27", "2015-09-16",
    "2018-10-22", "2019-02-25", "2020-02-04",
    "2022-03-16", "2022-04-27", "2022-11-01",
    "2024-02-06", "2024-09-24", "2024-09-30",
    "2025-04-08", "2026-04-08",
]


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def select_events() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select Group A & Group B dates and build full calendar + benchmark open/close arrays."""
    dmp = pd.read_parquet(
        ROOT / "output/csrc_policy_100factors_20261114/policy_polymarket_v1/daily_market_panel_v2_latest.parquet",
        columns=["date", "csi300_open", "csi300_close", "chinext_open", "chinext_close", "star50_open", "star50_close", "total_amount_yi"],
    )
    dmp = dmp[dmp["date"] >= "2013-06-01"].sort_values("date").reset_index(drop=True)
    for idx_col in ("csi300", "chinext", "star50"):
        dmp[f"{idx_col}_ret"] = dmp[f"{idx_col}_close"].pct_change(fill_method=None) * 100.0

    # Restrict event window to 2015-01-05 .. 2026-11-26 (where T1 exists <= 2026-11-26)
    all_cal = dmp["date"].to_numpy(dtype=str)
    d2i = {d: i for i, d in enumerate(all_cal)}

    # Group B: ChiNext >= 4.0% OR STAR50 >= 5.0% OR CSI300 >= 3.0%, dedup >= 10 trading days
    m15 = dmp[(dmp["date"] >= "2015-01-05") & (dmp["date"] <= "2026-11-25")].copy()
    cond_b = (m15["chinext_ret"] >= 4.0) | (m15["star50_ret"] >= 5.0) | (m15["csi300_ret"] >= 3.0)
    cand_indices = m15.index[cond_b].tolist()
    grp_b_idx = []
    for idx in cand_indices:
        if not grp_b_idx or (idx - grp_b_idx[-1]) >= 10:
            grp_b_idx.append(idx)
    grp_b_dates = set(dmp.loc[grp_b_idx, "date"].tolist())
    grp_a_dates = set(GROUP_A_DATES)

    union_dates = sorted(grp_a_dates | grp_b_dates)
    ev_rows = []
    for d in union_dates:
        i = d2i[d]
        row = dmp.iloc[i]
        ev_rows.append({
            "t0_date": d,
            "t1_date": all_cal[i + 1],
            "t0_idx": i,
            "t1_idx": i + 1,
            "is_group_a": int(d in grp_a_dates),
            "is_group_b": int(d in grp_b_dates),
            "is_2021_2026": int(d >= "2021-01-01"),
            "csi300_ret_t0": float(row["csi300_ret"]) if pd.notna(row["csi300_ret"]) else np.nan,
            "chinext_ret_t0": float(row["chinext_ret"]) if pd.notna(row["chinext_ret"]) else np.nan,
            "star50_ret_t0": float(row["star50_ret"]) if pd.notna(row["star50_ret"]) else np.nan,
            "mkt_amt_yi_t0": float(row["total_amount_yi"]) if pd.notna(row["total_amount_yi"]) else np.nan,
        })
    ev_df = pd.DataFrame(ev_rows)
    return (
        ev_df,
        all_cal,
        dmp["csi300_open"].to_numpy(dtype=np.float64),
        dmp["csi300_close"].to_numpy(dtype=np.float64),
        dmp["chinext_open"].to_numpy(dtype=np.float64),
        dmp["chinext_close"].to_numpy(dtype=np.float64),
    )


def build_pit_st_events(cal_dates: np.ndarray) -> pd.DataFrame:
    """Strictly PIT ST status events across cninfo_notices, reg_tox, kpl_plates, and fundamentals SECURITY_NAME_ABBR."""
    events = []
    n_cal = len(cal_dates)

    def _map_avail(dt_strs: np.ndarray, cutoff_hour: bool = True) -> np.ndarray:
        s = pd.Series(dt_strs, dtype="string").fillna("")
        d_part = s.str.slice(0, 10).to_numpy(dtype=str)
        if cutoff_hour:
            t_part = s.str.slice(11, 19).fillna("00:00:00").to_numpy(dtype=str)
            t_part = np.where(np.char.str_len(t_part) < 5, "00:00:00", t_part)
            pos_l = np.searchsorted(cal_dates, d_part, side="left")
            pos_r = np.searchsorted(cal_dates, d_part, side="right")
            is_trd = (pos_l < n_cal) & (cal_dates[np.minimum(pos_l, n_cal - 1)] == d_part)
            return np.where(is_trd & (t_part < "09:20:00"), pos_l, pos_r).astype(np.int32)
        else:
            return np.searchsorted(cal_dates, d_part, side="left").astype(np.int32)

    # 1. cninfo_notices_5y_pit.db
    conn = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_notices_5y_pit.db'}?mode=ro", uri=True)
    rows = conn.execute(
        """SELECT sec_code, sec_name, title, pub_datetime_cst
           FROM notices
           WHERE substr(pub_datetime_cst, 1, 10) <= '2026-11-26'
             AND (sec_name LIKE '%ST%' OR title LIKE '%风险警示%' OR title LIKE '%摘帽%' OR title LIKE '%退市%')"""
    ).fetchall()
    conn.close()
    if rows:
        df_n = pd.DataFrame(rows, columns=["c6", "sec_name", "title", "pub_dt"])
        df_n["c6"] = df_n["c6"].astype(str).str.zfill(6)
        df_n["date_idx"] = _map_avail(df_n["pub_dt"].to_numpy(), True)
        df_n = df_n[df_n["date_idx"] < n_cal]
        is_st_name = df_n["sec_name"].fillna("").str.contains("ST", regex=False)
        is_revoke = df_n["title"].fillna("").str.contains("撤销.*风险警示|摘帽", regex=True) & (~is_st_name)
        is_impose = df_n["title"].fillna("").str.contains("实施.*风险警示|实施退市风险警示", regex=True) | is_st_name
        df_n["st_flag"] = np.where(is_impose, 1, np.where(is_revoke, 0, -1))
        events.append(df_n[df_n["st_flag"] >= 0][["c6", "date_idx", "st_flag"]])

    # 2. pit_reg_tox_notices_5y_complete.parquet
    rt = pd.read_parquet(DATA_DIR / "pit_reg_tox_notices_5y_complete.parquet", columns=["sec_code", "pub_datetime_cst", "title"])
    rt["pub_dt"] = rt["pub_datetime_cst"].astype(str)
    rt = rt[rt["pub_dt"].str.slice(0, 10) <= "2026-11-26"].copy()
    if not rt.empty:
        rt["c6"] = rt["sec_code"].astype(str).str.zfill(6)
        rt["date_idx"] = _map_avail(rt["pub_dt"].to_numpy(), True)
        rt = rt[rt["date_idx"] < n_cal]
        t_head = rt["title"].fillna("").str.split(":").str[0]
        is_st = t_head.str.contains("ST", regex=False) | rt["title"].fillna("").str.contains("实施.*风险警示", regex=True)
        rt_sub = rt[is_st][["c6", "date_idx"]].copy()
        rt_sub["st_flag"] = 1
        events.append(rt_sub)

    # 3. kpl_plates
    kpl_rows = []
    for kp in (DATA_DIR / "kpl_plates_2016_2021.jsonl", DATA_DIR / "kpl_plates_2018_2026_merged.jsonl"):
        if not kp.exists():
            continue
        with open(kp, encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                dt = str(obj.get("date", ""))[:10]
                if dt > "2026-11-26" or dt < "2014-01-01":
                    continue
                for pl in obj.get("plates", []):
                    for st in pl.get("stocks", []):
                        if isinstance(st, list) and len(st) >= 2:
                            nm = str(st[1])
                            if "ST" in nm or "退" in nm:
                                kpl_rows.append((str(st[0]).zfill(6), f"{dt} 15:30:00", 1))
    if kpl_rows:
        df_k = pd.DataFrame(kpl_rows, columns=["c6", "pub_dt", "st_flag"]).drop_duplicates()
        df_k["date_idx"] = _map_avail(df_k["pub_dt"].to_numpy(), True)
        events.append(df_k[df_k["date_idx"] < n_cal][["c6", "date_idx", "st_flag"]])

    # 4. Fundamentals SECURITY_NAME_ABBR strictly at NOTICE_DATE (covers 2015-2026!)
    fin_nm = pd.read_parquet(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "SECURITY_NAME_ABBR", "NOTICE_DATE"],
    )
    fin_nm["c6"] = fin_nm["SECURITY_CODE"].astype(str).str.zfill(6)
    fin_nm["ntc"] = pd.to_datetime(fin_nm["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fin_nm = fin_nm[fin_nm["ntc"] <= "2026-11-26"].copy()
    fin_nm["date_idx"] = _map_avail(fin_nm["ntc"].to_numpy(), False)
    fin_nm = fin_nm[fin_nm["date_idx"] < n_cal]
    fin_nm["st_flag"] = fin_nm["SECURITY_NAME_ABBR"].fillna("").str.contains("ST|退", regex=True).astype(np.int8)
    events.append(fin_nm[["c6", "date_idx", "st_flag"]])

    ev = pd.concat(events, ignore_index=True)
    ev = ev.groupby(["c6", "date_idx"], as_index=False)["st_flag"].max()
    return ev.sort_values(["c6", "date_idx"]).reset_index(drop=True)


def pass1_shard_prices() -> tuple[dict[str, str], dict[str, float]]:
    if SHARD_DIR.exists():
        shutil.rmtree(SHARD_DIR)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)

    cols = ["date", "ticker", "open", "high", "low", "close", "volume", "amount", "oshare", "turn", "qfq_factor"]
    start_ts = pd.Timestamp("2013-06-01")
    cutoff_ts = pd.Timestamp("2026-11-26")

    # BJ patch qfq seam factor on 2026-09-09
    bj_patch_path = PATCH_DIR / "bj_daily_patch_20260909_20261126.parquet"
    bjp = pd.read_parquet(bj_patch_path, columns=["date", "ticker", "qfq_factor"])
    bjp_first = bjp.sort_values(["ticker", "date"]).drop_duplicates("ticker", keep="first")
    bj_patch_qfq0909 = {str(tk): (float(qf) if pd.notna(qf) and qf > 0 else 1.0)
                        for tk, qf in zip(bjp_first["ticker"], bjp_first["qfq_factor"])}
    del bjp, bjp_first

    sources = [
        (DATA_DIR / "cn_hk_price_db/a_daily.parquet", 0, 0, start_ts, False),
        (DATA_DIR / "cn_hk_price_db/a_delisted_daily.parquet", 1, 0, start_ts, False),
        (DATA_DIR / "cn_hk_price_db/bj_daily.parquet", 0, 1, pd.Timestamp("2021-09-01"), False),
        (bj_patch_path, 0, 1, pd.Timestamp("2026-09-09"), True),
    ]

    first_dt_map: dict[str, str] = {}
    writers: list[pq.ParquetWriter | None] = [None] * N_SHARDS

    for fp, prio, is_bj, min_ts, is_bj_patch in sources:
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=300_000, columns=cols):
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

            # Strict adjustment: adj_close = close / qfq_factor (NEVER multiply!)
            qf = df["qfq_factor"].to_numpy(dtype=np.float64)
            qf = np.where(np.isfinite(qf) & (qf > 0), qf, 1.0)
            adj_c = df["close"].to_numpy(dtype=np.float64) / qf
            if is_bj_patch:
                scale = df["ticker"].map(bj_patch_qfq0909).fillna(1.0).to_numpy(dtype=np.float64)
                adj_c = adj_c * scale
            ratio = np.where(df["close"].to_numpy(dtype=np.float64) > 0, adj_c / df["close"].to_numpy(dtype=np.float64), 1.0)

            df["adj_close"] = adj_c.astype(np.float32)
            df["adj_open"] = (df["open"].to_numpy(dtype=np.float64) * ratio).astype(np.float32)
            df["adj_high"] = (df["high"].to_numpy(dtype=np.float64) * ratio).astype(np.float32)
            df["adj_low"] = (df["low"].to_numpy(dtype=np.float64) * ratio).astype(np.float32)
            df["dt"] = df["date"].dt.strftime("%Y-%m-%d")
            df["src_prio"] = np.int8(prio)
            df["is_bj"] = np.int8(is_bj)
            for fc in ("open", "high", "low", "close", "volume", "turn"):
                df[fc] = df[fc].astype(np.float32)
            df["amount"] = df["amount"].astype(np.float64)
            df["oshare"] = df["oshare"].astype(np.float64)
            df = df.drop(columns=["date", "ticker", "qfq_factor"])

            c6_num = pd.to_numeric(df["c6"], errors="coerce").fillna(0).astype(np.int64) % N_SHARDS
            for sid in range(N_SHARDS):
                sub = df[c6_num == sid]
                if sub.empty:
                    continue
                tbl = pa.Table.from_pandas(sub, preserve_index=False)
                if writers[sid] is None:
                    writers[sid] = pq.ParquetWriter(SHARD_DIR / f"shard_{sid}.parquet", tbl.schema, compression="snappy")
                writers[sid].write_table(tbl)
            del df
            pa.default_memory_pool().release_unused()

    for w in writers:
        if w is not None:
            w.close()
    gc.collect()
    print(f"[PASS1] Sharded prices done | stocks={len(first_dt_map)} | RSS={rss_mb()} MB", flush=True)
    return first_dt_map, bj_patch_qfq0909


def get_lim_pct(c6: str, is_bj: int, dt: str) -> float:
    if is_bj == 1:
        return 0.30
    if c6.startswith(("688", "689")):
        return 0.20
    if c6.startswith(("300", "301")):
        return 0.20 if dt >= "2020-08-24" else 0.10
    return 0.10


def pass2_extract_events(
    ev_df: pd.DataFrame,
    all_cal: np.ndarray,
    csi300_open: np.ndarray,
    csi300_close: np.ndarray,
    cyb_open: np.ndarray,
    cyb_close: np.ndarray,
    first_dt_map: dict[str, str],
    st_ev: pd.DataFrame,
) -> pd.DataFrame:
    d2i = {d: i for i, d in enumerate(all_cal)}
    n_cal = len(all_cal)
    target_t0_indices = set(ev_df["t0_idx"].tolist())
    ev_meta_map = ev_df.set_index("t0_idx").to_dict("index")

    # Build fast ST lookup per stock
    st_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for c6, grp in st_ev.groupby("c6", sort=False):
        st_map[c6] = (grp["date_idx"].to_numpy(dtype=np.int32), grp["st_flag"].to_numpy(dtype=np.int8))

    shard_out_paths = []

    for sid in range(N_SHARDS):
        sp = SHARD_DIR / f"shard_{sid}.parquet"
        if not sp.exists():
            continue
        out_records = []
        df = pd.read_parquet(sp)
        df = df.sort_values(["c6", "dt", "src_prio"]).drop_duplicates(["c6", "dt"], keep="first").reset_index(drop=True)
        df["cal_idx"] = df["dt"].map(d2i).fillna(-1).astype(np.int32)
        df = df[df["cal_idx"] >= 0].reset_index(drop=True)

        for c6, grp in df.groupby("c6", sort=False):
            c_idx = grp["cal_idx"].to_numpy(dtype=np.int32)
            # Check if this stock has any target T0 date
            inter = [x for x in c_idx if int(x) in target_t0_indices]
            if not inter:
                continue

            n = len(c_idx)
            dt_arr = grp["dt"].to_numpy()
            op = grp["open"].to_numpy(dtype=np.float32)
            hi = grp["high"].to_numpy(dtype=np.float32)
            lo = grp["low"].to_numpy(dtype=np.float32)
            cl = grp["close"].to_numpy(dtype=np.float32)
            ac = grp["adj_close"].to_numpy(dtype=np.float64)
            ao = grp["adj_open"].to_numpy(dtype=np.float64)
            ah = grp["adj_high"].to_numpy(dtype=np.float64)
            al = grp["adj_low"].to_numpy(dtype=np.float64)
            vol = grp["volume"].to_numpy(dtype=np.float32)
            amt = grp["amount"].to_numpy(dtype=np.float64)
            osh = pd.Series(grp["oshare"].to_numpy(dtype=np.float64)).ffill().to_numpy(dtype=np.float64)
            turn = grp["turn"].to_numpy(dtype=np.float32)
            is_bj = int(grp["is_bj"].iloc[0])

            # Precompute rolling metrics along stock's own bars
            s_ac = pd.Series(ac)
            s_ah = pd.Series(ah)
            s_amt = pd.Series(amt)
            ma10 = s_ac.rolling(10, min_periods=5).mean().to_numpy(dtype=np.float64)
            ma20 = s_ac.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
            ma60 = s_ac.rolling(60, min_periods=30).mean().to_numpy(dtype=np.float64)
            amt20_pre = s_amt.shift(1).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float64)
            hi250_pre = s_ah.shift(1).rolling(250, min_periods=60).max().to_numpy(dtype=np.float64)

            pos_map = {int(ci): k for k, ci in enumerate(c_idx)}
            st_pair = st_map.get(c6)
            first_dt = first_dt_map.get(c6, "2099-12-31")
            pre_2013 = first_dt < "2013-06-01"

            for t0_i in inter:
                t0_i = int(t0_i)
                k0 = pos_map[t0_i]
                if k0 < 1 or vol[k0] <= 0 or cl[k0] <= 0 or op[k0] <= 0:
                    continue
                if is_bj == 1 and str(all_cal[t0_i]) < "2021-11-15":
                    continue

                # List days check (>= 60 trading days)
                if pre_2013:
                    list_days = int((pd.Timestamp(str(all_cal[t0_i])) - pd.Timestamp(str(first_dt))).days * 0.66)
                else:
                    list_days = k0
                if list_days < 60:
                    continue

                # T+1 must exist as a tradable bar on t0_i + 1
                t1_i = t0_i + 1
                if t1_i >= n_cal or t1_i not in pos_map:
                    continue
                k1 = pos_map[t1_i]
                if vol[k1] <= 0 or op[k1] <= 0 or cl[k1] <= 0 or ao[k1] <= 0 or ac[k0] <= 0:
                    continue

                # PIT ST check at T0 or T1
                is_st = 0
                if st_pair is not None:
                    st_idx_arr, st_flag_arr = st_pair
                    p_st = np.searchsorted(st_idx_arr, t1_i, side="right") - 1
                    if p_st >= 0 and st_flag_arr[p_st] == 1:
                        is_st = 1
                if is_st == 1:
                    continue

                mcap_yi = float(cl[k0] * osh[k0] / 1e8) if np.isfinite(osh[k0]) and osh[k0] > 0 else np.nan
                if not np.isfinite(mcap_yi) or mcap_yi <= 0:
                    continue

                dt_t0 = str(all_cal[t0_i])
                dt_t1 = str(all_cal[t1_i])
                lim_t0 = get_lim_pct(c6, is_bj, dt_t0)
                lim_t1 = get_lim_pct(c6, is_bj, dt_t1)

                ret_t0 = float(ac[k0] / ac[k0 - 1] - 1.0) if ac[k0 - 1] > 0 else np.nan
                is_zt_t0 = int((ret_t0 >= lim_t0 - 0.004) and (cl[k0] >= hi[k0] - 0.01))

                open_gap_t1 = float(ao[k1] / ac[k0] - 1.0)
                is_open_zt_t1 = int(open_gap_t1 >= lim_t1 - 0.004)
                is_one_word_zt_t1 = int(is_open_zt_t1 and (lo[k1] >= hi[k1] - 0.01))

                ret_5d_pre = float(ac[k0 - 1] / ac[k0 - 6] - 1.0) if k0 >= 6 and ac[k0 - 6] > 0 else np.nan
                ret_20d_pre = float(ac[k0 - 1] / ac[k0 - 21] - 1.0) if k0 >= 21 and ac[k0 - 21] > 0 else np.nan
                ret_60d_pre = float(ac[k0 - 1] / ac[k0 - 61] - 1.0) if k0 >= 61 and ac[k0 - 61] > 0 else np.nan

                amt_t0_yi = float(amt[k0] / 1e8)
                amt20_yi = float(amt20_pre[k0] / 1e8) if np.isfinite(amt20_pre[k0]) and amt20_pre[k0] > 0 else np.nan
                vol_spike_t0 = float(amt_t0_yi / amt20_yi) if np.isfinite(amt20_yi) and amt20_yi > 0 else np.nan
                c_ma20_t0 = float(ac[k0] / ma20[k0] - 1.0) if np.isfinite(ma20[k0]) and ma20[k0] > 0 else np.nan
                c_ma60_t0 = float(ac[k0] / ma60[k0] - 1.0) if np.isfinite(ma60[k0]) and ma60[k0] > 0 else np.nan
                dist_hi250_t0 = float(ac[k0] / hi250_pre[k0] - 1.0) if np.isfinite(hi250_pre[k0]) and hi250_pre[k0] > 0 else np.nan
                up_sh_t0 = float((hi[k0] - max(op[k0], cl[k0])) / cl[k0 - 1]) if cl[k0 - 1] > 0 else 0.0

                # Build forward daily arrays d = 0..64 aligned to calendar t1_i + d
                entry_px = float(ao[k1])
                fee_frac = 0.00063 if dt_t1 >= "2023-08-28" else 0.00113

                # Helper to safely extract stock bar at calendar offset d
                def _get_bar(d_off: int):
                    ci = t1_i + d_off
                    if ci >= n_cal:
                        return None
                    kk = pos_map.get(ci)
                    if kk is None or vol[kk] <= 0 or cl[kk] <= 0:
                        return ("SUSP", ci, None)
                    prev_ac = ac[kk - 1] if kk > 0 else ac[kk]
                    lim_d = get_lim_pct(c6, is_bj, str(all_cal[ci]))
                    r1 = (ac[kk] / prev_ac - 1.0) if prev_ac > 0 else 0.0
                    is_dt_lock = (r1 <= -lim_d + 0.004) and (hi[kk] <= lo[kk] + 0.01)
                    return ("OK", ci, kk, float(ac[kk]), float(ao[kk]), float(ah[kk]), float(al[kk]),
                            float(ma10[kk]) if np.isfinite(ma10[kk]) else np.nan,
                            float(ma20[kk]) if np.isfinite(ma20[kk]) else np.nan,
                            float(amt[kk]), r1, bool(is_dt_lock))

                # Collect 65-day trajectory
                max_off = min(65, n_cal - t1_i)
                traj = [_get_bar(d) for d in range(max_off)]

                def _resolve_sell_bar(start_d: int):
                    # Try start_d, if suspended or limit-down locked, defer up to +5 days, else last OK bar <= start_d
                    for dd in range(start_d, min(start_d + 6, max_off)):
                        b = traj[dd]
                        if b is not None and b[0] == "OK" and not b[11]:
                            return dd, b[3]
                    # Fallback: last OK bar before start_d
                    for dd in range(min(start_d, max_off - 1), -1, -1):
                        b = traj[dd]
                        if b is not None and b[0] == "OK":
                            return dd, b[3]
                    return 0, float(ac[k1])

                ev_m = ev_meta_map[t0_i]
                rec = {
                    "t0_date": dt_t0,
                    "t1_date": dt_t1,
                    "t0_idx": t0_i,
                    "c6": c6,
                    "is_bj": is_bj,
                    "is_20cm": int(c6.startswith(("300", "301", "688", "689"))),
                    "is_cyb": int(c6.startswith(("300", "301"))),
                    "is_kcb": int(c6.startswith(("688", "689"))),
                    "is_group_a": ev_m["is_group_a"],
                    "is_group_b": ev_m["is_group_b"],
                    "is_2021_2026": ev_m["is_2021_2026"],
                    "close_t0": np.float32(cl[k0]),
                    "oshare_t0": np.float64(osh[k0]),
                    "mcap_yi_t0": np.float32(mcap_yi),
                    "amt_t0_yi": np.float32(amt_t0_yi),
                    "amt20_pre_yi": np.float32(amt20_yi),
                    "vol_spike_t0": np.float32(vol_spike_t0),
                    "turn_t0": np.float32(turn[k0]),
                    "ret_t0": np.float32(ret_t0),
                    "is_zt_t0": is_zt_t0,
                    "up_sh_t0": np.float32(up_sh_t0),
                    "ret_5d_pre": np.float32(ret_5d_pre),
                    "ret_20d_pre": np.float32(ret_20d_pre),
                    "ret_60d_pre": np.float32(ret_60d_pre),
                    "c_ma20_t0": np.float32(c_ma20_t0),
                    "c_ma60_t0": np.float32(c_ma60_t0),
                    "dist_hi250_t0": np.float32(dist_hi250_t0),
                    "open_gap_t1": np.float32(open_gap_t1),
                    "is_open_zt_t1": is_open_zt_t1,
                    "is_one_word_zt_t1": is_one_word_zt_t1,
                    "list_days_t0": int(list_days),
                }

                # Fixed horizons: 5, 10, 20, 40, 60
                # Compute running close peak & close MDD along d=0..59
                run_peak = entry_px
                run_mdd = 0.0
                mdd_at_d = {}
                last_c = float(ac[k1])
                for d in range(min(60, max_off)):
                    b = traj[d]
                    if b is not None and b[0] == "OK":
                        last_c = b[3]
                    if last_c > run_peak:
                        run_peak = last_c
                    dd_now = last_c / run_peak - 1.0
                    if dd_now < run_mdd:
                        run_mdd = dd_now
                    mdd_at_d[d] = run_mdd

                for h in (5, 10, 20, 40, 60):
                    if t1_i + (h - 1) >= n_cal:
                        rec[f"ret_{h}d"] = np.float32(np.nan)
                        rec[f"ex300_{h}d"] = np.float32(np.nan)
                        rec[f"excyb_{h}d"] = np.float32(np.nan)
                        rec[f"mdd_{h}d"] = np.float32(np.nan)
                    else:
                        ed, sell_px = _resolve_sell_bar(h - 1)
                        gross_r = sell_px / entry_px - 1.0
                        net_r = gross_r - fee_frac
                        ci_end = min(t1_i + ed, n_cal - 1)
                        b300 = csi300_close[ci_end] / csi300_open[t1_i] - 1.0
                        bcyb = cyb_close[ci_end] / cyb_open[t1_i] - 1.0
                        rec[f"ret_{h}d"] = np.float32(net_r)
                        rec[f"ex300_{h}d"] = np.float32(net_r - b300)
                        rec[f"excyb_{h}d"] = np.float32(net_r - bcyb)
                        rec[f"mdd_{h}d"] = np.float32(mdd_at_d.get(min(ed, max(mdd_at_d.keys())), run_mdd))

                # Dynamic exit rules (evaluated only if >= 20d horizon available, or up to min(60, max_off))
                # For clean comparison across 20d/60d, require t1_i + 19 < n_cal for dynamic rules? Better: cap at min(60, max_off) and censor if max_off < 20!
                if t1_i + 19 >= n_cal:
                    for rule in ("ma10_1d", "ma10_2d", "ma20_1d", "ma20_2d", "trail_8", "trail_10", "trail_12", "trail_15",
                                 "climax_ma10", "climax_trail10", "stop8_trail12_ma20", "prof20_trail10_ma10"):
                        rec[f"dyn_{rule}_ret"] = np.float32(np.nan)
                        rec[f"dyn_{rule}_ex300"] = np.float32(np.nan)
                        rec[f"dyn_{rule}_excyb"] = np.float32(np.nan)
                        rec[f"dyn_{rule}_mdd"] = np.float32(np.nan)
                        rec[f"dyn_{rule}_days"] = np.float32(np.nan)
                else:
                    lim_d_end = min(60, max_off)
                    def _sim_dyn(rule_name: str):
                        pk = entry_px
                        mdd_r = 0.0
                        consec_ma10 = 0
                        consec_ma20 = 0
                        cur_c = float(ac[k1])
                        exit_d = lim_d_end - 1
                        exit_px = cur_c
                        for dd in range(lim_d_end):
                            b = traj[dd]
                            if b is None or b[0] != "OK":
                                continue
                            _, _, kk_d, c_d, o_d, h_d, l_d, m10_d, m20_d, amt_d, r1_d, is_dt_d = b
                            cur_c = c_d
                            if cur_c > pk:
                                pk = cur_c
                            dd_cur = cur_c / pk - 1.0
                            if dd_cur < mdd_r:
                                mdd_r = dd_cur

                            if dd == 0:
                                # Cannot sell on T1 (A-share T+1), only update MA streaks
                                if np.isfinite(m10_d) and c_d < m10_d:
                                    consec_ma10 = 1
                                if np.isfinite(m20_d) and c_d < m20_d:
                                    consec_ma20 = 1
                                continue

                            consec_ma10 = (consec_ma10 + 1) if (np.isfinite(m10_d) and c_d < m10_d) else 0
                            consec_ma20 = (consec_ma20 + 1) if (np.isfinite(m20_d) and c_d < m20_d) else 0

                            trig = False
                            if rule_name == "ma10_1d":
                                trig = consec_ma10 >= 1
                            elif rule_name == "ma10_2d":
                                trig = consec_ma10 >= 2
                            elif rule_name == "ma20_1d":
                                trig = consec_ma20 >= 1
                            elif rule_name == "ma20_2d":
                                trig = consec_ma20 >= 2
                            elif rule_name == "trail_8":
                                trig = (c_d <= pk * 0.92)
                            elif rule_name == "trail_10":
                                trig = (c_d <= pk * 0.90)
                            elif rule_name == "trail_12":
                                trig = (c_d <= pk * 0.88)
                            elif rule_name == "trail_15":
                                trig = (c_d <= pk * 0.85)
                            elif rule_name in ("climax_ma10", "climax_trail10"):
                                prev_c_d = c_d / (1.0 + r1_d) if (1.0 + r1_d) > 0 else c_d
                                up_sh_d = (h_d - max(o_d, c_d)) / prev_c_d if prev_c_d > 0 else 0.0
                                is_climax = (
                                    dd >= 2
                                    and (c_d / entry_px - 1.0 >= 0.15)
                                    and np.isfinite(amt20_pre[k0]) and amt20_pre[k0] > 0 and (amt_d >= 2.0 * amt20_pre[k0])
                                    and ((c_d < o_d) or (up_sh_d >= 0.04) or ((h_d / prev_c_d - 1.0 >= 0.06) and r1_d < 0.02))
                                )
                                if rule_name == "climax_ma10":
                                    trig = is_climax or (consec_ma10 >= 1)
                                else:
                                    trig = is_climax or (c_d <= pk * 0.90)
                            elif rule_name == "stop8_trail12_ma20":
                                trig = (c_d / entry_px - 1.0 <= -0.08) or ((pk / entry_px - 1.0 >= 0.15) and c_d <= pk * 0.88) or (consec_ma20 >= 2)
                            elif rule_name == "prof20_trail10_ma10":
                                trig = ((pk / entry_px - 1.0 >= 0.20) and c_d <= pk * 0.90) or (consec_ma10 >= 2)

                            if trig and not is_dt_d:
                                exit_d = dd
                                exit_px = c_d
                                break
                        else:
                            # Reached end of window -> resolve sell
                            exit_d, exit_px = _resolve_sell_bar(lim_d_end - 1)

                        net_r = (exit_px / entry_px - 1.0) - fee_frac
                        ci_end = min(t1_i + exit_d, n_cal - 1)
                        b300 = csi300_close[ci_end] / csi300_open[t1_i] - 1.0
                        bcyb = cyb_close[ci_end] / cyb_open[t1_i] - 1.0
                        return net_r, net_r - b300, net_r - bcyb, mdd_r, float(exit_d + 1)

                    for rule in ("ma10_1d", "ma10_2d", "ma20_1d", "ma20_2d", "trail_8", "trail_10", "trail_12", "trail_15",
                                 "climax_ma10", "climax_trail10", "stop8_trail12_ma20", "prof20_trail10_ma10"):
                        r_val, x300, xcyb, mdd_v, d_v = _sim_dyn(rule)
                        rec[f"dyn_{rule}_ret"] = np.float32(r_val)
                        rec[f"dyn_{rule}_ex300"] = np.float32(x300)
                        rec[f"dyn_{rule}_excyb"] = np.float32(xcyb)
                        rec[f"dyn_{rule}_mdd"] = np.float32(mdd_v)
                        rec[f"dyn_{rule}_days"] = np.float32(d_v)

                out_records.append(rec)

        if out_records:
            ep = SHARD_DIR / f"ev_shard_{sid}.parquet"
            pd.DataFrame(out_records).to_parquet(ep, index=False, compression="snappy")
            shard_out_paths.append(ep)
        n_shard_rows = len(out_records)
        del df, out_records
        pa.default_memory_pool().release_unused()
        gc.collect()
        print(f"[PASS2] Shard {sid}/{N_SHARDS-1} done | shard_rows={n_shard_rows} | RSS={rss_mb()} MB", flush=True)

    res_df = pd.concat([pd.read_parquet(p) for p in shard_out_paths], ignore_index=True)
    return res_df


def attach_pit_factors(ev_stk: pd.DataFrame, all_cal: np.ndarray) -> pd.DataFrame:
    """Attach strictly PIT fundamentals, preannouncements, fund holdings, SW3, LHB, IR QA, flash news <= T0 close."""
    n_cal = len(all_cal)
    d2i = {d: i for i, d in enumerate(all_cal)}
    ev_stk["t0_idx"] = ev_stk["t0_idx"].astype(np.int32)
    ev_stk["c6"] = ev_stk["c6"].astype(str)
    ev_stk = ev_stk.sort_values(["t0_idx", "c6"]).reset_index(drop=True)
    ev_stk["_row"] = np.arange(len(ev_stk), dtype=np.int32)
    t0_dates = sorted(ev_stk["t0_date"].unique().tolist())

    # 1. Fundamentals (a_fundamentals + a_three_statements) strictly NOTICE_DATE <= t0_date
    print("[FACTORS] Attaching PIT fundamentals & 3-statements...", flush=True)
    fin = pd.read_parquet(
        DATA_DIR / "a_fundamentals_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "SECURITY_NAME_ABBR", "REPORTDATE", "NOTICE_DATE", "YSTZ", "SJLTZ", "XSMLL", "WEIGHTAVG_ROE", "PARENT_NETPROFIT", "BASIC_EPS", "DEDUCT_BASIC_EPS", "data_source"],
    )
    fin["c6"] = fin["SECURITY_CODE"].astype(str).str.zfill(6)
    fin["ntc_str"] = pd.to_datetime(fin["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    fin["rpt_str"] = pd.to_datetime(fin["REPORTDATE"]).dt.strftime("%Y-%m-%d")
    fin["_prio"] = np.where(fin["data_source"] == "RPT_LICO_FN_CPD", 0, 1)
    fin = fin[fin["ntc_str"] <= "2026-11-26"].sort_values(["c6", "rpt_str", "_prio", "ntc_str"]).drop_duplicates(["c6", "rpt_str"], keep="first")
    fin["ntc_idx"] = np.searchsorted(all_cal, fin["ntc_str"].to_numpy(dtype=str), side="left").astype(np.int32)
    fin = fin[fin["ntc_idx"] < n_cal].sort_values(["ntc_idx", "c6", "rpt_str"]).drop_duplicates(["ntc_idx", "c6"], keep="last")

    # Three-statements for DEDUCT_PARENT_NETPROFIT & exact deduct YoY & shares
    ts = pd.read_parquet(
        DATA_DIR / "a_three_statements_pit_2015_2026.parquet",
        columns=["code", "report_date", "NOTICE_DATE", "TOTAL_OPERATE_INCOME", "PARENT_NETPROFIT", "DEDUCT_PARENT_NETPROFIT", "TOTAL_SHARES_PIT", "gross_margin", "rev_yoy", "np_yoy", "contract_liab_yoy"],
    )
    ts["c6"] = ts["code"].astype(str).str.zfill(6)
    ts["ntc_str"] = ts["NOTICE_DATE"].astype(str).str.slice(0, 10)
    ts["rpt_str"] = ts["report_date"].astype(str).str.slice(0, 10)
    ts = ts[ts["ntc_str"] <= "2026-11-26"].sort_values(["c6", "ntc_str", "rpt_str"]).reset_index(drop=True)

    # Compute causal deduct_np_yoy & TTM NP strictly in ntc_str order
    ts["yr"] = ts["rpt_str"].str.slice(0, 4).astype(np.int32)
    ts["qm"] = ts["rpt_str"].str.slice(5, 7).astype(np.int32) // 3
    ded_yoy = np.full(len(ts), np.nan, dtype=np.float64)
    np_ttm_arr = np.full(len(ts), np.nan, dtype=np.float64)
    prev_c6 = ""
    hist_map = {}
    for i, r in enumerate(ts.itertuples(index=False)):
        c6 = r.c6
        if c6 != prev_c6:
            prev_c6 = c6
            hist_map.clear()
        yr, qm = int(r.yr), int(r.qm)
        np_v = r.PARENT_NETPROFIT
        ded_v = r.DEDUCT_PARENT_NETPROFIT
        hist_map[(yr, qm)] = (np_v, ded_v)
        if np.isfinite(ded_v) and (yr - 1, qm) in hist_map:
            p_ded = hist_map[(yr - 1, qm)][1]
            if np.isfinite(p_ded) and abs(p_ded) >= 1e6 and p_ded > 0:
                ded_yoy[i] = float(np.clip((ded_v / p_ded - 1.0) * 100.0, -200.0, 500.0))
        if qm == 4:
            np_ttm_arr[i] = np_v
        elif (yr - 1, 4) in hist_map and (yr - 1, qm) in hist_map:
            fy, sq = hist_map[(yr - 1, 4)][0], hist_map[(yr - 1, qm)][0]
            if np.isfinite(np_v) and np.isfinite(fy) and np.isfinite(sq):
                np_ttm_arr[i] = np_v + fy - sq
    ts["deduct_np_yoy"] = ded_yoy
    ts["np_ttm_ts"] = np_ttm_arr
    ts["ntc_idx"] = np.searchsorted(all_cal, ts["ntc_str"].to_numpy(dtype=str), side="left").astype(np.int32)
    ts = ts[ts["ntc_idx"] < n_cal].sort_values(["ntc_idx", "c6", "rpt_str"]).drop_duplicates(["ntc_idx", "c6"], keep="last")

    m_fin = pd.merge_asof(
        ev_stk[["_row", "t0_idx", "c6"]],
        fin[["ntc_idx", "c6", "SECURITY_NAME_ABBR", "YSTZ", "SJLTZ", "XSMLL", "WEIGHTAVG_ROE", "PARENT_NETPROFIT", "BASIC_EPS"]].sort_values(["ntc_idx", "c6"]),
        left_on="t0_idx", right_on="ntc_idx", by="c6", direction="backward",
    ).sort_values("_row")
    m_ts = pd.merge_asof(
        ev_stk[["_row", "t0_idx", "c6"]],
        ts[["ntc_idx", "c6", "deduct_np_yoy", "np_ttm_ts", "TOTAL_SHARES_PIT", "gross_margin", "rev_yoy", "np_yoy", "contract_liab_yoy"]].sort_values(["ntc_idx", "c6"]),
        left_on="t0_idx", right_on="ntc_idx", by="c6", direction="backward",
    ).sort_values("_row")

    ev_stk["rev_yoy"] = np.where(m_fin["YSTZ"].notna(), m_fin["YSTZ"], m_ts["rev_yoy"] * 100.0).astype(np.float32)
    ev_stk["np_yoy"] = np.where(m_fin["SJLTZ"].notna(), m_fin["SJLTZ"], m_ts["np_yoy"] * 100.0).astype(np.float32)
    ev_stk["deduct_np_yoy"] = m_ts["deduct_np_yoy"].to_numpy(dtype=np.float32)
    ev_stk["gross_margin"] = np.where(m_fin["XSMLL"].notna(), m_fin["XSMLL"], m_ts["gross_margin"] * 100.0).astype(np.float32)
    ev_stk["roe"] = m_fin["WEIGHTAVG_ROE"].to_numpy(dtype=np.float32)
    ev_stk["contract_liab_yoy"] = (m_ts["contract_liab_yoy"].to_numpy(dtype=np.float32) * 100.0)
    ev_stk["pit_name"] = m_fin["SECURITY_NAME_ABBR"].fillna("").to_numpy()

    # Compute PIT Total MV, PE_TTM & PEG (using G3 = deduct_np_yoy or np_yoy, never sell-side consensus)
    sh_est = np.where(
        m_ts["TOTAL_SHARES_PIT"].notna() & (m_ts["TOTAL_SHARES_PIT"] > 0),
        m_ts["TOTAL_SHARES_PIT"].to_numpy(dtype=np.float64),
        np.where(m_fin["PARENT_NETPROFIT"].notna() & m_fin["BASIC_EPS"].notna() & (m_fin["BASIC_EPS"].abs() >= 0.01),
                 m_fin["PARENT_NETPROFIT"].to_numpy(dtype=np.float64) / m_fin["BASIC_EPS"].to_numpy(dtype=np.float64), np.nan)
    )
    tot_mv_yi = np.where(
        np.isfinite(sh_est) & (sh_est > 0),
        np.maximum(ev_stk["mcap_yi_t0"].to_numpy(dtype=np.float64), ev_stk["close_t0"].to_numpy(dtype=np.float64) * sh_est / 1e8),
        ev_stk["mcap_yi_t0"].to_numpy(dtype=np.float64),
    )
    np_ttm_yi = m_ts["np_ttm_ts"].to_numpy(dtype=np.float64) / 1e8
    pe_ttm = np.where((np_ttm_yi > 0.01) & (tot_mv_yi > 0), np.clip(tot_mv_yi / np_ttm_yi, 1.0, 500.0), np.nan)
    g3_pct = np.where(ev_stk["deduct_np_yoy"].notna(), ev_stk["deduct_np_yoy"].to_numpy(dtype=np.float64), ev_stk["np_yoy"].to_numpy(dtype=np.float64))
    peg_ttm = np.where((pe_ttm > 0) & np.isfinite(g3_pct) & (g3_pct >= 5.0), np.clip(pe_ttm / np.minimum(g3_pct, 300.0), 0.02, 20.0), np.nan)
    ev_stk["total_mv_yi_t0"] = tot_mv_yi.astype(np.float32)
    ev_stk["np_ttm_yi"] = np_ttm_yi.astype(np.float32)
    ev_stk["pe_ttm_t0"] = pe_ttm.astype(np.float32)
    ev_stk["peg_t0"] = peg_ttm.astype(np.float32)
    del fin, ts, m_fin, m_ts
    gc.collect()

    # 2. Positive Earnings Preannouncements (last 90 calendar days <= t0_date)
    print("[FACTORS] Attaching PIT preannouncements...", flush=True)
    pred = pd.read_parquet(
        DATA_DIR / "a_earnings_preannounce_pit_2015_2026.parquet",
        columns=["SECURITY_CODE", "NOTICE_DATE", "PREDICT_FINANCE", "PREDICT_TYPE", "ADD_AMP_LOWER", "ADD_AMP_UPPER"],
    )
    pred["c6"] = pred["SECURITY_CODE"].astype(str).str.zfill(6)
    pred["ntc_str"] = pd.to_datetime(pred["NOTICE_DATE"]).dt.strftime("%Y-%m-%d")
    pred = pred[pred["ntc_str"] <= "2026-11-26"].copy()
    prio_map = {"归属于上市公司股东的净利润": 0, "净利润": 1, "扣除非经常性损益后的净利润": 2}
    pred["_fp"] = pred["PREDICT_FINANCE"].map(prio_map).fillna(9).astype(np.int8)
    pred = pred[pred["_fp"] <= 2].sort_values(["c6", "ntc_str", "_fp"]).drop_duplicates(["c6", "ntc_str"], keep="first")
    pred["ntc_idx"] = np.searchsorted(all_cal, pred["ntc_str"].to_numpy(dtype=str), side="left").astype(np.int32)
    pred = pred[pred["ntc_idx"] < n_cal].copy()
    pred["amp_mid"] = (pred["ADD_AMP_LOWER"] + pred["ADD_AMP_UPPER"]) / 2.0
    pred["amp_mid"] = pred["amp_mid"].fillna(pred["ADD_AMP_LOWER"]).fillna(pred["ADD_AMP_UPPER"])
    pos_types = {"预增", "略增", "扭亏", "续盈", "减亏"}
    pred["is_pos"] = pred["PREDICT_TYPE"].isin(pos_types).astype(np.int8)

    m_pre = pd.merge_asof(
        ev_stk[["_row", "t0_idx", "c6"]],
        pred[["ntc_idx", "c6", "is_pos", "amp_mid"]].sort_values(["ntc_idx", "c6"]),
        left_on="t0_idx", right_on="ntc_idx", by="c6", direction="backward",
    ).sort_values("_row")
    age_pre = ev_stk["t0_idx"].to_numpy(dtype=np.float32) - m_pre["ntc_idx"].to_numpy(dtype=np.float32)
    in_90d = np.isfinite(age_pre) & (age_pre <= 65.0)  # ~65 trading days ≈ 90 calendar days
    ev_stk["pos_preann_90d"] = np.where(in_90d & (m_pre["is_pos"].to_numpy() == 1), 1, 0).astype(np.int8)
    ev_stk["preann_amp_mid"] = np.where(in_90d, m_pre["amp_mid"].to_numpy(dtype=np.float32), np.nan).astype(np.float32)
    del pred, m_pre
    gc.collect()

    # 3. Mutual Fund Holdings strictly pit_avail_date <= t0_date
    print("[FACTORS] Attaching PIT mutual fund holdings...", flush=True)
    fh = pd.read_parquet(
        DATA_DIR / "a_fund_holdings_pit_2015_2026.parquet",
        columns=["code", "report_date", "pit_avail_date", "fund_cnt", "hold_pct_float", "fund_cnt_yoy", "hold_pct_float_yoy", "fund_cnt_qoq", "hold_pct_float_qoq"],
    )
    fh["c6"] = fh["code"].astype(str).str.zfill(6)
    fh["avail_idx"] = np.searchsorted(all_cal, fh["pit_avail_date"].astype(str).to_numpy(dtype=str), side="left").astype(np.int32)
    fh = fh[fh["avail_idx"] < n_cal].sort_values(["c6", "report_date", "avail_idx"]).reset_index(drop=True)
    # Compute same-scope sequential change (Q1 vs prior Q3, Q2 vs prior FY, Q3 vs prior Q1, Q4 vs prior Q2)
    fh["qm"] = fh["report_date"].str.slice(5, 7)
    fh["is_full_rpt"] = fh["qm"].isin(["06", "12"]).astype(np.int8)
    fh = fh.sort_values(["c6", "is_full_rpt", "report_date"]).reset_index(drop=True)
    fh["fund_cnt_scope_chg"] = fh.groupby(["c6", "is_full_rpt"], sort=False)["fund_cnt"].diff().astype(np.float32)
    fh["hold_pct_scope_chg"] = fh.groupby(["c6", "is_full_rpt"], sort=False)["hold_pct_float"].diff().astype(np.float32)
    fh = fh.sort_values(["avail_idx", "c6", "report_date"]).drop_duplicates(["avail_idx", "c6"], keep="last")

    m_fh = pd.merge_asof(
        ev_stk[["_row", "t0_idx", "c6"]],
        fh[["avail_idx", "c6", "fund_cnt", "hold_pct_float", "fund_cnt_yoy", "hold_pct_float_yoy", "fund_cnt_scope_chg", "hold_pct_scope_chg"]].sort_values(["avail_idx", "c6"]),
        left_on="t0_idx", right_on="avail_idx", by="c6", direction="backward",
    ).sort_values("_row")
    ev_stk["fund_cnt"] = m_fh["fund_cnt"].fillna(0).to_numpy(dtype=np.float32)
    ev_stk["hold_pct_float"] = m_fh["hold_pct_float"].fillna(0).to_numpy(dtype=np.float32)
    ev_stk["fund_cnt_yoy"] = m_fh["fund_cnt_yoy"].to_numpy(dtype=np.float32)
    ev_stk["hold_pct_yoy"] = m_fh["hold_pct_float_yoy"].to_numpy(dtype=np.float32)
    ev_stk["fund_cnt_scope_chg"] = m_fh["fund_cnt_scope_chg"].to_numpy(dtype=np.float32)
    ev_stk["hold_pct_scope_chg"] = m_fh["hold_pct_scope_chg"].to_numpy(dtype=np.float32)
    del fh, m_fh
    gc.collect()

    # 4. SW2021 PIT Industry + T0 sector rank & intra-sector rank
    print("[FACTORS] Attaching PIT Shenwan L3 industries...", flush=True)
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet", columns=["code", "sw1", "sw2", "sw3", "start_date"])
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw = sw[sw["start_date"] <= "2026-11-26"].copy()
    sw["sw_idx"] = np.searchsorted(all_cal, sw["start_date"].astype(str).to_numpy(dtype=str), side="left").astype(np.int32)
    sw = sw[sw["sw_idx"] < n_cal].sort_values(["sw_idx", "c6"]).drop_duplicates(["sw_idx", "c6"], keep="last")
    m_sw = pd.merge_asof(
        ev_stk[["_row", "t0_idx", "c6"]],
        sw[["sw_idx", "c6", "sw1", "sw2", "sw3"]].sort_values(["sw_idx", "c6"]),
        left_on="t0_idx", right_on="sw_idx", by="c6", direction="backward",
    ).sort_values("_row")
    ev_stk["sw1"] = m_sw["sw1"].fillna("").to_numpy()
    ev_stk["sw2"] = m_sw["sw2"].fillna("").to_numpy()
    ev_stk["sw3"] = m_sw["sw3"].fillna("").to_numpy()

    # Compute SW3 mean ret_t0 & sector rank on T0 (for SW3 with >= 3 stocks on T0)
    valid_sw3 = ev_stk[ev_stk["sw3"] != ""].copy()
    sw3_agg = valid_sw3.groupby(["t0_idx", "sw3"], as_index=False).agg(
        sw3_n=("ret_t0", "count"),
        sw3_ret_t0=("ret_t0", "mean"),
        sw3_spike_t0=("vol_spike_t0", "median"),
    )
    sw3_agg_big = sw3_agg[sw3_agg["sw3_n"] >= 3].copy()
    sw3_agg_big["sw3_ret_rank_pct"] = sw3_agg_big.groupby("t0_idx")["sw3_ret_t0"].rank(pct=True, ascending=True).astype(np.float32)
    ev_stk = ev_stk.merge(sw3_agg_big[["t0_idx", "sw3", "sw3_n", "sw3_ret_t0", "sw3_ret_rank_pct"]], on=["t0_idx", "sw3"], how="left")
    ev_stk["in_sw3_rank_pct"] = np.where(
        ev_stk["sw3_n"].fillna(0) >= 3,
        ev_stk.groupby(["t0_idx", "sw3"])["ret_t0"].rank(pct=True, ascending=True),
        np.nan,
    ).astype(np.float32)
    del sw, m_sw, valid_sw3, sw3_agg, sw3_agg_big
    gc.collect()

    # 5. LHB 60d Institutional Net Buy (2021-2026, strictly TRADE_DATE <= t0_date)
    print("[FACTORS] Attaching PIT LHB 60d institutional net buy...", flush=True)
    lb = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_buy.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET"])
    ls = pd.read_parquet(SIM / "backtest/2026-10-20-lhasa/lhb_sell.parquet", columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "BUY", "SELL", "NET"])
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb = lhb[lhb["OPERATEDEPT_NAME"].fillna("").str.contains("机构专用", regex=False)].copy()
    lhb["dt"] = lhb["TRADE_DATE"].astype(str).str.slice(0, 10)
    lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str.zfill(6)
    lhb["net_val"] = lhb["NET"].fillna(lhb["BUY"].fillna(0) - lhb["SELL"].fillna(0))
    # Deduplicate same TRADE_DATE + SECURITY_CODE + BUY + SELL in case seat appears in both buy/sell tables
    lhb = lhb.drop_duplicates(["dt", "c6", "OPERATEDEPT_NAME", "BUY", "SELL"])
    lhb_daily = lhb.groupby(["c6", "dt"], as_index=False)["net_val"].sum()
    lhb_daily["di"] = np.searchsorted(all_cal, lhb_daily["dt"].to_numpy(dtype=str), side="left").astype(np.int32)
    lhb_map = {c: (g["di"].to_numpy(dtype=np.int32), g["net_val"].to_numpy(dtype=np.float64)) for c, g in lhb_daily.sort_values(["c6", "di"]).groupby("c6")}

    lhb_net_60d = np.full(len(ev_stk), np.nan, dtype=np.float32)
    t0_idx_arr = ev_stk["t0_idx"].to_numpy(dtype=np.int32)
    c6_arr = ev_stk["c6"].to_numpy()
    t0_dt_arr = ev_stk["t0_date"].to_numpy()
    for i in range(len(ev_stk)):
        if t0_dt_arr[i] < "2021-04-01":  # LHB starts 2021-01-04 -> 60d full window from 2021-04-01
            continue
        pair = lhb_map.get(c6_arr[i])
        if pair is None:
            lhb_net_60d[i] = 0.0
        else:
            dis, vals = pair
            ti = t0_idx_arr[i]
            hi = np.searchsorted(dis, ti, side="right")
            lo = np.searchsorted(dis, ti - 59, side="left")
            lhb_net_60d[i] = float(vals[lo:hi].sum() / 1e8) if hi > lo else 0.0
    ev_stk["lhb_inst_net_60d_yi"] = lhb_net_60d
    del lb, ls, lhb, lhb_daily, lhb_map
    gc.collect()

    # 6. CNINFO IR QA (2021-2026, strictly pub_datetime_cst < T0 15:00:00)
    print("[FACTORS] Attaching PIT CNINFO IR QA (60d count)...", flush=True)
    conn_ir = sqlite3.connect(f"file:{DATA_DIR / 'cninfo_ir_qa_5y_pit.db'}?mode=ro", uri=True)
    ir_rows = conn_ir.execute("SELECT sec_code, pub_datetime_cst, text_len FROM ir_qa WHERE pub_datetime_cst < '2026-11-26 15:00:00'").fetchall()
    conn_ir.close()
    ir_df = pd.DataFrame(ir_rows, columns=["c6", "pub_dt", "text_len"])
    ir_df["c6"] = ir_df["c6"].astype(str).str.zfill(6)
    ir_df["dt"] = ir_df["pub_dt"].str.slice(0, 10)
    ir_df["tm"] = ir_df["pub_dt"].str.slice(11, 19)
    # Available at T0 15:00 if pub_dt < T0 15:00:00 -> map date_idx: if dt is trading day and tm < 15:00 -> pos_left, else pos_right
    p_l = np.searchsorted(all_cal, ir_df["dt"].to_numpy(dtype=str), side="left")
    p_r = np.searchsorted(all_cal, ir_df["dt"].to_numpy(dtype=str), side="right")
    is_trd = (p_l < n_cal) & (all_cal[np.minimum(p_l, n_cal - 1)] == ir_df["dt"].to_numpy(dtype=str))
    ir_df["avail_di"] = np.where(is_trd & (ir_df["tm"].to_numpy(dtype=str) < "15:00:00"), p_l, p_r).astype(np.int32)
    ir_df = ir_df[ir_df["avail_di"] < n_cal].sort_values(["c6", "avail_di"])
    ir_map = {c: g["avail_di"].to_numpy(dtype=np.int32) for c, g in ir_df.groupby("c6")}

    ir_cnt_60d = np.full(len(ev_stk), np.nan, dtype=np.float32)
    for i in range(len(ev_stk)):
        if t0_dt_arr[i] < "2021-04-01":
            continue
        arr = ir_map.get(c6_arr[i])
        if arr is None:
            ir_cnt_60d[i] = 0.0
        else:
            ti = t0_idx_arr[i]
            hi = np.searchsorted(arr, ti, side="right")
            lo = np.searchsorted(arr, ti - 59, side="left")
            ir_cnt_60d[i] = float(hi - lo)
    ev_stk["ir_cnt_60d"] = ir_cnt_60d
    del ir_df, ir_map
    gc.collect()

    # 7. Flash News 60d mention density for 2021-2026 (strictly pub_datetime_cst < T0 15:00:00)
    print("[FACTORS] Attaching PIT Flash News mention count (2021-2026 <= 2026-11-11)...", flush=True)
    # Build stock name map per c6 (clean non-ST prefix, >=2 chars)
    c6_to_names: dict[str, list[str]] = {}
    for c6_k, nm in zip(ev_stk["c6"], ev_stk["pit_name"]):
        if not nm:
            continue
        clean = nm.replace("*ST", "").replace("ST", "").replace(" ", "").strip()
        if len(clean) >= 2 and c6_k not in c6_to_names:
            c6_to_names[c6_k] = clean
    # Also load a_daily latest names fallback from today snapshot if needed
    snap = pd.read_parquet(OUT_DIR / "today_20261127_close_snapshot.parquet", columns=["c6", "name"])
    for c6_k, nm in zip(snap["c6"], snap["name"]):
        if c6_k not in c6_to_names and isinstance(nm, str):
            clean = nm.replace("*ST", "").replace("ST", "").replace(" ", "").strip()
            if len(clean) >= 2:
                c6_to_names[c6_k] = clean

    import re
    from collections import Counter

    def _build_trie_regex(words: list[str]) -> re.Pattern:
        tree: dict = {}
        for w in words:
            node = tree
            for ch in w:
                node = node.setdefault(ch, {})
            node[""] = True
        def _compile(node: dict) -> str:
            if len(node) == 1 and "" in node:
                return ""
            alts = []
            has_end = "" in node
            for ch, sub in node.items():
                if ch == "":
                    continue
                alts.append(re.escape(ch) + _compile(sub))
            body = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
            return f"(?:{body})?" if has_end else body
        return re.compile(_compile(tree))

    fn_dates = sorted([d for d in t0_dates if "2021-04-01" <= d <= "2026-11-11"])
    name_to_c6s: dict[str, list[str]] = {}
    for c6_k, nm_k in c6_to_names.items():
        name_to_c6s.setdefault(nm_k, []).append(c6_k)
    uniq_names = sorted(name_to_c6s.keys(), key=len, reverse=True)
    pat = _build_trie_regex(uniq_names)

    # Merge overlapping [d - 60cal, d 15:00:00) intervals so each day is scanned ONCE
    intervals = sorted([((pd.Timestamp(d) - pd.Timedelta(days=60)).strftime("%Y-%m-%d 00:00:00"), f"{d} 15:00:00") for d in fn_dates])
    merged_ivs: list[list[str]] = []
    for s_dt, e_dt in intervals:
        if not merged_ivs or s_dt > merged_ivs[-1][1]:
            merged_ivs.append([s_dt, e_dt])
        else:
            if e_dt > merged_ivs[-1][1]:
                merged_ivs[-1][1] = e_dt

    conn_fn = sqlite3.connect(f"file:{DATA_DIR / 'flash_news_5y_pit.db'}?mode=ro", uri=True)
    slot_cnts: dict[str, Counter] = {}
    for iv_i, (s_dt, e_dt) in enumerate(merged_ivs):
        rows_fn = conn_fn.execute(
            "SELECT pub_datetime_cst, title, content FROM flash_news WHERE pub_datetime_cst >= ? AND pub_datetime_cst < ?",
            (s_dt, e_dt),
        ).fetchall()
        by_slot: dict[str, list[str]] = {}
        for pdt, t, c in rows_fn:
            slot = f"{pdt[:10]}_{'0' if pdt[11:19] < '15:00:00' else '1'}"
            by_slot.setdefault(slot, []).append(f"{t or ''} {c or ''}")
        for slot, texts in by_slot.items():
            slot_cnts[slot] = Counter(pat.findall("\n".join(texts)))
        del rows_fn, by_slot
        print(f"  [FLASH] Interval {iv_i+1}/{len(merged_ivs)} ({s_dt[:10]}..{e_dt[:10]}) done", flush=True)
    conn_fn.close()

    all_slots = sorted(slot_cnts.keys())
    fn_counts: dict[tuple[str, str], int] = {}
    for d in fn_dates:
        s_slot = (pd.Timestamp(d) - pd.Timedelta(days=60)).strftime("%Y-%m-%d_0")
        e_slot = f"{d}_0"
        agg_c = Counter()
        for sl in all_slots:
            if s_slot <= sl <= e_slot:
                agg_c.update(slot_cnts[sl])
        for nm_k, cnt in agg_c.items():
            for c6_k in name_to_c6s[nm_k]:
                fn_counts[(d, c6_k)] = cnt
    del slot_cnts

    fn_arr = np.full(len(ev_stk), np.nan, dtype=np.float32)
    for i in range(len(ev_stk)):
        d = t0_dt_arr[i]
        if "2021-04-01" <= d <= "2026-11-11":
            fn_arr[i] = float(fn_counts.get((d, c6_arr[i]), 0))
    ev_stk["flash_news_60d"] = fn_arr
    gc.collect()

    ev_stk = ev_stk.drop(columns=["_row"])
    return ev_stk


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-ev-shards", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    ev_df, all_cal, csi300_op, csi300_cl, cyb_op, cyb_cl = select_events()
    print(f"[INIT] Selected {len(ev_df)} unique T0 dates | GroupA={ev_df['is_group_a'].sum()} | GroupB={ev_df['is_group_b'].sum()} (2021-26={ev_df[ev_df['is_group_b']==1]['is_2021_2026'].sum()})", flush=True)
    ev_df.to_csv(OUT_DIR / "historical_t0_dates.csv", index=False)

    if args.from_ev_shards:
        ev_paths = sorted(SHARD_DIR.glob("ev_shard_*.parquet"))
        assert len(ev_paths) == N_SHARDS, f"Expected {N_SHARDS} ev_shards, got {len(ev_paths)}"
        ev_stk = pd.concat([pd.read_parquet(p) for p in ev_paths], ignore_index=True)
    else:
        st_ev = build_pit_st_events(all_cal)
        first_dt_map, _ = pass1_shard_prices()
        ev_stk = pass2_extract_events(ev_df, all_cal, csi300_op, csi300_cl, cyb_op, cyb_cl, first_dt_map, st_ev)
    print(f"[PASS2] Extracted {len(ev_stk)} event-stock rows | RSS={rss_mb()} MB", flush=True)

    ev_stk = attach_pit_factors(ev_stk, all_cal)
    out_p = OUT_DIR / "historical_surge_events_pit.parquet"
    ev_stk.to_parquet(out_p, index=False, compression="snappy")
    shutil.rmtree(SHARD_DIR, ignore_errors=True)
    print(f"[DONE] Saved {out_p} ({len(ev_stk)} rows, {ev_stk.shape[1]} cols) in {time.time()-t0:.1f}s | Peak RSS={rss_mb()} MB", flush=True)


if __name__ == "__main__":
    main()
