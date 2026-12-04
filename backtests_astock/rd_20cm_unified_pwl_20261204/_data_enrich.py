#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_data_enrich.py — Enrich 20cm PIT panel with 10cm leader zt_micro_tape, 09:25 plate resonance, and market-relative normalization."""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import datetime
import json
import pickle
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
DATA_DIR = SIM / "data"
PB_DIR = SIM / "backtests_astock/rd_20cm_sector_playbooks_20261204"
PB_CACHE = PB_DIR / "_cache"
OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

if str(PB_DIR) not in sys.path:
    sys.path.insert(0, str(PB_DIR))
import _pit_data_lib as pdl  # noqa: E402
import _sim_eval_lib as sel  # noqa: E402

FORBIDDEN_FWD_COLS = frozenset({
    "fwd_ew_ex_1d", "fwd_ew_ex_2d", "fwd_ew_ex_5d",
    "fwd_oc_ex_1d", "fwd_oc_ex_2d", "fwd_zt_cnt_1d", "fwd_zt_rate_1d",
})


def assert_no_fwd(df: pd.DataFrame) -> None:
    bad = [c for c in df.columns if c in FORBIDDEN_FWD_COLS or str(c).startswith("fwd_")]
    assert not bad, f"FORBIDDEN fwd_* columns: {bad}"


def load_zt_micro_ro(max_dt: str) -> dict[tuple[str, str], tuple[float, int, int]]:
    """Load strictly read-only zt_micro_tape (?mode=ro, uri=True): (dt, c6) -> (seal_yi, open_board_cnt, hhmm)."""
    db_path = DATA_DIR / "zt_micro_tape_5y_pit.db"
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "SELECT trade_date, sec_code, seal_amount, open_board_count, first_seal_time "
            "FROM zt_micro_tape WHERE trade_date <= ?",
            (max_dt,),
        ).fetchall()
    finally:
        con.close()
    out: dict[tuple[str, str], tuple[float, int, int]] = {}
    for dt_s, sc, sa, obc, fst in rows:
        c6 = str(sc).strip()[:6].zfill(6)
        seal_yi = float(sa or 0.0) / 1e8
        hhmm = int(str(fst or "15:00:00").replace(":", "")[:4]) if fst else 1500
        out[(str(dt_s)[:10], c6)] = (seal_yi, int(obc or 0), hhmm)
    return out


def build_all_market_and_plate_0925(max_dt: str = "2026-12-03") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute strictly PIT market totals (<=T-1), 20cm morning yizi, and KPL plate 09:25 resonance + 10cm leader tape."""
    t0 = time.time()
    print("[Enrich] Loading merged 10cm+20cm price panel & chip ST/rfmv...", flush=True)
    df_all = pdl.load_merged_price_panel(max_dt)
    sf = pd.read_parquet(
        pdl.STOCK_CHIP_PQ,
        columns=["date", "code6", "is_st", "real_free_mcap_yi", "listed_days"],
        filters=[("date", "<=", max_dt)],
    )
    df_all = df_all.merge(sf, left_on=["dt", "c6"], right_on=["date", "code6"], how="left", suffixes=("", "_sf"))
    del sf
    df_all["is_st"] = df_all["is_st"].eq(True).to_numpy(bool)
    bar_ord = df_all.groupby("c6", sort=False).cumcount() + 1
    df_all["listed_days"] = df_all["listed_days"].fillna(bar_ord).astype(np.int32)
    pre_c = df_all["pre_c"].to_numpy(np.float64)
    is20 = df_all["is_20cm"].to_numpy(bool)
    is_st = df_all["is_st"].to_numpy(bool)
    lim_up = np.where(is_st, 1.05, np.where(is20, 1.20, 1.10))
    zt_px = np.floor(pre_c * lim_up * 100.0 + 0.5) / 100.0
    valid = (~is_st) & (df_all["listed_days"].to_numpy() > 5) & (df_all["close"].to_numpy() > 0) & (pre_c > 0) & np.isfinite(pre_c)
    min_zt_rt = np.where(is20, 0.190, 0.095)
    df_all["is_zt"] = valid & (df_all["close"].to_numpy(np.float64) >= zt_px - 0.011) & (df_all["ret"].to_numpy(np.float64) >= min_zt_rt)
    df_all["is_yizi_open"] = valid & (df_all["open"].to_numpy(np.float64) >= zt_px - 0.011)

    c6_arr = df_all["c6"].to_numpy()
    zt_arr = df_all["is_zt"].to_numpy()
    streaks = np.zeros(len(df_all), dtype=np.int16)
    cur_c, cur_s = None, 0
    for i in range(len(df_all)):
        if c6_arr[i] != cur_c:
            cur_c, cur_s = c6_arr[i], 0
        cur_s = cur_s + 1 if zt_arr[i] else 0
        streaks[i] = cur_s
    df_all["streak"] = streaks

    # Daily market aggregates on T-1 (then mapped to T)
    df_sub = df_all[df_all["dt"] >= "2020-12-01"].copy()
    cal_all = sorted(df_sub["dt"].unique().tolist())
    sig_map = {cal_all[i]: cal_all[i - 1] for i in range(1, len(cal_all))}

    mkt_grp = df_sub.groupby("dt", sort=True).agg(
        mkt_amt_yi=("amt_yi", "sum"),
        mkt_rfmv_yi=("real_free_mcap_yi", "sum"),
        mkt20_zt=("is_zt", lambda s: int((s.to_numpy() & df_sub.loc[s.index, "is_20cm"].to_numpy()).sum())),
        mkt10_zt=("is_zt", lambda s: int((s.to_numpy() & (~df_sub.loc[s.index, "is_20cm"].to_numpy())).sum())),
        mkt20_yz0925=("is_yizi_open", lambda s: int((s.to_numpy() & df_sub.loc[s.index, "is_20cm"].to_numpy()).sum())),
    )
    mkt_rows = []
    for dt_s in cal_all:
        if dt_s < "2021-01-04":
            continue
        sdt = sig_map[dt_s]
        prev_r = mkt_grp.loc[sdt]
        cur_r = mkt_grp.loc[dt_s]
        mkt_rows.append({
            "dt": dt_s,
            "prev_mkt_amt_yi": float(prev_r["mkt_amt_yi"]),
            "prev_mkt_rfmv_yi": float(prev_r["mkt_rfmv_yi"]),
            "prev_mkt20_zt": int(prev_r["mkt20_zt"]),
            "prev_mkt10_zt": int(prev_r["mkt10_zt"]),
            "mkt20_yz0925": int(cur_r["mkt20_yz0925"]),
        })
    mkt_df = pd.DataFrame(mkt_rows)

    # Load zt_micro_tape (?mode=ro) and KPL plates
    zt_micro = load_zt_micro_ro(max_dt)
    kpl_by_dt: dict[str, list[tuple[str, list[str]]]] = {}
    with open(pdl.KPL_MERGED, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            dt_s = str(d.get("date", ""))[:10]
            if not dt_s or dt_s > max_dt:
                continue
            pls = []
            for p in d.get("plates", []):
                pn = str(p.get("plate", "") or "").strip()
                if not pdl.is_valid_theme(pn):
                    continue
                stks = [str(s[0]).strip()[:6].zfill(6) for s in p.get("stocks", []) if s]
                if stks:
                    pls.append((pn, stks))
            if pls:
                kpl_by_dt[dt_s] = pls

    # Index per-day stats for fast plate aggregation
    day_open_all: dict[str, dict[str, tuple[float, bool, bool]]] = defaultdict(dict)  # dt -> c6 -> (open_ret, yz_open, is_st)
    day_zt10: dict[str, dict[str, tuple[int, float, float]]] = defaultdict(dict)  # dt -> c6 -> (streak, amt_yi, rfmv_yi)
    day_zt_cnt: dict[str, set[str]] = defaultdict(set)
    for dt_v, c6_v, is20_v, isst_v, izt_v, st_v, op_v, yz_v, amt_v, rfm_v in zip(
        df_sub["dt"].to_numpy(), df_sub["c6"].to_numpy(), df_sub["is_20cm"].to_numpy(bool),
        df_sub["is_st"].to_numpy(bool), df_sub["is_zt"].to_numpy(bool), df_sub["streak"].to_numpy(np.int32),
        df_sub["open_ret"].fillna(0.0).to_numpy(np.float64), df_sub["is_yizi_open"].to_numpy(bool),
        df_sub["amt_yi"].fillna(0.0).to_numpy(np.float64), df_sub["real_free_mcap_yi"].fillna(10.0).to_numpy(np.float64),
    ):
        day_open_all[dt_v][c6_v] = (float(op_v), bool(yz_v), bool(isst_v))
        if izt_v and not isst_v:
            day_zt_cnt[dt_v].add(c6_v)
            if not is20_v:
                day_zt10[dt_v][c6_v] = (int(st_v), float(amt_v), float(max(0.5, rfm_v)))

    # Warm up rolling 180d KPL membership strictly before 2020-12-01
    plate_last_180: dict[str, dict[str, int]] = defaultdict(dict)
    for dt_k in sorted(kpl_by_dt.keys()):
        if dt_k >= "2020-12-01":
            break
        o_k = datetime.date.fromisoformat(dt_k).toordinal()
        for pn, stks in kpl_by_dt[dt_k]:
            d180 = plate_last_180[pn]
            for c6 in stks:
                d180[c6] = o_k

    plate_rows: list[dict[str, Any]] = []
    for idx_d in range(1, len(cal_all)):
        sig_dt = cal_all[idx_d - 1]
        buy_dt = cal_all[idx_d]
        o_sig = datetime.date.fromisoformat(sig_dt).toordinal()
        pls_t1 = kpl_by_dt.get(sig_dt, [])
        for pn, stks in pls_t1:
            d180 = plate_last_180[pn]
            for c6 in stks:
                d180[c6] = o_sig
        if buy_dt < "2021-01-04" or not pls_t1:
            continue

        zt10_t1 = day_zt10.get(sig_dt, {})
        zt_all_t1 = day_zt_cnt.get(sig_dt, set())
        op_t = day_open_all.get(buy_dt, {})

        for pn, _ in pls_t1:
            d180 = {c: od for c, od in plate_last_180[pn].items() if (o_sig - od) <= 180}
            plate_last_180[pn] = d180
            mem180 = list(d180.keys())

            # 10cm leader in plate
            p_zt10 = []
            for c in mem180:
                if c in zt10_t1:
                    st_i, amt_i, rfm_i = zt10_t1[c]
                    seal_yi, obc, hhmm = zt_micro.get((sig_dt, c), (0.0, 0, 1500))
                    p_zt10.append((st_i, seal_yi, amt_i, rfm_i, obc, hhmm, c))
            if p_zt10:
                best = max(p_zt10)
                _, seal_yi, amt_i, rfm_i, obc, hhmm, lead_c6 = best
                seal_rfmv_pct = (seal_yi / rfm_i) * 100.0 if seal_yi > 0 else 0.0
            else:
                seal_yi, seal_rfmv_pct, obc, hhmm = 0.0, 0.0, 0, 1500

            # Plate morning 09:25 breadth across ALL 10cm+20cm active members in mem180
            ops = []
            yz_cnt = 0
            str_cnt = 0
            for c in mem180:
                rec = op_t.get(c)
                if rec is None or rec[2]:
                    continue
                op_v, yz_v, _ = rec
                ops.append(op_v)
                if yz_v:
                    yz_cnt += 1
                if yz_v or op_v >= 0.02:
                    str_cnt += 1
            n_act = len(ops)
            p_prev_zt = sum(1 for c in mem180 if c in zt_all_t1)
            plate_rows.append({
                "dt": buy_dt,
                "d10_plate": pn,
                "d10_seal_yi": seal_yi,
                "d10_seal_rfmv_pct": seal_rfmv_pct,
                "d10_open_board_cnt": obc,
                "d10_first_seal_hhmm": hhmm,
                "plate_mem_cnt": n_act,
                "plate_0925_strong_cnt": str_cnt,
                "plate_0925_yz_cnt": yz_cnt,
                "plate_0925_sum_open": float(sum(ops)) if ops else 0.0,
                "plate_prev_zt_cnt": p_prev_zt,
            })

    plate_df = pd.DataFrame(plate_rows).drop_duplicates(subset=["dt", "d10_plate"], keep="first")
    print(f"[Enrich] Built market ({len(mkt_df)}d) & plate_0925 ({len(plate_df)} rows) in {time.time()-t0:.1f}s", flush=True)
    return mkt_df, plate_df


def run_enrich(max_dt: str = "2026-12-03") -> None:
    t0 = time.time()
    df = pd.read_parquet(PB_CACHE / "panel20_full.parquet")
    assert_no_fwd(df)
    assert not df["ticker"].astype(str).str.endswith(".BJ").any(), "BJ stock found"

    mkt_df, plate_df = build_all_market_and_plate_0925(max_dt)
    df = df.merge(mkt_df, on="dt", how="left")
    df = df.merge(plate_df, on=["dt", "d10_plate"], how="left")

    # Exclude self from plate 09:25 breadth (zero self-contamination!)
    op_self = df["open_ret"].fillna(0.0).to_numpy(np.float64)
    yz_self = df["is_yizi_open"].fillna(False).to_numpy(bool)
    str_self = (yz_self | (op_self >= 0.02)).astype(np.int32)
    p_mem = np.maximum(1, df["plate_mem_cnt"].fillna(1).to_numpy(np.int32) - 1)
    p_str = np.maximum(0, df["plate_0925_strong_cnt"].fillna(0).to_numpy(np.int32) - str_self)
    p_yz = np.maximum(0, df["plate_0925_yz_cnt"].fillna(0).to_numpy(np.int32) - yz_self.astype(np.int32))
    p_sum_op = df["plate_0925_sum_open"].fillna(0.0).to_numpy(np.float64) - op_self

    df["plate_0925_strong_cnt_ex"] = p_str
    df["plate_0925_strong_frac_ex"] = p_str / p_mem
    df["plate_0925_yz_cnt_ex"] = p_yz
    df["plate_0925_mean_open_ex"] = p_sum_op / p_mem

    # 100% Market-relative normalization (Ch. 2.3)
    mkt_amt = np.maximum(df["prev_mkt_amt_yi"].fillna(8000.0).to_numpy(np.float64), 100.0)
    mkt_rfmv = np.maximum(df["prev_mkt_rfmv_yi"].fillna(200000.0).to_numpy(np.float64), 1000.0)
    df["stk_amt_mkt_bps"] = (df["prev_amt_yi"].fillna(0.0).to_numpy(np.float64) / mkt_amt) * 10000.0
    df["stk_amt20_mkt_bps"] = (df["prev_amt_20d_mean"].fillna(0.0).to_numpy(np.float64) / mkt_amt) * 10000.0
    df["stk_amt_vs_ma20"] = df["prev_amt_yi"].fillna(0.0).to_numpy(np.float64) / np.maximum(df["prev_amt_20d_mean"].fillna(0.05).to_numpy(np.float64), 0.05)
    df["stk_rfmv_mkt_bps"] = (df["prev_real_free_mcap_yi"].fillna(0.0).to_numpy(np.float64) / mkt_rfmv) * 10000.0
    df["d10_seal_mkt_bps"] = (df["d10_seal_yi"].fillna(0.0).to_numpy(np.float64) / mkt_amt) * 10000.0
    df["prev_real_turn"] = (df["prev_amt_yi"].fillna(0.0).to_numpy(np.float64) / np.maximum(df["prev_real_free_mcap_yi"].fillna(0.5).to_numpy(np.float64), 0.5)) * 100.0
    df["d10_lead_lag_5d"] = df["d10_ret_5d"].fillna(0.0).to_numpy(np.float64) - df["prev_ret_5d"].fillna(0.0).to_numpy(np.float64)

    # Strict standard A-share hygiene gate (non-ST, age>10, non-yizi_open, non-tox90/reg10, prev_amt_yi >= 1.0)
    df["hygiene_std"] = df["hygiene_ok"].to_numpy(bool) & (df["prev_amt_yi"].fillna(0.0).to_numpy(np.float64) >= 1.0)

    # Recompute matched raw_bench on hygiene_std for exact apples-to-apples selection_alpha
    with open(PB_CACHE / "daily_idx20_full.pkl", "rb") as f:
        daily_idx = pickle.load(f)
    with open(PB_CACHE / "meta_full.pkl", "rb") as f:
        meta = pickle.load(f)

    raw_clean = df[df["hygiene_std"]][["dt", "c6"]].copy()
    valid_map: dict[str, list[str]] = defaultdict(list)
    for dt_s, c6_s in zip(raw_clean["dt"], raw_clean["c6"]):
        valid_map[c6_s].append(dt_s)
    h_modes = ("t1_close", "simple2", "t3_close", "t5_close", "ma5_trail", "peak20_dd9_ma5")
    sum_by_dt = {f"{hm}_{fl}": defaultdict(float) for hm in h_modes for fl in ("030", "080")}
    cnt_by_dt: dict[str, int] = defaultdict(int)
    fee_ratio = (1.0 - 0.0080) / (1.0 - 0.0030)
    for c6_s, dts_list in valid_map.items():
        dc = daily_idx[c6_s]
        d2i = dc["d2i"]
        b0_list = [d2i[d] for d in dts_list]
        res_6 = sel.fast_stock_6horizons_030(dc, b0_list, fee=0.0030)
        for dt_s in dts_list:
            cnt_by_dt[dt_s] += 1
        for hm in h_modes:
            arr030 = res_6[hm]
            arr080 = (1.0 + arr030) * fee_ratio - 1.0
            s030, s080 = sum_by_dt[f"{hm}_030"], sum_by_dt[f"{hm}_080"]
            for dt_s, r3, r8 in zip(dts_list, arr030, arr080):
                s030[dt_s] += float(r3)
                s080[dt_s] += float(r8)
    raw_bench = {}
    dts_sorted = sorted(cnt_by_dt.keys())
    for key_m, d_sums in sum_by_dt.items():
        raw_bench[key_m] = pd.Series([d_sums[d] / cnt_by_dt[d] for d in dts_sorted], index=dts_sorted)
    meta["raw_bench_std"] = raw_bench

    df.to_parquet(CACHE_DIR / "panel20_enriched.parquet", index=False)
    with open(CACHE_DIR / "meta_enriched.pkl", "wb") as f:
        pickle.dump(meta, f, protocol=4)
    print(f"[Enrich DONE in {time.time()-t0:.1f}s] Saved panel20_enriched.parquet ({len(df)} rows, {len(df.columns)} cols)", flush=True)


if __name__ == "__main__":
    run_enrich()
