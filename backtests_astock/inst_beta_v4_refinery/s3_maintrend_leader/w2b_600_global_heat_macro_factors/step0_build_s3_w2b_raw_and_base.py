#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_build_s3_w2b_raw_and_base.py
Constructs strictly PIT, division-QFQ, ultra-low-RSS (<1.1 GB) raw arrays (`_tmp_raw_*`)
and S3 W2B weekly evaluation base (`s3_w2b_eval_base.npz`):
  - Coordinates: 100% aligned to NL_DIR (or S3 W2A cache if present): 2647 x 5828 (2016-01-04..2026-11-26)
  - Price PIT: adj = raw / qfq_factor; a_delisted_daily qfq_factor == 1.0 verified
  - Pool: 2016-01-04..2026-11-26, amt20 >= 2.0亿, non-ST, days_listed >= 60, close >= 1.2,
          exclude T+1 unbuyable (op >= zt_px - 0.01 or suspended)
  - Targets: 40d & 60d pure open-to-open [T+1 adj_open -> T+1+H adj_open] minus 30bps RT,
             with DtDefer limit-down deferral & DELIST_END tail capture (zero survivorship bias)
  - Supports `--cutoff YYYY-MM-DD` (e.g. 2024-12-31) for full physical truncation proof!
ZERO akshare, ZERO yfinance, ZERO hk_daily, OMP_NUM_THREADS=1, peak RSS < 1.8 GB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s3_w2b_common import (
    CNDB_DIR,
    COST_RT,
    DATA_DIR,
    EVAL_END,
    EVAL_START,
    PATCH_DIR,
    RAW_CACHE_FULL,
    REBAL_STEP,
    S1_W1_DIR,
    S3_W1_DIR,
    S3_W2B_DIR,
    SW1_TO_BKT,
    SW2014_P4,
    SW_P2,
    check_mem,
    resolve_universe_coords,
)

pa.set_cpu_count(1)
pa.set_io_thread_count(1)


def _save_npy(out_dir: Path, name: str, arr: np.ndarray) -> None:
    np.save(out_dir / f"{name}.npy", arr, allow_pickle=False)


def _load_exchange_dates(cutoff: str | None) -> tuple[np.ndarray, np.ndarray]:
    hi = min(cutoff or EVAL_END, EVAL_END)
    tbl = pq.read_table(CNDB_DIR / "a_daily.parquet", columns=["date"])
    uniq = pd.to_datetime(tbl["date"].unique().to_pandas()).dt.strftime("%Y-%m-%d").tolist()
    del tbl
    gc.collect()
    dates = sorted(d for d in set(uniq) if "2014-01-02" <= d <= hi)
    dates_all = np.array(dates, dtype="<U10")
    i16 = int(np.searchsorted(dates_all, EVAL_START, side="left"))
    dates_ev = dates_all[i16:]
    return dates_all, dates_ev


def _scan_pre2014_and_sources(cutoff: str | None, tickers_full: np.ndarray) -> tuple[dict[str, str], dict[str, int]]:
    t_set = set(tickers_full.tolist())
    src_map: dict[str, str] = {}
    pre2014: dict[str, int] = {}
    cut_ts = pd.Timestamp(min(cutoff or EVAL_END, EVAL_END))
    pre_ts = pd.Timestamp("2014-01-02")

    files = [
        ("a_daily", CNDB_DIR / "a_daily.parquet"),
        ("a_delisted", CNDB_DIR / "a_delisted_daily.parquet"),
        ("bj_daily", CNDB_DIR / "bj_daily.parquet"),
    ]
    if cutoff is None or cutoff >= "2026-09-09":
        files.append(("bj_patch", PATCH_DIR / "bj_daily_patch_20260909_20261126.parquet"))

    for tag, fp in files:
        pf = pq.ParquetFile(fp)
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=["ticker", "date"]).to_pandas()
            df["date"] = pd.to_datetime(df["date"])
            df = df[(df["date"] <= cut_ts) & (df["ticker"].isin(t_set))]
            if df.empty:
                continue
            for tkr, g in df.groupby("ticker", sort=False):
                if tkr not in src_map:
                    src_map[str(tkr)] = "bj" if tag in ("bj_daily", "bj_patch") else tag
                c_pre = int((g["date"] < pre_ts).sum())
                if c_pre > 0 and tag != "bj_patch":
                    pre2014[str(tkr)] = pre2014.get(str(tkr), 0) + c_pre
        del pf
        pa.default_memory_pool().release_unused()
        gc.collect()
    return src_map, pre2014


def _build_sw_mats(raw_dir: Path, dates_ev: np.ndarray, codes: np.ndarray, cutoff: str) -> dict:
    T_ev, N = len(dates_ev), len(codes)
    c6_to_j = {str(c): j for j, c in enumerate(codes)}
    sw = pd.read_parquet(PATCH_DIR / "sw_2021_pit_clean.parquet")
    sw = sw[sw["start_date"].astype(str).str.slice(0, 10) <= cutoff].copy()
    sw["c6"] = sw["code"].astype(str).str.zfill(6)
    sw["ic"] = sw["industry_code"].astype(str).str.strip()
    s1, s2, icl = sw["sw1"].tolist(), sw["sw2"].tolist(), sw["ic"].tolist()
    for i in range(len(sw)):
        if pd.isna(s1[i]) or not s1[i]:
            ic = icl[i]
            a, b = SW2014_P4.get(ic[:4], (SW_P2.get(ic[:2], "未知"), SW_P2.get(ic[:2], "未知")))
            s1[i], s2[i] = a, b
    sw["sw1"], sw["sw2"] = s1, s2
    sw = sw.sort_values(["c6", "start_date"]).reset_index(drop=True)

    sw1_vocab = sorted(set(SW1_TO_BKT.keys()) | {"未知"})
    sw2_vocab = sorted(set(sw["sw2"].dropna().astype(str).tolist()) | {"未知"})
    m1 = {k: i for i, k in enumerate(sw1_vocab)}
    m2 = {k: i for i, k in enumerate(sw2_vocab)}
    unk1, unk2 = m1["未知"], m2["未知"]

    sw1_id = np.full((T_ev, N), unk1, dtype=np.int16)
    sw2_id = np.full((T_ev, N), unk2, dtype=np.int16)
    bkt_id = np.full((T_ev, N), -1, dtype=np.int8)

    for c6, g in sw.groupby("c6", sort=False):
        j = c6_to_j.get(c6)
        if j is None:
            continue
        for r in g.itertuples(index=False):
            pos = int(np.searchsorted(dates_ev, str(r.start_date)[:10], side="left"))
            if pos < T_ev:
                s1v = str(r.sw1)
                s2v = str(r.sw2)
                sw1_id[pos:, j] = m1.get(s1v, unk1)
                sw2_id[pos:, j] = m2.get(s2v, unk2)
                bkt_id[pos:, j] = SW1_TO_BKT.get(s1v, -1)
    _save_npy(raw_dir, "sw1_id", sw1_id)
    _save_npy(raw_dir, "sw2_id", sw2_id)
    _save_npy(raw_dir, "bkt_id", bkt_id)
    del sw, sw1_id, sw2_id, bkt_id
    pa.default_memory_pool().release_unused()
    gc.collect()
    vocab = {"sw1": sw1_vocab, "sw2": sw2_vocab, "unk1": unk1, "unk2": unk2, "m1": m1, "m2": m2}
    (raw_dir / "sw_vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    return vocab


def _build_macro_golden_if_needed(raw_dir: Path, dates_ev: np.ndarray, cutoff: str | None) -> Path:
    if cutoff is None and (S3_W1_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet").exists():
        return S3_W1_DIR / "s3_macro_golden_panel_2016_2026_pit.parquet"
    m_dir = raw_dir / "_macro_trunc"
    m_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["nice", "-n", "10", sys.executable, str(S3_W1_DIR / "s3_macro_builder.py"), "--out-dir", str(m_dir)]
    if cutoff:
        cmd.extend(["--cutoff-date", cutoff])
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run(cmd, cwd=str(S3_W1_DIR), env=env, check=True)
    return m_dir / "s3_macro_golden_panel_2016_2026_pit.parquet"


def _src_files_for_cutoff(cutoff: str | None) -> list[tuple[str, Path, bool]]:
    src = [
        ("a_daily", CNDB_DIR / "a_daily.parquet", False),
        ("a_delisted", CNDB_DIR / "a_delisted_daily.parquet", True),
        ("bj_daily", CNDB_DIR / "bj_daily.parquet", False),
    ]
    if cutoff is None or cutoff >= "2026-09-09":
        src.append(("bj_patch", PATCH_DIR / "bj_daily_patch_20260909_20261126.parquet", False))
    return src


def build_raw_store(raw_dir: Path, cutoff: str | None = None, stage: str = "all") -> dict:
    if stage == "all":
        for st in ["p1a", "p1b", "p2", "p3a", "p3b", "p3c", "p3d"]:
            cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", st, "--raw-dir", str(raw_dir)]
            if cutoff:
                cmd.extend(["--cutoff", cutoff])
            subprocess.run(cmd, check=True)
        return json.loads((raw_dir / "ctx_meta.json").read_text(encoding="utf-8"))

    init_path = raw_dir / "_step0_init.json"
    if stage == "p1a":
        t0 = time.time()
        if raw_dir.exists():
            shutil.rmtree(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)

        d_ev_ref, codes_ref, tickers_ref = resolve_universe_coords()
        dates_all, dates_ev = _load_exchange_dates(cutoff)
        if cutoff is None:
            assert np.array_equal(dates_ev, d_ev_ref), f"dates_ev mismatch: {len(dates_ev)} vs {len(d_ev_ref)}"
        eff_cut = str(dates_ev[-1])

        src_map, pre2014 = _scan_pre2014_and_sources(eff_cut, tickers_ref)
        if cutoff is None:
            tickers = tickers_ref
            codes = codes_ref
        else:
            keep_mask = np.array([str(t) in src_map for t in tickers_ref], dtype=bool)
            tickers = tickers_ref[keep_mask]
            codes = codes_ref[keep_mask]

        T_all, T_ev, N = len(dates_all), len(dates_ev), len(codes)
        i16 = int(np.searchsorted(dates_all, EVAL_START, side="left"))
        i21_ev = int(np.searchsorted(dates_ev, "2021-01-01", side="left"))
        np.save(raw_dir / "dates_all.npy", dates_all, allow_pickle=False)
        np.save(raw_dir / "dates_ev.npy", dates_ev, allow_pickle=False)
        np.save(raw_dir / "codes.npy", codes, allow_pickle=False)
        np.save(raw_dir / "tickers.npy", tickers, allow_pickle=False)
        init_meta = {
            "cutoff": cutoff,
            "eff_cut": eff_cut,
            "is_truncated": cutoff is not None,
            "i16": i16,
            "i21_ev": i21_ev,
            "T_all": T_all,
            "T_ev": T_ev,
            "N": N,
            "pre2014": pre2014,
            "t0": t0,
        }
        init_path.write_text(json.dumps(init_meta), encoding="utf-8")
    else:
        init_meta = json.loads(init_path.read_text(encoding="utf-8"))
        cutoff = init_meta["cutoff"]
        eff_cut = init_meta["eff_cut"]
        i16 = int(init_meta["i16"])
        i21_ev = int(init_meta["i21_ev"])
        T_all = int(init_meta["T_all"])
        T_ev = int(init_meta["T_ev"])
        N = int(init_meta["N"])
        pre2014 = init_meta["pre2014"]
        t0 = float(init_meta["t0"])
        dates_all = np.load(raw_dir / "dates_all.npy", allow_pickle=False) if stage in ("p1b", "p2", "p3a") else None
        dates_ev = np.load(raw_dir / "dates_ev.npy", allow_pickle=False) if stage == "p3d" else None
        codes = np.load(raw_dir / "codes.npy", allow_pickle=False) if stage in ("p2", "p3d") else None
        tickers = np.load(raw_dir / "tickers.npy", allow_pickle=False) if stage in ("p1b", "p3a") else None

    ts_lo = pd.Timestamp("2014-01-02")
    ts_hi = pd.Timestamp(eff_cut)
    src_files = _src_files_for_cutoff(cutoff)

    if stage == "p1a":
        d_all_map = {str(d): i for i, d in enumerate(dates_all)}
        tk_map = {str(t): j for j, t in enumerate(tickers)}
        # --- Pass 1A: Price OHLC + division QFQ (6 arrays in RAM = ~430 MB max) ---
        ht = np.zeros((T_all, N), dtype=bool)
        ro = np.full((T_all, N), np.nan, dtype=np.float32)
        rc = np.full((T_all, N), np.nan, dtype=np.float32)
        ao = np.full((T_all, N), np.nan, dtype=np.float32)
        ah = np.full((T_all, N), np.nan, dtype=np.float32)
        al = np.full((T_all, N), np.nan, dtype=np.float32)
        ac = np.full((T_all, N), np.nan, dtype=np.float32)

        max_qfq_diff = 0.0
        delisted_q_ne_1 = 0
        p1_cols = ["date", "ticker", "open", "high", "low", "close", "adj_close", "volume", "qfq_factor"]
        for tag, fp, is_del in src_files:
            pf = pq.ParquetFile(fp)
            for b in pf.iter_batches(batch_size=25_000, columns=p1_cols):
                df = b.to_pandas()
                df["date"] = pd.to_datetime(df["date"])
                df = df[(df["date"] >= ts_lo) & (df["date"] <= ts_hi)]
                if df.empty:
                    continue
                ji = df["ticker"].map(tk_map).fillna(-1).to_numpy(np.int32)
                ti = df["date"].dt.strftime("%Y-%m-%d").map(d_all_map).fillna(-1).to_numpy(np.int32)
                ok = (ji >= 0) & (ti >= 0)
                if not ok.any():
                    continue
                sub = df.iloc[ok]
                ji_ok, ti_ok = ji[ok], ti[ok]
                c_v = sub["close"].to_numpy(np.float64)
                o_v = sub["open"].to_numpy(np.float64)
                h_v = sub["high"].to_numpy(np.float64)
                l_v = sub["low"].to_numpy(np.float64)
                q_v = sub["qfq_factor"].to_numpy(np.float64)
                a_v = sub["adj_close"].to_numpy(np.float64)
                vol_v = sub["volume"].to_numpy(np.float64)

                fin_q = np.isfinite(q_v) & (q_v > 0)
                fin_a = np.isfinite(a_v)
                assert np.all(fin_q[fin_a]), f"{tag}: finite adj_close with invalid qfq_factor"
                if fin_q.any():
                    diff_here = float(np.nanmax(np.abs(c_v[fin_q] / q_v[fin_q] - a_v[fin_q])))
                    max_qfq_diff = max(max_qfq_diff, diff_here)
                    assert diff_here <= 1e-4, f"{tag}: qfq diff={diff_here}"
                if is_del and fin_q.any():
                    q_ne1 = int((np.abs(q_v[fin_q] - 1.0) > 1e-9).sum())
                    delisted_q_ne_1 += q_ne1
                    assert q_ne1 == 0, f"a_delisted qfq_factor != 1.0 count={q_ne1}"

                ht[ti_ok, ji_ok] = (vol_v > 0) & (o_v > 0) & (c_v > 0) & fin_q
                ro[ti_ok, ji_ok] = o_v.astype(np.float32)
                rc[ti_ok, ji_ok] = c_v.astype(np.float32)
                ao[ti_ok, ji_ok] = np.where(fin_q, o_v / q_v, np.nan).astype(np.float32)
                ah[ti_ok, ji_ok] = np.where(fin_q, h_v / q_v, np.nan).astype(np.float32)
                al[ti_ok, ji_ok] = np.where(fin_q, l_v / q_v, np.nan).astype(np.float32)
                ac[ti_ok, ji_ok] = np.where(fin_q, c_v / q_v, np.nan).astype(np.float32)
            del pf
            pa.default_memory_pool().release_unused()
            gc.collect()

        _save_npy(raw_dir, "has_trade", ht)
        _save_npy(raw_dir, "raw_open", ro)
        _save_npy(raw_dir, "raw_close", rc)
        _save_npy(raw_dir, "adj_open", ao)
        _save_npy(raw_dir, "adj_high", ah)
        _save_npy(raw_dir, "adj_low", al)
        _save_npy(raw_dir, "adj_close", ac)
        del ht, ro, rc, ao, ah, al, ac
        gc.collect()
        check_mem("pass1a_prices")
        init_meta["max_qfq_diff"] = max_qfq_diff
        init_meta["delisted_qfq_ne_1"] = delisted_q_ne_1
        init_path.write_text(json.dumps(init_meta), encoding="utf-8")
        return init_meta

    if stage == "p1b":
        d_all_map = {str(d): i for i, d in enumerate(dates_all)}
        tk_map = {str(t): j for j, t in enumerate(tickers)}
        # --- Pass 1B: amount, turn, oshare (3 arrays in RAM) ---
        amt = np.full((T_all, N), np.nan, dtype=np.float32)
        turn = np.full((T_all, N), np.nan, dtype=np.float32)
        osh = np.full((T_all, N), np.nan, dtype=np.float32)
        p2_cols = ["date", "ticker", "amount", "turn", "oshare"]
        for tag, fp, _ in src_files:
            pf = pq.ParquetFile(fp)
            for b in pf.iter_batches(batch_size=35_000, columns=p2_cols):
                df = b.to_pandas()
                df["date"] = pd.to_datetime(df["date"])
                df = df[(df["date"] >= ts_lo) & (df["date"] <= ts_hi)]
                if df.empty:
                    continue
                ji = df["ticker"].map(tk_map).fillna(-1).to_numpy(np.int32)
                ti = df["date"].dt.strftime("%Y-%m-%d").map(d_all_map).fillna(-1).to_numpy(np.int32)
                ok = (ji >= 0) & (ti >= 0)
                if not ok.any():
                    continue
                sub = df.iloc[ok]
                ji_ok, ti_ok = ji[ok], ti[ok]
                amt[ti_ok, ji_ok] = sub["amount"].to_numpy(np.float32)
                turn[ti_ok, ji_ok] = sub["turn"].to_numpy(np.float32)
                osh[ti_ok, ji_ok] = sub["oshare"].to_numpy(np.float32)
            del pf
            pa.default_memory_pool().release_unused()
            gc.collect()
        _save_npy(raw_dir, "amount", amt)
        _save_npy(raw_dir, "turn", turn)
        _save_npy(raw_dir, "oshare", osh)
        del amt, turn, osh
        gc.collect()
        check_mem("pass1b_amt_turn")
        return {"stage": "p1b"}

    if stage == "p2":
        d_all_map = {str(d): i for i, d in enumerate(dates_all)}
        c6_map = {str(c): j for j, c in enumerate(codes)}
        # --- Pass 2: Valuation & isST (6 arrays) ---
        is_st = np.zeros((T_all, N), dtype=np.int8)
        fmv = np.full((T_all, N), np.nan, dtype=np.float32)
        tmv = np.full((T_all, N), np.nan, dtype=np.float32)
        pe_ttm = np.full((T_all, N), np.nan, dtype=np.float32)
        pb_mrq = np.full((T_all, N), np.nan, dtype=np.float32)
        ps_ttm = np.full((T_all, N), np.nan, dtype=np.float32)

        v_cols = ["isST", "float_mv_yi", "total_mv_yi", "peTTM_pit", "pbMRQ_pit", "psTTM_pit"]
        pf_v = pq.ParquetFile(DATA_DIR / "a_valuation_isst_pit_2015_2026.parquet")
        for rg in range(pf_v.num_row_groups):
            df = pf_v.read_row_group(rg, columns=["date", "code"] + v_cols).to_pandas()
            df["d"] = df["date"].astype(str).str.slice(0, 10)
            df = df[(df["d"] >= "2014-01-02") & (df["d"] <= eff_cut)]
            if df.empty:
                continue
            ti = df["d"].map(d_all_map).fillna(-1).to_numpy(np.int32)
            ji = df["code"].astype(str).str.zfill(6).map(c6_map).fillna(-1).to_numpy(np.int32)
            ok = (ti >= 0) & (ji >= 0)
            if not ok.any():
                continue
            ti_o, ji_o = ti[ok], ji[ok]
            is_st[ti_o, ji_o] = df["isST"].iloc[ok].fillna(0).to_numpy(np.int8)
            fmv[ti_o, ji_o] = df["float_mv_yi"].iloc[ok].to_numpy(np.float32)
            tmv[ti_o, ji_o] = df["total_mv_yi"].iloc[ok].to_numpy(np.float32)
            pe_ttm[ti_o, ji_o] = df["peTTM_pit"].iloc[ok].to_numpy(np.float32)
            pb_mrq[ti_o, ji_o] = df["pbMRQ_pit"].iloc[ok].to_numpy(np.float32)
            ps_ttm[ti_o, ji_o] = df["psTTM_pit"].iloc[ok].to_numpy(np.float32)
        del pf_v
        pa.default_memory_pool().release_unused()
        gc.collect()
        _save_npy(raw_dir, "is_st", is_st)
        _save_npy(raw_dir, "float_mv_yi", fmv)
        _save_npy(raw_dir, "total_mv_yi", tmv)
        _save_npy(raw_dir, "peTTM_pit", pe_ttm)
        _save_npy(raw_dir, "pbMRQ_pit", pb_mrq)
        _save_npy(raw_dir, "psTTM_pit", ps_ttm)
        del is_st, fmv, tmv, pe_ttm, pb_mrq, ps_ttm
        gc.collect()
        check_mem("pass2_val")
        return {"stage": "p2"}

    if stage == "p3a":
        # --- Pass 3A: ac_ff, days_listed, is_st ffill, float_mv_yi ffill, limit flags, open_gap_T ---
        ht_mm = np.load(raw_dir / "has_trade.npy", mmap_mode="r")
        ro_mm = np.load(raw_dir / "raw_open.npy", mmap_mode="r")
        rc_mm = np.load(raw_dir / "raw_close.npy", mmap_mode="r")
        ao_mm = np.load(raw_dir / "adj_open.npy", mmap_mode="r")
        ac_mm = np.load(raw_dir / "adj_close.npy", mmap_mode="r")
        osh_mm = np.load(raw_dir / "oshare.npy", mmap_mode="r")
        st_arr = np.load(raw_dir / "is_st.npy")
        fmv_arr = np.load(raw_dir / "float_mv_yi.npy")

        ac_ff = np.full((T_all, N), np.nan, dtype=np.float32)
        days_listed = np.zeros((T_all, N), dtype=np.int32)
        unbuyable_open = np.ones((T_all, N), dtype=bool)
        unsellable_open = np.ones((T_all, N), dtype=bool)
        open_gap_T = np.full((T_all, N), np.nan, dtype=np.float32)

        is_bj = np.array([str(t).endswith(".BJ") for t in tickers], dtype=bool)
        is_kcb = np.array([str(t).startswith(("688", "689")) for t in tickers], dtype=bool)
        is_cyb = np.array([str(t).startswith("30") for t in tickers], dtype=bool)
        t_cyb20 = int(np.searchsorted(dates_all, "2020-08-24", side="left"))

        for c0 in range(0, N, 600):
            c1 = min(N, c0 + 600)
            w = c1 - c0
            sub_ht = np.array(ht_mm[:, c0:c1], dtype=bool)
            sub_ro = np.array(ro_mm[:, c0:c1], dtype=np.float64)
            sub_rc = np.array(rc_mm[:, c0:c1], dtype=np.float64)
            sub_ao = np.array(ao_mm[:, c0:c1], dtype=np.float64)
            sub_ac = np.array(ac_mm[:, c0:c1], dtype=np.float64)
            sub_osh = np.array(osh_mm[:, c0:c1], dtype=np.float64)
            sub_st = st_arr[:, c0:c1]
            sub_fmv = fmv_arr[:, c0:c1].astype(np.float64)

            s_rc_ff = pd.DataFrame(np.where(sub_ht, sub_rc, np.nan)).ffill().to_numpy(np.float64)
            s_ac_ff = pd.DataFrame(np.where(sub_ht, sub_ac, np.nan)).ffill().to_numpy(np.float64)
            ac_ff[:, c0:c1] = s_ac_ff.astype(np.float32)

            st_ff = pd.DataFrame(np.where(sub_ht, sub_st.astype(np.float32), np.nan)).ffill().fillna(0.0).to_numpy()
            st_arr[:, c0:c1] = (st_ff > 0.5).astype(np.int8)

            for t in range(1, T_all):
                m_f = np.isnan(sub_fmv[t]) & np.isfinite(sub_fmv[t - 1]) & (s_rc_ff[t - 1] > 0) & np.isfinite(s_rc_ff[t])
                if m_f.any():
                    sub_fmv[t, m_f] = sub_fmv[t - 1, m_f] * (s_rc_ff[t, m_f] / s_rc_ff[t - 1, m_f])
            m_o = np.isnan(sub_fmv) & (sub_osh > 0) & (sub_rc > 0)
            if m_o.any():
                sub_fmv[m_o] = sub_osh[m_o] * sub_rc[m_o] / 1e8
            fmv_arr[:, c0:c1] = sub_fmv.astype(np.float32)

            pre_arr = np.array([pre2014.get(str(tickers[j]), 0) for j in range(c0, c1)], dtype=np.int32)[None, :]
            days_listed[:, c0:c1] = pre_arr + np.cumsum(sub_ht.astype(np.int32), axis=0)

            prev_rc = np.full((T_all, w), np.nan, dtype=np.float64)
            prev_rc[1:] = s_rc_ff[:-1]
            prev_ac = np.full((T_all, w), np.nan, dtype=np.float64)
            prev_ac[1:] = s_ac_ff[:-1]

            lim = np.where(st_ff > 0.5, 0.05, 0.10)
            lim[:, is_kcb[c0:c1]] = 0.20
            if t_cyb20 < T_all:
                lim[t_cyb20:, is_cyb[c0:c1]] = 0.20
            lim[:, is_bj[c0:c1]] = 0.30

            zt_px = np.floor(prev_rc * (1.0 + lim) * 100.0 + 0.5) / 100.0
            dt_px = np.floor(prev_rc * (1.0 - lim) * 100.0 + 0.5) / 100.0
            unbuyable_open[:, c0:c1] = (~sub_ht) | (np.isfinite(zt_px) & (sub_ro >= zt_px - 0.01))
            unsellable_open[:, c0:c1] = (~sub_ht) | (np.isfinite(dt_px) & (sub_ro <= dt_px + 0.01))
            open_gap_T[:, c0:c1] = np.where(sub_ht & np.isfinite(prev_ac) & (prev_ac > 0), sub_ao / prev_ac - 1.0, np.nan).astype(np.float32)

        _save_npy(raw_dir, "is_st", st_arr)
        _save_npy(raw_dir, "float_mv_yi", fmv_arr)
        _save_npy(raw_dir, "ac_ff", ac_ff)
        _save_npy(raw_dir, "days_listed", days_listed)
        _save_npy(raw_dir, "unbuyable_open", unbuyable_open)
        _save_npy(raw_dir, "unsellable_open", unsellable_open)
        _save_npy(raw_dir, "open_gap_T", open_gap_T)
        del ht_mm, ro_mm, rc_mm, ao_mm, ac_mm, osh_mm, st_arr, fmv_arr, ac_ff, days_listed, unbuyable_open, unsellable_open, open_gap_T
        gc.collect()
        check_mem("pass3a_flags")
        return {"stage": "p3a"}

    if stage == "p3b":
        # --- Pass 3B: Returns (1d, 5d, 20d, 40d, 60d, 90d, 120d) & Volatility (20d, 60d) ---
        ht_mm = np.load(raw_dir / "has_trade.npy", mmap_mode="r")
        ac_mm = np.load(raw_dir / "adj_close.npy", mmap_mode="r")
        acff_mm = np.load(raw_dir / "ac_ff.npy", mmap_mode="r")

        ret_1d = np.full((T_all, N), np.nan, dtype=np.float32)
        ret_5d = np.full((T_all, N), np.nan, dtype=np.float32)
        ret_20d = np.full((T_all, N), np.nan, dtype=np.float32)
        ret_40d = np.full((T_all, N), np.nan, dtype=np.float32)
        ret_60d = np.full((T_all, N), np.nan, dtype=np.float32)
        ret_90d = np.full((T_all, N), np.nan, dtype=np.float32)
        ret_120d = np.full((T_all, N), np.nan, dtype=np.float32)
        vol_20d = np.full((T_all, N), np.nan, dtype=np.float32)
        vol_60d = np.full((T_all, N), np.nan, dtype=np.float32)

        for c0 in range(0, N, 600):
            c1 = min(N, c0 + 600)
            sub_ht = np.array(ht_mm[:, c0:c1], dtype=bool)
            sub_ac = np.array(ac_mm[:, c0:c1], dtype=np.float64)
            s_ac_ff = np.array(acff_mm[:, c0:c1], dtype=np.float64)
            df_ac = pd.DataFrame(s_ac_ff)
            prev_ac = df_ac.shift(1).to_numpy(np.float64)
            r1 = np.where(sub_ht & np.isfinite(prev_ac) & (prev_ac > 0), sub_ac / prev_ac - 1.0, np.nan)
            ret_1d[:, c0:c1] = r1.astype(np.float32)
            for k_ret, dst in [(5, ret_5d), (20, ret_20d), (40, ret_40d), (60, ret_60d), (90, ret_90d), (120, ret_120d)]:
                lag_ac = df_ac.shift(k_ret).to_numpy(np.float64)
                dst[:, c0:c1] = np.where(sub_ht & np.isfinite(lag_ac) & (lag_ac > 0), sub_ac / lag_ac - 1.0, np.nan).astype(np.float32)
            df_r1 = pd.DataFrame(r1)
            vol_20d[:, c0:c1] = (df_r1.rolling(20, min_periods=15).std() * np.sqrt(252.0)).to_numpy(np.float32)
            vol_60d[:, c0:c1] = (df_r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)).to_numpy(np.float32)

        for nm, arr in [
            ("ret_1d", ret_1d), ("ret_5d", ret_5d), ("ret_20d", ret_20d), ("ret_40d", ret_40d),
            ("ret_60d", ret_60d), ("ret_90d", ret_90d), ("ret_120d", ret_120d),
            ("vol_20d", vol_20d), ("vol_60d", vol_60d),
        ]:
            _save_npy(raw_dir, nm, arr)
        del ht_mm, ac_mm, acff_mm, ret_1d, ret_5d, ret_20d, ret_40d, ret_60d, ret_90d, ret_120d, vol_20d, vol_60d
        gc.collect()
        check_mem("pass3b_ret_vol")
        return {"stage": "p3b"}

    if stage == "p3c":
        # --- Pass 3C: MAs & Breakout High/Low Position ---
        ht_mm = np.load(raw_dir / "has_trade.npy", mmap_mode="r")
        ac_mm = np.load(raw_dir / "adj_close.npy", mmap_mode="r")
        acff_mm = np.load(raw_dir / "ac_ff.npy", mmap_mode="r")
        ah_mm = np.load(raw_dir / "adj_high.npy", mmap_mode="r")
        al_mm = np.load(raw_dir / "adj_low.npy", mmap_mode="r")

        ma10 = np.full((T_all, N), np.nan, dtype=np.float32)
        ma20 = np.full((T_all, N), np.nan, dtype=np.float32)
        ma60 = np.full((T_all, N), np.nan, dtype=np.float32)
        ma120 = np.full((T_all, N), np.nan, dtype=np.float32)
        pos_120d = np.full((T_all, N), np.nan, dtype=np.float32)
        pos_250d = np.full((T_all, N), np.nan, dtype=np.float32)
        dist_high_120d = np.full((T_all, N), np.nan, dtype=np.float32)
        dist_high_250d = np.full((T_all, N), np.nan, dtype=np.float32)

        for c0 in range(0, N, 600):
            c1 = min(N, c0 + 600)
            sub_ht = np.array(ht_mm[:, c0:c1], dtype=bool)
            sub_ac = np.array(ac_mm[:, c0:c1], dtype=np.float64)
            df_ac = pd.DataFrame(np.array(acff_mm[:, c0:c1], dtype=np.float64))
            ma10[:, c0:c1] = df_ac.rolling(10, min_periods=8).mean().to_numpy(np.float32)
            ma20[:, c0:c1] = df_ac.rolling(20, min_periods=15).mean().to_numpy(np.float32)
            ma60[:, c0:c1] = df_ac.rolling(60, min_periods=40).mean().to_numpy(np.float32)
            ma120[:, c0:c1] = df_ac.rolling(120, min_periods=80).mean().to_numpy(np.float32)

            df_ah = pd.DataFrame(np.where(sub_ht, np.array(ah_mm[:, c0:c1], dtype=np.float64), np.nan)).ffill()
            df_al = pd.DataFrame(np.where(sub_ht, np.array(al_mm[:, c0:c1], dtype=np.float64), np.nan)).ffill()
            hi120 = df_ah.rolling(120, min_periods=60).max().to_numpy(np.float64)
            lo120 = df_al.rolling(120, min_periods=60).min().to_numpy(np.float64)
            hi250 = df_ah.rolling(250, min_periods=120).max().to_numpy(np.float64)
            lo250 = df_al.rolling(250, min_periods=120).min().to_numpy(np.float64)
            pos_120d[:, c0:c1] = np.where(sub_ht & (hi120 > lo120), np.clip((sub_ac - lo120) / np.maximum(hi120 - lo120, 1e-6), 0.0, 1.0), np.nan).astype(np.float32)
            pos_250d[:, c0:c1] = np.where(sub_ht & (hi250 > lo250), np.clip((sub_ac - lo250) / np.maximum(hi250 - lo250, 1e-6), 0.0, 1.0), np.nan).astype(np.float32)
            dist_high_120d[:, c0:c1] = np.where(sub_ht & (hi120 > 0), sub_ac / hi120 - 1.0, np.nan).astype(np.float32)
            dist_high_250d[:, c0:c1] = np.where(sub_ht & (hi250 > 0), sub_ac / hi250 - 1.0, np.nan).astype(np.float32)

        for nm, arr in [
            ("ma10", ma10), ("ma20", ma20), ("ma60", ma60), ("ma120", ma120),
            ("pos_120d", pos_120d), ("pos_250d", pos_250d),
            ("dist_high_120d", dist_high_120d), ("dist_high_250d", dist_high_250d),
        ]:
            _save_npy(raw_dir, nm, arr)
        del ht_mm, ac_mm, acff_mm, ah_mm, al_mm, ma10, ma20, ma60, ma120, pos_120d, pos_250d, dist_high_120d, dist_high_250d
        gc.collect()
        check_mem("pass3c_ma_pos")
        return {"stage": "p3c"}

    if stage == "p3d":
        # --- Pass 3D: Amount, Turnover, Upper Shadow, Washout ---
        ht_mm = np.load(raw_dir / "has_trade.npy", mmap_mode="r")
        amt_mm = np.load(raw_dir / "amount.npy", mmap_mode="r")
        trn_mm = np.load(raw_dir / "turn.npy", mmap_mode="r")
        ao_mm = np.load(raw_dir / "adj_open.npy", mmap_mode="r")
        ah_mm = np.load(raw_dir / "adj_high.npy", mmap_mode="r")
        al_mm = np.load(raw_dir / "adj_low.npy", mmap_mode="r")
        ac_mm = np.load(raw_dir / "adj_close.npy", mmap_mode="r")
        r1_mm = np.load(raw_dir / "ret_1d.npy", mmap_mode="r")

        amt20_yi = np.full((T_all, N), np.nan, dtype=np.float32)
        amt_ratio_20d = np.full((T_all, N), np.nan, dtype=np.float32)
        amt5_vs_amt20 = np.full((T_all, N), np.nan, dtype=np.float32)
        turn_20d = np.full((T_all, N), np.nan, dtype=np.float32)
        turn_60d = np.full((T_all, N), np.nan, dtype=np.float32)
        upper_shadow_5d = np.full((T_all, N), np.nan, dtype=np.float32)
        washout_dn_up_10d = np.full((T_all, N), np.nan, dtype=np.float32)

        for c0 in range(0, N, 600):
            c1 = min(N, c0 + 600)
            sub_ht = np.array(ht_mm[:, c0:c1], dtype=bool)
            sub_amt = np.array(amt_mm[:, c0:c1], dtype=np.float64) / 1e8
            df_amt = pd.DataFrame(np.where(sub_ht & (sub_amt > 0), sub_amt, np.nan))
            a5 = df_amt.rolling(5, min_periods=3).mean().to_numpy(np.float64)
            a20 = df_amt.rolling(20, min_periods=15).mean().to_numpy(np.float64)
            amt20_yi[:, c0:c1] = a20.astype(np.float32)
            amt_ratio_20d[:, c0:c1] = np.where(sub_ht & np.isfinite(a20) & (a20 > 0), sub_amt / a20, np.nan).astype(np.float32)
            amt5_vs_amt20[:, c0:c1] = np.where(np.isfinite(a20) & (a20 > 0), a5 / a20, np.nan).astype(np.float32)

            sub_trn = np.array(trn_mm[:, c0:c1], dtype=np.float64)
            df_trn = pd.DataFrame(np.where(sub_ht & np.isfinite(sub_trn), sub_trn, np.nan))
            turn_20d[:, c0:c1] = df_trn.rolling(20, min_periods=15).mean().to_numpy(np.float32)
            turn_60d[:, c0:c1] = df_trn.rolling(60, min_periods=40).mean().to_numpy(np.float32)

            sub_ao = np.array(ao_mm[:, c0:c1], dtype=np.float64)
            sub_ah = np.array(ah_mm[:, c0:c1], dtype=np.float64)
            sub_al = np.array(al_mm[:, c0:c1], dtype=np.float64)
            sub_ac = np.array(ac_mm[:, c0:c1], dtype=np.float64)
            rng_oc = np.maximum(sub_ah - sub_al, 1e-6)
            up_sh = np.where(sub_ht, (sub_ah - np.maximum(sub_ao, sub_ac)) / rng_oc, np.nan)
            upper_shadow_5d[:, c0:c1] = pd.DataFrame(up_sh).rolling(5, min_periods=3).mean().to_numpy(np.float32)

            sub_r1 = np.array(r1_mm[:, c0:c1], dtype=np.float64)
            is_dn = (sub_r1 < 0).astype(np.float64)
            is_up = (sub_r1 > 0).astype(np.float64)
            a_clean = np.where(sub_ht & (sub_amt > 0), sub_amt, 0.0)
            dn10 = pd.DataFrame(a_clean * is_dn).rolling(10, min_periods=5).sum() / pd.DataFrame(is_dn).rolling(10, min_periods=5).sum().clip(lower=1.0)
            up10 = pd.DataFrame(a_clean * is_up).rolling(10, min_periods=5).sum() / pd.DataFrame(is_up).rolling(10, min_periods=5).sum().clip(lower=1.0)
            washout_dn_up_10d[:, c0:c1] = (dn10 / up10.clip(lower=1e-4)).to_numpy(np.float32)

        for nm, arr in [
            ("amt20_yi", amt20_yi), ("amt_ratio_20d", amt_ratio_20d), ("amt5_vs_amt20", amt5_vs_amt20),
            ("turn_20d", turn_20d), ("turn_60d", turn_60d),
            ("upper_shadow_5d", upper_shadow_5d), ("washout_dn_up_10d", washout_dn_up_10d),
        ]:
            _save_npy(raw_dir, nm, arr)
        del ht_mm, amt_mm, trn_mm, ao_mm, ah_mm, al_mm, ac_mm, r1_mm
        del amt20_yi, amt_ratio_20d, amt5_vs_amt20, turn_20d, turn_60d, upper_shadow_5d, washout_dn_up_10d
        gc.collect()
        check_mem("pass3d_liq_micro")

        _build_sw_mats(raw_dir, dates_ev, codes, eff_cut)
        macro_path = _build_macro_golden_if_needed(raw_dir, dates_ev, cutoff)

        meta = {
            "cutoff": eff_cut,
            "is_truncated": cutoff is not None,
            "i16": i16,
            "i21_ev": i21_ev,
            "T_all": T_all,
            "T_ev": T_ev,
            "N": N,
            "max_qfq_diff": float(init_meta.get("max_qfq_diff", 0.0)),
            "delisted_qfq_ne_1": int(init_meta.get("delisted_qfq_ne_1", 0)),
            "macro_path": str(macro_path),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        (raw_dir / "ctx_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        if init_path.exists():
            init_path.unlink()
        check_mem("build_raw_store_complete")
        return meta


def build_eval_base(raw_dir: Path, out_npz: Path) -> dict:
    t0 = time.time()
    meta = json.loads((raw_dir / "ctx_meta.json").read_text(encoding="utf-8"))
    i16, T_ev, N = int(meta["i16"]), int(meta["T_ev"]), int(meta["N"])
    dates_ev = np.load(raw_dir / "dates_ev.npy", allow_pickle=False)

    eval_ev_indices = np.arange(0, T_ev, REBAL_STEP, dtype=np.int32)
    union_dates = dates_ev[eval_ev_indices]
    M = len(eval_ev_indices)

    ht_e = np.array(np.load(raw_dir / "has_trade.npy", mmap_mode="r")[i16:], dtype=bool)
    ao_e = np.array(np.load(raw_dir / "adj_open.npy", mmap_mode="r")[i16:], dtype=np.float32)
    ac_e = np.array(np.load(raw_dir / "adj_close.npy", mmap_mode="r")[i16:], dtype=np.float32)
    rc_e = np.array(np.load(raw_dir / "raw_close.npy", mmap_mode="r")[i16:], dtype=np.float32)
    st_e = np.array(np.load(raw_dir / "is_st.npy", mmap_mode="r")[i16:], dtype=np.int8)
    dl_e = np.array(np.load(raw_dir / "days_listed.npy", mmap_mode="r")[i16:], dtype=np.int32)
    a20_e = np.array(np.load(raw_dir / "amt20_yi.npy", mmap_mode="r")[i16:], dtype=np.float32)
    ubuy_e = np.array(np.load(raw_dir / "unbuyable_open.npy", mmap_mode="r")[i16:], dtype=bool)
    usell_e = np.array(np.load(raw_dir / "unsellable_open.npy", mmap_mode="r")[i16:], dtype=bool)
    bkt_e = np.array(np.load(raw_dir / "bkt_id.npy", mmap_mode="r"), dtype=np.int8)

    last_trd_idx = np.full(N, -1, dtype=np.int32)
    for j in range(N):
        nz = np.flatnonzero(ht_e[:, j])
        if len(nz) > 0:
            last_trd_idx[j] = int(nz[-1])

    trad_T = ht_e & (st_e == 0) & (dl_e >= 60) & np.isfinite(rc_e) & (rc_e >= 1.2)
    trad_amt20_T = trad_T & np.isfinite(a20_e) & (a20_e >= 2.0)

    pb = pd.read_parquet(S1_W1_DIR / "policy_bottom_daily_pit_2016_2026.parquet", columns=["date", "csi300_open"])
    pb["date"] = pb["date"].astype(str).str.slice(0, 10)
    pb_ev = pd.DataFrame({"date": dates_ev}).merge(pb, on="date", how="left")
    csi_o = pb_ev["csi300_open"].ffill().to_numpy(np.float64)
    del pb, pb_ev

    horizons = (40, 60)
    eval_pool = np.zeros((M, N), dtype=bool)
    fwd_net = {H: np.full((M, N), np.nan, dtype=np.float32) for H in horizons}
    fwd_ex_pool = {H: np.full((M, N), np.nan, dtype=np.float32) for H in horizons}
    fwd_ex_csi = {H: np.full((M, N), np.nan, dtype=np.float32) for H in horizons}
    pool_ew_fwd = {H: np.full(M, np.nan, dtype=np.float32) for H in horizons}
    csi_fwd = {H: np.full(M, np.nan, dtype=np.float32) for H in horizons}

    for m_i, ev_i in enumerate(eval_ev_indices):
        t1 = int(ev_i) + 1
        if t1 >= T_ev:
            continue
        ent_px = ao_e[t1]
        m_ok = trad_amt20_T[ev_i] & ht_e[t1] & (~ubuy_e[t1]) & np.isfinite(ent_px) & (ent_px > 0)
        eval_pool[m_i] = m_ok
        if not m_ok.any():
            continue
        ok_cols = np.flatnonzero(m_ok)
        ep_ok = ent_px[ok_cols].astype(np.float64)

        for H in horizons:
            t_ex = t1 + H
            if t_ex >= T_ev:
                continue
            ex_px = np.full(len(ok_cols), np.nan, dtype=np.float64)
            for k in range(0, 11):
                tk = t_ex + k
                if tk >= T_ev:
                    break
                need = np.isnan(ex_px)
                if not need.any():
                    break
                sellable = ht_e[tk, ok_cols] & (~usell_e[tk, ok_cols]) & np.isfinite(ao_e[tk, ok_cols]) & (ao_e[tk, ok_cols] > 0)
                take = need & sellable
                if take.any():
                    ex_px[take] = ao_e[tk, ok_cols[take]].astype(np.float64)
            still_na = np.isnan(ex_px)
            if still_na.any():
                lt_sub = last_trd_idx[ok_cols[still_na]]
                is_del_mid = (lt_sub >= t1) & (lt_sub < t_ex)
                if is_del_mid.any():
                    idx_s = np.flatnonzero(still_na)[is_del_mid]
                    ex_px[idx_s] = ac_e[lt_sub[is_del_mid], ok_cols[idx_s]].astype(np.float64)

            net_r = np.where(np.isfinite(ex_px) & (ex_px > 0), (ex_px / ep_ok - 1.0) - COST_RT, np.nan)
            fwd_net[H][m_i, ok_cols] = net_r.astype(np.float32)

            fin = np.isfinite(net_r)
            if fin.any():
                pe = float(np.mean(net_r[fin]))
                pool_ew_fwd[H][m_i] = np.float32(pe)
                fwd_ex_pool[H][m_i, ok_cols[fin]] = (net_r[fin] - pe).astype(np.float32)
            if np.isfinite(csi_o[t1]) and csi_o[t1] > 0 and np.isfinite(csi_o[t_ex]):
                cr = float(csi_o[t_ex] / csi_o[t1] - 1.0)
                csi_fwd[H][m_i] = np.float32(cr)
                if fin.any():
                    fwd_ex_csi[H][m_i, ok_cols[fin]] = (net_r[fin] - cr).astype(np.float32)

    np.savez(
        out_npz,
        union_dates=union_dates,
        eval_ev_indices=eval_ev_indices,
        eval_pool=eval_pool,
        bkt_slice=bkt_e[eval_ev_indices],
        **{f"fwd_net_{H}": fwd_net[H] for H in horizons},
        **{f"fwd_ex_pool_{H}": fwd_ex_pool[H] for H in horizons},
        **{f"fwd_ex_csi_{H}": fwd_ex_csi[H] for H in horizons},
        **{f"pool_ew_fwd_{H}": pool_ew_fwd[H] for H in horizons},
        **{f"csi300_fwd_{H}": csi_fwd[H] for H in horizons},
    )
    summary = {
        "T_ev": T_ev,
        "N": N,
        "eval_dates": M,
        "date_range": [str(union_dates[0]), str(union_dates[-1])],
        "avg_pool_size_all": round(float(eval_pool.sum(axis=1).mean()), 1),
        "avg_pool_size_is_16_23": round(float(eval_pool[union_dates <= "2023-12-31"].sum(axis=1).mean()), 1),
        "avg_pool_size_oos_24_26": round(float(eval_pool[union_dates >= "2024-01-01"].sum(axis=1).mean()), 1),
        "pool_ew_40d_mean_pct": round(float(np.nanmean(pool_ew_fwd[40])) * 100.0, 2),
        "pool_ew_60d_mean_pct": round(float(np.nanmean(pool_ew_fwd[60])) * 100.0, 2),
        "csi300_40d_mean_pct": round(float(np.nanmean(csi_fwd[40])) * 100.0, 2),
        "csi300_60d_mean_pct": round(float(np.nanmean(csi_fwd[60])) * 100.0, 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    check_mem("build_eval_base_done")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="")
    ap.add_argument("--raw-dir", default=str(RAW_CACHE_FULL))
    ap.add_argument("--eval-npz", default=str(S3_W2B_DIR / "s3_w2b_eval_base.npz"))
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--stage", default="all", choices=["all", "p1a", "p1b", "p2", "p3a", "p3b", "p3c", "p3d", "eval"])
    args = ap.parse_args()

    S3_W2B_DIR.mkdir(parents=True, exist_ok=True)
    cutoff = args.cutoff.strip() or None
    raw_dir = Path(args.raw_dir)
    if args.stage == "eval":
        ev_sum = build_eval_base(raw_dir, Path(args.eval_npz))
        raw_meta = json.loads((raw_dir / "ctx_meta.json").read_text(encoding="utf-8"))
        out_sum = {"raw": raw_meta, "eval_base": ev_sum}
        if not raw_meta.get("is_truncated"):
            (S3_W2B_DIR / "s3_w2b_base_summary.json").write_text(json.dumps(out_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[Step0 DONE]", json.dumps(ev_sum, ensure_ascii=False), flush=True)
        return

    raw_meta = build_raw_store(raw_dir, cutoff=cutoff, stage=args.stage)
    if args.stage != "all":
        return

    if not args.skip_eval:
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--stage", "eval", "--raw-dir", str(raw_dir), "--eval-npz", str(args.eval_npz)],
            check=True,
        )
    else:
        print("[Step0 RawOnly DONE]", json.dumps(raw_meta, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
