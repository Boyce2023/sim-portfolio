#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
part1_build_pit_cache.py
Build strictly zero-lookahead (PIT) daily .npy matrices directly from raw A-share parquets
in ultra-low-RSS streaming mode (< 1.0 GB peak RSS) with per-array mmap storage.

Sources (strictly read-only, zero akshare, zero yfinance):
  - a_daily.parquet + a_delisted_daily.parquet (5,471 non-BJ A-shares; verified parity with W2B_MMAP)
  - a_fund_holdings_pit_2015_2026.parquet (both all-quarter and semi-annual full Q2/Q4 PIT holdings)
  - a_three_statements_pit_2015_2026.parquet (strictly NOTICE_DATE < trade_date)
  - sw_2021_pit_clean.parquet + a_valuation_isst_pit_2015_2026.parquet (via aligned PIT W2B raw grid)
  - beta_regimes_2015_2026_pit.parquet

Also verifies strict 2024-12-31 physical truncation parity (max_abs_diff == 0.0) across all causal matrices!
"""
from __future__ import annotations
import os, sys, gc, json, time, resource, subprocess
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd
import pyarrow as pa

pa.set_cpu_count(1)
pa.set_io_thread_count(1)
try:
    pa.set_memory_pool(pa.system_memory_pool())
except Exception:
    pass

assert "yfinance" not in sys.modules, "FORBIDDEN: yfinance (D12)"
assert "akshare" not in sys.modules, "FORBIDDEN: akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
DATA = f"{SIM}/data"
INST_ROOT = f"{SIM}/backtests_astock/inst_beta_20261127"
W2B_MMAP = f"{INST_ROOT}/astock_track/wave2b_fund_val_margin/_mmap"
OUT_DIR = f"{SIM}/backtests_astock/inst_beta_v3_pm_reflection_20261127/p2_fresh_face_and_miss_autopsy"
CACHE_DIR = f"{OUT_DIR}/_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

sys.path.insert(0, f"{INST_ROOT}/astock_track/wave2b_fund_val_margin")
from gen_f1_core import compute_quarterly_3stmt_table


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def _save(tag_dir: str, name: str, arr: np.ndarray) -> None:
    np.save(f"{tag_dir}/{name}.npy", arr)


def build_fund_pit(dates_cut: np.ndarray, codes: np.ndarray, i0: int, cutoff: str, tag_dir: str) -> None:
    T_all, N = len(dates_cut), len(codes)
    c6_j = {str(c): j for j, c in enumerate(codes)}

    fh = pd.read_parquet(f"{DATA}/a_fund_holdings_pit_2015_2026.parquet")
    fh["pit_avail_date"] = fh["pit_avail_date"].astype(str).str.slice(0, 10)
    fh["report_date"] = fh["report_date"].astype(str).str.slice(0, 10)
    fh = fh[fh["pit_avail_date"] <= cutoff].copy()
    fh["cj"] = fh["code"].astype(str).str.zfill(6).map(c6_j).fillna(-1).astype(np.int32)
    fh = fh[fh["cj"] >= 0].copy()

    # 1) All-quarter latest PIT (note Q1/Q3 are top-10 holdings only)
    fh["ai"] = np.searchsorted(dates_cut, fh["pit_avail_date"].to_numpy(dtype="<U10"), side="right").astype(np.int32)
    fh_q = fh[fh["ai"] < T_all].sort_values(["cj", "ai", "report_date"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)

    hp_all = np.zeros((T_all, N), dtype=np.float32)
    fc_all = np.zeros((T_all, N), dtype=np.float32)
    c_arr = fh_q["cj"].to_numpy(np.int32)
    a_arr = fh_q["ai"].to_numpy(np.int32)
    hp_v = np.clip(fh_q["hold_pct_float"].fillna(0.0).to_numpy(np.float32), 0.0, 100.0)
    fc_v = np.maximum(fh_q["fund_cnt"].fillna(0.0).to_numpy(np.float32), 0.0)
    brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))
    for s, e in zip(starts, ends):
        j = c_arr[s]
        ais = a_arr[s:e]
        for k in range(len(ais)):
            hi = min(ais[k + 1] if k + 1 < len(ais) else T_all, ais[k] + 220)
            hp_all[ais[k]:hi, j] = hp_v[s + k]
            fc_all[ais[k]:hi, j] = fc_v[s + k]
    _save(tag_dir, "hp_all", hp_all[i0:])
    _save(tag_dir, "fc_all", fc_all[i0:])
    del hp_all, fc_all, fh_q
    gc.collect()

    # 2) Semi-annual full disclosure only (06-30 & 12-31) -> zero Q1/Q3 top-10 distortion!
    semi_qtrs = [f"{y}-{md}" for y in range(2014, 2027) for md in ("06-30", "12-31")]
    qmap = {q: idx for idx, q in enumerate(semi_qtrs)}
    fhs = fh[fh["report_date"].str.slice(5, 10).isin(["06-30", "12-31"])].copy()
    del fh
    fhs["_si"] = fhs["report_date"].map(qmap).astype(np.int32)
    fhs = fhs.sort_values(["cj", "_si", "ai"]).reset_index(drop=True)

    prev1 = fhs[["cj", "_si", "hold_pct_float", "fund_cnt"]].copy()
    prev1["_si"] += 1
    prev1 = prev1.rename(columns={"hold_pct_float": "p1_hp", "fund_cnt": "p1_fc"})
    fhs = fhs.merge(prev1, on=["cj", "_si"], how="left")
    fhs["p1_hp"] = fhs["p1_hp"].fillna(0.0)
    fhs["p1_fc"] = fhs["p1_fc"].fillna(0.0)
    fhs["hp_semi_hoh"] = np.clip(fhs["hold_pct_float"].fillna(0.0) - fhs["p1_hp"], -50.0, 50.0)
    fhs["fc_semi_hoh_lchg"] = np.log((np.maximum(fhs["fund_cnt"].fillna(0.0), 0.0) + 5.0) / (np.maximum(fhs["p1_fc"], 0.0) + 5.0))

    own_pct = np.full(len(fhs), np.nan, dtype=np.float32)
    cj_arr = fhs["cj"].to_numpy(np.int32)
    fc_s_arr = np.maximum(fhs["fund_cnt"].fillna(0.0).to_numpy(np.float64), 0.0)
    brk_s = np.flatnonzero(cj_arr[1:] != cj_arr[:-1]) + 1
    st_s, en_s = np.concatenate(([0], brk_s)), np.concatenate((brk_s, [len(cj_arr)]))
    for s, e in zip(st_s, en_s):
        hist = []
        for idx in range(s, e):
            v = fc_s_arr[idx]
            hist.append(v)
            if len(hist) >= 4:
                arr_h = np.asarray(hist, dtype=np.float64)
                own_pct[idx] = float(np.mean(arr_h <= v))
    fhs["fc_own_hist_pct"] = own_pct

    fhs = fhs[fhs["ai"] < T_all].sort_values(["cj", "ai", "report_date"]).drop_duplicates(["cj", "ai"], keep="last").reset_index(drop=True)
    cs = fhs["cj"].to_numpy(np.int32)
    ais = fhs["ai"].to_numpy(np.int32)
    brk2 = np.flatnonzero(cs[1:] != cs[:-1]) + 1
    s2, e2 = np.concatenate(([0], brk2)), np.concatenate((brk2, [len(cs)]))

    col_specs = [
        ("hp_semi", np.clip(fhs["hold_pct_float"].fillna(0.0).to_numpy(np.float32), 0.0, 100.0), 0.0),
        ("fc_semi", np.maximum(fhs["fund_cnt"].fillna(0.0).to_numpy(np.float32), 0.0), 0.0),
        ("hp_semi_prev", np.clip(fhs["p1_hp"].to_numpy(np.float32), 0.0, 100.0), 0.0),
        ("hp_semi_hoh", fhs["hp_semi_hoh"].to_numpy(np.float32), 0.0),
        ("fc_semi_hoh_lchg", fhs["fc_semi_hoh_lchg"].to_numpy(np.float32), 0.0),
        ("fc_own_hist_pct", fhs["fc_own_hist_pct"].to_numpy(np.float32), np.nan),
    ]
    for cname, vals, fill_v in col_specs:
        mat = np.full((T_all, N), fill_v, dtype=np.float32)
        for s, e in zip(s2, e2):
            j = cs[s]
            for k in range(s, e):
                lo = ais[k]
                hi = min(ais[k + 1] if k + 1 < e else T_all, lo + 290)
                if np.isfinite(vals[k]):
                    mat[lo:hi, j] = vals[k]
        _save(tag_dir, cname, mat[i0:])
        del mat
    del fhs
    gc.collect()


def build_3stmt_pit(dates_cut: np.ndarray, codes: np.ndarray, i0: int, cutoff: str, tag_dir: str) -> None:
    T_all, N = len(dates_cut), len(codes)
    c6_j = {str(c): j for j, c in enumerate(codes)}
    qdf = compute_quarterly_3stmt_table(cutoff, dates_cut, restatement_mode="full")
    qdf["cj"] = qdf["code"].map(c6_j).fillna(-1).astype(np.int32)
    qdf = qdf[qdf["cj"] >= 0].drop_duplicates(subset=["cj", "avail_idx"], keep="last").reset_index(drop=True)

    c_arr = qdf["cj"].to_numpy(np.int32)
    a_arr = qdf["avail_idx"].to_numpy(np.int32)
    brk = np.flatnonzero(c_arr[1:] != c_arr[:-1]) + 1
    starts, ends = np.concatenate(([0], brk)), np.concatenate((brk, [len(c_arr)]))

    cols = [
        "f1_rev_yoy_q", "f1_rev_accel_qoq", "f1_gm_q", "f1_gm_chg_qoq",
        "f1_deduct_np_yoy_q", "f1_deduct_np_accel_qoq", "f1_cl_yoy", "f1_cl_qoq", "f1_dbl_inflect_score",
    ]
    for col in cols:
        vals = qdf[col].to_numpy(np.float32)
        mat = np.full((T_all, N), np.nan, dtype=np.float32)
        for s, e in zip(starts, ends):
            j = c_arr[s]
            ais = a_arr[s:e]
            vsub = vals[s:e]
            for k in range(len(ais)):
                lo = ais[k]
                hi = min(ais[k + 1] if k + 1 < len(ais) else T_all, lo + 220)
                if np.isfinite(vsub[k]):
                    mat[lo:hi, j] = vsub[k]
        _save(tag_dir, col, mat[i0:])
        del mat
    del qdf
    gc.collect()


def build_for_cutoff(cutoff: str, tag: str) -> None:
    t0 = time.time()
    tag_dir = f"{CACHE_DIR}/{tag}"
    os.makedirs(tag_dir, exist_ok=True)

    dates_all = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/dates.npy")], dtype="<U10")
    tickers_all = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/tickers.npy")], dtype="<U12")
    codes_all = np.array([str(x) for x in np.load(f"{W2B_MMAP}/raw/codes.npy")], dtype="<U6")
    bt_all = np.load(f"{W2B_MMAP}/raw/board_type.npy")

    T_cut = int(np.searchsorted(dates_all, cutoff, side="right"))
    dates_cut = dates_all[:T_cut]
    i0 = int(np.flatnonzero(dates_cut >= "2015-01-05")[0])
    dates_ev = dates_cut[i0:]
    T_e = len(dates_ev)

    non_bj_idx = np.flatnonzero(bt_all != 2).astype(np.int32)
    N = len(non_bj_idx)
    assert N == 5471
    codes = codes_all[non_bj_idx]
    tickers = tickers_all[non_bj_idx]

    np.save(f"{tag_dir}/dates.npy", dates_ev)
    np.save(f"{tag_dir}/codes.npy", codes)
    np.save(f"{tag_dir}/tickers.npy", tickers)
    np.save(f"{tag_dir}/non_bj_idx.npy", non_bj_idx)

    # Save aligned static/daily raw slices (copied directly as contiguous arrays for fast mmap)
    for k, src_name, dtype in [
        ("ldays", "days_listed", np.int32),
        ("fmv", "float_mv_yi", np.float32),
        ("tmv", "total_mv_yi", np.float32),
        ("is_st", "is_st", bool),
        ("trad", "tradable_T", bool),
        ("buy_T1", "buyable_T1", bool),
        ("sw2", "sw_l2", np.int16),
        ("sw3", "sw_l3", np.int16),
    ]:
        arr = np.load(f"{W2B_MMAP}/raw/{src_name}.npy", mmap_mode="r")[i0:T_cut, non_bj_idx].astype(dtype)
        _save(tag_dir, k, arr)
        del arr

    ht = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")[:T_cut, non_bj_idx]
    r1d = np.load(f"{W2B_MMAP}/raw/ret_1d.npy", mmap_mode="r")[:T_cut, non_bj_idx]
    r_clean = np.where(ht & np.isfinite(r1d) & (r1d > -0.95) & (r1d < 2.0), r1d, 0.0).astype(np.float64)
    first_seen = np.cumsum(ht.astype(np.int32), axis=0) > 0
    c_px = np.where(first_seen, np.exp(np.cumsum(np.log1p(r_clean), axis=0)), np.nan).astype(np.float64)
    del r_clean, first_seen
    gc.collect()

    _save(tag_dir, "c_px", c_px[i0:].astype(np.float32))
    _save(tag_dir, "ret_1d", r1d[i0:].astype(np.float32))

    for lag in (20, 40, 60, 180, 250):
        prv = np.full((T_cut, N), np.nan, dtype=np.float64)
        prv[lag:] = c_px[:-lag]
        with np.errstate(divide="ignore", invalid="ignore"):
            rv = np.where(ht & (prv > 0) & np.isfinite(c_px), c_px / prv - 1.0, np.nan).astype(np.float32)
        _save(tag_dir, f"ret_{lag}d", rv[i0:])
        del prv, rv

    c_df = pd.DataFrame(c_px)
    _save(tag_dir, "hi250", c_df.rolling(250, min_periods=60).max().to_numpy(dtype=np.float32)[i0:])
    _save(tag_dir, "ma20", c_df.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)[i0:])
    _save(tag_dir, "ma60", c_df.rolling(60, min_periods=20).mean().to_numpy(dtype=np.float32)[i0:])
    del c_df, c_px
    gc.collect()

    amt = np.load(f"{W2B_MMAP}/raw/amount.npy", mmap_mode="r")[:T_cut, non_bj_idx]
    amt_tr = np.where(ht & (amt > 0), amt, np.nan).astype(np.float32)
    amt20 = pd.DataFrame(amt_tr).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    amt60 = pd.DataFrame(amt_tr).rolling(60, min_periods=20).mean().to_numpy(dtype=np.float32)
    amt20_60 = np.where(amt60 > 1e4, amt20 / np.maximum(amt60, 1e4), np.nan).astype(np.float32)
    _save(tag_dir, "amt20_yi", (amt20[i0:] / np.float32(1e8)).astype(np.float32))
    _save(tag_dir, "amt20_60", amt20_60[i0:])
    del amt, amt_tr, amt20, amt60, amt20_60
    gc.collect()

    turn = np.load(f"{W2B_MMAP}/raw/turn.npy", mmap_mode="r")[:T_cut, non_bj_idx]
    trn_tr = np.where(ht & np.isfinite(turn) & (turn > 0), turn, np.nan).astype(np.float32)
    turn20 = pd.DataFrame(trn_tr).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float32)
    turn120 = pd.DataFrame(trn_tr).rolling(120, min_periods=40).mean().to_numpy(dtype=np.float32)
    turn20_120 = np.where(turn120 > 1e-4, turn20 / np.maximum(turn120, 1e-4), np.nan).astype(np.float32)
    _save(tag_dir, "turn20", turn20[i0:])
    _save(tag_dir, "turn20_120", turn20_120[i0:])
    del turn, trn_tr, turn20, turn120, turn20_120
    gc.collect()

    # Forward returns (only needed on full run for evaluation)
    if tag == "full":
        ac_raw = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[:T_cut, non_bj_idx]
        ao_raw = np.load(f"{W2B_MMAP}/raw/adj_open.npy", mmap_mode="r")[i0:T_cut, non_bj_idx].astype(np.float64)
        ac_e = pd.DataFrame(np.where(ht, ac_raw, np.nan)).ffill().to_numpy(dtype=np.float64)[i0:]
        del ac_raw
        for H in (20, 40, 60, 90):
            f_o2c = np.full((T_e, N), np.nan, dtype=np.float32)
            f_c2c = np.full((T_e, N), np.nan, dtype=np.float32)
            if H + 1 < T_e:
                op_t1 = ao_raw[1:T_e - H]
                cl_h = ac_e[H + 1:]
                ok_o = np.isfinite(op_t1) & (op_t1 > 0) & np.isfinite(cl_h) & (cl_h > 0)
                f_o2c[:T_e - H - 1] = np.where(ok_o, cl_h / np.maximum(op_t1, 1e-6) - 1.0, np.nan).astype(np.float32)
            if H < T_e:
                cl_t0 = ac_e[:T_e - H]
                cl_h2 = ac_e[H:]
                ok_c = np.isfinite(cl_t0) & (cl_t0 > 0) & np.isfinite(cl_h2) & (cl_h2 > 0)
                f_c2c[:T_e - H] = np.where(ok_c, cl_h2 / np.maximum(cl_t0, 1e-6) - 1.0, np.nan).astype(np.float32)
            _save(tag_dir, f"fwd_o2c_{H}", f_o2c)
            _save(tag_dir, f"fwd_c2c_{H}", f_c2c)
            del f_o2c, f_c2c
        del ac_e, ao_raw
        gc.collect()

    del ht, r1d
    gc.collect()

    build_fund_pit(dates_cut, codes, i0, cutoff, tag_dir)
    build_3stmt_pit(dates_cut, codes, i0, cutoff, tag_dir)
    print(f"[BUILT {tag}] cutoff={cutoff}, T_e={T_e}, N={N}, time={time.time()-t0:.1f}s, peak_RSS={rss_mb():.1f}MB", flush=True)


def verify_trunc() -> None:
    d_full = np.load(f"{CACHE_DIR}/full/dates.npy")
    d_tr = np.load(f"{CACHE_DIR}/trunc2024/dates.npy")
    t_cut = int(np.searchsorted(d_full, "2024-12-31"))
    assert str(d_full[t_cut]) == "2024-12-31" and np.array_equal(d_full[:t_cut + 1], d_tr)

    causal_keys = [
        "ldays", "fmv", "is_st", "trad", "sw2", "sw3", "c_px", "hi250", "ma20", "ma60",
        "amt20_yi", "amt20_60", "turn20", "turn20_120", "ret_20d", "ret_40d", "ret_60d", "ret_180d", "ret_250d",
        "hp_all", "fc_all", "hp_semi", "fc_semi", "hp_semi_prev", "hp_semi_hoh", "fc_semi_hoh_lchg", "fc_own_hist_pct",
        "f1_rev_yoy_q", "f1_rev_accel_qoq", "f1_gm_q", "f1_gm_chg_qoq",
        "f1_deduct_np_yoy_q", "f1_deduct_np_accel_qoq", "f1_cl_yoy", "f1_cl_qoq", "f1_dbl_inflect_score",
    ]
    max_diff = 0.0
    diffs = {}
    for k in causal_keys:
        a = np.load(f"{CACHE_DIR}/full/{k}.npy", mmap_mode="r")[:t_cut + 1].astype(np.float64)
        b = np.load(f"{CACHE_DIR}/trunc2024/{k}.npy", mmap_mode="r").astype(np.float64)
        nm = int(np.sum(np.isnan(a) != np.isnan(b)))
        both = np.isfinite(a) & np.isfinite(b)
        d = float(np.max(np.abs(a[both] - b[both]))) if np.any(both) else 0.0
        if nm > 0 or d > 0.0:
            diffs[k] = {"nan_diff": nm, "max_diff": d}
        max_diff = max(max_diff, d)
    print(f"[TRUNCATION PARITY 2024-12-31] checked={len(causal_keys)} matrices, max_abs_diff={max_diff}, diffs={diffs}, RSS={rss_mb():.1f}MB", flush=True)
    assert max_diff == 0.0 and len(diffs) == 0, f"Truncation mismatch: {diffs}"


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--build":
        tag = sys.argv[2]
        cutoff = "2026-11-26" if tag == "full" else "2024-12-31"
        build_for_cutoff(cutoff, tag)
        return
    if len(sys.argv) == 2 and sys.argv[1] == "--verify":
        verify_trunc()
        return

    subprocess.run([sys.executable, os.path.abspath(__file__), "--build", "full"], check=True)
    subprocess.run([sys.executable, os.path.abspath(__file__), "--build", "trunc2024"], check=True)
    verify_trunc()


if __name__ == "__main__":
    main()
