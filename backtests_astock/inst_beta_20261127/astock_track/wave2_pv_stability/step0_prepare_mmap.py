#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_prepare_mmap.py
Unpack Wave 1 panel_2d.npz / sw_lhb.npz to float32 uncompressed .npy under _mmap/,
align astock2 12-year PIT regime matrix, build shared base tensors one-by-one (RSS < 1.2 GB),
and construct Wave 2A candidate factor manifest (~123 candidates + param-sweep grid).
"""
from __future__ import annotations
import os, sys, gc, json, time, resource, warnings
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
assert "akshare" not in sys.modules, "FORBIDDEN akshare"
sys.dont_write_bytecode = True

ROOT = "/Users/huaichuaibeimeng/claude-projects"
W1_OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/pv_factors_500"
W1_CACHE = f"{W1_OUT}/_cache"
REG2_PATH = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock2_track/beta_regimes_2015_2026_pit.parquet"

OUT = f"{ROOT}/sim-portfolio/backtests_astock/inst_beta_20261127/astock_track/wave2_pv_stability"
MMAP_DIR = f"{OUT}/_mmap"
RAW_DIR = f"{MMAP_DIR}/raw"
BASE_DIR = f"{MMAP_DIR}/base"
FAC_DIR = f"{MMAP_DIR}/factors"
SWEEP_DIR = f"{MMAP_DIR}/sweep"
for d in (OUT, MMAP_DIR, RAW_DIR, BASE_DIR, FAC_DIR, SWEEP_DIR):
    os.makedirs(d, exist_ok=True)


def rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1)


def check_mem(tag: str, limit_mb: float = 1900.0):
    mb = rss_mb()
    print(f"[MEM] {tag}: peak RSS = {mb:.1f} MB", flush=True)
    if mb > limit_mb:
        raise MemoryError(f"RSS {mb} MB exceeded {limit_mb} MB at {tag}")


def r_mean(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(2, w // 2)).mean().values.astype(np.float32)


def r_std(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(3, w // 2)).std().values.astype(np.float32)


def r_max(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(2, w // 2)).max().values.astype(np.float32)


def r_min(arr, w, min_p=None):
    return pd.DataFrame(arr).rolling(w, min_periods=min_p or max(2, w // 2)).min().values.astype(np.float32)


def unpack_raw_arrays():
    t0 = time.time()
    p = np.load(f"{W1_CACHE}/panel_2d.npz")
    keys = [
        "dates", "tickers", "board_type", "source_db", "l1_id", "l2_id",
        "adj_open", "adj_high", "adj_low", "adj_close", "adj_vwap",
        "volume", "amount", "turn", "fcap", "amt20",
        "is_zt", "is_st", "has_trade", "tradable_T", "buyable_T1", "kpl_cnt",
        "ret_fwd_10", "ret_fwd_20", "ret_fwd_40", "ret_fwd_60",
    ]
    for k in keys:
        arr = p[k]
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        np.save(f"{RAW_DIR}/{k}.npy", arr)
        del arr
    p.close(); del p; gc.collect()

    sw = np.load(f"{W1_CACHE}/sw_lhb.npz")
    for k in sw.files:
        arr = sw[k]
        if arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        np.save(f"{RAW_DIR}/{k}.npy", arr)
        del arr
    sw.close(); del sw; gc.collect()
    check_mem("unpack_raw_arrays")
    print(f"[step0] unpacked raw .npy in {time.time()-t0:.1f}s", flush=True)


def align_regimes():
    dates = np.load(f"{RAW_DIR}/dates.npy")
    date_str = [str(pd.Timestamp(d).date()) for d in pd.to_datetime(dates)]
    reg1 = pd.read_parquet(f"{W1_CACHE}/regimes.parquet")
    reg1["date_str"] = pd.to_datetime(reg1["date"]).dt.strftime("%Y-%m-%d")
    reg2 = pd.read_parquet(REG2_PATH).rename(columns={"date": "date_str"})

    base_df = pd.DataFrame({"t_idx": np.arange(len(date_str), dtype=np.int32), "date_str": date_str})
    r1_cols = ["date_str", "beta_uptrend", "regime_label", "csi300_cc_ret", "chinext_cc_ret", "csi1000_cc_ret",
               "csi300_fwd_10", "csi300_fwd_20", "csi300_fwd_40", "csi300_fwd_60"]
    r2_cols = ["date_str", "driver_regime", "driver_sub_regime", "pace_regime", "regime_pair",
               "is_beta_on", "beta_intensity_0_100"]
    m = base_df.merge(reg1[r1_cols], on="date_str", how="left").merge(reg2[r2_cols], on="date_str", how="left")
    m["year"] = m["date_str"].str.slice(0, 4).astype(int)
    m["ym"] = m["date_str"].str.slice(0, 7)
    m.to_parquet(f"{MMAP_DIR}/aligned_regimes.parquet", index=False)
    print(f"[step0] aligned_regimes rows={len(m)}, reg2 non-null={(m['driver_regime'].notna()).sum()}", flush=True)
    return m


def build_stage_prices(reg_df):
    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    adj_c = np.load(f"{RAW_DIR}/adj_close.npy", mmap_mode="r")
    adj_c_ff = pd.DataFrame(np.where(has_trade, adj_c, np.nan)).ffill().values.astype(np.float32)
    np.save(f"{BASE_DIR}/adj_c_ff.npy", adj_c_ff)
    T, N = adj_c_ff.shape

    prev_c_ff = np.vstack([np.full((1, N), np.nan, dtype=np.float32), adj_c_ff[:-1]])
    np.save(f"{BASE_DIR}/prev_c_ff.npy", prev_c_ff)

    log_c = np.log(np.maximum(adj_c_ff, 1e-4)).astype(np.float32)
    np.save(f"{BASE_DIR}/log_c.npy", log_c)
    del log_c

    with np.errstate(divide="ignore", invalid="ignore"):
        ret_cal = np.where(prev_c_ff > 0, adj_c_ff / prev_c_ff - 1.0, np.nan).astype(np.float32)
    ret_1d = np.where(has_trade, ret_cal, np.nan).astype(np.float32)
    np.save(f"{BASE_DIR}/ret_1d.npy", ret_1d)
    del ret_cal, adj_c_ff, adj_c; gc.collect()

    # Benchmarks
    tradable = np.load(f"{RAW_DIR}/tradable_T.npy", mmap_mode="r")
    amount = np.load(f"{RAW_DIR}/amount.npy", mmap_mode="r")
    r_300 = reg_df["csi300_cc_ret"].fillna(0.0).values.astype(np.float32)
    r_cx = reg_df["chinext_cc_ret"].fillna(0.0).values.astype(np.float32)
    r_1000 = reg_df["csi1000_cc_ret"].fillna(0.0).values.astype(np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_mkt_med = np.nanmedian(np.where(tradable, ret_1d, np.nan), axis=1).astype(np.float32)
    r_mkt_med = np.nan_to_num(r_mkt_med, nan=0.0)
    tot_mkt_amt = np.nansum(np.where(has_trade, amount, 0.0), axis=1).astype(np.float32)

    def _cumlog(r):
        return np.cumsum(np.log1p(np.clip(r, -0.5, 1.0)), dtype=np.float64)

    np.savez(
        f"{BASE_DIR}/benchmarks_1d.npz",
        r_300=r_300, r_cx=r_cx, r_1000=r_1000, r_mkt_med=r_mkt_med, tot_mkt_amt=tot_mkt_amt,
        cl_300=_cumlog(r_300), cl_cx=_cumlog(r_cx), cl_1000=_cumlog(r_1000), cl_med=_cumlog(r_mkt_med),
    )
    del ret_1d, tradable, amount; gc.collect()

    # High / Low / CLV / TR
    adj_h = np.load(f"{RAW_DIR}/adj_high.npy", mmap_mode="r")
    adj_l = np.load(f"{RAW_DIR}/adj_low.npy", mmap_mode="r")
    adj_c = np.load(f"{RAW_DIR}/adj_close.npy", mmap_mode="r")
    prev_h_ff = pd.DataFrame(np.where(has_trade, adj_h, np.nan)).ffill().shift(1).values.astype(np.float32)
    np.save(f"{BASE_DIR}/prev_h_ff.npy", prev_h_ff)
    del prev_h_ff; gc.collect()

    hl_rng = np.where(has_trade, adj_h - adj_l, np.nan)
    clv = np.where(has_trade & (hl_rng > 1e-5), (2.0 * adj_c - adj_h - adj_l) / np.maximum(hl_rng, 1e-5), 0.0).astype(np.float32)
    clv = np.where(has_trade, np.clip(clv, -1.0, 1.0), np.nan).astype(np.float32)
    np.save(f"{BASE_DIR}/clv.npy", clv)
    del hl_rng, clv; gc.collect()

    tr_raw = np.maximum(adj_h - adj_l, np.maximum(np.abs(adj_h - prev_c_ff), np.abs(adj_l - prev_c_ff)))
    tr_pct = np.where(has_trade & (adj_c > 0), tr_raw / np.maximum(prev_c_ff, 1e-4), np.nan).astype(np.float32)
    np.save(f"{BASE_DIR}/tr_pct.npy", tr_pct)
    del tr_raw, tr_pct, prev_c_ff, adj_h, adj_l, adj_c; gc.collect()

    # Amount / Vol / Turn
    amount = np.load(f"{RAW_DIR}/amount.npy", mmap_mode="r")
    np.save(f"{BASE_DIR}/amt_tr.npy", np.where(has_trade & (amount > 0), amount, np.nan).astype(np.float32))
    np.save(f"{BASE_DIR}/amt_0.npy", np.where(has_trade & (amount > 0), amount, 0.0).astype(np.float32))
    del amount; gc.collect()

    volume = np.load(f"{RAW_DIR}/volume.npy", mmap_mode="r")
    np.save(f"{BASE_DIR}/vol_0.npy", np.where(has_trade & (volume > 0), volume, 0.0).astype(np.float32))
    del volume; gc.collect()

    turn = np.load(f"{RAW_DIR}/turn.npy", mmap_mode="r")
    np.save(f"{BASE_DIR}/turn_tr.npy", np.where(has_trade & (turn > 0), turn, np.nan).astype(np.float32))
    del turn, has_trade; gc.collect()
    check_mem("build_stage_prices")


def build_stage_rolling():
    c_ff = np.load(f"{BASE_DIR}/adj_c_ff.npy", mmap_mode="r")
    for w in (5, 10, 15, 20, 30, 40, 50, 60, 120, 150, 200, 250):
        arr = r_mean(c_ff, w, min_p=max(2, w // 2))
        np.save(f"{BASE_DIR}/ma_{w}.npy", arr)
        del arr
    del c_ff; gc.collect()

    amt_tr = np.load(f"{BASE_DIR}/amt_tr.npy", mmap_mode="r")
    for w in (3, 5, 10, 15, 20, 30, 40, 45, 60, 75, 90, 120):
        arr = r_mean(amt_tr, w, min_p=max(2, w // 2))
        np.save(f"{BASE_DIR}/amt_ma_{w}.npy", arr)
        del arr
    del amt_tr; gc.collect()

    tr_pct = np.load(f"{BASE_DIR}/tr_pct.npy", mmap_mode="r")
    for w in (5, 10, 15, 20, 25, 40, 60, 90, 100, 120, 150):
        arr = r_mean(tr_pct, w, min_p=max(2, w // 2))
        np.save(f"{BASE_DIR}/atr_{w}.npy", arr)
        del arr
    del tr_pct; gc.collect()

    ret_1d = np.load(f"{BASE_DIR}/ret_1d.npy", mmap_mode="r")
    for w in (5, 10, 15, 20, 25, 40, 50, 60, 75, 90, 120, 150):
        arr = r_std(ret_1d, w, min_p=max(3, w // 2))
        np.save(f"{BASE_DIR}/rstd_{w}.npy", arr)
        del arr
    del ret_1d; gc.collect()

    has_trade = np.load(f"{RAW_DIR}/has_trade.npy", mmap_mode="r")
    adj_h = np.load(f"{RAW_DIR}/adj_high.npy", mmap_mode="r")
    h_tr = np.where(has_trade, adj_h, np.nan).astype(np.float32)
    for w in (5, 10, 15, 20, 30, 40, 45, 60, 75, 80, 90, 120, 180, 250, 500):
        hm = r_max(h_tr, w, min_p=max(2, w // 3))
        np.save(f"{BASE_DIR}/hi_max_{w}.npy", hm)
        del hm
    del h_tr, adj_h; gc.collect()

    adj_l = np.load(f"{RAW_DIR}/adj_low.npy", mmap_mode="r")
    l_tr = np.where(has_trade, adj_l, np.nan).astype(np.float32)
    for w in (5, 10, 15, 20, 30, 40, 45, 60, 75, 80, 90, 120, 180, 250, 500):
        lm = r_min(l_tr, w, min_p=max(2, w // 3))
        np.save(f"{BASE_DIR}/lo_min_{w}.npy", lm)
        del lm
    del l_tr, adj_l, has_trade; gc.collect()
    check_mem("build_stage_rolling")


def build_stage_industry():
    ret_1d = np.load(f"{BASE_DIR}/ret_1d.npy", mmap_mode="r")
    tradable = np.load(f"{RAW_DIR}/tradable_T.npy", mmap_mode="r")
    amt_0 = np.load(f"{BASE_DIR}/amt_0.npy", mmap_mode="r")
    tot_mkt_amt = np.load(f"{BASE_DIR}/benchmarks_1d.npz")["tot_mkt_amt"]
    ret_tr_ok = np.where(tradable & np.isfinite(ret_1d), ret_1d, np.nan)
    T, N = ret_tr_ok.shape

    for tag in ("l1", "l2", "l3"):
        ind_mat = np.load(f"{RAW_DIR}/sw_{tag}.npy", mmap_mode="r")
        n_cat = int(ind_mat.max()) + 1
        ind_ret = np.zeros((T, N), dtype=np.float32)
        ind_amt_sh = np.zeros((T, N), dtype=np.float32)
        for lid in range(n_cat):
            cols = np.flatnonzero((ind_mat == lid).any(axis=0))
            if len(cols) == 0:
                continue
            m = ind_mat[:, cols] == lid
            r_sub = np.where(m, ret_tr_ok[:, cols], np.nan)
            a_sub = np.where(m, amt_0[:, cols], 0.0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sub_r = np.nan_to_num(np.nanmean(r_sub, axis=1), nan=0.0)
            sub_a = np.nansum(a_sub, axis=1) / np.maximum(tot_mkt_amt, 1.0)
            ind_ret[:, cols] = np.where(m, sub_r[:, None], ind_ret[:, cols])
            ind_amt_sh[:, cols] = np.where(m, sub_a[:, None], ind_amt_sh[:, cols])
        np.save(f"{BASE_DIR}/{tag}_ret.npy", ind_ret)
        np.save(f"{BASE_DIR}/{tag}_amt_sh.npy", ind_amt_sh)
        del ind_ret, ind_amt_sh, ind_mat; gc.collect()

    del ret_tr_ok, ret_1d, tradable, amt_0; gc.collect()
    check_mem("build_stage_industry")


def build_manifest():
    sb = pd.read_csv(f"{W1_OUT}/factor_ic_scoreboard_500.csv")
    h20 = sorted(sb.loc[sb["H20_all3_pos"] & (sb["H20_fdr_q"] < 0.05), "factor"].tolist())
    h40_only = sorted(set(sb.loc[sb["H40_all3_pos"] & (sb["H40_fdr_q"] < 0.05), "factor"]) - set(h20))
    h60_only = sorted(set(sb.loc[sb["H60_all3_pos"] & (sb["H60_fdr_q"] < 0.05), "factor"]) - set(h20) - set(h40_only))

    classic16_handles = [
        "f1_rsmed_dist_hi_20d",
        "f1_rsmed_dist_hi_60d",
        "f10_policy_rs3_x_sweet500",
        "f10_policy_rs5_x_sweet350",
        "f2_ret_vol_corr_10d",
        "f2_ret_vol_corr_20d",
        "f7_cyq_profit_d20",
        "f7_unlock_surge_120_5d",
        "f6_mom_accel_5_20",
        "f6_mom_diff_20_60",
        "f6_box_brk_cont_60d",
        "f6_box_brk_bin_20d",
        "f3_wave2_engulf_ma20",
        "f4_sweet_200e",
        "f2_mild_turn_accum_20d",
        "f9_l2_leader_ret_20d",
        "f9_l2_leader_ret_40d",
        "f9_peer60_diffusion_40d",
        "f10_peer_lead_x_follow_20",
    ]
    w2_sw_l3_probes = [
        "w2_f9_l3_diffusion_lag_10d",
        "w2_f9_l3_diffusion_lag_20d",
        "w2_f9_l3_diffusion_lag_40d",
    ]

    entries = []
    fam_map = dict(zip(sb["factor"], sb["family"]))
    for fn in h20:
        entries.append({"factor": fn, "family": fam_map[fn], "source_group": "H20_3era_pos"})
    for fn in h40_only:
        entries.append({"factor": fn, "family": fam_map[fn], "source_group": "H40_3era_comp"})
    for fn in h60_only:
        entries.append({"factor": fn, "family": fam_map[fn], "source_group": "H60_3era_comp"})
    for fn in classic16_handles:
        entries.append({"factor": fn, "family": fam_map[fn], "source_group": "Classic16_Handle"})
    for fn in w2_sw_l3_probes:
        entries.append({"factor": fn, "family": "F9_CrossStock_Diffusion", "source_group": "Wave2_SWL3_Probe"})

    manifest = {
        "counts": {
            "H20_3era_pos": len(h20),
            "H40_3era_comp": len(h40_only),
            "H60_3era_comp": len(h60_only),
            "Classic16_Handle": len(classic16_handles),
            "Wave2_SWL3_Probe": len(w2_sw_l3_probes),
            "total": len(entries),
        },
        "candidates": entries,
    }
    with open(f"{MMAP_DIR}/candidate_factors_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[step0] manifest built: {manifest['counts']}", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    unpack_raw_arrays()
    reg_df = align_regimes()
    build_stage_prices(reg_df)
    build_stage_rolling()
    build_stage_industry()
    build_manifest()
    print(f"[step0 DONE] total={time.time()-t0:.1f}s", flush=True)
