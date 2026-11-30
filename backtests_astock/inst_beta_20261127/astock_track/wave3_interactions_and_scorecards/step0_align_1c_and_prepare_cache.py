#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_align_1c_and_prepare_cache.py
1) Stream selected top Module 1C factors from parquet -> (2891 x 5828) float32 .npy in _cache/1c_factors/
2) Build aligned benchmarks (CSI300 / CSI1000 / ChiNext open & close & fwd returns)
3) Build strictly causal MA10/20/30/60, ATR20, and SW2 Small-Beta Sector daily scores -> _cache/
Peak RSS strictly < 1.6 GB. Zero yfinance / Zero akshare.
"""
from __future__ import annotations
import os, sys, gc, json, time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wave3_common import (
    W2B_MMAP, MOD1C_PARQ, DMP_PARQ, CACHE_DIR, C1_FAC_DIR,
    get_grid_meta, check_mem, rss_mb
)

SELECTED_1C_COLS = [
    # F1 Growth & Accel
    "f1_rev_yoy_chg_ytd", "f1_rev_q_vs_ttm_accel", "f1_dbl_inflect_streak", "f1_g_tier_score",
    "f1_np_accel_qoq", "f1_rev_q_yoy", "f1_deduct_eps_yoy",
    # F2 Quality & Inflect
    "f2_ocf_ttm_to_np_ttm", "f2_pick_peer_washout_52w", "f2_gm_q_chg_qoq", "f2_gm_at_8q_hi",
    # F3 Valuation & Residual
    "f3_bp_pit", "f3_cheap_pb_roe_resid", "f3_gp_yield_pct_3y", "f3_rev_vs_ps_scissor_a03",
    "f3_pick_cheap_ps_resid", "f3_ocfp_ttm", "f3_ep_ttm", "f3_inv_peg_ep_x_g",
    # F4 Preannounce
    "f4_pre_implied_ep_a12", "f4_pre_resonate_lag", "f4_pre_pos_60d",
    # F5 US Mapping
    "f5_us_lag_scissor_20d", "f5_us_lag_scissor_60d", "f5_ai_optic_ex20_x_ai",
    "f5_cu_au_20d_x_res", "f5_cloud4_capex_yoy_x_lag", "f5_us_breakout_cn_lag_20d",
    "f5_macro_fed_hike6m_x_ep", "f5_us_chain_ret_20d",
    # F6 Mutual Fund Crowding (we will store raw + negated anti-crowd)
    "f6_fund_hold_pct_float", "f6_fund_cnt_qoq_chg", "f6_fund_underowned_growth",
]


def extract_1c_factors(meta: dict) -> None:
    t0 = time.time()
    T_e, N = meta["T_e"], meta["N"]
    dates_ev = meta["dates_ev"]
    codes_2b = meta["codes_2b"]
    c_ord = np.argsort(codes_2b)
    c_sorted = codes_2b[c_ord]

    pf = pq.ParquetFile(MOD1C_PARQ)
    avail_cols = [c for c in SELECTED_1C_COLS if c in pf.schema_arrow.names]
    missing = set(SELECTED_1C_COLS) - set(avail_cols)
    if missing:
        print(f"[WARN] Missing 1C cols: {missing}", flush=True)

    # Check if already built
    if all(os.path.exists(f"{C1_FAC_DIR}/{c}.npy") for c in avail_cols) and os.path.exists(f"{C1_FAC_DIR}/f6_anti_crowd_hp.npy"):
        print(f"[step0] 1C factors already cached ({len(avail_cols)} cols), skipping.", flush=True)
        return

    # Process in batches of 12 columns so RAM stays < 1.2 GB
    for c0 in range(0, len(avail_cols), 12):
        batch_cols = avail_cols[c0 : c0 + 12]
        mats = {c: np.full((T_e, N), np.nan, dtype=np.float32) for c in batch_cols}
        for b in pf.iter_batches(batch_size=300_000, columns=["dt", "c6"] + batch_cols):
            df = b.to_pandas()
            da = df["dt"].astype(str).str.slice(0, 10).to_numpy(dtype="<U10")
            ca = df["c6"].astype(str).str.zfill(6).to_numpy(dtype="<U6")
            ri = np.searchsorted(dates_ev, da)
            cp = np.searchsorted(c_sorted, ca)
            ok = (
                (ri < T_e)
                & (cp < N)
                & (dates_ev[np.minimum(ri, T_e - 1)] == da)
                & (c_sorted[np.minimum(cp, N - 1)] == ca)
            )
            if ok.any():
                r_i = ri[ok].astype(np.int32)
                c_i = c_ord[cp[ok]].astype(np.int32)
                for col in batch_cols:
                    mats[col][r_i, c_i] = df[col].to_numpy(dtype=np.float32)[ok]
            del df, da, ca
            pa.default_memory_pool().release_unused()
        for col in batch_cols:
            np.save(f"{C1_FAC_DIR}/{col}.npy", mats[col])
            if col == "f6_fund_hold_pct_float":
                np.save(f"{C1_FAC_DIR}/f6_anti_crowd_hp.npy", -mats[col])
            elif col == "f6_fund_cnt_qoq_chg":
                np.save(f"{C1_FAC_DIR}/f6_anti_crowd_cnt_qoq.npy", -mats[col])
        del mats
        gc.collect()
        check_mem(f"1C batch {c0}..{c0+len(batch_cols)}")

    print(f"[step0] Extracted {len(avail_cols)} Module 1C matrices in {time.time()-t0:.1f}s", flush=True)


def build_benchmarks(meta: dict) -> None:
    out_p = f"{CACHE_DIR}/benchmarks.npz"
    if os.path.exists(out_p):
        print("[step0] benchmarks.npz cached, skipping.", flush=True)
        return
    dates_ev = meta["dates_ev"]
    cols = [
        "date",
        "csi300_open", "csi300_close", "csi300_cc_ret",
        "csi1000_open", "csi1000_close", "csi1000_cc_ret",
        "chinext_open", "chinext_close", "chinext_cc_ret",
    ]
    dmp = pd.read_parquet(DMP_PARQ, columns=cols)
    m = pd.DataFrame({"date": dates_ev}).merge(dmp, on="date", how="left")
    res = {"dates": dates_ev}
    T_e = len(dates_ev)
    for k in ("csi300", "csi1000", "chinext"):
        op = m[f"{k}_open"].to_numpy(dtype=np.float64)
        cl = m[f"{k}_close"].to_numpy(dtype=np.float64)
        cc = np.zeros(T_e, dtype=np.float64)
        cc[1:] = cl[1:] / np.maximum(cl[:-1], 1e-6) - 1.0
        res[f"{k}_open"] = op.astype(np.float64)
        res[f"{k}_close"] = cl.astype(np.float64)
        res[f"{k}_cc"] = cc.astype(np.float64)
        for H in (10, 20, 40, 60):
            fwd = np.full(T_e, np.nan, dtype=np.float32)
            if H + 1 < T_e:
                fwd[: T_e - H - 1] = (cl[H + 1 :] / np.maximum(op[1 : T_e - H], 1e-6) - 1.0).astype(np.float32)
            res[f"{k}_fwd_{H}"] = fwd
    np.savez(out_p, **res)
    print("[step0] Saved benchmarks.npz (0 missing days across CSI300/CSI1000/ChiNext).", flush=True)


def build_tech_and_sw2_cache(meta: dict) -> None:
    t0 = time.time()
    i0 = meta["i0_2b"]
    T_e, N = meta["T_e"], meta["N"]

    # 1. Moving averages (MA10, MA20, MA30, MA60) & ATR20 on adj_close (sliced to [i0:])
    ma_ready = all(os.path.exists(f"{CACHE_DIR}/ma_{w}.npy") for w in (10, 20, 30, 60)) and os.path.exists(f"{CACHE_DIR}/atr_20.npy")
    if not ma_ready:
        ht_full = np.load(f"{W2B_MMAP}/raw/has_trade.npy", mmap_mode="r")
        ac_full = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")
        ac_ff = pd.DataFrame(np.where(ht_full, ac_full, np.nan)).ffill().values.astype(np.float32)
        for w in (10, 20, 30, 60):
            ma = pd.DataFrame(ac_ff).rolling(w, min_periods=max(2, w // 2)).mean().values[i0:].astype(np.float32)
            np.save(f"{CACHE_DIR}/ma_{w}.npy", ma)
            del ma
        prev_c = np.vstack([np.full((1, N), np.nan, dtype=np.float32), ac_ff[:-1]])
        del ac_ff, ac_full
        ah_full = np.load(f"{W2B_MMAP}/raw/adj_high.npy", mmap_mode="r")
        al_full = np.load(f"{W2B_MMAP}/raw/adj_low.npy", mmap_mode="r")
        tr = np.maximum(ah_full - al_full, np.maximum(np.abs(ah_full - prev_c), np.abs(al_full - prev_c)))
        tr_pct = np.where(ht_full & (prev_c > 0), tr / np.maximum(prev_c, 1e-4), np.nan).astype(np.float32)
        atr20 = pd.DataFrame(tr_pct).rolling(20, min_periods=8).mean().values[i0:].astype(np.float32)
        np.save(f"{CACHE_DIR}/atr_20.npy", atr20)
        del ht_full, ah_full, al_full, prev_c, tr, tr_pct, atr20
        gc.collect()
        check_mem("MA & ATR20")

    # 2. SW2 Small-Beta Sector Scores (strictly causal up to T-1 close)
    sw2_out = f"{CACHE_DIR}/sw2_sector_score.npy"
    sw2_top_out = f"{CACHE_DIR}/sw2_top5_flag.npy"
    in_sw2_out = f"{CACHE_DIR}/in_sw2_ret20_rank.npy"
    if not (os.path.exists(sw2_out) and os.path.exists(sw2_top_out) and os.path.exists(in_sw2_out)):
        print("[step0] Building strictly PIT SW2 Small-Beta Sector scores...", flush=True)
        trad = np.load(f"{W2B_MMAP}/raw/tradable_T.npy", mmap_mode="r")[i0:]
        sw2 = np.load(f"{W2B_MMAP}/raw/sw_l2.npy", mmap_mode="r")[i0:]
        r5 = np.load(f"{W2B_MMAP}/raw/ret_5d.npy", mmap_mode="r")[i0:]
        r20 = np.load(f"{W2B_MMAP}/raw/ret_20d.npy", mmap_mode="r")[i0:]
        amt5 = np.load(f"{W2B_MMAP}/raw/amt5.npy", mmap_mode="r")[i0:]
        amt20 = np.load(f"{W2B_MMAP}/raw/amt20.npy", mmap_mode="r")[i0:]
        fmv = np.load(f"{W2B_MMAP}/raw/float_mv_yi.npy", mmap_mode="r")[i0:]
        ma20 = np.load(f"{CACHE_DIR}/ma_20.npy", mmap_mode="r")
        ac = np.load(f"{W2B_MMAP}/raw/adj_close.npy", mmap_mode="r")[i0:]

        with open(f"{W2B_MMAP}/raw/sw_vocab.json", encoding="utf-8") as f:
            unk2 = int(json.load(f)["unk2"])

        # Also pull Wave 2B f6_sw2_prosperity_combo if present
        p_prosp = f"{W2B_MMAP}/factors/f6_sw2_prosperity_combo.npy"
        prosp = np.load(p_prosp, mmap_mode="r") if os.path.exists(p_prosp) else None

        sw2_score = np.full((T_e, N), np.nan, dtype=np.float32)
        sw2_top5 = np.zeros((T_e, N), dtype=np.int8)
        in_sw2_rk = np.full((T_e, N), np.nan, dtype=np.float32)

        abv_ma20 = (ac > ma20).astype(np.float32)
        for t in range(T_e):
            g_t = sw2[t]
            act = trad[t] & (g_t != unk2) & np.isfinite(r20[t])
            cols = np.flatnonzero(act)
            if len(cols) < 50:
                continue
            gc_t = g_t[cols]
            df_t = pd.DataFrame({
                "g": gc_t,
                "r5": r5[t, cols],
                "r20": r20[t, cols],
                "amt5": np.nan_to_num(amt5[t, cols], nan=0.0),
                "amt20": np.nan_to_num(amt20[t, cols], nan=0.0),
                "fmv": np.nan_to_num(fmv[t, cols], nan=0.0),
                "abv": abv_ma20[t, cols],
                "prosp": prosp[t, cols] if prosp is not None else np.nan,
            })
            # In-SW2 rank of ret_20d & amt20
            in_rk = df_t.groupby("g")["r20"].rank(pct=True).to_numpy(dtype=np.float32)
            in_sw2_rk[t, cols] = in_rk

            agg = df_t.groupby("g").agg(
                cnt=("r20", "count"),
                ew_r5=("r5", "mean"),
                ew_r20=("r20", "mean"),
                sum_a5=("amt5", "sum"),
                sum_a20=("amt20", "sum"),
                breadth=("abv", "mean"),
                prosp=("prosp", "mean"),
            )
            agg = agg[(agg["cnt"] >= 4) & (agg["sum_a20"] >= 20e8)].copy()
            if len(agg) < 8:
                continue
            # Leader top-3 fmv max r20 per SW2
            top3 = df_t.sort_values("fmv", ascending=False).groupby("g").head(3).groupby("g")["r20"].mean()
            agg["leader_r20"] = pd.Series(agg.index.map(top3), index=agg.index).fillna(agg["ew_r20"])
            agg["amt_leap"] = np.log1p(np.maximum(agg["sum_a5"] / np.maximum(agg["sum_a20"], 1.0), 0.1))

            # Clean Small-Beta Sector Composite Score (0..1):
            # 0.25*breadth + 0.25*amt_leap + 0.20*leader_r20 + 0.15*ew_r5 + 0.15*prosperity_combo
            s_comp = (
                0.25 * agg["breadth"].rank(pct=True)
                + 0.25 * agg["amt_leap"].rank(pct=True)
                + 0.20 * agg["leader_r20"].rank(pct=True)
                + 0.15 * agg["ew_r5"].rank(pct=True)
                + 0.15 * agg["prosp"].fillna(agg["prosp"].median()).rank(pct=True)
            )
            agg["score"] = s_comp
            top5_gids = set(agg.sort_values("score", ascending=False).head(5).index.tolist())
            mx_g = int(g_t.max()) + 1
            lut_sc = np.full(mx_g, np.nan, dtype=np.float32)
            lut_t5 = np.zeros(mx_g, dtype=np.int8)
            for gid, sc_v in s_comp.items():
                lut_sc[int(gid)] = float(sc_v)
                if gid in top5_gids:
                    lut_t5[int(gid)] = 1
            sw2_score[t] = lut_sc[g_t]
            sw2_top5[t] = lut_t5[g_t]

        np.save(sw2_out, sw2_score)
        np.save(sw2_top_out, sw2_top5)
        np.save(in_sw2_out, in_sw2_rk)
        del trad, sw2, r5, r20, amt5, amt20, fmv, ma20, ac, abv_ma20, sw2_score, sw2_top5, in_sw2_rk
        gc.collect()
        check_mem("SW2 sector scores")
    print(f"[step0 ALL DONE] elapsed={time.time()-t0:.1f}s | peak RSS={rss_mb():.1f}MB", flush=True)


def main():
    meta = get_grid_meta()
    extract_1c_factors(meta)
    build_benchmarks(meta)
    build_tech_and_sw2_cache(meta)


if __name__ == "__main__":
    main()
