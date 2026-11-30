#!/usr/bin/env python3
"""
Step 1: Pure IS (2016-2023) Dual-Species Factor Audit, Sub-Pool Convexity,
Regime Split (ChiNext bull vs CSI300-only ballast), and Pairwise Orthogonality.
"""
from __future__ import annotations

import gc
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BASE_DIR = Path(__file__).resolve().parent
S3_DIR = BASE_DIR.parent
REFINERY_DIR = S3_DIR.parent

PANEL_PATH = S3_DIR / "w1_s3_base_and_gatekeeper" / "s3_base_panel_2016_2026_pit.parquet"
W2A_DIR = S3_DIR / "w2a_600_fundamental_chip_factors" / "_cache" / "w2a_top60_factors"
W2B_DIR = S3_DIR / "w2b_600_global_heat_macro_factors" / "_cache" / "w2b_top60_factors"
NL_DIR = REFINERY_DIR / "nonlinear_u_shape_mine" / "nonlinear_bell_factors_pit"


def get_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(r) / (1024.0 * 1024.0)


def main() -> None:
    t0 = time.perf_counter()
    print("=== Step 1: IS-Only (<=2023-12-31) Dual-Species Discovery ===")

    # 1. Load IS dates and codes from cache metadata
    with open(W2A_DIR / "_meta.json", "r") as f:
        m2a = json.load(f)
    with open(W2B_DIR / "_meta.json", "r") as f:
        m2b = json.load(f)
    dates_ev_nl = np.load(NL_DIR / "dates_ev.npy")
    codes_nl = np.load(NL_DIR / "codes.npy").astype(str)
    dates_ev = np.array(m2a.get("dates_ev", dates_ev_nl))
    codes = np.array(m2a.get("codes", codes_nl)).astype(str)
    assert len(dates_ev) == len(m2b.get("dates_ev", dates_ev)) == len(dates_ev_nl)
    assert len(codes) == len(m2b.get("codes", codes)) == len(codes_nl)
    dates_str = np.array([str(x)[:10] for x in dates_ev])
    is_mask_d = dates_str <= "2023-12-31"
    is_d_idx = np.where(is_mask_d)[0]
    # Sample every 5th trading day strictly inside IS (and ensure t+60 <= max IS idx)
    max_is_idx = int(is_d_idx[-1])
    wk_idx = np.array([d for d in is_d_idx if (d % 5 == 0) and (d + 60 <= max_is_idx)], dtype=np.int32)
    wk_dates = set(dates_str[wk_idx].tolist())
    print(f"IS dates: {dates_str[0]}..{dates_str[max_is_idx]} ({len(is_d_idx)} days), weekly eval dates: {len(wk_idx)}")

    # 2. Load minimal panel strictly <= 2023-12-31
    need_cols = [
        "date", "code6", "is_s3_trend_pool", "has_trade", "unbuyable_open",
        "is_tmt", "adj_open", "adj_close", "amt20_yi", "float_mv_yi",
        "top50_pm_cnt", "is_fresh_face_pit", "vol_60d",
        "dmp_chinext_ab20", "dmp_chinext_ab60", "dmp_csi300_ab60",
    ]
    tbl = pq.read_table(
        PANEL_PATH,
        columns=need_cols,
        filters=[("date", "<=", "2023-12-31")],
    )
    df = tbl.to_pandas()
    del tbl
    gc.collect()

    df["date_str"] = df["date"].astype(str).str.slice(0, 10)
    date_to_di = {s: i for i, s in enumerate(dates_str)}
    code_to_ci = {c: i for i, c in enumerate(codes)}
    df["di"] = df["date_str"].map(date_to_di).astype(np.int32)
    df["ci"] = df["code6"].astype(str).map(code_to_ci).astype(np.int32)

    # Build dense [T_is, N] price arrays strictly <= 2023-12-31 for forward 60d return (t+1 open -> t+60 close)
    T_is = max_is_idx + 1
    N = len(codes)
    px_open = np.full((T_is, N), np.nan, dtype=np.float32)
    px_close = np.full((T_is, N), np.nan, dtype=np.float32)
    px_buy = np.zeros((T_is, N), dtype=np.bool_)

    valid_row = (df["di"] >= 0) & (df["di"] < T_is) & (df["ci"] >= 0)
    vdf = df.loc[valid_row]
    di_v = vdf["di"].to_numpy(np.int32)
    ci_v = vdf["ci"].to_numpy(np.int32)
    px_open[di_v, ci_v] = vdf["adj_open"].to_numpy(np.float32)
    px_close[di_v, ci_v] = vdf["adj_close"].to_numpy(np.float32)
    px_buy[di_v, ci_v] = ((vdf["has_trade"].to_numpy() == 1) & (vdf["unbuyable_open"].to_numpy() == 0))
    del vdf, di_v, ci_v
    gc.collect()

    # Keep weekly S3 trend pool rows with buyable T+1 open and valid T+60 close
    wk_df = df.loc[df["date_str"].isin(wk_dates) & (df["is_s3_trend_pool"] == 1) & (df["has_trade"] == 1)].copy()
    del df
    gc.collect()

    w_di = wk_df["di"].to_numpy(np.int32)
    w_ci = wk_df["ci"].to_numpy(np.int32)
    t1_buy = px_buy[w_di + 1, w_ci]
    t1_op = px_open[w_di + 1, w_ci]
    t60_cl = px_close[w_di + 60, w_ci]
    fwd60 = (t60_cl / np.maximum(t1_op, 1e-6) - 1.0) * 100.0
    valid_fwd = t1_buy & np.isfinite(t1_op) & (t1_op > 0) & np.isfinite(t60_cl) & np.isfinite(fwd60)

    wk_df = wk_df.loc[valid_fwd].copy()
    wk_df["fwd60"] = fwd60[valid_fwd].astype(np.float32)
    del px_open, px_close, px_buy
    gc.collect()

    # Compute universe excess return per date
    wk_df["univ_mean60"] = wk_df.groupby("di")["fwd60"].transform("mean")
    wk_df["ex60"] = wk_df["fwd60"] - wk_df["univ_mean60"]

    chx_bull = (wk_df["dmp_chinext_ab20"] == 1) & (wk_df["dmp_chinext_ab60"] == 1)
    csi_bull = (wk_df["dmp_csi300_ab60"] == 1)
    csi_only = csi_bull & (~chx_bull)

    amt = wk_df["amt20_yi"].to_numpy(np.float32)
    fmv = wk_df["float_mv_yi"].to_numpy(np.float32)
    pm = wk_df["top50_pm_cnt"].fillna(0).to_numpy(np.float32)
    ff = wk_df["is_fresh_face_pit"].fillna(0).to_numpy(np.float32)

    # Sub-pools:
    # 1. ALL_CHX: S3 trend pool in ChiNext bull
    # 2. NF_MID: S3 trend pool in ChiNext bull with Growth/NewFace traits (amt20 < 15yi & fmv < 500yi & pm <= 5)
    # 3. NF_FF: is_fresh_face_pit == 1 & pm <= 5 in ChiNext bull
    # 4. BALLAST_CSI: S3 trend pool when CSI300 > MA60 (all)
    # 5. BALLAST_WEAKCHX: S3 trend pool when CSI300 > MA60 & ChiNext NOT bull
    # 6. BALLAST_LIQ: S3 trend pool when CSI300 > MA60 & fmv >= 150yi
    slices = {
        "CHX_ALL": chx_bull.to_numpy(),
        "CHX_NF_MID": chx_bull.to_numpy() & (amt < 15.0) & (fmv < 500.0) & (pm <= 5.0),
        "CHX_NF_LAT": chx_bull.to_numpy() & (pm >= 1.0) & (pm <= 5.0) & (amt < 15.0),
        "CSI_ALL": csi_bull.to_numpy(),
        "CSI_WEAKCHX": csi_only.to_numpy(),
        "CSI_LIQ150": csi_bull.to_numpy() & (fmv >= 150.0),
    }
    for k, m in slices.items():
        print(f"Slice {k:14s}: rows={int(m.sum()):6d}, days={wk_df.loc[m, 'di'].nunique():3d}, "
              f"avg_n={m.sum()/max(wk_df.loc[m,'di'].nunique(),1):.1f}, "
              f"mean_fwd60={wk_df.loc[m,'fwd60'].mean():.2f}%, hit40={(wk_df.loc[m,'fwd60']>=40.0).mean()*100:.1f}%")

    # 3. Collect all 150 factor paths
    factor_files: list[tuple[str, str, Path]] = []
    for p in sorted(W2A_DIR.glob("a*.npy")):
        factor_files.append(("W2A", p.stem, p))
    for p in sorted(W2B_DIR.glob("b*.npy")):
        factor_files.append(("W2B", p.stem, p))
    for p in sorted(NL_DIR.glob("nl*.npy")):
        factor_files.append(("NL", p.stem, p))
    print(f"Total cached factor files found: {len(factor_files)}")

    w_di = wk_df["di"].to_numpy(np.int32)
    w_ci = wk_df["ci"].to_numpy(np.int32)
    fwd_arr = wk_df["fwd60"].to_numpy(np.float64)
    tmt_arr = wk_df["is_tmt"].to_numpy(np.float64)

    def eval_slice(vals: np.ndarray, mask: np.ndarray) -> dict[str, float]:
        sub_m = mask & np.isfinite(vals)
        n_obs = int(sub_m.sum())
        if n_obs < 300:
            return {"n_d": 0, "ic": np.nan, "ex10": np.nan, "hit40": np.nan, "tmt10": np.nan}
        d_sub = w_di[sub_m]
        v_sub = vals[sub_m]
        y_sub = fwd_arr[sub_m]
        t_sub = tmt_arr[sub_m]
        # Group by date via sorted boundaries
        order = np.argsort(d_sub, kind="mergesort")
        d_s = d_sub[order]
        v_s = v_sub[order]
        y_s = y_sub[order]
        t_s = t_sub[order]
        cuts = np.flatnonzero(np.diff(d_s)) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [len(d_s)]))

        ics, ex10s, hits, tmts = [], [], [], []
        for s, e in zip(starts, ends):
            m = e - s
            if m < 20:
                continue
            vv = v_s[s:e]
            yy = y_s[s:e]
            tt = t_s[s:e]
            # Top 10% (min 3 max 20)
            k = max(3, int(np.ceil(0.10 * m)))
            top_idx = np.argpartition(vv, -k)[-k:]
            u_mean = float(np.mean(yy))
            ex10s.append(float(np.mean(yy[top_idx]) - u_mean))
            hits.append(float(np.mean(yy[top_idx] >= 40.0) * 100.0))
            tmts.append(float(np.mean(tt[top_idx]) * 100.0))
            # Spearman IC
            rk_v = pd.Series(vv).rank().to_numpy()
            rk_y = pd.Series(yy).rank().to_numpy()
            if np.std(rk_v) > 1e-9 and np.std(rk_y) > 1e-9:
                ics.append(float(np.corrcoef(rk_v, rk_y)[0, 1]))
        if not ics:
            return {"n_d": 0, "ic": np.nan, "ex10": np.nan, "hit40": np.nan, "tmt10": np.nan}
        return {
            "n_d": len(ex10s),
            "ic": float(np.mean(ics)),
            "ex10": float(np.mean(ex10s)),
            "hit40": float(np.mean(hits)),
            "tmt10": float(np.mean(tmts)),
        }

    rows_out = []
    # Keep normalized IS vectors on wk_df for correlation analysis of non-5y or strong factors
    norm_vecs: dict[str, np.ndarray] = {}
    for idx_f, (src, name, p) in enumerate(factor_files):
        arr = np.load(p, mmap_mode="r")
        vals = np.array(arr[w_di, w_ci], dtype=np.float32)
        del arr

        rec = {"src": src, "factor": name}
        for sl_name, sl_mask in slices.items():
            st = eval_slice(vals, sl_mask)
            rec[f"{sl_name}_nd"] = st["n_d"]
            rec[f"{sl_name}_ic"] = round(st["ic"], 4) if np.isfinite(st["ic"]) else np.nan
            rec[f"{sl_name}_ex10"] = round(st["ex10"], 2) if np.isfinite(st["ex10"]) else np.nan
            rec[f"{sl_name}_hit40"] = round(st["hit40"], 2) if np.isfinite(st["hit40"]) else np.nan
            rec[f"{sl_name}_tmt"] = round(st["tmt10"], 1) if np.isfinite(st["tmt10"]) else np.nan
        rows_out.append(rec)

        # Save cross-sectional rank vector per factor for orthogonality check
        # Simple fast percentile on wk_df by date
        s_tmp = pd.Series(vals, index=wk_df.index)
        rk = s_tmp.groupby(wk_df["di"]).rank(pct=True).to_numpy(np.float32)
        norm_vecs[name] = rk

        if (idx_f + 1) % 30 == 0:
            gc.collect()
            print(f"  Evaluated {idx_f+1}/{len(factor_files)} factors | RSS={get_rss_mb():.1f} MB")

    res_df = pd.DataFrame(rows_out)
    out_csv = BASE_DIR / "_step1_is_subpool_150.csv"
    res_df.to_csv(out_csv, index=False)

    # Print Top rankings by species!
    f10 = res_df[res_df["CHX_ALL_nd"] >= 150].copy()
    print("\n=== [SPECIES 1: GROWTH / NEWFACE (FULL_10Y, Top 25 by CHX_NF_MID_ex10)] ===")
    g1 = f10.sort_values("CHX_NF_MID_ex10", ascending=False).head(25)
    for _, r in g1.iterrows():
        print(f"{r['factor']:40s} | nd={r['CHX_NF_MID_nd']:3d} | NF_MID ex10={r['CHX_NF_MID_ex10']:+5.2f} hit40={r['CHX_NF_MID_hit40']:4.1f}% | "
              f"NF_LAT ex10={r['CHX_NF_LAT_ex10']:+5.2f} hit40={r['CHX_NF_LAT_hit40']:4.1f}% | CHX_ALL ex10={r['CHX_ALL_ex10']:+5.2f} | tmt={r['CHX_NF_MID_tmt']:4.1f}%")

    print("\n=== [SPECIES 1b: GROWTH / NEWFACE (ALL factors incl 5Y ALT, Top 20 by CHX_NF_MID_hit40)] ===")
    g2 = res_df[res_df["CHX_NF_MID_nd"] >= 50].sort_values("CHX_NF_MID_ex10", ascending=False).head(20)
    for _, r in g2.iterrows():
        print(f"{r['factor']:40s} | nd={r['CHX_NF_MID_nd']:3d} | NF_MID ex10={r['CHX_NF_MID_ex10']:+5.2f} hit40={r['CHX_NF_MID_hit40']:4.1f}% | "
              f"CHX_ALL ex10={r['CHX_ALL_ex10']:+5.2f} hit40={r['CHX_ALL_hit40']:4.1f}%")

    print("\n=== [SPECIES 2: BALLAST / WAVE2 / FCF (FULL_10Y, Top 25 by CSI_WEAKCHX_ex10)] ===")
    b1 = f10.sort_values("CSI_WEAKCHX_ex10", ascending=False).head(25)
    for _, r in b1.iterrows():
        print(f"{r['factor']:40s} | nd={r['CSI_WEAKCHX_nd']:3d} | WEAK_CHX ex10={r['CSI_WEAKCHX_ex10']:+5.2f} ic={r['CSI_WEAKCHX_ic']:+.3f} | "
              f"CSI_ALL ex10={r['CSI_ALL_ex10']:+5.2f} ic={r['CSI_ALL_ic']:+.3f} | LIQ150 ex10={r['CSI_LIQ150_ex10']:+5.2f} | tmt={r['CSI_ALL_tmt']:4.1f}%")

    # Pairwise correlation matrix across union of top Growth + top Ballast FULL_10Y candidates
    top_g = g1["factor"].head(16).tolist() + [f for f in ["a1_pre_anti_decel_health","a3_pm_anti_crowd_decay","a7_a1a3_pm_conv_x_ocf","a7_a1a6_gm_turn_x_peg1","a5_fresh_breakout_no_chase","b1_glb_33_corr60_us_cn","b1_glb_53_scis_sweet_5_20_corr","b6_s01_pm_cnt_3_5_sweet_bell","b5_m77_br_on_x_brk120"] if f in norm_vecs]
    top_b = b1["factor"].head(16).tolist() + [f for f in ["a4_low_vol_fcf_ev","a4_sfcf40_all_weather_ballast","a4_sfcf21_div_low_vol","a4_ebit_proxy_to_ev","a6_ev_gp_order_adj","a3_nw44_wave2_cont_soft","a3_nw24_pe_low_3y_clean","b5_m51_amt_bell_continuous_x_trend","b7_s70_nl10y_x_is_quad_bell"] if f in norm_vecs]
    cand_list = list(dict.fromkeys(top_g + top_b))
    mat = np.column_stack([norm_vecs[f] for f in cand_list])
    corr_df = pd.DataFrame(mat, columns=cand_list).corr(method="pearson")
    corr_df.to_csv(BASE_DIR / "_step1_is_corr_matrix.csv")

    print("\n=== High-corr pairs (|r| >= 0.65) among top candidates ===")
    for i in range(len(cand_list)):
        for j in range(i + 1, len(cand_list)):
            r = corr_df.iloc[i, j]
            if abs(r) >= 0.65:
                print(f"  {cand_list[i]:38s} <-> {cand_list[j]:38s}: r={r:+.3f}")

    print(f"\nSaved: {out_csv}")
    print(f"Elapsed: {time.perf_counter()-t0:.1f}s | Peak RSS: {get_rss_mb():.1f} MB")


if __name__ == "__main__":
    main()
