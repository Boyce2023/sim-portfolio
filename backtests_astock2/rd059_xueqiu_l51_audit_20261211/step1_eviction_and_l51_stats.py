import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
sys.path.insert(0, str(ROOT / "sim-portfolio/l51_factor_lab"))
sys.path.insert(0, str(ROOT / "sim-portfolio/backtests_astock2/rd059_xueqiu_l51_audit_20261211"))

import l51_lab_core as lc
import l50_referee as ref
from xq_data_loader import load_xueqiu_pit_tables, map_posts_to_trade_day


def bkt_label(x):
    return np.where(x == 0, "0帖", np.where(x <= 2, "1至2帖", "3帖+"))


def summarize_by_bkt(df_sub, col_cnt, ret_cols, title=""):
    print(f"\n--- {title} (N={len(df_sub)}) ---")
    if len(df_sub) == 0:
        return
    tmp = df_sub.copy()
    tmp["bkt"] = bkt_label(tmp[col_cnt].to_numpy())
    for b in ["0帖", "1至2帖", "3帖+"]:
        g = tmp[tmp["bkt"] == b]
        if len(g) == 0:
            continue
        parts = [f"{b:5s} n={len(g):6d}"]
        for rc in ret_cols:
            v = g[rc].dropna()
            if len(v):
                parts.append(f"{rc}={v.mean()*100:+6.2f}%(med={v.median()*100:+5.2f}%)")
        print(" | ".join(parts))


def main():
    panel_p = lc.L50_DIR / "l50_master_panel_2021_2026.parquet"
    df = pd.read_parquet(panel_p)
    px = ref._get_px(lc.FULL_END)
    td = np.asarray(px["dates"], dtype=str)
    print(f"Loaded panel={df.shape}, px dates={td[0]}..{td[-1]}")

    # Build exact L5.1 baseline
    b = lc.build_l51_base(df, px, lc.FULL_END)
    df["sc_l51"] = b["sc_l51"]
    df["br_l51"] = b["br"]
    df["tr_l51"] = b["tr"]
    df["hd_l51"] = b["hd"]
    df["c6"] = df["code6"].astype(str).str.zfill(6)
    df["dt"] = df["date"].astype(str)

    # Load Xueqiu tables
    xqd = load_xueqiu_pit_tables()
    xq1 = xqd["xq1"]
    g_sym = xqd["g_sym"]
    crawled_syms = xqd["crawled_syms"]

    # Map xq1 posts strictly to PIT signal date S (up to S+1 09:25)
    pm = map_posts_to_trade_day(xq1, td)
    day_cnt = pm.groupby(["c6", "sig_dt"]).agg(
        xq_1d=("in_pre15", "count"),
        xq_pre15=("in_pre15", "sum"),
        xq_ov=("in_overnight", "sum"),
        xq_int=("reply_count", "sum"),
    ).reset_index()

    # Also compute STRICTLY FUTURE posts (created_dt > S) per (c6, S) for eviction forensics!
    # For each symbol, sorted list of post dates
    sym_post_dts = xq1.groupby("c6")["dt"].apply(lambda s: np.sort(s.to_numpy(dtype=str))).to_dict()

    # Merge day_cnt into panel (only for dates <= 2026-11-10 for xq1 strict window!)
    df_xq = df[df["dt"] <= "2026-11-10"].merge(
        day_cnt, left_on=["c6", "dt"], right_on=["c6", "sig_dt"], how="left"
    )
    for col in ("xq_1d", "xq_pre15", "xq_ov", "xq_int"):
        df_xq[col] = df_xq[col].fillna(0).astype(np.int32)
    df_xq["in_crawled"] = df_xq["c6"].isin(crawled_syms)
    df_xq = df_xq.merge(g_sym.reset_index(), on="c6", how="left")
    df_xq["sym_tot"] = df_xq["sym_tot"].fillna(0).astype(np.int32)
    df_xq["any_capped"] = df_xq["any_capped"].fillna(0).astype(np.int8)
    df_xq["sym_min_dt"] = df_xq["sym_min_dt"].fillna("9999-99-99")

    # Compute exact future_posts_after_S (posts strictly after dt) & 3d lookback posts
    c6_arr = df_xq["c6"].to_numpy()
    dt_arr = df_xq["dt"].to_numpy()
    fut_posts = np.zeros(len(df_xq), dtype=np.int32)
    past_posts = np.zeros(len(df_xq), dtype=np.int32)
    for c6_val, idxs in pd.Series(np.arange(len(df_xq))).groupby(c6_arr):
        arr = sym_post_dts.get(c6_val)
        if arr is None:
            continue
        ii = idxs.to_numpy()
        dts = dt_arr[ii]
        hi = np.searchsorted(arr, dts, side="right")
        lo = np.searchsorted(arr, dts, side="left")
        fut_posts[ii] = len(arr) - hi
        past_posts[ii] = lo
    df_xq["fut_posts_after_S"] = fut_posts
    df_xq["past_posts_before_S"] = past_posts

    # Compute exact next-day open, next-day close-to-close, next-day open-to-close from px!
    ti = df_xq["sig_ti"].to_numpy(np.int32)
    jj = df_xq["j"].to_numpy(np.int32)
    n_td = len(td)
    t1 = np.minimum(ti + 1, n_td - 1)
    ok_t1 = (ti + 1 < n_td) & px["ht"][t1, jj] & px["ht"][ti, jj]
    c0 = px["ac_ff"][ti, jj]
    o1 = px["ao"][t1, jj]
    c1 = px["ac_ff"][t1, jj]
    df_xq["t1_open_ret"] = np.where(ok_t1 & (c0 > 0), o1 / c0 - 1.0, np.nan)
    df_xq["t1_o2c_ret"] = np.where(ok_t1 & (o1 > 0), c1 / o1 - 1.0, np.nan)
    df_xq["t1_c2c_ret"] = np.where(ok_t1 & (c0 > 0), c1 / c0 - 1.0, np.nan)
    df_xq["yr"] = df_xq["dt"].str.slice(0, 4)

    # === TEST 1: EVICTION BIAS FORENSIC ON ALL LIMIT-UP STOCKS (is_zt==1) ===
    zt = df_xq[(df_xq["is_zt"] == 1) & df_xq["in_crawled"]].copy()
    print("\n" + "=" * 72)
    print("PART 1: EVICTION-BIAS FORENSIC ON LIMIT-UP POOL (is_zt==1 & crawled)")
    print("=" * 72)
    # 1a. Naive full-period (what astock1 saw)
    summarize_by_bkt(zt, "xq_1d", ["t1_open_ret", "t1_o2c_ret", "t1_c2c_ret", "fwd_open_15d_gross"], "1a. NAIVE FULL 2021-2026.11 (all crawled ZT)")
    # 1b. CHECK FUTURE POSTS vs RETURN!
    print("\n1b. SMOKING GUN: Future posts strictly AFTER S vs Forward Return (ZT pool, 2021-2025):")
    zt_2125 = zt[zt["dt"] <= "2025-12-31"]
    for lo_f, hi_f, lbl in [(0, 0, "fut=0"), (1, 5, "fut=1..5"), (6, 15, "fut=6..15"), (16, 30, "fut=16..30"), (31, 999, "fut=31+")]:
        g = zt_2125[(zt_2125["fut_posts_after_S"] >= lo_f) & (zt_2125["fut_posts_after_S"] <= hi_f)]
        if len(g):
            print(f"  {lbl:10s} n={len(g):6d} | has_xq1d={(g['xq_1d']>0).mean()*100:5.2f}% | t1_open={g['t1_open_ret'].mean()*100:+5.2f}% | t1_c2c={g['t1_c2c_ret'].mean()*100:+5.2f}% | fwd15d={g['fwd_open_15d_gross'].mean()*100:+6.2f}%")

    # 1c. ZERO-EVICTION CONTROLS!
    # Control U1: Symbol NEVER capped (any_capped==0 and sym_tot > 0, or fut_posts < 15 & sym_min_dt < dt)
    zt_u1 = zt[(zt["any_capped"] == 0) & (zt["sym_tot"] > 0)]
    summarize_by_bkt(zt_u1, "xq_1d", ["t1_open_ret", "t1_o2c_ret", "t1_c2c_ret", "fwd_open_15d_gross"], "1c-U1. ZERO-EVICTION: Uncapped symbols (max_qt_n<18 & sym_tot>0)")

    # Control U2: Strictly inside captured window (past_posts_before_S >= 1 -> page 1 definitely reached before S!)
    zt_u2 = zt[zt["past_posts_before_S"] >= 1]
    summarize_by_bkt(zt_u2, "xq_1d", ["t1_open_ret", "t1_o2c_ret", "t1_c2c_ret", "fwd_open_15d_gross"], "1c-U2. ZERO-EVICTION: past_posts_before_S >= 1 (S NOT pushed off page 1)")

    # Control U3: Near-crawl-date window 2026-09-01..2026-11-10 & 2026-10-15..2026-11-10
    summarize_by_bkt(zt[zt["dt"] >= "2026-09-01"], "xq_1d", ["t1_open_ret", "t1_o2c_ret", "t1_c2c_ret", "fwd_open_15d_gross"], "1c-U3a. NEAR-CRAWL: 2026-09-01..2026-11-10")
    summarize_by_bkt(zt[zt["dt"] >= "2026-10-15"], "xq_1d", ["t1_open_ret", "t1_o2c_ret", "t1_c2c_ret", "fwd_open_15d_gross"], "1c-U3b. VERY-NEAR-CRAWL: 2026-10-15..2026-11-10")

    # Control U4: By year (2021-2023 vs 2024-2025 vs 2026) inside U2!
    for y_lbl, m_y in [("2021-2023", zt_u2["yr"] <= "2023"), ("2024-2025", (zt_u2["yr"] >= "2024") & (zt_u2["yr"] <= "2025")), ("2026", zt_u2["yr"] == "2026")]:
        summarize_by_bkt(zt_u2[m_y], "xq_1d", ["t1_open_ret", "t1_o2c_ret", "t1_c2c_ret", "fwd_open_15d_gross"], f"1c-U2 BY PERIOD: {y_lbl}")

    # Save enriched subset for Part 2 fast L5.1 analysis
    out_dir = ROOT / "sim-portfolio/backtests_astock2/rd059_xueqiu_l51_audit_20261211"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Keep rows with sc_l48 >= 80 or sc_l51 >= 90 for Part 2
    sub = df_xq[(df_xq["sc_l48"] >= 80.0) | (df_xq["sc_l51"] >= 90.0)].copy()
    sub.to_parquet(out_dir / "l51_cand_with_xq1.parquet", index=False)
    print(f"\nSaved {len(sub)} L5.1 candidate rows to l51_cand_with_xq1.parquet")


if __name__ == "__main__":
    main()
