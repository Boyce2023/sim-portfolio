import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd059_xueqiu_l51_audit_20261211"
sys.path.insert(0, str(ROOT / "sim-portfolio/l51_factor_lab"))
sys.path.insert(0, str(OUT))

import l51_lab_core as lc
import l50_referee as ref
from xq_data_loader import load_xueqiu_pit_tables, map_posts_to_trade_day


def bkt(x):
    return np.where(x == 0, "0帖", np.where(x <= 2, "1至2帖", "3帖+"))


def show_table(df_sub, col, cols_ret, title):
    print(f"\n=== {title} (N={len(df_sub)}) ===")
    if len(df_sub) == 0:
        return
    t = df_sub.copy()
    t["bkt"] = bkt(t[col].to_numpy())
    for k in ["0帖", "1至2帖", "3帖+"]:
        g = t[t["bkt"] == k]
        if len(g) == 0:
            continue
        row = [f"{k:5s} n={len(g):5d}"]
        for c in cols_ret:
            v = g[c].dropna()
            if len(v):
                if c.startswith("wr_") or c.endswith("_rate"):
                    row.append(f"{c}={v.mean()*100:5.1f}%")
                else:
                    row.append(f"{c}={v.mean()*100:+6.2f}%(m={v.median()*100:+5.2f}%)")
        print(" | ".join(row))


def main():
    panel_p = lc.L50_DIR / "l50_master_panel_2021_2026.parquet"
    df = pd.read_parquet(panel_p)
    px = ref._get_px(lc.FULL_END)
    td = np.asarray(px["dates"], dtype=str)
    d2i = {str(d): i for i, d in enumerate(td)}
    c_buy, c_sell = lc.calc_fee_rates(80.0)

    b = lc.build_l51_base(df, px, lc.FULL_END)
    df["sc_l51"] = b["sc_l51"]
    df["sc_pre"] = b["sc_pre_npol"]
    df["br_l51"] = b["br"]
    df["tr_l51"] = b["tr"]
    df["hd_l51"] = b["hd"]
    df["tie_l51"] = b["tie"]
    df["veto_l51"] = b["veto"]
    df["c6"] = df["code6"].astype(str).str.zfill(6)
    df["dt"] = df["date"].astype(str)

    # Load Xueqiu historical + live
    xqd = load_xueqiu_pit_tables()
    xq_all = pd.concat([xqd["xq1"][["post_id", "c6", "dt", "hhmm", "reply_count", "retweet_count", "fav_count"]],
                        xqd["xq2"][["post_id", "c6", "dt", "hhmm", "reply_count", "retweet_count", "fav_count"]]],
                       ignore_index=True).drop_duplicates(subset=["post_id"])
    pm = map_posts_to_trade_day(xq_all, td)
    day_cnt = pm.groupby(["c6", "sig_dt"]).agg(
        xq_1d=("in_pre15", "count"),
        xq_pre15=("in_pre15", "sum"),
        xq_ov=("in_overnight", "sum"),
    ).reset_index()
    cnt_map = {(r.c6, r.sig_dt): (int(r.xq_1d), int(r.xq_pre15), int(r.xq_ov)) for r in day_cnt.itertuples(index=False)}

    # Pre-compute 3d/7d rolling map for fast lookup
    def get_xq_win(c6, ti_end, win_days=1):
        tot = 0
        for k in range(max(0, ti_end - win_days + 1), ti_end + 1):
            v = cnt_map.get((c6, td[k]))
            if v:
                tot += v[0]
        return tot

    # 1. Extract EXACT L5.1 passed pool & Rank #1 trades (<= 2026-12-02, excl 924)
    cand = pd.read_parquet(OUT / "l51_cand_with_xq1.parquet")
    # Add 3d and 7d xq counts
    cand["xq_3d"] = [get_xq_win(c, int(t), 3) for c, t in zip(cand["c6"], cand["sig_ti"])]
    cand["xq_7d"] = [get_xq_win(c, int(t), 7) for c, t in zip(cand["c6"], cand["sig_ti"])]

    print("=" * 72)
    print("PART 2A: L5.1 PRE-GATE CANDIDATES (sc_l48>=85, <=2026-11-10)")
    print("=" * 72)
    c85 = cand[(cand["sc_l48"] >= 85.0) & cand["in_crawled"]].copy()
    show_table(c85, "xq_1d", ["t1_open_ret", "t1_o2c_ret", "fwd_open_5d_gross", "fwd_open_15d_gross"], "ALL L5.1 cand (sc>=85, naive)")
    show_table(c85[c85["past_posts_before_S"] >= 1], "xq_1d", ["t1_open_ret", "t1_o2c_ret", "fwd_open_5d_gross", "fwd_open_15d_gross"], "ZERO-EVICTION L5.1 cand (past_posts>=1)")
    show_table(c85[(c85["past_posts_before_S"] >= 1) & (c85["is_zt"] == 1)], "xq_1d", ["t1_open_ret", "t1_o2c_ret", "fwd_open_15d_gross"], "ZERO-EVICTION cand: ZT==1")
    show_table(c85[(c85["past_posts_before_S"] >= 1) & (c85["is_zt"] == 0)], "xq_1d", ["t1_open_ret", "t1_o2c_ret", "fwd_open_15d_gross"], "ZERO-EVICTION cand: ZT==0")
    for br in ["POL", "US", "SG", "PB"]:
        show_table(c85[(c85["past_posts_before_S"] >= 1) & (c85["br_l51"] == br)], "xq_1d", ["t1_open_ret", "fwd_open_15d_gross"], f"ZERO-EVICTION cand branch={br}")

    # 2. Extract ALL EXACT L5.1 passed trades via ref._pick_and_sort_pool (100% parity with nDays=255!)
    i1_full = len(td) - 1
    top1_by_ent, pool_by_ent, sig_ti_v, _, _, hd_v, jj_v = ref._pick_and_sort_pool(
        df, b["sc_l51"], b["hd"], None, None, -2.0, 4.5, 95.0, b["tr"], b["tie"], b["veto"], i1_full,
    )
    recs_idx = []
    for et in sorted(pool_by_ent):
        if lc.CUTOFF_924_LO <= str(td[et]) <= lc.CUTOFF_924_HI:
            continue
        for rk_i, row_idx in enumerate(pool_by_ent[et], 1):
            recs_idx.append((int(row_idx), int(et), int(rk_i)))
    p_df = df.iloc[[x[0] for x in recs_idx]].copy()
    p_df["ent_t"] = [x[1] for x in recs_idx]
    p_df["rk"] = [x[2] for x in recs_idx]

    recs = []
    hold_day_recs = []
    exit_day_recs = []
    crawled = xqd["crawled_syms"]
    g_sym = xqd["g_sym"]
    sym_min_map = g_sym["sym_min_dt"].to_dict()
    sym_cap_map = g_sym["any_capped"].to_dict()

    for r in p_df.itertuples(index=False):
        sig_ti = int(r.sig_ti)
        ent_t = int(r.ent_t)
        jj = int(r.j)
        if ent_t >= i1_full or not (px["ht"][ent_t, jj] and px["buyable_open"][ent_t, jj]):
            continue
        px_in = float(px["ao"][ent_t, jj])
        if not np.isfinite(px_in) or px_in <= 0:
            continue
        ex_t, d_rets, net_r = ref._trace_trade_px(px, jj, ent_t, i1_full, int(r.hd_l51), px_in, c_buy, c_sell)
        c6 = r.c6
        sig_dt = td[sig_ti]
        ent_dt = td[ent_t]
        ex_dt = td[ex_t]
        xq_pre = get_xq_win(c6, sig_ti, 1)
        xq_pre3 = get_xq_win(c6, sig_ti, 3)
        xq_pre7 = get_xq_win(c6, sig_ti, 7)
        xq_t0 = get_xq_win(c6, ent_t, 1)
        xq_t0_pre15 = cnt_map.get((c6, ent_dt), (0, 0, 0))[1]
        xq_t0_ov = cnt_map.get((c6, ent_dt), (0, 0, 0))[2]
        # Prices on T0 and T1
        c_sig = float(px["ac_ff"][sig_ti, jj])
        c_t0 = float(px["ac_ff"][ent_t, jj])
        t0_open_gap = px_in / c_sig - 1.0 if c_sig > 0 else np.nan
        t0_o2c = c_t0 / px_in - 1.0 if px_in > 0 else np.nan
        t0_zt = int(bool(px["is_zt"][ent_t, jj]))
        t1 = ent_t + 1
        if t1 <= i1_full and px["ht"][t1, jj]:
            o_t1 = float(px["ao"][t1, jj])
            c_t1 = float(px["ac_ff"][t1, jj])
            t1_open = o_t1 / c_t0 - 1.0 if c_t0 > 0 else np.nan
            t1_o2c = c_t1 / o_t1 - 1.0 if o_t1 > 0 else np.nan
            t1_c2c = c_t1 / c_t0 - 1.0 if c_t0 > 0 else np.nan
            ex_px = float(px["ao"][ex_t, jj]) if ex_t < i1_full else float(px["ac_ff"][ex_t, jj])
            rem_from_t1o = (ex_px * (1.0 - c_sell)) / (o_t1 * (1.0 - c_sell)) - 1.0 if (ex_t > t1 and o_t1 > 0) else 0.0
        else:
            t1_open = t1_o2c = t1_c2c = rem_from_t1o = np.nan
        in_cov = (sig_dt <= "2026-11-10") and (c6 in crawled)
        uncens = in_cov and (sym_min_map.get(c6, "9999-99-99") < sig_dt)
        recs.append({
            "sig_dt": sig_dt, "ent_dt": ent_dt, "ex_dt": ex_dt, "c6": c6, "name": r.name,
            "br": r.br_l51, "rk": int(r.rk), "yr": sig_dt[:4], "sc_l51": float(r.sc_l51),
            "in_cov": in_cov, "uncens": uncens, "any_cap": int(sym_cap_map.get(c6, 0)),
            "xq_pre": xq_pre, "xq_pre3": xq_pre3, "xq_pre7": xq_pre7,
            "xq_t0": xq_t0, "xq_t0_pre15": xq_t0_pre15, "xq_t0_ov": xq_t0_ov,
            "t0_open_gap": t0_open_gap, "t0_o2c": t0_o2c, "t0_zt": t0_zt,
            "t1_open": t1_open, "t1_o2c": t1_o2c, "t1_c2c": t1_c2c,
            "rem_from_t1o": rem_from_t1o, "net_r": net_r, "win": int(net_r > 0),
            "hold_days": ex_t - ent_t, "zsxq_cnt30": float(r.zsxq_cnt30),
        })
        # Holding-day records (for ALL passed Rank #1 trades, each day d in [ent_t .. ex_t - 2] where not exiting tomorrow)
        if int(r.rk) == 1 and in_cov:
            ex_px_f = float(px["ao"][ex_t, jj]) if ex_t < i1_full else float(px["ac_ff"][ex_t, jj])
            for d in range(ent_t, ex_t - 1):
                if td[d] > "2026-11-10":
                    break
                xq_d = get_xq_win(c6, d, 1)
                c_d = float(px["ac_ff"][d, jj])
                o_d1 = float(px["ao"][d + 1, jj])
                c_d1 = float(px["ac_ff"][d + 1, jj])
                if c_d > 0 and o_d1 > 0 and px["ht"][d + 1, jj]:
                    hold_day_recs.append({
                        "sig_dt": sig_dt, "hold_dt": td[d], "age": d - ent_t + 1, "c6": c6, "br": r.br_l51,
                        "uncens": sym_min_map.get(c6, "9999-99-99") < td[d],
                        "d_zt": int(bool(px["is_zt"][d, jj])),
                        "xq_d": xq_d, "next_open": o_d1 / c_d - 1.0, "next_o2c": c_d1 / o_d1 - 1.0,
                        "next_c2c": c_d1 / c_d - 1.0,
                        "rem_ret": ex_px_f / o_d1 - 1.0 if ex_t > d + 1 else 0.0,
                        "early_sell_delta": (o_d1 * (1.0 - c_sell) / (px_in * (1.0 + c_buy)) - 1.0) - net_r,
                    })
            # Exit-signal day: ex_t - 1 (that evening L5.1 decided to sell at ex_t open!)
            d_exsig = ex_t - 1
            if d_exsig >= ent_t and td[d_exsig] <= "2026-11-10" and ex_t <= i1_full and px["ht"][ex_t, jj]:
                c_es = float(px["ac_ff"][d_exsig, jj])
                o_ex = float(px["ao"][ex_t, jj])
                c_ex = float(px["ac_ff"][ex_t, jj])
                if c_es > 0 and o_ex > 0:
                    exit_day_recs.append({
                        "sig_dt": sig_dt, "exsig_dt": td[d_exsig], "c6": c6, "br": r.br_l51,
                        "uncens": sym_min_map.get(c6, "9999-99-99") < td[d_exsig],
                        "xq_exsig": get_xq_win(c6, d_exsig, 1),
                        "xq_exsig_ov": cnt_map.get((c6, td[d_exsig]), (0, 0, 0))[2],
                        "next_open": o_ex / c_es - 1.0, "next_o2c": c_ex / o_ex - 1.0, "next_c2c": c_ex / c_es - 1.0,
                        "open_gt0_rate": int(o_ex > c_es),
                    })

    tr_df = pd.DataFrame(recs)
    hd_df = pd.DataFrame(hold_day_recs)
    ex_df = pd.DataFrame(exit_day_recs)
    tr_df.to_parquet(OUT / "l51_exact_trades_with_xq.parquet", index=False)
    hd_df.to_parquet(OUT / "l51_hold_days_with_xq.parquet", index=False)
    ex_df.to_parquet(OUT / "l51_exit_days_with_xq.parquet", index=False)

    print("\n" + "=" * 72)
    print(f"PART 2B: L5.1 EXACT PASSED TRADES (Total={len(tr_df)}, Rank#1={(tr_df['rk']==1).sum()})")
    print("=" * 72)
    rk1 = tr_df[(tr_df["rk"] == 1) & tr_df["in_cov"]]
    all_c = tr_df[tr_df["in_cov"]]
    print(f"Rank#1 in <=2026-11-10 & crawled: {len(rk1)} / {(tr_df['rk']==1).sum()} | uncens(past>=1): {rk1['uncens'].sum()}")
    print("Rank#1 coverage by year (n, xq_pre>0, xq_t0>0, uncens):")
    print(rk1.groupby("yr").agg(n=("c6","count"), pre_pos=("xq_pre", lambda s: (s>0).sum()), t0_pos=("xq_t0", lambda s: (s>0).sum()), uncens=("uncens","sum")))

    show_table(rk1, "xq_pre", ["t0_open_gap", "t0_o2c", "net_r", "wr_win"] if False else ["t0_open_gap", "t0_o2c", "net_r"], "L5.1 Rank#1 PRE-BUY xq_pre (naive <=2026-11-10)")
    show_table(rk1[rk1["uncens"]], "xq_pre", ["t0_open_gap", "t0_o2c", "net_r"], "L5.1 Rank#1 PRE-BUY xq_pre (ZERO-EVICTION uncens)")
    show_table(all_c, "xq_pre", ["t0_open_gap", "t0_o2c", "net_r"], "L5.1 ALL-PASSED PRE-BUY xq_pre (naive)")
    show_table(all_c[all_c["uncens"]], "xq_pre", ["t0_open_gap", "t0_o2c", "net_r"], "L5.1 ALL-PASSED PRE-BUY xq_pre (ZERO-EVICTION)")
    show_table(all_c[all_c["uncens"]], "xq_pre3", ["t0_open_gap", "net_r"], "L5.1 ALL-PASSED PRE-BUY xq_pre3 (3d, ZERO-EVICTION)")

    print("\n" + "=" * 72)
    print("PART 2C: HOLDING PERIOD (T0 & IN-HOLD & EXIT-DAY)")
    print("=" * 72)
    show_table(rk1, "xq_t0", ["t1_open", "t1_o2c", "t1_c2c", "rem_from_t1o", "net_r"], "H1. Rank#1 BUY-DAY T0 xq_t0 (naive)")
    show_table(rk1[rk1["uncens"]], "xq_t0", ["t1_open", "t1_o2c", "t1_c2c", "rem_from_t1o", "net_r"], "H1. Rank#1 BUY-DAY T0 xq_t0 (ZERO-EVICTION)")
    show_table(all_c[all_c["uncens"] & (all_c["t0_zt"] == 1)], "xq_t0", ["t1_open", "t1_o2c", "rem_from_t1o", "net_r"], "H1b. ALL-PASSED T0=ZT xq_t0 (ZERO-EVICTION)")
    show_table(all_c[all_c["uncens"] & (all_c["t0_zt"] == 0)], "xq_t0", ["t1_open", "t1_o2c", "rem_from_t1o", "net_r"], "H1c. ALL-PASSED T0!=ZT xq_t0 (ZERO-EVICTION)")

    show_table(hd_df, "xq_d", ["next_open", "next_o2c", "next_c2c", "rem_ret", "early_sell_delta"], "H2. ALL HOLD-DAYS xq_d (naive)")
    show_table(hd_df[hd_df["uncens"]], "xq_d", ["next_open", "next_o2c", "next_c2c", "rem_ret", "early_sell_delta"], "H2. ALL HOLD-DAYS xq_d (ZERO-EVICTION)")

    show_table(ex_df, "xq_exsig", ["next_open", "open_gt0_rate", "next_o2c", "next_c2c"], "H3. L5.1 EXIT-SIGNAL DAY xq_exsig (naive)")
    show_table(ex_df[ex_df["uncens"]], "xq_exsig", ["next_open", "open_gt0_rate", "next_o2c", "next_c2c"], "H3. L5.1 EXIT-SIGNAL DAY xq_exsig (ZERO-EVICTION)")


if __name__ == "__main__":
    main()
