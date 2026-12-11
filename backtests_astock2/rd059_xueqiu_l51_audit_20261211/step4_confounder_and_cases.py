import os, sys
assert "yfinance" not in sys.modules, "D12 VIOLATION"
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT = ROOT / "sim-portfolio/backtests_astock2/rd059_xueqiu_l51_audit_20261211"
sys.path.insert(0, str(OUT))
from xq_data_loader import load_xueqiu_pit_tables


def main():
    cand = pd.read_parquet(OUT / "l51_cand_with_xq1.parquet")
    tr = pd.read_parquet(OUT / "l51_exact_trades_with_xq.parquet")
    hd = pd.read_parquet(OUT / "l51_hold_days_with_xq.parquet")
    ex = pd.read_parquet(OUT / "l51_exit_days_with_xq.parquet")

    # 1. Confounder-controlled double-sort on ZERO-EVICTION L5.1 candidates (sc_l48 >= 85)
    c = cand[(cand["sc_l48"] >= 85.0) & (cand["past_posts_before_S"] >= 1)].copy()
    print(f"=== CONFOUNDER DOUBLE-SORT on ZERO-EVICTION L5.1 cand (sc>=85, N={len(c)}) ===")
    # Control by ret20 bucket: Low (<15%), Mid (15-35%), High (>35%)
    for lbl, m in [
        ("低涨幅 ret20<15%", c["ret20"] < 0.15),
        ("中涨幅 ret20 15-35%", (c["ret20"] >= 0.15) & (c["ret20"] <= 0.35)),
        ("高涨幅 ret20>35%", c["ret20"] > 0.35),
    ]:
        print(f"\n  [{lbl}]")
        for bl, bm in [("0帖", c["xq_1d"] == 0), ("1至2帖", (c["xq_1d"] >= 1) & (c["xq_1d"] <= 2)), ("3帖+", c["xq_1d"] >= 3)]:
            g = c[m & bm]
            if len(g):
                print(f"    {bl:5s} n={len(g):4d} | ret20={g['ret20'].mean()*100:+5.1f}% | fmv={g['float_mv_yi'].median():5.0f}亿 | t1_open={g['t1_open_ret'].mean()*100:+5.2f}% | t1_o2c={g['t1_o2c_ret'].mean()*100:+5.2f}% | fwd5d={g['fwd_open_5d_gross'].mean()*100:+5.2f}% | fwd15d={g['fwd_open_15d_gross'].mean()*100:+6.2f}%")

    # Control by float_mv_yi: Small (<100亿), Mid (100-300亿), Large (>300亿)
    print("\n  [By Market Cap float_mv_yi]")
    for lbl, m in [
        ("中小盘 <100亿", c["float_mv_yi"] < 100.0),
        ("中大盘 100-300亿", (c["float_mv_yi"] >= 100.0) & (c["float_mv_yi"] <= 300.0)),
        ("大盘 >300亿", c["float_mv_yi"] > 300.0),
    ]:
        print(f"  [{lbl}]")
        for bl, bm in [("0帖", c["xq_1d"] == 0), ("1至2帖", (c["xq_1d"] >= 1) & (c["xq_1d"] <= 2)), ("3帖+", c["xq_1d"] >= 3)]:
            g = c[m & bm]
            if len(g):
                print(f"    {bl:5s} n={len(g):4d} | t1_open={g['t1_open_ret'].mean()*100:+5.2f}% | fwd5d={g['fwd_open_5d_gross'].mean()*100:+5.2f}% | fwd15d={g['fwd_open_15d_gross'].mean()*100:+6.2f}%")

    # Control by zt_cnt_20d & by Period (IS 21-23 / VAL 24-25 / OOS 26)!
    print("\n  [By zt_cnt_20d (Recent Limit-Up Confounder Check)]")
    for lbl, m in [
        ("近20日无涨停 zt20==0", c["zt_cnt_20d"] == 0),
        ("近20日1次涨停 zt20==1", c["zt_cnt_20d"] == 1),
        ("近20日>=2次涨停 zt20>=2", c["zt_cnt_20d"] >= 2),
    ]:
        print(f"  [{lbl}]")
        for bl, bm in [("0帖", c["xq_1d"] == 0), ("1至2帖", (c["xq_1d"] >= 1) & (c["xq_1d"] <= 2)), ("3帖+", c["xq_1d"] >= 3)]:
            g = c[m & bm]
            if len(g):
                print(f"    {bl:5s} n={len(g):4d} | ret20={g['ret20'].mean()*100:+5.1f}% | t1_open={g['t1_open_ret'].mean()*100:+5.2f}% | fwd5d={g['fwd_open_5d_gross'].mean()*100:+5.2f}% | fwd15d={g['fwd_open_15d_gross'].mean()*100:+6.2f}%")

    print("\n  [By Period: IS 21-23 / VAL 24-25 / OOS 26]")
    for lbl, m in [
        ("IS 21-23", c["yr"] <= "2023"),
        ("VAL 24-25", (c["yr"] >= "2024") & (c["yr"] <= "2025")),
        ("OOS 26 (<=11.10)", c["yr"] == "2026"),
    ]:
        print(f"  [{lbl}]")
        for bl, bm in [("0帖", c["xq_1d"] == 0), ("1至2帖", (c["xq_1d"] >= 1) & (c["xq_1d"] <= 2)), ("3帖+", c["xq_1d"] >= 3)]:
            g = c[m & bm]
            if len(g):
                print(f"    {bl:5s} n={len(g):4d} | t1_open={g['t1_open_ret'].mean()*100:+5.2f}% | fwd5d={g['fwd_open_5d_gross'].mean()*100:+5.2f}% | fwd15d={g['fwd_open_15d_gross'].mean()*100:+6.2f}%")

    # 2. Exact L5.1 Rank#1 cases with xq_pre >= 1 or xq_t0 >= 1!
    rk1 = tr[(tr["rk"] == 1) & tr["in_cov"]].copy()
    print(f"\n=== L5.1 Rank#1 EXACT CASES: xq_pre >= 1 (n={(rk1['xq_pre']>=1).sum()}) ===")
    cols = ["sig_dt", "c6", "name", "br", "uncens", "xq_pre", "xq_t0", "t0_open_gap", "t1_open", "net_r", "hold_days"]
    sub_pre = rk1[rk1["xq_pre"] >= 1][cols].sort_values(["xq_pre", "sig_dt"], ascending=[False, False])
    for r in sub_pre.head(25).itertuples(index=False):
        print(f"  {r.sig_dt} {r.c6} {r.name:6s} {r.br:3s} unc={int(r.uncens)} pre={r.xq_pre:2d} t0={r.xq_t0:2d} | gap={r.t0_open_gap*100:+5.2f}% t1o={r.t1_open*100:+5.2f}% net={r.net_r*100:+6.2f}% d={r.hold_days}")

    print(f"\n=== L5.1 Rank#1 EXACT CASES: xq_t0 >= 1 (n={(rk1['xq_t0']>=1).sum()}) ===")
    sub_t0 = rk1[rk1["xq_t0"] >= 1][cols].sort_values(["xq_t0", "sig_dt"], ascending=[False, False])
    for r in sub_t0.head(25).itertuples(index=False):
        print(f"  {r.sig_dt} {r.c6} {r.name:6s} {r.br:3s} unc={int(r.uncens)} pre={r.xq_pre:2d} t0={r.xq_t0:2d} | gap={r.t0_open_gap*100:+5.2f}% t1o={r.t1_open*100:+5.2f}% net={r.net_r*100:+6.2f}% d={r.hold_days}")

    # 3. Fixed-buy paired early-exit test on L5.1 holding days (if xq_d >= K -> sell next open vs hold to L5.1 exit)
    print("\n=== PAIRED EARLY-EXIT TEST ON L5.1 RANK#1 HOLD DAYS (by Period) ===")
    hd["yr"] = hd["sig_dt"].str.slice(0, 4)
    for unc_lbl, m_u in [("ALL crawled", np.ones(len(hd), dtype=bool)), ("ZERO-EVICTION", hd["uncens"].to_numpy(bool))]:
        for k in [1, 2, 3]:
            sub_k = hd[m_u & (hd["xq_d"] >= k)].sort_values(["sig_dt", "c6", "age"]).drop_duplicates(subset=["sig_dt", "c6"])
            if len(sub_k) == 0:
                continue
            print(f"  [{unc_lbl}] Trigger xq_d>={k}: n_trades={len(sub_k)} | mean_early_sell_delta={sub_k['early_sell_delta'].mean()*100:+6.2f}% (med={sub_k['early_sell_delta'].median()*100:+5.2f}%) | rem_ret_given_up={sub_k['rem_ret'].mean()*100:+6.2f}% | better_to_sell_pct={(sub_k['early_sell_delta']>0).mean()*100:5.1f}%")
            for pl, pm in [("IS 21-23", sub_k["yr"] <= "2023"), ("VAL 24-25", (sub_k["yr"] >= "2024") & (sub_k["yr"] <= "2025")), ("OOS26", sub_k["yr"] == "2026")]:
                g = sub_k[pm]
                if len(g):
                    print(f"      {pl:9s} n={len(g):3d} | delta={g['early_sell_delta'].mean()*100:+6.2f}% | rem_ret={g['rem_ret'].mean()*100:+6.2f}% | sell_win={(g['early_sell_delta']>0).mean()*100:5.1f}%")

    # 4. Also check LIVE daily-crawled xq2 (2026-11-15..2026-12-02) on ALL panel rows!
    tr_live = tr[(tr["sig_dt"] >= "2026-11-15") & (tr["rk"] == 1)]
    print(f"\n=== LIVE XUEQIU WINDOW (2026-11-15..2026-12-02) L5.1 Rank#1 n={len(tr_live)} ===")
    if len(tr_live):
        for r in tr_live[cols].itertuples(index=False):
            print(f"  {r.sig_dt} {r.c6} {r.name:6s} {r.br:3s} pre={r.xq_pre:2d} t0={r.xq_t0:2d} | gap={r.t0_open_gap*100:+5.2f}% t1o={r.t1_open*100:+5.2f}% net={r.net_r*100:+6.2f}%")


if __name__ == "__main__":
    main()
