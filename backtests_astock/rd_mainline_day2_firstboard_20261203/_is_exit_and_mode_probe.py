#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""IS-only deep probe: check exit trees & mainline interaction across 10cm & 20cm (2021-03..2023-12)."""
from __future__ import annotations
import sys, time, sqlite3
import numpy as np, pandas as pd, pyarrow.parquet as pq

sys.path.insert(0, "/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_parallel_mainline_paradigms_20261203")
import _parallel_engine as pe

DATA = pe.SIM / "data"

def main():
    t0 = time.time()
    ctx = pe.build_pit_context("2023-12-31")
    cal, d2i, c2j, T = ctx["cal"], ctx["d2i"], ctx["c2j"], ctx["T"]

    cols = [
        "date","code6","mkt","is_st","listed_days","open","high","low","close","pre_close","adj_close","qfq_factor",
        "ret","open_ret","intraday_ret","amt_yi","turn_pct","float_mv_yi","real_free_mcap_yi","lock_top10_pct",
        "ret_5d","ret_10d","ret_20d","ret_60d","dd_from_20d_high","dist_ma5","dist_ma20","dist_ma60",
        "is_zt","is_yizi","is_dt","streak","zt_cnt_20d","zt_cnt_60d","first_seal_hhmm","reopen_cnt",
        "lhb_inst_net_yi","lhb_youzi_net_yi","lhb_lasa_buy_pct","tox_90d","halt_10d","reg_risk_10d","reg_letter_10d","zdjk_active"
    ]
    df = pq.read_table(pe.STOCK_PQ, columns=cols, filters=[("date","<=","2023-12-31")]).to_pandas()
    df = df[df["code6"].isin(c2j) & df["date"].isin(d2i)].sort_values(["code6","date"]).reset_index(drop=True)
    df["_ti"] = df["date"].map(d2i).astype(np.int32)
    df["j"] = df["code6"].map(c2j).astype(np.int32)
    g = df.groupby("code6", sort=False)
    df["amt_20d_mean"] = g["amt_yi"].rolling(20, min_periods=1).mean().reset_index(level=0, drop=True)
    df["amt_ratio_20d"] = df["amt_yi"] / np.maximum(df["amt_20d_mean"], 0.05)

    con_z = sqlite3.connect(f"file:{DATA}/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    zt_db = pd.read_sql_query("SELECT trade_date, sec_code, first_seal_time, open_board_count FROM zt_micro_tape WHERE trade_date <= '2023-12-31'", con_z)
    con_z.close()
    instant_zt = set(zip(
        zt_db.loc[(zt_db["first_seal_time"].fillna("") <= "09:31:00") & (zt_db["first_seal_time"].fillna("") != "") & (zt_db["open_board_count"].fillna(0) == 0), "trade_date"],
        zt_db.loc[(zt_db["first_seal_time"].fillna("") <= "09:31:00") & (zt_db["first_seal_time"].fillna("") != "") & (zt_db["open_board_count"].fillna(0) == 0), "sec_code"],
    ))

    # T-1 non-ZT + mainline
    m_sig = (
        (~df["is_st"]) & (df["listed_days"] >= 10) & (~df["tox_90d"]) & (df["halt_10d"] == 0)
        & (~df["is_zt"]) & (df["streak"] == 0) & (df["close"] >= 1.5) & (df["amt_yi"] >= 0.3)
        & (df["date"] >= "2021-03-01") & (df["_ti"] < T - 6)
    )
    cand = df[m_sig].copy().reset_index(drop=True)
    ml = pe.attach_mainline_vec(ctx, cand["_ti"].to_numpy(np.int32), cand["j"].to_numpy(np.int32))
    cand = pd.concat([cand, ml], axis=1)
    pool = cand[(cand["best_sub_t4_nb"] >= 45.0) | (cand["any_q1"] == 1) | (cand["any_q2"] == 1)].copy().reset_index(drop=True)

    bti = pool["_ti"].to_numpy(np.int32) + 1
    jj = pool["j"].to_numpy(np.int32)
    pool["buy_date"] = [cal[t] for t in bti]
    pool["buy_ti"] = bti
    pool["b_has"] = ctx["has_trade"][bti, jj]
    pool["b_st"] = ctx["is_st"][bti, jj]
    pool["b_yizi"] = ctx["is_yizi"][bti, jj]
    pool["b_zt"] = ctx["is_zt"][bti, jj]
    pool["b_dt"] = ctx["is_dt"][bti, jj]
    pool["b_lim"] = ctx["lim"][bti, jj]
    pool["b_op_ret"] = ctx["ao"][bti, jj] / ctx["pac"][bti, jj] - 1.0
    pool["b_hi_ret"] = ctx["ah"][bti, jj] / ctx["pac"][bti, jj] - 1.0
    pool["b_cl_ret"] = ctx["ac"][bti, jj] / ctx["pac"][bti, jj] - 1.0
    pool["b_inst_seal"] = [((d, c) in instant_zt) for d, c in zip(pool["buy_date"], pool["code6"])]
    pool["b_ok_0925"] = pool["b_has"] & (~pool["b_st"]) & (~pool["b_yizi"]) & (pool["b_op_ret"] < pool["b_lim"] - 0.004) & (pool["b_op_ret"] > -pool["b_lim"] + 0.004)
    pool["b_touch_zt"] = pool["b_ok_0925"] & (pool["b_hi_ret"] >= pool["b_lim"] - 0.002) & (~pool["b_inst_seal"])
    pool["b_eod_ok"] = pool["b_has"] & (~pool["b_st"]) & (~pool["b_zt"]) & (~pool["b_dt"])

    # Check Mode A & Mode B & Mode D with causal simulate_trade_causal across exit trees
    for trk, m_tr in [("10cm", pool["mkt"].isin(["SH10","SZ10"])), ("20cm", pool["mkt"]=="20cm")]:
        print(f"\n================ {trk} EXIT & REGIME PROBE (IS) ================")
        sub = pool[m_tr]
        # 1) HIT_ZT subset with strong mainline + bcn08 or high t4_nb + low pos
        tz = sub[sub["b_touch_zt"]].copy()
        for sl_nm, sl_m in [
            ("All HIT_ZT (t4_nb>=55,no_brk)", (tz["best_sub_t4_nb"]>=55)&(tz["best_sub_nb_brk"]==0)),
            ("HIT_ZT t4>=60,no_brk,bcn08>=1", (tz["best_sub_t4_nb"]>=60)&(tz["best_sub_nb_brk"]==0)&(tz["any_bcn08"]==1)),
            ("HIT_ZT t4>=60,Q1,sp>=1.2,ret20<15%", (tz["best_sub_t4_nb"]>=60)&(tz["any_q1"]==1)&(tz["best_sub_sp"]>=1.2)&(tz["ret_20d"]<0.15)),
            ("HIT_ZT t4>=60,no_brk,op[0,5),amtR>=1.5", (tz["best_sub_t4_nb"]>=60)&(tz["best_sub_nb_brk"]==0)&(tz["b_op_ret"]>=0)&(tz["b_op_ret"]<0.05)&(tz["amt_ratio_20d"]>=1.5)),
            ("HIT_ZT t4>=65,no_brk,low_mcap<50", (tz["best_sub_t4_nb"]>=65)&(tz["best_sub_nb_brk"]==0)&(tz["real_free_mcap_yi"].fillna(999)<50)),
            ("HIT_ZT t4>=60,no_brk,reg==0,lasa<25", (tz["best_sub_t4_nb"]>=60)&(tz["best_sub_nb_brk"]==0)&(tz["reg_risk_10d"]==0)&(~tz["zdjk_active"])&(tz["lhb_lasa_buy_pct"].fillna(0)<25)),
        ]:
            g = tz[sl_m]
            if len(g) < 20: continue
            r_d2c = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "TOUCH_ZT", {"mode":"ZT_EXTEND","hold_days":1,"max_hold":1}, 0.0080) for r in g.itertuples(index=False)]
            r_ztx = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "TOUCH_ZT", {"mode":"ZT_EXTEND","hold_days":1,"max_hold":4}, 0.0080) for r in g.itertuples(index=False)]
            r_ma5 = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "TOUCH_ZT", {"mode":"MA_TREND","hold_days":1,"max_hold":6,"ma_len":5,"weak_open_cut":-0.01}, 0.0080) for r in g.itertuples(index=False)]
            v1 = np.array([x["net_ret"] for x in r_d2c if x])
            v2 = np.array([x["net_ret"] for x in r_ztx if x])
            v3 = np.array([x["net_ret"] for x in r_ma5 if x])
            print(f"  [HIT_ZT @80bps] {sl_nm:38s} | n={len(v1):4d}, seal={g['b_zt'].mean()*100:4.1f}% | d2c={v1.mean()*100:+5.2f}%({(v1>0).mean()*100:4.1f}%) | ztext={v2.mean()*100:+5.2f}% | ma5_cut={v3.mean()*100:+5.2f}%")

        # 2) OPEN_0925 across exit trees (1d, 3d, 5d, MA5_TREND)
        op = sub[sub["b_ok_0925"]].copy()
        for sl_nm, sl_m in [
            ("OPEN Q1/Q2,t4>=65,op[0,4),ret20<10%", ((op["any_q1"]==1)|(op["any_q2"]==1))&(op["best_sub_t4_nb"]>=65)&(op["b_op_ret"]>=0)&(op["b_op_ret"]<0.04)&(op["ret_20d"]<0.10)),
            ("OPEN Q1,t4>=65,bcn08>=1,op[-2,3)", (op["any_q1"]==1)&(op["best_sub_t4_nb"]>=65)&(op["any_bcn08"]==1)&(op["b_op_ret"]>=-0.02)&(op["b_op_ret"]<0.03)),
            ("OPEN t4>=70,no_brk,op[1,5),reg==0", (op["best_sub_t4_nb"]>=70)&(op["best_sub_nb_brk"]==0)&(op["b_op_ret"]>=0.01)&(op["b_op_ret"]<0.05)&(op["reg_risk_10d"]==0)),
            ("OPEN t4>=65,no_brk,sig_ret>3%,op[-2,3)", (op["best_sub_t4_nb"]>=65)&(op["best_sub_nb_brk"]==0)&(op["ret"]>=0.03)&(op["b_op_ret"]>=-0.02)&(op["b_op_ret"]<0.03)),
        ]:
            g = op[sl_m]
            if len(g) > 2000: g = g.sample(2000, random_state=42)
            r_ztx = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "OPEN", {"mode":"ZT_EXTEND","hold_days":1,"max_hold":4}, 0.0080) for r in g.itertuples(index=False)]
            r_d3 = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "OPEN", {"mode":"ZT_EXTEND","hold_days":2,"max_hold":5}, 0.0080) for r in g.itertuples(index=False)]
            r_d5 = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "OPEN", {"mode":"ZT_EXTEND","hold_days":4,"max_hold":6}, 0.0080) for r in g.itertuples(index=False)]
            r_ma5 = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "OPEN", {"mode":"MA_TREND","hold_days":2,"max_hold":6,"ma_len":5}, 0.0080) for r in g.itertuples(index=False)]
            v1 = np.array([x["net_ret"] for x in r_ztx if x])
            v2 = np.array([x["net_ret"] for x in r_d3 if x])
            v3 = np.array([x["net_ret"] for x in r_d5 if x])
            v4 = np.array([x["net_ret"] for x in r_ma5 if x])
            print(f"  [OPEN   @80bps] {sl_nm:38s} | n={len(v1):4d} | ztext={v1.mean()*100:+5.2f}% | d3={v2.mean()*100:+5.2f}% | d5={v3.mean()*100:+5.2f}% | ma5={v4.mean()*100:+5.2f}%")

        # 3) EOD_1455 (T day non-ZT)
        eo = sub[sub["b_eod_ok"]].copy()
        for sl_nm, sl_m in [
            ("EOD t4>=65,no_brk,cl[-2%,+3%),bcn08", (eo["best_sub_t4_nb"]>=65)&(eo["best_sub_nb_brk"]==0)&(eo["b_cl_ret"]>=-0.02)&(eo["b_cl_ret"]<0.03)&(eo["any_bcn08"]==1)),
            ("EOD t4>=65,no_brk,cl[+3%,+8%),ret20<15%", (eo["best_sub_t4_nb"]>=65)&(eo["best_sub_nb_brk"]==0)&(eo["b_cl_ret"]>=0.03)&(eo["b_cl_ret"]<0.08)&(eo["ret_20d"]<0.15)),
        ]:
            g = eo[sl_m]
            if len(g) > 2000: g = g.sample(2000, random_state=42)
            r_d1 = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "EOD_1455", {"mode":"ZT_EXTEND","hold_days":1,"max_hold":4}, 0.0030) for r in g.itertuples(index=False)]
            r_d3 = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "EOD_1455", {"mode":"ZT_EXTEND","hold_days":3,"max_hold":6}, 0.0030) for r in g.itertuples(index=False)]
            r_d5 = [pe.simulate_trade_causal(ctx, int(r.buy_ti), int(r.j), "EOD_1455", {"mode":"ZT_EXTEND","hold_days":5,"max_hold":7}, 0.0030) for r in g.itertuples(index=False)]
            v1 = np.array([x["net_ret"] for x in r_d1 if x])
            v2 = np.array([x["net_ret"] for x in r_d3 if x])
            v3 = np.array([x["net_ret"] for x in r_d5 if x])
            print(f"  [EOD    @30bps] {sl_nm:38s} | n={len(v1):4d} | d1={v1.mean()*100:+5.2f}% | d3={v2.mean()*100:+5.2f}% | d5={v3.mean()*100:+5.2f}%")

    print(f"Elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
