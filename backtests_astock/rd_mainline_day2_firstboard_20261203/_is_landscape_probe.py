#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""IS-only (2021-03-01..2023-12-31) landscape probe for Mainline Day-2 First-Board (10cm & 20cm)."""
from __future__ import annotations
import sys, time, sqlite3
from pathlib import Path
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

    # Load zt_micro_tape for exact second-seal <= 09:31:00 & ob==0 check
    con_z = sqlite3.connect(f"file:{DATA}/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    zt_db = pd.read_sql_query("SELECT trade_date, sec_code, first_seal_time, open_board_count FROM zt_micro_tape WHERE trade_date <= '2023-12-31'", con_z)
    con_z.close()
    instant_zt = set(zip(
        zt_db.loc[(zt_db["first_seal_time"].fillna("") <= "09:31:00") & (zt_db["first_seal_time"].fillna("") != "") & (zt_db["open_board_count"].fillna(0) == 0), "trade_date"],
        zt_db.loc[(zt_db["first_seal_time"].fillna("") <= "09:31:00") & (zt_db["first_seal_time"].fillna("") != "") & (zt_db["open_board_count"].fillna(0) == 0), "sec_code"],
    ))

    # Compute T-day peer 09:25 auction yizi & open strength inside SUB_THEME using T-1 pioneers (is_zt on T-1)
    # Using ctx tensors directly: for each (t, k), count T-1 ZT stocks that open yizi or >=+4% at T 09:25!
    K_sub = len(ctx["sub_ids"])
    sub_mask = ctx["sub_mask"]  # (T, N) uint64
    is_zt_arr = ctx["is_zt"] & (~ctx["is_st"])
    is_yizi_arr = ctx["is_yizi"] & (~ctx["is_st"])
    op_ret_arr = ctx["ao"] / np.maximum(ctx["pac"], 1e-4) - 1.0
    sub_pioneer_yizi_t = np.zeros((T, K_sub), dtype=np.int16)
    sub_pioneer_hiop_t = np.zeros((T, K_sub), dtype=np.int16)
    sub_all_zt_t_eod = np.zeros((T, K_sub), dtype=np.int16)
    bit_idx = np.arange(K_sub, dtype=np.uint64)
    for t in range(1, T):
        # T-1 zt stocks belonging to subthemes at t-1, evaluated at day t 09:25
        p_idx = np.flatnonzero(is_zt_arr[t - 1] & ctx["has_trade"][t])
        if len(p_idx):
            bm = ((sub_mask[t - 1, p_idx, None] >> bit_idx[None, :]) & 1).astype(bool)
            yz_t = is_yizi_arr[t, p_idx]
            hi_t = (op_ret_arr[t, p_idx] >= 0.04) & np.isfinite(op_ret_arr[t, p_idx])
            sub_pioneer_yizi_t[t] = (bm & yz_t[:, None]).sum(axis=0)
            sub_pioneer_hiop_t[t] = (bm & hi_t[:, None]).sum(axis=0)
        z_idx = np.flatnonzero(is_zt_arr[t])
        if len(z_idx):
            bmz = ((sub_mask[t - 1, z_idx, None] >> bit_idx[None, :]) & 1).astype(bool)
            sub_all_zt_t_eod[t] = bmz.sum(axis=0)

    # Filter T-1 (sig_date) non-ZT, non-ST, tradable
    m_sig = (
        (~df["is_st"]) & (df["listed_days"] >= 10) & (~df["tox_90d"]) & (df["halt_10d"] == 0)
        & (~df["is_zt"]) & (df["streak"] == 0) & (df["close"] >= 1.5) & (df["amt_yi"] >= 0.3)
        & (df["date"] >= "2021-03-01") & (df["_ti"] < T - 2)
    )
    cand = df[m_sig].copy().reset_index(drop=True)
    ml = pe.attach_mainline_vec(ctx, cand["_ti"].to_numpy(np.int32), cand["j"].to_numpy(np.int32))
    cand = pd.concat([cand, ml], axis=1)

    # Keep broad mainline pool (t4_nb >= 45 | Q1 | Q2 | rk<=5)
    ml_ok = (cand["best_sub_t4_nb"] >= 45.0) | (cand["any_q1"] == 1) | (cand["any_q2"] == 1) | (cand["best_sub_rk_t4_nb"] <= 5)
    pool = cand[ml_ok].copy().reset_index(drop=True)
    sub_id2k = {tid: k for k, tid in enumerate(ctx["sub_ids"])}
    bti = pool["_ti"].to_numpy(np.int32) + 1
    jj = pool["j"].to_numpy(np.int32)
    bk = pool["best_sub_id_nb"].map(sub_id2k).fillna(-1).to_numpy(np.int32)

    pool["sig_date"] = pool["date"]
    pool["buy_date"] = [cal[t] for t in bti]
    pool["buy_ti"] = bti
    pool["t_pion_yizi"] = np.where(bk >= 0, sub_pioneer_yizi_t[bti, np.maximum(bk, 0)], 0)
    pool["t_pion_hiop"] = np.where(bk >= 0, sub_pioneer_hiop_t[bti, np.maximum(bk, 0)], 0)
    pool["t_sub_zt_eod"] = np.where(bk >= 0, sub_all_zt_t_eod[bti, np.maximum(bk, 0)], 0)

    pool["b_has"] = ctx["has_trade"][bti, jj]
    pool["b_st"] = ctx["is_st"][bti, jj]
    pool["b_yizi"] = ctx["is_yizi"][bti, jj]
    pool["b_zt"] = ctx["is_zt"][bti, jj]
    pool["b_dt"] = ctx["is_dt"][bti, jj]
    pool["b_lim"] = ctx["lim"][bti, jj]
    pool["b_op_ret"] = ctx["ao"][bti, jj] / ctx["pac"][bti, jj] - 1.0
    pool["b_hi_ret"] = ctx["ah"][bti, jj] / ctx["pac"][bti, jj] - 1.0
    pool["b_cl_ret"] = ctx["ac"][bti, jj] / ctx["pac"][bti, jj] - 1.0
    pool["b_amt_yi"] = np.nan_to_num(ctx["ao"][bti, jj], nan=0.0) * 0.0  # placeholder
    pool["b_inst_seal"] = [((d, c) in instant_zt) for d, c in zip(pool["buy_date"], pool["code6"])]
    pool["b_ok_0925"] = pool["b_has"] & (~pool["b_st"]) & (~pool["b_yizi"]) & (pool["b_op_ret"] < pool["b_lim"] - 0.004) & (pool["b_op_ret"] > -pool["b_lim"] + 0.004)
    pool["b_touch_zt"] = pool["b_ok_0925"] & (pool["b_hi_ret"] >= pool["b_lim"] - 0.002) & (~pool["b_inst_seal"])
    pool["b_eod_ok"] = pool["b_has"] & (~pool["b_st"]) & (~pool["b_zt"]) & (~pool["b_dt"])

    # Evaluate multiple Exit Trees using pe.simulate_trade_causal on sampled/sliced buckets
    # Fast vectorized forward returns first for quick slicing across regimes!
    t1 = np.minimum(bti + 1, T - 1); t2 = np.minimum(bti + 2, T - 1); t3 = np.minimum(bti + 3, T - 1); t5 = np.minimum(bti + 5, T - 1)
    z1 = ctx["is_zt"][t1, jj]; z2 = z1 & ctx["is_zt"][t2, jj]
    ex_ti = np.where(z2, t3, np.where(z1, t2, t1))
    zt_adj = np.round(ctx["pre_raw"][bti, jj] * (1 + pool["b_lim"].to_numpy()) + 1e-9, 2) / ctx["qfq"][bti, jj]
    # T+1 weak open cut (<0% when T not ZT)
    op1_ret = ctx["ao"][t1, jj] / ctx["pac"][t1, jj] - 1.0
    can_s1 = ctx["has_trade"][t1, jj] & (op1_ret > -ctx["lim"][t1, jj] + 0.004)
    ex_zt_smart = np.where((~pool["b_zt"]) & can_s1 & (op1_ret < 0.0), ctx["ao"][t1, jj], ctx["ac_ff"][ex_ti, jj])

    pool["r_op_d2c"] = ctx["ac_ff"][t1, jj] / ctx["ao"][bti, jj] - 1.0 - 0.0030
    pool["r_op_d3c"] = ctx["ac_ff"][t2, jj] / ctx["ao"][bti, jj] - 1.0 - 0.0030
    pool["r_op_d5c"] = ctx["ac_ff"][t5, jj] / ctx["ao"][bti, jj] - 1.0 - 0.0030
    pool["r_op_ztext"] = ctx["ac_ff"][ex_ti, jj] / ctx["ao"][bti, jj] - 1.0 - 0.0030
    pool["r_zt_d2c"] = ctx["ac_ff"][t1, jj] / zt_adj - 1.0 - 0.0030
    pool["r_zt_ztext"] = ctx["ac_ff"][ex_ti, jj] / zt_adj - 1.0 - 0.0030
    pool["r_zt_smart"] = ex_zt_smart / zt_adj - 1.0 - 0.0030
    pool["r_eod_d1c"] = ctx["ac_ff"][t1, jj] / ctx["ac"][bti, jj] - 1.0 - 0.0030
    pool["r_eod_d2c"] = ctx["ac_ff"][t2, jj] / ctx["ac"][bti, jj] - 1.0 - 0.0030
    pool["r_eod_d3c"] = ctx["ac_ff"][t3, jj] / ctx["ac"][bti, jj] - 1.0 - 0.0030

    def show_slice(sub, name, rcol):
        r = sub[rcol].dropna().to_numpy()
        if len(r) < 10:
            print(f"    {name:34s}: n={len(r)}")
            return
        print(f"    {name:34s}: n={len(r):6d}, wr={(r>0).mean()*100:5.1f}%, mean={r.mean()*100:+6.2f}%, zt%={sub['b_zt'].mean()*100:5.1f}%")

    for trk, m_tr in [("10cm", pool["mkt"].isin(["SH10","SZ10"])), ("20cm", pool["mkt"]=="20cm")]:
        print(f"\n================ {trk} IS LANDSCAPE (2021-03..2023-12) ================")
        sub = pool[m_tr]
        s_op = sub[sub["b_ok_0925"]]
        print("  [Mode A: OPEN_0925 -> r_op_ztext & r_op_d3c]")
        for nm, cond in [
            ("All ml_ok", s_op["b_ok_0925"]),
            ("t4_nb>=60 & no_brk & Q1/Q2", (s_op["best_sub_t4_nb"]>=60)&(s_op["best_sub_nb_brk"]==0)&((s_op["any_q1"]==1)|(s_op["any_q2"]==1))),
            ("t4_nb>=65 & no_brk & pion_yz>=1", (s_op["best_sub_t4_nb"]>=65)&(s_op["best_sub_nb_brk"]==0)&(s_op["t_pion_yizi"]>=1)),
            ("t4>=65 & sp>=1.2 & op[2%,6%)", (s_op["best_sub_t4_nb"]>=65)&(s_op["best_sub_sp"]>=1.2)&(s_op["b_op_ret"]>=0.02)&(s_op["b_op_ret"]<0.06)),
            ("t4>=65 & sp>=1.2 & op[-3%,+2%)", (s_op["best_sub_t4_nb"]>=65)&(s_op["best_sub_sp"]>=1.2)&(s_op["b_op_ret"]>=-0.03)&(s_op["b_op_ret"]<0.02)),
            ("t4>=65 & op[1%,5%) & zt60>=1", (s_op["best_sub_t4_nb"]>=65)&(s_op["b_op_ret"]>=0.01)&(s_op["b_op_ret"]<0.05)&(s_op["zt_cnt_60d"]>=1)),
            ("t4>=65 & op[1%,5%) & zt20==0", (s_op["best_sub_t4_nb"]>=65)&(s_op["b_op_ret"]>=0.01)&(s_op["b_op_ret"]<0.05)&(s_op["zt_cnt_20d"]==0)),
            ("t4>=65 & bcn08>=1 & op[-2%,+4%)", (s_op["best_sub_t4_nb"]>=65)&(s_op["any_bcn08"]==1)&(s_op["b_op_ret"]>=-0.02)&(s_op["b_op_ret"]<0.04)),
        ]:
            show_slice(s_op[cond], nm + " (ztext)", "r_op_ztext")
            if "pion_yz" in nm or "zt20==0" in nm:
                show_slice(s_op[cond], nm + " (d5c)", "r_op_d5c")

        s_tz = sub[sub["b_touch_zt"]]
        print("  [Mode B: HIT_ZT (excl <=09:31 clean, incl ALL broken!)]")
        for nm, cond in [
            ("All ml_ok HIT_ZT", s_tz["b_touch_zt"]),
            ("t4_nb>=55 & no_brk", (s_tz["best_sub_t4_nb"]>=55)&(s_tz["best_sub_nb_brk"]==0)),
            ("t4_nb>=65 & no_brk & Q1", (s_tz["best_sub_t4_nb"]>=65)&(s_tz["best_sub_nb_brk"]==0)&(s_tz["any_q1"]==1)),
            ("t4_nb>=60 & pion_yizi>=1", (s_tz["best_sub_t4_nb"]>=60)&(s_tz["t_pion_yizi"]>=1)),
            ("t4_nb>=60 & bcn08>=1", (s_tz["best_sub_t4_nb"]>=60)&(s_tz["any_bcn08"]==1)),
            ("t4_nb>=60 & zt60>=1 (gene)", (s_tz["best_sub_t4_nb"]>=60)&(s_tz["zt_cnt_60d"]>=1)),
            ("t4_nb>=60 & op[0%,+5%)", (s_tz["best_sub_t4_nb"]>=60)&(s_tz["b_op_ret"]>=0.0)&(s_tz["b_op_ret"]<0.05)),
            ("t4_nb>=60 & op[-3%,+2%)", (s_tz["best_sub_t4_nb"]>=60)&(s_tz["b_op_ret"]>=-0.03)&(s_tz["b_op_ret"]<0.02)),
            ("t4_nb>=60 & prev_ret>0 & zt20==0", (s_tz["best_sub_t4_nb"]>=60)&(s_tz["ret"]>0)&(s_tz["zt_cnt_20d"]==0)),
        ]:
            show_slice(s_tz[cond], nm + " [ztext]", "r_zt_ztext")
            show_slice(s_tz[cond], nm + " [smart]", "r_zt_smart")

        s_eo = sub[sub["b_eod_ok"]]
        print("  [Mode D: EOD_1455 (non-ZT/DT on T)]")
        for nm, cond in [
            ("t4>=60 & b_cl_ret in [3%,9%)", (s_eo["best_sub_t4_nb"]>=60)&(s_eo["b_cl_ret"]>=0.03)&(s_eo["b_cl_ret"]<0.09)),
            ("t4>=60 & b_cl_ret in [5%,15%)", (s_eo["best_sub_t4_nb"]>=60)&(s_eo["b_cl_ret"]>=0.05)&(s_eo["b_cl_ret"]<0.15)),
            ("t4>=60 & t_sub_zt>=2 & cl[2%,8%)", (s_eo["best_sub_t4_nb"]>=60)&(s_eo["t_sub_zt_eod"]>=2)&(s_eo["b_cl_ret"]>=0.02)&(s_eo["b_cl_ret"]<0.08)),
            ("t4>=60 & t_sub_zt>=3 & cl[-2%,3%)", (s_eo["best_sub_t4_nb"]>=60)&(s_eo["t_sub_zt_eod"]>=3)&(s_eo["b_cl_ret"]>=-0.02)&(s_eo["b_cl_ret"]<0.03)),
        ]:
            show_slice(s_eo[cond], nm + " [d1c]", "r_eod_d1c")
            show_slice(s_eo[cond], nm + " [d3c]", "r_eod_d3c")
    print(f"Elapsed: {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
