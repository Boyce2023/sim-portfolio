#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step2_native_archetype_sweep.py
Blind sweep of ~45 minimal (<=4 native features) strategy archetypes across all 4 boards
and 6 native monster archetypes on 2026-01..12-02, with strict PIT, dt_defer, 0.30%/0.60% slippage,
daily equal-weight and pure single-slot CSI300 excess.
"""
import json
import math
import os
import sqlite3
import sys
import time
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
BASE = "/Users/huaichuaibeimeng/claude-projects/sim-portfolio"
OUT = f"{BASE}/backtests_astock/rd_native_monster_archetypes_20261203"


def load_aux():
    idx_d = json.load(open(f"{BASE}/backtests_astock/sandbox_lab/index_klines_5y_cache.json"))
    idx_maps = {}
    for k in ["sh000002", "sz399107", "sh000300"]:
        idx_maps[k] = {dt: float(v) for dt, v in idx_d[k].items()}

    # Severe abnormal movement resets
    sh = json.load(open(f"{BASE}/data/kpl/severe_his.json")).get("rows", [])
    severe_resets = {}
    for r in sh:
        if len(r) >= 19:
            tag = str(r[2])
            if "10日100" in tag or "30日200" in tag or "同向异动" in tag or "停牌核查" in tag:
                c6 = str(r[0]).zfill(6)
                dt = str(r[18])[:10]
                if dt >= "2025-12-01":
                    severe_resets.setdefault(c6, set()).add(dt)
    severe_resets = {k: sorted(v) for k, v in severe_resets.items()}

    # ZDJK intervals
    zd_intervals = {}
    zd_dir = f"{BASE}/data/kpl/zdjk"
    for fn in sorted(os.listdir(zd_dir)):
        d = json.load(open(f"{zd_dir}/{fn}"))
        fdt = f"{fn[:4]}-{fn[4:6]}-{fn[6:8]}"
        for item in d.get("List", []):
            c6, s_dt, e_dt = str(item[0]).zfill(6), item[2], item[3]
            zd_intervals.setdefault(c6, []).append((fdt, s_dt, e_dt))

    # cninfo notices: reg, halt, M&A, cap removal
    con_c = sqlite3.connect(f"file:{BASE}/data/cninfo_notices_5y_pit.db?mode=ro", uri=True)
    crows = con_c.execute(
        "SELECT sec_code, pub_datetime_cst, trade_date_avail, title FROM notices WHERE trade_date_avail >= '2025-12-01'"
    ).fetchall()
    con_c.close()
    reg_events = {}   # c6 -> list of (pub_dt_str, kind)
    ma_events = {}    # c6 -> sorted list of trade_date_avail
    cap_events = {}   # c6 -> sorted list of trade_date_avail
    for c6, pub, td, title in crows:
        c6 = str(c6).zfill(6)
        t = str(title)
        if ("风险提示" in t and ("交易" in t or "波动" in t)) or "停牌核查" in t or "监管工作函" in t:
            kind = "halt" if "停牌核查" in t else ("letter" if "监管工作函" in t else "risk")
            reg_events.setdefault(c6, []).append((str(pub), kind))
        if any(k in t for k in ["重组", "并购", "重大资产", "控制权", "股份转让", "要约收购"]):
            ma_events.setdefault(c6, set()).add(str(td))
        if "撤销" in t and ("风险警示" in t or "退市" in t):
            cap_events.setdefault(c6, set()).add(str(td))

    # zt_micro_tape
    con_z = sqlite3.connect(f"file:{BASE}/data/zt_micro_tape_5y_pit.db?mode=ro", uri=True)
    zt_df = pd.read_sql_query(
        "SELECT trade_date, sec_code, first_seal_time, seal_amount, board_count, open_board_count "
        "FROM zt_micro_tape WHERE trade_date >= '2026-01-01'",
        conn_z := con_z,
    )
    conn_z.close()
    zt_df["code"] = zt_df["sec_code"].astype(str).str.zfill(6)
    zt_df["date_str"] = zt_df["trade_date"].astype(str).str[:10]
    zt_df = zt_df.drop_duplicates(subset=["date_str", "code"])
    return idx_maps, severe_resets, zd_intervals, reg_events, ma_events, cap_events, zt_df


def is_reg_blocked(c6, entry_date, reg_events, zd_intervals):
    for fdt, sdt, edt in zd_intervals.get(c6, []):
        if fdt <= entry_date and sdt <= entry_date <= edt:
            return True, True
    cutoff = f"{entry_date} 09:25:00"
    dt10 = (pd.Timestamp(entry_date) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
    risk_cnt, halt_cnt, let_cnt = 0, 0, 0
    for pub, kind in reg_events.get(c6, []):
        if dt10 <= pub[:10] and pub <= cutoff:
            if kind == "halt":
                halt_cnt += 1
            elif kind == "letter":
                let_cnt += 1
            else:
                risk_cnt += 1
    hard_block = (halt_cnt >= 1) or (let_cnt >= 1) or (risk_cnt >= 2)
    halt_only = (halt_cnt >= 1)
    return hard_block, halt_only


def sell_dt_defer(g, idx_target, exit_px_adj, exit_date, reason):
    n = len(g)
    r = g.iloc[idx_target]
    if bool(r["is_dt"]):
        for k in range(idx_target + 1, n):
            rk = g.iloc[k]
            is_yizi_dt = bool(rk["is_dt"]) and (float(rk["open"]) <= float(rk["dt_price_eff"]) + 0.011) and (float(rk["high"]) <= float(rk["dt_price_eff"]) + 0.011)
            if not is_yizi_dt and float(rk["open"]) > 0:
                return float(rk["adj_open"]), rk["date_str"], "dt_defer_open"
        return None, None, "Pending"
    return exit_px_adj, exit_date, reason


def calc_95_line(g, k, idx_m, reset_dates):
    cur_d = g.iloc[k]["date_str"]
    frz_d = g.iloc[k - 1]["date_str"]
    idx_prev = idx_m.get(frz_d)
    if not idx_prev:
        return None
    floor_d = max([rd for rd in reset_dates if rd < cur_d], default="1900-01-01")
    cur_qf = float(g.iloc[k]["qfq_factor"] or 1.0)
    cands = []
    for j in range(max(0, k - 10), k):
        old_d = g.iloc[j]["date_str"]
        if old_d < floor_d:
            continue
        ib = idx_m.get(old_d)
        if not ib:
            continue
        old_qf = float(g.iloc[j]["qfq_factor"] or 1.0)
        p95 = float(g.iloc[j]["close"]) * old_qf / cur_qf * (0.95 + idx_prev / ib)
        cands.append(p95)
    if not cands:
        return None
    return math.ceil(min(cands) * 100.0 - 1e-8) / 100.0


def simulate_exit(g, ei, exit_mode, idx_maps, severe_resets, c6, board):
    n = len(g)
    e_adj_open = float(g.iloc[ei]["adj_open"])
    if exit_mode in ("D2", "D3", "D4", "D5", "D7"):
        h = int(exit_mode[1:])
        tgt = ei + h - 1
        if tgt >= n:
            return None, None, "Pending"
        px, dt, rs = sell_dt_defer(g, tgt, float(g.iloc[tgt]["adj_close"]), g.iloc[tgt]["date_str"], f"{exit_mode}_Close")
        if px is None:
            return None, None, "Pending"
        return round((px / e_adj_open - 1.0 - 0.003) * 100.0, 2), dt, rs

    if exit_mode == "MA5_D5":
        for k in range(ei + 1, min(n, ei + 5)):
            rk = g.iloc[k]
            if (float(rk["adj_close"]) < float(rk["ma5"])) or (k == ei + 4):
                rs0 = "MA5_Break" if float(rk["adj_close"]) < float(rk["ma5"]) else "D5_Close"
                px, dt, rs = sell_dt_defer(g, k, float(rk["adj_close"]), rk["date_str"], rs0)
                if px is None:
                    return None, None, "Pending"
                return round((px / e_adj_open - 1.0 - 0.003) * 100.0, 2), dt, rs
        return None, None, "Pending"

    if exit_mode == "MA5_D7":
        for k in range(ei + 1, min(n, ei + 7)):
            rk = g.iloc[k]
            if (float(rk["adj_close"]) < float(rk["ma5"])) or (k == ei + 6):
                rs0 = "MA5_Break" if float(rk["adj_close"]) < float(rk["ma5"]) else "D7_Close"
                px, dt, rs = sell_dt_defer(g, k, float(rk["adj_close"]), rk["date_str"], rs0)
                if px is None:
                    return None, None, "Pending"
                return round((px / e_adj_open - 1.0 - 0.003) * 100.0, 2), dt, rs
        return None, None, "Pending"

    if exit_mode == "DEV95_D4":
        idx_m = idx_maps["sh000002"] if board == "SH10" else idx_maps["sz399107"]
        r_dates = severe_resets.get(c6, [])
        for k in range(ei + 1, min(n, ei + 4)):
            p95 = calc_95_line(g, k, idx_m, r_dates)
            rk = g.iloc[k]
            if p95 is not None and float(rk["high"]) >= p95 + 0.01 - 1e-6:
                fill_raw = max(float(rk["open"]), p95 + 0.01) if float(rk["open"]) < p95 + 0.01 else float(rk["open"])
                fill_adj = fill_raw / float(rk["qfq_factor"] or 1.0)
                return round((fill_adj / e_adj_open - 1.0 - 0.003) * 100.0, 2), rk["date_str"], f"D{k-ei+1}_DEV95"
        if ei + 3 < n:
            r4 = g.iloc[ei + 3]
            px, dt, rs = sell_dt_defer(g, ei + 3, float(r4["adj_close"]), r4["date_str"], "D4_Close")
            if px is not None:
                return round((px / e_adj_open - 1.0 - 0.003) * 100.0, 2), dt, rs
        return None, None, "Pending"

    return None, None, "Pending"


def eval_stats(tdf, hs300):
    if len(tdf) == 0:
        return {"n": 0}
    t = tdf[tdf["net030"].notna()].sort_values(["entry_date", "amt_yi"], ascending=[True, False]).copy()
    if len(t) == 0:
        return {"n": 0}
    rets = t["net030"].values
    wins = rets[rets > 0]
    losses = rets[rets <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) and abs(losses.sum()) > 1e-9 else (99.0 if len(wins) else 0.0)

    by_d = t.groupby("entry_date")["net030"].mean().sort_index()
    eq_ew = np.cumprod(1.0 + by_d.values / 100.0)
    pk_ew = np.maximum.accumulate(np.insert(eq_ew, 0, 1.0))[1:]
    mdd_ew = float(np.max((pk_ew - eq_ew) / pk_ew) * 100.0)

    # Single slot
    slot = []
    free_d = ""
    same_ok = True
    for _, r in t.iterrows():
        ed = r["entry_date"]
        if (ed > free_d) or (same_ok and ed == free_d):
            slot.append(r)
            free_d = r["exit_date"]
            same_ok = ("open" in str(r["exit_reason"]).lower())
    sdf = pd.DataFrame(slot)
    eq_ss = np.cumprod(1.0 + sdf["net030"].values / 100.0)
    pk_ss = np.maximum.accumulate(np.insert(eq_ss, 0, 1.0))[1:]
    mdd_ss = float(np.max((pk_ss - eq_ss) / pk_ss) * 100.0)

    d_min, d_max = t["signal_date"].min(), t["exit_date"].max()
    hs_p = (hs300[d_max] / hs300[d_min] - 1.0) * 100.0 if (d_min in hs300 and d_max in hs300) else np.nan
    ew_ex = (float(eq_ew[-1]) - 1.0) * 100.0 - hs_p if not np.isnan(hs_p) else np.nan
    ss_ex = (float(eq_ss[-1]) - 1.0) * 100.0 - hs_p if not np.isnan(hs_p) else np.nan

    return {
        "n": int(len(t)),
        "days": int(len(by_d)),
        "win": round(float((rets > 0).mean() * 100.0), 1),
        "avg030": round(float(rets.mean()), 2),
        "med030": round(float(np.median(rets)), 2),
        "avg060": round(float((rets - 0.30).mean()), 2),
        "pf": round(pf, 2),
        "ew_x": round(float(ew_ex), 1) if not np.isnan(ew_ex) else None,
        "ew_m": round(float(eq_ew[-1]), 3),
        "ew_mdd": round(mdd_ew, 1),
        "ss_n": int(len(sdf)),
        "ss_win": round(float((sdf["net030"] > 0).mean() * 100.0), 1),
        "ss_m": round(float(eq_ss[-1]), 3),
        "ss_mdd": round(mdd_ss, 1),
        "ss_x": round(float(ss_ex), 1) if not np.isnan(ss_ex) else None,
        "hs300": round(float(hs_p), 2) if not np.isnan(hs_p) else None,
    }


def main():
    t0 = time.time()
    idx_maps, severe_resets, zd_intervals, reg_events, ma_events, cap_events, zt_df = load_aux()
    hs300 = idx_maps["sh000300"]

    df = pd.read_parquet(f"{OUT}/full_a_enriched_202511_202612.parquet")
    df = df.sort_values(["ticker", "date_str"]).reset_index(drop=True)
    df = df.merge(zt_df[["date_str", "code", "first_seal_time", "seal_amount", "open_board_count"]], on=["date_str", "code"], how="left")

    # Precompute shifted / rolling native features (strictly <= t)
    g = df.groupby("ticker", sort=False)
    df["prev_is_zt"] = g["is_zt"].shift(1).fillna(False).infer_objects(copy=False)
    df["prev2_is_zt"] = g["is_zt"].shift(2).fillna(False).infer_objects(copy=False)
    df["prev_streak"] = g["streak"].shift(1).fillna(0)
    df["prev2_streak"] = g["streak"].shift(2).fillna(0)
    df["prev_ret_1d"] = g["ret_1d"].shift(1)
    df["prev2_ret_1d"] = g["ret_1d"].shift(2)
    df["max_streak_10d"] = g["streak"].transform(lambda s: s.rolling(10, min_periods=1).max())
    df["zt_cnt_5d"] = g["is_zt"].transform(lambda s: s.rolling(5, min_periods=1).sum())
    df["zt_cnt_15d"] = g["is_zt"].transform(lambda s: s.rolling(15, min_periods=1).sum())
    df["zt_prev_1_5d"] = g["is_zt"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).sum()).fillna(0)
    df["dist_ma20"] = df["adj_close"] / df["ma20"] - 1.0
    df["dist_ma5"] = df["adj_close"] / df["ma5"] - 1.0
    df["prev_dist_ma20"] = g["dist_ma20"].shift(1)
    df["broke_250d"] = (df["adj_high"] >= df["prev_high_250d"]).fillna(False)
    df["broke_60d"] = (df["adj_high"] >= df["prev_high_60d"]).fillna(False)
    df["next_date"] = g["date_str"].shift(-1)
    df["next_open_pct"] = g["open_pct"].shift(-1)
    df["next_is_yizi"] = g["is_yizi_zt"].shift(-1).fillna(False).infer_objects(copy=False)
    df["next_open_raw"] = g["open"].shift(-1)

    # Event flags PIT <= signal_date (available before t+1 open)
    df["has_ma_3d"] = [
        any(d <= ds and (pd.Timestamp(ds) - pd.Timestamp(d)).days <= 5 for d in ma_events.get(c, ()))
        for c, ds in zip(df["code"].values, df["date_str"].values)
    ]
    df["has_cap_3d"] = [
        any(d <= ds and (pd.Timestamp(ds) - pd.Timestamp(d)).days <= 5 for d in cap_events.get(c, ()))
        for c, ds in zip(df["code"].values, df["date_str"].values)
    ]

    # Fast group lookup
    g_map = {tk: grp.reset_index(drop=True) for tk, grp in df.groupby("ticker", sort=False)}
    all_dates = sorted(df["date_str"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    # Base eligible pool: 2026-01-01..2026-12-01 signals with next trading day open buyable (not yizi)
    base_m = (
        (df["date_str"] >= "2026-01-01")
        & (df["date_str"] <= "2026-12-01")
        & (~df["is_st"])
        & (df["list_days"] > 20)
        & (df["next_open_raw"] > 0)
        & (~df["next_is_yizi"])
    )
    cand = df[base_m].copy()

    # Precompute reg_blocked and halt_only for cand rows
    rb_arr, ho_arr = [], []
    for c6, ed in zip(cand["code"].values, cand["next_date"].values):
        hb, ho = is_reg_blocked(c6, ed, reg_events, zd_intervals)
        rb_arr.append(hb)
        ho_arr.append(ho)
    cand["reg_blocked"] = rb_arr
    cand["halt_only"] = ho_arr

    # Define minimal native rules (<= 4 conditions each!)
    # Format: (name, mask_series, exit_mode, use_reg_shield, max_cooldown)
    is_sz10 = cand["board"] == "SZ10"
    is_sh10 = cand["board"] == "SH10"
    is_10cm = is_sz10 | is_sh10
    is_20cm = cand["board"] == "20cm"
    is_bj = cand["board"] == "30cm_BJ"

    rules = [
        # --- ARCHETYPE 1: PURE CONSECUTIVE BOARDS ---
        ("A1_Ref_SZ_5B_reg_D4DEV", is_sz10 & (cand["streak"] == 5) & (cand["next_open_pct"] <= 0.055), "DEV95_D4", True, 3),
        ("A1_SZ_4B_raw_op5", is_sz10 & (cand["streak"] == 4) & (cand["next_open_pct"] <= 0.055), "D4", False, 3),
        ("A1_SZ_4B_reg_op5_D4", is_sz10 & (cand["streak"] == 4) & (cand["next_open_pct"] <= 0.055), "D4", True, 3),
        ("A1_SZ_4B_reg_op5_DEV", is_sz10 & (cand["streak"] == 4) & (cand["next_open_pct"] <= 0.055), "DEV95_D4", True, 3),
        ("A1_All10_4B_reg_op5", is_10cm & (cand["streak"] == 4) & (cand["next_open_pct"] <= 0.055), "D4", True, 3),
        ("A1_SH_4B_reg_op5", is_sh10 & (cand["streak"] == 4) & (cand["next_open_pct"] <= 0.055), "D4", True, 3),
        ("A1_SZ_3B_lowpx8_op5", is_sz10 & (cand["streak"] == 3) & (cand["close"] <= 8.0) & (cand["next_open_pct"] <= 0.05), "D4", True, 3),
        ("A1_SZ_3B_reg_op5", is_sz10 & (cand["streak"] == 3) & (cand["next_open_pct"] <= 0.05), "D4", True, 3),
        ("A1_SZ_6B_reg_op5", is_sz10 & (cand["streak"] >= 6) & (cand["next_open_pct"] <= 0.055), "DEV95_D4", True, 3),

        # --- ARCHETYPE 2: 20cm EXPLOSIVE SURGE ---
        ("A2_20cm_2B_all_D4", is_20cm & (cand["streak"] == 2), "D4", True, 4),
        ("A2_20cm_2B_op8_D4", is_20cm & (cand["streak"] == 2) & (cand["next_open_pct"] <= 0.08), "D4", True, 4),
        ("A2_20cm_2B_op5_MA5", is_20cm & (cand["streak"] == 2) & (cand["next_open_pct"] <= 0.05), "MA5_D5", True, 4),
        ("A2_20cm_2B_amt5_D4", is_20cm & (cand["streak"] == 2) & (cand["amt_yi"] >= 5.0) & (cand["next_open_pct"] <= 0.08), "D4", True, 4),
        ("A2_20cm_1B_amt5_op5", is_20cm & (cand["streak"] == 1) & (cand["amt_yi"] >= 5.0) & (cand["next_open_pct"] <= 0.05), "D4", True, 4),
        ("A2_20cm_1B_250H_amt5", is_20cm & (cand["is_zt"]) & (cand["broke_250d"]) & (cand["amt_yi"] >= 5.0) & (cand["next_open_pct"] <= 0.05), "D4", True, 4),
        ("A2_20cm_1B_earlySeal_amt5", is_20cm & (cand["is_zt"]) & (cand["first_seal_time"].fillna("999999") <= "103000") & (cand["amt_yi"] >= 5.0) & (cand["next_open_pct"] <= 0.06), "D4", True, 4),
        ("A2_20cm_1B_to_Dip_Buy", is_20cm & (cand["prev_is_zt"]) & (cand["ret_1d"] <= 0.0) & (cand["amt_yi"] >= 5.0), "D4", True, 4),
        ("A2_20cm_N_2ndWave_ZT", is_20cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["zt_prev_1_5d"] >= 1) & (cand["amt_yi"] >= 5.0), "D4", True, 4),
        ("A2_20cm_N_2ndSurge12", is_20cm & (cand["ret_1d"] >= 0.12) & (~cand["prev_is_zt"]) & (cand["zt_cnt_15d"] >= 2) & (cand["amt_yi"] >= 5.0), "D4", True, 4),
        ("A2_20cm_250H_Surge10_amt10", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["broke_250d"]) & (cand["amt_yi"] >= 10.0) & (cand["next_open_pct"] <= 0.05), "MA5_D5", True, 5),
        ("A2_20cm_250H_Surge10_amt10_D5", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["broke_250d"]) & (cand["amt_yi"] >= 10.0) & (cand["next_open_pct"] <= 0.05), "D5", True, 5),
        ("A2_20cm_InstLHB_Surge10", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (cand["amt_yi"] >= 5.0), "D4", True, 4),
        ("A2_20cm_InstLHB_Surge10_MA5", is_20cm & (cand["ret_1d"] >= 0.10) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (cand["amt_yi"] >= 5.0), "MA5_D5", True, 4),

        # --- ARCHETYPE 3: 30cm BSE ---
        ("A3_BJ_30cm_1B_all", is_bj & (cand["is_zt"]), "D4", False, 4),
        ("A3_BJ_30cm_1B_amt1", is_bj & (cand["is_zt"]) & (cand["amt_yi"] >= 1.0), "D4", False, 4),
        ("A3_BJ_30cm_Surge15_amt1", is_bj & (cand["ret_1d"] >= 0.15) & (cand["amt_yi"] >= 1.0) & (cand["amt_ratio20"] >= 2.0), "D4", False, 4),
        ("A3_BJ_30cm_2B", is_bj & (cand["streak"] >= 2), "D4", False, 4),

        # --- ARCHETYPE 4: HARD EVENT / M&A / LOW-PRICE REVERSAL ---
        ("A4_MA_Notice_ZT", (cand["has_ma_3d"]) & (cand["is_zt"]) & (cand["next_open_pct"] <= 0.06), "D4", False, 4),
        ("A4_LowPx5_250H_ZT", (cand["board"].isin(["SZ10", "SH10"])) & (cand["close"] <= 5.0) & (cand["is_zt"]) & (cand["broke_250d"]), "D4", True, 4),
        ("A4_LowPx5_Amt5_ZT", (cand["board"].isin(["SZ10", "SH10"])) & (cand["close"] <= 5.0) & (cand["is_zt"]) & (cand["amt_yi"] >= 5.0), "D4", True, 4),
        ("A4_LowPx6_1stBreak_Vol2", is_10cm & (cand["close"] <= 6.0) & (cand["is_zt"]) & (cand["amt_ratio20"] >= 2.5) & (cand["next_open_pct"] <= 0.05), "D4", True, 4),

        # --- ARCHETYPE 5: BIG TURNOVER INST/YOUZI TREND ---
        ("A5_10cm_InstLHB05_ZT", is_10cm & (cand["is_zt"]) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (cand["next_open_pct"] <= 0.06), "D4", True, 4),
        ("A5_10cm_InstLHB10_ZT", is_10cm & (cand["is_zt"]) & (cand["lhb_inst_net_yi"].fillna(0) >= 1.0) & (cand["next_open_pct"] <= 0.06), "D4", True, 4),
        ("A5_All_InstLHB05_250H", (cand["ret_1d"] >= 0.09) & (cand["lhb_inst_net_yi"].fillna(0) >= 0.5) & (cand["broke_250d"]), "MA5_D5", True, 4),
        ("A5_10cm_Big20_250H_ZT", is_10cm & (cand["is_zt"]) & (cand["amt_yi"] >= 20.0) & (cand["broke_250d"]) & (cand["next_open_pct"] <= 0.06), "D4", True, 4),
        ("A5_20cm_Big20_Surge8_MA5", is_20cm & (cand["ret_1d"] >= 0.08) & (cand["amt_yi"] >= 20.0) & (cand["broke_60d"]), "MA5_D5", True, 5),

        # --- ARCHETYPE 6: AVOID SEVERE MOVEMENT / BROKEN-BOARD N-SHAPE ---
        ("A6_10cm_T2ZT_T1Pause_T0ZT", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_is_zt"]) & (cand["next_open_pct"] <= 0.055), "D4", True, 4),
        ("A6_10cm_T2ZT_T1Dip_T0ZT", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_is_zt"]) & (cand["prev_ret_1d"] < 0) & (cand["next_open_pct"] <= 0.055), "D4", True, 4),
        ("A6_10cm_2B_Pause_ZT", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev2_streak"] >= 2) & (cand["next_open_pct"] <= 0.055), "D4", True, 4),
        ("A6_10cm_Fanbao_5d_amt5", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["zt_prev_1_5d"] >= 1) & (cand["amt_yi"] >= 5.0), "D4", True, 4),
        ("A6_10cm_Fanbao_5d_amt10", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["zt_prev_1_5d"] >= 1) & (cand["amt_yi"] >= 10.0), "D4", True, 4),
        ("A6_10cm_AvoidSev_N_amt5", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["zt_cnt_15d"] >= 3) & (cand["max_streak_10d"] <= 2) & (cand["amt_yi"] >= 5.0), "D4", True, 4),
        ("A6_10cm_AvoidSev_N_amt10", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["zt_cnt_15d"] >= 3) & (cand["max_streak_10d"] <= 2) & (cand["amt_yi"] >= 10.0), "D4", True, 4),
        ("A6_10cm_AvoidSev_N_SZ_amt5", is_sz10 & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["zt_cnt_15d"] >= 3) & (cand["max_streak_10d"] <= 2) & (cand["amt_yi"] >= 5.0), "D4", True, 4),
        ("A6_10cm_HiMom_No3B_amt10", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["ret_20d"] >= 0.40) & (cand["max_streak_10d"] <= 2) & (cand["amt_yi"] >= 10.0), "D4", True, 4),
        ("A6_10cm_HiMom_No3B_MA5", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["ret_20d"] >= 0.40) & (cand["max_streak_10d"] <= 2) & (cand["amt_yi"] >= 10.0), "MA5_D5", True, 4),
        # Also check "Anti-Nuclear" simple version without curve-fit thresholds (just prev_ret <= -0.05 & zt_cnt_20d>=3 & amt>=10)
        ("A6_10cm_AntiNuc_Simple10", is_10cm & (cand["is_zt"]) & (~cand["prev_is_zt"]) & (cand["prev_ret_1d"] <= -0.05) & (cand["zt_cnt_20d"] >= 3) & (cand["amt_yi"] >= 10.0), "D4", True, 4),
    ]

    summary_rows = []
    for rname, mask, exit_mode, use_reg, cooldown in rules:
        sub = cand[mask].copy()
        if use_reg:
            sub = sub[~sub["reg_blocked"]]
        else:
            sub = sub[~sub["halt_only"]]
        sub = sub.sort_values(["next_date", "amt_yi"], ascending=[True, False])

        trades = []
        last_d = {}
        for _, r in sub.iterrows():
            tk, ed, c6, bd = r["ticker"], r["next_date"], r["code"], r["board"]
            if tk in last_d and (date_pos[ed] - date_pos[last_d[tk]]) < cooldown:
                continue
            gt = g_map[tk]
            idxs = gt.index[gt["date_str"] == ed].tolist()
            if not idxs:
                continue
            ei = idxs[0]
            ret, ex_d, ex_rs = simulate_exit(gt, ei, exit_mode, idx_maps, severe_resets, c6, bd)
            last_d[tk] = ed
            trades.append({
                "code": c6, "ticker": tk, "name": r["name"], "board": bd,
                "signal_date": r["date_str"], "entry_date": ed,
                "entry_open_pct": round(float(r["next_open_pct"]) * 100.0, 2),
                "amt_yi": round(float(r["amt_yi"]), 2),
                "exit_date": ex_d, "exit_reason": ex_rs, "net030": ret,
            })
        tdf = pd.DataFrame(trades)
        s_1_6 = eval_stats(tdf[tdf["entry_date"] < "2026-07-01"], hs300) if len(tdf) else {"n": 0}
        s_7_12 = eval_stats(tdf[tdf["entry_date"] >= "2026-07-01"], hs300) if len(tdf) else {"n": 0}
        s_10_12 = eval_stats(tdf[tdf["entry_date"] >= "2026-10-01"], hs300) if len(tdf) else {"n": 0}
        s_11_12 = eval_stats(tdf[tdf["entry_date"] >= "2026-11-01"], hs300) if len(tdf) else {"n": 0}

        summary_rows.append({
            "rule": rname, "exit": exit_mode, "reg": use_reg,
            "n_1_6": s_1_6.get("n", 0), "w_1_6": s_1_6.get("win"), "avg_1_6": s_1_6.get("avg030"),
            "n_7_12": s_7_12.get("n", 0), "w_7_12": s_7_12.get("win"), "avg_7_12": s_7_12.get("avg030"), "ew_m_7_12": s_7_12.get("ew_m"), "ss_m_7_12": s_7_12.get("ss_m"),
            "n_10_12": s_10_12.get("n", 0), "w_10_12": s_10_12.get("win"), "avg_10_12": s_10_12.get("avg030"), "med_10_12": s_10_12.get("med030"),
            "ew_m_10_12": s_10_12.get("ew_m"), "ew_x_10_12": s_10_12.get("ew_x"), "ss_m_10_12": s_10_12.get("ss_m"), "ss_x_10_12": s_10_12.get("ss_x"), "ss_mdd_10_12": s_10_12.get("ss_mdd"),
            "n_11_12": s_11_12.get("n", 0), "w_11_12": s_11_12.get("win"), "avg_11_12": s_11_12.get("avg030"), "ew_m_11_12": s_11_12.get("ew_m"), "ew_x_11_12": s_11_12.get("ew_x"), "ss_m_11_12": s_11_12.get("ss_m"), "ss_x_11_12": s_11_12.get("ss_x"),
        })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(f"{OUT}/step2_sweep_results.csv", index=False)
    print(f"[Sweep Done in {time.time()-t0:.1f}s] Total rules tested={len(res_df)}\n")
    cols_show = ["rule", "n_1_6", "w_1_6", "avg_1_6", "n_7_12", "w_7_12", "avg_7_12", "n_10_12", "w_10_12", "avg_10_12", "ew_m_10_12", "ss_m_10_12", "n_11_12", "w_11_12", "avg_11_12", "ew_m_11_12", "ss_m_11_12"]
    print(res_df.sort_values(["avg_11_12", "avg_10_12"], ascending=False)[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
