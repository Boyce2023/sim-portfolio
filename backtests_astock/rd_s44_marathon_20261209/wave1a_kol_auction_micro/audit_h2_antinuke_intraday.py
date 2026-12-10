#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_h2_antinuke_intraday.py — Wave 1A H2 audit: H2a market max dt_streak / 2nd dt wave & H2b intraday sector low-board vs high-dragon sell."""
from __future__ import annotations
import pickle, sqlite3, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
SIM = OUT_DIR.parent.parent.parent
C_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
ATT_DIR = SIM / "backtests_astock/rd_s42_capital_attention_all11_20261209"
YF_DIR = SIM / "backtests_astock/rd_s4_20cm_yield0925_fusion_20261204"
for p in (OUT_DIR, SIM / "scripts", C_DIR, ATT_DIR, YF_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import _w1a_common as wc  # noqa: E402


def build_daily_dt_regime(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    """Compute daily market max dt_streak, dt counts, pry-open flags, and 2nd-wave dt clearance."""
    valid = (~df["is_st"].astype(bool)) & (df["listed_days"] > 5) & (~df["name"].astype(str).str.contains("退", na=False))
    vdf = df[valid]
    dm = vdf.groupby("date").agg(
        mkt_n=("code6", "count"),
        mkt_zt=("is_zt", "sum"),
        mkt_dt=("is_dt", "sum"),
        mkt_max_zt_stk=("streak", "max"),
        mkt_max_dt_stk=("dt_streak", "max"),
        mkt_dt2p=("dt_streak", lambda x: int((x >= 2).sum())),
        mkt_dt3p=("dt_streak", lambda x: int((x >= 3).sum())),
        mkt_dt4p=("dt_streak", lambda x: int((x >= 4).sum())),
    ).sort_index().reset_index()

    # Check 09:25 pry-open of yesterday's dt_streak>=3 and >=4 stocks (strictly 09:25 PIT!)
    dt3_rows = vdf[vdf["t1_dt_streak"] >= 3]
    pried3_dts = set(dt3_rows.loc[~dt3_rows["open_dt"].astype(bool), "date"].unique())
    dt4_rows = vdf[vdf["t1_dt_streak"] >= 4]
    pried4_dts = set(dt4_rows.loc[~dt4_rows["open_dt"].astype(bool), "date"].unique())

    dm["t1_max_dt"] = dm["mkt_max_dt_stk"].shift(1).fillna(0).astype(int)
    dm["t2_max_dt"] = dm["mkt_max_dt_stk"].shift(2).fillna(0).astype(int)
    dm["t1_dt_cnt"] = dm["mkt_dt"].shift(1).fillna(0).astype(int)
    dm["t2_dt_cnt"] = dm["mkt_dt"].shift(2).fillna(0).astype(int)
    dm["t1_dt3p"] = dm["mkt_dt3p"].shift(1).fillna(0).astype(int)
    dm["t1_dt4p"] = dm["mkt_dt4p"].shift(1).fillna(0).astype(int)
    dm["t_dt3_open_pried"] = dm["date"].isin(pried3_dts)
    dm["t_dt4_open_pried"] = dm["date"].isin(pried4_dts)

    # Peak shrink on T-1: T-2 had max_dt>=3, and T-1 dt_cnt shrank <=0.5x (or max_dt dropped)
    dm["t1_dt3_peak_shrink"] = (dm["t2_max_dt"] >= 3) & ((dm["t1_dt_cnt"] <= dm["t2_dt_cnt"] * 0.5) | (dm["t1_max_dt"] < dm["t2_max_dt"]))
    # Rolling 3-day max of t1_max_dt (i.e. max_dt in T-3..T-1)
    dm["t1_3d_max_dt"] = dm["t1_max_dt"].rolling(3, min_periods=1).max().astype(int)

    # Second limit-down wave after tide-ebbing pause (Fat Hedgehog):
    # Wave event day = (mkt_dt >= 15) or (mkt_max_dt_stk >= 2). Pause = mkt_dt < 8 for >=2 consecutive days.
    dt_arr = dm["mkt_dt"].to_numpy(int)
    mdt_arr = dm["mkt_max_dt_stk"].to_numpy(int)
    wave_day = (dt_arr >= 15) | (mdt_arr >= 2)
    wave2_t1 = np.zeros(len(dm), dtype=bool)
    wave1_t1 = np.zeros(len(dm), dtype=bool)
    for i in range(1, len(dm)):
        j = i - 1  # T-1
        if not wave_day[j]:
            continue
        # Look back up to 15 days from j-1 to see if there was a prior wave separated by >=2 calm days (dt < 8)
        saw_calm = 0
        has_prior_wave = False
        for k in range(j - 1, max(-1, j - 16), -1):
            if wave_day[k]:
                if saw_calm >= 2:
                    has_prior_wave = True
                    break
                saw_calm = 0
            elif dt_arr[k] < 8:
                saw_calm += 1
            else:
                saw_calm = 0
        if has_prior_wave:
            wave2_t1[i] = True
        else:
            wave1_t1[i] = True
    dm["t1_wave1_dt"] = wave1_t1
    dm["t1_wave2_dt"] = wave2_t1
    # 1..3d post window flags (known by T-1 close)
    dm["post3d_maxdt3"] = pd.Series(dm["t1_max_dt"] >= 3).rolling(3, min_periods=1).max().astype(bool)
    dm["post3d_maxdt4"] = pd.Series(dm["t1_max_dt"] >= 4).rolling(3, min_periods=1).max().astype(bool)
    dm["post3d_shrink"] = dm["t1_dt3_peak_shrink"].rolling(3, min_periods=1).max().astype(bool)
    dm["post3d_wave2"] = dm["t1_wave2_dt"].rolling(3, min_periods=1).max().astype(bool)
    dm["post3d_wave1"] = dm["t1_wave1_dt"].rolling(3, min_periods=1).max().astype(bool)
    return dm, {"pried3": pried3_dts, "pried4": pried4_dts}


def run_h2a_audit(df: pd.DataFrame, dm: pd.DataFrame, idx_maps: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """H2a: Individual 3/4-DT pry-open + broken-dragon timing + S4.3 all-9 strategy timing."""
    hs_map = idx_maps["sh000300"]
    df_m = df.merge(
        dm[["date", "t1_max_dt", "t2_max_dt", "t1_dt_cnt", "t1_dt3p", "t1_dt4p",
            "t_dt3_open_pried", "t_dt4_open_pried", "t1_dt3_peak_shrink", "t1_3d_max_dt",
            "t1_wave1_dt", "t1_wave2_dt", "post3d_maxdt3", "post3d_maxdt4", "post3d_shrink",
            "post3d_wave2", "post3d_wave1"]],
        on="date", how="left"
    )
    # 1. Individual 3-DT / 4-DT extreme anti-nuke (strictly 09:25 buyable open > dt_px)
    is_1020 = df_m["code6"].str.startswith(("00", "60", "30", "68"))
    base_an = is_1020 & (~df_m["is_st"].astype(bool)) & (~df_m["t1_is_st"].astype(bool)) & (df_m["t1_listed_days"] > 20) & (~df_m["open_zt"].astype(bool)) & (~df_m["open_dt"].astype(bool)) & df_m["d2_ret"].notna()
    df_m["hs_d2"] = wc.calc_hs300_ret(df_m["t1_date"], df_m["d2_exdt"], hs_map)
    df_m["hs_d5"] = wc.calc_hs300_ret(df_m["t1_date"], df_m["d5_exdt"], hs_map)

    an_rules = [
        ("Self_DT>=2_ALL", base_an & (df_m["t1_dt_streak"] >= 2)),
        ("Self_DT>=3_ALL", base_an & (df_m["t1_dt_streak"] >= 3)),
        ("Self_DT>=4_ALL", base_an & (df_m["t1_dt_streak"] >= 4)),
        ("Self_DT>=3_HD3(maxStk20>=3)", base_an & (df_m["t1_dt_streak"] >= 3) & (df_m["t1_max_streak_20d"] >= 3)),
        ("Self_DT>=3_HD4(maxStk20>=4)", base_an & (df_m["t1_dt_streak"] >= 3) & (df_m["t1_max_streak_20d"] >= 4)),
        ("Self_DT>=4_HD3(maxStk20>=3)", base_an & (df_m["t1_dt_streak"] >= 4) & (df_m["t1_max_streak_20d"] >= 3)),
        ("Self_DT>=3_Gap>=-5%", base_an & (df_m["t1_dt_streak"] >= 3) & (df_m["open_ret"] >= -0.05)),
        ("Self_DT>=3_DeepPry(<-5%)", base_an & (df_m["t1_dt_streak"] >= 3) & (df_m["open_ret"] < -0.05)),
    ]
    an_rows = []
    for nm, m in an_rules:
        for rc, hc, ht in [("d2_ret", "hs_d2", "D2"), ("d5_ret", "hs_d5", "D5")]:
            for pn, lo, hi in wc.PERIODS_4:
                pm = (df_m["date"] >= lo) & (df_m["date"] <= hi)
                an_rows.append(wc.eval_d15(df_m[m & pm], rc, hc, f"{ht}|{nm}", pn))

    # 2. Broken High-Dragon Pool (10cm max_streak_20d>=3, T-1 not zt, within 5d of zt, amt>=5yi) under H2a regimes
    is_10 = df_m["code6"].str.startswith(("00", "60"))
    # Compute t1_days_since_last_zt quickly via zt_cnt or simple flag: use t1_is_zt or 5d zt
    zt_5d_flag = df_m.groupby("code6", sort=False)["is_zt"].rolling(5, min_periods=1).max().shift(1).to_numpy() > 0
    brk = is_10 & base_an & (df_m["t1_max_streak_20d"] >= 3) & (~df_m["t1_is_zt"].astype(bool)) & zt_5d_flag & (df_m["t1_amt_yi"] >= 5.0) & df_m["open_ret"].between(-0.055, 0.045)
    regimes = [
        ("ALL_DAYS", np.ones(len(df_m), dtype=bool)),
        ("T1_MaxDT==0", df_m["t1_max_dt"].to_numpy() == 0),
        ("T1_MaxDT>=2", df_m["t1_max_dt"].to_numpy() >= 2),
        ("T1_MaxDT>=3", df_m["t1_max_dt"].to_numpy() >= 3),
        ("T1_MaxDT>=4", df_m["t1_max_dt"].to_numpy() >= 4),
        ("Post3d_MaxDT>=3", df_m["post3d_maxdt3"].to_numpy(bool)),
        ("Post3d_MaxDT>=4", df_m["post3d_maxdt4"].to_numpy(bool)),
        ("DT3_0925_OpenPried", df_m["t_dt3_open_pried"].to_numpy(bool)),
        ("DT4_0925_OpenPried", df_m["t_dt4_open_pried"].to_numpy(bool)),
        ("T1_DT3_PeakShrink", df_m["t1_dt3_peak_shrink"].to_numpy(bool)),
        ("Post3d_DT3_Shrink", df_m["post3d_shrink"].to_numpy(bool)),
        ("T1_Wave1_DT(>=15or2b)", df_m["t1_wave1_dt"].to_numpy(bool)),
        ("T1_Wave2_DT(2ndClear)", df_m["t1_wave2_dt"].to_numpy(bool)),
        ("Post3d_Wave1_DT", df_m["post3d_wave1"].to_numpy(bool)),
        ("Post3d_Wave2_DT", df_m["post3d_wave2"].to_numpy(bool)),
    ]
    brk_rows = []
    for rnm, rm in regimes:
        for pn, lo, hi in wc.PERIODS_4:
            pm = (df_m["date"] >= lo) & (df_m["date"] <= hi)
            brk_rows.append(wc.eval_d15(df_m[brk & rm & pm], "d2_ret", "hs_d2", f"BrkHD3_D2|{rnm}", pn))

    # 3. Active S4.3 Live strategies under H2a regimes!
    b = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d80 = b["df80_9"].copy()
    d80["date"] = d80["buy_date"].astype(str).str[:10]
    d80["code6"] = d80["code6"].astype(str).str.zfill(6)
    d80 = d80.merge(dm, on="date", how="left")
    d80 = d80.merge(df[["date", "code6", "t1_date"]], on=["date", "code6"], how="left")
    d80["hs_ret"] = wc.calc_hs300_ret(d80["t1_date"].fillna(d80["t0_date"].astype(str).str[:10]), d80["exit_date"].astype(str).str[:10], hs_map)
    d80["gross_ret"] = d80["net_ret"].astype(float) + 0.0080

    s4_rows = []
    for s_tag, sm in [("ALL_S43", pd.Series(True, index=d80.index)),
                      ("10cm_1to4", d80["sid"].isin(["s_1to2", "s_2to3", "s_3to4", "s_4to5"])),
                      ("s_high_fg", d80["sid"].isin(["s_high", "s_fangong"])),
                      ("20cm_3leg", d80["sid"].isin(["s_20cm_l1_lowopen", "s_20cm_l2_inst", "s_20cm_l4_v11"]))]:
        for rnm, col_expr in [
            ("ALL", pd.Series(True, index=d80.index)),
            ("T1_MaxDT>=3", d80["t1_max_dt"].fillna(0) >= 3),
            ("T1_MaxDT>=4", d80["t1_max_dt"].fillna(0) >= 4),
            ("Post3d_MaxDT>=3", d80["post3d_maxdt3"].fillna(False)),
            ("DT3_OpenPried", d80["t_dt3_open_pried"].fillna(False)),
            ("Post3d_Shrink", d80["post3d_shrink"].fillna(False)),
            ("T1_Wave1_DT", d80["t1_wave1_dt"].fillna(False)),
            ("T1_Wave2_DT", d80["t1_wave2_dt"].fillna(False)),
            ("Post3d_Wave1_DT", d80["post3d_wave1"].fillna(False)),
            ("Post3d_Wave2_DT", d80["post3d_wave2"].fillna(False)),
        ]:
            for pn, lo, hi in wc.PERIODS_4:
                pm = (d80["date"] >= lo) & (d80["date"] <= hi)
                s4_rows.append(wc.eval_d15(d80[sm & col_expr & pm], "gross_ret", "hs_ret", f"{s_tag}|{rnm}", pn, rank_col="score"))
    return pd.DataFrame(an_rows), pd.DataFrame(brk_rows), pd.DataFrame(s4_rows)


def run_h2b_intraday(df: pd.DataFrame, idx_maps: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """H2b: Intraday same-sector low-board surge vs unsealed/stagnant high-dragon sell at 10:30/13:30/14:00."""
    # 1. PIT SW2 map (code6 -> list of (start_date, sw2))
    sw = pq.read_table(wc.SW_PQ).to_pandas()
    sw["code6"] = sw["code"].astype(str).str.zfill(6)
    sw = sw[sw["sw2"].notna()].sort_values(["code6", "start_date"])
    sw_latest_21 = sw[sw["is_sw2021"].astype(bool)].drop_duplicates("code6", keep="last").set_index("code6")["sw2"].to_dict()
    # Strictly PIT lookup by start_date <= date (using sw2 when is_sw2021, fallback sw_latest_21 for pre-2021)
    sw_recs: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in sw.itertuples(index=False):
        sw_recs[r.code6].append((str(r.start_date)[:10], str(r.sw2)))

    def get_sw2_pit(c6: str, dt: str) -> str:
        recs = sw_recs.get(c6)
        if not recs:
            return "UNK"
        ans = "UNK"
        for sd, nm in recs:
            if sd <= dt:
                ans = nm
            else:
                break
        return ans if ans != "UNK" else sw_latest_21.get(c6, "UNK")

    # 2. Load zt_micro_tape_5y_pit.db for intraday 1b counts by plate_name & SW2, and T-1 plate_name
    con = sqlite3.connect(f"file:{wc.ZT_DB}?mode=ro", uri=True)
    zt_df = pd.read_sql_query(
        "SELECT trade_date as date, sec_code as code6, first_seal_time, board_count, plate_name FROM zt_micro_tape", con
    )
    con.close()
    zt_df["date"] = zt_df["date"].astype(str).str[:10]
    zt_df["code6"] = zt_df["code6"].astype(str).str.zfill(6)
    zt_df["hhmm"] = zt_df["first_seal_time"].astype(str).str.slice(0, 5).str.replace(":", "", regex=False)
    zt_df["sw2"] = [get_sw2_pit(c, d) for c, d in zip(zt_df["code6"], zt_df["date"])]

    # Precompute daily first-board counts by cutoff (1030, 1330, 1400) for SW2, plate_name, and market
    fb = zt_df[zt_df["board_count"] == 1].copy()
    cut_counts = {}
    for cut in ("1030", "1330", "1400"):
        sub_fb = fb[fb["hhmm"] <= cut]
        sw_cnt = sub_fb.groupby(["date", "sw2"])["code6"].nunique().to_dict()
        pl_cnt = sub_fb.groupby(["date", "plate_name"])["code6"].nunique().to_dict()
        mk_cnt = sub_fb.groupby("date")["code6"].nunique().to_dict()
        cut_counts[cut] = (sw_cnt, pl_cnt, mk_cnt)

    # Map T-1 plate_name per (code6, date) using last zt_micro_tape appearance strictly before date
    zt_by_c = zt_df.sort_values(["code6", "date"])
    c_plates: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in zt_by_c.itertuples(index=False):
        c_plates[r.code6].append((r.date, str(r.plate_name)))

    def get_t1_plate(c6: str, dt: str) -> str:
        arr = c_plates.get(c6)
        if not arr:
            return ""
        ans = ""
        for d_z, pl in arr:
            if d_z < dt:
                ans = pl
            else:
                break
        return ans

    # 3. Load 5m bars
    m5 = pq.read_table(wc.M5_PQ, columns=["date", "c6", "hhmm", "open", "high", "close"]).to_pandas()
    m5["date"] = m5["date"].astype(str).str[:10]
    m5["c6"] = m5["c6"].astype(str).str.zfill(6)
    m5 = m5.sort_values(["date", "c6", "hhmm"])
    # Precompute for 1030, 1330, 1400: close_cut and max_high_upto_cut
    m5_cuts = {}
    for cut in ("1030", "1330", "1400"):
        sub_m = m5[m5["hhmm"] <= cut]
        agg = sub_m.groupby(["date", "c6"], as_index=False).agg(
            c_cut=("close", "last"), h_cut=("high", "max"), o_0935=("open", "first")
        )
        m5_cuts[cut] = agg.set_index(["date", "c6"]).to_dict("index")

    # 4. Build lookup from daily panel
    all_dts = sorted(df["date"].unique())
    d2i = {d: i for i, d in enumerate(all_dts)}
    df_key = df.set_index(["date", "code6"])

    # Pool A: Active S4.3 high-board trades (s_3to4, s_4to5, s_high), ALL hold days buy_date < dt <= exit_date
    b = pickle.load(open(C_DIR / "_cache/s41_11strat_datasets.pkl", "rb"))
    d80 = b["df80_9"].copy()
    d80 = d80[d80["sid"].isin(["s_3to4", "s_4to5", "s_high"])].copy()
    d80["bd"] = d80["buy_date"].astype(str).str[:10]
    d80["ed"] = d80["exit_date"].astype(str).str[:10]
    d80["c6"] = d80["code6"].astype(str).str.zfill(6)

    ev_rows = []
    for tid, r in enumerate(d80.itertuples(index=False)):
        if r.bd not in d2i or r.ed not in d2i or (r.bd, r.c6) not in df_key.index:
            continue
        buy_ao = float(df_key.loc[(r.bd, r.c6), "adj_open"])
        if not np.isfinite(buy_ao) or buy_ao <= 0:
            continue
        i0, i1 = d2i[r.bd], d2i[r.ed]
        for k_i in range(i0 + 1, i1 + 1):
            dt = all_dts[k_i]
            if (dt, r.c6) not in df_key.index:
                continue
            row_d = df_key.loc[(dt, r.c6)]
            sw2_c = get_sw2_pit(r.c6, all_dts[k_i - 1])
            pl_c = get_t1_plate(r.c6, dt)
            for cut in ("1030", "1330", "1400"):
                bar = m5_cuts[cut].get((dt, r.c6))
                if not bar:
                    continue
                c_cut, h_cut = float(bar["c_cut"]), float(bar["h_cut"])
                zt_p, dt_p = float(row_d["zt_px"]), float(row_d["dt_px"])
                if c_cut <= dt_p + 0.005 or c_cut >= zt_p - 0.005:
                    continue  # limit-down locked or already ZT sealed at cutoff
                qfq_d = float(row_d["qfq_factor"])
                if qfq_d <= 0:
                    continue
                early_net = ((c_cut / qfq_d) / buy_ao) * (1.0 - 0.0080) - 1.0
                hold_net = float(r.net_ret)
                sw_cnt, pl_cnt, mk_cnt = cut_counts[cut]
                ev_rows.append({
                    "pool": "S43_High", "tid": tid, "sid": r.sid, "bd": r.bd, "dt": dt, "c6": r.c6,
                    "cut": cut, "early_net": early_net, "hold_net": hold_net, "diff": early_net - hold_net,
                    "dd_from_hi": c_cut / max(h_cut, 1e-4) - 1.0,
                    "below_open": c_cut < float(row_d["open"]),
                    "end_zt": bool(row_d["is_zt"]),
                    "sw2_1b": sw_cnt.get((dt, sw2_c), 0),
                    "plate_1b": pl_cnt.get((dt, pl_c), 0) if pl_c else 0,
                    "mkt_1b": mk_cnt.get(dt, 0),
                })

    # Pool B: All 5m-covered T-1 streak>=3 hold days (sell at 15:00 if non-ZT, or ZTRide93 if re-seals ZT!)
    m5_keys = set(zip(m5["date"], m5["c6"]))
    cand_m = (df["t1_streak"] >= 3) & df["t1_is_zt"].astype(bool) & (~df["is_st"].astype(bool)) & df["d2_ret"].notna()
    c_idx = np.flatnonzero(cand_m.to_numpy(bool))
    sel_mask = np.zeros(len(df), dtype=bool)
    for idx_r in c_idx:
        if (df["date"].iat[idx_r], df["code6"].iat[idx_r]) in m5_keys:
            sel_mask[idx_r] = True
    ztr, _ = wc.sim_ztride93_rows(df, sel_mask, idx_maps)
    for idx_r in np.flatnonzero(sel_mask):
        dt = str(df["date"].iat[idx_r])
        c6 = str(df["code6"].iat[idx_r])
        t1_dt = str(df["t1_date"].iat[idx_r])
        ao_d = float(df["adj_open"].iat[idx_r])
        qfq_d = float(df["qfq_factor"].iat[idx_r])
        zt_p, dt_p, op_d = float(df["zt_px"].iat[idx_r]), float(df["dt_px"].iat[idx_r]), float(df["open"].iat[idx_r])
        end_zt = bool(df["is_zt"].iat[idx_r])
        if end_zt:
            if not np.isfinite(ztr[idx_r]):
                continue
            hold_from_open = float(ztr[idx_r]) - 0.0080
        else:
            s_px = float(df["sell_px"].iat[idx_r])  # 15:00 close on dt (deferred only if limit-down on dt)
            hold_from_open = (s_px / ao_d) * (1.0 - 0.0080) - 1.0
        sw2_c = get_sw2_pit(c6, t1_dt) if t1_dt else "UNK"
        pl_c = get_t1_plate(c6, dt)
        for cut in ("1030", "1330", "1400"):
            bar = m5_cuts[cut].get((dt, c6))
            if not bar or abs(float(bar["o_0935"]) / max(op_d, 1e-4) - 1.0) > 0.03:
                continue
            c_cut, h_cut = float(bar["c_cut"]), float(bar["h_cut"])
            if c_cut <= dt_p + 0.005 or c_cut >= zt_p - 0.005:
                continue
            early_from_open = ((c_cut / qfq_d) / ao_d) * (1.0 - 0.0080) - 1.0
            sw_cnt, pl_cnt, mk_cnt = cut_counts[cut]
            ev_rows.append({
                "pool": "Mkt_3Bplus_5m", "tid": idx_r, "sid": "mkt_3b", "bd": t1_dt, "dt": dt, "c6": c6,
                "cut": cut, "early_net": early_from_open, "hold_net": hold_from_open, "diff": early_from_open - hold_from_open,
                "dd_from_hi": c_cut / max(h_cut, 1e-4) - 1.0,
                "below_open": c_cut < op_d, "end_zt": end_zt,
                "sw2_1b": sw_cnt.get((dt, sw2_c), 0),
                "plate_1b": pl_cnt.get((dt, pl_c), 0) if pl_c else 0,
                "mkt_1b": mk_cnt.get(dt, 0),
            })

    ev_df = pd.DataFrame(ev_rows)
    sum_rows = []
    for pool in ("S43_High", "Mkt_3Bplus_5m"):
        sp = ev_df[ev_df["pool"] == pool]
        for cut in ("1030", "1330", "1400"):
            sc = sp[sp["cut"] == cut]
            for lbl, m in [
                ("ALL_Unsealed", pd.Series(True, index=sc.index)),
                ("SW2_1b>=2", sc["sw2_1b"] >= 2),
                ("SW2_1b>=3", sc["sw2_1b"] >= 3),
                ("SW2_1b==0(Ctrl)", sc["sw2_1b"] == 0),
                ("Plate_1b>=2", sc["plate_1b"] >= 2),
                ("Plate_1b>=3", sc["plate_1b"] >= 3),
                ("SW2_1b>=2&DD>=3%", (sc["sw2_1b"] >= 2) & (sc["dd_from_hi"] <= -0.03)),
                ("SW2_1b==0&DD>=3%(Ctrl)", (sc["sw2_1b"] == 0) & (sc["dd_from_hi"] <= -0.03)),
                ("AnyDD>=3%", sc["dd_from_hi"] <= -0.03),
                ("BelowOpen&Mkt1b>=15", sc["below_open"] & (sc["mkt_1b"] >= 15)),
            ]:
                x = sc[m]
                sum_rows.append({
                    "pool": pool, "cut": cut, "rule": lbl, "n": len(x),
                    "early_avg%": round(x["early_net"].mean() * 100, 2) if len(x) else np.nan,
                    "hold_avg%": round(x["hold_net"].mean() * 100, 2) if len(x) else np.nan,
                    "diff_pp": round(x["diff"].mean() * 100, 2) if len(x) else np.nan,
                    "beat_hold%": round((x["diff"] > 0).mean() * 100, 1) if len(x) else np.nan,
                    "end_zt%": round(x["end_zt"].mean() * 100, 1) if len(x) else np.nan,
                })
    return pd.DataFrame(sum_rows), ev_df


def main() -> None:
    t0 = time.time()
    idx_maps = wc.load_index_maps()
    df, all_dts, _ = wc.load_sfc_panel()
    df = wc.attach_exits_and_lags(df)
    df = wc.attach_t1_rolling(df)
    print(f"[H2] Panel loaded in {time.time()-t0:.1f}s")

    dm, _ = build_daily_dt_regime(df)
    dm.to_csv(OUT_DIR / "h2a_daily_dt_regime_5y.csv", index=False)

    an_df, brk_df, s4_df = run_h2a_audit(df, dm, idx_maps)
    an_df.to_csv(OUT_DIR / "h2a_self_antinuke_4periods.csv", index=False)
    brk_df.to_csv(OUT_DIR / "h2a_brokendragon_timing_4periods.csv", index=False)
    s4_df.to_csv(OUT_DIR / "h2a_s43_timing_4periods.csv", index=False)

    h2b_sum, h2b_ev = run_h2b_intraday(df, idx_maps)
    h2b_sum.to_csv(OUT_DIR / "h2b_intraday_sell_summary.csv", index=False)
    h2b_ev.to_csv(OUT_DIR / "h2b_intraday_sell_events.csv", index=False)

    print("\n=== H2a: SELF 3/4-DT ANTI-NUKE (P5_ALL & CROSS-PERIOD) ===")
    print(an_df[an_df["period"] == "P5_ALL"][["rule", "days", "n", "avg_80%", "ew_80%", "ex300_80%", "win_80%", "top1_80%", "exTop3_80%"]].to_string(index=False))
    print("\n=== H2a: BROKEN HIGH-DRAGON TIMING (P5_ALL) ===")
    print(brk_df[brk_df["period"] == "P5_ALL"][["rule", "days", "n", "avg_80%", "ew_80%", "ex300_80%", "win_80%", "top1_80%", "exTop3_80%"]].to_string(index=False))
    print("\n=== H2a: ACTIVE S4.3 TIMING (ALL_S43 P5_ALL) ===")
    print(s4_df[(s4_df["period"] == "P5_ALL") & s4_df["rule"].str.startswith("ALL_S43")][["rule", "days", "n", "avg_80%", "ew_80%", "ex300_80%", "win_80%", "exTop3_80%"]].to_string(index=False))
    print("\n=== H2b: INTRADAY SECTOR LOW-BOARD VS HIGH-DRAGON SELL ===")
    print(h2b_sum.to_string(index=False))
    print(f"[H2] Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()




