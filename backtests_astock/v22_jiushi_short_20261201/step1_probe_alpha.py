#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Focused probe on alpha durability (ExTop3, IS/OOS, 2016-2021, CSI1000 1x-3x) and 2026-11-27 live case."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

assert "yfinance" not in sys.modules
ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
CDIR = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
W2B = SIM / "backtests_astock/inst_beta_20261127/astock_track/wave2b_fund_val_margin/_mmap/raw"
PB_PARQ = SIM / "backtests_astock/inst_beta_v4_refinery/s1_policy_bottom/w1_data_and_events/policy_bottom_daily_pit_2016_2026.parquet"
AD_PARQ = SIM / "data/cn_hk_price_db/a_daily.parquet"
TODAY_FEAT = SIM / "backtests_astock/inst_beta_20261127/monday_ib1_20261130/today_20261127_features.parquet"

COST_RT = 0.0030
IDX_COST_RT = 0.0005
MARGIN_RATE_YR = 0.06

dates = np.array([str(d) for d in np.load(CDIR / "dates.npy", allow_pickle=True)])
T, N = len(dates), len(np.load(CDIR / "tickers.npy", allow_pickle=True))
tickers = np.array([str(t) for t in np.load(CDIR / "tickers.npy", allow_pickle=True)])
codes = np.array([str(c).zfill(6) for c in np.load(CDIR / "codes.npy", allow_pickle=True)])
date_to_ti = {d: i for i, d in enumerate(dates)}

with open(W2B / "sw_vocab.json", encoding="utf-8") as f:
    sw_vocab = json.load(f)
sw1_names = np.array(sw_vocab["sw1"])
sw2_names = np.array(sw_vocab["sw2"])

has_trade = np.load(CDIR / "has_trade.npy")
tradable_T = np.load(CDIR / "tradable_T.npy")
is_st = np.load(CDIR / "is_st.npy")
days_listed = np.load(CDIR / "days_listed.npy")
adj_open = np.load(CDIR / "adj_open.npy")
adj_high = np.load(CDIR / "adj_high.npy")
adj_low = np.load(CDIR / "adj_low.npy")
adj_close = np.load(CDIR / "adj_close.npy")
close_raw = np.load(CDIR / "close_raw.npy")
prev_ac = np.load(CDIR / "prev_adj_close.npy")
r1 = np.load(CDIR / "r1.npy")
float_mv_yi = np.load(CDIR / "float_mv_yi.npy")
amt20_yi = np.load(CDIR / "amt20_yi.npy")
amt_ratio20 = np.load(CDIR / "amt_ratio20.npy")
dd60 = np.load(CDIR / "dd60.npy")
pos120 = np.load(CDIR / "pos120.npy")
ma20 = np.load(CDIR / "ma20.npy")
ma60 = np.load(CDIR / "ma60.npy")
sw1 = np.load(CDIR / "sw1.npy")
sw2 = np.load(CDIR / "sw2.npy")
f_heat = np.load(CDIR / "f_heat_inst_lead.npy")
f_us_scis = np.load(CDIR / "f_us_scis_20d.npy")
f_clean = np.load(CDIR / "f_clean_lockup.npy")
f_sw2_dd60 = np.load(CDIR / "f_sw2_dd60.npy")
upsh_1d = np.load(CDIR / "upsh_1d.npy")
gov_block = np.load(CDIR / "gov_block.npy")

ac_ff = pd.DataFrame(np.where(has_trade & (adj_close > 0), adj_close, np.nan)).ffill().to_numpy(np.float32)
ma5 = pd.DataFrame(ac_ff).rolling(5, min_periods=3).mean().to_numpy(np.float32)

is_bj_stk = np.array([t.endswith(".BJ") for t in tickers], dtype=bool)
is_kcb_stk = np.array([t[:3] in ("688", "689") for t in tickers], dtype=bool)
is_cyb_stk = np.array([t[:3] in ("300", "301", "302") for t in tickers], dtype=bool)
i_kcb20 = int(np.searchsorted(dates, "2019-07-22", side="left"))
i_cyb20 = int(np.searchsorted(dates, "2020-08-24", side="left"))
i_bj30 = int(np.searchsorted(dates, "2021-11-15", side="left"))

board_mat = np.zeros((T, N), dtype=np.int8)
board_mat[i_kcb20:, is_kcb_stk] = 1
board_mat[i_cyb20:, is_cyb_stk] = 1
board_mat[i_bj30:, is_bj_stk] = 2

lim_mat = np.full((T, N), 0.10, dtype=np.float32)
lim_mat[board_mat == 1] = 0.20
lim_mat[board_mat == 2] = 0.30
lim_mat[is_st & (board_mat == 0)] = 0.05

with np.errstate(divide="ignore", invalid="ignore"):
    op_ret = np.where(has_trade & (prev_ac > 0), adj_open / prev_ac - 1.0, np.nan).astype(np.float32)
zt_exact = has_trade & (r1 >= (lim_mat - 0.003)) & np.isfinite(r1)
dt_exact = has_trade & (r1 <= (-lim_mat + 0.003)) & np.isfinite(r1)
one_zt = has_trade & (np.abs(adj_high - adj_low) <= np.maximum(adj_high * 1e-4, 1e-4)) & (op_ret >= (lim_mat - 0.003))
one_dt = has_trade & (np.abs(adj_high - adj_low) <= np.maximum(adj_high * 1e-4, 1e-4)) & (op_ret <= (-lim_mat + 0.003))
buyable_open = tradable_T & has_trade & (~is_st) & (~one_zt) & (op_ret < (lim_mat - 0.003)) & np.isfinite(adj_open) & (adj_open > 0) & (np.abs(op_ret) <= lim_mat + 0.02)
sellable_open = tradable_T & has_trade & (~one_dt) & (op_ret > (-lim_mat + 0.003)) & np.isfinite(adj_open) & (adj_open > 0)
sellable_close = tradable_T & has_trade & (~one_dt) & (~dt_exact) & np.isfinite(adj_close) & (adj_close > 0)

pb = pd.read_parquet(PB_PARQ)
pb["date"] = pb["date"].astype(str).str[:10]
pb = pb.set_index("date").reindex(dates).reset_index()
pb["pre_ew_dd60"] = pb["ew_dd60"].shift(1).rolling(3, min_periods=1).min()
pb["pre_c3_dd60"] = pb["csi300_dd60"].shift(1).rolling(3, min_periods=1).min()
pb["res_5d"] = np.maximum(pb["me_t_is_rescue_1d"].fillna(0).rolling(5, min_periods=1).max(), pb["me_open_is_rescue_5d"].fillna(0))
pb["v3_max3"] = np.maximum(pb["v3_score_eod"].fillna(0), pb["v3_score_live"].fillna(0)).rolling(3, min_periods=1).max()

idx1000_open = pb["csi1000_open"].to_numpy(np.float64)
idx1000_close = pb["csi1000_close"].to_numpy(np.float64)
dt_objs = pd.to_datetime(dates)

def csi1000_lev_ret(ti_in: int, ti_out: int, out_at: str = "close", lev: float = 1.0) -> float:
    p_in = idx1000_open[ti_in]
    p_out = idx1000_close[ti_out] if out_at == "close" else idx1000_open[ti_out]
    if not (np.isfinite(p_in) and np.isfinite(p_out) and p_in > 0):
        return np.nan
    raw = p_out / p_in - 1.0
    cal_days = max(1, (dt_objs[ti_out] - dt_objs[ti_in]).days)
    fin = max(lev - 1.0, 0.0) * MARGIN_RATE_YR * (cal_days / 365.0)
    return float(lev * raw - fin - IDX_COST_RT)

def eval_exit(ti_in: int, j: int, mode: str):
    p_in = float(adj_open[ti_in, j])
    if not (p_in > 0 and np.isfinite(p_in)): return None
    out_at = "close"
    if mode == "H2_CLOSE": t_tgt = ti_in + 2
    elif mode == "H3_CLOSE": t_tgt = ti_in + 3
    elif mode == "H4_CLOSE": t_tgt = ti_in + 4
    elif mode == "H5_CLOSE": t_tgt = ti_in + 5
    elif mode == "TRAIL6_CLOSE":
        t_tgt = None; peak = float(adj_close[ti_in, j]) if has_trade[ti_in, j] else p_in
        for k in range(1, 9):
            tk = ti_in + k
            if tk >= T: return None
            if has_trade[tk, j]:
                c_tk = float(adj_close[tk, j]); peak = max(peak, c_tk)
                if c_tk <= peak * 0.94: t_tgt = tk; break
        if t_tgt is None: t_tgt = ti_in + 8
    elif mode == "TRAIL8_CLOSE":
        t_tgt = None; peak = float(adj_close[ti_in, j]) if has_trade[ti_in, j] else p_in
        for k in range(1, 9):
            tk = ti_in + k
            if tk >= T: return None
            if has_trade[tk, j]:
                c_tk = float(adj_close[tk, j]); peak = max(peak, c_tk)
                if c_tk <= peak * 0.92: t_tgt = tk; break
        if t_tgt is None: t_tgt = ti_in + 8
    elif mode == "MA5_CLOSE":
        t_tgt = None
        for k in range(1, 9):
            tk = ti_in + k
            if tk >= T: return None
            if has_trade[tk, j] and np.isfinite(ma5[tk, j]) and adj_close[tk, j] < ma5[tk, j]:
                t_tgt = tk; break
        if t_tgt is None: t_tgt = ti_in + 8
    else: raise ValueError(mode)
    if t_tgt >= T: return None
    for roll in range(10):
        tk = t_tgt + roll
        if tk >= T: return None
        if sellable_close[tk, j]:
            p_out = float(adj_close[tk, j])
            return (tk, "close", (p_out / p_in) * (1.0 - COST_RT) - 1.0)
    return None

def apply_cool(mask, s, e, cool=8):
    out, last = [], -999
    for ti in range(s, e):
        if mask[ti] and ti - last > cool:
            out.append(ti); last = ti
    return out

T_hist_end = date_to_ti["2026-11-27"]
# T0_TAPE (pure tape) vs T0_TAPE_PLUS (include star50 >= 4.0% to catch 2025-04-09, or keep pure)
m_tape = (((pb["chinext_cc_ret"] >= 0.035) | (pb["csi300_cc_ret"] >= 0.025) | (pb["csi1000_cc_ret"] >= 0.035))
          & (pb["up_ratio"] >= 0.82) & ((pb["pre_ew_dd60"] <= -0.06) | (pb["pre_c3_dd60"] <= -0.06))).to_numpy(bool)
m_tape_star = (((pb["chinext_cc_ret"] >= 0.035) | (pb["csi300_cc_ret"] >= 0.025) | (pb["csi1000_cc_ret"] >= 0.035) | (pb["star50_cc_ret"] >= 0.040))
               & (pb["up_ratio"] >= 0.82) & ((pb["pre_ew_dd60"] <= -0.06) | (pb["pre_c3_dd60"] <= -0.06))).to_numpy(bool)

tis_5y = apply_cool(m_tape, i_bj30, T_hist_end, 8)
tis_5y_star = apply_cool(m_tape_star, i_bj30, T_hist_end, 8)
tis_pre21 = apply_cool(m_tape, 60, i_bj30, 8)
print("tis_5y n=", len(tis_5y), "tis_5y_star n=", len(tis_5y_star), [dates[t] for t in tis_5y_star if t not in tis_5y])

def test_rule(tis, label, filter_fn, rank_fn, top_k=3, mode="H3_CLOSE"):
    wave_rows = []
    for t0 in tis:
        t1 = t0 + 1
        if t1 + 5 >= T: continue
        ok_t0 = has_trade[t0] & tradable_T[t0] & (~is_st[t0]) & (days_listed[t0] >= 20) & (close_raw[t0] >= 1.5) & buyable_open[t1]
        js = np.flatnonzero(ok_t0)
        cand = []
        for j in js:
            if filter_fn(t0, t1, j):
                sc = rank_fn(t0, t1, j)
                if np.isfinite(sc):
                    cand.append((sc, j))
        cand.sort(key=lambda x: x[0], reverse=True)
        chosen = [j for _, j in cand[:top_k]]
        if not chosen: continue
        rets = []
        idx1, idx15, idx2, idx3 = [], [], [], []
        for j in chosen:
            res = eval_exit(t1, j, mode)
            if res is not None:
                ti_out, out_at, nr = res
                rets.append(nr)
                idx1.append(csi1000_lev_ret(t1, ti_out, out_at, 1.0))
                idx15.append(csi1000_lev_ret(t1, ti_out, out_at, 1.5))
                idx2.append(csi1000_lev_ret(t1, ti_out, out_at, 2.0))
                idx3.append(csi1000_lev_ret(t1, ti_out, out_at, 3.0))
        if rets:
            wave_rows.append({
                "t0_date": dates[t0], "k": len(rets),
                "ret": float(np.mean(rets)),
                "i1": float(np.mean(idx1)), "i15": float(np.mean(idx15)),
                "i2": float(np.mean(idx2)), "i3": float(np.mean(idx3)),
            })
    w = pd.DataFrame(wave_rows)
    if w.empty:
        print(f"  {label}: EMPTY")
        return
    is_w = w[w["t0_date"] <= "2024-06-30"]
    oos_w = w[w["t0_date"] >= "2024-07-01"]
    s = w["ret"].sort_values(ascending=False)
    ex3 = s.iloc[3:].mean() if len(s) > 3 else np.nan
    s_i2 = w.loc[s.index[3:], "i2"].mean() if len(s) > 3 else np.nan
    s_i1 = w.loc[s.index[3:], "i1"].mean() if len(s) > 3 else np.nan
    print(f"  {label:38s} | nw={len(w):2d} k={w['k'].mean():.1f} | Mean={w['ret'].mean()*100:+5.2f}% Med={w['ret'].median()*100:+5.2f}% Win={(w['ret']>0).mean():.0%} | "
          f"IS={is_w['ret'].mean()*100 if len(is_w) else np.nan:+5.2f}%({len(is_w)}) OOS={oos_w['ret'].mean()*100 if len(oos_w) else np.nan:+5.2f}%({len(oos_w)}) | "
          f"Ex3={ex3*100:+5.2f}%(vs1x={(ex3-s_i1)*100:+5.2f}%,vs2x={(ex3-s_i2)*100:+5.2f}%) | "
          f"Beat1x={(w['ret']>w['i1']).mean():.0%}/{(w['ret']-w['i1']).mean()*100:+5.2f}% Beat1.5={(w['ret']>w['i15']).mean():.0%}/{(w['ret']-w['i15']).mean()*100:+5.2f}% Beat2x={(w['ret']>w['i2']).mean():.0%}/{(w['ret']-w['i2']).mean()*100:+5.2f}%")

print("\n=== PROBE 1: 20cm PROTOTYPES ON T0_TAPE (n=17) ===")
for mode in ["H2_CLOSE", "H3_CLOSE", "H5_CLOSE", "TRAIL6_CLOSE", "MA5_CLOSE"]:
    print(f"\n-- Mode: {mode} --")
    # 1. 20cm Amt>=2, dd60<=-20%, gap in [-3%, +8%], rank by r1_t0 Top3
    test_rule(tis_5y, "20cm_Amt2_DD20_Top3r1",
              lambda t0,t1,j: board_mat[t0,j]==1 and amt20_yi[t0,j]>=2.0 and r1[t0,j]>=0.05 and dd60[t0-1,j]<=-0.20 and -0.03 <= (adj_open[t1,j]/adj_close[t0,j]-1) < 0.08,
              lambda t0,t1,j: r1[t0,j], 3, mode)
    # 2. 20cm MidBig(50-300), dd60<=-20%, gap in [-3%, +8%], rank by r1_t0 Top3
    test_rule(tis_5y, "20cm_MB50-300_DD20_Top3r1",
              lambda t0,t1,j: board_mat[t0,j]==1 and 50<=float_mv_yi[t0,j]<=300 and r1[t0,j]>=0.05 and dd60[t0-1,j]<=-0.20 and -0.03 <= (adj_open[t1,j]/adj_close[t0,j]-1) < 0.08,
              lambda t0,t1,j: r1[t0,j], 3, mode)
    # 3. 20cm Amt>=5, dd60<=-20%, gap in [-3%, +8%], rank by r1_t0 Top3
    test_rule(tis_5y, "20cm_Amt5_DD20_Top3r1",
              lambda t0,t1,j: board_mat[t0,j]==1 and amt20_yi[t0,j]>=5.0 and r1[t0,j]>=0.05 and dd60[t0-1,j]<=-0.20 and -0.03 <= (adj_open[t1,j]/adj_close[t0,j]-1) < 0.08,
              lambda t0,t1,j: r1[t0,j], 3, mode)
    # 4. 20cm Amt>=2, dd60<=-15%, non-ZT BigYang(8-18%), gap in [-2%, +6%], rank by -dd60 or r1
    test_rule(tis_5y, "20cm_Amt2_BigYang_DD15_Top3r1",
              lambda t0,t1,j: board_mat[t0,j]==1 and amt20_yi[t0,j]>=2.0 and (not zt_exact[t0,j]) and r1[t0,j]>=0.08 and dd60[t0-1,j]<=-0.15 and -0.02 <= (adj_open[t1,j]/adj_close[t0,j]-1) < 0.06,
              lambda t0,t1,j: r1[t0,j], 3, mode)
    # 5. 20cm Amt>=2, Brok/Tech/Mainline, gap [-2%, +6%], rank by r1
    test_rule(tis_5y, "20cm_Amt2_TMT+Brok_DD15_Top3r1",
              lambda t0,t1,j: board_mat[t0,j]==1 and amt20_yi[t0,j]>=2.0 and sw1_names[sw1[t0,j]] in ("电子","计算机","通信","传媒","非银金融") and r1[t0,j]>=0.05 and dd60[t0-1,j]<=-0.15 and -0.02 <= (adj_open[t1,j]/adj_close[t0,j]-1) < 0.06,
              lambda t0,t1,j: r1[t0,j], 3, mode)
    # 6. 30cm Liq>=0.2, r1>=6%, gap [-3%, +10%], rank by r1_t0 Top3
    test_rule(tis_5y, "30cm_Liq0.2_Top3r1",
              lambda t0,t1,j: board_mat[t0,j]==2 and amt20_yi[t0,j]>=0.2 and r1[t0,j]>=0.06 and -0.03 <= (adj_open[t1,j]/adj_close[t0,j]-1) < 0.10,
              lambda t0,t1,j: r1[t0,j], 3, mode)
    # 7. 10cm Amt>=2, dd60<=-20%, gap [-2%, +5%], rank by r1 Top3
    test_rule(tis_5y, "10cm_Amt2_DD20_Top3r1",
              lambda t0,t1,j: board_mat[t0,j]==0 and amt20_yi[t0,j]>=2.0 and r1[t0,j]>=0.05 and dd60[t0-1,j]<=-0.20 and -0.02 <= (adj_open[t1,j]/adj_close[t0,j]-1) < 0.05,
              lambda t0,t1,j: r1[t0,j], 3, mode)

print("\n=== PROBE 2: PRE-2021 (2016-2021) LONG HISTORY CHECK (10cm & 20cm post-2019) ===")
test_rule(tis_pre21, "Pre21_10cm_Amt2_DD20_Top3r1_H3",
          lambda t0,t1,j: board_mat[t0,j]==0 and amt20_yi[t0,j]>=2.0 and r1[t0,j]>=0.05 and dd60[t0-1,j]<=-0.20 and -0.02 <= (adj_open[t1,j]/adj_close[t0,j]-1) < 0.05,
          lambda t0,t1,j: r1[t0,j], 3, "H3_CLOSE")
test_rule(tis_pre21, "Pre21_20cm(19-21)_Amt1_DD15_H3",
          lambda t0,t1,j: board_mat[t0,j]==1 and amt20_yi[t0,j]>=1.0 and r1[t0,j]>=0.05 and dd60[t0-1,j]<=-0.15 and -0.03 <= (adj_open[t1,j]/adj_close[t0,j]-1) < 0.08,
          lambda t0,t1,j: r1[t0,j], 3, "H3_CLOSE")

print("\n=== PROBE 3: 2026-11-27 LIVE SIGNAL -> 2026-11-30 OPEN -> 2026-12-01 CLOSE ===")
t0_27 = date_to_ti["2026-11-27"]
# Read 2026-11-27, 2026-11-30, 2026-12-01 from a_daily
pf = pq.ParquetFile(AD_PARQ)
chunks = []
for b in pf.iter_batches(batch_size=300000, columns=["date","ticker","open","high","low","close","adj_close","amount","qfq_factor"]):
    df = b.to_pandas()
    sub = df[df["date"] >= pd.Timestamp("2026-11-26")]
    if len(sub) > 0: chunks.append(sub)
ad_tail = pd.concat(chunks, ignore_index=True)
ad_tail["dt"] = ad_tail["date"].dt.strftime("%Y-%m-%d")
ad_tail["adj_open"] = ad_tail["open"] / ad_tail["qfq_factor"].replace(0, 1.0)
p27 = ad_tail[ad_tail["dt"]=="2026-11-27"].set_index("ticker")
p30 = ad_tail[ad_tail["dt"]=="2026-11-30"].set_index("ticker")
p01 = ad_tail[ad_tail["dt"]=="2026-12-01"].set_index("ticker")
common = p27.index.intersection(p30.index).intersection(p01.index)

tf = pd.read_parquet(TODAY_FEAT)
tf["ticker"] = np.where(tf["is_bj"], tf["c6"].astype(str).str.zfill(6) + ".BJ",
                        np.where(tf["c6"].astype(str).str.startswith(("60","68","689")), tf["c6"].astype(str).str.zfill(6) + ".SH", tf["c6"].astype(str).str.zfill(6) + ".SZ"))
tf_m = tf.set_index("ticker")

live_rows = []
for tk in common:
    if tk not in tf_m.index: continue
    r = tf_m.loc[tk]
    if bool(r["is_st"]) or float(r["list_days_t0"]) < 20 or float(p27.loc[tk, "close"]) < 1.5: continue
    r_t0 = float(r["ret_t0"])
    if not (np.isfinite(r_t0) and r_t0 >= 0.05): continue
    o30 = float(p30.loc[tk, "adj_open"])
    c27 = float(p27.loc[tk, "adj_close"])
    c01 = float(p01.loc[tk, "adj_close"])
    gap = o30 / c27 - 1.0
    lim = 0.20 if bool(r["is_20cm"]) else 0.10
    if gap >= lim - 0.003: continue
    ret_1130_1201 = (c01 / o30) * (1.0 - COST_RT) - 1.0
    j_idx = np.searchsorted(tickers, tk) if False else None
    # get dd60_pre from cache
    j = int(np.flatnonzero(tickers == tk)[0]) if (tickers == tk).any() else -1
    dd_p = float(dd60[t0_27 - 1, j]) if j >= 0 and np.isfinite(dd60[t0_27 - 1, j]) else np.nan
    live_rows.append({
        "ticker": tk, "board": "20cm" if bool(r["is_20cm"]) else "10cm",
        "fmv_yi": float(r["float_mv_yi"]), "amt20_yi": float(r["amt20_pre_yi"]),
        "r_t0": r_t0, "dd60_pre": dd_p, "gap_1130": gap, "ret_30o_01c": ret_1130_1201,
        "sw1": str(r["sw1"]),
    })
ldf = pd.DataFrame(live_rows)
print(f"2026-11-27 -> 11-30 open -> 12-01 close (CSI1000 11-27 close=5982.91, 11-30 close=6265.01, 12-01 close=6236.29):")
for nm, sub in [
    ("10cm_all(>=5%)", ldf[ldf["board"]=="10cm"]),
    ("20cm_all(>=5%)", ldf[ldf["board"]=="20cm"]),
    ("20cm_MB(50-300)", ldf[(ldf["board"]=="20cm") & (ldf["fmv_yi"]>=50) & (ldf["fmv_yi"]<=300)]),
    ("20cm_Amt2_DD20_Top3r1", ldf[(ldf["board"]=="20cm") & (ldf["amt20_yi"]>=2) & (ldf["dd60_pre"]<=-0.20) & (ldf["gap_1130"]>=-0.03) & (ldf["gap_1130"]<0.08)].sort_values("r_t0", ascending=False).head(3)),
    ("20cm_Amt2_Gap>9%(Trap)", ldf[(ldf["board"]=="20cm") & (ldf["amt20_yi"]>=2) & (ldf["gap_1130"]>=0.09)]),
]:
    if sub.empty:
        print(f"  {nm:24s}: EMPTY")
    else:
        print(f"  {nm:24s}: n={len(sub):3d} avg_gap={sub['gap_1130'].mean()*100:+.2f}% ret_30o_01c={sub['ret_30o_01c'].mean()*100:+.2f}% win={(sub['ret_30o_01c']>0).mean():.0%}")
        if len(sub) <= 5:
            print(sub[["ticker","board","fmv_yi","amt20_yi","r_t0","dd60_pre","gap_1130","ret_30o_01c","sw1"]].to_string(index=False))
