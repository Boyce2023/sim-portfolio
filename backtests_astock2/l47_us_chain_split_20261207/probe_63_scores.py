#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""probe_63_scores.py — Exact L4.1/B1 scoring of the 63 newly-unlocked V1|V2 US rows."""
from __future__ import annotations

import glob
import sqlite3
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD_DIR = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
W10_DIR = ROOT / "sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203"
W8_DIR = ROOT / "sim-portfolio/backtests_astock2/v34_cross_strategy_factor_coevolution_20261203/wave8_atomic_rebuild/track_a_zero_shell_rebuild"
L41_DIR = ROOT / "sim-portfolio/backtests_astock2/l41_spiral_resonance_sorting_exits_20261203"
for p in (str(PROD_DIR), str(W10_DIR), str(W8_DIR), str(L41_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

import check_newly_unlocked as cnu
from w10_common import CNINFO_DB, MAINLINE_PQ, RES_CACHE, STOCK_PQ, W8_CACHE, pwl
from l41_common import load_px_hub
from l41_theme_taxonomy import SUB_THEME_IDS, TOX_STRICT_RE

cutoff = "2026-12-02"
px = load_px_hub(cutoff)
cal, T, N, d2i, c2j = px["dates"], int(px["T"]), int(px["N"]), px["d2i"], px["c2m"]
ht, is_st, amt_yi = px["ht"], px["is_st"], px["amt_yi"]
mkt_amt = np.maximum(np.where(ht & (~is_st), amt_yi, 0.0).sum(axis=1, dtype=np.float64), 100.0).astype(np.float32)

u_v1 = cnu.load_us_custom(cal, cutoff, cnu.US_V1)
u_v2 = cnu.load_us_custom(cal, cutoff, cnu.US_V2)

npz_t = np.load(RES_CACHE / "stock_theme_pit_20261202.npz", allow_pickle=True)
stock_sw2 = npz_t["stock_sw2"][:T]
sw2_list = [str(x) for x in npz_t["sw2_list"]]
sub_mask = npz_t["sub_mask"][:T].astype(np.uint64)
npz_t.close()
arr_v1 = np.array([cnu.map_v1(s) for s in sw2_list], dtype=np.int8)
arr_v2 = np.array([cnu.map_v2(s) for s in sw2_list], dtype=np.int8)

W10C = ROOT / "sim-portfolio/backtests_astock2/v40_a1_plus_nested_rotation_20261203/_cache"
pts = sorted(glob.glob(str(W10C / "w10_feat_full_part*.parquet")))
w_df = pd.concat([pd.read_parquet(p, columns=["date","sig_ti","j","in_w8","ew_r5","csi300_dd120"]) for p in pts], ignore_index=True)
in_w8_grid = np.zeros((T, N), dtype=bool)
m_w8 = w_df["in_w8"].to_numpy() == 1
in_w8_grid[w_df["sig_ti"].to_numpy()[m_w8], w_df["j"].to_numpy()[m_w8]] = True
day_stats = w_df.drop_duplicates("sig_ti").set_index("sig_ti")[["ew_r5", "csi300_dd120"]].to_dict("index")
del w_df

# Extract full STOCK_PQ rows on the 43 target dates to compute exact intra_sw2_rk_r1
pf = pq.ParquetFile(STOCK_PQ)
all_rows = []
for rg_i in range(pf.num_row_groups):
    b = pf.read_row_group(rg_i, columns=["date","code6","name","mkt","is_st","listed_days","close","ret","ret_20d","ret_60d","dist_ma20","amt_20d_mean","turn_pct","lock_top10_pct","halt_10d","zdjk_active","reg_letter_10d","reg_risk_10d","lhb_inst_net_yi","lhb_lasa_buy_pct","fund_cnt"], use_threads=False).to_pandas()
    b = b[(b["date"] >= "2021-01-01") & (b["date"] <= cutoff) & b["mkt"].isin(["SH10","SZ10","20cm"])]
    if b.empty: continue
    ti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32); jj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    if not ok.any(): continue
    b = b.loc[ok]; ti, jj = ti[ok], jj[ok]
    s2 = stock_sw2[ti, jj]; c1 = np.where(s2 >= 0, arr_v1[np.maximum(s2, 0)], -1)
    m = (c1 >= 0) & (~in_w8_grid[ti, jj]) & (ti < T - 1)
    if not m.any(): continue
    b = b.loc[m].copy(); ti, jj, c1, s2 = ti[m], jj[m], c1[m], s2[m]
    c2 = arr_v2[np.maximum(s2, 0)]
    abps = (amt_yi[ti, jj] / mkt_amt[ti]) * 1e4
    avm20 = amt_yi[ti, jj] / np.maximum(b["amt_20d_mean"].fillna(0).to_numpy(), 0.05)
    ret = b["ret"].fillna(0).to_numpy(); r20 = b["ret_20d"].fillna(0).to_numpy(); r60 = b["ret_60d"].fillna(0).to_numpy()
    dma20 = b["dist_ma20"].fillna(-1).to_numpy()
    lock = np.clip(b["lock_top10_pct"].fillna(0).to_numpy(), 0.0, 92.0)
    rturn = b["turn_pct"].fillna(0).to_numpy() / np.maximum(0.08, 1.0 - lock / 100.0)
    lasa = b["lhb_lasa_buy_pct"].fillna(0).to_numpy(); fc = b["fund_cnt"].fillna(0).to_numpy()
    safe = (lasa <= 16.0) | ((abps >= 6.0) & (fc >= 20.0) & (lasa <= 48.0))
    clean = ht[ti, jj] & (~is_st[ti, jj]) & (~px["is_yizi"][ti, jj]) & (~px["is_zt"][ti, jj]) & px["buyable_open"][np.minimum(ti+1, T-1), jj] & (~b["is_st"].fillna(True).to_numpy(bool)) & (b["listed_days"].fillna(0).to_numpy() >= 20) & (b["close"].fillna(0).to_numpy() >= 1.5) & (b["halt_10d"].fillna(1).to_numpy() == 0) & (~b["zdjk_active"].fillna(True).to_numpy(bool)) & (b["reg_letter_10d"].fillna(1).to_numpy() == 0) & (b["reg_risk_10d"].fillna(1).to_numpy() == 0) & safe & (rturn <= 22.0)
    u1 = clean & (u_v1["r20"][ti, c1] >= 0.04) & ((u_v1["r20"][ti, c1] - r20) >= 0.04) & (dma20 >= -0.015) & (ret >= 0.03) & (abps >= 4.5) & (r20 <= 0.10) & (avm20 >= 1.15) & (u_v1["ex20"][ti, c1] >= 0.05) & (((u_v1["r20"][ti, c1] - r20) >= 0.06) | ((u_v1["r60"][ti, c1] - r60) >= 0.12))
    u2 = clean & (u_v2["r20"][ti, c2] >= 0.04) & ((u_v2["r20"][ti, c2] - r20) >= 0.04) & (dma20 >= -0.015) & (ret >= 0.03) & (abps >= 4.5) & (r20 <= 0.10) & (avm20 >= 1.15) & (u_v2["ex20"][ti, c2] >= 0.05) & (((u_v2["r20"][ti, c2] - r20) >= 0.06) | ((u_v2["r60"][ti, c2] - r60) >= 0.12))
    pot = u1 | u2
    if pot.any():
        b = b.loc[pot].copy()
        b["ti"] = ti[pot]; b["jj"] = jj[pot]; b["s2"] = s2[pot]; b["c1"] = c1[pot]; b["c2"] = c2[pot]
        b["u1"] = u1[pot]; b["u2"] = u2[pot]; b["rturn"] = rturn[pot]; b["abps"] = abps[pot]; b["avm20"] = avm20[pot]
        all_rows.append(b)
dfp = pd.concat(all_rows, ignore_index=True)

# Compute exact rk1 from px["ac_ff"]/px["pac"] or STOCK_PQ on target dates
target_ds = set(dfp["date"].astype(str))
ret_mat = np.full((T, N), np.nan, dtype=np.float32)
pf2 = pq.ParquetFile(STOCK_PQ)
for rg_i in range(pf2.num_row_groups):
    b = pf2.read_row_group(rg_i, columns=["date","code6","ret"], use_threads=False).to_pandas()
    b = b[b["date"].isin(target_ds)]
    if b.empty: continue
    ti = b["date"].map(d2i).fillna(-1).to_numpy(np.int32); jj = b["code6"].map(c2j).fillna(-1).to_numpy(np.int32)
    ok = (ti >= 0) & (jj >= 0)
    ret_mat[ti[ok], jj[ok]] = np.nan_to_num(b["ret"].to_numpy(np.float32)[ok], nan=0.0)

# tox_90 check
con_cn = sqlite3.connect(f"file:{CNINFO_DB}?mode=ro", uri=True)
tox_df = pd.read_sql_query("SELECT sec_code, title, pub_datetime_cst FROM notices WHERE trade_date_avail <= ? AND (title LIKE '%减持%' OR title LIKE '%立案%' OR title LIKE '%退市风险%' OR title LIKE '%违法违规%' OR title LIKE '%风险提示%')", con_cn, params=(cutoff,))
con_cn.close()
tox_df["code6"] = tox_df["sec_code"].astype(str).str[:6].str.zfill(6)
tox_df = tox_df[tox_df["code6"].isin(set(dfp["code6"])) & tox_df["title"].astype(str).str.contains(TOX_STRICT_RE)].copy()
tox_df["eff"] = np.where(tox_df["pub_datetime_cst"].str[11:16] <= "09:25", tox_df["pub_datetime_cst"].str[:10], pd.to_datetime(tox_df["pub_datetime_cst"].str[:10]).add(pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d"))

# Compute approximate & exact sc_us upper bound (with max sp2/pos60/inst/res)
mr = pd.read_parquet(MAINLINE_PQ, columns=["trade_date","theme_layer","theme_id","theme_name","n_const","score_track4_reflex","F_up_dn_spread_ratio_2d"], filters=[("trade_date","<=",cutoff)])
mr = mr[mr["trade_date"].isin(target_ds)]
out_s = []
for r in dfp.itertuples(index=False):
    t, j, s2 = int(r.ti), int(r.jj), int(r.s2)
    ms = ht[t] & (~is_st[t]) & (stock_sw2[t] == s2) & np.isfinite(ret_mat[t])
    a1 = np.sort(ret_mat[t, ms])
    rk1 = float(np.searchsorted(a1, r.ret, side="right")) / len(a1) if len(a1) >= 2 else 0.5
    ew5 = day_stats.get(t, {}).get("ew_r5", 0.0)
    c3dd = day_stats.get(t, {}).get("csi300_dd120", 0.0)
    ur1 = float(u_v1["r1"][t, r.c1]) if r.u1 else float(u_v2["r1"][t, r.c2])
    if rk1 < 0.85 or (ew5 < -0.002 and ur1 < 0.04):
        continue
    t1d = cal[t+1]
    t90d = cal[max(0, t+1-89)]
    sub_tx = tox_df[(tox_df["code6"]==r.code6) & (tox_df["eff"]>=t90d) & (tox_df["eff"]<=t1d)]
    if len(sub_tx): continue
    # compute exact pos60 & inst10
    tr_pos = np.flatnonzero(ht[:t+1, j])
    km1 = max(0, len(tr_pos)-2)
    hi60 = float(np.nanmax(px["ah"][tr_pos[max(0,km1-59):km1+1], j]))
    lo60 = float(np.nanmin(px["al"][tr_pos[max(0,km1-59):km1+1], j]))
    pos60 = (float(px["ac_ff"][tr_pos[km1], j]) - lo60) / max(hi60 - lo60, 1e-6)
    usc20 = float((u_v1["r20"][t, r.c1] if r.u1 else u_v2["r20"][t, r.c2]) - (r.ret_20d or 0.0))
    usc60 = float((u_v1["r60"][t, r.c1] if r.u1 else u_v2["r60"][t, r.c2]) - (r.ret_60d or 0.0))
    uex20 = float(u_v1["ex20"][t, r.c1] if r.u1 else u_v2["ex20"][t, r.c2])
    is20 = 1.0 if str(r.code6).startswith(("300","301","688","689")) else 0.0
    sc_base = (pwl(usc60,[0.05,0.18,0.35],[4.0,18.0,30.0]) + pwl(usc20,[0.05,0.14,0.25],[4.0,14.0,22.0]) + pwl(uex20,[0.05,0.11,0.20],[6.0,15.0,22.0]) + pwl(-c3dd,[0.0,0.08,0.16],[0.0,10.0,18.0]) + pwl(pos60,[0.10,0.40,0.70],[14.0,7.0,0.0]) + pwl(r.rturn,[3.0,10.0,22.0],[6.0,0.0,-8.0]) + is20*10.0 - 10.0)
    out_s.append({"date":r.date,"code6":r.code6,"name":r.name,"v1":r.u1,"v2":r.u2,"c1":r.c1,"rk1":round(rk1,3),"pos60":round(pos60,3),"sc_no_sp2_res":round(sc_base,2),"max_possible":round(sc_base+14.0+11.5+6.0,2)})
odf = pd.DataFrame(out_s)
print(f"Surviving rk1>=0.85, ew5/ur1, tox==0: {len(odf)}")
if len(odf):
    print(odf.sort_values("max_possible", ascending=False).to_string())