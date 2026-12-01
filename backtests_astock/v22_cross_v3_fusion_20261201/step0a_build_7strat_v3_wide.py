#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage 0a: Build PIT-strict unified 7-strategy x V3.0 full-factor & scorecard dataset."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import sys, json, pickle, time, warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
assert "yfinance" not in sys.modules, "D12 VIOLATION"

ROOT = "/Users/huaichuaibeimeng/claude-projects"
SIM = f"{ROOT}/sim-portfolio"
OUT = f"{SIM}/backtests_astock/v22_cross_v3_fusion_20261201"
DATA = f"{OUT}/data"
os.makedirs(DATA, exist_ok=True)

P3 = f"{SIM}/backtests_astock/v22_grand_convergence_20261126/p3_v22_grand_assembly"
sys.path.insert(0, P3)
import _v22_engine as v22

NF = f"{SIM}/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
S3X = f"{SIM}/backtests_astock/astock_beta_v2/s3_maintrend_card/_cache_s3_v2"

# 1. Load V22.0 exact production-equivalent 6-strategy pools + 4to5 full pool & ledger
t0 = time.time()
with open(f"{v22.RD038}/_cache/rd038_master_cache.pkl", "rb") as f:
    cache_base = pickle.load(f)
reg = pd.read_parquet(f"{v22.RD049}/_cache/rd049_daily_regime_pit.parquet")
reg_idx = v22.cm49.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0).set_index("trade_date")
dirA_raw = pd.read_parquet(f"{v22.P1A}/dirA_pass_Risk7D2_Tight80_raw.parquet")
cache_v22 = v22.apply_v22_modifications(cache_base, reg_idx, use_p2=True, use_dirA=True, dirA_raw_df=dirA_raw)

champ = pd.read_csv(f"{P3}/v22_trades_champion.csv")
champ["buy_date"] = pd.to_datetime(champ["buy_date"]).dt.strftime("%Y-%m-%d")
champ["code6"] = champ["code"].astype(str).str.zfill(6)
champ_keys = set(zip(champ["strategy"], champ["buy_date"], champ["code6"]))

with open(f"{P3}/_cache/v22_dirb_ledgers_full.pkl", "rb") as f:
    d45_pkl = pickle.load(f)
l45_raw = d45_pkl["ledgers"]["SJ114_E4_DtDefer"]["raw"].copy()
l45_raw["buy_date"] = pd.to_datetime(l45_raw["buy_date"]).dt.strftime("%Y-%m-%d")
l45_raw["code6"] = l45_raw["code"].astype(str).str.zfill(6)
l45_pass_keys = set(zip(l45_raw["buy_date"], l45_raw["code6"]))
l45_ret_map = dict(zip(zip(l45_raw["buy_date"], l45_raw["code6"]), l45_raw["net_ret"]))
l45_exit_map = dict(zip(zip(l45_raw["buy_date"], l45_raw["code6"]), pd.to_datetime(l45_raw["exit_date"]).dt.strftime("%Y-%m-%d")))

# Map trade calendar for strict PIT sig_date (prev trading day before buy_date)
dates_nf = np.load(f"{NF}/dates.npy", allow_pickle=True).astype(str)
codes_nf = np.load(f"{NF}/codes.npy", allow_pickle=True).astype(str)
d2t = {d: i for i, d in enumerate(dates_nf)}
c2n = {c: i for i, c in enumerate(codes_nf)}
cal_list = list(dates_nf)

def get_prev_td(bdt):
    i = d2t.get(bdt)
    return cal_list[i - 1] if (i is not None and i > 0) else None

frames = []
for sk in ["1to2", "2to3", "3to4", "high", "pry", "20cm"]:
    df = cache_v22["pools_ext"][sk].copy()
    df["buy_date"] = pd.to_datetime(df["buy_date"]).dt.strftime("%Y-%m-%d")
    df["exit_date"] = pd.to_datetime(df["exit_date"]).dt.strftime("%Y-%m-%d")
    df["code6"] = df["code"].astype(str).str.zfill(6)
    # Recompute exact V22.0 strategy pass flag via official V21/V22 thresholds
    pass_col = "is_pass_official" if "is_pass_official" in df.columns else "orig_pass"
    score_col = "v20_score" if "v20_score" in df.columns else "orig_score"
    ret_col = "net_ret" if "net_ret" in df.columns else "ret"
    sig_s = [get_prev_td(b) for b in df["buy_date"]]
    sub = pd.DataFrame({
        "strategy": sk,
        "sig_date": sig_s,
        "buy_date": df["buy_date"].values,
        "exit_date": df["exit_date"].values,
        "code6": df["code6"].values,
        "name": df["name"].astype(str).values,
        "v22_score": pd.to_numeric(df[score_col], errors="coerce").values,
        "v22_pass": df[pass_col].astype(bool).values,
        "net_ret": pd.to_numeric(df[ret_col], errors="coerce").values,
        "buy_hhmm": pd.to_numeric(df["buy_hhmm"], errors="coerce").fillna(925).values if "buy_hhmm" in df.columns else 925.0,
        "open_pct": pd.to_numeric(df["open_pct"], errors="coerce").values if "open_pct" in df.columns else np.nan,
    })
    sub["in_v22_champion"] = [((sk, b, c) in champ_keys) for b, c in zip(sub["buy_date"], sub["code6"])]
    # Also ensure every champion trade is marked v22_pass=True
    sub["v22_pass"] = sub["v22_pass"] | sub["in_v22_champion"]
    frames.append(sub)

# 4to5 full master pool
df45 = pd.read_parquet(f"{SIM}/backtests_astock2/p3_deep_100/w2_4to5_enriched_master.parquet")
df45["buy_date"] = pd.to_datetime(df45["buy_date"]).dt.strftime("%Y-%m-%d")
df45["code6"] = df45["code"].astype(str).str.zfill(6)
# Prefer exact SJ114_E4_DtDefer net_ret/exit_date for passed trades, else E4_ret / net_ret_e4
ret45_col = next((c for c in ["net_ret", "e4_net_ret", "ret_e4", "ret_1d_open_close", "ret_next_open"] if c in df45.columns), None)
sc45_col = next((c for c in ["sj114_score", "score_sj114", "score", "v22_score", "base_score"] if c in df45.columns), None)
s45 = pd.DataFrame({
    "strategy": "4to5",
    "sig_date": [get_prev_td(b) for b in df45["buy_date"]],
    "buy_date": df45["buy_date"].values,
    "exit_date": [l45_exit_map.get((b, c), b) for b, c in zip(df45["buy_date"], df45["code6"])],
    "code6": df45["code6"].values,
    "name": df45["name"].astype(str).values,
    "v22_score": pd.to_numeric(df45[sc45_col], errors="coerce").values if sc45_col else np.nan,
    "v22_pass": [((b, c) in l45_pass_keys) for b, c in zip(df45["buy_date"], df45["code6"])],
    "net_ret": [l45_ret_map.get((b, c), float(r) if pd.notna(r) else np.nan) for b, c, r in zip(df45["buy_date"], df45["code6"], df45[ret45_col] if ret45_col else [np.nan]*len(df45))],
    "buy_hhmm": 925.0,
    "open_pct": pd.to_numeric(df45["open_pct"], errors="coerce").values if "open_pct" in df45.columns else np.nan,
})
s45["in_v22_champion"] = [(("4to5", b, c) in champ_keys) for b, c in zip(s45["buy_date"], s45["code6"])]
# Append any passed 4to5 rows missing from w2_4to5_enriched_master
have45 = set(zip(s45["buy_date"], s45["code6"]))
miss45 = l45_raw[~l45_raw.apply(lambda r: (r["buy_date"], r["code6"]) in have45, axis=1)]
if len(miss45):
    m45 = pd.DataFrame({
        "strategy": "4to5", "sig_date": [get_prev_td(b) for b in miss45["buy_date"]],
        "buy_date": miss45["buy_date"].values, "exit_date": pd.to_datetime(miss45["exit_date"]).dt.strftime("%Y-%m-%d").values,
        "code6": miss45["code6"].values, "name": miss45["name"].astype(str).values,
        "v22_score": pd.to_numeric(miss45.get("score", np.nan), errors="coerce").values,
        "v22_pass": True, "net_ret": pd.to_numeric(miss45["net_ret"], errors="coerce").values,
        "buy_hhmm": 925.0, "open_pct": np.nan,
        "in_v22_champion": [(("4to5", b, c) in champ_keys) for b, c in zip(miss45["buy_date"], miss45["code6"])],
    })
    s45 = pd.concat([s45, m45], ignore_index=True)
frames.append(s45)

master = pd.concat(frames, ignore_index=True)
master = master[(master["buy_date"] >= "2021-11-16") & (master["buy_date"] <= "2026-11-16")].reset_index(drop=True)
assert (master["sig_date"].dropna() < master.loc[master["sig_date"].notna(), "buy_date"]).all(), "PIT VIOLATION!"

# 2. Extract ALL 62 V3.0 factors strictly at sig_date (T-1 EOD) via mmap zero-copy indexing
ti = np.array([d2t.get(d, -1) for d in master["sig_date"]], dtype=np.int32)
ni = np.array([c2n.get(c, -1) for c in master["code6"]], dtype=np.int32)
valid = (ti >= 0) & (ni >= 0)
print(f"[Stage0a] Master rows={len(master)} | valid PIT match={valid.sum()} ({valid.mean()*100:.2f}%) | champ matched={master['in_v22_champion'].sum()}/{len(champ)}")

NF_MATS = [
    "adj_close", "ma10", "ma20", "ma20_slope5", "ma60", "ma120", "amt20_yi", "amt20v60", "amt5v20", "amt_ratio20",
    "r1", "r3", "r5", "r20", "r60", "dd60", "pos120", "pos250", "turn_1d", "turn60", "upsh_1d", "upsh_5d",
    "float_mv_yi", "total_mv_yi", "days_listed", "board_type",
    "f_sw1_desoe_20d", "f_sw1_desoe_5d", "f_sw1_amt_share_z60", "f_sw1_zt_pct_5d",
    "f_sw2_desoe_20d", "f_sw2_desoe_5d", "f_sw2_amt_share_5d", "f_sw2_amt_share_z60",
    "f_sw2_dd60", "f_sw2_liq_cnt", "f_sw2_pct_ma20", "f_sw2_zt_pct_5d", "f_sw3_desoe_20d",
    "f_heat_inst_lead", "f_heat_mainline_z120", "f_kpl_concept_pulse", "f_us_bkt_r20", "f_us_scis_20d",
    "f_ind_rep_z", "ind_rep_p95", "f_intra_sw2_r3", "f_intra_sw2_r20", "f_intra_sw2_r60",
    "f_rk_r20", "f_rk_r60", "f_rk_amt5v20", "f_fresh_brk_nochase", "f_pos120_sweet_bell",
    "f_fmv_compact_bell", "f_washout_ignition", "f_pm_sweet_1_6", "f_pm_newface_anti_old",
    "f_fh_sweet_qoq", "f_light_chip_anti_crowd", "f_clean_lockup", "f_margin_sweet", "f_br_cov_accel",
    "pm_hold", "pm_prev4q_max", "fh_cnt", "retail_lag_pct", "xq_surge_5v60", "sw2",
]
for mname in NF_MATS:
    p = f"{NF}/{mname}.npy"
    if not os.path.exists(p): continue
    arr = np.load(p, mmap_mode="r")
    vals = np.full(len(master), np.nan, dtype=np.float64)
    if arr.ndim == 2:
        vals[valid] = arr[ti[valid], ni[valid]].astype(np.float64)
    elif arr.ndim == 1 and len(arr) == len(codes_nf):
        vals[valid] = arr[ni[valid]].astype(np.float64)
    master[f"v3_{mname}"] = vals

# S3 extra matrices (check alignment with dates_nf / codes_nf)
s3_meta = json.load(open(f"{S3X}/_s3_meta.json"))
print("s3_meta:", s3_meta)
for mname in ["brk180", "dd120", "mr40", "pos180", "us_bkt60", "us_scis60", "xq_cnt5", "xq_surge"]:
    p = f"{S3X}/{mname}.npy"
    if not os.path.exists(p): continue
    arr = np.load(p, mmap_mode="r")
    if arr.shape == (len(dates_nf), len(codes_nf)):
        vals = np.full(len(master), np.nan, dtype=np.float64)
        vals[valid] = arr[ti[valid], ni[valid]].astype(np.float64)
        master[f"v3_{mname}"] = vals
    elif arr.shape[1] == len(codes_nf):
        # Last T rows aligned to dates_nf end
        off = len(dates_nf) - arr.shape[0]
        vals = np.full(len(master), np.nan, dtype=np.float64)
        ok = valid & ((ti - off) >= 0) & ((ti - off) < arr.shape[0])
        vals[ok] = arr[ti[ok] - off, ni[ok]].astype(np.float64)
        master[f"v3_{mname}"] = vals

# 3. Compute exact SW2 top-5 big-stock 20d return rank at every unique sig_date (V3.0 MainTrend soft gradient!)
sw2_m = np.load(f"{NF}/sw2.npy", mmap_mode="r")
amt20_m = np.load(f"{NF}/amt20_yi.npy", mmap_mode="r")
r20_m = np.load(f"{NF}/r20.npy", mmap_mode="r")
uniq_ti = np.unique(ti[valid])
sw2_rank_lu = {}
for t_idx in uniq_ti:
    sw_row = sw2_m[t_idx]
    a_row = amt20_m[t_idx]
    r_row = r20_m[t_idx]
    ok = (sw_row > 0) & np.isfinite(a_row) & np.isfinite(r_row)
    df_t = pd.DataFrame({"sw2": sw_row[ok], "a": a_row[ok], "r20": r_row[ok]})
    if df_t.empty: continue
    top5 = df_t.sort_values(["sw2", "a"], ascending=[True, False]).groupby("sw2").head(5)
    sw_means = top5.groupby("sw2")["r20"].mean().sort_values(ascending=False)
    for rk, sw_id in enumerate(sw_means.index, 1):
        sw2_rank_lu[(int(t_idx), int(sw_id))] = rk
master["v3_sw2_top5_rank"] = [
    sw2_rank_lu.get((int(t_i), int(sw)), np.nan) if (v and np.isfinite(sw)) else np.nan
    for t_i, sw, v in zip(ti, master["v3_sw2"], valid)
]

# 4. Compute exact V3.0 transparent scorecard components (Rotation V3 / MainTrend V3 / Policy V3) strictly PIT
is20 = (master["v3_board_type"].isin([1, 2])) | master["code6"].str.startswith(("30", "68"))
c, m20, m20s, m60 = master["v3_adj_close"], master["v3_ma20"], master["v3_ma20_slope5"], master["v3_ma60"]
master["v3_above_ma20"] = ((c > m20) & (m20s > 0)).astype(float)
master["v3_above_ma20_60"] = ((c > m20) & (m20s > 0) & (m20 > m60)).astype(float)
brk180 = master.get("v3_brk180", master["v3_pos120"])
pos180 = master.get("v3_pos180", master["v3_pos120"])
lead = master["v3_f_heat_inst_lead"]
pm_q = master["v3_f_fh_sweet_qoq"]
pm_n = master["v3_f_pm_newface_anti_old"]
pm_h = master["v3_pm_hold"]
pm_old = master["v3_pm_prev4q_max"]
# Rotation V3 6 rules
master["rot_r1_wave"] = np.where(master["v3_f_rk_r60"] >= 0.90, 10, np.where(master["v3_f_rk_r60"] >= 0.75, 5, np.where(is20 & (master["v3_f_rk_r20"] >= 0.90), 5, 0)))
master["rot_r2_brk180"] = np.minimum(10, np.where(brk180 >= 0.92, 6, np.where(brk180 >= 0.86, 3, 0)) + np.where(master["v3_amt20v60"] >= 1.55, 4, 0))
master["rot_r3_ignite"] = np.where(is20 & (master["v3_r1"] >= 0.06) & (master["v3_amt_ratio20"] >= 1.3), 10, np.where((master["v3_r1"] >= 0.04) & (master["v3_amt_ratio20"] >= 1.2), 6, np.where(master["v3_r1"] >= 0.02, 3, 0)))
master["rot_r4_pm_sweet"] = np.minimum(14, np.where(pm_q >= 0.95, 10, np.where(pm_q >= 0.78, 6, np.where(pm_q >= 0.50, 2, 0))) + np.where(pm_n > 0, 4, 0))
master["rot_r5_crowd_pen"] = np.where((pm_old >= 3) | (pm_h >= 220), -10, np.where((pm_old >= 2) | (pm_h >= 120), -5, 0))
master["rot_r6_upsh_pen"] = np.where((pos180 >= 0.70) & (master["v3_amt_ratio20"] >= 2.2) & (master["v3_upsh_1d"] >= 0.35) & (master["v3_r1"] < 0), -12, 0)
master["rot_score_total"] = 60 + master[["rot_r1_wave","rot_r2_brk180","rot_r3_ignite","rot_r4_pm_sweet","rot_r5_crowd_pen","rot_r6_upsh_pen"]].sum(axis=1)
# MainTrend V3 7 rules + soft gradient
master["mt_r1_brk180"] = np.where((brk180 >= 0.88) & (brk180 <= 0.92), 10, np.where((brk180 >= 0.55) & (brk180 < 0.88), 7, np.where(brk180 < 0.45, 4, np.where((brk180 > 0.92) & (master["v3_retail_lag_pct"] > 0.7), -10, 0))))
master["mt_r2_sw2_lead"] = np.where(master["v3_f_intra_sw2_r20"] >= 0.85, 8, np.where(master["v3_f_intra_sw2_r20"] >= 0.65, 5, np.where(master["v3_f_intra_sw2_r20"] < 0.45, -4, 0)))
master["mt_r3_ma20"] = np.where((c > m20) & (m20s > 0) & (m20 > m60), 5, np.where(c < m20, -14, 0))
master["mt_r4_inst_lead"] = np.where(lead.isna(), -6, np.where(lead >= 0.50, 12, np.where(lead > 0, 6, -12)))
master["mt_r5_pm_sweet"] = np.where(pm_q >= 0.983, 8, np.where(pm_q >= 0.788, 4, 0)) + np.where(master["v3_f_light_chip_anti_crowd"] >= 0.7, 4, 0)
master["mt_r6_20cm_wash"] = np.where(is20, 4, 0) + np.where(master["v3_f_washout_ignition"] >= 0.78, 4, 0)
master["mt_r7_crowd_pen"] = np.where((pm_h >= 200) & (pm_old >= 2), np.where(lead < 0, -10, -6), np.where((lead < 0) & (pm_h >= 120), -4, 0))
swrk = master["v3_sw2_top5_rank"]
master["mt_soft_sw2_top5"] = np.where((swrk <= 5) & (lead >= 0), 12, np.where((swrk <= 12) & (lead >= 0), 6, np.where(swrk > 25, -10, 0)))
master["mt_score_total"] = 50 + master[["mt_r1_brk180","mt_r2_sw2_lead","mt_r3_ma20","mt_r4_inst_lead","mt_r5_pm_sweet","mt_r6_20cm_wash","mt_r7_crowd_pen","mt_soft_sw2_top5"]].sum(axis=1)
# Policy V3 core rules
scis = master["v3_f_us_scis_20d"]
dd120 = master.get("v3_dd120", master["v3_dd60"])
master["pol_r1_us_scis"] = np.where(scis >= 0.30, 22, np.where(scis >= 0.20, 16, np.where(scis >= 0.10, 9, np.where(scis >= 0, -14, np.where(scis.notna(), -30, 0)))))
master["pol_r2_light_dd"] = np.where((pm_h <= 50) & (dd120 <= -0.45), 16, np.where((pm_h <= 50) & (dd120 <= -0.30), 11, np.where((pm_h <= 80) & (dd120 <= -0.30), 5, np.where(pm_h > 120, -6, 0))))
master["pol_r3_inst_lead"] = np.where(lead >= 0.50, np.where(pos180 < 0.65, 14, 7), np.where(lead > 0, 6, np.where(lead < -0.30, -8, 0)))
master["pol_r5_low_dd60"] = np.where(pos180 < 0.25, 12, np.where(pos180 < 0.55, 6, 0)) + np.where(master["v3_dd60"] <= -0.35, 10, np.where(master["v3_dd60"] <= -0.25, 5, np.where(master["v3_dd60"] > -0.15, -6, 0)))
master["pol_r10_crowd_pen"] = np.where(pos180 > 0.90, -16, np.where(pos180 > 0.80, -8, 0)) + np.where(master["v3_float_mv_yi"] < 25, -12, 0)
master["pol_score_core"] = 50 + master[["pol_r1_us_scis","pol_r2_light_dd","pol_r3_inst_lead","pol_r5_low_dd60","pol_r10_crowd_pen"]].sum(axis=1)
# Q2 Composite Theme vs Stock scores
master["v3_theme_score"] = master["mt_r4_inst_lead"] + master["mt_soft_sw2_top5"] + master["pol_r1_us_scis"].clip(-10, 15) + (master["v3_f_sw2_desoe_20d"].fillna(0) * 10)
master["v3_stock_score"] = master["rot_r1_wave"] + master["rot_r2_brk180"] + master["rot_r4_pm_sweet"] + master["rot_r5_crowd_pen"] + master["mt_r2_sw2_lead"] + master["mt_r3_ma20"]

# Join regime_panel strictly at sig_date
rp = pd.read_parquet(f"{NF}/regime_panel.parquet")
rp["date"] = pd.to_datetime(rp["date"]).dt.strftime("%Y-%m-%d")
master = master.merge(rp.add_prefix("reg_"), left_on="sig_date", right_on="reg_date", how="left")

out_p = f"{DATA}/v22_7strats_v3_wide.parquet"
master.to_parquet(out_p, index=False)
print(f"[Stage0a] SAVED {out_p}: shape={master.shape} in {time.time()-t0:.1f}s")
for sk, g in master.groupby("strategy"):
    print(f"  {sk:5s}: total={len(g):4d} | v22_pass={int(g['v22_pass'].sum()):3d} | champ={int(g['in_v22_champion'].sum()):3d} | non_null_lead={g['v3_f_heat_inst_lead'].notna().mean()*100:.1f}%")
