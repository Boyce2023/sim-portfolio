#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage 0b: Build 5Y daily V22.0 + V3.0 (Policy/Rotation/MainTrend/Dual) complement panel & Stage 0 audit."""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import sys, json, time, warnings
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
V3D = f"{SIM}/backtests_astock/v3_long_term_strategy"
NF = f"{SIM}/backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"

t0 = time.time()
# 1. Load daily market panel & RD049
dmp = pd.read_parquet(f"{ROOT}/output/china_policy_macro_rd027_20261125/rd029_daybyday_etf/cache/daily_market_panel_2000_20261125.parquet")
dmp["date"] = pd.to_datetime(dmp["date"]).dt.strftime("%Y-%m-%d")
dmp = dmp.sort_values("date").reset_index(drop=True)
if "chinext_close" not in dmp.columns:
    dmp["chinext_close"] = (1.0 + dmp["chinext_cc_ret"].fillna(0.0)).cumprod() * 1000.0
if "csi1000_close" not in dmp.columns:
    dmp["csi1000_close"] = (1.0 + dmp["csi1000_cc_ret"].fillna(0.0)).cumprod() * 1000.0
dmp["csi300_ma60"] = dmp["csi300_close"].rolling(60).mean()
dmp["cyb_ma60"] = dmp["chinext_close"].rolling(60).mean()
dmp["c1000_ma60"] = dmp["csi1000_close"].rolling(60).mean()
dmp["csi300_ret"] = dmp["csi300_close"].pct_change().fillna(0.0)
dmp["cyb_ret"] = dmp["chinext_close"].pct_change().fillna(0.0)
# Strict T-1 known market trend gates
dmp["mt_gate_prev"] = ((dmp["csi300_close"] > dmp["csi300_ma60"]) | (dmp["chinext_close"] > dmp["cyb_ma60"])).shift(1).fillna(False)
dmp["rot_gate_prev"] = (dmp["mt_gate_prev"] | (dmp["csi1000_close"] > dmp["c1000_ma60"]).shift(1).fillna(False))

# Calendar strictly 2021-11-16..2026-11-16 (matching V22.0 5Y benchmark)
cal_df = dmp[(dmp["date"] >= "2021-11-16") & (dmp["date"] <= "2026-11-16")].copy().reset_index(drop=True)
cal = cal_df["date"].tolist()
d2i = {d: i for i, d in enumerate(cal)}

# RD049 states
reg49 = pd.read_parquet(f"{SIM}/backtests_astock2/rd049_traffic_light_granular_20261126/_cache/rd049_daily_regime_pit.parquet")
reg49["trade_date"] = pd.to_datetime(reg49["trade_date"]).dt.strftime("%Y-%m-%d")
cal_df = cal_df.merge(reg49[["trade_date"] + ['gz_r1_t1', 'gz_r3_t1', 'gz_r5_t1', 'gz_r10_t1', 'gz_r20_t1', 'gz_vs_ma5_t1', 'gz_vs_ma10_t1', 'gz_vs_ma20_t1', 'gz_vs_ma60_t1', 'gz_ma5_slope3_t1', 'gz_ma10_slope5_t1', 'gz_ma20_slope5_t1']].drop_duplicates("trade_date"), left_on="date", right_on="trade_date", how="left").drop(columns=["trade_date"], errors="ignore")

# 2. Build exact daily MTM returns for V22.0 champion (277 trades) & V3.0 Policy/Rotation/MainTrend/Slot1/Dual
champ = pd.read_csv(f"{P3}/v22_trades_champion.csv")
champ["buy_date"] = pd.to_datetime(champ["buy_date"]).dt.strftime("%Y-%m-%d")
champ["exit_date"] = pd.to_datetime(champ["exit_date"]).dt.strftime("%Y-%m-%d")
champ["code6"] = champ["code"].astype(str).str.zfill(6)

v3_pol = pd.read_csv(f"{V3D}/trades_5y_policy_v3.csv")
v3_rot = pd.read_csv(f"{V3D}/trades_5y_rotation_v3.csv")
v3_mt  = pd.read_csv(f"{V3D}/trades_5y_maintrend_v3.csv")
v3_s1  = pd.read_csv(f"{V3D}/trades_5y_slot1_policy_rot_v3.csv")
for d in (v3_pol, v3_rot, v3_mt, v3_s1):
    for c in ("signal_date", "entry_date", "exit_date"):
        d[c] = pd.to_datetime(d[c]).dt.strftime("%Y-%m-%d")
    d["code6"] = d["code"].astype(str).str.zfill(6)

# Load adj_open & adj_close via NF mmap for exact MTM daily returns
dates_nf = np.load(f"{NF}/dates.npy", allow_pickle=True).astype(str)
codes_nf = np.load(f"{NF}/codes.npy", allow_pickle=True).astype(str)
nf_d2i = {d: i for i, d in enumerate(dates_nf)}
nf_c2i = {c: i for i, c in enumerate(codes_nf)}
adj_o = np.load(f"{NF}/adj_open.npy", mmap_mode="r")
adj_c = np.load(f"{NF}/adj_close.npy", mmap_mode="r")

COST = 0.003

def build_daily_series(trades_df, bcol="entry_date", ecol="exit_date", ret_col="ret_pct", is_pct=True, code_col="code6"):
    n = len(cal)
    held = np.zeros(n, dtype=bool)
    code_arr = np.array([""] * n, dtype=object)
    dret = np.zeros(n, dtype=np.float64)
    trade_id = np.full(n, -1, dtype=np.int32)
    entry_day = np.zeros(n, dtype=bool)
    exit_day = np.zeros(n, dtype=bool)
    for tid, r in trades_df.reset_index(drop=True).iterrows():
        bd, ed, c6 = r[bcol], r[ecol], r[code_col]
        if bd not in d2i: continue
        bi = d2i[bd]
        ei = d2i.get(ed, n - 1)
        ci = nf_c2i.get(c6)
        tot_ret = float(r[ret_col]) / 100.0 if is_pct else float(r[ret_col])
        entry_day[bi] = True
        exit_day[ei] = True
        # Build exact daily MTM path scaled to match exact total net_ret at exit_date
        raw_path = []
        ok_path = True
        if ci is not None:
            for j in range(bi, ei + 1):
                tj = nf_d2i.get(cal[j])
                if tj is None: ok_path = False; break
                op_j, cl_j = float(adj_o[tj, ci]), float(adj_c[tj, ci])
                if not (np.isfinite(op_j) and np.isfinite(cl_j) and op_j > 0 and cl_j > 0):
                    ok_path = False; break
                raw_path.append((j, op_j, cl_j))
        else:
            ok_path = False
        if ok_path and len(raw_path) >= 1:
            # Day bi: open->close (minus half cost); middle days: prev_close->close; exit day ei: prev_close->open (minus half cost) or reconciled to tot_ret
            nav_sim = 1.0
            step_r = []
            p_in = raw_path[0][1]
            for k, (j, op_j, cl_j) in enumerate(raw_path):
                if k == 0 and len(raw_path) == 1:
                    rk = tot_ret
                elif k == 0:
                    rk = cl_j / p_in - 1.0 - COST / 2.0
                elif k == len(raw_path) - 1:
                    # Exact reconciliation so product(1+rk) == 1 + tot_ret
                    rk = (1.0 + tot_ret) / nav_sim - 1.0
                else:
                    prev_cl = raw_path[k - 1][2]
                    rk = cl_j / prev_cl - 1.0
                nav_sim *= (1.0 + rk)
                step_r.append((j, rk))
            for j, rk in step_r:
                held[j] = True
                code_arr[j] = c6
                trade_id[j] = tid
                dret[j] = (1.0 + dret[j]) * (1.0 + rk) - 1.0
        else:
            # Spread evenly if price missing
            span = max(1, ei - bi + 1)
            rk = (1.0 + tot_ret) ** (1.0 / span) - 1.0
            for j in range(bi, ei + 1):
                held[j] = True
                code_arr[j] = c6
                trade_id[j] = tid
                dret[j] = (1.0 + dret[j]) * (1.0 + rk) - 1.0
    return held, code_arr, dret, trade_id, entry_day, exit_day

v22_h, v22_c, v22_r, v22_tid, v22_en, v22_ex = build_daily_series(champ, "buy_date", "exit_date", "net_ret", is_pct=False)
pol_h, pol_c, pol_r, pol_tid, pol_en, pol_ex = build_daily_series(v3_pol, "entry_date", "exit_date", "ret_pct", is_pct=True)
rot_h, rot_c, rot_r, rot_tid, rot_en, rot_ex = build_daily_series(v3_rot, "entry_date", "exit_date", "ret_pct", is_pct=True)
mt_h,  mt_c,  mt_r,  mt_tid,  mt_en,  mt_ex  = build_daily_series(v3_mt,  "entry_date", "exit_date", "ret_pct", is_pct=True)
s1_h,  s1_c,  s1_r,  s1_tid,  s1_en,  s1_ex  = build_daily_series(v3_s1,  "entry_date", "exit_date", "ret_pct", is_pct=True)

cal_df["v22_held"], cal_df["v22_code"], cal_df["v22_ret"], cal_df["v22_tid"] = v22_h, v22_c, v22_r, v22_tid
cal_df["pol_held"], cal_df["pol_code"], cal_df["pol_ret"], cal_df["pol_tid"] = pol_h, pol_c, pol_r, pol_tid
cal_df["rot_held"], cal_df["rot_code"], cal_df["rot_ret"], cal_df["rot_tid"] = rot_h, rot_c, rot_r, rot_tid
cal_df["mt_held"],  cal_df["mt_code"],  cal_df["mt_ret"],  cal_df["mt_tid"]  = mt_h,  mt_c,  mt_r,  mt_tid
cal_df["s1_held"],  cal_df["s1_code"],  cal_df["s1_ret"],  cal_df["s1_tid"]  = s1_h,  s1_c,  s1_r,  s1_tid
cal_df["v3_dual_ret"] = 0.5 * s1_r + 0.5 * mt_r

# Policy bottom relative day counter (days_since_pol_sig: 0 on signal_date, 1 on entry_date, ..., 20)
pol_sigs = sorted(v3_pol["signal_date"].unique())
dsp = np.full(len(cal), 999, dtype=np.int32)
for sd in pol_sigs:
    if sd in d2i:
        si = d2i[sd]
        for k in range(0, 41):
            if si + k < len(cal):
                dsp[si + k] = min(dsp[si + k], k)
cal_df["days_since_pol_sig"] = dsp
# V22.0 rolling drawdown & empty-streak (strictly T-1 known!)
v22_nav = (1.0 + cal_df["v22_ret"]).cumprod()
cal_df["v22_nav"] = v22_nav
cal_df["v22_dd_prev"] = (v22_nav / v22_nav.cummax() - 1.0).shift(1).fillna(0.0)
cal_df["v22_ret20_prev"] = (v22_nav / v22_nav.shift(20) - 1.0).shift(1).fillna(0.0)
# Consecutive empty days ending yesterday
empty_streak = np.zeros(len(cal), dtype=np.int32)
cur = 0
for i in range(len(cal)):
    empty_streak[i] = cur
    cur = 0 if v22_h[i] else (cur + 1)
cal_df["v22_empty_streak_prev"] = empty_streak

out_p = f"{DATA}/daily_v22_v3_complement.parquet"
cal_df.to_parquet(out_p, index=False)

audit = {
    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "calendar_days": len(cal_df),
    "date_range": [cal[0], cal[-1]],
    "v22_champ_trades": len(champ),
    "v22_champ_nav_reconciled": round(float(v22_nav.iloc[-1]), 4),
    "v22_champ_nav_exact_prod": round(float((1.0 + champ["net_ret"]).prod()), 4),
    "v22_empty_day_ratio": round(float((~v22_h).mean()), 4),
    "v3_pol_nav": round(float((1.0 + cal_df["pol_ret"]).prod()), 4),
    "v3_rot_nav": round(float((1.0 + cal_df["rot_ret"]).prod()), 4),
    "v3_mt_nav": round(float((1.0 + cal_df["mt_ret"]).prod()), 4),
    "v3_dual_nav": round(float((1.0 + cal_df["v3_dual_ret"]).prod()), 4),
}
with open(f"{DATA}/stage0_audit.json", "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=2, ensure_ascii=False)
print("[Stage0b] DONE:", json.dumps(audit, ensure_ascii=False))
