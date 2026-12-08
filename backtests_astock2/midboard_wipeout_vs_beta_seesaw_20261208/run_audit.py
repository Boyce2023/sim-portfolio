"""Run Direction 1 (Mid-Board Wipeout -> Beta/L4.7) & Direction 2 (Beta/L4.7 Strong -> 3/4B Relay) Audits."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/midboard_wipeout_vs_beta_seesaw_20261208"


def fwd_cum(ret_s: pd.Series, k: int) -> pd.Series:
    # Causal forward cumulative return from T+1 to T+k
    arr = ret_s.fillna(0.0).to_numpy()
    out = np.full(len(arr), np.nan)
    for i in range(len(arr) - k):
        out[i] = float(np.prod(1.0 + arr[i + 1 : i + 1 + k]) - 1.0) * 100.0
    return pd.Series(out, index=ret_s.index)


def run_audit():
    df = pd.read_parquet(OUT_DIR / "daily_seesaw_panel.parquet")
    # Load L4.7 F5A_B6_PURITY60 actual 82 bought trades & missed signals
    with open(ROOT / "sim-portfolio/backtests_astock2/l47_missed_and_resid_alpha_20261207/summary.json") as f:
        sjson = json.load(f)
    # Extract bought trades list from summary.json or fallback to missed_signals_all.csv
    sig_df = pd.read_csv(ROOT / "sim-portfolio/backtests_astock2/l47_missed_and_resid_alpha_20261207/missed_signals_all.csv")
    tr_df = pd.read_csv(ROOT / "sim-portfolio/backtests_astock2/l47_rot_midhold_cut_20261207/trades_ROT_D4_SLOT_SWAP.csv")
    # Also check exact bought trades inside summary.json
    bought_dates = set()
    in_pos_dates = set()
    dates = list(df.index)
    d2i = {d: i for i, d in enumerate(dates)}
    for _, r in tr_df.iterrows():
        sd = str(r["signal_date"])[:10]
        ed = str(r["entry_date"])[:10]
        xd = str(r["exit_date"])[:10]
        bought_dates.add(sd)
        if ed in d2i and xd in d2i:
            for k in range(d2i[ed], d2i[xd] + 1):
                in_pos_dates.add(dates[k])
    sig_dates = set(sig_df["signal_date"].astype(str).str[:10].unique()) | bought_dates
    df["l47_in_pos"] = df.index.isin(in_pos_dates).astype(int)
    df["l47_sig_day"] = df.index.isin(sig_dates).astype(int)

    # Precompute forward returns T+1, T+5, T+10, T+20
    for k in (1, 5, 10, 20):
        df[f"c3_f{k}"] = fwd_cum(df["c3_ret"], k)
        df[f"t50_f{k}"] = fwd_cum(df["top50_ret"], k)
        df[f"ew_f{k}"] = fwd_cum(df["ew_ret"], k)
        df[f"scis_f{k}"] = df[f"t50_f{k}"] - df[f"ew_f{k}"]

    # ================= DIRECTION 1: Mid-Board (3/4B) Wipeout -> Beta / L4.7 =================
    wipe = (df["cand34_cnt"] >= 3) & (df["promo34_cnt"] == 0)
    wipe_red = wipe & (df["c3_ret"] > 0)                      # Type A: 大盘红盘抽血团灭
    wipe_red_suck = wipe & (df["c3_ret"] > 0) & (df["top50_scissor_1d"] > 0.005)
    wipe_green = wipe & (df["c3_ret"] <= 0)                   # Type B: 指数普跌冰点团灭
    non_wipe = ~wipe

    print("=== DIRECTION 1: Mid-Board 3/4B Wipeout (cand>=3 & promo==0) -> Forward Beta/Trend ===")
    for label, sub_idx in [("5Y(2021-2026)", df.index >= "2021-01-01"),
                           ("3Y(2024-2026)", df.index >= "2024-01-01"),
                           ("OOS(2025.07+)", df.index >= "2025-07-01")]:
        print(f"\n--- {label} ---")
        for nm, mask in [
            ("ALL_WIPEOUT (3/4板全灭)", wipe & sub_idx),
            ("TypeA_红盘抽血团灭 (CSI300>0)", wipe_red & sub_idx),
            ("TypeA+_红盘且大票抽血>0.5%", wipe_red_suck & sub_idx),
            ("TypeB_普跌冰点团灭 (CSI300<=0)", wipe_green & sub_idx),
            ("Baseline_其余正常日", non_wipe & sub_idx),
        ]:
            s = df[mask]
            n = len(s)
            if n == 0: continue
            vals = [f"T+{k}: C300={s[f'c3_f{k}'].mean():+.2f}% T50={s[f't50_f{k}'].mean():+.2f}% EW={s[f'ew_f{k}'].mean():+.2f}% (T50-EW={s[f'scis_f{k}'].mean():+.2f}%)" for k in (1, 5, 10, 20)]
            print(f"  {nm:30s} N={n:4d} | " + " | ".join(vals[:2]))
            print(f"  {'':36s} | " + " | ".join(vals[2:]))

    # Check L4.7 actual 82 trades entered within T+1..T+5 after Wipeout Type A vs Type B vs Baseline
    print("\n=== DIRECTION 1B: L4.7 Actual 82 Trades Entered Within 1..5 Days After 3/4B Wipeout ===")
    wipe_d = set(df.index[wipe]); red_d = set(df.index[wipe_red]); grn_d = set(df.index[wipe_green])
    tr_df["after_any_wipe5"] = False
    tr_df["after_red_wipe5"] = False
    tr_df["after_grn_wipe5"] = False
    for idx_r, r in tr_df.iterrows():
        sd = str(r["signal_date"])[:10]
        if sd not in d2i: continue
        i = d2i[sd]
        win = set(dates[max(0, i - 5) : i + 1])
        tr_df.at[idx_r, "after_any_wipe5"] = bool(win & wipe_d)
        tr_df.at[idx_r, "after_red_wipe5"] = bool(win & red_d)
        tr_df.at[idx_r, "after_grn_wipe5"] = bool(win & grn_d)
    for nm, m in [
        ("L4.7 全部82笔基准", pd.Series(True, index=tr_df.index)),
        ("信号前5日含3/4板团灭", tr_df["after_any_wipe5"]),
        ("  其中: TypeA红盘团灭后5日", tr_df["after_red_wipe5"]),
        ("  其中: TypeB普跌团灭后5日", tr_df["after_grn_wipe5"]),
        ("无团灭正常期", ~tr_df["after_any_wipe5"]),
    ]:
        s = tr_df[m]
        if len(s):
            wr = (s["ret_pct"] > 0).mean() * 100
            print(f"  {nm:28s} N={len(s):2d} | WR={wr:5.1f}% | AvgRet={s['ret_pct'].mean():+6.2f}% | MedRet={s['ret_pct'].median():+6.2f}%")

    # ================= DIRECTION 2: Beta / L4.7 Strong on T-1 -> Next-Day (T) 3/4B Relay =================
    df["prev_reg_dual"] = df["reg_dual"].shift(1)
    df["prev_l47_pos"] = df["l47_in_pos"].shift(1)
    df["prev_l47_sig"] = df["l47_sig_day"].shift(1)
    df["prev_scis1d"] = df["top50_scissor_1d"].shift(1)
    df["prev_scis5d"] = df["top50_scissor_5d"].shift(1)
    df["prev_t50_sh"] = df["top50_amt_sh"].shift(1)
    df["prev_t50_sh_q75"] = df["top50_amt_sh"].rolling(120, min_periods=40).quantile(0.75).shift(1)
    df["prev_ml_p95"] = df["mainline_surge_p95"].shift(1)
    df["prev_ml_q75"] = df["mainline_surge_p95"].rolling(120, min_periods=40).quantile(0.75).shift(1)

    print("\n=== DIRECTION 2: Causal T-1 Beta/L4.7 Strength -> Next-Day (T) 3/4B Relay Performance ===")
    valid34 = df["cand34_cnt"] >= 1
    for label, sub_idx in [("5Y(2021-2026)", df.index >= "2021-01-01"),
                           ("3Y(2024-2026)", df.index >= "2024-01-01"),
                           ("OOS(2025.07+)", df.index >= "2025-07-01")]:
        print(f"\n--- {label} (Days with >=1 3/4B candidate) ---")
        conds = [
            ("ALL_基准(所有有3/4板日)", valid34 & sub_idx),
            ("T-1 L4.7持仓中(in_pos=1)", valid34 & sub_idx & (df["prev_l47_pos"] == 1)),
            ("T-1 L4.7空仓(in_pos=0)", valid34 & sub_idx & (df["prev_l47_pos"] == 0)),
            ("T-1 大盘双均线多头(reg=1)", valid34 & sub_idx & (df["prev_reg_dual"] == 1)),
            ("T-1 大盘双均线关闭(reg=0)", valid34 & sub_idx & (df["prev_reg_dual"] == 0)),
            ("T-1 大票单日抽血>1.5%", valid34 & sub_idx & (df["prev_scis1d"] >= 0.015)),
            ("T-1 大票5日抽血>3.0%", valid34 & sub_idx & (df["prev_scis5d"] >= 0.030)),
            ("T-1 小票5日占优<-2.0%", valid34 & sub_idx & (df["prev_scis5d"] <= -0.020)),
            ("T-1 Top50成交占比前25%", valid34 & sub_idx & (df["prev_t50_sh"] >= df["prev_t50_sh_q75"])),
            ("T-1 机构主线放量前25%", valid34 & sub_idx & (df["prev_ml_p95"] >= df["prev_ml_q75"])),
        ]
        for nm, m in conds:
            s = df[m]
            if len(s) < 5: continue
            tot_c = s["cand34_cnt"].sum(); tot_p = s["promo34_cnt"].sum()
            tot_bc = s["buyable34_cnt"].sum(); tot_bp = s["buyable34_promo"].sum()
            tot_t = s["touch34_cnt"].sum()
            pr_all = tot_p / max(tot_c, 1) * 100
            pr_buy = tot_bp / max(tot_bc, 1) * 100
            bomb = (tot_t - tot_p) / max(tot_t, 1) * 100
            o2no = s["ret34_o2no"].mean() * 100
            o2nc = s["ret34_o2nc"].mean() * 100
            wipe_pct = ((s["cand34_cnt"] >= 3) & (s["promo34_cnt"] == 0)).sum() / max((s["cand34_cnt"] >= 3).sum(), 1) * 100
            print(f"  {nm:26s} D={len(s):4d} C={tot_c:4d} | 晋级={pr_all:5.1f}% (可买晋级={pr_buy:5.1f}%) 炸板={bomb:5.1f}% 团灭率={wipe_pct:4.1f}% | 买开次开={o2no:+5.2f}% 次收={o2nc:+5.2f}%")


if __name__ == "__main__":
    run_audit()
