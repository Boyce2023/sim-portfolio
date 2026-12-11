import os, sys; assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
RD049_DIR = ROOT / "sim-portfolio/backtests_astock2/rd049_traffic_light_granular_20261126"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/tgb_top10_wave1_20261211/w1_d_breadth_l51"
sys.path.insert(0, str(RD049_DIR))

import _rd049_common as cm


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return (inter / union) if union > 0 else 0.0


def main() -> None:
    mb = pd.read_parquet(ROOT / "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet")
    mb["date"] = pd.to_datetime(mb["date"]).dt.strftime("%Y-%m-%d")

    reg = pd.read_parquet(RD049_DIR / "_cache/rd049_daily_regime_pit.parquet")
    reg2 = cm.build_2d_states(reg, y_cut=42.0, x_sh=20.0, x_dp=42.0)
    reg2["date"] = reg2["trade_date"].astype(str).str[:10]

    # IMPORTANT SHIFT CHECK ON RD049:
    # In rd049_daily_regime_pit.parquet, row `trade_date == T` holds T-1 closed features (`*_t1`),
    # because RD049 used `trade_date` as the BUY day (`S+1`).
    # Meanwhile, `mb` on `date == S` holds EOD `S` breadth (`adv_pct`), which corresponds to `t1_adv_pct` on `S+1`!
    # Let's verify BOTH same-date and shifted alignment so we report the exact true relationship!
    df_panel = pd.read_parquet(
        L50_DIR / "l50_master_panel_2021_2026.parquet",
        columns=["date", "ew_dd20", "mkt_up_ratio"],
    ).drop_duplicates("date")

    m = mb.merge(df_panel, on="date", how="inner").merge(
        reg2[["date", "X_score", "Y_score", "R_union", "is_red_floor", "light_5"]],
        on="date", how="left",
    ).sort_values("date").reset_index(drop=True)

    # Shift RD049 back by 1 trading day: `light_5_at_S1` on row `date = S` is RD049's state on `S+1` (built from S's close!)
    m["X_score_S_eod"] = m["X_score"].shift(-1)
    m["Y_score_S_eod"] = m["Y_score"].shift(-1)
    m["R_union_S_eod"] = m["R_union"].shift(-1)
    m["is_red_floor_S_eod"] = m["is_red_floor"].shift(-1)
    m["light_5_S_eod"] = m["light_5"].shift(-1)

    m_valid = m.dropna(subset=["R_union_S_eod"]).copy()
    print(f"Aligned daily sample (2021-01-04..{m_valid['date'].max()}): N_days={len(m_valid)}")

    # Verify RD049 alignment via Pearson corr of hs_r1_t1 vs CSI300 or med_ret vs alla_med_r1_pct_t1
    print("\n=== Pearson r of adv_pct (at S 15:00) vs L5.1 & RD049 (aligned at S 15:00 -> S+1 open) ===")
    for col in ["mkt_up_ratio", "ew_dd20", "X_score_S_eod", "Y_score_S_eod", "R_union_S_eod", "X_score", "Y_score", "R_union"]:
        r_val = m_valid["adv_pct"].corr(m_valid[col].astype(float))
        print(f"  corr(adv_pct, {col:<18s}) = {r_val:+.4f}")

    # Jaccard overlap of adv_pct < thr with RD049 traffic light tiers (aligned at S 15:00 -> S+1 open)
    rd_yellow_plus = m_valid["light_5_S_eod"].isin(["L3_浅黄预警", "L4_深黄主跌", "L5_红灯地板"]).to_numpy()
    rd_l2_plus = m_valid["light_5_S_eod"].isin(["L2_绿灯内杀", "L3_浅黄预警", "L4_深黄主跌", "L5_红灯地板"]).to_numpy()
    rd_l4_plus = m_valid["light_5_S_eod"].isin(["L4_深黄主跌", "L5_红灯地板"]).to_numpy()
    rd_red = m_valid["is_red_floor_S_eod"].astype(bool).to_numpy()
    ew_dd_5 = (m_valid["ew_dd20"] <= -0.05).to_numpy()

    print("\n=== Daily Jaccard Overlap & Binary Pearson r ===")
    rows = []
    for thr in (25, 30, 35, 37, 40, 45):
        a = (m_valid["adv_pct"] < thr).to_numpy()
        rec = {"thr": f"<{thr}%", "days": int(a.sum()), "pct_days": round(float(a.mean() * 100), 1)}
        for nm, b in [("RD049_L3+", rd_yellow_plus), ("RD049_L2+", rd_l2_plus), ("RD049_L4+", rd_l4_plus), ("RD049_L5", rd_red), ("L51_ewdd20<=-5%", ew_dd_5)]:
            rec[f"Jac_{nm}"] = round(jaccard(a, b), 4)
            rec[f"Phi_{nm}"] = round(float(np.corrcoef(a.astype(float), b.astype(float))[0, 1]), 4)
        rows.append(rec)
    print(pd.DataFrame(rows).to_string(index=False))

    # Also check overlap specifically on L5.1 DEV25 non-POL signal days!
    sig_df = pd.read_csv(OUT_DIR / "l51_dev25_signals_with_breadth.csv")
    np_days = sig_df[sig_df["branch"] != "POL"][["date", "adv_pct", "ew_dd20"]].drop_duplicates("date")
    np_m = np_days.merge(m_valid[["date", "X_score_S_eod", "Y_score_S_eod", "R_union_S_eod", "light_5_S_eod"]], on="date", how="left")
    print(f"\n=== On DEV25 L5.1 Non-POL Signal Days (D={len(np_m)}) ===")
    print(f"  corr(adv_pct, R_union_S_eod) = {np_m['adv_pct'].corr(np_m['R_union_S_eod']):+.4f}")
    print(f"  corr(adv_pct, X_score_S_eod) = {np_m['adv_pct'].corr(np_m['X_score_S_eod']):+.4f}")
    print(f"  corr(adv_pct, ew_dd20)       = {np_m['adv_pct'].corr(np_m['ew_dd20']):+.4f}")
    for thr in (30, 35, 37, 40):
        a = (np_m["adv_pct"] < thr).to_numpy()
        b = np_m["light_5_S_eod"].isin(["L3_浅黄预警", "L4_深黄主跌", "L5_红灯地板"]).to_numpy()
        b2 = np_m["light_5_S_eod"].isin(["L2_绿灯内杀", "L3_浅黄预警", "L4_深黄主跌", "L5_红灯地板"]).to_numpy()
        print(f"  NonPOL days <{thr}% (n={int(a.sum())}): Jac(L3+)={jaccard(a,b):.4f} Phi={np.corrcoef(a,b)[0,1]:+.4f} | Jac(L2+)={jaccard(a,b2):.4f} Phi={np.corrcoef(a,b2)[0,1]:+.4f}")

    pd.DataFrame(rows).to_csv(OUT_DIR / "collinearity_rd049_l51.csv", index=False)


if __name__ == "__main__":
    main()
