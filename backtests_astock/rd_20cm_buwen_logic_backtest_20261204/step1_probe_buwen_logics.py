#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_probe_buwen_logics.py — B0 alignment, Killer Proxy (ZSXQ x Mcap) split audit, & 2021-2025 DEV probes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

OUT_DIR = Path(__file__).resolve().parent
CACHE_DIR = OUT_DIR / "_cache"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _metrics_lib as ml  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
IDX_CACHE = SIM / "backtests_astock/sandbox_lab/index_klines_5y_cache.json"
Q10_DATES = ["2026-07-02", "2026-07-22", "2026-08-03", "2026-08-05", "2026-08-06",
             "2026-08-18", "2026-10-21", "2026-10-26", "2026-11-03", "2026-11-05"]


def stats_slice(df: pd.DataFrame, col: str) -> dict:
    s = df[col].dropna().to_numpy(float)
    if len(s) == 0:
        return {"n": 0}
    return {
        "n": int(len(s)),
        "win%": round(float((s > 0).mean() * 100), 2),
        "mean%": round(float(s.mean() * 100), 2),
        "med%": round(float(np.median(s) * 100), 2),
        "loss5%": round(float((s <= -0.05).mean() * 100), 2),
        "nav_ew": round(float(np.prod(1.0 + s)), 3),
    }


def main() -> None:
    df = pd.read_parquet(CACHE_DIR / "pool_buwen_20cm.parquet")
    csi300 = {k: float(v) for k, v in json.loads(IDX_CACHE.read_text())["sh000300"].items()}
    csi1000 = json.loads((CACHE_DIR / "csi1000_daily.json").read_text())
    cal_dates = sorted(df["dt"].unique().tolist())

    hyg_p1 = (
        df["prev_is_zt"].eq(True)
        & (~df["prev_is_st"].eq(True))
        & (df["prev_listed_days"].fillna(0) > 20)
        & (~df["is_yizi_open"].eq(True))
        & (~df["prev_zdjk_active"].eq(True))
        & (~df["prev_halt_10d"].eq(True))
        & (~df["prev_reg_letter_10d"].eq(True))
        & (~df["reg_pre"].eq(True))
    )
    p1 = df.loc[hyg_p1].copy()
    p1["inst_net"] = p1["prev_lhb_inst_net_yi"].fillna(0.0)
    b0_pool = p1[p1["inst_net"] >= 0.8].copy()

    print("=== 1. B0 Baseline Verification (20cm ZT + LHB Inst >= 0.8yi, highest inst_net) ===")
    for nm, lo, hi in [("2021-2025", "2021-01-01", "2025-12-31"), ("Y2025_ZSXQ", "2025-02-13", "2025-12-31"),
                       ("Y2026_OOS", "2026-01-01", "2026-12-03"), ("2026_07_11", "2026-07-01", "2026-11-30")]:
        for hp in ("t1", "d3", "d4"):
            r = ml.simulate_single_slot(b0_pool, "inst_net", "stk_amt_mkt_bps", hp, lo, hi, cal_dates, csi300, csi1000)
            print(f"  {nm:10s} {hp}: n={r['n']:3d} win={r['slot_win_pct']:5.1f}% mean={r['slot_mean_pct']:+6.2f}% nav={r['slot_nav']:6.2f}x mdd={r['slot_mdd_pct']:5.1f}% | ew_d={r['ew_days']:3d} ew={r['ew_mean_pct']:+6.2f}%")

    q10_sub = b0_pool[b0_pool["dt"].isin(Q10_DATES)].sort_values(["dt", "inst_net"], ascending=[True, False]).drop_duplicates("dt")
    print("  Q10_10题 B0 (d3):", [(r["dt"], r["c6"], r["name"], round(r["d3_ret_030"]*100, 2)) for r in q10_sub.to_dict("records")])
    print("  Q10_10题 B0 d3 compound:", round((np.prod(1.0 + q10_sub["d3_ret_030"].to_numpy()) - 1.0) * 100, 2), "%")

    print("\n=== 2. Buwen Killer Proxy: ZSXQ x Mcap inside Inst >= 0.8yi (2025 DEV vs 2026 OOS) ===")
    z_sub = b0_pool[b0_pool["dt"] >= "2025-02-13"].copy()
    is_real = (z_sub["zsxq_rep_solid_180d"] >= 2) & (z_sub["mcap_pct_20cm"] >= 0.50)
    is_fake = (z_sub["zsxq_cov_180d"] <= 1) & (z_sub["mcap_pct_20cm"] < 0.50)
    z_sub["grp"] = np.where(is_real, "RealFund_ZSXQ+Big", np.where(is_fake, "FakeChan_NoZSXQ+Small", "Mid_Mixed"))
    for per, m_p in [("2025_DEV", z_sub["dt"] <= "2025-12-31"), ("2026_OOS", z_sub["dt"] >= "2026-01-01")]:
        print(f"  -- {per} --")
        for grp in ["RealFund_ZSXQ+Big", "Mid_Mixed", "FakeChan_NoZSXQ+Small"]:
            g_df = z_sub[m_p & (z_sub["grp"] == grp)]
            print(f"    {grp:22s} | T+1: {stats_slice(g_df, 't1_ret_030')} | SigT+3(D3): {stats_slice(g_df, 'd3_ret_030')} | D4: {stats_slice(g_df, 'd4_ret_030')}")

    print("\n=== 3. 2021-2025 DEV Univariate Signal Diagnostics on All Clean 20cm ZT Pool ===")
    dev = p1[p1["dt"] <= "2025-12-31"].copy()
    dev_z = p1[(p1["dt"] >= "2025-02-13") & (p1["dt"] <= "2025-12-31")].copy()
    checks = [
        ("LogicA_US_Bear(smh_dd20<-0.06 & smh_vs_ma20<0)", dev, (dev["smh_vs_ma20"] < 0) & (dev["smh_dd20"] < -0.06)),
        ("LogicA_TechLinked_in_US_Bear", dev, (dev["smh_vs_ma20"] < 0) & (dev["smh_dd20"] < -0.06) & (dev["theme_us_corr_60d"] > 0.15)),
        ("LogicA_US_PostDipBounce", dev, (dev["us_post_dip_bounce"] > 1.5)),
        ("LogicC_Microcap_Bot20%", dev, (dev["mcap_pct_20cm"] < 0.20)),
        ("LogicC_BigCap_Top35%", dev, (dev["mcap_pct_20cm"] >= 0.65)),
        ("LogicC_BigCap_when_BigEff45<0", dev, (dev["mcap_pct_20cm"] >= 0.65) & (dev["big_vs_mid_eff_d3_45d"] < -0.01)),
        ("LogicC_MidCap_when_BigEff45<0", dev, (dev["mcap_pct_20cm"].between(0.25, 0.65)) & (dev["big_vs_mid_eff_d3_45d"] < -0.01)),
        ("LogicD_OldLeader_zt60>=2", dev, (dev["prev_zt_cnt_60d"] >= 2)),
        ("LogicD_OldLeader_wave250>=0.60", dev, (dev["prev_max_wave_250d"] >= 0.60)),
        ("LogicD_CoreDragon_amtRk1&Tier>=3", dev, (dev["plate_amt_rank_20cm"] == 1) & (dev["plate_prev_zt_cnt"].fillna(0) >= 3)),
        ("LogicB_AirTheme_act20<=2", dev, (dev["plate_active_days_20d"] <= 2)),
        ("LogicB_SolidKPL_2025(ewma7>=50)", dev_z, (dev_z["kpl_solid_ewma_7d"].fillna(0) >= 50)),
        ("LogicB_AirKPL_2025(msg20==0)", dev_z, (dev_z["kpl_msg_20d_sum"].fillna(0) == 0)),
        ("LogicD_ZSXQ_Rep180>=2&Mcap>=50%", dev_z, (dev_z["zsxq_rep_solid_180d"] >= 2) & (dev_z["mcap_pct_20cm"] >= 0.50)),
    ]
    for nm, base, m in checks:
        print(f"  {nm:42s} | ON_d3: {stats_slice(base[m], 'd3_ret_030')} | OFF_d3: {stats_slice(base[~m], 'd3_ret_030')}")


if __name__ == "__main__":
    main()
