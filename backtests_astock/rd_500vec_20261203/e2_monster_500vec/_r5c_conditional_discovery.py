#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_r5c_conditional_discovery.py — Conditional 606-Factor Discovery INSIDE High-Elasticity Pool (W2>=75 & G16)
+ EOD vs T+1 Open with High-WR Exits strictly inside IS (<= 2023-12-31).
Zero VAL, Zero VAULT, Zero yfinance (D12).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _hub_500vec import CACHE_DIR, WORK_DIR, load_price_hub
from _exits_500vec import IS_SUBPERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch

OLD_SC_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_10round_20261202/e2_monster_wave2_10r")
if str(OLD_SC_DIR) not in sys.path:
    sys.path.insert(0, str(OLD_SC_DIR))
from _scorecard_14f import compute_w2_14f_pro

EXCLUDE_EOD = {"alt_gb_read_cs_pct", "alt_gb_cmt_ratio", "d7_gb_3d", "d7_gb_pre15_t", "d7_xq_vs_gb_3d"}


def main() -> None:
    t0 = time.time()
    df_is = pd.read_parquet(CACHE_DIR / "is_600f_exits.parquet")
    assert df_is["date"].max() <= "2023-12-31"
    dim_map: dict[str, str] = json.loads((CACHE_DIR / "factor_meta_600.json").read_text(encoding="utf-8"))

    hub = load_price_hub(end_cutoff="2023-12-31")
    d = hub["d"]
    sh = build_sell_helpers(d, strict_dt_close=True)
    df_is["ti_hub"] = df_is["date"].map(d["d2i"]).astype(np.int32)
    df_is["j_hub"] = df_is["code"].map(d["c2j"]).astype(np.int32)
    df_is["buy_ti_hub"] = df_is["ti_hub"]
    df_is["sc_w2"], _ = compute_w2_14f_pro(df_is)

    # Focus on W2 >= 75 + G16 + 10cm + amt >= 1.5yi + days >= 180
    m_base = (
        (df_is["is_20"] == 0)
        & (df_is["amt_t_yi"] >= 1.5)
        & (df_is["days_listed_hub"] >= 180)
        & (df_is["d8_mkt_ew_ret_5d"] > -0.03)
        & (df_is["d8_mkt_zhaban_rate_t"] < 0.36)
        & (df_is["sc_w2"] >= 75)
    )
    sub = df_is[m_base].copy().reset_index(drop=True)
    print(f"IS Conditional Pool (W2>=75 + G16): n={len(sub)} rows | W2>=85: n={int((sub['sc_w2']>=85).sum())}")

    # 1. Scan ALL 606 factors inside W2>=75 + G16 for predicting BOTH return (TP15D7/TP12D5) and WIN RATE!
    y15 = (1.0 + sub["r4_TP15D7_ret"].to_numpy(float)) * 0.997 - 1.0
    y12 = (1.0 + sub["r4_TP12D5_ret"].to_numpy(float)) * 0.997 - 1.0
    ysp = (1.0 + sub["r4_SPL716D5_ret"].to_numpy(float)) * 0.997 - 1.0
    yr_a = sub["date"].str[:4].to_numpy()

    cond_rows = []
    for fn, dim in dim_map.items():
        if fn not in sub.columns or fn in EXCLUDE_EOD or fn.startswith("t1o_"):
            continue
        x = sub[fn].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y15) & np.isfinite(y12)
        if ok.sum() < 100 or np.std(x[ok]) < 1e-12:
            continue
        xv, v15, v12, vsp, yrv = x[ok], y15[ok], y12[ok], ysp[ok], yr_a[ok]
        ic15 = float(spearmanr(xv, v15)[0])
        ic12 = float(spearmanr(xv, v12)[0])
        icsp = float(spearmanr(xv, vsp)[0])
        ic_wr12 = float(spearmanr(xv, (v12 > 0).astype(float))[0])

        # Top vs Bot 25% spread inside W2>=75
        uq = np.unique(xv)
        if len(uq) <= 3:
            hi, lo = xv == uq[-1], xv == uq[0]
        else:
            q25, q75 = np.nanpercentile(xv, [25.0, 75.0])
            hi, lo = xv >= q75, xv <= q25
            if hi.sum() < 20 or lo.sum() < 20:
                med = np.median(xv); hi, lo = xv > med, xv <= med
        if not hi.any() or not lo.any():
            continue
        wr_h, wr_l = float((v12[hi] > 0).mean() * 100), float((v12[lo] > 0).mean() * 100)
        m15_h, m15_l = float(v15[hi].mean() * 100), float(v15[lo].mean() * 100)
        m12_h, m12_l = float(v12[hi].mean() * 100), float(v12[lo].mean() * 100)

        sgn = 1 if ic12 >= 0 else -1
        c3 = 0
        for yy in ("2021", "2022", "2023"):
            ym = yrv == yy
            if ym.sum() >= 25 and np.std(xv[ym]) > 1e-12:
                ry = float(spearmanr(xv[ym], v12[ym])[0])
                if np.isfinite(ry) and ry * sgn > 0:
                    c3 += 1

        cond_rows.append({
            "factor": fn, "dim": dim, "ic15": round(ic15, 4), "ic12": round(ic12, 4),
            "ic_wr12": round(ic_wr12, 4), "icsp": round(icsp, 4),
            "wr12_hi": round(wr_h, 1), "wr12_lift": round(wr_h - wr_l, 1),
            "m15_hi": round(m15_h, 2), "m15_lift": round(m15_h - m15_l, 2),
            "m12_lift": round(m12_h - m12_l, 2), "yr3": f"{c3}/3",
        })

    cdf = pd.DataFrame(cond_rows)
    cdf["abs_combo"] = cdf["ic12"].abs() + cdf["ic_wr12"].abs() + cdf["ic15"].abs()
    c3_df = cdf[cdf["yr3"] == "3/3"].sort_values("abs_combo", ascending=False)
    print("\n=== Top 30 Conditional Factors INSIDE W2>=75+G16 (3/3 yr consistent in IS!) ===")
    print(c3_df.drop(columns=["abs_combo"]).head(30).to_string(index=False))

    # 2. Also test T+1 Open (T1O) on W2>=80 with TP12_D5, BE7_15_D5, SPL_7_16_D5 in IS!
    print("\n=== Check T+1 Open (T1O) on W2>=85 & W2>=80 in IS across High-WR Exits ===")
    sub_t1 = sub[(sub["sc_w2"] >= 80) & (sub["can_t1o"] == 1) & (sub["true_veto_t1"] == 0)].copy().reset_index(drop=True)
    sub_t1["buy_ti_hub"] = sub_t1["ti_hub"] + 1
    sub_t1 = simulate_exits_batch(
        sh, sub_t1,
        [
            ("t1_TP15D7", "X_TP_STALL_15_7", None),
            ("t1_TP12D5", "X_TP_STALL_12_5", None),
            ("t1_BE715D5", "X_BE_WIN_RIDE", {"tp": 0.15, "arm_h": 0.07, "be_floor": 1.015, "stall_day": 5}),
            ("t1_SPL716D5", "X_SPLIT_LADDER", {"tp1": 0.07, "tp2": 0.16, "w1": 0.50, "be_floor": 1.005, "stall_day": 5}),
        ],
        is_eod=False,
    )
    for lbl, m_t in [
        ("T1O_W2>=85", sub_t1["sc_w2"] >= 85),
        ("T1O_W2>=85_etfEx>=-0.5%", (sub_t1["sc_w2"] >= 85) & (sub_t1["t1o_rd50_etf_ex1000"] >= -0.005)),
        ("T1O_W2>=83_etfEx>=0", (sub_t1["sc_w2"] >= 83) & (sub_t1["t1o_rd50_etf_ex1000"] >= 0.0)),
    ]:
        for ex in ("t1_TP15D7", "t1_TP12D5", "t1_BE715D5", "t1_SPL716D5"):
            ev = eval_d15_modern(sub_t1[m_t], f"{ex}_ret", f"{ex}_ex", "sc_w2", d["dates"], d["csi300_c"], {"IS_20_23": IS_SUBPERIODS["IS_20_23"]}, costs_bps=(30,))
            s1 = ev["IS_20_23"]["costs"].get("30bps", {}).get("s1", {})
            print(f"  {lbl:26s} | {ex:11s} | n={s1.get('n',0):2d} wr={s1.get('wr_pct',0):5.1f}% mean={s1.get('mean_pct',0):+5.2f}% med={s1.get('med_pct',0):+5.2f}% mult={s1.get('mult',1):5.2f}x mdd={s1.get('mdd_pct',0):4.1f}%")

    print(f"\n[R5c Done] Elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
