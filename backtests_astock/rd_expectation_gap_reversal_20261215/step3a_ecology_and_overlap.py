#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3a_ecology_and_overlap.py — Ecology shift t-tests, B_Zhaban <10Y vs >=10Y, Y4a/Abn overlap."""
from __future__ import annotations

import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from common_lib import CACHE_DIR, OUT_DIR, SIM, d15_eval_slice, load_indices_and_csi300  # noqa: E402

PERIODS = [
    ("21-24", "2021-01-04", "2024-12-31"),
    ("2025", "2025-01-01", "2025-12-31"),
    ("26_OOS", "2026-01-01", "2026-12-11"),
    ("26_H2", "2026-07-01", "2026-12-11"),
    ("25-26", "2025-01-01", "2026-12-11"),
    ("5Y", "2021-01-04", "2026-12-11"),
]


def main() -> None:
    bms, d2prev, _ = load_indices_and_csi300()
    c300 = bms["sh000300"]
    df2 = pd.read_parquet(CACHE_DIR / "dir2_10cm.parquet")
    b2 = df2[df2["t0_buyable"]].copy()

    # 1. B_Zhaban_Damian split by t1_amt_yi (<10 vs >=10) and open_bucket under ALL_AMT and GE13T
    bz = b2[b2["in_b"].fillna(False) & ((b2["t1_ret"] < 0.0) | (b2["t1_intra_ret"] <= -0.05))].copy()
    bz_rows = []
    for sz_lbl, sz_m in [("LT10Y", bz["t1_amt_yi"] < 10.0), ("GE10Y", bz["t1_amt_yi"] >= 10.0), ("GE10Y_Red", (bz["t1_amt_yi"] >= 10.0) & (bz["t1_ret"] < 0.0))]:
        for reg_lbl, reg_m in [("ALL", pd.Series(True, index=bz.index)), ("GE13T", bz["mkt_amt_t1_t"] >= 1.3)]:
            sub = bz[sz_m & reg_m]
            for b_lbl, lo_o, hi_o in [("[+1%,+6%)", 0.01, 0.06), ("[+2%,+5%)", 0.02, 0.05), ("[+5%,+9.5%)", 0.05, 0.095), ("W2S_[+2%,+9.5%)", 0.02, 0.095)]:
                bdf = sub[(sub["t0_open_ret"] >= lo_o) & (sub["t0_open_ret"] < hi_o)]
                for pname, lo_d, hi_d in PERIODS:
                    sdf = bdf[(bdf["buy_date"] >= lo_d) & (bdf["buy_date"] <= hi_d)]
                    st = d15_eval_slice(sdf, c300, d2prev, lo_d, hi_d)
                    st.update({"size": sz_lbl, "regime": reg_lbl, "bucket": b_lbl, "period": pname})
                    bz_rows.append(st)
    bz_df = pd.DataFrame(bz_rows)
    bz_df.to_csv(OUT_DIR / "b_zhaban_size_split.csv", index=False)
    print("=== B_ZHABAN SIZE SPLIT (GE13T, W2S_[+2%,+9.5%) & [+2%,+5%)) ===")
    print(bz_df[(bz_df["regime"] == "GE13T") & (bz_df["bucket"].isin(["[+1%,+6%)", "[+2%,+5%)", "W2S_[+2%,+9.5%)"])) & (bz_df["period"].isin(["21-24", "2025", "26_OOS", "26_H2"]))][["size", "bucket", "period", "n_raw", "seal_t0%", "intra_t0%", "dew_avg%", "dew_wr%", "bl7%", "indep_dew%", "ex_top5_dew%", "nav80x", "ex300x"]].to_string(index=False))

    # 2. Overlap with Y4a_GZB and AbnCombo_V3
    y4a = pd.read_parquet(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track1_y4a_y5/y4a/opt_trades.parquet")
    y4a["code6"] = y4a["code6"].astype(str).str.zfill(6)
    y4a["buy_date"] = y4a["buy_date"].astype(str).str[:10]
    y4a_keys = set(zip(y4a["buy_date"], y4a["code6"]))

    bz_w2s_ge13 = bz[(bz["mkt_amt_t1_t"] >= 1.3) & (bz["t0_open_ret"] >= 0.02) & (bz["t0_open_ret"] < 0.095)].copy()
    bz_w2s_ge13["in_y4a"] = [(r.buy_date, r.code6) in y4a_keys for r in bz_w2s_ge13.itertuples(index=False)]
    print(f"\nOverlap bz_w2s_ge13 (n={len(bz_w2s_ge13)}) with Y4a (n={len(y4a)}): {int(bz_w2s_ge13['in_y4a'].sum())}")
    for tag, m in [("in_y4a==True", bz_w2s_ge13["in_y4a"]), ("in_y4a==False & >=10Y", (~bz_w2s_ge13["in_y4a"]) & (bz_w2s_ge13["t1_amt_yi"] >= 10.0)), ("in_y4a==False & <10Y", (~bz_w2s_ge13["in_y4a"]) & (bz_w2s_ge13["t1_amt_yi"] < 10.0))]:
        sub = bz_w2s_ge13[m]
        p21 = sub[sub["buy_date"] < "2025-01-01"]
        p25 = sub[sub["buy_date"] >= "2025-01-01"]
        print(f"  {tag}: n21={len(p21)} avg21={p21['s2_ret'].mean()*100 if len(p21) else 0:.2f}% | n25={len(p25)} avg25={p25['s2_ret'].mean()*100 if len(p25) else 0:.2f}% wr25={(p25['s2_ret']>0).mean()*100 if len(p25) else 0:.1f}%")

    # 3. Inspect D2_Abn10_0_105 in 2026 OOS (n=39) & AbnCombo_V3 overlap
    abn = pd.read_parquet(SIM / "backtests_astock/rd_subacct_v3_opt_20261214/track2_abn_m5b/abn_combo/opt_trades.parquet")
    abn["code6"] = abn["code6"].astype(str).str.zfill(6)
    abn["buy_date"] = abn["buy_date"].astype(str).str[:10]
    abn_keys = set(zip(abn["buy_date"], abn["code6"]))
    d_abn = b2[b2["in_d"].fillna(False) & (b2["t1_sp10"] > 0.0) & (b2["t1_sp10"] <= 10.5)].copy()
    d_abn["in_abn"] = [(r.buy_date, r.code6) in abn_keys for r in d_abn.itertuples(index=False)]
    print(f"\nD2_Abn10_0_105 overlap with AbnCombo_V3: {int(d_abn['in_abn'].sum())} / {len(d_abn)}")
    d26 = d_abn[d_abn["buy_date"] >= "2026-01-01"].sort_values("buy_date")
    print("D2_Abn10_0_105 in 2026 OOS top/bot & distribution:")
    print(d26[["buy_date", "code6", "name", "t1_streak", "t1_sp10", "t1_zdjk", "t1_reg_letter_10d", "t0_open_ret", "t0_is_zt", "s2_ret"]].to_string(index=False))

    # 4. Ecology shift statistical test on GE13T (controlling for market volume!)
    df1 = pd.read_parquet(CACHE_DIR / "dir1_10cm.parquet")
    from step1_run_dir1_and_sell_audit import add_tier_flags
    df1 = add_tier_flags(df1)
    eco_rows = []
    for name, sub in [
        ("D1_T1_YiziShrink_Buy_<2%", df1[df1["t0_buyable"] & df1["tier1_tight"] & (df1["t0_open_ret"] < 0.02)]),
        ("D1_T1_YiziShrink_Sell_<0%", df1[df1["tier1_tight"] & (df1["t0_open_ret"] < 0.0)]),
        ("D1_T2_EarlySeal_Sell_<+1%", df1[df1["tier2_early"] & (df1["t0_open_ret"] < 0.01)]),
        ("D2_A_Lanban_W2S_[+2,+9.5)", b2[b2["in_a"].fillna(False) & (b2["t0_open_ret"] >= 0.02)]),
        ("D2_A_Lanban_HiOpen_[+5,+9.5)", b2[b2["in_a"].fillna(False) & (b2["t0_open_ret"] >= 0.05)]),
        ("D2_B_Zhaban_W2S_[+2,+9.5)", bz[(bz["t0_open_ret"] >= 0.02)]),
        ("D2_C_Duan3_W2S_[+2,+9.5)", b2[b2["in_c"].fillna(False) & (b2["t1_ret"] <= -0.03) & (b2["t0_open_ret"] >= 0.02)]),
    ]:
        for reg_lbl, rmask in [("ALL", pd.Series(True, index=sub.index)), ("GE13T", sub["mkt_amt_t1_t"] >= 1.3)]:
            sr = sub[rmask]
            for pname, lo_d, hi_d in [("21-24", "2021-01-04", "2024-12-31"), ("2025", "2025-01-01", "2025-12-31"), ("26_OOS", "2026-01-01", "2026-12-11"), ("26_H2", "2026-07-01", "2026-12-11")]:
                p = sr[(sr["buy_date"] >= lo_d) & (sr["buy_date"] <= hi_d)]
                if p.empty:
                    continue
                if "Sell_" in name:
                    val = (p["held_cut0925_ret"] - p["held_ride_ret"]).to_numpy(float) * 100.0
                    val2 = (p["held_cut0925_ret"] - p["held_t0c_ret"]).to_numpy(float) * 100.0
                    eco_rows.append({"item": name, "regime": reg_lbl, "period": pname, "n": len(p), "metric": "cut_vs_ride_pp", "mean": round(val.mean(), 2), "t_stat": round(val.mean() / (val.std(ddof=1) / np.sqrt(len(val))), 2) if len(val) > 2 and val.std() > 0 else 0.0, "aux_intra_or_t0c": round(val2.mean(), 2), "seal%": round(p["t0_is_zt"].mean() * 100, 1)})
                else:
                    val = p["s2_ret"].to_numpy(float) * 100.0
                    inr = p["t0_intra_ret"].to_numpy(float) * 100.0
                    eco_rows.append({"item": name, "regime": reg_lbl, "period": pname, "n": len(p), "metric": "s2_ret%", "mean": round(val.mean(), 2), "t_stat": round(val.mean() / (val.std(ddof=1) / np.sqrt(len(val))), 2) if len(val) > 2 and val.std() > 0 else 0.0, "aux_intra_or_t0c": round(inr.mean(), 2), "seal%": round(p["t0_is_zt"].mean() * 100, 1)})
    eco_df = pd.DataFrame(eco_rows)
    eco_df.to_csv(OUT_DIR / "ecology_shift_stats.csv", index=False)
    print("\n=== ECOLOGY SHIFT STATS ===")
    print(eco_df.to_string(index=False))
    del df1, df2, b2
    gc.collect()


if __name__ == "__main__":
    main()
