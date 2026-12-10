#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_f003_pre_board1_lurk.py — F003 Part 1: Quiet-Base Sudden Volume-Surge Up-Day (Non-ZT) Next-Day First-Board & Return Study."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
sys.path.insert(0, str(SIM / "factor_lab"))
import factor_test_kit as ftk

OUT = SIM / "backtests_astock/rd_factor_f003_quiet_vol_surge_20261210"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    c300, d2prev, _ = ftk.load_csi300()
    sfc = ftk.load_sfc(extra_cols=["amt_20d_mean", "dd_from_20d_high", "dist_ma60", "ret_20d"])
    print(f"Loaded SFC ({len(sfc):,} rows) in {time.time()-t0:.1f}s", flush=True)

    # First check 000430 张家界 exact recent bars to anchor exact definition!
    zjj = sfc[(sfc["code6"] == "000430") & (sfc["date"] >= "2026-11-20")][["date", "open", "high", "low", "close", "ret", "amt_yi", "amt_20d_mean", "turn_pct", "is_zt", "dist_ma60"]]
    print("\n=== 000430 张家界近期真实数据锚定 ===")
    print(zjj.to_string(index=False))

    # Scan ALL buyable 10cm & 20cm stocks over 2021-02-01..2026-12-03 for the exact "quiet base + sudden volume surge up-day (non-ZT)" signal on T-1!
    base_zt_10, base_zt_20 = [0, 0], [0, 0]  # [zt_cnt, tot]
    recs = []
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        n = len(dts)
        if n < 25:
            continue
        is_20 = (g["mkt"].iloc[0] == "20cm")
        op_lim = 0.195 if is_20 else 0.095
        is_st = g["is_st"].fillna(False).to_numpy(bool)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        op, hi, cl = g["open"].to_numpy(float), g["high"].to_numpy(float), g["close"].to_numpy(float)
        pc, ac = g["pre_close"].to_numpy(float), g["adj_close"].to_numpy(float)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        op_r = g["open_ret"].fillna(0.0).to_numpy(float)
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        dma60 = g["dist_ma60"].fillna(0.0).to_numpy(float)
        r20 = g["ret_20d"].fillna(0.0).to_numpy(float)

        # Prior 10d rolling avg amt (strictly causal: [j-11 .. j-2] for signal day s = j-1!)
        cs = np.concatenate([[0.0], np.cumsum(amt)])
        cs_zt = np.concatenate([[0], np.cumsum(is_zt.astype(int))])
        # Compute prior 10d max amt to enforce "很久没有放量了"!
        for i in range(21, n - 5):
            bd = dts[i]
            if bd < "2021-02-01" or bd > "2026-12-03":
                continue
            s = i - 1
            if is_st[s] or is_st[i] or ldays[s] <= 60 or amt[s] <= 0 or op[i] <= 0 or cl[i] <= 0 or amt[i] <= 0:
                continue
            if is_20:
                base_zt_20[1] += 1; base_zt_20[0] += int(is_zt[i])
            else:
                base_zt_10[1] += 1; base_zt_10[0] += int(is_zt[i])

            # Pre-filter: signal day s is UP (+1.5%..non-ZT) and volume surge >= 2.0x vs prior 10d avg!
            if is_zt[s] or ret[s] < 0.015:
                continue
            ma10_pre = (cs[s] - cs[s - 10]) / 10.0
            ma20_pre = (cs[s] - cs[s - 20]) / 20.0
            if ma10_pre <= 0.05 or ma20_pre <= 0.05:
                continue
            vr10 = amt[s] / ma10_pre
            vr20 = amt[s] / ma20_pre
            if vr10 < 2.0:
                continue
            # Check quiet base: zero ZT in prior 10 days [s-10..s-1] & quiet volume (max amt in [s-10..s-1] < 1.8 * ma20_pre)
            zt_pre10 = int(cs_zt[s] - cs_zt[s - 10])
            zt_pre20 = int(cs_zt[s] - cs_zt[s - 20])
            max_pre10 = float(np.max(amt[s - 10:s]))
            quiet_vol10 = (max_pre10 < 1.8 * ma20_pre)
            quiet_vol15 = (float(np.max(amt[s - 15:s])) < 1.8 * ma20_pre)
            if zt_pre10 > 0 or not quiet_vol10:
                continue
            if (is_yz[i] and is_zt[i]) or op_r[i] >= op_lim:
                continue
            ao = ac[i] * (op[i] / cl[i])
            if ao <= 0:
                continue
            # Exit 1: Simple2 (buy T open; if T ZT ride until first non-ZT close, else T+1 close; defer yizi DT)
            ex_i = i + 1
            if is_zt[i]:
                while ex_i < n - 1 and is_zt[ex_i]:
                    ex_i += 1
            while ex_i < n - 1 and (is_yz[ex_i] and is_dt[ex_i]):
                ex_i += 1
            r_s2 = (ac[ex_i] / ao) * (1.0 - ftk.FEE_RT) - 1.0
            # Exit 2: D3 close & D5 close
            e3 = min(i + 2, n - 1)
            while e3 < n - 1 and (is_yz[e3] and is_dt[e3]): e3 += 1
            e5 = min(i + 4, n - 1)
            while e5 < n - 1 and (is_yz[e5] and is_dt[e5]): e5 += 1
            r_d3 = (ac[e3] / ao) * (1.0 - ftk.FEE_RT) - 1.0
            r_d5 = (ac[e5] / ao) * (1.0 - ftk.FEE_RT) - 1.0
            # Upper shadow on signal day s
            up_sh = (hi[s] - max(op[s], cl[s])) / pc[s] if pc[s] > 0 else 0.0
            recs.append({
                "buy_date": bd, "exit_date": dts[ex_i], "code6": c6, "is_20": is_20,
                "t1_amt_yi": float(amt[s]), "t1_ret": float(ret[s]), "vr10": float(vr10), "vr20": float(vr20),
                "zt_pre20": zt_pre20, "quiet15": quiet_vol15, "dma60": float(dma60[s]), "r20": float(r20[s]),
                "up_sh": float(up_sh), "open_ret": float(op_r[i]), "t_is_zt": bool(is_zt[i]),
                "net_ret": float(r_s2), "r_d3": float(r_d3), "r_d5": float(r_d5),
            })

    df = pd.DataFrame(recs)
    df.to_parquet(OUT / "f003_lurk_candidates.parquet", index=False)
    print(f"\n全市场基准次日涨停率: 10cm={base_zt_10[0]/base_zt_10[1]*100:.2f}%, 20cm={base_zt_20[0]/base_zt_20[1]*100:.2f}% | 命中静默突放量阳={len(df):,}条 ({time.time()-t0:.1f}s)", flush=True)

    rows = []
    for mkt_lbl, mdf in [("10cm", df[~df["is_20"]]), ("20cm", df[df["is_20"]])]:
        sub_defs = [
            ("ALL_静默突放量(vr10>=2x,涨>=1.5%)", pd.Series(True, index=mdf.index)),
            ("强突放量(vr10>=3x,15日静默)", (mdf["vr10"] >= 3.0) & mdf["quiet15"]),
            ("低位缩量底(低于MA60+20日无板+vr>=2.5x)", (mdf["dma60"] < 0.0) & (mdf["zt_pre20"] == 0) & (mdf["vr10"] >= 2.5)),
            ("张家界同款(低位MA60下+vr>=2.5x+小中阳1.5~6%+次日平低开-2~+2%)", (mdf["dma60"] < 0.0) & (mdf["zt_pre20"] == 0) & (mdf["vr10"] >= 2.5) & mdf["t1_ret"].between(0.015, 0.06) & mdf["open_ret"].between(-0.02, 0.02)),
            ("张家界同款+次日高开确认(+2%~+5%)", (mdf["dma60"] < 0.0) & (mdf["zt_pre20"] == 0) & (mdf["vr10"] >= 2.5) & mdf["t1_ret"].between(0.015, 0.06) & mdf["open_ret"].between(0.02, 0.05)),
            ("干净实阳(上影<2%+vr>=3x+低位)", (mdf["dma60"] < 0.0) & (mdf["up_sh"] < 0.02) & (mdf["vr10"] >= 3.0)),
            ("长上影试盘(上影>=3%+vr>=2.5x+低位)", (mdf["dma60"] < 0.0) & (mdf["up_sh"] >= 0.03) & (mdf["vr10"] >= 2.5)),
        ]
        for sn, sm in sub_defs:
            for ep, em in [("21-24", mdf["buy_date"] < "2025-01-01"), ("25-26", mdf["buy_date"] >= "2025-01-01"), ("5Y", pd.Series(True, index=mdf.index))]:
                x = mdf[sm & em]
                st = ftk.d15_eval(x, c300, d2prev, f"{mkt_lbl}|{ep}|{sn}")
                st["next_zt%"] = round(float(x["t_is_zt"].mean() * 100), 2) if len(x) else 0.0
                st["d3_dew%"] = round(float(x.groupby("buy_date")["r_d3"].mean().mean() * 100), 2) if len(x) else 0.0
                st["d5_dew%"] = round(float(x.groupby("buy_date")["r_d5"].mean().mean() * 100), 2) if len(x) else 0.0
                rows.append(st)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "f003_lurk_summary.csv", index=False)
    print("\n=== [F003 Part 1] 静默突放量阳次日抓首板 & 实买收益 (80bps) ===")
    p5 = res[res["label"].str.contains(r"\|(5Y|25-26)\|")]
    print(p5[["label", "n_raw", "next_zt%", "raw_wr%", "dew_avg%", "d3_dew%", "d5_dew%", "bl7%", "slot_avg%", "nav80x", "ex300x"]].to_string(index=False))


if __name__ == "__main__":
    main()
