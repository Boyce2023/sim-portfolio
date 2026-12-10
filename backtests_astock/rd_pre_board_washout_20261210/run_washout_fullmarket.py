#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_washout_fullmarket.py — Unbiased 5Y Full-Market Pre-Board-1 Deep Washout Audit (D15, 80bps)."""
from __future__ import annotations
import json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT = SIM / "backtests_astock/rd_pre_board_washout_20261210"
OUT.mkdir(parents=True, exist_ok=True)
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
FEE_RT = 0.0080


def d15_eval(df: pd.DataFrame, c300: dict[str, float], d2prev: dict[str, str], label: str) -> dict:
    if df.empty:
        return {"label": label, "n_raw": 0, "days": 0, "n_slot": 0}
    r_raw = df["net_ret"].to_numpy(float) * 100.0
    g_day = df.groupby("buy_date")["net_ret"].mean() * 100.0
    # Single-slot non-overlapping (rank by t1_amt_yi descending, pure deterministic)
    top1 = df.sort_values(["buy_date", "t1_amt_yi"], ascending=[True, False]).drop_duplicates("buy_date", keep="first")
    taken, cur_ed = [], ""
    for r in top1.itertuples(index=False):
        if not cur_ed or r.buy_date > cur_ed:
            taken.append(r)
            cur_ed = r.exit_date
    tdf = pd.DataFrame(taken)
    rs = tdf["net_ret"].to_numpy(float) * 100.0
    nav = float(np.prod(1.0 + rs / 100.0))
    lo_d, hi_d = str(tdf["buy_date"].min()), str(tdf["exit_date"].max())
    dts = sorted(d for d in c300 if lo_d <= d <= hi_d)
    c3 = (c300[dts[-1]] / c300[d2prev.get(dts[0], dts[0])]) if len(dts) >= 2 and d2prev.get(dts[0], dts[0]) in c300 else 1.0
    w, l = r_raw[r_raw > 0], r_raw[r_raw <= 0]
    plr_raw = float(w.mean() / abs(l.mean())) if len(w) and len(l) else (99.0 if len(w) else 0.0)
    ws, ls = rs[rs > 0], rs[rs <= 0]
    plr_s = float(ws.mean() / abs(ls.mean())) if len(ws) and len(ls) else (99.0 if len(ws) else 0.0)
    return {
        "label": label, "n_raw": len(df), "days": len(g_day),
        "raw_wr%": round(float((r_raw > 0).mean() * 100.0), 1),
        "dew_avg%": round(float(g_day.mean()), 2),
        "dew_wr%": round(float((g_day > 0).mean() * 100.0), 1),
        "raw_plr": round(plr_raw, 2),
        "bl7%": round(float((r_raw <= -7.0).mean() * 100.0), 1),
        "n_slot": len(tdf), "slot_wr%": round(float((rs > 0).mean() * 100.0), 1),
        "slot_avg%": round(float(rs.mean()), 2), "slot_plr": round(plr_s, 2),
        "nav80x": round(nav, 2), "ex300x": round(nav / max(c3, 1e-6), 2),
    }


def main():
    t0 = time.time()
    idx_raw = json.loads(IDX_JSON.read_text())["sh000300"]
    c300 = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw.items()}
    dts_idx = sorted(c300.keys())
    d2prev = {dts_idx[i]: dts_idx[i - 1] for i in range(1, len(dts_idx))}

    cols = [
        "date", "code6", "mkt", "is_st", "listed_days", "open", "low", "close",
        "pre_close", "adj_close", "ret", "open_ret", "amt_yi", "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d",
    ]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10", "20cm"])].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    print(f"Loaded SFC ({len(sfc):,} rows) in {time.time()-t0:.1f}s", flush=True)

    recs = []
    for c6, g in sfc.groupby("code6", sort=False):
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        if not is_zt.any():
            continue
        dts = g["date"].tolist()
        mkt = g["mkt"].iloc[0]
        is_20 = (mkt == "20cm")
        op_lim = 0.195 if is_20 else 0.095
        is_st = g["is_st"].fillna(False).to_numpy(bool)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        op = g["open"].to_numpy(float)
        lo = g["low"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        pc = g["pre_close"].to_numpy(float)
        ac = g["adj_close"].to_numpy(float)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        op_r = g["open_ret"].fillna(0.0).to_numpy(float)
        amt = g["amt_yi"].fillna(0.0).to_numpy(float)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        stk = g["streak"].fillna(0).to_numpy(int)
        zt20 = g["zt_cnt_20d"].fillna(0).to_numpy(int)
        low_ret = np.where(pc > 0, lo / pc - 1.0, 0.0)
        n = len(dts)

        for i in range(2, n - 1):
            # Signal day T-1 = i-1 must be ZT; buy day = i
            k = int(stk[i - 1])
            if (not is_zt[i - 1]) or k < 1:
                continue
            bd = dts[i]
            if bd < "2021-02-01" or bd > "2026-12-03":
                continue
            if is_st[i - 1] or is_st[i] or ldays[i - 1] <= 20:
                continue
            # Exclude unbuyable yizi limit-up open (keep all buyable incl. bomb boards!)
            if op[i] <= 0 or cl[i] <= 0 or amt[i] <= 0 or (is_yz[i] and is_zt[i]) or op_r[i] >= op_lim:
                continue
            # Day BEFORE Board 1 of current streak: b1 = (i-1) - (k-1) = i - k; d0 = i - k - 1
            d0 = i - k - 1
            if d0 < 0 or pc[d0] <= 0 or cl[d0] <= 0:
                continue
            # Simple2 exit: buy D0 open; if D0 ZT ride until first non-ZT close, else D1 close; defer yizi DT
            ao = ac[i] * (op[i] / cl[i])
            if ao <= 0:
                continue
            ex_i = i + 1
            if is_zt[i]:
                while ex_i < n - 1 and is_zt[ex_i]:
                    ex_i += 1
            while ex_i < n - 1 and (is_yz[ex_i] and is_dt[ex_i]):
                ex_i += 1
            nr = (ac[ex_i] / ao) * (1.0 - FEE_RT) - 1.0
            if not np.isfinite(nr):
                continue
            b_grp = ("20cm_1进2" if k == 1 else "20cm_2板+") if is_20 else (
                "10cm_1进2" if k == 1 else ("10cm_2进3" if k == 2 else ("10cm_3进4" if k == 3 else "10cm_4进5+"))
            )
            recs.append({
                "buy_date": bd, "exit_date": dts[ex_i], "code6": c6, "grp": b_grp, "k": k, "is_20": is_20,
                "t1_amt_yi": float(amt[i - 1]), "open_ret": float(op_r[i]), "net_ret": float(nr),
                "d0_ret": float(ret[d0]), "d0_low": float(low_ret[d0]), "d0_open": float(op_r[d0]),
                "d0_is_dt": bool(is_dt[d0]), "d0_zt20": int(zt20[d0]),
                "d0_prev_zt": bool(d0 > 0 and is_zt[d0 - 1]),  # D0 itself was break-board day right after a prior ZT!
            })

    df = pd.DataFrame(recs)
    df.to_parquet(OUT / "fullmarket_pre_b1_washout.parquet", index=False)
    print(f"Built full-market board transitions: {len(df):,} rows in {time.time()-t0:.1f}s", flush=True)

    rows = []
    # 1. Core comparison across all 5 ladders + 1to2 split (Low-pos pit vs High-pos rebound)
    buckets_10 = [
        ("ALL_基准", lambda s: pd.Series(True, index=s.index)),
        ("D0收跌<=-7%(深阴)", lambda s: s["d0_ret"] <= -0.07),
        ("D0跌停(极阴反包)", lambda s: s["d0_is_dt"]),
        ("D0盘中<=-7%(全部)", lambda s: s["d0_low"] <= -0.07),
        ("D0盘中<=-7%且拉回(长下影)", lambda s: (s["d0_low"] <= -0.07) & (s["d0_ret"] > -0.07)),
        ("D0收跌-7%至-5%", lambda s: (s["d0_ret"] > -0.07) & (s["d0_ret"] <= -0.05)),
        ("D0收跌-5%至-2%", lambda s: (s["d0_ret"] > -0.05) & (s["d0_ret"] <= -0.02)),
        ("D0收-2%至+2%(平盘)", lambda s: (s["d0_ret"] > -0.02) & (s["d0_ret"] <= 0.02)),
        ("D0收>+2%(先涨)", lambda s: s["d0_ret"] > 0.02),
    ]
    buckets_20 = buckets_10 + [
        ("D0收跌<=-10%(20cm深阴)", lambda s: s["d0_ret"] <= -0.10),
        ("D0盘中<=-10%(20cm深洗)", lambda s: s["d0_low"] <= -0.10),
        ("D0盘中<=-10%拉回", lambda s: (s["d0_low"] <= -0.10) & (s["d0_ret"] > -0.10)),
    ]

    subsets = [
        ("10cm_1进2", df[df["grp"] == "10cm_1进2"], buckets_10),
        ("10cm_1进2_低位无板(zt20=0)", df[(df["grp"] == "10cm_1进2") & (df["d0_zt20"] == 0)], buckets_10[:6]),
        ("10cm_1进2_强势反包(zt20>=1)", df[(df["grp"] == "10cm_1进2") & (df["d0_zt20"] >= 1)], buckets_10[:6]),
        ("10cm_1进2_断板首阴次日反包(D-1是板)", df[(df["grp"] == "10cm_1进2") & (df["d0_prev_zt"])], buckets_10[:6]),
        ("10cm_2进3", df[df["grp"] == "10cm_2进3"], buckets_10),
        ("10cm_3进4", df[df["grp"] == "10cm_3进4"], buckets_10),
        ("10cm_4进5+", df[df["grp"] == "10cm_4进5+"], buckets_10[:6]),
        ("20cm_1进2", df[df["grp"] == "20cm_1进2"], buckets_20),
        ("20cm_1进2_断板首阴反包", df[(df["grp"] == "20cm_1进2") & (df["d0_prev_zt"])], buckets_20[:5] + buckets_20[9:]),
        ("20cm_2板+", df[df["grp"] == "20cm_2板+"], buckets_20[:5] + buckets_20[9:]),
    ]
    for gname, gdf, bks in subsets:
        for ep, em in [("21-24", gdf["buy_date"] < "2025-01-01"), ("25-26", gdf["buy_date"] >= "2025-01-01"), ("5Y", gdf["buy_date"] >= "2021-01-01")]:
            sub_e = gdf[em]
            for bname, fn in bks:
                m = fn(sub_e)
                rows.append(d15_eval(sub_e[m], c300, d2prev, f"{gname}|{ep}|{bname}"))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "fullmarket_washout_summary.csv", index=False)
    # Print compact 5Y + 25-26 summary
    # Print 20cm 5Y + 21-24 vs 25-26 comparison for all core rows
    p20 = res[res["label"].str.startswith("20cm_") & res["label"].str.contains(r"\|5Y\|")]
    print("\n=== [TRACK A-20cm] 5Y PRE-BOARD-1 WASHOUT (80bps) ===")
    print(p20[["label", "n_raw", "raw_wr%", "dew_avg%", "raw_plr", "bl7%", "n_slot", "slot_avg%", "nav80x", "ex300x"]].to_string(index=False))
    key_m = res["label"].str.contains(r"(ALL_基准|D0收跌<=-7%|D0跌停|D0盘中<=-7%\(全部|D0盘中<=-7%且拉回|D0收跌-5%至-2%|D0收跌<=-10%|D0盘中<=-10%\(20cm)") & (~res["label"].str.contains(r"\|5Y\|"))
    print("\n=== [TRACK A-EPOCHS] 21-24 vs 25-26 STABILITY CHECK (80bps) ===")
    print(res[key_m][["label", "n_raw", "days", "raw_wr%", "dew_avg%", "dew_wr%", "raw_plr", "bl7%", "slot_avg%", "nav80x", "ex300x"]].to_string(index=False))
    print(f"\nDONE Track A in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
