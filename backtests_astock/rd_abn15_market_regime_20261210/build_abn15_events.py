#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Compute exact exchange severe-anomaly headroom (10d100/30d200 with reset) across all A-shares 2021-2026."""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"
IDX_JSON = SIM / "scripts/s44_index_klines_cache.json"
OUT_DIR = SIM / "backtests_astock/rd_abn15_market_regime_20261210"


def build_abn15_events() -> pd.DataFrame:
    t0 = time.time()
    raw_idx = json.loads(IDX_JSON.read_text(encoding="utf-8"))
    bench_map = {"60": "sh000002", "00": "sz399107", "30": "sz399102", "68": "sh000688"}
    idx_maps = {k: {str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in raw_idx[sym].items()} for k, sym in bench_map.items()}
    sh_map = idx_maps["60"]
    c300_map = {str(d)[:10]: float(v["close"] if isinstance(v, dict) else v) for d, v in raw_idx["sh000300"].items()}
    cal = sorted(sh_map.keys())
    d2i = {d: i for i, d in enumerate(cal)}
    idx_arrs = {k: np.array([idx_maps[k].get(d, np.nan) for d in cal], dtype=float) for k in bench_map}

    cols = ["date", "code6", "name", "mkt", "is_st", "listed_days", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "ret", "open_ret", "is_zt", "is_yizi", "is_dt", "streak", "amt_yi"]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc[sfc["date"] >= "2020-09-02"].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # Pre-compute market daily stats (strictly T-1 shifted later)
    mkt_g = sfc.groupby("date").agg(zt_cnt=("is_zt", "sum"), dt_cnt=("is_dt", "sum"), tot_amt=("amt_yi", "sum")).reindex(cal).fillna(0.0)
    sh_s = pd.Series([sh_map[d] for d in cal], index=cal)
    c3_s = pd.Series([c300_map.get(d, np.nan) for d in cal], index=cal)
    mkt_g["sh_ret20"] = sh_s / sh_s.shift(20) - 1.0
    mkt_g["sh_above_ma20"] = (sh_s > sh_s.rolling(20).mean()).astype(int)
    mkt_g["sh_ret5"] = sh_s / sh_s.shift(5) - 1.0
    mkt_g["zt_ma5"] = mkt_g["zt_cnt"].rolling(5).mean()
    mkt_g["dt_ma5"] = mkt_g["dt_cnt"].rolling(5).mean()
    mkt_g["amt_ma5"] = mkt_g["tot_amt"].rolling(5).mean()
    mkt_g["c3_r1"] = c3_s.shift(-2) / c3_s - 1.0
    mkt_g["c3_r3"] = c3_s.shift(-4) / c3_s - 1.0
    mkt_lu = mkt_g.to_dict("index")

    rows = []
    for c6, g in sfc.groupby("code6", sort=False):
        p2 = c6[:2]
        if p2 not in idx_arrs:
            continue
        dts = g["date"].tolist()
        mi = [d2i.get(d, -1) for d in dts]
        valid = [i for i, x in enumerate(mi) if x >= 1]
        if len(valid) < 12:
            continue
        if len(valid) != len(dts):
            g = g.iloc[valid]
            dts = [dts[i] for i in valid]
            mi = [mi[i] for i in valid]
        n = len(dts)
        ac = g["adj_close"].to_numpy(float)
        cl = g["close"].to_numpy(float)
        op = g["open"].to_numpy(float)
        hi = g["high"].to_numpy(float)
        ld = g["listed_days"].fillna(0.0).to_numpy(float)
        st = g["is_st"].fillna(False).to_numpy(bool)
        izt = g["is_zt"].fillna(False).to_numpy(bool)
        iyz = g["is_yizi"].fillna(False).to_numpy(bool)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        opr = g["open_ret"].fillna(0.0).to_numpy(float)
        stk = g["streak"].fillna(0).to_numpy(int)
        mkt = g["mkt"].iloc[0]
        iarr = idx_arrs[p2]

        chain = np.ones(n, dtype=float)
        for t in range(1, n):
            vc, vp = iarr[mi[t]], iarr[mi[t] - 1]
            chain[t] = chain[t - 1] * (vc / vp) if (np.isfinite(vc) and np.isfinite(vp) and vc > 0 and vp > 0) else chain[t - 1]

        f10 = f30 = 0
        # First pass: exact reset + daily trig10/trig30 + space_at_close when close-to-abn
        trig_any = np.zeros(n, dtype=bool)
        hit_hi_any = np.zeros(n, dtype=bool)
        cand_list = []
        for t in range(1, n):
            at = ac[t]
            if ld[t] <= 5.0 or not np.isfinite(at) or at <= 0.0 or ac[t - 1] <= 0.0:
                f10 = f30 = t
                continue
            if mi[t] - mi[t - 1] > 1:
                if t - 1 > f10: f10 = t - 1
                if t - 1 > f30: f30 = t - 1
            ct = chain[t]
            lo10 = f10 if f10 > t - 10 else t - 10
            t10 = False
            sp10 = 100.0
            if lo10 <= t - 1 and at >= 1.30 * float(np.min(ac[lo10:t])):
                v10 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo10, t))
                if v10 >= 100.0:
                    t10 = True
                else:
                    ln10 = f10 if f10 > t - 9 else t - 9
                    sp10 = min((ac[b] / at * (1.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln10, t + 1))
            if t10:
                f10 = t
            lo30 = f30 if f30 > t - 30 else t - 30
            t30 = False
            sp30 = 200.0
            if lo30 <= t - 1 and at >= 1.90 * float(np.min(ac[lo30:t])):
                v30 = max((at / ac[b] - ct / chain[b]) * 100.0 for b in range(lo30, t))
                if v30 >= 200.0:
                    t30 = True
                else:
                    ln30 = f30 if f30 > t - 29 else t - 29
                    sp30 = min((ac[b] / at * (2.0 + ct / chain[b]) - 1.0) * 100.0 for b in range(ln30, t + 1))
            if t30:
                f30 = t
            trig_any[t] = t10 or t30
            # Check intraday high pierce using today's high vs yesterday's space_at_close? Done below using (hi[t]/cl[t-1]-1)*100 >= prev_sp!
            sp = min(sp10, sp30)
            if (not trig_any[t]) and (0.0 < sp <= 15.0) and (not st[t]) and (ld[t] > 20.0) and (dts[t] >= "2021-01-01") and (t + 3 < n):
                cand_list.append((t, sp, sp10, sp30, "10d" if sp10 <= sp30 else "30d"))

        for t, sp, sp10, sp30, drv in cand_list:
            # t is strictly T-1 signal date; t+1 is action day T
            t1, t2, t3, t4 = t + 1, t + 2, t + 3, min(t + 4, n - 1)
            # Check exact T, T+1..T+2 severe anomaly breach
            pierce_d1 = bool(trig_any[t1])
            pierce_3d = bool(trig_any[t1] or trig_any[t2] or trig_any[t3])
            hi_ret_d1 = (hi[t1] / cl[t] - 1.0) * 100.0 if cl[t] > 0 else 0.0
            touch_d1 = pierce_d1 or (hi_ret_d1 >= sp)
            # Tradability on T (t1): not yizi and open_ret < limit
            lim = 0.195 if mkt == "20cm" else 0.095
            buyable = (not iyz[t1]) and (opr[t1] < lim) and (op[t1] > 0) and (ac[t1] > 0)
            # Returns using adj_close ratio adjusted by open/close ratio on T
            adj_op1 = ac[t1] * (op[t1] / cl[t1]) if cl[t1] > 0 else np.nan
            r_t1 = (ac[t2] / adj_op1 - 1.0 - 0.008) * 100.0 if (buyable and adj_op1 > 0) else np.nan
            r_t3 = (ac[t4] / adj_op1 - 1.0 - 0.008) * 100.0 if (buyable and t + 4 < n and adj_op1 > 0) else np.nan
            cc_d1 = ret[t1] * 100.0
            cc_3d = (ac[t3] / ac[t] - 1.0) * 100.0 if ac[t] > 0 else np.nan
            ml = mkt_lu.get(dts[t], {})
            rows.append({
                "sig_date": dts[t], "buy_date": dts[t1], "code6": c6, "mkt": mkt,
                "is_20cm": int(mkt == "20cm"), "t1_is_zt": int(izt[t]), "t1_streak": int(stk[t]),
                "space": round(sp, 2), "drv": drv,
                "pierce_d1": int(pierce_d1), "touch_d1": int(touch_d1), "pierce_3d": int(pierce_3d),
                "zt_d1": int(izt[t1]), "buyable": int(buyable), "op_ret_d1": round(opr[t1] * 100.0, 2),
                "cc_d1": round(cc_d1, 2), "cc_3d": round(cc_3d, 2),
                "r_t1": round(r_t1, 2) if np.isfinite(r_t1) else np.nan,
                "r_t3": round(r_t3, 2) if np.isfinite(r_t3) else np.nan,
                "sh_ret20": ml.get("sh_ret20", np.nan), "sh_above_ma20": ml.get("sh_above_ma20", 0),
                "zt_ma5": ml.get("zt_ma5", np.nan), "dt_ma5": ml.get("dt_ma5", np.nan),
                "amt_ma5": ml.get("amt_ma5", np.nan), "c3_r1": (ml.get("c3_r1", 0.0) or 0.0) * 100.0,
                "c3_r3": (ml.get("c3_r3", 0.0) or 0.0) * 100.0,
            })
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR / "abn15_events_2021_2026.parquet", index=False)
    print(f"[BUILD DONE] events={len(df)} days={df['buy_date'].nunique()} elapsed={time.time()-t0:.1f}s")
    return df


if __name__ == "__main__":
    build_abn15_events()
