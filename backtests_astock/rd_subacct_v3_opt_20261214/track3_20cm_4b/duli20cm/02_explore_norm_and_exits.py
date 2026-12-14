#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""02_explore_norm_and_exits.py — Extract base norm>=0.20 pool (2021-2026), compare norm thresholds, filters & exit trees."""
from __future__ import annotations

import json, math, os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TRACK3 = Path(__file__).resolve().parent.parent
if str(TRACK3) not in sys.path:
    sys.path.insert(0, str(TRACK3))
import _lib_core as lc  # noqa: E402
import _lib_eval as le  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _duli20_extract as d2e  # noqa: E402
dctr = d2e.dctr

OUT_DIR = TRACK3 / "duli20cm"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def extract_pool_5y(min_norm: float = 0.20, min_i1d: float = 0.50) -> tuple[pd.DataFrame, dict[str, dict]]:
    ctx = lc.c26.load_market_context()
    cal, idx_maps = ctx["cal"], ctx["idx_maps"]
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "ret_5d", "ret_20d", "dist_ma5", "dist_ma20", "amt_20d_mean",
        "is_zt", "is_yizi", "is_dt", "streak", "zt_cnt_20d", "first_seal_hhmm", "reopen_cnt",
        "lhb_inst_net_1d_yi", "lhb_youzi_net_yi", "lhb_lasa_buy_pct",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active", "tox_90d",
    ]
    sfc = pq.read_table(lc.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10", "20cm"]), ("date", ">=", "2021-01-01")]).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").drop_duplicates(["code6", "date"], keep="last").reset_index(drop=True)

    mkt_amt_map = sfc.groupby("date", sort=False)["amt_yi"].sum().to_dict()
    all_dates = sorted(sfc["date"].unique().tolist())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    s20 = sfc[sfc["mkt"] == "20cm"]
    m20 = s20.groupby("date").agg(zt20_cnt=("is_zt", "sum"), avg20_ret=("ret", "mean")).sort_index().shift(1).add_prefix("t1_").reset_index()

    is_20 = sfc["code6"].str[:3].isin(["300", "301", "688", "689"])
    sub = sfc[is_20 & (~sfc["is_st"].fillna(True))].copy()
    c20_codes = set(sub.loc[(sub["is_zt"].fillna(False)) & (sub["listed_days"].fillna(0) >= 10), "code6"].unique())
    sub = sub[sub["code6"].isin(c20_codes)].copy()

    lhb_1d = d2e.load_lhb_1d_5y("2026-12-12")
    df_t2 = pd.read_parquet(dctr.TABLE2_PARQ)
    df_t2["trade_date"] = df_t2["trade_date"].astype(str).str[:10]
    t2_cal = sorted(df_t2["trade_date"].unique().tolist())

    sp_map, _ = lc.c26.compute_abn_series_for_codes(sub, cal, idx_maps)
    mb = pd.read_parquet(lc.BREADTH_PQ)
    mb["date"] = mb["date"].astype(str).str[:10]

    hist_cands, pair_set, stk_px = [], set(), {}
    for c6, g in sub.groupby("code6", sort=False):
        g = g.sort_values("date").reset_index(drop=True)
        n = len(g)
        dates = g["date"].tolist()
        ac = g["adj_close"].to_numpy(float)
        ma5 = pd.Series(ac).rolling(5, min_periods=5).mean().to_numpy(float)
        stk_px[c6] = {
            "dates": dates, "d2i": {d: i for i, d in enumerate(dates)},
            "open": g["open"].to_numpy(float), "high": g["high"].to_numpy(float),
            "low": g["low"].to_numpy(float), "close": g["close"].to_numpy(float),
            "pre_close": g["pre_close"].to_numpy(float), "adj_c": ac, "ma5": ma5,
            "qfs": g["qfq_factor"].to_numpy(float), "is_zt": g["is_zt"].fillna(False).to_numpy(bool),
            "is_dt": g["is_dt"].fillna(False).to_numpy(bool), "is_yz": g["is_yizi"].fillna(False).to_numpy(bool),
        }
        opens, open_rets = stk_px[c6]["open"], g["open_ret"].to_numpy(float)
        amts, ret20s = g["amt_yi"].to_numpy(float), g["ret_20d"].to_numpy(float)
        ldays = g["listed_days"].fillna(0).to_numpy(int)
        i1d_arr = g["lhb_inst_net_1d_yi"].to_numpy(float)
        r10, l10, h10 = g["reg_risk_10d"].fillna(0).to_numpy(int), g["reg_letter_10d"].fillna(0).to_numpy(int), g["halt_10d"].fillna(0).to_numpy(int)
        zd, tx = g["zdjk_active"].fillna(False).to_numpy(bool), g["tox_90d"].fillna(False).to_numpy(bool)
        nms = g["name"].astype(str).tolist()
        for i in range(n - 1):
            sd = dates[i]
            if ldays[i] < 10 or not stk_px[c6]["is_zt"][i]: continue
            ei = i + 1
            if date_pos[dates[ei]] - date_pos[sd] != 1: continue
            if not (np.isfinite(opens[ei]) and opens[ei] > 0 and np.isfinite(ac[ei]) and not stk_px[c6]["is_yz"][ei]): continue
            mkt_a = float(mkt_amt_map.get(sd, 10000.0) or 10000.0)
            ldet = lhb_1d.get((sd, c6))
            i1d = float(ldet[0]) if ldet is not None else (float(i1d_arr[i]) if np.isfinite(i1d_arr[i]) else None)
            n_neg = int(ldet[1]) if ldet is not None else 0
            norm_1d = (i1d / (mkt_a / 10000.0)) if (i1d is not None and mkt_a > 0) else None
            if zd[i] or h10[i] != 0 or r10[i] != 0 or l10[i] != 0 or tx[i]: continue
            if i1d is None or i1d < min_i1d or norm_1d is None or norm_1d < min_norm or float(amts[i]) < 5.0: continue
            sp10, sp30 = sp_map.get((sd, c6), (100.0, 200.0))
            if sp10 <= 0.0 or sp30 <= 18.0 or lc.is_zdjk_pit(sd, dates[ei], c6): continue
            pair_set.add((sd, c6))
            hist_cands.append({
                "code6": c6, "name": nms[i], "sig_date": sd, "buy_date": dates[ei],
                "amt_yi": round(float(amts[i]), 2), "entry_gap_pct": round(float(open_rets[ei] * 100.0), 2),
                "lhb_inst_net_1d_yi": round(float(i1d), 4), "inst_1d_mkt1t_norm": round(float(norm_1d), 4),
                "n_inst_neg": n_neg, "ret_20d": round(float(ret20s[i]), 4) if np.isfinite(ret20s[i]) else np.nan,
                "dist_ma20": float(g["dist_ma20"].iloc[i]) if pd.notna(g["dist_ma20"].iloc[i]) else np.nan,
                "lhb_lasa_buy_pct": float(g["lhb_lasa_buy_pct"].iloc[i]) if pd.notna(g["lhb_lasa_buy_pct"].iloc[i]) else 0.0,
                "t1_mkt_t": round(mkt_a / 10000.0, 4),
            })

    t2_map = dctr._resolve_table2_features(sorted(pair_set), df_t2, t2_cal)
    kept = []
    for hc in hist_cands:
        t2f = t2_map.get((hc["sig_date"], hc["code6"]), dctr._table2_unavailable_fields())
        if t2f.get("resonance_status") != "OK" or int(t2f["best_sub_brk"]) != 0: continue
        sc6, sc_det, rsc = dctr._calc_sc6_and_rank(hc["inst_1d_mkt1t_norm"], hc["n_inst_neg"], hc["ret_20d"] if pd.notna(hc["ret_20d"]) else None, t2f)
        if sc6 < 3: continue
        hc.update(t2f); hc["sc_6pt"], hc["rank_score"], hc["score"] = sc6, rsc, rsc
        kept.append(hc)
    df = pd.DataFrame(kept).sort_values(["buy_date", "rank_score", "amt_yi", "code6"], ascending=[True, False, False, True]).reset_index(drop=True)
    # 4-day same-stock cooldown (only when keeping norm>=0.50 or per filter; apply later or here?)
    # Keep raw df before cooldown so filtered subsets compute cooldown cleanly!
    df = df.merge(mb[["date", "t1_adv_pct", "t1_zt_cnt", "t1_dt_cnt", "t1_mkt_amt_ratio_20d"]], left_on="buy_date", right_on="date", how="left")
    df = df.merge(m20, left_on="buy_date", right_on="date", how="left", suffixes=("", "_m20"))
    return df, stk_px, ctx


def sim_exits(
    df_in: pd.DataFrame, stk_px: dict[str, dict], cal: list[str],
    d1w_thr: float = -0.04, cap_off: int = 3, trail_trig: float = 0.08, trail_dd: float = 0.06,
    max_hold: int = 7, daily_cap: int = 99, cooldown_days: int = 4, use_ma5_d1: bool = False,
) -> pd.DataFrame:
    date_pos = {d: i for i, d in enumerate(cal)}
    d = df_in.sort_values(["buy_date", "rank_score", "amt_yi", "code6"], ascending=[True, False, False, True]).copy()
    # Apply 4-day cooldown then daily cap
    kept_idx, last_pos = [], {}
    for idx, r in d.iterrows():
        bp = date_pos.get(r["buy_date"], -999)
        c6 = r["code6"]
        if c6 in last_pos and (bp - last_pos[c6]) < cooldown_days:
            continue
        last_pos[c6] = bp
        kept_idx.append(idx)
    d = d.loc[kept_idx].copy()
    if daily_cap < 99:
        d = d.groupby("buy_date", sort=False).head(daily_cap).copy()

    rows = []
    for r in d.itertuples(index=False):
        s = stk_px.get(r.code6)
        if not s: continue
        ei = s["d2i"].get(r.buy_date)
        if ei is None: continue
        n = len(s["dates"])
        q0 = s["qfs"][ei] if s["qfs"][ei] > 0 else 1.0
        e_adj = s["open"][ei] / q0
        d1_intra = s["adj_c"][ei] / e_adj - 1.0
        d1_weak = (d1_intra <= d1w_thr) or (use_ma5_d1 and np.isfinite(s["ma5"][ei]) and s["adj_c"][ei] < s["ma5"][ei])

        def resolve_dt(ks: int, rsn: str) -> tuple[int, float, int, str]:
            for kd in range(ks, n):
                if not (s["is_dt"][kd] and s["is_yz"][kd]):
                    qk = s["qfs"][kd] if s["qfs"][kd] > 0 else 1.0
                    return kd, s["open"][kd] / qk, 925, ("dt_defer_open" if kd > ks else rsn)
            return n - 1, s["adj_c"][-1], 1500, "Pending"

        if d1_weak:
            xk, xpx, xhh, xrs = resolve_dt(ei + 1, "D1Weak_D2Open")
        else:
            pk = max(0.0, (s["high"][ei] / q0) / e_adj - 1.0)
            xk = None
            for k in range(ei + 1, min(n, ei + max_hold + 1)):
                qk = s["qfs"][k] if s["qfs"][k] > 0 else 1.0
                pk = max(pk, (s["high"][k] / qk) / e_adj - 1.0)
                rk = s["adj_c"][k] / e_adj - 1.0
                if k < ei + cap_off:
                    if trail_trig < 9.0 and pk >= trail_trig and rk <= pk - trail_dd and not s["is_zt"][k]:
                        if s["is_dt"][k]: xk, xpx, xhh, xrs = resolve_dt(k + 1, "dt_defer_open")
                        else: xk, xpx, xhh, xrs = k, s["adj_c"][k], 1500, f"D{k-ei+1}_TrailLock"
                        break
                    continue
                if s["is_zt"][k] and k < ei + max_hold:
                    continue
                if s["is_dt"][k]: xk, xpx, xhh, xrs = resolve_dt(k + 1, "dt_defer_open")
                else: xk, xpx, xhh, xrs = k, s["adj_c"][k], 1500, f"D{k-ei+1}_Close"
                break
            if xk is None:
                xk, xpx, xhh, xrs = n - 1, s["adj_c"][-1], 1500, "Pending"
        if xrs == "Pending": continue
        gr = xpx / e_adj - 1.0
        nr80 = (xpx / e_adj) * 0.992 - 1.0
        segs = lc.c26.build_daily_mtm_segs(s["dates"], s["adj_c"], ei, xk, e_adj, xpx, 0.0080)
        row = r._asdict()
        row.update({"exit_date": s["dates"][xk], "exit_hhmm": xhh, "exit_reason": xrs, "gross_ret": float(gr), "net_ret_080": float(nr80), "mtm_pairs_json": json.dumps(segs)})
        rows.append(row)
    res = le.norm_ledger(pd.DataFrame(rows))
    res["l6b_on"] = d2e.compute_l6b_switch(res)
    return res


def main() -> None:
    t0 = time.time()
    df_all, stk_px, ctx = extract_pool_5y(min_norm=0.20, min_i1d=0.50)
    cal, c3_ret = ctx["cal"], ctx["c3_ret"]
    df_all.to_parquet(CACHE_DIR / "duli20_norm020_cands.parquet", index=False)
    print(f"Extracted raw pool (norm>=0.20): {len(df_all)} rows | 2021-2023={(df_all['buy_date']<='2023-12-31').sum()} | 2024={((df_all['buy_date']>='2024-01-01')&(df_all['buy_date']<='2024-12-31')).sum()} | 2025={((df_all['buy_date']>='2025-01-01')&(df_all['buy_date']<='2025-12-31')).sum()} | 26H1={((df_all['buy_date']>='2026-01-01')&(df_all['buy_date']<='2026-06-30')).sum()} | 26H2={(df_all['buy_date']>='2026-07-01').sum()}")

    print("\n=== 1. TRUE-MARKET NORM THRESHOLD SCAN (Base D4C, D1W4, NO L6b vs L6b, NO 1.7T vs >=1.7T) ===")
    for nm in (0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        sub = df_all[df_all["inst_1d_mkt1t_norm"] >= nm]
        tr = sim_exits(sub, stk_px, cal, d1w_thr=-0.04, cap_off=3, trail_trig=99.0)
        for sw_tag, tr_s in [("ALL", tr), ("L6b_ON", tr[tr["l6b_on"]]), ("GE17T", tr[tr["t1_mkt_t"] >= 1.7]), ("L6b+GE17T", tr[tr["l6b_on"] & (tr["t1_mkt_t"] >= 1.7)])]:
            parts = []
            for pnm, lo, hi in [("IS", "2021-01-01", "2023-12-31"), ("24", "2024-01-01", "2024-12-31"), ("25", "2025-01-01", "2025-12-31"), ("26H1", "2026-01-01", "2026-06-30"), ("26H2", "2026-07-01", "2026-12-14")]:
                m2 = le.eval_window(tr_s, cal, c3_ret, lo, hi, n_slots=2)
                parts.append(f"{pnm}:n{m2['pool_n']:2d}/{m2['nav_120x']:.2f}x")
            print(f"  norm>={nm:.2f} {sw_tag:9s} | " + " | ".join(parts))

    print("\n=== 2. EXIT TREE + CAP2 + FILTER SCAN ON norm>=0.25 & norm>=0.50 (2-slot 120bps) ===")
    for nm in (0.25, 0.30, 0.50):
        sub = df_all[df_all["inst_1d_mkt1t_norm"] >= nm]
        for etag, kw in [
            ("D1W4_D4C", dict(d1w_thr=-0.04, cap_off=3, trail_trig=99.0, daily_cap=99)),
            ("Cap2_TR8_D3C", dict(d1w_thr=-0.04, cap_off=2, trail_trig=0.08, trail_dd=0.06, daily_cap=2)),
            ("Cap2_TR8_D4C", dict(d1w_thr=-0.04, cap_off=3, trail_trig=0.08, trail_dd=0.06, daily_cap=2)),
            ("Cap2_D1W3_TR8D3C", dict(d1w_thr=-0.03, cap_off=2, trail_trig=0.08, trail_dd=0.06, daily_cap=2)),
            ("Cap2_D1W5_TR8D3C", dict(d1w_thr=-0.05, cap_off=2, trail_trig=0.08, trail_dd=0.06, daily_cap=2)),
            ("Cap2_TR6_DD5_D3C", dict(d1w_thr=-0.04, cap_off=2, trail_trig=0.06, trail_dd=0.05, daily_cap=2)),
            ("Cap2_D2C_KeepZT", dict(d1w_thr=-0.04, cap_off=1, trail_trig=99.0, daily_cap=2)),
        ]:
            tr = sim_exits(sub, stk_px, cal, **kw)
            for sw, tr_s in [("L6b", tr[tr["l6b_on"]]), ("L6b+1.7T", tr[tr["l6b_on"] & (tr["t1_mkt_t"] >= 1.7)])]:
                m_is = le.eval_window(tr_s, cal, c3_ret, "2021-01-01", "2023-12-31", 2)
                m_24 = le.eval_window(tr_s, cal, c3_ret, "2024-01-01", "2024-12-31", 2)
                m_25 = le.eval_window(tr_s, cal, c3_ret, "2025-01-01", "2025-12-31", 2)
                m_h1 = le.eval_window(tr_s, cal, c3_ret, "2026-01-01", "2026-06-30", 2)
                m_h2 = le.eval_window(tr_s, cal, c3_ret, "2026-07-01", "2026-12-14", 2)
                print(f"  n>={nm:.2f} {etag:16s} {sw:8s} | IS:{m_is['nav_120x']:.2f}x 24:{m_24['nav_120x']:.2f}x 25:{m_25['nav_120x']:.2f}x({m_25['mdd_120%']:.0f}%) H1:{m_h1['nav_120x']:.2f}x H2:{m_h2['nav_120x']:.2f}x(n={m_h2['exec_n']},wr={m_h2['wr%']:.0f}%)")
    print(f"[02_explore_norm_and_exits DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
