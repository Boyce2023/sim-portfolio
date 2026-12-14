#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1a_abn12_purify.py — Audit s_abn12 S4_Pure vs S3only & overheat filters across periods and volume tiers."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import _common_26h2 as c26  # noqa: E402


def build_abn12_trades(ctx: dict[str, Any], busy_info: dict[str, Any]) -> pd.DataFrame:
    cols = [
        "date", "code6", "name", "mkt", "is_st", "listed_days",
        "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor",
        "ret", "open_ret", "amt_yi", "turn_pct", "real_free_mcap_yi",
        "is_zt", "is_yizi", "is_dt", "streak",
        "reg_risk_10d", "reg_letter_10d", "halt_10d", "zdjk_active",
    ]
    df = pq.read_table(c26.SFC_PQ, columns=cols, filters=[("mkt", "in", ["SH10", "SZ10"])]).to_pandas()
    df["date"] = df["date"].astype(str).str[:10]
    df["code6"] = df["code6"].astype(str).str.zfill(6)
    df = df.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    # Identify all stocks that EVER hit streak >= 3 non-ST SH10/SZ10 to limit heavy abn computation cleanly
    cand_codes = set(df.loc[(df["streak"] >= 3) & (~df["is_st"].fillna(True)), "code6"].unique())
    df = df[df["code6"].isin(cand_codes)].sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)

    n = len(df)
    idx = np.arange(n, dtype=np.int32)
    chg = (df["code6"] != df["code6"].shift(1)).values
    gs = np.maximum.accumulate(np.where(chg, idx, 0))
    lz = np.maximum.accumulate(np.where(df["is_zt"].astype(bool).values, idx, -1))
    df["ds_zt"] = np.where(lz >= gs, idx - lz, 999).astype(np.int32)
    df["max_stk20"] = df.groupby("code6", sort=False)["streak"].rolling(20, min_periods=1).max().to_numpy(np.int32)
    df["real_turn"] = np.where(
        df["real_free_mcap_yi"].fillna(0.0) > 0.0,
        df["amt_yi"].astype(float) / df["real_free_mcap_yi"].astype(float) * 100.0,
        df["turn_pct"].astype(float),
    )

    sp_map, rst_map = c26.compute_abn_series_for_codes(df, ctx["cal"], ctx["idx_maps"])
    bms = {"60": ctx["idx_maps"]["sh000002"], "00": ctx["idx_maps"]["sz399107"]}
    busy_0925 = set(busy_info["busy_0925"]) | {"2026-12-04", "2026-12-07", "2026-12-08", "2026-12-09", "2026-12-10", "2026-12-11"}

    rows: list[dict[str, Any]] = []
    for c6, g in df.groupby("code6", sort=False):
        g = g.reset_index(drop=True)
        dts = g["date"].tolist()
        opens = g["open"].to_numpy(float)
        highs = g["high"].to_numpy(float)
        closes = g["close"].to_numpy(float)
        adj_c = g["adj_close"].to_numpy(float)
        qfs = g["qfq_factor"].to_numpy(float)
        op_rets = g["open_ret"].to_numpy(float)
        amts = g["amt_yi"].to_numpy(float)
        rts = g["real_turn"].to_numpy(float)
        dsz = g["ds_zt"].to_numpy(np.int32)
        mstk = g["max_stk20"].to_numpy(np.int32)
        is_st = g["is_st"].fillna(True).to_numpy(bool)
        ld = g["listed_days"].fillna(0.0).to_numpy(float)
        is_zt = g["is_zt"].fillna(False).to_numpy(bool)
        is_dt = g["is_dt"].fillna(False).to_numpy(bool)
        is_yz = g["is_yizi"].fillna(False).to_numpy(bool)
        rr = g["reg_risk_10d"].fillna(0).to_numpy(int)
        rl = g["reg_letter_10d"].fillna(0).to_numpy(int)
        hl = g["halt_10d"].fillna(0).to_numpy(int)
        zd = g["zdjk_active"].fillna(False).to_numpy(bool)
        names = g["name"].astype(str).tolist()
        t10, t30 = rst_map.get(c6, ([], []))
        idx_m = bms.get(c6[:2], bms["00"])
        m = len(dts)
        for i in range(m - 1):
            sd, bd = dts[i], dts[i + 1]
            if ctx["next_map"].get(sd) != bd:
                continue
            if is_st[i] or ld[i] <= 20 or mstk[i] < 3 or not (1 <= dsz[i] <= 5):
                continue
            if amts[i] < 8.0 or rts[i] <= 35.0 or rr[i] <= 0 or rl[i] != 0 or hl[i] != 0 or zd[i]:
                continue
            sp10, sp30 = sp_map.get((sd, c6), (100.0, 200.0))
            sp_min = min(sp10, sp30)
            if not (0.0 < sp_min <= 12.0):
                continue
            b0 = i + 1
            if is_st[b0] or is_yz[b0] or opens[b0] <= 0.0 or not np.isfinite(op_rets[b0]):
                continue
            opr = float(op_rets[b0])
            if not (-0.045 - 1e-9 <= opr <= 0.040 + 1e-9):
                continue

            d_break = int(dsz[i])
            lo_b = max(0, i - d_break + 1)
            sl_rt = rts[lo_b : i + 1]
            consec35 = 0
            for rv in sl_rt[::-1]:
                if rv >= 35.0: consec35 += 1
                else: break
            consec40 = 0
            for rv in sl_rt[::-1]:
                if rv >= 40.0: consec40 += 1
                else: break
            zt_i = i - d_break
            drift_zt = float(adj_c[i] / adj_c[zt_i] - 1.0) if (zt_i >= 0 and adj_c[zt_i] > 0) else 0.0
            live_ov = {"date": "2026-12-14", "px": 20.75, "hhmm": 1500, "reason": "Live_1214_DT"} if (bd == "2026-12-11" and c6 == "603232") else None
            ex = c26.sim_zt_ride_93(dts, opens, highs, closes, adj_c, qfs, is_zt, is_dt, is_yz, b0, c6, idx_m, t10, t30, c26.FEE_80, 8, live_ov)
            if not ex["ok"]:
                continue
            rows.append({
                "sig_date": sd, "buy_date": bd, "buy_hhmm": 925, "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"],
                "code6": c6, "name": names[i], "score": float(amts[i]), "net_ret_080": float(ex["net_ret"]),
                "mtm_pairs_json": json.dumps(ex["mtm"]), "hs_hold_ret": c26.calc_hs_hold_ret(sd, ex["exit_date"], ctx["idx_maps"]["sh000300"]),
                "reason": ex["reason"], "open_ret": opr, "ds_zt": d_break, "real_turn": float(rts[i]),
                "amt_yi": float(amts[i]), "min_abn_space": float(sp_min),
                "consec_rt35": consec35, "consec_rt40": consec40,
                "cum_rt_since_zt": float(np.sum(sl_rt)), "max_rt_since_zt": float(np.max(sl_rt)),
                "drift_from_zt": drift_zt, "t1_mkt_t": float(ctx["mkt_t_map"].get(sd, np.nan)),
                "main_idle_0925": bool(bd not in busy_0925), "is_settled_1211": bool(b0 + 1 < m),
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    ctx = c26.load_market_context()
    busy_info = c26.load_main_portfolio_busy_info()
    df = build_abn12_trades(ctx, busy_info)
    df.to_parquet(c26.OUT_DIR / "abn12_purify_trades.parquet", index=False)

    op = df["open_ret"]
    b30 = op.between(-0.030 - 1e-9, 0.030 + 1e-9)
    b35 = op.between(-0.035 - 1e-9, 0.035 + 1e-9)
    yel = (~b35) & op.between(-0.045 - 1e-9, 0.040 + 1e-9) & (df["ds_zt"] <= 2) & (df["real_turn"] >= 45.0) & (df["min_abn_space"] <= 10.0)
    s4m, s3om = df["ds_zt"].between(1, 2), df["ds_zt"].between(3, 5)

    variants = {
        "S4_Pure_b30": s4m & b30,
        "S4_Pure_b35": s4m & b35,
        "S4_Pure_b35_YelK1": s4m & (b35 | yel),
        "S3only_b35": s3om & b35,
        "S3only_ds3_b35": (df["ds_zt"] == 3) & b35,
        "S3only_ds45_b35": df["ds_zt"].between(4, 5) & b35,
        "S3_Pure_b35": b35,
        "S3_Pure_b35_YelK1": b35 | yel,
        "S3only_noConsec35ge3": s3om & b35 & (df["consec_rt35"] < 3),
        "S3only_noConsec40ge2": s3om & b35 & (df["consec_rt40"] < 2),
        "S3only_cumRT_lt120": s3om & b35 & (df["cum_rt_since_zt"] < 120.0),
        "S3only_cumRT_lt150": s3om & b35 & (df["cum_rt_since_zt"] < 150.0),
        "S3only_drift_le5pct": s3om & b35 & (df["drift_from_zt"] <= 0.05),
        "S3only_drift_le8pct": s3om & b35 & (df["drift_from_zt"] <= 0.08),
        "S3_Pure_noConsec35ge3": (b35 | yel) & ((df["ds_zt"] <= 2) | (df["consec_rt35"] < 3)),
        "S3_Pure_cumRT_lt120": (b35 | yel) & ((df["ds_zt"] <= 2) | (df["cum_rt_since_zt"] < 120.0)),
    }

    cal, c3r = ctx["cal"], ctx["c3_ret"]
    periods = c26.PERIODS[:4] + [("26H2_set1210", "2026-07-01", "2026-12-10"), c26.PERIODS[5]]
    sum_rows = []
    for vname, vm in variants.items():
        sub_v = df[vm].copy()
        for pnm, lo, hi in periods:
            cal_p = [d for d in cal if lo <= d <= hi]
            sd = sub_v[(sub_v["buy_date"] >= lo) & (sub_v["buy_date"] <= hi)]
            st = c26.summarize_bucket(sd, cal_p, c3r)
            st.update({"variant": vname, "slice_type": "PERIOD", "slice": pnm})
            sum_rows.append(st)
        # Idle days & 4 turnover buckets (ALL + 26H2)
        for ptag, lo, hi in [("ALL", "2021-01-04", "2026-12-11"), ("26H2", "2026-07-01", "2026-12-11")]:
            cal_p = [d for d in cal if lo <= d <= hi]
            sd = sub_v[(sub_v["buy_date"] >= lo) & (sub_v["buy_date"] <= hi)]
            for vbk, vfn in c26.VOL_BUCKETS:
                st = c26.summarize_bucket(sd[vfn(sd["t1_mkt_t"])], cal_p, c3r)
                st.update({"variant": vname, "slice_type": f"VOL_{ptag}", "slice": vbk})
                sum_rows.append(st)
        # Main idle in 2025-02-13..2026-12-11 & 26H2
        for itag, lo, hi in [("Idle_M3_2Y", "2025-02-13", "2026-12-11"), ("Idle_26H2", "2026-07-01", "2026-12-11")]:
            cal_p = [d for d in cal if lo <= d <= hi]
            sd = sub_v[(sub_v["buy_date"] >= lo) & (sub_v["buy_date"] <= hi) & sub_v["main_idle_0925"]]
            st = c26.summarize_bucket(sd, cal_p, c3r)
            st.update({"variant": vname, "slice_type": "IDLE", "slice": itag})
            sum_rows.append(st)

    res_df = pd.DataFrame(sum_rows)
    res_df.to_csv(c26.OUT_DIR / "abn12_purify_summary.csv", index=False)

    print(f"[step1a DONE in {time.time()-t0:.1f}s] total raw rows={len(df)}")
    core_v = ["S4_Pure_b35", "S4_Pure_b35_YelK1", "S3only_b35", "S3_Pure_b35_YelK1", "S3only_noConsec35ge3", "S3only_cumRT_lt120", "S3_Pure_noConsec35ge3"]
    sub_p = res_df[(res_df["variant"].isin(core_v)) & (res_df["slice_type"] == "PERIOD") & (res_df["slice"].isin(["Y21_24", "Y2025", "2026H1", "26H2_set1210", "2026H2", "ALL_21_26"]))]
    print(sub_p[["variant", "slice", "n", "wr%", "dew_avg80%", "avg80%", "plr", "max_loss%", "max_consec_loss", "s1_nav80x", "ex300_pp"]].to_string(index=False))
    print("\n=== 2026H2 S3only trades ===")
    h2_3 = df[(df["buy_date"] >= "2026-07-01") & s3om & b35][["buy_date", "exit_date", "code6", "name", "ds_zt", "consec_rt35", "cum_rt_since_zt", "drift_from_zt", "t1_mkt_t", "net_ret_080"]]
    print(h2_3.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
