#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_scorecard_inject_10cm.py — Standard New-Factor Injection Audit: Pre-Board-1 Washout in 1to2/2to3/3to4/4to5."""
from __future__ import annotations
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
OUT = SIM / "backtests_astock/rd_pre_board_washout_20261210"
OUT.mkdir(parents=True, exist_ok=True)
if str(W2A) not in sys.path:
    sys.path.insert(0, str(W2A))

import step1_lo_factor_ablation as s1
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL


def build_10cm_d0_lu() -> dict[tuple[str, str], tuple[float, float, bool, int]]:
    sfc = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "mkt", "pre_close", "low", "ret", "is_zt", "streak", "zt_cnt_20d"],
    )
    sfc = sfc[sfc["mkt"].isin(["SH10", "SZ10"])].copy()
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort")
    lu = {}
    for c6, g in sfc.groupby("code6", sort=False):
        dts = g["date"].tolist()
        pc, lo = g["pre_close"].to_numpy(float), g["low"].to_numpy(float)
        ret = g["ret"].fillna(0.0).to_numpy(float)
        is_zt, stk = g["is_zt"].fillna(False).to_numpy(bool), g["streak"].fillna(0).to_numpy(int)
        zt20 = g["zt_cnt_20d"].fillna(0).to_numpy(int)
        low_r = np.where(pc > 0, lo / pc - 1.0, 0.0)
        for i in range(2, len(dts)):
            if dts[i] < "2021-01-01":
                continue
            s = i - 1
            k = int(stk[s]) if (is_zt[s] and stk[s] >= 1) else 1
            d0 = s - k
            if d0 >= 0:
                lu[(dts[i], c6)] = (float(ret[d0]), float(low_r[d0]), bool(d0 > 0 and is_zt[d0 - 1]), int(zt20[d0]))
    return lu


def _attach(df: pd.DataFrame, dt_col: str, lu: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bds = df[dt_col].astype(str).str[:10].tolist()
    c6s = df["c6"].astype(str).str.zfill(6).tolist()
    vals = [lu.get((d, c), (np.nan, np.nan, False, 0)) for d, c in zip(bds, c6s)]
    return (
        np.array([v[0] for v in vals], dtype=float),
        np.array([v[1] for v in vals], dtype=float),
        np.array([v[2] for v in vals], dtype=bool),
        np.array([v[3] for v in vals], dtype=int),
    )


def main():
    t0 = time.time()
    lu = build_10cm_d0_lu()
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}
    rows = []

    # --- 1. s_1to2 (both reverse indicator AND positive bonus!) ---
    d12 = pickle.load(open(W2A / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]
    rh, lh, pzh, z20h = _attach(hf, "d2_dt", lu)
    rt, lt, pzt, z20t = _attach(tf, "dt", lu)
    sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)
    ev0 = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
    b0 = ev0["_picked"]
    rows.append(s1._flatten_ev("1to2", "00_BASE", ev0))
    for nm, dh, dt_ in [
        ("REV_RET7_-15", np.where(rh <= -0.07, -15.0, 0.0), np.where(rt <= -0.07, -15.0, 0.0)),
        ("REV_RET7_-25(抵消d0)", np.where(rh <= -0.07, -25.0, 0.0), np.where(rt <= -0.07, -25.0, 0.0)),
        ("REV_RET7_-40(反指)", np.where(rh <= -0.07, -40.0, 0.0), np.where(rt <= -0.07, -40.0, 0.0)),
        ("REV_RET7_VETO", np.where(rh <= -0.07, -999.0, 0.0), np.where(rt <= -0.07, -999.0, 0.0)),
        ("REV_LOW7_-15", np.where(lh <= -0.07, -15.0, 0.0), np.where(lt <= -0.07, -15.0, 0.0)),
        ("REV_LOW7_-25", np.where(lh <= -0.07, -25.0, 0.0), np.where(lt <= -0.07, -25.0, 0.0)),
        ("REV_LOW7_VETO", np.where(lh <= -0.07, -999.0, 0.0), np.where(lt <= -0.07, -999.0, 0.0)),
        ("REV_LOW7_NOREB_-25", np.where((lh <= -0.07) & (~pzh), -25.0, 0.0), np.where((lt <= -0.07) & (~pzt), -25.0, 0.0)),
        ("POS_RET7_+15", np.where(rh <= -0.07, 15.0, 0.0), np.where(rt <= -0.07, 15.0, 0.0)),
        ("POS_REBRET7_+20", np.where((rh <= -0.07) & pzh, 20.0, 0.0), np.where((rt <= -0.07) & pzt, 20.0, 0.0)),
    ]:
        ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0 + dh, sp_h0, nt3_h0 + dh, sc_t0 + dt_, sp_t0, nt3_t0 + dt_)
        rows.append(s1._flatten_ev("1to2", nm, ev, b0))

    # --- 2. s_2to3 ---
    d23 = pickle.load(open(W2A / "_cache/w2a_2to3_data.pkl", "rb"))
    ra_full = pickle.load(open(s1.REBUILD_PKL, "rb"))
    df_d18 = s1.load_daily_ashare("2018-01-01", "2026-12-03")
    h2, t2 = d23["df_h"], d23["df_tf"]
    rh2, lh2, _, _ = _attach(h2, "dt", lu)
    rt2, lt2, _, _ = _attach(t2, "dt", lu)
    s2h0, s2t0 = h2["base_sc"].to_numpy(float), t2["base_sc"].to_numpy(float)
    ev20 = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0, s2t0)
    b20 = ev20["_picked"]
    rows.append(s1._flatten_ev("2to3", "00_BASE", ev20))
    for nm, dh, dt_ in [
        ("REV_RET7_-10", np.where(rh2 <= -0.07, -10.0, 0.0), np.where(rt2 <= -0.07, -10.0, 0.0)),
        ("REV_RET7_VETO", np.where(rh2 <= -0.07, -999.0, 0.0), np.where(rt2 <= -0.07, -999.0, 0.0)),
        ("REV_LOW7_-10", np.where(lh2 <= -0.07, -10.0, 0.0), np.where(lt2 <= -0.07, -10.0, 0.0)),
        ("REV_LOW7_VETO", np.where(lh2 <= -0.07, -999.0, 0.0), np.where(lt2 <= -0.07, -999.0, 0.0)),
        ("POS_MILD_m5_m2_+8", np.where((rh2 > -0.05) & (rh2 <= -0.02), 8.0, 0.0), np.where((rt2 > -0.05) & (rt2 <= -0.02), 8.0, 0.0)),
        ("POS_LOW7_+10", np.where(lh2 <= -0.07, 10.0, 0.0), np.where(lt2 <= -0.07, 10.0, 0.0)),
    ]:
        ev = s1.eval_2to3_variant(d23, s42, ra_full, p_trib, df_d18, s2h0 + dh, s2t0 + dt_)
        rows.append(s1._flatten_ev("2to3", nm, ev, b20))

    # --- 3. s_3to4 ---
    d34 = pickle.load(open(W2A / "_cache/w2a_3to4_data.pkl", "rb"))
    df3 = d34["df_all"]
    r3, l3, _, _ = _attach(df3, "dt", lu)
    s30 = df3["base_sc"].to_numpy(float)
    ev30 = s1.eval_3to4_variant(d34, s42, s30)
    b30 = ev30["_picked"]
    rows.append(s1._flatten_ev("3to4", "00_BASE", ev30))
    for nm, dlt in [
        ("REV_RET7_-10", np.where(r3 <= -0.07, -10.0, 0.0)),
        ("REV_RET7_VETO", np.where(r3 <= -0.07, -999.0, 0.0)),
        ("REV_LOW7_-10", np.where(l3 <= -0.07, -10.0, 0.0)),
        ("REV_LOW7_VETO", np.where(l3 <= -0.07, -999.0, 0.0)),
        ("REV_LOW5_VETO", np.where(l3 <= -0.05, -999.0, 0.0)),
    ]:
        ev = s1.eval_3to4_variant(d34, s42, s30 + dlt)
        rows.append(s1._flatten_ev("3to4", nm, ev, b30))

    # --- 4. s_4to5 ---
    d45 = pickle.load(open(W2A / "_cache/w2a_4to5_data.pkl", "rb"))
    df4 = d45["df_all"]
    r4, l4, _, _ = _attach(df4, "dt", lu)
    s40 = df4["base_sc"].to_numpy(float)
    ev40 = s1.eval_4to5_variant(d45, s42, s40)
    b40 = ev40["_picked"]
    rows.append(s1._flatten_ev("4to5", "00_BASE", ev40))
    for nm, dlt in [
        ("REV_LOW7_VETO", np.where(l4 <= -0.07, -999.0, 0.0)),
        ("POS_LOW7_+10", np.where(l4 <= -0.07, 10.0, 0.0)),
    ]:
        ev = s1.eval_4to5_variant(d45, s42, s40 + dlt)
        rows.append(s1._flatten_ev("4to5", nm, ev, b40))

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "scorecard_inject_10cm.csv", index=False)
    cols = ["strategy", "variant", "21_24_n", "21_24_wr80", "21_24_nav80", "25_n", "25_nav80", "26_n", "26_wr80", "26_nav80", "5Y_n", "5Y_wr80", "5Y_nav80", "5Y_mdd80", "drop_n", "add_n"]
    print(f"\n=== [10cm SCORECARD INJECTION] ({time.time()-t0:.1f}s) ===")
    print(res[[c for c in cols if c in res.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
