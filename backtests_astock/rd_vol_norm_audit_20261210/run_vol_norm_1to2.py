#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_vol_norm_1to2.py — Exact 5Y Market-Turnover-Normalized sc_amt Backtest for s_1to2 (Wave2A parity)."""
from __future__ import annotations
import json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
W2A = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
OUT = SIM / "backtests_astock/rd_vol_norm_audit_20261210"
OUT.mkdir(parents=True, exist_ok=True)
if str(W2A) not in sys.path:
    sys.path.insert(0, str(W2A))

import _w2a_common as wc
import step1_lo_factor_ablation as s1
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL


def main():
    t0 = time.time()
    print("[TEST 3] Loading w2a_1to2_data.pkl & market turnover...", flush=True)
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "amt_yi"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    mkt_t = (sfc[sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].groupby("date")["amt_yi"].sum() / 10000.0).to_dict()
    dts_m = sorted(mkt_t.keys())
    prev_m = {dts_m[i]: dts_m[i - 1] for i in range(1, len(dts_m))}
    # Also map (date, code6) -> amt_yi for fallback if hf/tf lack raw amt
    amt_lu = dict(zip(sfc["date"] + "|" + sfc["code6"], sfc["amt_yi"].to_numpy(float)))

    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_all = s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030)
    tf80_all = s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080)
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in tf30_all.get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in tf80_all.get("1to2", [])}

    d12 = pickle.load(open(W2A / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]

    def _extract_amt_and_mt(df_x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        sig_col = "sig_date" if "sig_date" in df_x.columns else "dt_str"
        t1s = df_x[sig_col].astype(str).str[:10].tolist()
        mt = np.array([mkt_t.get(t1, 1.0) for t1 in t1s], dtype=float)
        amt = df_x["t1_amt_yi"].to_numpy(float)
        return amt, mt

    amt_h, mt_h = _extract_amt_and_mt(hf)
    amt_t, mt_t = _extract_amt_and_mt(tf)
    print(f"  matched amt_h={np.isfinite(amt_h).mean()*100:.1f}%, amt_t={np.isfinite(amt_t).mean()*100:.1f}%", flush=True)

    old_h, old_t = hf["f_sq_amt"].fillna(0.0).to_numpy(float), tf["f_sq_amt"].fillna(0.0).to_numpy(float)
    sc_h0, sp_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float)
    nt3_h0 = sc_h0 - hf["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float)
    nt3_t0 = sc_t0 - tf["f_v18_t3"].to_numpy(float)

    def _sc_norm(amt_yi: np.ndarray, mt: np.ndarray, old_v: np.ndarray, lo_r: float, hi_r: float, cut_r: float, anchor: float = 1.0) -> np.ndarray:
        val = amt_yi / np.maximum(mt / anchor, 0.3)
        calc = np.where((val >= lo_r) & (val <= hi_r), 18.0, np.where(val < cut_r, -25.0, -10.0))
        return np.where(np.isfinite(amt_yi) & (amt_yi > 0), calc, old_v)

    variants = [
        ("BASE_FIXED_2.2_15亿", old_h, old_t),
        ("NORM_1.0T_2.2_15(cut1.8)", _sc_norm(amt_h, mt_h, old_h, 2.2, 15.0, 1.8, 1.0), _sc_norm(amt_t, mt_t, old_t, 2.2, 15.0, 1.8, 1.0)),
        ("NORM_1.2T_2.2_15(cut1.8)", _sc_norm(amt_h, mt_h, old_h, 2.2, 15.0, 1.8, 1.2), _sc_norm(amt_t, mt_t, old_t, 2.2, 15.0, 1.8, 1.2)),
        ("NORM_1.5T_2.2_15(cut1.8)", _sc_norm(amt_h, mt_h, old_h, 2.2, 15.0, 1.8, 1.5), _sc_norm(amt_t, mt_t, old_t, 2.2, 15.0, 1.8, 1.5)),
        ("NORM_1.0T_1.8_12(cut1.4)", _sc_norm(amt_h, mt_h, old_h, 1.8, 12.0, 1.4, 1.0), _sc_norm(amt_t, mt_t, old_t, 1.8, 12.0, 1.4, 1.0)),
        ("NORM_1.0T_1.5_10(cut1.2)", _sc_norm(amt_h, mt_h, old_h, 1.5, 10.0, 1.2, 1.0), _sc_norm(amt_t, mt_t, old_t, 1.5, 10.0, 1.2, 1.0)),
    ]
    rows = []
    base_tdf = None
    for vname, nh, nt in variants:
        dh, dt_ = nh - old_h, nt - old_t
        ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0 + dh, sp_h0, nt3_h0 + dh, sc_t0 + dt_, sp_t0, nt3_t0 + dt_)
        if base_tdf is None:
            base_tdf = ev["_picked"]
        rows.append(s1._flatten_ev("1to2", vname, ev, None if vname == "BASE_FIXED_2.2_15亿" else base_tdf))
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "vol_norm_1to2_results.csv", index=False)
    cols = ["variant", "21_24_n", "21_24_wr80", "21_24_nav80", "25_n", "25_nav80", "26_n", "26_wr80", "26_nav80", "5Y_n", "5Y_wr80", "5Y_nav80", "5Y_mdd80", "5Y_ex300_80", "drop_n", "add_n"]
    print(f"\n=== [TEST 3] s_1to2 sc_amt 固定亿元 vs 全市场总量比例 ({time.time()-t0:.1f}s) ===")
    print(res[[c for c in cols if c in res.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
