#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_vol_norm_exact_audit.py — Exact live-parity audit for all 3 volume-normalization candidates."""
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
OUT = SIM / "backtests_astock/rd_vol_norm_audit_20261210"
if str(W2A) not in sys.path:
    sys.path.insert(0, str(W2A))

import step1_lo_factor_ablation as s1
from _s7b_common import S42_BUNDLE_PKL, TRIB_PKL


def _csi300_mult(c300: dict[str, float], d2prev: dict[str, str], lo_d: str, hi_d: str) -> float:
    dts = sorted(d for d in c300 if lo_d <= d <= hi_d)
    if len(dts) < 2:
        return 1.0
    p0 = d2prev.get(dts[0], dts[0])
    return float(c300[dts[-1]] / c300[p0]) if p0 in c300 else 1.0


def main():
    t0 = time.time()
    idx_raw = json.loads((SIM / "scripts/s44_index_klines_cache.json").read_text())["sh000300"]
    c300 = {str(k)[:10]: float(v["close"] if isinstance(v, dict) else v) for k, v in idx_raw.items()}
    dts_idx = sorted(c300.keys())
    d2prev = {dts_idx[i]: dts_idx[i - 1] for i in range(1, len(dts_idx))}
    sfc = pd.read_parquet(SIM / "data/feature_store/stock_flow_chip_pit.parquet", columns=["date", "code6", "amt_yi"])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    mkt_t = (sfc[sfc["code6"].str[:2].isin(["60", "00", "30", "68"])].groupby("date")["amt_yi"].sum() / 10000.0).to_dict()

    # --- PART A: s_abn12 exact 42 trades (S4_Pure) & S3_Pure (<8/T tightening check) ---
    w5b = pd.read_parquet(SIM / "backtests_astock/rd_high_dragon_playbooks_20261209/_cache/p1_abn12_trades_full.parquet")
    w5b["buy_date"] = w5b["buy_d"].astype(str).str[:10]
    w5b["t1_d"] = w5b["t1_date"].astype(str).str[:10]
    w5b["mkt_t1"] = w5b["t1_d"].map(lambda d: mkt_t.get(d, 1.0))
    w5b["amt_per_1T"] = w5b["t1_amt_yi"] / w5b["mkt_t1"].clip(lower=0.3)
    s4e = w5b[(w5b["t1_reg_letter_10d"] == 0) & (w5b["t1_days_since_last_zt"].between(1, 2)) & (w5b["t1_real_turn_pct"] > 35.0) & (w5b["t1_min_abn_space"] > 0) & (w5b["open_ret"].between(-0.03, 0.03))].copy()
    print("=== [A] s_abn12 S4_Pure exact 42 trades: fixed >=8亿 vs >=X/T tightening ===")
    for thr in [0.0, 5.0, 6.0, 7.0, 8.0]:
        sub = s4e[s4e["amt_per_1T"] >= thr]
        r = (sub["ret_zt_ride_93"].to_numpy(float) - 0.0080) * 100.0
        sub25 = sub[sub["buy_date"] >= "2025-01-01"]
        r25 = (sub25["ret_zt_ride_93"].to_numpy(float) - 0.0080) * 100.0
        c3_5y = _csi300_mult(c300, d2prev, "2021-02-01", "2026-12-03")
        c3_25 = _csi300_mult(c300, d2prev, "2025-01-01", "2026-12-03")
        nav5 = float(np.prod(1 + r / 100))
        nav25 = float(np.prod(1 + r25 / 100))
        print(f"  thr>={thr:.0f}/T: 5Y n={len(r)} wr={(r>0).mean()*100:.1f}% avg={r.mean():+.2f}% nav={nav5:.2f}x(ex300={nav5/c3_5y:.2f}x) | 25-26 n={len(r25)} wr={(r25>0).mean()*100:.1f}% avg={r25.mean():+.2f}% nav={nav25:.2f}x(ex300={nav25/c3_25:.2f}x)")
    cut8 = s4e[s4e["amt_per_1T"] < 8.0].copy()
    cut8["net80_pct"] = ((cut8["ret_zt_ride_93"] - 0.008) * 100).round(2)
    print("  S4_Pure cut by >=8/T (n=7):")
    print(cut8[["buy_date", "code6", "t1_amt_yi", "mkt_t1", "amt_per_1T", "net80_pct"]].to_string(index=False))

    # --- PART B: Exact S4.4 20cm L2 trades from _cache_w2b.pkl["d80_9"] ---
    d2b = pickle.load(open(SIM / "backtests_astock/rd_s44_marathon_20261209/wave2b_20cm_ablation_merge/_cache_w2b.pkl", "rb"))
    d80 = d2b["d80_9"]
    scol = "strategy" if "strategy" in d80.columns else ("sid" if "sid" in d80.columns else "strat")
    print("\n=== [B] Exact S4.4 d80_9 20cm L2 trades (live-parity) ===")
    print("d80 strategies:", d80[scol].value_counts().to_dict())
    l2_live = d80[d80[scol].astype(str).str.contains("l2|L2", case=False, na=False)].copy()
    l2_src = d2b["l2"].copy()
    l2_src["buy_date"] = l2_src["dt"].astype(str).str[:10]
    l2_src["code6"] = l2_src["c6"].astype(str).str.zfill(6)
    lu_inst = dict(zip(l2_src["buy_date"] + "|" + l2_src["code6"], l2_src["prev_lhb_inst_net_yi"].astype(float)))
    lu_mkt = dict(zip(l2_src["buy_date"] + "|" + l2_src["code6"], (l2_src["prev_mkt_amt_yi"].astype(float) / 10000.0).clip(lower=0.3)))
    bcol = "buy_date" if "buy_date" in l2_live.columns else "dt"
    ccol = "code6" if "code6" in l2_live.columns else "c6"
    rcol = "net_ret" if "net_ret" in l2_live.columns else [c for c in l2_live.columns if "ret" in c][0]
    l2_live["k"] = l2_live[bcol].astype(str).str[:10] + "|" + l2_live[ccol].astype(str).str.zfill(6)
    l2_live["bd"] = l2_live[bcol].astype(str).str[:10]
    l2_live["inst_yi"] = l2_live["k"].map(lu_inst)
    l2_live["mkt_t1"] = l2_live["k"].map(lu_mkt)
    l2_live["inst_per_1T"] = l2_live["inst_yi"] / l2_live["mkt_t1"]
    fin_n = int(l2_live["inst_yi"].notna().sum())
    print(f"Matched L2 live trades: {len(l2_live)} (finite inst={fin_n})")
    for ep, m, c3 in [("21-24", l2_live["bd"] < "2025-01-01", _csi300_mult(c300, d2prev, "2021-02-01", "2024-12-31")),
                      ("25-26", l2_live["bd"] >= "2025-01-01", _csi300_mult(c300, d2prev, "2025-01-01", "2026-12-03")),
                      ("5Y", l2_live["bd"] >= "2021-01-01", _csi300_mult(c300, d2prev, "2021-02-01", "2026-12-03"))]:
        s = l2_live[m & l2_live["inst_per_1T"].notna()]
        for lbl, cm in [("FIXED>=0.8亿", s["inst_yi"] >= 0.8), ("TIGHT>=0.5/T", s["inst_per_1T"] >= 0.5), ("TIGHT>=0.6/T", s["inst_per_1T"] >= 0.6), ("TIGHT>=0.8/T", s["inst_per_1T"] >= 0.8), ("CUT<0.5/T", s["inst_per_1T"] < 0.5), ("CUT<0.6/T", s["inst_per_1T"] < 0.6)]:
            r = s[cm][rcol].to_numpy(float) * 100.0
            if len(r):
                w, l = r[r > 0], r[r <= 0]
                plr = w.mean() / abs(l.mean()) if len(w) and len(l) else (99.0 if len(w) else 0.0)
                nav = float(np.prod(1 + r / 100))
                print(f"  L2_LIVE|{ep:5s}|{lbl:14s}: n={len(r):2d} wr={(r>0).mean()*100:5.1f}% avg={r.mean():+6.2f}% plr={plr:4.2f} nav={nav:6.2f}x ex300={nav/c3:6.2f}x")

    # --- PART C: s_1to2 decomposition ---
    s42 = pickle.load(open(S42_BUNDLE_PKL, "rb"))
    p_trib = pickle.load(open(TRIB_PKL, "rb"))
    audit_tf = json.loads(s1.spl.w2.AUDIT_TF_JSON.read_text(encoding="utf-8"))
    tf30_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): x for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0030).get("1to2", [])}
    tf80_12 = {(str(x["buy_date"])[:10], str(x["code6"]).zfill(6)): float(x["net_ret"]) for x in s1.s4.build_tf_base_records(p_trib["tf_data_full"], audit_tf, fee_rt=0.0080).get("1to2", [])}
    d12 = pickle.load(open(W2A / "_cache/w2a_1to2_data.pkl", "rb"))
    hf, tf = d12["df_h"], d12["df_tf"]
    amt_h, mt_h = hf["t1_amt_yi"].to_numpy(float), np.array([mkt_t.get(d, 1.0) for d in hf["dt_str"].astype(str).str[:10]])
    amt_t, mt_t = tf["t1_amt_yi"].to_numpy(float), np.array([mkt_t.get(d, 1.0) for d in tf["sig_date"].astype(str).str[:10]])
    old_h, old_t = hf["f_sq_amt"].fillna(0.0).to_numpy(float), tf["f_sq_amt"].fillna(0.0).to_numpy(float)
    sc_h0, sp_h0, nt3_h0 = hf["score_active"].to_numpy(float), hf["sp_v"].to_numpy(float), hf["score_active"].to_numpy(float) - hf["f_v18_t3"].to_numpy(float)
    sc_t0, sp_t0, nt3_t0 = tf["sc_kpl"].to_numpy(float), tf["sp_kpl"].to_numpy(float), tf["sc_kpl"].to_numpy(float) - tf["f_v18_t3"].to_numpy(float)

    def sc_rule(a, mt, old, mode, anchor=1.0):
        ratio = np.maximum(mt / anchor, 0.3)
        if mode == "lo_only":
            lo, hi, cut = 2.2 * ratio, np.full_like(ratio, 15.0), 1.8 * ratio
        elif mode == "hi_only":
            lo, hi, cut = np.full_like(ratio, 2.2), 15.0 * ratio, np.full_like(ratio, 1.8)
        elif mode == "shrink_only_lo":
            r2 = np.minimum(ratio, 1.0)
            lo, hi, cut = 2.2 * r2, np.full_like(r2, 15.0), 1.8 * r2
        elif mode == "shrink_only_both":
            r2 = np.minimum(ratio, 1.0)
            lo, hi, cut = 2.2 * r2, 15.0 * r2, 1.8 * r2
        elif mode == "drop_sc_amt":
            return np.zeros_like(old)
        calc = np.where((a >= lo) & (a <= hi), 18.0, np.where(a < cut, -25.0, -10.0))
        return np.where(np.isfinite(a) & (a > 0), calc, old)

    ev0 = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0, sp_h0, nt3_h0, sc_t0, sp_t0, nt3_t0)
    b_df = ev0["_picked"]
    rows = [s1._flatten_ev("1to2", "BASE_FIXED_2.2_15", ev0, None)]
    for lbl, mode, anc in [
        ("LO_ONLY_1.0T", "lo_only", 1.0),
        ("LO_ONLY_1.2T", "lo_only", 1.2),
        ("HI_ONLY_1.0T", "hi_only", 1.0),
        ("HI_ONLY_1.5T", "hi_only", 1.5),
        ("SHRINK_LO(<1.0T)", "shrink_only_lo", 1.0),
        ("SHRINK_LO(<1.2T)", "shrink_only_lo", 1.2),
        ("SHRINK_BOTH(<1.2T)", "shrink_only_both", 1.2),
        ("DROP_SC_AMT(0分)", "drop_sc_amt", 1.0),
    ]:
        nh, nt = sc_rule(amt_h, mt_h, old_h, mode, anc), sc_rule(amt_t, mt_t, old_t, mode, anc)
        ev = s1.eval_1to2_variant(d12, s42, p_trib, tf30_12, tf80_12, sc_h0 + (nh - old_h), sp_h0, nt3_h0 + (nh - old_h), sc_t0 + (nt - old_t), sp_t0, nt3_t0 + (nt - old_t))
        rows.append(s1._flatten_ev("1to2", lbl, ev, b_df))
    rdf = pd.DataFrame(rows)
    rdf.to_csv(OUT / "vol_norm_1to2_decomp.csv", index=False)
    print(f"\n=== [C] s_1to2 DECOMPOSITION ({time.time()-t0:.1f}s) ===")
    print(rdf[["variant", "21_24_n", "21_24_wr80", "21_24_nav80", "25_n", "25_nav80", "26_n", "26_wr80", "26_nav80", "5Y_n", "5Y_wr80", "5Y_nav80", "5Y_mdd80", "drop_n", "add_n"]].to_string(index=False))


if __name__ == "__main__":
    main()
