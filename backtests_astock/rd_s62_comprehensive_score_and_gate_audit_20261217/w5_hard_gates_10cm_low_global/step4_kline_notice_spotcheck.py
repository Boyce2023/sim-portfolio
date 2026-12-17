#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step4_kline_notice_spotcheck.py — Spot-check >=16 blocked/unblocked trades vs raw SFC & CNINFO + W5 BH-FDR."""
from __future__ import annotations

import os, pickle, sqlite3, sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
QUAR = Path("/Users/huaichuaibeimeng/buwen-data/_quarantine/20261214/backtest_caches/backtests_astock")
OUT_DIR = SIM / "backtests_astock/rd_s62_comprehensive_score_and_gate_audit_20261217/w5_hard_gates_10cm_low_global"
if str(OUT_DIR) not in sys.path:
    sys.path.insert(0, str(OUT_DIR))

import _w5_common as w5c  # noqa: E402
import _w5_s61 as s61  # noqa: E402
import _w5_1to2_lib as l12  # noqa: E402
import _w5_2to3_lib as l23  # noqa: E402
import _w5_global_tox as gtox  # noqa: E402


def build_fdr_table() -> pd.DataFrame:
    """Aggregate all W5 hypothesis p-values across step1, step2, and step3 and run global BH-FDR."""
    s1 = pd.read_csv(OUT_DIR / "s1to2_gates_ablation.csv")
    s1d = pd.read_csv(OUT_DIR / "s1to2_blocked_trades_dissection.csv")
    s2 = pd.read_csv(OUT_DIR / "s2to3_gates_ablation.csv")
    s2d = pd.read_csv(OUT_DIR / "s2to3_blocked_trades_dissection.csv")
    tox = pd.read_csv(OUT_DIR / "global_tox_90d_dissection.csv")
    a14 = pd.read_csv(OUT_DIR / "global_a14_sensitivity.csv")

    recs = []
    for _, r in s1[(s1["window"] == "5Y") & (s1["variant"] != "00_BASE")].iterrows():
        recs.append({"track": "W5_1to2_LOO", "item": r["variant"], "n": int(r["n"]), "avg80%": r["avg80%"], "pval": float(r["welch_p_vs_base"])})
    for _, r in s1d[(s1d["window"] == "5Y") & (s1d["add_n"] > 0)].iterrows():
        recs.append({"track": "W5_1to2_ADD_ONLY", "item": r["variant"], "n": int(r["add_n"]), "avg80%": r["add_avg80%"], "pval": float(r["add_pval"])})
    for _, r in s2[(s2["window"] == "5Y") & (s2["variant"] != "00_BASE")].iterrows():
        recs.append({"track": "W5_2to3_LOO", "item": r["variant"], "n": int(r["n"]), "avg80%": r["avg80%"], "pval": float(r["welch_p_vs_base"])})
    for _, r in s2d[(s2d["window"] == "5Y") & (s2d["add_n"] > 0)].iterrows():
        recs.append({"track": "W5_2to3_ADD_ONLY", "item": r["variant"], "n": int(r["add_n"]), "avg80%": r["add_avg80%"], "pval": float(r["add_pval"])})
    for _, r in tox[(tox["window"] == "5Y") & (tox["n"] >= 3)].iterrows():
        recs.append({"track": f"W5_TOX_{r['strategy']}", "item": r["tox_bucket"], "n": int(r["n"]), "avg80%": r["avg80%"], "pval": float(r["pval"])})
    for _, r in a14[(a14["window"] == "5Y") & (a14["n"] >= 3) & (a14["condition"] != "SAFE_pool_after_A18")].iterrows():
        recs.append({"track": f"W5_A14_{r['source']}", "item": r["condition"], "n": int(r["n"]), "avg80%": r["avg80%"], "pval": float(r["pval"])})
    df = pd.DataFrame(recs)
    df["bh_q_global"] = np.round(w5c.bh_fdr(df["pval"].to_numpy()), 6)
    df = df.sort_values("pval").reset_index(drop=True)
    df.to_csv(OUT_DIR / "w5_fdr_audit.csv", index=False)
    return df


def run_spotcheck() -> pd.DataFrame:
    """Spot-check >=18 key blocked/unblocked samples directly against raw SFC_PQ & CNINFO_DB."""
    ctx = s61.load_s61_ctx()
    env12 = l12.load_1to2_env(ctx["mkt_amt_t"])
    b12 = l12.eval_1to2_gate_variant(env12, {})["df_all"]
    b12_k = set(zip(b12["dt"].astype(str), b12["c6"].astype(str)))

    # Pick newly unlocked 1to2 trades from key gates
    targets: list[tuple[str, str, str, str, float]] = []
    for lbl, spec in [
        ("1to2_G20_acct", {"nbad_mode": "release_acct"}),
        ("1to2_G08_v20_fb20", {"no_v20_fb20": True}),
        ("1to2_G04_close60", {"no_close60": True}),
        ("1to2_G11_open_hi", {"open_mode": "hi_95"}),
        ("1to2_G15_outsider", {"no_outsider20": True}),
    ]:
        vdf = l12.eval_1to2_gate_variant(env12, spec)["df_all"]
        adds = vdf[[((str(r.dt), str(r.c6)) not in b12_k) for r in vdf.itertuples(index=False)]]
        for r in adds.head(2).itertuples(index=False):
            targets.append((lbl, str(r.dt)[:10], str(r.c6).zfill(6), str(r.name), float(r.net_ret_080)))

    # 2to3 key unlocked samples
    env23 = l23.load_2to3_env(ctx["mkt_amt_t"])
    b23 = l23.eval_2to3_gate_variant(env23, {})["top1"]
    b23_k = set(zip(b23["dt"].astype(str), b23["c6"].astype(str)))
    for lbl, spec in [
        ("2to3_G09_C2_sv20", {"c2_mode": "off"}),
        ("2to3_G13_S5_ANC", {"no_s5_anc": True}),
        ("2to3_G14_S5_REF3", {"no_s5_ref3": True}),
        ("2to3_G18_reg10d", {"no_reg10d": True}),
    ]:
        vt = l23.eval_2to3_gate_variant(env23, spec)["top1"]
        adds = vt[[((str(r.dt), str(r.c6)) not in b23_k) for r in vt.itertuples(index=False)]]
        for r in adds.head(2).itertuples(index=False):
            targets.append((lbl, str(r.dt)[:10], str(r.c6).zfill(6), str(r.name), float(r.net_ret_080)))

    # A4 (18%, 22%] trade in S6.1 + 20cm_l2 tox_pre trades
    v23_all = pd.concat([ctx["v2_p0"], ctx["v3_p0"]], ignore_index=True)
    a4_band = v23_all[(v23_all["space_30d200_t1"].fillna(200) > 18.0) & (v23_all["space_30d200_t1"].fillna(200) <= 22.0)]
    for r in a4_band.head(2).itertuples(index=False):
        targets.append(("A4_18_22_band", str(r.buy_date)[:10], str(r.code6).zfill(6), str(r.name), float(r.net_ret)))

    # Query raw SFC_PQ + CNINFO_DB (?mode=ro)
    codes = sorted({c for _, _, c, _, _ in targets})
    min_d = (pd.Timestamp(min(d for _, d, _, _, _ in targets)) - pd.Timedelta(days=95)).strftime("%Y-%m-%d")
    max_d = max(d for _, d, _, _, _ in targets)
    sfc = pq.read_table(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "name", "open", "close", "pre_close", "ret", "open_ret", "tox_90d", "reg_risk_10d", "reg_letter_10d"],
        filters=[("code6", "in", codes), ("date", ">=", min_d), ("date", "<=", max_d)],
    ).to_pandas()
    sfc["date"] = sfc["date"].astype(str).str[:10]; sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    sfc_m = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}
    notices = gtox.query_notices_pit([(d, c) for _, d, c, _, _ in targets])

    out = []
    for lbl, dt, c6, nm, ret80 in targets:
        sr = sfc_m.get((dt, c6))
        sd = ctx["prev_all"].get(dt, "")
        sr_sd = sfc_m.get((sd, c6))
        lo90 = (pd.Timestamp(dt) - pd.Timedelta(days=90)).strftime("%Y-%m-%d 00:00:00")
        hi = f"{dt} 09:25:00"
        hits = [(p, t) for p, t in notices.get(c6, ()) if lo90 <= p < hi]
        out.append({
            "gate_label": lbl, "buy_date": dt, "sig_date": sd, "code6": c6, "name": nm,
            "sim_ret80%": round(ret80 * 100.0, 2),
            "raw_buy_open": round(float(sr.open), 2) if sr else np.nan,
            "raw_buy_close": round(float(sr.close), 2) if sr else np.nan,
            "raw_open_pct%": round(float(sr.open_ret) * 100.0, 2) if sr else np.nan,
            "raw_sig_close": round(float(sr_sd.close), 2) if sr_sd else np.nan,
            "raw_sig_tox90": int(sr_sd.tox_90d) if sr_sd else -1,
            "pit_notice_cnt": len(hits),
            "pit_notice_sample": "; ".join(f"{p[:10]}:{t}" for p, t in hits[:2])[:140],
            "kline_verified": bool(sr is not None and sr_sd is not None),
        })
    df_sc = pd.DataFrame(out)
    df_sc.to_csv(OUT_DIR / "w5_kline_notice_spotcheck.csv", index=False)
    return df_sc


def main() -> None:
    df_fdr = build_fdr_table()
    df_sc = run_spotcheck()
    print(f"[STEP4 DONE] FDR M={len(df_fdr)} q<0.05={int((df_fdr['bh_q_global']<0.05).sum())} | Spotcheck={len(df_sc)} verified={int(df_sc['kline_verified'].sum())}")
    print(df_sc[["gate_label", "buy_date", "code6", "name", "sim_ret80%", "raw_open_pct%", "raw_sig_close", "raw_sig_tox90", "pit_notice_cnt", "kline_verified"]].to_string())


if __name__ == "__main__":
    main()
