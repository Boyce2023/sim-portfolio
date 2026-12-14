#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_w3_part1_bc.py — Forensic red-team audit of Subaccount B (5m Trail8/6 + amt_yi PIT) and Subaccount C (duli_4b)."""
from __future__ import annotations

import json, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W4 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w4_critic")
W3 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt")
TRANS = Path("sim-portfolio/backtests_astock/rd_s5_3tier_nopromote_20261214/transient_26h2")
sys.path.insert(0, str(W4))

from _audit_core import SFC_PQ, load_cal_hs300, sim_portfolio_mtm, zt_px_half_up  # noqa: E402

PQ_5M = "sim-portfolio/data/all_strategies_5m_complete_pit.parquet"
MB_PQ = "sim-portfolio/data/feature_store/mkt_breadth_daily_pit.parquet"


def audit_b_5m_and_pit() -> None:
    uni = pd.read_parquet(W3 / "subacct_unified_ledger.parquet")
    b = uni[uni["subacct_id"] == "B_duli20cm_Cap2_TR8D3C"].copy()
    d20 = pd.read_parquet(TRANS / "duli20cm_trades.parquet")
    d20["buy_date"] = d20["buy_date"].astype(str).str[:10]
    d20["code6"] = d20["code6"].astype(str).str.zfill(6)
    d20 = d20.merge(b[["buy_date", "code6", "sig_date"]].drop_duplicates(), on=["buy_date", "code6"], how="inner")
    d20["sig_date"] = d20["sig_date"].astype(str).str[:10]

    # 1. Check whether d20['amt_yi'] is T-1 or T0!
    codes = sorted(set(b["code6"].astype(str).str.zfill(6)) | set(d20["code6"]))
    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "mkt", "is_st", "open", "high", "low", "close", "pre_close", "amt_yi", "qfq_factor", "is_zt", "is_dt"],
                          filters=[("code6", "in", codes), ("date", ">=", "2024-12-01")])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc_lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}
    m_t1 = m_t0 = n_chk = 0
    for r in d20.head(40).itertuples(index=False):
        r1, r0 = sfc_lu.get((r.sig_date, r.code6)), sfc_lu.get((r.buy_date, r.code6))
        if r1 and r0 and pd.notna(r.amt_yi):
            n_chk += 1
            if abs(float(r.amt_yi) - float(r1.amt_yi)) < 0.05: m_t1 += 1
            if abs(float(r.amt_yi) - float(r0.amt_yi)) < 0.05: m_t0 += 1
    print(f"=== B amt_yi PIT CHECK (n={n_chk}): match_T1={m_t1}, match_T0={m_t0} ===")

    # 2. Check 5m bars for ALL B_Cap2_TR8D3C trades in 2026H2 (and all D2_TrailLock trades)
    b_codes = sorted(b["code6"].astype(str).str.zfill(6).unique().tolist())
    m5 = pd.read_parquet(PQ_5M, columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"],
                         filters=[("c6", "in", b_codes), ("date", ">=", "2025-01-01")])
    m5["trade_date"] = m5["date"].astype(str).str[:10]
    m5["code6"] = m5["c6"].astype(str).str.zfill(6)
    m5["hhmm"] = m5["hhmm_int"].astype(int)
    m5_grp = {(c, d): g.sort_values("hhmm") for (c, d), g in m5.groupby(["code6", "trade_date"], sort=False)}

    trails = b[(b["exit_reason"] == "D2_TrailLock") | (b["buy_date"] >= "2026-07-01")].sort_values(["buy_date", "code6"])
    rec_rows = []
    for r in trails.itertuples(index=False):
        c6, bd, ed = str(r.code6).zfill(6), str(r.buy_date)[:10], str(r.exit_date)[:10]
        rb = sfc_lu.get((bd, c6))
        # Find D2 (next trading day after buy_date)
        stk_dts = sorted([d for (d, c) in sfc_lu if c == c6 and d >= bd])
        d2 = stk_dts[1] if len(stk_dts) > 1 else ""
        g0 = m5_grp.get((c6, bd))
        g1 = m5_grp.get((c6, d2)) if d2 else None
        has_5m = (g0 is not None and g1 is not None and len(g1) > 0)
        re1455_trig = False; peak_after_1455 = False; intra_5m_trig = False; intra_5m_hhmm = 0; intra_5m_ret = np.nan; close1455_ret = np.nan
        if rb is not None and has_5m:
            q0 = float(rb.qfq_factor)
            rd2 = sfc_lu.get((d2, c6))
            q1 = float(rd2.qfq_factor) if rd2 else q0
            e_adj = float(rb.open) / q0
            pk0 = max(0.0, float(rb.high) / q0 / e_adj - 1.0)
            g1_pre = g1[g1["hhmm"] <= 1455]
            pk_pre = max(pk0, float(g1_pre["high"].max()) / q1 / e_adj - 1.0) if len(g1_pre) else pk0
            pk_all = max(pk0, float(g1["high"].max()) / q1 / e_adj - 1.0)
            peak_after_1455 = (pk_all > pk_pre + 1e-4) and (pk_all >= 0.08) and (pk_pre < 0.08)
            c1455 = float(g1_pre["close"].iloc[-1]) / q1 / e_adj - 1.0 if len(g1_pre) else np.nan
            close1455_ret = c1455
            if np.isfinite(c1455) and pk_pre >= 0.08 and c1455 <= pk_pre - 0.06 and not bool(rd2.is_zt):
                re1455_trig = True
            # True chronological 5m bar-by-bar trailing stop on D2
            run_pk = pk0
            for br in g1.itertuples(index=False):
                run_pk = max(run_pk, float(br.high) / q1 / e_adj - 1.0)
                bc_ret = float(br.close) / q1 / e_adj - 1.0
                if run_pk >= 0.08 and bc_ret <= run_pk - 0.06:
                    intra_5m_trig = True; intra_5m_hhmm = int(br.hhmm); intra_5m_ret = bc_ret
                    break
        rec_rows.append({
            "buy_date": bd, "exit_date": ed, "code6": c6, "name": r.name, "exit_reason": r.exit_reason,
            "daily_gr%": round(float(r.gross_ret) * 100, 2), "has_5m": has_5m,
            "re1455_trig": re1455_trig, "peak_after_1455": peak_after_1455,
            "c1455_ret%": round(close1455_ret * 100, 2) if np.isfinite(close1455_ret) else np.nan,
            "intra_5m_trig": intra_5m_trig, "intra_5m_hhmm": intra_5m_hhmm,
            "intra_5m_ret%": round(intra_5m_ret * 100, 2) if np.isfinite(intra_5m_ret) else np.nan,
        })
    rdf = pd.DataFrame(rec_rows)
    rdf.to_csv(W4 / "_w3_b_5m_trail_audit.csv", index=False)
    print("\n=== B_Cap2_TR8D3C 5m AUDIT (ALL D2_TrailLock + 26H2) ===")
    print("D2_TrailLock rows:", len(rdf[rdf["exit_reason"] == "D2_TrailLock"]))
    print(rdf[rdf["exit_reason"] == "D2_TrailLock"].to_string(index=False))
    print("\n--- 2026-12-01 B_Cap2_TR8D3C ---")
    print(rdf[rdf["buy_date"] == "2026-12-01"].to_string(index=False))
    print("\nPeak-after-1455 violations:", int(rdf["peak_after_1455"].sum()),
          "| Daily TrailLock matched by 14:55 5m:", int(((rdf["exit_reason"] == "D2_TrailLock") & rdf["re1455_trig"]).sum()),
          "/", int(((rdf["exit_reason"] == "D2_TrailLock") & rdf["has_5m"]).sum()))


def audit_c_duli4b() -> None:
    mb = pd.read_parquet(MB_PQ).sort_values("date").reset_index(drop=True)
    diff_t1 = (mb["t1_mkt_amt_ratio_20d"] - mb["mkt_amt_ratio_20d"].shift(1)).abs().dropna().max()
    print(f"\n=== C mb t1_mkt_amt_ratio_20d shift check: max_abs_diff={diff_t1:.8f} ===")

    uni = pd.read_parquet(W3 / "subacct_unified_ledger.parquet")
    c_base = uni[uni["subacct_id"] == "C_duli4b_Base"].copy()
    c_opt = uni[uni["subacct_id"] == "C_duli4b_Opt_13_185_R115"].copy()
    cal, c3 = load_cal_hs300()
    print(f"C_Base total={len(c_base)} (P1a={len(c_base[c_base['buy_date']<='2024-09-23'])}, P2={len(c_base[(c_base['buy_date']>='2025-01-01')&(c_base['buy_date']<='2025-12-31')])}, 26H1={len(c_base[(c_base['buy_date']>='2026-01-01')&(c_base['buy_date']<='2026-06-30')])}, 26H2={len(c_base[c_base['buy_date']>='2026-07-01'])})")
    print(f"C_Opt  total={len(c_opt)} (P1a={len(c_opt[c_opt['buy_date']<='2024-09-23'])}, P2={len(c_opt[(c_opt['buy_date']>='2025-01-01')&(c_opt['buy_date']<='2025-12-31')])}, 26H1={len(c_opt[(c_opt['buy_date']>='2026-01-01')&(c_opt['buy_date']<='2026-06-30')])}, 26H2={len(c_opt[c_opt['buy_date']>='2026-07-01'])})")

    # Check P1a with ONLY ratio<=1.15 (no 1.3T floor!) to test if ratio<=1.15 is physical or 25-26 luck
    c_p1a = c_base[c_base["buy_date"] <= "2024-09-23"].merge(mb[["date", "t1_mkt_amt_ratio_20d", "mkt_amt_yi"]], left_on="buy_date", right_on="date", how="left")
    cw_p1a = [d for d in cal if "2021-11-01" <= d <= "2024-09-23"]
    r_p1a_all = sim_portfolio_mtm(c_p1a, cw_p1a, 1, 120.0)
    r_p1a_r115 = sim_portfolio_mtm(c_p1a[c_p1a["t1_mkt_amt_ratio_20d"] <= 1.15], cw_p1a, 1, 120.0)
    print(f"C_duli4b P1a (120bps): ALL n={r_p1a_all['n']} nav={r_p1a_all['nav']} wr={r_p1a_all['wr%']}% | ratio<=1.15 n={r_p1a_r115['n']} nav={r_p1a_r115['nav']} wr={r_p1a_r115['wr%']}%")

    # Print ALL C_Opt executed trades & exTop1/exTop3/exTopStk at 120bps and 150bps
    cw_e = [d for d in cal if "2025-01-01" <= d <= "2026-12-11"]
    ce = c_opt[c_opt["buy_date"] >= "2025-01-01"].copy()
    r120 = sim_portfolio_mtm(ce, cw_e, 1, 120.0)
    r150 = sim_portfolio_mtm(ce, cw_e, 1, 150.0)
    pk = r120["picked"]
    ra = (1.0 + pk["gross_ret"].to_numpy(float)) * 0.988 - 1.0
    ord_d = np.argsort(-ra)
    ex1 = sim_portfolio_mtm(pk.drop(pk.index[ord_d[0]]), cw_e, 1, 120.0, False)["nav"]
    ex3 = sim_portfolio_mtm(pk.drop(pk.index[ord_d[:3]]), cw_e, 1, 120.0, False)["nav"]
    ex3_150 = sim_portfolio_mtm(pk.drop(pk.index[ord_d[:3]]), cw_e, 1, 150.0, False)["nav"]
    print(f"C_Opt E25_26: n={r120['n']} wr120={r120['wr%']}% nav120={r120['nav']} nav150={r150['nav']} exTop1(120)={ex1} exTop3(120)={ex3} exTop3(150)={ex3_150}")
    print("\nALL C_Opt executed trades:")
    print(pk[["buy_date", "exit_date", "code6", "name", "buy_px", "sell_px", "gross_ret", "net_ret_120"]].to_string(index=False))


if __name__ == "__main__":
    audit_b_5m_and_pit()
    audit_c_duli4b()
