#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_r3_w2_y4a.py — Independent Gate 5 red-team audit of Round 3 Worker 2 (Y4a_GZB_10_O10_60)."""
from __future__ import annotations

import json, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W4_R2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w4_critic")
W2_R2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
W2_R3 = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w2_ditian_and_zhaban")
W4_R3 = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w4_critic")
for p in (W4_R2, W2_R2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _audit_core import SFC_PQ, WINDOWS_5P, dt_px_half_up, load_cal_hs300, load_overlap_sets, sim_portfolio_mtm, zt_px_half_up  # noqa: E402
from _abn_pit import compute_abn_space_map  # noqa: E402


def main() -> None:
    tr = pd.read_parquet(W2_R3 / "y3_y4_trades.parquet")
    print("W2_R3 trade strategies:", tr.groupby(["strategy_id", "exit_mode"]).size().to_string())

    # Focus on Y4a_GZB_10_O10_60 (both E1_ZT and T1_C) & Y4a_GreenZB_Amt10
    sub = tr[tr["strategy_id"].isin(["Y4a_GZB_10_O10_60", "Y4a_GreenZB_Amt10"])].copy()
    sub["code6"] = sub["code6"].astype(str).str.zfill(6)
    sub["buy_date"] = sub["buy_date"].astype(str).str[:10]
    sub["exit_date"] = sub["exit_date"].astype(str).str[:10]
    cal, c3 = load_cal_hs300()
    prev_cal = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    sub["signal_date"] = sub["buy_date"].map(prev_cal).fillna("")
    if "mkt" not in sub.columns:
        sub["mkt"] = ""
    codes = sorted(sub["code6"].unique().tolist())

    sfc = pd.read_parquet(
        SFC_PQ,
        columns=["date", "code6", "mkt", "board_type", "is_st", "listed_days", "open", "high", "low", "close", "pre_close", "ret", "amt_yi", "qfq_factor", "is_zt", "is_dt"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-10-01")],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}
    abn_map = compute_abn_space_map(codes, set(zip(sub["code6"], sub["signal_date"])))

    pit_rows = []
    for r in sub.itertuples(index=False):
        c6, sd, bd, ed = r.code6, r.signal_date, r.buy_date, r.exit_date
        rs, rb, re_ = lu.get((sd, c6)), lu.get((bd, c6)), lu.get((ed, c6))
        issues = []
        calc_gr = np.nan
        if not rs or not rb or not re_:
            issues.append("MISSING_BAR")
        else:
            if bool(rb.is_st) or str(rb.board_type) == "30cm":
                issues.append("ST_OR_30CM")
            if float(rb.listed_days or 0) <= 5 or float(rs.listed_days or 0) <= 5:
                issues.append(f"IPO_NOLIMIT(ld={rs.listed_days})")
            # Verify T-1 green ZB: touched zt_px, closed < zt_px, ret < 0, amt >= 10
            zt_s = zt_px_half_up(float(rs.pre_close), str(rs.mkt))
            if float(rs.high) < zt_s - 1e-4:
                issues.append(f"T1_NOT_HIT_ZT({rs.high}<{zt_s})")
            if float(rs.close) >= zt_s - 1e-4 or bool(rs.is_zt):
                issues.append("T1_CLOSED_ZT")
            if float(rs.ret) >= 0.0:
                issues.append(f"T1_NOT_GREEN({rs.ret*100:.2f}%)")
            if float(rs.amt_yi) < 10.0 - 1e-4:
                issues.append(f"T1_AMT_LT10({rs.amt_yi:.2f})")
            # Verify T0 buyable open
            zt_b = zt_px_half_up(float(rb.pre_close), str(rb.mkt))
            if float(rb.open) >= zt_b - 1e-4:
                issues.append(f"T0_OPEN_ZT({rb.open}>={zt_b})")
            # Verify exit price & qfq return
            epx = float(re_.open) if int(r.exit_hhmm) == 925 else float(re_.close)
            dt_e = dt_px_half_up(float(re_.pre_close), str(re_.mkt))
            if int(r.exit_hhmm) == 1500 and float(re_.close) <= dt_e + 1e-4 and "Last" not in str(r.exit_reason):
                issues.append("UNDEFERRED_DT_CLOSE")
            calc_gr = (epx / float(re_.qfq_factor)) / (float(rb.open) / float(rb.qfq_factor)) - 1.0
            if abs(calc_gr - float(r.gross_ret)) > 1e-3:
                issues.append(f"RET_DIFF({calc_gr*100:.2f}%vs{r.gross_ret*100:.2f}%)")
        sp10, sp30, _ = abn_map.get((c6, sd), (np.nan, np.nan, np.nan))
        if np.isfinite(sp10) and sp10 <= 0.0:
            issues.append(f"A3_BREACH({sp10})")
        if np.isfinite(sp30) and sp30 <= 18.0:
            issues.append(f"A4_BREACH({sp30})")
        pit_rows.append({
            "strategy_id": r.strategy_id, "exit_mode": r.exit_mode, "code6": c6, "name": r.name, "mkt": r.mkt,
            "signal_date": sd, "buy_date": bd, "exit_date": ed, "buy_px": r.buy_px, "sell_px": r.sell_px,
            "gross_ret%": round(float(r.gross_ret) * 100, 2), "calc_gr%": round(float(calc_gr) * 100, 2) if np.isfinite(calc_gr) else np.nan,
            "sp10": sp10, "sp30": sp30, "pit_status": "PASS" if not issues else ";".join(issues),
        })
    pdf = pd.DataFrame(pit_rows)
    pdf.to_csv(W4_R3 / "_r3_w2_y4a_pit_full.csv", index=False)
    print("\n=== Y4a FULL RAW PIT + A1..A4 CHECK ===")
    print(pdf.groupby(["strategy_id", "exit_mode", "pit_status"]).size().to_string())
    bad = pdf[pdf["pit_status"] != "PASS"]
    if not bad.empty:
        print("FAILURES:\n", bad.head(15).to_string(index=False))

    # Full 120/150/200bps stress, exTop1/3/5/Stk at 120 & 150bps, 200x rand at 120 & 150bps, 26H1 vs 26H2, overlap
    cal, c3 = load_cal_hs300()
    ov = load_overlap_sets()
    print("\n=== Y4a_GZB_10_O10_60 STRICT 120/150/200bps STRESS ===")
    for exm in ("T1_C", "E1_ZT"):
        df_s = sub[(sub["strategy_id"] == "Y4a_GZB_10_O10_60") & (sub["exit_mode"] == exm)].copy()
        ks = set(zip(df_s["buy_date"], df_s["code6"]))
        if exm == "T1_C":
            print("OVERLAP ALL_5Y:", {k: f"{len(ks&v)}/{len(ks)}" for k, v in ov.items()})
            print("MKT SPLIT:", df_s["mkt"].value_counts().to_dict())
        for ns in (1, 2):
            print(f"\n  [{exm} | {ns}-slot]")
            for wn, lo, hi in [("ALL_5Y", "2021-11-01", "2026-12-11"), ("P1a", "2021-11-01", "2024-09-23"),
                               ("P1b", "2024-09-24", "2024-10-31"), ("P2_25", "2025-01-01", "2025-12-31"),
                               ("26H1", "2026-01-01", "2026-06-30"), ("26H2", "2026-07-01", "2026-12-11"),
                               ("E25_26", "2025-01-01", "2026-12-11")]:
                cw = [d for d in cal if lo <= d <= hi]
                sw = df_s[(df_s["buy_date"] >= lo) & (df_s["buy_date"] <= hi)]
                r120 = sim_portfolio_mtm(sw, cw, ns, 120.0)
                r150 = sim_portfolio_mtm(sw, cw, ns, 150.0)
                r200 = sim_portfolio_mtm(sw, cw, ns, 200.0)
                extra = ""
                if wn in ("ALL_5Y", "E25_26"):
                    pk = r120.get("picked", pd.DataFrame())
                    ra = (1 + pk["gross_ret"].to_numpy()) * 0.988 - 1 if len(pk) else np.array([])
                    od = np.argsort(-ra)
                    ex1 = sim_portfolio_mtm(pk.drop(pk.index[od[0]]), cw, ns, 120.0, False)["nav"] if len(pk) > 1 else 1.0
                    ex3 = sim_portfolio_mtm(pk.drop(pk.index[od[:3]]), cw, ns, 120.0, False)["nav"] if len(pk) > 3 else 1.0
                    ex5 = sim_portfolio_mtm(pk.drop(pk.index[od[:5]]), cw, ns, 120.0, False)["nav"] if len(pk) > 5 else 1.0
                    ex3_150 = sim_portfolio_mtm(pk.drop(pk.index[od[:3]]), cw, ns, 150.0, False)["nav"] if len(pk) > 3 else 1.0
                    rnd150 = [sim_portfolio_mtm(sw, cw, ns, 150.0, True, s)["nav"] for s in range(200)]
                    extra = f" | ex1/3/5(120)={ex1:.3f}/{ex3:.3f}/{ex5:.3f} ex3(150)={ex3_150:.3f} r150_p10={np.percentile(rnd150,10):.3f}({np.mean(np.array(rnd150)>1)*100:.0f}%)"
                print(f"    {wn:6s}: n={r120['n']:2d} wr120={r120['wr%']:4.1f}% 120/150/200={r120['nav']:.3f}/{r150['nav']:.3f}/{r200['nav']:.3f} mdd120={r120['mdd%']:6.2f}%{extra}")


if __name__ == "__main__":
    main()
