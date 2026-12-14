#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_w3_part2_a_port.py — Raw PIT + 4-index A1..A4 check on A/B/C/D, 120/150bps exTop3, L5.2 overlap, and UNMASKED vs MASKED portfolio stress."""
from __future__ import annotations

import json, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W4 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w4_critic")
W3 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt")
W2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
for p in (W4, W2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _audit_core import SFC_PQ, dt_px_half_up, load_cal_hs300, load_overlap_sets, sim_portfolio_mtm, zt_px_half_up  # noqa: E402
from _abn_pit import compute_abn_space_map  # noqa: E402


def audit_pit_and_a14(uni: pd.DataFrame) -> pd.DataFrame:
    focus_ids = ["A1_S4Pure_b35", "A2_C3_AbnCtrl_A14", "B_duli20cm_Cap2_TR8D3C", "C_duli4b_Opt_13_185_R115", "D1_M5b_exS4_A14_T1", "R_C1_DeepDip_GE13T"]
    sub = uni[uni["subacct_id"].isin(focus_ids)].copy()
    sub["code6"] = sub["code6"].astype(str).str.zfill(6)
    sub["buy_date"] = sub["buy_date"].astype(str).str[:10]
    sub["exit_date"] = sub["exit_date"].astype(str).str[:10]
    sub["sig_date"] = sub["sig_date"].astype(str).str[:10]
    codes = sorted(sub["code6"].unique().tolist())

    sfc = pd.read_parquet(
        SFC_PQ,
        columns=["date", "code6", "mkt", "board_type", "is_st", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-10-01")],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc_lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}

    # Independent 4-index A1..A4 recomputation for A1, A2, D1_M5b
    abn_sub = sub[sub["subacct_id"].isin(["A1_S4Pure_b35", "A2_C3_AbnCtrl_A14", "D1_M5b_exS4_A14_T1"])]
    abn_pairs = set(zip(abn_sub["code6"], abn_sub["sig_date"]))
    abn_map = compute_abn_space_map(sorted(abn_sub["code6"].unique().tolist()), abn_pairs)

    rows = []
    for r in sub.itertuples(index=False):
        c6, bd, ed, sd = r.code6, r.buy_date, r.exit_date, r.sig_date
        rb, re_ = sfc_lu.get((bd, c6)), sfc_lu.get((ed, c6))
        issues = []
        calc_gr = np.nan
        if rb is None or re_ is None:
            issues.append("MISSING_BAR")
        else:
            if bool(rb.is_st) or str(rb.board_type) == "30cm":
                issues.append("ST_OR_30CM")
            zt_p = zt_px_half_up(float(rb.pre_close), str(rb.mkt))
            bh, eh = int(r.buy_hhmm), int(r.exit_hhmm)
            if bh < 1450 and float(rb.open) >= zt_p - 1e-4:
                issues.append(f"OPEN_AT_ZT({rb.open}>={zt_p})")
            b_bar = float(rb.close) if bh >= 1450 else float(rb.open)
            e_bar = float(re_.open) if eh <= 930 else float(re_.close)
            dt_e = dt_px_half_up(float(re_.pre_close), str(re_.mkt))
            if eh >= 1450 and float(re_.close) <= dt_e + 1e-4 and "Pending" not in str(r.exit_reason) and "Last" not in str(r.exit_reason):
                issues.append("UNDEFERRED_DT_CLOSE")
            b_adj = b_bar / float(rb.qfq_factor)
            e_adj = e_bar / float(re_.qfq_factor)
            calc_gr = e_adj / b_adj - 1.0
            # Allow small diff for 09:35 / intraday 5m exits (e.g. zt93 or 14:55 buy_px)
            if bh in (925, 1500) and eh in (925, 1500) and abs(calc_gr - float(r.gross_ret)) > 0.002:
                issues.append(f"RET_DIFF({calc_gr*100:.2f}%vs{float(r.gross_ret)*100:.2f}%)")
        if not (sd <= bd < ed):
            issues.append(f"DATE_ORDER({sd},{bd},{ed})")
        sp10, sp30, msp = abn_map.get((c6, sd), (np.nan, np.nan, np.nan))
        if r.subacct_id in ("A2_C3_AbnCtrl_A14", "D1_M5b_exS4_A14_T1") and np.isfinite(sp30) and sp30 <= 18.0:
            issues.append(f"A4_BREACH(sp30={sp30})")
        if r.subacct_id in ("A1_S4Pure_b35", "A2_C3_AbnCtrl_A14", "D1_M5b_exS4_A14_T1") and np.isfinite(sp10) and sp10 <= 0.0:
            issues.append(f"A3_BREACH(sp10={sp10})")
        rows.append({
            "subacct_id": r.subacct_id, "code6": c6, "name": r.name, "sig_date": sd, "buy_date": bd,
            "exit_date": ed, "buy_hhmm": int(r.buy_hhmm), "exit_hhmm": int(r.exit_hhmm),
            "buy_px": r.buy_px, "sell_px": r.sell_px, "exit_reason": r.exit_reason,
            "gross_ret%": round(float(r.gross_ret) * 100, 3),
            "calc_daily_gr%": round(float(calc_gr) * 100, 3) if np.isfinite(calc_gr) else np.nan,
            "net120%": round(float(r.net_ret_120) * 100, 3),
            "sp10": sp10, "sp30": sp30, "min_sp": msp,
            "pit_status": "PASS" if not issues else ";".join(issues),
        })
    return pd.DataFrame(rows)


def audit_120_150_extop3_and_portfolios(uni: pd.DataFrame, cal: list[str], c3: dict[str, float], ov: dict[str, set]) -> None:
    cw_e = [d for d in cal if "2025-01-01" <= d <= "2026-12-11"]
    cw_h2 = [d for d in cal if "2026-07-01" <= d <= "2026-12-11"]
    print("\n=== SUBACCOUNT 120/150bps exTop1/exTop3/exTopStk + L5.2 OVERLAP ===")
    specs = [
        ("A1_S4Pure_b35", 1, "E25_26"), ("A2_C3_AbnCtrl_A14", 1, "E25_26"),
        ("A_Combo_b35_C3A14", 1, "E25_26"), ("A_Combo_b35_C3A14", 2, "E25_26"),
        ("B_duli20cm_Cap2_TR8D3C", 2, "P4_26H2"), ("B_duli20cm_Cap2_TR8D3C", 2, "E25_26"),
        ("C_duli4b_Opt_13_185_R115", 1, "E25_26"), ("D1_M5b_exS4_A14_T1", 2, "E25_26"),
        ("R_C1_DeepDip_GE13T", 2, "E25_26"),
    ]
    for sid, ns, wn in specs:
        cw = cw_h2 if wn == "P4_26H2" else cw_e
        lo, hi = (cw[0], cw[-1])
        sub = uni[(uni["subacct_id"] == sid) & (uni["buy_date"] >= lo) & (uni["buy_date"] <= hi)].copy()
        r120 = sim_portfolio_mtm(sub, cw, ns, 120.0)
        r150 = sim_portfolio_mtm(sub, cw, ns, 150.0)
        r200 = sim_portfolio_mtm(sub, cw, ns, 200.0)
        pk = r120.get("picked", pd.DataFrame())
        ex1_120 = ex3_120 = exs_120 = ex3_150 = 1.0; top_s = ""
        if len(pk) > 3:
            ra = (1.0 + pk["gross_ret"].to_numpy(float)) * 0.988 - 1.0
            od = np.argsort(-ra)
            ex1_120 = sim_portfolio_mtm(pk.drop(pk.index[od[0]]), cw, ns, 120.0, False)["nav"]
            ex3_120 = sim_portfolio_mtm(pk.drop(pk.index[od[:3]]), cw, ns, 120.0, False)["nav"]
            ex3_150 = sim_portfolio_mtm(pk.drop(pk.index[od[:3]]), cw, ns, 150.0, False)["nav"]
            sc = pk.groupby("code6")["gross_ret"].apply(lambda s: float(np.prod(1.0 + (1.0 + s.to_numpy()) * 0.988 - 1.0)))
            tc = sc.idxmax(); top_s = f"{tc}({pk.loc[pk['code6']==tc,'name'].iloc[0]})"
            exs_120 = sim_portfolio_mtm(pk[pk["code6"] != tc], cw, ns, 120.0, False)["nav"]
        ks = set(zip(sub["buy_date"].astype(str), sub["code6"].astype(str).str.zfill(6)))
        ov_str = f"S5={len(ks&ov['S5.0'])}/{len(ks)} C30={len(ks&ov['Core30'])} L52={len(ks&ov['L5.2_cand'])} L51={len(ks&ov['L5.1_exec'])}"
        print(f"  {sid:26s} {ns}s {wn:7s} | n={r120['n']:2d} wr120={r120['wr%']:5.1f}% 120/150/200={r120['nav']:.3f}/{r150['nav']:.3f}/{r200['nav']:.3f} mdd120={r120['mdd%']:6.2f}% | ex1/3/stk(120)={ex1_120:.3f}/{ex3_120:.3f}/{exs_120:.3f} ex3(150)={ex3_150:.3f} top={top_s} | {ov_str}")

    # Honest UNMASKED vs MASKED Portfolio Comparison (E25_26, 2025, 2026H1, 2026H2)
    print("\n=== PORTFOLIO STRESS: MASKED (B>=26H2) vs UNMASKED (B>=2025) vs PURE 26H2 ===")
    def leg_dr(sid: str, ns: int, fee: float, lo: str, cw: list[str]) -> np.ndarray:
        sub = uni[(uni["subacct_id"] == sid) & (uni["buy_date"] >= lo) & (uni["buy_date"] <= cw[-1])].copy()
        res = sim_portfolio_mtm(sub, cw, ns, fee)
        pk = res.get("picked", pd.DataFrame())
        d2i = {d: i for i, d in enumerate(cw)}
        dr = np.zeros(len(cw))
        w, f = 1.0 / ns, fee / 10000.0
        for row in pk.itertuples(index=False):
            r_adj = (1.0 + float(row.gross_ret)) * (1.0 - f) - 1.0
            segs = json.loads(row.mtm_pairs_json)
            pr = float(np.prod([float(m) for _, m in segs]))
            sc = (1.0 + r_adj) / max(pr, 1e-12)
            for idx_s, (ds, m) in enumerate(segs):
                i_d = d2i.get(str(ds)[:10])
                if i_d is not None:
                    dr[i_d] += w * (float(m) * (sc if idx_s == len(segs) - 1 else 1.0) - 1.0)
        return dr

    ports = {
        "Port2_Core4_MASKED(B>=26H2)": [("A_Combo_b35_C3A14", 1, 0.35, "2025-01-01"), ("B_duli20cm_Cap2_TR8D3C", 2, 0.25, "2026-07-01"), ("C_duli4b_Opt_13_185_R115", 1, 0.20, "2025-01-01"), ("D1_M5b_exS4_A14_T1", 2, 0.20, "2025-01-01")],
        "Port2_Core4_UNMASKED(B>=25)": [("A_Combo_b35_C3A14", 1, 0.35, "2025-01-01"), ("B_duli20cm_Cap2_TR8D3C", 2, 0.25, "2025-01-01"), ("C_duli4b_Opt_13_185_R115", 1, 0.20, "2025-01-01"), ("D1_M5b_exS4_A14_T1", 2, 0.20, "2025-01-01")],
        "Port2_Safe_A2s_UNMASKED":     [("A_Combo_b35_C3A14", 2, 0.40, "2025-01-01"), ("B_duli20cm_Cap2_TR8D3C", 2, 0.20, "2025-01-01"), ("C_duli4b_Opt_13_185_R115", 1, 0.20, "2025-01-01"), ("D1_M5b_exS4_A14_T1", 2, 0.20, "2025-01-01")],
        "Port4_Full5_UNMASKED(B>=25)": [("A_Combo_b35_C3A14", 1, 0.30, "2025-01-01"), ("B_duli20cm_Cap2_TR8D3C", 2, 0.20, "2025-01-01"), ("C_duli4b_Opt_13_185_R115", 1, 0.15, "2025-01-01"), ("D1_M5b_exS4_A14_T1", 2, 0.20, "2025-01-01"), ("R_C1_DeepDip_GE13T", 2, 0.15, "2025-01-01")],
    }
    i25 = np.array([d < "2026-01-01" for d in cw_e])
    i26h1 = np.array(["2026-01-01" <= d <= "2026-06-30" for d in cw_e])
    i26h2 = np.array([d >= "2026-07-01" for d in cw_e])
    for pn, legs in ports.items():
        dr120 = sum(w * leg_dr(s, ns, 120.0, af, cw_e) for s, ns, w, af in legs)
        dr150 = sum(w * leg_dr(s, ns, 150.0, af, cw_e) for s, ns, w, af in legs)
        eq120 = np.cumprod(1.0 + dr120); pk120 = np.maximum.accumulate(np.concatenate([[1.0], eq120]))[1:]
        mdd120 = float(np.min(eq120 / pk120 - 1.0) * 100.0)
        n25 = float(np.prod(1.0 + dr120[i25])); nh1 = float(np.prod(1.0 + dr120[i26h1])); nh2 = float(np.prod(1.0 + dr120[i26h2]))
        print(f"  {pn:30s} | E25_26 120/150={eq120[-1]:.3f}/{np.prod(1+dr150):.3f} MDD120={mdd120:6.2f}% | 2025={n25:.3f} 26H1={nh1:.3f} 26H2={nh2:.3f}")


def main() -> None:
    uni = pd.read_parquet(W3 / "subacct_unified_ledger.parquet")
    pit = audit_pit_and_a14(uni)
    pit.to_csv(W4 / "_w3_pit_full_check.csv", index=False)
    print("=== W3 FULL PIT + 4-INDEX A1..A4 CHECK ===")
    print(pit.groupby(["subacct_id", "pit_status"]).size().to_string())
    bad = pit[pit["pit_status"] != "PASS"]
    if not bad.empty:
        print("\nPIT / A1..A4 DISCREPANCIES:")
        print(bad[["subacct_id", "code6", "name", "sig_date", "buy_date", "exit_date", "buy_hhmm", "exit_hhmm", "gross_ret%", "calc_daily_gr%", "sp10", "sp30", "pit_status"]].to_string(index=False))
    cal, c3 = load_cal_hs300()
    ov = load_overlap_sets()
    audit_120_150_extop3_and_portfolios(uni, cal, c3, ov)


if __name__ == "__main__":
    main()
