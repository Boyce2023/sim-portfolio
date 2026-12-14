#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_w2_bigcap.py — Independent Gate 5 red-team audit of w2_bigcap_anchor candidates."""
from __future__ import annotations

import json, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W4 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w4_critic")
W2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
for p in (W4, W2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _audit_core import BAD_EXP_RE, LHB_B, LHB_S, SFC_PQ, WINDOWS_5P, dt_px_half_up, load_cal_hs300, load_overlap_sets, sim_portfolio_mtm, zt_px_half_up  # noqa: E402
from _sim_exits import load_panel_dict, simulate_trade  # noqa: E402


def verify_trades_pit(tdf: pd.DataFrame) -> pd.DataFrame:
    codes = sorted(tdf["code6"].astype(str).str.zfill(6).unique().tolist())
    sfc = pd.read_parquet(
        SFC_PQ,
        columns=["date", "code6", "mkt", "board_type", "is_st", "open", "high", "low", "close", "pre_close", "adj_close", "qfq_factor", "is_zt", "is_dt"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-10-01")],
    )
    sfc_lu = {(str(r.date)[:10], str(r.code6).zfill(6)): r for r in sfc.itertuples(index=False)}
    lb = pd.read_parquet(LHB_B, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "NET", "EXPLANATION"])
    ls = pd.read_parquet(LHB_S, columns=["TRADE_DATE", "SECURITY_CODE", "OPERATEDEPT_NAME", "NET", "EXPLANATION"])
    lhb = pd.concat([lb, ls], ignore_index=True)
    lhb["d"] = lhb["TRADE_DATE"].astype(str).str[:10]
    lhb["c6"] = lhb["SECURITY_CODE"].astype(str).str[:6].str.zfill(6)
    lhb = lhb[lhb["c6"].isin(codes)].copy()
    lhb["is_1d"] = ~lhb["EXPLANATION"].astype(str).str.contains(BAD_EXP_RE, na=False)
    lhb_1d_keys = set(zip(lhb.loc[lhb["is_1d"], "d"], lhb.loc[lhb["is_1d"], "c6"]))
    lhb_3d_only = set(zip(lhb.loc[~lhb["is_1d"], "d"], lhb.loc[~lhb["is_1d"], "c6"])) - lhb_1d_keys

    rows = []
    for r in tdf.itertuples(index=False):
        c6, bd, ed, sd, ad = str(r.code6).zfill(6), str(r.buy_date)[:10], str(r.exit_date)[:10], str(r.signal_date)[:10], str(r.lhb_anchor_date)[:10]
        rb, re_ = sfc_lu.get((bd, c6)), sfc_lu.get((ed, c6))
        issues = []
        if rb is None or re_ is None:
            issues.append("MISSING_BAR")
            calc_gr = np.nan
        else:
            if bool(rb.is_st) or str(rb.board_type) == "30cm":
                issues.append("ST_OR_30CM")
            zt_p = zt_px_half_up(float(rb.pre_close), str(rb.mkt))
            if float(rb.open) >= zt_p - 1e-4:
                issues.append(f"OPEN_AT_ZT({rb.open}>={zt_p})")
            if abs(float(rb.open) - float(r.buy_px)) > 0.011:
                issues.append(f"BUY_PX_DIFF({rb.open}vs{r.buy_px})")
            ex_bar_px = float(re_.open) if int(r.exit_hhmm) == 925 else float(re_.close)
            if abs(ex_bar_px - float(r.sell_px)) > 0.011:
                issues.append(f"SELL_PX_DIFF({ex_bar_px}vs{r.sell_px})")
            dt_e = dt_px_half_up(float(re_.pre_close), str(re_.mkt))
            if int(r.exit_hhmm) == 1500 and float(re_.close) <= dt_e + 1e-4 and "Last" not in str(r.exit_reason):
                issues.append("UNDEFERRED_DT_CLOSE")
            b_adj = float(rb.open) / float(rb.qfq_factor)
            e_adj = ex_bar_px / float(re_.qfq_factor)
            calc_gr = e_adj / b_adj - 1.0
            if abs(calc_gr - float(r.gross_ret)) > 1e-4:
                issues.append(f"RET_DIFF({calc_gr:.5f}vs{r.gross_ret:.5f})")
        if not (ad <= sd < bd < ed):
            issues.append(f"DATE_ORDER({ad},{sd},{bd},{ed})")
        if (ad, c6) not in lhb_1d_keys:
            issues.append("ANCHOR_NOT_1D_LHB" + ("_3DONLY" if (ad, c6) in lhb_3d_only else ""))
        rows.append({
            "strategy_id": r.strategy_id, "code6": c6, "name": r.name, "signal_date": sd, "buy_date": bd,
            "exit_date": ed, "lhb_anchor_date": ad, "buy_px": r.buy_px, "sell_px": r.sell_px,
            "exit_reason": r.exit_reason, "gross_ret%": round(float(r.gross_ret) * 100, 3),
            "calc_gr%": round(float(calc_gr) * 100, 3) if np.isfinite(calc_gr) else np.nan,
            "net120%": round(float(r.net_ret_120) * 100, 3), "slot_1": bool(r.slot_1_picked),
            "pit_status": "PASS" if not issues else ";".join(issues),
        })
    return pd.DataFrame(rows)


def run_stress_and_overlap(tdf: pd.DataFrame, cal: list[str], c3: dict[str, float], ov_sets: dict[str, set]) -> dict:
    out = {}
    for sid in ("M5b_AbnCtrl_Expand_exS4_A14_T1", "M5b_AbnCtrl_Expand_exS4_T1", "M2_Anc3_MA20_Shrink80_Adv45_T5"):
        sub_all = tdf[tdf["strategy_id"] == sid].copy()
        s_res = {"periods": {}, "overlap": {}}
        keys_all = set(zip(sub_all["buy_date"].astype(str), sub_all["code6"].astype(str).str.zfill(6)))
        for ok, oset in ov_sets.items():
            s_res["overlap"][ok] = f"{len(keys_all & oset)}/{len(keys_all)} ({len(keys_all & oset)/max(len(keys_all),1)*100:.1f}%)"
        for wname, wlo, whi in WINDOWS_5P:
            cw = [d for d in cal if wlo <= d <= whi]
            sw = sub_all[(sub_all["buy_date"] >= wlo) & (sub_all["buy_date"] <= whi)]
            c3x = float(np.prod([1.0 + c3.get(d, 0.0) for d in cw]))
            w_rec = {"c300": round(c3x, 4)}
            for n_sl in (1, 2):
                r80 = sim_portfolio_mtm(sw, cw, n_sl, 80.0)
                r120 = sim_portfolio_mtm(sw, cw, n_sl, 120.0)
                r150 = sim_portfolio_mtm(sw, cw, n_sl, 150.0)
                r200 = sim_portfolio_mtm(sw, cw, n_sl, 200.0)
                pk = r120.get("picked", pd.DataFrame())
                ex1_120 = ex3_120 = exs_120 = ex1_150 = ex3_150 = exs_150 = 1.0
                top_stk = ""
                if len(pk) > 1:
                    r_arr = ((1.0 + pk["gross_ret"].to_numpy(float)) * 0.988 - 1.0)
                    ord_d = np.argsort(-r_arr)
                    ex1_120 = sim_portfolio_mtm(pk.drop(pk.index[ord_d[0]]), cw, n_sl, 120.0, False)["nav"]
                    ex3_120 = sim_portfolio_mtm(pk.drop(pk.index[ord_d[:min(3, len(pk))]]), cw, n_sl, 120.0, False)["nav"]
                    ex1_150 = sim_portfolio_mtm(pk.drop(pk.index[ord_d[0]]), cw, n_sl, 150.0, False)["nav"]
                    ex3_150 = sim_portfolio_mtm(pk.drop(pk.index[ord_d[:min(3, len(pk))]]), cw, n_sl, 150.0, False)["nav"]
                    stk_c = pk.groupby("code6")["gross_ret"].apply(lambda s: float(np.prod(1.0 + (1.0 + s.to_numpy()) * 0.988 - 1.0)))
                    top_stk = f"{stk_c.idxmax()}({pk.loc[pk['code6']==stk_c.idxmax(), 'name'].iloc[0]})"
                    exs_120 = sim_portfolio_mtm(pk[pk["code6"] != stk_c.idxmax()], cw, n_sl, 120.0, False)["nav"]
                    exs_150 = sim_portfolio_mtm(pk[pk["code6"] != stk_c.idxmax()], cw, n_sl, 150.0, False)["nav"]
                rnd120 = [sim_portfolio_mtm(sw, cw, n_sl, 120.0, True, seed)["nav"] for seed in range(200)] if wname in ("E25_26", "ALL_5Y", "P3_2026") else []
                rnd150 = [sim_portfolio_mtm(sw, cw, n_sl, 150.0, True, seed)["nav"] for seed in range(200)] if wname in ("E25_26", "ALL_5Y", "P3_2026") else []
                w_rec[f"s{n_sl}"] = {
                    "n": r120["n"], "wr120%": r120["wr%"], "plr120": r120["plr"], "mdd120%": r120["mdd%"],
                    "nav80": r80["nav"], "nav120": r120["nav"], "nav150": r150["nav"], "nav200": r200["nav"],
                    "ex300_120": round(r120["nav"] / max(c3x, 1e-9), 4),
                    "exTop1_120": ex1_120, "exTop3_120": ex3_120, "exTopStk_120": exs_120, "top_stk": top_stk,
                    "exTop1_150": ex1_150, "exTop3_150": ex3_150, "exTopStk_150": exs_150,
                    "rand200_120": f"p10={np.percentile(rnd120,10):.3f}/med={np.median(rnd120):.3f}/win={np.mean(np.array(rnd120)>1)*100:.0f}%" if rnd120 else "",
                    "rand200_150": f"p10={np.percentile(rnd150,10):.3f}/med={np.median(rnd150):.3f}/win={np.mean(np.array(rnd150)>1)*100:.0f}%" if rnd150 else "",
                }
            s_res["periods"][wname] = w_rec
        out[sid] = s_res
    return out


def main() -> None:
    tdf = pd.read_parquet(W2 / "bigcap_anchor_trades.parquet")
    focus = tdf[tdf["strategy_id"].isin(["M5b_AbnCtrl_Expand_exS4_A14_T1", "M5b_AbnCtrl_Expand_exS4_T1", "M2_Anc3_MA20_Shrink80_Adv45_T5"])].copy()
    pit_df = verify_trades_pit(focus)
    pit_df.to_csv(W4 / "_w2_pit_full_check.csv", index=False)
    print("=== W2 FULL PIT CHECK ===")
    print(pit_df.groupby(["strategy_id", "pit_status"]).size().to_string())
    bad = pit_df[pit_df["pit_status"] != "PASS"]
    if not bad.empty:
        print("PIT FAILURES:\n", bad.head(20).to_string(index=False))

    cal, c3 = load_cal_hs300()
    ov = load_overlap_sets()
    stress = run_stress_and_overlap(tdf, cal, c3, ov)
    (W4 / "_w2_stress_audit.json").write_text(json.dumps(stress, ensure_ascii=False, indent=2), encoding="utf-8")
    for sid, d in stress.items():
        print(f"\n=== {sid} ===")
        print("OVERLAP:", d["overlap"])
        for wn in ("ALL_5Y", "P1a_Pre924", "P1b_924", "P2_2025", "P3_2026", "P4_26H2", "E25_26"):
            r1 = d["periods"][wn]["s1"]
            r2 = d["periods"][wn]["s2"]
            print(f"  {wn:10s} S1: n={r1['n']:2d} wr120={r1['wr120%']:4.1f}% 80/120/150/200={r1['nav80']:.3f}/{r1['nav120']:.3f}/{r1['nav150']:.3f}/{r1['nav200']:.3f} ex1/3/stk(120)={r1['exTop1_120']:.3f}/{r1['exTop3_120']:.3f}/{r1['exTopStk_120']:.3f}({r1['top_stk']}) r120={r1['rand200_120']}")
            if wn in ("ALL_5Y", "P2_2025", "P3_2026", "E25_26"):
                print(f"             S2: n={r2['n']:2d} wr120={r2['wr120%']:4.1f}% 80/120/150/200={r2['nav80']:.3f}/{r2['nav120']:.3f}/{r2['nav150']:.3f}/{r2['nav200']:.3f} ex1/3/stk(120)={r2['exTop1_120']:.3f}/{r2['exTop3_120']:.3f}/{r2['exTopStk_120']:.3f} r150={r2['rand200_150']}")


if __name__ == "__main__":
    main()
