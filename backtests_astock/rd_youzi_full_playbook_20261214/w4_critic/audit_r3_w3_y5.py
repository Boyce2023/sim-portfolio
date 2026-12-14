#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_r3_w3_y5.py — Independent Gate 5 red-team audit of Round 3 Worker 3 (Y5_Sh10_Pr20 & Y6)."""
from __future__ import annotations

import json, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W4_R2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w4_critic")
W2_R2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
W3_R3 = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w3_c4_refine_and_zhongjun")
W2_R3 = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w2_ditian_and_zhaban")
W4_R3 = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214/w4_critic")
for p in (W4_R2, W2_R2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _audit_core import SFC_PQ, dt_px_half_up, load_cal_hs300, load_overlap_sets, sim_portfolio_mtm, zt_px_half_up  # noqa: E402
from _abn_pit import compute_abn_space_map  # noqa: E402


def main() -> None:
    tr = pd.read_parquet(W3_R3 / "y5_y6_trades.parquet")
    print("W3_R3 trades:", tr.groupby("family").size().to_string())

    # 1. Verify amt_vs_ma5 causality in _cache_y5_panel.parquet
    y5p = pd.read_parquet(W3_R3 / "_cache_y5_panel.parquet")
    sample_c = sorted(y5p["code6"].astype(str).str.zfill(6).unique().tolist())[:30]
    sfc_c = pd.read_parquet(SFC_PQ, columns=["date", "code6", "amt_yi"], filters=[("code6", "in", sample_c), ("date", ">=", "2021-08-01")]).sort_values(["code6", "date"])
    sfc_c["amt_ma5"] = sfc_c.groupby("code6")["amt_yi"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    sfc_c["t1_ratio_chk"] = sfc_c.groupby("code6").apply(lambda g: (g["amt_yi"] / g["amt_ma5"]).shift(1), include_groups=False).reset_index(level=0, drop=True)
    sfc_c["t0_ratio_chk"] = sfc_c["amt_yi"] / sfc_c["amt_ma5"]
    chk = y5p[y5p["code6"].isin(sample_c)].merge(sfc_c[["date", "code6", "t1_ratio_chk", "t0_ratio_chk"]], on=["date", "code6"], how="inner")
    d_t1 = (chk["amt_vs_ma5"] - chk["t1_ratio_chk"]).abs().median()
    d_t0 = (chk["amt_vs_ma5"] - chk["t0_ratio_chk"]).abs().median()
    print(f"=== Y5 amt_vs_ma5 CAUSALITY CHECK (n={len(chk)}): median_diff_T1={d_t1:.6f}, median_diff_T0={d_t0:.6f} ===")

    # 2. Full raw PIT + 4-index A1..A4 audit on Y5_Sh10_Pr20_Op05_55_2s
    y5w = tr[tr["family"].astype(str).str.startswith("Y5")].copy()
    y5w["code6"] = y5w["code6"].astype(str).str.zfill(6)
    y5w["buy_date"] = y5w["buy_date"].astype(str).str[:10]
    y5w["exit_date"] = y5w["exit_date"].astype(str).str[:10]
    y5w["signal_date"] = y5w["signal_date"].astype(str).str[:10]
    codes = sorted(y5w["code6"].unique().tolist())

    sfc = pd.read_parquet(
        SFC_PQ,
        columns=["date", "code6", "mkt", "board_type", "is_st", "listed_days", "open", "close", "pre_close", "ret", "amt_yi", "qfq_factor"],
        filters=[("code6", "in", codes), ("date", ">=", "2021-10-01")],
    )
    sfc["date"] = sfc["date"].astype(str).str[:10]
    lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}
    abn_map = compute_abn_space_map(codes, set(zip(y5w["code6"], y5w["signal_date"])))
    errs = []
    for r in y5w.itertuples(index=False):
        rs, rb, re_ = lu.get((r.signal_date, r.code6)), lu.get((r.buy_date, r.code6)), lu.get((r.exit_date, r.code6))
        if not rs or not rb or not re_:
            errs.append((r.code6, r.buy_date, "MISS")); continue
        zt_b = zt_px_half_up(float(rb.pre_close), str(rb.mkt))
        if float(rb.open) >= zt_b - 1e-4: errs.append((r.code6, r.buy_date, "OPEN_ZT"))
        if bool(rb.is_st) or str(rb.board_type) == "30cm" or float(rb.listed_days or 0) <= 5: errs.append((r.code6, r.buy_date, "ST_30CM_IPO"))
        epx = float(re_.open) if int(r.exit_hhmm) == 925 else float(re_.close)
        cgr = (epx / float(re_.qfq_factor)) / (float(rb.open) / float(rb.qfq_factor)) - 1.0
        if abs(cgr - float(r.gross_ret)) > 1e-3: errs.append((r.code6, r.buy_date, f"RET_DIFF({cgr:.4f}vs{r.gross_ret:.4f})"))
        sp10, sp30, _ = abn_map.get((r.code6, r.signal_date), (100.0, 200.0, 100.0))
        if sp10 <= 0.0 or sp30 <= 18.0: errs.append((r.code6, r.buy_date, f"A14_BREACH({sp10},{sp30})"))
    print(f"=== Y5_Sh10_Pr20_Op05_55_2s FULL RAW PIT + A1..A4 CHECK (n={len(y5w)}): errors={len(errs)} ===", errs[:8])

    # 3. Independent 120/150/200bps stress, exTop1/3/5/Stk, 200x rand, 26H1 vs 26H2, and overlap vs Y4a_GZB & ALL active!
    cal, c3 = load_cal_hs300()
    ov = load_overlap_sets()
    y4_tr = pd.read_parquet(W2_R3 / "y3_y4_trades.parquet")
    y4_gzb = y4_tr[(y4_tr["strategy_id"] == "Y4a_GZB_10_O10_60") & (y4_tr["exit_mode"] == "T1_C")]
    ov["Y4a_GZB"] = set(zip(y4_gzb["buy_date"].astype(str).str[:10], y4_gzb["code6"].astype(str).str.zfill(6)))

    ks = set(zip(y5w["buy_date"], y5w["code6"]))
    print("Y5 OVERLAP ALL_5Y:", {k: f"{len(ks&v)}/{len(ks)} ({len(ks&v)/max(len(ks),1)*100:.1f}%)" for k, v in ov.items()})

    for wn, lo, hi in [("ALL_5Y", "2021-11-01", "2026-12-11"), ("P1a", "2021-11-01", "2024-09-23"),
                       ("P1b", "2024-09-24", "2024-10-31"), ("P2_25", "2025-01-01", "2025-12-31"),
                       ("26H1", "2026-01-01", "2026-06-30"), ("26H2", "2026-07-01", "2026-12-11"),
                       ("E25_26", "2025-01-01", "2026-12-11")]:
        cw = [d for d in cal if lo <= d <= hi]
        sw = y5w[(y5w["buy_date"] >= lo) & (y5w["buy_date"] <= hi)].copy()
        sw["score"] = sw["t1_amt_yi"].fillna(0.0) if "t1_amt_yi" in sw.columns else 0.0
        r120 = sim_portfolio_mtm(sw, cw, 2, 120.0)
        r150 = sim_portfolio_mtm(sw, cw, 2, 150.0)
        r200 = sim_portfolio_mtm(sw, cw, 2, 200.0)
        extra = ""
        if wn in ("ALL_5Y", "E25_26"):
            pk = r120.get("picked", pd.DataFrame())
            ra = (1 + pk["gross_ret"].to_numpy()) * 0.988 - 1 if len(pk) else np.array([])
            od = np.argsort(-ra)
            ex1 = sim_portfolio_mtm(pk.drop(pk.index[od[0]]), cw, 2, 120.0, False)["nav"] if len(pk) > 1 else 1.0
            ex3 = sim_portfolio_mtm(pk.drop(pk.index[od[:3]]), cw, 2, 120.0, False)["nav"] if len(pk) > 3 else 1.0
            ex5 = sim_portfolio_mtm(pk.drop(pk.index[od[:5]]), cw, 2, 120.0, False)["nav"] if len(pk) > 5 else 1.0
            ex3_150 = sim_portfolio_mtm(pk.drop(pk.index[od[:3]]), cw, 2, 150.0, False)["nav"] if len(pk) > 3 else 1.0
            rnd150 = [sim_portfolio_mtm(sw, cw, 2, 150.0, True, s)["nav"] for s in range(200)]
            extra = f" | ex1/3/5(120)={ex1:.3f}/{ex3:.3f}/{ex5:.3f} ex3(150)={ex3_150:.3f} r150_p10={np.percentile(rnd150,10):.3f}({np.mean(np.array(rnd150)>1)*100:.0f}%)"
        print(f"  {wn:6s} 2s: n={r120['n']:3d} wr120={r120['wr%']:4.1f}% 120/150/200={r120['nav']:.3f}/{r150['nav']:.3f}/{r200['nav']:.3f} mdd120={r120['mdd%']:6.2f}%{extra}")


if __name__ == "__main__":
    main()
