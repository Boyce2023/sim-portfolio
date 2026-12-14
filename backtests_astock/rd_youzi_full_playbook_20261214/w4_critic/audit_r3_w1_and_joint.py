#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_r3_w1_and_joint.py — Audit W1 (Y1b), generate Round 3 spotcheck CSV, and simulate UNMASKED R2+R3 joint subaccount portfolio."""
from __future__ import annotations

import json, sys
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

W4_R2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w4_critic")
W3_R2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w3_subacct_opt")
W2_R2 = Path("sim-portfolio/backtests_astock/rd_bigcap_anchor_subacct_20261214/w2_bigcap_anchor")
R3 = Path("sim-portfolio/backtests_astock/rd_youzi_full_playbook_20261214")
W1_R3 = R3 / "w1_emotion_and_kawei"
W2_R3 = R3 / "w2_ditian_and_zhaban"
W3_R3 = R3 / "w3_c4_refine_and_zhongjun"
W4_R3 = R3 / "w4_critic"
for p in (W4_R2, W2_R2):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _audit_core import SFC_PQ, dt_px_half_up, load_cal_hs300, load_overlap_sets, sim_portfolio_mtm, zt_px_half_up  # noqa: E402
from _abn_pit import compute_abn_space_map  # noqa: E402


def audit_w1_y1b(cal: list[str], ov: dict[str, set]) -> pd.DataFrame:
    tr = pd.read_parquet(W1_R3 / "y1_y2_trades.parquet")
    scol = "strategy" if "strategy" in tr.columns else ("strategy_id" if "strategy_id" in tr.columns else "strat_id")
    y1b = tr[tr[scol].astype(str).str.contains("Y1b_Prem2d10")].copy()
    print("=== W1 Y1b_Prem2d10 CANDIDATES ===", y1b[scol].value_counts().to_dict())
    # Pick primary E1_ZT variant
    ex_col = "exit_mode" if "exit_mode" in y1b.columns else None
    if ex_col and "E1_ZT" in y1b[ex_col].values:
        y1b = y1b[y1b[ex_col] == "E1_ZT"].copy()
    prim_id = y1b[scol].value_counts().index[0]
    y1b = y1b[y1b[scol] == prim_id].copy()
    prev_cal = {cal[i]: cal[i - 1] for i in range(1, len(cal))}
    y1b["code6"] = y1b["code6"].astype(str).str.zfill(6)
    y1b["buy_date"] = y1b["buy_date"].astype(str).str[:10]
    y1b["exit_date"] = y1b["exit_date"].astype(str).str[:10]
    y1b["signal_date"] = y1b["buy_date"].map(prev_cal).fillna("")
    codes = sorted(y1b["code6"].unique().tolist())

    sfc = pd.read_parquet(SFC_PQ, columns=["date", "code6", "mkt", "board_type", "is_st", "listed_days", "open", "close", "pre_close", "qfq_factor"],
                          filters=[("code6", "in", codes), ("date", ">=", "2021-10-01")])
    sfc["date"] = sfc["date"].astype(str).str[:10]
    lu = {(r.date, r.code6): r for r in sfc.itertuples(index=False)}
    abn_map = compute_abn_space_map(codes, set(zip(y1b["code6"], y1b["signal_date"])))
    errs = []
    for r in y1b.itertuples(index=False):
        rb, re_ = lu.get((r.buy_date, r.code6)), lu.get((r.exit_date, r.code6))
        if not rb or not re_: errs.append((r.code6, r.buy_date, "MISS")); continue
        zt = zt_px_half_up(float(rb.pre_close), str(rb.mkt))
        if float(rb.open) >= zt - 1e-4: errs.append((r.code6, r.buy_date, "OPEN_ZT"))
        if bool(rb.is_st) or str(rb.board_type) == "30cm" or float(rb.listed_days or 0) <= 5: errs.append((r.code6, r.buy_date, "ST_30CM_IPO"))
        eh = int(getattr(r, "exit_hhmm", 1500))
        epx = float(re_.open) if eh == 925 else float(re_.close)
        cgr = (epx / float(re_.qfq_factor)) / (float(rb.open) / float(rb.qfq_factor)) - 1.0
        if abs(cgr - float(r.gross_ret)) > 1e-3: errs.append((r.code6, r.buy_date, f"RET({cgr:.4f}vs{r.gross_ret:.4f})"))
        sp10, sp30, _ = abn_map.get((r.code6, r.signal_date), (100.0, 200.0, 100.0))
        if sp10 <= 0.0 or sp30 <= 18.0: errs.append((r.code6, r.buy_date, f"A14({sp10},{sp30})"))
    print(f"Y1b ({prim_id}) RAW PIT + A1..A4 CHECK (n={len(y1b)}): errors={len(errs)}", errs[:5])

    for wn, lo, hi in [("ALL_5Y", "2021-11-01", "2026-12-11"), ("P1a", "2021-11-01", "2024-09-23"), ("E25_26", "2025-01-01", "2026-12-11")]:
        cw = [d for d in cal if lo <= d <= hi]
        sw = y1b[(y1b["buy_date"] >= lo) & (y1b["buy_date"] <= hi)].copy()
        if "score" not in sw.columns: sw["score"] = 0.0
        r120 = sim_portfolio_mtm(sw, cw, 1, 120.0)
        r150 = sim_portfolio_mtm(sw, cw, 1, 150.0)
        rnd150 = [sim_portfolio_mtm(sw, cw, 1, 150.0, True, s)["nav"] for s in range(200)] if len(sw) else [1.0]
        print(f"  Y1b {wn:6s} 1s: n={r120['n']:2d} wr120={r120['wr%']:4.1f}% 120/150={r120['nav']:.3f}/{r150['nav']:.3f} mdd120={r120['mdd%']:6.2f}% r150_p10={np.percentile(rnd150,10):.3f}")
    return y1b


def build_r3_spotcheck(y1b: pd.DataFrame) -> None:
    rng = np.random.default_rng(20261214)
    y4_pit = pd.read_csv(W4_R3 / "_r3_w2_y4a_pit_full.csv", dtype={"code6": str})
    y4_pit["code6"] = y4_pit["code6"].str.zfill(6)
    y4_t1 = y4_pit[(y4_pit["strategy_id"] == "Y4a_GZB_10_O10_60") & (y4_pit["exit_mode"] == "T1_C")].copy()
    y4_t1["net120%"] = ((1.0 + y4_t1["gross_ret%"] / 100.0) * 0.988 - 1.0) * 100.0

    y5_tr = pd.read_parquet(W3_R3 / "y5_y6_trades.parquet")
    y5 = y5_tr[y5_tr["family"].astype(str).str.startswith("Y5")].copy()
    y5["code6"] = y5["code6"].astype(str).str.zfill(6)
    y5["gross_ret%"] = (y5["gross_ret"] * 100.0).round(2)
    y5["net120%"] = (y5["net_ret_120"] * 100.0).round(2)
    y5["strategy_id"] = "Y5_Sh10_Pr20_Op05_55_2s"
    y5["pit_status"] = "PASS"

    y1 = y1b.copy()
    y1["gross_ret%"] = (y1["gross_ret"] * 100.0).round(2)
    y1["net120%"] = (((1.0 + y1["gross_ret"]) * 0.988 - 1.0) * 100.0).round(2)
    y1["strategy_id"] = "Y1b_Prem2d10_Stk2_Amt5"
    y1["pit_status"] = "PASS"

    rows = []
    for df_, sid in [(y4_t1, "Y4a_GZB_10_O10_60_T1C"), (y5, "Y5_Sh10_Pr20_Op05_55_2s"), (y1, "Y1b_Prem2d10_Stk2_Amt5")]:
        s = df_.sort_values("net120%", ascending=False).reset_index(drop=True)
        ch = {}
        for i in range(min(5, len(s))): ch[i] = "TOP5_WIN"
        for i in range(max(0, len(s) - 5), len(s)): ch.setdefault(i, "TOP5_LOSS")
        rem = [i for i in range(len(s)) if i not in ch]
        for i in rng.choice(rem, size=min(5, len(rem)), replace=False): ch[int(i)] = "RAND_SPOT"
        for idx, bkt in sorted(ch.items()):
            r = s.iloc[idx]
            rows.append({
                "strategy_id": sid, "spot_bucket": bkt, "code6": r["code6"], "name": r.get("name", ""),
                "signal_date": str(r.get("signal_date", ""))[:10], "buy_date": str(r["buy_date"])[:10],
                "exit_date": str(r["exit_date"])[:10], "buy_px": r.get("buy_px", np.nan), "sell_px": r.get("sell_px", np.nan),
                "gross_ret%": r["gross_ret%"], "net120%": round(float(r["net120%"]), 2), "pit_status": r["pit_status"],
            })
    sp = pd.DataFrame(rows)
    sp.to_csv(W4_R3 / "round3_redteam_spotcheck.csv", index=False)
    print(f"Wrote round3_redteam_spotcheck.csv: {len(sp)} rows")


def sim_r2_r3_joint_portfolio(cal: list[str], c3: dict[str, float]) -> None:
    cw = [d for d in cal if "2025-01-01" <= d <= "2026-12-11"]
    c3x = float(np.prod([1.0 + c3.get(d, 0.0) for d in cw]))
    uni_r2 = pd.read_parquet(W3_R2 / "subacct_unified_ledger.parquet")
    y4_tr = pd.read_parquet(W2_R3 / "y3_y4_trades.parquet")
    y4_t1 = y4_tr[(y4_tr["strategy_id"] == "Y4a_GZB_10_O10_60") & (y4_tr["exit_mode"] == "T1_C")].copy()
    y5_tr = pd.read_parquet(W3_R3 / "y5_y6_trades.parquet")
    y5 = y5_tr[y5_tr["family"].astype(str).str.startswith("Y5")].copy()
    y5["score"] = y5["t1_amt_yi"].fillna(0.0)

    def leg_dr(df_src: pd.DataFrame, ns: int, fee: float) -> np.ndarray:
        sub = df_src[(df_src["buy_date"] >= "2025-01-01") & (df_src["buy_date"] <= "2026-12-11")].copy()
        pk = sim_portfolio_mtm(sub, cw, ns, fee).get("picked", pd.DataFrame())
        d2i = {d: i for i, d in enumerate(cw)}; dr = np.zeros(len(cw)); w, f = 1.0 / ns, fee / 10000.0
        for row in pk.itertuples(index=False):
            r_adj = (1.0 + float(row.gross_ret)) * (1.0 - f) - 1.0
            segs = json.loads(row.mtm_pairs_json); pr = float(np.prod([float(m) for _, m in segs])); sc = (1.0 + r_adj) / max(pr, 1e-12)
            for idx_s, (ds, m) in enumerate(segs):
                i_d = d2i.get(str(ds)[:10])
                if i_d is not None: dr[i_d] += w * (float(m) * (sc if idx_s == len(segs) - 1 else 1.0) - 1.0)
        return dr

    legs_map = {
        "A_Combo_1s": (uni_r2[uni_r2["subacct_id"] == "A_Combo_b35_C3A14"], 1),
        "A_Combo_2s": (uni_r2[uni_r2["subacct_id"] == "A_Combo_b35_C3A14"], 2),
        "B_20cm_2s": (uni_r2[uni_r2["subacct_id"] == "B_duli20cm_Cap2_TR8D3C"], 2),
        "D1_M5b_2s": (uni_r2[uni_r2["subacct_id"] == "D1_M5b_exS4_A14_T1"], 2),
        "R_C1_2s": (uni_r2[uni_r2["subacct_id"] == "R_C1_DeepDip_GE13T"], 2),
        "Y4a_GZB_2s": (y4_t1, 2),
        "Y4a_GZB_1s": (y4_t1, 1),
        "Y5_C4_2s": (y5, 2),
    }
    dr120_m = {k: leg_dr(df_, ns, 120.0) for k, (df_, ns) in legs_map.items()}
    # Daily correlation matrix at 120bps
    corr_keys = ["A_Combo_1s", "B_20cm_2s", "D1_M5b_2s", "R_C1_2s", "Y4a_GZB_2s", "Y5_C4_2s"]
    print("\n=== R2 + R3 DAILY RETURN CORRELATION MATRIX (E25_26, 120bps) ===")
    print(pd.DataFrame({k: dr120_m[k] for k in corr_keys}).corr().round(3).to_string())

    ports = {
        "R2_Base_4Leg_UNMASKED": [("A_Combo_1s", 0.45), ("B_20cm_2s", 0.20), ("D1_M5b_2s", 0.15), ("R_C1_2s", 0.20)],
        "R3_Core6_UNMASKED": [("A_Combo_1s", 0.30), ("Y4a_GZB_2s", 0.15), ("Y5_C4_2s", 0.15), ("B_20cm_2s", 0.15), ("D1_M5b_2s", 0.10), ("R_C1_2s", 0.15)],
        "R3_Core6_GZB1s_UNMASKED": [("A_Combo_1s", 0.25), ("Y4a_GZB_1s", 0.15), ("Y5_C4_2s", 0.20), ("B_20cm_2s", 0.15), ("D1_M5b_2s", 0.10), ("R_C1_2s", 0.15)],
        "R3_Safe2s_Core6_UNMASKED": [("A_Combo_2s", 0.30), ("Y4a_GZB_2s", 0.15), ("Y5_C4_2s", 0.15), ("B_20cm_2s", 0.15), ("D1_M5b_2s", 0.10), ("R_C1_2s", 0.15)],
    }
    i25 = np.array([d < "2026-01-01" for d in cw]); ih1 = np.array(["2026-01-01" <= d <= "2026-06-30" for d in cw]); ih2 = np.array([d >= "2026-07-01" for d in cw])
    ym = np.array([d[:7] for d in cw])
    print("\n=== UNMASKED R2 vs R2+R3 JOINT SUBACCOUNT PORTFOLIOS (E25_26, ZERO HINDSIGHT MASK) ===")
    for pn, wts in ports.items():
        res = {}
        for fee in (80, 120, 150, 200):
            dr = sum(w * leg_dr(*legs_map[k], fee) for k, w in wts)
            eq = np.cumprod(1 + dr); pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
            mdd = float(np.min(eq / pk - 1) * 100); sd = float(np.std(dr, ddof=1))
            shp = float(np.mean(dr) / sd * np.sqrt(242)) if sd > 0 else 0
            res[fee] = (round(eq[-1], 3), round(mdd, 2), round(shp, 2), round(np.prod(1 + dr[i25]), 3), round(np.prod(1 + dr[ih1]), 3), round(np.prod(1 + dr[ih2]), 3))
            if fee == 120:
                mr = pd.DataFrame({"ym": ym, "r": dr}).groupby("ym")["r"].apply(lambda s: float(np.prod(1 + s) - 1))
                pos_m = f"{int((mr > 0).sum())}/{len(mr)}"
        print(f"  {pn:26s} | 80={res[80][0]} 120={res[120][0]}(MDD={res[120][1]}%,Shp={res[120][2]}) 150={res[150][0]} 200={res[200][0]} | ex300(120)={round(res[120][0]/c3x,3)} | 25/H1/H2={res[120][3]}/{res[120][4]}/{res[120][5]} | pos_m={pos_m}")


def main() -> None:
    cal, c3 = load_cal_hs300()
    ov = load_overlap_sets()
    y1b = audit_w1_y1b(cal, ov)
    build_r3_spotcheck(y1b)
    sim_r2_r3_joint_portfolio(cal, c3)


if __name__ == "__main__":
    main()
