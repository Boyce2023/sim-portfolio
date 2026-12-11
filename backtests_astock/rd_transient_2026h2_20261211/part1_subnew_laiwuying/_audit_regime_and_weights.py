#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_audit_regime_and_weights.py — Ranking weight plateau, L4 plateau & H1 vs H2 regime shift."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _lwy_helper as lh  # noqa: E402
import _transient_eval_lib as te  # noqa: E402

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")


def main() -> None:
    fills_all, _, m_lwy, stk, cal, hs300_map = lh.load_lwy_pkg_with_extra()
    # 1) Weight sensitivity on C0_AllQueue for 2026H2 E1 + X2/X3
    p5 = pd.read_parquet(SIM / "data/wave2_laiwuying_5m_pit.parquet", columns=["c6", "date", "hhmm_int", "open", "high", "low", "close", "volume", "amount"], filters=[("date", ">=", "2026-07-01")])
    p5["c6"] = p5["c6"].astype(str).str.zfill(6)
    p5["date"] = p5["date"].astype(str).str[:10]
    p5 = p5.sort_values(["c6", "date", "hhmm_int"], kind="mergesort")
    bars_h2 = {(str(c), str(d)): g[["hhmm_int", "open", "high", "low", "close", "volume", "amount"]].to_numpy(np.float64) for (c, d), g in p5.groupby(["c6", "date"], sort=False) if len(g) == 48}

    mh2 = m_lwy[(m_lwy["date"] >= "2026-07-01") & m_lwy["C0_AllQueue"]].copy().reset_index(drop=True)
    r_ret = mh2["t1_ret_20d"].groupby(mh2["date"]).rank(pct=True).fillna(0.0)
    r_ar = mh2["t1_amt_ratio_20d"].groupby(mh2["date"]).rank(pct=True).fillna(0.0)
    r_amt = mh2["t1_amt_yi"].groupby(mh2["date"]).rank(pct=True).fillna(0.0)

    w_rows = []
    for w_tag, sc_s in [
        ("W_0.5ret_0.5ar_BASE", 0.5 * r_ret + 0.5 * r_ar),
        ("W_0.7ret_0.3ar", 0.7 * r_ret + 0.3 * r_ar),
        ("W_0.3ret_0.7ar", 0.3 * r_ret + 0.7 * r_ar),
        ("W_0.4ret_0.4ar_0.2amt", 0.4 * r_ret + 0.4 * r_ar + 0.2 * r_amt),
        ("W_ret95_then_ar_Top3", r_ar.where(mh2["t1_ret20_pct_rk"] >= 0.96, -1.0)),
    ]:
        mh2["sc_val"] = sc_s
        rk = mh2["sc_val"].groupby(mh2["date"]).rank(ascending=False, method="first")
        for topk, xm in [(3, "X2_T1_1030"), (3, "X3_T1Close"), (2, "X3_T1Close")]:
            pool = mh2[rk <= topk]
            c_rows = []
            for r in pool.itertuples(index=False):
                c6, bd, mkt = str(r.c6), str(r.date), str(r.mkt)
                arr, sc_c = bars_h2.get((c6, bd)), stk.get(c6)
                if arr is None or sc_c is None:
                    continue
                pc, op0 = float(r.pre_close), float(r.open)
                if not (-0.035 <= op0 / pc - 1.0 <= 0.01):
                    continue
                hh, op, cl, vol, amt = arr[:, 0], arr[:, 1], arr[:, 4], arr[:, 5], arr[:, 6]
                vwap = np.where(np.cumsum(vol) > 0, np.cumsum(amt) / np.maximum(np.cumsum(vol), 1e-12), cl)
                zt_cut = lh.ws.calc_zt_px(pc, mkt) - 0.005
                cap = 0.15 if mkt == "20cm" else 0.08
                for t in range(47):
                    ht = int(hh[t])
                    if vol[t] <= 0 or ht < 935 or ht > 1015:
                        continue
                    rt = cl[t] / pc - 1.0
                    if rt > 0.0 and cl[t] > vwap[t] and cl[t] > op[t] and rt <= cap:
                        if cl[t] >= zt_cut or op[t + 1] <= 0 or vol[t + 1] <= 0 or op[t + 1] >= zt_cut:
                            break
                        ex_d = lh.we.sim_6_exits(sc_c, c6, bd, float(op[t + 1]), bars_h2)
                        if ex_d and xm in ex_d:
                            ex = ex_d[xm]
                            gross = (1.0 + ex["net_ret_080"]) / (1.0 - 0.0080) - 1.0
                            c_rows.append({"buy_date": bd, "buy_hhmm": int(hh[t + 1]), "exit_date": ex["exit_date"], "exit_hhmm": ex["exit_hhmm"], "code6": c6, "fill_px": float(op[t + 1]), "gross_ret": gross, "tie_amt": float(r.t1_amt_yi), "tie_score": float(r.sc_val)})
                        break
            ev = te.eval_transient_fast_h2(pd.DataFrame(c_rows), cal, hs300_map, stk, is_ret_map=True)
            w_rows.append({"w_tag": w_tag, "topk": topk, "exit": xm, "n": ev["h2"]["s1_n"], "h2_80x": ev["h2"]["s1_nav80x"], "h2_120x": ev["h2"]["s1_nav120x"], "st1": ev["h2"]["stripTop1_tr_80x"], "s09_80x": ev["s09"]["s1_nav80x"], "s10_80x": ev["s10"]["s1_nav80x"], "r1m_avg": ev["r1m"]["s1_avg80%"]})
    print("=== RANKING WEIGHT PLATEAU (2026H2) ===")
    print(pd.DataFrame(w_rows).to_string(index=False))

    # 2) Regime attribution: C5b_Strict_Top3 + E1 + X2_T1_1030 in 2026H1 vs 2026H2 (by months & features)
    sub_f = fills_all[(fills_all["C5b_Strict_Top3"]) & (fills_all["node_rule"] == "E1_DipOpen_TurnRedVWAP") & (fills_all["exit_rule"] == "X2_T1_1030") & (fills_all["buy_date"] >= "2026-01-01")].copy()
    sub_f = sub_f.merge(m_lwy[["c6", "date", "t1_adv_pct", "t1_mkt_amt_ratio_20d", "t1_ret_20d", "t1_amt_ratio_20d", "t1_is_zt", "open_ret", "ret"]], left_on=["code6", "buy_date"], right_on=["c6", "date"], how="left", suffixes=("", "_m"))
    sub_f["half"] = np.where(sub_f["buy_date"] < "2026-07-01", "2026H1", "2026H2")
    print("\n=== REGIME SHIFT ATTRIBUTION: C5b_Top3 + E1 + X2 (2026H1 vs 2026H2 ALL FILLS) ===")
    for h_lbl, g in sub_f.groupby("half"):
        print(h_lbl, f"n={len(g)}, wr={(g.net_ret_080>0).mean()*100:.1f}%, avg80={g.net_ret_080.mean()*100:+.2f}%, 20cm%={(g.mkt=='20cm').mean()*100:.1f}%, t1_zt%={g.t1_is_zt.fillna(False).mean()*100:.1f}%, adv_med={g.t1_adv_pct.median():.1f}%, mkt_ar_med={g.t1_mkt_amt_ratio_20d.median():.2f}, ret20_med={g.t1_ret_20d.median()*100:.1f}%, ar20_med={g.t1_amt_ratio_20d.median():.2f}, open_ret_med={g.open_ret.median()*100:.2f}%, t0_ret_med={g.ret.median()*100:.2f}%")
    print("\nMonthly DEW breakdown 2026-01..2026-12 for C5b_Top3 + E1 + X2:")
    sub_f["ym"] = sub_f["buy_date"].str[:7]
    for ym, g in sub_f.groupby("ym"):
        hs_m = np.prod([1.0 + hs300_map.get(d, 0.0) for d in cal if d[:7] == ym])
        print(f"  {ym}: dew_n={len(g):2d}, wr={(g.net_ret_080>0).mean()*100:5.1f}%, mean80={g.net_ret_080.mean()*100:+6.2f}%, hs300_m={hs_m:.3f}x")


if __name__ == "__main__":
    main()
