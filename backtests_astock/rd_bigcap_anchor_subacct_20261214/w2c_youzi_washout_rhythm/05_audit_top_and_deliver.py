#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""05_audit_top_and_deliver.py — Full D15 5-regime + 200x rand + exTop + 5m same-sample audit & deliverables."""
from __future__ import annotations
import os, sys, time
from pathlib import Path
from typing import Any
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np, pandas as pd

W2C_DIR = Path(__file__).resolve().parent
if str(W2C_DIR) not in sys.path:
    sys.path.insert(0, str(W2C_DIR))
import _w2c_common as w2c
import _w2c_sim as w2s
import _w2c_eval as w2e
import _w3_sub_and_exits as w3s

WINDOWS_ALL = [
    ("ALL_5Y", "2021-11-01", "2026-12-11"),
    ("P1a", "2021-11-01", "2024-09-23"),
    ("P1b", "2024-09-24", "2024-10-31"),
    ("P2", "2025-01-01", "2025-12-31"),
    ("P3", "2026-01-01", "2026-12-11"),
    ("P4", "2026-07-01", "2026-12-11"),
    ("E25_26", "2025-01-01", "2026-12-11"),
]

def sim_all(cand: pd.DataFrame, panel: dict[str, dict[str, Any]], exm: str) -> pd.DataFrame:
    rows = []
    for r in cand.itertuples(index=False):
        stk = panel.get(r.code6)
        if not stk: continue
        res = w2s.sim_trade_daily(stk, r.date, float(r.open), exm, 0.0080)
        if not res["ok"]: continue
        gr = float(res["gross_ret"])
        rows.append({
            "code6": r.code6, "name": r.name, "mkt": r.mkt, "signal_date": r.t1_date,
            "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"],
            "buy_px": res["buy_px"], "sell_px": res["sell_px"], "exit_reason": res["exit_reason"],
            "gross_ret": gr, "net_ret_080": res["net_ret_080"],
            "net_ret_120": (1.0 + gr) * (1.0 - 0.0120) - 1.0,
            "net_ret_150": (1.0 + gr) * (1.0 - 0.0150) - 1.0,
            "net_ret_200": (1.0 + gr) * (1.0 - 0.0200) - 1.0,
            "mtm_pairs_json": res["mtm_pairs_json"],
            "score": float(r.t1_amt_yi if np.isfinite(r.t1_amt_yi) else 0.0),
            "t1_max_stk": float(r.t1_max_stk_45d or 0.0), "t1_ds_zt": int(r.t1_ds_zt),
            "t1_ret": float(r.t1_ret), "t1_high_gap": float(r.t1_high_ret - r.t1_ret),
            "t0_open_ret": float(r.open_ret), "t1_amt_yi": float(r.t1_amt_yi or 0.0),
            "t1_real_turn": float(r.t1_real_turn or 0.0), "t1_lasa": float(r.t1_lhb_1d_lasa_pct or 0.0),
            "t1_yz": bool(r.t1_yz_anchor_15d), "t1_mkt_t": float(r.t1_mkt_t) if np.isfinite(r.t1_mkt_t) else np.nan,
            "above_ma20": bool(r.above_ma20), "a14_pass": bool(r.a14_pass), "has_5m": bool(r.has_5m),
            "ov_s5_trig": bool(r.ov_s5_trig), "ov_univ_shigh_d1": bool(r.ov_univ_shigh_d1),
            "ov_abn12": bool(r.ov_abn12), "ov_c3_a14": bool(r.ov_c3_a14), "ov_m5b_a14": bool(r.ov_m5b_a14),
        })
    df = pd.DataFrame(rows)
    df["w3"] = df["t1_ret"] <= -0.03
    df["w_un"] = df["w3"] | ((df["t1_high_gap"] >= 0.06) & (df["t1_ret"] < 0.0))
    return df

def audit_focused_5m(cand: pd.DataFrame, panel: dict[str, dict[str, Any]], cal: list[str], c3_ret: dict[str, float]) -> None:
    c1_m = cand["buyable_open"] & cand["a14_pass"] & (cand["mkt"] != "20cm") & (cand["t1_max_stk_45d"].fillna(0) >= 4) & ((cand["t1_ret"] <= -0.03) | ((cand["t1_high_ret"] - cand["t1_ret"] >= 0.06) & (cand["t1_ret"] < 0))) & (cand["t1_amt_yi"] >= 10.0) & (cand["t1_real_turn"] >= 15.0) & cand["t1_ds_zt"].between(1, 3) & cand["open_ret"].between(0.0, 0.045)
    c1 = cand[c1_m].copy()
    print(f"\n=== FOCUSED C1 (Stk4_A10_T15_ds1_3_Op0_45) 5m BIAS AUDIT: total={len(c1)}, has_5m={int(c1['has_5m'].sum())} ({c1['has_5m'].mean()*100:.1f}%) ===")
    for flag in (True, False):
        sub = c1[c1["has_5m"] == flag]
        rets = [w2s.sim_trade_daily(panel[r.code6], r.date, float(r.open), "E1_ZT", 0.0080)["net_ret_080"] for r in sub.itertuples(index=False) if r.code6 in panel]
        rets = [x for x in rets if x is not None]
        print(f"  has_5m={str(flag):5s}: n={len(sub):3d} | t0_open={sub['open_ret'].mean()*100:+.2f}% | E1_ZT wr={np.mean(np.array(rets)>0)*100:.1f}% avg={np.mean(rets)*100:+.2f}%")
    need_p, opm, clm = set(), {}, {}
    for r in c1.itertuples(index=False):
        stk = panel.get(r.code6)
        b0 = stk["d2i"].get(r.date) if stk else None
        if b0 is None: continue
        for off in range(0, 8):
            if b0 + off < len(stk["dates"]):
                dk = stk["dates"][b0 + off]
                need_p.add((r.code6, dk)); opm[(r.code6, dk)] = float(stk["open"][b0 + off]); clm[(r.code6, dk)] = float(stk["close"][b0 + off])
    bars_5m = w2c.load_verified_5m_bars(need_p, opm, clm)
    same_rows: dict[str, list[dict[str, Any]]] = {k: [] for k in ("E1_ZT", "E1b_ZT_T1O", "E2_Youzi5m", "E3_Fast5m", "E4_T3C")}
    for r in c1.itertuples(index=False):
        stk = panel.get(r.code6)
        b0 = stk["d2i"].get(r.date) if stk else None
        if b0 is None or b0 + 1 >= len(stk["dates"]): continue
        k_ex = b0 + 1
        if stk["is_zt"][b0]:
            while k_ex < len(stk["dates"]) - 1 and (k_ex - b0) < 8 and stk["is_zt"][k_ex] and (not stk["close_at_dt"][k_ex]):
                k_ex += 1
        if (r.code6, stk["dates"][k_ex]) not in bars_5m: continue
        for exm in ("E1_ZT", "E1b_ZT_T1O", "E2_Youzi5m", "E3_Fast5m", "E4_T3C"):
            res = w2s.sim_trade_5m(stk, bars_5m, r.code6, r.date, float(r.open), exm, 0.0080) if exm in ("E2_Youzi5m", "E3_Fast5m") else w2s.sim_trade_daily(stk, r.date, float(r.open), exm, 0.0080)
            if res["ok"]:
                same_rows[exm].append({"code6": r.code6, "buy_date": r.date, "buy_hhmm": 925, "exit_date": res["exit_date"], "exit_hhmm": res["exit_hhmm"], "net_ret_080": res["net_ret_080"], "mtm_pairs_json": res["mtm_pairs_json"], "score": float(r.t1_amt_yi)})
    out_5m = []
    for exm in ("E1_ZT", "E1b_ZT_T1O", "E2_Youzi5m", "E3_Fast5m", "E4_T3C"):
        dfx = pd.DataFrame(same_rows[exm])
        st5 = w2e.eval_window_2c(dfx, cal, c3_ret, "2021-11-01", "2026-12-11", 1, False)
        st2 = w2e.eval_window_2c(dfx, cal, c3_ret, "2025-01-01", "2026-12-11", 1, False)
        out_5m.append({"exit": exm, "5Y_n": st5["pool_n"], "5Y_wr%": st5["wr%"], "5Y_avg80%": st5["avg80%"], "5Y_120x": st5["nav_120x"], "E25_26_n": st2["pool_n"], "E25_26_wr%": st2["wr%"], "E25_26_avg80%": st2["avg80%"], "E25_26_120x": st2["nav_120x"]})
    df_5m = pd.DataFrame(out_5m)
    df_5m.to_csv(W2C_DIR / "_cache_c1_5m_same_sample.csv", index=False)
    print(f"=== FOCUSED C1 SAME-SAMPLE 5m EXIT DELTA (exact n={len(same_rows['E1_ZT'])}) ===")
    print(df_5m.to_string(index=False))


def main() -> None:
    t0 = time.time()
    cal, _, c3_ret = w2c.load_cal_and_idx()
    cand = pd.read_parquet(W2C_DIR / "washout_panel_pit.parquet")
    sup = cand[cand["buyable_open"] & cand["open_ret"].between(-0.07 - 1e-9, 0.055 + 1e-9)].copy()
    panel = w2s.load_panel_dict()
    audit_focused_5m(cand, panel, cal, c3_ret)

    sim_e = {exm: sim_all(sup, panel, exm) for exm in ("E1_ZT", "E1b_ZT_T1O", "E4_T3C", "E4_T5C")}
    c1_fn = lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_max_stk"] >= 4) & d["w_un"] & (d["t1_amt_yi"] >= 10.0) & (d["t1_real_turn"] >= 15.0) & d["t1_ds_zt"].between(1, 3) & d["t0_open_ret"].between(0.0, 0.045)
    b_fn = lambda d: d["a14_pass"] & d["w3"] & d["t0_open_ret"].between(0.0, 0.035)
    specs = [
        ("B1_ds1_All", "E1_ZT", 1, None, None, lambda d: b_fn(d) & (d["t1_ds_zt"] == 1), False),
        ("B1b_ds1_ExSHigh", "E1_ZT", 1, None, None, lambda d: b_fn(d) & (d["t1_ds_zt"] == 1) & (~d["ov_univ_shigh_d1"]) & (~d["ov_s5_trig"]), False),
        ("B2_ds2_3", "E1_ZT", 1, None, None, lambda d: b_fn(d) & d["t1_ds_zt"].between(2, 3), False),
        ("B3_ds4_10", "E1_ZT", 1, None, None, lambda d: b_fn(d) & d["t1_ds_zt"].between(4, 10), False),
        ("B4_ds11_45", "E1_ZT", 1, None, None, lambda d: b_fn(d) & d["t1_ds_zt"].between(11, 45), False),
        ("B5_ds2_45", "E1_ZT", 1, None, None, lambda d: b_fn(d) & d["t1_ds_zt"].between(2, 45), False),
        ("C0_Broad_ds1_5_MA20_A10", "E1_ZT", 1, None, None, lambda d: d["a14_pass"] & d["w_un"] & d["above_ma20"] & (d["t1_amt_yi"] >= 10.0) & d["t1_ds_zt"].between(1, 5) & d["t0_open_ret"].between(0.0, 0.035), False),
        ("C1_Stk4_A10_T15_ds1_3_E1", "E1_ZT", 1, None, None, c1_fn, True),
        ("C1_Pure_ExSHigh_ExAbn", "E1_ZT", 1, None, None, lambda d: c1_fn(d) & (~d["ov_s5_trig"]) & (~d["ov_univ_shigh_d1"]) & (~d["ov_abn12"]) & (~d["ov_c3_a14"]) & (~d["ov_m5b_a14"]), True),
        ("C1_ds1_Only", "E1_ZT", 1, None, None, lambda d: c1_fn(d) & (d["t1_ds_zt"] == 1), True),
        ("C1_ds2_3_Pure", "E1_ZT", 1, None, None, lambda d: c1_fn(d) & d["t1_ds_zt"].between(2, 3), True),
        ("C1_2Slot", "E1_ZT", 2, None, None, c1_fn, True),
        ("C1_SortTurnDesc", "E1_ZT", 1, ["buy_date", "buy_hhmm", "t1_real_turn", "code6"], [True, True, False, True], c1_fn, False),
        ("C1_SortAmtDesc", "E1_ZT", 1, ["buy_date", "buy_hhmm", "t1_amt_yi", "code6"], [True, True, False, True], c1_fn, False),
        ("C2_Stk4_A10_T25_ds1_3_E1", "E1_ZT", 1, None, None, lambda d: c1_fn(d) & (d["t1_real_turn"] >= 25.0), True),
        ("C3_Stk4_A20_T35_ds1_3_E1", "E1_ZT", 1, None, None, lambda d: c1_fn(d) & (d["t1_amt_yi"] >= 20.0) & (d["t1_real_turn"] >= 35.0), True),
        ("C4_Stk4_A10_T15_ds1_5_Op05_50", "E1_ZT", 1, None, None, lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_max_stk"] >= 4) & d["w_un"] & (d["t1_amt_yi"] >= 10.0) & (d["t1_real_turn"] >= 15.0) & d["t1_ds_zt"].between(1, 5) & d["t0_open_ret"].between(0.005, 0.050), True),
        ("C5_Stk5_A15_T15_ds1_5_Op0_45", "E1_ZT", 1, None, None, lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_max_stk"] >= 5) & d["w_un"] & (d["t1_amt_yi"] >= 15.0) & (d["t1_real_turn"] >= 15.0) & d["t1_ds_zt"].between(1, 5) & d["t0_open_ret"].between(0.0, 0.045), True),
        ("C1_Exit_E1b_T1O", "E1b_ZT_T1O", 1, None, None, c1_fn, False),
        ("C1_Exit_E4_T3C", "E4_T3C", 1, None, None, c1_fn, False),
        ("C1_Exit_E4_T5C", "E4_T5C", 1, None, None, c1_fn, False),
        ("C_NegCtrl_Op_Neg7_m2", "E1_ZT", 1, None, None, lambda d: d["a14_pass"] & (d["mkt"] != "20cm") & (d["t1_max_stk"] >= 4) & d["w_un"] & (d["t1_amt_yi"] >= 10.0) & (d["t1_real_turn"] >= 15.0) & d["t1_ds_zt"].between(1, 3) & d["t0_open_ret"].between(-0.07, -0.02), False),
    ]
    mat_rows = []
    for sid, exm, ns, sc, asc, mfn, rr in specs:
        sdf = sim_e[exm]
        sub = sdf[mfn(sdf)].copy()
        ov_any_abn = (sub["ov_abn12"] | sub["ov_c3_a14"] | sub["ov_m5b_a14"]).mean() * 100.0 if len(sub) else 0.0
        rec: dict[str, Any] = {
            "strat_id": sid, "exit_mode": exm, "n_slots": ns,
            "ov_s5%": round(float(sub["ov_s5_trig"].mean() * 100.0), 1) if len(sub) else 0.0,
            "ov_shigh%": round(float(sub["ov_univ_shigh_d1"].mean() * 100.0), 1) if len(sub) else 0.0,
            "ov_abn12%": round(float(sub["ov_abn12"].mean() * 100.0), 1) if len(sub) else 0.0,
            "ov_c3%": round(float(sub["ov_c3_a14"].mean() * 100.0), 1) if len(sub) else 0.0,
            "ov_m5b%": round(float(sub["ov_m5b_a14"].mean() * 100.0), 1) if len(sub) else 0.0,
            "ov_any_abn%": round(float(ov_any_abn), 1),
        }
        for wnm, lo, hi in WINDOWS_ALL:
            st = w2e.eval_window_2c(sub, cal, c3_ret, lo, hi, n_slots=ns, run_rand=(rr and wnm != "P1b"), sort_cols=sc, asc=asc)
            for k in ("pool_n", "exec_n", "wr%", "dew80%", "avg80%", "plr", "nav_80x", "nav_120x", "nav_150x", "nav_200x", "c300_x", "ex300_120x", "mdd_80%", "mdd_120%", "exTop1_80x", "exTop3_80x", "exTop5_80x", "exTopStk_80x", "pos_months", "rand200_120_p10", "rand200_120_p50", "rand200_win%"):
                rec[f"{wnm}_{k}"] = st[k]
        mat_rows.append(rec)
    mat = pd.DataFrame(mat_rows)
    mat.to_csv(W2C_DIR / "washout_rhythm_matrix.csv", index=False)

    # Save representative C1 trades parquet with slot1/slot2 flags
    c1_tr = sim_e["E1_ZT"][c1_fn(sim_e["E1_ZT"])].copy().sort_values(["buy_date", "code6"])
    pk1 = set(zip(w3s.pick_nslot_fifo(c1_tr, 1, True)["buy_date"], w3s.pick_nslot_fifo(c1_tr, 1, True)["code6"]))
    pk2 = set(zip(w3s.pick_nslot_fifo(c1_tr, 2, True)["buy_date"], w3s.pick_nslot_fifo(c1_tr, 2, True)["code6"]))
    c1_tr["slot_1_picked"] = [(b, c) in pk1 for b, c in zip(c1_tr["buy_date"], c1_tr["code6"])]
    c1_tr["slot_2_picked"] = [(b, c) in pk2 for b, c in zip(c1_tr["buy_date"], c1_tr["code6"])]
    c1_tr.to_parquet(W2C_DIR / "washout_rhythm_trades.parquet", index=False)

    show_cols = ["strat_id", "ALL_5Y_pool_n", "ALL_5Y_nav_120x", "ALL_5Y_rand200_120_p10", "P1a_nav_120x", "P1b_nav_120x", "P2_nav_120x", "P3_nav_120x", "P4_nav_120x", "E25_26_pool_n", "E25_26_dew80%", "E25_26_nav_120x", "E25_26_ex300_120x", "E25_26_rand200_120_p10", "E25_26_exTop1_80x", "ov_shigh%", "ov_any_abn%"]
    print("\n=== FULL D15 AUDIT MATRIX ===")
    print(mat[show_cols].to_string(index=False))
    print(f"\n[05_audit_top_and_deliver DONE in {time.time()-t0:.1f}s] trades={len(c1_tr)}")

if __name__ == "__main__":
    main()
