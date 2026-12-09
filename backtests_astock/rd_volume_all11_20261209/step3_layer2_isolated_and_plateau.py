#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step3_layer2_isolated_and_plateau.py — Layer 2 isolated single-strategy backtest & plateau check for 4-class volume rules."""
from __future__ import annotations
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True
OUT_DIR = Path(__file__).resolve().parent
ATT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock/rd_s42_capital_attention_all11_20261209")
sys.path.insert(0, str(ATT_DIR))
import step3_layer2_isolated_per_strategy_sim as s3  # noqa: E402


def build_candidates(df_s: pd.DataFrame, st: str) -> list[tuple[str, str, np.ndarray]]:
    """Return list of (rule_id, kind='V_AVOID'|'C_ADD'|'C_PEN', bool_mask) tailored to strategy."""
    r = df_s
    specs: list[tuple[str, str, np.ndarray]] = []
    if st == "s_1to2":
        for t in (1.5, 2.0, 2.5):
            specs.append((f"A_amt_lt_{t:g}", "V_AVOID", (r["amt_yi"] < t).to_numpy()))
        for t in (0.7, 0.8, 0.9, 1.0):
            specs.append((f"C_r20_lt_{t:g}", "V_AVOID", (r["amt_ratio_20d"] < t).to_numpy()))
            specs.append((f"C_r20_lt_{t:g}", "C_PEN", (r["amt_ratio_20d"] < t).to_numpy()))
        for t in (0.8, 1.0, 1.2):
            specs.append((f"C_r1d_lt_{t:g}", "V_AVOID", (r["amt_ratio_1d"] < t).to_numpy()))
            specs.append((f"C_r1d_lt_{t:g}", "C_PEN", (r["amt_ratio_1d"] < t).to_numpy()))
    elif st == "s_2to3":
        for t in (10.0, 12.0, 15.0):
            specs.append((f"A_amt_lt_{t:g}", "V_AVOID", (r["amt_yi"] < t).to_numpy()))
            specs.append((f"A_amt_ge_{t:g}", "C_ADD", (r["amt_yi"] >= t).to_numpy()))
        for t in (25.0, 30.0, 35.0):
            specs.append((f"B_rturn_lt_{t:g}", "V_AVOID", (r["real_turn"].fillna(999) < t).to_numpy()))
            specs.append((f"B_rturn_ge_{t:g}", "C_ADD", (r["real_turn"].fillna(0) >= t).to_numpy()))
    elif st == "s_3to4":
        for t in (20.0, 25.0, 30.0):
            specs.append((f"B_rturn_lt_{t:g}", "V_AVOID", (r["real_turn"].fillna(999) < t).to_numpy()))
            specs.append((f"B_rturn_lt_{t:g}", "C_PEN", (r["real_turn"].fillna(999) < t).to_numpy()))
        for t in (1.2, 1.5, 2.0):
            specs.append((f"C_r20_lt_{t:g}", "V_AVOID", (r["amt_ratio_20d"] < t).to_numpy()))
    elif st == "s_4to5":
        for t in (3.5, 4.0, 4.5):
            specs.append((f"C_r5ex_ge_{t:g}", "V_AVOID", (r["amt_ratio_5d_ex"] >= t).to_numpy()))
        for t in (5.0, 10.0):
            specs.append((f"A_amt_ge_{t:g}", "V_AVOID", (r["amt_yi"] >= t).to_numpy()))
    elif st == "s_high":
        for t in (12.0, 15.0, 20.0):
            specs.append((f"A_amt_lt_{t:g}", "V_AVOID", (r["amt_yi"] < t).to_numpy()))
            specs.append((f"A_amt_ge_{t:g}", "C_ADD", (r["amt_yi"] >= t).to_numpy()))
        specs.append(("C_r20_ge_5", "V_AVOID", (r["amt_ratio_20d"] >= 5.0).to_numpy()))
    elif st == "s_fangong":
        for t in (30.0, 35.0, 40.0):
            specs.append((f"B_rturn_ge_{t:g}", "V_AVOID", (r["real_turn"].fillna(0) >= t).to_numpy()))
            specs.append((f"B_rturn_ge_{t:g}", "C_PEN", (r["real_turn"].fillna(0) >= t).to_numpy()))
        for t in (20.0, 25.0):
            specs.append((f"B_nturn_ge_{t:g}", "V_AVOID", (r["turn_pct"] >= t).to_numpy()))
        for t in (2.5, 3.0, 3.5):
            specs.append((f"C_r5ex_ge_{t:g}", "V_AVOID", (r["amt_ratio_5d_ex"] >= t).to_numpy()))
            specs.append((f"C_r5ex_ge_{t:g}", "C_PEN", (r["amt_ratio_5d_ex"] >= t).to_numpy()))
        specs.append(("B_rturn_mid_10_30", "C_ADD", ((r["real_turn"] >= 10.0) & (r["real_turn"] < 30.0)).to_numpy()))
    elif st == "s_20cm_l4_v11":
        for t in (4.0, 5.0):
            specs.append((f"C_r20_ge_{t:g}", "V_AVOID", (r["amt_ratio_20d"] >= t).to_numpy()))
            specs.append((f"C_r20_ge_{t:g}", "C_PEN", (r["amt_ratio_20d"] >= t).to_numpy()))
        specs.append(("B_rturn_40_60", "V_AVOID", ((r["real_turn"] >= 40.0) & (r["real_turn"] < 60.0)).to_numpy()))
        specs.append(("B_nturn_ge_35", "C_ADD", (r["turn_pct"] >= 35.0).to_numpy()))
    elif st == "s_20cm_l2_inst":
        for t in (40.0, 45.0, 50.0, 55.0):
            specs.append((f"B_rturn_ge_{t:g}", "V_AVOID", (r["real_turn"].fillna(0) >= t).to_numpy()))
            specs.append((f"B_rturn_ge_{t:g}", "C_PEN", (r["real_turn"].fillna(0) >= t).to_numpy()))
        for t in (2.5, 3.0, 3.5, 4.0):
            specs.append((f"C_r20_ge_{t:g}", "V_AVOID", (r["amt_ratio_20d"] >= t).to_numpy()))
            specs.append((f"C_r20_ge_{t:g}", "C_PEN", (r["amt_ratio_20d"] >= t).to_numpy()))
        for t in (2.0, 2.5, 3.0):
            specs.append((f"C_r1d_ge_{t:g}", "V_AVOID", (r["amt_ratio_1d"] >= t).to_numpy()))
            specs.append((f"C_r1d_ge_{t:g}", "C_PEN", (r["amt_ratio_1d"] >= t).to_numpy()))
    elif st == "s_20cm_l1_lowopen":
        for t in (1.8, 2.0, 2.5, 3.0):
            specs.append((f"C_r20_ge_{t:g}", "V_AVOID", (r["amt_ratio_20d"] >= t).to_numpy()))
            specs.append((f"C_r20_ge_{t:g}", "C_PEN", (r["amt_ratio_20d"] >= t).to_numpy()))
        for t in (35.0, 40.0, 45.0):
            specs.append((f"B_rturn_ge_{t:g}", "V_AVOID", (r["real_turn"].fillna(0) >= t).to_numpy()))
            specs.append((f"B_rturn_ge_{t:g}", "C_PEN", (r["real_turn"].fillna(0) >= t).to_numpy()))
        for t in (20.0, 25.0, 30.0):
            specs.append((f"B_nturn_ge_{t:g}", "V_AVOID", (r["turn_pct"] >= t).to_numpy()))
    elif st == "s_5ban":
        for t in (8.0, 10.0):
            specs.append((f"A_amt_lt_{t:g}", "V_AVOID", (r["amt_yi"] < t).to_numpy()))
        for t in (35.0, 40.0):
            specs.append((f"B_rturn_lt_{t:g}", "V_AVOID", (r["real_turn"].fillna(999) < t).to_numpy()))
        specs.append(("B_nturn_ge_30", "V_AVOID", (r["turn_pct"] >= 30.0).to_numpy()))
    elif st == "s_duli_20cm":
        for t in (10.0, 15.0):
            specs.append((f"A_amt_lt_{t:g}", "V_AVOID", (r["amt_yi"] < t).to_numpy()))
        for t in (2.0, 2.5):
            specs.append((f"C_r20_ge_{t:g}", "V_AVOID", (r["amt_ratio_20d"] >= t).to_numpy()))
            specs.append((f"C_r20_ge_{t:g}", "C_PEN", (r["amt_ratio_20d"] >= t).to_numpy()))
        specs.append(("B_nturn_lt_15", "V_AVOID", (r["turn_pct"] < 15.0).to_numpy()))
    return specs


def main() -> None:
    t0 = time.time()
    df = pd.read_parquet(OUT_DIR / "unified_all11_volume_pit.parquet")
    strats = ["s_1to2", "s_2to3", "s_3to4", "s_4to5", "s_high", "s_fangong",
              "s_20cm_l4_v11", "s_20cm_l2_inst", "s_20cm_l1_lowopen", "s_5ban", "s_duli_20cm"]
    rows = []
    for st in strats:
        df_s = df[df["strategy"] == st].copy().reset_index(drop=True)
        top_k = 3 if st == "s_fangong" else 1
        d_sc = s3.get_delta_scale(st)
        sc0 = df_s["base_score"].to_numpy(float)
        v0 = np.zeros(len(df_s), bool)
        b_ss = s3.sim_isolated_strategy(df_s, sc0, v0, top_k=top_k)
        b_ew = s3.sim_daily_ew(df_s, sc0, v0, top_k=top_k)
        is_t0 = st in ("s_5ban", "s_duli_20cm")

        def eval_run(vid: str, mode: str, tr_ss: pd.DataFrame, tr_ew: pd.DataFrame) -> dict:
            m25 = s3.calc_metrics(tr_ss, "2025-01-01", "2025-12-31")
            mdv = s3.calc_metrics(tr_ss, "2021-01-01", "2025-12-31")
            m26 = s3.calc_metrics(tr_ss, "2026-07-01" if is_t0 else "2026-01-01", "2026-12-31")
            e25 = s3.calc_metrics(tr_ew, "2025-01-01", "2025-12-31")
            edv = s3.calc_metrics(tr_ew, "2021-01-01", "2025-12-31")
            e26 = s3.calc_metrics(tr_ew, "2026-07-01" if is_t0 else "2026-01-01", "2026-12-31")
            chg, sw_w, sw_d = s3.swap_stats(b_ew, tr_ew, "2021-01-01")
            return {
                "strategy": st, "vid": vid, "mode": mode,
                "n25": m25["n"], "x30_25": m25["x30"], "avg_25": m25["avg"], "wr_25": m25["wr"], "ew_avg25": e25["avg"],
                "ndev": mdv["n"], "x30_dev": mdv["x30"], "avg_dev": mdv["avg"], "wr_dev": mdv["wr"], "ew_avgdev": edv["avg"],
                "n26": m26["n"], "x30_26": m26["x30"], "avg_26": m26["avg"], "wr_26": m26["wr"], "ew_avg26": e26["avg"],
                "mdd_all": s3.calc_metrics(tr_ss)["mdd"], "chg": chg, "sw_w": sw_w,
                "sw_wr": round(sw_w / chg * 100, 1) if chg else 0.0, "sw_avg": sw_d,
            }

        br = eval_run("BASE", "BASE", b_ss, b_ew)
        rows.append(br)
        print(f"\n=== [{st}] BASE | 25(n={br['n25']}): {br['x30_25']:.2f}x avg={br['avg_25']:+.2f}% wr={br['wr_25']}% | DEV(n={br['ndev']}): {br['x30_dev']:.2f}x avg={br['avg_dev']:+.2f}% | 26(n={br['n26']}): {br['x30_26']:.2f}x avg={br['avg_26']:+.2f}% wr={br['wr_26']}% mdd={br['mdd_all']}% ===")

        for rid, kind, mk in build_candidates(df_s, st):
            if kind == "V_AVOID":
                sc_m, vm = sc0, mk
            elif kind == "C_ADD":
                sc_m, vm = sc0 + np.where(mk, d_sc, 0.0), v0
            else:
                sc_m, vm = sc0 - np.where(mk, d_sc, 0.0), v0
            tr_ss = s3.sim_isolated_strategy(df_s, sc_m, vm, top_k=top_k)
            tr_ew = s3.sim_daily_ew(df_s, sc_m, vm, top_k=top_k)
            r = eval_run(f"{rid}__{kind}", kind, tr_ss, tr_ew)
            rows.append(r)
            if r["chg"] == 0:
                continue
            if is_t0:
                good = (r["avg_26"] >= br["avg_26"] + 0.5) or (r["x30_26"] >= br["x30_26"] * 1.05 and r["mdd_all"] >= br["mdd_all"])
            else:
                good = (r["ew_avg25"] >= br["ew_avg25"] - 0.1) and (r["ew_avg26"] >= br["ew_avg26"] + 0.1) and (r["x30_25"] >= br["x30_25"] * 0.95) and (r["x30_26"] >= br["x30_26"] * 0.95)
            tag = "HIT" if good else "   "
            print(f" {tag} {r['vid']:26s} | chg={r['chg']:2d}({r['sw_w']}/{r['chg']}={r['sw_wr']:4.1f}% d={r['sw_avg']:+5.2f}pp) | 25:{r['x30_25']:6.2f}x(n={r['n25']:2d},ew={r['ew_avg25']:+5.2f}%) DEV:{r['x30_dev']:6.2f}x(ew={r['ew_avgdev']:+5.2f}%) | 26:{r['x30_26']:5.2f}x(n={r['n26']:2d},ew={r['ew_avg26']:+5.2f}% wr={r['wr_26']}%)")

    out_csv = OUT_DIR / "layer2_isolated_volume_results.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv.name} ({len(rows)} rows) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
