#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round8_capacity_5m_friction.py — Round 8: Capacity Audit, 5-Minute 14:55 Bar vs 15:00 Close
Execution Fidelity Audit, and Full 30/50/80/100/120 bps Friction Matrix.
STRICTLY IS (2020-08-24..2023-12-31) ONLY! ZERO access to VAL or VAULT!
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from _exits_10r import IS_SUBPERIODS, eval_d15_modern, in_period_mask, simulate_k_slots_mtm
from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _scorecard_14f import compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"
PARQ_5M = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/data/all_strategies_5m_complete_pit.parquet")


def _extract_s1_trades(df_sub: pd.DataFrame, rc: str, ec: str, tie_col: str = "amt_t_yi") -> pd.DataFrame:
    sub = df_sub.dropna(subset=[rc, "sc_w2_14f_pro"]).copy()
    sub = sub[sub[ec] >= 0].sort_values(["buy_ti", "sc_w2_14f_pro", tie_col], ascending=[True, False, False])
    rows = []
    sf = -1
    for r in sub.itertuples(index=False):
        if int(r.buy_ti) >= sf:
            sf = int(getattr(r, ec)) + 1
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]

    df = pd.read_parquet(CACHE_DIR / "modern_candidates_280f.parquet")
    df["buy_ti"] = df["ti"]
    df["days_listed"] = d["days_listed"][df["ti"].to_numpy(int), df["j"].to_numpy(int)]

    is_base = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2023-12-31") & (df["true_veto_eod"] == 0) & (df["is_20"] == 0)].copy()
    sc14, _ = compute_w2_14f_pro(is_base)
    is_base["sc_w2_14f_pro"] = sc14

    g16_all = (is_base["d8_mkt_ew_ret_5d"] > -0.03) & (is_base["d8_mkt_zhaban_rate_t"] < 0.36) & (is_base["days_listed"] >= 180)
    g18_all = g16_all & (is_base["d8_mkt_zt_tot_t"] >= 35)

    # 1. Capacity Stress Test in IS (min_amt = 1.0, 1.5, 2.0, 2.5, 3.0 yi)
    print("=== ROUND 8A: CAPACITY FLOOR STRESS TEST IN IS (30bps) ===")
    cap_rows = []
    pds = {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"]}
    for cfg_nm, gmask, thr, rc, ec, tcol in [
        ("G16_thr85_TP15D7", g16_all, 85, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "amt_t_yi"),
        ("G16_thr85_TP16D7", g16_all, 85, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex", "amt_t_yi"),
        ("G18_thr83_TP15D7_PK", g18_all, 83, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "d1_pk_amt_yi"),
    ]:
        for min_a in (1.0, 1.5, 2.0, 2.5, 3.0):
            sub = is_base[gmask & (is_base["amt_t_yi"] >= min_a) & (is_base["sc_w2_14f_pro"] >= thr)]
            ev = eval_d15_modern(sub, rc, ec, "sc_w2_14f_pro", dates, csi, pds, costs_bps=(30,), tie_col=tcol)
            s20, s21 = ev["IS_20_23"]["costs"]["30bps"]["s1"], ev["IS_21_23"]["costs"]["30bps"]["s1"]
            med_a = round(float(sub["amt_t_yi"].median()), 2) if len(sub) else 0.0
            cap_rows.append({
                "cfg": cfg_nm, "min_amt": min_a, "cand": len(sub), "med_amt": med_a,
                "n": s20["n"], "wr%": s20["wr_pct"], "plr": s20["plr"], "mdd%": s20["mdd_pct"],
                "s1_20": s20["mult"], "ex3_20": s20["ex3_mult"], "s1_21": s21["mult"],
            })
    print(pd.DataFrame(cap_rows).to_string(index=False))

    # 2. Full Friction Cost Matrix (30 / 50 / 80 / 100 / 120 bps) in IS (min_amt = 1.5yi)
    print("\n=== ROUND 8B: FRICTION MATRIX 30/50/80/100/120 BPS IN IS ===")
    fric_rows = []
    configs = [
        ("G16_thr85_TP15D7", g16_all, 85, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "amt_t_yi"),
        ("G16_thr85_TP16D7", g16_all, 85, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex", "amt_t_yi"),
        ("G18_thr83_TP15D7_AMT", g18_all, 83, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "amt_t_yi"),
        ("G18_thr83_TP15D7_PK", g18_all, 83, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "d1_pk_amt_yi"),
        ("G18_thr85_TP16D7", g18_all, 85, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex", "amt_t_yi"),
    ]
    for cfg_nm, gmask, thr, rc, ec, tcol in configs:
        sub = is_base[gmask & (is_base["amt_t_yi"] >= 1.5) & (is_base["sc_w2_14f_pro"] >= thr)]
        ev = eval_d15_modern(sub, rc, ec, "sc_w2_14f_pro", dates, csi, pds, costs_bps=(30, 50, 80, 100, 120), tie_col=tcol)
        row = {"cfg": cfg_nm, "n_20": ev["IS_20_23"]["costs"]["30bps"]["s1"]["n"], "med_amt_taken": round(float(_extract_s1_trades(sub, rc, ec, tcol)["amt_t_yi"].median()), 2)}
        for bps in (30, 50, 80, 100, 120):
            s20 = ev["IS_20_23"]["costs"][f"{bps}bps"]["s1"]
            s21 = ev["IS_21_23"]["costs"][f"{bps}bps"]["s1"]
            row[f"is20_{bps}b"] = s20["mult"]
            row[f"is21_{bps}b"] = s21["mult"]
            if bps == 80:
                row["ex3_80b"] = s20["ex3_mult"]
        fric_rows.append(row)
    print(pd.DataFrame(fric_rows).to_string(index=False))

    # 3. 5-Minute 14:55 vs 15:00 Close Fidelity Audit STRICTLY on IS 2021-2023 traded stocks!
    print("\n=== ROUND 8C: 5-MINUTE 14:55 BAR VS 15:00 CLOSE FIDELITY AUDIT (IS 2021-2023 ONLY) ===")
    sub_audit = is_base[g16_all & (is_base["amt_t_yi"] >= 1.5) & (is_base["sc_w2_14f_pro"] >= 85) & (is_base["date"] >= "2021-01-01")]
    tr_audit = _extract_s1_trades(sub_audit, "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex", "amt_t_yi")
    codes_is = sorted(tr_audit["code"].unique().tolist())

    # Strictly pushdown-filter 5m parquet to IS <= 2023-12-31 and traded codes ONLY!
    df5 = pd.read_parquet(
        PARQ_5M,
        filters=[("date", "<=", "2023-12-31"), ("c6", "in", codes_is)],
        columns=["c6", "date", "hhmm_int", "open", "high", "low", "close"],
    )
    bar_1455 = df5[df5["hhmm_int"] == 1455].set_index(["c6", "date"])
    bar_1500 = df5[df5["hhmm_int"] == 1500].set_index(["c6", "date"])

    slip_bps_list = []
    zt_at_1455_cnt = 0
    exit_match_cnt = 0
    exit_5m_ret_list = []
    daily_ret_list = []

    for r in tr_audit.itertuples(index=False):
        b_dt = str(r.date)
        c6 = str(r.code)
        b_ti = int(r.buy_ti)
        e_ti = int(r.r4_X_TP15_D7STALL_ex)
        j = int(r.j)
        e_dt = str(dates[e_ti])
        rsn = str(r.r4_X_TP15_D7STALL_rsn)
        d_ret = float(r.r4_X_TP15_D7STALL_ret)

        k_in = (c6, b_dt)
        if k_in not in bar_1455.index or k_in not in bar_1500.index:
            continue
        c1455_in = float(bar_1455.loc[k_in, "close"])
        c1500_in = float(bar_1500.loc[k_in, "close"])
        raw_c_in = float(d["close_raw"][b_ti, j])
        zt_px_in = float(d["zt_px"][b_ti, j])
        if c1455_in >= zt_px_in - 0.005:
            zt_at_1455_cnt += 1
        # Positive means 14:55 is cheaper than 15:00 close? No: (1455 / 1500 - 1)*10000: >0 means bought higher at 14:55
        in_diff_bps = (c1455_in / c1500_in - 1.0) * 10000.0
        slip_bps_list.append(in_diff_bps)

        # Check exit at 5m resolution (converting raw 5m bars using daily QFQ factor qfq[tr, j])
        p_in_1455_adj = c1455_in / float(d["qfq"][b_ti, j])
        # For non-TP exits (close exits), compare 14:55 vs 15:00 on exit day; for TP15 check 5m highs across b_ti+1..e_ti
        k_ex = (c6, e_dt)
        if rsn.startswith("TP"):
            # check 5m bars across holding days b_ti+1 .. e_ti
            sub_bars = df5[(df5["c6"] == c6) & (df5["date"] > b_dt) & (df5["date"] <= e_dt)]
            if len(sub_bars) > 0:
                q_map = {str(dates[ti]): float(d["qfq"][ti, j]) for ti in range(b_ti + 1, e_ti + 1)}
                tgt_adj = p_in_1455_adj * 1.15
                hit_5m = False
                ret_5m = d_ret
                for br in sub_bars.itertuples(index=False):
                    qv = q_map.get(str(br.date), 1.0)
                    oh_adj = float(br.open) / qv
                    hh_adj = float(br.high) / qv
                    if oh_adj >= tgt_adj:
                        ret_5m = oh_adj / p_in_1455_adj - 1.0
                        hit_5m = True
                        break
                    if hh_adj >= tgt_adj * 1.003:
                        ret_5m = 0.15
                        hit_5m = True
                        break
                if hit_5m:
                    exit_match_cnt += 1
                exit_5m_ret_list.append(ret_5m)
                daily_ret_list.append(d_ret)
        elif k_ex in bar_1455.index and k_ex in bar_1500.index:
            c1455_ex = float(bar_1455.loc[k_ex, "close"]) / float(d["qfq"][e_ti, j])
            ret_5m = c1455_ex / p_in_1455_adj - 1.0
            exit_match_cnt += 1
            exit_5m_ret_list.append(ret_5m)
            daily_ret_list.append(d_ret)

    sb = np.array(slip_bps_list, dtype=float)
    r5 = np.array(exit_5m_ret_list, dtype=float)
    rd = np.array(daily_ret_list, dtype=float)
    # 30bps net comparison
    mult_daily = float(np.prod(1.0 + (1.0 + rd) * 0.997 - 1.0))
    mult_5m1455 = float(np.prod(1.0 + (1.0 + r5) * 0.997 - 1.0))

    audit_5m = {
        "n_trades_audited": int(len(sb)),
        "zt_at_1455_count": int(zt_at_1455_cnt),
        "entry_1455_vs_1500_mean_bps": round(float(sb.mean()), 2) if len(sb) else 0.0,
        "entry_1455_vs_1500_med_bps": round(float(np.median(sb)), 2) if len(sb) else 0.0,
        "entry_1455_vs_1500_abs_mean_bps": round(float(np.mean(np.abs(sb))), 2) if len(sb) else 0.0,
        "tp_and_close_5m_verified_cnt": int(exit_match_cnt),
        "exit_5m_n": int(len(r5)),
        "daily_close_model_mult_30bps": round(mult_daily, 4),
        "strict_5m_1455_mult_30bps": round(mult_5m1455, 4),
        "mean_trade_diff_bps": round(float((r5.mean() - rd.mean()) * 10000), 2) if len(r5) else 0.0,
    }
    print(json.dumps(audit_5m, ensure_ascii=False, indent=2))

    # Log Round 8
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 8]
    ledger["rounds"].append({
        "round": 8,
        "name": "Capacity Floor, 5-Min 14:55 Execution Audit & 30-120bps Friction Matrix (IS ONLY)",
        "capacity_stress_is": cap_rows,
        "friction_matrix_is": fric_rows,
        "five_min_1455_audit_is21_23": audit_5m,
    })
    ledger["rounds"].sort(key=lambda x: x["round"])
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Round 8 Logged] -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()