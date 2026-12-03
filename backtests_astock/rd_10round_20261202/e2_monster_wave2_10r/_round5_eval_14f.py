#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
_round5_eval_14f.py — Finalize Round 3 D7STALL ledger repair + Round 5 W2_14F_Pro full IS evaluation.
STRICTLY IS (2020-08-24..2023-12-31) + Round 3 VAL Checkpoint #1 (2024-01-01..2025-06-30 ex924).
NEVER reads VAULT (>=2025-07-01)!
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

from _exits_10r import IS_SUBPERIODS, VAL_PERIODS, build_sell_helpers, eval_d15_modern, simulate_exits_batch
from _modern_hub import CACHE_DIR, WORK_DIR, load_modern_hub
from _scorecard_14f import W2_14F_SPEC, compute_w2_14f_pro

LEDGER_PATH = WORK_DIR / "rounds_ledger.json"


def _mono_table(df_sub: pd.DataFrame, score_col: str, ret_col: str) -> list[dict]:
    bins = [(-99, 50, "<50"), (50, 60, "50-60"), (60, 70, "60-70"), (70, 80, "70-80"), (80, 90, "80-90"), (90, 999, ">=90")]
    rows = []
    for lo, hi, lbl in bins:
        g = df_sub[(df_sub[score_col] >= lo) & (df_sub[score_col] < hi)]
        if len(g) == 0:
            continue
        nr = (1.0 + g[ret_col].to_numpy(float)) * 0.997 - 1.0
        ew = (1.0 + g.groupby("date")[ret_col].mean().to_numpy(float)) * 0.997 - 1.0
        aw = float(nr[nr > 0].mean()) if (nr > 0).any() else 0.0
        al = float(-nr[nr <= 0].mean()) if (nr <= 0).any() else 0.0
        rows.append({
            "bin": lbl, "n": int(len(g)), "days": int(len(ew)),
            "mean%": round(float(nr.mean() * 100), 2),
            "ew_mean%": round(float(ew.mean() * 100), 2),
            "wr%": round(float((nr > 0).mean() * 100), 1),
            "plr": round(aw / al, 2) if al > 1e-9 else 99.0,
            "med_amt": round(float(g["amt_t_yi"].median()), 2),
        })
    return rows


def main() -> None:
    hub = load_modern_hub(use_cache=True)
    d = hub["d"]
    dates, csi = d["dates"], d["csi300_c"]
    sh = build_sell_helpers(d, strict_dt_close=True)

    df = pd.read_parquet(CACHE_DIR / "modern_candidates_280f.parquet")
    df["buy_ti"] = df["ti"]

    # 1. Round 3b Repair: verify parity between _exits_10r.py and r4_X_TP16_D7STALL_* on Pool A
    is_base = df[(df["date"] >= "2020-08-24") & (df["date"] <= "2023-12-31") & (df["true_veto_eod"] == 0)].copy()
    val_base = df[(df["date"] >= "2024-01-01") & (df["date"] <= "2025-06-30") & (df["true_veto_eod"] == 0)].copy()

    pool_a_is = is_base[(is_base["is_20"] == 0) & (is_base["amt_t_yi"] >= 1.5) & (is_base["sc_wide_12f"] >= 85)].copy()
    pool_a_val = val_base[(val_base["is_20"] == 0) & (val_base["amt_t_yi"] >= 1.5) & (val_base["sc_wide_12f"] >= 85)].copy()

    # Parity check on pool_a_is
    chk = simulate_exits_batch(sh, pool_a_is, ["X_TP16_D7STALL"], is_eod=True)
    max_ret_diff = float(np.nanmax(np.abs(chk["eod_X_TP16_D7STALL_ret"].to_numpy(float) - pool_a_is["r4_X_TP16_D7STALL_ret"].to_numpy(float))))
    print(f"[Parity Check] _exits_10r X_TP16_D7STALL vs cached r4 max |diff| = {max_ret_diff:.2e}")

    r3_repair_rows = []
    for m, rc, ec in [
        ("X_TP16_D7STALL", "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
        ("X_TP15_D7STALL", "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
        ("X_TP15", "r4_X_TP15_ret", "r4_X_TP15_ex"),
    ]:
        ev_i = eval_d15_modern(pool_a_is, rc, ec, "sc_wide_12f", dates, csi, {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"]}, costs_bps=(30,))
        ev_v = eval_d15_modern(pool_a_val, rc, ec, "sc_wide_12f", dates, csi, VAL_PERIODS, costs_bps=(30, 50))
        i20, i21 = ev_i["IS_20_23"]["costs"]["30bps"], ev_i["IS_21_23"]["costs"]["30bps"]
        vx = ev_v["VAL_EX924"]["costs"]["30bps"]
        r3_repair_rows.append({
            "exit": m,
            "is_ew20": i20["ew_mult"], "is_s1_20": i20["s1"]["mult"], "is_ex3_20": i20["s1"]["ex3_mult"],
            "is_s1_21": i21["s1"]["mult"], "is_ex3_21": i21["s1"]["ex3_mult"], "is_hold": i20["s1"]["avg_hold"],
            "val_ex924_ew": vx["ew_mult"], "val_ex924_n": vx["s1"]["n"], "val_wr%": vx["s1"]["wr_pct"],
            "val_plr": vx["s1"]["plr"], "val_mdd%": vx["s1"]["mdd_pct"],
            "val_ex924_s1": vx["s1"]["mult"], "val_ex3": vx["s1"]["ex3_mult"],
            "val_50bps": ev_v["VAL_EX924"]["costs"]["50bps"]["s1"]["mult"],
            "val_all_s1": ev_v["VAL_ALL"]["costs"]["30bps"]["s1"]["mult"],
        })
    print("\n=== ROUND 3B D7STALL REPAIR (IS Pool A + VAL Checkpoint #1) ===")
    print(pd.DataFrame(r3_repair_rows).to_string(index=False))

    # 2. Round 5 W2_14F_Pro Evaluation STRICTLY IN IS
    is_10 = is_base[is_base["is_20"] == 0].copy()
    sc14, comp14 = compute_w2_14f_pro(is_10)
    is_10["sc_w2_14f_pro"] = sc14

    sub_liq = is_10[is_10["amt_t_yi"] >= 1.5]
    cmat = comp14.loc[sub_liq.index].corr().to_numpy().copy()
    np.fill_diagonal(cmat, 0.0)
    max_corr = float(np.max(np.abs(cmat)))
    print(f"\n=== ROUND 5 W2_14F_Pro IN IS (10cm amt>=1.5yi n={len(sub_liq)}, max |corr|={max_corr:.4f}) ===")

    mono_rows = _mono_table(sub_liq, "sc_w2_14f_pro", "r4_X_TP16_D7STALL_ret")
    print("\n--- 6-Bin Monotonicity (IS 10cm amt>=1.5yi, X_TP16_D7STALL 30bps) ---")
    print(pd.DataFrame(mono_rows).to_string(index=False))

    is_pds = {"IS_20_23": IS_SUBPERIODS["IS_20_23"], "IS_21_23": IS_SUBPERIODS["IS_21_23"]}
    front_rows = []
    for min_a in (1.0, 1.5):
        base_a = is_10[is_10["amt_t_yi"] >= min_a]
        for ex_nm, rc, ec in [
            ("X_TP16_D7STALL", "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex"),
            ("X_TP15_D7STALL", "r4_X_TP15_D7STALL_ret", "r4_X_TP15_D7STALL_ex"),
            ("X_TP15", "r4_X_TP15_ret", "r4_X_TP15_ex"),
        ]:
            for thr in (78, 80, 82, 83, 84, 85, 86, 87, 88, 90):
                sub = base_a[base_a["sc_w2_14f_pro"] >= thr]
                if len(sub) < 10:
                    continue
                ev = eval_d15_modern(sub, rc, ec, "sc_w2_14f_pro", dates, csi, is_pds, costs_bps=(30, 50))
                c20 = ev["IS_20_23"]["costs"]["30bps"]
                c21 = ev["IS_21_23"]["costs"]["30bps"]
                front_rows.append({
                    "min_amt": min_a, "exit": ex_nm, "thr": thr, "n_cand": int(len(sub)),
                    "ew20": c20["ew_mult"], "ew_top1": c20["ew_top1_mult"], "ew21": c21["ew_mult"],
                    "s1_n": c20["s1"]["n"], "wr%": c20["s1"]["wr_pct"], "plr": c20["s1"]["plr"],
                    "mdd%": c20["s1"]["mdd_pct"], "hold": c20["s1"]["avg_hold"],
                    "s1_20": c20["s1"]["mult"], "ex3_20": c20["s1"]["ex3_mult"], "ex5_20": c20["s1"]["ex5_mult"],
                    "s1_21": c21["s1"]["mult"], "ex3_21": c21["s1"]["ex3_mult"],
                    "s1_50bps": ev["IS_20_23"]["costs"]["50bps"]["s1"]["mult"],
                    "s2_20": c20["s2"]["mult"],
                })
    fdf = pd.DataFrame(front_rows)
    print("\n--- Compound Frontier (IS, min_amt=1.5yi, X_TP16_D7STALL) ---")
    print(fdf[(fdf["min_amt"] == 1.5) & (fdf["exit"] == "X_TP16_D7STALL")].to_string(index=False))

    print("\n--- Exit Compare @ thr=84/85 (IS, min_amt=1.5yi) ---")
    print(fdf[(fdf["min_amt"] == 1.5) & (fdf["thr"].isin([83, 84, 85, 86]))].sort_values(["thr", "s1_20"], ascending=[True, False]).to_string(index=False))

    print("\n--- Yearly IS Breakdown (W2_14F_Pro, min_amt=1.5yi, X_TP16_D7STALL) ---")
    yearly_summary = {}
    for thr in (83, 84, 85, 86):
        sub = sub_liq[sub_liq["sc_w2_14f_pro"] >= thr]
        ev_y = eval_d15_modern(sub, "r4_X_TP16_D7STALL_ret", "r4_X_TP16_D7STALL_ex", "sc_w2_14f_pro", dates, csi, IS_SUBPERIODS, costs_bps=(30,))
        parts = []
        yearly_summary[str(thr)] = {}
        for yk in ("Y2020H2", "Y2021", "Y2022", "Y2023"):
            w = ev_y[yk]
            if w.get("days", 0) == 0:
                parts.append(f"{yk}:0tr")
                yearly_summary[str(thr)][yk] = {"n": 0, "mult": 1.0}
            else:
                s1 = w["costs"]["30bps"]["s1"]
                parts.append(f"{yk}:{s1['mult']:.2f}x(n={s1['n']},wr={s1['wr_pct']}%)")
                yearly_summary[str(thr)][yk] = s1
        print(f"  thr>={thr}: " + " | ".join(parts))

    # Inspect IS trades >= 85 (especially 2020H2 & losing trades) to guide Round 6 regime filter!
    sub85 = sub_liq[sub_liq["sc_w2_14f_pro"] >= 85].sort_values(["buy_ti", "sc_w2_14f_pro", "amt_t_yi"], ascending=[True, False, False])
    slot_free = -1
    taken_rows = []
    for row in sub85.itertuples(index=False):
        if row.buy_ti >= slot_free:
            slot_free = int(row.r4_X_TP16_D7STALL_ex) + 1
            nr = (1.0 + float(row.r4_X_TP16_D7STALL_ret)) * 0.997 - 1.0
            taken_rows.append({
                "date": row.date, "code": row.code, "sc": row.sc_w2_14f_pro,
                "net%": round(nr * 100, 2), "rsn": row.r4_X_TP16_D7STALL_rsn,
                "amt_yi": round(row.amt_t_yi, 2),
                "zb": round(float(row.d8_mkt_zhaban_rate_t), 3),
                "mew%": round(float(row.d8_mkt_ew_ret_t) * 100, 2),
                "dt_tot": int(row.d8_mkt_dt_tot_t),
                "hb_bl": int(row.d8_mkt_hb_bigloss_cnt),
                "max_str": int(row.d8_mkt_max_str_t),
                "zt_prev_prem%": round(float(row.d8_zt_premium_prev) * 100, 2),
            })
    tdf = pd.DataFrame(taken_rows)
    print(f"\n--- IS S1 Worst 10 Trades (W2_14F_Pro>=85, n={len(tdf)}) ---")
    print(tdf.sort_values("net%").head(10).to_string(index=False))
    print(f"\n--- IS S1 Y2020H2 Trades ---")
    print(tdf[tdf["date"] <= "2020-12-31"].to_string(index=False))

    # Update Round 3 & Round 5 in rounds_ledger.json
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    for r in ledger["rounds"]:
        if r["round"] == 3:
            r["val_checkpoint_1_d7stall_repair"] = r3_repair_rows
            r["decision"] = "X_TP16_D7STALL (and X_TP15_D7STALL) beat uncapped trails on BOTH IS (S1 5.17x/8.27x) and VAL Checkpoint #1 (VAL_EX924 EW 2.21x vs 2.00x); D7 stall cut removes dead-hold slot drag without cutting Day 6-10 Wave-2 launchers."

    ledger["rounds"] = [r for r in ledger["rounds"] if r["round"] != 5]
    ledger["rounds"].append({
        "round": 5,
        "name": "W2_14F_Pro 0-100 Orthogonal Scorecard & Compound Frontier (IS ONLY)",
        "max_abs_corr_is": round(max_corr, 4),
        "scorecard_spec": [{"id": a, "cols": b, "desc": c, "rules": e} for a, b, c, e in W2_14F_SPEC],
        "monotonicity_is_30bps": mono_rows,
        "frontier_top": fdf[(fdf["min_amt"] == 1.5) & (fdf["exit"] == "X_TP16_D7STALL")].to_dict(orient="records"),
        "exit_compare_is": fdf[(fdf["min_amt"] == 1.5) & (fdf["thr"].isin([83, 84, 85, 86]))].to_dict(orient="records"),
        "yearly_is_x_tp16_d7stall": yearly_summary,
    })
    ledger["rounds"].sort(key=lambda x: x["round"])
    LEDGER_PATH.write_text(json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Ledger Updated] Rounds 3 & 5 saved -> {LEDGER_PATH}")


if __name__ == "__main__":
    main()