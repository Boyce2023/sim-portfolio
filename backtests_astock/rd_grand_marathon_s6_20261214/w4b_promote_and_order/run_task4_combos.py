#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_task4_combos.py — Task 4: Exhaustive Tier-2 yield combinations + per-trade yield audit + S5_Plus check."""
from __future__ import annotations

import os, sys, time
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import _w4b_data as wd  # noqa: E402
import _w4b_engine as eng  # noqa: E402
import _w4b_eval as we  # noqa: E402


def _build_inj(specs: list[tuple[pd.DataFrame, str, float]], prev_all: dict[str, str], ice_3d: dict[str, int]) -> pd.DataFrame:
    return pd.concat(
        [wd.make_cand_rows(d, nm, prev_all, ice_3d, is_tier2=True, sub_prio=sp) for d, nm, sp in specs],
        ignore_index=True,
    )


def _audit_yield_trades(env: dict[str, Any], specs: list[tuple[pd.DataFrame, str, float]], combo_name: str, ym: str) -> pd.DataFrame:
    base = env["ctx"]["base"]
    cache, rp, prev_all = env["ctx"]["cache"], base["raw_pit"], base["prev_all"]
    rk = eng.make_w4b_rank_fn()
    inj = _build_inj(specs, prev_all, rp["ice_3d_max"])
    nat_ret_map = {
        (str(r["buy_date"])[:10], str(r["code6"]).zfill(6)): (1.0 + float(r["gross_ret"])) * 0.988 - 1.0
        for d, _, _ in specs for r in d.to_dict("records")
    }
    rows = []
    for ep, df_s5, cal, az in [
        ("M2", cache["v2_p13"], cache["cal_h"], False),
        ("M3", cache["v3_clean"], cache["cal_l"], True),
    ]:
        res = eng.run_w4b_forward_mirror(
            base["assets"], df_s5, inj, env["stk_map"], rk, cal, prev_all, rp["hs300_map"],
            fee_bps=120.0, preempt_bps=30.0, yield_mode=ym, zdjk_fn=base["zdjk_fn"],
            apply_u1_zdjk=az, mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
        )
        ymap = {(ev["dt"], ev["code6"]): ev["to"] for ev in res["yield_events"]}
        t = res["tdf"]
        if t.empty:
            continue
        sub = t[t["is_inj"].fillna(False)]
        for r in sub.to_dict("records"):
            bd, ed, c6 = str(r["buy_date"])[:10], str(r["exit_date"])[:10], str(r["code6"]).zfill(6)
            wy = bool(r.get("was_yielded", False))
            nr = float(r["net_ret"])
            nat = float(nat_ret_map.get((bd, c6), np.nan))
            rows.append({
                "combo": combo_name, "yield_mode": ym, "epoch": ep, "strategy": r["strategy"],
                "buy_date": bd, "exit_date": ed, "exit_hhmm": int(r["exit_hhmm"]),
                "code6": c6, "name": r["name"], "was_yielded": wy,
                "yield_to": ymap.get((ed, c6), "") if wy else "",
                "net_ret_120%": round(nr * 100.0, 2),
                "native_ret_120%": round(nat * 100.0, 2) if np.isfinite(nat) else np.nan,
                "yield_diff_pp": round((nr - nat) * 100.0, 2) if (wy and np.isfinite(nat)) else 0.0,
            })
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    env = wd.load_w4b_env()
    base = env["ctx"]["base"]
    prev_all, ice_3d = base["prev_all"], base["raw_pit"]["ice_3d_max"]
    base_res = we.build_base_res(env)
    v3 = env["v3"]
    s4, c3 = v3["Abn_S4Pure"], v3["Abn_C3"]
    y5_13 = v3["Y5_V3"][v3["Y5_V3"]["t1_mkt_t"] >= 1.3].copy()
    y5_11 = v3["Y5_V3"][v3["Y5_V3"]["t1_mkt_t"] >= 1.1].copy()
    y5_all = v3["Y5_V3"]
    c1_10 = v3["C1_V3"]
    c1_15 = c1_10[c1_10["t1_dt_cnt"] >= 15].copy()
    c1_20 = c1_10[c1_10["t1_dt_cnt"] >= 20].copy()

    combos: list[tuple[str, list[tuple[pd.DataFrame, str, float]]]] = [
        ("T2_S4Pure", [(s4, "S4_Pure", 0.1)]),
        ("T2_C3", [(c3, "C3_A14", 0.1)]),
        ("T2_Y5_GE13T", [(y5_13, "Y5_GE13T", 0.1)]),
        ("T2_Y5_GE11T", [(y5_11, "Y5_GE11T", 0.1)]),
        ("T2_Y5_ALL", [(y5_all, "Y5_ALL", 0.1)]),
        ("T2_C1_DT10", [(c1_10, "C1_DT10", 0.1)]),
        ("T2_C1_DT15", [(c1_15, "C1_DT15", 0.1)]),
        ("T2_C1_DT20", [(c1_20, "C1_DT20", 0.1)]),
        ("T2_S4_gt_C3", [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2)]),
        ("T2_C3_gt_S4", [(c3, "C3_A14", 0.1), (s4, "S4_Pure", 0.2)]),
        ("T2_S4_gt_Y5_GE13T", [(s4, "S4_Pure", 0.1), (y5_13, "Y5_GE13T", 0.2)]),
        ("T2_C3_gt_Y5_GE13T", [(c3, "C3_A14", 0.1), (y5_13, "Y5_GE13T", 0.2)]),
        ("T2_S4_gt_C3_gt_Y5_GE13T", [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2), (y5_13, "Y5_GE13T", 0.3)]),
        ("T2_Y5_GE13T_gt_S4_gt_C3", [(y5_13, "Y5_GE13T", 0.1), (s4, "S4_Pure", 0.2), (c3, "C3_A14", 0.3)]),
        ("T2_S4_gt_Y5_GE13T_gt_C3", [(s4, "S4_Pure", 0.1), (y5_13, "Y5_GE13T", 0.2), (c3, "C3_A14", 0.3)]),
        ("T2_S4_gt_C3_gt_C1DT15", [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2), (c1_15, "C1_DT15", 0.3)]),
        ("T2_S4_gt_C3_gt_Y5_gt_C1DT15", [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2), (y5_13, "Y5_GE13T", 0.3), (c1_15, "C1_DT15", 0.4)]),
        ("T2_S4_gt_C3_gt_Y5_gt_C1DT20", [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2), (y5_13, "Y5_GE13T", 0.3), (c1_20, "C1_DT20", 0.4)]),
        ("T2_S4_gt_C3_gt_C1DT10", [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2), (c1_10, "C1_DT10", 0.3)]),
        ("T2_S4_gt_C3_gt_Y5_gt_C1DT10", [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2), (y5_13, "Y5_GE13T", 0.3), (c1_10, "C1_DT10", 0.4)]),
    ]

    rows: list[dict[str, Any]] = [
        we.eval_w4b_row(env, base_res, "00_S5_BASE", None, yield_mode="plan_A", extra_meta={"combo": "00_S5_BASE"})
    ]
    b_m2, b_p1a, b_m3 = rows[0]["M2_120x"], rows[0]["P1a_120x"], rows[0]["M3_120x"]
    for cname, specs in combos:
        inj = _build_inj(specs, prev_all, ice_3d)
        for ym in ("plan_A", "plan_B"):
            rows.append(we.eval_w4b_row(env, base_res, f"{cname}_{ym}", inj, yield_mode=ym, extra_meta={"combo": cname}))

    df = pd.DataFrame(rows)
    df["M2_lift120%"] = ((df["M2_120x"] / b_m2 - 1.0) * 100.0).round(2)
    df["P1a_lift120%"] = ((df["P1a_120x"] / b_p1a - 1.0) * 100.0).round(2)
    df["M3_lift120%"] = ((df["M3_120x"] / b_m3 - 1.0) * 100.0).round(2)
    df.to_csv(CUR / "w4b_tier2_combo_matrix.csv", index=False)

    # Detailed yielded trade audit for top candidates
    aud_dfs = [
        _audit_yield_trades(env, [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2), (y5_13, "Y5_GE13T", 0.3)], "Abn_gt_Y5_GE13T", "plan_A"),
        _audit_yield_trades(env, [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2), (y5_13, "Y5_GE13T", 0.3)], "Abn_gt_Y5_GE13T", "plan_B"),
        _audit_yield_trades(env, [(s4, "S4_Pure", 0.1), (c3, "C3_A14", 0.2), (y5_13, "Y5_GE13T", 0.3), (c1_15, "C1_DT15", 0.4)], "Abn_gt_Y5_gt_C1DT15", "plan_A"),
    ]
    aud_all = pd.concat(aud_dfs, ignore_index=True)
    aud_all.to_csv(CUR / "w4b_tier2_yield_trades_detail.csv", index=False)
    print(f"[TASK 4 DONE in {time.time()-t0:.1f}s] combo_rows={len(df)} audit_rows={len(aud_all)}")
    cols = ["tag", "M2_lift120%", "P1a_lift120%", "M3_inj_n", "M3_inj_wr", "M3_inj_y_n", "M3_inj_y_wr", "M3_inj_h_wr", "M3_drop", "M3_casc", "M3_120x", "M3_lift120%", "M3_stCasc_120x", "M3_inj_ex1", "M3_inj_ex3", "M3_mdd120", "P3_120x", "P4_120x"]
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
