#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b6_is_deep_refinement.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC) refinement:
  1. Threshold sweep (96..112) & gap band sensitivity on SC_INST_CORE
  2. Test additional IS orthogonal short-hold rules (streak>=1/2, sector breadth, trend/oversold balance)
  3. LOFO (Leave-One-Factor-Out) ablation on IS to verify every rule's net contribution at 120 bps
  4. Inspect exact IS trades & diversity (unique stocks, ex_top3, y22/y23/y24)
ZERO OOS data is touched.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_short_term_seamless_adapter_20261202"
sys.path.insert(0, str(OUT_DIR))
import _adapter_sim_core as core  # noqa: E402


def main() -> None:
    t0 = time.time()
    env = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    nf_dir = env["nf_dir"]
    cal = env["cal"]
    T = env["T"]

    is_c = [t for t in range(1, T - 1) if env["c_strict_mask"][t]]
    t_arr = np.array(is_c, dtype=np.int32)
    nf_dates = np.load(nf_dir / "dates.npy").astype("<U10")
    nf_d2i = {str(d): i for i, d in enumerate(nf_dates)}
    nf_ts = np.array([nf_d2i[cal[t - 1]] for t in t_arr], dtype=np.int32)

    streak_prev = np.zeros(T, dtype=np.int32)
    cur = 0
    for t in range(T):
        streak_prev[t] = cur
        cur = 0 if env["st_busy"][t] else (cur + 1)
    sp_is = streak_prev[t_arr]

    ts_dates = [cal[t - 1] for t in is_c]
    rp = pd.read_parquet(nf_dir / "regime_panel.parquet")
    rp["date"] = rp["date"].astype(str).str[:10]
    rp = rp[rp["date"] <= "2024-12-31"].set_index("date").reindex(ts_dates)
    sw2_ab20 = rp["sw2_ab20_ratio"].fillna(0.0).to_numpy(float)

    _ts = lambda nm, dt=np.float32: np.asarray(np.load(nf_dir / f"{nm}.npy", mmap_mode="r")[nf_ts], dtype=dt)
    ht_ts = _ts("has_trade", bool); trad_ts = _ts("tradable_T", bool); isst_ts = _ts("is_st", bool); gov_ts = _ts("gov_block", bool)
    dl_ts = _ts("days_listed"); cr_ts = _ts("close_raw"); a20_ts = _ts("amt20_yi")
    op_t = env["op_ret"][t_arr]
    base_elig = (
        env["non_bj"][None, :] & ht_ts & trad_ts & (~isst_ts) & (~gov_ts)
        & (dl_ts >= 60) & (cr_ts >= 1.2) & (a20_ts >= 3.0)
        & env["ht"][t_arr] & env["buy_d"][t_arr] & (~env["is_st"][t_arr])
        & np.isfinite(env["ao"][t_arr]) & (env["ao"][t_arr] > 0) & np.isfinite(op_t)
    )

    r1 = _ts("r1"); r5 = _ts("r5"); r20 = _ts("r20"); turn60 = _ts("turn60")
    tmv = _ts("total_mv_yi"); pm_hold = _ts("pm_hold"); fh_cnt = _ts("fh_cnt")
    f_clean = _ts("f_clean_lockup"); f_sw2_dd60 = _ts("f_sw2_dd60"); f_sw1_zt5 = _ts("f_sw1_zt_pct_5d")
    f_sw2_zt5 = _ts("f_sw2_zt_pct_5d"); f_inst = _ts("f_heat_inst_lead"); f_sw2_d20 = _ts("f_sw2_desoe_20d")
    xq5 = _ts("xq_surge_5v60"); upsh1 = _ts("upsh_1d"); amt_r20 = _ts("amt_ratio20")
    ac_ts = _ts("adj_close"); m20_ts = _ts("ma20"); m60_ts = _ts("ma60")
    mkt_up = np.sum(ht_ts & (r1 > 0), axis=1) / np.maximum(np.sum(ht_ts, axis=1), 1)

    # Orthogonal components (discrete integers, zero financials, zero low-vol)
    c_pm = np.where(pm_hold >= 10.0, 14, np.where(pm_hold >= 5.0, 8, np.where(pm_hold >= 2.0, 3, 0)))
    c_fh = np.where(fh_cnt >= 150.0, 8, np.where(fh_cnt >= 60.0, 4, 0))
    c_mv = np.where(tmv >= 500.0, 10, np.where(tmv >= 200.0, 5, 0))
    c_dd = np.where(f_sw2_dd60 <= -0.15, 10, np.where(f_sw2_dd60 <= -0.08, 5, 0))
    c_zt = np.where(f_sw1_zt5 <= 0.008, 6, 0)
    c_r5 = np.where(r5 <= -0.03, 5, np.where(r5 > 0.05, -6, 0))
    c_lk = np.where(f_clean >= 0.7, 6, 0)
    c_tn = np.where(turn60 <= 1.5, 6, np.where(turn60 > 4.0, -8, 0))
    c_gp = np.where(op_t <= 0.0, 4, 0)

    # Extra candidates to test adding (strictly IS!):
    c_sw2_d20 = np.where(f_sw2_d20 <= 0.35, 5, 0)
    c_anti_upsh = np.where(upsh1 <= 0.015, 3, np.where(upsh1 >= 0.04, -5, 0))
    c_r20_cool = np.where((r20 >= -0.15) & (r20 <= 0.05), 4, np.where(r20 > 0.15, -6, 0))

    sc_v1 = (50 + c_pm + c_fh + c_mv + c_dd + c_zt + c_r5 + c_lk + c_tn + c_gp).astype(np.int32)
    sc_v2 = (sc_v1 + c_r20_cool + c_anti_upsh).astype(np.int32)
    # Also test capping pm_hold weight vs pure diversified (so not overly dependent on CATL)
    c_pm_cap = np.where(pm_hold >= 8.0, 10, np.where(pm_hold >= 4.0, 6, np.where(pm_hold >= 1.5, 2, 0)))
    sc_v3_bal = (50 + c_pm_cap + c_fh + c_mv + c_dd + c_zt + c_r5 + c_lk + c_tn + c_gp + c_r20_cool).astype(np.int32)

    def _run(label: str, sc_mat: np.ndarray, thr: int, stk_min: int, gap_lo: float = -0.03, gap_hi: float = 0.015,
             extra_day_mask: np.ndarray | None = None, cap_d: int | None = None, bps: int = 120) -> tuple[dict, dict]:
        gate = base_elig & (op_t >= gap_lo) & (op_t <= gap_hi) & (r20 <= 0.25) & (xq5 < 2.5)
        picks = {}
        for k, t in enumerate(is_c):
            if sp_is[k] < stk_min:
                continue
            if extra_day_mask is not None and not extra_day_mask[k]:
                continue
            mk = gate[k] & (sc_mat[k] >= thr)
            if not mk.any():
                continue
            js = np.flatnonzero(mk)
            ord_i = np.lexsort((-a20_ts[k, js], f_sw2_dd60[k, js], -sc_mat[k, js]))[:3]
            picks[t] = [{"j": int(js[i]), "code": str(env["codes"][js[i]]), "name": str(env["codes"][js[i]]),
                         "strat": label, "score": float(sc_mat[k, js[i]])} for i in ord_i]
        sr = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=bps, max_hold_days=cap_d)
        ev = core.eval_adapter_metrics(env, sr, label)
        wis = ev["windows"]["IS_21_24"]
        tr = sr["ad_trades"]
        row = {
            "label": label, "stk": stk_min, "thr": thr, "bps": bps,
            "n_ad": wis["n_ad"], "uniq": int(tr["code"].nunique()) if not tr.empty else 0,
            "fill": ev["empty_filled_pct"], "hold": wis["ad_avg_hold"],
            "wr": wis["ad_wr_pct"], "mean": wis["ad_mean_pct"], "med": wis["ad_med_pct"],
            "r_is": wis["ratio_vs_base"], "ex3_is": wis["ratio_ex_top3"], "mdd": wis["mdd_pct"],
            "missed": ev["n_missed_short"],
            "y22": ev["windows"].get("Y2022", {}).get("ratio_vs_base", 1.0),
            "y23": ev["windows"].get("Y2023", {}).get("ratio_vs_base", 1.0),
            "y24": ev["windows"].get("Y2024", {}).get("ratio_vs_base", 1.0),
        }
        return row, sr

    rows = []
    # 1. Sweep thresholds & stk_min
    for sc_nm, sc_m, thrs in [
        ("V1_INST", sc_v1, (96, 98, 100, 102, 104, 106, 108, 110)),
        ("V2_COOL", sc_v2, (100, 102, 104, 106, 108, 110, 112)),
        ("V3_BAL",  sc_v3_bal, (96, 98, 100, 102, 104, 106, 108)),
    ]:
        for sm in (1, 2):
            for th in thrs:
                r, _ = _run(f"{sc_nm}_s{sm}_t{th}", sc_m, th, sm, bps=120)
                if r["n_ad"] >= 12:
                    rows.append(r)

    # 2. Check V1 s2 t100 with gap/regime variations & stk=1 + panic/cold market
    for lbl, dm in [
        ("V1_s1_or_panic25_t102", ((sp_is >= 2) | ((sp_is >= 1) & (mkt_up < 0.25)))),
        ("V1_s1_or_coldsw25_t102", ((sp_is >= 2) | ((sp_is >= 1) & (sw2_ab20 < 0.25)))),
        ("V2_s1_or_panic25_t104", ((sp_is >= 2) | ((sp_is >= 1) & (mkt_up < 0.25)))),
        ("V2_s1_or_coldsw25_t104", ((sp_is >= 2) | ((sp_is >= 1) & (sw2_ab20 < 0.25)))),
    ]:
        sc_use = sc_v2 if "V2" in lbl else sc_v1
        th_use = 104 if "t104" in lbl else 102
        r, _ = _run(lbl, sc_use, th_use, 1, extra_day_mask=dm, bps=120)
        rows.append(r)

    df = pd.DataFrame(rows).sort_values("r_is", ascending=False).reset_index(drop=True)
    df.to_csv(OUT_DIR / "step_b6_is_refinement.csv", index=False)
    print(f"[StepB6] Top 25 IS Refined Scorecard Results (120 bps) | elapsed {time.time()-t0:.1f}s:")
    print(df.head(25).to_string(index=False))

    # Print LOFO ablation and trades of top winner (e.g. best balanced r_is with n_ad >= 20 & uniq >= 12)
    cand_df = df[(df["n_ad"] >= 18) & (df["uniq"] >= 10)]
    if not cand_df.empty:
        best = cand_df.iloc[0]
        print(f"\n[StepB6] Best IS Candidate (n>=18, uniq>=10): {best['label']} -> r_is={best['r_is']}, ex3={best['ex3_is']}")
        # Run LOFO on V1_s2_t100 as reference
        print("\n[StepB6] LOFO Ablation on V1_INST (stk=2, thr=100, 120 bps):")
        parts = [
            ("c_pm", c_pm), ("c_fh", c_fh), ("c_mv", c_mv), ("c_dd", c_dd),
            ("c_zt", c_zt), ("c_r5", c_r5), ("c_lk", c_lk), ("c_tn", c_tn), ("c_gp", c_gp),
        ]
        r_full, sr_full = _run("BASE_V1_t100", sc_v1, 100, 2, bps=120)
        print(f"  FULL(100): n={r_full['n_ad']}, uniq={r_full['uniq']}, r120={r_full['r_is']}, ex3={r_full['ex3_is']}")
        for pnm, parr in parts:
            mw = int(round(np.mean(parr[sc_v1 >= 100])))
            r_drop, _ = _run(f"drop_{pnm}", sc_v1 - parr, 100 - mw, 2, bps=120)
            print(f"  drop {pnm:5s} (adj_thr={100-mw:3d}): n={r_drop['n_ad']:2d}, r120={r_drop['r_is']:.4f}, ex3={r_drop['ex3_is']:.4f}")
        print("\n[StepB6] Trades of V1_INST (stk=2, thr=100, 120 bps):")
        print(sr_full["ad_trades"][["entry_date", "exit_date", "hold_days", "code", "score", "ret_pct", "exit_reason"]].to_string(index=False))


if __name__ == "__main__":
    main()
