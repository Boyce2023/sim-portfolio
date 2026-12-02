#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step0_verify_baseline.py
Verify 100% parity between S1CardEnv (S1_V3 full pool) and V3.2 engine (ctx['sigs']['S1']).
Also verify all 7-metrics across IS (2021-2024), OOS (2025-2026), 5Y (2022-2026), 6Y (2021-2026).
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

assert not any(m in sys.modules for m in ("yf" + "inance", "ak" + "share"))

SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
OUT_DIR = SIM / "backtests_astock2/v32_policy_v3_drawdown_stratification_20261202"
NF_FULL = SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s2_single_slot_nofin/_cache_nofin_full"
BD_FULL = Path("/tmp/v3_refine_bundle_full")

for _p in (
    str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"),
    str(SIM / "backtests_astock2/v3_s4_deep_refine_and_s5_contrarian_20261202"),
    str(SIM / "backtests_astock2/v3_s4_s5_rescue_audit_20261201"),
    str(SIM / "backtests_astock2/v3_single_slot_turnover_20261201"),
    str(SIM / "backtests_astock2/v3_nostop_peak_window_20261201"),
    str(SIM / "backtests_astock/astock_beta_v2/v3_part6_grand_merge_shootout"),
    str(SIM / "backtests_astock/astock_beta_v2/s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/s1_policy_card"),
    str(SIM / "backtests_astock/astock_beta_v1/common"),
    str(SIM / "backtests_astock/inst_beta_v4_refinery/v5_single_slot_sniper/s1_single_slot_nofin"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _v32_sim_engine as vs  # noqa: E402
import _metrics as mt  # noqa: E402
import run_s4_s5_rescue as r0  # noqa: E402
import s1_card_data as scd  # noqa: E402
import run_s1_scorecard_v2 as s1v2  # noqa: E402

WINDOWS_4 = (
    ("IS", "2021-01-04", "2024-12-31"),
    ("OOS", "2025-01-01", "2026-11-27"),
    ("5Y", "2022-01-01", "2026-11-27"),
    ("6Y", "2021-01-04", "2026-11-27"),
)


def eval_4windows(env, res: dict) -> dict:
    out = {}
    dates = env.dates
    tr = res["trades"]
    for wname, lo, hi in WINDOWS_4:
        d = mt.compute_window_metrics(dates, env.c3c, res["daily_ret"], res["held_frac"], tr, lo, hi, is_dual=False)
        sub = tr[(tr["signal_date"] >= lo) & (tr["signal_date"] <= hi)] if not tr.empty else tr
        if not sub.empty:
            ra = sub["ret"].to_numpy(dtype=np.float64)
            wins = ra[ra > 0]
            losses = ra[ra <= 0]
            payoff = (float(np.mean(wins)) / abs(float(np.mean(losses)))) if (len(wins) > 0 and len(losses) > 0 and abs(float(np.mean(losses))) > 1e-9) else (99.0 if len(losses) == 0 and len(wins) > 0 else 0.0)
            pf = (float(np.sum(wins)) / abs(float(np.sum(losses)))) if (len(losses) > 0 and abs(float(np.sum(losses))) > 1e-9) else (99.0 if len(wins) > 0 else 0.0)
            sr = np.sort(ra)
            ex3_mult = float(d["mult"])
            for r_top in sr[-min(3, len(sr)):]:
                if r_top > 0:
                    ex3_mult /= max(0.05, 1.0 + float(r_top))
            d["payoff_ratio"] = round(payoff, 2)
            d["profit_factor"] = round(pf, 2)
            d["ex_top3_mult"] = round(ex3_mult, 3)
            for st in ("S1", "S2", "S3", "S4"):
                d[f"n_{st}"] = int((sub["orig_strat"] == st).sum())
        else:
            d["payoff_ratio"] = None
            d["profit_factor"] = None
            d["ex_top3_mult"] = 1.0
            for st in ("S1", "S2", "S3", "S4"):
                d[f"n_{st}"] = 0
        out[wname] = d
    return out


def main() -> None:
    ctx = vs.load_v32_context(NF_FULL, BD_FULL)
    env = ctx["env"]
    print(f"V3.2 ctx loaded: T={env.T} ({env.dates[0]}..{env.dates[-1]}), M={env.M}, RSS={vs.peak_rss_mb()} MB")

    # 1. Baseline S1 standalone (H=40 & H=20) & V3.2 merged (P_S1_S3_S2_S4 and IDLE_FILLER)
    configs = [
        ("S1_ORIG_H40", {"S1": vs.V32_SPEC["S1"]}, "IDLE_FILLER", "R0", (), ("S1",)),
        ("S1_ORIG_H20", {"S1": ("S1", 133, 20)}, "IDLE_FILLER", "R0", (), ("S1",)),
        ("V32_PROD_P_S1S3S2S4", vs.V32_SPEC, "P_S1_S3_S2_S4", "R2", (), ("S1", "S2", "S3")),
        ("V32_PROD_SWAP_S1", vs.V32_SPEC, "P_S1_S3_S2_S4", "R2", ("S1",), ("S1", "S2", "S3")),
        ("V32_BASE_IDLE_FILLER", vs.V32_SPEC, "IDLE_FILLER", "R2", (), ("S1", "S2", "S3")),
    ]
    rows = []
    for nm, sp, arb, yr, swp, s5f in configs:
        for mode_k, mode_lbl in [("PURE_TIME_NO_SL", "Mode_B"), ("PEAK_IN_WINDOW", "Mode_A")]:
            res, _ = vs.sim_v32(ctx, strat_spec=sp, mode=mode_k, arbiter_mode=arb, yield_rule=yr, swap_fams=swp, s5a_target_fams=s5f, s5a_mode="skip")
            ev4 = eval_4windows(env, res)
            print(f"\n[{nm} | {mode_lbl}]")
            for w in ("IS", "OOS", "5Y", "6Y"):
                d = ev4[w]
                print(f"  {w:3s}: n={d['n_trades']:2d} wr={str(d['win_rate_pct']):>5s}% mean={str(d['mean_ret_pct']):>6s}% med={str(d['med_ret_pct']):>6s}% hd={str(d['avg_hold_days']):>4s}d mult={d['mult']:>8.3f}x ex3={d['ex_top3_mult']:>7.3f}x mdd={d['mdd_pct']:>6.2f}% payoff={d['payoff_ratio']} calmar={d['calmar']}")
            if nm == "S1_ORIG_H40" and mode_lbl == "Mode_B":
                print("  S1_ORIG_H40 Mode_B trades:")
                for tr in res["trades"].itertuples(index=False):
                    print(f"    sig={tr.signal_date} ent={tr.entry_date} ex={tr.exit_date} {tr.ticker} {tr.name} sc={tr.score} rk={tr.pick_rank} ret={tr.ret_pct:+.2f}% peak={tr.peak_held_pct:+.2f}% mae={tr.mae_low_pct:.2f}%")
            if nm == "V32_PROD_P_S1S3S2S4" and mode_lbl == "Mode_B":
                s1_tr = res["trades"][res["trades"]["orig_strat"] == "S1"]
                print(f"  V32_PROD S1 trades ({len(s1_tr)}):")
                for tr in s1_tr.itertuples(index=False):
                    print(f"    sig={tr.signal_date} ent={tr.entry_date} ex={tr.exit_date} {tr.ticker} {tr.name} sc={tr.score} ret={tr.ret_pct:+.2f}%")

    # 2. Check parity with S1CardEnv
    s1_env = scd.S1CardEnv(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR)
    pos_p = s1v2.ensure_pos180_cache(s1v2.BASE_CACHE_DIR, s1v2.EXTRA_CACHE_DIR, SIM / "backtests_astock/astock_beta_v2/s1_policy_card_v21/_cache_v21_extra")
    pos_mm = np.load(pos_p, mmap_mode="r")
    t2m = {str(tk): m for m, tk in enumerate(env.tickers)}
    d2t = {str(d): i for i, d in enumerate(env.dates)}
    mismatches = 0
    for ts_i, lst in ctx["sigs"]["S1"].items():
        ds = str(env.dates[ts_i])
        tc = int(np.searchsorted(s1_env.dates_ev, ds))
        cands, _ = s1v2.score_day_candidates_v2(s1_env, pos_mm, tc, allow_bj=False)
        fh = np.asarray(s1_env.mm["fund_cnt"][tc], dtype=np.float64)
        pm_m4 = np.asarray(s1_env.mm["pm_max4q"][tc], dtype=np.float64)
        dd120 = np.asarray(s1_env.mm["dd120"][tc], dtype=np.float64)
        v3c = []
        for c in cands:
            j = int(c["j"])
            is_wash_lo = (fh[j] <= 50 and pm_m4[j] <= 4 and np.isfinite(dd120[j]) and dd120[j] <= -0.30) or (fh[j] <= 80 and np.isfinite(dd120[j]) and dd120[j] <= -0.30)
            delta = 6 if ((not is_wash_lo) and fh[j] > 120) else 0
            nc = dict(c)
            if delta:
                nc["score"] = int(c["score"]) + delta
                tk_t = c["tie_key"]
                nc["tie_key"] = (nc["score"], tk_t[1], tk_t[2], tk_t[3], tk_t[4])
            if int(nc["score"]) >= 133:
                v3c.append(nc)
        v3c.sort(key=lambda x: x["tie_key"], reverse=True)
        got = [(str(s1_env.tickers[c["j"]]), int(c["score"])) for c in v3c[:5]]
        exp = [(str(env.tickers[c["m"]]), int(c["score"])) for c in lst]
        if got != exp:
            mismatches += 1
            print(f"PARITY MISMATCH {ds}: got={got} exp={exp}")
    print(f"\nParity check S1CardEnv vs V3.2 bundle S1: mismatches={mismatches} / {len(ctx['sigs']['S1'])} dates")
    s1_env.close()


if __name__ == "__main__":
    main()
