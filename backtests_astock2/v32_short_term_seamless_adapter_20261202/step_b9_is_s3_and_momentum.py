#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b9_is_s3_and_momentum.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC) check of S3 (and S1/S4) relaxed thresholds,
20cm-only vs all-board, G1B gate on/off, and d=0..2 entry offsets inside REAL V23 C_STRICT sim at 120 bps.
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
BD_TRUNC = Path("/tmp/v3_refine_bundle_trunc")
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_overnight_grand_audit_20261202"))
sys.path.insert(0, str(SIM / "backtests_astock2/v32_midday_extension_audit_20261202"))

import _adapter_sim_core as core  # noqa: E402
import _midday_helpers as mh  # noqa: E402
import _v32_sim_engine as vs  # noqa: E402


def main() -> None:
    t0 = time.time()
    ctx = vs.load_v32_context(mh.r0.NF_TRUNC, BD_TRUNC, cutoff_str="2024-12-31")
    v3_env = ctx["env"]
    # Also inspect raw s3_c_sigs.parquet to see if scores < 118 are stored!
    s3_parq = pd.read_parquet(BD_TRUNC / "s3_c_sigs.parquet")
    print("s3_c_sigs.parquet shape:", s3_parq.shape, "cols:", list(s3_parq.columns))
    print("s3_c_sigs score quantiles:", s3_parq["score"].quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]).to_dict())

    env = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    v3_dates = [str(d) for d in v3_env.dates]
    v3_d2t = {d: i for i, d in enumerate(v3_dates)}

    # Check how many signals exist in ctx['sigs']['S3'] on IS C_STRICT days
    is_c_dates = {env["cal"][t] for t in range(1, env["T"] - 1) if env["c_strict_mask"][t]}
    rows_check = []
    for thr in (85, 90, 95, 100, 105, 110, 114, 118):
        for only_20cm in (False, True):
            for max_d in (0, 1, 2):
                for gap_hi in (0.03, 0.05):
                    if gap_hi == 0.05 and (only_20cm or max_d != 0):
                        continue
                    picks: dict[int, list[dict]] = {}
                    for ts, lst in ctx["sigs"]["S3"].items():
                        ent_t_v3 = ts + 1
                        if ent_t_v3 >= v3_env.T:
                            continue
                        for c in lst:
                            if int(c["score"]) < thr:
                                continue
                            if ctx["v3_tags"].get((ts, c["m"]), {}).get("s5a_strict", False):
                                continue
                            tk = str(v3_env.tickers[c["m"]])
                            c6 = str(v3_env.codes[c["m"]]).zfill(6)
                            if only_20cm and not c6.startswith(("300", "301", "688", "689")):
                                continue
                            j_ad = env["c2j"].get(c6, -1)
                            if j_ad < 0:
                                continue
                            for d in range(max_d + 1):
                                if ent_t_v3 + d >= v3_env.T:
                                    break
                                ds = v3_dates[ent_t_v3 + d]
                                if ds not in is_c_dates:
                                    continue
                                t_ad = env["d2i"].get(ds, -1)
                                if t_ad < 0:
                                    continue
                                if not (env["ht"][t_ad, j_ad] and env["buy_d"][t_ad, j_ad] and env["ao"][t_ad, j_ad] > 0):
                                    continue
                                op_g = float(env["op_ret"][t_ad, j_ad]) if np.isfinite(env["op_ret"][t_ad, j_ad]) else 0.0
                                if not (-0.04 <= op_g <= gap_hi):
                                    continue
                                picks.setdefault(t_ad, []).append({
                                    "j": j_ad, "code": c6, "name": str(c.get("name", c6)),
                                    "strat": f"S3_T{thr}", "score": float(c["score"]) - d * 0.1,
                                })
                    if len(picks) < 2:
                        continue
                    for t_k in picks:
                        picks[t_k].sort(key=lambda x: -x["score"])
                    sr = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=120)
                    ev = core.eval_adapter_metrics(env, sr)
                    wis = ev["windows"]["IS_21_24"]
                    rows_check.append({
                        "thr": thr, "20cm": only_20cm, "max_d": max_d, "gap": gap_hi,
                        "n_ad": wis["n_ad"], "fill": ev["empty_filled_pct"], "hold": wis["ad_avg_hold"],
                        "wr": wis["ad_wr_pct"], "mean": wis["ad_mean_pct"], "r_is": wis["ratio_vs_base"],
                        "ex3_is": wis["ratio_ex_top3"], "mdd": wis["mdd_pct"], "missed": ev["n_missed_short"],
                    })
    df = pd.DataFrame(rows_check).sort_values("r_is", ascending=False)
    print("\n[StepB9] S3 Relaxed Thresholds in IS V23 C_STRICT (120 bps):")
    print(df.head(30).to_string(index=False))
    print(f"Elapsed {time.time()-t0:.1f}s | RSS={core.peak_rss_mb()} MB")


if __name__ == "__main__":
    main()
