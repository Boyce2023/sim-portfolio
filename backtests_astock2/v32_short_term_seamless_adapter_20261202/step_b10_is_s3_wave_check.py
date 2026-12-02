#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
step_b10_is_s3_wave_check.py
Strictly IS-only (<= 2024-12-31, NF_TRUNC) test of S3_a/b/c, S1_v3, wave cooldown (0,3,5,8,10d),
20cm filter, and open gap caps inside V23.0 C_STRICT at 120 bps.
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
    env = core.load_adapter_env("V23", cutoff_str="2024-12-31")
    v3_env = ctx["env"]
    v3_dates = [str(d) for d in v3_env.dates]

    # Load s3_a, s3_b, s3_c directly
    s3_variants = {}
    for fn, nm in [("s3_c_sigs.parquet", "S3_C"), ("s3_b_sigs.parquet", "S3_B"), ("s3_a_sigs.parquet", "S3_A")]:
        df = pd.read_parquet(BD_TRUNC / fn)
        s3_variants[nm] = df

    # Build s5a_strict lookup by (entry_date, code6)
    s5a_bad = set()
    for (ts, m), td in ctx["v3_tags"].items():
        if td.get("s5a_strict", False) and (ts + 1) < v3_env.T:
            s5a_bad.add((v3_dates[ts + 1], str(v3_env.codes[m]).zfill(6)))

    rows = []
    for nm, df in s3_variants.items():
        # Filter out s5a_strict and non-buyable
        df = df.copy()
        df["entry_date"] = df["entry_date"].astype(str).str[:10]
        df["code6"] = df["code"].astype(str).str.zfill(6)
        df = df[~df.apply(lambda r: (r["entry_date"], r["code6"]) in s5a_bad, axis=1)]

        for only_20cm in (False, True):
            for gap_hi in (0.03, 0.05):
                for cd in (0, 3, 5, 8, 10):
                    sub = df.copy()
                    if only_20cm:
                        sub = sub[sub["code6"].str.startswith(("300", "301", "688", "689"))]
                    picks: dict[int, list[dict]] = {}
                    for ed, grp in sub.groupby("entry_date"):
                        t_ad = env["d2i"].get(ed, -1)
                        if t_ad < 0 or not env["c_strict_mask"][t_ad]:
                            continue
                        c_list = []
                        for r in grp.sort_values(["score", "rank"], ascending=[False, True]).itertuples(index=False):
                            j_ad = env["c2j"].get(r.code6, -1)
                            if j_ad < 0:
                                continue
                            if not (env["ht"][t_ad, j_ad] and env["buy_d"][t_ad, j_ad] and env["ao"][t_ad, j_ad] > 0):
                                continue
                            op_g = float(env["op_ret"][t_ad, j_ad]) if np.isfinite(env["op_ret"][t_ad, j_ad]) else 0.0
                            if not (-0.04 <= op_g <= gap_hi):
                                continue
                            c_list.append({
                                "j": j_ad, "code": r.code6, "name": str(r.name),
                                "strat": nm, "score": float(r.score),
                            })
                        if c_list:
                            picks[t_ad] = c_list

                    sr = core.simulate_short_slot_overlay(env, picks, entry_mode="C_STRICT", rt_bps=120, cooldown_days=cd)
                    ev = core.eval_adapter_metrics(env, sr)
                    wis = ev["windows"]["IS_21_24"]
                    if wis["n_ad"] < 2:
                        continue
                    rows.append({
                        "var": nm, "20cm": only_20cm, "gap": gap_hi, "cd": cd,
                        "n_ad": wis["n_ad"], "fill": ev["empty_filled_pct"], "hold": wis["ad_avg_hold"],
                        "wr": wis["ad_wr_pct"], "mean": wis["ad_mean_pct"], "r_is": wis["ratio_vs_base"],
                        "ex3_is": wis["ratio_ex_top3"], "mdd": wis["mdd_pct"], "missed": ev["n_missed_short"],
                    })
    out = pd.DataFrame(rows).sort_values("r_is", ascending=False).reset_index(drop=True)
    print(f"[StepB10] IS S3 Variants & Cooldown (120 bps) | elapsed {time.time()-t0:.1f}s:")
    print(out.head(25).to_string(index=False))


if __name__ == "__main__":
    main()
