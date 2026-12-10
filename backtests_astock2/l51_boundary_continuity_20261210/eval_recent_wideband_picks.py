#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Scan recent 1 month (2026-11-05..2026-12-09) using LIVE L5.1 + wideband helper to see exact extra stocks & returns."""
from __future__ import annotations
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
import sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
PROD = ROOT / "sim-portfolio/backtests_astock/v3_long_term_strategy"
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/l51_boundary_continuity_20261210"
if str(PROD) not in sys.path:
    sys.path.insert(0, str(PROD))

import l41_live_engine as l41, l46_rules as l46, l48_attention_rules as l48  # noqa: E402

def main() -> None:
    t0 = time.time()
    env = l41.build_l41_env(as_of_date="2026-12-09", warmup_cal_days=580, allow_live_fetch=False)
    cal = [str(x) for x in env["cal"]]
    aux = l46.build_l46_aux_ctx(env, "2026-12-09")
    l48_ctx = l48.build_l48_ctx("2026-12-09")
    c2j = {str(c).zfill(6): i for i, c in enumerate(env["codes"])}
    T = len(cal)
    scan_dates = [d for d in cal if d >= "2026-10-15"]

    rows = []
    for dt in scan_dates:
        ti = env["d2i"][dt]
        res = l46.score_l46_date(env, dt, apply_t1_open_filter=False, aux=aux, spec=l46.FROZEN_L51_SPEC, l48_ctx=l48_ctx)
        passed = res.get("passed") or []
        l50_m = res.get("l50_meta") or res.get("l48_meta") or {}
        wide = list(l50_m.get("wide_candidates") or [])

        # Also check 09:25 WIDE_POL_GAP (+4.5%..+5.5% on narrow POL >= 105) if ti+1 < T
        narrow_buyable = 0
        if ti + 1 < T:
            for r in passed:
                j = c2j.get(str(r["code"]).zfill(6), -1)
                if j < 0:
                    continue
                op, pc = float(env["ao"][ti + 1, j]), float(env["ac_ff"][ti, j])
                if op > 0 and pc > 0 and bool(env["buyable_open"][ti + 1, j]):
                    gp = (op / pc - 1.0) * 100.0
                    if -2.0 <= gp <= 4.5:
                        narrow_buyable += 1
                    elif str(r.get("branch")) == "POL" and float(r.get("score") or 0) >= 105.0 and 4.5 < gp <= 5.5:
                        wide.append({
                            "code": str(r["code"]).zfill(6), "name": str(r["name"]), "branch": "POL",
                            "score_raw": round(float(r["score"]), 2),
                            "wide_tag": f"POL高开{gp:+.2f}%[宽口径+4.5%至+5.5%]",
                        })

        for w in wide:
            c6 = str(w["code"]).zfill(6)
            j = c2j.get(c6, -1)
            gap_s, ret_now, ret_10d, buy_ok = np.nan, np.nan, np.nan, False
            if j >= 0 and ti + 1 < T:
                op, pc = float(env["ao"][ti + 1, j]), float(env["ac_ff"][ti, j])
                c_end = float(env["ac_ff"][T - 1, j])
                hb = 15 if str(w["branch"]) == "POL" else (20 if str(w["branch"]) == "US" else 10)
                c_h = float(env["ac_ff"][min(ti + 1 + hb, T - 1), j])
                if op > 0 and pc > 0:
                    gap_s = round((op / pc - 1.0) * 100.0, 2)
                    b_o = bool(env["buyable_open"][ti + 1, j])
                    buy_ok = b_o and ((-2.0 <= gap_s <= 4.5) or ("POL高开" in str(w["wide_tag"])))
                    if c_end > 0:
                        ret_now = round((c_end / op - 1.0) * 100.0, 2)
                    if c_h > 0:
                        ret_10d = round((c_h / op - 1.0) * 100.0, 2)
            rows.append({
                "sig_date": dt, "narrow_pass": len(passed), "narrow_buyable": narrow_buyable,
                "narrow_top1": (f"{passed[0]['name']}({passed[0]['score']:.1f})" if passed else "空仓"),
                "br": w["branch"], "code": c6, "name": w["name"], "sc": w["score_raw"],
                "wide_tag": w["wide_tag"], "t1_gap": gap_s, "gap_ok": buy_ok,
                "ret_hold": ret_10d, "ret_to_1209": ret_now,
            })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_DIR / "recent_1m_wideband_picks.csv", index=False)
    print(f"=== RECENT 1-MONTH WIDEBAND PICKS (2026-11-05..12-09): n={len(out_df)} ===")
    if not out_df.empty:
        print(out_df.to_string(index=False))
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
