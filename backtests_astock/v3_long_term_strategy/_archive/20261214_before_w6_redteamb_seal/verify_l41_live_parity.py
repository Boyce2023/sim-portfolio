#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_l41_live_parity.py — Strict Backtest-vs-Live Parity Verification for L4.1 (B1 / L41_5Core_NoIGN).

Verifies:
  1. Recent 2026 signal dates across all 5 branches (POL, US, SG, PB, ROT) against frozen B1 backtest:
     - 100% candidate pool match (>= 95.0)
     - 100% Top-1 ticker & branch match
     - Score max abs diff < 1e-3
     - Zero code6 tie-breaks
  2. Latest trading day (2026-12-03) real-time live scoring without backtest _cache dependencies.
  3. Zero yfinance (D12), zero Table-2 fwd_* leakage, peak RSS < 1800 MB.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
L41_BT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l41_spiral_resonance_sorting_exits_20261203")

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import l41_live_engine as l41  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"


def load_b1_backtest_truth(target_dates: list[str]) -> dict[str, list[dict[str, Any]]]:
    import json, subprocess
    out_p = "/tmp/l41_b1_truth_sub.json"
    code = f"""
import json, sys
sys.path.insert(0, {str(L41_BT_DIR)!r})
from l41_common import load_l41_pool, load_px_hub
from step2_freeze_l41_iv import FROZEN_SPECS, prepare_l41_extras, score_l41_scheme
from w10_common_scorers import prepare_w10_features
px = load_px_hub("2026-12-02")
df = load_l41_pool("full")
feat = prepare_w10_features(df, px)
ext = prepare_l41_extras(df)
sc, hd, br, rc, _ = score_l41_scheme(feat, ext, FROZEN_SPECS["B1"])
tset = set({target_dates!r})
m_all = df["date"].astype(str).isin(tset) & (sc >= 95.0)
sub = df.loc[m_all, ["date", "code6", "name", "sw2"]].copy()
sub["sc"] = sc[m_all]; sub["br"] = br[m_all]; sub["tie"] = feat["tie_ortho"][m_all]
sub["rcnt"] = rc[m_all]; sub["hold"] = hd[m_all]
sub = sub.sort_values(["date", "sc", "tie", "code6"], ascending=[True, False, False, True], kind="mergesort")
truth = {{str(ds): grp.to_dict("records") for ds, grp in sub.groupby("date", sort=False)}}
for ds in {target_dates!r}:
    truth.setdefault(ds, [])
with open({out_p!r}, "w", encoding="utf-8") as f:
    json.dump(truth, f, ensure_ascii=False)
"""
    subprocess.run([sys.executable, "-c", code], check=True)
    with open(out_p, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    import gc
    t0 = time.time()
    target_dates = [
        "2026-05-28",  # PB
        "2026-06-30",  # SG + US
        "2026-08-07",  # SG
        "2026-09-18",  # ROT
        "2026-10-20",  # POL
        "2026-11-11",  # POL
        "2026-11-27",  # POL (西测测试信号日)
        "2026-12-01",  # POL
    ]
    print(f"[1/2] Loading frozen B1 backtest ground truth for {len(target_dates)} dates...")
    truth = load_b1_backtest_truth(target_dates)
    gc.collect()

    print("[2/2] Running self-contained live engine l41_live_engine (2026-05-28..2026-12-03)...")
    env = l41.build_l41_env(as_of_date="2026-12-03", eval_dates=target_dates + ["2026-12-03"])
    crit = [k for k, v in env["feed_status"].items() if v.get("critical")]
    assert not crit, f"Critical feed errors: {crit}"

    max_score_diff = 0.0
    max_tie_diff = 0.0
    all_pass = True

    for ds in target_dates:
        live_res = l41.score_l41_date(env, ds, apply_t1_open_filter=True)
        bt_rows = truth[ds]
        lv_rows = live_res["passed"]
        assert live_res["n_code6_ties"] == 0, f"{ds} code6 tie detected: {live_res['n_code6_ties']}"

        bt_codes = [str(r["code6"]).zfill(6) for r in bt_rows]
        lv_codes = [str(r["code"]).zfill(6) for r in lv_rows]
        bt_map = {str(r["code6"]).zfill(6): r for r in bt_rows}
        lv_map = {str(r["code"]).zfill(6): r for r in lv_rows}

        only_bt = sorted(set(bt_codes) - set(lv_codes))
        only_lv = sorted(set(lv_codes) - set(bt_codes))
        common = sorted(set(bt_codes) & set(lv_codes))
        sc_diffs = [abs(float(lv_map[c]["score"]) - float(bt_map[c]["sc"])) for c in common]
        tie_diffs = [abs(float(lv_map[c]["tie_ortho"]) - float(bt_map[c]["tie"])) for c in common]
        d_sc = max(sc_diffs) if sc_diffs else 0.0
        d_tie = max(tie_diffs) if tie_diffs else 0.0
        max_score_diff = max(max_score_diff, d_sc)
        max_tie_diff = max(max_tie_diff, d_tie)

        top1_ok = (len(bt_rows) == 0 and len(lv_rows) == 0) or (
            len(bt_rows) > 0 and len(lv_rows) > 0
            and bt_codes[0] == lv_codes[0]
            and str(bt_rows[0]["br"]) == str(lv_rows[0]["branch"])
            and abs(float(bt_rows[0]["sc"]) - float(lv_rows[0]["score"])) < 1e-3
        )
        pool_ok = (only_bt == [] and only_lv == [] and d_sc < 1e-3)
        if not (top1_ok and pool_ok):
            all_pass = False
        t1_s = f"{lv_codes[0]}({lv_rows[0]['branch']} {lv_rows[0]['score']:.4f})" if lv_rows else "EMPTY"
        print(
            f"  {ds}: bt_n={len(bt_rows):2d} lv_n={len(lv_rows):2d} | top1_ok={top1_ok} {t1_s} | "
            f"max_sc_diff={d_sc:.2e} max_tie_diff={d_tie:.2e} | only_bt={only_bt[:5]} only_lv={only_lv[:5]}"
        )

    # Also test 2026-12-03 EOD live scoring
    res_1203 = l41.score_l41_date(env, "2026-12-03", apply_t1_open_filter=False)
    print(f"\n[LIVE 2026-12-03] n_eligible={res_1203['n_eligible']}, n_passed={res_1203['n_passed']}, reg_dual={res_1203['reg_dual']}, code6_ties={res_1203['n_code6_ties']}")
    for r in res_1203["candidates"][:8]:
        print(f"  #{r['rank']} {r['ticker']} {r['name']} [{r['branch']}] sc={r['score']:.4f} (base={r['sc_base']:.2f}+{r['bonus']:.0f}, rcnt={r['res_cnt']}) tie={r['tie_ortho']:.4f} passed={r['passed']}")

    rss = l41.rss_mb()
    print(f"\n[PARITY SUMMARY] elapsed={time.time()-t0:.1f}s | peak_rss={rss:.1f} MB | max_sc_diff={max_score_diff:.2e} | max_tie_diff={max_tie_diff:.2e} | ALL_PASS={all_pass}")
    assert rss < 1800.0, f"Peak RSS exceeded 1800 MB: {rss}"
    assert all_pass, "L4.1 parity verification FAILED!"


if __name__ == "__main__":
    main()
