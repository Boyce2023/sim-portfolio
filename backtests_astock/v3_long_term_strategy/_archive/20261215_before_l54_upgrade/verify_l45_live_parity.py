#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""verify_l45_live_parity.py — Strict Backtest-vs-Live Parity Verification for L4.5 (S3_C2_Rot).

Verifies 8 key 2026 dates (covering M1, A1c, ROT_AvoidDead, and all 5 branches) plus 2026-12-03 EOD:
  - 100% candidate pool match
  - 100% Top-1 ticker, branch, tier, a1c_flag, non_dead match
  - Score max abs diff < 1e-5
  - Zero code6 tie-breaks, peak RSS < 2000 MB
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
L45_BT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/l45_unified_synthesis_20261204")

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import l41_live_engine as l41  # noqa: E402


def load_l45_backtest_truth(target_dates: list[str]) -> dict[str, list[dict[str, Any]]]:
    out_p = "/tmp/l45_s3_truth_sub.json"
    code = f"""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, {str(L45_BT_DIR)!r})
from l45_common import build_l45_bundle
from l45_schemes import apply_l45_scheme, compute_branch_greek_flags
from step1_freeze_l45_iv import FROZEN_L45_SPECS

b = build_l45_bundle("2026-12-02", "full")
sp = FROZEN_L45_SPECS["S3_C2_Rot"]
sc, tier, _ = apply_l45_scheme(b, sp)
df = b["df"]
br = b["br0"]
b_rk = b["def_rk"]
a1c_flag = ((b_rk >= 0.80) & (br != "POL")) | (br == "POL")
gflags = compute_branch_greek_flags(br, b["greeks"], sp["cfg"])

tset = set({target_dates!r})
m_all = df["date"].astype(str).isin(tset) & (sc >= 95.0)
sub = df.loc[m_all, ["date", "code6", "name", "sw2"]].copy()
sub["sc"] = sc[m_all]
sub["tier"] = tier[m_all].astype(int)
sub["a1c_flag"] = a1c_flag[m_all].astype(int)
sub["non_dead"] = gflags["non_dead"][m_all].astype(int)
sub["best_comp_rk"] = b_rk[m_all]
sub["amp20"] = b["greeks"]["amp20"][m_all]
sub["beta_20d"] = b["greeks"]["beta"][m_all]
sub["br"] = br[m_all]
sub["tie"] = b["feat"]["tie_ortho"][m_all]
sub = sub.sort_values(["date", "tier", "sc", "tie", "code6"], ascending=[True, False, False, False, True], kind="mergesort")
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
    t0 = time.time()
    target_dates = [
        "2026-01-08",  # SG + A1c flip (entry 2026-01-09)
        "2026-04-22",  # SG + A1c flip (entry 2026-04-23: 300953 -> 688025)
        "2026-05-06",  # SG + A1c flip (entry 2026-05-07)
        "2026-05-28",  # PB
        "2026-06-30",  # SG + US
        "2026-07-21",  # POL + M1 blocks #1 (300395 -> 300037)
        "2026-09-18",  # ROT + ROT_AvoidDead (non_dead=0, Tier=0)
        "2026-10-20",  # POL + M1 partial filter
    ]
    print(f"[1/2] Loading frozen L4.5 (S3_C2_Rot) backtest truth for {len(target_dates)} dates...")
    truth = load_l45_backtest_truth(target_dates)
    gc.collect()

    print("[2/2] Running self-contained L4.5 live engine (2026-01-08..2026-12-03)...")
    env = l41.build_l41_env(as_of_date="2026-12-03", eval_dates=target_dates + ["2026-12-03"])
    crit = [k for k, v in env["feed_status"].items() if v.get("critical")]
    assert not crit, f"Critical feed errors: {crit}"

    max_sc_diff, max_tie_diff, max_rk_diff = 0.0, 0.0, 0.0
    all_pass = True
    for ds in target_dates:
        lv = l41.score_l45_date(env, ds, apply_t1_open_filter=True)
        bt_rows = truth[ds]
        lv_rows = lv["passed"]
        assert lv["n_code6_ties"] == 0, f"{ds} code6 tie detected: {lv['n_code6_ties']}"

        bt_codes = [str(r["code6"]).zfill(6) for r in bt_rows]
        lv_codes = [str(r["code"]).zfill(6) for r in lv_rows]
        bt_map = {str(r["code6"]).zfill(6): r for r in bt_rows}
        lv_map = {str(r["code"]).zfill(6): r for r in lv_rows}
        only_bt = sorted(set(bt_codes) - set(lv_codes))
        only_lv = sorted(set(lv_codes) - set(bt_codes))
        common = sorted(set(bt_codes) & set(lv_codes))

        d_sc = max((abs(float(lv_map[c]["score"]) - float(bt_map[c]["sc"])) for c in common), default=0.0)
        d_tie = max((abs(float(lv_map[c]["tie_ortho"]) - float(bt_map[c]["tie"])) for c in common), default=0.0)
        d_rk = max((abs(float(lv_map[c]["best_comp_rk"]) - float(bt_map[c]["best_comp_rk"])) for c in common), default=0.0)
        flag_mismatch = [
            c for c in common
            if (int(lv_map[c]["tier"]) != int(bt_map[c]["tier"])
                or int(lv_map[c]["a1c_flag"]) != int(bt_map[c]["a1c_flag"])
                or int(lv_map[c]["non_dead"]) != int(bt_map[c]["non_dead"]))
        ]
        max_sc_diff = max(max_sc_diff, d_sc)
        max_tie_diff = max(max_tie_diff, d_tie)
        max_rk_diff = max(max_rk_diff, d_rk)

        top1_ok = (len(bt_rows) == 0 and len(lv_rows) == 0) or (
            len(bt_rows) > 0 and len(lv_rows) > 0
            and bt_codes[0] == lv_codes[0]
            and str(bt_rows[0]["br"]) == str(lv_rows[0]["branch"])
            and int(bt_rows[0]["tier"]) == int(lv_rows[0]["tier"])
            and abs(float(bt_rows[0]["sc"]) - float(lv_rows[0]["score"])) < 1e-5
        )
        pool_ok = (only_bt == [] and only_lv == [] and d_sc < 1e-5 and not flag_mismatch and bt_codes == lv_codes)
        if not (top1_ok and pool_ok):
            all_pass = False
        t1_s = (
            f"{lv_codes[0]}({lv_rows[0]['branch']} T{lv_rows[0]['tier']} "
            f"a1c={lv_rows[0]['a1c_flag']} nd={lv_rows[0]['non_dead']} sc={lv_rows[0]['score']:.4f})"
        ) if lv_rows else "EMPTY"
        print(
            f"  {ds}: bt_n={len(bt_rows):2d} lv_n={len(lv_rows):2d} | top1_ok={top1_ok} {t1_s} | "
            f"sc_diff={d_sc:.2e} rk_diff={d_rk:.2e} flag_bad={flag_mismatch[:3]} only_bt={only_bt[:3]} only_lv={only_lv[:3]}"
        )

    res_1203 = l41.score_l45_date(env, "2026-12-03", apply_t1_open_filter=False)
    print(f"\n[LIVE 2026-12-03 EOD] mkt_str={res_1203['mkt_has_strong_t4']} n_m1_blk={res_1203['n_m1_blocked']} n_passed={res_1203['n_passed']} ties={res_1203['n_code6_ties']}")
    for r in res_1203["passed"][:5]:
        print(f"  #{r['rank']} {r['ticker']} {r['name']} [{r['branch']}] sc={r['score']:.4f} non_dead={r['non_dead']} amp20={r['amp20']:.4f} beta={r['beta_20d']:.3f}")

    rss = l41.rss_mb()
    print(f"\n[L4.5 PARITY SUMMARY] elapsed={time.time()-t0:.1f}s | peak_rss={rss:.1f} MB | max_sc_diff={max_sc_diff:.2e} | max_rk_diff={max_rk_diff:.2e} | max_tie_diff={max_tie_diff:.2e} | ALL_PASS={all_pass}")
    assert rss < 2000.0, f"Peak RSS exceeded 2000 MB: {rss}"
    assert all_pass, "L4.5 parity verification FAILED!"


if __name__ == "__main__":
    main()
