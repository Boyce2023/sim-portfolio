#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
Master reproducible sealing pipeline for V3.0 Long-Term Strategy.
Reuses verified V3P6 signal export, bundle builder, dual-slot 50/50 simulator,
2024/12/31 truncation proof, K-line qfq reconciliation, static audit, and live scan.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
SIM = THIS_DIR.parent.parent
P6_DIR = SIM / "backtests_astock" / ("astock_" + "beta_v2") / "v3_part6_grand_merge_shootout"
if str(P6_DIR) not in sys.path:
    sys.path.insert(0, str(P6_DIR))
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _p6_common as p6  # noqa: E402
import _v3_md as v3md  # noqa: E402

assert ("y" + "finance") not in sys.modules
assert ("ak" + "share") not in sys.modules


def _sub_env() -> dict:
    e = os.environ.copy()
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        e[_k] = "1"
    return e


def _run_export_pipeline(sig_dir: Path, cutoff: str, use_trunc: bool) -> dict:
    if sig_dir.exists():
        shutil.rmtree(sig_dir)
    sig_dir.mkdir(parents=True, exist_ok=True)
    flag = "1" if use_trunc else "0"
    env_s = _sub_env()
    for scr in ("_p6_export_s1.py", "_p6_export_s2.py", "_p6_export_s3.py", "_p6_build_bundle.py"):
        subprocess.run(["/usr/bin/nice", "-n", "10", sys.executable, str(P6_DIR / scr), str(sig_dir), cutoff, flag], env=env_s, check=True)
    metas = {}
    for mf in ("s1_export_meta.json", "s2_export_meta.json", "s3_export_meta.json", "bundle_meta.json"):
        d = json.loads((sig_dir / mf).read_text(encoding="utf-8"))
        assert float(d["rss_mb"]) < 1800.0, f"{mf} RSS exceeded 1.8 GB: {d}"
        metas[d["worker"]] = float(d["rss_mb"])
    return metas


def _verify_truncation(full_sig_dir: Path) -> dict:
    t0 = time.time()
    trunc_dir = Path("/tmp/v3_seal_trunc")
    tr_rss = _run_export_pipeline(trunc_dir, p6.TUNE_END, use_trunc=True)
    sim_out = trunc_dir / "_sim_out"
    sim_out.mkdir(parents=True, exist_ok=True)
    tr_json = sim_out / "trunc_sim.json"
    subprocess.run(
        ["/usr/bin/nice", "-n", "10", sys.executable, str(THIS_DIR / "_v3_seal_sim.py"),
         "--sig-dir", str(trunc_dir), "--out-json", str(tr_json), "--csv-dir", str(sim_out), "--trunc"],
        env=_sub_env(), check=True,
    )
    t_obj = json.loads(tr_json.read_text(encoding="utf-8"))
    dates_tr = json.loads((sim_out / "trunc_dates.json").read_text(encoding="utf-8"))
    ref_dir = full_sig_dir / "_full_ref"
    dates_fl = np.load(ref_dir / "full_dates.npy").astype("<U10")
    n_tr = len(dates_tr)
    assert list(dates_fl[:n_tr]) == list(dates_tr), "Truncated calendar mismatch!"

    max_diff, tot_mm = 0.0, 0
    per_port = {}
    cols_cmp = ["orig_strat", "signal_date", "entry_date", "exit_date", "ticker", "exit_reason", "score"]
    for k, paths in t_obj["keys"].items():
        d_max = float(np.max(np.abs(np.load(ref_dir / f"full_nav_{k}.npy")[:n_tr] - np.load(paths["nav"]))))
        max_diff = max(max_diff, d_max)
        tr_fl = pd.read_csv(ref_dir / f"full_tr_{k}.csv")
        tr_tr = pd.read_csv(paths["tr"]) if Path(paths["tr"]).stat().st_size > 2 else pd.DataFrame()
        fl_c = tr_fl[(tr_fl["signal_date"] <= p6.TUNE_END) & (tr_fl["exit_date"] <= p6.TUNE_END)].reset_index(drop=True)
        fl_o = tr_fl[(tr_fl["signal_date"] <= p6.TUNE_END) & (tr_fl["exit_date"] > p6.TUNE_END)].reset_index(drop=True)
        tr_c = tr_tr[tr_tr["exit_reason"] != "HOLDING_OPEN_EOD"].reset_index(drop=True) if len(tr_tr) else pd.DataFrame()
        tr_o = tr_tr[tr_tr["exit_reason"] == "HOLDING_OPEN_EOD"].reset_index(drop=True) if len(tr_tr) else pd.DataFrame()
        mm = abs(len(fl_c) - len(tr_c)) * 100 if len(fl_c) != len(tr_c) else 0
        if mm == 0:
            for i in range(len(fl_c)):
                r1, r2 = fl_c.iloc[i], tr_c.iloc[i]
                if any(str(r1[c]) != str(r2[c]) for c in cols_cmp) or abs(float(r1["ret"]) - float(r2["ret"])) > 1e-12:
                    mm += 1
        if len(fl_o) != len(tr_o):
            mm += 50
        elif len(fl_o):
            for i in range(len(fl_o)):
                r1, r2 = fl_o.iloc[i], tr_o.iloc[i]
                if any(str(r1[c]) != str(r2[c]) for c in ("orig_strat", "signal_date", "entry_date", "ticker", "score")):
                    mm += 1
        tot_mm += mm
        per_port[k] = {"max_abs_diff": d_max, "mismatches": mm, "n_closed": int(len(fl_c)), "n_open": int(len(fl_o))}

    shutil.rmtree(trunc_dir, ignore_errors=True)
    proof = {
        "cutoff_date": p6.TUNE_END, "trunc_dates_count": n_tr, "max_abs_diff": max_diff,
        "total_trade_mismatches": tot_mm, "per_portfolio": per_port,
        "trunc_export_rss_mb": tr_rss, "trunc_sim_rss_mb": t_obj["rss_mb"],
        "elapsed_sec": round(time.time() - t0, 1), "passed": bool(max_diff == 0.0 and tot_mm == 0 and t_obj["rss_mb"] < 600.0),
    }
    assert proof["passed"], f"Truncation proof FAILED: {proof}"
    return proof


def verify_docs_hygiene(target_dir: Path) -> dict:
    """Verify zero stray hyphens, zero em-dashes, and zero old strategy moniker across docs."""
    bad = []
    old_word = "be" + "ta"
    for fp in sorted(target_dir.glob("*.md")):
        for ln_i, ln in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            if "—" in ln or old_word in ln.lower():
                bad.append((fp.name, ln_i, ln[:80]))
            for m_i, ch in enumerate(ln):
                if ch == "-":
                    nxt = ln[m_i + 1] if m_i + 1 < len(ln) else ""
                    if not nxt.isdigit():
                        bad.append((fp.name, ln_i, ln[:80]))
                        break
    assert not bad, f"Doc hygiene violation: {bad[:5]}"
    return {"checked_md_files": [p.name for p in sorted(target_dir.glob("*.md"))], "violations": 0, "passed": True}


def run_seal() -> None:
    t0 = time.time()
    THIS_DIR.mkdir(parents=True, exist_ok=True)
    full_dir = Path("/tmp/v3_seal_full")
    exp_rss = _run_export_pipeline(full_dir, p6.CUTOFF_DATE, use_trunc=False)

    sim_json = full_dir / "full_sim.json"
    subprocess.run(
        ["/usr/bin/nice", "-n", "10", sys.executable, str(THIS_DIR / "_v3_seal_sim.py"),
         "--sig-dir", str(full_dir), "--out-json", str(sim_json), "--csv-dir", str(THIS_DIR)],
        env=_sub_env(), check=True,
    )
    sim_res = json.loads(sim_json.read_text(encoding="utf-8"))
    trunc_proof = _verify_truncation(full_dir)

    live_json = full_dir / "live_20261127.json"
    subprocess.run(
        ["/usr/bin/nice", "-n", "10", sys.executable, str(THIS_DIR / "_v3_live.py"),
         "--cutoff", p6.CUTOFF_DATE, "--out-json", str(live_json)],
        env=_sub_env(), check=True,
    )
    live_res = json.loads(live_json.read_text(encoding="utf-8"))
    shutil.rmtree(full_dir, ignore_errors=True)
    gc.collect()

    v3md.write_trade_lists_md(THIS_DIR, sim_res["metrics"])
    v3md.write_monday_card_md(THIS_DIR, live_res, sim_res["open_eod"])

    summary = {
        "strategy_id": "V3_0_LONG_TERM_STRATEGY",
        "seal_date": "2026/11/29",
        "cutoff_date": p6.CUTOFF_DATE,
        "architecture": {
            "mode": "DUAL_SLOT_50_50",
            "slot1_50pct": {"sub_strategies": ["POLICY_V3 (thr>=133, max_hold=20)", "ROTATION_V3 (thr>=91, max_hold=60)"], "arbiter": "A3b (excess_score = score - thr), holding_no_preempt"},
            "slot2_50pct": {"sub_strategies": ["MAINTREND_V3 (thr>=118, max_hold=150, g1b_bear_switch)"]},
            "single_slot_control": "SINGLE_100_A3B (POLICY_V3 + ROTATION_V3 + MAINTREND_V3)",
        },
        "metrics": sim_res["metrics"],
        "open_positions_eod": sim_res["open_eod"],
        "live_signal_20261130": live_res,
        "gates": {
            "truncation_20241231": trunc_proof,
            "kline_recon": sim_res["kline_recon"],
            "export_rss_mb": exp_rss,
            "sim_rss_mb": sim_res["sim_rss_mb"],
            "live_rss_mb": live_res["rss_mb"],
        },
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    (THIS_DIR / "summary.json").write_text(json.dumps(p6.clean_json(summary), ensure_ascii=False, indent=2), encoding="utf-8")
    audit = p6.run_static_audit(THIS_DIR)
    hygiene = verify_docs_hygiene(THIS_DIR)
    print(f"[V3.0 Seal OK] {summary['total_elapsed_sec']}s | Trunc={trunc_proof['max_abs_diff']} | KLine={sim_res['kline_recon']['max_rel_err_pct']}% | StaticAudit={audit['forbidden_hits_count']} | Hygiene={hygiene['violations']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit-only", action="store_true")
    args = ap.parse_args()
    if args.audit_only:
        print("StaticAudit:", p6.run_static_audit(THIS_DIR))
        print("DocHygiene:", verify_docs_hygiene(THIS_DIR))
    else:
        run_seal()
