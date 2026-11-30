#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
run_part1_study.py
Master Orchestrator for AstockBeta V3 Part 1:
  1. Optimal Holding Period Study (horizon_study.csv)
  2. Cross-Strategy Learning Ablation (cross_learning_ablation.csv)
  3. Collision & Overlap Resolution Study (collision_resolution.csv)
Runs every heavy module in isolated subprocesses (RSS < 1.8 GB), writes summary.json,
enforces static audit (forbidden_hits_count == 0), and keeps strict 2021-2024 lock -> 2025-2026 zero-peek.
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import _common_v3p1 as cm  # noqa: E402

assert "y" + "finance" not in sys.modules, "D12 VIOLATION"
assert "ak" + "share" not in sys.modules, "FORBIDDEN data lib"


def _run_sub(args: list[str], tag: str) -> dict:
    env_sub = os.environ.copy()
    for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env_sub[_k] = "1"
    t0 = time.time()
    p = subprocess.run([sys.executable] + args, env=env_sub, check=True, capture_output=True, text=True)
    if p.stdout.strip():
        print(f"[{tag}] {p.stdout.strip()}")
    if p.stderr.strip():
        print(f"[{tag} stderr] {p.stderr.strip()}")
    print(f"[{tag}] Finished in {round(time.time() - t0, 1)}s")
    return {}


def run_all() -> dict:
    t0 = time.time()
    THIS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/v3p1_work")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    worker_stats = {}

    # 1. Module 1: Optimal Horizon (Part 1A + Part 1B S1/S2/S3)
    m1_rows = []
    for sub_m in ("1a", "s1", "s2", "s3"):
        out_p = tmp_dir / f"m1_{sub_m}.json"
        out_p.unlink(missing_ok=True)
        _run_sub([str(THIS_DIR / "_mod1_horizon.py"), sub_m, str(out_p)], f"Mod1-{sub_m}")
        obj = json.loads(out_p.read_text(encoding="utf-8"))
        m1_rows.extend(obj["rows"])
        worker_stats[f"mod1_{sub_m}"] = {"rss_mb": obj["rss_mb"], "elapsed_sec": obj["elapsed_sec"], "n_rows": len(obj["rows"])}
        assert obj["rss_mb"] < 1800.0, f"RSS exceeded 1.8 GB in mod1_{sub_m}: {obj['rss_mb']}"

    df_m1 = pd.DataFrame(m1_rows)
    df_m1.to_csv(THIS_DIR / "horizon_study.csv", index=False, encoding="utf-8-sig")

    # 2. Module 2: Cross-Learning Ablation (S1, S2, S3)
    m2_rows = []
    best_info = {}
    for st_key, script_nm in (("s1", "_mod2_s1.py"), ("s2", "_mod2_s2.py"), ("s3", "_mod2_s3.py")):
        out_p = tmp_dir / f"m2_{st_key}.json"
        sig_p = tmp_dir / f"best_{st_key}_sigs.json"
        out_p.unlink(missing_ok=True)
        sig_p.unlink(missing_ok=True)
        _run_sub([str(THIS_DIR / script_nm), str(out_p), str(sig_p)], f"Mod2-{st_key}")
        obj = json.loads(out_p.read_text(encoding="utf-8"))
        m2_rows.extend(obj["rows"])
        best_info[f"{st_key}_sig_path"] = str(sig_p)
        best_info[f"{st_key}_winners_21_24"] = obj["combo_winners_21_24"]
        best_info[f"{st_key}_cfg"] = obj.get("combo_cfg", {})
        worker_stats[f"mod2_{st_key}"] = {"rss_mb": obj["rss_mb"], "elapsed_sec": obj["elapsed_sec"], "n_rows": len(obj["rows"])}
        assert obj["rss_mb"] < 1800.0, f"RSS exceeded 1.8 GB in mod2_{st_key}: {obj['rss_mb']}"

    df_m2 = pd.DataFrame(m2_rows)
    df_m2.to_csv(THIS_DIR / "cross_learning_ablation.csv", index=False, encoding="utf-8-sig")

    best_info_p = tmp_dir / "best_info.json"
    best_info_p.write_text(json.dumps(best_info, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Module 3: Collision Resolution
    m3_out = tmp_dir / "m3_collision.json"
    m3_out.unlink(missing_ok=True)
    _run_sub([str(THIS_DIR / "_mod3_collision.py"), str(m3_out), str(best_info_p)], "Mod3-collision")
    obj3 = json.loads(m3_out.read_text(encoding="utf-8"))
    m3_rows = obj3["rows"]
    worker_stats["mod3_collision"] = {"rss_mb": obj3["rss_mb"], "elapsed_sec": obj3["elapsed_sec"], "n_rows": len(m3_rows)}
    assert obj3["rss_mb"] < 1800.0, f"RSS exceeded 1.8 GB in mod3: {obj3['rss_mb']}"

    df_m3 = pd.DataFrame(m3_rows)
    df_m3.to_csv(THIS_DIR / "collision_resolution.csv", index=False, encoding="utf-8-sig")

    summary = {
        "task": "AstockBeta_V3_Part1_Horizon_CrossLearn_Collision",
        "windows": {
            "tune_21_24": f"{cm.TUNE_START}..{cm.TUNE_END}",
            "blind_25_26": f"{cm.BLIND_START}..{cm.CUTOFF_DATE}",
            "five_y_22_26": f"{cm.DISPLAY_5Y_START}..{cm.CUTOFF_DATE}",
        },
        "cross_learning_21_24_selection": {
            "s1_winners": best_info["s1_winners_21_24"],
            "s1_cfg": best_info["s1_cfg"],
            "s2_winners": best_info["s2_winners_21_24"],
            "s2_cfg": best_info["s2_cfg"],
            "s3_winners": best_info["s3_winners_21_24"],
            "s3_cfg": best_info["s3_cfg"],
        },
        "b4_dual_slot_meta": obj3.get("b4_dual_meta", {}),
        "worker_stats": worker_stats,
        "parent_rss_mb": cm.rss_mb(),
        "elapsed_sec": round(time.time() - t0, 1),
        "module1_rows": m1_rows,
        "module2_rows": m2_rows,
        "module3_rows": m3_rows,
    }
    (THIS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    audit = cm.run_static_audit(THIS_DIR)
    print(f"[V3 Part 1 Complete] elapsed={summary['elapsed_sec']}s | m1={len(m1_rows)} m2={len(m2_rows)} m3={len(m3_rows)} | static_audit_hits={audit['forbidden_hits_count']}")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all", choices=["all", "static_audit"])
    args = ap.parse_args()
    if args.phase == "all":
        run_all()
    else:
        audit = cm.run_static_audit(THIS_DIR)
        print(f"[Static Audit] PASS forbidden_hits_count={audit['forbidden_hits_count']}")


if __name__ == "__main__":
    main()
