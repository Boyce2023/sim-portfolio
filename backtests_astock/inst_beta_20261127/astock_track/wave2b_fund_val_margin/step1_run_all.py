#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_run_all.py: Run F1..F6 factor generators sequentially in subprocesses (RSS < 1.2 GB)."""
from __future__ import annotations
import os, sys, json, time, subprocess, argparse

HERE = os.path.dirname(os.path.abspath(__file__))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", default="2026-11-26")
    ap.add_argument("--mmap-dir", default=f"{HERE}/_mmap")
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(f"{args.mmap_dir}/factors", exist_ok=True)
    mf = f"{args.mmap_dir}/factor_manifest.json"
    if os.path.exists(mf):
        os.remove(mf)

    for sc in ["gen_f1_3stmt.py", "gen_f2_val.py", "gen_f3_fund.py", "gen_f4_margin.py", "gen_f5_preann.py", "gen_f6_sector.py"]:
        print(f"[step1] Launching {sc} (cutoff={args.cutoff})...", flush=True)
        subprocess.run([sys.executable, f"{HERE}/{sc}", "--cutoff", args.cutoff, "--mmap-dir", args.mmap_dir], check=True)

    with open(mf, encoding="utf-8") as f:
        data = json.load(f)
    by_fam = {}
    for it in data["candidates"]:
        by_fam[it["family"]] = by_fam.get(it["family"], 0) + 1
    print(f"[step1 ALL DONE] total_factors={len(data['candidates'])}, by_fam={by_fam}, elapsed={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
