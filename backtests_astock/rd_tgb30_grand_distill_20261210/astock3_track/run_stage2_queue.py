#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""Stage 2 parallel queue runner (max_workers=3 to protect M5 32GB RAM alongside astock track)."""
from __future__ import annotations
import json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION"
SIM = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio")
PLUG_DIR = SIM / "factor_lab/plugins"
OUT_ROOT = SIM / "backtests_astock/rd_tgb30_grand_distill_20261210/astock3_track"
RUNNER = SIM / "factor_lab/run_factor_audit.py"
PY = "/opt/homebrew/bin/python3.13"


def run_one(fid: str, plug: Path) -> tuple[str, int, str]:
    out_dir = OUT_ROOT / fid
    sj = out_dir / "audit_summary.json"
    if sj.exists():
        s = json.loads(sj.read_text(encoding="utf-8"))
        return fid, 0, f"CACHED {s.get('overall_verdict')} ({s.get('elapsed_sec')}s)"
    t0 = time.time()
    r = subprocess.run([PY, str(RUNNER), "--plugin", str(plug), "--gates", "0,1,23,4", "--out-dir", str(out_dir)], capture_output=True, text=True)
    if sj.exists():
        s = json.loads(sj.read_text(encoding="utf-8"))
        v = s.get("overall_verdict", "?")
        g1 = s.get("gate1", {}).get("n_robust_cells", 0)
        g4 = s.get("gate4", {}).get("pass", None)
        p10 = [k for k, d in (s.get("gate23_10cm") or {}).items() if d.get("pass")]
        p20 = [k for k, d in (s.get("gate23_20cm") or {}).items() if d.get("pass")]
        return fid, r.returncode, f"{v} g1={g1} p10={p10} p20={p20} g4={g4} ({time.time()-t0:.1f}s)"
    return fid, r.returncode, f"NO_SUMMARY rc={r.returncode} err={(r.stderr or '')[-240:]}"


def main() -> int:
    start_f = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    end_f = int(sys.argv[2]) if len(sys.argv) > 2 else 39
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    jobs = []
    for n in range(start_f, end_f + 1):
        fid = f"F{n:03d}"
        hits = sorted(PLUG_DIR.glob(f"f{n:03d}_*.py"))
        if hits:
            jobs.append((fid, hits[0]))
    print(f"[STAGE2 QUEUE] running {len(jobs)} factors (F{start_f:03d}..F{end_f:03d}) with workers={workers}", flush=True)
    t0 = time.time()
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fmap = {ex.submit(run_one, fid, p): fid for fid, p in jobs}
        for fut in as_completed(fmap):
            fid, rc, msg = fut.result()
            results[fid] = (rc, msg)
            print(f"  [{len(results):02d}/{len(jobs):02d}] {fid}: {msg}", flush=True)
    print(f"[STAGE2 QUEUE DONE] n={len(results)} elapsed={time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
