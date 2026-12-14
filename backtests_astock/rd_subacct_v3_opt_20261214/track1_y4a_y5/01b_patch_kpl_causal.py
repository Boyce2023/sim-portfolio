#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""01b_patch_kpl_causal.py — Attach strict causal T-1 KPL plate heat via prior 20d KPL membership."""
from __future__ import annotations

import json, os, sys, time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

TRACK_DIR = Path(__file__).resolve().parent
if str(TRACK_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK_DIR))
from _data_pit import CACHE_DIR, KPL_JSONL, load_cal_and_idx


def main() -> None:
    t0 = time.time()
    cal, _, _ = load_cal_and_idx()
    c_idx = {d: i for i, d in enumerate(cal)}

    # Build daily plate -> zt count and stock -> latest KPL plate history
    plate_zt: dict[tuple[str, str], int] = {}
    stk_kpl_hist: dict[str, list[tuple[int, str]]] = {}
    with open(KPL_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            dt = str(obj.get("date", ""))[:10]
            di = c_idx.get(dt)
            if di is None or dt < "2021-08-01":
                continue
            for pl in obj.get("plates", []):
                pname = str(pl.get("plate", ""))
                if not pname or pname == "其他":
                    continue
                c6s = [str(x[0]).strip().zfill(6) for x in pl.get("stocks", []) if x]
                if not c6s:
                    continue
                plate_zt[(dt, pname)] = max(plate_zt.get((dt, pname), 0), len(c6s))
                for c in c6s:
                    stk_kpl_hist.setdefault(c, []).append((di, pname))

    for pq_name in ("y4a_pool.parquet", "y5_pool.parquet"):
        p = pd.read_parquet(CACHE_DIR / pq_name)
        zts = []
        for r in p.itertuples(index=False):
            t1d = str(r.t1_date)[:10]
            ti = c_idx.get(t1d, -1)
            c6 = str(r.code6).zfill(6)
            best = 0
            for si, pname in stk_kpl_hist.get(c6, ()):
                if ti - 20 <= si <= ti:
                    best = max(best, plate_zt.get((t1d, pname), 0))
            zts.append(best)
        p["t1_plate_zt_cnt"] = np.array(zts, dtype=np.int32)
        p.to_parquet(CACHE_DIR / pq_name, index=False, compression="zstd")
        print(f"Patched {pq_name}: nonzero t1_plate_zt_cnt={(p['t1_plate_zt_cnt'] > 0).sum()}/{len(p)}")
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
