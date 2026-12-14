#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""audit_track.py — Independent V3.0 gate + raw PIT + A1..A4 + 5P D15 + 200x random auditor for any strategy dir."""
from __future__ import annotations

import json, os, sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _v3_redteam_lib import (  # noqa: E402
    audit_raw_pit_and_a14,
    eval_5p_d15_and_rand,
    load_cal_hs300,
    load_overlap_sets,
    run_v3_gate,
)


def audit_one(strat_dir: Path, cal: list[str], c3: dict[str, float], ov: dict[str, set], check_a14: bool = True) -> dict:
    g = run_v3_gate(strat_dir, "logic")
    print(f"\n================ {strat_dir.name.upper()} GATE V3 ================")
    print("passed:", g["passed"], "| fails:", g["fails"], "| warns:", g["warns"])
    tr_pq = strat_dir / "opt_trades.parquet"
    tr = pd.read_parquet(tr_pq) if tr_pq.exists() else pd.read_csv(strat_dir / "trades_best.csv")
    tr["code6"] = tr["code6"].astype(str).str.zfill(6)
    tr["buy_date"] = tr["buy_date"].astype(str).str[:10]
    tr["exit_date"] = tr["exit_date"].astype(str).str[:10]
    if "gross_ret" not in tr.columns and "net_ret_080" in tr.columns:
        tr["gross_ret"] = (1.0 + tr["net_ret_080"].astype(float)) / 0.992 - 1.0
    elif "gross_ret" not in tr.columns and "net_ret_120" in tr.columns:
        tr["gross_ret"] = (1.0 + tr["net_ret_120"].astype(float)) / 0.988 - 1.0
    pit = audit_raw_pit_and_a14(tr, cal, check_a14=check_a14)
    print(f"trades={len(tr)} | RAW PIT={pit}")
    keys = set(zip(tr["buy_date"], tr["code6"]))
    ov_cnt = {k: len(keys & s) for k, s in ov.items()}
    print("OVERLAP (same-day buy):", ov_cnt)
    d15_by_s = {}
    for ns in (1, 2):
        d15 = eval_5p_d15_and_rand(tr, cal, c3, n_slots=ns, n_rand=200)
        d15_by_s[ns] = d15
        print(f"--- {strat_dir.name} {ns}-slot D15 ---")
        for wn in ("ALL_5Y", "P1a_Pre924", "P1b_924", "P2_2025", "P3_2026", "P4_26H2", "E25_26"):
            r = d15[wn]
            print(f"  {wn:10s}: n={r['n']:3d} wr={r['wr120%']:4.1f}% avg={r['avg120%']:+5.2f}% med={r['med120%']:+5.2f}% 120x={r['nav120']:6.3f} 150x={r['nav150']:6.3f} mdd={r['mdd120%']:6.2f}% ex300={r['ex300_120']:5.3f} ex3={r['exTop3_120']:5.3f} r150p10={r['rand150_p10']}")
    return {"name": strat_dir.name, "gate": {"passed": g["passed"], "fails": g["fails"], "warns": g["warns"]}, "pit": pit, "overlap": ov_cnt, "d15": d15_by_s}


def main() -> None:
    cal, c3 = load_cal_hs300()
    ov = load_overlap_sets()
    res = {}
    for p in sys.argv[1:]:
        d = Path(p)
        res[d.name] = audit_one(d, cal, c3, ov)
    out_p = CUR / f"_audit_tmp_{'_'.join(res.keys())}.json"
    out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
