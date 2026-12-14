#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_baseline_5seg.py — Lock exact 5-segment + M2/M3 S4.5+F061 Forward-Mirror baseline."""
from __future__ import annotations

import json, sys, time
from pathlib import Path

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import pandas as pd
import _era_gate5_lib as eg5  # noqa: E402


def main() -> None:
    t0 = time.time()
    st = eg5.init_era_gate5()
    res = eg5.eval_all_7_windows(st, st["rb2"], st["rb3"])
    payload = {
        "model": "S4.5+F061_Narrow_Exact",
        "cal_h": [str(st["ctx"]["base"]["cal_h"][0]), str(st["ctx"]["base"]["cal_h"][-1]), len(st["ctx"]["base"]["cal_h"])],
        "cal_l": [str(st["ctx"]["base"]["cal_l"][0]), str(st["ctx"]["base"]["cal_l"][-1]), len(st["ctx"]["base"]["cal_l"])],
        "pit_checks_m2": st["rb2"]["pit_checks"],
        "pit_checks_m3": st["rb3"]["pit_checks"],
        "windows": res,
    }
    (CUR / "baseline_5seg_s45_f061.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = [{k: v for k, v in d.items() if k != "by_sid"} | {"window": w} for w, d in res.items()]
    pd.DataFrame(rows).to_csv(CUR / "baseline_5seg_s45_f061.csv", index=False)

    print(f"[BASELINE LOCKED in {time.time()-t0:.1f}s] cal_h={payload['cal_h']} cal_l={payload['cal_l']}")
    for w, d in res.items():
        print(
            f"{w:13s} ({d['lo']}..{d['hi']}, {d['tdays']:3d}d): n={d['n']:3d} "
            f"80bps={d['nav_80x']:9.2f}x 120bps={d['nav_120x']:9.2f}x "
            f"c300={d['c300_x']:.3f}x ex300_80={d['geo_ex300_80x']:9.2f}x "
            f"mdd80={d['mdd_80%']:6.2f}% wr={d['wr%']:4.1f}% plr={d['plr']:4.2f} "
            f"dew={d['dew_avg%']:+.2f}% st1={d['stripTop1_80x']:8.2f}x "
            f"amtMed={d['amt_t1_med_T']:.2f}T (>=1.3T:{d['amt_ge13_pct']:4.1f}% trd:{d['trd_ge13_pct']:4.1f}%)"
        )
    print("\n=== Per-Window Strategy Count & NAV80 ===")
    for w in ("P1a_21_24Q3", "P1b_24Q4_924", "P2_2025", "P3_2026_OOS", "P4_26H2"):
        parts = [f"{s}:{v['n']}({v['nav80x']:.2f}x/{v['wr%']:.0f}%)" for s, v in sorted(res[w]["by_sid"].items())]
        print(f"  {w:13s}: " + ", ".join(parts))


if __name__ == "__main__":
    main()
