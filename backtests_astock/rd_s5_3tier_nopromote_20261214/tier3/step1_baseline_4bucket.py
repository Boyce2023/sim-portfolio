#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_baseline_4bucket.py — 8-window + 4-bucket (<1.3T/[1.3,1.7)/[1.7,2.0)/ge2.0T) S4.5+F061 baseline."""
from __future__ import annotations

import json, sys, time
from pathlib import Path
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

import numpy as np
from _s5_common import OUT_DIR, eg5, fe, keep_rk1_pool
from _s5_metrics import eval_all_8_windows, eval_regime_4buckets


def main() -> None:
    t0 = time.time()
    st = eg5.init_era_gate5()
    base = st["ctx"]["base"]
    rp = base["raw_pit"]

    # Verify strict Rank #1 lock produces 0 trade diff & exact NAV parity
    b2_rk1 = keep_rk1_pool(st["b2"], st["rk2"])
    b3_rk1 = keep_rk1_pool(st["b3"], st["rk3"])
    rb2_k = fe.run_daybyday_forward_mirror(
        base["assets"], b2_rk1, st["rk2"], base["cal_h"], base["prev_all"], rp["hs300_map"], "080",
        ice_3d_map=rp["ice_3d_max"],
    )
    rb3_k = fe.run_daybyday_forward_mirror(
        base["assets"], b3_rk1, st["rk3"], base["cal_l"], base["prev_all"], rp["hs300_map"], "080",
        zdjk_fn=base["zdjk_fn"], apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    assert abs(float(np.prod(1.0 + rb2_k["dr"])) - float(np.prod(1.0 + st["rb2"]["dr"]))) < 1e-6
    assert abs(float(np.prod(1.0 + rb3_k["dr"])) - float(np.prod(1.0 + st["rb3"]["dr"]))) < 1e-6

    w8 = eval_all_8_windows(st, st["rb2"], st["rb3"])
    b_5y = eval_regime_4buckets(st["rb2"], st["rb3"], rp["mkt_amt_t"], base["prev_all"], "5Y")
    b_y3 = eval_regime_4buckets(st["rb2"], st["rb3"], rp["mkt_amt_t"], base["prev_all"], "Y3")
    b_m3 = eval_regime_4buckets(st["rb2"], st["rb3"], rp["mkt_amt_t"], base["prev_all"], "M3")

    payload: dict[str, Any] = {
        "model": "S4.5+F061_Narrow_Exact",
        "rk1_parity": {
            "b2_raw": len(st["b2"]), "b2_rk1": len(b2_rk1),
            "b3_raw": len(st["b3"]), "b3_rk1": len(b3_rk1),
            "parity_ok": True,
        },
        "windows_8": w8,
        "buckets_5y": b_5y,
        "buckets_y3": b_y3,
        "buckets_m3": b_m3,
    }
    (OUT_DIR / "s5_regime_4bucket_baseline.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"[STEP1 DONE in {time.time()-t0:.1f}s] rk1 parity OK ({len(b2_rk1)}/{len(b3_rk1)})", flush=True)
    print("\n=== 8 WINDOWS BASELINE ===")
    for wk, d in w8.items():
        print(
            f"  {wk:13s} ({d['lo']}..{d['hi']}, {d['tdays']:3d}d): n={d['n']:3d} WR={d['wr%']:4.1f}% "
            f"DEW={d['dew_avg%']:+.2f}% ex1DEW={d['exTop1_dew%']:+.2f}% med={d['median%']:+.2f}% "
            f"PLR={d['plr']:4.2f} MDD={d['mdd_80%']:6.2f}% 80x={d['nav_80x']:9.2f}x "
            f"120x={d['nav_120x']:9.2f}x ex300={d['geo_ex300_80x']:9.2f}x"
        )
    for sc_nm, bk in [("5Y", b_5y), ("Y3(24-26)", b_y3), ("M3(25-26)", b_m3)]:
        print(f"\n=== 4-BUCKET REGIME ({sc_nm}) ===")
        for bn, d in bk.items():
            print(
                f"  {bn:13s} ({d['cal_tdays']:3d}d): n={d['n']:3d} WR={d['wr%']:4.1f}% "
                f"DEW={d['dew_avg%']:+.2f}% ex1DEW={d['exTop1_dew%']:+.2f}% med={d['median%']:+.2f}% "
                f"PLR={d['plr']:4.2f} MDD={d['mdd_80%']:6.2f}% tr80x={d['nav_80x']:8.2f}x "
                f"tr120x={d['nav_120x']:8.2f}x trEx300={d['trade_ex300_80x']:8.2f}x calEx300={d['cal_ex300_80x']:8.2f}x"
            )
            s_parts = [f"{s}:{v['n']}({v['wr%']:.0f}%/{v['avg%']:+.1f}%/{v['nav80x']:.2f}x)" for s, v in sorted(d["by_sid"].items())]
            print("    by_sid: " + ", ".join(s_parts))


if __name__ == "__main__":
    main()
