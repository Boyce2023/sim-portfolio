#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""run_rot_midhold_cut.py — Test ROT-only mid-hold stop-loss rules on LIVE L4.7 V1_SPLIT_3PURE."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import rot_midhold_cut_lib as rlib  # noqa: E402
import us_chain_split_lib as ulib  # noqa: E402
import l47_common as c2  # noqa: E402

assert "yfinance" not in sys.modules, "D12 VIOLATION"


def make_rule(ages: tuple[int, ...], ret_th: float, strict_lt: bool = True, mode: str = "ret", tag: str = "") -> Any:
    def _fn(pos: dict[str, Any], t: int, px: dict[str, Any], ma5: np.ndarray, cur_ac: float, rctx: dict[str, Any]) -> tuple[bool, str]:
        age = t - pos["ent_t"] + 1
        if age not in ages:
            return False, ""
        cr = cur_ac / pos["px_in"] - 1.0
        cond_r = (cr < ret_th) if strict_lt else (cr <= ret_th)
        if not cond_r:
            return False, ""
        m = pos["m"]
        if mode == "ret":
            return True, tag
        if mode == "ma5":
            mv = float(ma5[t, m]) if np.isfinite(ma5[t, m]) else cur_ac
            return (cur_ac < mv), tag
        if mode == "no_pk2":
            return (float(pos["peak_h"]) < 0.02), tag
        if mode == "swap_sc95":
            return bool(rctx["nonrot_sc95"][t]), tag
        if mode == "swap_qd95":
            return bool(rctx["nonrot_qd95"][t]), tag
        raise ValueError(mode)
    return _fn


SPECS: list[tuple[str, Any]] = [
    ("BASE_L47_10US", None),
    ("ROT_D3_LT0", make_rule((3,), 0.0, True, "ret", "ROT_D3_LT0")),
    ("ROT_D4_LT0", make_rule((4,), 0.0, True, "ret", "ROT_D4_LT0")),
    ("ROT_D5_LT0", make_rule((5,), 0.0, True, "ret", "ROT_D5_LT0")),
    ("ROT_D6_LT0", make_rule((6,), 0.0, True, "ret", "ROT_D6_LT0")),
    ("ROT_D46_LT0", make_rule((4, 5, 6), 0.0, True, "ret", "ROT_D46_LT0")),
    ("ROT_D4_LT_M2", make_rule((4,), -0.02, False, "ret", "ROT_D4_LT_M2")),
    ("ROT_D4_LT_M3", make_rule((4,), -0.03, False, "ret", "ROT_D4_LT_M3")),
    ("ROT_D4_LT_M5", make_rule((4,), -0.05, False, "ret", "ROT_D4_LT_M5")),
    ("ROT_D46_LT_M2", make_rule((4, 5, 6), -0.02, False, "ret", "ROT_D46_LT_M2")),
    ("ROT_D46_LT_M3", make_rule((4, 5, 6), -0.03, False, "ret", "ROT_D46_LT_M3")),
    ("ROT_D46_LT_M5", make_rule((4, 5, 6), -0.05, False, "ret", "ROT_D46_LT_M5")),
    ("ROT_D36_LT_M2", make_rule((3, 4, 5, 6), -0.02, False, "ret", "ROT_D36_LT_M2")),
    ("ROT_D36_LT_M3", make_rule((3, 4, 5, 6), -0.03, False, "ret", "ROT_D36_LT_M3")),
    ("ROT_D36_LT_M5", make_rule((3, 4, 5, 6), -0.05, False, "ret", "ROT_D36_LT_M5")),
    ("ROT_D46_BELOW_MA5", make_rule((4, 5, 6), 0.0, True, "ma5", "ROT_D46_MA5")),
    ("ROT_D46_NO_NEW_HIGH_NEG", make_rule((4, 5, 6), 0.0, True, "no_pk2", "ROT_D46_NOPK2")),
    ("ROT_D4_SLOT_SWAP", make_rule((4, 5, 6), 0.0, True, "swap_sc95", "ROT_D46_SWAP")),
    ("ROT_D4_SLOT_SWAP_QD", make_rule((4, 5, 6), 0.0, True, "swap_qd95", "ROT_D46_SWAPQD")),
]


def main() -> None:
    t0 = time.time()
    tm = pd.read_parquet(ulib.DATA_DIR / "local_stock_theme_master.parquet", columns=["code6", "sw1"])
    sw1_map = dict(zip(tm["code6"].astype(str).str.zfill(6), tm["sw1"].astype(str)))

    full_cut, trunc_cut = c2.VLT_HI, "2024-12-31"
    print("[1/4] Building V1_SPLIT_3PURE contexts (full + trunc)...")
    full_b = rlib.build_v1_bundle(full_cut, "full", sw1_map)
    tr_b = rlib.build_v1_bundle(trunc_cut, "trunc", sw1_map)
    ev_full = rlib.build_nonrot_evening_flags(full_b["ctx"], full_b["sc"], full_b["br"], full_b["qd"], full_cut)
    ev_tr = rlib.build_nonrot_evening_flags(tr_b["ctx"], tr_b["sc"], tr_b["br"], tr_b["qd"], trunc_cut)

    base_res = rlib.eval_variant_d15("BASE_L47_10US", full_b, tr_b, None, ev_full, ev_tr, None)
    base_tr = base_res["trades"]
    ref_tr = pd.read_csv(rlib.SPLIT_DIR / "trades_V1_SPLIT_3PURE.csv")
    assert len(base_tr) == len(ref_tr), f"Trade len mismatch: {len(base_tr)} vs {len(ref_tr)}"
    assert (base_tr["code"].astype(str).str.zfill(6).values == ref_tr["code"].astype(str).str.zfill(6).values).all()
    assert abs(base_res["metrics"]["5Y_30bps"] - 868.52) < 1e-6, f"Base 5Y mismatch: {base_res['metrics']}"
    assert abs(base_res["metrics"]["OOS_30bps"] - 7.14) < 1e-6
    assert abs(base_res["metrics"]["MDD_pct"] - (-23.60)) < 1e-6
    print("[2/4] Baseline parity VERIFIED (0 diffs, 868.52x 5Y 30bps, 7.14x OOS, -23.60% MDD).")

    rot_paths = rlib.extract_rot_paths(full_b["ctx"], base_tr, ev_full)
    rot_paths.to_csv(THIS_DIR / "rot_28trades_path.csv", index=False)

    print("[3/4] Running ROT mid-hold cut grid...")
    results: dict[str, dict[str, Any]] = {}
    rows = []
    for vid, rfn in SPECS:
        res = base_res if vid == "BASE_L47_10US" else rlib.eval_variant_d15(vid, full_b, tr_b, rfn, ev_full, ev_tr, base_tr)
        m = res["metrics"]
        m["n_diffs"] = int(len(res["diffs"]))
        results[vid] = res
        rows.append(m)
        print(
            f"  {vid:24s}: 5Y={m['5Y_30bps']:7.2f}x (0={m['5Y_0bps']:7.2f}x, 120={m['5Y_120bps']:6.2f}x) "
            f"4Y={m['4Y_30bps']:6.2f}x 3Y={m['3Y_30bps']:5.2f}x OOS={m['OOS_30bps']:4.2f}x "
            f"MDD={m['MDD_pct']:6.2f}% Cal={m['Calmar']:5.2f} n={m['n_trades']:2d} WR={m['WR_pct']:4.1f}% "
            f"cuts={m['rot_cuts']:2d} diffs={m['n_diffs']:2d} trunc={m['trunc_ok']}"
        )

    df_res = pd.DataFrame(rows)
    df_res.to_csv(THIS_DIR / "rot_cut_results.csv", index=False)

    cands = [r for r in rows if r["id"] != "BASE_L47_10US" and r["trunc_ok"]]
    best = max(cands, key=lambda r: (r["5Y_30bps"], r["OOS_30bps"], r["Calmar"]))
    best_id = best["id"]
    results[best_id]["diffs"].to_csv(THIS_DIR / "trade_diff_best_rot_cut.csv", index=False)
    results[best_id]["trades"].to_csv(THIS_DIR / f"trades_{best_id}.csv", index=False)

    summary_obj = {
        "baseline": base_res["metrics"],
        "best_id": best_id,
        "best_metrics": best,
        "variants": {r["id"]: {"metrics": r, "diffs": results[r["id"]]["diffs"].to_dict("records")} for r in rows},
    }
    (THIS_DIR / "summary.json").write_text(json.dumps(summary_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[4/4] Best={best_id} ({best['5Y_30bps']}x). DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
