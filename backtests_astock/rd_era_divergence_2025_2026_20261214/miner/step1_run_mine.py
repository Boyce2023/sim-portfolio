#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step1_run_mine.py — Run comprehensive Stage-1 mining across Registry (76), Decay (188), and Authenticity (69)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

CUR = Path(__file__).resolve().parent
if str(CUR) not in sys.path:
    sys.path.insert(0, str(CUR))

from _miner_common import OUT_DIR, SIM
from _mine_auth import mine_authenticity_69
from _mine_decay import mine_decay_188
from _mine_registry import load_registry_map, mine_f004_f039
from _mine_registry_extra import mine_f004_f039_gate1, mine_f040_f076


def _mine_old_leader_g23(reg: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    clues: list[dict[str, Any]] = []
    t1 = SIM / "backtests_astock/rd_old_leader_rotation_20261211/track1_family_gate01234"
    for fn, cs, c21, c25, c26, src in [
        ("gate23_10cm.csv", "strategy", "21_24_nav80", "25_nav80", "26_nav80", "F066_G23_10CM"),
        ("gate23_20cm.csv", "leg", "Y21_24_nav80x", "Y2025_nav80x", "OOS_2026_nav80x", "F066_G23_20CM"),
    ]:
        df = pd.read_csv(t1 / fn)
        for strat, sg in df.groupby(cs):
            b = sg[sg["variant"].isin(["00_BASE", "BASE"])]
            if b.empty:
                continue
            b21, b25, b26 = float(b[c21].iloc[0]), float(b[c25].iloc[0]), float(b[c26].iloc[0])
            best_by_fac: dict[tuple[str, str], dict[str, Any]] = {}
            for _, r in sg[~sg["variant"].isin(["00_BASE", "BASE"])].iterrows():
                fac, var = str(r.get("factor", "")), str(r["variant"])
                if fac == "BARE_THR_BASE":
                    continue
                v21, v25, v26 = float(r[c21]), float(r[c25]), float(r[c26])
                if str(strat) == "L1" and var.startswith("POS") and not (v25 > 4.24 and v26 > 2.88):
                    continue
                if v25 > b25 * 1.005 and v26 > b26 * 1.005 and v21 <= b21 * 1.02:
                    sc = (v25 / max(b25, 1e-6)) * (v26 / max(b26, 1e-6))
                    k = (fac, var.split("_")[0])
                    if k not in best_by_fac or sc > best_by_fac[k]["score"]:
                        best_by_fac[k] = {
                            "source": src, "fid": "F066", "factor": fac, "strategy": str(strat),
                            "variant": var, "verdict": reg.get("F066", {}).get("verdict", ""),
                            "b21": round(b21, 2), "v21": round(v21, 2), "b25": round(b25, 2), "v25": round(v25, 2),
                            "b26": round(b26, 2), "v26": round(v26, 2),
                            "drop_n": int(r.get("drop_n", 0) or 0), "add_n": int(r.get("add_n", 0) or 0),
                            "dead_reason": "Killed by 21-24 / Gate5 in F066-F069", "score": sc,
                        }
            clues.extend(best_by_fac.values())
    return clues


def main() -> None:
    reg = load_registry_map()
    all_clues: list[dict[str, Any]] = []
    all_clues.extend(mine_f004_f039(reg))
    all_clues.extend(mine_f004_f039_gate1(reg))
    all_clues.extend(mine_f040_f076(reg))
    all_clues.extend(_mine_old_leader_g23(reg))
    all_clues.extend(mine_decay_188())
    all_clues.extend(mine_authenticity_69())

    out_p = OUT_DIR / "_mined_raw_pool.json"
    out_p.write_text(json.dumps(all_clues, ensure_ascii=False, indent=2), encoding="utf-8")
    by_src: dict[str, int] = {}
    for c in all_clues:
        by_src[c["source"]] = by_src.get(c["source"], 0) + 1
    print(f"Total raw mined clues: {len(all_clues)}")
    for k, v in sorted(by_src.items()):
        print(f"  {k:22s}: {v}")


if __name__ == "__main__":
    main()
