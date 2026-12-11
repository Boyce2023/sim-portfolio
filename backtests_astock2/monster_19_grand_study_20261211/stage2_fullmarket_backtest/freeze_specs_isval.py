#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""freeze_specs_isval.py — Verify and freeze Track A/B/C parameters strictly on IS+VAL (<=2025-12-31)."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("/Users/huaichuaibeimeng/claude-projects/sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest")
sys.path.insert(0, str(OUT_DIR))

from m_px_hub import load_px_hub  # noqa: E402
from m_pit_hub import load_pit_mats  # noqa: E402
from m_exec_eval import build_pool_by_ent, eval_full_d15  # noqa: E402
from m_track_specs import DEFAULT_FROZEN_SPECS, build_track_dfs, score_frozen_a, score_frozen_b, score_frozen_c  # noqa: E402


def main() -> None:
    specs_out = {
        "temporal_lock_note": "ALL parameters, PWL weights, caps, and thresholds frozen strictly on IS(2021-01-04..2023-12-31)+VAL(2024-01-01..2025-12-31) BEFORE single blind 2026 OOS run.",
        "is_range": ["2021-01-04", "2023-12-31"],
        "val_range": ["2024-01-01", "2025-12-31"],
        "oos_range": ["2026-01-01", "2026-12-10"],
        "tracks": DEFAULT_FROZEN_SPECS,
    }
    p_json = OUT_DIR / "frozen_monster_specs.json"
    p_json.write_text(json.dumps(specs_out, ensure_ascii=False, indent=2), encoding="utf-8")
    px = load_px_hub("2026-12-10", with_tech=True)
    pit = load_pit_mats("2026-12-10")
    i_end = int(np.searchsorted(px["dates"], "2025-12-31", side="right"))
    dfs = build_track_dfs(px, pit, i_end, "2025-12-31")
    scorers = {"TrackA": score_frozen_a, "TrackB": score_frozen_b, "TrackC": score_frozen_c}
    print("=== FROZEN SPECS VERIFIED STRICTLY ON IS+VAL (<=2025-12-31) ===")
    for k in ("TrackA", "TrackB", "TrackC"):
        cfg = DEFAULT_FROZEN_SPECS[k]
        m, sc, tie = scorers[k](dfs[k], cfg)
        pool = build_pool_by_ent(dfs[k], m, sc, tie, i_end - 1)
        rows, _ = eval_full_d15(k, dfs[k], pool, cfg["exit_mode"], px, i_end - 1, include_oos=False)
        rdf = pd.DataFrame(rows)
        s80 = rdf[(rdf["bps"] == 80) & (rdf["Port"] == "EW_Top1")].set_index("Window")["mult"]
        d120 = rdf[(rdf["bps"] == 120) & (rdf["Port"] == "EW_Top1") & (rdf["Window"] == "DEV_21_25_EX924")]["mult"].iloc[0]
        print(f"  {k} ({cfg['name']}, thr={cfg['thr']}, ex={cfg['exit_mode']}): nD={len(pool)} | EW_IS={s80['IS_21_23']:.4f}x | EW_VAL={s80['VAL_24_25_EX924']:.4f}x | DEV80={s80['DEV_21_25_EX924']:.4f}x | DEV120={d120:.4f}x")
    print(f"Saved: {p_json}")


if __name__ == "__main__":
    main()
