#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step0_verify_hub.py — Build hubs, verify L5.1/PX parity, and run IS+VAL (<=2025) monster anatomy."""
from __future__ import annotations

import os
import sys

assert "yfinance" not in sys.modules, "D12 VIOLATION"
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"
os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
OUT_DIR = ROOT / "sim-portfolio/backtests_astock2/monster_19_grand_study_20261211/stage2_fullmarket_backtest"
L50_DIR = ROOT / "sim-portfolio/backtests_astock2/l50_ground_up_20261209"
for _p in (str(OUT_DIR), str(L50_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m_px_hub import build_px_hub  # noqa: E402
from m_pit_hub import build_pit_mats  # noqa: E402
from m_l51_s44_bridge import load_l51_baseline, load_s44_series  # noqa: E402
import l50_referee as ref  # noqa: E402


def verify_px_parity(px: dict) -> None:
    px_l = ref._get_px("2026-12-08")
    T0 = px_l["T"]
    assert list(px["dates"][:T0]) == list(px_l["dates"]), "Calendar mismatch!"
    j_m = np.array([px["c2m"].get(c, -1) for c in px_l["codes"]], dtype=np.int32)
    ok = j_m >= 0
    ao_m, ao_l = px["ao"][:T0, j_m[ok]], px_l["ao"][:, ok]
    m_ao = np.isfinite(ao_m) & np.isfinite(ao_l) & (ao_l > 0)
    ac_m, ac_l = px["ac_ff"][:T0, j_m[ok]], px_l["ac_ff"][:, ok]
    m_ac = np.isfinite(ac_m) & np.isfinite(ac_l) & (ac_l > 0)
    print(f"[PX Parity] matched={ok.sum()}/{len(ok)} | max_ao={np.max(np.abs(ao_m[m_ao]-ao_l[m_ao])):.2e} | max_ac={np.max(np.abs(ac_m[m_ac]-ac_l[m_ac])):.2e} | max_c300={np.max(np.abs(px['c300_c'][:T0]-px_l['c300_c'])):.2e} | buy_agree={(px['buyable_open'][:T0,j_m[ok]]==px_l['buyable_open'][:,ok]).mean():.6f}")
    ref._PX_CACHE.clear()
    del px_l
    gc.collect()


def audit_isval_anatomy(px: dict, pit: dict) -> None:
    """Strictly IS+VAL (<= 2025-12-31) anatomy of Track A, B, C & 13 post-2021 monsters."""
    dates = px["dates"]
    i_val_end = int(np.searchsorted(dates, "2025-12-31", side="right"))  # exclusive
    tech = px["tech"]
    safe = pit["safe_hyg"][:i_val_end]
    ld = pit["listed_days"][:i_val_end]
    rfm = pit["rfm_yi"][:i_val_end]
    rfm_rk = pit["rfm_rk"][:i_val_end]
    fc_rk = pit["fc_rk"][:i_val_end]
    st_px = pit["streak_sfc"][:i_val_end]
    is20 = (px["board_id"] >= 2)[None, :]
    buy_t1 = np.zeros_like(safe)
    buy_t1[:-1] = px["buyable_open"][1:i_val_end]

    # Candidate definitions (broad IS+VAL base check)
    m_a = safe & (ld >= 6) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.65) & ((st_px >= 2) | (is20 & (tech["ret1"][:i_val_end] >= 0.14)))
    m_b = safe & (ld >= 20) & buy_t1 & (rfm <= 35.0) & (fc_rk <= 0.65) & ((tech["max_ret20_in_25d"][:i_val_end] >= 0.40) | (tech["max_zt20_in_25d"][:i_val_end] >= 3)) & (tech["days_since_hi20"][:i_val_end] >= 2) & (tech["days_since_hi20"][:i_val_end] <= 12) & (tech["dd_20"][:i_val_end] <= -0.06) & (tech["dd_20"][:i_val_end] >= -0.28)
    m_c = safe & (ld >= 60) & buy_t1 & (rfm <= 30.0) & (fc_rk <= 0.65) & (tech["brk_120d"][:i_val_end] >= 0.95) & (tech["amt_vs_ma20"][:i_val_end] >= 1.5) & (tech["ret1"][:i_val_end] >= 0.05)

    for nm, mk in [("TrackA_Broad", m_a), ("TrackB_Broad", m_b), ("TrackC_Broad", m_c)]:
        ti_a, jj_a = np.nonzero(mk)
        n_days = len(np.unique(ti_a))
        print(f"[{nm} IS+VAL] rows={len(ti_a):,}, days={n_days}/{i_val_end}")

    # Check exact recall among 13 post-2021 monsters in IS+VAL
    roster = json.loads((ROOT / "sim-portfolio/data/monster_stocks_2019_2025_buwen_roster.json").read_text())["stocks"]
    post21 = [s for s in roster if s["year"] >= 2021 and s["code6"] != "830799"]
    print("\n=== 13 POST-2021 MONSTER RECALL IN BROAD POOLS (IS+VAL <= 2025-12-31) ===")
    for s in post21:
        c6, yr, nm = s["code6"], s["year"], s["name"]
        j = px["c2m"].get(c6, -1)
        t_lo = int(np.searchsorted(dates[:i_val_end], f"{yr}-01-01", side="left"))
        t_hi = min(i_val_end, int(np.searchsorted(dates[:i_val_end], f"{yr+1}-03-31", side="right")))
        hits = {}
        for tnm, mk in [("A", m_a), ("B", m_b), ("C", m_c)]:
            ts = np.flatnonzero(mk[t_lo:t_hi, j]) + t_lo
            hits[tnm] = f"{len(ts)}({dates[ts[0]] if len(ts) else '-'})"
        print(f"  {yr} {c6} {nm:8s}: A={hits['A']:16s} B={hits['B']:16s} C={hits['C']:16s}")


def main() -> None:
    t0 = time.time()
    px = build_px_hub("2026-12-10", use_cache=True)
    print(f"[Step0] PX Hub ready: T={px['T']}, N={px['N']} ({time.time()-t0:.1f}s)")
    verify_px_parity(px)
    pit = build_pit_mats(px, "2026-12-10", use_cache=True)
    print(f"[Step0] PIT Mats ready ({time.time()-t0:.1f}s)")
    l51 = load_l51_baseline(px, "2026-12-02")
    mc = l51["metrics_check"]
    print(f"[L5.1 Baseline] EW30={mc['ew_30']['mult']:.2f}x(n={mc['ew_30']['n']}) | 1S_30={mc['1s_30']['mult']:.2f}x 1S_80={mc['1s_80']['mult']:.2f}x 1S_120={mc['1s_120']['mult']:.2f}x | 1S_26_30={mc['1s_30_26']['mult']:.2f}x")
    s44 = load_s44_series(px)
    print(f"[S4.4 Ledger] trades={s44['n_trades']}, buy_pairs={len(s44['buy_pairs'])}")
    audit_isval_anatomy(px, pit)
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
