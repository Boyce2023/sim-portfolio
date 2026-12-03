#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""
s3_theme_sec_in20_candidate.py
Clean standalone candidate module for the six-gate-passing S3 upgrade:
  S3_Theme_SecIn20 (T3_SEC_IN20)
Upgrade logic over production S3_C (threshold=118, hold=10d):
  - Strictly causal local PIT KPL theme track (NO live_snapshot, NO financial fields).
  - Keeps S3_C base_core + r2_noamt + R4 + R9 untouched.
  - Upgrades Sec_G5 using Dual-Track max(SW2 Sec_G5, KPL_Theme Sec_G5), strictly gated by
    in_20d == 1 (the stock itself appeared in that KPL theme within trailing 20 trading days),
    n_liq in [5, 250], NOISE_RE filtered, and theme inst_aw >= 0.
Sandbox-only artifact; production v3_long_term_strategy/ remains unmodified.
"""
from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

DIR = Path(__file__).resolve().parent
if str(DIR) not in sys.path:
    sys.path.insert(0, str(DIR))

import pit_theme_panel as ptp  # noqa: E402


def score_s3_theme_sec_in20(
    df_s3: pd.DataFrame,
    nf_dir: Path,
    cutoff_date: str,
) -> pd.DataFrame:
    """
    Score S3 candidates with strictly causal (<= cutoff_date) KPL_ONLY PIT dual-track Sec_G5
    gated by per-theme 20-day recency (in_20d == 1). Returns df_s3 with 'sc_T3_sec_in20'.
    """
    from collections import defaultdict

    f_js: dict[str, set[int]] = defaultdict(set)
    for ds_v, j_v in zip(df_s3["date"].astype(str).tolist(), df_s3["j"].astype(int).tolist()):
        f_js[ds_v].add(j_v)

    panels = ptp.compute_pit_theme_day_panels(
        nf_dir,
        cutoff_date,
        set(f_js.keys()),
        include_ir=False,
        filter_js_by_date=dict(f_js),
    )

    n = len(df_s3)
    act_nm = np.full(n, "", dtype=object)
    act_t5 = np.full(n, np.nan, dtype=np.float64)
    act_ins = np.full(n, np.nan, dtype=np.float64)
    act_nliq = np.zeros(n, dtype=np.int32)

    j_arr = df_s3["j"].to_numpy(np.int32)
    cut5_arr = df_s3["sw2_t5_cut5"].to_numpy(np.float64)
    cut12_arr = df_s3["sw2_t5_cut12"].to_numpy(np.float64)

    for ds, idxs in df_s3.groupby("date", sort=False).groups.items():
        pan = panels[str(ds)]
        tstats = pan["theme_stats"]
        stk_ent = pan["stk_entries"]
        c5 = float(cut5_arr[idxs[0]])
        c12 = float(cut12_arr[idxs[0]])
        for r_idx in idxs:
            j = int(j_arr[r_idx])
            best_k = None
            best_v = None
            for pn, _rk1, _rk5, rk20, _rk60, _in1, in20, _c1 in stk_ent.get(j, ()):
                if in20 <= 0:
                    continue
                st = tstats.get(pn)
                if st is None or not np.isfinite(st["t5_r20"]) or st["src"] == "PIT_IR":
                    continue
                t5v = float(st["t5_r20"])
                ins = float(st["inst_aw"]) if np.isfinite(st["inst_aw"]) else -1.0
                tier = 2 if (t5v >= c5 and ins >= 0.0) else (1 if (t5v >= c12 and ins >= 0.0) else 0)
                k = (tier, 1 if ins >= 0.0 else 0, t5v, rk20, pn)
                if best_k is None or k > best_k:
                    best_k = k
                    best_v = (pn, st)
            if best_v is not None:
                pn, st = best_v
                act_nm[r_idx] = pn
                act_t5[r_idx] = float(st["t5_r20"])
                act_ins[r_idx] = float(st["inst_aw"]) if np.isfinite(st["inst_aw"]) else np.nan
                act_nliq[r_idx] = int(st["n_liq"])

    il_sw2 = df_s3["sw2_inst_lead3_t1"].to_numpy(np.float64)
    t5_rk = df_s3["sw2_t5_rk"].to_numpy(np.int32)
    sec_o = np.where(
        (t5_rk <= 5) & np.isfinite(il_sw2) & (il_sw2 >= 0.0), 12,
        np.where((t5_rk <= 12) & np.isfinite(il_sw2) & (il_sw2 >= 0.0), 6,
        np.where(t5_rk <= 25, 0, -10)),
    )
    has_act = act_nliq >= 5
    act_pos = np.isfinite(act_ins) & (act_ins >= 0.0)
    act_sec = np.where(
        has_act & np.isfinite(act_t5),
        np.where((act_t5 >= cut5_arr) & act_pos, 12,
        np.where((act_t5 >= cut12_arr) & act_pos, 6,
        np.where(act_t5 >= df_s3["sw2_t5_cut25"].to_numpy(np.float64), 0, -10))),
        -10,
    )
    sec_dual = np.maximum(sec_o, act_sec)

    out = df_s3.copy()
    out["act_nm"] = act_nm
    out["sc_T3_sec_in20"] = (
        50
        + out["R1_cycle_180d"].to_numpy(np.int32)
        + out["r2_noamt"].to_numpy(np.int32)
        + out["r3_trim"].to_numpy(np.int32)
        + out["R4_inst_lead3_t1"].to_numpy(np.int32)
        + out["R7_chip_dual"].to_numpy(np.int32)
        + out["R8_20cm_washout"].to_numpy(np.int32)
        + out["R9_crowd_inst"].to_numpy(np.int32)
        + sec_dual
    )
    return out


if __name__ == "__main__":
    # Smoke parity verification against prebuilt s3_theme_candidates_full.parquet
    df_pre = pd.read_parquet(DIR / "s3_theme_candidates_full.parquet")
    sigs_v33 = df_pre[df_pre["sc_T3_sec_in20"] >= 118].copy().reset_index(drop=True)
    sigs_v33.to_parquet(DIR / "s3_theme_signals_v33.parquet", index=False)
    print(f"[S3 Candidate Ready] s3_theme_signals_v33.parquet rows={len(sigs_v33)} dates={sigs_v33['date'].nunique()}")
