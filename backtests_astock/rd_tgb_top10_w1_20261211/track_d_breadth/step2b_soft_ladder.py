#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""step2b_soft_ladder.py — Gate 3 Soft Penalty/Boost Ladders & Gate 4 Intra-Strategy Collinearity."""
from __future__ import annotations

import pickle
import sys
import time
from typing import Any

assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

from _breadth_common import JW_DIR, OUT_DIR, SIM, jaccard_and_corr
from _breadth_legs import load_breadth_lu

if str(SIM / "factor_lab") not in sys.path:
    sys.path.insert(0, str(SIM / "factor_lab"))
from _kit_core import W2A_DIR, W2B_DIR  # noqa: E402
from _kit_gate234 import run_gate23_10cm, run_gate23_20cm  # noqa: E402


def run_gate4_deep(b_lu: pd.DataFrame) -> None:
    """Gate 4: Check collinearity against W2A atomic cols, 20cm cols, s_high(csi5/n_zt/brk_r10) & s12 promo."""
    b_map = b_lu.set_index("buy_date")["t1_adv_pct"].to_dict()
    panel = pd.read_parquet(OUT_DIR / "gate0_daily_panel.parquet")
    p_map = panel.set_index("date")
    rows = []

    def _scan_df(sname: str, df: pd.DataFrame, dt_col: str, cols: list[str]) -> None:
        dts = df[dt_col].astype(str).str[:10]
        adv = dts.map(b_map).to_numpy(float)
        for c in cols:
            if c not in df.columns:
                continue
            av = pd.to_numeric(df[c], errors="coerce").to_numpy(float)
            for thr in (30, 35, 37, 40):
                jc = jaccard_and_corr(adv < thr, av != 0, adv, av)
                rows.append({"strategy": sname, "atom_col": c, "breadth_cut": f"t1_adv<{thr}", **jc})

    for sname, fn, df_key, dt_col in [
        ("1to2", "w2a_1to2_data.pkl", "df_h", "d2_dt"),
        ("2to3", "w2a_2to3_data.pkl", "df_h", "dt"),
        ("3to4", "w2a_3to4_data.pkl", "df_all", "dt"),
        ("4to5", "w2a_4to5_data.pkl", "df_all", "dt"),
    ]:
        d = pickle.load(open(W2A_DIR / "_cache" / fn, "rb"))
        _scan_df(sname, d[df_key], dt_col, list(d.get("atom_cols", [])))

    # Add s_1to2 promo_freeze / zt_cnt & s_high (csi5, n_zt, brk_r10) & 20cm features
    base = pickle.load(open(JW_DIR / "_cache/_cache_joint.pkl", "rb"))
    _scan_df("s_high", base["sh_hv"], "buy_date", ["csi5", "n_zt", "brk_r10"])
    pack = pickle.load(open(W2B_DIR / "_cache_w2b.pkl", "rb"))
    for leg in ("l4", "l2", "l1"):
        _scan_df(f"20cm_{leg}", pack[leg], "dt", [c for c in ("mkt_ice_3d_max", "mkt_amt_pct_250d", "sw2_max_stk", "t1_zt_cnt", "space_30d200_t1") if c in pack[leg].columns])

    # Daily promo_freeze & s_high csi5 directly from panel
    adv_d = p_map["t1_adv_pct"].to_numpy(float)
    for col in ("t1_promo_ma5", "t1_promo_freeze", "t1_csi5", "t1_zt_cnt", "t1_ice_3d_max"):
        av = p_map[col].astype(float).to_numpy(float)
        if col == "t1_promo_freeze":
            b_hit = (av != 0)
        elif col == "t1_promo_ma5":
            b_hit = (av < 0.13)
        elif col == "t1_csi5":
            b_hit = (av < -2.5)
        elif col == "t1_zt_cnt":
            b_hit = (av < 35)
        else:
            b_hit = (av >= 3)
        for thr in (30, 35, 37, 40):
            jc = jaccard_and_corr(adv_d < thr, b_hit, adv_d, av)
            rows.append({"strategy": "DAILY_PANEL", "atom_col": col, "breadth_cut": f"t1_adv<{thr}", **jc})

    res = pd.DataFrame(rows).sort_values("pearson_r", key=lambda s: s.abs(), ascending=False)
    res.to_csv(OUT_DIR / "gate4_collinearity_full.csv", index=False)
    print(f"[Gate 4 DONE] rows={len(res)}, max|r|={res['pearson_r'].abs().max():.4f}")


def run_soft_ladders(b_lu: pd.DataFrame) -> None:
    """Gate 3: Bidirectional soft penalty / boost weight plateaus on 10cm W2A & 20cm W2B scorecards."""
    b_map = b_lu.set_index("buy_date")["t1_adv_pct"].to_dict()

    def _d10(sname: str, df: pd.DataFrame, dt_col: str, _lu: dict) -> list[tuple[str, np.ndarray]]:
        adv = df[dt_col].astype(str).str[:10].map(b_map).to_numpy(float)
        ws = (15.0, 25.0, 40.0) if sname == "1to2" else (5.0, 10.0, 15.0)
        out = []
        for thr in (30, 35, 37, 40):
            hit = np.isfinite(adv) & (adv < thr)
            for w in ws:
                out.append((f"POS_lt{thr}_+{int(w)}", np.where(hit, w, 0.0)))
            for w in ws:
                out.append((f"REV_lt{thr}_-{int(w)}", np.where(hit, -w, 0.0)))
            out.append((f"REV_lt{thr}_VETO", np.where(hit, -999.0, 0.0)))
        return out

    def _d20(_leg: str, df: pd.DataFrame, _lu: dict) -> list[tuple[str, np.ndarray]]:
        adv = df["dt"].astype(str).str[:10].map(b_map).to_numpy(float)
        out = []
        for thr in (30, 35, 37, 40):
            hit = np.isfinite(adv) & (adv < thr)
            for w in (3.0, 5.0, 8.0):
                out.append((f"POS_lt{thr}_+{int(w)}", np.where(hit, w, 0.0)))
            for w in (3.0, 5.0, 8.0):
                out.append((f"REV_lt{thr}_-{int(w)}", np.where(hit, -w, 0.0)))
            out.append((f"REV_lt{thr}_VETO", np.where(hit, -999.0, 0.0)))
        return out

    r10, v10 = run_gate23_10cm({}, _d10, OUT_DIR)
    r20, v20 = run_gate23_20cm({}, _d20, OUT_DIR)
    print("[Gate 3 Soft 10cm verdicts]:", {k: v["pass"] for k, v in v10.items()})
    print("[Gate 3 Soft 20cm verdicts]:", {k: v["pass"] for k, v in v20.items()})


if __name__ == "__main__":
    t0 = time.time()
    blu = load_breadth_lu()
    run_gate4_deep(blu)
    run_soft_ladders(blu)
    print(f"[Step 2b DONE in {time.time()-t0:.1f}s]")
