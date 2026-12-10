#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_w2a_common.py — Shared D15 evaluator, single-slot sim & PIT feature loaders for Wave 2A."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
OUT_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave2a_10cm_ladder_ablation"
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

S42_LAD_DIR = SIM / "backtests_astock/rd_s42_mainline_table2_ladder_audit_20261204"
S7B_DIR = SIM / "backtests_astock/rd_s42_zsxq_pit_theme_audit_20261207"
S41_DIR = SIM / "backtests_astock/rd_s41_11strat_collision_matrix_20261204"
W1A_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1a_kol_auction_micro"
W1C_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave1c_abn_and_s4_refine"
SFC_PQ = SIM / "data/feature_store/stock_flow_chip_pit.parquet"

for _p in (S7B_DIR, S42_LAD_DIR, S41_DIR, W1C_DIR, SIM / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EPOCHS = [
    ("P1_21_24", "2021-11-16", "2024-12-31"),
    ("P2_2025", "2025-01-01", "2025-12-31"),
    ("P3_26_01_09", "2026-01-01", "2026-09-30"),
    ("P4_26_1015", "2026-10-15", "2026-12-03"),
    ("P5_26_ALL", "2026-01-01", "2026-12-03"),
    ("P6_5Y", "2021-11-16", "2026-12-03"),
]


def _pick_and_daily(sub: pd.DataFrame, strat: str, cal: list[str], untr_df: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Run exact S4.2 single-slot priority picking and MTM compounding."""
    T = len(cal)
    d2i = {d: i for i, d in enumerate(cal)}
    if sub.empty:
        taken = []
    else:
        rows = sub.to_dict("records")
        if strat == "1to2":
            rows.sort(key=lambda r: (r["dt"], -(r["_sc_use"] + r["sort_key_extra"][0]), r["c6"]))
        elif strat == "2to3":
            rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["sort_key_extra"][0], r["sort_key_extra"][1], r["c6"]))
        elif strat == "3to4":
            rows.sort(key=lambda r: (r["dt"], int(r["buy_hhmm"]), -(r["_sc_use"] * 10.0 + (r["sort_key_extra"][1] if len(r["sort_key_extra"]) > 1 else 0.0) * 0.1), r["c6"]))
        else:
            rows.sort(key=lambda r: (r["dt"], -r["_sc_use"], r["c6"]))
        taken, fdt, fhh, fop = [], "", 0, False
        for r in rows:
            bd, bh = r["dt"], int(r["buy_hhmm"])
            if strat == "1to2":
                can = (not fdt) or (bd > fdt) or (bd == fdt and fop)
            elif strat in ("2to3", "3to4", "3to5"):
                can = (not fdt) or (bd > fdt) or (bd == fdt and bh > fhh)
            else:
                can = (not fdt) or (bd > fdt)
            if not can:
                continue
            taken.append(r)
            fdt, fhh, fop = r["exit_dt"], int(r["exit_hhmm"]), bool(r.get("exit_at_open", False))

    m30, m80 = np.ones(T, dtype=np.float64), np.ones(T, dtype=np.float64)
    for r in taken:
        pairs = r["mtm_pairs_030"]
        r30, r80 = float(r["net_ret_030"]), float(r["net_ret_080"])
        rat = (1.0 + r80) / max(1e-8, 1.0 + r30)
        vp = [(d2i[str(ds)[:10]], float(mv)) for ds, mv in pairs if str(ds)[:10] in d2i]
        for ki, (ti, mv) in enumerate(vp):
            m30[ti] *= mv
            m80[ti] *= (mv * rat if ki == len(vp) - 1 else mv)
    tdf = pd.DataFrame(taken) if taken else pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080", "_sc_use"])

    if sub.empty:
        top1_df = pd.DataFrame(columns=["dt", "c6", "name", "net_ret_030", "net_ret_080", "_sc_use"])
    elif strat == "1to2":
        s2 = sub.copy()
        s2["_rsv"] = s2["_sc_use"] + [x[0] for x in s2["sort_key_extra"]]
        top1_df = s2.sort_values(["dt", "_rsv", "c6"], ascending=[True, False, True], kind="mergesort").drop_duplicates("dt")
    elif strat == "2to3":
        s2 = sub.copy()
        s2["_op"] = [x[0] for x in s2["sort_key_extra"]]
        s2["_pz"] = [x[1] for x in s2["sort_key_extra"]]
        top1_df = s2.sort_values(["dt", "_sc_use", "_op", "_pz", "c6"], ascending=[True, False, True, True, True], kind="mergesort").drop_duplicates("dt")
    elif strat in ("3to4", "3to5"):
        s2 = sub.copy()
        s2["_p34"] = [x * 10.0 + (sk[1] if len(sk) > 1 else 0.0) * 0.1 for x, sk in zip(s2["_sc_use"], s2["sort_key_extra"])]
        top1_df = s2.sort_values(["dt", "buy_hhmm", "_p34", "c6"], ascending=[True, True, False, True], kind="mergesort").drop_duplicates("dt")
    else:
        top1_df = sub.sort_values(["dt", "_sc_use", "c6"], ascending=[True, False, True], kind="mergesort").drop_duplicates("dt")
    return tdf, top1_df, m30 - 1.0, m80 - 1.0


def eval_single_slot_d15(sub: pd.DataFrame, strat: str, cal: list[str], c300: np.ndarray) -> dict[str, Any]:
    """D15-compliant single-slot & Top1 evaluation across 6 epochs (80bps primary + 30bps)."""
    tdf, top1_df, dr30, dr80 = _pick_and_daily(sub, strat, cal)
    cal_arr = np.array(cal, dtype="<U10")
    out: dict[str, Any] = {"_picked": tdf, "_top1": top1_df, "_dr30": dr30, "_dr80": dr80}
    for ep, lo, hi in EPOCHS:
        m = (cal_arr >= lo) & (cal_arr <= hi)
        s30, s80, c3 = dr30[m], dr80[m], c300[m]
        nav30 = float(np.prod(1.0 + s30)) if len(s30) else 1.0
        nav80 = float(np.prod(1.0 + s80)) if len(s80) else 1.0
        c3_nav = float(np.prod(1.0 + c3)) if len(c3) else 1.0
        cv80 = np.cumprod(1.0 + s80) if len(s80) else np.array([1.0])
        pk80 = np.maximum.accumulate(np.concatenate([[1.0], cv80]))[1:]
        mdd80 = float(np.max((pk80 - cv80) / np.maximum(pk80, 1e-12)) * 100.0) if len(cv80) else 0.0
        yrs = max(len(s80) / 242.0, 0.1)
        cal80 = ((nav80 ** (1.0 / yrs) - 1.0) * 100.0) / max(mdd80, 1.0) if nav80 > 0 else 0.0

        st = tdf[(tdf["dt"] >= lo) & (tdf["dt"] <= hi)] if not tdf.empty else tdf
        r30 = st["net_ret_030"].to_numpy(float) if not st.empty else np.array([])
        r80 = st["net_ret_080"].to_numpy(float) if not st.empty else np.array([])
        sr80 = np.sort(r80)
        ex3_avg80 = float(np.mean(sr80[:-3]) * 100.0) if len(sr80) > 3 else (float(np.mean(sr80) * 100.0) if len(sr80) else 0.0)
        ex3_x80 = float(np.prod(1.0 + sr80[:-3])) if len(sr80) > 3 else 1.0
        w, l = r80[r80 > 0], r80[r80 <= 0]
        plr80 = float(w.mean() / abs(l.mean())) if len(w) and len(l) and l.mean() != 0 else 9.99

        tp = top1_df[(top1_df["dt"] >= lo) & (top1_df["dt"] <= hi)] if not top1_df.empty else top1_df
        tr80 = tp["net_ret_080"].to_numpy(float) if not tp.empty else np.array([])
        tr30 = tp["net_ret_030"].to_numpy(float) if not tp.empty else np.array([])
        out[ep] = {
            "n": int(len(r80)),
            "wr80": round(float(np.mean(r80 > 0) * 100.0), 2) if len(r80) else 0.0,
            "plr80": round(plr80, 2),
            "avg80": round(float(np.mean(r80) * 100.0), 2) if len(r80) else 0.0,
            "avg30": round(float(np.mean(r30) * 100.0), 2) if len(r30) else 0.0,
            "nav80": round(nav80, 4),
            "nav30": round(nav30, 4),
            "c300": round(c3_nav, 4),
            "ex300_80": round(nav80 - c3_nav, 4),
            "ex300_pp": round((nav80 - c3_nav) * 100.0, 2),
            "ex3_avg80": round(ex3_avg80, 2),
            "ex3_x80": round(ex3_x80, 4),
            "mdd80": round(mdd80, 2),
            "cal80": round(cal80, 2),
            "top1_n": int(len(tr80)),
            "top1_wr80": round(float(np.mean(tr80 > 0) * 100.0), 2) if len(tr80) else 0.0,
            "top1_avg80": round(float(np.mean(tr80) * 100.0), 2) if len(tr80) else 0.0,
            "top1_x80": round(float(np.prod(1.0 + tr80)), 4) if len(tr80) else 1.0,
            "top1_x30": round(float(np.prod(1.0 + tr30)), 4) if len(tr30) else 1.0,
        }
    return out


def load_sfc_wave_features(codes: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load strictly T-1 real_turn, Boom (20d amt hi / ar5>=2), and Wave2_DT features."""
    cols = ["date", "code6", "amt_yi", "turn_pct", "real_free_mcap_yi", "ret", "open_ret", "lock_top10_pct"]
    sfc = pd.read_parquet(SFC_PQ, columns=cols)
    sfc["date"] = sfc["date"].astype(str).str[:10]
    sfc["code6"] = sfc["code6"].astype(str).str.zfill(6)
    if codes is not None:
        sfc = sfc[sfc["code6"].isin(codes)].copy()
    sfc = sfc.sort_values(["code6", "date"], kind="mergesort").reset_index(drop=True)
    sfc["real_turn_pct"] = np.where(
        sfc["real_free_mcap_yi"].fillna(0.0) > 0.0,
        sfc["amt_yi"].astype(float) / sfc["real_free_mcap_yi"].astype(float) * 100.0,
        sfc["turn_pct"].astype(float),
    )
    g = sfc.groupby("code6", sort=False)
    sfc["t1_real_turn"] = g["real_turn_pct"].shift(1)
    sfc["t1_turn_pct"] = g["turn_pct"].shift(1)
    sfc["t1_amt_yi"] = g["amt_yi"].shift(1)
    sfc["t1_ret"] = g["ret"].shift(1)
    sfc["t1_lock10"] = g["lock_top10_pct"].shift(1)
    sfc["d1_real_turn"] = g["real_turn_pct"].shift(2)
    sfc["d1_turn_pct"] = g["turn_pct"].shift(2)

    sfc["_m19"] = g["amt_yi"].rolling(19, min_periods=1).max().to_numpy(np.float32)
    sfc["_m5"] = g["amt_yi"].rolling(5, min_periods=1).mean().to_numpy(np.float32)
    g2 = sfc.groupby("code6", sort=False)
    sfc["t1_hi20"] = (sfc["t1_amt_yi"] > g2["_m19"].shift(2)).fillna(False)
    sfc["t1_ar5"] = (sfc["t1_amt_yi"] / g2["_m5"].shift(2).clip(lower=1e-4)).astype(np.float32)
    sfc.drop(columns=["_m19", "_m5"], inplace=True)
    sfc["t1_boom"] = sfc["t1_hi20"] | (sfc["t1_ar5"] >= 2.0)

    dm = pd.read_csv(W1A_DIR / "h2a_daily_dt_regime_5y.csv")[["date", "t1_wave1_dt", "t1_wave2_dt", "post3d_wave2", "t1_max_dt", "t1_dt_cnt"]].copy()
    dm["date"] = dm["date"].astype(str).str[:10]
    for c in ("t1_wave1_dt", "t1_wave2_dt", "post3d_wave2"):
        dm[c] = dm[c].fillna(False).astype(bool)
    return sfc, dm
