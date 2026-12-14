#!/opt/homebrew/bin/python3.13
# -*- coding: utf-8 -*-
"""_wide_k1_lib.py — Helpers for S4.5+F061 Arch C k=1 wide-band decay check."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
assert "yfinance" not in sys.modules, "D12 VIOLATION: yfinance forbidden"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

ROOT = Path("/Users/huaichuaibeimeng/claude-projects")
SIM = ROOT / "sim-portfolio"
JW_DIR = SIM / "backtests_astock/rd_s44_boundary_slope_audit_20261210/joint_wide_combo_audit"
W5B_DIR = SIM / "backtests_astock/rd_s44_marathon_20261209/wave5b_forward_mirror_audit"
for _p in (JW_DIR, W5B_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _jw_common as jwc  # noqa: E402
import _fm_daybyday_engine as fe  # noqa: E402

WINDOWS = [
    ("P1_Old", "2021-11-16", "2024-12-31"),
    ("P2_2025", "2025-02-13", "2025-12-31"),
    ("P3_1Y", "2025-12-14", "2026-12-03"),
    ("P3_26YTD", "2026-01-01", "2026-12-03"),
    ("P4_Recent", "2026-07-01", "2026-12-03"),
    ("P4_Aug", "2026-08-01", "2026-12-03"),
    ("P0_5Y", "2021-11-16", "2026-12-03"),
]


def load_margin_map() -> dict[tuple[str, str], float]:
    sfc = pd.read_parquet(
        SIM / "data/feature_store/stock_flow_chip_pit.parquet",
        columns=["date", "code6", "margin_elig"],
    )
    return dict(
        zip(
            zip(sfc["date"].astype(str).str[:10], sfc["code6"].astype(str).str.zfill(6)),
            sfc["margin_elig"].fillna(0.0).astype(float),
        )
    )


def apply_f061_l4(df: pd.DataFrame, prev_all: dict[str, str], m_map: dict[tuple[str, str], float]) -> pd.DataFrame:
    if df.empty:
        return df
    is_l4 = df["sid"].astype(str) == "s_20cm_l4_v11"
    if not is_l4.any():
        return df
    bd = df["buy_date"].astype(str).str[:10]
    sd = bd.map(prev_all).fillna("")
    if "sig_date" in df.columns:
        sr = df["sig_date"].astype(str).str[:10]
        sd = np.where(sd.str.len() == 10, sd, sr)
    c6 = df["code6"].astype(str).str.zfill(6)
    elig = np.array([m_map.get((s, c), 0.0) > 0.5 for s, c in zip(sd, c6)], dtype=bool)
    return df[~is_l4 | elig].copy().reset_index(drop=True)


def run_joint_sim(base: dict[str, Any], v2: pd.DataFrame, v3: pd.DataFrame) -> dict[str, Any]:
    rp = base["raw_pit"]
    rk2 = jwc.make_joint_rank_key(base["pm_h"], base["sp_h"], "arch_a")
    rk3 = jwc.make_joint_rank_key(base["pm_l"], base["sp_l"], "arch_a")
    r2 = fe.run_daybyday_forward_mirror(
        base["assets"], v2, rk2, base["cal_h"], base["prev_all"],
        rp["hs300_map"], "080", ice_3d_map=rp["ice_3d_max"],
    )
    r3 = fe.run_daybyday_forward_mirror(
        base["assets"], v3, rk3, base["cal_l"], base["prev_all"],
        rp["hs300_map"], "080", zdjk_fn=base["zdjk_fn"],
        apply_u1_zdjk=True, apply_u6_5ban_amt=True,
        mkt_amt_map=rp["mkt_amt_t"], ice_3d_map=rp["ice_3d_max"],
    )
    dr5 = np.concatenate([r2["dr"], r3["dr"]])
    c5 = np.concatenate([r2["c300"], r3["c300"]])
    cal5 = list(r2["cal"]) + list(r3["cal"])
    t5 = pd.concat([r2["tdf"], r3["tdf"]], ignore_index=True)
    return {"r2": r2, "r3": r3, "dr5": dr5, "c5": c5, "cal5": cal5, "t5": t5}


def eval_sim_windows(sim: dict[str, Any]) -> dict[str, dict[str, Any]]:
    cal5 = np.array(sim["cal5"], dtype=str)
    out: dict[str, dict[str, Any]] = {}
    for wname, lo, hi in WINDOWS:
        if wname == "P1_Old":
            r = sim["r2"]
            dr, c3, tdf, cal = r["dr"], r["c300"], r["tdf"], r["cal"]
        elif wname == "P0_5Y":
            dr, c3, tdf, cal = sim["dr5"], sim["c5"], sim["t5"], cal5
        else:
            r = sim["r3"]
            dr, c3, tdf, cal = r["dr"], r["c300"], r["tdf"], r["cal"]
        m = fe.calc_full_d15_metrics(dr, dr, c3, tdf, cal, lo, hi)
        sub_t = tdf[(tdf["buy_date"] >= lo) & (tdf["buy_date"] <= hi)] if not tdf.empty else tdf
        w_cnt = int(sub_t["is_wide"].sum()) if (not sub_t.empty and "is_wide" in sub_t.columns) else 0
        m["wide_n"] = w_cnt
        out[wname] = m
    return out


def zero_narrow_wide_pool(v_df: pd.DataFrame) -> pd.DataFrame:
    """Return triggered wide candidates only on dates with zero triggered narrow candidates."""
    if v_df.empty:
        return v_df.copy()
    trig = v_df[~v_df["is_untrig"].fillna(False)].copy()
    nar_dts = set(trig.loc[~trig["is_wide"].fillna(False), "buy_date"].astype(str).str[:10])
    w_df = trig[trig["is_wide"].fillna(False)].copy()
    w_df["bd10"] = w_df["buy_date"].astype(str).str[:10]
    return w_df[~w_df["bd10"].isin(nar_dts)].drop(columns=["bd10"]).reset_index(drop=True)


def summarize_trades(df: pd.DataFrame, hs300_map: dict[str, float], lo: str, hi: str) -> dict[str, Any]:
    if df.empty:
        return {"n": 0, "wr%": None, "avg80%": None, "med80%": None, "bl7%": None, "nav80x": 1.0,
                "dew_avg80%": None, "dew_ex300_pp": None, "stTop1_avg80%": None, "stTop1_nav80x": 1.0}
    sub = df[(df["buy_date"].astype(str).str[:10] >= lo) & (df["buy_date"].astype(str).str[:10] <= hi)].copy()
    if "is_untrig" in sub.columns:
        sub = sub[~sub["is_untrig"].fillna(False)]
    rets = sub["net_ret"].to_numpy(float)
    valid = np.isfinite(rets)
    sub, rets = sub.iloc[valid], rets[valid]
    n = int(len(rets))
    if n == 0:
        return {"n": 0, "wr%": None, "avg80%": None, "med80%": None, "bl7%": None, "nav80x": 1.0,
                "dew_avg80%": None, "dew_ex300_pp": None, "stTop1_avg80%": None, "stTop1_nav80x": 1.0}
    sub["bd10"] = sub["buy_date"].astype(str).str[:10]
    g_day = sub.groupby("bd10")["net_ret"].mean()
    c300_d = np.array([float(hs300_map.get(d, 0.0)) for d in g_day.index], dtype=float)
    st_rets = np.delete(rets, int(np.argmax(rets))) if n > 1 else np.zeros(0, dtype=float)
    return {
        "n": n,
        "days": int(len(g_day)),
        "wr%": round(float((rets > 0).mean() * 100.0), 1),
        "avg80%": round(float(rets.mean() * 100.0), 2),
        "med80%": round(float(np.median(rets) * 100.0), 2),
        "bl7%": round(float((rets < -0.07).mean() * 100.0), 1),
        "nav80x": round(float(np.prod(1.0 + rets)), 4),
        "dew_avg80%": round(float(g_day.mean() * 100.0), 2),
        "dew_ex300_pp": round(float((g_day.to_numpy(float) - c300_d).mean() * 100.0), 2),
        "stTop1_avg80%": round(float(st_rets.mean() * 100.0), 2) if len(st_rets) else None,
        "stTop1_nav80x": round(float(np.prod(1.0 + st_rets)), 4) if len(st_rets) else 1.0,
    }
